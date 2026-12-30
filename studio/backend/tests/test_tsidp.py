# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exercise the real Studio routers and a disposable auth.db. No tailnet required."""

import base64
import hashlib
import importlib.util
import json
import os
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth import policy, storage, tsidp, tsidp_routes
from unsloth_cli.commands import studio as cli

pytestmark = pytest.mark.skipif(os.name != "posix", reason = "tsidp requires POSIX file permissions")

ORIGIN = "https://studio.example.ts.net"
ISSUER = "https://idp.example.ts.net"
OWNER = "userid:234"
AUTH = "/api/auth"
OIDC = AUTH + "/tsidp"


def routes(name):
    path = Path(__file__).resolve().parents[1] / "routes" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_tsidp_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.router


@pytest.fixture(scope = "module", autouse = True)
def oidc_jwt():
    # Local-password startup intentionally imports PyJWT without asymmetric
    # algorithms. Mirror an IdP boot even if a local-auth test ran first.
    if jwt.algorithms.has_crypto:
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        for name in list(sys.modules):
            if name == "jwt" or name.startswith("jwt."):
                patch.delitem(sys.modules, name)
        import jwt as oidc

        patch.setattr(sys.modules[__name__], "jwt", oidc)
        patch.setattr(tsidp, "jwt", oidc)
        yield


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(tsidp_routes, "_tickets", {})
    monkeypatch.setattr(tsidp_routes, "_starts", {})
    monkeypatch.setattr(storage, "_admin_created_this_process", False)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    root = tmp_path / "auth"
    root.mkdir(mode = 0o700)
    monkeypatch.setattr(storage, "DB_PATH", root / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", root / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.setattr(storage, "_api_key_pbkdf2_salt_cache", None)
    monkeypatch.setattr(storage, "_credential_encryption_key_cache", None)
    storage._reset_api_key_hash_cache()
    policy.invalidate_account_cache()
    app = FastAPI()
    app.include_router(routes("auth"), prefix = AUTH)
    app.include_router(routes("accounts"), prefix = "/api/accounts")
    with TestClient(app, base_url = ORIGIN) as client:
        yield client
    storage.close_auth_readers()
    storage._reset_api_key_hash_cache()
    policy.invalidate_account_cache()


def config(**changes):
    values = dict(
        version = 1,
        public_origin = ORIGIN,
        issuer = ISSUER,
        owner_subject = OWNER,
        accounts = {},
        client_id = "studio",
        client_secret = "mock-client",
    )
    path = storage.DB_PATH.with_name("tsidp.json")
    path.write_text(json.dumps(values | changes), encoding = "utf-8")
    path.chmod(0o600)
    return path


def mode(client):
    return client.get(AUTH + "/status").json()["tsidp"]


def test_fresh_install_never_seeds_a_password_even_after_config_loss(studio):
    path = config()
    storage.ensure_default_admin()
    assert not storage._BOOTSTRAP_PW_PATH.exists()
    assert mode(studio) == "active"
    path.unlink()
    storage.ensure_default_admin()
    assert mode(studio) == "unavailable"
    assert not storage._BOOTSTRAP_PW_PATH.exists()


class Provider:
    def __init__(self):
        self.claims = {}
        self.signer = rsa.generate_private_key(public_exponent = 65537, key_size = 2048)
        self.jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.signer.public_key()))
        self.jwk.update(kid = "87", alg = "RS256", use = "sig")
        self.metadata = dict(
            issuer = ISSUER,
            authorization_endpoint = ISSUER + "/authorize",
            token_endpoint = ISSUER + "/token",
            jwks_uri = ISSUER + "/.well-known/jwks.json",
        )
        self.exchanges = 0
        self.userinfo = httpx.Response(503)
        self.requests = []

    def respond(self, request):
        assert str(request.url).startswith(ISSUER + "/")
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(200, json = self.metadata)
        if request.url.path == "/.well-known/jwks.json":
            return httpx.Response(200, json = {"keys": [self.jwk]})
        if request.url.path == "/userinfo":
            self.requests.append(
                (request.method, str(request.url), request.headers.get("authorization"))
            )
            return self.userinfo
        assert request.url.path == "/token"
        self.exchanges += 1
        assert (
            request.headers["authorization"]
            == "Basic " + base64.b64encode(b"studio:mock-client").decode()
        )
        form = parse_qs(request.content.decode())
        assert form["code"] == ["mock-code"]
        assert form["redirect_uri"] == [ORIGIN + OIDC + "/callback"]
        verifier = form["code_verifier"][0]
        assert self.query["code_challenge"] == [
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .decode()
            .rstrip("=")
        ]
        now = int(time.time())
        claims = (
            dict(
                iss = ISSUER,
                sub = OWNER,
                aud = ["studio"],
                iat = now,
                exp = now + 60,
                nonce = self.query["nonce"][0],
            )
            | self.claims
        )
        self.token = jwt.encode(claims, self.signer, algorithm = "RS256", headers = {"kid": "87"})
        return httpx.Response(200, json = {"id_token": self.token, "access_token": "ignored"})

    def start(self, client):
        response = post(client, "/start")
        assert response.status_code == 200, response.text
        url = urlsplit(response.json()["authorization_url"])
        assert url.path == "/authorize"
        self.query = parse_qs(url.query)
        assert self.query["scope"] == ["openid"]
        assert self.query["code_challenge_method"] == ["S256"]
        assert self.query["redirect_uri"] == [ORIGIN + OIDC + "/callback"]
        return dict(code = "mock-code", state = self.query["state"][0])

    def login(self, client):
        params = self.start(client)
        redirect = client.get(OIDC + "/callback", params = params, follow_redirects = False)
        assert redirect.headers["location"] == "/login?oidc=complete"
        return post(client, "/complete")


@pytest.fixture
def provider(monkeypatch):
    mock = Provider()
    transport = httpx.MockTransport(mock.respond)

    async def send(self, request):
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    return mock


def post(client, path, **body):
    return client.post(OIDC + path, headers = {"origin": ORIGIN, "X-Studio-TSIDP": "1"}, json = body)


def bearer(token):
    return {"Authorization": "Bearer " + token}


def test_owner_must_prove_identity_and_confirm_before_cutover(studio, provider):
    storage.create_initial_user("unsloth", secrets.token_hex(), secrets.token_hex(32))
    old = storage.get_user_and_secret("unsloth")
    raw, key = storage.create_api_key("unsloth", "before")
    config()
    assert mode(studio) == "pending"
    provider.userinfo = httpx.Response(200, json = dict(sub = OWNER, name = "Before switch"))
    preview = provider.login(studio).json()
    assert "Before switch" not in str(preview)
    with closing(storage.get_connection()) as conn:
        assert not conn.execute(
            "SELECT 1 FROM app_secrets WHERE key LIKE 'tsidp.profile.%'"
        ).fetchone()
    assert preview["legacy_keys"] == [{"name": "before", "key_prefix": key["key_prefix"]}]
    assert storage.get_user_and_secret("unsloth") == old
    assert storage.validate_api_key(raw)
    assert post(studio, "/complete").status_code == 400
    result = post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"])
    assert result.status_code == 200, result.text
    assert mode(studio) == "active"
    token = result.json()
    assert token["account_id"] == "owner"
    assert account(studio, token).json()["tailscale"]["name"] == "Before switch"
    assert studio.get(AUTH + "/account", headers = bearer(token["access_token"])).is_success
    assert (
        post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).status_code == 400
    )
    assert not storage.validate_api_key(raw)
    assert studio.get(AUTH + "/account", headers = bearer(provider.token)).status_code == 401


def refresh(studio, token):
    return studio.post(AUTH + "/refresh", json = {"refresh_token": token["refresh_token"]})


def account(studio, session):
    return studio.get(AUTH + "/account", headers = bearer(session["access_token"]))


def mint(
    studio,
    session,
    access = "full",
):
    response = studio.post(
        AUTH + "/api-keys",
        headers = bearer(session["access_token"]),
        json = {"name": "client", "access": access, "expires_in_days": 1},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_fresh_login_signs_out_only_the_current_device(studio, provider):
    from utils.preauth_body import _session_jwt_valid

    config()
    first = provider.login(studio).json()
    studio.headers["user-agent"] = "Mozilla/5.0 (iPhone) Safari/605.1"
    second = provider.login(studio).json()

    def devices(token):
        response = studio.get(AUTH + "/sessions", headers = bearer(token["access_token"]))
        assert response.status_code == 200
        rows = response.json()["sessions"]
        assert all(row["signed_in_at"] and row["last_used_at"] for row in rows)
        assert any(row["browser"] == "Safari" and row["system"] == "iPhone" for row in rows)
        return {row["id"]: row["current"] for row in rows}

    sessions = devices(first)
    assert sorted(sessions.values()) == [False, True]
    other = next(key for key, current in sessions.items() if not current)
    assert devices(second) == {key: not current for key, current in sessions.items()}
    assert _session_jwt_valid(first["access_token"])
    assert studio.post(AUTH + "/logout", headers = bearer(first["access_token"])).status_code == 204
    assert not _session_jwt_valid(first["access_token"])
    assert account(studio, first).status_code == 401
    assert refresh(studio, first).status_code == 401
    assert devices(second) == {other: True}
    rotated = refresh(studio, second).json()
    assert devices(rotated) == {other: True}
    assert account(studio, rotated).json()["tailscale"]["sub"] == OWNER
    assert _session_jwt_valid(rotated["access_token"])


def test_passwordless_account_and_keys_follow_verified_identity(studio, provider):
    path = config()
    owner = provider.login(studio).json()
    owner_key = mint(studio, owner)
    assert storage.validate_api_key(owner_key["key"]) == "unsloth"
    assert storage.connection_api_keys("unsloth")[0]["id"] == owner_key["api_key"]["id"]
    with pytest.raises(storage.CredentialRotated):
        storage.create_api_key("unsloth", "unverified")
    headers = bearer(owner["access_token"])
    result = studio.post("/api/accounts", headers = headers, json = {"username": "alice"}).json()
    uid = result["account"]["account_id"]
    assert not result["setup_code"]
    assert studio.post(f"/api/accounts/{uid}/setup-code", headers = headers).status_code == 400
    provider.claims = {"sub": "userid:456"}
    config(accounts = {"userid:456": uid})
    session = provider.login(studio).json()
    assert session["account_id"] == uid
    assert account(studio, session).json()["tailscale"] == {"sub": "userid:456"}
    assert account(studio, owner).json()["tailscale"] == {"sub": OWNER}
    assert "tailscale" not in studio.get(AUTH + "/account", headers = bearer(owner_key["key"])).json()
    key = mint(studio, session, "inference")
    listed = studio.get(AUTH + "/api-keys", headers = bearer(session["access_token"]))
    assert [k["id"] for k in listed.json()["api_keys"]] == [key["api_key"]["id"]]
    assert storage.validate_api_key(key["key"]) == "alice"
    assert studio.get(AUTH + "/account", headers = bearer(key["key"])).status_code == 403
    assert (
        studio.delete(AUTH + "/api-keys/" + str(key["api_key"]["id"]), headers = headers).status_code
        == 404
    )
    renewed = refresh(studio, session).json()
    assert account(studio, renewed).is_success
    path.unlink()
    assert not storage.validate_api_key(owner_key["key"])
    assert account(studio, owner).status_code == 401
    config()
    assert not storage.validate_api_key(key["key"])
    assert account(studio, renewed).status_code == 401
    assert refresh(studio, renewed).status_code == 401
    provider.claims = {"sub": "userid:789"}
    config(accounts = {"userid:789": uid})
    replacement = provider.login(studio).json()
    assert account(studio, replacement).json()["tailscale"] == {"sub": "userid:789"}
    assert not storage.validate_api_key(key["key"])
    config(accounts = {"userid:456": uid})
    assert not storage.validate_api_key(key["key"])
    assert account(studio, session).status_code == 401
    assert account(studio, replacement).status_code == 401
    assert storage.validate_api_key(owner_key["key"]) == "unsloth"


def test_cutover_revokes_local_authority_and_blocks_direct_mints(studio, provider, monkeypatch):
    from auth import authentication
    from typer.testing import CliRunner
    from utils import keyless_api_access as keyless

    monkeypatch.setattr(cli, "STUDIO_HOME", storage.DB_PATH.parent.parent)
    secret = storage.create_desktop_secret()
    user = storage.DEFAULT_ADMIN_USERNAME
    password = storage.get_bootstrap_password()
    session = studio.post(AUTH + "/login", json = dict(username = user, password = password)).json()
    rotated = refresh(studio, session).json()
    before = storage.get_or_create_credential_encryption_key()
    for filename in (".desktop_secret", ".colab_notebook_login"):
        storage.DB_PATH.with_name(filename).write_text("fixture", encoding = "utf-8")
    path = config()
    preview = provider.login(studio).json()
    token = post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).json()
    assert account(studio, token).is_success
    monkeypatch.setattr(storage, "_credential_encryption_key_cache", None)
    assert storage.get_or_create_credential_encryption_key() == before
    assert not storage.get_bootstrap_password()
    for filename in (".bootstrap_password", ".desktop_secret", ".colab_notebook_login"):
        assert not storage.DB_PATH.with_name(filename).exists()
    assert account(studio, session).status_code == 401
    assert refresh(studio, session).status_code == 401
    assert refresh(studio, rotated).status_code == 401
    assert studio.post(AUTH + "/desktop-login", json = {"secret": secret}).status_code in (401, 403)
    assert (
        studio.post(AUTH + "/login", json = dict(username = user, password = password)).status_code == 403
    )
    with pytest.raises(ValueError):
        storage.update_password(user, secrets.token_hex())
    with pytest.raises(ValueError):
        storage.create_desktop_secret()
    with pytest.raises(ValueError):
        storage.generate_bootstrap_password()
    with pytest.raises(ValueError):
        authentication.create_refresh_token(user)
    with pytest.raises(HTTPException):
        authentication.create_access_token(user, desktop = True)
    for configured in (True, False):
        if not configured:
            path.unlink()
        scope = dict(
            type = "http",
            method = "GET",
            path = "/v1/models",
            headers = [],
            client = ("127.0.0.1", 1234),
            server = ("127.0.0.1", 8000),
            app = studio.app,
        )
        assert not keyless.asgi_request_is_keyless(scope, ("inference", True))
        for command in ("reset-password", "provision-desktop-auth"):
            result = CliRunner().invoke(cli.studio_app, [command])
            assert result.exit_code != 0 and "Tailscale" in result.output
        assert not storage.validate_desktop_secret(secret)


def callback(client, params):
    response = client.get(OIDC + "/callback", params = params, follow_redirects = False)
    assert response.status_code == 303
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "mock-code" not in response.text
    return response.headers["location"]


@pytest.mark.parametrize(
    "claim",
    [
        {"iss": ISSUER + "/"},
        {"aud": ["studio", "extra"]},
        {"aud": "other"},
        {"azp": "other"},
        {"iat": None},
        {"iat": 9999999999},
        {"exp": 1},
        {"exp": None},
        {"nbf": 9999999999},
        {"sub": None},
        {"nonce": "wrong"},
        {"nonce": None},
        {"act": {"sub": OWNER}},
    ],
)
def test_signed_invalid_claims_fail_before_redemption(studio, provider, claim):
    config()
    provider.claims = claim
    params = provider.start(studio)
    assert callback(studio, params) == "/login?oidc=error"
    assert post(studio, "/complete").status_code == 400
    assert not provider.requests
    assert not storage.is_initialized()


@pytest.mark.parametrize(
    "field", ["issuer", "jwks_uri", "authorization_endpoint", "token_endpoint"]
)
def test_untrusted_discovery_never_receives_a_code(studio, provider, field):
    config()
    provider.metadata[field] = ISSUER + ".invalid/token"
    assert post(studio, "/start").status_code == 400
    assert provider.exchanges == 0


@pytest.mark.parametrize(
    "update", [{"kid": "unknown"}, {"use": "enc"}, {"alg": "HS256"}, {"key_ops": ["encrypt"]}]
)
def test_signing_key_must_match(studio, provider, update):
    config()
    provider.jwk.update(update)
    assert callback(studio, provider.start(studio)) == "/login?oidc=error"


def test_invalid_signature_with_trusted_kid_is_rejected(studio, provider):
    config()
    provider.signer = rsa.generate_private_key(public_exponent = 65537, key_size = 2048)
    assert callback(studio, provider.start(studio)) == "/login?oidc=error"
    assert post(studio, "/complete").status_code == 400
    assert not storage.is_initialized()


def test_state_and_browser_are_both_required_and_consumed_once(studio, provider):
    config()
    for headers in ({}, {"origin": ORIGIN}, {"origin": ISSUER, "X-Studio-TSIDP": "1"}):
        assert studio.post(OIDC + "/start", headers = headers).status_code == 400
        assert storage.login_state().mode == "fresh"
    params = provider.start(studio)
    cookie = studio.cookies.get("__Host-studio-tsidp")
    assert cookie
    with TestClient(studio.app, base_url = ORIGIN) as stranger:
        assert callback(stranger, params) == "/login?oidc=error"
    assert callback(studio, params | {"state": "bad"}) == "/login?oidc=error"
    assert provider.exchanges == 0
    assert callback(studio, params) == "/login?oidc=complete"
    studio.cookies.set("__Host-studio-tsidp", cookie)
    assert callback(studio, params) == "/login?oidc=error"
    assert provider.exchanges == 1
    assert studio.post(OIDC + "/complete").status_code == 400
    assert post(studio, "/complete").is_success
    assert post(studio, "/complete").status_code == 400


def test_old_ticket_fails_closed_after_expiry_or_config_change(studio, provider, monkeypatch):
    from types import SimpleNamespace

    config()
    params = provider.start(studio)
    real = time.monotonic()
    monkeypatch.setattr(tsidp_routes, "time", SimpleNamespace(monotonic = lambda: real + 400))
    assert callback(studio, params) == "/login?oidc=error"
    params = provider.start(studio)
    config(owner_subject = "userid:345")
    assert callback(studio, params) == "/login?oidc=error"
    assert provider.exchanges == 0
    config()
    assert callback(studio, provider.start(studio)) == "/login?oidc=complete"
    config(client_id = "other")
    assert post(studio, "/complete").status_code == 400
    assert not storage.is_initialized()


def test_changes_since_preview_and_failed_transaction_preserve_local_access(studio, provider):
    storage.ensure_default_admin()
    old = storage.get_user_and_secret("unsloth")
    config()
    provider.claims = {"sub": "userid:456", "email": "unsloth", "preferred_username": "unsloth"}
    assert provider.login(studio).status_code == 400
    assert mode(studio) == "pending"
    provider.claims = {}
    preview = provider.login(studio).json()
    storage.create_api_key("unsloth", "added after preview")
    assert (
        post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).status_code == 400
    )
    preview = provider.login(studio).json()
    assert (
        post(studio, "/cutover", confirm = False, preview_id = preview["preview_id"]).status_code == 400
    )
    with closing(storage.get_connection()) as conn:
        conn.execute("""CREATE TRIGGER fail_session BEFORE INSERT ON refresh_tokens
                      BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
    assert (
        post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).status_code == 400
    )
    assert storage.get_user_and_secret("unsloth") == old
    assert storage._BOOTSTRAP_PW_PATH.is_file()
    assert mode(studio) == "pending"


@pytest.mark.parametrize(
    "changes",
    [
        {"owner_subject": "userid:0"},
        {"issuer": "http://idp.example.ts.net"},
        {"public_origin": ORIGIN + "/"},
        {"issuer": ISSUER + "@other.test"},
        {"public_origin": ORIGIN + "#x"},
        {"issuer": ISSUER + ":0"},
        {"accounts": {OWNER: "a" * 32}},
        {"accounts": {"userid:1": "owner"}},
        {"accounts": {"userid:1": "a" * 32, "userid:2": "a" * 32}},
        {"version": True},
        {"unknown": 1},
        {"client_secret": ""},
    ],
)
def test_invalid_file_never_falls_back_to_local_bootstrap(studio, changes):
    config(**changes)
    storage.ensure_default_admin()
    assert mode(studio) == "unavailable"
    assert not storage.is_initialized()


def test_non_private_oversize_duplicate_and_linked_configs_rejected(studio):
    path = config()
    path.chmod(0o644)
    assert mode(studio) == "unavailable"
    path.chmod(0o600)
    original = path.read_text(encoding = "utf-8")
    path.write_text(original[:-1] + ', "version": 1}', encoding = "utf-8")
    assert mode(studio) == "unavailable"
    path.write_text(original + " " * 65536, encoding = "utf-8")
    assert mode(studio) == "unavailable"
    config()
    target = path.rename(path.with_suffix(".other"))
    path.symlink_to(target)
    assert mode(studio) == "unavailable"


@pytest.mark.parametrize("owned", ["desktop_owned", "is_colab"])
def test_unsupported_launchers_cannot_cut_over(studio, provider, owned):
    storage.ensure_default_admin()
    config()
    setattr(studio.app.state, owned, True)
    assert post(studio, "/start").status_code == 400
    assert mode(studio) == "pending"


def test_legacy_and_service_keys_and_mirrors(studio, provider):
    from utils.preauth_body import caller_may_send_large_body

    storage.create_initial_user("unsloth", secrets.token_hex(), secrets.token_hex(32))
    issued = storage.issue_account_setup_code(username = "alice")
    uid = issued["account"]["account_id"]
    legacy, old = storage.create_api_key("unsloth", "legacy")
    service, internal = storage.create_api_key("unsloth", "service", internal = True)
    managed, _ = storage.create_api_key("alice", "managed", access = "inference")
    config(accounts = {"userid:456": uid})
    preview = provider.login(studio).json()
    owner = post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).json()
    assert not storage.validate_api_key(legacy)
    assert not storage.desktop_key_active(old["id"], old["created_at"])
    assert storage.validate_api_key(service) == "unsloth"
    assert not storage.validate_api_key(managed)
    assert not storage.authenticate_account_login("alice", issued["setup_code"])
    assert not storage.list_accounts()[1]["setup_code_pending"]
    assert not any(k["is_active"] for k in storage.list_api_keys("unsloth"))
    assert storage.delete_internal_api_key(internal["id"])
    new = mint(studio, owner, "inference_switch")
    with closing(storage.get_connection()) as conn:
        for user in conn.execute("SELECT * FROM auth_user"):
            assert not user["password_salt"] and user["password_hash"] == "disabled"
            assert not user["account_password_salt"] and not user["account_password_hash"]
            assert not user["must_change_password"] and not user["setup_code_hash"]
            assert not user["setup_code_expires_at"]
        assert (
            conn.execute("SELECT account_id FROM api_keys WHERE id = ?", (old["id"],)).fetchone()[0]
            is None
        )
        for table in ("api_keys", "account_api_keys"):
            row = conn.execute(f"SELECT * FROM {table} WHERE name = 'client'").fetchone()
            assert row["account_id"] == "owner" and row["access"] == "inference_switch"
            assert row["expires_at"] == new["api_key"]["expires_at"]
    provider.claims = {"sub": "userid:456", "aud": "studio", "azp": "studio"}
    user = provider.login(studio).json()
    assert storage.validate_api_key(managed) == "alice"
    own = mint(studio, user)
    assert studio.delete(
        AUTH + "/api-keys/" + str(own["api_key"]["id"]), headers = bearer(user["access_token"])
    ).is_success
    assert not storage.validate_api_key(own["key"])
    scope = {
        "type": "http",
        "headers": [(b"authorization", b"Bearer " + user["access_token"].encode())],
    }
    assert caller_may_send_large_body(scope, "/upload")
    config()
    assert not caller_may_send_large_body(scope, "/upload")
    config(accounts = {"userid:456": uid})
    storage.set_account_active(uid, False)
    assert not storage.validate_api_key(managed)
    assert account(studio, user).status_code == 401
    assert provider.login(studio).status_code == 400


def test_verification_fences_writes_and_restart_preserves_lockout(studio, provider, monkeypatch):
    from auth import authentication
    from studio.backend.auth import storage as cli_storage
    from unsloth_cli import _inference
    import run

    path = config()
    owner = provider.login(studio).json()
    key = mint(studio, owner)
    current = storage.get_user_record("unsloth")["jwt_secret"]
    generation = storage.credential_generation(current)
    assert storage.validate_api_key(key["key"]) == "unsloth"
    local = authentication.create_access_token("unsloth", secret = current)
    assert account(studio, {"access_token": local}).status_code == 401
    monkeypatch.setattr(cli_storage, "DB_PATH", storage.DB_PATH)
    assert _inference._studio_token() is None
    monkeypatch.setattr(cli, "STUDIO_HOME", storage.DB_PATH.parent.parent)
    with pytest.raises(RuntimeError):
        cli._create_api_key_inprocess("cli")
    with pytest.raises(SystemExit):
        run._apply_supplied_password(secrets.token_hex())
    path.unlink()
    storage.close_auth_readers()
    monkeypatch.setattr(storage, "_auth_schema_ready", set())
    storage.DB_PATH.with_name(".desktop_secret").write_text("stale", encoding = "utf-8")
    storage.ensure_default_admin()
    assert not storage.DB_PATH.with_name(".desktop_secret").exists()
    assert mode(studio) == "unavailable"
    assert not storage.validate_api_key(key["key"])
    assert account(studio, owner).status_code == 401
    with pytest.raises(storage.CredentialRotated):
        with storage.credential_generation_guard("unsloth", generation):
            pytest.fail("unbound session allowed to persist new credentials")
    config()
    assert account(studio, owner).is_success
    assert storage.validate_api_key(key["key"]) == "unsloth"
    config(owner_subject = "userid:777")
    assert account(studio, owner).status_code == 401
    assert not storage.validate_api_key(key["key"])
    provider.claims = {"sub": "userid:777"}
    assert provider.login(studio).is_success
    config()
    assert not storage.validate_api_key(key["key"])
    assert account(studio, owner).status_code == 401


def test_supplied_password_rejected_before_reading_stdin(studio, monkeypatch):
    import run
    import typer

    monkeypatch.setattr(cli, "STUDIO_HOME", storage.DB_PATH.parent.parent)
    config()
    storage.ensure_default_admin()
    with pytest.raises(SystemExit):
        run._apply_supplied_password("-")
    with pytest.raises(typer.Exit):
        cli._apply_supplied_password_before_launch("-")
    for apply in (run._apply_supplied_password, cli._apply_supplied_password_before_launch):
        monkeypatch.setenv(cli._password_prompt.SUPPLIED_PASSWORD_ENV, secrets.token_hex())
        apply(None)
        assert cli._password_prompt.SUPPLIED_PASSWORD_ENV not in cli.os.environ


def test_studio_run_refuses_before_startup_even_when_config_is_lost(studio, monkeypatch):
    import typer
    from typer.testing import CliRunner

    monkeypatch.setattr(cli, "STUDIO_HOME", storage.DB_PATH.parent.parent)
    path = config()
    storage.ensure_default_admin()
    path.unlink()
    app = typer.Typer()
    app.command()(cli.run)
    result = CliRunner().invoke(app, ["--model", "mock"])
    assert result.exit_code == 1
    assert "Tailscale sign-in disables automatic API keys" in result.output


def test_confirmation_is_bound_to_preview_in_the_submitting_tab(studio, provider):
    storage.ensure_default_admin()
    config()
    first = provider.login(studio).json()
    storage.create_api_key("unsloth", "added")
    second = provider.login(studio).json()
    assert post(studio, "/cutover", confirm = True, preview_id = first["preview_id"]).status_code == 400
    assert mode(studio) == "pending"
    assert post(studio, "/cutover", confirm = True, preview_id = second["preview_id"]).is_success


def test_key_management_cannot_retire_hidden_service_keys(studio, provider):
    config()
    owner = provider.login(studio).json()
    service, row = storage.create_api_key("unsloth", "workflow", internal = True)
    result = studio.delete(
        AUTH + "/api-keys/" + str(row["id"]), headers = bearer(owner["access_token"])
    )
    assert result.status_code == 404
    assert storage.validate_api_key(service)
    assert storage.delete_internal_api_key(row["id"])


def test_invalid_config_before_cutover_keeps_seeded_login_and_exposure_gate(studio):
    storage.ensure_default_admin()
    key, _ = storage.create_api_key("unsloth", "legacy")
    path = config()
    path.chmod(0o644)
    status = studio.get(AUTH + "/status").json()
    assert status["tsidp"] == "invalid"
    assert status["requires_password_change"]
    assert storage.login_state().local
    assert storage.validate_api_key(key) == "unsloth"
    assert post(studio, "/start").status_code == 400


def test_configuration_outage_does_not_consume_refresh(studio, provider, monkeypatch):
    path = config()
    session = provider.login(studio).json()
    path.unlink()
    assert refresh(studio, session).status_code == 503
    config(owner_subject = "userid:777")
    assert refresh(studio, session).status_code == 401
    config()
    monkeypatch.setattr(storage, "REFRESH_REUSE_GRACE_SECONDS", 0)
    assert refresh(studio, session).is_success


def test_short_clock_skew_does_not_lock_out_the_owner(studio, provider):
    config()
    provider.claims = {"iat": int(time.time()) + 30, "nbf": int(time.time()) + 30}
    assert provider.login(studio).is_success
    provider.claims = {"exp": int(time.time()) - 120}
    assert callback(studio, provider.start(studio)) == "/login?oidc=error"


def test_restart_replaces_the_old_challenge_and_throttles_before_discovery(
    studio, provider, monkeypatch
):
    config()
    monkeypatch.setattr(tsidp_routes, "_STARTS_PER_MINUTE", 2)
    old = provider.start(studio)
    latest = provider.start(studio)
    assert len(tsidp_routes._tickets) == 1
    assert callback(studio, old) == "/login?oidc=error"
    assert post(studio, "/start").status_code == 429
    assert callback(studio, latest) == "/login?oidc=complete"
    assert post(studio, "/complete").is_success


def test_another_clients_full_start_queue_does_not_block_verified_completion(
    studio, provider, monkeypatch
):
    config()
    monkeypatch.setattr(tsidp_routes, "_MAX_TICKETS", 1)
    assert callback(studio, provider.start(studio)) == "/login?oidc=complete"
    with TestClient(studio.app, base_url = ORIGIN) as other:
        provider.start(other)
        assert post(studio, "/complete").is_success


@pytest.mark.parametrize("fault", ["timeout", "redirect", "oversized"])
def test_provider_failure_stops_login_without_leaking_response_data(
    studio, provider, monkeypatch, fault
):
    config()
    params = provider.start(studio)
    calls = []

    async def fail(self, request):
        calls.append(str(request.url))
        if fault == "timeout":
            raise httpx.ReadTimeout("mock diagnostic")
        if fault == "redirect":
            return httpx.Response(307, headers = {"location": ISSUER + "/other"})
        return httpx.Response(200, json = {"id_token": "x" * 131072})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fail)
    assert callback(studio, params) == "/login?oidc=error"
    assert calls == [ISSUER + "/token"]
    assert post(studio, "/complete").status_code == 400


def test_cutover_preview_covers_managed_keys_and_detects_changes(studio, provider):
    storage.create_initial_user("unsloth", secrets.token_hex(), secrets.token_hex(32))
    uid = storage.issue_account_setup_code(username = "alice")["account"]["account_id"]
    storage.create_api_key("alice", "automation")
    config(accounts = {"userid:345": uid})
    preview = provider.login(studio).json()
    assert preview["managed_accounts"][0]["username"] == "alice"
    assert preview["managed_accounts"][0]["mapped"] is True
    assert preview["managed_accounts"][0]["keys"][0]["name"] == "automation"
    storage.create_api_key("alice", "late")
    assert (
        post(studio, "/cutover", confirm = True, preview_id = preview["preview_id"]).status_code == 400
    )
    assert mode(studio) == "pending"


def test_parallel_cutover_confirmations_issue_one_owner_session(studio, provider):
    storage.ensure_default_admin()
    config()
    preview = provider.login(studio).json()
    cookie = studio.cookies.get("__Host-studio-tsidp-complete")

    def confirm(_):
        with TestClient(studio.app, base_url = ORIGIN) as tab:
            tab.cookies.set("__Host-studio-tsidp-complete", cookie)
            return post(tab, "/cutover", confirm = True, preview_id = preview["preview_id"])

    with ThreadPoolExecutor(max_workers = 4) as pool:
        results = list(pool.map(confirm, range(4)))
    assert sorted(r.status_code for r in results) == [200, 400, 400, 400]
    assert account(studio, next(r.json() for r in results if r.is_success)).is_success
    with closing(storage.get_connection()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM refresh_tokens").fetchone()[0] == 1


def test_tailscale_profile_is_separate_from_studio_login(studio, provider):
    config()
    provider.claims.update(node = "mac", tailnet = "example.ts.net")
    provider.metadata["userinfo_endpoint"] = "https://other.example/userinfo"
    profile = dict(
        sub = OWNER,
        name = "Fran",
        username = "fran",
        email = "f@example.org",
        picture = "https://avatars.githubusercontent.com/u/42",
    )
    provider.userinfo = httpx.Response(200, json = dict(profile, role = "user", node = "fake"))
    session = provider.login(studio).json()
    response = account(studio, session)
    assert response.json()["tailscale"] == dict(profile, **provider.claims)
    assert response.json()["username"] == "unsloth"
    assert response.json()["role"] == "owner"
    assert response.headers["cache-control"] == "no-store"
    assert provider.requests == [("GET", ISSUER + "/userinfo", "Bearer ignored")]


@pytest.mark.parametrize(
    "bad",
    [
        httpx.Response(200, json = {"sub": "userid:456", "name": "Someone else"}),
        httpx.Response(
            200, content = b" " * 131072 + json.dumps({"sub": OWNER, "name": "Large"}).encode()
        ),
        httpx.Response(302, headers = {"Location": ISSUER + "/userinfo"}),
        httpx.Response(200, json = {"sub": OWNER, "name": ["bad"], "picture": "https://a:b@host/p"}),
        httpx.Response(503),
    ],
)
def test_profile_retries_missing_fields_without_overwriting(studio, provider, bad):
    config()
    provider.claims.update(node = "original")
    provider.userinfo = bad
    session = provider.login(studio).json()
    assert account(studio, session).json()["tailscale"] == dict(sub = OWNER, node = "original")
    assert len(provider.requests) == 1
    provider.claims.update(node = "later", tailnet = "example.ts.net")
    provider.userinfo = httpx.Response(200, json = dict(sub = OWNER, name = "First"))
    provider.login(studio)
    provider.userinfo = httpx.Response(200, json = dict(sub = OWNER, name = "Last", username = "two"))
    final = provider.login(studio).json()
    assert account(studio, final).json()["tailscale"] == dict(
        sub = OWNER,
        name = "First",
        username = "two",
        node = "original",
        tailnet = "example.ts.net",
    )


def test_parallel_profile_completion_is_atomic(studio, provider):
    config()
    cookies = []
    for name in ("One", "Two"):
        provider.userinfo = httpx.Response(200, json = dict(sub = OWNER, name = name, username = name))
        assert callback(studio, provider.start(studio)) == "/login?oidc=complete"
        cookies.append(studio.cookies.get("__Host-studio-tsidp-complete"))

    def finish(cookie):
        with TestClient(studio.app, base_url = ORIGIN) as tab:
            tab.cookies.set("__Host-studio-tsidp-complete", cookie)
            return post(tab, "/complete").json()

    with ThreadPoolExecutor(max_workers = 2) as pool:
        sessions = list(pool.map(finish, cookies))
    first, second = [account(studio, session).json()["tailscale"] for session in sessions]
    assert first == second
    assert first["name"] == first["username"] in ("One", "Two")


def test_existing_owner_backfills_once_and_reassignment_discards_profile(studio, provider):
    config()
    previous = provider.login(studio).json()
    with closing(storage.get_connection()) as conn, conn:
        # Existing installation from before profile import, with a verified binding.
        conn.execute("DELETE FROM app_secrets WHERE key = 'tsidp.profile.owner'")
    provider.requests.clear()
    provider.userinfo = httpx.Response(
        200,
        json = dict(
            sub = OWNER,
            name = "Original",
            username = "original",
            email = "original@example.org",
            picture = "https://lh3.googleusercontent.com/a/photo",
        ),
    )
    assert provider.login(studio).is_success
    assert provider.login(studio).is_success
    assert len(provider.requests) == 1
    assert account(studio, previous).json()["tailscale"]["name"] == "Original"
    config(owner_subject = "userid:987")
    provider.claims = {"sub": "userid:987"}
    replacement = provider.login(studio).json()
    assert account(studio, replacement).json()["tailscale"] == {"sub": "userid:987"}
    assert account(studio, previous).status_code == 401
