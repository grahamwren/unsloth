# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Confidential authorization-code client for the tsidp provider profile."""

import base64
import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass, field
from urllib.parse import urlencode

import anyio
import httpx
import jwt

from tsidp_config import Config


@dataclass(frozen = True, repr = False)
class Challenge:
    state: str = field(default_factory = lambda: secrets.token_urlsafe(32))
    nonce: str = field(default_factory = lambda: secrets.token_urlsafe(32))
    verifier: str = field(default_factory = lambda: secrets.token_urlsafe(48))


async def _json(
    client,
    url,
    *,
    method = "GET",
    **kwargs,
):
    # Do not follow a redirect with a client secret, accept cookies from discovery,
    # decompress unbounded responses, or take endpoint addresses from a token.
    client.cookies.clear()
    async with client.stream(method, url, **kwargs) as response:
        if (
            response.status_code != 200
            or response.headers.get("content-encoding", "identity") != "identity"
        ):
            raise ValueError
        data = bytearray()
        async for part in response.aiter_bytes():
            data.extend(part)
            if len(data) > 128 * 1024:
                raise ValueError
        result = json.loads(data)
        if not isinstance(result, dict) or "error" in result:
            raise ValueError
        return result


def _client():
    return httpx.AsyncClient(
        timeout = 5,
        trust_env = False,
        follow_redirects = False,
        headers = {"Accept-Encoding": "identity"},
    )


async def authorization_url(cfg: Config, challenge: Challenge):
    with anyio.fail_after(10):
        async with _client() as client:
            metadata = await _json(client, cfg.issuer + "/.well-known/openid-configuration")
    # tsidp has fixed paths. Pin all three before disclosing even the PKCE challenge.
    if (
        metadata.get("issuer") != cfg.issuer
        or metadata.get("authorization_endpoint") != cfg.issuer + "/authorize"
        or metadata.get("token_endpoint") != cfg.issuer + "/token"
        or metadata.get("jwks_uri") != cfg.issuer + "/.well-known/jwks.json"
    ):
        raise ValueError
    digest = hashlib.sha256(challenge.verifier.encode()).digest()
    return (
        cfg.issuer
        + "/authorize?"
        + urlencode(
            {
                "response_type": "code",
                "client_id": cfg.client_id,
                "redirect_uri": cfg.callback,
                "scope": "openid",
                "state": challenge.state,
                "nonce": challenge.nonce,
                "code_challenge_method": "S256",
                "code_challenge": base64.urlsafe_b64encode(digest).decode().rstrip("="),
            }
        )
    )


_USERINFO_FIELDS = ("name", "username", "email", "picture")


async def exchange(cfg: Config, challenge: Challenge, code: str, has_userinfo) -> dict[str, str]:
    with anyio.fail_after(15):
        async with _client() as client:
            reply = await _json(
                client,
                cfg.issuer + "/token",
                method = "POST",
                auth = (cfg.client_id, cfg.client_secret),
                data = {
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": cfg.callback,
                    "code_verifier": challenge.verifier,
                },
            )
            token = reply["id_token"]
            header = jwt.get_unverified_header(token)
            kid = header["kid"]
            if (
                not isinstance(kid, str)
                or not kid
                or header.get("alg") != "RS256"
                or "crit" in header
            ):
                raise ValueError
            jwks = await _json(client, cfg.issuer + "/.well-known/jwks.json")
    (key,) = [entry for entry in jwks["keys"] if entry.get("kid") == kid]
    if (
        key["kty"] != "RSA"
        or key.get("use", "sig") != "sig"
        or key.get("alg", "RS256") != "RS256"
        or "d" in key
        or key.get("key_ops", ["verify"]) != ["verify"]
    ):
        raise ValueError
    public_key = jwt.algorithms.RSAAlgorithm.from_jwk(key)
    if public_key.key_size < 2048:
        raise ValueError
    claims = jwt.decode(
        token,
        public_key,
        algorithms = ["RS256"],
        issuer = cfg.issuer,
        audience = cfg.client_id,
        leeway = 60,  # Allow small clock differences between the two tailnet nodes.
        options = {"require": ["exp", "iat", "iss", "aud", "sub", "nonce"]},
    )
    if (
        claims["iss"] != cfg.issuer
        or claims["aud"] not in (cfg.client_id, [cfg.client_id])
        or claims.get("azp", cfg.client_id) != cfg.client_id
        or not hmac.compare_digest(claims["nonce"], challenge.nonce)
        or any(type(claims[k]) is not int for k in ("iat", "exp", "nbf") if k in claims)
        or "act" in claims
    ):
        raise ValueError
    subject = claims["sub"]
    uid = "owner" if subject == cfg.owner_subject else cfg.accounts.get(subject)
    if not uid:
        return {"sub": subject}  # Redemption checks the live mapping.
    profile = {"sub": subject, **_fields(claims, ("node", "tailnet"))}
    access = reply.get("access_token")
    if isinstance(access, str) and re.fullmatch(r"[A-Za-z0-9._~+/-]{1,8192}={0,2}", access):
        try:
            if await anyio.to_thread.run_sync(
                has_userinfo, uid, cfg.binding(uid), _USERINFO_FIELDS
            ):
                return profile
            with anyio.fail_after(5):
                async with _client() as client:
                    info = await _json(
                        client,
                        cfg.issuer + "/userinfo",
                        headers = {"Authorization": "Bearer " + access},
                    )
            if info.get("sub") == subject:
                profile.update(_fields(info, _USERINFO_FIELDS))
        except Exception:
            # Optional enrichment. Provider errors may contain credentials or personal data.
            pass
    return profile


def _fields(source, keys):
    result = {}
    for key in keys:
        value = source.get(key)
        if not isinstance(value, str) or not value.isprintable():
            continue
        value = value.strip()
        if not value or len(value) > (2048 if key == "picture" else 320):
            continue
        if key == "picture" and not re.fullmatch(r"https://[a-zA-Z0-9.-]+/[^\\\s#]*", value):
            continue
        result[key] = value
    return result
