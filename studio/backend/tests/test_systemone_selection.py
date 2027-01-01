# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth import authentication
from core.systemone import catalog, laya_runtime
from routes import inference, settings, systemone
from utils import systemone_settings as config
from utils.account_context import OWNER, AccountContext, current_account, run_as

TEXT, OMNI = "d1:2b", "d1-omni:2b"
MANAGED = AccountContext("bob", "bob", via_api_key = True)
SETTINGS = "/api/settings/systemone"


@pytest.fixture
def store(monkeypatch):
    from storage import studio_db

    for env in (config.ENV_DISABLE, config.ENV_MODEL, config.ENV_DEVICE):
        monkeypatch.delenv(env, raising = False)
    values = {config.ENABLED_KEY: True, config.MODEL_KEY: TEXT}

    def read(key, fallback = None):
        return values.get(key, fallback) if current_account().is_owner else fallback

    monkeypatch.setattr(studio_db, "get_app_setting", read)
    monkeypatch.setattr(studio_db, "upsert_app_settings", values.update)
    monkeypatch.setattr(config, "runtime_unavailable_reason", lambda: None)
    monkeypatch.setattr(config, "gpu_available", lambda: False)
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [])
    for name in (TEXT, OMNI):
        checkpoint = catalog.Checkpoint(name, "fixture", None, name, backend = "fastflowlm")
        monkeypatch.setitem(catalog.CHECKPOINTS, name, checkpoint)
    monkeypatch.setattr(laya_runtime, "is_cached", lambda c: True)
    monkeypatch.setattr(laya_runtime, "effective_backend", lambda c: (c.backend, None))
    monkeypatch.setattr(
        laya_runtime,
        "input_modalities",
        lambda c: ["text", "image"] if c.name == OMNI else ["text"],
    )
    monkeypatch.setattr(laya_runtime, "unload", lambda: pytest.fail("sharing must not evict"))
    monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda r: False)
    return values


@pytest.fixture
def client(store):
    app = FastAPI()
    app.include_router(systemone.router, prefix = "/v1")
    app.include_router(settings.router, prefix = "/api/settings")
    app.get("/v1/models")(inference.openai_list_models)
    app.dependency_overrides[authentication.get_current_subject] = lambda: "tester"
    with TestClient(app) as client:
        yield client


def post(
    client,
    model,
    account = MANAGED,
    **extra,
):
    body = {"model": model, "state": "x", "questions": {"ok": {"type": "noul"}}, **extra}
    return run_as(account, client.post, "/v1/systemone", json = body)


def test_owner_can_publish_installed_models_without_changing_default(client, store):
    saved = client.put(SETTINGS, json = {"enabled_models": [TEXT, OMNI]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["enabled_models"] == [TEXT, OMNI]
    assert saved.json()["selectable_models"] == [TEXT, OMNI]
    assert store[config.MODEL_KEY] == TEXT
    assert client.get(SETTINGS).json()["enabled_models"] == [TEXT, OMNI]


@pytest.mark.parametrize("names", [["default"], ["laya-ft:secret"], ["laya-english"], [OMNI, OMNI]])
def test_rejects_aliases_private_or_unsafe_targets_and_duplicates(client, names):
    assert client.put(SETTINGS, json = {"enabled_models": names}).status_code == 400


def test_sharing_requires_owner_and_fresh_settings(client, monkeypatch):
    patch = {"enabled_models": [OMNI], "expected_enabled_models": []}
    assert run_as(MANAGED, client.put, SETTINGS, json = patch).status_code == 403
    assert client.put(SETTINGS, json = patch).status_code == 200
    assert client.put(SETTINGS, json = patch).status_code == 409
    assert run_as(MANAGED, client.get, SETTINGS).json()["enabled_models"] == []
    monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda r: True)
    assert client.put(SETTINGS, json = {"enabled_models": []}).status_code == 403


def listed(client, account = MANAGED):
    result = run_as(account, client.get, "/v1/models?output_modalities=decisions")
    assert result.status_code == 200, result.text
    return {row["id"]: row["architecture"]["input_modalities"] for row in result.json()["data"]}


@pytest.fixture
def calls(monkeypatch):
    decisions = []

    def decide(checkpoint, *args):
        decisions.append(checkpoint.name)
        return {"model": checkpoint.name, "_backend": checkpoint.backend, "truncated": False}

    monkeypatch.setattr(laya_runtime, "decide", decide)
    return decisions


def test_managed_caller_can_discover_and_choose_both_models(client, calls):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    assert listed(client) == {"default": ["text"], TEXT: ["text"], OMNI: ["text", "image"]}
    for name in (OMNI, TEXT, "default"):
        response = post(client, name)
        assert response.status_code == 200, response.text
        assert response.headers["x-unsloth-decision-backend"] == "fastflowlm"
    assert calls == [OMNI, TEXT, TEXT]


@pytest.mark.parametrize("restricted", ["keyless", "never", "unknown"])
def test_restricted_credentials_stay_on_default(client, calls, monkeypatch, restricted):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    if restricted == "keyless":
        monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda r: True)
        account = OWNER
    else:
        account = replace(OWNER, load_policy = restricted, model_switch = True)
    assert listed(client, account) == {"default": ["text"]}
    for model in (OMNI, "laya-ft:private", "unknown"):
        assert post(client, model, account).status_code == 403
    assert post(client, "jev-latest", account).is_success
    assert calls == [TEXT]


def test_beside_only_cannot_choose_a_chat_competing_backend(client, calls):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    account = replace(OWNER, load_policy = "beside_only")
    assert post(client, OMNI, account).is_success
    assert post(client, "laya-english", account).status_code == 403
    assert calls == [OMNI]


def test_legacy_owner_catalog_and_managed_default_only(client, calls):
    assert "laya-english" in listed(client, OWNER)
    assert post(client, "laya-english", OWNER).is_success
    assert listed(client) == {"default": ["text"]}
    assert post(client, OMNI).status_code == 403
    assert post(client, "default").is_success
    assert calls == ["laya-english", TEXT]


def test_sharing_never_limits_the_owners_own_access(client, calls):
    for names in ([OMNI], []):
        assert client.put(SETTINGS, json = {"enabled_models": names}).is_success
        assert "laya-english" in listed(client, OWNER)
        assert post(client, "laya-english", OWNER).is_success


def test_npu_device_lock_still_allows_sharing(client, monkeypatch):
    monkeypatch.setenv(config.ENV_DEVICE, "npu")
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    assert OMNI in listed(client)


def test_revoking_one_grant_does_not_require_other_packages_to_be_installed(client, monkeypatch):
    assert client.put(SETTINGS, json = {"enabled_models": [TEXT, OMNI]}).status_code == 200
    monkeypatch.setattr(laya_runtime, "is_cached", lambda c: False)
    result = client.put(SETTINGS, json = {"enabled_models": [OMNI]})
    assert result.status_code == 200, result.text
    assert result.json()["enabled_models"] == [OMNI]
    assert client.put(SETTINGS, json = {"enabled_models": [TEXT, OMNI]}).status_code == 400


def test_revocation_and_stale_install_fail_closed(client, monkeypatch, calls):
    patch = {"enabled_models": [OMNI]}
    assert client.put(SETTINGS, json = patch).is_success
    monkeypatch.setattr(laya_runtime, "is_cached", lambda c: c.name != OMNI)
    assert client.put(SETTINGS, json = patch).status_code == 400
    assert post(client, OMNI).status_code == 403
    assert OMNI not in listed(client)
    assert client.put(SETTINGS, json = {"enabled_models": []}).is_success
    monkeypatch.setattr(laya_runtime, "is_cached", lambda c: True)
    assert post(client, OMNI).status_code == 403
    assert calls == []


@pytest.mark.parametrize("env,value", [(config.ENV_MODEL, TEXT), (config.ENV_DEVICE, "cpu")])
def test_env_lock_suspends_existing_grants(client, monkeypatch, calls, env, value):
    patch = {"enabled_models": [OMNI]}
    assert client.put(SETTINGS, json = patch).is_success
    monkeypatch.setenv(env, value)
    assert client.put(SETTINGS, json = patch).status_code == 400
    assert OMNI not in listed(client)
    assert post(client, OMNI).status_code == 403
    assert client.get(SETTINGS).json()["enabled_models"] == [OMNI]
    assert client.put(SETTINGS, json = {"enabled_models": []}).is_success
    monkeypatch.delenv(env)
    assert post(client, OMNI).status_code == 403
    assert calls == []


def test_disabled_api_has_no_models_or_inference(client, calls, store):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    store[config.ENABLED_KEY] = False
    assert listed(client) == {}
    assert post(client, OMNI).status_code == 404
    assert calls == []


@pytest.mark.parametrize(
    "media",
    [
        {"audio": ["data:audio/wav;base64,YQ=="]},
        {
            "images": [
                "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            ]
        },
    ],
)
def test_unsupported_media_is_rejected_before_a_transition(client, calls, media):
    assert post(client, TEXT, **media).status_code == 400
    assert calls == []


def test_concurrent_calls_keep_their_own_checkpoint_during_revocation(client, monkeypatch):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success
    entered = threading.Event()
    release = threading.Event()
    transition = threading.Lock()

    def decide(checkpoint, *args):
        # F01 holds this lock across the swap and inference. Queue a default request behind it.
        with transition:
            if checkpoint.name == OMNI:
                entered.set()
                assert release.wait(10)
            return {"model": checkpoint.name, "truncated": False}

    monkeypatch.setattr(laya_runtime, "decide", decide)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(post, client, OMNI)
        try:
            assert entered.wait(10)
            second = pool.submit(post, client, "default")
            assert client.put(SETTINGS, json = {"enabled_models": []}).is_success
            assert post(client, OMNI).status_code == 403
        finally:
            release.set()
        assert first.result().json()["model"] == OMNI
        assert second.result().json()["model"] == TEXT


def test_private_or_removed_entries_never_reach_discovery(client, store, calls):
    store["systemone_enabled_models"] = ["laya-ft:private", "removed", {}, "laya-english"]
    assert listed(client) == {"default": ["text"]}
    assert client.get(SETTINGS).json()["enabled_models"] == []
    for model in ("laya-ft:private", "removed", "laya-english"):
        assert post(client, model).status_code == 403
    assert calls == []


def test_unsupported_runtime_disappears_without_dropping_owner_preference(
    client, monkeypatch, calls
):
    patch = {"enabled_models": [OMNI]}
    assert client.put(SETTINGS, json = patch).is_success
    monkeypatch.setattr(laya_runtime, "effective_backend", lambda c: (None, "no NPU"))
    assert client.post(SETTINGS + "/validate", json = patch).status_code == 400
    assert OMNI not in listed(client)
    assert post(client, OMNI).status_code == 403
    assert calls == []
    assert client.get(SETTINGS).json()["enabled_models"] == [OMNI]


def test_transition_failure_is_returned_without_default_fallback(client, monkeypatch):
    assert client.put(SETTINGS, json = {"enabled_models": [OMNI]}).is_success

    def busy(checkpoint, *args):
        assert checkpoint.name == OMNI
        raise laya_runtime.Unavailable(503, "model_loading", "busy", retry_after = 2)

    monkeypatch.setattr(laya_runtime, "decide", busy)
    response = post(client, OMNI)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert response.json()["detail"]["error_type"] == "model_loading"
