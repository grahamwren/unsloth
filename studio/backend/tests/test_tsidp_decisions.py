# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os

import pytest

from .test_tsidp import studio, provider, config, mint, bearer, oidc_jwt  # noqa: F401
from .test_systemone_selection import (
    store,
    calls,
    TEXT,
    OMNI,
    SETTINGS,
    inference,
    settings,
    systemone,
)  # noqa: F401


@pytest.mark.skipif(os.name != "posix", reason = "tsidp requires POSIX file permissions")
def test_bound_key_decisions(studio, provider, store, calls):
    studio.app.include_router(systemone.router, prefix = "/v1")
    studio.app.include_router(settings.router, prefix = "/api/settings")
    studio.app.get("/v1/models")(inference.openai_list_models)
    config()
    owner = provider.login(studio).json()
    headers = bearer(owner["access_token"])
    assert studio.put(SETTINGS, headers = headers, json = {"enabled_models": [OMNI]}).is_success
    uid = studio.post("/api/accounts", headers = headers, json = {"username": "alice"}).json()[
        "account"
    ]["account_id"]
    provider.claims = {"sub": "userid:456"}
    config(accounts = {"userid:456": uid})
    session = provider.login(studio).json()
    url = "/v1/models?output_modalities=decisions"

    def decide(key, model):
        return studio.post(
            "/v1/systemone",
            headers = key,
            json = {"model": model, "state": "x", "questions": {"ok": {"type": "noul"}}},
        )

    # The switch permission applies to chat only.
    for access in ("inference", "inference_switch"):
        key = bearer(mint(studio, session, access)["key"])
        assert [row["id"] for row in studio.get(url, headers = key).json()["data"]] == ["default"]
        assert decide(key, OMNI).status_code == 403

    key = bearer(mint(studio, session, "full")["key"])
    listing = studio.get(url, headers = key)
    assert listing.status_code == 200
    assert {row["id"] for row in listing.json()["data"]} == {"default", TEXT, OMNI}
    for model in (TEXT, OMNI):
        assert decide(key, model).is_success
    assert calls == [TEXT, OMNI]
    assert studio.put(SETTINGS, headers = key, json = {"enabled_models": []}).status_code == 403
    config()
    assert studio.get(url, headers = key).status_code == 401
    assert decide(key, OMNI).status_code == 401
    assert calls == [TEXT, OMNI]
