# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.inference import job_history
from core.inference.gpu_scheduler import Busy, Scheduler
from routes import inference
from .test_inference_schedule import ALICE, PATH, client_for
from utils.account_context import OWNER, arun_as, as_api_caller

HISTORY = PATH + "/history"


def test_authentication_required():
    app = FastAPI()
    app.include_router(inference.studio_router, prefix = "/api/inference")
    with TestClient(app) as client:
        assert client.get(HISTORY).status_code in (401, 403)


@pytest.mark.anyio
async def test_retry_failure_cancellation_and_account_visibility():
    queue = Scheduler()
    attempts = 0

    def work():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise Busy()
        return 42

    assert await arun_as(ALICE, queue.run("video", work)) == 42
    with pytest.raises(MemoryError):
        with queue.embedding():
            raise MemoryError("/private/secret")
    with pytest.raises(asyncio.CancelledError):
        await arun_as(ALICE, queue.run("chat", cancel))

    with client_for(ALICE) as user, client_for(OWNER) as owner, client_for(as_api_caller(ALICE)) as api:
        response = user.get(HISTORY)
        assert response.headers["cache-control"] == "private, no-store"
        rows = response.json()["jobs"]
        assert [row["state"] for row in rows] == ["cancelled", "completed"]
        assert all(row["duration_s"] >= 0 and row["ended_at"] > 0 for row in rows)
        assert api.get(HISTORY + "?limit=1").json()["jobs"] == rows[:1]
        assert user.get(HISTORY + "?failed_only=true").json()["jobs"] == []
        assert user.get(HISTORY + "?limit=0").status_code == 422
        assert user.get(HISTORY + "?failed_only=true&limit=250").status_code == 200
        assert user.get(HISTORY + "?limit=251").status_code == 422
        failures = owner.get(HISTORY).json()["jobs"]
        assert len(failures) == 1 and "memory" in failures[0]["reason"]
        assert "secret" not in repr(failures)


def cancel():
    raise asyncio.CancelledError()


@pytest.mark.anyio
async def test_chat_load_failure_after_nested_lease(monkeypatch):
    async def load(*args, **kwargs):
        await Scheduler().run("chat", lambda: True)
        raise HTTPException(500, {"code": "managed_engine_load_failed", "log_path": "/private/secret"})

    monkeypatch.setattr(inference, "load_model_gated", load)
    monkeypatch.setattr(inference, "_resolve_trained_run_request", lambda request: False)
    with pytest.raises(HTTPException):
        await inference.load_model(inference.LoadRequest(model_path = "/private/secret.gguf"), None, "owner")
    rows = await job_history.recent(False, 50)
    assert len(rows) == 1 and rows[0]["kind"] == "model-load"
    assert rows[0]["state"] == "failed" and "engine" in rows[0]["reason"]
    assert "secret" not in repr(rows)


@pytest.mark.anyio
async def test_media_worker_owns_terminal_result(monkeypatch):
    engine = SimpleNamespace(_load_token = 1, _loading = SimpleNamespace(error = None))
    workers = []

    async def load(*args, **kwargs):
        def fail():
            engine._loading.error = "out of memory /private/secret hf_token"

        workers.append(job_history.media_worker(engine, 1, fail))
        return {}

    monkeypatch.setattr(inference, "load_diffusion_model_gated", load)
    monkeypatch.setattr(inference.account_access, "model_allowed", lambda repo: True)
    monkeypatch.setattr(inference.account_access, "repo_is_public", lambda repo, offline: offline)
    request = inference.DiffusionLoadRequest(model_path = "unsloth/public")
    await arun_as(ALICE, inference.load_diffusion_model(request, "alice", False))
    assert await arun_as(ALICE, job_history.recent(False, 50)) == []
    await asyncio.to_thread(workers.pop())
    rows = await arun_as(ALICE, job_history.recent(True, 50))
    assert len(rows) == 1 and rows[0]["label"] == "unsloth/public"
    assert "memory" in rows[0]["reason"] and "secret" not in repr(rows)
    assert await job_history.recent(False, 50) == []


@pytest.mark.anyio
async def test_retention_reserves_failures_and_storage_errors_do_not_break_work(monkeypatch):
    monkeypatch.setattr(job_history, "_KEEP", 2)
    queue = Scheduler()
    for _ in range(3):
        with pytest.raises(RuntimeError):
            with queue.embedding():
                raise RuntimeError("private")
    for _ in range(4):
        with queue.embedding():
            pass
    rows = await job_history.recent(False, 50)
    assert [row["state"] for row in rows] == ["completed", "completed", "failed", "failed"]
    assert len(await job_history.recent(True, 1)) == 1
    monkeypatch.setattr(job_history, "_write", lambda *args: 1 / 0)
    assert await queue.run("chat", lambda: 1) == 1
    assert await job_history.recent(False, 50) == rows


@pytest.mark.anyio
async def test_recheck_label_access_and_never_store_private_references(monkeypatch):
    from storage.studio_db import connection

    monkeypatch.setattr(inference.account_access, "model_allowed", lambda repo: True)
    monkeypatch.setattr(inference.account_access, "repo_is_public", lambda repo, offline: repo == "org/public")
    for model in ("org/public", "org/private", "/private/secret", "https://host?token=secret"):
        with job_history.track("model-load", model):
            pass
    assert [row.get("label") for row in await job_history.recent(False, 50)] == [
        None, None, None, "org/public",
    ]
    monkeypatch.setattr(inference.account_access, "model_allowed", lambda repo: False)
    assert all("label" not in row for row in await job_history.recent(False, 50))
    with connection() as db:
        assert [row[0] for row in db.execute(
            "SELECT label FROM schedule_history WHERE label IS NOT NULL"
        )] == ["org/public"]


@pytest.mark.anyio
async def test_superseded_media_worker_never_inherits_the_new_load_error():
    engine = SimpleNamespace(_load_token = 1, _loading = None)
    with job_history.track("video-load"):
        worker = job_history.media_worker(engine, 1, lambda: None)
    engine._load_token = 2
    engine._loading = SimpleNamespace(error = "a later load failed")
    worker()
    with job_history.track("image-load"):
        engine._loading = None
        job_history.media_worker(engine, 2, lambda: None)()
    rows = await job_history.recent(False, 50)
    assert [(row["kind"], row["state"]) for row in rows] == [
        ("image-load", "completed"), ("video-load", "cancelled"),
    ]


@pytest.mark.anyio
async def test_image_queue_uses_job_account_and_clear_records_cancellation():
    from core.inference.image_queue import ImageGenerationQueue

    async def runner(job):
        raise RuntimeError("private prompt")

    queue = ImageGenerationQueue(runner)
    queue.enqueue(ALICE, object())
    queue.enqueue(OWNER, object())
    queue.clear(OWNER.account_id)
    await queue._worker
    mine = await job_history.recent(False, 50)
    theirs = await arun_as(ALICE, job_history.recent(False, 50))
    assert [row["state"] for row in mine] == ["cancelled"]
    assert [row["state"] for row in theirs] == ["failed"]
    assert "private prompt" not in repr(theirs)


@pytest.mark.anyio
async def test_only_unsuccessful_training_admissions_are_recorded():
    queue = Scheduler()
    await queue.run("training", lambda: True)
    await queue.run("training", lambda: False)
    with pytest.raises(RuntimeError):
        await queue.run("image-training", lambda: None, check = reject_training)
    rows = await job_history.recent(False, 50)
    assert [row["state"] for row in rows] == ["cancelled", "failed"]


def reject_training():
    raise RuntimeError("Diffusion training start cancelled")


@pytest.mark.anyio
async def test_explicit_scheduler_owner_never_falls_back_to_dispatcher(monkeypatch):
    from auth import storage

    monkeypatch.setattr(storage, "get_account_by_id", lambda key: ALICE if key == ALICE.account_id else None)
    queue = Scheduler()
    await queue.run("chat", lambda: True, account = ALICE.account_id)
    await queue.run("chat", lambda: True, account = "deleted")
    assert await job_history.recent(False, 50) == []
    rows = await arun_as(ALICE, job_history.recent(False, 50))
    assert len(rows) == 1 and rows[0]["kind"] == "chat"


@pytest.mark.anyio
async def test_slow_chat_failure_is_recorded_only_after_the_padded_response_starts(monkeypatch):
    release = asyncio.Event()

    async def fail(*args, **kwargs):
        await release.wait()
        raise HTTPException(500, {"code": "out_of_memory", "message": "secret"})

    monkeypatch.setattr(inference, "load_model_gated", fail)
    monkeypatch.setattr(inference, "_TUNNEL_KEEPALIVE_AFTER_S", 0)
    response = await inference.load_model(inference.LoadRequest(model_path = "org/model"), None, "owner")
    assert await job_history.recent(False, 50) == []
    release.set()
    assert [chunk async for chunk in response.body_iterator]
    rows = await job_history.recent(False, 50)
    assert len(rows) == 1 and rows[0]["state"] == "failed"
    assert "memory" in rows[0]["reason"] and "secret" not in repr(rows)
