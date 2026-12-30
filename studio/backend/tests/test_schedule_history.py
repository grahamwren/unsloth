# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.inference import job_history
from core.inference.gpu_scheduler import Busy, Scheduler
from routes import inference
from .test_inference_schedule import (
    ALICE,
    PATH,
    client_for,
    drain_schedule_history as drain_schedule_history,
)
from utils.account_context import OWNER, arun_as, as_api_caller

HISTORY = PATH + "/history"


def test_authentication_required():
    app = FastAPI()
    app.include_router(inference.studio_router, prefix = "/api/inference")
    with TestClient(app) as client:
        assert client.get(HISTORY).status_code in (401, 403)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_gguf_chat_history(monkeypatch, stream, fail):
    from unittest.mock import AsyncMock
    from .llama_backend_double import FakeLlamaCppBackend

    class Backend(FakeLlamaCppBackend):
        model_identifier = "/private/model.gguf"
        context_length = 4096

        def generate_chat_completion(self, **kwargs):
            with job_history.track("chat"):
                yield "private reply"
                if fail:
                    raise RuntimeError("sensitive error /private/model.gguf")
                yield {"type": "metadata", "finish_reason": "stop"}

        def _maybe_recover_from_mtp_crash(self, exc):
            pass

    backend = Backend()
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference, "_maybe_auto_switch_model", AsyncMock())
    client = client_for(ALICE)
    client.app.include_router(inference.router, prefix = "/api/inference")
    with client, client_for(OWNER) as owner:
        response = client.post(
            "/api/inference/chat/completions",
            headers = {"X-Unsloth-Events": "1", "X-Unsloth-Chat-Model": "1"},
            json = {
                "stream": stream,
                "messages": [{"role": "user", "content": "private prompt"}],
            },
        )
        assert response.status_code == (500 if fail and not stream else 200)
        if stream:
            assert "data: [DONE]" in response.text
            assert ('"error"' in response.text) == fail
        if not fail:
            assert "private reply" in response.text
        [row] = client.get(HISTORY).json()["jobs"]
        assert (row["kind"], row["state"]) == ("chat", "failed" if fail else "completed")
        assert bool(row.get("reason")) == fail
        assert "sensitive" not in repr(row) and "private" not in repr(row)
        assert client.get(HISTORY + "?failed_only=true").json()["jobs"] == ([row] if fail else [])
        assert owner.get(HISTORY).json()["jobs"] == []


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

    with (
        client_for(ALICE) as user,
        client_for(OWNER) as owner,
        client_for(as_api_caller(ALICE)) as api,
    ):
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
        raise HTTPException(
            500, {"code": "managed_engine_load_failed", "log_path": "/private/secret"}
        )

    monkeypatch.setattr(inference, "load_model_gated", load)
    monkeypatch.setattr(inference, "_resolve_trained_run_request", lambda request: False)
    with pytest.raises(HTTPException):
        await inference.load_model(
            inference.LoadRequest(model_path = "/private/secret.gguf"), None, "owner"
        )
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
        return inference.DiffusionStatusResponse(loaded = False)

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
    assert [row["state"] for row in await job_history.recent(False, 50)] == ["failed", "failed"]
    for _ in range(4):
        await queue.run("chat", lambda: True)
    rows = await job_history.recent(False, 50)
    assert [row["state"] for row in rows] == ["completed", "completed", "failed", "failed"]
    assert len(await job_history.recent(True, 1)) == 1
    monkeypatch.setattr(job_history, "_write", lambda *args: 1 / 0)
    assert await queue.run("chat", lambda: 1) == 1
    assert await job_history.recent(False, 50) == rows


@pytest.mark.anyio
async def test_recheck_label_access_and_never_store_private_references(monkeypatch):
    from storage.studio_db import connection

    monkeypatch.setattr(
        inference.account_access.policy, "installation_has_managed_accounts", lambda: True
    )

    monkeypatch.setattr(inference.account_access, "model_allowed", lambda repo: True)
    monkeypatch.setattr(
        inference.account_access, "repo_is_public", lambda repo, offline: repo == "org/public"
    )
    for model in ("org/public", "org/private", "/private/secret", "https://host?token=secret"):
        with job_history.track("model-load", model):
            pass
    assert [row.get("label") for row in await job_history.recent(False, 50)] == [
        None,
        None,
        None,
        "org/public",
    ]
    monkeypatch.setattr(inference.account_access, "model_allowed", lambda repo: False)
    assert all("label" not in row for row in await job_history.recent(False, 50))
    with connection() as db:
        assert [
            row[0]
            for row in db.execute("SELECT label FROM schedule_history WHERE label IS NOT NULL")
        ] == ["org/public"]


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
        ("image-load", "completed"),
        ("video-load", "cancelled"),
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

    monkeypatch.setattr(
        storage, "get_account_by_id", lambda key: ALICE if key == ALICE.account_id else None
    )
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
    response = await inference.load_model(
        inference.LoadRequest(model_path = "org/model"), None, "owner"
    )
    assert await job_history.recent(False, 50) == []
    release.set()
    assert [chunk async for chunk in response.body_iterator]
    rows = await job_history.recent(False, 50)
    assert len(rows) == 1 and rows[0]["state"] == "failed"
    assert "memory" in rows[0]["reason"] and "secret" not in repr(rows)


@pytest.mark.anyio
async def test_auto_chat_gpu_loss_is_one_failed_load(monkeypatch):
    from core.inference import npu_backend

    async def load(*args, **kwargs):
        await Scheduler().run("chat", lambda: True)
        raise HTTPException(
            409,
            "An image or video model took the GPU while this model was loading, "
            "so the load was cancelled. /private/secret",
        )

    monkeypatch.setattr(npu_backend, "is_npu_model_path", lambda path: True)
    monkeypatch.setattr(inference, "_load_npu_model", load)
    with pytest.raises(HTTPException):
        await inference._load_model_impl(
            inference.LoadRequest(model_path = "org/model"), None, "owner"
        )
    rows = await job_history.recent(False, 50)
    assert [(row["kind"], row["state"]) for row in rows] == [("model-load", "failed")]
    assert "Unload" in rows[0]["reason"] and "secret" not in repr(rows)
    assert job_history._outcome(HTTPException(409, "Video load was cancelled.")) == (
        "cancelled",
        None,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["image", "video"])
async def test_auto_media_failure_after_gpu_claim(monkeypatch, kind):
    from routes import video

    async def fail(request, allow_network):
        assert allow_network is False
        await Scheduler().run(kind, lambda: True)
        raise HTTPException(500, "out of memory secret")

    monkeypatch.setattr(inference, "_refuse_disabled_nvfp4_checkpoint", fail)
    monkeypatch.setattr(inference.account_access, "require_idle_other_accounts", lambda: None)
    loader = (
        video.load_video_model_gated if kind == "video" else inference.load_diffusion_model_gated
    )
    request = video.VideoLoadRequest if kind == "video" else inference.DiffusionLoadRequest
    with pytest.raises(HTTPException):
        await loader(request(model_path = "org/model"), "owner")
    rows = await job_history.recent(False, 50)
    assert [(row["kind"], row["state"]) for row in rows] == [(kind + "-load", "failed")]
    assert "memory" in rows[0]["reason"] and "secret" not in repr(rows)


@pytest.mark.anyio
async def test_auto_video_load_waits_for_worker(monkeypatch):
    from core.inference import diffusion_device, video
    from routes.video import VideoLoadRequest, load_video_model_gated
    from .test_media_auto_switch import _capture_begin_load

    _capture_begin_load(monkeypatch, "video")
    engine = video.get_video_backend()
    workers = []

    def launch(*args, **kwargs):
        engine._loading = SimpleNamespace(error = "out of memory secret")
        workers.append(job_history.media_worker(engine, engine._load_token, lambda: None))
        return {"loaded": False, "repo_id": None}

    monkeypatch.setattr(engine, "begin_load", launch)
    monkeypatch.setattr(
        diffusion_device, "resolve_diffusion_device_target", lambda: SimpleNamespace(device = "cpu")
    )
    request = VideoLoadRequest(model_path = "unsloth/Wan2.2-GGUF", gguf_filename = "wan-Q4_K_M.gguf")
    await load_video_model_gated(request, "owner")
    assert await job_history.recent(False, 50) == []
    await asyncio.to_thread(workers.pop())
    rows = await job_history.recent(False, 50)
    assert [(row["kind"], row["state"]) for row in rows] == [("video-load", "failed")]
    assert "memory" in rows[0]["reason"] and "secret" not in repr(rows)


@pytest.mark.anyio
async def test_owner_only_labels_exclude_local_files_and_invalid_repos(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "checkpoint").touch()
    monkeypatch.setattr(
        inference.account_access.policy, "installation_has_managed_accounts", lambda: False
    )
    monkeypatch.setattr(inference.account_access, "repo_is_public", lambda *a, **k: False)
    for name in (
        "org/model",
        "local/checkpoint",
        "org/bad..name",
        "local/secret.gguf",
        "/private/file",
    ):
        with job_history.track("model-load", name):
            pass
    rows = await job_history.recent(False, 50)
    assert [r.get("label") for r in rows] == [None, None, None, None, "org/model"]
    monkeypatch.setattr(
        inference.account_access.policy, "installation_has_managed_accounts", lambda: True
    )
    assert all("label" not in r for r in await job_history.recent(False, 50))


@pytest.mark.anyio
async def test_video_encode_tail_and_successor_keep_separate_accounts(monkeypatch):
    from core.inference import video
    from utils.account_context import run_as
    from .test_video_routes import _FakeBackend

    backend = _FakeBackend()
    backend.loaded = True
    monkeypatch.setattr(video, "account_thread", lambda **kw: SimpleNamespace(start = lambda: None))
    run_as(ALICE, backend.begin_generate, prompt = "secret", video_id = "first")
    first = backend._generate_job_token
    assert backend._hand_off_encode(first, backend._active_generate_cancel, 10)
    backend.begin_generate(prompt = "owner", video_id = "second")
    second = backend._generate_job_token
    backend._finish_generate_job(job_token = first, error = "out of memory /secret")
    backend._finish_generate_job(job_token = first, error = "duplicate")
    backend._finish_generate_job(job_token = second, video = {"id": "second"})
    backend._finish_generate_job(job_token = second, error = "duplicate")
    mine = await job_history.recent(False, 50)
    theirs = await arun_as(ALICE, job_history.recent(False, 50))
    assert [(row["kind"], row["state"]) for row in mine] == [("video", "completed")]
    assert [(row["kind"], row["state"]) for row in theirs] == [("video", "failed")]
    assert "memory" in theirs[0]["reason"] and "secret" not in repr(theirs)


@pytest.mark.anyio
async def test_video_queue_failure_and_cancellation_follow_submitter(monkeypatch):
    from routes import video

    def queued(key):
        return video._QueuedVideo(
            id = key,
            account = ALICE,
            subject = "alice",
            hf_token = None,
            body = None,
            reference = None,
            inputs = None,
            seed = None,
            created_at = 1,
            model = "private",
            size = "",
            seconds = "",
            kind = "page",
            prompt = "secret",
        )

    failed, stopped = queued("failed"), queued("stopped")
    monkeypatch.setattr(video, "_VIDEO_QUEUE", [failed, stopped])
    monkeypatch.setattr(video, "_page_outcomes", {})
    await video._settle_failed_queued_video(failed, HTTPException(403, "secret"))
    assert await arun_as(ALICE, video._cancel_queued_or_running(stopped.id))
    rows = await arun_as(ALICE, job_history.recent(False, 50))
    assert [r["state"] for r in rows] == ["cancelled", "failed"]
    assert "secret" not in repr(rows) and "private" not in repr(rows)
    assert await job_history.recent(False, 50) == []


@pytest.mark.anyio
async def test_batch_rider_and_cancelled_leader_settle_once(monkeypatch):
    from core.inference import video, video_batch
    from .test_video_routes import _FakeBackend

    backend = _FakeBackend()
    backend.loaded = True
    monkeypatch.setattr(video, "account_thread", lambda **kw: SimpleNamespace(start = lambda: None))
    backend.begin_generate(prompt = "secret", video_id = "leader")
    rider = video_batch.Rider(
        video_id = "rider",
        account_id = ALICE.account_id,
        account = ALICE,
        prompt = "private",
        negative_prompt = None,
        seed = 1,
        cancel = threading.Event(),
        history = job_history.VideoAttempt(ALICE),
        record_outcome = False,
    )
    backend._forming = SimpleNamespace(riders = [rider])
    with backend._lock:
        backend._publish_leader_stopped_locked()
        backend._settle_rider_locked(rider, video = {"id": "rider"})
        backend._settle_rider_locked(rider, error = "duplicate")
    assert [row["state"] for row in await job_history.recent(False, 50)] == ["cancelled"]
    backend._finish_generate_job(
        job_token = backend._generate_job_token, error = video.VIDEO_CANCELLED_MSG
    )
    mine = await job_history.recent(False, 50)
    theirs = await arun_as(ALICE, job_history.recent(False, 50))
    assert [row["state"] for row in mine] == ["cancelled"]
    assert [row["state"] for row in theirs] == ["completed"]
