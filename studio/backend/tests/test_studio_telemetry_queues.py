# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the queues and model loads report, and that reporting never changes what they do."""

from __future__ import annotations

import ast
import asyncio
import contextvars
import inspect
import sys
import textwrap
import threading
import types

import pytest

if sys.version_info < (3, 10):
    pytest.skip("the OpenTelemetry SDK needs Python 3.10", allow_module_level = True)

import studio_telemetry as telemetry
from core.inference import api_monitor, gpu_arbiter, gpu_scheduler, job_history, model_slots
from core.inference import service_tier
from core.inference.gpu_scheduler import Busy, EmbeddingBusy, Scheduler
from core.inference.image_queue import ImageGenerationQueue, JobCancelled
from core.inference.llama_admission import (
    LlamaAdmissionConfig,
    LlamaAdmissionQueue,
    LlamaAdmissionQueueFull,
)
from fastapi import HTTPException
from telemetry_harness import recording

SECRET = "s3cret-/Users/alice/model.gguf"
WAIT, RUN = "studio.queue.wait.duration", "studio.job.duration"


@pytest.fixture(autouse = True)
def _no_history(monkeypatch):
    monkeypatch.setattr(job_history._writer, "submit", lambda run, slot, *args: slot.release())


@pytest.fixture
def seen(monkeypatch):
    with recording(monkeypatch) as recorded:
        yield recorded
        assert recorded.total("studio.queue.waiting") == 0, "a job never left the queue"
        assert recorded.total("studio.queue.active") == 0, "a job never ended"
        assert SECRET not in recorded.exported_text()


async def until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), 3)


def test_scheduler_reports_contention_and_one_trace_across_queues(seen):
    async def scenario():
        queue = Scheduler()
        started, stop = threading.Event(), threading.Event()
        leader = asyncio.create_task(
            queue.run("video", lambda: (started.set(), stop.wait(3)), devices = {0})
        )
        await until(started.is_set)

        def load():
            # Another queue, entered from the worker thread.
            inner = telemetry.queued("llama", kind = "chat")
            inner.granted()
            inner.finish()
            return 42

        with telemetry.operation("studio.inference", kind = "chat"):
            waiting = asyncio.create_task(
                queue.run("chat", load, devices = {0}, model = SECRET, account = SECRET)
            )
            await until(lambda: seen.total("studio.queue.contention", kind = "chat") == 1)
            assert seen.total("studio.queue.waiting", kind = "chat") == 1
            assert seen.total("studio.queue.active", kind = "video") == 1
            await asyncio.sleep(0.12)  # Polled again, and still one contention.
            stop.set()
            assert await waiting == 42
        await leader
        assert await queue.run("image-tagging", lambda: 1, npu = True) == 1
        assert await queue.run("image-tagging", lambda: 1, cpu = True) == 1
        assert await queue.run("export", lambda: 1, background = True) == 1

    asyncio.run(scenario())
    root = seen.one("studio.inference")
    jobs = {
        (s.attributes["studio.queue"], s.attributes["studio.kind"]): s
        for s in seen.named("studio.job")
    }
    assert set(jobs) == {
        ("gpu", "video"),
        ("gpu", "chat"),
        ("llama", "chat"),
        ("npu", "tagging"),
        ("cpu", "tagging"),
        ("gpu", "export"),
    }
    chat, inner = jobs["gpu", "chat"], jobs["llama", "chat"]
    assert chat.parent.span_id == root.context.span_id
    assert inner.parent.span_id == chat.context.span_id
    assert {s.context.trace_id for s in (root, chat, inner)} == {root.context.trace_id}
    assert jobs["gpu", "video"].context.trace_id != root.context.trace_id
    assert seen.total("studio.queue.contention", kind = "chat", reason = "running") == 1
    assert "studio.device" not in jobs["gpu", "export"].attributes
    (waited,) = [
        value
        for a, value in seen.points(WAIT)
        if (a["studio.queue"], a["studio.kind"]) == ("gpu", "chat")
    ]
    assert waited[1] >= 0.1


def test_scheduler_busy_retries_are_one_wait(seen):
    async def scenario():
        attempts = []

        def work():
            attempts.append(1)
            if len(attempts) < 3:
                raise Busy(chat = True)
            return "done"

        assert await Scheduler().run("image-load", work) == "done"

    asyncio.run(scenario())
    assert seen.total(WAIT, kind = "image", outcome = "ok") == 1
    assert seen.total(RUN, kind = "image", outcome = "ok") == 1
    assert seen.total("studio.queue.contention", reason = "chat_active") == 1
    assert len(seen.named("studio.job")) == len(seen.named("studio.queue.wait")) == 1


@pytest.mark.parametrize(
    "error, outcome, kind",
    [
        (RuntimeError(SECRET), "error", "internal"),
        (MemoryError(SECRET), "error", "out_of_memory"),
        (HTTPException(409, SECRET), "rejected", "conflict"),
    ],
)
def test_scheduler_reports_failures_without_their_text(seen, error, outcome, kind):
    def work():
        raise error

    with pytest.raises(type(error)):
        asyncio.run(Scheduler().run("chat", work))
    span = seen.one("studio.job")
    assert span.attributes["studio.outcome"] == outcome and span.attributes["error.type"] == kind
    assert seen.total(RUN, outcome = outcome) == 1


def test_scheduler_reports_expiry_refusal_and_cancellation(seen):
    async def scenario():
        queue = Scheduler(limit = 1, per_account = 1)
        started, stop = threading.Event(), threading.Event()
        leader = asyncio.create_task(queue.run("video", lambda: (started.set(), stop.wait(3))))
        await until(started.is_set)
        with pytest.raises(HTTPException) as full:
            await queue.run("chat", lambda: None)
        assert full.value.status_code == 429
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        # The thread still has the card, and the gauge says so.
        assert seen.total("studio.queue.active", kind = "video") == 1
        assert seen.total(RUN, kind = "video") == 0
        stop.set()
        await until(lambda: seen.total(RUN, kind = "video", outcome = "cancelled") == 1)

        def busy():
            raise Busy()

        with pytest.raises(HTTPException) as expired:
            await queue.run("chat", busy, timeout = 0.02)
        assert expired.value.status_code == 503
        waiting = asyncio.create_task(queue.run("audio", busy))
        await until(lambda: seen.total("studio.queue.contention", kind = "audio"))
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    asyncio.run(scenario())
    assert seen.total(WAIT, kind = "chat", outcome = "rejected") == 1
    assert seen.total(WAIT, kind = "chat", outcome = "timeout") == 1
    assert seen.total(WAIT, kind = "audio", outcome = "cancelled") == 1
    assert seen.total(RUN, kind = "chat") == 0


def test_every_scheduler_reason_has_a_short_name():
    tree = ast.parse(textwrap.dedent(inspect.getsource(Scheduler._conflict)))
    answers = {
        node.value.elts[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Return) and node.value.elts[0].value is not None
    }
    assert answers == set(gpu_scheduler._REASONS)
    assert set(gpu_scheduler._REASONS.values()) <= telemetry.signals.VALUES["reason"]


def test_embedding_lease_and_chat_swap(seen):
    queue = Scheduler()
    with queue.embedding():
        assert seen.total("studio.queue.active", kind = "embedding") == 1
    with queue.chat_swap():
        with pytest.raises(Busy):
            with queue.chat_swap():
                pass
        with pytest.raises(EmbeddingBusy):
            with queue.embedding():
                pass
    assert seen.total(RUN, kind = "embedding", outcome = "ok") == 1
    assert seen.total(WAIT, kind = "embedding", outcome = "rejected") == 1
    assert seen.total(RUN, kind = "handoff", outcome = "ok") == 1
    assert seen.total(WAIT, kind = "handoff", outcome = "rejected") == 1
    assert {s.attributes["studio.kind"] for s in seen.named("studio.job")} == {"handoff"}


def test_tier_gate(seen):
    async def scenario():
        gate = service_tier.TierGate(limit = 1)
        flex = service_tier.Admission("flex", "flex")

        async def check():
            pass

        held = await gate.acquire(service_tier.AUTO, 1, check = check)
        with pytest.raises(HTTPException):
            await gate.acquire(flex, 1, check = check, timeout = 0.01)
        waiting = asyncio.create_task(gate.acquire(flex, 1, check = check))
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as full:
            await gate.acquire(flex, 1, check = check)
        assert full.value.status_code == 429
        gate.release(held)
        gate.release(await waiting)

    asyncio.run(scenario())
    assert seen.total(WAIT, queue = "embedding", tier = "flex", outcome = "timeout") == 1
    assert seen.total(WAIT, queue = "embedding", tier = "flex", outcome = "rejected") == 1
    assert seen.total(RUN, queue = "embedding", outcome = "ok") == 2


def test_llama_admission(seen):
    async def scenario():
        queue = LlamaAdmissionQueue(SECRET)
        config = LlamaAdmissionConfig(max_queue = 1)
        first = queue.reserve(capacity = 1, config = config)
        waiting = queue.reserve(capacity = 1, config = config)
        assert seen.total("studio.queue.waiting", queue = "llama") == 1
        with pytest.raises(LlamaAdmissionQueueFull):
            queue.reserve(capacity = 1, config = config)
        first.lease_nowait().release()
        lease = await waiting.wait(1)
        gone = queue.reserve(capacity = 1, config = config)
        gone.cancel()
        # Granted, then given up before the lease was picked up.
        late = queue.reserve(capacity = 1, config = config)
        lease.release()
        late.cancel()
        await asyncio.sleep(0)
        assert queue.is_idle()

    asyncio.run(scenario())
    assert seen.total(RUN, queue = "llama", outcome = "ok") == 2
    assert seen.total(WAIT, queue = "llama", outcome = "rejected") == 1
    assert seen.total(WAIT, queue = "llama", outcome = "cancelled") == 2
    assert seen.total("studio.queue.contention", queue = "llama", reason = "slots_busy") == 3


def test_image_queue_keeps_each_requests_trace(seen):
    async def scenario():
        account = types.SimpleNamespace(account_id = SECRET)
        gate = asyncio.Event()

        async def run(job):
            with telemetry.operation("studio.inference", kind = "image"):
                await gate.wait()
            if job.request == "stop":
                raise JobCancelled()
            if job.request == "fail":
                raise RuntimeError(SECRET)
            return []

        queue = ImageGenerationQueue(run)
        jobs = []
        for request in ("first", "fail", "stop", "drop", "clear"):
            # Each HTTP request has its own trace. One worker, started by the first, runs them all.
            with telemetry.operation("studio.mcp.tool", tool = request):
                jobs.append(queue.enqueue(account, request))
        await asyncio.sleep(0)
        assert seen.total("studio.queue.active", queue = "image") == 1
        queue.cancel(SECRET, jobs[3].id)
        queue._jobs.remove(jobs[4])
        queue._jobs.append(jobs[4])
        gate.set()
        await until(lambda: all(j.status not in ("queued", "running") for j in jobs[:4]))
        await queue._worker

    asyncio.run(scenario())
    requests = {s.context.span_id: s for s in seen.named("studio.mcp.tool")}
    queued = {s.context.span_id: s for s in seen.named("studio.job")}
    assert len(requests) == len(queued) == 5
    assert {s.parent.span_id for s in queued.values()} == set(requests)
    for render in seen.named("studio.inference"):
        assert render.parent.span_id in queued
    assert len({s.context.trace_id for s in seen.named("studio.inference")}) == 4
    assert seen.total(RUN, queue = "image", outcome = "ok") == 2
    assert seen.total(RUN, queue = "image", outcome = "error") == 1
    assert seen.total(RUN, queue = "image", outcome = "cancelled") == 1
    assert seen.total(WAIT, queue = "image", outcome = "cancelled") == 1


def test_image_queue_clear_ends_waiting_jobs(seen):
    async def scenario():
        gate = asyncio.Event()

        async def run(job):
            await gate.wait()
            return []

        queue = ImageGenerationQueue(run)
        account = types.SimpleNamespace(account_id = "a")
        for _ in range(2):
            queue.enqueue(account, None)
        await asyncio.sleep(0)
        assert queue.clear("a") == 1
        gate.set()
        await queue._worker

    asyncio.run(scenario())
    assert seen.total(WAIT, queue = "image", outcome = "cancelled") == 1


def test_video_attempts(seen):
    account = types.SimpleNamespace(account_id = "a")
    direct = job_history.VideoAttempt(account)
    assert seen.total("studio.queue.active", queue = "video") == 1
    direct.rendered(None)
    # A clip that the queue refuses is thrown away without an end.
    job_history.VideoAttempt(account, queued = True)
    queued = job_history.VideoAttempt(account, queued = True)
    queued.enqueued()
    queued.trace.granted(final = False)
    queued.trace.returned("running")
    queued.trace.granted(final = False)
    queued.trace.granted()
    assert seen.total(WAIT, queue = "video", outcome = "ok") == 2, "reported before the render ends"
    queued.rendered(SECRET)
    assert seen.total(RUN, queue = "video", outcome = "ok") == 1
    assert seen.total(RUN, queue = "video", outcome = "error") == 1


def test_model_loads(seen):
    with job_history.track("model-load", SECRET):
        with telemetry.operation("studio.model.evict", kind = "diffusion"):
            pass
    with pytest.raises(RuntimeError):
        with job_history.track("image-load", SECRET):
            raise RuntimeError("CUDA out of memory: " + SECRET)
    with pytest.raises(HTTPException):
        with job_history.track("stt-load", SECRET):
            raise HTTPException(409, "Model load cancelled")
    with job_history.track("embedding"):
        pass
    loaded, short, cancelled = seen.named("studio.model.load")
    assert seen.one("studio.model.evict").parent.span_id == loaded.context.span_id
    assert seen.one("studio.model.evict").attributes["studio.kind"] == "image"
    assert dict(loaded.attributes) == {"studio.kind": "chat", "studio.outcome": "ok"}
    assert short.attributes["error.type"] == "out_of_memory"
    assert cancelled.attributes["studio.outcome"] == "cancelled"
    assert seen.total("studio.model.load.duration") == 3


@pytest.mark.parametrize("error, outcome", [(None, "ok"), (SECRET, "error")])
def test_background_media_load_lasts_until_its_thread_ends(seen, error, outcome):
    engine = types.SimpleNamespace(_loading = None, _load_token = 1)

    def run():
        with telemetry.operation("studio.model.evict", kind = "chat"):
            pass
        if error:
            engine._loading = types.SimpleNamespace(error = error)

    with job_history.track("image-load"):
        worker = job_history.media_worker(engine, 1, run)
    assert not seen.named("studio.model.load"), "the request ended, the load did not"
    thread = threading.Thread(target = contextvars.Context().run, args = (worker,))
    thread.start()
    thread.join()
    load = seen.one("studio.model.load")
    assert load.attributes["studio.outcome"] == outcome
    assert seen.one("studio.model.evict").parent.span_id == load.context.span_id


def test_evictions_and_lifecycle(seen, monkeypatch):
    def fail():
        raise RuntimeError(SECRET)

    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.VIDEO, lambda: None)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.DIFFUSION, fail)
    gpu_arbiter.evict_idle(gpu_arbiter.VIDEO, reserved = True)
    with pytest.raises(RuntimeError):
        gpu_arbiter.evict_idle(gpu_arbiter.DIFFUSION, reserved = True)
    monkeypatch.setattr(model_slots, "claim_victim", lambda slot: slot != "busy")
    monkeypatch.setattr(model_slots, "drop", lambda slot, save: slot == "kept")
    assert model_slots.evict_these(["busy", "kept", "gone"]) == ["gone"]
    metric = "studio.model.evict.duration"
    assert seen.total(metric, kind = "video", outcome = "ok") == 1
    assert seen.total(metric, kind = "image", outcome = "error") == 1
    assert seen.total(metric, kind = "chat", outcome = "ok") == 1
    assert seen.total(metric, kind = "chat", outcome = "cancelled") == 1
    api_monitor.api_monitor.record_lifecycle(event = "unload", model = SECRET, reason = "idle")
    assert seen.total("studio.model.lifecycle", event = "unload", reason = "idle") == 1


def test_refused_generation_counts_as_contention(seen, monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "holds", lambda owner: True)
    monkeypatch.setattr(gpu_arbiter, "_draining", {gpu_arbiter.VIDEO})
    with pytest.raises(HTTPException):
        with gpu_arbiter.generation(gpu_arbiter.VIDEO):
            pass
    assert seen.total("studio.queue.contention", kind = "video", reason = "handoff") == 1


def test_queues_work_while_telemetry_is_off():
    assert not telemetry.enabled()

    async def scenario():
        assert await Scheduler().run("chat", lambda: 1) == 1
        with pytest.raises(ValueError):
            await Scheduler().run("chat", lambda: int("x"))

    asyncio.run(scenario())
    with job_history.track("model-load"):
        pass
