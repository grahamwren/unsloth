# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading

import pytest
from fastapi import HTTPException

from core.inference.gpu_scheduler import Busy, Scheduler


async def until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), 3)


@pytest.mark.anyio
async def test_limits_redaction_cancel_and_timeout():
    queue = Scheduler(limit = 2, per_account = 1)
    started = threading.Event()

    def blocked():
        started.set()
        raise Busy()

    wait = asyncio.create_task(queue.run("video", blocked, account = "private"))
    await until(started.is_set)
    assert queue.snapshot("other") == []
    assert queue.snapshot("private")[0]["kind"] == "video"
    assert "private" not in repr(queue.snapshot("private"))
    with pytest.raises(HTTPException) as full:
        await queue.run("chat", blocked, account = "private")
    assert full.value.status_code == 429 and full.value.headers["Retry-After"]
    other = asyncio.create_task(queue.run("chat", blocked, account = "other"))
    await until(lambda: queue.snapshot("other"))
    with pytest.raises(HTTPException) as global_full:
        await queue.run("chat", blocked, account = "third")
    assert global_full.value.status_code == 429
    for task in (wait, other):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await until(lambda: not queue.snapshot("private") and not queue.snapshot("other"))
    with pytest.raises(HTTPException) as expired:
        await queue.run("video", blocked, timeout = 0.02)
    assert expired.value.status_code == 503


@pytest.mark.anyio
async def test_cancelled_thread_keeps_lease_disjoint_device_progresses():
    queue = Scheduler()
    started, stop = threading.Event(), threading.Event()

    def worker():
        started.set()
        stop.wait(3)

    task = asyncio.create_task(queue.run("video", worker, devices = {1}))
    await until(started.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    ran = threading.Event()
    queued = asyncio.create_task(queue.run("chat", ran.set, devices = {1}))
    try:
        assert await queue.run("image", lambda: 42, devices = {2}) == 42
        assert not ran.is_set()
    finally:
        stop.set()
    await queued
    assert ran.is_set()


@pytest.mark.anyio
@pytest.mark.parametrize("waited, first", [(0, "chat"), (31, "training")])
async def test_fifo_with_bounded_interactive_preference(waited, first):
    now = [0]
    queue = Scheduler(clock = lambda: now[0])
    stop = threading.Event()
    started = threading.Event()
    leader = asyncio.create_task(queue.run("video", lambda: (started.set(), stop.wait(3))))
    await until(started.is_set)
    order = []
    batch = asyncio.create_task(
        queue.run("training", lambda: order.append("training"), background = True)
    )
    await asyncio.sleep(0)
    now[0] = waited
    interactive = asyncio.create_task(queue.run("chat", lambda: order.append("chat")))
    await asyncio.sleep(0)
    stop.set()
    await asyncio.gather(leader, batch, interactive)
    assert order[0] == first


@pytest.mark.anyio
async def test_failed_work_never_replayed():
    queue = Scheduler()
    calls = []

    def fail():
        calls.append(1)
        raise ValueError()

    with pytest.raises(ValueError):
        await queue.run("chat", fail)
    assert calls == [1]
    await queue.run("video", lambda: None)


@pytest.fixture
def arbiter(monkeypatch):
    from core.inference import gpu_arbiter as arb

    monkeypatch.setattr(arb, "_owner", None)
    for attr in ("_residents", "_accounts", "_media_needs", "_media_need_rollback"):
        monkeypatch.setattr(arb, attr, {})
    for attr in ("_owner_account", "_prior_account"):
        monkeypatch.setattr(arb, attr, None)
    monkeypatch.setattr(arb, "other_accounts_active", lambda account: 0)
    for owner in arb._EVICTORS:
        monkeypatch.setitem(arb._EVICTORS, owner, lambda: None)
    return arb


@pytest.mark.anyio
@pytest.mark.parametrize("owner", ["chat", "diffusion", "video"])
async def test_active_resident_drains_before_off_handoff(arbiter, owner):
    arb = arbiter
    incoming = arb.VIDEO if owner == arb.CHAT else arb.CHAT
    arb.acquire_for(owner)
    attempted, registered = threading.Event(), threading.Event()

    def load():
        attempted.set()
        arb.acquire_for_request(incoming, registered.set)

    with arb.generation(owner), arb.generation(owner):
        task = asyncio.create_task(arb.schedule_load(incoming, load, {}))
        await until(attempted.is_set)
        await asyncio.sleep(0.06)
        assert arb.holds(owner) and not registered.is_set()
        assert arb._lock.acquire(blocking = False)
        arb._lock.release()
    await asyncio.wait_for(task, 2)
    assert registered.is_set() and arb.holds(incoming)


def test_fit_only_fences_actual_victim(arbiter, monkeypatch):
    arb = arbiter
    from core.inference import gpu_residency as res

    monkeypatch.setattr(arb, "physical_gpu_ids", lambda ids: frozenset(ids) if ids else None)
    monkeypatch.setattr(res, "foreign_on", lambda *args: 0)
    arb.acquire_for(arb.DIFFUSION, gpu_ids = [0])
    with arb.generation(arb.DIFFUSION):
        arb.acquire_for(arb.VIDEO, policy = "fit", gpu_ids = [1])
        with pytest.raises(Busy):
            arb.acquire_for(arb.CHAT, policy = "fit", gpu_ids = [0], evict_first = True)
        assert set(arb.residents()) == {arb.DIFFUSION, arb.VIDEO}


def test_generation_cannot_slip_into_eviction(arbiter, monkeypatch):
    arb = arbiter
    arb.acquire_for(arb.VIDEO)

    def evict():
        with pytest.raises(HTTPException) as refused:
            with arb.generation(arb.VIDEO):
                pytest.fail("late generation admitted")
        assert refused.value.status_code == 409

    monkeypatch.setitem(arb._EVICTORS, arb.VIDEO, evict)
    arb.acquire_for(arb.CHAT)


def test_shutdown_does_not_release_in_flight_worker():
    queue = Scheduler()
    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(4)

    async def request():
        task = asyncio.create_task(queue.run("export", work, account = "me", cleanup = cleaned.set))
        await until(started.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # asyncio.run cancels all remaining tasks before joining its executor.
        remaining = asyncio.all_tasks() - {asyncio.current_task()}
        for task in remaining:
            task.cancel()
        await asyncio.gather(*remaining, return_exceptions = True)
        await asyncio.sleep(0)
        assert queue.snapshot("me") == [{"kind": "export", "state": "running"}]
        assert not cleaned.is_set()
        release.set()

    asyncio.run(request())
    assert cleaned.is_set() and not queue.snapshot("me")


@pytest.mark.anyio
async def test_busy_handoff_does_not_block_compatible_work():
    queue = Scheduler()
    ready = threading.Event()

    def attempt():
        if not ready.is_set():
            raise Busy()

    pending = asyncio.create_task(queue.run("training", attempt, account = "one"))
    await until(lambda: queue.snapshot("one"))
    await asyncio.wait_for(queue.run("audio", ready.set, account = "two"), 1)
    await pending


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["chat", "audio"])
async def test_actual_route_tracker_keeps_stream_alive_during_media_load(arbiter, kind):
    from routes import inference

    arb = arbiter
    arb.acquire_for(arb.CHAT)
    cancelled, registered, attempted = threading.Event(), threading.Event(), threading.Event()

    def claim():
        attempted.set()
        arb.acquire_for_request(arb.VIDEO, registered.set)

    with inference._TrackedCancel(cancelled, kind = kind):
        pending = asyncio.create_task(arb.schedule_load(arb.VIDEO, claim, {}))
        await until(attempted.is_set)
        await asyncio.sleep(0.06)
        assert not registered.is_set() and not cancelled.is_set()
        assert (await inference.gpu_queue("me"))["jobs"][0]["kind"] == arb.VIDEO
    await asyncio.wait_for(pending, 2)
    assert registered.is_set() and not (await inference.gpu_queue("me"))["jobs"]


@pytest.mark.anyio
async def test_decision_eviction_retries_only_before_registration(arbiter, monkeypatch):
    arb = arbiter
    arb.acquire_for(arb.DECISIONS)
    calls = []

    def evict():
        calls.append("evict")
        if len(calls) == 1:
            raise arb.GpuOwnerBusyError(arb.DECISIONS)

    monkeypatch.setitem(arb._EVICTORS, arb.DECISIONS, evict)
    await arb.schedule_load(
        arb.CHAT, lambda: arb.acquire_for_request(arb.CHAT, lambda: calls.append("load")), {}
    )
    assert calls == ["evict", "evict", "load"]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["training", "image-training"])
async def test_training_waits_for_real_image_slot_and_fences_new_work(arbiter, kind):
    from hub.services.models.account_access import media_generation_slot
    from core.inference.gpu_scheduler import scheduler
    from utils.account_context import current_account_id

    arb = arbiter
    arb.acquire_for(arb.DIFFUSION)
    started = threading.Event()

    def spawn():
        started.set()
        with pytest.raises(HTTPException):
            with media_generation_slot(arb.DIFFUSION):
                pytest.fail("render raced training teardown")
        with pytest.raises(arb.GpuOwnerBusyError):
            arb.acquire_for(arb.DECISIONS, allow_evict = False)
        return "started"

    with media_generation_slot(arb.DIFFUSION):
        task = asyncio.create_task(arb.schedule_training(kind, spawn))
        await until(lambda: scheduler.snapshot(current_account_id()))
        await asyncio.sleep(0.08)
        assert not started.is_set()
    assert await asyncio.wait_for(task, 2) == "started"


@pytest.mark.anyio
async def test_export_and_training_handoff_do_not_overlap(arbiter, monkeypatch):
    from routes import export
    from utils import hardware

    monkeypatch.setattr(hardware, "get_device", lambda: "cuda")
    started, stop, training = threading.Event(), threading.Event(), threading.Event()

    def exporting():
        started.set()
        stop.wait(3)

    job = asyncio.create_task(export._run_export_operation(exporting))
    await until(started.is_set)
    start = asyncio.create_task(arbiter.schedule_training("training", training.set))
    try:
        await asyncio.sleep(0.08)
        assert not training.is_set()
    finally:
        stop.set()
    await asyncio.gather(job, start)
    assert training.is_set()


@pytest.mark.anyio
async def test_cpu_export_bypasses_gpu_queue(arbiter, monkeypatch):
    from routes import export
    from utils import hardware
    from core.inference.gpu_scheduler import scheduler

    monkeypatch.setattr(hardware, "get_device", lambda: "cpu")
    monkeypatch.setattr(scheduler, "run", lambda *args, **kwargs: pytest.fail("GPU queue used"))
    assert await export._run_export_operation(lambda: 42) == 42


def test_executor_backlog_respects_admission_deadline():
    from concurrent.futures import ThreadPoolExecutor
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers = 1))
        queue = Scheduler()
        unblock, called = threading.Event(), threading.Event()
        blocker = loop.run_in_executor(None, unblock.wait, 3)
        try:
            with pytest.raises(HTTPException) as expired:
                await asyncio.wait_for(queue.run("video", called.set, timeout = 0.02), 1)
            assert expired.value.status_code == 503
        finally:
            unblock.set()
            await blocker
        await asyncio.to_thread(lambda: None)
        assert not called.is_set()

    asyncio.run(run())


def test_diffusion_engine_switch_cannot_preempt_render(arbiter, monkeypatch):
    from core.inference import diffusion_engine_router as router
    from types import SimpleNamespace

    arbiter.acquire_for(arbiter.DIFFUSION)
    engine = SimpleNamespace(unload = lambda: pytest.fail("active render unloaded"))
    monkeypatch.setattr(router, "_active_engine_name", router.ENGINE_DIFFUSERS)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: engine)
    with arbiter.generation(arbiter.DIFFUSION), pytest.raises(Busy):
        router._activate(router.ENGINE_SD_CPP, None)


@pytest.mark.anyio
async def test_audio_worker_outliving_cancelled_route_protects_music(arbiter):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from core.inference.orchestrator import InferenceOrchestrator

    arbiter.acquire_for(arbiter.CHAT)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def wait_worker(**kwargs):
        started.set()
        release.wait(3)
        finished.set()
        return False

    backend = SimpleNamespace(
        active_model_name = "music",
        _gen_lock = threading.Lock(),
        _ensure_subprocess_alive = lambda: True,
        _reserve_worker = lambda reason: nullcontext(),
        _wait_worker_idle = wait_worker,
    )
    task = asyncio.create_task(
        asyncio.to_thread(InferenceOrchestrator.generate_audio_response, backend, "")
    )
    await until(started.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        with pytest.raises(Busy):
            arbiter.acquire_for(arbiter.VIDEO)
    finally:
        release.set()
        await until(finished.is_set)
    await until(lambda: not arbiter._running)
    arbiter.acquire_for(arbiter.VIDEO)


@pytest.mark.anyio
async def test_tracker_refusal_returns_reserved_slots(arbiter):
    from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue
    from routes.inference import _TrackedCancel

    arbiter.acquire_for(arbiter.CHAT)
    queue = LlamaAdmissionQueue("drain")
    with arbiter.drain([arbiter.CHAT]):
        for _ in range(2):
            reservation = queue.reserve(capacity = 2, config = LlamaAdmissionConfig())
            with pytest.raises(HTTPException):
                await _TrackedCancel(threading.Event()).admit(reservation)
    assert queue.snapshot().active == 0
    next_chat = queue.reserve(capacity = 2, config = LlamaAdmissionConfig())
    assert next_chat.lease_nowait() is not None
    next_chat.cancel()


def test_npu_tracker_keeps_cancellation_without_gpu_claim(arbiter):
    from routes.inference import _TrackedCancel
    from state import active_generations

    arbiter.acquire_for(arbiter.CHAT)
    with _TrackedCancel(threading.Event(), model = "flm", gpu = False):
        assert active_generations.count() > 0
        arbiter.acquire_for(arbiter.VIDEO)


@pytest.mark.anyio
async def test_export_keeps_inference_independent(arbiter, monkeypatch):
    from routes import export
    from utils import hardware

    monkeypatch.setattr(hardware, "get_device", lambda: "cuda")
    started, release = threading.Event(), threading.Event()
    job = asyncio.create_task(
        export._run_export_operation(lambda: (started.set(), release.wait(4)))
    )
    await until(started.is_set)
    try:
        await asyncio.wait_for(
            arbiter.schedule_load(
                arbiter.CHAT, lambda: None, {"policy": "fit", "need_mib": {1: 128}}
            ),
            1,
        )
    finally:
        release.set()
        await job


@pytest.mark.anyio
async def test_swap_owns_handoff_through_restore(arbiter):
    from core.inference.gpu_scheduler import scheduler
    from core.inference.gpu_residency import image_swap_owns_chat_load_gate

    arbiter.acquire_for(arbiter.CHAT)
    tried, loaded = threading.Event(), threading.Event()

    def video():
        tried.set()
        arbiter.acquire_for_request(arbiter.VIDEO, loaded.set)

    with arbiter.generation(arbiter.CHAT):
        pending = asyncio.create_task(arbiter.schedule_load(arbiter.VIDEO, video, {}))
        await until(tried.is_set)
        await asyncio.sleep(0.08)
        with scheduler.chat_swap():
            token = image_swap_owns_chat_load_gate.set(True)
            try:
                await asyncio.to_thread(arbiter.acquire_for, arbiter.DIFFUSION)
            finally:
                image_swap_owns_chat_load_gate.reset(token)
            await asyncio.sleep(0.15)
            assert not loaded.is_set()
            await asyncio.wait_for(
                arbiter.schedule_load(
                    arbiter.CHAT, lambda: arbiter.acquire_for_request(arbiter.CHAT), {}
                ),
                1,
            )
            assert not loaded.is_set()
    await asyncio.wait_for(pending, 2)
    assert loaded.is_set()


@pytest.mark.anyio
@pytest.mark.parametrize("training", [True, False])
async def test_continuous_chat_cannot_starve_transition(arbiter, training):
    from routes.inference import _TrackedCancel

    arbiter.acquire_for(arbiter.CHAT)
    stop = asyncio.Event()
    ran = threading.Event()

    async def chat(offset):
        await asyncio.sleep(offset)
        while not stop.is_set():
            tracker = _TrackedCancel(threading.Event())
            try:
                await tracker.admit()
            except HTTPException:
                return
            try:
                await asyncio.sleep(0.15)
            finally:
                tracker.__exit__(None, None, None)

    clients = [asyncio.create_task(chat(offset)) for offset in (0, 0.05, 0.1)]
    await asyncio.sleep(0.12)
    try:
        if training:
            start = arbiter.schedule_training("training", ran.set)
        else:
            start = arbiter.schedule_load(
                arbiter.VIDEO, lambda: arbiter.acquire_for_request(arbiter.VIDEO, ran.set), {}
            )
        await asyncio.wait_for(start, 3)
        assert ran.is_set()
    finally:
        stop.set()
        await asyncio.gather(*clients)


@pytest.mark.anyio
async def test_training_can_keep_compatible_chat(arbiter):
    arbiter.acquire_for(arbiter.CHAT)
    with arbiter.generation(arbiter.CHAT):
        await asyncio.wait_for(
            arbiter.schedule_training("training", lambda: None, keep_chat = lambda: True), 1
        )


@pytest.mark.parametrize("policy", ["fit", "off", "priced"])
def test_busy_second_victim_leaves_idle_resident_alive(arbiter, monkeypatch, policy):
    from core.inference import gpu_residency

    monkeypatch.setattr(arbiter, "physical_gpu_ids", lambda ids: frozenset(ids) if ids else None)
    monkeypatch.setattr(gpu_residency, "foreign_on", lambda *args: 0)
    gone = []
    for n, owner in enumerate((arbiter.DIFFUSION, arbiter.VIDEO)):
        monkeypatch.setitem(arbiter._EVICTORS, owner, lambda owner = owner: gone.append(owner))
        arbiter.acquire_for(owner, gpu_ids = [n], policy = "fit")
    placement = dict(policy = policy, evict_first = True)
    if policy == "priced":
        placement = dict(policy = "fit", need_mib = {0: 1000, 1: 1000})
        monkeypatch.setattr(gpu_residency, "can_load_alongside", lambda *a: (False, {}))
        monkeypatch.setattr(
            gpu_residency, "_media_busy", lambda name: (False, name == arbiter.VIDEO)
        )
        monkeypatch.setattr(gpu_residency, "_on_metal", lambda: False)
    with arbiter.generation(arbiter.VIDEO), pytest.raises(Busy):
        arbiter.acquire_for(arbiter.CHAT, **placement)
    assert not gone


@pytest.mark.anyio
async def test_mlx_busy_settlement_rolls_back(arbiter, monkeypatch):
    from core.inference import gpu_residency
    from routes import inference
    from types import SimpleNamespace

    monkeypatch.setattr(gpu_residency, "_on_metal", lambda: True)
    monkeypatch.setattr(gpu_residency, "foreign_on", lambda *args: 0)
    arbiter.acquire_for(arbiter.DIFFUSION)
    calls = []
    backend = SimpleNamespace(
        unload_model = calls.append, _shutdown_subprocess = lambda t: calls.append("stop")
    )
    with arbiter.generation(arbiter.DIFFUSION), pytest.raises(HTTPException) as refused:
        await inference._settle_unpriced_mlx_load(backend, "model", "fit", allow_evict = True)
    assert refused.value.status_code == 409
    assert calls == ["model", "stop"]


@pytest.mark.anyio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_queued_image_training_cancels_without_freeing_models(
    arbiter, monkeypatch, disconnect
):
    from core.training import diffusion_training_service as service
    from routes import training

    monkeypatch.setattr(service, "_llm_training_active", lambda: False)
    backend = service.DiffusionTrainingService()
    backend.reserve()
    freed = threading.Event()
    monkeypatch.setattr(training, "_free_gpu_for_diffusion_training", freed.set)
    arbiter.acquire_for(arbiter.CHAT)
    with arbiter.generation(arbiter.CHAT):
        task = asyncio.create_task(training._launch_diffusion_training(backend, {}))
        await until(lambda: not backend.is_active())
        assert backend.status()["status"] == "queued"
        with backend.gpu_load_admission():
            with pytest.raises(service.TrainingActiveError):
                with backend.dataset_mutation():
                    pytest.fail("dataset changed under queued training")
        if disconnect:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert backend.stop()
            with pytest.raises(RuntimeError, match = "cancelled"):
                await asyncio.wait_for(task, 2)
    assert not freed.is_set()
    backend.reserve()
    backend.unreserve()


@pytest.mark.anyio
async def test_repeated_cancellation_cannot_drop_cleanup():
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers = 1))
    unblock, cleaned = threading.Event(), threading.Event()
    busy = loop.run_in_executor(None, unblock.wait, 3)
    task = asyncio.create_task(Scheduler().run("image-training", lambda: None, cleanup = cleaned.set))
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    unblock.set()
    await busy
    await until(cleaned.is_set)


@pytest.mark.anyio
async def test_engine_switch_retries_after_render_outside_router_lock(arbiter, monkeypatch):
    from types import SimpleNamespace
    from core.inference import diffusion_engine_router as router
    from routes.inference import _run_image_transition

    arbiter.acquire_for(arbiter.DIFFUSION)
    attempted, unloaded = threading.Event(), threading.Event()
    engine = SimpleNamespace(unload = unloaded.set)
    monkeypatch.setattr(router, "_active_engine_name", router.ENGINE_DIFFUSERS)
    monkeypatch.setattr(router, "_fallback_reason", None)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: engine)

    def switch():
        attempted.set()
        return router._activate(router.ENGINE_SD_CPP, None)

    with arbiter.generation(arbiter.DIFFUSION):
        task = asyncio.create_task(_run_image_transition(switch))
        await until(attempted.is_set)
        await asyncio.sleep(0.1)
        assert not task.done() and not unloaded.is_set()
        assert router._transition_lock.acquire(False)
        router._transition_lock.release()
    assert await asyncio.wait_for(task, 2) is engine
    assert unloaded.is_set()


@pytest.mark.anyio
async def test_chat_cannot_take_video_between_accepted_clips(arbiter, monkeypatch):
    from routes import video
    from core.inference.llama_keepwarm import inference_lifecycle_gate

    arbiter.acquire_for(arbiter.VIDEO)
    clips = [object(), object()]
    monkeypatch.setattr(video, "_VIDEO_QUEUE", clips)

    async def load():
        return await arbiter.schedule_load(
            arbiter.CHAT, lambda: arbiter.acquire_for(arbiter.CHAT), {}
        )

    async def gated_load():
        async with inference_lifecycle_gate():
            await load()

    task = asyncio.create_task(gated_load())
    for _ in range(2):
        await asyncio.sleep(0.1)
        assert not task.done()
        with arbiter.generation(arbiter.VIDEO):
            clips.pop()
            await asyncio.sleep(0.1)
            assert arbiter.holds(arbiter.VIDEO)
    await asyncio.wait_for(task, 2)
    assert arbiter.holds(arbiter.CHAT)


@pytest.mark.parametrize("foreign", [False, True])
def test_priced_idle_image_suffices_beside_busy_chat(arbiter, monkeypatch, foreign):
    from core.inference import gpu_residency as res

    arb = arbiter
    monkeypatch.setattr(arb, "physical_gpu_ids", lambda ids: frozenset(ids) if ids else None)
    arb.acquire_for(arb.CHAT, gpu_ids = [0], policy = "fit")
    arb._residents[arb.DIFFUSION] = frozenset([0])
    monkeypatch.setattr(res, "foreign_on", lambda n, a: int(foreign and n == arb.CHAT))
    monkeypatch.setattr(res, "chat_load_in_flight", lambda: False)
    monkeypatch.setattr(res, "chat_growth_unpriced", lambda: False)
    monkeypatch.setattr(res, "_media_busy", lambda n: (False, False))
    monkeypatch.setattr(res, "_media_records", lambda: {arb.DIFFUSION: {0: 8192}})
    monkeypatch.setattr(
        res,
        "can_load_alongside",
        lambda *args: (not arb.holds(arb.DIFFUSION), {"reason": "short", "short_mib": {0: 1024}}),
    )
    with arb.generation(arb.CHAT):
        arb.acquire_for(arb.VIDEO, policy = "fit", need_mib = {0: 2048})
    assert set(arb.residents()) == {arb.CHAT, arb.VIDEO}


@pytest.mark.anyio
async def test_admitted_audio_continues_and_long_chat_allows_new_batches(arbiter, monkeypatch):
    from core.inference.gpu_scheduler import scheduler
    from core.inference.orchestrator import InferenceOrchestrator
    from contextlib import nullcontext
    from types import SimpleNamespace
    from routes.inference import _TrackedCancel

    now = [0.0]
    monkeypatch.setattr(scheduler, "_clock", lambda: now[0])
    arbiter.acquire_for(arbiter.CHAT)
    backend = SimpleNamespace(
        active_model_name = "music",
        _gen_lock = threading.Lock(),
        _ensure_subprocess_alive = lambda: True,
        _reserve_worker = lambda reason: nullcontext(),
        _wait_worker_idle = lambda **kw: False,
    )
    with _TrackedCancel(threading.Event(), kind = "audio"):
        task = asyncio.create_task(
            arbiter.schedule_load(arbiter.VIDEO, lambda: arbiter.acquire_for(arbiter.VIDEO), {})
        )
        try:
            await until(lambda: any(j.waiting_for_chat for j in scheduler._jobs))
            now[0] = 0.8
            assert scheduler.chat_should_yield()
            with pytest.raises(RuntimeError, match = "Cannot start audio"):
                await asyncio.to_thread(InferenceOrchestrator.generate_audio_response, backend, "")
            now[0] = 2.5
            tracker = _TrackedCancel(threading.Event())
            await asyncio.wait_for(tracker.admit(), 1)
            tracker.__exit__(None, None, None)
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions = True)


@pytest.mark.anyio
async def test_monitored_llama_refusal_finishes_monitor(arbiter, monkeypatch):
    from routes import inference
    from types import SimpleNamespace
    from core.inference.api_monitor import ApiMonitor

    monitor = ApiMonitor(max_entries = 3)
    monkeypatch.setattr(inference, "api_monitor", monitor)
    mid = monitor.start(endpoint = "/v1/embeddings", method = "POST", model = "m", prompt = "x")
    arbiter.acquire_for(arbiter.CHAT)
    with arbiter.drain([arbiter.CHAT]), pytest.raises(HTTPException):
        async with inference._monitored_llama_call(
            SimpleNamespace(base_url = "http://x", _api_key = None, _auth_headers = {}),
            "/v1/embeddings",
            request = None,
            monitor_id = mid,
            model = "m",
            kind = "embeddings",
        ):
            pytest.fail("draining model reached")
    assert monitor.active_count() == 0


@pytest.mark.anyio
@pytest.mark.parametrize("render", ["diffusion", "video"])
async def test_queued_chat_releases_lifecycle_for_inference(arbiter, render):
    from core.inference.llama_keepwarm import (
        inference_lifecycle_gate,
        inference_lifecycle_busy,
        LlamaKeepWarmMiddleware,
    )

    served, tried = threading.Event(), threading.Event()
    arbiter.acquire_for(render)

    async def app(scope, receive, send):
        served.set()

    def claim():
        assert inference_lifecycle_busy()
        tried.set()
        arbiter.acquire_for(arbiter.CHAT)

    async def load():
        async with inference_lifecycle_gate():
            await arbiter.schedule_load(arbiter.CHAT, claim, {})
            assert inference_lifecycle_busy()

    with arbiter.generation(render):
        task = asyncio.create_task(load())
        await until(tried.is_set)
        await asyncio.wait_for(
            LlamaKeepWarmMiddleware(app)(
                {"type": "http", "method": "POST", "path": "/v1/chat/completions"}, None, None
            ),
            1,
        )
        assert served.is_set() and not task.done()
    await asyncio.wait_for(task, 2)
    assert not inference_lifecycle_busy()


@pytest.mark.anyio
async def test_placement_cancel_cleanup_survives_second_cancel(arbiter, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers = 1))
    entered, release, cleaned = threading.Event(), threading.Event(), threading.Event()

    def probe(ids):
        entered.set()
        release.wait(3)

    monkeypatch.setattr(arbiter, "physical_gpu_ids", probe)
    task = asyncio.create_task(
        arbiter.schedule_load(arbiter.CHAT, lambda: None, {"policy": "fit"}, cleanup = cleaned.set)
    )
    await until(entered.is_set)
    task.cancel()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await until(cleaned.is_set)


@pytest.mark.anyio
async def test_executor_backlog_does_not_own_lifecycle_gate(arbiter):
    from concurrent.futures import ThreadPoolExecutor
    from core.inference.llama_keepwarm import inference_lifecycle_gate, inference_lifecycle_busy

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers = 1))
    release, entered = threading.Event(), threading.Event()
    blocked = loop.run_in_executor(None, release.wait, 3)

    async def load():
        async with inference_lifecycle_gate():
            entered.set()
            await arbiter.schedule_load(arbiter.CHAT, lambda: None, {})
            assert inference_lifecycle_busy()

    task = asyncio.create_task(load())
    try:
        await until(entered.is_set)
        assert not inference_lifecycle_busy()
    finally:
        release.set()
        await blocked
        await task


@pytest.mark.anyio
async def test_training_reprices_only_after_residency_changes(arbiter):
    arbiter.acquire_for(arbiter.CHAT)
    prices = []
    with arbiter.generation(arbiter.CHAT):
        task = asyncio.create_task(
            arbiter.schedule_training(
                "training", lambda: None, keep_chat = lambda: prices.append(arbiter._owner_epoch)
            )
        )
        await until(lambda: prices)
        await asyncio.sleep(0.2)
        arbiter.acquire_for(arbiter.CHAT, alongside = True)
        await until(lambda: len(set(prices)) == 2)
    await asyncio.wait_for(task, 2)
    assert len(prices) == 2


@pytest.mark.anyio
async def test_image_training_stop_during_teardown_prevents_spawn(arbiter, monkeypatch):
    from core.training import diffusion_training_service as service
    from routes import training

    monkeypatch.setattr(service, "_llm_training_active", lambda: False)
    backend = service.DiffusionTrainingService()
    backend.reserve()
    freeing, resume, spawned = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(
        training, "_free_gpu_for_diffusion_training", lambda: (freeing.set(), resume.wait(3))
    )
    monkeypatch.setattr(backend, "start", lambda config: spawned.set())
    task = asyncio.create_task(training._launch_diffusion_training(backend, {}))
    await until(freeing.is_set)
    try:
        assert backend.is_active()
        assert backend.status()["status"] == "starting"
        assert backend.stop()
    finally:
        resume.set()
    with pytest.raises(RuntimeError, match = "cancelled"):
        await task
    assert not spawned.is_set()
    assert not backend.is_active()


@pytest.mark.anyio
async def test_off_torch_render_fences_engine_only(arbiter, monkeypatch):
    from core.inference import diffusion_engine_router as router
    from hub.services.models.account_access import media_generation_slot
    from types import SimpleNamespace

    unloaded = threading.Event()
    monkeypatch.setattr(router, "_active_engine_name", router.ENGINE_SD_CPP)
    monkeypatch.setattr(router, "_fallback_reason", None)
    engine = SimpleNamespace(unload = unloaded.set)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: engine)
    with media_generation_slot("diffusion"):
        await asyncio.wait_for(arbiter.schedule_training("training", lambda: None), 1)
        arbiter.acquire_for(arbiter.CHAT)
        with pytest.raises(Busy):
            router._activate(router.ENGINE_DIFFUSERS, None)
        assert not unloaded.is_set()
    router._activate(router.ENGINE_DIFFUSERS, None)
    assert unloaded.is_set()


@pytest.mark.anyio
async def test_training_rechecks_speech_when_compatible_chat_leaves_queue(arbiter, monkeypatch):
    from routes import training, training_vram

    arbiter.acquire_for(arbiter.CHAT)
    priced = threading.Event()
    coordinated = []
    monkeypatch.setattr(
        training_vram, "coordinate_models_for_training", lambda keep: coordinated.append("stt")
    )
    monkeypatch.setattr(
        training_vram,
        "free_prompt_upsampler_for_training",
        lambda **kw: pytest.fail("stale decision"),
    )

    def keep_chat():
        priced.set()
        return True

    def start():
        training._coordinate_after_gpu_admission(priced.is_set(), lambda: (False, {}))

    # Hold another victim until the first pricing decision becomes stale.
    with arbiter.drain([arbiter.VIDEO]):
        task = asyncio.create_task(
            arbiter.schedule_training("training", start, keep_chat = keep_chat)
        )
        await until(priced.is_set)
        arbiter.release(arbiter.CHAT)
    await asyncio.wait_for(task, 2)
    assert coordinated == ["stt"]


@pytest.mark.anyio
async def test_cancelled_load_keeps_lifecycle_until_worker_exits(arbiter):
    from core.inference.llama_keepwarm import inference_lifecycle_gate, inference_lifecycle_busy

    entered, release = threading.Event(), threading.Event()

    def claim():
        entered.set()
        release.wait(3)

    async def load():
        async with inference_lifecycle_gate():
            await arbiter.schedule_load(arbiter.CHAT, claim, {})

    task = asyncio.create_task(load())
    await until(entered.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        assert inference_lifecycle_busy()
    finally:
        release.set()
    await until(lambda: not inference_lifecycle_busy())


@pytest.mark.anyio
@pytest.mark.parametrize("training", [True, False])
async def test_aged_writer_drains_replies_longer_than_batch_windows(arbiter, monkeypatch, training):
    from core.inference.gpu_scheduler import scheduler
    from contextlib import ExitStack

    now = [0.0]
    monkeypatch.setattr(scheduler, "_clock", lambda: now[0])
    arbiter.acquire_for(arbiter.CHAT)
    if training:
        work = arbiter.schedule_training("training", lambda: None)
    else:
        work = arbiter.schedule_load(arbiter.VIDEO, lambda: arbiter.acquire_for(arbiter.VIDEO), {})
    with ExitStack() as active:
        active.enter_context(arbiter.generation(arbiter.CHAT))
        task = asyncio.create_task(work)
        await until(lambda: any(j.waiting_for_chat for j in scheduler._jobs))
        # A ten-second reply can bridge every early drain window. Simulate
        # a batch arrival every half second until all old replies finish.
        last_reply = 10
        for tick in range(1, 85):
            now[0] = tick / 2
            if not scheduler.chat_should_yield():
                with arbiter.generation(arbiter.CHAT):
                    last_reply = now[0] + 10
            if now[0] >= last_reply:
                break
    await asyncio.wait_for(task, 2)
    assert 30 < last_reply <= 40
    assert not scheduler.chat_should_yield()


@pytest.mark.anyio
@pytest.mark.parametrize("conflict", ["own", "foreign", "denied"])
async def test_queued_reload_retries_only_generation_conflicts(arbiter, monkeypatch, conflict):
    from routes import inference
    from core.inference.llama_keepwarm import inference_lifecycle_gate

    ready = threading.Event()
    checks = []
    registered = threading.Event()

    def account_check():
        if conflict == "denied":
            raise HTTPException(403, "Access revoked")
        if conflict == "foreign" and not ready.is_set():
            raise arbiter.GpuBusyForAnotherAccountError(arbiter.CHAT, 1).as_http_exception()

    def reload_check(*, cancel):
        assert not cancel
        if conflict == "own" and not ready.is_set():
            raise inference._active_generations_conflict("Reload", 1, [])

    def claim():
        checks.append(1)
        if len(checks) == 1:
            raise Busy()
        inference._recheck_queued_chat_load(reload_check)
        registered.set()

    async def load():
        async with inference_lifecycle_gate():
            await arbiter.schedule_load(arbiter.CHAT, claim, {})

    monkeypatch.setattr(inference.account_access, "require_idle_other_accounts", account_check)
    task = asyncio.create_task(load())
    if conflict == "denied":
        with pytest.raises(HTTPException) as exc:
            await asyncio.wait_for(task, 2)
        assert exc.value.status_code == 403 and not registered.is_set()
        return
    await until(lambda: len(checks) >= 3 or task.done())
    if task.done():
        await task
    assert not registered.is_set()
    ready.set()
    await asyncio.wait_for(task, 2)
    assert registered.is_set()


@pytest.mark.anyio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_passthrough_admission_always_finishes_monitor(arbiter, monkeypatch, disconnect):
    from types import SimpleNamespace
    from routes import inference
    from core.inference.api_monitor import ApiMonitor
    from core.inference.gpu_scheduler import scheduler

    monitor = ApiMonitor(max_entries = 2)
    monkeypatch.setattr(inference, "api_monitor", monitor)
    mid = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "x")
    arbiter.acquire_for(arbiter.CHAT)
    payload = SimpleNamespace(cancel_id = None, session_id = None, model = "m")
    stream = inference._openai_passthrough_stream(
        None, threading.Event(), None, payload, "m", "completion", monitor_id = mid
    )
    if disconnect:
        waiting = threading.Event()
        monkeypatch.setattr(scheduler, "chat_should_yield", lambda: waiting.set() or True)
        task = asyncio.create_task(stream)
        await until(waiting.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with arbiter.drain([arbiter.CHAT]), pytest.raises(HTTPException) as exc:
            await stream
        assert exc.value.status_code == 409
    assert monitor.active_count() == 0
    assert monitor.snapshot()[0]["status"] == ("cancelled" if disconnect else "error")


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["training", "image-training"])
async def test_training_refuses_draining_image_load_without_queueing(arbiter, monkeypatch, kind):
    from types import SimpleNamespace
    from core.inference import media_keepwarm

    arbiter.acquire_for(arbiter.DIFFUSION)
    engine = SimpleNamespace(load_cancelling = lambda: True, loading_repo_ids = lambda: ("org/image",))
    monkeypatch.setitem(media_keepwarm._ENGINES, arbiter.DIFFUSION, lambda: engine)
    with pytest.raises(HTTPException) as refusal:
        await asyncio.wait_for(arbiter.schedule_training(kind, lambda: pytest.fail("spawned")), 1)
    assert refusal.value.status_code == 409


@pytest.mark.anyio
async def test_tagging_serializes_on_cpu_across_accounts_independent_of_gpu():
    queue = Scheduler()
    release = threading.Event()
    started = threading.Event()

    def hold():
        started.set()
        release.wait(5)

    first = asyncio.create_task(queue.run("image-tagging", hold, cpu = True, account = "a"))
    try:
        await until(started.is_set)
        assert queue.snapshot("a") == []
        assert await queue.run("image-tagging", lambda: True, timeout = 1)
        with queue.embedding():
            assert queue.schedule("a")[0]["resource_ids"] == ["cpu"]
        with queue.chat_swap():
            assert await queue.run("chat", lambda: True, timeout = 1)
        assert queue.schedule("b") == []
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(HTTPException) as busy:
            await queue.run("image-tagging", lambda: None, cpu = True, account = "b", timeout = 0.05)
        assert busy.value.status_code == 503
    finally:
        release.set()
    await until(lambda: not queue.schedule(None))
    with queue.chat_swap():
        assert await queue.run("image-tagging", lambda: True, cpu = True, timeout = 1)


@pytest.mark.anyio
async def test_cpu_queue_limits_leave_gpu_capacity():
    queue = Scheduler(limit = 8)
    release = threading.Event()
    jobs = [
        asyncio.create_task(
            queue.run("image-tagging", lambda: release.wait(3), cpu = True, account = str(i // 2))
        )
        for i in range(8)
    ]
    try:
        await until(lambda: len(queue.schedule(None)) == 8)
        assert len(queue.schedule("0")) == 2
        assert sum(row["state"] == "running" for row in queue.schedule(None)) == 1
        with pytest.raises(HTTPException) as full:
            await queue.run("image-tagging", lambda: None, cpu = True, account = "another")
        assert full.value.status_code == 429
        assert await queue.run("diffusion", lambda: True, timeout = 1)
    finally:
        release.set()
        await asyncio.gather(*jobs)


@pytest.mark.anyio
async def test_vision_jobs_share_cpu_and_explain_contention():
    from core.inference import grounded_sam, image_tagging

    queue = Scheduler()
    release = threading.Event()
    started = threading.Event()

    def hold():
        started.set()
        release.wait(10)

    tasks = [
        asyncio.create_task(
            queue.run(
                "image-tagging",
                hold,
                cpu = True,
                model = image_tagging.RAM_PLUS,
                account = "one",
            )
        )
    ]
    try:
        await until(started.is_set)
        for kind, model in [
            (grounded_sam.KIND, grounded_sam.MODEL),
            ("image-tagging", image_tagging.WD_V3),
        ]:
            tasks.append(
                asyncio.create_task(
                    queue.run(
                        kind,
                        lambda: True,
                        cpu = True,
                        model = model,
                        account = "two",
                    )
                )
            )
        await until(lambda: len(queue.schedule(None)) == 3)
        running, *waiting = queue.schedule(None)
        assert running["model_label"] == image_tagging.RAM_PLUS
        assert running["state"] == "running"
        for row in waiting:
            assert row["state"] == "waiting" and row["resource_ids"] == ["cpu"]
            assert row["blocked_by"] == [running["id"]]
        assert await queue.run("chat", lambda: True, timeout = 1)
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert not queue.schedule(None)


@pytest.mark.anyio
async def test_npu_tagging_serializes_independently_of_cpu_and_gpu():
    queue = Scheduler()
    started, release = threading.Event(), threading.Event()

    def hold():
        started.set()
        release.wait(8)

    first = asyncio.create_task(queue.run("image-tagging", hold, npu = True, account = "one"))
    try:
        await until(started.is_set)
        assert queue.snapshot("one") == []
        assert await queue.run("image-tagging", lambda: True, cpu = True, timeout = 1)
        with queue.chat_swap():
            assert await queue.run("chat", lambda: True, timeout = 1)
        with pytest.raises(HTTPException) as error:
            await queue.run("image-tagging", lambda: True, npu = True, account = "two", timeout = 0.05)
        assert error.value.status_code == 503 and "NPU" in error.value.detail
    finally:
        release.set()
        await first
    assert not queue.schedule(None)


@pytest.mark.anyio
async def test_npu_encoder_does_not_inherit_gpu_embedding_batching():
    queue = Scheduler()
    release = threading.Event()
    first = asyncio.create_task(queue.run("embedding", lambda: release.wait(5), npu = True))
    try:
        await until(lambda: any(j["state"] == "running" for j in queue.schedule(None)))
        with pytest.raises(HTTPException) as busy:
            await queue.run("embedding", lambda: True, npu = True, timeout = 0.05)
        assert busy.value.status_code == 503
        assert await queue.run("embedding", lambda: True, timeout = 1)
    finally:
        release.set()
        await first
