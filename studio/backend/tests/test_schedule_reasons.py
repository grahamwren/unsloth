# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from core.inference import gpu_arbiter, gpu_scheduler, llama_admission, llama_cpp, schedule
from state import active_generations
from utils.hardware import hardware


@pytest.fixture
def framework(monkeypatch):
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "backend": "rocm",
            "index_kind": "physical",
            "devices": [
                dict(
                    index = 3,
                    visible_ordinal = 0,
                    name = "AMD Radeon 8060S",
                    memory_total_gb = 96,
                    unified_memory = True,
                    shared_memory_host_backed_gb = 64,
                )
            ],
        },
    )
    inventory = list(schedule._gpus())
    monkeypatch.setattr(schedule, "inventory", lambda *_: inventory)
    monkeypatch.setattr(llama_admission, "_QUEUES", {})
    return inventory


def server(port):
    llama = object.__new__(llama_cpp.LlamaCppBackend)
    llama._process = SimpleNamespace(poll = lambda: None)
    llama._healthy = llama._gpu_offload_active = True
    llama._child_gpu_physical_ids = (3,)
    llama._stdout_lines = ["ROCm0 model buffer size = 8192 MiB", "ROCm0 KV buffer size = 512 MiB"]
    llama._effective_parallel_slots = 2
    llama._port = port
    llama._hf_repo = "org/chat"
    return llama


@pytest.mark.anyio
async def test_parallel_slots_and_waiting_for_the_same_weights(framework, monkeypatch):
    llama, idle = server(12345), server(23456)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama, idle])
    queue = llama_admission.get_llama_admission_queue(llama.base_url)
    with ExitStack() as stack:
        for account in ("alice", "bob", "alice"):
            reservation = queue.reserve(capacity = 2, config = llama_admission.LlamaAdmissionConfig())
            stack.callback(reservation.cancel)
            chat = stack.enter_context(
                active_generations.ActiveGeneration(threading.Event(), account_id = account)
            )
            chat.attach_reservation(reservation, llama)
        full = schedule.snapshot(None, [])
        first, second, waiting = full["jobs"]
        (gpu,) = full["resources"]
        assert gpu["id"] == "gpu:3" and gpu["detail"] == "96 GiB shared"
        active, other = gpu["residents"]
        assert active["id"] == first["model_id"] == second["model_id"] == waiting["model_id"]
        assert active["id"] != other["id"] and active["name"] == first["model_label"] == "org/chat"
        assert active["memory_gib"] == 8.5 and active["slots"] == active["busy_slots"] == 2
        assert other["busy_slots"] == 0 and "shared" in first["reason"].lower()
        assert waiting["blocked_by"] == [first["id"], second["id"]]
        assert "slots" in waiting["reason"] and queue.snapshot().queued == 1
        assert schedule.snapshot(None, [])["jobs"][0]["model_id"] == active["id"]
        private = schedule.snapshot("alice", [])
        assert "residents" not in framework[0]
        assert (
            "residents" not in private["resources"][0] and "_ordinal" not in private["resources"][0]
        )
        for secret in ("org/chat", second["id"], "model_id", "blocked_by", "12345"):
            assert secret not in repr(private)


@pytest.mark.anyio
async def test_kv_fifo_and_pending_grant_are_distinct():
    queue = llama_admission.LlamaAdmissionQueue("private")
    config = llama_admission.LlamaAdmissionConfig()
    with ExitStack() as stack:
        for tokens in (7, 5, 4):
            reservation = queue.reserve(capacity = 2, config = config, tokens = tokens, budget = 10)
            stack.callback(reservation.cancel)
            if tokens == 7:
                first = reservation
            chat = stack.enter_context(active_generations.ActiveGeneration(threading.Event()))
            chat.attach_reservation(reservation, None)
        _, head, tail = active_generations.schedule(None)
        assert "KV" in head["reason"] and "earlier" in tail["reason"]
        first.cancel()
        _, head, tail = active_generations.schedule(None)
        assert "granted" in head["reason"] and head["state"] == "waiting"
        assert queue.snapshot().active == 2


def test_device_conflict_fairness_and_handoff():
    queue = gpu_scheduler.Scheduler(clock = lambda: 10)
    a, b, c = [
        gpu_scheduler._Job("video", name, frozenset({device}), False, 1)
        for name, device in (("alice", 3), ("bob", 3), ("bob", 4))
    ]
    queue._jobs.extend([a, b, c])
    assert "priority" in queue.schedule(None)[1]["reason"]
    assert queue._claim(a) and queue._claim(c)
    first, waiting, _ = queue.schedule(None)
    assert waiting["blocked_by"] == [first["id"]]
    assert "blocked_by" not in queue.schedule("bob")[0]
    a.running = False
    b.waiting_for_chat = True
    b.retry_at = 11
    assert "chat" in queue.schedule(None)[1]["reason"]


def test_idle_diffusion_and_distinct_parallel_models(framework, monkeypatch):
    from core.inference import diffusion

    llama = server(12345)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama])
    state = SimpleNamespace(repo_id = "/private/secret/image", device = "cuda", placed_ordinal = 0)
    monkeypatch.setattr(diffusion, "_diffusion_backend", SimpleNamespace(_state = state))
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"diffusion": None})
    monkeypatch.setattr(gpu_arbiter, "_media_needs", {"diffusion": {3: 4608}})
    (gpu,) = schedule.snapshot(None, [])["resources"]
    chat, image = gpu["residents"]
    assert image["memory_gib"] == 4.5 and "secret" not in repr(gpu)
    assert image["memory_estimated"] is True
    with (
        active_generations.ActiveGeneration(threading.Event()) as active,
        schedule.image_request(),
        schedule.render_slot(),
    ):
        active.attach_reservation(None, llama)
        first, second = schedule.snapshot(None, [])["jobs"]
        assert first["model_id"] == chat["id"] != image["id"] == second["model_id"]
        assert "different" in second["reason"].lower() and second["resource_ids"] == ["gpu:3"]
    monkeypatch.setattr(diffusion, "_diffusion_backend", None)
    assert len(schedule.snapshot(None, [])["resources"][0]["residents"]) == 1


@pytest.mark.anyio
async def test_parked_and_replaced_servers_do_not_claim_parallel_work(framework, monkeypatch):
    llama = server(23456)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama])
    queue = llama_admission.get_llama_admission_queue(llama.base_url)
    reservation = queue.reserve(capacity = 1, config = llama_admission.LlamaAdmissionConfig())
    try:
        with active_generations.ActiveGeneration(threading.Event()) as chat:
            chat.attach_reservation(reservation, llama)
            (before,) = schedule.snapshot(None, [])["jobs"]
            assert reservation.lease_nowait().park()
            (paused,) = schedule.snapshot(None, [])["jobs"]
            assert "released" in paused["reason"] and "model_id" not in paused
            llama._process = SimpleNamespace(poll = lambda: None)
            llama._port += 1
            after = schedule.snapshot(None, [])
            assert after["jobs"][0]["resource_ids"] == []
            assert after["resources"][0]["residents"][0]["id"] != before["model_id"]
    finally:
        reservation.cancel()


def test_npu_chat_decision_and_lock_are_separate(monkeypatch):
    from core.inference import npu_backend
    from core.systemone import laya_runtime

    monkeypatch.setattr(schedule, "inventory", lambda owner, _: [{"id": "npu"}] if owner else [])
    model = SimpleNamespace(hf_repo = "C:\\private\\model", checkpoint = "secret")
    monkeypatch.setattr(npu_backend, "_backend", SimpleNamespace(loaded_model = model))
    agent = SimpleNamespace(
        backend = laya_runtime.FASTFLOWLM, process = SimpleNamespace(poll = lambda: None)
    )
    monkeypatch.setattr(laya_runtime, "_agent", agent)
    with (
        active_generations.ActiveGeneration(threading.Event(), resource_ids = ("npu",)),
        schedule.decision(True),
    ):
        schedule.decision_wait("Waiting for the decision worker lock.")
        waiting = schedule.snapshot(None, [])
        chat, decision = waiting["jobs"]
        assert "lock" in decision["reason"] and "model_id" not in decision
        assert "private" not in repr(waiting) and "secret" not in repr(waiting)
        schedule.decision_executing(True)
        full = schedule.snapshot(None, [])
        first, second = full["resources"][0]["residents"]
        assert chat["model_id"] == first["id"] != second["id"] == full["jobs"][1]["model_id"]
        assert not schedule.snapshot("alice", [])["resources"]


def test_gallery_only_uses_resident_during_render(framework, monkeypatch):
    from core.inference import diffusion, image_queue
    from utils.account_context import OWNER

    engine = SimpleNamespace(_state = SimpleNamespace(repo_id = "org/art", placed_ordinal = 0))
    monkeypatch.setattr(diffusion, "_diffusion_backend", engine)
    queue = image_queue.ImageGenerationQueue(None)
    queue._jobs = [
        image_queue.ImageJob("secret", "owner", OWNER, None, status = "running", started_at = 1),
        image_queue.ImageJob("next", "owner", OWNER, None),
    ]
    with schedule.gallery_request("secret"):
        active, waiting = schedule.snapshot(None, queue.schedule(None))["jobs"]
        assert waiting["blocked_by"] == [active["id"]] and "model_id" not in active
        with schedule.render_slot():
            rendering, waiting = schedule.snapshot(None, queue.schedule(None))["jobs"]
            assert rendering["model_label"] == "org/art" and "model_id" not in waiting
        assert "blocked_by" not in queue.schedule("owner")[1]


def test_split_weights_are_priced_per_physical_card(monkeypatch):
    llama = server(23456)
    llama._child_gpu_physical_ids = (7, 3)
    llama._stdout_lines.append("HIP1 model buffer size = 1024 MiB")
    llama._hf_repo = None
    llama._model_identifier = "/private/secret/model.gguf"
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama])
    monkeypatch.setattr(schedule, "inventory", lambda *_: [{"id": "gpu:3"}, {"id": "gpu:7"}])
    with active_generations.ActiveGeneration(threading.Event()) as chat:
        chat.attach_reservation(None, llama)
        full = schedule.snapshot(None, [])
        small, large = [r["residents"][0] for r in full["resources"]]
        assert small["id"] == large["id"] == full["jobs"][0]["model_id"]
        assert (small["memory_gib"], large["memory_gib"]) == (1, 8.5)
        assert "secret" not in repr(full)


def test_gpu_wide_leases_and_waiting_video_are_selectable_by_resource(framework, monkeypatch):
    from routes import video

    framework.extend(
        [dict(id = "gpu:5", name = "Second", kind = "gpu"), dict(id = "npu", name = "NPU", kind = "npu")]
    )
    queue = gpu_scheduler.Scheduler()
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    queue._jobs.extend(
        gpu_scheduler._Job(kind, "alice", None, False, 1)
        for kind in ("training", "video", "export")
    )
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"video": {5}})
    monkeypatch.setattr(
        video, "video_schedule", lambda account: [schedule.job("clip", 1, "video", 2, 1)]
    )
    for account in (None, "alice"):
        training, load, export, clip = schedule.snapshot(account, [])["jobs"]
        assert training["resource_ids"] == load["resource_ids"] == ["gpu:3", "gpu:5"]
        assert training["gpu_scope"] == load["gpu_scope"] == "any"
        assert not export["resource_ids"] and "gpu_scope" not in export
        assert clip["resource_ids"] == ["gpu:5"] and "model_id" not in clip


@pytest.mark.anyio
@pytest.mark.parametrize("mlx", [True, False])
async def test_standard_chat_tracks_worker_load_and_hides_private_metadata(
    framework, monkeypatch, mlx
):
    from core.inference import orchestrator
    from routes.inference import _TrackedCancel

    framework.append({"id": "gpu:apple", "kind": "gpu", "name": "Apple"})
    process = SimpleNamespace(is_alive = lambda: True)
    name = "/private/secret/model"
    backend = SimpleNamespace(
        _proc = process,
        load_generation = 1,
        active_model_name = name,
        models = {name: {"is_mlx": mlx}},
        _worker_load_settings = (process, {"hf_token": "secret"}),
    )
    monkeypatch.setattr(orchestrator, "_inference_backend", backend)
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"chat": {3}})
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [])
    tracker = _TrackedCancel(threading.Event(), model = "alias/private")
    await tracker.admit(standard = backend)
    try:
        full = schedule.snapshot(None, [])
        (row,) = full["jobs"]
        assert row["resource_ids"] == (["gpu:apple"] if mlx else ["gpu:3"])
        (resident,) = full["resources"][int(mlx)]["residents"]
        assert resident["id"] == row["model_id"]
        assert resident["name"] == ("MLX model" if mlx else "Transformers model")
        assert "secret" not in repr(full) and "alias" not in repr(full)
        private = schedule.snapshot(tracker._active.account_id, [])
        assert private["jobs"][0]["resource_ids"] == row["resource_ids"]
        assert "model_id" not in repr(private) and "residents" not in repr(private)
        backend.load_generation += 1
        replaced = schedule.snapshot(None, [])
        assert "model_id" not in replaced["jobs"][0]
        assert replaced["resources"][int(mlx)]["residents"][0]["id"] != resident["id"]
        process.is_alive = lambda: False
        assert "residents" not in repr(schedule.snapshot(None, []))
    finally:
        tracker.__exit__(None, None, None)


def test_unadmitted_completion_hides_only_its_servers_busy_count(framework, monkeypatch):
    llama, idle = server(12345), server(23456)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama, idle])
    with active_generations.ActiveGeneration(threading.Event(), kind = "completions") as chat:
        chat.attach_reservation(None, llama)
        full = schedule.snapshot(None, [])
        active, other = full["resources"][0]["residents"]
        assert full["jobs"][0]["model_id"] == active["id"]
        assert "busy_slots" not in active and other["busy_slots"] == 0
    assert schedule.snapshot(None, [])["resources"][0]["residents"][0]["busy_slots"] == 0


def test_kept_standard_workers_use_their_own_physical_devices(framework, monkeypatch):
    from core.inference import model_slots, orchestrator

    def worker(gpu):
        proc = SimpleNamespace(is_alive = lambda: True)
        return SimpleNamespace(
            _proc = proc,
            load_generation = 1,
            active_model_name = "org/chat",
            models = {"org/chat": {}},
            _worker_load_settings = (proc, {"resolved_gpu_ids": [gpu]}),
        )

    primary, extra = worker(7), worker(3)
    framework.append({"id": "gpu:7", "kind": "gpu", "name": "Second GPU"})
    monkeypatch.setattr(orchestrator, "_inference_backend", primary)
    monkeypatch.setattr(model_slots, "resident", lambda: [SimpleNamespace(orchestrator = extra)])
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"chat": {3, 7}})
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [])
    with ExitStack() as stack:
        for backend in (primary, extra, extra):
            chat = active_generations.ActiveGeneration(threading.Event(), model = "alias")
            chat.standard_load = schedule.standard_load_key(backend)
            stack.enter_context(chat)
        full = schedule.snapshot(None, [])
        first, second, third = full["jobs"]
        assert first["resource_ids"] == ["gpu:7"] and second["resource_ids"] == ["gpu:3"]
        assert first["model_id"] != second["model_id"] == third["model_id"]
        assert "shared" in second["reason"] and "reason" not in first
        extra._worker_load_settings = None
        assert schedule.snapshot(None, [])["jobs"][1]["resource_ids"] == []


def test_prompt_counting_is_waiting_before_stream_reservation(framework, monkeypatch):
    llama = server(12345)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [llama])
    chat = active_generations.ActiveGeneration(threading.Event())
    chat.counting_prompt(llama)
    with chat:
        (pending,) = schedule.snapshot(None, [])["jobs"]
        assert pending["state"] == "waiting" and pending["running_s"] is None
        assert pending["resource_ids"] == ["gpu:3"]
        assert "prompt" in pending["reason"]
        chat.attach_reservation(SimpleNamespace(admitted_at = 1), llama)
        (running,) = schedule.snapshot(None, [])["jobs"]
        assert running["id"] == pending["id"] and running["state"] == "running"


def test_fastflow_and_onnx_share_one_npu_with_distinct_residents(monkeypatch):
    import sys
    from core.inference import npu_adapters, npu_backend

    monkeypatch.setattr(schedule, "inventory", lambda owner, _: [{"id": "npu"}] if owner else [])
    model = SimpleNamespace(hf_repo = "org/chat", uses_flm = True)
    monkeypatch.setattr(npu_backend, "_backend", SimpleNamespace(loaded_model = model))
    worker = SimpleNamespace()
    adapter = SimpleNamespace(
        cached_models = lambda: [("embedding", worker, "org/encoder", "Encoder")],
    )
    monkeypatch.setattr(npu_adapters, "_ADAPTERS", ("test.encoder", "test.absent"))
    monkeypatch.setitem(sys.modules, "test.encoder", adapter)
    queue = gpu_scheduler.Scheduler()
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    queue._jobs.append(
        gpu_scheduler._Job(
            "embedding",
            "alice",
            None,
            False,
            1,
            running = True,
            claimed_at = 2,
            npu = True,
            model = "org/encoder",
        )
    )
    with active_generations.ActiveGeneration(threading.Event(), resource_ids = ("npu",)):
        snapshot = schedule.snapshot(None, [])
        [device] = snapshot["resources"]
        by_name = {r["name"]: r for r in device["residents"]}
        assert by_name["org/encoder"]["runtime"] == "ONNX · Vitis AI"
        assert by_name["org/chat"]["runtime"] == "FastFlowLM"
        for job in snapshot["jobs"]:
            assert job["resource_ids"] == ["npu"]
            assert job["model_id"] == by_name[job["model_label"]]["id"]
        assert "org/encoder" not in repr(schedule.snapshot("alice", []))
