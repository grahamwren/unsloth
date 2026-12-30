# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import gpu_arbiter, gpu_scheduler, job_history, schedule
from core.inference.image_queue import ImageGenerationQueue, ImageJob
from core.training import account_jobs
from routes import inference, video
from state import active_generations
from utils.account_context import AccountContext, OWNER, as_api_caller, bind_account, reset_account

ALICE = AccountContext("secret-account", "private-name")
PATH = "/api/inference/schedule"


def client_for(account):
    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = subject
    app.include_router(inference.studio_router, prefix = "/api/inference")
    return TestClient(app, headers = {"authorization": "Bearer session"})


@pytest.fixture(autouse = True)
def drain_schedule_history(_isolate_studio_home):
    yield
    # Finish pending writes before the next test redirects the account database.
    job_history._writer.submit(lambda: None).result(timeout = 10)


@pytest.fixture
def inventory(monkeypatch):
    from utils.hardware import hardware, npu
    from routes import system_live

    monkeypatch.setattr(system_live, "cpu_name", lambda: "Test CPU")
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "index_kind": "physical",
            "devices": [{"index": 3, "name": "Test GPU", "memory_total_gb": 24, "uuid": "secret"}],
        },
    )
    monkeypatch.setattr(
        npu,
        "detect_amd_npu",
        lambda: {
            "present": True,
            "name": "Test NPU",
            "device_node": "secret",
        },
    )
    schedule.inventory.cache_clear()
    yield
    schedule.inventory.cache_clear()


def test_route_visibility_redaction_and_stable_ids(inventory, monkeypatch):
    queue = gpu_scheduler.Scheduler(clock = lambda: 20)
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    queue._jobs.append(gpu_scheduler._Job("video", ALICE.account_id, frozenset({3, 4}), False, 10))
    with (
        active_generations.ActiveGeneration(
            threading.Event(),
            account_id = ALICE.account_id,
            model = "secret-model",
            thread_id = "secret-thread",
            run_id = "secret-run",
        ) as chat,
        active_generations.ActiveGeneration(threading.Event(), external = True, kind = "external"),
        inference._TrackedCancel(threading.Event(), gpu = False),
        client_for(OWNER) as owner,
        client_for(ALICE) as user,
        client_for(as_api_caller(OWNER)) as api,
    ):
        response = owner.get(PATH)
        assert "no-store" in response.headers["cache-control"]
        full = response.json()
        assert full["scope"] == "instance"
        assert [row["kind"] for row in full["resources"]] == ["cpu", "gpu", "npu"]
        assert "secret" not in repr(full) and chat._handle not in repr(full)
        lease, local, npu = full["jobs"]
        assert lease == dict(
            id = lease["id"],
            kind = "video",
            state = "waiting",
            age_s = 10,
            running_s = None,
            resource_ids = ["gpu:3"],
        )
        assert local["resource_ids"] == [] and local["running_s"] == local["age_s"]
        assert npu["resource_ids"] == ["npu"]
        assert len({row["id"] for row in full["jobs"]}) == 3
        assert [j["id"] for j in owner.get(PATH).json()["jobs"]] == [j["id"] for j in full["jobs"]]
        mine = user.get(PATH).json()
        assert mine["scope"] == "account"
        assert [j["kind"] for j in mine["jobs"]] == ["video", "chat"]
        assert [r["kind"] for r in mine["resources"]] == ["cpu", "gpu"]
        for response in (
            api.get(PATH),
            owner.get(PATH, headers = {"authorization": "Bearer sk-unsloth-test"}),
        ):
            assert response.json()["scope"] == "account"
            assert len(response.json()["jobs"]) == 1
        assert user.get("/api/inference/gpu-queue").json() == {
            "jobs": [{"kind": "video", "state": "waiting"}]
        }


def test_claim_clock_and_synchronous_embedding():
    now = 10
    queue = gpu_scheduler.Scheduler(clock = lambda: now)
    with queue.embedding():
        now = 13
        assert queue.schedule(None)[0]["running_s"] == 3
    assert not queue.schedule(None)
    item = gpu_scheduler._Job("audio", "me", None, False, 1)
    queue._jobs.append(item)
    assert queue._claim(item)
    now = 16
    first = queue.schedule("me")[0]
    assert first["age_s"] == 15 and first["running_s"] == 3
    item.running = False
    assert queue.schedule("me")[0]["running_s"] is None
    assert queue._claim(item)
    assert queue.schedule("me")[0] == {**first, "running_s": 0}


def test_media_and_workers(inventory, monkeypatch):
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"diffusion": {3}})
    queue = ImageGenerationQueue(None)
    queue._jobs = [
        ImageJob("secret1", ALICE.account_id, ALICE, None),
        ImageJob("secret2", "owner", OWNER, None, status = "running", started_at = time.time()),
        ImageJob("secret3", "owner", OWNER, None, status = "done"),
    ]
    monkeypatch.setattr(inference, "_image_queue", queue)
    monkeypatch.setattr(
        video,
        "_VIDEO_QUEUE",
        [
            SimpleNamespace(id = "secret4", account = ALICE, created_at = time.time()),
        ],
    )
    proc = SimpleNamespace(is_alive = lambda: True)
    service = SimpleNamespace(_proc = proc)
    monkeypatch.setattr(account_jobs, "_services", [service])
    account_jobs.note_training_worker(service, "training", proc)
    with client_for(OWNER) as owner, client_for(ALICE) as user:
        with schedule.running("export", ["cpu"]):
            jobs = owner.get(PATH).json()["jobs"]
            assert "secret" not in repr(jobs)
            assert [(j["kind"], j["state"]) for j in jobs] == [
                ("export", "running"),
                ("video", "waiting"),
                ("diffusion", "running"),
                ("diffusion", "waiting"),
                ("training", "running"),
            ]
            assert jobs[0]["resource_ids"] == ["cpu"]
            assert jobs[2]["resource_ids"] == jobs[3]["resource_ids"] == ["gpu:3"]
            active, waiting = jobs[2:4]
            assert active["running_s"] is not None and waiting["running_s"] is None
            assert waiting["blocked_by"] == [active["id"]]
            assert "model_id" not in waiting
            assert [j["kind"] for j in user.get(PATH).json()["jobs"]] == ["video", "diffusion"]
        proc.is_alive = lambda: False
        assert len(owner.get(PATH).json()["jobs"]) == 3


@pytest.mark.anyio
@pytest.mark.parametrize("offload, resources", [(True, ["gpu:3"]), (False, ["cpu"])])
async def test_chat_reservation_stays_waiting_until_lease_taken(monkeypatch, offload, resources):
    from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue

    llama = SimpleNamespace(_gpu_offload_active = offload, gpu_footprint_gb = lambda: {3: 8, 4: 0})
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: llama)
    queue = LlamaAdmissionQueue("private-url")
    config = LlamaAdmissionConfig()
    first = queue.reserve(capacity = 1, config = config)
    second = queue.reserve(capacity = 1, config = config)
    tracker = inference._TrackedCancel(threading.Event())
    await tracker.admit(second)
    try:
        (waiting,) = active_generations.schedule(None)
        assert waiting["state"] == "waiting" and waiting["running_s"] is None
        assert queue.snapshot().queued == 1
        first.cancel()
        lease = await second.wait(1)
        (active,) = active_generations.schedule(None)
        assert active["id"] == waiting["id"] and active["state"] == "running"
        assert active["resource_ids"] == resources
        assert active["age_s"] >= active["running_s"] >= 0
        lease.release()
    finally:
        tracker.__exit__(None, None, None)


def test_video_handoff_and_cpu_encode(monkeypatch):
    from core.inference import video as engine

    now = time.time()
    entry = SimpleNamespace(id = "secret", account = ALICE, created_at = now - 5)
    monkeypatch.setattr(video, "_VIDEO_QUEUE", [entry])
    backend = SimpleNamespace(
        _lock = threading.Lock(),
        _generate_job_active = False,
        _encode_tail = None,
        _generate_job_account = ALICE.account_id,
        _gen_video_id = entry.id,
        _schedule_started_at = now,
        _job_riders_locked = lambda: [],
    )
    monkeypatch.setattr(engine, "_backend", backend)
    (waiting,) = video.video_schedule(None)
    backend._generate_job_active = True
    (active,) = video.video_schedule(ALICE.account_id)
    assert active["state"] == "running" and active["id"] == waiting["id"]
    assert video.video_schedule("owner") == []
    backend._generate_job_active = False
    backend._encode_tail = SimpleNamespace(
        account = ALICE.account_id, video_id = entry.id, started_at = now
    )
    (tail,) = video.video_schedule(None)
    assert tail["id"] == active["id"] and tail["resource_ids"] == ["cpu"]


def test_unknown_placement_and_unavailable_hardware(inventory, monkeypatch):
    from utils.hardware import hardware, npu

    def unavailable():
        raise RuntimeError("secret-probe-error")

    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", unavailable)
    monkeypatch.setattr(npu, "detect_amd_npu", unavailable)
    with client_for(OWNER) as owner, schedule.running("diffusion", ["gpu:3"]):
        result = owner.get(PATH).json()
        assert result["resources"] == [{"id": "cpu", "name": "Test CPU", "kind": "cpu"}]
        assert result["jobs"][0]["resource_ids"] == []
        assert "secret" not in repr(result)


def test_supervisor_refresh_keeps_npu_placement_and_single_identity():
    event = threading.Event()
    with active_generations.ActiveGeneration(event, run_id = "secret"):
        (before,) = active_generations.schedule(None)
        with inference._TrackedCancel(event, run_id = "secret", gpu = False):
            with active_generations.ActiveGeneration(event, run_id = "secret"):
                (after,) = active_generations.schedule(None)
                assert after["id"] == before["id"] and after["resource_ids"] == ["npu"]
    assert not active_generations.schedule(None)


def test_training_retry_preserves_identity_and_original_account(monkeypatch):
    proc = SimpleNamespace(is_alive = lambda: True)
    service = SimpleNamespace(_proc = proc)
    monkeypatch.setattr(account_jobs, "_services", [service])
    token = bind_account(ALICE)
    try:
        account_jobs.note_training_worker(service, "training", proc)
    finally:
        reset_account(token)
    (before,) = account_jobs.training_schedule(ALICE.account_id)
    service._proc = SimpleNamespace(is_alive = lambda: True)
    account_jobs.note_training_worker(service, "training", service._proc, replacing = proc)
    (after,) = account_jobs.training_schedule(ALICE.account_id)
    assert after["id"] == before["id"] and not account_jobs.training_schedule("owner")


@pytest.mark.anyio
async def test_stream_reserves_after_registration_and_messages_before_registration():
    from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue

    llama = SimpleNamespace(_gpu_offload_active = False)
    queue = LlamaAdmissionQueue("local")
    first, second = [queue.reserve(capacity = 1, config = LlamaAdmissionConfig()) for _ in range(2)]
    event = threading.Event()
    try:
        with active_generations.ActiveGeneration(event, run_id = "session"):
            with active_generations.ActiveGeneration(event, run_id = "session") as borrowed:
                borrowed.attach_reservation(second, llama)
                (waiting,) = active_generations.schedule(None)
                assert waiting["state"] == "waiting"
        key = active_generations.begin_messages(event, second, llama)
        try:
            (waiting,) = active_generations.schedule(None)
            assert waiting["state"] == "waiting"
            assert not active_generations.snapshot()
            first.cancel()
            lease = await second.wait(1)
            with active_generations.ActiveGeneration(event, kind = "messages"):
                (row,) = active_generations.schedule(None)
                assert row["id"] == waiting["id"] and row["state"] == "running"
                assert row["resource_ids"] == ["cpu"]
            lease.release()
        finally:
            active_generations.end_messages(key)
        assert not active_generations.schedule(None)
    finally:
        first.cancel()
        second.cancel()


def test_image_requests_wait_for_render_and_batch_members_share_the_slot():
    from hub.services.models.account_access import media_generation_slot
    with schedule.image_request():
        first = schedule.image_keys.get()
        with schedule.image_request():
            second = schedule.image_keys.get()
            rows = schedule._direct_jobs(None)
            assert [row["state"] for row in rows] == ["waiting", "waiting"]
            with schedule.image_batch(first + second), media_generation_slot("diffusion"):
                active = schedule._direct_jobs(None)
                assert [j["id"] for j in active] == [j["id"] for j in rows]
                assert all(j["state"] == "running" for j in active)
            assert all(j["state"] == "waiting" for j in schedule._direct_jobs(None))
    assert not schedule._direct_jobs(None)


@pytest.mark.parametrize("backend", ["metal", "mlx"])
def test_single_apple_gpu_placement(inventory, monkeypatch, backend):
    from utils.hardware import hardware

    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "backend": backend,
            "devices": [{"index": 0, "index_kind": "relative", "name": "Apple"}],
        },
    )
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"diffusion": {0}})
    llama = SimpleNamespace(
        _gpu_offload_active = True,
        gpu_footprint_gb = lambda: None,
        vulkan_gpu_footprint_gb = lambda: None,
    )
    with (
        active_generations.ActiveGeneration(threading.Event()) as chat,
        schedule.running("diffusion"),
    ):
        chat.attach_reservation(None, llama)
        result = schedule.snapshot(None, [])
        (gpu,) = [r for r in result["resources"] if r["kind"] == "gpu"]
        assert [row["resource_ids"] for row in result["jobs"]] == [[gpu["id"]], [gpu["id"]]]
