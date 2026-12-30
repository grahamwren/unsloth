# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GPU tagging with real worker processes. Only the inference runtime inside them is a stand-in."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import (
    gpu_arbiter as arb,
    gpu_residency,
    image_tagging as tagging,
    schedule,
    tagging_gpu,
)
from core.inference.gpu_scheduler import Busy, EmbeddingBusy, Scheduler, scheduler
from core.inference.tagging_gpu_worker import FLASH_ENV
from routes.image_tagging import router
from utils.account_context import OWNER
from utils.hardware import hardware
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_image_tagging import CSV, LIST, MODEL, POST, client, image_url, provision  # noqa: F401
from .test_inference_schedule import ALICE, PATH, client_for, drain_schedule_history  # noqa: F401

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason = "The stand-in interpreter is a shell script"
)
BODY = {"model": MODEL, "image": image_url()}
GPU = 3
RUNTIME = tagging.TAGGERS[MODEL].gpu


@pytest.mark.parametrize("user", ["studio", None, ""])
def test_gpu_worker_cache_identity_without_a_passwd_entry(monkeypatch, tmp_path, user):
    if user is None:
        monkeypatch.delenv("USER", raising = False)
    else:
        monkeypatch.setenv("USER", user)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "private")
    env = tagging_gpu._environment("rocm", 0)
    assert "HF_TOKEN" not in env
    # Reproduce getpass.getuser() in an isolated worker whose UID has no passwd row.
    script = """
import getpass, pwd
def missing(uid):
    raise KeyError(uid)
pwd.getpwuid = missing
print(getpass.getuser())
"""
    name = subprocess.check_output([sys.executable, "-I", "-c", script], env = env, text = True)
    assert name.strip() == (user or f"uid-{os.getuid()}")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path)


# Runs the real worker with its PyTorch engine replaced. The process, protocol and signals are real.
BOOT = """
import importlib.util, json, os, pathlib, sys, time
import numpy as np
here = pathlib.Path(__file__).parent
assert sys.argv[1] == "-I"
sys.path.insert(0, str(here))
spec = importlib.util.spec_from_file_location("worker", sys.argv[2])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

def load(header):
    with open(here / "loads", "a") as log:
        log.write(json.dumps({"pid": os.getpid(), "header": header, "env": dict(os.environ)}) + "\\n")
    while (here / "hold-load").exists():
        time.sleep(0.01)
    os.write(1, b"native library noise")
    if header["flash"] and (here / "flash-crash").exists():
        os._exit(1)
    if header["flash"] and (here / "flash-wrong").exists():
        raise worker.Unavailable("flash")
    if (here / "error").exists():
        raise RuntimeError((here / "error").read_text())

    def run(values):
        assert values.shape == (1, 448, 448, 3) and values.flags.writeable
        (here / "running").touch()
        while (here / "hold").exists():
            time.sleep(0.01)
        if (here / "crash").exists():
            os._exit(1)
        return np.array([[0.1, 0.8, 0.9, 0.2, 0.75, 0.35, 0.5, 0.75]], dtype = np.float32)

    return run, {
        "inputs": [{"name": "x", "type": "tensor(float)", "shape": [1, 448, 448, 3]}],
        "outputs": [{"name": "y", "type": "tensor(float)", "shape": [1, 8]}],
        "attention": "flash" if header["flash"] else "standard", "reserved_mib": 250,
    }

worker.ENGINES["torch"] = (lambda: json.loads((here / "backends").read_text()), load)
worker.main(sys.argv[3:])
"""


def wait_for(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def exited(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.fixture
def gpu(provision, monkeypatch, tmp_path_factory):
    """An owner-enabled GPU server on physical GPU 3 with 20 GiB free."""
    root = tmp_path_factory.mktemp("runtime")
    (root / "backends").write_text('["rocm"]')
    (root / "boot.py").write_text(BOOT)
    python = root / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root / "boot.py"}" "$@"\n')
    python.chmod(0o755)
    directory = Path(os.environ[tagging.TAGGERS[MODEL].directory_env])
    (directory / "model.safetensors").write_bytes(b"weights")
    for name in tagging.WD_GPU_SHA256:
        monkeypatch.setitem(
            tagging.WD_GPU_SHA256,
            name,
            hashlib.sha256((directory / name).read_bytes()).hexdigest(),
        )
    monkeypatch.setenv(tagging_gpu.MODE_ENV, "gpu")
    monkeypatch.setenv(RUNTIME.python_env, str(python))
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setenv("STUDIO_TEST_SECRET", "private")
    monkeypatch.setenv(FLASH_ENV, "1")  # Studio sets this for its own image models
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "backend": "rocm",
            "index_kind": "physical",
            "devices": [{"index": GPU, "name": "Radeon", "memory_total_gb": 64}],
        },
    )
    state = SimpleNamespace(root = root, free = 20480, directory = directory, python = python)
    state.loads = (
        lambda: [json.loads(line) for line in (root / "loads").read_text().splitlines()]
        if (root / "loads").exists()
        else []
    )
    monkeypatch.setattr(
        gpu_residency, "_free_mib_by_gpu", lambda: ({GPU: {"free_mib": state.free}}, None)
    )
    monkeypatch.setattr(tagging_gpu, "_held_mib", lambda pid, backend: 1536)
    monkeypatch.setattr(tagging_gpu, "_discovered", {})
    monkeypatch.setattr(tagging_gpu, "_standard", set())
    monkeypatch.setattr(tagging_gpu, "_broken", {})
    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: True)
    monkeypatch.setattr(arb, "_owner", None)
    for name in ("_residents", "_accounts", "_media_needs", "_media_need_rollback"):
        monkeypatch.setattr(arb, name, {})
    for owner in arb._EVICTORS:
        monkeypatch.setitem(arb._EVICTORS, owner, lambda: pytest.fail("tagging evicted a model"))
    schedule.inventory.cache_clear()
    yield state
    (root / "hold").unlink(missing_ok = True)
    tagging_gpu.shutdown()
    schedule.inventory.cache_clear()


def entry(client):
    return client.get(LIST).json()["data"][0]


def cpu_sessions():
    return tagging.load_wd.cache_info().currsize


def test_cpu_default_never_probes_or_spawns(client, gpu, monkeypatch):
    monkeypatch.delenv(tagging_gpu.MODE_ENV)
    monkeypatch.setattr(tagging_gpu, "discover", lambda runtime: pytest.fail("probed a GPU"))
    assert entry(client)["capabilities"]["device"] == "cpu" and "acceleration" not in entry(client)
    result = client.post(POST, json = BODY).json()
    assert result["device"] == "cpu" and "fallback_reason" not in result
    monkeypatch.setenv(tagging_gpu.MODE_ENV, "npu")
    assert client.post(POST, json = BODY).json()["device"] == "cpu"
    assert not gpu.loads()


def test_wd_runs_isolated_on_the_selected_gpu(client, gpu):
    ready = {
        "mode": "gpu",
        "status": "ready",
        "backend": "rocm",
        "engine": "torch",
        "verified": True,
    }
    assert entry(client)["acceleration"] == ready and not gpu.loads()
    result = client.post(POST, json = BODY).json()
    assert result["device"] == "gpu" and [t["label"] for t in result["tags"]] == [
        "black_hair",
        "second",
    ]
    assert client.post(POST, json = BODY).json() == result
    [load] = gpu.loads()
    assert (
        load["header"]["path"] == str(gpu.directory / "model.safetensors")
        and load["header"]["limit_mib"] == 2048
    )
    assert load["env"]["HIP_VISIBLE_DEVICES"] == str(GPU) and load["env"][FLASH_ENV] == "1"
    assert not {
        "STUDIO_TEST_SECRET",
        "HF_TOKEN",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    } & set(load["env"])
    assert not cpu_sessions()
    assert entry(client)["acceleration"] == {**ready, "status": "loaded", "attention": "flash"}
    assert entry(client)["capabilities"]["device"] == "gpu"


@pytest.mark.parametrize("fault", ["flash-crash", "flash-wrong", "disabled"])
def test_flash_falls_back_to_standard_attention_in_a_clean_process(client, gpu, monkeypatch, fault):
    if fault == "disabled":
        monkeypatch.setenv(tagging_gpu.FLASH_ENV, "0")
    else:
        (gpu.root / fault).touch()
    assert client.post(POST, json = BODY).json()["device"] == "gpu"
    assert entry(client)["acceleration"]["attention"] == "standard"
    *failed, standard = gpu.loads()
    assert len(failed) == (fault != "disabled") and all(exited(load["pid"]) for load in failed)
    assert FLASH_ENV not in standard["env"] and not standard["header"]["flash"]
    # The failed kernel is not tried again after the tagger is released.
    tagging_gpu.release()
    assert client.post(POST, json = BODY).status_code == 200
    assert not gpu.loads()[-1]["header"]["flash"]


def test_unpinned_or_missing_gpu_files_never_start_a_worker(client, gpu, monkeypatch):
    (gpu.directory / "model.safetensors").write_bytes(b"other")
    assert client.post(POST, json = BODY).status_code == 503
    (gpu.directory / "model.safetensors").unlink()
    assert not entry(client)["available"]
    assert tagging_gpu._REASONS["files"] in client.post(POST, json = BODY).text
    monkeypatch.setenv(tagging_gpu.MODE_ENV, "auto")
    assert entry(client)["available"] and entry(client)["capabilities"]["device"] == "cpu"
    response = client.post(POST, json = dict(BODY, service_tier = "priority"))
    assert response.headers["X-Unsloth-Service-Tier"] == "priority"
    result = response.json()
    assert (result["device"], result["fallback_reason"]) == ("cpu", "files")
    assert not gpu.loads()


def test_ram_plus_stays_on_the_cpu_until_the_owner_opts_in(client, gpu, monkeypatch):
    runtime = tagging.TAGGERS[tagging.RAM_PLUS].gpu
    monkeypatch.setenv(tagging.TAGGERS[tagging.RAM_PLUS].directory_env, str(gpu.directory))
    ram, _ = client.get(LIST).json()["data"]
    assert ram["capabilities"]["device"] == "cpu" and ram["acceleration"]["status"] == "disabled"
    assert tagging.gpu_target(tagging.RAM_PLUS) is None
    for name in runtime.files:
        (gpu.directory / name).touch()
    monkeypatch.setenv(runtime.python_env, "relative/python")
    with pytest.raises(tagging_gpu.GpuUnavailable):
        tagging.gpu_target(tagging.RAM_PLUS)


@pytest.mark.parametrize("field", ["device", "provider", "path", "python"])
def test_caller_cannot_choose_placement(client, gpu, field):
    assert client.post(POST, json = {**BODY, field: "gpu"}).status_code == 422
    assert not gpu.loads()


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("missing", "provider-missing"),
        ("partial", "cpu-fallback"),
        ("oom", "memory"),
        ("other", "failed"),
    ],
)
def test_unsupported_runtime_is_never_a_silent_cpu_run(
    client, gpu, monkeypatch, fault, reason, caplog
):
    if fault == "missing":
        (gpu.root / "backends").write_text("[]")
    else:
        (gpu.root / "error").write_text(
            {
                "partial": "fallback to CPU EP has been explicitly disabled by the user.",
                "oom": "hipErrorOutOfMemory /private/model",
                "other": "boom /private/model",
            }[fault]
        )
    for _ in range(2):
        response = client.post(POST, json = BODY)
        assert (
            response.status_code == 503
            and tagging_gpu._REASONS[reason] in response.json()["detail"]
        )
        assert "private" not in response.text + caplog.text and str(gpu.root) not in response.text
    # A permanent failure is not recompiled for every request. A memory failure can pass.
    # An unexplained failure first retries once without Flash Attention.
    assert len(gpu.loads()) == {"missing": 0, "partial": 1}.get(fault, 2)
    assert not cpu_sessions() and not list(tagging_gpu.residents())
    assert entry(client)["available"] == (fault == "oom")
    monkeypatch.setenv(tagging_gpu.MODE_ENV, "auto")
    result = client.post(POST, json = BODY).json()
    assert (result["device"], result["fallback_reason"]) == ("cpu", reason)
    assert all(exited(load["pid"]) for load in gpu.loads())


def test_memory_pressure_refuses_then_releases_without_eviction(client, gpu, monkeypatch):
    arb.acquire_for(arb.CHAT, gpu_ids = [GPU])
    gpu.free = 2048 + gpu_residency.FIT_MARGIN_MIB - 1
    response = client.post(POST, json = BODY)
    assert response.status_code == 503 and response.headers["Retry-After"] and not gpu.loads()
    gpu.free += 1
    assert client.post(POST, json = BODY).status_code == 200
    # Chat grew while the tagger was warm.
    gpu.free = 100
    monkeypatch.setattr(tagging_gpu, "RECHECK_SECONDS", 0)
    assert client.post(POST, json = BODY).status_code == 503
    assert exited(gpu.loads()[0]["pid"]) and arb.holds(arb.CHAT)
    monkeypatch.setattr(gpu_residency, "_free_mib_by_gpu", lambda: ({GPU: {"unified": True}}, None))
    assert tagging_gpu._REASONS["memory-unknown"] in client.post(POST, json = BODY).text


def test_measured_use_over_the_owner_limit_is_released(client, gpu, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WD_VIT_TAGGER_V3_GPU_MIB", "1535")
    assert tagging_gpu._REASONS["over-budget"] in client.post(POST, json = BODY).text
    assert exited(gpu.loads()[0]["pid"])


def test_training_and_loading_chat_exclude_tagging(client, gpu, monkeypatch):
    from utils import cache_inventory

    monkeypatch.setattr(cache_inventory, "_any_training_active", lambda: True)
    assert tagging_gpu._REASONS["training"] in client.post(POST, json = BODY).text
    monkeypatch.setattr(cache_inventory, "_any_training_active", lambda: False)
    attempts = []
    monkeypatch.setattr(
        gpu_residency, "chat_load_in_flight", lambda: len(attempts) < 3 and not attempts.append(1)
    )
    assert client.post(POST, json = BODY).status_code == 200
    assert len(attempts) == 3


def test_live_chat_and_tagging_overlap_then_a_load_takes_the_memory(gpu, monkeypatch):
    from routes.inference import _TrackedCancel

    (gpu.root / "hold").touch()
    results = {}
    arb.acquire_for(arb.CHAT, gpu_ids = [GPU])
    monkeypatch.setitem(arb._EVICTORS, arb.CHAT, lambda: None)

    async def scenario():
        with client_for(OWNER) as owner, client_for(ALICE) as alice:
            alice.app.include_router(router, prefix = "/v1")
            stopped = threading.Event()
            chat = _TrackedCancel(stopped)
            await chat.admit()
            request = threading.Thread(
                target = lambda: results.update(tag = alice.post(POST, json = BODY))
            )
            request.start()
            await asyncio.to_thread(wait_for, (gpu.root / "running").exists)
            # Chat keeps running, starts another reply and searches documents during inference.
            with arb.generation(arb.CHAT), scheduler.embedding():
                assert arb.holds(arb.CHAT)
            view = await asyncio.to_thread(lambda: owner.get(PATH).json())
            [job] = [j for j in view["jobs"] if j["kind"] == "image-tagging"]
            assert job["state"] == "running" and job["resource_ids"] == [f"gpu:{GPU}"]
            card = next(r for r in view["resources"] if r["id"] == f"gpu:{GPU}")
            [resident] = [r for r in card["residents"] if r["name"] == MODEL]
            assert resident["memory_gib"] == 1.5 and job["model_id"] == resident["id"]
            cpu = next(r for r in view["resources"] if r["id"] == "cpu")
            assert all(r["name"] != MODEL for r in cpu.get("residents", ()))
            assert MODEL not in await asyncio.to_thread(lambda: alice.get(PATH).text)

            loaded = threading.Event()

            def load():
                arb.acquire_for_request(
                    arb.VIDEO,
                    lambda: (
                        results.update(freed = exited(gpu.loads()[0]["pid"])),
                        loaded.set(),
                    ),
                )

            pending = asyncio.create_task(arb.schedule_load(arb.VIDEO, load, {}))
            await asyncio.sleep(0.2)
            assert not loaded.is_set()
            (gpu.root / "hold").unlink()
            await asyncio.to_thread(request.join, 10)
            assert not stopped.is_set()
            chat.__exit__(None, None, None)
            await asyncio.wait_for(pending, 10)

    asyncio.run(scenario())
    assert results["tag"].status_code == 200 and results["tag"].json()["device"] == "gpu"
    assert results["freed"] and not list(tagging_gpu.residents())


def test_direct_gpu_claim_refuses_during_inference_and_frees_when_idle(client, gpu, monkeypatch):
    (gpu.root / "hold").touch()
    request = threading.Thread(target = lambda: client.post(POST, json = BODY))
    request.start()
    wait_for((gpu.root / "running").exists)
    monkeypatch.setattr(tagging_gpu.release, "__defaults__", (None, 0.05))
    # A plain re-assert of the resident owner and a claim on another card do not disturb it.
    assert arb.release_tagger([GPU + 1]) is False
    with pytest.raises(arb.GpuOwnerBusyError):
        arb.acquire_for(arb.DECISIONS, allow_evict = False)
    with pytest.raises(HTTPException) as refused:
        arb.acquire_for_request(arb.CHAT, lambda: None)
    assert refused.value.status_code == 409
    (gpu.root / "hold").unlink()
    request.join(10)
    assert not arb.release_tagger([GPU + 1]) and list(tagging_gpu.residents())
    arb.acquire_for(arb.CHAT, lambda: None)
    assert exited(gpu.loads()[0]["pid"])
    arb.acquire_for(arb.CHAT)


def test_training_start_and_model_eviction_release_the_tagger_first(client, gpu, monkeypatch):
    assert client.post(POST, json = BODY).status_code == 200
    assert gpu_residency._free_steps(arb.CHAT, [GPU], "chat", None) == ["image-tagger"]
    assert client.post(POST, json = BODY).status_code == 200
    freed = []
    asyncio.run(
        arb.schedule_training("training", lambda: freed.append(not list(tagging_gpu.residents())))
    )
    assert freed == [True]


@pytest.mark.parametrize("idle", ["0", "1"])
def test_idle_taggers_exit(client, gpu, monkeypatch, idle):
    monkeypatch.setenv(tagging_gpu.IDLE_ENV, idle)
    assert client.post(POST, json = BODY).status_code == 200
    assert bool(list(tagging_gpu.residents())) == (idle == "1")
    pid = gpu.loads()[0]["pid"]
    wait_for(lambda: exited(pid))
    assert client.post(POST, json = BODY).status_code == 200 and len(gpu.loads()) == 2


def test_crash_is_reported_and_the_next_request_recovers(client, gpu):
    (gpu.root / "crash").touch()
    assert client.post(POST, json = BODY).status_code == 503
    assert not cpu_sessions() and not list(tagging_gpu.residents())
    (gpu.root / "crash").unlink()
    assert client.post(POST, json = BODY).json()["device"] == "gpu"


@pytest.mark.parametrize("grace, survives", [(5, True), (0.1, False)])
def test_cancelled_inference_keeps_its_lease_until_the_gpu_stops(gpu, monkeypatch, grace, survives):
    monkeypatch.setattr(tagging_gpu, "CANCEL_GRACE", grace)
    (gpu.root / "hold").touch()
    cancellation, outcome = tagging.Cancellation(), []

    def work():
        try:
            tagging.predict(tagging.TagRequest(**BODY), cancellation, tagging_gpu.discover(RUNTIME))
        except HTTPException as exc:
            outcome.append(exc.status_code)

    thread = threading.Thread(target = work)
    thread.start()
    wait_for((gpu.root / "running").exists)
    cancellation.cancel()
    with pytest.raises(tagging_gpu.StillRunning):
        tagging_gpu.release(wait = 0)
    if survives:
        (gpu.root / "hold").unlink()
    thread.join(10)
    assert outcome == [499]
    assert bool(list(tagging_gpu.residents())) == survives == (not exited(gpu.loads()[0]["pid"]))


def test_timeouts_kill_the_worker(client, gpu, monkeypatch):
    monkeypatch.setattr(tagging_gpu, "RUN_TIMEOUT", 0.2)
    (gpu.root / "hold").touch()
    assert client.post(POST, json = BODY).status_code == 504
    assert exited(gpu.loads()[0]["pid"])
    # Hold the load itself so a fast worker cannot reach inference before the first timeout poll.
    (gpu.root / "hold-load").touch()
    monkeypatch.setattr(tagging_gpu, "LOAD_TIMEOUT", 0)
    assert tagging_gpu._REASONS["load-timeout"] in client.post(POST, json = BODY).text


@pytest.mark.parametrize("mode, state", [("gpu", "failed"), ("auto", "completed")])
def test_history_has_one_private_entry_per_request(gpu, monkeypatch, mode, state):
    monkeypatch.setenv(tagging_gpu.MODE_ENV, mode)
    gpu.free = 0
    with client_for(ALICE) as alice, client_for(OWNER) as owner:
        alice.app.include_router(router, prefix = "/v1")
        alice.post(POST, json = BODY)
        [row] = alice.get(PATH + "/history").json()["jobs"]
        assert (row["kind"], row["state"]) == ("image-tagging", state)
        assert BODY["image"] not in repr(row) and "black_hair" not in repr(row)
        if mode == "gpu":
            assert "memory" in row["reason"]
        assert owner.get(PATH + "/history").json()["jobs"] == []


def test_hidden_model_is_not_probed_for(client, gpu, monkeypatch):
    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: False)
    monkeypatch.setattr(
        tagging_gpu, "discover", lambda runtime: pytest.fail("probed for a hidden model")
    )
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = BODY).status_code == 404


@pytest.mark.anyio
async def test_guest_lease_excludes_transitions_but_not_rag_or_cpu_work():
    queue, started, stop = Scheduler(), threading.Event(), threading.Event()

    def hold():
        started.set()
        stop.wait(5)

    guest = {"devices": {GPU}, "beside_chat": True}
    task = asyncio.create_task(queue.run("image-tagging", hold, account = "a", **guest))
    try:
        while not started.is_set():
            await asyncio.sleep(0.001)
        with queue.embedding():
            pass
        assert not queue.chat_should_yield()
        assert await queue.run("image-segmentation", lambda: 1, cpu = True, timeout = 1) == 1
        assert await queue.run("chat", lambda: 1, devices = {0}, timeout = 1) == 1
        for kind, options in (("chat", {"devices": {GPU}}), ("image-tagging", guest)):
            with pytest.raises(HTTPException) as busy:
                await queue.run(kind, lambda: 1, account = "b", timeout = 0.05, **options)
            assert busy.value.status_code == 503
        with pytest.raises(Busy), queue.chat_swap():
            pass
        second = asyncio.create_task(queue.run("image-tagging", lambda: 1, account = "a", **guest))
        await asyncio.sleep(0.01)
        with pytest.raises(HTTPException) as full:
            await queue.run("image-tagging", lambda: 1, account = "a", **guest)
        assert full.value.status_code == 429
    finally:
        stop.set()
    await asyncio.gather(task, second)
    # A real transition still fences RAG.
    started.clear(), stop.clear()
    task = asyncio.create_task(queue.run("chat", hold))
    while not started.is_set():
        await asyncio.sleep(0.001)
    with pytest.raises(EmbeddingBusy), queue.embedding():
        pass
    stop.set()
    await task


def fake_onnxruntime(
    monkeypatch,
    builtin = (),
    used = None,
    assigned = None,
    error = None,
):
    """ONNX Runtime 1.29's surface: a missing provider warns, then the graph runs on the CPU."""
    from core.inference import tagging_gpu_worker

    monkeypatch.setattr(tagging_gpu_worker, "_registered", {})
    plugins, made = [], []

    class Options:
        def __init__(self):
            self.config, self.sizes, self.devices = {}, {}, []
            self.add_session_config_entry = self.config.__setitem__
            self.add_free_dimension_override_by_name = self.sizes.__setitem__

        def add_provider_for_devices(self, devices, options):
            self.devices += devices

    class Session:
        def __init__(self, path, sess_options, providers, enable_fallback):
            assert (
                sess_options.config["session.disable_cpu_ep_fallback"] == "1"
                and enable_fallback == 0
            )
            assert sess_options.sizes == {"batch_size": 1} and bool(providers) != bool(
                sess_options.devices
            )
            made.append((providers, sess_options))
            if error:
                raise RuntimeError(error)
            names = [d.ep_name for d in sess_options.devices] or [name for name, _ in providers]
            self.get_providers = lambda: used or [*names, "CPUExecutionProvider"]
            self.get_provider_graph_assignment_info = lambda: [
                SimpleNamespace(ep_name = name) for name in assigned or names
            ]
            self.disable_fallback = lambda: None
            self.get_inputs = lambda: [
                SimpleNamespace(name = "x", type = "tensor(float)", shape = [1, 2])
            ]
            self.get_outputs = self.get_inputs
            self.run = lambda outputs, feed: [feed["x"]]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            __version__ = "test",
            SessionOptions = Options,
            InferenceSession = Session,
            OrtHardwareDeviceType = SimpleNamespace(GPU = "gpu"),
            get_available_providers = lambda: [*builtin, *plugins, "CPUExecutionProvider"],
            register_execution_provider_library = lambda name, path: plugins.append(name),
            get_ep_devices = lambda: [
                SimpleNamespace(ep_name = name, device = SimpleNamespace(type = kind))
                for name in plugins
                for kind in ("cpu", "gpu")
            ],
        ),
    )
    return made


def test_onnx_worker_uses_builtin_or_plugin_providers_and_never_the_cpu(monkeypatch):
    from core.inference import tagging_gpu_worker as worker

    header = {"path": "model.onnx", "backend": "cuda"}
    made = fake_onnxruntime(monkeypatch, builtin = ["CUDAExecutionProvider"])
    assert worker.probe_onnx() == ["cuda"]
    worker.open_onnx(header)
    [(name, options)] = made[0][0]
    assert (
        name == "CUDAExecutionProvider" and options["arena_extend_strategy"] == "kSameAsRequested"
    )

    header["backend"] = "rocm"
    with pytest.raises(worker.Unavailable, match = "provider-missing"):
        worker.open_onnx(header)
    # AMD ships the provider as a plugin for ROCm 10.
    monkeypatch.setattr(worker, "find_spec", lambda name: name == "onnxruntime_ep_migraphx" or None)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime_ep_migraphx",
        SimpleNamespace(
            get_ep_names = lambda: ["MIGraphXExecutionProvider"],
            get_library_paths = lambda: [Path("/plugin.so")],
        ),
    )
    made = fake_onnxruntime(monkeypatch)
    assert worker.probe_onnx() == ["rocm"]
    worker.open_onnx(header)
    assert made[0][0] is None and [d.device.type for d in made[0][1].devices] == ["gpu"]
    for fault in (
        {"used": ["CPUExecutionProvider"]},
        {"assigned": ["MIGraphXExecutionProvider", "CPUExecutionProvider"]},
        {
            "error": "nodes assigned, but fallback to CPU EP has been explicitly disabled by the user."
        },
    ):
        fake_onnxruntime(monkeypatch, **fault)
        with pytest.raises(Exception) as refused:
            worker.open_onnx(header)
        assert worker.failure(refused.value) == "cpu-fallback"


@pytest.mark.parametrize("flash", [True, False])
def test_provisioned_wd_worker_matches_the_cpu_model(monkeypatch, flash):
    """Opt-in. Runs the whole PyTorch engine in FP16 on the CPU against the published ONNX graph."""
    import numpy as np

    directory = Path(os.getenv("STUDIO_TEST_WD_V3_DIR") or "/nonexistent")
    if not (directory / "model.safetensors").is_file():
        pytest.skip("Set STUDIO_TEST_WD_V3_DIR to a directory with model.safetensors")
    torch, ort = pytest.importorskip("torch"), pytest.importorskip("onnxruntime")
    pytest.importorskip("timm")
    from torch.nn.attention import SDPBackend
    from core.inference import tagging_gpu_worker as worker

    limits = []
    monkeypatch.setattr(worker, "TORCH_DEVICE", "cpu")
    monkeypatch.setattr(worker, "probe_torch", lambda: ["rocm"])
    for name, stand_in in {
        "get_device_properties": lambda index: SimpleNamespace(total_memory = 4096 * 2**20),
        "set_per_process_memory_fraction": limits.append,
        "get_device_name": lambda index: "CPU",
        "empty_cache": lambda: None,
        "memory_reserved": lambda: 250 * 2**20,
    }.items():
        monkeypatch.setattr(torch.cuda, name, stand_in)
    used = []
    kernel = torch.nn.attention.sdpa_kernel
    monkeypatch.setattr(
        torch.nn.attention, "sdpa_kernel", lambda names: used.append(names) or kernel(names)
    )
    tagging.verify(directory, tagging.WD_GPU_SHA256)
    header = {
        "backend": "rocm",
        "path": str(directory / "model.safetensors"),
        "flash": flash,
        "limit_mib": 2048,
    }
    try:
        run, details = worker.open_torch(header)
        assert limits == [0.5] and details["attention"] == ("flash" if flash else "standard")
        values = np.random.default_rng(1).uniform(0, 255, (1, 448, 448, 3)).astype(np.float32)
        session = ort.InferenceSession(
            str(directory / "model.onnx"), providers = ["CPUExecutionProvider"]
        )
        assert np.abs(run(values.copy()) - session.run(None, {"input": values})[0]).max() < 0.02
        assert (used[-1] == [SDPBackend.FLASH_ATTENTION]) == flash
        if flash:
            # A kernel that returns wrong values must never serve.
            monkeypatch.setattr(
                torch.nn.functional, "cosine_similarity", lambda *pair: torch.tensor([0.9])
            )
            with pytest.raises(worker.Unavailable, match = "flash"):
                worker.open_torch(header)
    finally:
        torch.set_grad_enabled(True)
