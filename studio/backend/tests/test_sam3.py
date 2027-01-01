# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""SAM 3.1 segmentation. Route tests use real worker processes with a stand-in model.
Engine tests run the real Transformers code on a tiny random checkpoint, on the CPU."""

import hashlib
import json
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from auth import storage
from core.inference import (
    gpu_arbiter as arb,
    gpu_residency,
    grounded_sam,
    sam3,
    schedule,
    tagging_gpu,
    tagging_gpu_worker,
)
from core.inference.image_tagging import Cancellation
from routes.grounded_sam import router
from utils.account_context import OWNER
from utils.hardware import hardware
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_grounded_sam import image_url, mask_pixels
from .test_inference_schedule import ALICE, PATH, client_for, drain_schedule_history  # noqa: F401
from .test_tagging_gpu import exited, wait_for

LIST = "/v1/images/segmenters"
POST = "/v1/images/segments"
GPU = 3
SIZE = (40, 20)

# Runs the real worker with its SAM 3 engine replaced. The process, protocol and signals are real.
BOOT = """
import importlib.util, json, os, pathlib, sys, time
import numpy as np
here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here))
spec = importlib.util.spec_from_file_location("worker", sys.argv[2])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

def load(header):
    with open(here / "loads", "a") as log:
        log.write(json.dumps({"pid": os.getpid(), "header": header, "env": dict(os.environ)}) + "\\n")
    if header["flash"] and (here / "flash-crash").exists():
        os._exit(1)
    if header["flash"] and (here / "flash-wrong").exists():
        raise worker.Unavailable("flash")
    if header["flash"] and (here / "flash-hang").exists():
        time.sleep(60)
    if (here / "error").exists():
        raise RuntimeError((here / "error").read_text())
    labels = []

    def run(header, payload):
        with open(here / "calls", "a") as log:
            log.write(json.dumps({**header, "payload": len(payload), "first": list(payload[:3])}) + "\\n")
        if header["op"] == "begin":
            labels[:] = header["labels"]
            return {"fits": "too long" not in labels}, b""
        if header["op"] == "end":
            return {}, b""
        (here / "running").touch()
        while (here / "hold").exists():
            time.sleep(0.01)
        if (here / "oom").exists():
            raise RuntimeError("HIP out of memory /private/model")
        # Matches by label: score, then the half of the image that the mask and box cover.
        found = {"cat": [(0.9, 0), (0.6, 1)], "dog": [(0.75, 1)]}.get(labels[header["label"]], [])
        found = [match for match in found if match[0] > header["threshold"]]
        rows = []
        for score, half in found[:header["limit"]]:
            mask = np.zeros((4, 4), np.float32)
            mask[:, half * 2:half * 2 + 2] = 1
            rows.append(np.concatenate([[score, half / 2, 0, half / 2 + 0.5, 1], mask.ravel()]))
        return {"matches": len(found), "mask": [4, 4]}, np.array(rows, np.float32).tobytes()

    return run, {"inputs": [], "outputs": [], "precision": "bfloat16", "reserved_mib": 250,
                 "attention": "aotriton" if header["flash"] else "standard"}

worker.FEATURES["sam3"] = lambda: ["aotriton"] if (here / "tested-device").exists() else []
worker.ENGINES["sam3"] = (lambda: json.loads((here / "backends").read_text()), load)
worker.main(sys.argv[3:])
"""


def body(**changes):
    return {
        "model": sam3.MODEL,
        "image": image_url(SIZE),
        "labels": ["Cat", "dog", "bird"],
        **changes,
    }


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """An owner-enabled SAM 3.1 on physical GPU 3 with 20 GiB free. GPU tagging stays off."""
    if os.name == "nt":
        pytest.skip("The stand-in interpreter is a shell script")
    root, directory = tmp_path / "runtime", tmp_path / "model"
    root.mkdir(), directory.mkdir()
    (root / "backends").write_text('["rocm"]')
    (root / "boot.py").write_text(BOOT)
    python = root / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root / "boot.py"}" "$@"\n')
    python.chmod(0o755)
    for name in sam3.FILES:
        (directory / name).write_text("{}")
    monkeypatch.setitem(sam3.SHA256, sam3.WEIGHTS, hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setenv(sam3.DIRECTORY_ENV, str(directory))
    monkeypatch.setenv(sam3.RUNTIME.python_env, str(python))
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    for name in (
        sam3.RUNTIME.aotriton_env,
        tagging_gpu.MODE_ENV,
        tagging_gpu.GPU_ENV,
        tagging_gpu.IDLE_ENV,
        sam3.RUNTIME.limit_env,
        grounded_sam.DETECTOR_ENV,
        grounded_sam.SEGMENTER_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "backend": "rocm",
            "index_kind": "physical",
            "devices": [{"index": GPU, "name": "Radeon", "memory_total_gb": 64}],
        },
    )
    state = SimpleNamespace(root = root, directory = directory, free = 20480)

    def log(name):
        path = root / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    state.loads, state.calls = (lambda: log("loads")), (lambda: log("calls"))
    monkeypatch.setattr(
        gpu_residency, "_free_mib_by_gpu", lambda: ({GPU: {"free_mib": state.free}}, None)
    )
    monkeypatch.setattr(tagging_gpu, "_held_mib", lambda pid, backend: 1536)
    monkeypatch.setattr(tagging_gpu, "_standard", set())
    for name in ("_discovered", "_broken"):
        monkeypatch.setattr(tagging_gpu, name, {})
    monkeypatch.setattr(sam3.account_access, "model_allowed", lambda model: True)
    monkeypatch.setattr(arb, "_owner", None)
    for name in ("_residents", "_accounts", "_media_needs", "_media_need_rollback"):
        monkeypatch.setattr(arb, name, {})
    for owner in arb._EVICTORS:
        monkeypatch.setitem(
            arb._EVICTORS, owner, lambda: pytest.fail("segmentation evicted a model")
        )
    schedule.inventory.cache_clear()
    yield state
    (root / "hold").unlink(missing_ok = True)
    tagging_gpu.shutdown()
    schedule.inventory.cache_clear()


@pytest.fixture
def client(owner_auth):
    key, _ = storage.create_api_key(username = "unsloth", name = "segment", access = "inference")
    app = FastAPI()
    app.include_router(router, prefix = "/v1")
    with TestClient(app, headers = {"Authorization": f"Bearer {key}"}) as client:
        yield client


def entry(client):
    [row] = client.get(LIST).json()["data"]
    return row


def test_segments_on_the_gpu_with_the_grounded_sam_contract(client, gpu):
    ready = {
        "status": "ready",
        "backend": "rocm",
        "engine": "sam3",
        "verified": sam3.RUNTIME.verified,
        "attention_policy": "auto",
    }
    row = entry(client)
    assert row["available"] and row["acceleration"] == ready and not gpu.loads()
    assert row["capabilities"]["device"] == "gpu" and row["capabilities"]["mask_score"] is False
    result = client.post(POST, json = body()).json()
    segments = result.pop("segments")
    assert result == {
        "model": sam3.MODEL,
        "device": "gpu",
        "width": 40,
        "height": 20,
        "truncated": False,
    }
    assert [(s["label"], round(s["score"], 4), s["box"]) for s in segments] == [
        ("cat", 0.9, [0, 0, 20, 20]),
        ("dog", 0.75, [20, 0, 40, 20]),
        ("cat", 0.6, [20, 0, 40, 20]),
    ]
    # SAM 3 has no mask quality estimate, so none is reported.
    assert all("mask_score" not in s for s in segments)
    mask = mask_pixels(segments[0]["mask"])
    assert mask.shape == (20, 40) and mask[:, :19].all() and not mask[:, 21:].any()
    assert client.post(POST, json = body()).status_code == 200
    [load] = gpu.loads()
    assert load["header"]["path"] == str(gpu.directory) and load["header"]["limit_mib"] == 8192
    assert not load["header"]["flash"] and "HF_TOKEN" not in load["env"]
    assert load["env"]["HIP_VISIBLE_DEVICES"] == str(GPU) and load["env"]["HF_HUB_OFFLINE"] == "1"
    assert entry(client)["acceleration"] == {
        **ready,
        "status": "loaded",
        "precision": "bfloat16",
        "attention": "standard",
    }


def test_omitted_model_prefers_sam3_and_never_hides_its_failure(client, gpu, monkeypatch):
    for name in (grounded_sam.DETECTOR_ENV, grounded_sam.SEGMENTER_ENV):
        monkeypatch.setenv(name, str(gpu.directory))
    monkeypatch.setattr(grounded_sam, "available", lambda directories: True)
    monkeypatch.setattr(
        grounded_sam,
        "predict",
        lambda request, cancellation: {
            "model": request.model,
            "width": 1,
            "height": 1,
            "segments": [],
            "truncated": False,
        },
    )
    default = {key: value for key, value in body().items() if key != "model"}

    def recommended():
        return {row["model"]: row["recommended"] for row in client.get(LIST).json()["data"]}

    assert recommended() == {sam3.MODEL: True, grounded_sam.MODEL: False}
    assert client.post(POST, json = default).json()["model"] == sam3.MODEL
    # An explicit choice still wins, and its response has no new fields.
    explicit = client.post(POST, json = body(model = grounded_sam.MODEL)).json()
    assert explicit == {
        "model": grounded_sam.MODEL,
        "width": 1,
        "height": 1,
        "segments": [],
        "truncated": False,
    }
    (gpu.directory / "config.json").unlink()
    assert recommended()[sam3.MODEL] and client.post(POST, json = default).status_code == 503
    # Not enabled, or not allowed for this account.
    monkeypatch.setattr(sam3.account_access, "model_allowed", lambda model: model != sam3.MODEL)
    assert recommended() == {grounded_sam.MODEL: True}
    assert client.post(POST, json = default).json()["model"] == grounded_sam.MODEL


@pytest.mark.parametrize(
    "backend, tested, value, policy, enabled",
    [
        ("rocm", True, None, "auto", True),
        ("rocm", False, None, "auto", False),
        ("rocm", True, "0", "off", False),
        ("rocm", False, "1", "on", True),
        ("rocm", True, "yes", "off", False),
        ("cuda", True, "1", "on", False),
    ],
)
def test_accelerated_attention_defaults_on_for_tested_devices_only(
    client, gpu, monkeypatch, backend, tested, value, policy, enabled
):
    if tested:
        (gpu.root / "tested-device").touch()
    monkeypatch.setenv(
        tagging_gpu_worker.FLASH_ENV, "1"
    )  # Studio's own value must not reach the worker
    if value is not None:
        monkeypatch.setenv(sam3.RUNTIME.aotriton_env, value)
    (gpu.root / "backends").write_text(json.dumps([backend]))
    info = hardware.get_backend_visible_gpu_info()
    monkeypatch.setattr(
        hardware, "get_backend_visible_gpu_info", lambda: {**info, "backend": backend}
    )
    assert client.post(POST, json = body()).status_code == 200
    [load] = gpu.loads()
    assert load["env"].get(tagging_gpu_worker.FLASH_ENV) == ("1" if enabled else None)
    assert load["header"]["flash"] is enabled
    status = entry(client)["acceleration"]
    assert (status["attention_policy"], status["attention"]) == (
        policy,
        "aotriton" if enabled else "standard",
    )
    assert "attention_fallback" not in status


@pytest.mark.parametrize("fault", ["crash", "wrong", "hang"])
def test_a_failed_default_falls_back_once_and_an_explicit_choice_does_not(
    client, gpu, monkeypatch, fault
):
    (gpu.root / "tested-device").touch()
    (gpu.root / f"flash-{fault}").touch()
    if fault == "hang":
        monkeypatch.setattr(tagging_gpu, "LOAD_TIMEOUT", 3)
    assert client.post(POST, json = body()).status_code == 200
    failed, standard = gpu.loads()
    assert exited(failed["pid"]) and failed["header"]["flash"] and not standard["header"]["flash"]
    assert tagging_gpu_worker.FLASH_ENV not in standard["env"]
    status = entry(client)["acceleration"]
    assert status["attention"] == "standard" and status["attention_fallback"] is True
    # The failed kernels are not tried again after the model is released.
    tagging_gpu.release()
    assert (
        client.post(POST, json = body()).status_code == 200 and not gpu.loads()[-1]["header"]["flash"]
    )

    tagging_gpu.release()
    tagging_gpu._standard.clear()
    monkeypatch.setenv(sam3.RUNTIME.aotriton_env, "1")
    assert client.post(POST, json = body()).status_code == 503 and len(gpu.loads()) == 4
    assert entry(client)["acceleration"]["status"] == "unavailable"


def test_limits_apply_across_labels(client, gpu):
    result = client.post(POST, json = body(max_detections = 2)).json()
    assert [s["label"] for s in result["segments"]] == ["cat", "dog"] and result["truncated"]
    result = client.post(POST, json = body(box_threshold = 0.7)).json()
    assert len(result["segments"]) == 2 and not result["truncated"]
    assert client.post(POST, json = body(labels = ["bird"])).json()["segments"] == []


def test_transparency_becomes_white_and_long_labels_keep_the_model(client, gpu):
    from .test_image_tagging import image_url as transparent

    assert client.post(POST, json = body(image = transparent())).status_code == 200
    begin = gpu.calls()[0]
    assert begin["size"] == [2, 1] and begin["payload"] == 6 and begin["first"] == [255, 255, 255]
    assert client.post(POST, json = body(labels = ["too long"])).status_code == 422
    assert client.post(POST, json = body()).status_code == 200 and len(gpu.loads()) == 1


def test_mask_budget(client, gpu, monkeypatch):
    monkeypatch.setattr(sam3, "MAX_MASK_BYTES", 10)
    assert client.post(POST, json = body()).status_code == 413


@pytest.mark.parametrize(
    "change",
    [
        {"device": "cpu"},
        {"path": "/x"},
        {"labels": []},
        {"labels": ["a."]},
        {"max_detections": 51},
        {"image": "https://example.com/a.png"},
    ],
)
def test_invalid_requests_never_load(client, gpu, change):
    assert client.post(POST, json = body(**change)).status_code == 422 and not gpu.loads()


def test_access_is_checked_before_anything_is_probed(client, gpu, monkeypatch):
    monkeypatch.setattr(
        tagging_gpu, "discover", lambda runtime: pytest.fail("probed for a hidden model")
    )
    monkeypatch.setattr(sam3.account_access, "model_allowed", lambda model: model != sam3.MODEL)
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = body()).status_code == 404
    monkeypatch.setattr(sam3.account_access, "model_allowed", lambda model: True)
    monkeypatch.delenv(sam3.DIRECTORY_ENV)
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = body()).status_code == 404


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("runtime", "provider-missing"),
        ("weights", "mismatch"),
        ("file", "files"),
        ("error", "failed"),
        ("memory", "memory"),
    ],
)
def test_an_unavailable_gpu_is_refused_with_a_reason_and_never_uses_the_cpu(
    client, gpu, caplog, fault, reason
):
    if fault == "runtime":
        (gpu.root / "backends").write_text("[]")
    elif fault == "weights":
        (gpu.directory / sam3.WEIGHTS).write_text("other")
    elif fault == "file":
        (gpu.directory / "tokenizer.json").unlink()
    elif fault == "error":
        (gpu.root / "error").write_text("boom /private/model")
    else:
        gpu.free = 8192
    response = client.post(POST, json = body())
    assert response.status_code == 503
    assert (
        response.json()["detail"] == f"GPU segmentation unavailable. {tagging_gpu._REASONS[reason]}"
    )
    assert "private" not in response.text + caplog.text and not list(tagging_gpu.residents())
    assert not grounded_sam.cached_models() and all(exited(load["pid"]) for load in gpu.loads())
    # Free memory can come back. Anything else needs the owner.
    assert entry(client)["available"] == (reason == "memory")


def test_a_warm_model_needs_room_for_its_working_memory_again(client, gpu):
    assert client.post(POST, json = body()).status_code == 200 and gpu.calls()[-1]["op"] == "end"
    # The worker already holds 1536 of its 8192 MiB.
    gpu.free = 8192 - 1536 + gpu_residency.FIT_MARGIN_MIB
    assert client.post(POST, json = body()).status_code == 200 and len(gpu.loads()) == 1
    gpu.free -= 1
    response = client.post(POST, json = body())
    assert response.status_code == 503 and tagging_gpu._REASONS["memory"] in response.text
    assert exited(gpu.loads()[0]["pid"])


def test_running_out_of_memory_releases_the_worker_and_the_next_request_recovers(client, gpu):
    (gpu.root / "oom").touch()
    response = client.post(POST, json = body())
    assert (
        response.status_code == 503
        and "private" not in response.text
        and response.headers["Retry-After"]
    )
    assert exited(gpu.loads()[0]["pid"])
    (gpu.root / "oom").unlink()
    assert client.post(POST, json = body()).status_code == 200


@pytest.mark.parametrize("grace, survives", [(5, True), (0.1, False)])
def test_cancellation_stops_before_the_next_label(gpu, monkeypatch, grace, survives):
    monkeypatch.setattr(tagging_gpu, "CANCEL_GRACE", grace)
    (gpu.root / "hold").touch()
    cancellation, outcome = Cancellation(), []
    request = grounded_sam.SegmentRequest.model_validate_json(json.dumps(body()))

    def work():
        try:
            sam3.predict(request, cancellation, sam3.gpu_target())
        except HTTPException as exc:
            outcome.append(exc.status_code)

    thread = threading.Thread(target = work)
    thread.start()
    wait_for((gpu.root / "running").exists)
    cancellation.cancel()
    # The device is still busy, so its memory cannot be handed over yet.
    with pytest.raises(tagging_gpu.StillRunning):
        tagging_gpu.release(wait = 0)
    if survives:
        (gpu.root / "hold").unlink()
    thread.join(10)
    assert outcome == [499] and [call["op"] for call in gpu.calls()] == [
        "begin",
        "find",
        *["end"] * survives,
    ]
    assert bool(list(tagging_gpu.residents())) == survives == (not exited(gpu.loads()[0]["pid"]))


def test_deadline_covers_all_labels(client, gpu, monkeypatch):
    monkeypatch.setattr(sam3, "DEADLINE", 1)
    (gpu.root / "hold").touch()
    response = client.post(POST, json = body())
    assert (
        response.status_code == 504 and response.json()["detail"] == "Image segmentation timed out."
    )
    assert exited(gpu.loads()[0]["pid"])


def test_monitor_shows_the_gpu_and_its_memory_to_the_owner_only(gpu):
    (gpu.root / "hold").touch()
    results = {}
    with client_for(OWNER) as owner, client_for(ALICE) as alice:
        alice.app.include_router(router, prefix = "/v1")
        request = threading.Thread(
            target = lambda: results.update(
                done = alice.post(POST, json = body(service_tier = "priority")),
            )
        )
        request.start()
        wait_for((gpu.root / "running").exists)
        view = owner.get(PATH).json()
        [job] = [row for row in view["jobs"] if row["kind"] == grounded_sam.KIND]
        card = next(row for row in view["resources"] if row["id"] == f"gpu:{GPU}")
        [resident] = [row for row in card["residents"] if row["name"] == sam3.MODEL]
        assert job["state"] == "running" and job["resource_ids"] == [f"gpu:{GPU}"]
        assert job["model_id"] == resident["id"] and resident["memory_gib"] == 1.5
        assert job["service_tier"] == "priority"
        assert sam3.MODEL not in alice.get(PATH).text
        (gpu.root / "hold").unlink()
        request.join(10)
        assert results["done"].status_code == 200
        assert results["done"].headers["X-Unsloth-Service-Tier"] == "priority"
        [row] = alice.get(PATH + "/history").json()["jobs"]
        assert (row["kind"], row["state"]) == (
            grounded_sam.KIND,
            "completed",
        ) and "cat" not in repr(row)


def test_a_model_load_and_training_take_the_memory_back(client, gpu, monkeypatch):
    from utils import cache_inventory

    # Chat is resident throughout. Its evictor fails the test if segmentation calls it.
    arb.acquire_for(arb.CHAT, gpu_ids = [GPU])
    assert client.post(POST, json = body()).status_code == 200 and arb.holds(arb.CHAT)
    assert arb.release_tagger([GPU]) and exited(gpu.loads()[0]["pid"])
    monkeypatch.setattr(cache_inventory, "_any_training_active", lambda: True)
    assert (
        tagging_gpu._REASONS["training"] in client.post(POST, json = body()).text
        and len(gpu.loads()) == 1
    )


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """A tiny random Sam3Model saved as Transformers would publish it, and a CPU standing in for the GPU."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Sam3Model"):
        pytest.skip("Transformers has no SAM 3")
    from transformers.models.clip.tokenization_clip import CLIPTokenizer

    small = {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 32}
    config = transformers.Sam3Config(
        vision_config = {
            "fpn_hidden_size": 32,
            "backbone_config": {
                **small,
                "num_hidden_layers": 2,
                "image_size": 112,
                "patch_size": 14,
                "window_size": 4,
                "global_attn_indexes": [1],
                "pretrain_image_size": 56,
            },
        },
        text_config = {
            **small,
            "vocab_size": 600,
            "projection_dim": 32,
            "num_hidden_layers": 1,
            "max_position_embeddings": 32,
            "bos_token_id": 598,
            "eos_token_id": 599,
            "pad_token_id": 599,
        },
        geometry_encoder_config = {**small, "num_layers": 1},
        detr_encoder_config = {**small, "num_layers": 1},
        detr_decoder_config = {**small, "num_layers": 1, "num_queries": 20},
        mask_decoder_config = {"hidden_size": 32, "num_attention_heads": 2},
    )
    torch.manual_seed(0)
    path = tmp_path / "sam3"
    transformers.Sam3Model(config).to(torch.bfloat16).save_pretrained(path)
    letters = [chr(code) for code in range(97, 123)]
    words = letters + [letter + "</w>" for letter in letters]
    vocabulary = {word: index for index, word in enumerate(words)}
    vocabulary |= {"<|startoftext|>": 598, "<|endoftext|>": 599}
    transformers.Sam3Processor(
        transformers.Sam3ImageProcessor(size = {"height": 112, "width": 112}),
        CLIPTokenizer(vocab = vocabulary, merges = [], model_max_length = 32),
    ).save_pretrained(path)

    monkeypatch.setattr(tagging_gpu_worker, "TORCH_DEVICE", "cpu")
    limits, device = [], SimpleNamespace(total_memory = 16384 * 2**20, gcnArchName = "gfx1151")
    for name, stand_in in {
        "is_available": lambda: True,
        "is_bf16_supported": lambda: True,
        "synchronize": lambda: None,
        "get_device_properties": lambda index: device,
        "get_device_name": lambda index: "CPU",
        "set_per_process_memory_fraction": limits.append,
        "empty_cache": lambda: None,
        "memory_reserved": lambda: 250 * 2**20,
    }.items():
        monkeypatch.setattr(torch.cuda, name, stand_in)
    monkeypatch.setattr(torch.version, "hip", "7.2", raising = False)
    grad, threads = torch.is_grad_enabled(), torch.get_num_threads()
    yield SimpleNamespace(
        path = path,
        device = device,
        limits = limits,
        header = {"backend": "rocm", "path": str(path), "limit_mib": 8192, "flash": False},
    )
    torch.set_grad_enabled(grad)
    torch.set_num_threads(threads)


class InProcess:
    """The host's view of a worker, without the process."""

    clean = True

    def __init__(self, run):
        self.run = run

    def call(self, header, payload, cancellation, timeout):
        return self.run(json.loads(json.dumps(header)), payload)


@pytest.mark.parametrize(
    "architecture, precision", [("gfx1151", "bfloat16"), ("gfx1201", "float32")]
)
def test_engine_matches_transformers_post_processing(checkpoint, architecture, precision):
    import torch
    from transformers import Sam3Model, Sam3Processor

    checkpoint.device.gcnArchName = architecture
    run, details = tagging_gpu_worker.open_sam3(checkpoint.header)
    assert checkpoint.limits == [0.5] and details["precision"] == precision
    assert details["attention"] == "standard"

    pixels = np.random.default_rng(0).integers(0, 255, (90, 150, 3), np.uint8)
    image, labels = Image.fromarray(pixels), ["cat", "red dog"]
    model = Sam3Model.from_pretrained(checkpoint.path, dtype = getattr(torch, precision)).eval()
    processor = Sam3Processor.from_pretrained(checkpoint.path)
    expected = []
    for label in labels:
        inputs = processor(images = image, text = label, return_tensors = "pt")
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        output = model(**inputs)
        for name in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"):
            output[name] = output[name].float()
        [found] = processor.post_process_instance_segmentation(
            output,
            threshold = 0.05,
            target_sizes = [(90, 150)],
        )
        expected += [
            (score.item(), label, box, mask)
            for score, box, mask in zip(*(found[key] for key in ("scores", "boxes", "masks")))
        ]
    assert expected, "the random model found nothing to compare"

    request = SimpleNamespace(labels = labels, box_threshold = 0.05, max_detections = 50)
    found, matches = sam3.detect(InProcess(run), image, request, Cancellation())
    assert matches == len(expected) == len(found)
    expected.sort(key = lambda match: -match[0])
    assert np.allclose([match[0] for match in found], [match[0] for match in expected], atol = 1e-3)
    for score, label, box, mask in found:
        # Equal scores can swap places, so pair each match by its label and box.
        same = [
            e for e in expected if e[1] == label and np.allclose(e[2].clamp(min = 0), box, atol = 0.5)
        ]
        ours = mask_pixels(sam3.render(mask, image.size))
        assert any((ours == e[3].numpy().astype(bool)).mean() > 0.99 for e in same)

    # A label the text encoder cannot hold is refused, not cut short.
    assert (
        sam3.detect(
            InProcess(run),
            image,
            SimpleNamespace(
                labels = ["cat", "a " * 31],
                box_threshold = 0.5,
                max_detections = 1,
            ),
            Cancellation(),
        )
        is None
    )


def test_engine_checks_accelerated_attention_against_plain_attention(checkpoint, monkeypatch):
    import torch

    header = {**checkpoint.header, "flash": True}
    assert tagging_gpu_worker.open_sam3(header)[1]["attention"] == "aotriton"
    plain, math = torch.nn.functional.scaled_dot_product_attention, []
    kernel = torch.nn.attention.sdpa_kernel

    def choose(names):
        math.append(names)
        return kernel(names)

    def broken(query, *args, **options):
        # Wrong until the engine asks for plain attention.
        result = plain(query, *args, **options)
        return result if math else torch.randn_like(result) * 10

    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", choose)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", broken)
    with pytest.raises(tagging_gpu_worker.Unavailable, match = "flash"):
        tagging_gpu_worker.open_sam3(header)
    assert math == [torch.nn.attention.SDPBackend.MATH]


@pytest.mark.parametrize(
    "architecture, hip, version, supported",
    [
        ("gfx1151", "7.2.53211-abc", "2.11.0+rocm7.2", True),
        ("gfx1151:xnack-", "7.10.1", "2.13.0", True),
        ("gfx1151", "7.1.2", "2.11.0", False),
        ("gfx1151", "7.2.0", "2.10.1", False),
        ("gfx1100", "7.2.0", "2.11.0", False),
        ("gfx1151", None, "2.11.0", False),
    ],
)
def test_tested_devices(checkpoint, monkeypatch, architecture, hip, version, supported):
    import torch

    checkpoint.device.gcnArchName = architecture
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch, "__version__", version)
    assert tagging_gpu_worker.sam3_features() == (["aotriton"] if supported else [])


def test_engine_refuses_incomplete_weights_and_other_devices(checkpoint, monkeypatch):
    import torch
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(tagging_gpu_worker.Unavailable, match = "no-device"):
        tagging_gpu_worker.open_sam3(checkpoint.header)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    with pytest.raises(tagging_gpu_worker.Unavailable, match = "no-device"):
        tagging_gpu_worker.open_sam3({**checkpoint.header, "backend": "cuda"})
    weights = load_file(checkpoint.path / sam3.WEIGHTS)
    weights.pop("text_projection.weight")
    save_file(weights, checkpoint.path / sam3.WEIGHTS, metadata = {"format": "pt"})
    with pytest.raises(tagging_gpu_worker.Unavailable, match = "incomplete"):
        tagging_gpu_worker.open_sam3(checkpoint.header)
