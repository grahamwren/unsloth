# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import gpu_scheduler
from core.rag import embeddings
from core.rag.embed_llama_server import LlamaServerBackend
from utils.account_context import current_account_id


@pytest.fixture
def queue(monkeypatch):
    queue = gpu_scheduler.Scheduler()
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    return queue


def test_dedicated_server_holds_one_claim_across_nested_batches(monkeypatch, queue):
    server = LlamaServerBackend()
    monkeypatch.setattr(server, "_current", lambda name: True)
    monkeypatch.setattr(server, "_on_gpu", True)
    monkeypatch.setattr(embeddings.config, "EMBED_BATCH", 1)
    claims = []

    def post(*args, **kwargs):
        claims.append(queue.snapshot(current_account_id()))
        with pytest.raises(gpu_scheduler.Busy), queue.chat_swap():
            pytest.fail("swap admitted during encode")
        return SimpleNamespace(raise_for_status = lambda: None, json = lambda: {
            "data": [{"embedding": [0.1, 0.2]}]
        })

    monkeypatch.setattr(server._client, "post", post)
    server.encode(["a", "b"])
    assert claims == [[{"kind": "embedding", "state": "running"}]] * 2
    assert not queue.snapshot(current_account_id())


def test_busy_never_starts_server_or_changes_backend(monkeypatch, queue):
    server = LlamaServerBackend()
    monkeypatch.setattr(server, "_use_gpu", lambda: True)
    monkeypatch.setattr(server, "_spawn_once", lambda *args: pytest.fail("started"))
    monkeypatch.setattr(embeddings, "_switch_to_llama_fallback", lambda *args: pytest.fail("fallback"))
    model = SimpleNamespace(device = "cuda:0", encode = lambda *a, **kw: pytest.fail("encoded"))
    monkeypatch.setattr(embeddings, "_get", lambda name: model)
    with queue.chat_swap():
        with pytest.raises(HTTPException) as error:
            server._spawn()
        assert error.value.status_code == 503 and error.value.headers["Retry-After"]
        with pytest.raises(HTTPException):
            embeddings._SentenceTransformersBackend().encode(["a"])
        assert not server._force_cpu
        model.device = "cpu"
        model.encode = lambda *a, **kw: [[1]]
        assert embeddings._st_encode(["a"]) == [[1]]


@pytest.mark.anyio
async def test_cancelled_caller_cannot_release_worker_or_block_export(monkeypatch, queue):
    started, finish, transitioned = threading.Event(), threading.Event(), threading.Event()

    def encode(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return [[1]]

    model = SimpleNamespace(device = "cuda:0", encode = encode)
    monkeypatch.setattr(embeddings, "_get", lambda name: model)
    caller = asyncio.create_task(asyncio.to_thread(embeddings._st_encode, ["a"]))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        load = asyncio.create_task(queue.run("video", transitioned.set))
        await queue.run("export", lambda: None, timeout = 1)
        assert not transitioned.is_set()
        assert queue.snapshot(current_account_id())[0]["kind"] == "embedding"
    finally:
        finish.set()
    await asyncio.wait_for(load, 2)
    assert transitioned.is_set()
    assert not queue.snapshot(current_account_id())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_required_gpu_cannot_degrade_to_cpu(monkeypatch, device):
    from utils import torch_device_probe

    monkeypatch.setattr(embeddings.config, "EMBED_DEVICE", "gpu")
    monkeypatch.setattr(embeddings, "_device", lambda: device)
    monkeypatch.setattr(torch_device_probe, "device_can_allocate", lambda dev: dev == "cpu")
    with pytest.raises(embeddings.TorchDeviceUnusableError):
        embeddings._load_device()


def test_auto_gpu_fit_never_adds_free_memory_across_rows(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend
    from utils import hardware

    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(LlamaCppBackend, "_is_sycl_only_backend", lambda: False)
    rows = [(0, 700), (1, 700)]
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_free_memory", lambda *, for_llama_server: rows)
    assert not LlamaServerBackend._gpu_available()
    rows.append((2, LlamaServerBackend._MIN_GPU_FREE_MIB))
    assert LlamaServerBackend._gpu_available()


def test_gpu_warm_contention_does_not_publish_a_fallback(monkeypatch, queue):
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "_load_device", lambda: "cuda")
    monkeypatch.setattr(embeddings, "_try_make_llama_backend", lambda: pytest.fail("fallback"))
    with queue.chat_swap(), pytest.raises(HTTPException) as error:
        embeddings._build_st_backend_or_fallback("org/model")
    assert error.value.status_code == 503
    assert embeddings._model is None


def test_failed_gpu_spawn_releases_the_claim(monkeypatch, queue):
    server = LlamaServerBackend()
    monkeypatch.setattr(server, "_use_gpu", lambda: True)
    monkeypatch.setattr(embeddings.config, "EMBED_DEVICE", "gpu")

    def fail(*args):
        assert queue.snapshot(current_account_id()) == [{"kind": "embedding", "state": "running"}]
        raise RuntimeError("failed to start")

    monkeypatch.setattr(server, "_spawn_once", fail)
    with pytest.raises(RuntimeError, match = "failed to start"):
        server._spawn()
    assert not queue.snapshot(current_account_id())


@pytest.mark.anyio
async def test_embedding_respects_scheduler_capacity_even_beside_export():
    queue = gpu_scheduler.Scheduler(per_account = 1)

    def export():
        with pytest.raises(HTTPException) as error, queue.embedding():
            pytest.fail("exceeded account limit")
        assert error.value.status_code == 429

    await queue.run("export", export)
