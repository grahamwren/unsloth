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
        return SimpleNamespace(
            raise_for_status = lambda: None, json = lambda: {"data": [{"embedding": [0.1, 0.2]}]}
        )

    monkeypatch.setattr(server._client, "post", post)
    server.encode(["a", "b"])
    assert claims == [[{"kind": "embedding", "state": "running"}]] * 2
    assert not queue.snapshot(current_account_id())


def test_busy_never_starts_server_or_changes_backend(monkeypatch, queue):
    server = LlamaServerBackend()
    monkeypatch.setattr(server, "_use_gpu", lambda: True)
    monkeypatch.setattr(server, "_spawn_once", lambda *args: pytest.fail("started"))
    monkeypatch.setattr(
        embeddings, "_switch_to_llama_fallback", lambda *args: pytest.fail("fallback")
    )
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


@pytest.mark.parametrize("method", ["warm", "encode"])
def test_required_gpu_never_switches_embedding_space(monkeypatch, method):
    monkeypatch.setattr(embeddings.config, "EMBED_DEVICE", "gpu")
    monkeypatch.setattr(embeddings.config, "EMBED_BACKEND", "sentence-transformers")
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(embeddings, "_backend", None)
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "_device", lambda: "cpu")
    monkeypatch.setattr(embeddings, "_try_make_llama_backend", lambda: pytest.fail("fallback"))
    monkeypatch.setattr(embeddings, "_llama_server_runtime_available", lambda: False)
    if method == "encode":
        backend = embeddings._SentenceTransformersBackend()
        monkeypatch.setattr(embeddings, "_backend", backend)
        monkeypatch.setattr(embeddings, "_get_backend", lambda name: backend)
    with pytest.raises(embeddings.TorchDeviceUnusableError):
        if method == "warm":
            embeddings.warm("org/model")
        else:
            embeddings.encode(["x"], model_name = "org/model")


def test_hybrid_retains_keywords_only_for_typed_contention(monkeypatch, queue):
    from core.rag import retrieval

    monkeypatch.setattr(retrieval, "retrieve_lexical", lambda *a, **kw: [retrieval.Hit("id", 1)])

    def dense(*args, **kwargs):
        with queue.embedding():
            pytest.fail("admitted")

    monkeypatch.setattr(retrieval, "retrieve_dense", dense)
    with queue.chat_swap():
        assert retrieval.retrieve_hybrid(None, "scope", "term")[0].chunk_id == "id"
        with pytest.raises(HTTPException) as error:
            retrieval.retrieve_hybrid(None, "scope", "term", mode = "dense")
        assert error.value.status_code == 503


@pytest.mark.anyio
async def test_pending_training_yields_between_bounded_drain_windows():
    clock = [0.0]
    queue = gpu_scheduler.Scheduler(clock = lambda: clock[0])
    attempted = threading.Event()

    def training():
        attempted.set()
        raise gpu_scheduler.Busy(chat = True)

    task = asyncio.create_task(queue.run("training", training, background = True))
    try:
        assert await asyncio.to_thread(attempted.wait, 2)
        while queue.snapshot(current_account_id())[0]["state"] == "running":
            await asyncio.sleep(0)
        for age in (0.1, 2.2, 32.8, 62.8):
            clock[0] = age
            with queue.embedding():
                pass
        for age in (3.6, 32.2):
            clock[0] = age
            with pytest.raises(gpu_scheduler.EmbeddingBusy), queue.embedding():
                pytest.fail("writer starved")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions = True)


def test_idle_projector_retries_after_contention_without_losing_watcher(monkeypatch, queue):
    server = LlamaServerBackend()
    server._media_wanted = server._on_gpu = True
    server._media_watcher = object()
    server._mmproj_path = "projector"
    monkeypatch.setattr(server, "_process_alive", lambda: True)
    monkeypatch.setattr(server, "_current", lambda name: True)
    restarts = []
    monkeypatch.setattr(server, "_restart", restarts.append)
    with queue.chat_swap():
        worker = threading.Thread(target = server._drop_idle_projector, daemon = True)
        worker.start()
        worker.join(0.1)
        assert worker.is_alive() and server._media_wanted and server._media_watcher
    worker.join(2)
    assert not worker.is_alive() and restarts == [None]
    assert not server._media_wanted and server._media_watcher is None


def test_indexing_waits_outside_backend_locks_and_never_replays(monkeypatch, queue):
    from core.rag.embedding_admission import wait_for_embeddings
    from core.inference.gpu_scheduler import EmbeddingBusy

    calls = []
    waiting = threading.Event()
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: True)

    def encode(*args, **kwargs):
        calls.append(1)
        raise EmbeddingBusy()

    monkeypatch.setattr(embeddings, "_get_backend", lambda name: SimpleNamespace(encode = encode))

    def run():
        with wait_for_embeddings(waiting.set):
            embeddings.encode_with_identity(["a"], model_name = "org/model")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        with queue.chat_swap():
            future = pool.submit(run)
            assert waiting.wait(2)
            assert not calls
            assert not embeddings._backend_lock.locked() and not embeddings._compute_lock.locked()
        with pytest.raises(EmbeddingBusy):
            future.result(timeout = 2)
    assert calls == [1]


def test_reembed_cancellation_interrupts_admission(monkeypatch, queue):
    from core.rag import reembed
    from core.rag.embedding_admission import wait_for_embeddings

    job = reembed._Job()
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: True)
    monkeypatch.setattr(embeddings, "_get_backend", lambda name: pytest.fail("backend reached"))

    def check():
        job.stop.set()
        reembed._check_running(job)

    with queue.chat_swap(), wait_for_embeddings(check), pytest.raises(reembed._Stopped):
        embeddings.token_counter("org/model")


def test_bounded_indexing_wait_and_cpu_bypass(monkeypatch, queue):
    from core.rag.embedding_admission import wait_for_embeddings
    from core.inference.gpu_scheduler import EmbeddingBusy

    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: name == "gpu")
    monkeypatch.setattr(
        embeddings, "_get_backend", lambda name: SimpleNamespace(max_tokens = lambda **kw: 4)
    )
    with queue.chat_swap(), wait_for_embeddings(lambda: None, timeout = 0.05):
        with pytest.raises(EmbeddingBusy):
            embeddings.max_tokens("gpu")
        assert embeddings.max_tokens("cpu") == 4


def test_concurrent_st_workers_share_admission_and_serialize_encode(monkeypatch, queue):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    lock = threading.Lock()

    def encode(texts, **kwargs):
        assert lock.acquire(blocking = False)
        try:
            return texts
        finally:
            lock.release()

    model = SimpleNamespace(device = "cuda:0", encode = encode)
    monkeypatch.setattr(embeddings, "_get", lambda name: model)
    monkeypatch.setattr(embeddings, "_inference_ctx", nullcontext)
    monkeypatch.setattr(embeddings, "fit_threads_to_affinity", lambda: None)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(embeddings._st_encode, [[i] for i in range(1200)])) == [
            [i] for i in range(1200)
        ]
    assert not queue.snapshot(current_account_id())


@pytest.mark.anyio
@pytest.mark.parametrize("limits", [{}, {"limit": 16, "per_account": 64}])
async def test_api_flood_leaves_capacity_for_rag_and_transitions(limits):
    queue = gpu_scheduler.Scheduler(**limits)
    account = current_account_id()
    release = threading.Event()

    def hold():
        release.wait(5)

    tasks = [
        asyncio.create_task(queue.run("embedding", hold, embedding_limit = 4)) for _ in range(16)
    ]
    try:
        await asyncio.sleep(0.1)
        assert len(queue.snapshot(account)) == 12
        with queue.embedding():
            pass
        chat = asyncio.create_task(queue.run("chat", lambda: True))
        training = asyncio.create_task(queue.run("training", lambda: True, background = True))
        await asyncio.sleep(0)
        assert [j["kind"] for j in queue.snapshot(account)[-2:]] == ["chat", "training"]
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions = True)
    assert sum(isinstance(r, HTTPException) and r.status_code == 429 for r in results) == 4
    assert results.count(None) == 12
    assert await chat and await training


def test_strict_gpu_uses_available_llama_before_first_st_load(monkeypatch):
    monkeypatch.setattr(embeddings.config, "EMBED_DEVICE", "gpu")
    monkeypatch.setattr(embeddings.config, "EMBED_BACKEND", "sentence-transformers")
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(embeddings, "_backend", None)
    monkeypatch.setattr(embeddings, "_backend_key", None)
    monkeypatch.setattr(embeddings, "_llama_server_runtime_available", lambda: True)
    monkeypatch.setattr(embeddings, "sentence_transformers_runtime_available", lambda: False)
    monkeypatch.setattr(embeddings, "_get", lambda *a: pytest.fail("unusable torch reached"))
    monkeypatch.setattr(LlamaServerBackend, "_gpu_available", staticmethod(lambda: True))
    assert embeddings.resolved_backend_for_model("org/model") == "llama-server"
    backend = embeddings._get_backend("org/model")
    assert isinstance(backend, LlamaServerBackend) and backend._use_gpu()


def test_cached_llama_token_counts_do_not_probe_or_claim(monkeypatch, queue):
    from core.rag.embedding_admission import wait_for_embeddings

    server = LlamaServerBackend()
    monkeypatch.setattr(embeddings, "_get_backend", lambda name: server)
    monkeypatch.setattr(server, "_post", lambda *a, **kw: {"tokens": [1, 2]})
    counter = embeddings.token_counter("org/model")
    assert counter("cached") == 2
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: pytest.fail("probed"))
    with queue.chat_swap(), wait_for_embeddings(lambda: pytest.fail("waited")):
        assert counter("cached") == 2
        assert counter.many(["cached", "cached"]) == [2, 2]


def test_indexing_can_outlast_an_api_deadline_without_replaying_work(monkeypatch):
    from core.rag import embedding_admission as admission
    from core.inference.gpu_scheduler import EmbeddingBusy

    elapsed = [0.0]

    def sleep(interval):
        assert interval <= 0.25
        elapsed[0] += interval

    def claim():
        if elapsed[0] < 32:
            raise EmbeddingBusy()

    monkeypatch.setattr(
        admission, "time", SimpleNamespace(monotonic = lambda: elapsed[0], sleep = sleep)
    )
    monkeypatch.setattr(admission, "claim_gpu", claim)
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: True)
    calls = []
    with admission.wait_for_embeddings(lambda: None), admission.indexing_batch("model"):
        calls.append(elapsed[0])
    assert len(calls) == 1 and calls[0] >= 32


def test_cached_st_token_counts_do_not_probe_or_claim(monkeypatch, queue):
    from core.rag.embedding_admission import wait_for_embeddings

    class Tokenizer:
        pass

    model = SimpleNamespace(tokenizer = Tokenizer())
    monkeypatch.setattr(embeddings, "_get", lambda name: model)
    monkeypatch.setattr(embeddings, "_model", model)
    monkeypatch.setattr(embeddings, "_name", "org/model")
    monkeypatch.setattr(
        embeddings, "_get_backend", lambda name: embeddings._SentenceTransformersBackend()
    )
    monkeypatch.setattr(embeddings, "_encoded_lengths", lambda tok, texts: [2] * len(texts))
    counter = embeddings.token_counter("org/model")
    assert counter("cached") == 2
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda name: pytest.fail("probed"))
    monkeypatch.setattr(embeddings, "_encoded_lengths", lambda *args: pytest.fail("cache miss"))
    with queue.chat_swap(), wait_for_embeddings(lambda: pytest.fail("waited")):
        assert counter("cached") == 2
        assert counter.many(["cached", "cached"]) == [2, 2]


@pytest.mark.anyio
@pytest.mark.parametrize("device, scheduled", [("cuda", False), ("cuda", True), ("cpu", False)])
async def test_timed_out_encode_fences_transitions_until_gpu_work_finishes(
    monkeypatch, queue, device, scheduled
):
    from contextlib import nullcontext
    from core.rag.embedding_admission import embedding_operation

    started, finish = threading.Event(), threading.Event()

    def encode(*args, **kwargs):
        started.set()
        assert finish.wait(10)
        return [[1]]

    model = SimpleNamespace(device = device, encode = encode)
    monkeypatch.setattr(embeddings, "_get", lambda name: model)
    monkeypatch.setattr(embeddings, "_inference_ctx", nullcontext)
    monkeypatch.setattr(embeddings.config, "EMBED_REQUEST_TIMEOUT_S", 0.1)

    def work():
        with embedding_operation(admitted = scheduled):
            embeddings._st_encode(["hang"])

    try:
        with pytest.raises(embeddings.EmbedderTimeoutError):
            if scheduled:
                await queue.run("embedding", work)
            else:
                await asyncio.to_thread(work)
        assert started.is_set()
        if device == "cuda":
            with pytest.raises(gpu_scheduler.Busy), queue.chat_swap():
                pytest.fail("transition started during GPU encode")
        else:
            with queue.chat_swap():
                pass
    finally:
        finish.set()
        # The next job runs after the encode's future and its callbacks finish.
        await asyncio.to_thread(embeddings._on_torch_thread, lambda: None)
    assert not queue.snapshot(current_account_id())
