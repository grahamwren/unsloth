# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lazy admission for synchronous embedding workers, including nested loads and batches."""

import threading
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

_local = threading.local()
_wait = ContextVar("rag_embedding_wait", default = None)


class EmbeddingWaitCancelled(Exception):
    """The caller driving a shared batch cancelled before admission."""


@contextmanager
def embedding_operation(*, admitted = False):
    # A worker may outlive its cancelled asyncio caller. Do not inherit this
    # claim in a copied context or release it until the outer operation exits.
    if getattr(_local, "stack", None) is not None:
        yield
        return
    with ExitStack() as stack:
        _local.stack = stack
        _local.claimed = admitted
        try:
            yield
        finally:
            del _local.stack, _local.claimed


def claim_gpu():
    """Only after the backend resolves its actual device, before work starts."""
    from core.inference.gpu_scheduler import scheduler
    if not _local.claimed:
        _local.stack.enter_context(scheduler.embedding())
        _local.claimed = True


async def schedule_embedding(work, *, timeout, check, limit, admission):
    """Queue before acquiring backend locks. Only admission may be retried."""
    from fastapi import HTTPException
    from core.inference.gpu_scheduler import Busy, scheduler
    from hub.services.models.account_access import require_live_account

    def admitted():
        require_live_account()
        with embedding_operation(admitted = True):
            try:
                return work()
            except Busy as exc:
                # A backend failure after tokenization may follow completed batches.
                raise HTTPException(503, "Embedding interrupted.") from exc

    return await scheduler.run(
        "embedding",
        admitted,
        timeout = timeout,
        check = check,
        embedding_limit = limit,
        admission = admission,
    )


@contextmanager
def wait_for_embeddings(check, *, timeout = 1800):
    """Allow durable indexing jobs the scheduler's full transition timeout.
    Archive writes use a shorter budget. A cancellation is checked at least
    every 250 ms during backoff, before a batch can begin.
    """
    token = _wait.set((check, timeout))
    try:
        yield
    finally:
        _wait.reset(token)


def embedding_wait_check():
    """Each document retains its own cancellation policy while sharing a batch."""
    policy = _wait.get()
    return policy[0] if policy is not None else None


@contextmanager
def indexing_batch(model_name):
    """Retry only the lease acquisition, outside backend locks and before yielding."""
    policy = _wait.get()
    if policy is None or getattr(_local, "stack", None) is not None:
        yield
        return
    from core.inference.gpu_scheduler import EmbeddingBusy
    from core.rag import config, embeddings

    if not embeddings.uses_gpu_for_request(model_name or config.effective_embedding_model()):
        yield
        return
    check, timeout = policy
    deadline = time.monotonic() + timeout
    delay = 0.05
    with embedding_operation():
        while True:
            try:
                claim_gpu()
                break
            except EmbeddingBusy:
                check()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise
                time.sleep(min(delay, left))
                check()
                if time.monotonic() >= deadline:
                    raise
                delay = min(delay * 2, 0.25)
        yield
