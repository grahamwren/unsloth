# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lazy admission for synchronous embedding workers, including nested loads and batches."""

import threading
from contextlib import ExitStack, contextmanager

_local = threading.local()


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


async def schedule_embedding(work, *, timeout, check, limit):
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
        "embedding", admitted, timeout = timeout, check = check, embedding_limit = limit
    )
