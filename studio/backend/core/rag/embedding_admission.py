# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lazy admission for synchronous embedding workers, including nested loads and batches."""

import threading
from contextlib import ExitStack, contextmanager

_local = threading.local()


@contextmanager
def embedding_operation():
    # A worker may outlive its cancelled asyncio caller. Do not inherit this
    # claim in a copied context or release it until the outer operation exits.
    if getattr(_local, "stack", None) is not None:
        yield
        return
    with ExitStack() as stack:
        _local.stack = stack
        _local.claimed = False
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
