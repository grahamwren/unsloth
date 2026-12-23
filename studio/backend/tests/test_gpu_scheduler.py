# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading

import pytest
from fastapi import HTTPException

from core.inference.gpu_scheduler import Busy, Scheduler


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.001)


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
    batch = asyncio.create_task(queue.run("training", lambda: order.append("training"), background = True))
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
