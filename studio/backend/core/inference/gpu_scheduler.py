# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Process-wide admission for GPU transitions. Local queues still form and dispatch batches."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException

from utils.account_context import current_account_id


class Busy(RuntimeError):
    """A transient conflict before work started. Only this signal permits a retry."""


@dataclass(eq = False)
class _Job:
    kind: str
    account: str
    devices: frozenset[int] | None
    background: bool
    submitted: float
    running: bool = False

    def overlaps(self, other):
        return (
            self.devices is None or other.devices is None or not self.devices.isdisjoint(other.devices)
        )


class Scheduler:
    """Async waiters across event loops. Never call a backend or await under the queue lock."""

    def __init__(self, limit = 64, per_account = 16, clock = time.monotonic):
        self._limit = limit
        self._per_account = per_account
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: list[_Job] = []

    def snapshot(self, account):
        with self._lock:
            return [
                {"kind": job.kind, "state": "running" if job.running else "waiting"}
                for job in self._jobs if job.account == account
            ]

    def _claim(self, job):
        with self._lock:
            now = self._clock()
            # Stable minimum gives FIFO within a class. Promote after 30s, even under steady chat traffic.
            contenders = [other for other in self._jobs if job.overlaps(other)]
            if any(other.running for other in contenders):
                return False
            first = min(contenders, key = lambda j: j.background and now - j.submitted < 30)
            if first is not job:
                return False
            job.running = True
            return True

    def _remove(self, job):
        with self._lock:
            self._jobs.remove(job)

    async def run(
        self, kind, work, *, devices = None, account = None, background = False,
        timeout = 120, check = None,
    ):
        """Run synchronous work off-loop. A cancelled caller cannot release a live worker's claim."""
        account = account or current_account_id()
        job = _Job(kind, account, None if devices is None else frozenset(devices), background, self._clock())
        with self._lock:
            if len(self._jobs) >= self._limit or sum(
                j.account == account for j in self._jobs
            ) >= self._per_account:
                raise HTTPException(429, "GPU queue full. Retry later.", headers = {"Retry-After": "5"})
            self._jobs.append(job)
        detached = False
        try:
            while True:
                if check is not None:
                    check()
                remaining = job.submitted + timeout - self._clock()
                if remaining <= 0:
                    raise HTTPException(503, "GPU busy. Retry later.", headers = {"Retry-After": "5"})
                if self._claim(job):
                    task = asyncio.create_task(asyncio.to_thread(work))
                    try:
                        return await asyncio.shield(task)
                    except asyncio.CancelledError:
                        detached = True

                        def finished(done):
                            self._remove(job)
                            if not done.cancelled():
                                done.exception()

                        task.add_done_callback(finished)
                        raise
                    except Busy:
                        with self._lock:
                            job.running = False
                await asyncio.sleep(min(0.05, remaining))
        finally:
            if not detached:
                self._remove(job)


scheduler = Scheduler()
