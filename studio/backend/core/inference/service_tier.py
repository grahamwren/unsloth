# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Client latency classes. They rank waiting work and never name a device, engine or price.

A queue on another kind of worker can reuse the same contract: rank its waiters with
``next_in_line`` and report grants with ``record_grant``.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Literal, Optional

from fastapi import HTTPException
import studio_telemetry as telemetry
from utils.lazy_model import BaseModel
from pydantic import ConfigDict, Field, ValidationError

from utils.account_context import current_account_id

DEFAULT, FLEX, PRIORITY = "default", "flex", "priority"
HEADER = "X-Unsloth-Service-Tier"

BACKGROUND_AGING_S = 30
# Below the 30s admission limit of every tiered endpoint, so deferred work is promoted before it expires.
AGING_S = 10
MAX_BYPASSES = 3

PRIORITY_LIMIT_ENV = "UNSLOTH_PRIORITY_REQUESTS_PER_ACCOUNT"
DEFAULT_PRIORITY_LIMIT = 2


class AdmissionFields(BaseModel):
    """Request fields shared by every tiered endpoint."""

    model_config = ConfigDict(strict = True)
    service_tier: Optional[Literal["auto", "default", "flex", "priority"]] = Field(
        default = None,
        description = "Latency preference while queued. Omit or send auto for the server's normal order.",
    )
    max_queue_ms: Optional[int] = Field(
        default = None,
        ge = 1,
        description = "Give up if work has not started in time. It can only shorten the server's own limit.",
    )


@dataclass(frozen = True)
class Admission:
    """What a client asked for and the tier that server policy granted."""

    tier: str = DEFAULT
    requested: Optional[str] = None
    max_queue_ms: Optional[int] = None

    @property
    def managed(self):
        """False when the request must behave exactly as if tiers did not exist."""
        return self.requested not in (None, "auto") or self.max_queue_ms is not None

    @property
    def reported(self):
        return None if self.requested is None else self.tier

    @property
    def headers(self):
        return {} if self.requested is None else {HEADER: self.tier}

    def queue_limit(self, server_s):
        """A client may leave the queue early. It can never wait longer than the server allows."""
        if self.max_queue_ms is None:
            return server_s
        # Compare integers first. An arbitrarily large JSON integer overflows a float.
        return min(self.max_queue_ms, int(server_s * 1000)) / 1000


AUTO = Admission()


def admission(fields: AdmissionFields):
    requested = fields.service_tier
    return Admission(
        DEFAULT if requested in (None, "auto") else requested, requested, fields.max_queue_ms
    )


def parse(body):
    """For endpoints that accept unknown fields, so only these two are validated."""
    if not isinstance(body, dict):
        return AUTO
    try:
        return admission(
            AdmissionFields.model_validate(
                {name: body[name] for name in AdmissionFields.model_fields if name in body}
            )
        )
    except ValidationError as exc:
        rule = {
            "service_tier": "must be auto, default, flex or priority",
            "max_queue_ms": "must be a positive integer",
        }
        name = exc.errors()[0]["loc"][0]
        raise HTTPException(400, f"'{name}' {rule[name]}.") from None


def without_fields(body):
    """Drop scheduling fields before a body leaves Studio. Providers may bill for a tier."""
    return {name: value for name, value in body.items() if name not in AdmissionFields.model_fields}


def priority_limit():
    try:
        return max(0, int(os.environ.get(PRIORITY_LIMIT_ENV, "")))
    except ValueError:
        return DEFAULT_PRIORITY_LIMIT


_priority: dict[str, int] = {}
_lock = threading.Lock()


@contextmanager
def admit(requested: Admission):
    """Apply server policy for one request. Excess priority runs as default instead of failing."""
    account = current_account_id()
    held = False
    if requested.tier == PRIORITY:
        with _lock:
            held = _priority.get(account, 0) < priority_limit()
            if held:
                _priority[account] = _priority.get(account, 0) + 1
    granted = requested if held or requested.tier != PRIORITY else replace(requested, tier = DEFAULT)
    try:
        yield granted
    except HTTPException as exc:
        if granted.headers:
            exc.headers = {**(exc.headers or {}), **granted.headers}
        raise
    finally:
        if held:
            with _lock:
                _priority[account] -= 1
                if not _priority[account]:
                    del _priority[account]


def next_in_line(waiting, now):
    """Pick from ``waiting``, which must be in submission order.

    Each item has ``tier``, ``background``, ``submitted`` and ``bypassed``. Flex and
    background work yields until it ages, then competes in order. Priority goes ahead
    unless that work is older and has already waited or been passed over long enough.
    """

    def deferred(item):
        age = now - item.submitted
        return (item.background and age < BACKGROUND_AGING_S) or (
            item.tier == FLEX and age < AGING_S
        )

    urgent = next((item for item in waiting if item.tier == PRIORITY), None)
    ordinary = min((item for item in waiting if item.tier != PRIORITY), key = deferred, default = None)
    if urgent is None or ordinary is None:
        return urgent or ordinary
    overdue = now - ordinary.submitted >= AGING_S or ordinary.bypassed >= MAX_BYPASSES
    older = next(item for item in waiting if item in (urgent, ordinary)) is ordinary
    return ordinary if overdue and older else urgent


def record_grant(granted, waiting):
    """Count each time priority work overtakes an older waiter."""
    if granted.tier == PRIORITY:
        for item in waiting:
            if item is granted:
                return
            if item.tier != PRIORITY:
                item.bypassed += 1


@dataclass(eq = False)
class _Waiter:
    admission: Admission
    account: str
    capacity: int
    # Untiered requests to a server with its own queue wait here only behind tiered ones.
    bounded: bool
    submitted: float
    granted: asyncio.Future
    background: bool = False
    bypassed: int = 0
    claimed_at: Optional[float] = None
    schedule_id: str = field(default_factory = lambda: uuid.uuid4().hex)
    trace: object = telemetry.OFF

    @property
    def tier(self):
        return self.admission.tier


class TierGate:
    """Concurrency gate for work without a scheduler lease. Use it from one event loop."""

    def __init__(
        self,
        *,
        limit = 64,
        per_account = 16,
        clock = time.monotonic,
    ):
        self._limit = limit
        self._per_account = per_account
        self._clock = clock
        self._waiting: list[_Waiter] = []
        self._active: list[_Waiter] = []

    @property
    def idle(self):
        return not self._waiting and not self._active

    def _dispatch(self):
        while self._waiting:
            item = next_in_line(self._waiting, self._clock())
            if item.bounded and len(self._active) >= item.capacity:
                return
            record_grant(item, self._waiting)
            self._waiting.remove(item)
            self._active.append(item)
            item.claimed_at = self._clock()
            item.trace.granted()
            item.granted.set_result(None)

    async def acquire(
        self,
        admission,
        capacity,
        *,
        check,
        timeout = None,
        bounded = True,
    ):
        """Return a lease for ``release``. ``timeout`` ends only the wait, never granted work."""
        account = current_account_id()
        trace = telemetry.queued("embedding", kind = "embedding", tier = admission.tier)
        if admission.managed:
            queued = [item for item in self._waiting if item.admission.managed]
            if (
                len(queued) >= self._limit
                or sum(item.account == account for item in queued) >= self._per_account
            ):
                trace.finish(outcome = "rejected", error_type = "queue_full")
                raise HTTPException(429, "Queue full. Retry later.", headers = {"Retry-After": "5"})
        item = _Waiter(
            admission,
            account,
            capacity,
            bounded,
            self._clock(),
            asyncio.get_running_loop().create_future(),
            trace = trace,
        )
        self._waiting.append(item)
        self._dispatch()
        if not item.granted.done():
            trace.blocked("slots_busy")
        try:
            while not item.granted.done():
                left = None if timeout is None else item.submitted + timeout - self._clock()
                if left is not None and left <= 0:
                    trace.expect("timeout")
                    raise HTTPException(
                        503, "Queue wait expired. Retry later.", headers = {"Retry-After": "5"}
                    )
                await asyncio.wait(
                    {item.granted}, timeout = 0.25 if left is None else min(0.25, left)
                )
                if not item.granted.done():
                    await check()
            # A slot can become available after the deadline but before the
            # event loop wakes the timeout callback. Do not start stale work.
            if timeout is not None and item.claimed_at >= item.submitted + timeout:
                trace.expect("timeout")
                raise HTTPException(
                    503, "Queue wait expired. Retry later.", headers = {"Retry-After": "5"}
                )
            return item
        except BaseException as exc:
            trace.finish(exc)
            if item in self._waiting:
                self._waiting.remove(item)
                self._dispatch()
            else:
                self.release(item)
            raise

    def release(self, item):
        self._active.remove(item)
        item.trace.finish()
        self._dispatch()


_gates: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
RESIDENT, EMBEDDER = "resident", "embedder"


def gate(kind, server = None):
    """One gate per event loop and queue. Idle gates go away, since a server's address changes on reload."""
    with _lock:
        gates = _gates.setdefault(asyncio.get_running_loop(), {})
        for key in [key for key, value in gates.items() if value.idle]:
            del gates[key]
        return gates.setdefault((kind, server), TierGate())


def schedule(account):
    """Read-only Monitor rows for tiered embeddings outside the lease scheduler."""
    from core.inference.schedule import job

    with _lock:
        gates = [
            (kind, value) for loop in list(_gates.values()) for (kind, _), value in loop.items()
        ]
    rows = []
    for kind, value in gates:
        # A running resident request already has a generation row.
        items = [*value._waiting, *(value._active if kind == EMBEDDER else ())]
        for item in items:
            if not item.admission.managed or (account is not None and item.account != account):
                continue
            row = job(
                "tier",
                item.schedule_id,
                "embedding",
                value._clock(),
                item.submitted,
                item.claimed_at,
            )
            if item.admission.reported:
                row["service_tier"] = item.admission.reported
            if account is None and item.claimed_at is None:
                row["reason"] = "Waiting for an embedding slot."
            rows.append(row)
    return rows
