# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Collection, Optional

from utils.account_context import current_account_id

# Keyed by handle: a tool continuation can register before the previous leg unregisters.
_ACTIVE: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
# A generation registering late for a fenced account starts cancelled.
_FENCED: set[str] = set()
# (account, thread) -> what runs once the thread's last generation has left.
_AT_END: dict[tuple[str, Optional[str]], Callable[[list], None]] = {}


_COUNTING_PROMPT = object()


class ActiveGeneration:
    __slots__ = (
        "thread_id",
        "run_id",
        "cancel_event",
        "model",
        "kind",
        "account_id",
        "external",
        "_handle",
        "_borrowed",
        "resource_ids",
        "reservation",
        "llama",
        "standard_load",
        "service_tier",
    )

    def __init__(
        self,
        cancel_event: threading.Event,
        *,
        thread_id: Optional[str] = None,
        run_id: Optional[str] = None,
        model: Optional[str] = None,
        kind: str = "chat",
        account_id: Optional[str] = None,
        external: bool = False,
        resource_ids: tuple[str, ...] = (),
    ):
        self.account_id = account_id or current_account_id()
        self.external = external
        self.resource_ids = resource_ids
        self.reservation = None
        self.llama = None
        self.standard_load = None
        self.thread_id = thread_id or None
        self.run_id = run_id or None
        self.cancel_event = cancel_event
        self.model = model or None
        self.kind = kind
        self.service_tier: Optional[str] = None
        self._handle: Optional[str] = None
        self._borrowed = False

    def __enter__(self) -> "ActiveGeneration":
        with _LOCK:
            # Borrow the supervisor's pre-load registration when event and run are reused.
            if self.run_id:
                for entry in _ACTIVE.values():
                    if (
                        entry["run_id"] != self.run_id
                        or entry["event"] is not self.cancel_event
                        or entry["account_id"] != self.account_id
                    ):
                        continue
                    if self.thread_id:
                        entry["thread_id"] = self.thread_id
                    if self.model:
                        entry["model"] = self.model
                    if self.kind:
                        entry["kind"] = self.kind
                    # Supervisor refreshes carry no placement or admission information.
                    if (
                        self.resource_ids
                        or self.llama is not None
                        or self.standard_load is not None
                        or self.reservation is not None
                    ):
                        entry["resource_ids"] = self.resource_ids
                        entry["reservation"] = self.reservation
                        entry["llama"] = self.llama
                        entry["standard_load"] = self.standard_load
                    self._handle = entry["handle"]
                    self._borrowed = True
                    return self
            self._handle = uuid.uuid4().hex
            _ACTIVE[self._handle] = {
                "handle": self._handle,
                "resource_ids": self.resource_ids,
                "reservation": self.reservation,
                "llama": self.llama,
                "standard_load": self.standard_load,
                "service_tier": self.service_tier,
                "submitted": time.monotonic(),
                "thread_id": self.thread_id,
                "run_id": self.run_id,
                "model": self.model,
                "kind": self.kind,
                "account_id": self.account_id,
                "external": self.external,
                "started_at": time.time(),
                "event": self.cancel_event,
            }
            if self.account_id in _FENCED:
                self.cancel_event.set()
        return self

    def counting_prompt(self, llama):
        """Register for cancellation before admission without claiming a busy slot."""
        self.reservation = _COUNTING_PROMPT
        self.llama = llama

    def attach_reservation(self, reservation, llama):
        """Streaming chat registers for cancellation before counting the prompt."""
        with _LOCK:
            entry = _ACTIVE.get(self._handle)
            if entry is not None:
                entry["reservation"] = reservation
                entry["llama"] = llama

    def __exit__(self, *exc) -> bool:
        if self._borrowed:
            self._borrowed = False
            self._handle = None
            return False
        handle, self._handle = self._handle, None
        if handle is not None:
            then = None
            with _LOCK:
                entry = _ACTIVE.pop(handle, None)
                if entry is not None and _AT_END:
                    key = entry["account_id"], entry["thread_id"]
                    if key[1] not in _running(key[0]):
                        then = _AT_END.pop(key, None)
            if then is not None:
                then([entry["thread_id"]])
        return False


def _running(account_id: str) -> set[Optional[str]]:
    """Call with _LOCK held."""
    return {e["thread_id"] for e in _ACTIVE.values() if e["account_id"] == account_id}


def when_idle(thread_ids: Collection[Optional[str]], then: Callable[[list], None]) -> None:
    """Calls ``then`` with the idle threads now, and with each other one when its last generation ends."""
    account_id = current_account_id()
    with _LOCK:
        running = _running(account_id)
        _AT_END.update({(account_id, id): then for id in thread_ids if id in running})
    then([id for id in thread_ids if id not in running])


def _matching(
    account_id: Optional[str],
    exclude: Collection[threading.Event],
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    return [
        e
        for e in _ACTIVE.values()
        if (account_id is None or e["account_id"] == account_id)
        and e["event"] not in exclude
        and (only is None or e["event"] in only)
        and (include_external or not e["external"])
    ]


# Messages wait outside the swap guard. Observe them without registering
# a cancellation handle or preventing a model swap before admission.
_MESSAGES = {}


def begin_messages(event, reservation, llama):
    key = uuid.uuid4().hex
    with _LOCK:
        _MESSAGES[key] = (current_account_id(), event, time.monotonic(), reservation, llama)
    return key


def end_messages(key):
    with _LOCK:
        _MESSAGES.pop(key, None)


def schedule(
    account_id,
    residents = None,
    standard = None,
):
    from core.inference.schedule import job, llama_resources

    with _LOCK:
        messages = {
            (account, event): (key, "messages", submitted, (), reservation, llama, None, None)
            for key, (account, event, submitted, reservation, llama) in _MESSAGES.items()
            if account_id is None or account == account_id
        }
        rows = [
            (
                e["handle"],
                e["kind"],
                e["submitted"],
                e["resource_ids"],
                e["reservation"],
                e["llama"],
                e["standard_load"],
                e["service_tier"],
            )
            for e in _matching(account_id, (), include_external = False)
            if (e["account_id"], e["event"]) not in messages
        ]
        rows.extend(messages.values())
    now = time.monotonic()
    jobs = []
    holders, waiting = {}, []
    for key, kind, submitted, resources, reservation, llama, load, tier in rows:
        # Reading the timestamp must never consume a grant from the serving loop.
        start = (
            None
            if reservation is _COUNTING_PROMPT
            else getattr(reservation, "admitted_at", submitted)
        )
        if start is not None:
            start = max(start, submitted)
        if llama is not None:
            resources = llama_resources(llama)
        worker = standard.get(load) if standard and load else None
        if worker:
            resources, model = worker
        row = job("generation", key, kind, now, submitted, start, resources)
        if tier:
            row["service_tier"] = tier
        jobs.append(row)
        if account_id is not None:
            continue
        if reservation is _COUNTING_PROMPT:
            row["reason"] = "Counting prompt tokens before model admission."
        if worker:
            row.update(model_id = model["id"], model_label = model["name"])
        if hasattr(reservation, "schedule_status"):
            reason, held, blocked = reservation.schedule_status()
            if reason:
                row["reason"] = reason
            if held is not None:
                holders.setdefault(held, []).append(row["id"])
            if blocked is not None:
                waiting.append((row, blocked))
            if getattr(llama, "base_url", None) and not reservation.targets_server(llama.base_url):
                # A waiting Messages request may outlive the server it queued on.
                row["resource_ids"] = []
                continue
            if start is not None and held is None and reason:
                continue
        if residents is not None and llama is not None:
            resident = residents.get(id(llama))
            if resident is not None and resident[0] is getattr(llama, "_process", None):
                # Raw completions bypass admission. Its count would understate this server's work.
                if reservation is None:
                    resident[1].pop("busy_slots", None)
                row.update(model_id = resident[1]["id"], model_label = resident[1]["name"])
    for row, queue in waiting:
        if queue in holders:
            row["blocked_by"] = holders[queue]
    return jobs


def snapshot(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    """account_id=None is for shutdown or the arbiter."""
    with _LOCK:
        entries = _matching(account_id, exclude, only, include_external = include_external)
    entries.sort(key = lambda e: e["started_at"])
    return [
        {
            "handle": e["handle"],
            "thread_id": e["thread_id"],
            "run_id": e["run_id"],
            "model": e["model"],
            "kind": e["kind"],
            "account_id": e["account_id"],
            "started_at": e["started_at"],
        }
        for e in entries
    ]


def active_thread_ids(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    only: Optional[Collection[threading.Event]] = None,
    *,
    include_external: bool = True,
) -> list[str]:
    seen: list[str] = []
    for e in snapshot(account_id, exclude, only, include_external = include_external):
        tid = e["thread_id"]
        if tid and tid not in seen:
            seen.append(tid)
    return seen


def count(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    *,
    include_external: bool = True,
) -> int:
    with _LOCK:
        if account_id is None and not exclude and include_external:
            return len(_ACTIVE)
        return len(_matching(account_id, exclude, include_external = include_external))


def foreign_count(account_id: str) -> int:
    with _LOCK:
        return sum(
            1 for e in _ACTIVE.values() if e["account_id"] != account_id and not e["external"]
        )


def cancel_all(
    account_id: Optional[str] = None,
    exclude: Collection[threading.Event] = (),
    *,
    include_external: bool = True,
) -> int:
    """Request callers must pass account_id; None cancels every account, for shutdown."""
    with _LOCK:
        events = [
            e["event"] for e in _matching(account_id, exclude, include_external = include_external)
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def cancel_thread(thread_id: str, account_id: Optional[str] = None) -> int:
    """thread ids are client-chosen, so cancellation is scoped by account."""
    if not thread_id:
        return 0
    scope = account_id or current_account_id()
    with _LOCK:
        events = [
            e["event"]
            for e in _ACTIVE.values()
            if e["thread_id"] == thread_id and e["account_id"] == scope
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def cancel_run(run_id: str, account_id: Optional[str] = None) -> int:
    if not run_id:
        return 0
    scope = account_id or current_account_id()
    with _LOCK:
        events = [
            e["event"]
            for e in _ACTIVE.values()
            if e["run_id"] == run_id and e["account_id"] == scope
        ]
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    return len(events)


def fence(account_id: str) -> None:
    """Work registering after cancel_all is cancelled on entry."""
    with _LOCK:
        _FENCED.add(account_id)


def lift_fence(account_id: str) -> None:
    with _LOCK:
        _FENCED.discard(account_id)


def fenced(account_id: str) -> bool:
    with _LOCK:
        return account_id in _FENCED


def reset_for_tests() -> None:
    with _LOCK:
        _ACTIVE.clear()
        _MESSAGES.clear()
        _FENCED.clear()
        _AT_END.clear()
