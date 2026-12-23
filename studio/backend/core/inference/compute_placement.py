# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pure single-device placement over a supplied snapshot. No discovery or dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping


@dataclass(frozen = True)
class Device:
    node: str
    key: str


@dataclass(frozen = True)
class Resource:
    """One verified runtime/backend combination. Never union features across rows."""

    device: Device
    runtime: str
    backend: str | None
    pool: str
    features: frozenset[str] = frozenset()


@dataclass(frozen = True)
class MemoryPool:
    """One reading per (node, pool). Pending excludes allocations already reflected in free."""

    total_mib: int | None
    free_mib: int
    pending_mib: int = 0

    def __post_init__(self):
        if self.pending_mib < 0 or self.free_mib < 0:
            raise ValueError("Negative memory reading")
        if self.total_mib is not None and self.free_mib > self.total_mib:
            raise ValueError("Free memory exceeds capacity")


@dataclass(frozen = True)
class Requirements:
    device: Device | None = None
    runtime: str | None = None
    backend: str | None = None
    features: frozenset[str] = frozenset()
    memory_mib: int = 0

    def __post_init__(self):
        if self.memory_mib < 0:
            raise ValueError("Negative memory requirement")


@dataclass(frozen = True)
class Workload:
    kind: str
    requires: Requirements
    prefer: tuple[Device, ...] = ()


class Status(Enum):
    READY = "ready"
    BUSY = "busy"
    UNSUPPORTED = "unsupported"


@dataclass(frozen = True)
class Placement:
    status: Status
    resource: Resource | None = None


def place(
    work: Workload,
    resources: Iterable[Resource],
    pools: Mapping[tuple[str, str], MemoryPool],
    *,
    busy: frozenset[Device] = frozenset(),
) -> Placement:
    """Rank eligible rows in preference order, then inventory order. Never split a request."""
    need = work.requires
    status = Status.UNSUPPORTED
    rank = {device: i for i, device in enumerate(work.prefer)}
    for row in sorted(resources, key = lambda r: rank.get(r.device, len(work.prefer))):
        if need.device is not None and row.device != need.device:
            continue
        if need.runtime is not None and row.runtime != need.runtime:
            continue
        if need.backend is not None and row.backend != need.backend:
            continue
        if not need.features <= row.features:
            continue
        pool = pools.get((row.device.node, row.pool))
        if need.memory_mib:
            if pool is None or (pool.total_mib is not None and pool.total_mib < need.memory_mib):
                continue
            if pool.free_mib - pool.pending_mib < need.memory_mib:
                status = Status.BUSY
                continue
        if row.device in busy:
            status = Status.BUSY
            continue
        return Placement(Status.READY, row)
    return Placement(status)
