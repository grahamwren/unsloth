# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exclusive wall times for one Studio image load. Never retain paths, tensor names or events."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import monotonic
from typing import Iterator, Literal, Optional, get_args

from .image_load_watchdog import ImageLoadWatchdog

Stage = Literal[
    "preparing",
    "prefetching",
    "loading_pipeline",
    "reading_weights",
    "loading_quantized_weights",
    "materializing_weights",
    "quantization",
    "device_transfer",
    "attention",
    "compilation",
    "placement",
    "ready",
    "error",
]
STAGES = get_args(Stage)
_current: ContextVar[Optional[LoadStages]] = ContextVar("image_load_stages", default = None)


class LoadStages:
    """Owned by a single _LoadingState, so an old worker cannot advance its successor."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.watchdog = ImageLoadWatchdog()
        self._stage: Stage = "preparing"
        self._since = monotonic()
        self._seconds: dict[str, float] = {}

    def transition(self, stage: Stage) -> Stage:
        with self._lock:
            previous = self._stage
            if previous in ("ready", "error") or previous == stage or stage not in STAGES:
                return previous
            now = monotonic()
            self._seconds[previous] = self._seconds.get(previous, 0.0) + now - self._since
            self._stage, self._since = stage, now
            self.watchdog.progress(stage)
            return previous

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "load_stage": self._stage,
                "stage_elapsed_s": (
                    0.0 if self._stage in ("ready", "error") else monotonic() - self._since
                ),
                "stage_timings_s": self._seconds.copy(),
            }

    @contextmanager
    def pipeline(self) -> Iterator[None]:
        self.transition("loading_pipeline")
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)


@contextmanager
def load_stage(stage: Stage) -> Iterator[None]:
    """Time only the operation in scope. Resume its caller between shards and after fallbacks."""
    stages = _current.get()
    if stages is None:
        yield
        return
    previous = stages.transition(stage)
    try:
        yield
    finally:
        stages.transition(previous)


def tracking_load() -> bool:
    return _current.get() is not None
