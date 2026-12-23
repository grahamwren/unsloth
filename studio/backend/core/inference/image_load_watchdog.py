# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Best-effort Python diagnostics for one Diffusers load. Requires a runnable Python
interpreter. Native-only threads and calls holding the GIL require external sampling.
"""

from __future__ import annotations

import logging
import sys
import threading
import time

logger = logging.getLogger(__name__)

_PHASES = frozenset(
    "starting planning resolving preflight preparing downloading prefetch loading load_pipeline "
    "transformer text_encoder vae quantizing placement compiling finalizing cleanup "
    "prefetching loading_pipeline reading_weights loading_quantized_weights materializing_weights "
    "quantization device_transfer attention compilation ready error".split()
)
_MAX_STALLS = 3
_MAX_FRAMES = 24

# Code metadata can itself contain user input (dynamic code, remote model files).
# Only emit literal labels, never arbitrary basenames, module names or co_names.
_FILES = frozenset(
    "diffusion diffusion_bnb_host_load diffusion_fast_load diffusion_memory "
    "diffusion_failed_load_cleanup diffusion_multigpu diffusion_component_fetch "
    "pipeline_utils modeling_utils modeling_loading_utils modeling_bnb_4bit "
    "quantizer_bnb_4bit modules functional module _tensor serialization "
    "big_modeling hooks dispatch threading futures _base thread".split()
)
_FUNCTIONS = frozenset(
    "_run_load _prefetch_and_load _prefetch_files load_pipeline from_pretrained "
    "load_sub_model load_state_dict _load_pretrained_model load_model_dict_into_meta "
    "create_quantized_param set_module_tensor_to_device dispatch_model _apply "
    "to cuda _quantize quantize_4bit forward synchronize empty_cache "
    "wait join result acquire _worker run".split()
)


def _worker_stack(ident: int) -> str:
    # Drop the process-wide frame map immediately. Never walk unrelated stacks
    # or retain frame references in a timer, log record or exception.
    frame = sys._current_frames().get(ident)
    stack = []
    while frame is not None and len(stack) < _MAX_FRAMES:
        code = frame.f_code
        filename = code.co_filename[-64:].replace("\\", "/").rsplit("/", 1)[-1]
        module = filename[:-3] if filename.endswith(".py") else "?"
        function = code.co_name
        stack.append(
            f"{module if module in _FILES else '?'}.{function if function in _FUNCTIONS else '?'}"
            f":{frame.f_lineno}"
        )
        frame = frame.f_back
    return " <- ".join(stack) or "unavailable"


class ImageLoadWatchdog:
    """Create one per load. Call start() on the worker, progress(stage) on phase
    changes, before_cancel() before signalling the worker, and close() in finally
    after cleanup. Use literal stages from _PHASES. Repeated stages do not reset
    the timeout. Cancellation snapshots synchronously and logs on the monitor,
    so no logging or joins run on the cancellation path. A committed cancellation
    record may drain after close(). All terminal calls are idempotent.
    """

    def __init__(self, *, stall_seconds: float = 120.0):
        self._timeout = stall_seconds
        self._changed = threading.Condition()
        self._monitor = None
        self._worker = None
        self._phase = "starting"
        self._generation = 0
        self._closed = False
        self._cancelled = False
        self._cancel_record = None

    def start(self) -> None:
        with self._changed:
            if self._closed or self._worker is not None:
                return
            self._monitor = threading.Thread(
                target = self._watch, name = "image-load-watchdog", daemon = True
            )
            self._worker = threading.current_thread()
            self._since = time.monotonic()
            try:
                self._monitor.start()
            except RuntimeError:
                self._closed = True
                self._worker = None

    def progress(self, stage: str) -> None:
        phase = stage if type(stage) is str and stage in _PHASES else "unknown"
        with self._changed:
            if self._closed or self._cancelled or phase == self._phase:
                return
            self._generation += 1
            self._phase = phase
            self._since = time.monotonic()
            self._changed.notify()

    def before_cancel(self) -> None:
        with self._changed:
            if self._worker is None:
                self._closed = True
                return
            if self._closed or self._cancelled:
                return
            self._cancelled = True
            worker, phase, since = self._worker, self._phase, self._since
        record = self._snapshot(worker, phase, since, "before_cancel")
        with self._changed:
            if not self._closed:
                self._cancel_record = record
                self._changed.notify()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._worker = None
            self._changed.notify()

    @staticmethod
    def _snapshot(worker, phase, since, reason):
        try:
            stack = _worker_stack(worker.ident)
            if worker.is_alive():
                elapsed = time.monotonic() - since
                return (reason, phase, elapsed, worker.ident, worker.native_id, stack)
        except Exception:  # Diagnostics must never derail cancellation or expose exception text.
            pass
        return None

    @staticmethod
    def _emit(record):
        if record:
            try:
                logger.warning(
                    "diffusion.image_load_watchdog reason=%s phase=%s elapsed_s=%.1f "
                    "thread_id=%d native_id=%d stack=%s",
                    *record,
                )
            except Exception:
                pass

    def _watch(self) -> None:
        reported = -1
        remaining = _MAX_STALLS
        while True:
            with self._changed:
                if self._closed or self._cancelled:
                    self._changed.wait_for(lambda: self._closed or self._cancel_record is not None)
                    break
                # Network transfers may advance for hours without a stage change.
                # Explicit cancellation still samples the worker during prefetch.
                if self._phase == "prefetching" or not remaining or reported == self._generation:
                    self._changed.wait()
                    continue
                delay = self._timeout - (time.monotonic() - self._since)
                if delay > 0:
                    self._changed.wait(delay)
                    continue
                reported = self._generation
                worker, phase, since = self._worker, self._phase, self._since

            record = self._snapshot(worker, phase, since, "stall")
            del worker
            with self._changed:
                if self._closed or self._cancelled or reported != self._generation:
                    continue
                remaining -= 1
            self._emit(record)
        self._emit(self._cancel_record)
