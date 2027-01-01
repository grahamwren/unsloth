# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``studio.inference`` for the routes: what ran, where, and how it ended.

Chat and embedding requests are measured by the API monitor, which already sees their first token,
usage and end on every path. Everything else uses ``measured`` or ``traced``.
"""

from __future__ import annotations

import asyncio
import functools
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

import httpx

import studio_telemetry as telemetry
from studio_telemetry.signals import classify

OPERATION = "studio.inference"
_MAX_TOKENS = 1 << 40

# By name, because importing these classes would load their engines.
_CANCELLED = {
    "AudioGenerationCancelledError",
    "ClientDisconnect",
    "LlamaAdmissionCancelled",
    "SttLoadCancelledError",
    "SttTranscriptionCancelledError",
    "_NonStreamingRequestCancelled",
}
_TIMED_OUT = {"LlamaAdmissionTimeout"}
_STATUS = {
    "ContextBudgetExceeded": 400,
    "GpuBusyForAnotherAccountError": 409,
    "LlamaAdmissionQueueFull": 429,
}

_current: ContextVar[Any] = ContextVar("inference_telemetry_current", default = None)


class Refused(Exception):
    """Stands for an HTTP status where no exception exists, such as an upstream reply."""

    def __init__(self, status_code: int):
        super().__init__()
        self.status_code = status_code


def _is_image_stop(error) -> bool:
    # The image engines report Stop as a plain RuntimeError or a 409 with this exact text.
    families = sys.modules.get("core.inference.diffusion_families")
    text = getattr(families, "DIFFUSION_CANCELLED_MSG", None)
    return text is not None and text in (getattr(error, "detail", None), str(error))


def normalized(error, _depth = 0):
    """An equivalent of ``error`` that telemetry's ``classify`` understands. Nothing in it is exported."""
    if error is None:
        return None
    if type(error) is int:
        return normalized(Refused(error))
    if not isinstance(error, BaseException):
        return RuntimeError()
    names = {cls.__name__ for cls in type(error).__mro__}
    if names & _CANCELLED or _is_image_stop(error):
        return asyncio.CancelledError()
    if names & _TIMED_OUT or isinstance(error, httpx.TimeoutException):
        return TimeoutError()
    if isinstance(error, httpx.HTTPStatusError):
        return normalized(Refused(error.response.status_code))
    if isinstance(error, httpx.TransportError):
        return ConnectionError()
    for name in names & _STATUS.keys():
        return Refused(_STATUS[name])
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        return error
    # Routes answer 409, 502 or 503 for a stop, a timeout or a lost connection. Look behind the status.
    cause = error.__cause__ or error.__context__
    if cause is not None and _depth < 4:
        cause = normalized(cause, _depth + 1)
        outcome, kind = classify(cause)
        if outcome == "cancelled" or (
            status >= 500 and (outcome == "timeout" or kind in ("connection", "out_of_memory"))
        ):
            return cause
    return Refused(429) if status == 529 else error


def finish(operation, error = None) -> None:
    operation.finish(normalized(error))


def finish_failed(operation, cause = None) -> None:
    """For code that reports a failure without raising. ``cause`` is an exception or an HTTP status."""
    error = cause if cause is not None else sys.exc_info()[1]
    operation.finish(normalized(error) if error is not None else RuntimeError())


def record_tokens(operation, direction: str, count) -> None:
    """Only counts that an engine or provider reported. A missing or zero count is not sent."""
    if type(count) is int and 0 < count <= _MAX_TOKENS:
        operation.measure("studio.inference.tokens", count, direction = direction)


def record_ttft(operation, seconds: Optional[float]) -> None:
    if seconds is not None and seconds >= 0:
        operation.measure("studio.inference.ttft", seconds)


@contextmanager
def measured(kind: str, **dims):
    """Measure a block. Never hold it open across a ``yield`` of an async generator."""
    operation = telemetry.start(OPERATION, kind = kind, **dims)
    token = _current.set(operation)
    try:
        with operation.attached():
            yield operation
    except BaseException as exc:
        finish(operation, exc)
        raise
    finally:
        _current.reset(token)
    finish(operation)


def traced(kind: str, **dims):
    """``measured`` around an async function."""

    def decorate(function):
        @functools.wraps(function)
        async def wrapper(*args, **kwargs):
            with measured(kind, **dims):
                return await function(*args, **kwargs)

        return wrapper

    return decorate


def describe(**dims) -> None:
    """Add what the running ``measured`` block has learned, such as its engine."""
    operation = _current.get()
    if operation is not None:
        operation.set(**{name: value for name, value in dims.items() if value is not None})


def record_usage(usage) -> None:
    """The running block's token counts, from an OpenAI or System One ``usage`` object."""
    operation = _current.get()
    if operation is None or not isinstance(usage, dict):
        return
    for direction, names in (
        ("input", ("input_tokens", "prompt_tokens")),
        ("output", ("output_tokens", "completion_tokens")),
    ):
        record_tokens(operation, direction, next((usage[n] for n in names if usage.get(n)), None))
