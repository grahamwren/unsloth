# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Outcomes and byte counts of MCP tool calls and media transfers, for studio_telemetry. An error is
reported by its type or an HTTP status, never by its text, which can quote a path or a signed URL."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, TypeVar, Union

from fastmcp.exceptions import DisabledError, FastMCPError, NotFoundError, ValidationError
from fastmcp.server.middleware import Middleware

import studio_telemetry
from studio_telemetry import signals

Cause = Union[int, type[BaseException]]
_E = TypeVar("_E", bound = BaseException)
_ATTRIBUTE = "_telemetry_cause"
# Tool errors wrap at most a few others.
_MAX_DEPTH = 8


class _Answered(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__()
        self.status_code = status_code


def because(error: _E, cause: Cause) -> _E:
    """Say what a worded error stands for: an HTTP status, or the exception type behind it."""
    setattr(error, _ATTRIBUTE, cause)
    return error


def cause_of(error: BaseException) -> Optional[Cause]:
    return getattr(error, _ATTRIBUTE, None)


def remote_status(status: int) -> int:
    """499 means that Studio's own caller left, which another server cannot say."""
    return 400 if status == 499 else status


def _result(error: Optional[BaseException]) -> tuple[Optional[BaseException], Optional[str]]:
    """What ``finish`` takes. A tool error that says nothing more is an error with no type."""
    if error is None:
        return None, None
    for _ in range(_MAX_DEPTH):
        cause = cause_of(error)
        if isinstance(cause, int):
            return _Answered(cause), None
        if cause is not None:
            return cause(), None
        if isinstance(error, (NotFoundError, DisabledError)):
            return _Answered(404), None
        if isinstance(error, ValidationError):
            return _Answered(422), None
        if not isinstance(error, FastMCPError):
            return error, None
        if error.__cause__ is None:
            break
        error = error.__cause__
    return None, "error"


class ToolTelemetry(Middleware):
    """Add it first, so that it also sees the calls other middleware refuses."""

    async def on_call_tool(self, context, call_next):
        # A name that is not registered is sent as "other".
        call = studio_telemetry.start("studio.mcp.tool", tool = context.message.name)
        try:
            with call.attached():
                result = await call_next(context)
        except BaseException as exc:
            call.finish(*_result(exc))
            raise
        call.finish(outcome = "error" if getattr(result, "is_error", False) else None)
        return result


class Transfer:
    """``bytes`` counts the body only, and keeps what moved before a failure."""

    def __init__(self, operation) -> None:
        self._operation = operation
        self.bytes = 0

    def handed_off(self) -> None:
        self._operation.set(reason = "handoff")

    def _finish(self, error: Optional[BaseException] = None) -> None:
        error, outcome = _result(error)
        self._operation.set(outcome = outcome or signals.classify(error)[0])
        self._operation.measure("studio.media.transfer.bytes", self.bytes)
        self._operation.finish(error, outcome)


@contextmanager
def transfer(direction: str, kind: str) -> Iterator[Transfer]:
    """One file to or from another server. That server never gets a trace header."""
    operation = studio_telemetry.start("studio.media.transfer", direction = direction, kind = kind)
    moved = Transfer(operation)
    try:
        with operation.attached():
            yield moved
    except BaseException as exc:
        moved._finish(exc)
        raise
    moved._finish()


class CountedBody:
    """An HTTP response whose ``read1`` adds to a transfer."""

    def __init__(self, response, moved: Transfer) -> None:
        self._response = response
        self._moved = moved

    def __getattr__(self, name):
        return getattr(self._response, name)

    def read1(self, size: int = -1) -> bytes:
        chunk = self._response.read1(size)
        self._moved.bytes += len(chunk)
        return chunk
