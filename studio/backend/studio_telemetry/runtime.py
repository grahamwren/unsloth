# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Helpers for instrumented code. Nothing here blocks, connects or raises into the caller's work."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

from . import signals

# Set by sdk.startup() in the server process only. Workers never set it.
_active: Optional["Runtime"] = None
# Studio's own, not OpenTelemetry's current span. FastMCP and the MCP SDK copy that one into requests
# to MCP servers that users add.
_context: ContextVar[Any] = ContextVar("studio_telemetry_context", default = None)


class Runtime:
    """One set of private providers. The OpenTelemetry globals stay untouched."""

    def __init__(
        self,
        tracer_provider,
        meter_provider,
        version = "",
    ):
        from opentelemetry.context import Context
        from opentelemetry.trace import Status, StatusCode

        self.tracer_provider = tracer_provider
        self.meter_provider = meter_provider
        self.version = version
        self.root = Context()
        self.failed = Status(StatusCode.ERROR)
        self.tracer = tracer_provider.get_tracer("unsloth.studio", version)
        meter = meter_provider.get_meter("unsloth.studio", version)
        self.meter = meter
        self.instruments = {}
        for name, (shape, unit, _) in signals.METRICS.items():
            if shape == "histogram":
                self.instruments[name] = meter.create_histogram(
                    name,
                    unit = unit,
                    explicit_bucket_boundaries_advisory = signals.BYTES
                    if unit == "By"
                    else signals.SECONDS,
                )
            elif shape == "updown":
                self.instruments[name] = meter.create_up_down_counter(name, unit = unit)
            else:
                self.instruments[name] = meter.create_counter(name, unit = unit)

    def emit(
        self,
        name,
        value,
        dims,
        context = None,
    ):
        """``dims`` is already clean."""
        allowed = signals.METRICS[name][2]
        attributes = {signals.attribute(k): v for k, v in dims.items() if k in allowed}
        instrument = self.instruments[name]
        send = instrument.record if hasattr(instrument, "record") else instrument.add
        send(value, attributes, context = context or _context.get() or self.root)

    def span(
        self,
        name,
        dims,
        parent = None,
        start_ns = None,
        kind = None,
    ):
        from opentelemetry.trace import SpanKind
        return self.tracer.start_span(
            name,
            context = parent or self.root,
            kind = kind or SpanKind.INTERNAL,
            attributes = {signals.attribute(k): v for k, v in dims.items()},
            start_time = start_ns,
        )

    def within(
        self,
        span,
        parent = None,
    ):
        from opentelemetry.trace import set_span_in_context
        return set_span_in_context(span, parent or self.root)

    def close(
        self,
        span,
        dims,
        end_ns = None,
    ):
        for name in ("outcome", "error.type"):
            if name in dims:
                span.set_attribute(signals.attribute(name), dims[name])
        if dims.get("outcome") in ("error", "timeout"):
            span.set_status(self.failed)
        span.end(end_ns)


def enabled() -> bool:
    return _active is not None


def _result(
    error,
    outcome,
    error_type = None,
):
    found, kind = signals.classify(error)
    if error_type is not None:
        return signals.clean({"outcome": outcome or found, "error.type": error_type})
    if outcome is not None and outcome != found:
        found = outcome
        kind = "timeout" if outcome == "timeout" else kind if outcome != "ok" else None
    if found == "cancelled":
        kind = None
    return signals.clean({"outcome": found, "error.type": kind})


@contextmanager
def attached(context):
    """Make a context from ``capture()`` the parent of what runs inside."""
    if context is None:
        yield
        return
    with _attach(context):
        yield


@contextmanager
def _attach(context):
    token = _context.set(context)
    try:
        yield
    finally:
        try:
            _context.reset(token)
        except ValueError:  # An async generator can be closed from another context.
            pass


def detached():
    """For a worker that one request starts and many share. It must not keep the first one's trace."""
    return _attach(None)


def capture():
    """The current parent, to keep with work that another task or thread will run."""
    return _context.get() if _active is not None else None


class Operation:
    """A span plus its duration metric. ``finish`` counts once, from any thread."""

    def __init__(self, runtime, name, dims):
        self._runtime = runtime
        self._name = name
        self._dims = signals.clean(dims)
        self._parent = _context.get()
        self._span = runtime.span(name, self._dims, self._parent)
        self._started = time.monotonic()
        self._lock = threading.Lock()
        self._finished = False
        self.context = runtime.within(self._span, self._parent)

    def set(self, **dims):
        """Dimensions learned after the start, such as the engine."""
        found = signals.clean(dims)
        self._dims.update(found)
        for name, value in found.items():
            self._span.set_attribute(signals.attribute(name), value)

    def measure(self, metric, value, **dims):
        """Record a metric with this operation's dimensions, and put the number on its span."""
        found = signals.clean(dims)
        self._runtime.emit(metric, value, {**self._dims, **found}, self.context)
        self._span.set_attribute(".".join((metric, *found.values())), value)

    def attached(self):
        return attached(self.context)

    def finish(
        self,
        error = None,
        outcome = None,
        error_type = None,
    ):
        with self._lock:
            if self._finished:
                return
            self._finished = True
        self._dims.update(_result(error, outcome, error_type))
        self._runtime.emit(
            signals.OPERATIONS[self._name],
            time.monotonic() - self._started,
            self._dims,
            self.context,
        )
        self._runtime.close(self._span, self._dims)


class Job:
    """Work that waits for a turn: a ``studio.job`` span with a ``studio.queue.wait`` child.

    Call ``finish`` on every path. It counts once, and the gauges rely on it.
    """

    def __init__(self, runtime, dims, trace):
        self._runtime = runtime
        self._dims = signals.clean(dims)
        self._parent = _context.get()
        self._span = self.context = None
        self._submitted, self._submitted_ns = time.monotonic(), time.time_ns()
        if trace:
            self._span = runtime.span("studio.job", self._dims, self._parent, self._submitted_ns)
            self.context = runtime.within(self._span, self._parent)
        self._lock = threading.Lock()
        self._state = "waiting"
        self._granted = None
        self._waited = False
        self._reasons = set()
        self._expected = None
        self._gauge("studio.queue.waiting", 1)

    def _gauge(self, name, change):
        self._runtime.emit(name, change, self._dims, self.context)

    def _end_wait(self, at, at_ns, outcome):
        if self._waited:
            return
        self._waited = True
        dims = {**self._dims, "outcome": outcome}
        self._runtime.emit(
            "studio.queue.wait.duration", max(0, at - self._submitted), dims, self.context
        )
        if self._span is not None:
            wait = self._runtime.span(
                "studio.queue.wait", self._dims, self.context, self._submitted_ns
            )
            self._runtime.close(wait, dims, max(at_ns, self._submitted_ns))

    def blocked(self, reason):
        """Why the job could not start. Counted once per job and reason, however often it is polled."""
        with self._lock:
            if self._state != "waiting" or reason in self._reasons:
                return
            self._reasons.add(reason)
        self._runtime.emit(
            "studio.queue.contention",
            1,
            {**self._dims, **signals.clean({"reason": reason})},
            self.context,
        )

    def granted(self, *, final = True):
        """``final = False`` when the job may still find its resource busy and call ``returned``.
        A later plain call then ends the wait, at the time of the first."""
        with self._lock:
            if self._state == "active" and final:
                self._end_wait(*self._granted, "ok")
            if self._state != "waiting":
                return
            self._state = "active"
            self._granted = time.monotonic(), time.time_ns()
            self._gauge("studio.queue.waiting", -1)
            self._gauge("studio.queue.active", 1)
            if final:
                self._end_wait(*self._granted, "ok")

    def returned(self, reason):
        with self._lock:
            if self._state != "active":
                return
            self._state = "waiting"
            self._gauge("studio.queue.active", -1)
            self._gauge("studio.queue.waiting", 1)
        self.blocked(reason)

    def expect(self, outcome):
        """Name the outcome where the error alone does not, such as an expired wait."""
        self._expected = outcome

    def attached(self):
        return attached(self.context)

    def finish(
        self,
        error = None,
        outcome = None,
        error_type = None,
    ):
        with self._lock:
            if self._state == "finished":
                return
            was, self._state = self._state, "finished"
            result = _result(error, outcome or self._expected, error_type)
            now, now_ns = time.monotonic(), time.time_ns()
            if was == "active":
                self._gauge("studio.queue.active", -1)
                self._end_wait(*self._granted, "ok")
                self._runtime.emit(
                    "studio.job.duration",
                    now - self._granted[0],
                    {**self._dims, **result},
                    self.context,
                )
            else:
                self._gauge("studio.queue.waiting", -1)
                self._end_wait(now, now_ns, result["outcome"])
            if self._span is not None:
                self._runtime.close(self._span, {**self._dims, **result}, now_ns)


class _Off:
    """Stands in for every handle while telemetry is off."""

    context = None

    def _ignore(self, *args, **kwargs):
        pass

    set = measure = blocked = granted = returned = expect = finish = _ignore

    def attached(self):
        return attached(None)


OFF = _Off()


def start(name, **dims):
    """Begin an operation that ends elsewhere. Call ``finish`` on every path."""
    runtime = _active
    return OFF if runtime is None else Operation(runtime, name, dims)


@contextmanager
def operation(name, **dims):
    """Time the block under ``name``. Spans and jobs started inside become its children."""
    current = start(name, **dims)
    try:
        with current.attached():
            yield current
    except BaseException as exc:
        current.finish(exc)
        raise
    current.finish()


def queued(
    queue,
    *,
    kind,
    device = None,
    tier = None,
    trace = True,
):
    """Call when work joins a queue. ``trace = False`` keeps only metrics, for very frequent work."""
    runtime = _active
    if runtime is None:
        return OFF
    return Job(runtime, {"queue": queue, "kind": kind, "device": device, "tier": tier}, trace)


def count(
    name,
    n = 1,
    **dims,
):
    runtime = _active
    if runtime is not None:
        runtime.emit(name, n, signals.clean(dims))


record = count


def inject(headers):
    """Add ``traceparent`` for a server Studio itself started. Never for a URL that a user gave."""
    context = capture()
    if context is not None:
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
        TraceContextTextMapPropagator().inject(headers, context = context)
    return headers


def log_fields():
    """Top-level fields that join a log line to its trace."""
    runtime = _active
    if runtime is None:
        return {}
    fields = {"service.version": runtime.version}
    context = _context.get()
    if context is not None:
        from opentelemetry.trace import get_current_span
        span = get_current_span(context).get_span_context()
        if span.is_valid:
            fields["trace_id"] = f"{span.trace_id:032x}"
            fields["span_id"] = f"{span.span_id:016x}"
    return fields
