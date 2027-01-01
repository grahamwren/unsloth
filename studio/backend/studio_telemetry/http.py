# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One span and two metrics per request. Reads the route template, never the path, query or headers."""

from __future__ import annotations

import asyncio
import os
import re
import time

from . import runtime

TRUST_INCOMING = "UNSLOTH_STUDIO_OTEL_TRUST_INCOMING"

_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
# Mounted apps route on their own, so each has one fixed name. The longer path comes first.
_MOUNTS = ("/mcp/decisions", "/mcp", "/assets")
_TRACEPARENT = re.compile(rb"00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}")


def route_template(scope) -> str:
    """``/api/models/{id}``, or a fixed word. A path that matched no template is never returned."""
    path = scope.get("path", "")
    for mount in _MOUNTS:
        if path == mount or path.startswith(mount + "/"):
            return mount
    # FastAPI keeps the full template here. ``route`` alone lacks the prefix of its router.
    included = (scope.get("fastapi") or {}).get("effective_route_context")
    for route in (included, scope.get("route")):
        template = getattr(route, "path", None)
        matches = getattr(route, "path_regex", None)
        if isinstance(template, str) and template and matches is not None and matches.match(path):
            return template
    return "unresolved" if included or scope.get("route") else "unmatched"


def _polled(method, path) -> bool:
    """Requests that the UI repeats every few seconds. They keep their metrics but get no span."""
    from loggers import handlers
    return method == "OPTIONS" or (
        method in ("GET", "HEAD")
        and (
            path.startswith("/assets/")
            or path.endswith(handlers._EXCLUDED_SUFFIXES)
            or handlers.normalize_poll_path(path)
            in (
                handlers._QUIET_POLL_PATHS
                | handlers._QUIET_SUCCESS_PATHS
                | handlers._WATCHDOG_POLL_PATHS
                | handlers._SELF_READ_PATHS
                | handlers._EXCLUDED_PATHS
            )
        )
    )


def _incoming(active, scope):
    """The caller's trace, only where the owner trusts every caller. Baggage and tracestate are not read."""
    if os.environ.get(TRUST_INCOMING, "").strip() != "1":
        return None
    values = [value for name, value in scope.get("headers") or () if name == b"traceparent"]
    if len(values) != 1 or not _TRACEPARENT.fullmatch(values[0]):
        return None
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    return TraceContextTextMapPropagator().extract(
        {"traceparent": values[0].decode("ascii")}, context = active.root
    )


class TelemetryMiddleware:
    """Plain ASGI, so streams pass through untouched. A request lasts until its body ends."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        active = runtime._active
        if active is None or scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from opentelemetry.trace import SpanKind

        method = scope["method"] if scope["method"] in _METHODS else "_OTHER"
        started = time.monotonic()
        status = None
        # Shared by later copies of the scope, so the route is known out here too.
        scope.setdefault("fastapi", {})
        span = context = None
        if not _polled(method, scope["path"]):
            # MCP forwards re-enter ASGI inside the tool's span. Keep that local
            # parent without requiring trust in headers from remote callers.
            parent = runtime.capture()
            if parent is None:
                parent = _incoming(active, scope)
            span = active.span(
                method, {"http.request.method": method}, parent, kind = SpanKind.SERVER
            )
            context = active.within(span, parent)
        busy = {"http.request.method": method}
        active.emit("http.server.active_requests", 1, busy, context)

        async def observe(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        error = None
        try:
            with runtime.attached(context):
                await self.app(scope, receive, observe)
        except BaseException as exc:
            error = exc
            raise
        finally:
            route = route_template(scope)
            dims = {"http.request.method": method, "http.route": route}
            if status is not None:
                dims["http.response.status_code"] = status
            if error is not None and not isinstance(error, asyncio.CancelledError):
                dims["error.type"] = "internal"
            elif status is not None and status >= 500:
                dims["error.type"] = str(status)
            active.emit("http.server.active_requests", -1, busy, context)
            active.emit("http.server.request.duration", time.monotonic() - started, dims, context)
            if span is not None:
                span.update_name(f"{method} {route}")
                span.set_attributes(dims)
                if "error.type" in dims:
                    span.set_status(active.failed)
                span.end()
