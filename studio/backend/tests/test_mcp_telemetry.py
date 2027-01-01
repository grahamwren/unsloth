# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spans and metrics of MCP tool calls and image links, over the real MCP transport. Uploads are in
test_mcp_upload_telemetry.py."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from fastmcp.exceptions import ToolError

import mcp_server
import studio_telemetry
from studio_mcp import errors, image_urls, telemetry, video_queue
from studio_telemetry import signals
from studio_telemetry.http import TelemetryMiddleware
from utils import mcp_access

from .mcp_harness import (
    MCP_HEADERS,
    TEST_TOKEN,
    call_tool,
    fake_studio,
    make_caller,
    served,
)
from .telemetry_harness import recording
from .test_mcp_image_urls import (
    HOST,
    PICTURE,
    SECRET,
    TAGGED,
    TAGS,
    URL,
    _answer,
    certificate,
    media,
)

__all__ = ["certificate", "media"]

TOOL, TRANSFER = "studio.mcp.tool", "studio.media.transfer"
BYTES = f"{TRANSFER}.bytes"
PROMPT = "a private prompt"


def _call(
    monkeypatch,
    name,
    args = None,
    routes = None,
    **client,
):
    app = served(mcp_server.create_studio_mcp(), fake_studio(routes), monkeypatch = monkeypatch)
    # Internal ASGI forwards re-enter the same middleware as the client request.
    app.add_middleware(TelemetryMiddleware)
    with TestClient(app, **client) as http:
        return call_tool(http, name, args)


def _tag(
    monkeypatch,
    url = URL,
    answer = TAGGED,
):
    return _call(monkeypatch, "tag_image", {"image": {"url": url}}, {("POST", TAGS): answer})


def _result(span):
    return span.attributes["studio.outcome"], span.attributes.get("error.type")


def _inside(child, parent):
    return (
        child.parent is not None
        and child.parent.span_id == parent.context.span_id
        and child.context.trace_id == parent.context.trace_id
    )


def _private(seen, *more):
    text = seen.exported_text()
    for secret in (HOST, "bucket", "5ec2e7", SECRET, TEST_TOKEN, PROMPT, "/srv", *more):
        assert secret not in text, secret
    # A recorded exception would carry its message and stack.
    assert all(not span.events and not span.status.description for span in seen.spans)


def test_every_registered_tool_has_a_name_in_the_catalogue():
    names = mcp_server.tool_names()
    assert set(names) <= signals.VALUES["tool"]
    assert all(signals.clean({"tool": name}) == {"tool": name} for name in names)


def test_an_image_link_is_a_child_of_its_tool_call(monkeypatch, media):
    with recording(monkeypatch) as seen:
        assert _tag(monkeypatch)["isError"] is False
        request = next(s for s in seen.spans if s.name == "POST /mcp")
        tool, moved = seen.one(TOOL), seen.one(TRANSFER)
        assert _inside(tool, request) and _inside(moved, tool)
        assert _inside(seen.one(f"POST {TAGS}"), tool)
        assert dict(tool.attributes) == {"studio.tool": "tag_image", "studio.outcome": "ok"}
        assert dict(moved.attributes) == {
            "studio.direction": "download",
            "studio.kind": "image",
            "studio.outcome": "ok",
            BYTES: len(PICTURE),
        }
        dims = {"studio.direction": "download", "studio.kind": "image", "studio.outcome": "ok"}
        assert seen.points(BYTES) == [(dims, (1, len(PICTURE)))]
        assert seen.total(f"{TRANSFER}.duration", outcome = "ok") == 1
        assert seen.total(f"{TOOL}.duration", tool = "tag_image", outcome = "ok") == 1
        _private(seen)
    (sent,) = media.requests
    assert "traceparent" not in sent.lower() and "tracestate" not in sent.lower()
    assert "baggage" not in sent.lower()


PART = PICTURE[:50]


@pytest.mark.parametrize(
    "answer,result,moved",
    [
        (_answer(b"no", "403 Forbidden"), ("rejected", "denied"), 0),
        (_answer(b"", "404 Not Found"), ("rejected", "not_found"), 0),
        (_answer(b"", "500 Oops"), ("error", "server_error"), 0),
        # Only Studio's own caller can have left.
        (_answer(b"", "499 Gone"), ("rejected", "invalid_request"), 0),
        (_answer(b"", "307 Moved", "Location: https://x.example/"), ("rejected", "denied"), 0),
        (_answer(PICTURE, "200 OK", "Content-Encoding: gzip"), ("rejected", "invalid_request"), 0),
        (_answer(b"", length = 2**40), ("rejected", "invalid_request"), 0),
        (_answer(PART, length = len(PICTURE)), ("error", "connection"), len(PART)),
        (b"nonsense", ("error", "connection"), 0),
    ],
)
def test_a_failed_image_link_keeps_what_had_arrived(monkeypatch, media, answer, result, moved):
    media.answer = answer
    with recording(monkeypatch) as seen:
        assert _tag(monkeypatch)["isError"] is True
        span = seen.one(TRANSFER)
        assert _result(span) == _result(seen.one(TOOL)) == result
        assert span.attributes[BYTES] == moved
        assert seen.total(BYTES, outcome = result[0]) == 1
        _private(seen)


def test_a_slow_image_link_times_out_with_its_partial_bytes(monkeypatch, media):
    monkeypatch.setattr(image_urls, "FETCH_TIMEOUT_S", 0.6)

    def stall(sock):
        sock.sendall(_answer(PART, length = len(PICTURE)))
        time.sleep(1.5)

    media.answer = stall
    with recording(monkeypatch) as seen:
        assert _tag(monkeypatch)["isError"] is True
        assert _result(seen.one(TRANSFER)) == _result(seen.one(TOOL)) == ("timeout", "timeout")
        assert seen.one(TRANSFER).attributes[BYTES] == len(PART)


def test_an_unsafe_address_is_a_rejected_transfer(monkeypatch, media):
    media.addresses = ["127.0.0.1"]
    with recording(monkeypatch) as seen:
        _tag(monkeypatch)
        assert _result(seen.one(TRANSFER)) == _result(seen.one(TOOL)) == ("rejected", "denied")
        assert "127.0.0.1" not in seen.exported_text()


def test_a_link_refused_before_the_network_is_no_transfer(monkeypatch, media):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, "https://other.example.com")
    with recording(monkeypatch) as seen:
        _tag(monkeypatch)
        assert _result(seen.one(TOOL)) == ("rejected", "denied")
        assert seen.named(TRANSFER) == [] and seen.points(BYTES) == []
        _private(seen)


@pytest.mark.parametrize(
    "status,result",
    [
        (400, ("rejected", "invalid_request")),
        (409, ("rejected", "conflict")),
        (429, ("rejected", "queue_full")),
        (500, ("error", "server_error")),
        (503, ("rejected", "unavailable")),
        (504, ("timeout", "timeout")),
    ],
)
def test_a_route_failure_is_reported_by_its_status(monkeypatch, media, status, result):
    answer = JSONResponse({"detail": f"{PROMPT} at /srv/models/x"}, status_code = status)
    with recording(monkeypatch) as seen:
        assert _tag(monkeypatch, answer = answer)["isError"] is True
        assert _result(seen.one(TOOL)) == result
        # The image itself arrived.
        assert _result(seen.one(TRANSFER)) == ("ok", None)
        _private(seen)


def test_refused_calls_are_counted_without_what_the_client_sent(monkeypatch):
    with recording(monkeypatch) as seen:
        # The client's own name for a tool must not become a label.
        assert _call(monkeypatch, "sk-secret-tool")["isError"] is True
        assert _call(monkeypatch, "tag_image", {"image": PROMPT, PROMPT: 1})["isError"] is True
        monkeypatch.setattr(mcp_access, "disabled_tools", lambda: frozenset({"tag_image"}))
        assert _call(monkeypatch, "tag_image", {"image": {"url": URL}})["isError"] is True
        assert [(s.attributes["studio.tool"], *_result(s)) for s in seen.named(TOOL)] == [
            ("other", "rejected", "not_found"),
            ("tag_image", "rejected", "invalid_request"),
            ("tag_image", "rejected", "denied"),
        ]
        assert seen.total(f"{TOOL}.duration", outcome = "rejected") == 3
        _private(seen, "sk-secret-tool")


def test_a_client_that_leaves_cancels_the_call_and_the_download(monkeypatch, media):
    def stall(sock):
        sock.sendall(_answer(PART, length = len(PICTURE)))
        time.sleep(1.5)

    media.answer = stall
    call = {"name": "tag_image", "arguments": {"image": {"url": URL}}}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}).encode()
    headers = {
        **MCP_HEADERS,
        "Host": "testserver",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {TEST_TOKEN}",
    }
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp/",
        "raw_path": b"/mcp/",
        "query_string": b"",
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "state": {},
    }

    async def run(seen):
        inner = served(mcp_server.create_studio_mcp(), fake_studio(), monkeypatch = monkeypatch)
        app, sent = TelemetryMiddleware(inner), False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            while not media.requests:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.2)
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        async with inner.router.lifespan_context(inner):
            await asyncio.wait_for(app(dict(scope), receive, send), 10)
            for _ in range(200):
                if seen.named(TOOL):
                    break
                await asyncio.sleep(0.01)

    with recording(monkeypatch) as seen:
        asyncio.run(run(seen))
        assert _result(seen.one(TOOL)) == _result(seen.one(TRANSFER)) == ("cancelled", None)
        assert seen.one(TRANSFER).attributes[BYTES] == len(PART)
        assert seen.total(f"{TOOL}.duration", outcome = "cancelled") == 1
        _private(seen)


def test_an_error_is_reported_by_what_caused_it():
    def outcome(error):
        found, outcome = telemetry._result(error)
        return outcome or signals.classify(found)[0], signals.classify(found)[1]

    def wrapped(cause):
        error = ToolError("x")
        error.__cause__ = cause
        return error

    assert outcome(wrapped(MemoryError())) == ("error", "out_of_memory")
    assert outcome(wrapped(telemetry.because(ToolError("x"), 409))) == ("rejected", "conflict")
    assert outcome(RuntimeError("x")) == ("error", "internal")
    # Nothing says what went wrong, so no type is made up.
    assert outcome(ToolError("x")) == ("error", None)
    assert outcome(errors.tool_error("x", tag = "gpu_busy")) == ("rejected", "unavailable")
    looped = ToolError("x")
    looped.__cause__ = looped
    assert outcome(looped) == ("error", None)


def test_a_queued_video_runs_in_the_trace_of_the_call_that_queued_it(monkeypatch):
    monkeypatch.setattr(video_queue, "POLL_S", 0.01)
    parents = []

    async def submit(item):
        parents.append(studio_telemetry.capture())
        video_queue._settle(item, "submitted")

    async def run():
        kept = []
        for _ in range(2):
            with studio_telemetry.operation(TOOL, tool = "generate_video") as call:
                kept.append(call.context)
                video_queue._enqueue(make_caller(account_id = "trace"), {}, None)
                video_queue._ensure_pump("trace")
        await asyncio.wait_for(video_queue._pumps["trace"], 5)
        return kept

    monkeypatch.setattr(video_queue, "_submit", submit)
    with recording(monkeypatch):
        kept = asyncio.run(run())
        assert parents == kept and kept[0] is not kept[1]


def test_nothing_changes_while_telemetry_is_off(monkeypatch, media):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising = False)
    studio_telemetry.startup("test")
    assert not studio_telemetry.enabled()

    def started(*args, **kwargs):
        raise AssertionError("an operation was created while off")

    monkeypatch.setattr(studio_telemetry.runtime, "Operation", started)
    assert _tag(monkeypatch)["isError"] is False
    media.answer = _answer(PART, length = len(PICTURE))
    result = _tag(monkeypatch)
    assert result["content"][0]["text"] == image_urls.TRUNCATED
    assert "traceparent" not in "".join(media.requests).lower()
