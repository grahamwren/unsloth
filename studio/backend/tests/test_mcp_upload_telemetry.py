# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spans and metrics of signed uploads, over the real MCP transport and real TLS on loopback."""

from __future__ import annotations

import asyncio

import pytest

import studio_telemetry
from studio_mcp import signed_put, uploads
from studio_mcp.telemetry import transfer

from .mcp_harness import PNG, TEST_TOKEN, run_tool
from .telemetry_harness import recording
from .test_mcp_signed_put import OK, Storage, certificate, trusted
from .test_mcp_upload_redirects import (
    BIG,
    FILES,
    FILES_HOST,
    FILES_URL,
    LOCATION,
    OBJECTS_HOST,
    FilesServer,
    configured,
    moved,
    outcome,
    servers,
    upload,
)
from .test_mcp_uploads import MEDIA

__all__ = ["certificate", "configured", "servers", "trusted"]

TOOL, TRANSFER = "studio.mcp.tool", "studio.media.transfer"
BYTES = f"{TRANSFER}.bytes"


def _result(span):
    return span.attributes["studio.outcome"], span.attributes.get("error.type")


def _private(seen):
    text = seen.exported_text()
    for secret in ("example.com", "s3cr3t", "Amz", "fox.png", "my-bucket", "img-1", TEST_TOKEN):
        assert secret not in text, secret
    assert all(not span.events and not span.status.description for span in seen.spans)


def _untraced(*storages):
    for storage in storages:
        for header in (b"traceparent", b"tracestate", b"baggage"):
            assert header not in storage.head.lower()


def _upload_media(monkeypatch, *items):
    items = [{"kind": kind, "id": id, "upload_url": url} for kind, id, url in items]
    result, _ = run_tool(monkeypatch, MEDIA, "upload_media", {"items": items})
    return result["structuredContent"]["uploads"]


def test_a_handoff_is_one_transfer_inside_its_tool_call(monkeypatch, configured, servers):
    storages, _, _ = servers
    with recording(monkeypatch) as seen:
        (row,) = _upload_media(monkeypatch, ("image", "img-1", FILES_URL))
        assert row["status"] == "uploaded"
        tool, span = seen.one(TOOL), seen.one(TRANSFER)
        assert span.parent.span_id == tool.context.span_id
        assert dict(tool.attributes) == {"studio.tool": "upload_media", "studio.outcome": "ok"}
        assert dict(span.attributes) == {
            "studio.direction": "upload",
            "studio.kind": "image",
            "studio.reason": "handoff",
            "studio.outcome": "ok",
            BYTES: len(PNG),
        }
        dims = {"studio.direction": "upload", "studio.kind": "image", "studio.outcome": "ok"}
        assert seen.points(BYTES) == [(dims, (1, len(PNG)))]
        _private(seen)
    _untraced(*storages.values())


def test_one_failed_file_does_not_hide_the_others(monkeypatch, configured, servers):
    """The tool answers, so its call is ok. Each file has its own outcome."""
    storages, _, _ = servers
    refused = b"HTTP/1.1 403 No\r\nContent-Length: 0\r\n\r\n"

    class Picky(FilesServer):
        @property
        def answer(self):
            return refused if b"clip" in self.head else moved(LOCATION)

    storages[FILES_HOST].__class__ = Picky
    # One at a time, as the server keeps only its latest request.
    monkeypatch.setattr(uploads, "MAX_IN_FLIGHT", 1)
    with recording(monkeypatch) as seen:
        rows = _upload_media(
            monkeypatch,
            ("image", "img-1", FILES_URL),
            ("audio", "clip-1", f"{FILES}/files/clip.wav?sig=s3cr3t"),
        )
        assert [row["status"] for row in rows] == ["uploaded", "failed"]
        spans = {span.attributes["studio.kind"]: span for span in seen.named(TRANSFER)}
        assert _result(spans["image"]) == ("ok", None)
        assert _result(spans["audio"]) == ("rejected", "denied")
        tool = seen.one(TOOL)
        assert _result(tool) == ("ok", None)
        assert {s.parent.span_id for s in spans.values()} == {tool.context.span_id}
        assert seen.total(f"{TRANSFER}.duration", kind = "audio", outcome = "rejected") == 1
        _private(seen)


@pytest.mark.parametrize(
    "answer,result,sent",
    [
        (b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n", ("rejected", "unavailable"), 3),
        (b"HTTP/1.1 500 No\r\nContent-Length: 0\r\n\r\n", ("error", "server_error"), 3),
        (b"HTTP/1.1 499 No\r\nContent-Length: 0\r\n\r\n", ("rejected", "invalid_request"), 3),
        (moved(LOCATION), ("rejected", "denied"), 3),
        # The storage took the whole file and said nothing.
        (b"", ("error", "connection"), 3),
    ],
)
def test_the_second_server_decides_the_outcome(
    monkeypatch, trusted, configured, answer, result, sent
):
    objects = Storage(trusted, answer)
    with recording(monkeypatch) as seen:
        upload(monkeypatch, FilesServer(trusted, moved(LOCATION)), objects)
        span = seen.one(TRANSFER)
        assert _result(span) == result and span.attributes[BYTES] == sent
        assert span.attributes["studio.reason"] == "handoff"
        _private(seen)
    _untraced(objects)


@pytest.mark.parametrize("location", ["https://elsewhere.example/a?sig=s3cr3t", FILES_URL])
def test_a_refused_redirect_is_no_handoff(monkeypatch, trusted, configured, location):
    with recording(monkeypatch) as seen:
        upload(monkeypatch, FilesServer(trusted, moved(location)), Storage(trusted))
        span = seen.one(TRANSFER)
        assert _result(span) == ("rejected", "denied") and span.attributes[BYTES] == 0
        assert "studio.reason" not in span.attributes
        assert "elsewhere" not in seen.exported_text()


def test_a_server_that_stops_reading_leaves_a_partial_count(monkeypatch, trusted, configured):
    monkeypatch.setattr(signed_put, "HANDOFF_S", 0.0)
    answer = b"HTTP/1.1 413 No\r\nContent-Length: 0\r\n\r\n"
    files = FilesServer(trusted, answer, close = False, delay = 0.3)
    with recording(monkeypatch) as seen:
        row, _ = upload(monkeypatch, files, Storage(trusted), data = BIG)
        assert outcome(row) == ("failed", "rejected", 413)
        span = seen.one(TRANSFER)
        assert _result(span) == ("rejected", "invalid_request")
        assert 0 < span.attributes[BYTES] < len(BIG)


def test_refused_addresses_and_timeouts(monkeypatch, trusted, configured):
    with recording(monkeypatch) as seen:
        upload(monkeypatch, Storage(trusted), Storage(trusted), resolved = {FILES_HOST: "127.0.0.1"})
        assert _result(seen.one(TRANSFER)) == ("rejected", "denied")
    monkeypatch.setattr(uploads, "ITEM_S", 0.4)
    monkeypatch.setattr(signed_put, "HANDOFF_S", 0.0)
    with recording(monkeypatch) as seen:
        files = FilesServer(trusted, OK, close = False, delay = 5)
        row, _ = upload(monkeypatch, files, Storage(trusted), data = BIG)
        # Cut off while sending, so the file cannot be there.
        assert row.error == "timeout"
        span = seen.one(TRANSFER)
        assert _result(span) == ("timeout", "timeout") and span.attributes[BYTES] < len(BIG)


def test_a_cancelled_upload_ends_its_span(monkeypatch):
    async def run():
        async def stuck():
            with transfer("upload", "video") as moving:
                moving.bytes += 7
                await asyncio.sleep(30)

        task = asyncio.create_task(stuck())
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with recording(monkeypatch) as seen:
        asyncio.run(run())
        assert _result(seen.one(TRANSFER)) == ("cancelled", None)
        assert seen.total(BYTES, kind = "video", outcome = "cancelled") == 1


def test_uploads_work_the_same_while_telemetry_is_off(monkeypatch, trusted, configured):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising = False)
    assert not studio_telemetry.enabled()
    files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == ("uploaded", None, 200) and objects.body == b"png"
    _untraced(files, objects)
