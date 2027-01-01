# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Upload tools through the MCP transport, with the PUT itself replaced; see test_mcp_signed_put.py."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import pytest
from fastapi.responses import JSONResponse, Response
from fastmcp.exceptions import ToolError

from mcp_server import create_studio_mcp
from studio_mcp import uploads
from studio_mcp.profile import CHAT
from studio_mcp.signed_put import PutError
from utils import mcp_access

from .mcp_harness import PNG, PNG_URL, WAV, b64, make_caller, run_tool
from .test_mcp_tools_audio import GALLERY as CLIPS
from .test_mcp_tools_audio import _clip
from .test_mcp_tools_images import GALLERY, GENERATE
from .test_mcp_tools_images import _studio as image_studio
from .test_mcp_tools_vision import SEGMENTS, _png, _segment, _segmented

HOST = "bucket.example"
ORIGIN = f"https://{HOST}"
SECRET = "X-Amz-Signature"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x01" * 64


def url(name = "a"):
    return f"{ORIGIN}/my-bucket/{name}?{SECRET}=s3cr3t-{name}"


class Bucket:
    """Stands in for signed_put.put: answers by object name and keeps what was stored."""

    def __init__(self):
        self.stored, self.answers, self.pins, self.active, self.most = {}, {}, {}, 0, 0

    async def put(self, destination, data, mime, *, timeout):
        assert 0 < timeout <= uploads.ITEM_S
        name = destination.target.decode().split("?")[0].rsplit("/", 1)[-1]
        self.active += 1
        self.most = max(self.most, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        self.pins[name] = destination.pin
        answer = self.answers.get(name)
        if isinstance(answer, Exception):
            raise answer
        assert name not in self.stored, "one object was written twice"
        self.stored[name] = (data, mime)
        return 200


@pytest.fixture
def bucket(monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(uploads.signed_put, "put", bucket.put)
    monkeypatch.setenv(uploads.ORIGINS_ENV, ORIGIN)
    monkeypatch.delenv(uploads.PINS_ENV, raising = False)
    monkeypatch.delenv(uploads.REDIRECTS_ENV, raising = False)
    mcp_access._reset_cache()
    yield bucket
    mcp_access._reset_cache()


def _file(data, mime):
    return lambda request, body: Response(data, media_type = mime)


MEDIA = {
    ("GET", f"{GALLERY}/img-1/file"): _file(PNG, "image/png"),
    ("GET", "/v1/audio/gallery/clip-1/file"): _file(WAV, "audio/wav"),
    ("GET", "/api/inference/video/gallery/video-1/file"): _file(MP4, "video/mp4"),
}


def _item(
    kind,
    id,
    name = None,
):
    return {"kind": kind, "id": id, "upload_url": url(name or id)}


def _upload(
    monkeypatch,
    items,
    routes = None,
):
    return run_tool(monkeypatch, {**MEDIA, **(routes or {})}, "upload_media", {"items": items})


def _no_secret(result):
    text = json.dumps(result)
    assert SECRET not in text and "s3cr3t" not in text and HOST not in text
    return result


def _rows(result):
    assert not result["isError"], result
    return _no_secret(result)["structuredContent"]["uploads"]


def _error(result):
    assert result["isError"] is True, result
    return _no_secret(result)["content"][0]["text"]


def test_upload_media_sends_the_originals_as_the_caller(monkeypatch, bucket):
    result, studio = _upload(
        monkeypatch, [_item("video", "video-1"), _item("image", "img-1"), _item("audio", "clip-1")]
    )
    assert bucket.stored == {
        "video-1": (MP4, "video/mp4"),
        "img-1": (PNG, "image/png"),
        "clip-1": (WAV, "audio/wav"),
    }
    assert [
        (r["index"], r["id"], r["status"], r["mime_type"], r["bytes"]) for r in _rows(result)
    ] == [
        (0, "video-1", "uploaded", "video/mp4", len(MP4)),
        (1, "img-1", "uploaded", "image/png", len(PNG)),
        (2, "clip-1", "uploaded", "audio/wav", len(WAV)),
    ]
    assert all(call[2]["authorization"].startswith("Bearer ") for call in studio.state.calls)
    # The signed URL never reaches a Studio route, so no job, log or history can hold it.
    assert SECRET not in repr(studio.state.calls) + repr(studio.state.queries)


@pytest.mark.parametrize("code", sorted(uploads.MESSAGES))
def test_one_failure_leaves_the_others_alone(monkeypatch, bucket, code):
    bucket.answers["clip-1"] = PutError(code, 403 if code == "rejected" else None)
    result, _ = _upload(monkeypatch, [_item("audio", "clip-1"), _item("image", "img-1")])
    bad, good = _rows(result)
    assert (bad["error"], bad["message"]) == (code, uploads.MESSAGES[code])
    assert bad["status"] == ("unconfirmed" if code == "unconfirmed" else "failed")
    assert bad["http_status"] == (403 if code == "rejected" else None)
    assert good["status"] == "uploaded" and list(bucket.stored) == ["img-1"]


def test_an_unexpected_error_is_not_quoted_or_logged(monkeypatch, bucket, caplog):
    caplog.set_level(logging.DEBUG)
    bucket.answers["img-1"] = RuntimeError(f"boom {url()}")
    result, _ = _upload(monkeypatch, [_item("image", "img-1")])
    assert _rows(result)[0]["error"] == "unconfirmed"
    assert SECRET not in caplog.text and HOST not in caplog.text


def test_items_the_account_cannot_read(monkeypatch, bucket):
    missing = JSONResponse({"detail": "Video not found."}, status_code = 404)
    broken = JSONResponse({"detail": "at /srv/x"}, status_code = 500)
    videos = "/api/inference/video/gallery"
    result, _ = _upload(
        monkeypatch,
        [
            _item("video", "video-9"),
            _item("video", "video-8"),
            _item("video", f"{uploads.video_queue.PREFIX}abc", "queued"),
            _item("image", "img-9"),
            _item("image", "img-8"),
            _item("image", "img-7"),
        ],
        {
            ("GET", f"{videos}/video-9/file"): missing,
            ("GET", "/v1/videos/video-9"): {"id": "video-9", "status": "in_progress"},
            ("GET", f"{videos}/video-8/file"): missing,
            ("GET", f"{GALLERY}/img-8/file"): broken,
            ("GET", f"{GALLERY}/img-7/file"): _file(b"<html>", "text/html"),
        },
    )
    assert [r["error"] for r in _rows(result)] == [
        "not_ready",
        "not_found",
        "not_ready",
        "not_found",
        "read_failed",
        "read_failed",
    ]
    assert bucket.stored == {}


def test_a_file_over_the_cap_is_not_sent(monkeypatch, bucket):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", len(PNG))
    result, _ = _upload(monkeypatch, [_item("audio", "clip-1"), _item("image", "img-1")])
    assert [r["error"] for r in _rows(result)] == ["too_large", None]
    assert list(bucket.stored) == ["img-1"]


def test_the_documented_limits():
    assert (uploads.MAX_UPLOAD_BYTES, uploads.ITEM_S, uploads.CALL_S) == (
        256 * 1024 * 1024,
        120,
        200,
    )


def test_the_batch_deadline_reports_what_did_not_start(monkeypatch, bucket):
    monkeypatch.setattr(uploads, "MAX_IN_FLIGHT", 1)
    monkeypatch.setattr(uploads, "CALL_S", 0.3)

    async def stuck(destination, data, mime, *, timeout):
        await asyncio.sleep(timeout)
        raise PutError("timeout")

    monkeypatch.setattr(uploads.signed_put, "put", stuck)
    started = time.monotonic()
    sources = [uploads.Bytes(PNG, "image/png")] * 3
    destinations = asyncio.run(uploads.plan(make_caller(), [url(str(i)) for i in range(3)]))
    rows = asyncio.run(uploads.send(make_caller(), sources, destinations))
    assert [r.error for r in rows] == ["timeout"] * 3 and time.monotonic() - started < 5


def test_uploads_in_flight_are_bounded(bucket):
    sources = [uploads.Bytes(PNG, "image/png")] * 12
    destinations = asyncio.run(uploads.plan(make_caller(), [url(str(i)) for i in range(12)]))
    rows = asyncio.run(uploads.send(make_caller(), sources, destinations))
    assert {r.status for r in rows} == {"uploaded"} and len(bucket.stored) == 12
    assert bucket.most == uploads.MAX_IN_FLIGHT


BAD_URLS = [
    ([url("a"), url("%61")], "URLs 0 and 1 write to the same path"),
    (["https://elsewhere.example/a?sig=s3cr3t"], "[upload_origin_refused]"),
    ([f"{ORIGIN}:8443/a?sig=s3cr3t"], "[upload_origin_refused]"),
    ([f"https://sub.{HOST}/a?sig=s3cr3t"], "[upload_origin_refused]"),
    ([f"http://{HOST}/a?sig=s3cr3t"], "URL 0 is not a signed https://"),
    ([url("a"), "file:///etc/passwd"], "URL 1 is not a signed https://"),
    (
        [url("a"), url("b"), f"{ORIGIN}/my-bucket/a?{SECRET}=s3cr3t-2"],
        "URLs 0 and 2 write to the same path",
    ),
]


@pytest.mark.parametrize("urls,message", BAD_URLS)
def test_a_bad_url_refuses_every_tool_before_any_work(monkeypatch, bucket, urls, message):
    items = [{"kind": "image", "id": "img-1", "upload_url": u} for u in urls]
    for tool, args in (
        ("upload_media", {"items": items}),
        ("generate_image", {"prompt": "x", "upload_urls": urls}),
        ("generate_audio", {"workflow": "speak", "text": "x", "upload_urls": urls}),
        ("segment_and_upload", {"image": PNG_URL, "labels": ["cat"], "mask_upload_urls": urls}),
    ):
        result, studio = run_tool(monkeypatch, {}, tool, args, fallback = {})
        assert message in _error(result), tool
        assert studio.state.calls == [] and bucket.stored == {}


@pytest.mark.parametrize(
    "origins,pins",
    [
        ("", ""),
        (f"{ORIGIN},https://*.example", ""),
        # Only image links take a star.
        ("*", ""),
        (f"*,{ORIGIN}", ""),
        (f"{ORIGIN}/", ""),
        # A pin says where a host is, never that it may be used.
        ("", f"{ORIGIN}=100.64.0.10"),
        (ORIGIN, f"{ORIGIN}=10.0.0.1"),
        (ORIGIN, f"{ORIGIN}=100.64.0.10,{ORIGIN}=100.64.0.11"),
        (ORIGIN, f"{ORIGIN}=100.64.0.10,nonsense"),
    ],
)
def test_uploads_are_off_without_a_valid_configuration(monkeypatch, bucket, origins, pins):
    monkeypatch.setenv(uploads.ORIGINS_ENV, origins)
    monkeypatch.setenv(uploads.PINS_ENV, pins)
    result, studio = _upload(monkeypatch, [_item("image", "img-1")])
    assert _error(result).startswith("[uploads_off] ") and studio.state.calls == []
    assert "100.64" not in json.dumps(result)


def test_a_pin_for_another_host_does_not_allow_it(monkeypatch, bucket):
    monkeypatch.setenv(uploads.PINS_ENV, "https://other.example=100.64.0.10")
    item = {**_item("image", "img-1"), "upload_url": "https://other.example/b/a?sig=s3cr3t"}
    result, _ = _upload(monkeypatch, [item])
    assert _error(result).startswith("[upload_origin_refused]")


def test_only_the_pinned_origin_gets_its_address(monkeypatch, bucket):
    monkeypatch.setenv(uploads.ORIGINS_ENV, f"{ORIGIN},https://public.example")
    monkeypatch.setenv(
        uploads.PINS_ENV, f"{ORIGIN}=100.64.0.10, https://unused.example=100.64.0.11"
    )
    public = {**_item("audio", "clip-1"), "upload_url": "https://public.example/b/clip-1?sig=x"}
    result, _ = _upload(monkeypatch, [_item("image", "img-1"), public])
    assert [r["status"] for r in _rows(result)] == ["uploaded"] * 2
    assert bucket.pins == {"img-1": "100.64.0.10", "clip-1": None}


def test_generated_images_upload_in_order(monkeypatch, bucket):
    args = {
        "prompt": "a fox",
        "return_media": "link",
        "upload_urls": [url("a"), url("b"), url("c")],
    }
    originals = {
        ("GET", f"{GALLERY}/img-{size}/file"): _file(PNG + size.encode(), "image/png")
        for size in ("small", "large")
    }
    bucket.answers["a"] = PutError("rejected", 403)
    result, studio = run_tool(monkeypatch, image_studio(originals), "generate_image", args)
    rows = _rows(result)
    assert [(r["index"], r["id"], r["status"]) for r in rows] == [
        (0, "img-small", "failed"),
        (1, "img-large", "uploaded"),
        (2, None, "unused"),
    ]
    # The failed first image never moves the second one onto its URL, and the spare URL is untouched.
    assert bucket.stored == {"b": (PNG + b"large", "image/png")}
    assert [image["id"] for image in result["structuredContent"]["images"]] == [
        "img-small",
        "img-large",
    ]
    assert all(b"upload" not in call[3] for call in studio.state.calls)


def test_more_images_than_urls(monkeypatch, bucket):
    args = {"prompt": "a fox", "return_media": "link", "upload_urls": [url("a")]}
    result, _ = run_tool(monkeypatch, image_studio(), "generate_image", args)
    assert [(r["id"], r["status"]) for r in _rows(result)] == [
        ("img-small", "uploaded"),
        ("img-large", "no_url"),
    ]


@pytest.mark.parametrize("args", [{}, {"upload_urls": []}, {"upload_urls": None}])
def test_nothing_changes_without_upload_urls(monkeypatch, bucket, args):
    monkeypatch.delenv(uploads.ORIGINS_ENV)
    result, studio = run_tool(
        monkeypatch, image_studio(), "generate_image", {"prompt": "a", **args}
    )
    assert set(result["structuredContent"]) == {"images"} and bucket.stored == {}
    routes = {("POST", "/v1/audio/run"): {"clips": [_clip("clip-1")]}, **CLIPS}
    result, _ = run_tool(
        monkeypatch, routes, "generate_audio", {"workflow": "speak", "text": "x", **args}
    )
    assert "uploads" not in result["structuredContent"] and bucket.stored == {}


def test_a_failed_generation_uploads_nothing(monkeypatch, bucket):
    refused = {GENERATE: JSONResponse({"detail": "Out of memory"}, status_code = 500)}
    args = {"prompt": "a fox", "upload_urls": [url()]}
    result, _ = run_tool(monkeypatch, image_studio(refused), "generate_image", args)
    assert "Out of memory" in _error(result) and bucket.stored == {}


def test_generated_clips_upload_in_order(monkeypatch, bucket):
    routes = {("POST", "/v1/audio/run"): {"clips": [_clip("vocals"), _clip("drums")]}, **CLIPS}
    args = {
        "workflow": "separate",
        "source": {"clip_id": "clip-1"},
        "upload_urls": [url("v"), url("d")],
    }
    result, _ = run_tool(monkeypatch, routes, "generate_audio", args)
    assert [(r["id"], r["status"]) for r in _rows(result)] == [
        ("vocals", "uploaded"),
        ("drums", "uploaded"),
    ]
    assert bucket.stored == {"v": (WAV, "audio/wav"), "d": (WAV, "audio/wav")}


@pytest.mark.parametrize("size", [len(WAV), uploads.MAX_UPLOAD_BYTES // 100])
def test_a_clip_studio_could_not_save_still_uploads(monkeypatch, bucket, size):
    data = WAV.ljust(size, b"\0")
    run = {"model": "kokoro", "clips": [], "audio": {"data": b64(data), "format": "wav"}}
    args = {"workflow": "speak", "text": "x", "upload_urls": [url("v")]}
    result, _ = run_tool(monkeypatch, {("POST", "/v1/audio/run"): run}, "generate_audio", args)
    assert _rows(result)[0]["status"] == "uploaded" and bucket.stored["v"] == (data, "audio/wav")
    assert result["structuredContent"]["saved"] is False


def _segment_and_upload(monkeypatch, answer, urls, **args):
    args = {"image": PNG_URL, "labels": ["cat"], "mask_upload_urls": urls, **args}
    return run_tool(monkeypatch, {("POST", SEGMENTS): answer}, "segment_and_upload", args)


def test_masks_upload_in_segment_order_without_inline_copies(monkeypatch, bucket):
    answer = _segmented(_segment(), _segment("dog", _png(40)), _segment("sofa", _png(5)))
    result, studio = _segment_and_upload(monkeypatch, answer, [url("0"), url("1")])
    assert [(r["index"], r["status"]) for r in _rows(result)] == [
        (0, "uploaded"),
        (1, "uploaded"),
        (2, "no_url"),
    ]
    assert bucket.stored == {"0": (_png(), "image/png"), "1": (_png(40), "image/png")}
    assert len(result["content"]) == 1
    assert [s["mask_index"] for s in result["structuredContent"]["segments"]] == [None] * 3
    assert b"upload" not in studio.state.calls[0][3]


def test_inline_limits_do_not_shift_uploaded_masks(monkeypatch, bucket):
    from studio_mcp.tools import vision

    monkeypatch.setattr(vision, "INLINE_CAP", 0)
    answer = _segmented(_segment(), _segment("dog", _png(40)))
    result, _ = _segment_and_upload(monkeypatch, answer, [url("0"), url("1")], max_masks = 2)
    assert len(result["content"]) == 1 and bucket.stored["1"] == (_png(40), "image/png")


def test_fewer_objects_than_urls(monkeypatch, bucket):
    result, _ = _segment_and_upload(monkeypatch, _segmented(_segment()), [url("0"), url("1")])
    assert [r["status"] for r in _rows(result)] == ["uploaded", "unused"]
    result, _ = _segment_and_upload(monkeypatch, _segmented(), [url("2")])
    assert [r["status"] for r in _rows(result)] == ["unused"] and list(bucket.stored) == ["0"]


def test_segment_image_stays_read_only_and_takes_no_urls(monkeypatch, bucket):
    tools = {t.name: t for t in asyncio.run(create_studio_mcp().list_tools())}
    assert "mask_upload_urls" not in tools["segment_image"].parameters["properties"]
    args = {"image": PNG_URL, "labels": ["cat"], "mask_upload_urls": [url()]}
    result, studio = run_tool(monkeypatch, {}, "segment_image", args, fallback = {})
    assert _error(result) and studio.state.calls == []


@pytest.mark.parametrize(
    "tool,args",
    [
        ("upload_media", {"items": [{**_item("image", "img-1"), "extra": url()}]}),
        ("upload_media", {"items": url()}),
        ("upload_media", {"items": [_item("image", "../etc")]}),
        ("upload_media", {"items": [_item("file", "a")]}),
        ("upload_media", {"items": [_item("image", "img-1")] * 17}),
        ("upload_media", {"items": [], "upload_url": url()}),
        ("generate_image", {"upload_urls": [url()]}),
        ("generate_image", {"prompt": "x", "upload_urls": url()}),
        ("generate_image", {"prompt": "x", "upload_urls": [url(str(i)) for i in range(33)]}),
        ("generate_video", {"prompt": "x", "upload_urls": [url()]}),
        ("segment_and_upload", {"image": PNG_URL, "labels": ["a"], "mask_upload_urls": []}),
        (
            "segment_and_upload",
            {
                "image": PNG_URL,
                "labels": ["a"],
                "mask_upload_urls": [url(str(i)) for i in range(51)],
            },
        ),
    ],
)
def test_a_refused_argument_is_never_quoted(monkeypatch, bucket, caplog, tool, args):
    caplog.set_level(logging.DEBUG)
    result, studio = run_tool(monkeypatch, {}, tool, args, fallback = {})
    _error(result)
    assert studio.state.calls == [] and bucket.stored == {}
    assert SECRET not in caplog.text and HOST not in caplog.text


def test_turning_upload_media_off_stops_every_upload(monkeypatch, bucket):
    mcp_access.set_mcp_settings(disabled_tools = ["upload_media"])
    try:
        for tool, args in (
            ("generate_image", {"prompt": "x", "upload_urls": [url()]}),
            (
                "segment_and_upload",
                {"image": PNG_URL, "labels": ["a"], "mask_upload_urls": [url()]},
            ),
        ):
            result, studio = run_tool(monkeypatch, {}, tool, args, fallback = {})
            assert _error(result).startswith("[uploads_off] ") and studio.state.calls == []
        result, _ = run_tool(monkeypatch, image_studio(), "generate_image", {"prompt": "x"})
        assert not result["isError"]
    finally:
        mcp_access.set_mcp_settings(disabled_tools = [])


def test_a_chat_has_no_way_to_upload(bucket):
    tools = {t.name: t for t in asyncio.run(create_studio_mcp(CHAT).list_tools())}
    assert not {"upload_media", "segment_and_upload"} & set(tools)
    for name in ("generate_image", "generate_audio"):
        assert "upload_urls" not in json.dumps(tools[name].parameters)
    # The model can still name an argument it was not shown.
    with pytest.raises(ToolError, match = re.escape("[uploads_off]")):
        asyncio.run(uploads.plan(make_caller(profile = CHAT), [url()]))


@pytest.mark.parametrize("role", ["owner", "managed"])
def test_real_gallery_access_decides(monkeypatch, bucket, tmp_path, role):
    """The real image route answers for the key's own account only."""
    from routes import inference

    seen = []

    def owned(image_id):
        seen.append(image_id)
        path = tmp_path / "x.png"
        path.write_bytes(PNG)
        return path if role == "owner" else None

    from core.inference import image_gallery

    from .mcp_harness import route_studio

    monkeypatch.setattr(image_gallery, "owned_image_path", owned)
    studio = route_studio(inference.studio_router, "/api/inference")
    result, _ = run_tool(monkeypatch, studio, "upload_media", {"items": [_item("image", "img-1")]})
    assert seen == ["img-1"]
    assert _rows(result)[0]["error"] == (None if role == "owner" else "not_found")


def test_managed_account_needs_private_address_access_for_upload(monkeypatch, bucket):
    from utils import managed_provider_url_settings as settings
    from fastmcp.exceptions import ToolError

    monkeypatch.setenv(uploads.PINS_ENV, f"{ORIGIN}=100.64.0.10")
    caller = make_caller(account_id = "managed")
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: False)
    with pytest.raises(ToolError, match = "upload_origin_refused"):
        asyncio.run(uploads.plan(caller, [url()]))
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: True)
    assert asyncio.run(uploads.plan(caller, [url()]))[0].pin == "100.64.0.10"


def test_segment_from_signed_get_to_signed_put_uses_same_pin(monkeypatch, bucket):
    from studio_mcp import image_urls

    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, ORIGIN)
    monkeypatch.setenv(uploads.PINS_ENV, f"{ORIGIN}=100.64.0.10")
    fetched = []

    def get_image(parsed, access, max_bytes, stop, moved):
        fetched.append(access.pin)
        return _png()

    monkeypatch.setattr(image_urls, "_get", get_image)
    result, studio = _segment_and_upload(
        monkeypatch, _segmented(_segment()), [url("mask")], image = {"url": url("source")}
    )
    assert _rows(result)[0]["status"] == "uploaded"
    assert fetched == ["100.64.0.10"]
    assert bucket.pins == {"mask": fetched[0]}
    assert bucket.stored["mask"] == (_png(), "image/png")
    assert SECRET not in repr(studio.state.calls) + repr(result)
