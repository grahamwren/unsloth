# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import base64
import io
import json
import time

import pytest
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from fastmcp.exceptions import ToolError
from PIL import Image

import mcp_server
from auth import storage
from core.inference import grounded_sam, image_tagging, tagging_gpu
from core.inference.ram_plus_tagging import RAM_PLUS
from core.inference.service_tier import HEADER, PRIORITY_LIMIT_ENV
from hub.utils.host_paths import response_leaks_host_path
from routes.grounded_sam import router as segments_router
from routes.image_tagging import router as tags_router
from studio_mcp.inputs import PATH_REMOTE, ImageInput
from studio_mcp.profile import CHAT
from studio_mcp.tools import vision

from .mcp_harness import (
    LOCAL,
    PNG,
    PNG_URL,
    REMOTE,
    WEBP,
    bodies,
    call_tool,
    data_url,
    fake_studio,
    file_spy,  # noqa: F401  (fixture)
    isolated_auth,  # noqa: F401  (fixture)
    make_caller,
    owner_auth,  # noqa: F401  (fixture)
    poison,
    run_tool,
    served,
)

TAGS = "/v1/images/tags"
SEGMENTS = "/v1/images/segments"
SIZE = (40, 20)


def _png(
    columns = 10,
    size = SIZE,
    mode = "1",
):
    """A mask whose left ``columns`` are white."""
    image = Image.new(mode, size, 0)
    image.paste(255 if mode == "L" else 1, (0, 0, columns, size[1]))
    buffer = io.BytesIO()
    image.save(buffer, format = "PNG")
    return buffer.getvalue()


def _tag(
    label,
    score,
    category = "general",
):
    return {"label": label, "score": score, "category": category}


def _tagged(*tags, **fields):
    return {
        "model": RAM_PLUS,
        "vocabulary_version": "sha256:ab",
        "tags": list(tags),
        "ratings": [],
        "device": "cpu",
        **fields,
    }


def _segment(
    label = "cat",
    mask = None,
    **fields,
):
    return {
        "label": label,
        "score": 0.91234567,
        "box": [0.04, 1.26, 10, 20],
        "mask": data_url(mask or _png(), "image/png"),
        "mask_score": 0.8,
        **fields,
    }


def _segmented(*segments, **fields):
    return {
        "model": grounded_sam.MODEL,
        "width": SIZE[0],
        "height": SIZE[1],
        "segments": list(segments),
        "truncated": False,
        **fields,
    }


def _tag_call(
    monkeypatch,
    answer,
    args = None,
    **client,
):
    args = {"image": PNG_URL, **(args or {})}
    return run_tool(monkeypatch, {("POST", TAGS): answer}, "tag_image", args, **client)


def _segment_call(
    monkeypatch,
    answer,
    args = None,
    **client,
):
    args = {"image": PNG_URL, "labels": ["cat"], **(args or {})}
    return run_tool(monkeypatch, {("POST", SEGMENTS): answer}, "segment_image", args, **client)


def _error(result):
    assert result["isError"] is True, result
    return result["content"][0]["text"]


@pytest.mark.parametrize("model", [RAM_PLUS, vision.WD_V3])
def test_tag_image_accepts_discovered_model_ids(monkeypatch, model):
    result, studio = _tag_call(monkeypatch, _tagged(model = model), {"model": model})
    assert not result["isError"]
    assert bodies(studio, TAGS)[0]["model"] == model


def test_tags_default_to_ram_plus_with_its_own_cutoffs(monkeypatch):
    result, studio = _tag_call(monkeypatch, _tagged(_tag("cat", 0.98765432), _tag("sofa", 0.7)))
    # An omitted threshold must stay omitted: any value replaces the calibration of every label.
    assert bodies(studio, TAGS) == [{"model": RAM_PLUS, "top_k": 51, "image": PNG_URL["data_url"]}]
    assert result["structuredContent"] == {
        "model": RAM_PLUS,
        "device": "cpu",
        "fallback_reason": None,
        "service_tier": None,
        "tags": [_tag("cat", 0.9877), _tag("sofa", 0.7)],
        "ratings": [],
        "truncated": False,
    }


def test_wd_options_tier_device_and_fallback(monkeypatch):
    answer = JSONResponse(
        _tagged(
            _tag("1girl", 0.9),
            _tag("fate/stay_night", 0.8),
            _tag("saber", 0.7, "character"),
            model = image_tagging.WD_V3,
            ratings = [{"label": "general", "score": 0.95}],
            fallback_reason = "memory",
        ),
        headers = {HEADER: "default"},
    )
    asked = {
        "general_threshold": 0,
        "character_threshold": 0.6,
        "service_tier": "priority",
        "max_queue_ms": 500,
    }
    result, studio = _tag_call(monkeypatch, answer, {**asked, "model": "wd", "top_k": 2})
    [body] = bodies(studio, TAGS)
    assert body == {
        **asked,
        "model": image_tagging.WD_V3,
        "top_k": 3,
        "image": PNG_URL["data_url"],
    }
    found = result["structuredContent"]
    assert [tag["label"] for tag in found["tags"]] == ["1girl", "fate/stay_night"]
    assert found["truncated"] is True
    assert found["ratings"] == [{"label": "general", "score": 0.95}]
    assert (found["service_tier"], found["device"]) == ("default", "cpu")
    assert found["fallback_reason"] == "memory"


def test_segment_image_forwards_discovered_gpu_model(monkeypatch):
    model = "unsloth/sam3.1"
    row = _segment()
    del row["mask_score"]
    result, studio = _segment_call(
        monkeypatch,
        _segmented(row, model = model, device = "gpu"),
        {"model": model, "service_tier": "flex"},
    )
    (body,) = bodies(studio, SEGMENTS)
    assert body["model"] == model and body["service_tier"] == "flex"
    segment = result["structuredContent"]
    assert segment["device"] == "gpu" and segment["model"] == model
    assert segment["segments"][0]["mask_index"] == 0
    assert segment["segments"][0]["mask_score"] is None


def test_segment_image_lets_the_server_select_the_enabled_model(monkeypatch):
    result, studio = _segment_call(monkeypatch, _segmented(model = "unsloth/sam3.1", device = "gpu"))
    assert "model" not in bodies(studio, SEGMENTS)[0]
    assert result["structuredContent"]["device"] == "gpu"


def test_segment_image_rejects_arbitrary_model_paths(monkeypatch):
    result, studio = _segment_call(monkeypatch, _segmented(), {"model": "/tmp/untrusted"})
    assert result["isError"] and not studio.state.calls


def test_segments_return_geometry_in_json_and_masks_as_images(monkeypatch):
    answer = JSONResponse(
        _segmented(_segment(), _segment("dog", _png(40)), truncated = True),
        headers = {HEADER: "flex"},
    )
    result, studio = _segment_call(
        monkeypatch,
        answer,
        {
            "model": grounded_sam.MODEL,
            "labels": ["cat", "dog"],
            "service_tier": "flex",
            "max_queue_ms": 900,
        },
    )
    assert bodies(studio, SEGMENTS) == [
        {
            "model": grounded_sam.MODEL,
            "labels": ["cat", "dog"],
            "box_threshold": 0.35,
            "max_detections": 20,
            "service_tier": "flex",
            "max_queue_ms": 900,
            "image": PNG_URL["data_url"],
        }
    ]
    shape = {"score": 0.9123, "box": [0.0, 1.3, 10.0, 20.0], "mask_score": 0.8}
    assert result["structuredContent"] == {
        "model": grounded_sam.MODEL,
        "device": "cpu",
        "fallback_reason": None,
        "service_tier": "flex",
        "width": 40,
        "height": 20,
        "segments": [
            {"label": "cat", **shape, "mask_area": 0.25, "mask_index": 0},
            {"label": "dog", **shape, "mask_area": 1.0, "mask_index": 1},
        ],
        "truncated": True,
        "masks_omitted": 0,
    }
    text, *images = result["content"]
    assert "base64" not in text["text"]
    assert json.loads(text["text"])["segments"] == result["structuredContent"]["segments"]
    assert [(c["type"], c["mimeType"]) for c in images] == [("image", "image/png")] * 2
    assert [base64.b64decode(c["data"]) for c in images] == [_png(), _png(40)]


@pytest.mark.parametrize("max_masks,indexes", [(0, [None] * 3), (1, [0, None, None])])
def test_max_masks_bounds_the_images_not_the_segments(monkeypatch, max_masks, indexes):
    result, _ = _segment_call(monkeypatch, _segmented(*[_segment()] * 3), {"max_masks": max_masks})
    found = result["structuredContent"]
    assert [row["mask_index"] for row in found["segments"]] == indexes
    assert [row["mask_area"] for row in found["segments"]] == [0.25] * 3
    assert len(result["content"]) == 1 + max_masks
    assert found["masks_omitted"] == 3 - max_masks


def test_a_mask_over_the_byte_cap_leaves_room_for_a_smaller_one(monkeypatch):
    noisy = Image.effect_noise(SIZE, 200).convert("1")
    buffer = io.BytesIO()
    noisy.save(buffer, format = "PNG")
    big, small = buffer.getvalue(), _png()
    assert len(big) > len(small)
    monkeypatch.setattr(vision, "INLINE_CAP", len(big) - 1)
    result, _ = _segment_call(monkeypatch, _segmented(_segment(mask = big), _segment(mask = small)))
    found = result["structuredContent"]
    assert [row["mask_index"] for row in found["segments"]] == [None, 0]
    assert found["masks_omitted"] == 1
    assert [base64.b64decode(c["data"]) for c in result["content"][1:]] == [small]


def test_no_match_is_an_empty_result(monkeypatch):
    result, _ = _segment_call(monkeypatch, _segmented())
    assert result["isError"] is False
    assert result["structuredContent"]["segments"] == [] and len(result["content"]) == 1


@pytest.mark.parametrize(
    "answer",
    [
        {},
        _segmented(width = 0),
        _segmented(_segment(box = [0, 1, 2])),
        _segmented(_segment(box = [0, 1, 2, "x"])),
        _segmented(_segment(score = None)),
        _segmented(_segment(mask = _png(size = (80, 20)))),
        _segmented(_segment(mask = _png(mode = "L"))),
        _segmented(_segment(mask = PNG)),
        _segmented({**_segment(), "mask": "https://example.org/mask.png"}),
        _segmented({**_segment(), "mask": "data:image/png;base64,@@"}),
        _segmented({**_segment(), "mask": None}),
    ],
)
def test_a_malformed_segment_answer_is_an_error(monkeypatch, answer):
    result, _ = _segment_call(monkeypatch, answer)
    assert _error(result).startswith("Unsloth Studio returned")


@pytest.mark.parametrize("answer", [{}, _tagged(tags = "x"), _tagged(_tag("cat", None))])
def test_a_malformed_tag_answer_is_an_error(monkeypatch, answer):
    result, _ = _tag_call(monkeypatch, answer)
    assert _error(result).startswith("Unsloth Studio returned")


CAT = {"image": PNG_URL, "labels": ["cat"]}


@pytest.mark.parametrize(
    "tool,args,message",
    [
        ("tag_image", {"image": {}}, "exactly one of"),
        ("tag_image", {"image": {"data_url": data_url(WEBP, "image/webp")}}, "must be PNG, JPEG"),
        ("tag_image", {"image": PNG_URL, "model": "someone/else"}, None),
        ("tag_image", {"image": PNG_URL, "top_k": 201}, None),
        ("tag_image", {"image": PNG_URL, "general_threshold": 1.1}, None),
        ("tag_image", {"image": PNG_URL, "service_tier": "fast"}, None),
        ("tag_image", {"image": PNG_URL, "max_queue_ms": 0}, None),
        ("segment_image", {**CAT, "labels": []}, None),
        ("segment_image", {**CAT, "labels": [str(i) for i in range(33)]}, None),
        ("segment_image", {**CAT, "labels": ["x" * 65]}, None),
        ("segment_image", {**CAT, "labels": ["cat. dog"]}, "labels must be different"),
        ("segment_image", {**CAT, "labels": ["Cat", " cat "]}, "labels must be different"),
        ("segment_image", {**CAT, "labels": ["  "]}, "labels must be different"),
        ("segment_image", {**CAT, "box_threshold": 0.01}, None),
        ("segment_image", {**CAT, "max_detections": 51}, None),
        ("segment_image", {**CAT, "max_masks": 21}, None),
    ],
)
def test_a_refused_input_never_reaches_a_route(monkeypatch, tool, args, message):
    result, studio = run_tool(monkeypatch, {}, tool, args, fallback = {})
    text = _error(result)
    assert message is None or message in text
    assert studio.state.calls == []


CALLS = [
    ("tag_image", {}, TAGS, _tagged()),
    ("segment_image", {"labels": ["cat"]}, SEGMENTS, _segmented()),
]


@pytest.mark.parametrize("tool,args,path,answer", CALLS)
def test_paths_are_for_local_agents_only(monkeypatch, tmp_path, file_spy, tool, args, path, answer):
    file = tmp_path / "mcp-input.png"
    file.write_bytes(PNG)
    args = {**args, "image": {"path": str(file)}}
    local, studio = run_tool(monkeypatch, {("POST", path): answer}, tool, args, **LOCAL)
    assert local["isError"] is False, local
    assert bodies(studio, path)[0]["image"] == PNG_URL["data_url"]

    file_spy.clear()
    remote, studio = run_tool(monkeypatch, {("POST", path): answer}, tool, args, **REMOTE)
    assert _error(remote) == PATH_REMOTE
    assert file_spy == [] and studio.state.calls == []

    file.write_bytes(PNG + b"\x00" * vision.MAX_VISION_IMAGE_BYTES)
    large, studio = run_tool(monkeypatch, {("POST", path): answer}, tool, args, **LOCAL)
    assert "larger than 6 MiB" in _error(large) and studio.state.calls == []


@pytest.mark.parametrize("tool,args,path,answer", CALLS)
@pytest.mark.parametrize(
    "source,route",
    [
        ({"gallery_id": "img-1"}, "/api/inference/images/gallery/img-1/file"),
        ({"video_id": "vid-1", "frame": 2}, "/api/inference/video/gallery/vid-1/frame"),
    ],
)
def test_studio_media_is_read_as_the_caller(monkeypatch, tool, args, path, answer, source, route):
    routes = {("GET", route): Response(PNG, media_type = "image/png"), ("POST", path): answer}
    result, studio = run_tool(monkeypatch, routes, tool, {**args, "image": source}, **REMOTE)
    assert result["isError"] is False, result
    assert [call[1] for call in studio.state.calls] == [route, path]
    assert {call[2]["authorization"] for call in studio.state.calls} == {"Bearer sk-unsloth-test"}
    assert bodies(studio, path)[0]["image"] == PNG_URL["data_url"]

    routes[("GET", route)] = JSONResponse({"detail": "Not found"}, status_code = 404)
    missing, studio = run_tool(monkeypatch, routes, tool, {**args, "image": source}, **REMOTE)
    # The provisioning hint is about the analysis route, not about a missing picture.
    assert _error(missing) == "Not found (HTTP 404)"
    assert [call[1] for call in studio.state.calls] == [route]


def _refused(status, detail, **headers):
    return JSONResponse({"detail": detail}, status_code = status, headers = headers)


@pytest.mark.parametrize("tool,args,path,answer", CALLS)
def test_route_refusals_say_what_to_do_and_hide_paths(monkeypatch, tool, args, path, answer):
    for refusal, expected in [
        (_refused(404, "Unknown model."), "server owner sets up"),
        (_refused(503, "CPU busy. Retry later.", **{"Retry-After": "5"}), "Retry after 5 s."),
        (_refused(503, "Bad file /srv/models/x.onnx"), "Bad file <path>"),
    ]:
        routes = {("POST", path): refusal}
        result, _ = run_tool(monkeypatch, routes, tool, {**args, "image": PNG_URL})
        text = _error(result)
        assert expected in text and "/srv/models" not in text


# For CASES in test_mcp_no_host_paths. It poisons every string, and a mask must stay a real PNG.
PAYLOADS = {
    ("POST", TAGS): _tagged(
        _tag("cat", 0.9), ratings = [{"label": "general", "score": 0.9}], fallback_reason = "files"
    ),
    ("POST", SEGMENTS): _segmented(),
}


def test_no_host_path_reaches_the_agent(monkeypatch):
    for tool, args, path, _ in CALLS:
        answer = poison(PAYLOADS[("POST", path)])
        if path == SEGMENTS:
            answer["segments"] = [{**poison(_segment()), "mask": _segment()["mask"]}]
        args = {**args, "image": PNG_URL}
        result, _ = run_tool(monkeypatch, {("POST", path): answer}, tool, args)
        assert result["isError"] is False, result
        assert not response_leaks_host_path(result["structuredContent"]), result
        assert "<path>" in result["structuredContent"]["model"]


def test_listing_marks_both_read_only_and_a_chat_may_use_them(monkeypatch):
    async def listed():
        return {tool.name: tool for tool in await mcp_server.create_studio_mcp(CHAT).list_tools()}

    tools = asyncio.run(listed())
    for name in ("tag_image", "segment_image"):
        tool = tools[name]
        assert tool.annotations.readOnlyHint is True and tool.annotations.openWorldHint is False
        assert "ctx" not in tool.parameters["properties"]
        assert "service_tier" in tool.output_schema["properties"]
        tier = tool.parameters["properties"]["service_tier"]
        assert tier["enum"] == ["auto", "default", "flex", "priority"]
    assert "ratings" in tools["tag_image"].output_schema["properties"]


@pytest.fixture
def real_studio(owner_auth, monkeypatch):
    """The real image routes behind real API-key auth, with only the inference replaced."""
    app = fake_studio()
    app.include_router(tags_router, prefix = "/v1")
    app.include_router(segments_router, prefix = "/v1")
    app.state.seen = []

    def tag(
        request,
        cancellation,
        target = None,
    ):
        app.state.seen.append(request)
        tags = [_tag(f"t{i}", 0.9) for i in range(5)][: request.top_k]
        return _tagged(*tags, device = "cpu" if target is None else "gpu")

    def segment(request, cancellation):
        app.state.seen.append(request)
        return _segmented(*[_segment(label) for label in request.labels])

    monkeypatch.setattr(image_tagging, "predict", tag)
    monkeypatch.setattr(grounded_sam, "predict", segment)
    monkeypatch.setattr(grounded_sam, "resolve", lambda model: None)
    monkeypatch.setattr(tagging_gpu, "mode", lambda: "cpu")
    key, _ = storage.create_api_key(username = "unsloth", name = "vision")
    account = {"account_id": "owner", "username": "unsloth", "role": "owner"}
    server = served(
        mcp_server.create_studio_mcp(),
        app,
        monkeypatch = monkeypatch,
        validate = lambda token: (account, ""),
    )
    with TestClient(server) as http:
        yield (
            app,
            lambda name, token = key, **args: call_tool(
                http, name, {"image": PNG_URL, **args}, token = token
            ),
        )


def test_mcp_uses_the_owner_enabled_gpu_segmenter_by_default(real_studio, monkeypatch, tmp_path):
    from core.inference import sam3
    from core.inference.compute_placement import Device, Resource

    _, call = real_studio
    gpu = Resource(Device("local", "gpu:0"), "sam3", "rocm", "gpu:0")
    monkeypatch.setattr(sam3, "enabled", lambda: tmp_path)
    monkeypatch.setattr(sam3, "gpu_target", lambda: gpu)

    def predict(request, cancellation, target):
        assert request.model == sam3.MODEL and target is gpu
        row = _segment()
        del row["mask_score"]
        return _segmented(row, model = sam3.MODEL, device = "gpu")

    monkeypatch.setattr(sam3, "predict", predict)
    result = call("segment_image", labels = ["cat"], service_tier = "flex")
    assert not result["isError"], result
    found = result["structuredContent"]
    assert (found["model"], found["device"], found["service_tier"]) == (sam3.MODEL, "gpu", "flex")
    assert found["segments"][0]["mask_score"] is None
    assert result["content"][1]["mimeType"] == "image/png"


def test_the_real_routes_accept_every_field_and_report_the_applied_tier(real_studio, monkeypatch):
    app, call = real_studio
    monkeypatch.setenv(PRIORITY_LIMIT_ENV, "0")
    tier = {"service_tier": "priority", "max_queue_ms": 20_000}

    tagged = call("tag_image", top_k = 3, general_threshold = 1, character_threshold = 0, **tier)
    found = tagged["structuredContent"]
    assert (len(found["tags"]), found["truncated"]) == (3, True)
    # Priority is off on this server, so the work ran as default.
    assert (found["service_tier"], found["device"]) == ("default", "cpu")

    segmented = call(
        "segment_image",
        model = grounded_sam.MODEL,
        labels = ["Red  Fox", "dog"],
        box_threshold = 1,
        **tier,
    )
    found = segmented["structuredContent"]
    assert [row["label"] for row in found["segments"]] == ["red fox", "dog"]
    assert found["service_tier"] == "default" and len(segmented["content"]) == 3
    assert {request.max_queue_ms for request in app.state.seen} == {20_000}

    call("tag_image")
    assert "general_threshold" not in app.state.seen[-1].model_fields_set


def test_the_real_routes_check_the_callers_own_key(real_studio):
    app, call = real_studio
    revoked = "sk-unsloth-revoked"
    assert "HTTP 401" in _error(call("tag_image", token = revoked))
    assert "HTTP 401" in _error(call("segment_image", token = revoked, labels = ["cat"]))
    assert app.state.seen == []


def test_a_gpu_fallback_reaches_the_agent(real_studio, monkeypatch):
    _, call = real_studio
    monkeypatch.setattr(tagging_gpu, "mode", lambda: "auto")

    def unavailable(model):
        raise tagging_gpu.GpuUnavailable("files")

    monkeypatch.setattr(image_tagging, "gpu_target", unavailable)
    found = call("tag_image")["structuredContent"]
    assert (found["device"], found["fallback_reason"]) == ("cpu", "files")


def test_cancelling_the_call_cancels_the_inference(real_studio, monkeypatch):
    app, _ = real_studio
    state = {}

    def wait(request, cancellation):
        state["started"] = True
        deadline = time.monotonic() + 10
        while not cancellation.cancelled and time.monotonic() < deadline:
            time.sleep(0.01)
        state["cancelled"] = cancellation.cancelled
        cancellation.check()

    monkeypatch.setattr(grounded_sam, "predict", wait)
    key, _ = storage.create_api_key(username = "unsloth", name = "cancel")
    caller = make_caller(token = key, studio_app = app)
    monkeypatch.setattr(vision, "current_caller", lambda: caller)

    async def scenario():
        call = asyncio.create_task(
            vision.segment_image(
                image = ImageInput(**PNG_URL), labels = ["cat"], model = grounded_sam.MODEL
            )
        )
        for _ in range(500):
            if state.get("started") or call.done():
                break
            await asyncio.sleep(0.01)
        call.cancel()
        with pytest.raises((asyncio.CancelledError, ToolError)):
            await call
        for _ in range(500):
            if "cancelled" in state:
                break
            await asyncio.sleep(0.01)

    asyncio.run(scenario())
    assert state == {"started": True, "cancelled": True}
