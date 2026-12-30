# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Local image analysis over ``/v1/images/tags`` and ``/v1/images/segments``.

Masks never enter the JSON result: it carries each mask's area, and the pixels follow as a bounded
number of PNG image blocks."""

from __future__ import annotations

import asyncio
import base64
import io
import math
from typing import Annotated, Any, Literal, Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field

from core.inference import grounded_sam
from core.inference.image_tagging import WD_V3
from core.inference.ram_plus_tagging import RAM_PLUS
from core.inference.service_tier import HEADER as TIER_HEADER
from studio_mcp import profile, uploads
from studio_mcp.caller import Caller, current_caller
from studio_mcp.errors import raise_for_route
from studio_mcp.forward import forward
from studio_mcp.inputs import SKIP_BLANK, ImageInput, data_url, resolve_image
from studio_mcp.media import INLINE_CAP, image_content, media_result
from studio_mcp.outputs import RouteText, ToolOutput, UploadStatus
from studio_mcp.progress import with_heartbeat
from studio_mcp.tools import READ_ONLY, UPLOADS, as_dict, integer, number, opt_text, present

# The routes take 8 MiB of JSON, which holds just under 6 MiB of image as base64.
MAX_VISION_IMAGE_BYTES = 6 * 1024 * 1024
VISION_MIMES = ("image/png", "image/jpeg")
# As core.inference.image_tagging.decode_image, which both routes use.
MAX_VISION_PIXELS, MAX_VISION_SIDE = 12_000_000, 4096
TAGGERS = {"ram_plus": RAM_PLUS, "wd": WD_V3}
DEFAULT_TAGS, MAX_TAGS = 50, 200
DEFAULT_MASKS, MAX_MASKS = 4, 20
MASK_PREFIX = "data:image/png;base64,"

TAGGER_OFF_HINT = (
    "The Unsloth Studio server owner sets up each tagger and which accounts may use it; the other "
    "model may be available."
)
SEGMENTER_OFF_HINT = "The server owner sets up segmenters. Use list_models(kind='segmentation') to find a segmenter enabled for your account."

ServiceTier = Annotated[
    Optional[Literal["auto", "default", "flex", "priority"]],
    Field(
        description = "Order in the queue, not where the work runs: priority goes ahead, flex yields to other work. "
        "The result's service_tier is the tier applied, which can be lower than the one asked for."
    ),
    SKIP_BLANK,
]
MaxQueueMs = Annotated[
    Optional[int],
    Field(
        ge = 1,
        description = "Give up if the work has not started within this many milliseconds. The server's own limit is 30 s.",
    ),
]


class VisionResult(ToolOutput):
    model: RouteText
    # Where the inference ran: cpu, gpu or npu.
    device: Optional[RouteText] = None
    # Why a server that prefers its GPU did not use it.
    fallback_reason: Optional[RouteText] = None
    # The tier applied; null when none was asked for.
    service_tier: Optional[RouteText] = None


class ImageTag(ToolOutput):
    label: RouteText
    score: float
    category: Optional[RouteText] = None


class ImageRating(ToolOutput):
    label: RouteText
    score: float


class TagImageResult(VisionResult):
    tags: list[ImageTag]
    # Content ratings, from the wd model only.
    ratings: list[ImageRating] = []
    # More tags passed the threshold than top_k.
    truncated: bool = False


class ImageSegment(ToolOutput):
    label: RouteText
    score: float
    # x0, y0, x1, y1 in pixels from the top left.
    box: list[float]
    # The segmenter's own estimate of how well the mask fits the object.
    mask_score: Optional[float] = None
    # Share of the image the mask covers, 0 to 1.
    mask_area: float
    # Position of its mask among the returned images, from 0; null when the mask was left out.
    mask_index: Optional[int] = None


class SegmentImageResult(VisionResult):
    width: int
    height: int
    segments: list[ImageSegment]
    # More objects matched than max_detections.
    truncated: bool = False
    masks_omitted: int = 0


class SegmentAndUploadResult(SegmentImageResult):
    # Same order as segments: uploads[i] is the mask of segments[i].
    uploads: list[UploadStatus]


async def _analyze(
    caller: Caller, path: str, image: ImageInput, body: dict[str, Any], *, off_hint: str
) -> tuple[dict, dict[str, Any]]:
    """(route JSON, the VisionResult fields every tool here reports)."""
    data, mime = await resolve_image(
        caller,
        image,
        max_bytes = MAX_VISION_IMAGE_BYTES,
        mimes = VISION_MIMES,
        max_pixels = MAX_VISION_PIXELS,
        max_side = MAX_VISION_SIDE,
    )
    response = await forward(
        caller, "POST", path, json_body = {**body, "image": data_url(data, mime)}
    )
    payload = as_dict(raise_for_route(response, hints = {404: off_hint}))
    model = opt_text(payload.get("model")) or body.get("model")
    if not model:
        raise ToolError("Unsloth Studio returned no model")
    return payload, {
        "model": model,
        "device": opt_text(payload.get("device")),
        "fallback_reason": opt_text(payload.get("fallback_reason")),
        "service_tier": opt_text(response.headers.get(TIER_HEADER)),
    }


def _rows(payload: dict, key: str) -> list[dict]:
    rows = payload.get(key)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ToolError(f"Unsloth Studio returned no {key}")
    return rows


def _score(row: dict, key: str = "score") -> float:
    score = number(row.get(key))
    if score is None:
        raise ToolError(f"Unsloth Studio returned no {key}")
    return round(score, 4)


@with_heartbeat("Tagging the image")
async def tag_image(
    image: ImageInput,
    model: Annotated[
        Literal["ram_plus", "wd", RAM_PLUS, WD_V3],
        Field(
            description = '"ram_plus" (RAM++) for photos and general images; "wd" (WD ViT v3) for anime and '
            "illustration, with character tags and content ratings."
        ),
    ] = "ram_plus",
    general_threshold: Annotated[
        Optional[float],
        Field(
            ge = 0,
            le = 1,
            description = "Leave out for the model's own cutoffs: calibrated per label for ram_plus, 0.35 for wd. "
            "On ram_plus a value replaces every label's cutoff, and a low one returns hundreds of tags.",
        ),
    ] = None,
    character_threshold: Annotated[
        Optional[float],
        Field(ge = 0, le = 1, description = "Cutoff for wd character tags; default 0.5."),
    ] = None,
    top_k: Annotated[
        int, Field(ge = 1, le = MAX_TAGS, description = "Most tags to return, best first.")
    ] = DEFAULT_TAGS,
    service_tier: ServiceTier = None,
    max_queue_ms: MaxQueueMs = None,
    ctx: Optional[Context] = None,
) -> TagImageResult:
    """Label what is in one PNG or JPEG image (under 6 MiB, 12 megapixels and 4096 px per side) with a local tagger. Each score is an independent probability. Loads on demand."""
    payload, common = await _analyze(
        current_caller(),
        "/v1/images/tags",
        image,
        {
            "model": TAGGERS.get(model, model),
            # One extra shows whether the cap cut anything off.
            "top_k": top_k + 1,
            **present(
                general_threshold = general_threshold,
                character_threshold = character_threshold,
                service_tier = service_tier,
                max_queue_ms = max_queue_ms,
            ),
        },
        off_hint = TAGGER_OFF_HINT,
    )
    tags = _rows(payload, "tags")
    return TagImageResult(
        **common,
        tags = [ImageTag.from_route(row, score = _score(row)) for row in tags[:top_k]],
        ratings = [
            ImageRating.from_route(row, score = _score(row)) for row in _rows(payload, "ratings")
        ],
        truncated = len(tags) > top_k,
    )


def _read_mask(value: Any, size: tuple[int, int]) -> tuple[bytes, float]:
    """(PNG bytes, share of the image that is white). The size is checked before decoding."""
    from PIL import Image
    try:
        if not isinstance(value, str) or not value.startswith(MASK_PREFIX):
            raise ValueError
        data = base64.b64decode(value[len(MASK_PREFIX) :], validate = True)
        with Image.open(io.BytesIO(data), formats = ["PNG"]) as mask:
            if mask.size != size or mask.mode != "1":
                raise ValueError
            return data, mask.histogram()[255] / (size[0] * size[1])
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ToolError("Unsloth Studio returned an invalid mask") from None


def _segments(
    rows: list[dict], size: tuple[int, int], max_masks: int
) -> tuple[list[ImageSegment], list[Any], list[bytes]]:
    """Every segment with its mask's area, the best masks that fit the inline cap, and every mask."""
    segments, contents, masks, room = [], [], [], INLINE_CAP
    for row in rows:
        box = row.get("box")
        box = [number(edge) for edge in box] if isinstance(box, list) else []
        if len(box) != 4 or not all(edge is not None and math.isfinite(edge) for edge in box):
            raise ToolError("Unsloth Studio returned an invalid box")
        data, area = _read_mask(row.get("mask"), size)
        masks.append(data)
        index = None
        # A mask too large for the room left does not keep a smaller one out.
        if len(contents) < max_masks and len(data) <= room:
            index = len(contents)
            room -= len(data)
            contents.append(image_content(data, "image/png"))
        segments.append(
            ImageSegment.from_route(
                row,
                score = _score(row),
                box = [round(edge, 1) for edge in box],
                mask_score = _score(row, "mask_score") if row.get("mask_score") is not None else None,
                # Keeps a tiny mask apart from an empty one.
                mask_area = round(area, 6),
                mask_index = index,
            )
        )
    return segments, contents, masks


def _check_labels(labels: list[str]) -> None:
    """The route answers a bad label with a bare 422, so its own rule runs here for the reason."""
    try:
        grounded_sam.SegmentRequest.separate_phrases(labels)
    except ValueError:
        raise ToolError(
            "labels must be different, non-empty phrases without . ? or control characters; "
            "case and extra spaces do not count."
        ) from None


Labels = Annotated[
    list[Annotated[str, Field(min_length = 1, max_length = 64)]],
    Field(
        min_length = 1,
        max_length = grounded_sam.MAX_LABELS,
        description = 'What to find: short English noun phrases, one per item, such as "cat" or "remote control".',
    ),
]
BoxThreshold = Annotated[
    float,
    Field(ge = 0.05, le = 1, description = "Lowest detection score to keep; lower finds more."),
]
MaxDetections = Annotated[
    int,
    Field(
        ge = 1,
        le = grounded_sam.MAX_DETECTIONS,
        description = "Most objects to return, best first.",
    ),
]
MaxMasks = Annotated[
    int,
    Field(
        ge = 0,
        le = MAX_MASKS,
        description = "How many masks to return as images, best first, within 1.5 MiB in all; 0 for boxes and areas only.",
    ),
]
Segmenter = Annotated[
    Optional[Literal[grounded_sam.MODEL, "unsloth/sam3.1"]],
    Field(description = "Omit to prefer enabled SAM 3.1 on GPU. Select Grounded SAM for CPU."),
]


async def _segment(
    caller: Caller, image: ImageInput, labels: list[str], max_masks: int, options: dict[str, Any]
) -> tuple[dict[str, Any], list[Any], list[bytes]]:
    """(SegmentImageResult fields, inline mask images, every mask's PNG in segment order)."""
    _check_labels(labels)
    payload, common = await _analyze(
        caller,
        "/v1/images/segments",
        image,
        {"labels": labels, **options},
        off_hint = SEGMENTER_OFF_HINT,
    )
    width, height = integer(payload.get("width")), integer(payload.get("height"))
    if width is None or height is None or min(width, height) < 1:
        raise ToolError("Unsloth Studio returned no image size")
    segments, contents, masks = await asyncio.to_thread(
        _segments, _rows(payload, "segments"), (width, height), max_masks
    )
    # Older Grounded SAM responses predate the device field.
    if common["model"] == grounded_sam.MODEL and common["device"] is None:
        common["device"] = "cpu"
    fields = {
        **common,
        "width": width,
        "height": height,
        "segments": segments,
        "truncated": payload.get("truncated") is True,
        "masks_omitted": len(segments) - len(contents),
    }
    return fields, contents, masks


@with_heartbeat("Segmenting the image")
async def segment_image(
    image: ImageInput,
    labels: Labels,
    box_threshold: BoxThreshold = 0.35,
    max_detections: MaxDetections = 20,
    max_masks: MaxMasks = DEFAULT_MASKS,
    model: Segmenter = None,
    service_tier: ServiceTier = None,
    max_queue_ms: MaxQueueMs = None,
    ctx: Optional[Context] = None,
) -> ToolResult:
    """Find the objects that text ``labels`` name in one PNG or JPEG image (under 6 MiB, 12 megapixels and 4096 px per side) using the selected segmenter: a scored pixel box and a mask for each.
    Masks follow the JSON as black and white PNG images of width x height, white on the object; ``mask_index`` says which image belongs to a segment. A mask works as the mask_image of generate_image.
    Coordinates are of the upright image, after any EXIF rotation. Loads on demand."""
    options = {
        "box_threshold": box_threshold,
        "max_detections": max_detections,
        **present(model = model, service_tier = service_tier, max_queue_ms = max_queue_ms),
    }
    fields, contents, _ = await _segment(current_caller(), image, labels, max_masks, options)
    return media_result(contents, SegmentImageResult(**fields))


@with_heartbeat("Segmenting and uploading")
async def segment_and_upload(
    image: ImageInput,
    labels: Labels,
    mask_upload_urls: Annotated[
        list[str],
        Field(
            min_length = 1,
            max_length = grounded_sam.MAX_DETECTIONS,
            description = "Signed HTTPS PUT URLs for your own storage, best mask first: URL i gets the "
            "PNG of segments[i]. Each PUT replaces what is at its URL.",
        ),
    ],
    box_threshold: BoxThreshold = 0.35,
    max_detections: MaxDetections = 20,
    max_masks: MaxMasks = 0,
    model: Segmenter = None,
    service_tier: ServiceTier = None,
    max_queue_ms: MaxQueueMs = None,
    ctx: Optional[Context] = None,
) -> ToolResult:
    """segment_image that also uploads the mask PNGs (image/png) to your own storage. Masks are not kept in Unsloth Studio, so this is the only way to store them.
    ``uploads`` reports each mask by index; a failed upload does not fail the call. With fewer objects than URLs, the rest are ``unused`` and not touched. The server owner must allow the storage origin."""
    caller = current_caller()
    destinations = await uploads.plan(caller, mask_upload_urls)
    options = {
        "box_threshold": box_threshold,
        "max_detections": max_detections,
        **present(model = model, service_tier = service_tier, max_queue_ms = max_queue_ms),
    }
    fields, contents, masks = await _segment(caller, image, labels, max_masks, options)
    sent = await uploads.send(
        caller, [uploads.Bytes(mask, "image/png") for mask in masks], destinations
    )
    return media_result(contents, SegmentAndUploadResult(**fields, uploads = sent))


FACTS = {"segment_and_upload": {profile.SENDS_MEDIA_OUT}}

TOOLS = (
    (tag_image, READ_ONLY),
    (segment_image, READ_ONLY, SegmentImageResult.model_json_schema()),
    (segment_and_upload, UPLOADS, SegmentAndUploadResult.model_json_schema()),
)
