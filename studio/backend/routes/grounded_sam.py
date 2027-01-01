# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

from fastapi import APIRouter, Depends, Request, Response

from auth.authentication import get_current_subject
from core.inference import (
    grounded_sam,
    inference_telemetry,
    job_history,
    sam3,
    service_tier,
    tagging_gpu,
)
from routes import image_tagging

router = APIRouter(
    prefix = "/images",
    dependencies = [Depends(image_tagging.require_credential), Depends(get_current_subject)],
)


@router.get("/segmenters")
def segmenters():
    """List the owner-enabled segmenters visible to this account, their availability and device."""
    rows = [*sam3.catalog(), *grounded_sam.catalog()["data"]]
    return {"data": [{**row, "recommended": row["model"] == _default_model()} for row in rows]}


def _default_model():
    """SAM 3.1 where the owner enabled it for this account. A failing GPU does not change the choice."""
    return grounded_sam.MODEL if sam3.enabled() is None else sam3.MODEL


async def _on_gpu(request, body, admission):
    """Run SAM 3 beside chat on the owner's GPU. The device is never the client's choice."""

    async def place(run):
        # One history entry, even if the GPU is refused before the job is queued.
        with job_history.track(grounded_sam.KIND, sam3.MODEL):
            inference_telemetry.describe(device = "gpu")
            try:
                target = await asyncio.to_thread(sam3.gpu_target)
                return await run(
                    lambda cancellation: sam3.predict(body, cancellation, target),
                    devices = {tagging_gpu.gpu_index(target)},
                    beside_chat = True,
                )
            except tagging_gpu.GpuUnavailable as exc:
                raise exc.as_http_exception("segmentation") from None

    return await image_tagging.run_vision(
        request,
        grounded_sam.KIND,
        sam3.MODEL,
        None,
        admission,
        schedule = place,
        engine = sam3.RUNTIME.engine,
    )


@router.post(
    "/segments",
    response_model = grounded_sam.SegmentResult,
    response_model_exclude_none = True,
    openapi_extra = {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": grounded_sam.SegmentRequest.model_json_schema()}
            },
        }
    },
)
async def segments(request: Request, response: Response):
    """Find text labels in a PNG or JPEG data URL, returning scored boxes and pixel masks."""
    body = await image_tagging.read_body(request, grounded_sam.SegmentRequest)
    if body.model is None:
        body = body.model_copy(update = {"model": _default_model()})
    with service_tier.admit(service_tier.admission(body)) as admission:
        if body.model == sam3.MODEL:
            response.headers.update(admission.headers)
            return await _on_gpu(request, body, admission)
        grounded_sam.resolve(body.model)
        response.headers.update(admission.headers)
        return await image_tagging.run_vision(
            request,
            grounded_sam.KIND,
            grounded_sam.MODEL,
            lambda cancellation: grounded_sam.predict(body, cancellation),
            admission,
            engine = "transformers",
        )
