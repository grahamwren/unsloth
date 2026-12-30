# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from fastapi import APIRouter, Depends, Request, Response

from auth.authentication import get_current_subject
from core.inference import grounded_sam, service_tier
from routes import image_tagging

router = APIRouter(
    prefix = "/images",
    dependencies = [Depends(image_tagging.require_credential), Depends(get_current_subject)],
)


@router.get("/segmenters")
def segmenters():
    """List the owner-enabled segmenters visible to this account and their CPU availability."""
    return grounded_sam.catalog()


@router.post(
    "/segments",
    response_model = grounded_sam.SegmentResult,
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
    with service_tier.admit(service_tier.admission(body)) as admission:
        grounded_sam.resolve(body.model)
        response.headers.update(admission.headers)
        return await image_tagging.run_vision(
            request,
            grounded_sam.KIND,
            grounded_sam.MODEL,
            lambda cancellation: grounded_sam.predict(body, cancellation),
            admission,
        )
