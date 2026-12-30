# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError

from auth.authentication import authenticated_without_credential, get_current_subject
from core.inference import image_tagging
from core.inference.gpu_scheduler import scheduler


async def require_credential(
    keyless: bool = Depends(authenticated_without_credential),
):
    if keyless:
        raise HTTPException(401, "Image analysis requires authentication.")


router = APIRouter(prefix = "/images", dependencies = [Depends(require_credential), Depends(get_current_subject)])
_readers = threading.BoundedSemaphore(4)


@router.get("/taggers")
def taggers():
    """List owner-enabled classifiers visible to this account and their configured devices."""
    return image_tagging.catalog()


async def _parse_body(request, schema):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > image_tagging.MAX_BODY:
            raise HTTPException(413, "Image analysis request exceeds 8 MiB.")
        body.extend(chunk)
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        # Pydantic error details may include the entire data URL.
        raise HTTPException(422, "Invalid image analysis request.") from None


async def read_body(request: Request, schema):
    if not _readers.acquire(blocking = False):
        raise HTTPException(429, "Too many image uploads. Retry later.")
    try:
        return await asyncio.wait_for(_parse_body(request, schema), timeout = 30)
    except asyncio.TimeoutError:
        raise HTTPException(408, "Image upload timed out.") from None
    finally:
        _readers.release()


async def run_vision(request: Request, kind: str, model, work):
    """Schedule local image analysis and retain the device slot until the worker exits."""
    cancellation = image_tagging.Cancellation()

    async def watch_disconnect():
        # The upload is fully consumed. The next ASGI event is a disconnect.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                cancellation.cancel()
                return

    def execute():
        cancellation.check()
        result = work(cancellation)
        cancellation.check()
        return result

    watcher = asyncio.create_task(watch_disconnect())
    try:
        npu = kind == "image-tagging" and image_tagging.uses_xdna(model)
        return await scheduler.run(
            kind, execute, model = model, cpu = not npu, npu = npu, timeout = 30, check = cancellation.check,
        )
    except asyncio.CancelledError:
        cancellation.cancel()
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions = True)


@router.post("/tags", response_model = image_tagging.TagResult, openapi_extra = {"requestBody": {
    "required": True, "content": {"application/json": {"schema": image_tagging.TagRequest.model_json_schema()}},
}})
async def tags(request: Request):
    """Classify a PNG or JPEG data URL, returning independent tags and any supported ratings."""
    body = await read_body(request, image_tagging.TagRequest)
    return await run_vision(
        request, "image-tagging", body.model if body.model in image_tagging.TAGGERS else None,
        lambda cancellation: image_tagging.predict(body, cancellation),
    )
