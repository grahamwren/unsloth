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
        raise HTTPException(401, "Image tagging requires authentication.")


router = APIRouter(prefix = "/images", dependencies = [Depends(require_credential), Depends(get_current_subject)])
_readers = threading.BoundedSemaphore(4)


@router.get("/taggers")
def taggers():
    """List owner-enabled classifiers visible to this account and their CPU availability."""
    return image_tagging.catalog()


async def read_body(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > image_tagging.MAX_BODY:
            raise HTTPException(413, "Image tagging request exceeds 8 MiB.")
        body.extend(chunk)
    try:
        return image_tagging.TagRequest.model_validate_json(body)
    except ValidationError:
        # Pydantic error details may include the entire data URL.
        raise HTTPException(422, "Invalid image tagging request.") from None


@router.post("/tags", response_model = image_tagging.TagResult, openapi_extra = {"requestBody": {
    "required": True, "content": {"application/json": {"schema": image_tagging.TagRequest.model_json_schema()}},
}})
async def tags(request: Request):
    """Classify a PNG or JPEG data URL, returning independent tags and all rating scores."""
    if not _readers.acquire(blocking = False):
        raise HTTPException(429, "Too many tagging uploads. Retry later.")
    try:
        body = await asyncio.wait_for(read_body(request), timeout = 30)
    except asyncio.TimeoutError:
        raise HTTPException(408, "Image upload timed out.") from None
    finally:
        _readers.release()

    cancellation = image_tagging.Cancellation()

    async def watch_disconnect():
        # The upload is fully consumed. The next ASGI event is a disconnect.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                cancellation.cancel()
                return

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await scheduler.run(
            "image-tagging", lambda: image_tagging.predict(body, cancellation),
            cpu = True, timeout = 30, check = cancellation.check,
            model = body.model if body.model in image_tagging.TAGGERS else None,
        )
    except asyncio.CancelledError:
        cancellation.cancel()
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions = True)
