# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError

from auth.authentication import authenticated_without_credential, get_current_subject
from core.inference import (
    image_tagging,
    inference_telemetry,
    job_history,
    service_tier,
    tagging_gpu,
)
from core.inference.gpu_scheduler import scheduler


async def require_credential(keyless: bool = Depends(authenticated_without_credential)):
    if keyless:
        raise HTTPException(401, "Image analysis requires authentication.")


router = APIRouter(
    prefix = "/images", dependencies = [Depends(require_credential), Depends(get_current_subject)]
)
_readers = threading.BoundedSemaphore(4)


@router.get("/taggers")
def taggers():
    """List owner-enabled classifiers visible to this account, their availability and device."""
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


def _gpu_engine(model):
    # The plain torch worker has no name in telemetry's engine list.
    return {"engine": "onnx"} if image_tagging.TAGGERS[model].gpu.engine == "onnx" else {}


async def run_vision(
    request: Request,
    kind: str,
    model,
    work,
    admission = service_tier.AUTO,
    *,
    engine = None,
    schedule = None,
):
    """Schedule local image analysis and retain its slot until the worker exits.

    ``schedule`` receives a runner accepting (work, placement). The default uses the CPU."""
    cancellation = image_tagging.Cancellation()

    async def watch_disconnect():
        # The upload is fully consumed. The next ASGI event is a disconnect.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                cancellation.cancel()
                return

    # A GPU fallback shares the original queue budget. Time actually spent
    # running the worker (including model setup) is outside that budget.
    remaining = admission.queue_limit(30)

    async def run(work, **placement):
        budget = remaining
        queued = time.monotonic()

        def execute():
            nonlocal remaining
            remaining = max(0, budget - (time.monotonic() - queued))
            cancellation.check()
            result = work(cancellation)
            cancellation.check()
            return result

        return await scheduler.run(
            kind,
            execute,
            model = model,
            timeout = remaining,
            admission = admission,
            check = cancellation.check,
            **placement,
        )

    watcher = asyncio.create_task(watch_disconnect())
    try:
        # From here to the answer, so it includes the wait for a turn.
        with inference_telemetry.measured(kind, engine = engine):
            if schedule:
                return await schedule(run)
            inference_telemetry.describe(device = "cpu")
            return await run(work, cpu = True)
    except asyncio.CancelledError:
        cancellation.cancel()
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions = True)


@router.post(
    "/tags",
    response_model = image_tagging.TagResult,
    response_model_exclude_none = True,
    openapi_extra = {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": image_tagging.TagRequest.model_json_schema()}
            },
        },
    },
)
async def tags(request: Request, response: Response):
    """Classify a PNG or JPEG data URL, returning independent tags and any supported ratings."""
    body = await read_body(request, image_tagging.TagRequest)
    model = body.model if body.model in image_tagging.TAGGERS else None

    def on_host(cancellation):
        return image_tagging.predict(body, cancellation)

    async def place(run):
        # One history entry, even if auto mode moves the job to the CPU.
        if image_tagging.uses_xdna(model):
            inference_telemetry.describe(engine = "onnx", device = "npu")
            return await run(on_host, npu = True)
        with job_history.track(tagging_gpu.KIND, model):
            try:
                # Only owner settings choose the device. The first call probes the runtime.
                target = await asyncio.to_thread(image_tagging.gpu_target, model)
                if target is None:
                    inference_telemetry.describe(engine = "onnx", device = "cpu")
                    return await run(on_host, cpu = True)
                inference_telemetry.describe(device = "gpu", **_gpu_engine(model))
                return await run(
                    lambda cancellation: image_tagging.predict(body, cancellation, target),
                    devices = {tagging_gpu.gpu_index(target)},
                    beside_chat = True,
                )
            except tagging_gpu.GpuUnavailable as exc:
                if tagging_gpu.mode() != "auto":
                    raise exc.as_http_exception() from None
                reason = exc.code
            inference_telemetry.describe(engine = "onnx", device = "cpu")
            return {**await run(on_host, cpu = True), "fallback_reason": reason}

    with service_tier.admit(service_tier.admission(body)) as admission:
        response.headers.update(admission.headers)
        return await run_vision(
            request, tagging_gpu.KIND, model, on_host, admission, schedule = place
        )
