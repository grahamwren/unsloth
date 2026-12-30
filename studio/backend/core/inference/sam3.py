# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-provisioned SAM 3.1 image segmentation. GPU only: it never falls back to the CPU."""

import logging
import os
import time
from pathlib import Path

from fastapi import HTTPException

from core.inference import tagging_gpu
from core.inference.gpu_scheduler import Busy
from core.inference.grounded_sam import (
    DEADLINE,
    MAX_DETECTIONS,
    MAX_LABELS,
    MAX_MASK_BYTES,
    encode_mask,
)
from core.inference.image_tagging import Cancellation, decode_image
from core.inference.ram_plus_tagging import ArtifactMismatch, verify
from hub.services.models import account_access

MODEL = "unsloth/sam3.1"
DIRECTORY_ENV = "UNSLOTH_SAM3_DIR"
WEIGHTS = "model.safetensors"
FILES = ("config.json", WEIGHTS, "processor_config.json", "tokenizer.json", "tokenizer_config.json")
# Revision cd3538905f98152ba184d2791fc5aa5d06e2ae45: SAM 3.1's image model, converted to BF16 safetensors.
SHA256 = {WEIGHTS: "28cd71c60e3034fc05ab67aa6b960d5340087fc72e456f2989b50294dd6b4dc9"}


def _open(directory, create):
    try:
        verify(directory, SHA256)
    except ArtifactMismatch:
        raise tagging_gpu.GpuUnavailable("mismatch") from None
    return (create(directory),)


# Measured on a Radeon 8060S with ROCm 7.2: 2064 MiB held between requests, 6178 MiB at the peak.
RUNTIME = tagging_gpu.Runtime(
    "sam3",
    "UNSLOTH_SAM3_GPU_PYTHON",
    FILES,
    _open,
    "UNSLOTH_SAM3_GPU_MIB",
    8192,
    verified = True,
    scratch = True,
    work = "segmentation",
    aotriton_env = "UNSLOTH_SAM3_ROCM_AOTRITON",
)


def enabled():
    """The model directory, or None unless the owner enabled it and this account may use it."""
    path = os.environ.get(DIRECTORY_ENV)
    return Path(path) if path and account_access.model_allowed(MODEL) else None


def provisioned(directory):
    return directory.is_absolute() and all((directory / name).is_file() for name in FILES)


def catalog():
    directory = enabled()
    if directory is None:
        return []
    acceleration = tagging_gpu.status(MODEL, RUNTIME, provisioned(directory))
    return [
        {
            "model": MODEL,
            "available": acceleration["status"] != "unavailable",
            "components": [MODEL],
            "capabilities": {
                "device": "gpu",
                "text_labels": True,
                "boxes": "xyxy",
                "masks": "png",
                "mask_score": False,
                "max_labels": MAX_LABELS,
                "max_detections": MAX_DETECTIONS,
            },
            "acceleration": acceleration,
        }
    ]


def resolve():
    directory = enabled()
    if directory is None:
        raise HTTPException(404, "Unknown image segmenter.")
    if not provisioned(directory):
        raise tagging_gpu.GpuUnavailable("files")
    return directory


def gpu_target():
    """The owner's GPU, if this account may use the model. The first call probes the runtime."""
    resolve()
    return tagging_gpu.discover(RUNTIME)


def detect(worker, image, request, cancellation):
    """Return ([(score, label, box, mask probabilities)], number of matches), best first.

    None when a label is longer than the text encoder accepts."""
    deadline = time.monotonic() + DEADLINE

    def call(header, payload = b""):
        return worker.call(header, payload, cancellation, max(0, deadline - time.monotonic()))

    try:
        return _detect(call, image, request)
    finally:
        # Also after a cancelled request, whose worker stays loaded. A failed worker is closed instead.
        if worker.clean:
            worker.call({"op": "end"}, b"", Cancellation(), tagging_gpu.RUN_TIMEOUT)


def _detect(call, image, request):
    import numpy as np

    reply, _ = call({"op": "begin", "size": image.size, "labels": request.labels}, image.tobytes())
    if not reply["fits"]:
        return None
    found, matches = [], 0
    for index, label in enumerate(request.labels):
        reply, data = call(
            {
                "op": "find",
                "label": index,
                "threshold": request.box_threshold,
                "limit": request.max_detections,
            }
        )
        matches += reply["matches"]
        height, width = reply["mask"]
        for row in np.frombuffer(data, np.float32).reshape(-1, 5 + height * width):
            box = [float(edge) * side for edge, side in zip(row[1:5], image.size * 2)]
            # A copy, because a view would keep every mask of this label in memory.
            found.append((float(row[0]), label, box, row[5:].reshape(height, width).copy()))
        found = sorted(found, key = lambda match: -match[0])[: request.max_detections]
    return found, matches


def render(probabilities, size):
    """Upsample a low-resolution mask to the image, then threshold it."""
    import numpy as np
    from PIL import Image

    # PIL's bilinear filter samples pixel centers, as SAM 3's own upsampling does.
    mask = Image.fromarray(probabilities).resize(size, Image.Resampling.BILINEAR)
    return encode_mask(np.asarray(mask) > 0.5)


def _segments(found, size, cancellation):
    segments, budget = [], MAX_MASK_BYTES
    for score, label, box, probabilities in found:
        cancellation.check()
        mask = render(probabilities, size)
        budget -= len(mask)
        if budget < 0:
            raise HTTPException(413, "Masks exceed 8 MiB. Lower max_detections.")
        segments.append({"label": label, "score": score, "box": box, "mask": mask})
    return segments


def predict(request, cancellation, target):
    """Segment on ``target`` from gpu_target, under the scheduler's GPU lease."""
    from PIL import Image

    directory = resolve()
    cancellation.check()
    image = decode_image(request.image)
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask = image)
    try:
        with tagging_gpu.session(MODEL, RUNTIME, target, directory, cancellation) as (worker,):
            result = detect(worker, rgb, request, cancellation)
        # Refused out here, so a bad label does not unload the model.
        if result is None:
            raise HTTPException(422, "A label is too long for this model.")
        found, matches = result
        return {
            "model": MODEL,
            "device": "gpu",
            "width": rgb.width,
            "height": rgb.height,
            "segments": _segments(found, rgb.size, cancellation),
            "truncated": matches > len(found),
        }
    except (HTTPException, Busy, tagging_gpu.GpuUnavailable):
        raise
    except Exception as exc:
        logging.getLogger(__name__).error(
            "Image segmentation failed for %s (%s)", MODEL, type(exc).__name__
        )
        # Runtime errors can contain the owner's local paths.
        raise HTTPException(503, "Segmenter inference failed. Check the model files.") from None
