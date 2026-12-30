# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in NPU-assisted WD ViT v3 tagging on AMD XDNA 2. See studio/XDNA_TAGGING.md.

This adapter only describes the model. xdna_onnx runs it.
"""

import sys
from pathlib import Path

from fastapi import HTTPException

from core.inference import xdna_onnx
from core.inference.xdna_onnx import (  # noqa: F401  (part of this module's interface)
    CACHE_ENV,
    RUNTIME_ENV,
    Runtime,
    XdnaError,
    runtime,
)
from core.inference.xdna_onnx_worker import AtMost, ModelSpec, Tensor

MODEL = xdna_onnx.Model(
    ModelSpec(
        id = "SmilingWolf/wd-vit-tagger-v3",
        # BGR pixels from `image_tagging.wd_input`. The warmup is a blank white image.
        inputs = (Tensor("pixels", "float32", (1, 448, 448, 3), warmup = 255),),
        # The caller compares the label count with its vocabulary.
        outputs = (Tensor("scores", "float32", (1, AtMost(100_000)), low = 0, high = 1),),
        # A full inference keeps the NPU busy for about 130 ms.
        min_npu_ns = 30_000_000,
    ),
    task = "Image tagging",
    compile_seconds = 900,  # measured at 219 s
    open_seconds = 60,  # measured at 2 s from cache
    infer_seconds = 30,  # measured at 0.13 s
)


def predict(directory, pixels, cancellation):
    """Tag one `wd_input` array on the NPU-assisted worker.

    directory: trusted absolute path holding the WD v3 `model.onnx`.
    pixels: float32 array of shape (1, 448, 448, 3), as `image_tagging.wd_input` returns.
    cancellation: an `image_tagging.Cancellation`.
    Returns a read-only float32 array of shape (1, labels) with probabilities in [0, 1].
    Raises XdnaError when unavailable, HTTPException 499 on cancellation or 504 on timeout.
    """
    return xdna_onnx.host.run(MODEL, directory, {"pixels": pixels}, cancellation)["scores"]


def _summary(status):
    if not status:
        return {}
    return {
        "key": status["key"],
        "labels": status["shapes"]["scores"][1],
        "npu_ns": status["npu_ns"],
    }


def prepare(
    directory,
    cancellation,
    verbose = False,
):
    """Ensure a compiled artifact exists and leave a warm worker. Blocks for minutes when it must compile."""
    return _summary(xdna_onnx.host.prepare(MODEL, directory, cancellation, verbose))


def status():
    """{"key", "labels", "npu_ns"} for the resident worker, else {}. Never starts one."""
    return _summary(xdna_onnx.host.status(MODEL))


def cached_models():
    """Monitor residents as (kind, live instance, public ID, fallback name). Never loads or blocks."""
    resident = xdna_onnx.host.resident(MODEL)
    if resident is None:
        return []
    return [("image-tagging", resident.worker, MODEL.spec.id, "NPU-assisted WD tagger")]


def cached_models():
    from core.inference.image_tagging import WD_V3

    worker = _tagger._worker
    if worker is not None and worker.alive():
        return [("image-tagging", worker, WD_V3, "NPU-assisted WD tagger")]
    return []


def close():
    """Stop the resident WD worker and release the NPU. Leaves another model's worker alone."""
    xdna_onnx.host.close(MODEL)


def main(directory, *flags):
    """Owner command: python -m core.inference.xdna_tagging DIRECTORY [--verbose]"""
    from types import SimpleNamespace

    never = SimpleNamespace(cancelled = False, check = lambda: None)
    try:
        ready = prepare(Path(directory), never, verbose = "--verbose" in flags)
    except (XdnaError, HTTPException) as exc:
        return str(getattr(exc, "detail", exc))
    finally:
        close()
    print(
        f"Ready. The check used the NPU for {ready['npu_ns'] / 1e6:.0f} ms. Artifact {ready['key']}."
    )
    return 0


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit(main.__doc__)
    sys.exit(main(*sys.argv[1:]))
