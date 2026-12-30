# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-provisioned image classifiers. Only the scheduler's CPU worker loads weights."""

import base64
import csv
import hashlib
import io
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from hub.services.models import account_access

MAX_BODY = 8 * 1024 * 1024
WD_V3 = "SmilingWolf/wd-vit-tagger-v3"


class TagRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid", strict = True, allow_inf_nan = False)
    model: str = Field(min_length = 1, max_length = 128)
    image: str
    general_threshold: float = Field(default = 0.35, ge = 0, le = 1)
    character_threshold: float = Field(default = 0.5, ge = 0, le = 1)
    top_k: Optional[int] = Field(default = None, ge = 1, le = 1000)


class ScoredLabel(BaseModel):
    label: str
    score: float = Field(ge = 0, le = 1)


class Tag(ScoredLabel):
    category: str


class TagResult(BaseModel):
    model: str
    vocabulary_version: str
    tags: list[Tag]
    ratings: list[ScoredLabel]


def decode_image(data_url):
    from PIL import Image, ImageOps

    header, _, payload = data_url.partition(",")
    fmt = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}.get(header)
    if not fmt:
        raise HTTPException(422, "Expected a PNG or JPEG base64 data URL.")
    try:
        raw = base64.b64decode(payload, validate = True)
        with Image.open(io.BytesIO(raw), formats = [fmt]) as image:
            if max(image.size) > 4096 or image.width * image.height > 12_000_000:
                raise HTTPException(413, "Image dimensions exceed the tagging limit.")
            if getattr(image, "is_animated", False):
                raise ValueError
            image = ImageOps.exif_transpose(image)
            if fmt == "PNG" and (image.mode == "I" or image.mode.startswith("I;16")):
                image = image.convert("I").point(lambda value: value * (1 / 257)).convert("L")
            return image.convert("RGBA")
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions exceed the tagging limit.") from None
    except (ValueError, OSError, SyntaxError, OverflowError):
        raise HTTPException(422, "Invalid or animated image.") from None


def wd_input(image):
    import numpy as np
    from PIL import Image

    # WD v3 ONNX includes normalization. Composite alpha and pad before resizing.
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2), image)
    resized = canvas.resize((448, 448), Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(resized)[None, :, :, ::-1], dtype = np.float32)


def wd_vocabulary(path):
    raw = path.read_bytes()
    categories = {"9": "rating", "0": "general", "4": "character"}
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    labels = [(row["name"], categories[row["category"]]) for row in rows]
    names = {name for name, _ in labels}
    if not all(names) or len(names) != len(labels) or {
        name for name, category in labels if category == "rating"
    } != {"general", "sensitive", "questionable", "explicit"}:
        raise ValueError("Invalid WD vocabulary")
    return labels, "sha256:" + hashlib.sha256(raw).hexdigest()


def wd_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options = options, providers = ["CPUExecutionProvider"])


@lru_cache(maxsize = 1)
def load_wd(directory):
    labels, version = wd_vocabulary(directory / "selected_tags.csv")
    session = wd_session(directory / "model.onnx")
    (source,) = session.get_inputs()
    (output,) = session.get_outputs()
    if source.type != "tensor(float)" or source.shape[1:] != [448, 448, 3]:
        raise ValueError("Unexpected WD input")
    if output.type != "tensor(float)" or len(output.shape) != 2 or output.shape[1] != len(labels):
        raise ValueError("Unexpected WD label count")
    return session, source.name, labels, version


class Cancellation:
    """One request, shared by the ASGI task and the worker thread."""

    def __init__(self):
        self.cancelled = False
        self.options = None

    def cancel(self):
        self.cancelled = True
        if self.options is not None:
            self.options.terminate = True

    def check(self):
        if self.cancelled:
            raise HTTPException(499, "Client disconnected.")


def wd_predict(directory, image, request, cancellation):
    import numpy as np
    import onnxruntime as ort

    cancellation.check()
    session, name, labels, version = load_wd(directory)
    cancellation.check()

    inputs = {name: wd_input(image)}
    options = cancellation.options = ort.RunOptions()
    cancellation.check()
    # Ask ORT to stop between operators. Keep the scheduler lease until it returns.
    deadline = threading.Timer(60, setattr, args = (options, "terminate", True))
    deadline.start()
    try:
        (scores,) = session.run(None, inputs, options)
    finally:
        deadline.cancel()
        cancellation.check()
        if getattr(options, "terminate", False):
            raise HTTPException(504, "Image tagging timed out.") from None
    if scores.shape != (1, len(labels)) or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid WD probabilities")
    tags, ratings = [], []
    for (label, category), score in zip(labels, scores[0]):
        item = {"label": label, "score": float(score)}
        if category == "rating":
            ratings.append(item)
        elif float(score) > (request.general_threshold if category == "general" else request.character_threshold):
            tags.append({**item, "category": category})
    tags.sort(key = lambda item: -item["score"])
    return {"tags": tags[:request.top_k], "ratings": ratings, "vocabulary_version": version}


@dataclass(frozen = True)
class Tagger:
    directory_env: str
    files: tuple[str, ...]
    categories: tuple[str, ...]
    predict: Callable[[Path, object, TagRequest, Cancellation], dict]

    def available(self, directory):
        return (
            directory.is_absolute()
            and all((directory / name).is_file() for name in self.files)
            and find_spec("onnxruntime") is not None
        )


TAGGERS = {
    WD_V3: Tagger(
        "UNSLOTH_WD_VIT_TAGGER_V3_DIR", ("model.onnx", "selected_tags.csv"),
        ("general", "character", "rating"), wd_predict,
    ),
}


def enabled():
    for model, adapter in TAGGERS.items():
        path = os.environ.get(adapter.directory_env)
        if path and account_access.model_allowed(model):
            yield model, adapter, Path(path)


def catalog():
    return {"data": [
        {
            "model": model, "available": adapter.available(directory),
            "categories": adapter.categories,
            "capabilities": {"device": "cpu", "multi_label": True, "ratings": True},
        }
        for model, adapter, directory in enabled()
    ]}


def predict(request, cancellation):
    for model, adapter, directory in enabled():
        if request.model != model:
            continue
        if not adapter.available(directory):
            raise HTTPException(503, "Tagger unavailable. Check local provisioning.")
        cancellation.check()
        image = decode_image(request.image)
        try:
            return {"model": model, **adapter.predict(directory, image, request, cancellation)}
        except HTTPException:
            raise
        except Exception as exc:
            logging.getLogger(__name__).error("Image tagging failed for %s (%s)", model, type(exc).__name__)
            # Runtime errors can contain the owner's local paths.
            raise HTTPException(503, "Tagger inference failed. Check the model and vocabulary.") from None
    raise HTTPException(404, "Unknown image tagger.")
