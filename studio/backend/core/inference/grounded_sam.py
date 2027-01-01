# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-provisioned Grounded SAM: text to boxes to masks, on the scheduler's CPU worker."""

import base64
import io
import json
import logging
import os
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import HTTPException
from utils.lazy_model import BaseModel
from pydantic import ConfigDict, Field, field_validator

from core.inference.image_tagging import decode_image
from core.inference.service_tier import AdmissionFields
from hub.services.models import account_access

KIND = "image-segmentation"
# A composite ID. It is not a Hub repository.
MODEL = "grounded-sam/grounding-dino-tiny-sam2.1-hiera-tiny"
DETECTOR = "IDEA-Research/grounding-dino-tiny"
SEGMENTER = "facebook/sam2.1-hiera-tiny"
DETECTOR_ENV = "UNSLOTH_GROUNDING_DINO_TINY_DIR"
SEGMENTER_ENV = "UNSLOTH_SAM2_1_HIERA_TINY_DIR"

MAX_LABELS = 32
MAX_DETECTIONS = 50
MAX_MASK_BYTES = 8 * 1024 * 1024
MAX_ASPECT = 16  # Thinner images leave the detector fewer positions than its 900 queries.
DEADLINE = 120
NMS_IOU = 0.8

_WEIGHTS = ("config.json", "model.safetensors", "preprocessor_config.json")
_FILES = {
    DETECTOR: (*_WEIGHTS, "tokenizer.json", "tokenizer_config.json"),
    SEGMENTER: _WEIGHTS,
}

Label = Annotated[str, Field(min_length = 1, max_length = 64)]


class SegmentRequest(AdmissionFields):
    model_config = ConfigDict(extra = "forbid", strict = True, allow_inf_nan = False)
    model: Optional[str] = Field(
        default = None,
        min_length = 1,
        max_length = 128,
        description = "Omit for the recommended segmenter in GET /v1/images/segmenters.",
    )
    image: str
    labels: list[Label] = Field(min_length = 1, max_length = MAX_LABELS)
    box_threshold: float = Field(default = 0.35, ge = 0.05, le = 1)
    max_detections: int = Field(default = 20, ge = 1, le = MAX_DETECTIONS)

    @field_validator("labels")
    @classmethod
    def separate_phrases(cls, labels):
        # Grounding DINO splits its prompt on "." and "?".
        if any(not label.isprintable() or set(label) & {".", "?"} for label in labels):
            raise ValueError("Unsupported label")
        labels = [" ".join(label.lower().split()) for label in labels]
        if not all(labels) or len(set(labels)) != len(labels):
            raise ValueError("Empty or duplicate label")
        return labels


class Segment(BaseModel):
    label: str
    score: float = Field(ge = 0, le = 1)
    box: tuple[float, float, float, float]
    mask: str
    mask_score: Optional[float] = Field(
        default = None,
        ge = 0,
        le = 1,
        description = "Omitted by models that do not estimate mask quality.",
    )


class SegmentResult(BaseModel):
    model: str
    width: int
    height: int
    segments: list[Segment]
    truncated: bool
    device: Optional[Literal["gpu"]] = Field(
        default = None,
        description = "Where this inference ran. Omitted by Grounded SAM, which uses the CPU.",
    )


def _check_config(directory, model_types):
    if (directory / "adapter_config.json").exists():
        raise ValueError("Adapters are not supported")
    config = json.loads((directory / "config.json").read_text("utf-8"))
    # A named backbone would make Transformers resolve a second repository.
    if config.get("model_type") not in model_types or any(
        config.get(key) for key in ("backbone", "use_pretrained_backbone", "use_timm_backbone")
    ):
        raise ValueError("Unexpected model configuration")


def _load_weights(cls, directory):
    import torch

    model, info = cls.from_pretrained(
        str(directory),
        local_files_only = True,
        use_safetensors = True,
        trust_remote_code = False,
        dtype = torch.float32,
        output_loading_info = True,
    )
    # Transformers otherwise fills absent weights with random values and only warns.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete model weights")
    return model.to("cpu").eval()


@lru_cache(maxsize = 1)
def load_models(detector_dir, segmenter_dir):
    """Load both models once per process. Nothing else reads weights."""
    from transformers import (
        BertTokenizerFast,
        GroundingDinoForObjectDetection,
        GroundingDinoImageProcessor,
        GroundingDinoProcessor,
        Sam2ImageProcessor,
        Sam2Model,
        Sam2Processor,
    )

    _check_config(detector_dir, {"grounding-dino"})
    _check_config(segmenter_dir, {"sam2", "sam2_video"})

    def local(cls, directory):
        return cls.from_pretrained(str(directory), local_files_only = True, trust_remote_code = False)

    return (
        GroundingDinoProcessor(
            local(GroundingDinoImageProcessor, detector_dir),
            local(BertTokenizerFast, detector_dir),
        ),
        _load_weights(GroundingDinoForObjectDetection, detector_dir),
        Sam2Processor(local(Sam2ImageProcessor, segmenter_dir)),
        _load_weights(Sam2Model, segmenter_dir),
    )


def cached_models():
    """Monitor residents as (kind, stable instance, public ID, fallback name). Never loads."""
    if not load_models.cache_info().currsize:
        return []
    return [(KIND, load_models, MODEL, "Image segmenter")]


@contextmanager
def interruptible(model, check):
    """Run check before every submodule. The single CPU lane means one request owns the hooks."""
    hooks = []
    try:
        for module in model.modules():
            hooks.append(module.register_forward_pre_hook(lambda *_: check()))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def token_owners(input_ids, tokenizer, count):
    """Map each prompt token to its label index, or -1 for separators and special tokens."""
    owners, current = [], 0
    separator = tokenizer.convert_tokens_to_ids(".")
    ignored = {tokenizer.cls_token_id, tokenizer.sep_token_id}
    for token in input_ids:
        if token == tokenizer.unk_token_id:
            raise HTTPException(422, "A label contains text the detector cannot read.")
        owners.append(-1 if token in ignored or token == separator else current)
        current += token == separator
    if current != count or set(owners) - {-1} != set(range(count)):
        raise HTTPException(422, "A label contains text the detector cannot read.")
    return owners


def detect(processor, model, image, request, check):
    """Return [(label index, score, xyxy box)], best first, and whether the cap dropped any."""
    import torch
    from torchvision.ops import batched_nms, box_convert

    inputs = processor(images = image, text = [request.labels], return_tensors = "pt")
    tokens = inputs["input_ids"][0].tolist()
    # The model silently drops prompt tokens past this length.
    if len(tokens) > model.config.max_text_len:
        raise HTTPException(422, "The labels are too long in total.")
    owners = torch.tensor(token_owners(tokens, processor.tokenizer, len(request.labels)))
    check()
    with interruptible(model, check):
        output = model(**inputs)
    check()

    columns = (owners >= 0).nonzero()[:, 0]
    scores, best = output.logits[0].sigmoid()[:, columns].max(-1)
    boxes = output.pred_boxes[0]
    if not (torch.isfinite(scores).all() and torch.isfinite(boxes).all()):
        raise ValueError("Invalid detections")
    width, height = image.size
    size = torch.tensor([width, height, width, height], dtype = boxes.dtype)
    boxes = box_convert(boxes, "cxcywh", "xyxy").clamp(0, 1) * size
    keep = (scores > request.box_threshold) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
    scores, boxes, labels = scores[keep], boxes[keep], owners[columns[best[keep]]]
    order = batched_nms(boxes, scores, labels, NMS_IOU)
    top = order[: request.max_detections]
    found = list(zip(labels[top].tolist(), scores[top].tolist(), boxes[top].tolist()))
    return found, len(order) > len(top)


def encode_mask(mask):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(mask).save(buffer, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def segment(processor, model, image, boxes, check):
    """Yield (mask data URL, predicted IoU) per box, holding one full-size mask at a time."""
    import torch

    size = [(image.height, image.width)]
    budget = MAX_MASK_BYTES
    with interruptible(model, check):
        pixels = processor(images = image, return_tensors = "pt")["pixel_values"]
        embeddings = model.get_image_embeddings(pixels)
        for box in boxes:
            check()
            prompt = processor(input_boxes = [[box]], original_sizes = size, return_tensors = "pt")
            output = model(
                image_embeddings = embeddings,
                input_boxes = prompt["input_boxes"],
                multimask_output = False,
            )
            quality = output.iou_scores.item()
            if not torch.isfinite(output.pred_masks).all() or not 0 <= quality <= 1:
                raise ValueError("Invalid mask")
            [mask] = processor.post_process_masks(output.pred_masks, size)
            encoded = encode_mask(mask[0, 0].numpy())
            budget -= len(encoded)
            if budget < 0:
                raise HTTPException(413, "Masks exceed 8 MiB. Lower max_detections.")
            yield encoded, quality


def run(directories, image, request, cancellation):
    import torch
    from PIL import Image

    cancellation.check()
    detector_processor, detector, segmenter_processor, segmenter = load_models(*directories)
    deadline = time.monotonic() + DEADLINE

    def check():
        cancellation.check()
        if time.monotonic() >= deadline:
            raise HTTPException(504, "Image segmentation timed out.")

    check()
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask = image)
    with torch.inference_mode():
        found, truncated = detect(detector_processor, detector, rgb, request, check)
        boxes = [box for _, _, box in found]
        masks = list(segment(segmenter_processor, segmenter, rgb, boxes, check)) if found else []
    check()
    return {
        "width": image.width,
        "height": image.height,
        "truncated": truncated,
        "segments": [
            {
                "label": request.labels[index],
                "score": score,
                "box": box,
                "mask": mask,
                "mask_score": quality,
            }
            for (index, score, box), (mask, quality) in zip(found, masks)
        ],
    }


def enabled():
    """Both component directories, or None unless the owner enabled and allows both."""
    paths = [os.environ.get(name) for name in (DETECTOR_ENV, SEGMENTER_ENV)]
    if all(paths) and all(account_access.model_allowed(repo) for repo in (DETECTOR, SEGMENTER)):
        return tuple(map(Path, paths))
    return None


def available(directories):
    return all(
        directory.is_absolute() and all((directory / name).is_file() for name in _FILES[repo])
        for repo, directory in zip((DETECTOR, SEGMENTER), directories)
    ) and all(find_spec(name) is not None for name in ("torch", "torchvision", "transformers"))


def catalog():
    directories = enabled()
    if directories is None:
        return {"data": []}
    return {
        "data": [
            {
                "model": MODEL,
                "available": available(directories),
                "components": [DETECTOR, SEGMENTER],
                "capabilities": {
                    "device": "cpu",
                    "text_labels": True,
                    "boxes": "xyxy",
                    "masks": "png",
                    "max_labels": MAX_LABELS,
                    "max_detections": MAX_DETECTIONS,
                },
            }
        ]
    }


def resolve(model):
    """Admit only the catalog ID, so no client string reaches the scheduler."""
    directories = enabled()
    if model != MODEL or directories is None:
        raise HTTPException(404, "Unknown image segmenter.")
    if not available(directories):
        raise HTTPException(503, "Segmenter unavailable. Check local provisioning.")
    return directories


def predict(request, cancellation):
    directories = resolve(request.model)
    cancellation.check()
    image = decode_image(request.image)
    if max(image.size) > MAX_ASPECT * min(image.size):
        raise HTTPException(422, "The image is too narrow. The limit is 16:1.")
    try:
        return {"model": MODEL, **run(directories, image, request, cancellation)}
    except HTTPException:
        raise
    except Exception as exc:
        logging.getLogger(__name__).error("Image segmentation failed (%s)", type(exc).__name__)
        # Runtime errors can contain the owner's local paths.
        raise HTTPException(503, "Segmenter inference failed. Check the model files.") from None
