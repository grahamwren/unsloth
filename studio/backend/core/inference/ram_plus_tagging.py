# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RAM++ artifacts and preprocessing. The graph is ONNX, so no checkpoint is unpickled."""

import hashlib

RAM_PLUS = "xinyu1205/recognize-anything-plus-model"
MODEL_FILE = "ram_plus.onnx"
LABELS_FILE = "ram_tag_list.txt"
THRESHOLDS_FILE = "ram_tag_list_threshold.txt"

# A graph does not declare its normalization or whether it returns logits, and other RAM++
# exports with the same shapes differ. Pin the one export checked against the original model.
SHA256 = {
    MODEL_FILE: "4197a2cd19b6623e1286e9feda991e793fed7749ed9cee9793b174fee0eb844f",
    LABELS_FILE: "5d96d2f7225527480ad773aaac76b6e5c08a18adf6eae9ca7d2ab923d5e7bd8b",
    THRESHOLDS_FILE: "b6f81d0de1bc7f9c251af512c413eae976c77dbfbadf700d4e3d90510f4c6447",
}


class ArtifactMismatch(ValueError):
    """A provisioned file is not the pinned revision."""


def verify(directory, pins = SHA256):
    # Smallest first, so a wrong vocabulary fails before hashing the weights.
    for name in sorted(pins, key = lambda name: (directory / name).stat().st_size):
        digest = hashlib.sha256()
        with open(directory / name, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != pins[name]:
            raise ArtifactMismatch(name)


def ram_vocabulary(directory):
    """Return (label, threshold) pairs in output order and the vocabulary version."""
    import numpy as np

    labels = (directory / LABELS_FILE).read_text(encoding = "utf-8").splitlines()
    # The original compares float32 scores with float32 thresholds.
    thresholds = np.loadtxt(directory / THRESHOLDS_FILE, dtype = np.float32, ndmin = 1).tolist()
    if len(labels) != len(thresholds):
        raise ValueError("RAM++ labels and thresholds differ in length")
    return list(zip(labels, thresholds)), "sha256:" + SHA256[LABELS_FILE]


def ram_input(image):
    """Match the original transform: squash to 384 x 384, then ImageNet-normalized NCHW RGB."""
    import numpy as np
    from PIL import Image

    canvas = Image.new("RGB", image.size, "white")
    canvas.paste(image, mask = image)
    resized = canvas.resize((384, 384), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype = np.float32) / 255
    pixels = (pixels - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def ram_scores(logits):
    import numpy as np

    if not np.all(np.isfinite(logits)):
        raise ValueError("Invalid RAM++ logits")
    return 1 / (1 + np.exp(-logits))
