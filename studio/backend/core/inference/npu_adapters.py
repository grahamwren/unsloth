# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Trusted ONNX adapters sharing Studio's physical NPU and worker lifecycle."""

import logging
import sys

logger = logging.getLogger(__name__)

# Inspect already imported adapters only. Monitor and shutdown must never load a model.
_ADAPTERS = ("core.inference.xdna_tagging",)


def loaded():
    for name in _ADAPTERS:
        module = sys.modules.get(name)
        if module is not None:
            yield module


def cached_models():
    for adapter in loaded():
        try:
            yield from adapter.cached_models()
        except Exception as exc:
            logger.debug("XDNA residency unavailable (%s)", type(exc).__name__)


def close():
    for adapter in loaded():
        try:
            adapter.close()
        except Exception as exc:
            logger.warning("Stopping XDNA worker failed (%s)", type(exc).__name__)
