# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Usage analytics that third-party libraries send on their own stay off in Studio and the CLI.

Separate from operator observability: OTEL_EXPORTER_OTLP_ENDPOINT never turns these on. Only Studio and CLI
processes call this, never `import unsloth`, so a host application keeps its own settings.
"""

import os
from collections.abc import MutableMapping
from typing import Optional

USAGE_ANALYTICS_OFF: dict[str, str] = {
    # huggingface_hub, transformers and diffusers read it once, at import.
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # vLLM inside a training or eval process. Managed engines get theirs from engine_adapters.
    "VLLM_NO_USAGE_STATS": "1",
}


def default_usage_analytics_off(environ: Optional[MutableMapping[str, str]] = None) -> None:
    """Call before huggingface_hub is imported; spawned workers inherit it. An explicit value such as "0" is kept."""
    environ = os.environ if environ is None else environ
    for name, value in USAGE_ANALYTICS_OFF.items():
        if not environ.get(name, "").strip():
            environ[name] = value
