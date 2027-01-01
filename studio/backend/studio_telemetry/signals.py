# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The only names and values that may leave the process. See README.md."""

from __future__ import annotations

import re

SERVICE_NAME = "unsloth-studio"
OTHER = "other"

# Metric dimensions and span attributes. A value outside its set is sent as "other".
VALUES: dict[str, set[str]] = {
    "queue": {"gpu", "cpu", "npu", "image", "video", "embedding", "llama"},
    "kind": {
        "chat",
        "embedding",
        "decision",
        "tagging",
        "segmentation",
        "image",
        "audio",
        "video",
        "export",
        "training",
        "image-training",
        "handoff",
    },
    "device": {"gpu", "cpu", "npu", "remote"},
    "tier": {"default", "flex", "priority", "background"},
    "engine": {
        "llama_cpp",
        "transformers",
        "mlx",
        "vllm",
        "sglang",
        "diffusers",
        "sd_cpp",
        "audio_cpp",
        "whisper_cpp",
        "onnx",
        "torch",
        "sam3",
        "lemonade",
        "fastflowlm",
        "laya",
        "clef",
        "external",
    },
    "outcome": {"ok", "error", "cancelled", "timeout", "rejected"},
    "error.type": {
        "internal",
        "server_error",
        "invalid_request",
        "denied",
        "not_found",
        "conflict",
        "queue_full",
        "unavailable",
        "timeout",
        "out_of_memory",
        "connection",
    },
    "reason": {
        "running",
        "queued_ahead",
        "slots_busy",
        "handoff",
        "chat_active",
        "retry",
        "evicted",
        "idle",
        "manual",
        "replaced",
        "swap",
        "api",
    },
    "event": {"load", "unload", "download"},
    "direction": {"upload", "download", "input", "output"},
    "signal": {"traces", "metrics"},
    # Names known only at run time. Fill it with register_values().
    "tool": set(),
}

# Studio's older labels for the same kinds of work.
ALIASES: dict[str, dict[str, str]] = {
    "kind": {
        "diffusion": "image",
        "decisions": "decision",
        "image-tagging": "tagging",
        "image-segmentation": "segmentation",
        "model-load": "chat",
        "image-load": "image",
        "video-load": "video",
        "stt-load": "audio",
    },
    "engine": {"llama.cpp": "llama_cpp", "llama-server": "llama_cpp", "sd.cpp": "sd_cpp"},
}

SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800)
BYTES = tuple(4**n * 1024 for n in range(11))

_JOB = ("queue", "kind", "device")
_RESULT = ("outcome", "error.type")
_INFERENCE = ("kind", "engine", "device")

_REQUEST = ("http.request.method", "http.route", "http.response.status_code", "error.type")

# name: (instrument, unit, dimensions)
METRICS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "http.server.request.duration": ("histogram", "s", _REQUEST),
    "http.server.active_requests": ("updown", "{request}", ("http.request.method",)),
    "studio.queue.wait.duration": ("histogram", "s", (*_JOB, "tier", "outcome")),
    "studio.queue.waiting": ("updown", "{job}", _JOB),
    "studio.queue.active": ("updown", "{job}", _JOB),
    "studio.queue.contention": ("counter", "{job}", (*_JOB, "reason")),
    "studio.job.duration": ("histogram", "s", (*_JOB, *_RESULT)),
    "studio.model.load.duration": ("histogram", "s", (*_INFERENCE, *_RESULT)),
    "studio.model.evict.duration": ("histogram", "s", ("kind", *_RESULT)),
    "studio.model.lifecycle": ("counter", "{event}", ("event", "reason")),
    "studio.inference.duration": ("histogram", "s", (*_INFERENCE, *_RESULT)),
    "studio.inference.ttft": ("histogram", "s", _INFERENCE),
    "studio.inference.tokens": ("counter", "{token}", (*_INFERENCE, "direction")),
    "studio.mcp.tool.duration": ("histogram", "s", ("tool", *_RESULT)),
    "studio.media.transfer.duration": ("histogram", "s", ("direction", "kind", *_RESULT)),
    "studio.media.transfer.bytes": ("histogram", "By", ("direction", "kind", "outcome")),
    "studio.telemetry.export.failures": ("counter", "{batch}", ("signal",)),
}

# Operation (and span) name: the metric that gets its duration.
OPERATIONS: dict[str, str] = {
    "studio.model.load": "studio.model.load.duration",
    "studio.model.evict": "studio.model.evict.duration",
    "studio.inference": "studio.inference.duration",
    "studio.mcp.tool": "studio.mcp.tool.duration",
    "studio.media.transfer": "studio.media.transfer.duration",
}

_REGISTERED_MAX = 256
_REGISTERED_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)


def register_values(dimension: str, values) -> None:
    """Only for names that Studio's own code defines. Never for anything a user or a client typed."""
    if dimension != "tool":
        raise ValueError(f"{dimension} has a fixed set of values.")
    known = VALUES[dimension]
    for value in values:
        if _REGISTERED_NAME.fullmatch(value) and len(known) < _REGISTERED_MAX:
            known.add(value)


def attribute(dimension: str) -> str:
    standard = dimension == "error.type" or dimension.startswith("http.")
    return dimension if standard else f"studio.{dimension}"


def clean(dims) -> dict[str, str]:
    """Drop unknown dimensions and replace unknown values, so a mistake cannot export user data."""
    kept = {}
    for name, value in dims.items():
        allowed = VALUES.get(name)
        if allowed is None or value is None:
            continue
        if isinstance(value, str):
            value = ALIASES.get(name, {}).get(value, value)
        kept[name] = value if isinstance(value, str) and value in allowed else OTHER
    return kept


def classify(error) -> tuple[str, str | None]:
    """(outcome, error.type). Reads types and status codes only, never a message."""
    import asyncio

    if error is None:
        return "ok", None
    if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
        return "cancelled", None
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        if status == 499:
            return "cancelled", None
        if status in (408, 504):
            return "timeout", "timeout"
        if status >= 500:
            return ("rejected", "unavailable") if status == 503 else ("error", "server_error")
        named = {401: "denied", 403: "denied", 404: "not_found", 409: "conflict", 429: "queue_full"}
        return "rejected", named.get(status, "invalid_request")
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return "timeout", "timeout"
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
        return "error", "out_of_memory"
    if isinstance(error, FileNotFoundError):
        return "error", "not_found"
    if isinstance(error, PermissionError):
        return "error", "denied"
    if isinstance(error, ConnectionError):
        return "error", "connection"
    return "error", "internal"
