# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read-only Studio schedule. Never expose a cancellation handle or a backend job identifier."""

from __future__ import annotations

import functools
import hashlib
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from loggers import get_logger
from utils.account_context import current_account_id

logger = get_logger(__name__)
_ID_KEY = os.urandom(32)


def job(source, identity, kind, now, submitted, started = None, resources = ()):
    opaque = hashlib.blake2s(
        f"{source}:{identity}".encode(), key = _ID_KEY, digest_size = 16
    ).hexdigest()
    return {
        "id": opaque,
        "kind": kind,
        "state": "waiting" if started is None else "running",
        "age_s": max(0, now - submitted),
        "running_s": None if started is None else max(0, now - started),
        "resource_ids": list(resources),
    }


def llama_resources(llama):
    """Use the serving slot's observed buffers, not its requested placement or other slots."""
    if getattr(llama, "_gpu_offload_active", None) is False:
        return ["cpu"]
    try:
        physical = llama.gpu_footprint_gb()
        if physical:
            return [f"gpu:{i}" for i, gb in physical.items() if gb > 0]
        vulkan = llama.vulkan_gpu_footprint_gb() or {}
        if vulkan:
            return [f"gpu:vulkan:{i}" for i, gb in vulkan.items() if gb > 0]
    except Exception as exc:
        logger.debug("Chat GPU placement unavailable: %s", exc)
    # Only retained by snapshot when the inventory confirms a single Apple GPU.
    return ["gpu:apple"] if getattr(llama, "_gpu_offload_active", None) is True else []


def _gpus():
    from utils.hardware.hardware import (
        get_apple_metal_inference_gpu_info,
        get_backend_visible_gpu_info,
        get_cross_vendor_inference_gpu_info,
        get_vulkan_inference_gpu_info,
    )

    info = get_backend_visible_gpu_info()
    if not info.get("devices"):
        info = (
            get_apple_metal_inference_gpu_info()
            or get_cross_vendor_inference_gpu_info()
            or get_vulkan_inference_gpu_info()
            or info
        )
    for device in info.get("devices", []):
        index = device["index"]
        kind = device.get("index_kind", info.get("index_kind"))
        prefix = {"physical": "gpu", "vulkan": "gpu:vulkan"}.get(kind, "gpu:visible")
        apple = info.get("backend") in ("metal", "mlx") and len(info["devices"]) == 1
        resource = {
            "id": "gpu:apple" if apple else f"{prefix}:{index}",
            "name": device.get("name") or f"GPU {index}",
            "kind": "gpu",
        }
        if memory := device.get("memory_total_gb"):
            shared = " shared" if device.get("shared_memory") else ""
            resource["detail"] = f"{memory:g} GB{shared}"
        yield resource


@functools.lru_cache(maxsize = 2)
def inventory(include_npu, minute):
    """Share slow hardware probes across polls. Keep managed callers out of owner-only NPU detection."""
    from routes.system_live import cpu_name

    resources = [{"id": "cpu", "kind": "cpu", "name": cpu_name() or "CPU"}]
    try:
        resources.extend(_gpus())
    except Exception as exc:
        logger.debug("Schedule GPU inventory unavailable: %s", exc)
    if include_npu:
        try:
            from utils.hardware.npu import detect_amd_npu

            hardware = detect_amd_npu()
            if hardware.get("present"):
                resources.append({"id": "npu", "kind": "npu", "name": hardware.get("name") or "AMD NPU"})
        except Exception as exc:
            logger.debug("Schedule NPU inventory unavailable: %s", exc)
    return resources


_direct = {}
_lock = threading.Lock()


@contextmanager
def running(kind, resources = (), *, waiting = False):
    """Work without a scheduler lease, held until the actual worker exits."""
    key = os.urandom(16).hex()
    with _lock:
        now = time.monotonic()
        _direct[key] = (current_account_id(), kind, now, None if waiting else now, resources)
    from core.inference import job_history

    try:
        with job_history.track(kind):
            yield key
    finally:
        with _lock:
            del _direct[key]


_decision = ContextVar("schedule_decision", default = None)


@contextmanager
def decision(npu):
    """One identity while the local request waits for a transition, loads and executes."""
    with running("decision", ("npu",) if npu else (), waiting = True) as key:
        token = _decision.set(key)
        try:
            yield
        finally:
            _decision.reset(token)


def decision_executing(active):
    key = _decision.get()
    if key is not None:
        _set_executing((key,), active)


def _set_executing(keys, active):
    if not keys:
        return
    with _lock:
        started = time.monotonic() if active else None
        for key in keys:
            # A batch rider can disconnect while the leader keeps rendering.
            if key in _direct:
                owner, kind, submitted, _, resources = _direct[key]
                _direct[key] = (owner, kind, submitted, started, resources)


image_keys = ContextVar("schedule_images", default = ())


@contextmanager
def image_batch(keys):
    token = image_keys.set(keys)
    try:
        yield
    finally:
        image_keys.reset(token)


@contextmanager
def image_request():
    """Only direct calls. The gallery queue already owns its job records."""
    with running("diffusion", waiting = True) as key, image_batch((key,)):
        yield


@contextmanager
def render_slot():
    """Each coalesced member keeps its own ID and account throughout the render."""
    keys = image_keys.get()
    _set_executing(keys, True)
    try:
        yield
    finally:
        _set_executing(keys, False)


def _direct_jobs(account):
    with _lock:
        rows = list(_direct.items())
    now = time.monotonic()
    return [
        job("direct", key, kind, now, submitted, start, resources)
        for key, (owner, kind, submitted, start, resources) in rows if account is None or owner == account
    ]


def snapshot(account, image_queue):
    from core.inference.gpu_arbiter import residents
    from core.inference.gpu_scheduler import scheduler
    from core.training.account_jobs import training_schedule
    from routes import video
    from state import active_generations

    resources = inventory(account is None, int(time.monotonic() // 60))
    jobs = scheduler.schedule(account)
    jobs.extend(active_generations.schedule(account))
    media = _direct_jobs(account) + video.video_schedule(account) + image_queue
    # Each media engine has one resident. Chat may have several on different GPUs.
    placement = residents()
    for row in media:
        if row["kind"] in ("video", "diffusion") and row["state"] == "running" and not row["resource_ids"]:
            devices = placement.get(row["kind"])
            if devices == {0} and any(r["id"] == "gpu:apple" for r in resources):
                row["resource_ids"] = ["gpu:apple"]
            else:
                row["resource_ids"] = [f"gpu:{i}" for i in sorted(devices or ())]
    jobs.extend(media)
    jobs.extend(training_schedule(account))
    known = {r["id"] for r in resources}
    for row in jobs:
        row["resource_ids"] = [key for key in row["resource_ids"] if key in known]
    return {"jobs": jobs, "resources": resources, "scope": "instance" if account is None else "account"}
