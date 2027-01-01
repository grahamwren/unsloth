# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read-only Studio schedule. Never expose a cancellation handle or a backend job identifier."""

from __future__ import annotations

import functools
import hashlib
import os
import re
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar

from loggers import get_logger
from utils.account_context import current_account_id

logger = get_logger(__name__)
_ID_KEY = os.urandom(32)


def _opaque(source, identity):
    return hashlib.blake2s(f"{source}:{identity}".encode(), key = _ID_KEY, digest_size = 16).hexdigest()


def job(
    source,
    identity,
    kind,
    now,
    submitted,
    started = None,
    resources = (),
):
    return {
        "id": _opaque(source, identity),
        "kind": kind,
        "state": "waiting" if started is None else "running",
        "age_s": max(0, now - submitted),
        "running_s": None if started is None else max(0, now - started),
        "resource_ids": list(resources),
    }


def llama_resources(llama):
    return list(_llama_footprint(llama))


def _llama_footprint(llama):
    """Use the serving slot's observed buffers, not its requested placement or other slots."""
    if getattr(llama, "_gpu_offload_active", None) is False:
        return {"cpu": None}
    try:
        physical = llama.gpu_footprint_gb()
        if physical:
            return {f"gpu:{i}": gb for i, gb in physical.items() if gb > 0}
        vulkan = llama.vulkan_gpu_footprint_gb() or {}
        if vulkan:
            return {f"gpu:vulkan:{i}": gb for i, gb in vulkan.items() if gb > 0}
    except Exception as exc:
        logger.debug("Chat GPU placement unavailable: %s", exc)
    # Only retained by snapshot when the inventory confirms a single Apple GPU.
    return {"gpu:apple": None} if getattr(llama, "_gpu_offload_active", None) is True else {}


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
        if kind == "physical" and device.get("visible_ordinal") is not None:
            resource["_ordinal"] = device["visible_ordinal"]
        if memory := device.get("memory_total_gb"):
            shared_pool = device.get("shared_memory") or (
                device.get("unified_memory") and device.get("shared_memory_host_backed_gb") != 0
            )
            shared = " shared" if shared_pool else ""
            resource["detail"] = f"{memory:g} GiB{shared}"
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
                resources.append(
                    {"id": "npu", "kind": "npu", "name": hardware.get("name") or "AMD NPU"}
                )
        except Exception as exc:
            logger.debug("Schedule NPU inventory unavailable: %s", exc)
    return resources


_direct = {}
_rendering = {}
_decision_waits = {}
_lock = threading.Lock()


@contextmanager
def running(
    kind,
    resources = (),
    *,
    waiting = False,
):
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
            _decision_waits.pop(key, None)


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


def decision_wait(reason):
    key = _decision.get()
    if key is not None:
        with _lock:
            _decision_waits[key] = reason


def decision_executing(active):
    key = _decision.get()
    if key is not None:
        decision_wait(None)
        _set_executing((key,), active)


def _set_executing(
    keys,
    active,
    *,
    part = None,
    backend = None,
):
    if not keys:
        return
    with _lock:
        started = time.monotonic() if active else None
        for key in keys:
            if part is not None:
                if active:
                    parts = _rendering.setdefault(key, {})
                    parts[part] = backend
                    if len(parts) > 1:
                        continue
                else:
                    parts = _rendering[key]
                    del parts[part]
                    if parts:
                        continue
                    del _rendering[key]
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


def gallery_request(job_id):
    return image_batch((_opaque("image", job_id),))


@contextmanager
def image_request():
    """Only direct calls. The gallery queue already owns its job records."""
    with running("diffusion", waiting = True) as key, image_batch((key,)):
        yield


@contextmanager
def render_slot(backend = None):
    """Each coalesced member keeps its own ID and account throughout the render."""
    keys = tuple(dict.fromkeys(image_keys.get()))
    part = object()
    _set_executing(keys, True, part = part, backend = backend)
    try:
        yield
    finally:
        _set_executing(keys, False, part = part)


def _direct_jobs(account, renders = None):
    with _lock:
        rows = list(_direct.items())
        waits = _decision_waits.copy()
        if renders is not None:
            for key, parts in _rendering.items():
                public = _opaque("direct", key) if key in _direct else key
                # A server can be replaced mid-render, including a move to CPU.
                renders[public] = tuple(getattr(b, "_state", None) for b in parts.values())
    now = time.monotonic()
    result = []
    for key, (owner, kind, submitted, start, resources) in rows:
        if account is not None and owner != account:
            continue
        row = job("direct", key, kind, now, submitted, start, resources)
        if kind == "decision":
            if start is not None:
                row["reason"] = "Decision worker lock acquired."
            elif waits.get(key):
                row["reason"] = waits[key]
        elif kind == "diffusion":
            row["reason"] = (
                "Waiting for a render slot." if start is None else "Render slot acquired."
            )
        result.append(row)
    return result


# A reloaded pipeline can reuse the previous object's address. Keep identity
# only for the lifetime of the load, without holding GPU allocations alive.
_load_ids = {}
_load_lock = threading.RLock()


def _load_id(kind, instance):
    key = kind, id(instance)

    def forget(ref):
        with _load_lock:
            if _load_ids.get(key, (None,))[0] is ref:
                del _load_ids[key]

    with _load_lock:
        previous = _load_ids.get(key)
        if previous and previous[0]() is instance:
            return previous[1]
        try:
            ref = weakref.ref(instance, forget)
        except TypeError:
            return _opaque(kind, (id(instance), getattr(instance, "pid", None)))
        token = os.urandom(16).hex()
        _load_ids[key] = ref, token
        return token


def _resident(kind, instance, repo, fallback):
    # Never serialize a model path, request alias, backend address or process ID.
    name = fallback
    if isinstance(repo, str) and re.fullmatch(r"[\w-][\w.-]{0,95}/[\w-][\w.-]{0,95}", repo):
        name = repo
    return {"id": _load_id(kind, instance), "name": name}


def _publish(
    resources,
    resident,
    footprint,
    *,
    estimated = False,
):
    for key, memory in footprint.items():
        if key in resources:
            entry = resident.copy()
            if memory and memory > 0:
                entry["memory_gib"] = round(memory, 3)
                if estimated:
                    entry["memory_estimated"] = True
            resources[key].setdefault("residents", []).append(entry)


def standard_load_key(backend):
    """A worker can retune in place, and a slot can replace its worker."""
    return id(backend), id(getattr(backend, "_proc", None)), getattr(backend, "load_generation", 0)


def _standard_residents(resources, devices, servers, owner):
    from core.inference import model_slots, orchestrator

    primary = model_slots.in_slot(None, orchestrator.peek_inference_backend)
    backends = [primary, *(slot.orchestrator for slot in model_slots.resident())]
    loaded = [backend for backend in backends if getattr(backend, "active_model_name", None)]
    # CHAT is a union across slots. It cannot place one worker among several.
    if len(loaded) != 1 or any(
        getattr(server, "_gpu_offload_active", None) is not False for server in servers
    ):
        devices = None
    result = {}
    for backend in loaded:
        try:
            key = standard_load_key(backend)
            process = backend._proc
            if process is None or not process.is_alive():
                continue
            name = backend.active_model_name
            info = backend.models[name]
            settings = getattr(backend, "_worker_load_settings", None)
            config = settings[1] if settings and settings[0] is process else {}
            mlx = info.get("is_mlx") or config.get("device_backend") == "mlx"
            if info.get("audio_cpu") or config.get("device_backend") == "cpu":
                ids = ["cpu"]
            elif mlx:
                ids = ["gpu:apple"]
            else:
                physical = config.get("resolved_gpu_ids") or devices
                ids = [f"gpu:{i}" for i in sorted(physical or ())]
            if key != standard_load_key(backend) or backend.active_model_name != name:
                continue
            engine = "MLX" if mlx else "Transformers"
            resident = _resident((engine, key[2]), process, name, f"{engine} model")
            result[key] = ids, resident
            if owner:
                _publish(resources, resident, dict.fromkeys(ids))
        except Exception as exc:
            logger.debug("Standard chat residency unavailable: %s", exc)
    return result


def _chat_residents(servers):
    from core.inference.llama_admission import peek_llama_admission_snapshot

    result = {}
    for llama in servers:
        try:
            process = llama._process
            if not llama.is_loaded or process.poll() is not None:
                continue
            resident = _resident("gguf", process, llama.hf_repo, "GGUF model")
            resident["slots"] = llama.effective_parallel_slots
            admission = peek_llama_admission_snapshot(llama.base_url)
            resident["busy_slots"] = admission.active if admission else 0
            footprint = _llama_footprint(llama)
            if list(footprint) in (["cpu"], ["gpu:apple"]):
                mib = llama.resident_memory_mib()
                if mib:
                    footprint = dict.fromkeys(footprint, mib / 1024)
            if llama._process is process and llama.is_loaded:
                result[id(llama)] = process, resident, footprint
        except Exception as exc:
            logger.debug("Chat residency unavailable: %s", exc)
    return result


def _media_states(kind):
    # Engine getters can create a backend. Observe only published singletons.
    if kind == "video":
        engine = getattr(sys.modules.get("core.inference.video"), "_backend", None)
        return getattr(engine, "_state", None), ()
    states = []
    for module_name, attr in (
        ("core.inference.diffusion", "_diffusion_backend"),
        ("core.inference.sd_cpp_backend", "_sd_cpp_backend"),
        ("core.inference.mlx_diffusion_backend", "_mlx_diffusion_backend"),
    ):
        module = sys.modules.get(module_name)
        engine = getattr(module, attr, None)
        state = getattr(engine, "_state", None)
        if state is not None:
            states.append((state, getattr(engine, "_replicas", None)))
    # During an engine switch the arbiter's placement cannot identify both.
    if len(states) != 1:
        return None, ()
    primary, pool = states[0]
    return primary, pool.ready_states() if pool is not None and pool.state is primary else ()


def _media_devices(state, devices, resources, ordinals):
    if getattr(state, "device", None) == "cpu":
        return ["cpu"]
    # The worker pin names only the primary. Use committed placement, never
    # the requested GPU pool, a rejected plan, or a human-readable summary.
    pipe = getattr(state, "pipe", None)
    split = getattr(state, "multi_gpu", None) or getattr(pipe, "multi_gpu", None)
    cards = []
    if isinstance(split, dict):
        for name in ("primary", "secondary"):
            match = re.fullmatch(r"cuda:(\d+)", str(split.get(name)))
            if match:
                cards.append(int(match[1]))
    elif pipe is not None:
        module = sys.modules.get("core.inference.diffusion_multigpu")
        if module is not None:
            cards.extend(module.resident_ordinals(pipe))
    physical = getattr(state, "physical_gpu_id", None)
    if physical is None:
        physical = getattr(state, "split_physical_gpu_id", None)
    ordinal = getattr(state, "placed_ordinal", None) if physical is None else None
    ids = [f"gpu:{physical}"] if physical is not None else []
    if ordinal in ordinals:
        ids.append(ordinals[ordinal])
    ids.extend(ordinals[i] for i in cards if i in ordinals)
    if ids:
        return list(dict.fromkeys(ids))
    if "gpu:apple" in resources and (
        devices == {0}
        or getattr(state, "device", None) in ("mps", "mlx")
        or type(state).__module__ == "core.inference.mlx_diffusion_backend"
    ):
        return ["gpu:apple"]
    return [f"gpu:{i}" for i in sorted(devices or ())]


def _media_resident(kind, state, ids, resources, active):
    from core.inference.gpu_arbiter import _media_needs

    if state is None or getattr(state, "mode", None) == "oneshot":
        return None
    resident = _resident(kind, state, getattr(state, "repo_id", None), f"{kind.title()} model")
    # Per-card admission estimate, excluding unused generation headroom while idle.
    need = _media_needs.get(kind, {})
    headroom = 0 if active else getattr(need, "headroom_mib", 0)
    footprint = dict.fromkeys(ids)
    for index, mib in need.items():
        key = "gpu:apple" if index == 0 and "gpu:apple" in resources else f"gpu:{index}"
        if key in footprint:
            footprint[key] = (mib - headroom) / 1024
    _publish(resources, resident, footprint, estimated = True)
    return resident


def _npu_residents(resources, chats, direct, leases):
    if "npu" not in resources:
        return
    module = sys.modules.get("core.inference.npu_backend")
    backend = getattr(module, "_backend", None)
    model = getattr(backend, "loaded_model", None)
    if model is not None:
        resident = _resident("npu", model, getattr(model, "hf_repo", None), "NPU model")
        resident["runtime"] = "FastFlowLM" if getattr(model, "uses_flm", False) else "Lemonade"
        _publish(resources, resident, {"npu": None})
        for row in chats:
            if row["resource_ids"] == ["npu"]:
                row.update(
                    model_id = resident["id"],
                    model_label = resident["name"],
                    reason = "Using the NPU model.",
                )

    runtime = sys.modules.get("core.systemone.laya_runtime")
    agent = getattr(runtime, "_agent", None)
    if (
        agent is not None
        and runtime._is_flm(agent)
        and agent.process is not None
        and agent.process.poll() is None
    ):
        resident = _resident("decision", agent, None, "NPU decision model")
        resident["runtime"] = "FastFlowLM"
        _publish(resources, resident, {"npu": None})
        for row in direct:
            if (
                row["kind"] == "decision"
                and row["resource_ids"] == ["npu"]
                and row["state"] == "running"
            ):
                row.update(model_id = resident["id"], model_label = resident["name"])

    from core.inference import npu_adapters

    for kind, instance, repo, fallback in npu_adapters.cached_models():
        resident = _resident(kind, instance, repo, fallback)
        resident["runtime"] = "ONNX · Vitis AI"
        _publish(resources, resident, {"npu": None})
        for row in leases:
            if (
                row["resource_ids"] == ["npu"]
                and row["state"] == "running"
                and row["kind"] == kind
                and row.get("model_label") == resident["name"]
            ):
                row["model_id"] = resident["id"]


def _parallel_reasons(jobs):
    running = [j for j in jobs if j.get("model_id") and j["state"] == "running"]
    for row in running:
        devices = set(row["resource_ids"])
        peers = [j for j in running if j is not row and not devices.isdisjoint(j["resource_ids"])]
        shared = any(j["model_id"] == row["model_id"] for j in peers)
        different = any(j["model_id"] != row["model_id"] for j in peers)
        if shared and different:
            row["reason"] = (
                "Running with shared weights alongside a different model on this device."
            )
        elif shared:
            row["reason"] = "Running in parallel with shared model weights."
        elif different:
            row["reason"] = "Different models fit on this device and are running together."


def _place_media(kind, active, renders, preparing, devices, resources, ordinals, owner):
    primary, replicas = None, ()
    if owner:
        try:
            primary, replicas = _media_states(kind)
        except Exception as exc:
            logger.debug("Media residency unavailable: %s", exc)

    # State objects identify distinct copies even when they load the same repo.
    # Keep their addresses local. Only _resident's opaque load ID leaves the snapshot.
    published = {id(state): state for state in (primary, *replicas)}
    observed = published.copy()
    assignments = {}
    busy = set()
    for row in active:
        parts = renders.get(row["id"], (None,))
        states = [primary if part is None else part for part in parts]
        lanes = {id(state): state for state in states}
        assignments[row["id"]] = tuple(lanes)
        observed.update(lanes)
        if row["id"] not in preparing:
            busy.update(lanes)

    locations = {}
    residents = {}
    for lane, state in observed.items():
        try:
            # The arbiter may cover the entire pool. It cannot place an unpinned
            # primary on a specific card once separate lanes are serving.
            fallback = devices if state is primary and not replicas else None
            ids = _media_devices(state, fallback, resources, ordinals)
            locations[lane] = ids
            if owner and lane in published:
                residents[lane] = _media_resident(kind, state, ids, resources, lane in busy)
        except Exception as exc:
            logger.debug("Media residency unavailable: %s", exc)

    for row in active:
        lanes = assignments[row["id"]]
        row["resource_ids"] = list(
            dict.fromkeys(key for lane in lanes for key in locations.get(lane, ()))
        )
        if row["id"] in preparing:
            continue
        if len(lanes) > 1:
            row["reason"] = "Rendering parts in parallel on separate model replicas."
            continue
        lane = next(iter(lanes))
        if resident := residents.get(lane):
            row.update(model_id = resident["id"], model_label = resident["name"])
            if len(busy.intersection(published)) > 1:
                row["reason"] = "Rendering in parallel on separate model replicas."

    return list(dict.fromkeys(key for lane in published for key in locations.get(lane, ())))


def _image_load_job(account):
    engine = getattr(sys.modules.get("core.inference.diffusion"), "_diffusion_backend", None)
    load = getattr(engine, "_loading", None)
    if (
        getattr(load, "worker", None) is None
        or load.error is not None
        or (account is not None and load.account_id != account)
    ):
        return None
    row = job(
        "image-load", load.started, "image-load", time.monotonic(), load.started, load.started
    )
    if load.cancel_started is not None:
        row["reason"] = (
            "Cancelling image load. Worker or cleanup is still busy. Restart Studio if it remains stuck."
            if load.cancellation().get("cancel_stuck")
            else "Cancelling image load. Waiting for the worker and cleanup to finish."
        )
    return row


def snapshot(account, image_queue):
    from core.inference.gpu_arbiter import residents
    from core.inference.llama_cpp import _serving_backends_snapshot
    from core.inference.gpu_scheduler import scheduler
    from core.inference import service_tier
    from core.training.account_jobs import training_schedule
    from routes import video
    from state import active_generations

    owner = account is None
    cached = inventory(owner, int(time.monotonic() // 60))
    ordinals = {r["_ordinal"]: r["id"] for r in cached if "_ordinal" in r}
    resources = [{k: v for k, v in r.items() if k != "_ordinal"} for r in cached]
    by_id = {r["id"]: r for r in resources}
    jobs = scheduler.schedule(account)
    jobs.extend(service_tier.schedule(account))
    if owner:
        from core.inference import grounded_sam, image_tagging, tagging_gpu

        # Inspecting these models must never load weights.
        cached_models = [(args, {"cpu": None}) for args in grounded_sam.cached_models()]
        cached_models.extend(
            (("image-tagging", loader, model, "Image tagger"), {"cpu": None})
            for model, loader in image_tagging.cached_sessions()
        )
        cached_models.extend(
            (("image-tagging-gpu", process, model, "Image tagger"), footprint)
            for model, process, footprint in tagging_gpu.residents()
        )
        for args, footprint in cached_models:
            resident = _resident(*args)
            _publish(by_id, resident, footprint)
            for row in jobs:
                # One tagger can be loaded on both devices after an auto fallback.
                if (
                    row.get("model_label") == resident["name"]
                    and row["state"] == "running"
                    and row["resource_ids"] == list(footprint)
                ):
                    row["model_id"] = resident["id"]
    for row in jobs:
        if row.get("gpu_scope") == "any":
            row["resource_ids"] = [r["id"] for r in resources if r.get("kind") == "gpu"]
    placement = residents()
    servers = _serving_backends_snapshot()
    standard = _standard_residents(by_id, placement.get("chat"), servers, owner)
    gguf = _chat_residents(servers) if owner else {}
    chats = active_generations.schedule(account, gguf, standard)
    for _, resident, footprint in gguf.values():
        _publish(by_id, resident, footprint)
    jobs.extend(chats)
    renders = {}
    direct = _direct_jobs(account, renders)
    if owner:
        try:
            _npu_residents(by_id, chats, direct, jobs)
        except Exception as exc:
            logger.debug("NPU residency unavailable: %s", exc)
    clips = video.video_schedule(account)
    for clip in clips:
        if clip["state"] == "waiting":
            clip["reason"] = "Waiting in the video queue."
        elif clip["resource_ids"] == ["cpu"]:
            clip["reason"] = "Encoding video on the CPU."
    media = direct + clips + [dict(row) for row in image_queue]
    preparing = {row["id"] for row in image_queue if row["id"] not in renders}
    for kind in ("video", "diffusion"):
        active = [
            row
            for row in media
            if row["kind"] == kind and row["state"] == "running" and not row["resource_ids"]
        ]
        targets = _place_media(
            kind, active, renders, preparing, placement.get(kind), by_id, ordinals, owner
        )
        # A waiter can use any ready lane. It does not hold that lane's weights yet.
        for row in media:
            if row["kind"] == kind and row["state"] == "waiting" and not row["resource_ids"]:
                row["resource_ids"] = targets
    jobs.extend(media)
    image_load = _image_load_job(account)
    if image_load is not None:
        jobs.append(image_load)
    jobs.extend(training_schedule(account))
    for row in jobs:
        row["resource_ids"] = [key for key in row["resource_ids"] if key in by_id]
    if owner:
        _parallel_reasons(jobs)
    return {
        "jobs": jobs,
        "resources": resources,
        "scope": "instance" if account is None else "account",
    }
