# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``list_jobs`` and ``list_compute_resources``: the Monitor's schedule, as the caller's own key sees it.

The routes decide what is visible. An API key gets its account's jobs, without the residents, the
NPU or who else is waiting, so an absence here is reported as unseen and never as idle."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import Annotated, Any, Iterable, Literal, Optional

from pydantic import Field

from studio_mcp.caller import current_caller
from studio_mcp.outputs import (
    ComputeResident,
    GpuDevice,
    JobKindCount,
    RouteText,
    SchedulerSummary,
    ToolOutput,
)
from studio_mcp.tools import READ_ONLY, as_dict, integer, number, opt_text, route_json, try_json

SCHEDULE_ROUTE = "/api/inference/schedule"
HISTORY_ROUTE = f"{SCHEDULE_ROUTE}/history"
CHAT_ROUTE = "/api/inference/status"
HARDWARE_ROUTE = "/api/train/hardware"
IMAGE_MODEL_ROUTES = {"tagging": "/v1/images/taggers", "segmentation": "/v1/images/segmenters"}
# The history route's own ceiling. One row above max_length tells whether more were kept.
HISTORY_FETCH = 250
MAX_ROWS = 200
APPLE_GPU = "gpu:apple"
# schedule._gpus writes the size and the pool into one label.
_MEMORY = re.compile(r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?) GiB( shared)?")


class LiveJob(ToolOutput):
    id: RouteText
    kind: RouteText
    state: RouteText
    label: Optional[RouteText] = None
    model_id: Optional[RouteText] = None
    model_label: Optional[RouteText] = None
    reason: Optional[RouteText] = None
    blocked_by: list[RouteText] = []
    service_tier: Optional[RouteText] = None
    age_s: Optional[float] = None
    running_s: Optional[float] = None
    # "any": waits for, or holds, every GPU rather than the ones in resource_ids.
    gpu_scope: Optional[RouteText] = None
    resource_ids: list[RouteText] = []


class PastJob(ToolOutput):
    id: RouteText
    kind: RouteText
    state: RouteText
    label: Optional[RouteText] = None
    reason: Optional[RouteText] = None
    # Unix seconds.
    ended_at: Optional[float] = None
    duration_s: Optional[float] = None


class Contention(ToolOutput):
    """The visible jobs on a resource where some wait or several run together."""

    resource_id: RouteText
    running: int = 0
    waiting: int = 0


class JobList(ToolOutput):
    # "account": only this account's jobs. "instance": every account's.
    scope: RouteText = "account"
    jobs: list[LiveJob] = []
    matched: int = 0
    truncated: bool = False
    contention: list[Contention] = []
    history: Optional[list[PastJob]] = None
    # Older matching outcomes may exist beyond the ones returned.
    history_truncated: bool = False


class ComputeResource(ToolOutput):
    id: RouteText
    kind: RouteText
    name: Optional[RouteText] = None
    memory_total_gib: Optional[float] = None
    # True: this memory is the computer's RAM, so everything else running uses it too.
    shared_memory: Optional[bool] = None
    # Left out for shared memory unless the driver reports it: total minus GPU use would overstate it.
    memory_free_gib: Optional[float] = None
    utilization_pct: Optional[float] = None
    running: int = 0
    waiting: int = 0
    residents: list[ComputeResident] = []
    # False: more models may be loaded here than this key can see.
    residents_complete: bool = False


class ImageModel(ToolOutput):
    model: RouteText
    task: RouteText
    available: bool = False
    device: Optional[RouteText] = None


class ComputeResources(ToolOutput):
    scope: RouteText = "account"
    resources: list[ComputeResource] = []
    # False: a missing NPU was not reported to this key, not found absent.
    npu_visible: bool = False
    image_models: list[ImageModel] = []
    unavailable: list[RouteText] = []


def rows(payload: Any, key: str) -> list[dict]:
    values = as_dict(payload).get(key)
    return [row for row in (values if isinstance(values, list) else []) if isinstance(row, dict)]


def schedule_jobs(payload: Any) -> list[dict]:
    return [
        row
        for row in rows(payload, "jobs")
        if all(opt_text(row.get(key)) for key in ("id", "kind", "state"))
    ]


def schedule_resources(payload: Any) -> list[dict]:
    return [
        row
        for row in rows(payload, "resources")
        if opt_text(row.get("id")) and opt_text(row.get("kind"))
    ]


def scope_of(payload: Any) -> str:
    return "instance" if as_dict(payload).get("scope") == "instance" else "account"


def _resource_ids(row: dict) -> list[str]:
    ids = row.get("resource_ids")
    if not isinstance(ids, list):
        return []
    return list(dict.fromkeys(key for key in ids if isinstance(key, str)))


def _by_resource(jobs: Iterable[dict]) -> dict[str, Counter]:
    counts: dict[str, Counter] = {}
    for row in jobs:
        for resource in _resource_ids(row):
            counts.setdefault(resource, Counter())[row["state"]] += 1
    return counts


def contention(jobs: Iterable[dict]) -> list[Contention]:
    return [
        Contention(resource_id = key, running = count["running"], waiting = count["waiting"])
        for key, count in sorted(_by_resource(jobs).items())
        if count["waiting"] or count["running"] > 1
    ]


def summary(payload: Any) -> SchedulerSummary:
    jobs = schedule_jobs(payload)
    states = Counter(row["state"] for row in jobs)
    kinds = Counter((row["kind"], row["state"]) for row in jobs)
    waits = [number(row.get("age_s")) for row in jobs if row["state"] == "waiting"]
    return SchedulerSummary(
        scope = scope_of(payload),
        running = states["running"],
        waiting = states["waiting"],
        longest_wait_s = max((wait for wait in waits if wait is not None), default = None),
        kinds = [
            JobKindCount(
                kind = kind, running = kinds[kind, "running"], waiting = kinds[kind, "waiting"]
            )
            for kind in sorted({row["kind"] for row in jobs})
        ],
    )


def memory_of(resource: dict) -> tuple[Optional[float], Optional[bool]]:
    """(total GiB, whether it is the computer's RAM), each None when the schedule does not say."""
    found = _MEMORY.fullmatch(opt_text(resource.get("detail")) or "")
    # Apple silicon has no other kind, and the label of its MLX backend leaves "shared" out.
    shared = True if resource["id"] == APPLE_GPU else bool(found[2]) if found else None
    return (float(found[1]) if found else None), shared


def match_devices(hardware: Any, resources: list[dict]) -> dict[str, dict]:
    """The hardware reading for each GPU resource. Indexes join only when both mean a physical card."""
    devices = rows(hardware, "devices")
    gpus = [resource["id"] for resource in resources if resource["kind"] == "gpu"]
    if len(devices) == len(gpus) == 1:
        return {gpus[0]: devices[0]}
    if as_dict(hardware).get("index_kind") != "physical":
        return {}
    by_id = {f"gpu:{device.get('index')}": device for device in devices}
    return {key: by_id[key] for key in gpus if key in by_id}


def residents_of(resource: dict) -> list[ComputeResident]:
    return [
        ComputeResident.from_route(row, name = row["name"])
        for row in rows(resource, "residents")
        if opt_text(row.get("name"))
    ]


def chat_npu_model(payload: Any) -> Optional[str]:
    """The chat model on the NPU: the chat status route shows it to keys the schedule hides the NPU from."""
    payload = as_dict(payload)
    if payload.get("is_npu") is not True:
        return None
    return opt_text(payload.get("model_identifier")) or opt_text(payload.get("active_model"))


def npu_residents(payload: Any, chat_model: Optional[str]) -> tuple[list[ComputeResident], bool]:
    """(models seen on the NPU, whether that is all of them)."""
    npu = next((row for row in schedule_resources(payload) if row["kind"] == "npu"), None)
    complete = scope_of(payload) == "instance"
    listed = residents_of(npu) if npu else []
    if listed or complete or chat_model is None:
        return listed, complete
    return [ComputeResident(name = chat_model)], False


def _on(row: dict, resource: Optional[str]) -> bool:
    return resource is None or any(
        key == resource or key.split(":", 1)[0] == resource for key in _resource_ids(row)
    )


def _live(row: dict) -> LiveJob:
    return LiveJob.from_route(row, id = row["id"], kind = row["kind"], state = row["state"])


async def list_jobs(
    state: Literal["all", "running", "waiting"] = "all",
    kind: Annotated[
        Optional[str],
        Field(
            min_length = 1,
            max_length = 64,
            description = (
                "Exact job kind, such as chat, diffusion (images), video, audio, embedding, training, "
                "image-training, export, model-load or image-load. Also filters history."
            ),
        ),
    ] = None,
    resource: Annotated[
        Optional[str],
        Field(
            min_length = 1,
            max_length = 64,
            description = 'A resource id such as "gpu:0", or a kind: "gpu", "cpu" or "npu". Live jobs only.',
        ),
    ] = None,
    history: Annotated[
        Literal["none", "all", "failed"],
        Field(description = "Also return finished jobs that Studio kept, newest first."),
    ] = "none",
    limit: Annotated[
        int,
        Field(
            ge = 1,
            le = MAX_ROWS,
            description = "Most live jobs, and most finished jobs, to return.",
        ),
    ] = 50,
) -> JobList:
    """The jobs Unsloth Studio is running and queueing now, and optionally the finished ones with why they failed. ``contention`` counts jobs per resource where some wait or several run. With scope "account" only this account's jobs are listed: a job can wait for work that is not shown. Ids only match jobs within this list<<get_job: ; get_job takes the id its own tool returned>>. Successful training runs and embeddings are not kept in history."""
    caller = current_caller()

    async def finished() -> Any:
        if history == "none":
            return None
        # The route cannot filter by kind, so read all it keeps before filtering.
        params = {
            "failed_only": history == "failed",
            "limit": HISTORY_FETCH if kind else limit + 1,
        }
        return await route_json("GET", HISTORY_ROUTE, caller = caller, params = params)

    payload, past = await asyncio.gather(
        route_json("GET", SCHEDULE_ROUTE, caller = caller), finished()
    )
    live = schedule_jobs(payload)
    matching = [
        row
        for row in live
        if state in ("all", row["state"]) and kind in (None, row["kind"]) and _on(row, resource)
    ]
    # Stable: running first, then each queue in the order Studio reports it.
    matching.sort(key = lambda row: row["state"] != "running")
    listed = JobList(
        scope = scope_of(payload),
        jobs = [_live(row) for row in matching[:limit]],
        matched = len(matching),
        truncated = len(matching) > limit,
        contention = contention(live),
    )
    if past is None:
        return listed
    fetched = schedule_jobs(past)
    kept = [row for row in fetched if kind in (None, row["kind"])]
    return listed.model_copy(
        update = {
            "history": [
                PastJob.from_route(row, id = row["id"], kind = row["kind"], state = row["state"])
                for row in kept[:limit]
            ],
            "history_truncated": len(kept) > limit or len(fetched) >= HISTORY_FETCH,
        }
    )


def _compute_resource(
    row: dict, device: Optional[dict], jobs: Counter, complete: bool
) -> ComputeResource:
    total, shared = memory_of(row)
    reading = GpuDevice.from_route(device)
    free = reading.vram_free_gb if shared else reading.free_gib()
    return ComputeResource.from_route(
        row,
        id = row["id"],
        kind = row["kind"],
        memory_total_gib = total if total is not None else reading.vram_total_gb,
        shared_memory = shared,
        memory_free_gib = None if free is None else round(max(0.0, free), 2),
        utilization_pct = reading.gpu_utilization_pct,
        running = jobs["running"],
        waiting = jobs["waiting"],
        residents = residents_of(row),
        residents_complete = complete,
    )


def _image_models(task: str, payload: Any) -> list[ImageModel]:
    return [
        ImageModel.from_route(
            row,
            model = row["model"],
            task = task,
            device = opt_text(as_dict(row.get("capabilities")).get("device")),
        )
        for row in rows(payload, "data")
        if opt_text(row.get("model"))
    ]


async def list_compute_resources() -> ComputeResources:
    """The CPU, GPUs and NPU that Unsloth Studio schedules work on: memory, use, this key's running and waiting jobs, and the models resident on each where visible. ``image_models`` are the taggers and segmenters this key may use, with the device each runs on. ``residents_complete`` false means other models may be loaded there<<studio_status: ; studio_status lists the loaded models by slot>>."""
    caller = current_caller()
    optional = {"hardware": HARDWARE_ROUTE, "chat": CHAT_ROUTE, **IMAGE_MODEL_ROUTES}
    payload, *answers = await asyncio.gather(
        route_json("GET", SCHEDULE_ROUTE, caller = caller),
        *(try_json(caller, path) for path in optional.values()),
    )
    read = dict(zip(optional, answers))
    found = schedule_resources(payload)
    complete = scope_of(payload) == "instance"
    devices = match_devices(read["hardware"], found)
    counts = _by_resource(schedule_jobs(payload))
    resources = [
        _compute_resource(row, devices.get(row["id"]), counts.get(row["id"], Counter()), complete)
        for row in found
    ]
    listed_npu = any(row["kind"] == "npu" for row in found)
    on_npu, _ = npu_residents(payload, chat_npu_model(read["chat"]))
    if on_npu and not listed_npu:
        resources.append(ComputeResource(id = "npu", kind = "npu", residents = on_npu))
    return ComputeResources(
        scope = scope_of(payload),
        resources = resources,
        npu_visible = complete or listed_npu or bool(on_npu),
        image_models = [
            model for task in IMAGE_MODEL_ROUTES for model in _image_models(task, read[task])
        ],
        unavailable = [name for name, answer in read.items() if not isinstance(answer, dict)],
    )


TOOLS = ((list_jobs, READ_ONLY), (list_compute_resources, READ_ONLY))
