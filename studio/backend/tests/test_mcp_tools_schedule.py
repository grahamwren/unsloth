# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

import mcp_server
from auth.authentication import get_current_subject
from core.inference import gpu_scheduler, job_history
from hub.utils.host_paths import response_leaks_host_path
from routes import inference
from studio_mcp.tools import schedule
from utils.account_context import AccountContext, OWNER, as_api_caller, bind_account, reset_account

from .mcp_harness import SENTINEL_ROOTS, poison, queries, run_tool
from .test_inference_schedule import drain_schedule_history, inventory  # noqa: F401  (fixtures)

ALICE = AccountContext("alice-account", "alice")
SCHEDULE = ("GET", schedule.SCHEDULE_ROUTE)
HISTORY = ("GET", schedule.HISTORY_ROUTE)
CHAT = ("GET", schedule.CHAT_ROUTE)
HARDWARE = ("GET", schedule.HARDWARE_ROUTE)
TAGGERS = ("GET", schedule.IMAGE_MODEL_ROUTES["tagging"])
SEGMENTERS = ("GET", schedule.IMAGE_MODEL_ROUTES["segmentation"])


def _job(id, kind, state, resources = ("gpu:0",), **fields):
    running = 5.0 if state == "running" else None
    row = {"id": id, "kind": kind, "state": state, "age_s": 9.0, "running_s": running}
    return {**row, "resource_ids": list(resources), **fields}


JOBS = [
    _job("w1", "video", "waiting", service_tier = "flex", age_s = 30.0),
    _job("r1", "chat", "running"),
    _job("r2", "export", "running", ["cpu"]),
    _job("w2", "diffusion", "waiting", ["gpu:0", "gpu:1"], gpu_scope = "any"),
]
GPUS = [
    {"id": "cpu", "kind": "cpu", "name": "Test CPU"},
    {"id": "gpu:0", "kind": "gpu", "name": "RTX", "detail": "24 GiB"},
    {"id": "gpu:1", "kind": "gpu", "name": "iGPU", "detail": "96.5 GiB shared"},
]
READINGS = {
    "index_kind": "physical",
    "devices": [
        {"index": 1, "vram_used_gb": 10.0, "vram_total_gb": 96.5, "gpu_utilization_pct": 7},
        {"index": 0, "vram_used_gb": 4.0, "vram_total_gb": 24.0, "gpu_utilization_pct": 50},
    ],
}
ACCOUNT = {"scope": "account", "jobs": JOBS, "resources": GPUS}
PAST = [
    {"id": "h1", "kind": "chat", "state": "failed", "reason": "Queue full.", "ended_at": 3.0},
    {"id": "h2", "kind": "video", "state": "completed", "ended_at": 2.0, "duration_s": 1.5},
    {"id": "h3", "kind": "chat", "state": "cancelled", "ended_at": 1.0},
]
PAYLOADS = {
    SCHEDULE: ACCOUNT,
    HISTORY: {"jobs": PAST},
    HARDWARE: READINGS,
    CHAT: {"is_npu": True, "model_identifier": "npu/Qwen3-4B", "loaded": ["npu/Qwen3-4B"]},
    TAGGERS: {
        "data": [{"model": "wd", "available": True, "capabilities": {"device": "npu"}}],
    },
    SEGMENTERS: {"data": []},
}


@pytest.fixture(autouse = True)
def registered(monkeypatch):
    if schedule not in mcp_server.TOOL_MODULES:
        modules = (*mcp_server.TOOL_MODULES, schedule)
        monkeypatch.setattr(mcp_server, "TOOL_MODULES", modules)


def _call(monkeypatch, name, args = None, overrides = None):
    result, studio = run_tool(monkeypatch, {**PAYLOADS, **(overrides or {})}, name, args)
    assert result["isError"] is False, result
    return result["structuredContent"], studio


def _ids(rows):
    return [row["id"] for row in rows]


def test_live_jobs_run_first_and_contention_is_counted(monkeypatch):
    listed, studio = _call(monkeypatch, "list_jobs")
    assert _ids(listed["jobs"]) == ["r1", "r2", "w1", "w2"]
    assert listed["scope"] == "account"
    assert (listed["matched"], listed["truncated"]) == (4, False)
    assert listed["contention"] == [
        {"resource_id": "gpu:0", "running": 1, "waiting": 2},
        {"resource_id": "gpu:1", "running": 0, "waiting": 1},
    ]
    assert listed["jobs"][2]["service_tier"] == "flex"
    assert listed["jobs"][3]["gpu_scope"] == "any"
    # History costs a database read, so it is only read when asked for.
    assert listed["history"] is None
    assert {(method, path) for method, path, *_ in studio.state.calls} == {SCHEDULE}


@pytest.mark.parametrize(
    "args,expected",
    [
        ({"state": "running"}, ["r1", "r2"]),
        ({"state": "waiting"}, ["w1", "w2"]),
        ({"kind": "video"}, ["w1"]),
        ({"kind": "vid"}, []),
        ({"resource": "gpu:1"}, ["w2"]),
        ({"resource": "gpu"}, ["r1", "w1", "w2"]),
        ({"resource": "gpu", "state": "waiting", "kind": "diffusion"}, ["w2"]),
    ],
)
def test_live_filters(monkeypatch, args, expected):
    assert _ids(_call(monkeypatch, "list_jobs", args)[0]["jobs"]) == expected


def test_the_limit_reports_what_it_left_out(monkeypatch):
    listed, studio = _call(monkeypatch, "list_jobs", {"limit": 2, "history": "all"})
    assert _ids(listed["jobs"]) == ["r1", "r2"]
    assert (listed["matched"], listed["truncated"]) == (4, True)
    assert _ids(listed["history"]) == ["h1", "h2"] and listed["history_truncated"]
    # Contention still covers the jobs the limit dropped.
    assert listed["contention"][0]["waiting"] == 2
    assert queries(studio, HISTORY[1]) == [{"failed_only": "false", "limit": "3"}]


def test_history_filters(monkeypatch):
    listed, studio = _call(monkeypatch, "list_jobs", {"history": "failed", "limit": 200})
    assert queries(studio, HISTORY[1]) == [{"failed_only": "true", "limit": "201"}]
    assert listed["history"][0]["reason"] == "Queue full."
    listed, studio = _call(monkeypatch, "list_jobs", {"history": "all", "kind": "chat", "limit": 1})
    assert _ids(listed["history"]) == ["h1"] and listed["history_truncated"]
    assert queries(studio, HISTORY[1])[0]["limit"] == "250"


@pytest.mark.parametrize(
    "args",
    [{"limit": 0}, {"limit": 201}, {"kind": ""}, {"kind": "x" * 65}, {"state": "failed"}]
    + [{"resource": "x" * 65}, {"history": "mine"}],
)
def test_out_of_range_filters_reach_no_route(monkeypatch, args):
    result, studio = run_tool(monkeypatch, PAYLOADS, "list_jobs", args)
    assert result["isError"] is True and studio.state.calls == []


@pytest.mark.parametrize("name", ["list_jobs", "list_compute_resources"])
def test_a_refused_schedule_is_an_error_not_an_empty_list(monkeypatch, name):
    refused = JSONResponse({"detail": "Not allowed"}, status_code = 403)
    result, _studio = run_tool(monkeypatch, {**PAYLOADS, SCHEDULE: refused}, name)
    assert result["isError"] is True and "Not allowed" in result["content"][0]["text"]


def test_resources_join_memory_use_and_jobs(monkeypatch):
    found, _studio = _call(monkeypatch, "list_compute_resources")
    cpu, dedicated, shared, npu = found["resources"]
    assert (cpu["running"], cpu["memory_total_gib"], cpu["shared_memory"]) == (1, None, None)
    assert dedicated["memory_total_gib"] == 24.0 and dedicated["memory_free_gib"] == 20.0
    assert dedicated["shared_memory"] is False and dedicated["utilization_pct"] == 50.0
    assert (dedicated["running"], dedicated["waiting"]) == (1, 2)
    # RAM other programs use is not in the GPU's figure, so total minus used is not free memory.
    assert shared["shared_memory"] is True and shared["memory_free_gib"] is None
    assert shared["memory_total_gib"] == 96.5 and shared["utilization_pct"] == 7.0
    assert npu["id"] == "npu" and [r["name"] for r in npu["residents"]] == ["npu/Qwen3-4B"]
    assert found["npu_visible"] is True
    assert not any(row["residents_complete"] for row in found["resources"])
    assert found["image_models"] == [
        {"model": "wd", "task": "tagging", "available": True, "device": "npu"}
    ]
    assert found["unavailable"] == []


def test_resources_survive_missing_optional_routes(monkeypatch):
    broken = JSONResponse({"detail": "x"}, status_code = 500)
    missing = {HARDWARE: broken, CHAT: broken, TAGGERS: broken, SEGMENTERS: broken}
    found, _studio = _call(monkeypatch, "list_compute_resources", overrides = missing)
    assert [row["id"] for row in found["resources"]] == ["cpu", "gpu:0", "gpu:1"]
    assert found["resources"][1]["memory_total_gib"] == 24.0
    assert found["unavailable"] == ["hardware", "chat", "tagging", "segmentation"]
    assert found["npu_visible"] is False


def test_an_instance_schedule_keeps_its_own_residents(monkeypatch):
    resident = {"id": "m1", "name": "a/b", "runtime": "ONNX", "memory_gib": 2.0, "pid": 7}
    npu = {"id": "npu", "kind": "npu", "name": "XDNA", "residents": [resident]}
    plan = {**ACCOUNT, "scope": "instance", "resources": [*GPUS, npu]}
    found, _studio = _call(monkeypatch, "list_compute_resources", overrides = {SCHEDULE: plan})
    row = found["resources"][-1]
    assert row["residents_complete"] is True
    assert [(r["name"], r["runtime"], r["memory_gib"]) for r in row["residents"]] == [
        ("a/b", "ONNX", 2.0)
    ]
    assert "pid" not in row["residents"][0]


def test_readings_join_only_on_physical_indexes():
    assert schedule.match_devices({**READINGS, "index_kind": "relative"}, GPUS) == {}
    one = {"devices": [{"index": 5}]}
    apple = {"id": "gpu:apple", "kind": "gpu", "detail": "64 GiB"}
    assert schedule.match_devices(one, [apple]) == {"gpu:apple": {"index": 5}}
    # The MLX label does not say so, but Apple silicon always shares its memory.
    assert schedule.memory_of(apple) == (64.0, True)
    assert schedule.memory_of({"id": "gpu:0"}) == (None, None)


@pytest.mark.parametrize("payload", [{}, {"jobs": None, "resources": "x"}, {"jobs": [1, {"id": 2}]}])
def test_malformed_schedules_read_as_empty(monkeypatch, payload):
    overrides = {SCHEDULE: payload, CHAT: {}}
    assert _call(monkeypatch, "list_jobs", overrides = overrides)[0]["jobs"] == []
    found = _call(monkeypatch, "list_compute_resources", overrides = overrides)[0]
    assert found["resources"] == []


@pytest.mark.parametrize(
    "name,args", [("list_jobs", {"history": "all"}), ("list_compute_resources", {})]
)
def test_no_host_path_leaves_the_tools(monkeypatch, name, args):
    result, _studio = run_tool(monkeypatch, poison(PAYLOADS), name, args)
    assert result["isError"] is False
    assert result["structuredContent"]["jobs" if name == "list_jobs" else "resources"]
    assert response_leaks_host_path(result["structuredContent"], roots = SENTINEL_ROOTS) is None


def _studio_for(account):
    """The real routes, admitting every request as one account's API key."""

    async def subject():
        token = bind_account(as_api_caller(account))
        try:
            yield account.username
        finally:
            reset_account(token)

    app = FastAPI()
    app.state.calls = []
    app.dependency_overrides[get_current_subject] = subject
    app.include_router(inference.studio_router, prefix = "/api/inference")
    return app


def test_real_routes_never_show_another_accounts_work(inventory, monkeypatch):  # noqa: F811
    queue = gpu_scheduler.Scheduler(clock = lambda: 20)
    monkeypatch.setattr(gpu_scheduler, "scheduler", queue)
    other = gpu_scheduler._Job("video", ALICE.account_id, None, False, 5, running = True)
    other.claimed_at = 6
    queue._jobs += [other, gpu_scheduler._Job("audio", OWNER.account_id, None, False, 10)]

    for account, kind in ((ALICE, "training"), (OWNER, "export")):
        token = bind_account(account)
        try:
            with pytest.raises(RuntimeError), job_history.track(kind):
                raise RuntimeError("boom")
        finally:
            reset_account(token)
    job_history._writer.submit(int).result(timeout = 10)

    # Even the installation owner's key sees only the owner account.
    for account, live, past in ((OWNER, "audio", "export"), (ALICE, "video", "training")):
        result, _ = run_tool(monkeypatch, _studio_for(account), "list_jobs", {"history": "failed"})
        listed = result["structuredContent"]
        assert listed["scope"] == "account"
        assert [row["kind"] for row in listed["jobs"]] == [live]
        assert [row["kind"] for row in listed["history"]] == [past]
        # A hidden job is not hinted at as the blocker.
        assert listed["jobs"][0]["blocked_by"] == [] and listed["jobs"][0]["reason"] is None

    result, _ = run_tool(monkeypatch, _studio_for(OWNER), "list_compute_resources")
    found = result["structuredContent"]
    assert [row["kind"] for row in found["resources"]] == ["cpu", "gpu"]
    assert found["npu_visible"] is False
