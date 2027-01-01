# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""plan_load's contention, coexistence, weight_reuse and evictions: only what the caller's reads support, else unknown."""

import asyncio
import json

import pytest
from fastapi.responses import JSONResponse

from .mcp_harness import run_tool
from .test_mcp_tools_loading import FLUX_GGUF
from .test_mcp_tools_plan_load import IMAGE, KEPT, OUTETTS, QWEN, STATUS, _plan, _world

GIB = 1024**3
SCHEDULE = ("GET", "/api/inference/schedule")
HARDWARE = ("GET", "/api/train/hardware")
ESTIMATE = ("POST", "/api/inference/estimate-memory")
ASK = {"model": QWEN, "variant": "Q4_K_M"}
BESIDE = {**ASK, "alongside": True}


def _gpu(
    index = 0,
    used = 4.0,
    total = 24.0,
    pct = 0.0,
):
    return {
        "index": index,
        "vram_used_gb": used,
        "vram_total_gb": total,
        "gpu_utilization_pct": pct,
    }


def _job(
    kind = "generation",
    state = "running",
    on = ("gpu:0",),
):
    return {"id": "opaque", "kind": kind, "state": state, "resource_ids": list(on)}


def _seen(
    world,
    *,
    jobs = (),
    gpus = None,
    need = 6 * GIB,
    detail = "24 GiB",
    estimate = None,
):
    gpus = [_gpu()] if gpus is None else gpus
    resources = [{"id": "cpu", "kind": "cpu", "name": "CPU"}] + [
        {"id": f"gpu:{g['index']}", "kind": "gpu", "name": "GPU", "detail": detail} for g in gpus
    ]
    return {
        **world,
        SCHEDULE: {"jobs": list(jobs), "resources": resources, "scope": "account"},
        HARDWARE: {"available": bool(gpus), "backend": "cuda", "devices": gpus},
        ESTIMATE: {"available": True, "gpu_bytes": need, **(estimate or {})},
    }


def _says(part):
    return part["likelihood"], part["reason"]


def _evictions(plan):
    return {row["model"]: _says(row) for row in plan["evictions"]}


@pytest.mark.parametrize(
    "jobs,gpus,args,expected",
    [
        ([], [_gpu()], ASK, ("unlikely", "gpu_idle")),
        ([_job()], [_gpu()], ASK, ("likely", "work_on_same_device")),
        ([_job(state = "waiting")], [_gpu()], ASK, ("likely", "work_on_same_device")),
        # Another account's work never reaches the schedule; the GPU still shows it.
        ([], [_gpu(pct = 95.0)], ASK, ("likely", "gpu_in_use")),
        # Which of two cards the load takes is unknown.
        ([_job()], [_gpu(), _gpu(1)], ASK, ("unknown", "work_on_unknown_device")),
        ([], [_gpu(pct = 95.0), _gpu(1)], ASK, ("unknown", "work_on_unknown_device")),
        ([_job(on = ("gpu:0", "gpu:1"))], [_gpu(), _gpu(1)], ASK, ("likely", "work_on_same_device")),
        ([_job(on = ())], [_gpu()], ASK, ("unknown", "work_on_unknown_device")),
        ([_job(on = ("cpu",))], [_gpu()], ASK, ("unlikely", "gpu_idle")),
        ([_job()], [_gpu()], {**ASK, "device": "cpu"}, ("unknown", "only_own_work_visible")),
        (
            [_job(on = ("cpu",))],
            [_gpu()],
            {**ASK, "device": "cpu"},
            ("likely", "work_on_same_device"),
        ),
        ([], [_gpu(pct = None)], ASK, ("unknown", "only_own_work_visible")),
        ([], [], ASK, ("unknown", "only_own_work_visible")),
    ],
)
def test_contention_follows_visible_work_and_gpu_use(monkeypatch, jobs, gpus, args, expected):
    plan = _plan(monkeypatch, _seen(_world("fit", []), jobs = jobs, gpus = gpus), args)
    assert _says(plan["contention"]) == expected


def test_contention_counts_work_by_kind_without_naming_it(monkeypatch):
    jobs = [_job() | {"model_label": "secret/model"}, _job(), _job("training", on = ())]
    plan = _plan(monkeypatch, _seen(_world("fit", []), jobs = jobs), ASK)
    assert plan["contention"]["work"] == [
        {"kind": "generation", "state": "running", "count": 2},
        {"kind": "training", "state": "running", "count": 1},
    ]
    assert "secret" not in json.dumps(plan) and "opaque" not in json.dumps(plan)


def test_a_chat_load_in_flight_is_contention_and_hides_the_outcome(monkeypatch):
    plan = _plan(monkeypatch, _seen(_world("fit", [KEPT], load_in_flight = True)), BESIDE)
    assert _says(plan["contention"]) == ("likely", "load_in_progress")
    assert _says(plan["coexistence"]) == ("unknown", "load_in_progress")
    assert _evictions(plan)[KEPT] == ("unknown", "load_in_progress")


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, ("likely", "fits_free_memory")),
        # 20 GiB is free, but the fit rule keeps 1 GiB of it.
        ({"need": 19 * GIB}, ("likely", "fits_free_memory")),
        ({"need": 19 * GIB + 1}, ("unlikely", "short_of_memory")),
        ({"need": 30 * GIB, "gpus": [_gpu(), _gpu(1)]}, ("unknown", "needs_several_gpus")),
        (
            {"need": 30 * GIB, "estimate": {"context_is_pinned": False, "gpu_floor_bytes": GIB}},
            ("unknown", "needs_shorter_context"),
        ),
        (
            {
                "need": 50 * GIB,
                "estimate": {"context_is_pinned": False, "gpu_floor_bytes": 40 * GIB},
            },
            ("unlikely", "short_of_memory"),
        ),
        ({"estimate": {"kv_estimable": False}}, ("unknown", "estimate_incomplete")),
        ({"estimate": {"available": False}}, ("unknown", "no_memory_estimate")),
        ({"detail": "24 GiB shared"}, ("unknown", "shared_memory")),
        ({"gpus": [_gpu(used = None)]}, ("unknown", "gpu_memory_unknown")),
        ({"gpus": []}, ("unknown", "gpu_memory_unknown")),
    ],
)
def test_when_they_fit_the_free_memory_decides(monkeypatch, options, expected):
    plan = _plan(monkeypatch, _seen(_world("fit", [KEPT]), **options), BESIDE)
    assert _says(plan["coexistence"]) == expected
    # would_evict stays the upper bound it was; evictions says how likely each one is.
    assert [row["model"] for row in plan["evictions"]] == [s["model"] for s in plan["would_evict"]]
    opposite = {"likely": "unlikely", "unlikely": "likely", "unknown": "unknown"}
    assert _evictions(plan)[KEPT] == (opposite[expected[0]], expected[1])


def test_the_memory_figures_are_reported(monkeypatch):
    plan = _plan(monkeypatch, _seen(_world("fit", [KEPT])), BESIDE)
    assert plan["coexistence"]["need_bytes"] == plan["est_gpu_bytes"] == 6 * GIB
    assert plan["coexistence"]["free_bytes"] == 20 * GIB


def test_shared_pool_does_not_imply_free_gpu_memory(monkeypatch):
    world = _seen(_world("fit", [KEPT]), detail = "112 GiB shared")
    assert _plan(monkeypatch, world, BESIDE)["coexistence"].get("free_bytes") is None


def test_use_driver_free_memory_before_subtracting(monkeypatch):
    world = _seen(_world("fit", [KEPT]), gpus = [{**_gpu(), "vram_free_gb": 3}])
    fit = _plan(monkeypatch, world, BESIDE)["coexistence"]
    assert fit["free_bytes"] == 3 * GIB
    assert _says(fit) == ("unlikely", "short_of_memory")


def test_a_short_load_with_several_candidates_names_none(monkeypatch):
    world = _seen(_world("fit", [KEPT], image = FLUX_GGUF), need = 23 * GIB)
    plan = _plan(monkeypatch, world, BESIDE)
    assert _says(plan["coexistence"]) == ("unlikely", "short_of_memory")
    assert set(_evictions(plan).values()) == {("unknown", "short_of_memory")}


def test_room_beside_a_media_model_is_unproven(monkeypatch):
    # An idle image model has not allocated what its next render needs.
    plan = _plan(monkeypatch, _seen(_world("fit", [], image = FLUX_GGUF)), ASK)
    assert _says(plan["coexistence"]) == ("unknown", "memory_still_to_be_taken")


def test_layers_the_caller_fixed_are_no_proof_of_an_eviction(monkeypatch):
    world = _seen(_world("fit", [KEPT]), need = 30 * GIB)
    plan = _plan(monkeypatch, world, {**BESIDE, "gpu_layers": 20})
    assert _says(plan["coexistence"]) == ("unknown", "manual_layers")


def test_without_alongside_a_chat_load_replaces_only_the_active_chat_model(monkeypatch):
    plan = _plan(monkeypatch, _seen(_world("fit", [KEPT, OUTETTS])), ASK)
    assert _says(plan["coexistence"]) == ("unlikely", "replaces_chat_model")
    assert _evictions(plan) == {
        KEPT: ("likely", "replaces_chat_model"),
        OUTETTS: ("unlikely", "fits_free_memory"),
    }


@pytest.mark.parametrize(
    "gpus,expected",
    [([_gpu()], ("likely", "keeps_one_model")), ([], ("unknown", "depends_on_device"))],
)
def test_off_unloads_another_kind_only_for_a_load_on_the_gpu(monkeypatch, gpus, expected):
    world = _seen(_world("off", [KEPT], resident_mib = 2048), gpus = gpus)
    plan = _plan(monkeypatch, world, {"model": FLUX_GGUF, "kind": "image"})
    assert _evictions(plan) == {KEPT: expected}
    assert plan["evictions"][0]["held_bytes"] == 2 * GIB


@pytest.mark.parametrize(
    "mode,serving,image,args,expected",
    [
        ("fit", [], None, {**ASK, "alongside": True}, ("likely", "unloads_nothing")),
        ("always", [KEPT], None, ASK, ("unlikely", "may_be_refused")),
        ("always", [KEPT], None, BESIDE, ("likely", "unloads_nothing")),
        ("off", [], FLUX_GGUF, {**ASK, "device": "cpu"}, ("likely", "unloads_nothing")),
        (None, [KEPT], None, BESIDE, ("unknown", "mode_unknown")),
    ],
)
def test_coexistence_follows_the_mode(monkeypatch, mode, serving, image, args, expected):
    plan = _plan(monkeypatch, _seen(_world(mode, serving, image = image)), args)
    assert _says(plan["coexistence"]) == expected


@pytest.mark.parametrize(
    "quants,args,expected",
    [
        (["Q4_K_M"], ASK, ("likely", "same_model_loaded")),
        (["q4_k_m"], {"model": QWEN}, ("likely", "same_model_loaded")),
        (["Q8_0"], ASK, ("unlikely", "other_variant_loaded")),
        # A bare repo name may be answered by the quant already loaded.
        (["Q8_0"], {"model": QWEN}, ("unknown", "variant_unknown")),
        ([None], ASK, ("unknown", "variant_unknown")),
        (None, ASK, ("unknown", "variant_unknown")),
        (["Q4_K_M"], {**ASK, "kv_cache_type": "q8_0"}, ("unknown", "settings_may_differ")),
        (["Q4_K_M"], {**ASK, "device": "gpu"}, ("unknown", "settings_may_differ")),
    ],
)
def test_weight_reuse_needs_the_same_quant_and_no_own_settings(monkeypatch, quants, args, expected):
    fields = {} if quants is None else {"serving_quants": quants}
    plan = _plan(monkeypatch, _seen(_world("off", [QWEN], **fields)), args)
    assert _says(plan["weight_reuse"]) == expected
    assert plan["weight_reuse"]["resident"] == {"kind": "llm", "model": QWEN}
    likely = {
        "likely": ("unlikely", "same_model_loaded"),
        "unlikely": ("likely", "replaces_chat_model"),
    }
    assert _evictions(plan) == {QWEN: likely.get(expected[0], expected)}


@pytest.mark.parametrize("mode", ["off", "fit", "always"])
def test_a_model_already_loaded_beside_the_active_one_replaces_nothing(monkeypatch, mode):
    world = _world(mode, [KEPT, QWEN], serving_quants = ["Q8_0", "Q4_K_M"])
    plan = _plan(monkeypatch, _seen(world), ASK)
    assert _says(plan["coexistence"]) == ("likely", "same_model_loaded")
    assert set(_evictions(plan).values()) <= {("unlikely", "same_model_loaded")}


def test_a_loaded_chat_model_claiming_the_gpu_again_may_unload_an_image_model(monkeypatch):
    world = _world("fit", [QWEN], image = FLUX_GGUF, serving_quants = ["Q4_K_M"])
    plan = _plan(monkeypatch, _seen(world), ASK)
    assert _says(plan["coexistence"]) == ("unknown", "same_model_loaded")
    assert _evictions(plan) == {
        QWEN: ("unlikely", "same_model_loaded"),
        FLUX_GGUF: ("unknown", "same_model_loaded"),
    }


def test_two_loaded_quants_of_one_repo_do_not_say_which_is_which(monkeypatch):
    world = _world("off", [QWEN, QWEN], serving_quants = ["Q4_K_M", "Q8_0"])
    plan = _plan(monkeypatch, _seen(world), ASK)
    assert _says(plan["weight_reuse"]) == ("unknown", "variant_unknown")


def test_a_model_that_is_not_loaded_has_no_weights_to_reuse(monkeypatch):
    plan = _plan(monkeypatch, _seen(_world("off", [KEPT])), ASK)
    assert _says(plan["weight_reuse"]) == ("unlikely", "not_loaded")


def test_a_loaded_speech_model_is_reused_and_another_engine_may_unload(monkeypatch):
    world = _seen(_world("off", []))
    same = _plan(monkeypatch, world, {"model": "openai/whisper-small", "kind": "stt"})
    assert _says(same["weight_reuse"]) == ("likely", "same_model_loaded")
    other = _plan(monkeypatch, world, {"model": "openai/whisper-large-v3", "kind": "stt"})
    assert _evictions(other) == {"openai/whisper-small": ("unknown", "depends_on_engine")}
    assert _says(other["coexistence"]) == ("unknown", "depends_on_engine")


def test_a_media_model_may_load_again_unless_another_file_is_loaded(monkeypatch):
    world = _seen(_world("off", [], image = FLUX_GGUF))
    args = {"model": FLUX_GGUF, "kind": "image", "variant": "Q4_K_M"}
    assert _says(_plan(monkeypatch, world, args)["weight_reuse"]) == ("unknown", "may_load_again")
    world[("GET", IMAGE)] = {**world[("GET", IMAGE)], "gguf_filename": "b.gguf"}
    assert _says(_plan(monkeypatch, world, args)["weight_reuse"]) == (
        "unlikely",
        "other_variant_loaded",
    )


def test_another_accounts_hidden_model_leaves_the_outcome_unknown(monkeypatch):
    world = _seen(_world("fit", []))
    world[("GET", IMAGE)] = {"loaded": True, "yours": False}
    plan = _plan(monkeypatch, world, ASK)
    assert _says(plan["coexistence"]) == ("unknown", "another_accounts_model")
    assert _says(plan["weight_reuse"]) == ("unknown", "another_accounts_model")


NEW = {"contention", "coexistence", "weight_reuse", "evictions"}


@pytest.mark.parametrize(
    "broken", [JSONResponse({}, status_code = 403), {}, {"jobs": "x", "devices": 3}, [None]]
)
def test_missing_extra_reads_leave_unknowns_and_the_old_plan(monkeypatch, broken):
    world = _seen(_world("fit", [KEPT]))
    whole = _plan(monkeypatch, world, BESIDE)
    plan = _plan(monkeypatch, {**world, SCHEDULE: broken, HARDWARE: broken}, BESIDE)
    assert {k: v for k, v in plan.items() if k not in NEW} == {
        k: v for k, v in whole.items() if k not in NEW
    }
    assert _says(plan["contention"]) == ("unknown", "status_unavailable")
    assert _says(plan["coexistence"]) == ("unknown", "gpu_memory_unknown")
    assert _evictions(plan)[KEPT] == ("unknown", "gpu_memory_unknown")


def test_an_unreadable_chat_status_proves_nothing(monkeypatch):
    world = {**_seen(_world("fit", [KEPT])), STATUS: JSONResponse({}, status_code = 503)}
    plan = _plan(monkeypatch, world, BESIDE)
    for part in ("contention", "coexistence", "weight_reuse"):
        assert _says(plan[part]) == ("unknown", "status_unavailable"), part


def test_slow_extra_reads_do_not_hold_the_plan(monkeypatch):
    from studio_mcp import placement

    async def stalled(request, body):
        await asyncio.sleep(10)
        return {}

    monkeypatch.setattr(placement, "EXTRA_READ_S", 0.05)
    world = {**_seen(_world("fit", [KEPT])), SCHEDULE: stalled, HARDWARE: stalled}
    plan = _plan(monkeypatch, world, BESIDE)
    assert plan["est_gpu_bytes"] == 6 * GIB
    assert _says(plan["coexistence"]) == ("unknown", "gpu_memory_unknown")


def test_the_plan_only_reads_and_only_as_the_caller(monkeypatch):
    _result, studio = run_tool(
        monkeypatch, _seen(_world("fit", [KEPT])), "plan_load", BESIDE, fallback = {}
    )
    calls = studio.state.calls
    assert {path for method, path, *_ in calls if method != "GET"} == {ESTIMATE[1]}
    assert {SCHEDULE[1], HARDWARE[1]} <= {path for _, path, *_ in calls}
    assert len({headers["authorization"] for _, _, headers, _ in calls}) == 1
