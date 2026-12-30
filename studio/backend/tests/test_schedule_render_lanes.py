# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from core.inference import gpu_arbiter, schedule, sd_cpp_backend, sd_cpp_replicas
from core.inference.sd_cpp_multigpu import H3EncoderCard, SdCppCardSplit
from hub.services.models.account_access import media_generation_slot


@pytest.fixture
def lanes(monkeypatch):
    monkeypatch.setattr(
        schedule,
        "inventory",
        lambda *_: [
            {"id": "gpu:7", "_ordinal": 0},
            {"id": "gpu:3", "_ordinal": 1},
        ],
    )
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"diffusion": {7}})
    primary, replica = [SimpleNamespace(repo_id = "org/secret", physical_gpu_id = i) for i in (7, 3)]
    engine = SimpleNamespace(_state = primary)
    pool = sd_cpp_replicas.ReplicaPool(engine, primary, SimpleNamespace(cards = [1, 2]), 1)
    engine._replicas = pool
    lane = pool.lanes[0]
    lane.status = "ready"
    lane.server = SimpleNamespace(is_alive = lambda: True)
    lane.backend = SimpleNamespace(_state = replica)
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_backend", engine)
    return engine, lane.backend, lane


def test_distinct_servers_and_coalesced_riders(lanes, monkeypatch):
    primary, replica, lane = lanes
    monkeypatch.setattr(schedule, "current_account_id", lambda: "alice")
    with schedule.image_request(), media_generation_slot("diffusion", render_backend = primary):
        with schedule.image_request():
            rider = schedule.image_keys.get()
            with schedule.image_request(), schedule.image_batch(rider + schedule.image_keys.get()):
                with media_generation_slot("diffusion", render_backend = replica):
                    full = schedule.snapshot(None, [])
                    a, b, c = full["jobs"]
                    assert a["resource_ids"] == ["gpu:7"]
                    assert b["resource_ids"] == c["resource_ids"] == ["gpu:3"]
                    assert a["model_id"] != b["model_id"] == c["model_id"]
                    assert "shared" not in a["reason"] and "shared" in b["reason"]
                    assert [r["residents"][0]["id"] for r in full["resources"]] == [
                        a["model_id"],
                        b["model_id"],
                    ]
                    private = schedule.snapshot("alice", [])
                    assert private["jobs"][1]["resource_ids"] == ["gpu:3"]
                    for secret in ("model_id", "org/secret", "residents"):
                        assert secret not in repr(private)
    assert schedule.snapshot(None, [])["resources"][1]["residents"]
    lane.status = "dead"
    assert "residents" not in schedule.snapshot(None, [])["resources"][1]


def test_split_parts_finish_independently(lanes):
    primary, replica, _ = lanes
    gallery = schedule.job("image", "private", "diffusion", 1, 1, 1)
    with (
        schedule.image_request(),
        schedule.image_batch((gallery["id"], *schedule.image_keys.get())),
    ):
        with schedule.render_slot(replica):
            with schedule.render_slot(primary):
                both = schedule.snapshot(None, [gallery])["jobs"]
                for row in both:
                    assert set(row["resource_ids"]) == {"gpu:7", "gpu:3"}
                    assert "model_id" not in row
            remaining = schedule.snapshot(None, [gallery])["jobs"]
            for before, row in zip(both, remaining):
                assert row["state"] == "running" and row["resource_ids"] == ["gpu:3"]
                assert row["model_id"] and row["running_s"] >= before["running_s"]
        assert schedule._direct_jobs(None)[0]["state"] == "waiting"


@pytest.mark.parametrize("native_video", [False, True])
def test_committed_split_overrides_primary_only(native_video, monkeypatch):
    split = SdCppCardSplit(0, 1, False, "private").describe()
    state = SimpleNamespace(placed_ordinal = 0)
    if native_video:
        split = H3EncoderCard(0, 1, "CUDA0", "CUDA1", "private").describe()
        state.pipe = SimpleNamespace(multi_gpu = split)
    else:
        state.multi_gpu = split
    ordinals = {0: "gpu:7", 1: "gpu:3"}
    monkeypatch.setattr(
        schedule,
        "inventory",
        lambda *_: [{"id": key, "_ordinal": ordinal} for ordinal, key in ordinals.items()],
    )
    if native_video:
        from core.inference import video

        monkeypatch.setattr(video, "_backend", SimpleNamespace(_state = state))
        monkeypatch.setattr(video, "scheduled_clips", lambda: [("alice", "secret", 1, 1, False)])
        full = schedule.snapshot(None, [])
    else:
        monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_backend", SimpleNamespace(_state = state))
        with schedule.image_request(), schedule.render_slot():
            full = schedule.snapshot(None, [])
    (row,) = full["jobs"]
    assert row["resource_ids"] == ["gpu:7", "gpu:3"]
    assert all(r["residents"][0]["id"] == row["model_id"] for r in full["resources"])
    assert "private" not in repr(full)
    assert schedule._media_devices(state, {7}, {}, {0: "gpu:7"}) == ["gpu:7"]


def test_applied_diffusers_split_includes_block_and_companion_cards(monkeypatch):
    from core.inference import diffusion_layer_split_plan, diffusion_multigpu

    class Pipe:
        pass

    pipe = Pipe()
    monkeypatch.setitem(diffusion_multigpu._PLACEMENTS, pipe, {"placement": {"vae": "cuda:2"}})
    monkeypatch.setitem(diffusion_layer_split_plan._APPLIED, pipe, SimpleNamespace(cards = (0, 1)))
    state = SimpleNamespace(pipe = pipe, placed_ordinal = 0)
    ordinals = {0: "gpu:7", 1: "gpu:3", 2: "gpu:8"}
    assert schedule._media_devices(state, {9}, {}, ordinals) == ["gpu:7", "gpu:3", "gpu:8"]


def test_waiting_image_can_use_either_ready_replica_without_claiming_weights(lanes):
    _, _, lane = lanes
    pending = schedule.job("image", "queued", "diffusion", 2, 1)
    (row,) = schedule.snapshot(None, [pending])["jobs"]
    assert set(row["resource_ids"]) == {"gpu:7", "gpu:3"}
    assert "model_id" not in row
    lane.status = "dead"
    (row,) = schedule.snapshot(None, [pending])["jobs"]
    assert row["resource_ids"] == ["gpu:7"]
