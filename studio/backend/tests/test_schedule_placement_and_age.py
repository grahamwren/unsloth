# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from core.inference import schedule, video, video_batch
from core.inference.video_families import detect_video_family
from core.training import account_jobs
from routes import video as routes
from utils.account_context import AccountContext, OWNER, run_as


def test_training_tracks_resolved_physical_ids_through_retry(monkeypatch):
    proc = SimpleNamespace(is_alive = lambda: True)
    service = SimpleNamespace(_proc = proc)
    monkeypatch.setattr(account_jobs, "_services", [service])
    alice = AccountContext("alice", "Alice")
    config = {"gpu_ids": [0], "resolved_gpu_ids": [7, 3]}
    run_as(alice, account_jobs.note_training_worker, service, "training", proc, config = config)
    (before,) = account_jobs.training_schedule("alice")
    assert before["resource_ids"] == ["gpu:7", "gpu:3"]
    config["resolved_gpu_ids"] = [3]
    service._proc = SimpleNamespace(is_alive = lambda: True)
    account_jobs.note_training_worker(
        service, "training", service._proc, replacing = proc, config = config
    )
    (after,) = account_jobs.training_schedule("alice")
    assert after["id"] == before["id"] and after["resource_ids"] == ["gpu:3"]
    assert not account_jobs.training_schedule(OWNER.account_id)
    # A visible ordinal with the same number cannot confirm physical placement.
    monkeypatch.setattr(schedule, "inventory", lambda *_: [{"id": "gpu:visible:3"}])
    assert schedule.snapshot("alice", [])["jobs"][0]["resource_ids"] == []


@pytest.mark.parametrize("ids, expected", [(None, []), ([], []), ([-1], []), ([5, 3], ["gpu:5"])])
def test_only_verified_training_devices_are_reported(monkeypatch, ids, expected):
    service = SimpleNamespace(_proc = SimpleNamespace(is_alive = lambda: True))
    monkeypatch.setattr(account_jobs, "_services", [service])
    config = {"resolved_gpu_ids": ids, "gpu_ids": [0], "is_decision": True}
    account_jobs.note_training_worker(service, "training", service._proc, config = config)
    assert account_jobs.training_schedule(None)[0]["resource_ids"] == expected


@pytest.mark.parametrize("batch", [False, True])
def test_clip_age_includes_its_own_queue_wait(monkeypatch, batch):
    backend = video.VideoBackend()
    backend._state = video._VideoLoadState(
        pipe = object(),
        family = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
        repo_id = "test",
        base_repo = "test",
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
    )
    monkeypatch.setattr(video, "_backend", backend)
    monkeypatch.setattr(video, "account_thread", lambda **kw: SimpleNamespace(start = lambda: None))
    monkeypatch.setattr(video, "_note_clip_started", lambda *args: None)
    monkeypatch.setattr(video, "_note_clip_finished", lambda *args: None)
    monkeypatch.setattr(video, "_wake_video_queue", lambda: None)
    monkeypatch.setattr(video_batch, "load_decline_reason", lambda state: None)
    monkeypatch.setattr(backend, "_batch_engine_decline", lambda state: None)
    monkeypatch.setenv(video_batch.ENV, "force")
    now = 100
    monkeypatch.setattr(video, "time", SimpleNamespace(time = lambda: now))
    monkeypatch.setattr(routes, "_time", video.time)
    entry = SimpleNamespace(account = OWNER, id = "leader", created_at = 60)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [entry])
    (waiting,) = routes.video_schedule(None)
    shape = dict(prompt = "a cat", width = 1280, height = 704, num_frames = 81, steps = 20)
    backend.begin_generate(
        video_id = entry.id, created_at = entry.created_at, batch_open = batch, **shape
    )
    routes._VIDEO_QUEUE.clear()
    now = 110
    if batch:
        backend.begin_generate(video_id = "rider", created_at = 80, join = True, **shape)
    now = 120
    leader, *others = routes.video_schedule(None)
    assert leader["id"] == waiting["id"]
    assert (leader["age_s"], leader["running_s"]) == (60, 20)
    if batch:
        (rider,) = others
        assert (rider["age_s"], rider["running_s"]) == (40, 10)
    else:
        assert backend._hand_off_encode(
            backend._generate_job_token, backend._active_generate_cancel, 20
        )
        now = 130
        (tail,) = routes.video_schedule(None)
        assert tail["id"] == leader["id"] and tail["resource_ids"] == ["cpu"]
        assert (tail["age_s"], tail["running_s"]) == (70, 30)
