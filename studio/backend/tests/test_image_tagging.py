# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import hashlib
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from auth import storage
from core.inference import image_tagging as tagging
from routes.image_tagging import router
from utils.account_context import OWNER
from utils import keyless_api_access
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_inference_schedule import ALICE, PATH, client_for, drain_schedule_history  # noqa: F401

MODEL = tagging.WD_V3
LIST = "/v1/images/taggers"
POST = "/v1/images/tags"
CSV = b"""tag_id,name,category,count
1,general,9,7
2,sensitive,9,6
3,questionable,9,5
4,explicit,9,4
5,black_hair,0,3
6,below,0,2
7,hero,4,1
8,second,4,1
"""


def image_url(size = (2, 1)):
    buf = io.BytesIO()
    image = Image.new("RGBA", size, (255, 0, 0, 255))
    image.putpixel((0, 0), (1, 2, 3, 0))
    image.save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def provision(monkeypatch, tmp_path):
    (tmp_path / "selected_tags.csv").write_bytes(CSV)
    (tmp_path / "model.onnx").touch()
    monkeypatch.setenv(tagging.TAGGERS[MODEL].directory_env, str(tmp_path))
    monkeypatch.setattr(tagging, "find_spec", lambda name: True)
    session = SimpleNamespace(
        scores = np.array([[0.1, 0.8, 0.9, 0.2, 0.75, 0.35, 0.5, 0.75]]),
        get_inputs = lambda: [
            SimpleNamespace(type = "tensor(float)", shape = [1, 448, 448, 3], name = "x")
        ],
        get_outputs = lambda: [SimpleNamespace(type = "tensor(float)", shape = [1, 8])],
    )

    def run(outputs, feed, options):
        session.input = feed["x"]
        return [session.scores]

    session.run = run

    def create_session(path, sess_options, providers):
        assert providers == ["CPUExecutionProvider"]
        assert sess_options.intra_op_num_threads == 2
        assert path == str(tmp_path / "model.onnx")
        return session

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions = SimpleNamespace,
            RunOptions = SimpleNamespace,
            InferenceSession = create_session,
        ),
    )
    yield session
    tagging.load_wd.cache_clear()


@pytest.fixture
def client(owner_auth):
    key, _ = storage.create_api_key(username = "unsloth", name = "tag", access = "inference")
    app = FastAPI()
    app.include_router(router, prefix = "/v1")
    with TestClient(app, headers = {"Authorization": f"Bearer {key}"}) as client:
        yield client


def test_inference_key_and_wd_contract(client, provision):
    [entry] = client.get(LIST).json()["data"]
    assert entry["available"] and entry["model"] == MODEL
    assert entry["capabilities"]["device"] == "cpu"
    assert entry["categories"] == ["general", "character", "rating"]
    body = {"model": MODEL, "image": image_url()}
    result = client.post(POST, json = body).json()
    assert result["model"] == MODEL
    assert result["vocabulary_version"] == "sha256:" + hashlib.sha256(CSV).hexdigest()
    assert result["tags"] == [
        {"label": "black_hair", "category": "general", "score": 0.75},
        {"label": "second", "category": "character", "score": 0.75},
    ]
    assert [r["score"] for r in result["ratings"]] == [0.1, 0.8, 0.9, 0.2]
    assert provision.input.shape == (1, 448, 448, 3)
    assert provision.input.dtype == np.float32
    assert provision.input[0, 0, 0].tolist() == [255, 255, 255]
    assert provision.input[0, 0, -1].tolist() == [0, 0, 255]
    assert provision.input[0, -1, -1].tolist() == [255, 255, 255]
    result = client.post(
        POST, json = dict(body, top_k = 1, general_threshold = 1, character_threshold = 0)
    ).json()
    assert [t["label"] for t in result["tags"]] == ["second"]
    assert len(result["ratings"]) == 4


def test_no_keyless_even_with_full_scope(client, monkeypatch):
    monkeypatch.setattr(keyless_api_access, "keyless_request_allowed", lambda request: True)
    client.headers.clear()
    for headers in (
        {},
        {"Authorization": "Bearer " + next(iter(keyless_api_access.APPROVED_DUMMY_BEARERS))},
    ):
        assert client.get(LIST, headers = headers).status_code in (401, 403)
        assert client.post(POST, headers = headers, json = {}).status_code in (401, 403)


def test_disabled_unavailable_and_hidden(client, provision, monkeypatch, tmp_path):
    body = {"model": MODEL, "image": image_url()}
    for model in (str(tmp_path), "https://example.org/model", "../model"):
        assert client.post(POST, json = dict(body, model = model)).status_code == 404
    monkeypatch.setattr(tagging, "find_spec", lambda name: None)
    assert not client.get(LIST).json()["data"][0]["available"]
    assert client.post(POST, json = body).status_code == 503
    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: False)
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = body).status_code == 404
    monkeypatch.delenv(tagging.TAGGERS[MODEL].directory_env)
    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: True)
    assert client.get(LIST).json()["data"] == []


def test_input_limits_and_errors_do_not_echo_data(client, provision, monkeypatch):
    body = {"model": MODEL, "image": image_url()}
    for change in [
        {"image": "https://example.org"},
        {"image": "data:image/png;base64,!!!"},
        {"image": "data:image/png;base64,YQ=="},
        {"general_threshold": -1},
        {"top_k": True},
        {"top_k": 0},
        {"character_threshold": 2},
        {"path": "/private"},
    ]:
        response = client.post(POST, json = {**body, **change})
        assert response.status_code == 422 and body["image"] not in response.text
    assert client.post(POST, json = dict(body, image = image_url((4097, 1)))).status_code == 413
    monkeypatch.setattr(tagging, "MAX_BODY", 10)
    assert client.post(POST, json = body).status_code == 413


def test_invalid_outputs_and_vocabulary(client, provision, tmp_path):
    body = {"model": MODEL, "image": image_url()}
    for value in [np.nan, np.inf, -0.01, 1.01]:
        provision.scores[0, 0] = value
        assert client.post(POST, json = body).status_code == 503
    tagging.load_wd.cache_clear()
    (tmp_path / "selected_tags.csv").write_bytes(CSV + b"9,extra,0,1\n")
    with pytest.raises(ValueError, match = "label count"):
        tagging.load_wd(tmp_path)


def test_account_history_contains_only_job_metadata(provision, monkeypatch):
    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: True)
    with client_for(ALICE) as alice, client_for(OWNER) as owner:
        alice.app.include_router(router, prefix = "/v1")
        body = {"model": MODEL, "image": image_url()}
        assert alice.post(POST, json = body).status_code == 200
        [row] = alice.get(PATH + "/history").json()["jobs"]
        assert (row["kind"], row["state"]) == ("image-tagging", "completed")
        assert body["image"] not in repr(row) and "black_hair" not in repr(row)
        assert owner.get(PATH + "/history").json()["jobs"] == []
        cpu = next(r for r in owner.get(PATH).json()["resources"] if r["kind"] == "cpu")
        assert any(r["name"] == MODEL for r in cpu["residents"])
        assert MODEL not in alice.get(PATH).text


def test_session_reuse_and_graph_validation(provision, tmp_path):
    assert tagging.load_wd(tmp_path) is tagging.load_wd(tmp_path)
    tagging.load_wd.cache_clear()
    provision.get_inputs = lambda: [SimpleNamespace(type = "tensor(float)", shape = [1, 3, 448, 448])]
    with pytest.raises(ValueError, match = "input"):
        tagging.load_wd(tmp_path)


def test_runtime_termination_releases_deadline(client, provision, monkeypatch):
    calls = []

    class Deadline:
        def __init__(self, seconds, terminate, args):
            assert seconds == 60
            self.terminate = lambda: terminate(*args)

        def start(self):
            self.terminate()

        def cancel(self):
            calls.append("cancelled")

    def expired(outputs, feed, options):
        calls.append(options.terminate)
        raise RuntimeError("/private/model.onnx")

    provision.run = expired
    monkeypatch.setattr(tagging, "threading", SimpleNamespace(Timer = Deadline))
    response = client.post(POST, json = {"model": MODEL, "image": image_url()})
    assert response.status_code == 504 and "private" not in response.text
    assert calls == [True, "cancelled"]


def test_provisioned_wd_v3_through_inference_key(client, monkeypatch):
    """Opt-in real CPU inference. Never fetch weights or inspect a user's images."""
    import os
    from pathlib import Path

    directory = os.getenv("STUDIO_TEST_WD_V3_DIR")
    if not directory:
        pytest.skip("Set STUDIO_TEST_WD_V3_DIR to run the offline WD v3 smoke test")
    monkeypatch.setenv(tagging.TAGGERS[MODEL].directory_env, directory)
    body = {"model": MODEL, "image": image_url((480, 280)), "top_k": 10, "general_threshold": 0}
    try:
        assert client.get(LIST).json()["data"][0]["available"]
        response = client.post(POST, json = body)
        assert response.status_code == 200, response.text
        result = response.json()
        labels, version = tagging.wd_vocabulary(Path(directory) / "selected_tags.csv")
        assert result["vocabulary_version"] == version
        assert len(result["tags"]) == 10
        assert len(result["ratings"]) == 4
        assert all((t["label"], t["category"]) in labels for t in result["tags"])
        scores = [t["score"] for t in result["tags"]]
        assert scores == sorted(scores, reverse = True)
        assert client.post(POST, json = body).json() == result
        assert tagging.load_wd.cache_info().hits >= 1
    finally:
        tagging.load_wd.cache_clear()


def test_decode_scales_grayscale_and_applies_orientation():
    def decode(image, fmt, **kwargs):
        buf = io.BytesIO()
        image.save(buf, format = fmt, **kwargs)
        return tagging.decode_image(
            f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
        )

    gradient = Image.fromarray(np.arange(256, dtype = np.uint16)[None, :] * 257)
    assert decode(gradient, "PNG").getchannel("R").tobytes() == bytes(range(256))
    orientation = Image.Exif()
    orientation[274] = 6
    assert decode(Image.new("RGB", (60, 30)), "JPEG", exif = orientation).size == (30, 60)


def test_disconnect_stops_running_inference_and_records_cancellation(provision, monkeypatch):
    import asyncio
    import threading
    import time
    from starlette.requests import Request
    from core.inference.gpu_scheduler import scheduler

    started = threading.Event()
    stopped = threading.Event()
    original = Request.receive

    def receive(request):
        async def disconnect():
            if not request._stream_consumed:
                return await original.fget(request)()
            assert await asyncio.to_thread(started.wait, 3)
            return {"type": "http.disconnect"}

        return disconnect

    def run(outputs, feed, options):
        started.set()
        for _ in range(300):
            if getattr(options, "terminate", False):
                stopped.set()
                raise RuntimeError("terminated")
            time.sleep(0.01)
        raise AssertionError("No termination signal")

    monkeypatch.setattr(tagging.account_access, "model_allowed", lambda model: True)
    provision.run = run
    with client_for(ALICE) as alice:
        alice.app.include_router(router, prefix = "/v1")
        with monkeypatch.context() as patch:
            patch.setattr(Request, "receive", property(receive))
            response = alice.post(POST, json = {"model": MODEL, "image": image_url()})
        assert response.status_code == 499 and stopped.is_set()
        assert not scheduler.schedule(ALICE.account_id)
        [row] = alice.get(PATH + "/history").json()["jobs"]
        assert row["state"] == "cancelled"


def test_large_tagging_upload_through_studio_middleware(owner_auth, provision):
    import main

    key, _ = storage.create_api_key(username = "unsloth", name = "large-tag", access = "inference")
    client = TestClient(main.app)
    # Use valid JSON padding to exercise the large-body path without a big decode.
    import json

    body = b" " * (1024 * 1024) + json.dumps({"model": MODEL, "image": image_url()}).encode()
    headers = {"Content-Type": "application/json"}
    assert client.post(POST, content = body, headers = headers).status_code == 401
    headers["Authorization"] = f"Bearer {key}"
    assert client.post(POST, content = body, headers = headers).status_code == 200


def test_owner_selected_xdna_runs_in_separate_lane(client, provision, monkeypatch):
    from core.inference import xdna_tagging
    from core.inference.gpu_scheduler import scheduler

    monkeypatch.setenv("UNSLOTH_TAGGER_DEVICE", "auto")
    monkeypatch.setenv("UNSLOTH_WD_VIT_TAGGER_V3_DEVICE", "npu")
    monkeypatch.setattr(xdna_tagging, "runtime", lambda: object())
    monkeypatch.setattr(tagging, "find_spec", lambda _: None)
    monkeypatch.setattr(tagging, "cpu_session", lambda *_: pytest.fail("silent CPU fallback"))

    def predict(directory, pixels, cancellation):
        [row] = scheduler.schedule(None)
        assert row["resource_ids"] == ["npu"] and row["state"] == "running"
        assert pixels.shape == (1, 448, 448, 3)
        return provision.scores

    monkeypatch.setattr(xdna_tagging, "predict", predict)
    [entry] = client.get(LIST).json()["data"]
    assert entry["available"] and entry["capabilities"]["device"] == "npu"
    payload = {"model": MODEL, "image": image_url()}
    result = client.post(POST, json = payload)
    assert result.status_code == 200
    assert result.json()["device"] == "npu"
    assert [t["label"] for t in result.json()["tags"]] == ["black_hair", "second"]
    provision.scores = provision.scores[:, :-1]
    assert client.post(POST, json = payload).status_code == 503

    def unprepared(*args):
        raise xdna_tagging.XdnaError("not-prepared")

    monkeypatch.setattr(xdna_tagging, "predict", unprepared)
    response = client.post(POST, json = payload)
    assert response.status_code == 503 and "not-prepared" in response.text
    assert not scheduler.schedule(None)
