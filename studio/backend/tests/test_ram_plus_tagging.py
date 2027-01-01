# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.inference import image_tagging as tagging, ram_plus_tagging as ram
from utils.account_context import OWNER
from .test_inference_schedule import ALICE, PATH, client_for, drain_schedule_history  # noqa: F401
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .test_image_tagging import LIST, POST, client, image_url  # noqa: F401

MODEL = ram.RAM_PLUS
ENV = tagging.TAGGERS[MODEL].directory_env
ARTIFACTS = {
    ram.LABELS_FILE: b"dog\nliving room\ntree\nsky",
    ram.THRESHOLDS_FILE: b"0.65\n0.9\n0.5\n1\n",
    ram.MODEL_FILE: b"graph",
}


def logit(*scores):
    return np.log(np.array([scores], dtype = np.float32) / (1 - np.array([scores], dtype = np.float32)))


@pytest.fixture
def provision(monkeypatch, tmp_path):
    for name, content in ARTIFACTS.items():
        (tmp_path / name).write_bytes(content)
        monkeypatch.setitem(ram.SHA256, name, hashlib.sha256(content).hexdigest())
    monkeypatch.setenv(ENV, str(tmp_path))
    monkeypatch.setattr(tagging, "find_spec", lambda name: True)
    session = SimpleNamespace(
        logits = logit(0.7, 0.8, 0.6, 0.99),
        directory = tmp_path,
        created = 0,
        get_inputs = lambda: [
            SimpleNamespace(type = "tensor(float)", shape = [1, 3, 384, 384], name = "input")
        ],
        get_outputs = lambda: [SimpleNamespace(type = "tensor(float)", shape = [1, 4])],
    )

    def run(outputs, feed, options):
        session.input = feed["input"]
        return [session.logits]

    def create_session(path, sess_options, providers):
        assert path == str(tmp_path / ram.MODEL_FILE) and providers == ["CPUExecutionProvider"]
        session.created += 1
        return session

    session.run = run
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions = SimpleNamespace,
            RunOptions = SimpleNamespace,
            InferenceSession = create_session,
        ),
    )
    tagging.load_ram.cache_clear()
    yield session
    tagging.load_ram.cache_clear()


def tag(client, **options):
    return client.post(POST, json = {"model": MODEL, "image": image_url(), **options})


def labels(response):
    assert response.status_code == 200, response.text
    return [item["label"] for item in response.json()["tags"]]


def test_catalog_recommends_ram_and_declares_no_ratings(client, provision, monkeypatch, tmp_path):
    monkeypatch.setenv(tagging.TAGGERS[tagging.WD_V3].directory_env, str(tmp_path))
    assert (
        "default" not in tagging.TagRequest.model_json_schema()["properties"]["general_threshold"]
    )
    general, anime = client.get(LIST).json()["data"]
    assert general == {
        "model": MODEL,
        "available": True,
        "recommended": True,
        "categories": ["general"],
        "capabilities": {"device": "cpu", "multi_label": True, "ratings": False},
    }
    assert anime["model"] == tagging.WD_V3
    assert not anime["recommended"] and anime["capabilities"]["ratings"]


def test_per_label_thresholds_apply_unless_overridden(client, provision):
    result = tag(client).json()
    assert result["model"] == MODEL and result["ratings"] == []
    assert (
        result["vocabulary_version"]
        == "sha256:" + hashlib.sha256(ARTIFACTS[ram.LABELS_FILE]).hexdigest()
    )
    assert [(t["label"], t["category"]) for t in result["tags"]] == [
        ("dog", "general"),
        ("tree", "general"),
    ]
    assert result["tags"][0]["score"] == pytest.approx(0.7)
    # An explicit 0.35 is an override, although it equals the schema default.
    assert labels(tag(client, general_threshold = 0.35)) == ["sky", "living room", "dog", "tree"]
    assert labels(tag(client, general_threshold = 0.75, top_k = 1)) == ["sky"]
    assert labels(tag(client, character_threshold = 0)) == ["dog", "tree"]


def test_preprocessing_matches_original_transform(client, provision):
    assert tag(client).status_code == 200
    pixels = provision.input
    assert pixels.shape == (1, 3, 384, 384) and pixels.dtype == np.float32
    # Left is a transparent pixel on white. Right is red. Squashed, with no padding rows.
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    for row in (0, -1):
        assert pixels[0, :, row, 0] == pytest.approx((1 - mean) / std, abs = 1e-5)
        assert pixels[0, :, row, -1] == pytest.approx((np.array([1, 0, 0]) - mean) / std, abs = 1e-5)


@pytest.mark.parametrize("name", list(ARTIFACTS))
def test_unpinned_artifact_never_reaches_the_runtime(client, provision, name, caplog):
    (provision.directory / name).write_bytes(ARTIFACTS[name] + b"x")
    response = tag(client)
    assert response.status_code == 503 and str(provision.directory) not in response.text
    assert "ArtifactMismatch" in caplog.text
    assert not provision.created and MODEL not in dict(tagging.cached_sessions())


@pytest.mark.parametrize("name", list(ARTIFACTS))
def test_missing_artifact_is_unavailable(client, provision, name):
    (provision.directory / name).unlink()
    [entry] = client.get(LIST).json()["data"]
    assert not entry["available"]
    assert tag(client).status_code == 503


def test_unexpected_graphs_and_outputs(client, provision):
    for logits in (
        logit(0.7, 0.8, 0.6),
        np.array([[0, np.nan, 0, 0]]),
        np.array([[0, np.inf, 0, 0]]),
    ):
        provision.logits = logits
        assert tag(client).status_code == 503
    for port in ("get_inputs", "get_outputs"):
        tagging.load_ram.cache_clear()
        original = getattr(provision, port)
        setattr(
            provision, port, lambda: [SimpleNamespace(type = "tensor(float)", shape = [1, 5], name = "x")]
        )
        with pytest.raises(ValueError, match = "Unexpected"):
            tagging.load_ram(provision.directory)
        setattr(provision, port, original)


def test_cached_sessions_reports_without_loading(client, provision):
    assert list(tagging.cached_sessions()) == [] and not provision.created
    assert labels(tag(client)) and labels(tag(client))
    assert list(tagging.cached_sessions()) == [(MODEL, tagging.load_ram)]
    assert provision.created == 1
    with client_for(OWNER) as owner, client_for(ALICE) as alice:
        cpu = next(r for r in owner.get(PATH).json()["resources"] if r["kind"] == "cpu")
        assert any(r["name"] == MODEL for r in cpu["residents"])
        assert MODEL not in alice.get(PATH).text


def test_disconnect_terminates_running_inference(client, provision):
    cancellation = tagging.Cancellation()
    request = tagging.TagRequest(model = MODEL, image = image_url())

    def disconnected(outputs, feed, options):
        cancellation.cancel()
        assert options.terminate
        raise RuntimeError("terminated")

    provision.run = disconnected
    with pytest.raises(tagging.HTTPException) as error:
        tagging.predict(request, cancellation)
    assert error.value.status_code == 499


def test_provisioned_ram_plus_through_inference_key(client, monkeypatch):
    """Opt-in real CPU inference. Never fetches weights."""
    directory = os.getenv("STUDIO_TEST_RAM_PLUS_DIR")
    if not directory:
        pytest.skip("Set STUDIO_TEST_RAM_PLUS_DIR to run the offline RAM++ smoke test")
    monkeypatch.setenv(ENV, directory)
    body, expected = {"model": MODEL, "image": image_url((480, 280))}, None
    photo = os.getenv("STUDIO_TEST_RAM_PLUS_PHOTO")
    if photo:
        path = Path(photo)
        kind = "png" if path.suffix.lower() == ".png" else "jpeg"
        body["image"] = f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()
        expected = os.getenv("STUDIO_TEST_RAM_PLUS_TAGS")
    tagging.load_ram.cache_clear()
    try:
        assert client.get(LIST).json()["data"][0]["available"]
        response = client.post(POST, json = body)
        assert response.status_code == 200, response.text
        result = response.json()
        vocabulary, version = ram.ram_vocabulary(Path(directory))
        assert len(vocabulary) == 4585 and result["vocabulary_version"] == version
        assert result["ratings"] == []
        thresholds = dict(vocabulary)
        assert all(t["score"] > thresholds[t["label"]] for t in result["tags"])
        if expected:
            assert {t["label"] for t in result["tags"]} == {
                name.strip() for name in expected.split("|")
            }
        assert len(labels(client.post(POST, json = dict(body, general_threshold = 0, top_k = 10)))) == 10
        assert client.post(POST, json = body).json() == result
        assert tagging.load_ram.cache_info().misses == 1
    finally:
        tagging.load_ram.cache_clear()
