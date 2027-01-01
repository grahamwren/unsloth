# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import io
import json
import os
import socket
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from auth import storage
from core.inference import grounded_sam as sam
from core.inference.image_tagging import Cancellation
from routes import image_tagging as vision
from routes.grounded_sam import router
from utils import keyless_api_access
from utils.account_context import OWNER
from .test_inference_schedule import ALICE, PATH, client_for, drain_schedule_history  # noqa: F401
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401

LIST = "/v1/images/segmenters"
POST = "/v1/images/segments"
VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", ".", "cat", "remote", "control"]


def image_url(
    size = (40, 20),
    fmt = "PNG",
    **kwargs,
):
    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, format = fmt, **kwargs)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def body(**changes):
    return {
        "model": sam.MODEL,
        "image": image_url(),
        "labels": ["Cat", "remote  control"],
        **changes,
    }


def request(**changes):
    return sam.SegmentRequest.model_validate_json(json.dumps(body(**changes)))


def mask_pixels(url):
    header, _, payload = url.partition(",")
    assert header == "data:image/png;base64"
    image = Image.open(io.BytesIO(base64.b64decode(payload)))
    assert image.mode == "1"
    return np.asarray(image)


@pytest.fixture
def provision(monkeypatch, tmp_path):
    for repo, env in ((sam.DETECTOR, sam.DETECTOR_ENV), (sam.SEGMENTER, sam.SEGMENTER_ENV)):
        directory = tmp_path / env
        directory.mkdir()
        for name in sam._FILES[repo]:
            (directory / name).write_text("{}")
        monkeypatch.setenv(env, str(directory))
    monkeypatch.setattr(sam, "find_spec", lambda name: True)
    monkeypatch.setattr(sam.account_access, "model_allowed", lambda model: True)
    return tmp_path


class Tokenizer:
    cls_token_id, sep_token_id, unk_token_id = 2, 3, 1

    def convert_tokens_to_ids(self, token):
        return VOCABULARY.index(token)

    def encode(self, labels):
        words = " . ".join(labels).split() + ["."]
        return [2, *(VOCABULARY.index(w) if w in VOCABULARY else 1 for w in words), 3]


@pytest.fixture
def models(provision, monkeypatch):
    """Tensor-level doubles with the processor and output shapes of Transformers 5.5.4."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    state = SimpleNamespace(
        # Prompt: [CLS] cat . remote control . [SEP]. One row per query.
        scores = [
            [0, 0.6, 0, 0, 0, 0, 0],
            [0, 0.1, 0, 0.2, 0.9, 0, 0],
            [0, 0.55, 0, 0, 0, 0, 0],  # duplicate of the first query
            [0.99, 0.1, 0.99, 0.1, 0.1, 0.99, 0.99],  # separators only
        ],
        boxes = [[0.25, 0.5, 0.5, 1], [0.9, 0.5, 0.4, 0.5], [0.25, 0.5, 0.5, 0.98], [0.5, 0.5, 1, 1]],
        quality = 0.9,
        on_module = lambda: None,
        prompts = [],
        images = [],
    )

    class Detector(torch.nn.Module):
        config = SimpleNamespace(max_text_len = 256)

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Identity()

        def forward(self, input_ids):
            state.on_module()
            self.layer(input_ids)
            return SimpleNamespace(
                logits = torch.tensor([state.scores], dtype = torch.float32).logit(),
                pred_boxes = torch.tensor([state.boxes], dtype = torch.float32),
            )

    class Segmenter(torch.nn.Module):
        def get_image_embeddings(self, pixels):
            return [pixels]

        def forward(self, image_embeddings, input_boxes, multimask_output):
            assert not multimask_output and input_boxes.shape == (1, 1, 4)
            masks = torch.full((1, 1, 1, 4, 4), -1.0)
            masks[..., :2] = 1  # left half
            return SimpleNamespace(pred_masks = masks, iou_scores = torch.tensor([[[state.quality]]]))

    class DetectorProcessor:
        tokenizer = Tokenizer()

        def __call__(self, images, text, return_tensors):
            state.images.append(images)
            return {"input_ids": torch.tensor([self.tokenizer.encode(text[0])])}

    class SegmenterProcessor:
        def __call__(
            self,
            images = None,
            input_boxes = None,
            original_sizes = None,
            return_tensors = None,
        ):
            if images is not None:
                return {"pixel_values": torch.zeros(1, 3, 4, 4)}
            state.prompts.append((input_boxes, original_sizes))
            return {"input_boxes": torch.tensor(input_boxes)}

        def post_process_masks(self, masks, sizes):
            return [torch.nn.functional.interpolate(masks[0], sizes[0]) > 0]

    state.detector = Detector()
    loaded = (DetectorProcessor(), state.detector, SegmenterProcessor(), Segmenter())
    monkeypatch.setattr(sam, "load_models", lru_cache(maxsize = 1)(lambda *directories: loaded))
    return state


@pytest.fixture
def client(owner_auth):
    key, _ = storage.create_api_key(username = "unsloth", name = "segment", access = "inference")
    app = FastAPI()
    app.include_router(router, prefix = "/v1")
    with TestClient(app, headers = {"Authorization": f"Bearer {key}"}) as client:
        yield client


def test_catalog_and_segment_contract(client, models):
    [entry] = client.get(LIST).json()["data"]
    assert entry["model"] == sam.MODEL and entry["available"]
    assert entry["components"] == [sam.DETECTOR, sam.SEGMENTER]
    assert entry["capabilities"]["device"] == "cpu"

    response = client.post(POST, json = body())
    assert response.status_code == 200, response.text
    result = response.json()
    assert (result["model"], result["width"], result["height"]) == (sam.MODEL, 40, 20)
    assert not result["truncated"]
    remote, cat = result["segments"]
    # Best first, duplicate suppressed, separators never score, boxes clipped to the image.
    assert (remote["label"], cat["label"]) == ("remote control", "cat")
    assert remote["score"] == pytest.approx(0.9) and cat["score"] == pytest.approx(0.6)
    assert remote["box"] == pytest.approx([28, 5, 40, 15])
    assert cat["box"] == pytest.approx([0, 0, 20, 20])
    assert cat["mask_score"] == pytest.approx(0.9)
    pixels = mask_pixels(cat["mask"])
    assert pixels.shape == (20, 40)
    assert pixels[:, :20].all() and not pixels[:, 20:].any()
    assert models.prompts[1] == ([[cat["box"]]], [(20, 40)])

    capped = client.post(POST, json = body(max_detections = 1)).json()
    assert [s["label"] for s in capped["segments"]] == ["remote control"] and capped["truncated"]
    empty = client.post(POST, json = body(box_threshold = 1)).json()
    assert empty["segments"] == [] and not empty["truncated"]


def test_coordinates_follow_exif_orientation(client, models):
    orientation = Image.Exif()
    orientation[274] = 6
    result = client.post(
        POST, json = body(image = image_url((40, 20), "JPEG", exif = orientation))
    ).json()
    assert (result["width"], result["height"]) == (20, 40)
    assert mask_pixels(result["segments"][0]["mask"]).shape == (40, 20)
    assert models.images[0].size == (20, 40)


def test_transparency_is_composited_over_white(models):
    image = Image.new("RGBA", (40, 20), (1, 2, 3, 0))
    sam.run((None, None), image, request(), Cancellation())
    assert models.images[0].mode == "RGB" and models.images[0].getpixel((0, 0)) == (255, 255, 255)


def test_no_keyless_even_with_full_scope(client, monkeypatch):
    monkeypatch.setattr(keyless_api_access, "keyless_request_allowed", lambda request: True)
    client.headers.clear()
    for headers in (
        {},
        {"Authorization": "Bearer " + next(iter(keyless_api_access.APPROVED_DUMMY_BEARERS))},
    ):
        assert client.get(LIST, headers = headers).status_code in (401, 403)
        assert client.post(POST, headers = headers, json = {}).status_code in (401, 403)


@pytest.mark.parametrize("hidden", [sam.DETECTOR, sam.SEGMENTER])
def test_both_components_must_be_allowed(client, provision, monkeypatch, hidden):
    monkeypatch.setattr(sam.account_access, "model_allowed", lambda model: model != hidden)
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = body()).status_code == 404


def test_unknown_or_unavailable_models_are_never_scheduled(client, provision, monkeypatch):
    async def forbidden(*args):
        raise AssertionError("scheduled")

    monkeypatch.setattr(vision, "run_vision", forbidden)
    for model in (str(provision), "../model", sam.DETECTOR, sam.SEGMENTER, "https://example.org/x"):
        response = client.post(POST, json = body(model = model, service_tier = "flex"))
        assert response.status_code == 404 and response.headers["X-Unsloth-Service-Tier"] == "flex"
    (provision / sam.SEGMENTER_ENV / "model.safetensors").unlink()
    assert not client.get(LIST).json()["data"][0]["available"]
    response = client.post(POST, json = body())
    assert response.status_code == 503 and str(provision) not in response.text
    monkeypatch.setenv(sam.SEGMENTER_ENV, "relative/directory")
    assert client.post(POST, json = body()).status_code == 503
    monkeypatch.delenv(sam.SEGMENTER_ENV)
    assert client.get(LIST).json()["data"] == []
    assert client.post(POST, json = body()).status_code == 404


@pytest.mark.parametrize(
    "change",
    [
        {"labels": []},
        {"labels": ["cat"] * 2},
        {"labels": ["cat", " CAT "]},
        {"labels": ["  "]},
        {"labels": ["cat. dog"]},
        {"labels": ["cat?"]},
        {"labels": ["cat\n"]},
        {"labels": ["a\u200bb"]},
        {"labels": ["x" * 65]},
        {"labels": [f"l{i}" for i in range(33)]},
        {"labels": "cat"},
        {"box_threshold": 0},
        {"box_threshold": 1.1},
        {"max_detections": 0},
        {"max_detections": 51},
        {"max_detections": True},
        {"directory": "/private"},
    ],
)
def test_request_limits(change):
    with pytest.raises(ValidationError):
        request(**change)


def test_bad_images_and_unreadable_labels(client, models):
    for change, status in [
        ({"image": "https://example.org/cat.png"}, 422),
        ({"image": "data:image/png;base64,!!!"}, 422),
        ({"image": image_url((4097, 1000))}, 413),
        ({"image": image_url((170, 10))}, 422),
        ({"labels": ["zebra"]}, 422),
    ]:
        assert client.post(POST, json = body(**change)).status_code == status
    models.detector.config = SimpleNamespace(max_text_len = 6)
    assert client.post(POST, json = body()).status_code == 422


def test_token_owners_rejects_labels_that_disappear():
    tokenizer = Tokenizer()
    assert sam.token_owners([2, 5, 4, 6, 7, 4, 3], tokenizer, 2) == [-1, 0, -1, 1, 1, -1, -1]
    for tokens, count in [([2, 5, 4, 4, 3], 2), ([2, 5, 4, 3], 2), ([2, 1, 4, 3], 1)]:
        with pytest.raises(HTTPException):
            sam.token_owners(tokens, tokenizer, count)


def test_invalid_outputs_and_runtime_errors_hide_details(client, models):
    models.quality = float("nan")
    assert client.post(POST, json = body()).status_code == 503
    models.quality = 0.9
    models.boxes[0][0] = float("nan")
    assert client.post(POST, json = body()).status_code == 503

    def fail():
        raise RuntimeError("/private/model.safetensors")

    models.on_module = fail
    response = client.post(POST, json = body())
    assert response.status_code == 503 and "private" not in response.text


def test_mask_output_budget(client, models, monkeypatch):
    monkeypatch.setattr(sam, "MAX_MASK_BYTES", 150)
    assert client.post(POST, json = body(max_detections = 1)).status_code == 200
    assert client.post(POST, json = body()).status_code == 413


@pytest.mark.parametrize("cause, status", [("cancel", 499), ("deadline", 504)])
def test_inference_stops_at_the_next_submodule(models, monkeypatch, cause, status):
    cancellation = Cancellation()
    now = [0]
    monkeypatch.setattr(sam, "time", SimpleNamespace(monotonic = lambda: now[0]))
    reached = []
    models.detector.layer.register_forward_hook(lambda *_: reached.append(True))

    def interrupt():
        if cause == "cancel":
            cancellation.cancel()
        else:
            now[0] = sam.DEADLINE

    models.on_module = interrupt
    with pytest.raises(HTTPException) as error:
        sam.predict(request(), cancellation)
    assert error.value.status_code == status
    assert not reached and not models.prompts
    # A later request must not inherit the stopped request's hooks.
    assert not any(module._forward_pre_hooks for module in models.detector.modules())


def test_monitor_inspection_never_loads(provision, monkeypatch):
    monkeypatch.setattr(sam, "_load_weights", lambda *args: pytest.fail("loaded"))
    assert sam.cached_models() == []
    sam.catalog()
    assert sam.cached_models() == []


def test_load_refuses_adapters_and_second_repositories(tmp_path):
    config = tmp_path / "config.json"
    for value in (
        {"model_type": "other"},
        {"model_type": "grounding-dino", "backbone": "org/remote"},
        {"model_type": "grounding-dino", "use_timm_backbone": True},
    ):
        config.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            sam._check_config(tmp_path, {"grounding-dino"})
    config.write_text(json.dumps({"model_type": "grounding-dino", "backbone": None}))
    sam._check_config(tmp_path, {"grounding-dino"})
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError):
        sam._check_config(tmp_path, {"grounding-dino"})


def test_weights_load_offline_from_safetensors_and_must_be_complete(tmp_path):
    pytest.importorskip("torch")
    seen = {}

    class Model:
        missing = []

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen.update(kwargs, path = path)
            return cls(), {"missing_keys": cls.missing, "mismatched_keys": []}

        def to(self, device):
            seen["device"] = device
            return self

        def eval(self):
            return self

    sam._load_weights(Model, tmp_path)
    assert seen["path"] == str(tmp_path) and seen["device"] == "cpu"
    assert seen["local_files_only"] and seen["use_safetensors"] and not seen["trust_remote_code"]
    Model.missing = ["mask_decoder.weight"]
    with pytest.raises(ValueError, match = "Incomplete"):
        sam._load_weights(Model, tmp_path)


def test_provisioned_models_through_the_route(owner_auth, monkeypatch):
    """Opt-in real CPU inference with the network blocked. Never fetches weights."""
    directories = [
        os.getenv("STUDIO_TEST_" + name.removeprefix("UNSLOTH_"))
        for name in (
            sam.DETECTOR_ENV,
            sam.SEGMENTER_ENV,
        )
    ]
    if not all(directories):
        pytest.skip(
            "Set both STUDIO_TEST_*_DIR variables to run the offline Grounded SAM smoke test"
        )
    import main

    key, _ = storage.create_api_key(username = "unsloth", name = "segment", access = "inference")
    client = TestClient(main.app, headers = {"Authorization": f"Bearer {key}"})
    monkeypatch.setenv(sam.DETECTOR_ENV, directories[0])
    monkeypatch.setenv(sam.SEGMENTER_ENV, directories[1])

    def offline(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)

    image = Image.new("RGB", (480, 280), "white")
    image.paste("red", (60, 80, 200, 220))
    buf = io.BytesIO()
    image.save(buf, format = "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    payload = body(image = url, labels = ["red square"])
    try:
        assert client.get(LIST).json()["data"][0]["available"]
        response = client.post(
            POST,
            content = b" " * (1024 * 1024) + json.dumps(payload).encode(),
            headers = {"Content-Type": "application/json"},
        )
        assert response.status_code == 200, response.text
        result = response.json()
        best = result["segments"][0]
        assert best["label"] == "red square"
        assert best["box"] == pytest.approx([60, 80, 200, 220], abs = 6)
        expected = np.zeros((280, 480), bool)
        expected[80:220, 60:200] = True
        pixels = mask_pixels(best["mask"])
        assert (pixels & expected).sum() / (pixels | expected).sum() > 0.95
        assert client.post(POST, json = payload).json() == result
        assert client.post(POST, json = dict(payload, labels = ["\U0001f431"])).status_code == 422
        assert sam.load_models.cache_info().misses == 1
        assert [entry[2] for entry in sam.cached_models()] == [sam.MODEL]
    finally:
        sam.load_models.cache_clear()


def test_segmentation_is_a_private_cpu_job(models):
    with client_for(ALICE) as alice, client_for(OWNER) as owner:
        alice.app.include_router(router, prefix = "/v1")
        snapshots = []

        def inspect_running():
            if not snapshots:
                snapshots.append(owner.get(PATH).json())

        models.on_module = inspect_running
        payload = body()
        response = alice.post(POST, json = payload)
        assert response.status_code == 200
        [snapshot] = snapshots
        [job] = [j for j in snapshot["jobs"] if j["kind"] == sam.KIND]
        assert job["resource_ids"] == ["cpu"] and job["state"] == "running"
        cpu = next(r for r in snapshot["resources"] if r["kind"] == "cpu")
        assert any(r["name"] == sam.MODEL and r["id"] == job["model_id"] for r in cpu["residents"])
        [row] = alice.get(PATH + "/history").json()["jobs"]
        assert (row["kind"], row["state"]) == (sam.KIND, "completed")
        assert owner.get(PATH + "/history").json()["jobs"] == []
        for value in (payload["image"], "remote control", response.json()["segments"][0]["mask"]):
            assert value not in repr((snapshot, row))
