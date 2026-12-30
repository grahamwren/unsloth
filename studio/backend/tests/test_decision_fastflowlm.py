# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FastFlowLM's manifest, CLI and System One wire contract without an NPU."""

import base64
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import load_policy, npu_backend
from core.systemone import catalog, fastflowlm, laya_runtime as runtime
from routes import npu, settings, systemone
from utils import systemone_settings as prefs
from utils.account_context import AccountContext, run_as

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX flm stub")
D1 = catalog.CHECKPOINTS["d1:2b"]
OMNI = catalog.CHECKPOINTS["d1-omni:2b"]
QUESTIONS = {"refund": {"type": "noul", "instructions": "Is a refund requested?"}}
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
AUDIO = (
    "data:audio/wav;base64,"
    + base64.b64encode(
        b"RIFF\x26\0\0\0WAVEfmt \x10\0\0\0\1\0\1\0\x80>\0\0\0}\0\0\2\0\x10\0data\2\0\0\0\0\0"
    ).decode()
)
STUB = r"""
import json, os, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
if args == ["version", "--json"]:
    print(json.dumps({"version": os.environ["TEST_VERSION"]}))
    sys.exit()
assert args[:2] == ["serve", "--decision"]
tag = args[2]
assert args[3:6] == ["--host", "127.0.0.1", "--port"]
assert "FLM_CONFIG_PATH" not in os.environ
assert os.environ["FLM_DISABLE_UPDATE_CHECK"] == "1"
root = Path(os.environ["FLM_MODEL_PATH"])
mode = os.environ.get("TEST_MODE")
(root / "started").write_text(tag)
if mode == "wait":
    import time
    time.sleep(30)
if mode == "crash":
    sys.exit(1)

class Handler(BaseHTTPRequestHandler):
    def send(self, status, body):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        assert self.path == "/v1/systemone/models"
        self.send(200, {"object":"list", "data":[{
            "id":"wrong" if mode == "wrong" else tag, "object":"model", "api":"systemone",
            "modalities":["text","image"] + (["audio"] if "omni" in tag else []),
            "question_types":["choice","noul","score"], "max_input_tokens":32768}]})

    def do_POST(self):
        assert self.path == "/v1/systemone"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        (root / "request").write_text(json.dumps(body))
        if body["state"] == "invalid":
            self.send(400, {"error":{"message":"bad state"}})
            return
        if body["state"] == "long":
            self.send(422, {"detail":"too many tokens"})
            return
        self.send(200, {"answers":{"refund":{"type":"noul",
            "noul":2 if body["state"] == "bad" else 0.946}},
            "usage":{"input_tokens":190,"output_tokens":0}})

HTTPServer(("127.0.0.1", int(args[6])), Handler).serve_forever()
"""


@pytest.fixture
def studio(tmp_path, monkeypatch):
    import storage.studio_db as db

    binary = tmp_path / "flm-bin"
    binary.write_text(f"#!{sys.executable}\n" + STUB)
    binary.chmod(0o755)
    version = npu_backend._pinned_flm_version()
    assert version
    monkeypatch.setenv("TEST_VERSION", version)
    monkeypatch.setenv("UNSLOTH_FLM_NPU_BIN", str(binary))
    monkeypatch.setenv("FLM_CONFIG_PATH", "other.json")
    monkeypatch.setattr(fastflowlm, "sys", SimpleNamespace(platform = "linux"))
    backend = npu_backend.LemonadeNpuBackend(tmp_path)
    backend._hardware = {"family": "XDNA2", "supported": True}
    monkeypatch.setattr(npu_backend, "get_npu_backend", lambda: backend)
    root = tmp_path / "flm"
    models, info = {}, {}
    for checkpoint in (D1, OMNI):
        tag = checkpoint.name
        family, size = tag.split(":")
        name = checkpoint.source.split("/")[1]
        names = [
            "config.json",
            "model.q4nx",
            "vision_weight.q4nx",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "processor_config.json",
            "calibration.json",
        ]
        if checkpoint.audio:
            names.append("audio_weight.q4nx")
        models[family] = {
            size: {
                "name": name,
                "label": ["decision"],
                "files": names,
                "url": f"https://huggingface.co/{checkpoint.source}",
            }
        }
        info[tag] = []
        folder = root / "models" / name
        folder.mkdir(parents = True)
        for filename in names:
            data = b'{"flm_version":"1.0.17"}' if filename == "config.json" else b"abc"
            info[tag].append(
                {
                    "path": filename,
                    "size": len(data),
                    "lfs": {"oid": hashlib.sha256(data).hexdigest()},
                }
            )
            (folder / filename).write_bytes(data)
    (tmp_path / "model_list.json").write_text(
        json.dumps({"model_path": "models", "models": models})
    )
    (tmp_path / "model_info.json").write_text(json.dumps(info))
    values = {
        prefs.ENABLED_KEY: True,
        prefs.MODEL_KEY: D1.name,
        prefs.DEVICE_KEY: "npu",
        prefs.BACKEND_KEY: "fastflowlm",
    }
    monkeypatch.setattr(prefs, "_owner_setting", values.get)
    monkeypatch.setattr(db, "upsert_app_settings", values.update)
    for key in (prefs.ENV_MODEL, prefs.ENV_DEVICE, prefs.ENV_DISABLE):
        monkeypatch.delenv(key, raising = False)
    for name in (
        "_agent",
        "_loaded",
        "_loading",
        "_loader",
        "_device_name",
        "_failure",
        "_idle_timer",
    ):
        monkeypatch.setattr(runtime, name, None)
    monkeypatch.setattr(runtime, "_release_memory", lambda: None)
    app = FastAPI()
    app.include_router(systemone.router, prefix = "/v1")
    monkeypatch.setattr(npu, "get_npu_backend", lambda: backend)
    app.include_router(npu.router, prefix = "/api/npu")
    app.include_router(settings.router, prefix = "/api/settings")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    yield SimpleNamespace(client = TestClient(app), root = root, backend = backend, values = values)
    runtime.shutdown()
    if runtime._loader:
        runtime._loader.join(5)


def decide(checkpoint = D1, state = "refund"):
    return runtime.decide(checkpoint, state, QUESTIONS)


def test_offline_discovery_and_owner_download(studio, monkeypatch):
    path = "/api/settings/systemone"
    plan = studio.client.get(path + "/resolve?model=d1:2b").json()
    assert plan["cached"] and plan["fastflowlm"] == D1.name
    assert runtime.effective_backend(OMNI) == ("fastflowlm", None)
    assert runtime.input_modalities(D1) == ["text", "image"]
    assert runtime.input_modalities(OMNI) == ["text", "image", "audio"]
    assert not (studio.root / "started").exists()
    weights = fastflowlm.package(D1).files.folder / "model.q4nx"
    weights.write_bytes(b"bad")
    with pytest.raises(runtime.Unavailable, match = "Download"):
        decide()
    assert runtime.status()["error"]
    assert not runtime.is_cached(D1)
    assert runtime.effective_backend(D1)[0] is None
    calls = []

    def fetch(request):
        calls.append(str(request.url))
        return httpx.Response(200, content = b"abc")

    download = fastflowlm.download_files
    client = httpx.Client(transport = httpx.MockTransport(fetch))
    monkeypatch.setattr(
        fastflowlm, "download_files", lambda files, cancel: download(files, client, cancel)
    )
    url = f"/api/npu/models/{D1.name}/download"
    assert run_as(AccountContext("user", "test"), studio.client.post, url).status_code == 403
    assert not calls
    result = studio.client.post(url)
    assert '"event": "complete"' in result.text
    client.close()
    assert calls == [f"https://huggingface.co/{D1.source}/resolve/main/model.q4nx?download=true"]
    assert runtime.is_cached(D1)
    assert weights.read_bytes() == b"abc"
    assert runtime.status()["error"] is None
    assert decide()["model"] == D1.name


def test_incomplete_manifest_cannot_start_a_server(studio):
    hashes = studio.root.parent / "model_info.json"
    report = json.loads(hashes.read_text())
    report[OMNI.name].pop()
    hashes.write_text(json.dumps(report))
    assert not runtime.is_cached(OMNI)
    with pytest.raises(runtime.Unavailable, match = "manifest"):
        decide(OMNI)
    assert not (studio.root / "started").exists()


def test_decision_tags_stay_out_of_chat(studio, monkeypatch):
    rows = [
        {"recipe": "flm", "checkpoint": tag, "id": tag, "labels": ["chat", "decision"]}
        for tag in catalog.FLM_MINIMUM
    ]
    monkeypatch.setattr(studio.backend, "_rows", lambda: rows)
    assert studio.backend.catalog() == []


def test_versions_and_device(studio, monkeypatch):
    monkeypatch.setenv("TEST_VERSION", "1.0.16")
    assert not runtime.is_cached(D1)
    assert runtime.is_cached(OMNI)
    reason = runtime.download_plan(D1)["error"]
    assert "1.0.17" in reason and "UNSLOTH_FLM_NPU_BIN" in reason
    assert prefs.DEVICE_KEY not in prefs.validate(model = OMNI.name)
    with pytest.raises(ValueError):
        prefs.validate(model = OMNI.name, device = "gpu")
    with pytest.raises(ValueError):
        prefs.validate(model = "clef", backend = "fastflowlm")
    studio.backend._hardware["family"] = "XDNA1"
    assert not runtime.is_cached(OMNI)
    with pytest.raises(fastflowlm.NativeError):
        fastflowlm.package(replace(D1, name = "other"))


@pytest.mark.parametrize("corrupt", [True, False])
def test_no_pull_on_inference(studio, corrupt):
    weights = fastflowlm.package(OMNI).files.folder / "model.q4nx"
    weights.write_bytes(b"bad" if corrupt else b"")
    with pytest.raises(runtime.Unavailable, match = "Download"):
        decide(OMNI)
    assert not (studio.root / "started").exists()


@pytest.mark.parametrize("checkpoint", [D1, OMNI])
def test_route_and_media(studio, checkpoint):
    response = studio.client.put("/api/settings/systemone", json = {"model": checkpoint.name})
    assert response.status_code == 200, response.text
    assert response.json()["effective_backend"] == "fastflowlm"
    assert response.json()["device"] == "npu"
    body = dict(
        model = checkpoint.name,
        state = {"text": "Refund"},
        questions = QUESTIONS,
        images = [PNG],
        audio = [AUDIO],
    )
    if checkpoint == D1:
        assert studio.client.post("/v1/systemone", json = body).status_code == 400
        body.pop("audio")
    response = studio.client.post("/v1/systemone", json = body)
    assert response.status_code == 200, response.text
    assert response.headers["x-unsloth-decision-backend"] == "fastflowlm"
    assert response.json() == {
        "model": checkpoint.name,
        "answers": {"refund": {"type": "noul", "noul": 0.946}},
        "usage": {"input_tokens": 190, "output_tokens": 0},
    }
    expected = [{"type": "image", "data": PNG}]
    if checkpoint.audio:
        expected.append({"type": "audio", "data": AUDIO})
    assert json.loads((studio.root / "request").read_text()) == {
        "model": checkpoint.name,
        "state": body["state"],
        "questions": QUESTIONS,
        "media": expected,
    }
    assert not runtime.status()["holds_gpu"]
    process = runtime._agent.process
    runtime.shutdown()
    assert process.poll() is not None


def test_npu_switch_preserves_a_running_gpu_chat(studio, monkeypatch):
    from core.inference import gpu_arbiter as arb
    from core.inference.gpu_scheduler import Busy

    monkeypatch.setattr(arb, "_owner", arb.CHAT)
    monkeypatch.setattr(arb, "_residents", {arb.CHAT: frozenset({0})})
    with arb.generation(arb.CHAT):
        assert decide()["model"] == D1.name
        assert decide(OMNI)["model"] == OMNI.name
        assert arb.current_owner() == arb.CHAT
        with pytest.raises(Busy), arb.drain({arb.CHAT}):
            pytest.fail("Decision inference released the running chat")


def test_shared_omni_switches_without_replacing_the_configured_default(studio):
    from routes.inference import openai_list_models

    client = studio.client
    client.app.get("/v1/models")(openai_list_models)
    caller = AccountContext("user", "test", via_api_key = True)
    path = "/api/settings/systemone"
    saved = client.put(path, json = {"enabled_models": [OMNI.name]})
    assert saved.status_code == 200, saved.text
    listed = run_as(caller, client.get, "/v1/models?output_modalities=decisions")
    assert {
        row["id"]: row["architecture"]["input_modalities"] for row in listed.json()["data"]
    } == {
        "default": ["text", "image"],
        D1.name: ["text", "image"],
        OMNI.name: ["text", "image", "audio"],
    }

    def ask(model, **media):
        body = dict(model = model, state = "refund", questions = QUESTIONS, **media)
        return run_as(caller, client.post, "/v1/systemone", json = body)

    assert ask("default").json()["model"] == D1.name
    restricted = replace(caller, load_policy = "never")
    assert (
        run_as(
            restricted,
            client.post,
            "/v1/systemone",
            json = dict(model = "default", state = "refund", questions = QUESTIONS),
        ).status_code
        == 200
    )
    assert ask(OMNI.name, images = [PNG], audio = [AUDIO]).json()["model"] == OMNI.name
    cold = run_as(
        restricted,
        client.post,
        "/v1/systemone",
        json = dict(model = "default", state = "refund", questions = QUESTIONS),
    )
    assert cold.status_code == 503 and cold.headers["Retry-After"] == "5"
    assert ask(D1.name, audio = [AUDIO]).status_code == 400
    assert runtime.status()["loaded_model"] == OMNI.name
    assert client.put(path, json = {"enabled_models": []}).status_code == 200
    assert ask(OMNI.name).status_code == 403
    assert ask("default").json()["model"] == D1.name


@pytest.mark.parametrize("retry", [True, False])
def test_slow_load_has_a_bounded_chance_to_answer_before_switching(studio, monkeypatch, retry):
    release = threading.Event()
    load = runtime._load_checkpoint

    def delayed(checkpoint):
        assert release.wait(5)
        return load(checkpoint)

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_load_checkpoint", delayed)
        patch.setattr(runtime, "LOAD_WAIT_S", 0)
        try:
            with pytest.raises(runtime.Unavailable) as pending:
                decide(D1)
            assert pending.value.status == 503
        finally:
            release.set()
            runtime._loader.join(5)

    assert runtime.status()["loaded_model"] == D1.name
    with pytest.raises(runtime.Unavailable) as waiting:
        decide(OMNI)
    assert waiting.value.status == 503 and waiting.value.retry_after > 0
    assert runtime.status()["loaded_model"] == D1.name
    if retry:
        assert decide(D1)["model"] == D1.name
    else:
        # A disconnected caller cannot reserve the NPU indefinitely.
        monkeypatch.setattr(runtime, "_last_used", time.monotonic() - 60)
    assert decide(OMNI)["model"] == OMNI.name


def test_policy_and_switch_serialize_through_answer(studio, monkeypatch):
    monkeypatch.setattr(load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.NEVER)
    with pytest.raises(runtime.Unavailable) as error:
        decide()
    assert error.value.status == 503 and error.value.retry_after == 5
    monkeypatch.setattr(
        load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.BESIDE_ONLY
    )
    decide()
    first = runtime._agent
    started, release = threading.Event(), threading.Event()
    original = first.decide
    from core.inference.schedule import _direct_jobs

    def decisions():
        return [row for row in _direct_jobs(None) if row["kind"] == "decision"]

    def blocked(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(first, "decide", blocked)
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(decide)
        assert started.wait(5)
        two = pool.submit(decide, OMNI)
        try:
            deadline = time.monotonic() + 2
            while len(decisions()) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            jobs = decisions()
            assert [row["state"] for row in jobs] == ["running", "waiting"]
            assert all(row["resource_ids"] == ["npu"] for row in jobs)
            assert not two.done() and first.process.poll() is None
        finally:
            release.set()
        assert one.result()["model"] == D1.name
        assert two.result()["model"] == OMNI.name
    assert decisions() == []
    assert first.process.poll() is not None
    monkeypatch.setattr(load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.NEVER)
    assert decide(OMNI)["model"] == OMNI.name
    with pytest.raises(runtime.Unavailable):
        decide()
    assert runtime.status()["loaded_model"] == OMNI.name
    process = runtime._agent.process
    assert runtime.unload()
    assert process.poll() is not None


@pytest.mark.parametrize("mode,reason", [("wrong", "different model"), ("crash", "memlock")])
def test_startup_failure(studio, monkeypatch, mode, reason):
    monkeypatch.setenv("TEST_MODE", mode)
    with pytest.raises(runtime.Unavailable, match = reason):
        decide()
    assert runtime.status()["loaded_model"] is None


def test_reject_local_files_and_retire_only_on_server_errors(studio):
    questions = {
        "refund": {"type": "noul", "instructions": {"type": "audio", "path": "/etc/passwd"}}
    }
    with pytest.raises(runtime.Unavailable, match = "text instructions"):
        runtime.decide(OMNI, "", questions)
    assert not (studio.root / "started").exists()
    with pytest.raises(runtime.Unavailable) as error:
        decide(OMNI, "long")
    assert error.value.status == 422 and runtime._agent is not None
    process = runtime._agent.process
    with pytest.raises(runtime.Unavailable) as error:
        decide(OMNI, "bad")
    assert error.value.status == 503
    process.wait(timeout = 5)


def test_shutdown_reaps_a_server_still_starting(studio, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "wait")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(decide)
        deadline = time.monotonic() + 5
        while not (studio.root / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (studio.root / "started").exists()
        assert_reserved(studio)
        runtime.shutdown()
        assert not runtime._loader.is_alive()
        with pytest.raises(runtime.Unavailable):
            pending.result(timeout = 2)
    assert runtime.status()["loaded_model"] is None


def test_unsupported_or_mismatched_mode_never_loads(studio, monkeypatch):
    monkeypatch.setenv(prefs.ENV_DEVICE, "cpu")
    with pytest.raises(runtime.Unavailable, match = "NPU"):
        decide()
    assert not (studio.root / "started").exists()
    monkeypatch.setenv(prefs.ENV_DEVICE, "npu")
    assert prefs.get_device() == "npu"
    monkeypatch.delenv(prefs.ENV_DEVICE)
    change = studio.client.put("/api/settings/systemone", json = {"model": "laya-english"})
    assert change.status_code == 200
    assert change.json()["backend"] == "auto"
    assert change.json()["device"] in ("cpu", "gpu")


def test_model_env_and_saved_gpu_preference(studio, monkeypatch):
    studio.values.update(
        {prefs.DEVICE_KEY: "gpu", prefs.BACKEND_KEY: "pytorch", prefs.MODEL_KEY: "laya-english"}
    )
    monkeypatch.setenv(prefs.ENV_MODEL, D1.name)
    assert prefs.get_device() == "npu"
    assert runtime.effective_backend(D1) == ("fastflowlm", None)
    assert prefs.non_npu_device() == prefs.clef_device() == "gpu"
    monkeypatch.delenv(prefs.ENV_MODEL)
    studio.values.update(prefs.validate(model = OMNI.name, device = "npu", backend = "fastflowlm"))
    assert prefs.get_device() == "npu"
    studio.values.update(prefs.validate(model = "laya-english"))
    assert prefs.get_device() == "gpu"
    assert prefs.get_backend() == "pytorch"


def test_native_instruction_fallback_and_error_envelope(studio):
    runtime.decide(D1, "ok", {"refund": {"type": "noul"}})
    assert (
        json.loads((studio.root / "request").read_text())["questions"]["refund"]["instructions"]
        == "refund"
    )
    agent = runtime._agent
    with pytest.raises(runtime.Unavailable, match = "bad state") as error:
        decide(D1, "invalid")
    assert error.value.status == 422
    assert decide()["model"] == D1.name
    assert runtime._agent is agent


def test_unvalidated_state_and_criteria_media_never_reach_flm(studio):
    part = {"type": "audio", "path": "local.wav"}
    with pytest.raises(runtime.Unavailable, match = "Send media"):
        decide(OMNI, {"messages": [{"content": [part]}]})
    with pytest.raises(runtime.Unavailable, match = "Send media"):
        runtime.decide(OMNI, "", {"q": {"type": "choice", "criteria": {"yes": part}}})
    assert not (studio.root / "started").exists()


def assert_reserved(studio):
    with pytest.raises(npu_backend.NpuBusy):
        studio.backend.delete_checkpoint(D1.name)
    with pytest.raises(npu_backend.NpuBusy):
        studio.backend.delete("d1-2b-FLM")
    deleted, errors = studio.backend.delete_downloaded()
    assert not deleted and errors


def test_managed_pull_replay_cancel_and_storage_guards(studio, monkeypatch):
    from core.inference.flm_files import FlmDownloadCancelled

    started = threading.Event()

    def slow(files, cancel):
        yield {"event": "progress", "percent": 31}
        started.set()
        assert cancel.wait(5)
        raise FlmDownloadCancelled("cancelled")

    monkeypatch.setattr(fastflowlm, "download_files", slow)
    job = npu._start_download(studio.backend, D1.name)
    assert started.wait(3)
    assert_reserved(studio)
    assert npu._start_download(studio.backend, D1.name) is job
    assert {"model": D1.name, "percent": 31} in studio.client.get("/api/npu/downloads").json()[
        "downloads"
    ]
    with pytest.raises(npu_backend.NpuBusy), npu.downloads_held(["d1-2b-FLM"]):
        pytest.fail("must not delete")
    assert studio.client.post(f"/api/npu/models/{D1.name}/download/cancel").is_success
    assert [e["event"] for e in job.follow()] == ["progress", "cancelled"]
    assert not studio.backend._decision_users


def test_owner_can_see_and_unload_a_nondefault_npu_model(studio):
    decide(OMNI)
    path = "/api/settings/systemone"
    settings = studio.client.get(path).json()
    assert settings["model"] == D1.name
    assert settings["loaded_model"] == OMNI.name
    assert settings["loaded_backend"] == "fastflowlm"
    assert settings["loaded_device"] == "npu"
    with ThreadPoolExecutor(1) as pool, studio.backend._lock:
        # Releasing a reservation must not wait on unrelated NPU operations.
        unloaded = pool.submit(studio.client.post, path + "/unload").result(timeout = 2).json()
    assert unloaded["model"] == D1.name
    assert unloaded["loaded_model"] is None
    assert not studio.backend._decision_users


def test_chat_startup_does_not_block_decisions_or_owner_unload(studio, monkeypatch):
    # Keep first-use device detection outside the contention window.
    assert studio.client.get("/api/settings/systemone").is_success
    started, release = threading.Event(), threading.Event()

    def loading(model_id):
        started.set()
        assert release.wait(10)
        raise npu_backend.NpuError("chat cancelled")

    monkeypatch.setattr(studio.backend, "_model", loading)
    with ThreadPoolExecutor(2) as pool:
        chat = pool.submit(studio.backend.load, "chat")
        try:
            assert started.wait(2)
            request = {"model": D1.name, "state": "refund", "questions": QUESTIONS}
            busy = pool.submit(studio.client.post, "/v1/systemone", json = request).result(timeout = 2)
            assert busy.status_code == 409 and busy.headers["retry-after"] == "1"
            unload = pool.submit(studio.client.post, "/api/settings/systemone/unload")
            assert unload.result(timeout = 2).is_success
        finally:
            release.set()
        with pytest.raises(npu_backend.NpuError, match = "cancelled"):
            chat.result()


def test_chat_and_decision_residency_are_exclusive(studio, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(studio.backend, "resident", lambda: object())
        with pytest.raises(runtime.Unavailable, match = "chat") as busy:
            decide()
        assert busy.value.status == 409 and busy.value.retry_after == 1
        assert not runtime.status()["error"]
        assert not (studio.root / "started").exists()
    decide()
    assert_reserved(studio)
    with pytest.raises(npu_backend.NpuBusy, match = "decision"):
        studio.backend.load("chat")
    with pytest.raises(npu_backend.NpuBusy):
        studio.backend.loadable_model("chat")
    runtime.unload()
    assert not studio.backend._decision_users


@pytest.mark.parametrize("reason", ["explicit", "idle", "error"])
def test_retiring_server_exits_before_next_start(studio, monkeypatch, reason):
    decide()
    first = runtime._agent
    started, release = threading.Event(), threading.Event()
    close = first.close

    def slow():
        started.set()
        assert release.wait(5)
        close()

    monkeypatch.setattr(first, "close", slow)
    monkeypatch.setattr(runtime, "_last_used", 0)
    retire = {
        "explicit": runtime.unload,
        "idle": lambda: runtime._idle_unload(runtime._generation),
        "error": lambda: runtime._evict_agent(first),
    }
    with ThreadPoolExecutor(2) as pool:
        retiring = pool.submit(retire[reason])
        assert started.wait(3)
        pending = pool.submit(decide, OMNI)
        try:
            assert not pending.done() and runtime._run_lock.locked()
            assert_reserved(studio)
        finally:
            release.set()
        retiring.result()
        assert pending.result()["model"] == OMNI.name
    assert first.process.poll() is not None


@pytest.mark.parametrize("tag", [D1.name, OMNI.name])
@pytest.mark.parametrize("credential", ["managed", "inference", "keyless"])
def test_only_authorized_owner_manages_downloads(studio, monkeypatch, tag, credential):
    from auth import authentication
    from utils.account_context import OWNER

    caller = {
        "managed": AccountContext("user", "test"),
        "inference": replace(OWNER, via_api_key = True, load_policy = "never", key_id = 7),
        "keyless": replace(OWNER, via_api_key = True),
    }[credential]
    monkeypatch.setattr(
        authentication,
        "request_admitted_without_credential",
        lambda request: credential == "keyless",
    )
    job = npu._Download()
    monkeypatch.setitem(npu._downloads, tag, job)
    path = f"/api/npu/models/{tag}/download"
    # A mistaken follow would otherwise block the test on a live download.
    monkeypatch.setattr(npu, "_event_stream", lambda job: pytest.fail("unauthorized stream"))
    for method, url in [("POST", path), ("GET", path), ("POST", path + "/cancel")]:
        assert run_as(caller, studio.client.request, method, url).status_code == 403
    assert not job.cancel.is_set()


@pytest.mark.parametrize("default", [D1, OMNI])
def test_both_installed_tags_selectable_with_either_default(studio, default):
    studio.values[prefs.MODEL_KEY] = default.name
    for checkpoint in (D1, OMNI):
        assert runtime.is_cached(checkpoint)
        assert runtime.effective_backend(checkpoint) == ("fastflowlm", None)
        assert decide(checkpoint)["model"] == checkpoint.name
    assert catalog.default_checkpoint() == default


def test_server_pid_is_tracked_until_exit(studio, monkeypatch):
    events = []
    spawn = fastflowlm.spawn_on_lifetime_thread

    def tracked(fn):
        events.append("spawn")
        return spawn(fn)

    monkeypatch.setattr(fastflowlm, "spawn_on_lifetime_thread", tracked)
    monkeypatch.setattr(fastflowlm, "adopt_pid", lambda pid: events.append(("adopt", pid)))
    monkeypatch.setattr(fastflowlm, "forget_pid", lambda pid: events.append(("forget", pid)))
    decide()
    process = runtime._agent.process
    assert events == ["spawn", ("adopt", process.pid)]
    runtime.shutdown()
    assert process.poll() is not None
    assert events[-1] == ("forget", process.pid)


@pytest.mark.parametrize("npu_installed", [True, False])
def test_hub_checks_each_decision_package_offline(studio, monkeypatch, npu_installed):
    if not npu_installed:
        (fastflowlm.package(OMNI).files.folder / "model.q4nx").unlink()

    from utils import hf_cache_settings

    cache = studio.root / "hub"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(cache))
    companion = catalog.GGUF_COMPANIONS["d1-omni-2b"]
    folder = (
        cache / f"models--{companion.repo.replace('/', '--')}" / "snapshots" / companion.revision
    )
    folder.mkdir(parents = True)
    (folder / companion.model).write_bytes(b"GGUF")
    # A repo hit without the required projector must not mark the GGUF installed.
    if not npu_installed:
        (folder / companion.mmproj).write_bytes(b"GGUF")
    path = "/api/settings/systemone/catalog"
    response = studio.client.get(path)
    assert response.status_code == 200
    rows = response.json()
    variants = {(row["name"], row["backend"]): row for row in rows}
    assert len(variants) == len(rows)
    assert variants[D1.name, "fastflowlm"]["cached"]
    assert set(rows[0]) == {"name", "label", "repo", "backend", "size_bytes", "cached", "available"}
    assert {key[0] for key in variants} <= catalog.CHECKPOINTS.keys()
    assert variants[OMNI.name, "fastflowlm"]["cached"] is npu_installed
    gguf = variants["d1-omni-2b", "llama.cpp"]
    assert gguf["cached"] is not npu_installed
    assert gguf["size_bytes"] == 2_172_345_280
    assert ("clef", "llama.cpp") in variants
    assert ("clef", "pytorch") in variants
    assert not (studio.root / "started").exists()
    assert run_as(AccountContext("user", "test"), studio.client.get, path).status_code == 403


@pytest.mark.parametrize("backend", ["llama.cpp", "pytorch"])
def test_unavailable_hub_choice_never_falls_back_or_changes_settings(studio, monkeypatch, backend):
    from core.systemone import native_worker

    monkeypatch.setattr(
        native_worker, "resolve_binary", lambda: None if backend == "llama.cpp" else "/stub"
    )
    monkeypatch.setattr(
        catalog, "clef_unsupported_reason", lambda wait: "No GPU" if backend == "pytorch" else None
    )
    path = "/api/settings/systemone"
    choice = {"model": "clef-flash", "backend": backend}
    before = studio.values.copy()
    plan = studio.client.get(path + "/resolve", params = choice).json()
    assert plan["error"] and not plan["repo"] and not plan["files"] and not plan["size_bytes"]
    assert studio.client.post(path + "/validate", json = choice).status_code == 400
    assert studio.client.put(path, json = choice).status_code == 400
    assert studio.values == before


def test_hub_lists_installed_mlx_without_an_active_engine(studio, monkeypatch):
    from utils import hf_cache_settings

    from utils.models.model_config import CLEF_MARKERS

    monkeypatch.setattr(runtime, "_engine_available", lambda: False)
    cache = studio.root / "hub"
    clef = cache / "models--mlx-community--clef-omni-8bit"
    (clef / "refs").mkdir(parents = True)
    (clef / "refs" / "main").write_text("a" * 40)
    snapshot = clef / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    for file in (*CLEF_MARKERS, "model.safetensors"):
        (snapshot / file).touch()
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(cache))
    for name in ("decider-2b", "d1-omni-2b"):
        companion = catalog.MLX_COMPANIONS[name]
        for repo in runtime._mlx_repos(companion):
            folder = cache / f"models--{repo.repo.replace('/', '--')}" / "snapshots" / repo.revision
            for file in repo.files:
                (folder / file).parent.mkdir(parents = True, exist_ok = True)
                (folder / file).touch()
    rows = studio.client.get("/api/settings/systemone/catalog").json()
    mlx = {r["name"]: r for r in rows if r["backend"] == "mlx"}
    for name in ("clef-omni", "decider-2b", "d1-omni-2b"):
        assert mlx[name]["cached"] and not mlx[name]["available"]
