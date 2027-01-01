# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``studio.inference`` from the routes that run models: counted once, never with request content."""

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import studio_telemetry
from auth.authentication import get_current_subject
from core.inference import (
    external_provider,
    grounded_sam,
    image_tagging,
    inference_telemetry,
    llama_admission,
)
from core.inference.api_monitor import ApiMonitor
from core.systemone import laya_runtime
from routes import inference, systemone

from . import (
    test_custom_provider_request_usage as provider,
    test_gguf_stream_slot_release_ordering as ordering,
    test_grounded_sam as segmenting,
    test_image_tagging as tagging,
    test_managed_engine_completions as managed,
    test_openai_images_generations_route as imaging,
    test_systemone as deciding,
)
from .llama_backend_double import FakeLlamaCppBackend
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401
from .telemetry_harness import recording

SECRET = "walrus-4471"
OPERATION = "studio.inference"

tag_client, tagger = tagging.client, tagging.provision
segment_client, segment_models = segmenting.client, segmenting.models
provision = segmenting.provision  # segment_models asks for it by this name
managed_engine = managed.engine
decision_runtime, decision_client = deciding.runtime, deciding.client


@pytest.fixture
def seen(monkeypatch):
    with recording(monkeypatch) as recorded:
        yield recorded
        assert SECRET not in recorded.exported_text()


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    llama_admission.reset_llama_admission_queues()
    monitor = ApiMonitor(max_entries = 8)
    monkeypatch.setattr(inference, "api_monitor", monitor)
    yield monitor
    llama_admission.reset_llama_admission_queues()


def ended(seen, **expected):
    """The attributes of the only operation, which also has exactly one duration."""
    attributes = dict(seen.one(OPERATION).attributes)
    for name, value in expected.items():
        key = "error.type" if name == "error" else f"studio.{name}"
        assert attributes.get(key) == value, (name, attributes)
    assert seen.total("studio.inference.duration") == 1
    return attributes


class Llama(FakeLlamaCppBackend):
    base_url = "http://llama.test"
    _gpu_offload_active = True

    def __init__(self, *events):
        self.events = events

    def generate_chat_completion(
        self,
        cancel_event = None,
        **kwargs,
    ):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            if event == "STOP":
                cancel_event.set()
                continue
            yield event


USAGE = {
    "type": "metadata",
    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    "timings": {"prompt_n": 7, "predicted_n": 3},
    "finish_reason": "stop",
}


def chat_client(monkeypatch, backend):
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference, "_effective_enable_tools", lambda payload: False)
    app = FastAPI()
    app.include_router(inference.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: SECRET
    return TestClient(app, raise_server_exceptions = False)


def chat(
    client,
    stream,
    path = "chat/completions",
    **body,
):
    body = body or {"messages": [{"role": "user", "content": SECRET}]}
    return client.post(f"/v1/{path}", json = {"model": SECRET, "stream": stream, **body})


@pytest.mark.parametrize("stream", [True, False])
def test_chat_reports_tokens_engine_and_first_token(monkeypatch, seen, stream):
    client = chat_client(monkeypatch, Llama(SECRET, USAGE))
    reply = chat(client, stream)
    assert reply.status_code == 200 and SECRET in reply.text
    attributes = ended(seen, kind = "chat", engine = "llama_cpp", device = "gpu", outcome = "ok")
    assert seen.total("studio.inference.tokens", kind = "chat", direction = "input") == 7
    assert seen.total("studio.inference.tokens", kind = "chat", direction = "output") == 3
    # A reply sent in one piece has no first token, so none is invented.
    assert seen.total("studio.inference.ttft") == int(stream)
    assert ("studio.inference.ttft" in attributes) == stream


def test_a_stream_is_the_same_with_telemetry_on_and_off(monkeypatch):
    def frames():
        text = chat(chat_client(monkeypatch, Llama("a", "ab", USAGE)), True).text
        chunks = [json.loads(x[6:]) for x in text.split("\n\n") if x.startswith("data: {")]
        assert text.rstrip().endswith("data: [DONE]")
        return [chunk["choices"] for chunk in chunks]

    off = frames()
    with recording(monkeypatch):
        assert frames() == off


@pytest.mark.parametrize("stream", [True, False])
def test_a_failed_chat_is_an_error_without_its_message(monkeypatch, seen, stream):
    client = chat_client(monkeypatch, Llama("a", RuntimeError(SECRET)))
    chat(client, stream)
    ended(seen, kind = "chat", outcome = "error", error = "internal")
    assert seen.total("studio.inference.tokens") == 0


def test_a_lost_engine_and_a_slow_one_are_told_apart(monkeypatch, seen):
    for error in (httpx.ReadTimeout(SECRET), httpx.ConnectError(SECRET)):
        chat(chat_client(monkeypatch, Llama("a", error)), True)
    found = [s.attributes for s in seen.named(OPERATION)]
    assert [a["studio.outcome"] for a in found] == ["timeout", "error"]
    assert [a["error.type"] for a in found] == ["timeout", "connection"]


def test_a_stopped_chat_is_cancelled(monkeypatch, seen):
    chat(chat_client(monkeypatch, Llama("a", "STOP", "ab", USAGE)), True)
    attributes = ended(seen, kind = "chat", outcome = "cancelled")
    assert "error.type" not in attributes


def test_a_client_that_leaves_mid_stream_is_cancelled(monkeypatch, seen):
    left = threading.Event()

    class Endless(Llama):
        def generate_chat_completion(
            self,
            cancel_event = None,
            **kwargs,
        ):
            text = ""
            try:
                while not cancel_event.wait(0.01):
                    text += "a"
                    yield text
            finally:
                left.set()

    app = chat_client(monkeypatch, Endless()).app
    body = json.dumps({"messages": [{"role": "user", "content": SECRET}], "stream": True}).encode()
    scope = ordering._scope(app, body) | {
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
    }

    async def leave():
        streaming, asked = asyncio.Event(), []

        async def receive():
            if not asked:
                asked.append(True)
                return {"type": "http.request", "body": body, "more_body": False}
            await streaming.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b'"content":"a' in message.get("body", b"").replace(b": ", b":"):
                streaming.set()

        await asyncio.wait_for(app(scope, receive, send), 60)

    asyncio.run(leave())
    assert left.wait(10)
    ended(seen, kind = "chat", engine = "llama_cpp", outcome = "cancelled")
    assert seen.total("studio.inference.ttft") == 1


@pytest.mark.parametrize("status", [200, 429])
def test_chat_through_a_connection(monkeypatch, seen, status):
    def answer(request):
        if status != 200:
            return httpx.Response(status, json = {"error": {"message": SECRET}})
        return httpx.Response(
            200, content = provider._INCEPTION_SSE, headers = {"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(
        external_provider,
        "_http_client",
        httpx.AsyncClient(transport = httpx.MockTransport(answer)),
    )
    chat(
        chat_client(monkeypatch, Llama()),
        True,
        messages = [{"role": "user", "content": SECRET}],
        provider_type = "openrouter",
        provider_base_url = "https://openrouter.ai/api/v1",
        external_model = SECRET,
    )
    connection = {"kind": "chat", "engine": "external", "device": "remote"}
    if status != 200:
        ended(seen, **connection, outcome = "rejected", error = "queue_full")
        return
    ended(seen, **connection, outcome = "ok")
    assert seen.total("studio.inference.tokens", direction = "input") == 9
    assert seen.total("studio.inference.tokens", direction = "output") == 28
    assert seen.total("studio.inference.ttft") == 1


@pytest.mark.parametrize("stream", [True, False])
def test_a_chat_too_long_for_the_model_is_rejected(monkeypatch, seen, stream):
    from core.inference.context_refusal import ContextBudgetExceeded
    chat(chat_client(monkeypatch, Llama(ContextBudgetExceeded(9000, 4096))), stream)
    ended(seen, kind = "chat", outcome = "rejected", error = "invalid_request")


@pytest.mark.parametrize("path", ["responses", "messages"])
def test_a_wrapper_over_chat_counts_one_inference(monkeypatch, seen, path):
    client = chat_client(monkeypatch, Llama("hi", USAGE))
    body = (
        {"input": SECRET}
        if path == "responses"
        else {"messages": [{"role": "user", "content": SECRET}], "max_tokens": 8}
    )
    assert chat(client, False, path, **body).status_code == 200
    ended(seen, kind = "chat", engine = "llama_cpp", device = "gpu", outcome = "ok")
    assert seen.total("studio.inference.tokens", direction = "output") == 3


@pytest.mark.parametrize("stream", [True, False])
def test_managed_engine_completions(monkeypatch, seen, managed_engine, stream):
    managed._call({"prompt": SECRET, "stream": stream})
    ended(seen, kind = "chat", engine = "vllm", device = "gpu", outcome = "ok")
    assert seen.total("studio.inference.tokens", direction = "input") == 4


def test_a_managed_engine_refusal_keeps_its_status(seen, managed_engine):
    with pytest.raises(HTTPException):
        managed._call({"prompt": "bad"})
    ended(seen, engine = "vllm", outcome = "rejected", error = "invalid_request")


def legacy_stream(monkeypatch, *chunks):
    def generate(**kwargs):
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    backend = SimpleNamespace(
        active_model_name = SECRET,
        models = {SECRET: {"is_mlx": True}},
        generate_chat_response = generate,
        reset_generation_state = lambda *a: None,
    )
    monkeypatch.setattr(inference, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    unloaded = SimpleNamespace(is_loaded = False)
    client = chat_client(monkeypatch, unloaded)
    messages = [{"role": "user", "content": SECRET}]
    return client.post("/v1/generate/stream", json = {"messages": messages}).text


def test_legacy_stream(monkeypatch, seen):
    assert "[DONE]" in legacy_stream(monkeypatch, "", "a", "ab")
    ended(seen, kind = "chat", engine = "mlx", device = "gpu", outcome = "ok")
    assert seen.total("studio.inference.ttft") == 1


def test_legacy_stream_failure(monkeypatch, seen):
    assert "error" in legacy_stream(monkeypatch, RuntimeError(SECRET))
    ended(seen, kind = "chat", outcome = "error", error = "internal")
    assert seen.total("studio.inference.ttft") == 0


# The monitor, for what the routes cannot reach reliably.


def start(monitor, **kwargs):
    request = {"endpoint": "/v1/x", "method": "POST", "model": SECRET, "prompt": SECRET}
    return monitor.start(**request, inference = {"kind": "chat"}, **kwargs)


def test_the_monitor_ends_a_request_once(fresh, seen):
    entry = start(fresh)
    fresh.append_reply(entry, SECRET)
    fresh.finish(entry, "cancelled")
    fresh.finish(entry)
    fresh.fail(entry, SECRET, 500)
    ended(seen, outcome = "cancelled")
    assert seen.total("studio.inference.ttft") == 1


def test_a_tool_card_is_not_a_first_token(fresh, seen):
    entry = start(fresh)
    fresh.mark_first_token(entry, decoded = False)
    fresh.finish(entry)
    assert seen.total("studio.inference.ttft") == 0


def test_a_reply_cut_short_uses_the_engines_count_or_none(fresh, seen):
    counted, unknown = start(fresh), start(fresh)
    fresh.set_perf(counted, predicted_n = 5)
    fresh.append_reply(unknown, "many words that are not a token count")
    for entry in (counted, unknown):
        fresh.finish(entry, "cancelled")
    assert seen.total("studio.inference.tokens", direction = "output") == 5


def test_rows_that_are_not_inference_are_not_measured(fresh, seen):
    fresh.fail(fresh.start(endpoint = "/v1/x", method = "POST", model = "m", prompt = ""), "refused")
    fresh.fail_open(fresh.record_lifecycle(event = "load", model = "m", running = True), "failed")
    assert not seen.spans


@pytest.mark.parametrize(
    ("error", "outcome", "kind"),
    [
        (llama_admission.LlamaAdmissionQueueFull("x"), "rejected", "queue_full"),
        (llama_admission.LlamaAdmissionTimeout("x"), "timeout", "timeout"),
        (llama_admission.LlamaAdmissionCancelled("x"), "cancelled", None),
        (HTTPException(499), "cancelled", None),
        (HTTPException(529), "rejected", "queue_full"),
        (HTTPException(503), "rejected", "unavailable"),
        (httpx.PoolTimeout("x"), "timeout", "timeout"),
        (404, "rejected", "not_found"),
        (502, "error", "server_error"),
    ],
)
def test_outcomes(error, outcome, kind):
    found = inference_telemetry.normalized(error)
    assert studio_telemetry.signals.classify(found) == (outcome, kind)


def test_a_status_does_not_hide_its_cause():
    def behind(status, cause):
        try:
            try:
                raise cause
            except Exception:
                raise HTTPException(status)
        except HTTPException as exc:
            return studio_telemetry.signals.classify(inference_telemetry.normalized(exc))[0]

    assert behind(502, httpx.ReadTimeout("x")) == "timeout"
    assert behind(409, llama_admission.LlamaAdmissionCancelled("x")) == "cancelled"
    # A client error stays one, whatever was being handled.
    assert behind(400, httpx.ReadTimeout("x")) == "rejected"


# Embeddings


def embed(client, monkeypatch, result):
    async def turn(request, run, admission):
        if isinstance(result, Exception):
            raise result
        return result

    async def no_switch(request, *args, **kwargs):
        return await request.json()

    from core.rag import config, embeddings

    monkeypatch.setattr(inference, "_should_validate_before_switch", lambda: False)
    monkeypatch.setattr(inference, "_auto_switch_from_request_body", no_switch)
    monkeypatch.setattr(config, "effective_embedding_model", lambda: "unsloth/bge-small-en-v1.5")
    monkeypatch.setattr(embeddings, "uses_gpu_for_request", lambda model: False)
    monkeypatch.setattr(inference, "_run_non_gpu_embedding", turn)
    return client.post("/v1/embeddings", json = {"input": SECRET})


@pytest.mark.parametrize(
    ("result", "outcome", "error"),
    [
        (([[1.0, 0.0]], "sentence-transformers:x", 9, 512), "ok", None),
        (RuntimeError(SECRET), "error", "internal"),
        (HTTPException(499), "cancelled", None),
        (HTTPException(429), "rejected", "queue_full"),
    ],
)
def test_embeddings(monkeypatch, seen, result, outcome, error):
    client = chat_client(monkeypatch, SimpleNamespace(is_loaded = False, context_length = None))
    embed(client, monkeypatch, result)
    ended(seen, kind = "embedding", outcome = outcome, error = error)
    tokens = seen.total("studio.inference.tokens", kind = "embedding", direction = "input")
    assert tokens == (9 if outcome == "ok" else 0)
    assert seen.total("studio.inference.ttft") == 0


# Decisions


def test_decisions_mcp_traces_the_tool_and_its_inference(seen, decision_runtime):
    result = deciding._mcp_decide({"state": SECRET, "questions": deciding.QUESTIONS})
    assert not result.is_error
    tool = seen.one("studio.mcp.tool")
    assert tool.attributes["studio.tool"] == "decide"
    assert seen.one(OPERATION).parent.span_id == tool.context.span_id
    ended(seen, kind = "decision", outcome = "ok")


def test_decisions_mcp_records_a_refusal(seen, decision_runtime):
    assert deciding._mcp_decide({"state": SECRET, "questions": {}}).is_error
    assert seen.one("studio.mcp.tool").attributes["studio.outcome"] == "rejected"


def test_decisions(seen, decision_runtime, decision_client):
    assert deciding._post(decision_client, state = SECRET).status_code == 200
    ended(seen, kind = "decision", engine = "laya", outcome = "ok")
    assert seen.total("studio.inference.tokens", kind = "decision", direction = "input") == 42
    assert seen.total("studio.inference.tokens", direction = "output") == 0


def test_a_busy_decision_model_is_rejected(monkeypatch, seen, decision_runtime, decision_client):
    def busy(*args):
        raise laya_runtime.Unavailable(529, "overloaded", SECRET)

    monkeypatch.setattr(laya_runtime, "decide", busy)
    assert deciding._post(decision_client).status_code == 529
    ended(seen, kind = "decision", outcome = "rejected", error = "queue_full")


def test_decision_engines():
    from core.systemone import catalog

    def engine(layout, backend):
        return systemone._decision_engine(SimpleNamespace(layout = layout), backend)

    assert engine("fastflowlm", catalog.FASTFLOWLM) == {"engine": "fastflowlm", "device": "npu"}
    assert engine("clef", None) == {"engine": "clef"}
    assert engine("clef", laya_runtime.MLX)["engine"] == "mlx"


# Image analysis


def test_tagging(seen, tag_client, tagger):
    body = {"model": tagging.MODEL, "image": tagging.image_url()}
    assert tag_client.post(tagging.POST, json = body).status_code == 200
    ended(seen, kind = "tagging", engine = "onnx", device = "cpu", outcome = "ok")
    assert "black_hair" not in seen.exported_text()


def test_a_failed_tagger(monkeypatch, seen, tag_client, tagger):
    def broken(*args):
        raise HTTPException(503, SECRET)

    monkeypatch.setattr(image_tagging, "predict", broken)
    body = {"model": tagging.MODEL, "image": tagging.image_url()}
    assert tag_client.post(tagging.POST, json = body).status_code == 503
    ended(seen, kind = "tagging", outcome = "rejected", error = "unavailable")


def test_segmentation(seen, segment_client, segment_models):
    assert segment_client.post(segmenting.POST, json = segmenting.body()).status_code == 200
    ended(seen, kind = "segmentation", engine = "transformers", device = "cpu", outcome = "ok")


def test_a_client_that_leaves_cancels_segmentation(
    monkeypatch, seen, segment_client, segment_models
):
    def left(body, cancellation):
        cancellation.cancel()
        cancellation.check()

    monkeypatch.setattr(grounded_sam, "predict", left)
    assert segment_client.post(segmenting.POST, json = segmenting.body()).status_code == 499
    ended(seen, kind = "segmentation", outcome = "cancelled")


# Images and audio


def image_client(monkeypatch, **backend):
    backend = imaging._FakeBackend(**backend)
    monkeypatch.setattr(imaging.diffusion_module, "get_diffusion_backend", lambda: backend)
    client, _, save = imaging._make_client(backend)
    monkeypatch.setattr(imaging.gallery_module, "save", save)
    return client


def test_image_generation(monkeypatch, seen):
    client = image_client(monkeypatch)
    reply = imaging._post(client, {"prompt": SECRET, "size": "256x256", "n": 2})
    assert reply.status_code == 200
    ended(seen, kind = "image", engine = "diffusers", device = "cpu", outcome = "ok")


def test_a_stopped_image_is_cancelled(monkeypatch, seen):
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG

    client = image_client(monkeypatch, generate_error = RuntimeError(DIFFUSION_CANCELLED_MSG))
    imaging._post(client, {"prompt": SECRET, "size": "256x256"})
    ended(seen, kind = "image", outcome = "cancelled")


class Recogniser:
    device, loaded_model = "cuda", None

    def __init__(self, error = None):
        self.error = error

    def transcribe(self, *args, **kwargs):
        if self.error:
            raise self.error
        return {"text": SECRET, "model": "small"}


@pytest.mark.parametrize("fails", [False, True])
def test_transcription(monkeypatch, seen, fails):
    from core.inference.stt_sidecar import SttTranscriptionCancelledError

    sidecar = Recogniser(SttTranscriptionCancelledError(SECRET) if fails else None)
    monkeypatch.setattr(inference, "_stt_sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(inference, "_stt_lifecycle", lambda: (lambda *a, **k: None, None))
    monkeypatch.setattr(inference, "_resolve_serving_stt_engine", lambda engine: "gguf")
    monkeypatch.setattr(inference, "_prepare_runtime_fallback_checkpoint", lambda *a: None)
    run = inference._transcribe_audio_result(b"RIFF", "small", None, True)
    if fails:
        with pytest.raises(HTTPException):
            asyncio.run(run)
    else:
        assert asyncio.run(run)["text"] == SECRET
    ended(
        seen,
        kind = "audio",
        engine = "whisper_cpp",
        outcome = "cancelled" if fails else "ok",
        **({} if fails else {"device": "gpu"}),
    )


def test_nothing_is_recorded_or_looked_up_while_off(monkeypatch, fresh):
    def unexpected():
        raise AssertionError("the engine was looked up")

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising = False)
    assert not studio_telemetry.enabled()
    monkeypatch.setattr(inference, "_resident_npu_model", unexpected)
    assert inference._serving_engine() == {}
    entry = start(fresh)
    fresh.append_reply(entry, "a")
    fresh.finish(entry)
    with inference_telemetry.measured("image") as operation:
        inference_telemetry.describe(engine = "diffusers")
        inference_telemetry.record_usage({"input_tokens": 3})
    assert operation is studio_telemetry.runtime.OFF
