# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi.responses import JSONResponse, Response

from .mcp_harness import (
    JPEG,
    LOCAL,
    PNG,
    PNG_URL,
    REMOTE,
    TEST_TOKEN,
    WAV,
    WAV_INPUT,
    b64,
    bodies,
    call_to,
    call_with_progress,
    data_url,
    fake_studio,
    route_studio,
    run_tool,
    slow,
)

LLM = "unsloth/Llama-3.2-1B-Instruct-GGUF"
COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": LLM,
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Paris."}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
}

EMBEDDINGS = {
    "object": "list",
    "model": "nomic-embed-text-v1.5",
    "data": [
        {"object": "embedding", "index": 1, "embedding": [0.0, 1.0, 0.5]},
        {"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.25]},
    ],
}

DECISION = {
    "model": "laya-multilingual",
    "answers": {
        "urgent": {"type": "noul", "noul": 0.9},
        "topic": {
            "type": "choice",
            "choice": "billing",
            "confidence": 0.8,
            "probabilities": {"billing": 0.8, "bug": 0.2},
        },
        "tone": {
            "type": "score",
            "score": 2.0,
            "confidence": 0.7,
            "legend": {"0": "calm", "1": {"text": "angry"}},
            "probabilities": {"1": 0.3, "2": 0.7},
        },
    },
    "usage": {"input_tokens": 40, "output_tokens": 0},
}

PAYLOADS = {
    ("POST", "/v1/chat/completions"): COMPLETION,
    ("POST", "/v1/embeddings"): EMBEDDINGS,
    ("POST", "/v1/systemone"): DECISION,
}
QUESTIONS = {
    "urgent": {"type": "noul", "instructions": "Does this need a reply within the hour?"},
    "topic": {"type": "choice", "criteria": {"billing": "Money", "bug": "Defect"}},
    "tone": {"type": "score", "criteria": ["calm", "angry"]},
}
CHAT = ("POST", "/v1/chat/completions")
URGENT = {"urgent": QUESTIONS["urgent"]}


def _chat(
    monkeypatch,
    args,
    reply = None,
):
    routes = PAYLOADS if reply is None else {**PAYLOADS, CHAT: reply}
    return run_tool(monkeypatch, routes, "chat", args)


def test_a_prompt_becomes_one_user_turn(monkeypatch):
    result, studio = _chat(
        monkeypatch, {"prompt": "Capital of France?", "system": "Be brief.", "max_tokens": 16}
    )
    out = result["structuredContent"]
    assert out == {
        "text": "Paris.",
        "model": LLM,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
        "note": None,
        "cancel_id": out["cancel_id"],
    }
    run_tool(monkeypatch, studio, "chat", {"prompt": "b"})
    body, second = bodies(studio, "/v1/chat/completions")
    assert out["cancel_id"] == body["cancel_id"] != second["cancel_id"]
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Capital of France?"},
    ]
    assert body["stream"] is False
    assert body["model"] == "default"
    assert body["max_tokens"] == 16
    assert "temperature" not in body
    assert body["cancel_id"].startswith("mcp-") and len(body["cancel_id"]) > 20


def test_chat_never_runs_server_side_tools_whatever_the_launcher_says(monkeypatch):
    from state import tool_policy

    # `unsloth studio run` default on, plus a CLI --enable-tools override on top.
    monkeypatch.setattr(tool_policy, "_tool_policy_default", True)
    monkeypatch.setattr(tool_policy, "_tool_policy", True)
    seen = []

    def reply(request, body):
        seen.append((tool_policy.get_tool_policy(), tool_policy.get_tool_policy_default()))
        return COMPLETION

    _result, studio = _chat(monkeypatch, {"prompt": "hi"}, reply = reply)
    assert seen == [(False, False)]
    assert bodies(studio, "/v1/chat/completions")[0]["enable_tools"] is False
    assert tool_policy.get_tool_policy() is True


def test_a_caller_chosen_cancel_id_is_sent_so_another_call_can_stop_the_reply(monkeypatch):
    result, studio = _chat(monkeypatch, {"prompt": "a", "cancel_id": "agent-run-0001"})
    assert bodies(studio, "/v1/chat/completions")[0]["cancel_id"] == "agent-run-0001"
    assert result["structuredContent"]["cancel_id"] == "agent-run-0001"
    for bad in ("short", "has space in it", "x" * 65):
        refused, studio = _chat(monkeypatch, {"prompt": "a", "cancel_id": bad})
        assert refused["isError"] is True
        assert bodies(studio, "/v1/chat/completions") == []


def test_messages_are_sent_as_given(monkeypatch):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Capital of France?"},
    ]
    _result, studio = _chat(monkeypatch, {"messages": messages, "temperature": 0.2, "model": LLM})
    (body,) = bodies(studio, "/v1/chat/completions")
    assert body["messages"] == messages
    assert body["temperature"] == 0.2
    assert body["model"] == LLM


def test_chat_images_ride_the_last_user_turn(monkeypatch):
    gallery = {
        ("GET", "/api/inference/images/gallery/img-1/file"): Response(PNG, media_type = "image/png")
    }
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "What is in these?"},
    ]
    images = [{"data_url": data_url(JPEG, "image/jpeg")}, {"gallery_id": "img-1"}]
    result, studio = run_tool(
        monkeypatch, {**PAYLOADS, **gallery}, "chat", {"messages": messages, "images": images}
    )
    assert result["isError"] is False
    (body,) = bodies(studio, "/v1/chat/completions")
    assert body["messages"][0] == {"role": "user", "content": "Hi"}
    assert body["messages"][2]["content"] == [
        {"type": "text", "text": "What is in these?"},
        {"type": "image_url", "image_url": {"url": data_url(JPEG, "image/jpeg")}},
        {"type": "image_url", "image_url": {"url": data_url(PNG, "image/png")}},
    ]
    assert call_to(studio, "/api/inference/images/gallery/img-1/file")[2]["authorization"] == (
        "Bearer sk-unsloth-test"
    )


def test_a_different_answering_model_is_noted(monkeypatch):
    result, _studio = _chat(monkeypatch, {"prompt": "hi", "model": "unsloth/Qwen3-0.6B"})
    note = result["structuredContent"]["note"]
    assert LLM in note and "unsloth/Qwen3-0.6B" in note

    pinned = {**COMPLETION, "model": f"{LLM}:Q4_K_M"}
    result, _studio = _chat(monkeypatch, {"prompt": "hi", "model": LLM}, pinned)
    assert result["structuredContent"]["note"] is None


@pytest.mark.parametrize(
    "content,finish_reason,noted",
    [("", "length", True), ("", "stop", False), ("Edit /etc/hosts as root.", "stop", False)],
)
def test_an_empty_reply_cut_off_by_the_budget_says_so(monkeypatch, content, finish_reason, noted):
    reply = {
        **COMPLETION,
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
    }
    result, _studio = _chat(monkeypatch, {"prompt": "hi", "max_tokens": 300}, reply)
    out = result["structuredContent"]
    assert out["text"] == content
    assert ("raise max_tokens" in out["note"]) if noted else out["note"] is None


def _cut_off(content):
    return {**COMPLETION, "choices": [{"message": {"content": content}, "finish_reason": "length"}]}


def test_a_reply_cut_off_mid_text_says_to_raise_max_tokens(monkeypatch):
    result, _studio = _chat(monkeypatch, {"prompt": "hi", "max_tokens": 8}, _cut_off("Paris is"))
    assert result["structuredContent"]["note"] == (
        "The reply was cut off at max_tokens; raise max_tokens for the rest."
    )


def test_a_different_model_and_a_cut_off_reply_are_both_noted(monkeypatch):
    args = {"prompt": "hi", "model": "unsloth/Qwen3-0.6B"}
    result, _studio = _chat(monkeypatch, args, _cut_off("Paris is"))
    note = result["structuredContent"]["note"]
    assert note.startswith(f"{LLM} answered; unsloth/Qwen3-0.6B is not the model")
    assert note.endswith(". The reply was cut off at max_tokens; raise max_tokens for the rest.")


def test_thinking_controls_and_response_format_reach_the_route(monkeypatch):
    schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}
    args = {
        "prompt": "hi",
        "enable_thinking": False,
        "reasoning_effort": "low",
        "response_format": schema,
    }
    _result, studio = _chat(monkeypatch, args)
    run_tool(monkeypatch, studio, "chat", {"prompt": "hi"})
    sent, plain = bodies(studio, "/v1/chat/completions")
    assert (sent["enable_thinking"], sent["reasoning_effort"]) == (False, "low")
    assert sent["response_format"] == schema
    assert not {"enable_thinking", "reasoning_effort", "response_format"} & set(plain)
    refused, studio = _chat(monkeypatch, {"prompt": "hi", "reasoning_effort": "extreme"})
    assert refused["isError"] is True and bodies(studio, "/v1/chat/completions") == []


def test_a_slow_reply_sends_a_heartbeat(monkeypatch):
    from studio_mcp import progress as progress_module

    monkeypatch.setattr(progress_module, "HEARTBEAT_S", 0.05)
    studio = fake_studio({**PAYLOADS, CHAT: slow(COMPLETION, 0.3)})
    progress, result = call_with_progress(monkeypatch, studio, "chat", {"prompt": "hi"})
    assert result["structuredContent"]["text"] == "Paris."
    assert len(progress) >= 2
    values = [p["progress"] for p in progress]
    assert values == sorted(set(values))
    assert all(p["message"].startswith("Waiting for the reply") for p in progress)


# Tool -> the properties it listed before the heartbeat; ctx never shows.
SCHEMA_BEFORE = {
    "generate_audio": set(
        "workflow model text language instructions reference source emotion target"
        " reference_text source_text mode lyrics instrumental duration_s variations edit convert"
        " speed seed max_tokens cancel_id return_media preview_px options upload_urls".split()
    ),
    "transcribe": {
        "audio",
        "language",
        "translate",
        "timestamps",
        "speakers",
        "expected_text",
        "model",
    },
    "chat": set(
        "messages prompt system images max_tokens temperature enable_thinking reasoning_effort"
        " response_format model cancel_id".split()
    ),
}


def test_the_heartbeat_keeps_ctx_out_of_the_schemas():
    from mcp_server import create_studio_mcp
    tools = {tool.name: tool for tool in asyncio.run(create_studio_mcp().list_tools())}
    for name, expected in SCHEMA_BEFORE.items():
        assert set(tools[name].parameters["properties"]) == expected, name


@pytest.mark.parametrize("model", [None, "bge-m3"])
def test_embed_returns_vectors_in_input_order(monkeypatch, model):
    args = {"texts": ["first", "second"], **({"model": model} if model else {})}
    result, studio = run_tool(monkeypatch, PAYLOADS, "embed", args)
    assert result["structuredContent"] == {
        "model": "nomic-embed-text-v1.5",
        "dimensions": 3,
        "embeddings": [[1.0, 0.0, 0.25], [0.0, 1.0, 0.5]],
        "matches": None,
        "service_tier": None,
    }
    assert bodies(studio, "/v1/embeddings") == [
        {"input": args["texts"], **({"model": model} if model else {})}
    ]


# The 2048-text limit is accepted; fewer vectors than texts is an error.
@pytest.mark.parametrize("rows,texts", [(2048, 2048), (1, 2)])
def test_embed_accepts_the_limit_and_refuses_a_short_answer(monkeypatch, rows, texts):
    answer = {"model": "m", "data": [{"index": i, "embedding": [0.5]} for i in range(rows)]}
    result, _studio = run_tool(
        monkeypatch, {("POST", "/v1/embeddings"): answer}, "embed", {"texts": ["x"] * texts}
    )
    if rows < texts:
        assert result["isError"] is True
    else:
        assert result["structuredContent"]["dimensions"] == 1
        assert len(result["structuredContent"]["embeddings"]) == texts


def _query_answer(vectors):
    return {
        "model": "m",
        "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
    }


def test_embed_with_a_query_ranks_the_texts(monkeypatch):
    # Row 0 is the query; a zero vector scores 0.0 and ties fall back to input order.
    vectors = [[1.0, 0.0], [0.0, 1.0], [3.0, 4.0], [1.0, 0.0], [0.0, 0.0], [0.0, 2.0]]
    texts = ["north", "slant", "east", "nothing", "north again"]
    args = {"texts": texts, "query": "east?", "top_k": 4}
    result, studio = run_tool(
        monkeypatch, {("POST", "/v1/embeddings"): _query_answer(vectors)}, "embed", args
    )
    out = result["structuredContent"]
    assert bodies(studio, "/v1/embeddings") == [{"input": ["east?", *texts]}]
    assert out["embeddings"] is None and out["dimensions"] == 2
    assert out["matches"] == [
        {"index": 2, "score": 1.0, "text": "east"},
        {"index": 1, "score": 0.6, "text": "slant"},
        {"index": 0, "score": 0.0, "text": "north"},
        {"index": 3, "score": 0.0, "text": "nothing"},
    ]


def test_embed_with_a_query_keeps_ten_by_default(monkeypatch):
    vectors = [[1.0]] * 13
    result, _studio = run_tool(
        monkeypatch,
        {("POST", "/v1/embeddings"): _query_answer(vectors)},
        "embed",
        {"texts": [f"t{i}" for i in range(12)], "query": "q"},
    )
    assert [m["index"] for m in result["structuredContent"]["matches"]] == list(range(10))


@pytest.mark.parametrize(
    "args,message",
    [
        ({"texts": ["a"], "top_k": 3}, "top_k needs query."),
        ({"texts": ["a"] * 2048, "query": "q"}, "With query, texts may hold at most 2047."),
    ],
)
def test_embed_refuses_top_k_alone_and_a_query_over_the_limit(monkeypatch, args, message):
    result, studio = run_tool(monkeypatch, PAYLOADS, "embed", args)
    assert result["isError"] is True
    assert message in result["content"][0]["text"]
    assert bodies(studio, "/v1/embeddings") == []


def _decide(
    monkeypatch,
    args,
    answer = None,
):
    routes = PAYLOADS if answer is None else {**PAYLOADS, ("POST", "/v1/systemone"): answer}
    return run_tool(monkeypatch, routes, "system_one", args)


def test_system_one_sends_the_default_model_and_maps_every_answer_type(monkeypatch):
    answer = JSONResponse(DECISION, headers = {"x-typesafe-request-id": "req-1"})
    args = {"state": "Customer: I was charged twice!", "questions": QUESTIONS}
    result, studio = _decide(monkeypatch, args, answer)
    blank = dict.fromkeys(["noul", "choice", "score", "confidence", "probabilities", "legend"])
    assert result["structuredContent"] == {
        "model": "laya-multilingual",
        "request_id": "req-1",
        "answers": {
            "urgent": {**blank, "type": "noul", "noul": 0.9},
            "topic": {**blank, **DECISION["answers"]["topic"]},
            "tone": {
                **blank,
                **DECISION["answers"]["tone"],
                "legend": {"0": "calm", "1": '{"text": "angry"}'},
            },
        },
    }
    (body,) = bodies(studio, "/v1/systemone")
    assert body == {
        "state": "Customer: I was charged twice!",
        "model": "default",
        "questions": QUESTIONS,
    }


def test_a_detail_error_type_message_is_used(monkeypatch):
    unknown = JSONResponse(
        {"detail": {"error_type": "api_usage_error", "message": "Unknown model: nope"}},
        status_code = 400,
    )
    args = {"state": "x", "questions": URGENT, "model": "nope"}
    result, studio = _decide(monkeypatch, args, unknown)
    assert result["content"][0]["text"] == "Unknown model: nope (HTTP 400)"
    assert bodies(studio, "/v1/systemone")[0]["model"] == "nope"


def test_system_one_sends_json_state_and_png_or_jpeg_images(monkeypatch):
    images = [PNG_URL, {"data_url": data_url(JPEG, "image/jpeg")}]
    args = {"state": {"ticket": 7}, "questions": URGENT, "images": images}
    result, studio = _decide(monkeypatch, args)
    assert result["isError"] is False
    (body,) = bodies(studio, "/v1/systemone")
    assert body["state"] == {"ticket": 7}
    assert body["images"] == [data_url(PNG, "image/png"), data_url(JPEG, "image/jpeg")]


def _embed(
    monkeypatch,
    args,
    headers = None,
):
    answer = JSONResponse(EMBEDDINGS, headers = headers)
    routes = {("POST", "/v1/embeddings"): answer}
    return run_tool(monkeypatch, routes, "embed", {"texts": ["a", "b"], **args})


@pytest.mark.parametrize("extra", [{}, {"texts": ["b"], "query": "a"}])
def test_embed_sends_the_tier_and_reports_the_one_applied(monkeypatch, extra):
    args = {"service_tier": "priority", "max_queue_ms": 1500, **extra}
    result, studio = _embed(monkeypatch, args, {"X-Unsloth-Service-Tier": "default"})
    (body,) = bodies(studio, "/v1/embeddings")
    assert body == {"input": ["a", "b"], "service_tier": "priority", "max_queue_ms": 1500}
    assert result["structuredContent"]["service_tier"] == "default"


def test_embed_ignores_a_tier_it_does_not_know(monkeypatch):
    result, _studio = _embed(monkeypatch, {}, {"X-Unsloth-Service-Tier": "/srv/secret"})
    assert result["structuredContent"]["service_tier"] is None


@pytest.mark.parametrize("args", [{"service_tier": "turbo"}, {"max_queue_ms": 0}])
def test_embed_refuses_a_bad_tier_or_limit_before_any_request(monkeypatch, args):
    result, studio = _embed(monkeypatch, args)
    assert result["isError"] is True and studio.state.calls == []


def test_embed_treats_a_blank_tier_as_unset(monkeypatch):
    _result, studio = _embed(monkeypatch, {"service_tier": ""})
    assert bodies(studio, "/v1/embeddings") == [{"input": ["a", "b"]}]


def test_an_expired_queue_wait_says_when_to_retry(monkeypatch):
    expired = JSONResponse(
        {"detail": "Queue wait expired. Retry later."}, 503, headers = {"Retry-After": "5"}
    )
    result, _studio = run_tool(
        monkeypatch,
        {("POST", "/v1/embeddings"): expired},
        "embed",
        {"texts": ["a"], "max_queue_ms": 1},
    )
    assert result["isError"] is True
    assert "Queue wait expired" in result["content"][0]["text"]
    assert "Retry after 5 s." in result["content"][0]["text"]


HEAR = {"state": "x", "questions": URGENT}


@pytest.mark.parametrize(
    "data,mime",
    [
        (WAV, "audio/wav"),
        (b"ID3\x04" + b"\x00" * 16, "audio/mpeg"),
        (b"\xff\xfb\x90\x00", "audio/mpeg"),
        (b"\xff\xf1\x50\x80", "audio/aac"),
        (b"fLaC\x00\x00", "audio/flac"),
        (b"OggS\x00\x02", "audio/ogg"),
        (b"\x00\x00\x00\x20ftypM4A ", "audio/mp4"),
        (b"\x1aE\xdf\xa3\x01", "audio/webm"),
    ],
)
def test_system_one_types_audio_by_its_content(monkeypatch, data, mime):
    # The name says otherwise.
    audio = [{"data_base64": b64(data), "filename": "clip.txt"}]
    result, studio = _decide(monkeypatch, {**HEAR, "audio": audio})
    assert result["isError"] is False
    (body,) = bodies(studio, "/v1/systemone")
    assert body["audio"] == [data_url(data, mime)]
    assert "images" not in body


@pytest.mark.parametrize(
    "source,path",
    [
        ({"input_id": "in-1"}, "/v1/audio/inputs/in-1/file"),
        ({"clip_id": "clip-1"}, "/v1/audio/gallery/clip-1/file"),
        ({"voice_id": "voice-1"}, "/v1/audio/voices/voice-1/file"),
    ],
)
def test_system_one_reads_studio_audio_as_the_caller(monkeypatch, source, path):
    routes = {**PAYLOADS, ("GET", path): Response(WAV, media_type = "audio/wav")}
    args = {**HEAR, "audio": [source], "images": [PNG_URL]}
    result, studio = run_tool(monkeypatch, routes, "system_one", args, **REMOTE)
    assert result["isError"] is False
    assert call_to(studio, path)[2]["authorization"] == f"Bearer {TEST_TOKEN}"
    (body,) = bodies(studio, "/v1/systemone")
    assert body["audio"] == [data_url(WAV, "audio/wav")]
    assert body["images"] == [data_url(PNG, "image/png")]


def test_system_one_reports_audio_the_caller_cannot_read(monkeypatch):
    gone = JSONResponse({"detail": "Audio not found."}, status_code = 404)
    routes = {**PAYLOADS, ("GET", "/v1/audio/gallery/other/file"): gone}
    args = {**HEAR, "audio": [{"clip_id": "other"}]}
    result, studio = run_tool(monkeypatch, routes, "system_one", args)
    # The Decision API hint belongs to its own 404, not to a missing clip.
    assert result["content"][0]["text"] == "Audio not found. (HTTP 404)"
    assert bodies(studio, "/v1/systemone") == []


@pytest.mark.parametrize(
    "audio,message",
    [
        ([{"video_id": "v1"}], "does not take video_id"),
        (
            [{"data_base64": b64(b"#EXTM3U\nfile:///etc/passwd"), "filename": "a.wav"}],
            "must be WAV",
        ),
        ([{"data_base64": b64(PNG), "filename": "a.wav"}], "must be WAV"),
        ([{"data_base64": "@@@", "filename": "a.wav"}], "not valid base64"),
        ([WAV_INPUT] * 9, None),
        ([{"clip_id": "../etc"}], None),
    ],
)
def test_system_one_refuses_unsafe_audio_before_any_request(monkeypatch, audio, message):
    result, studio = _decide(monkeypatch, {**HEAR, "audio": audio})
    assert result["isError"] is True and studio.state.calls == []
    assert message is None or message in result["content"][0]["text"]


def test_system_one_reads_an_audio_path_only_for_a_local_agent(monkeypatch, tmp_path):
    clip = tmp_path / "a.wav"
    clip.write_bytes(WAV)
    args = {**HEAR, "audio": [{"path": str(clip)}]}
    result, studio = run_tool(monkeypatch, PAYLOADS, "system_one", args, **LOCAL)
    assert result["isError"] is False
    assert bodies(studio, "/v1/systemone")[0]["audio"] == [data_url(WAV, "audio/wav")]
    result, studio = run_tool(monkeypatch, PAYLOADS, "system_one", args, **REMOTE)
    assert result["isError"] is True and studio.state.calls == []


@pytest.mark.parametrize("clips", [1, 2])
def test_system_one_caps_the_audio_total(monkeypatch, tmp_path, clips):
    from studio_mcp.tools import text

    monkeypatch.setattr(text, "MAX_DECISION_AUDIO_BYTES", 90)
    clip = tmp_path / "a.wav"
    clip.write_bytes(WAV)  # 76 bytes
    args = {**HEAR, "audio": [{"path": str(clip)}] * clips}
    result, studio = run_tool(monkeypatch, PAYLOADS, "system_one", args, **LOCAL)
    assert result["isError"] is (clips == 2)
    if clips == 2:
        assert "together are larger" in result["content"][0]["text"] and studio.state.calls == []


def test_the_audio_limits_match_the_route():
    from routes import systemone
    from studio_mcp.tools import text

    assert text.MAX_DECISION_AUDIO == systemone.MAX_AUDIO
    assert text.MAX_DECISION_AUDIO_BYTES == systemone.MAX_AUDIO_BYTES


def test_the_real_route_hands_the_audio_to_d1_omni(monkeypatch):
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    heard = []

    def decide(checkpoint, state, questions, images, audio):
        heard.append((checkpoint.name, images, audio))
        return {"model": checkpoint.name, "answers": {}, "usage": {}, "truncated": False}

    omni = catalog.CHECKPOINTS["d1-omni:2b"]
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(systemone, "_requested_model", lambda model, request: omni)
    monkeypatch.setattr(laya_runtime, "input_modalities", lambda _c: ["text", "image", "audio"])
    monkeypatch.setattr(laya_runtime, "decide", decide)
    args = {**HEAR, "model": "d1-omni:2b", "audio": [WAV_INPUT]}
    result, _studio = run_tool(
        monkeypatch, route_studio(systemone.router, "/v1"), "system_one", args
    )
    assert result["isError"] is False, result
    assert heard == [("d1-omni:2b", None, [data_url(WAV, "audio/wav")])]


def test_system_one_help_names_the_models_for_each_input():
    from mcp_server import create_studio_mcp

    tools = {tool.name: tool for tool in asyncio.run(create_studio_mcp().list_tools())}
    help_text = tools["system_one"].description
    assert "need a Clef model" not in help_text and "<<" not in help_text
    for name in ("d1-omni:2b", "OpenJev", "Clef Omni", 'list_models(kind="decision")'):
        assert name in help_text
    assert tools["system_one"].parameters["properties"]["audio"]["maxItems"] == 8
