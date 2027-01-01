# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Third-party usage analytics stay off in Studio and the CLI, also when an OTLP collector is set."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from core.inference import managed_engine, wsl_host
from core.inference.engine_adapters import ADAPTERS
from utils.usage_analytics import USAGE_ANALYTICS_OFF, default_usage_analytics_off

_BACKEND = Path(__file__).resolve().parents[1]
_REPO = _BACKEND.parents[1]
_OPT_OUTS = (*USAGE_ANALYTICS_OFF, "DISABLE_TELEMETRY", "DO_NOT_TRACK")


def test_unset_and_blank_become_off():
    env = {"HF_HUB_DISABLE_TELEMETRY": "  ", "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otel.example"}
    default_usage_analytics_off(env)
    assert env == {**USAGE_ANALYTICS_OFF, "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otel.example"}


def test_an_explicit_choice_is_kept():
    env = {"HF_HUB_DISABLE_TELEMETRY": "0", "VLLM_NO_USAGE_STATS": "0"}
    default_usage_analytics_off(env)
    assert env == {"HF_HUB_DISABLE_TELEMETRY": "0", "VLLM_NO_USAGE_STATS": "0"}


@pytest.fixture
def hub():
    requests = []

    class Hub(BaseHTTPRequestHandler):
        def _answer(self):
            requests.append((self.path, self.headers.get("User-Agent", "")))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_HEAD = do_POST = _answer

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()


_ENTRY_POINTS = {
    # `uvicorn main:app`, without run.py.
    "main": "import main",
    # What run_server does before it imports main.
    "run": "import run; from utils.paths.storage_roots import setup_cache_env; setup_cache_env()",
    # unsloth train / inference / chat / export.
    "cli": (
        f"sys.path.insert(0, {str(_REPO)!r}); "
        "from unsloth_cli._inference import ensure_studio_backend_path; ensure_studio_backend_path()"
    ),
}

_SCRIPT = """
import multiprocessing, sys

def send(where):
    from huggingface_hub.utils import build_hf_headers, get_session, send_telemetry
    from huggingface_hub import constants
    from huggingface_hub.utils import _telemetry
    send_telemetry(where)
    _telemetry._TELEMETRY_QUEUE.join()
    # An ordinary Hub request still goes out.
    get_session().get(constants.ENDPOINT + "/functional/" + where, headers = build_hf_headers())

if __name__ == "__main__":
    {entry}
    send("parent")
    worker = multiprocessing.get_context("spawn").Process(target = send, args = ("worker",))
    worker.start()
    worker.join(120)
    sys.exit(worker.exitcode)
"""


def _requests_from(tmp_path, hub, entry, **extra):
    endpoint, requests = hub
    env = {k: v for k, v in os.environ.items() if k not in _OPT_OUTS}
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN"):
        env.pop(name, None)
    env.update(
        HOME = str(tmp_path),
        USERPROFILE = str(tmp_path),
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        HF_HOME = str(tmp_path / "hf"),
        HF_ENDPOINT = endpoint,
        NO_PROXY = "127.0.0.1",
        PYTHONPATH = str(_BACKEND),
        # A configured collector must not turn vendor analytics on. Discard port: nothing listens.
        OTEL_EXPORTER_OTLP_ENDPOINT = "http://127.0.0.1:9",
        **extra,
    )
    script = tmp_path / "entry.py"
    script.write_text(
        textwrap.dedent(_SCRIPT).replace("{entry}", _ENTRY_POINTS[entry]), encoding = "utf-8"
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    functional = [path for path, _ in requests if path.startswith("/functional/")]
    assert functional == ["/functional/parent", "/functional/worker"]
    return [path for path, _ in requests if path.startswith("/api/telemetry")], requests


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_studio_processes_and_their_workers_send_no_hub_telemetry(tmp_path, hub, entry):
    telemetry, requests = _requests_from(tmp_path, hub, entry)
    assert telemetry == []
    assert not [path for path, _ in requests if "agent-harnesses" in path]
    assert not [agent for path, agent in requests if "/functional/" in path and "torch/" in agent]


def test_an_explicit_opt_in_still_sends(tmp_path, hub):
    """Also proves that the harness above would see a telemetry request."""
    telemetry, _ = _requests_from(tmp_path, hub, "cli", HF_HUB_DISABLE_TELEMETRY = "0")
    assert telemetry == ["/api/telemetry/parent", "/api/telemetry/worker"]


@pytest.mark.parametrize("gpus", [1, 2])
def test_managed_vllm_reports_no_usage(gpus):
    assert ADAPTERS["vllm"].environment(gpus)["VLLM_NO_USAGE_STATS"] == "1"


@pytest.mark.parametrize("chosen, expected", [(None, "1"), ("0", "0")])
def test_the_wsl_guest_gets_the_opt_outs(monkeypatch, chosen, expected):
    monkeypatch.setattr(wsl_host, "guest", lambda *args, **kwargs: "")
    monkeypatch.setattr(wsl_host, "to_guest_path", str)
    monkeypatch.setattr(wsl_host, "guest_gpu_indices", lambda ids: list(ids))
    monkeypatch.setattr(wsl_host, "guest_command", lambda argv, **kwargs: (argv, {}))
    monkeypatch.setattr(managed_engine, "gpu_memory_fraction", lambda *args: 0.8)
    monkeypatch.setattr(managed_engine, "_token_file_token", lambda *args, **kwargs: None)
    engine = managed_engine.ManagedEngine("vllm")
    monkeypatch.setattr(engine, "_cache_key", lambda *args: "key")
    env = {} if chosen is None else {"HF_HUB_DISABLE_TELEMETRY": chosen}
    argv, _ = engine._wsl_command(
        {"path": "/opt/env"}, env, [0], None, False, "org/model", None, 12345
    )
    assert f"HF_HUB_DISABLE_TELEMETRY={expected}" in argv
    assert "VLLM_NO_USAGE_STATS=1" in argv
