# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextvars
import gzip
import http.server
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

# requirements/studio.txt installs the SDK from 3.10 on, so a missing one there is a failure.
if sys.version_info < (3, 10):
    pytest.skip("the OpenTelemetry SDK needs Python 3.10", allow_module_level = True)

import studio_telemetry as telemetry
from studio_telemetry import runtime, sdk, signals
from studio_telemetry.http import TRUST_INCOMING, TelemetryMiddleware, route_template
from telemetry_harness import recording

BACKEND = Path(__file__).resolve().parents[1]
SECRET = "s3cret-/Users/alice/model.gguf"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in list(os.environ):
        if name.startswith("OTEL_") or name == TRUST_INCOMING:
            monkeypatch.delenv(name)
    yield
    assert not telemetry.enabled(), "a test left telemetry on"


def _export_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("Otel")]


OFF = {
    "missing": {},
    "blank": {sdk.ENDPOINT: "   "},
    "no scheme": {sdk.ENDPOINT: "collector:4318"},
    "other scheme": {sdk.ENDPOINT: "ftp://collector:4318"},
    "no host": {sdk.ENDPOINT: "http://"},
    "bad port": {sdk.ENDPOINT: "http://collector:notaport"},
    "query": {sdk.ENDPOINT: "http://collector:4318?key=1"},
    "space": {sdk.ENDPOINT: "http://collector :4318"},
    "signal endpoints alone": {
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:9/v1/traces",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "http://127.0.0.1:9/v1/metrics",
    },
    "service variables alone": {
        "OTEL_SERVICE_NAME": "unsloth-trial-studio",
        "OTEL_RESOURCE_ATTRIBUTES": "service.version=abc",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
    },
    "disabled": {sdk.ENDPOINT: "http://127.0.0.1:9", "OTEL_SDK_DISABLED": "TRUE"},
    "grpc": {sdk.ENDPOINT: "http://127.0.0.1:9", "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"},
}


@pytest.mark.parametrize("env", OFF.values(), ids = OFF)
def test_stays_off_without_a_valid_collector_url(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    before = _export_threads()
    built = []
    assert telemetry.startup("1", build = lambda *args: built.append(args)) is False
    assert not built and _export_threads() == before
    with telemetry.operation("studio.inference", kind = "chat") as op:
        op.measure("studio.inference.ttft", 1)
        assert telemetry.inject({}) == {}
    job = telemetry.queued("gpu", kind = "chat")
    job.blocked("running")
    job.granted()
    job.finish()
    telemetry.count("studio.model.lifecycle", event = "load")
    assert telemetry.capture() is None and telemetry.log_fields() == {}


def test_off_never_imports_opentelemetry():
    """Also the worker case: a worker imports the helpers and the logger but never calls startup."""
    code = (
        "import sys, studio_telemetry as t, loggers.config\n"
        "from studio_telemetry.http import TelemetryMiddleware\n"
        "assert t.startup('1') is False\n"
        "with t.operation('studio.inference', kind='chat'): t.queued('gpu', kind='chat').finish()\n"
        "print([m for m in sys.modules if m.startswith('opentelemetry')])\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd = BACKEND, env = env, capture_output = True, text = True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("[]")


def test_tool_programs_do_not_inherit_the_collector(monkeypatch, tmp_path):
    from core.inference import tools

    monkeypatch.setenv(sdk.ENDPOINT, "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-key=abc")
    for build in (tools._build_bypass_env, tools._build_safe_env):
        assert not [name for name in build(str(tmp_path)) if name.startswith("OTEL_EXPORTER_")]


def test_a_malformed_url_is_not_logged(monkeypatch, capsys):
    monkeypatch.setenv(sdk.ENDPOINT, "http://user:hunter2@host:bad")
    assert sdk.collector() is None
    assert "hunter2" not in "".join(capsys.readouterr())


class _Collector(http.server.BaseHTTPRequestHandler):
    """An OTLP/HTTP collector on loopback. ``server.answer`` picks the status and headers."""

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        if self.headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.got.append((self.path, headers, body))
        status, headers = self.server.answer
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def collector():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    server.got, server.answer = [], (200, {})
    server.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def test_configured_export_reaches_only_the_base_url(monkeypatch, collector):
    from opentelemetry import metrics, trace
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    monkeypatch.setenv(sdk.ENDPOINT, collector.url + "/")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:9/elsewhere")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-key=abc")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "unsloth-trial-studio")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.version=0123abc")
    providers = trace._TRACER_PROVIDER, metrics._internal._METER_PROVIDER
    assert telemetry.startup("9.9")
    # A second lifespan shares the first one's exporters.
    threads = _export_threads()
    assert telemetry.startup("9.9") and _export_threads() == threads
    with telemetry.operation("studio.inference", kind = "chat", engine = "llama_cpp"):
        assert telemetry.log_fields()["service.version"] == "0123abc"
    telemetry.shutdown()
    assert telemetry.enabled()
    telemetry.shutdown()
    assert not telemetry.enabled()
    assert (trace._TRACER_PROVIDER, metrics._internal._METER_PROVIDER) == providers

    got = {path: (headers, body) for path, headers, body in collector.got}
    assert set(got) == {"/v1/traces", "/v1/metrics"}
    assert all(
        headers["content-type"] == "application/x-protobuf" and headers["x-key"] == "abc"
        for headers, _ in got.values()
    )
    traces = ExportTraceServiceRequest.FromString(got["/v1/traces"][1])
    (resource,) = traces.resource_spans
    attributes = {a.key: a.value.string_value for a in resource.resource.attributes}
    assert attributes["service.name"] == "unsloth-trial-studio"
    assert attributes["service.version"] == "0123abc"
    assert set(attributes) == {
        "service.name",
        "service.version",
        "telemetry.sdk.language",
        "telemetry.sdk.name",
    }
    assert [s.name for s in resource.scope_spans[0].spans] == ["studio.inference"]
    measured = ExportMetricsServiceRequest.FromString(got["/v1/metrics"][1])
    names = [
        m.name
        for r in measured.resource_metrics
        for scope in r.scope_metrics
        for m in scope.metrics
    ]
    assert "studio.inference.duration" in names


def test_a_redirect_is_not_followed(monkeypatch, collector):
    """The collector key must not travel to another origin."""
    failures = []
    monkeypatch.setattr(
        sdk.logger, "warning", lambda message, **fields: failures.append(fields.get("signal"))
    )
    monkeypatch.setenv(sdk.ENDPOINT, collector.url)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-key=abc")
    collector.answer = (307, {"location": collector.url + "/stolen"})
    assert telemetry.startup()
    with telemetry.operation("studio.inference", kind = "chat"):
        pass
    telemetry.shutdown()
    assert {path for path, _, _ in collector.got} == {"/v1/traces", "/v1/metrics"}
    assert sorted(failures) == ["metrics", "traces"]


def test_a_dead_collector_never_blocks_work_or_shutdown(monkeypatch, capfd):
    import socket

    # Accepts connections and never answers.
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setenv(sdk.ENDPOINT, f"http://user:hunter2@127.0.0.1:{silent.getsockname()[1]}")
        monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "10")
        assert telemetry.startup()
        started = time.monotonic()
        for _ in range(5000):  # More than the span queue holds.
            with telemetry.operation("studio.inference", kind = "chat"):
                pass
        assert time.monotonic() - started < 5
        started = time.monotonic()
        telemetry.shutdown(timeout = 0.3)
        assert time.monotonic() - started < 2
    assert "hunter2" not in "".join(capfd.readouterr())


def test_an_outage_is_logged_once_and_counted(monkeypatch):
    lines = []
    monkeypatch.setattr(
        sdk,
        "logger",
        type(
            "Log",
            (),
            {
                "warning": lambda self, text, **kw: lines.append((text, kw)),
                "info": lambda self, text, **kw: lines.append((text, kw)),
            },
        )(),
    )

    class Exporter:
        fail = True

        def export(self, batch):
            if self.fail:
                raise RuntimeError(SECRET)
            return type("Result", (), {"name": "SUCCESS"})

    with recording(monkeypatch) as seen:
        lines.clear()
        exporter = Exporter()
        watched = sdk._Watched(exporter, "traces")
        for fail in (True, True, False, False):
            exporter.fail = fail
            watched.export([])
        assert [text for text, _ in lines] == [
            "Telemetry export is failing.",
            "Telemetry export recovered.",
        ]
        assert seen.total("studio.telemetry.export.failures", signal = "traces") == 2
    assert SECRET not in repr(lines)


def test_a_broken_sdk_leaves_studio_running(monkeypatch):
    monkeypatch.setenv(sdk.ENDPOINT, "http://127.0.0.1:9")

    def build(*args):
        raise ImportError("no exporter installed")

    assert telemetry.startup(build = build) is False


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "needs fork")
def test_a_forked_child_does_not_export(monkeypatch, collector):
    monkeypatch.setenv(sdk.ENDPOINT, collector.url)
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "50")
    code = (
        "import os, time, studio_telemetry as t\n"
        "assert t.startup()\n"
        "t.count('studio.model.lifecycle', event='load')\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    import threading\n"
        "    ok = not t.enabled() and not any('Metric' in x.name for x in threading.enumerate())\n"
        "    os._exit(0 if ok else 3)\n"
        "assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0\n"
        "t.shutdown()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd = BACKEND, capture_output = True, text = True)
    assert done.returncode == 0, done.stderr


def test_operation_reports_outcome_and_measurements(monkeypatch):
    with recording(monkeypatch) as seen:
        with telemetry.operation("studio.inference", kind = "image-tagging", device = "npu") as op:
            op.set(engine = "onnx")
            op.measure("studio.inference.tokens", 7, direction = "output")
        for error in (ValueError(SECRET), TimeoutError(SECRET), asyncio.CancelledError()):
            with pytest.raises(type(error)):
                with telemetry.operation("studio.inference", kind = "chat"):
                    raise error
        ok, failed, expired, cancelled = seen.named("studio.inference")
        assert dict(ok.attributes) == {
            "studio.kind": "tagging",
            "studio.device": "npu",
            "studio.engine": "onnx",
            "studio.outcome": "ok",
            "studio.inference.tokens.output": 7,
        }
        assert failed.attributes["error.type"] == "internal" and not failed.status.is_ok
        assert failed.status.description is None and not failed.events
        assert expired.attributes["studio.outcome"] == "timeout"
        assert cancelled.attributes["studio.outcome"] == "cancelled" and cancelled.status.is_unset
        assert seen.total("studio.inference.duration", kind = "chat") == 3
        assert seen.total("studio.inference.tokens", engine = "onnx", direction = "output") == 7
        assert SECRET not in seen.exported_text()


def test_undeclared_dimensions_and_values_stay_inside(monkeypatch):
    monkeypatch.setitem(signals.VALUES, "tool", set())
    with recording(monkeypatch) as seen:
        with telemetry.operation("studio.inference", kind = SECRET, model = SECRET, engine = ["x"]):
            telemetry.count("studio.model.lifecycle", event = "load", reason = SECRET, path = SECRET)
        telemetry.register_values("tool", ["good_tool", "bad/tool " + SECRET, "x" * 100])
        with pytest.raises(ValueError):
            telemetry.register_values("kind", ["anything"])
        with telemetry.operation("studio.mcp.tool", tool = "good_tool"):
            pass
        assert seen.one("studio.inference").attributes["studio.kind"] == "other"
        assert seen.one("studio.mcp.tool").attributes["studio.tool"] == "good_tool"
        assert seen.total("studio.model.lifecycle", reason = "other") == 1
        assert SECRET not in seen.exported_text()


def test_finish_counts_once_and_context_crosses_threads(monkeypatch):
    with recording(monkeypatch) as seen:
        op = telemetry.start("studio.inference", kind = "chat")
        with op.attached():
            kept = telemetry.capture()
            headers = telemetry.inject({})

        def work():
            with telemetry.attached(kept), telemetry.operation("studio.model.evict", kind = "chat"):
                pass
            op.finish()

        # A fresh context, as a thread that Studio did not hand anything to.
        thread = threading.Thread(target = contextvars.Context().run, args = (work,))
        thread.start()
        thread.join()
        op.finish(ValueError())
        parent, child = seen.one("studio.inference"), seen.one("studio.model.evict")
        assert child.parent.span_id == parent.context.span_id
        assert headers["traceparent"].split("-")[2] == f"{parent.context.span_id:016x}"
        assert seen.total("studio.inference.duration") == 1


def test_third_party_code_cannot_see_the_current_trace(monkeypatch):
    """FastMCP and the MCP SDK put OpenTelemetry's global context into requests to users' servers."""
    from opentelemetry import propagate, trace
    with recording(monkeypatch), telemetry.operation("studio.inference", kind = "chat"):
        carrier = {}
        propagate.inject(carrier)
        assert carrier == {} and not trace.get_current_span().get_span_context().is_valid


def test_job_reports_wait_contention_and_gauges(monkeypatch):
    with recording(monkeypatch) as seen:
        dims = {"queue": "gpu", "kind": "chat", "device": "gpu"}
        job = telemetry.queued("gpu", kind = "chat", device = "gpu", tier = "flex")
        assert seen.total("studio.queue.waiting", **dims) == 1
        job.blocked("running")
        job.blocked("running")
        job.granted(final = False)
        assert seen.total("studio.queue.active", **dims) == 1
        job.returned("chat_active")
        assert seen.total("studio.queue.active", **dims) == 0
        job.granted()
        with job.attached(), telemetry.operation("studio.model.load", kind = "chat"):
            pass
        job.finish()
        job.finish(ValueError())
        assert seen.total("studio.queue.waiting") == seen.total("studio.queue.active") == 0
        assert seen.total("studio.queue.contention", reason = "running") == 1
        assert seen.total("studio.queue.contention", reason = "chat_active") == 1
        assert seen.total("studio.queue.wait.duration", outcome = "ok", tier = "flex") == 1
        assert seen.total("studio.job.duration", outcome = "ok") == 1
        outer = seen.one("studio.job")
        for name in ("studio.queue.wait", "studio.model.load"):
            assert seen.one(name).parent.span_id == outer.context.span_id

        expired = telemetry.queued("gpu", kind = "chat", device = "gpu")
        expired.expect("timeout")
        expired.finish(RuntimeError(SECRET))
        assert seen.total("studio.queue.wait.duration", outcome = "timeout") == 1
        assert seen.total("studio.job.duration") == 1, "work that never ran has no run time"
        assert seen.total("studio.queue.waiting") == 0


def _app():
    from fastapi import APIRouter, FastAPI, HTTPException
    from starlette.responses import StreamingResponse

    app, router = FastAPI(), APIRouter()

    @router.get("/items/{item}")
    def item(item):
        with telemetry.operation("studio.inference", kind = "chat"):
            return item

    @router.get("/fail/{item}")
    def fail(item):
        raise HTTPException(503, SECRET)

    @router.get("/boom/{item}")
    def boom(item):
        raise RuntimeError(SECRET)

    @router.get("/stream")
    def stream():
        def body():
            yield b"a"
            time.sleep(0.05)
            yield b"b"

        return StreamingResponse(body())

    app.include_router(router, prefix = "/api/v1")
    app.include_router(router, prefix = "/v1")

    @app.get("/api/health")
    def health():
        return {}

    app.add_middleware(TelemetryMiddleware)
    return app


def test_http_spans_hold_the_template_and_nothing_else(monkeypatch):
    from starlette.testclient import TestClient
    client = TestClient(_app(), raise_server_exceptions = False)
    with recording(monkeypatch) as seen:
        client.get("/v1/items/secret-id?token=hunter2", headers = {"authorization": "Bearer hunter2"})
        client.get("/api/v1/items/secret-id")
        client.get("/v1/fail/secret-id")
        client.get("/v1/boom/secret-id")
        client.get("/secret-id")
        client.get("/mcp/secret-id")
        client.get("/v1/stream")
        client.request("BREW", "/v1/items/secret-id")
        client.get("/api/health")
        http = {s.name: s for s in seen.spans if s.name != "studio.inference"}
        assert set(http) == {
            "GET /v1/items/{item}",
            "GET /api/v1/items/{item}",
            "GET /v1/fail/{item}",
            "GET /v1/boom/{item}",
            "GET unmatched",
            "GET /mcp",
            "GET /v1/stream",
            "_OTHER /v1/items/{item}",
        }
        assert dict(http["GET /v1/items/{item}"].attributes) == {
            "http.request.method": "GET",
            "http.route": "/v1/items/{item}",
            "http.response.status_code": 200,
        }
        assert http["GET /v1/fail/{item}"].attributes["error.type"] == "503"
        assert http["GET /v1/boom/{item}"].attributes["error.type"] == "internal"
        streamed = http["GET /v1/stream"]
        assert streamed.end_time - streamed.start_time >= 40_000_000
        inner = seen.named("studio.inference")[0]
        assert inner.parent.span_id == http["GET /v1/items/{item}"].context.span_id
        # Polls keep their metrics.
        assert any(
            a["http.route"] == "/api/health" for a, _ in seen.points("http.server.request.duration")
        )
        assert sum(v for _, v in seen.points("http.server.active_requests")) == 0
        text = seen.exported_text()
        for private in ("secret-id", "hunter2", SECRET, "testserver"):
            assert private not in text


@pytest.mark.parametrize("trust", ["", "1"])
def test_incoming_trace_is_continued_only_when_trusted(monkeypatch, trust):
    from starlette.testclient import TestClient

    monkeypatch.setenv(TRUST_INCOMING, trust)
    client = TestClient(_app())
    with recording(monkeypatch) as seen:
        headers = {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01", "tracestate": "x=hunter2"}
        client.get("/v1/items/1", headers = headers)
        client.get("/v1/stream", headers = {"traceparent": "00-bad"})
        span = seen.one("GET /v1/items/{item}")
        assert (f"{span.context.trace_id:032x}" == "a" * 32) is (trust == "1")
        assert not span.context.trace_state
        assert seen.one("GET /v1/stream").parent is None


def test_http_is_untouched_while_off():
    calls = []

    async def app(scope, receive, send):
        calls.append((scope, receive, send))

    scope = {"type": "http", "method": "GET", "path": "/"}
    asyncio.run(TelemetryMiddleware(app)(scope, "receive", "send"))
    assert calls == [({"type": "http", "method": "GET", "path": "/"}, "receive", "send")]


def test_every_studio_route_has_a_safe_template():
    """An unknown route object must fall back to a word, never to the path."""
    assert route_template({"path": "/v1/private", "route": object()}) == "unresolved"
    assert route_template({"path": "/v1/private"}) == "unmatched"


def test_log_lines_join_their_trace(monkeypatch, capsys):
    import structlog
    from loggers.config import LogConfig

    saved = structlog.get_config()
    try:
        LogConfig.setup_logging(env = "production", quiet_progress_bars = False)
        log = structlog.get_logger("telemetry-test")
        log.info("before")
        with recording(monkeypatch, version = "sha1") as seen:
            capsys.readouterr()
            with telemetry.operation("studio.inference", kind = "chat"):
                log.info("inside", path = "/local/only")
            log.info("outside")
            lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
            span = seen.one("studio.inference")
            assert lines[0]["trace_id"] == f"{span.context.trace_id:032x}"
            assert lines[0]["span_id"] == f"{span.context.span_id:016x}"
            assert [line["service.version"] for line in lines] == ["sha1", "sha1"]
            assert "trace_id" not in lines[1]
            assert "/local/only" not in seen.exported_text(), "logs are not exported"
        capsys.readouterr()
        log.info("after")
        after = json.loads(capsys.readouterr().out)
        assert after["event"] == "after"
        assert not {"trace_id", "span_id", "service.version"} & set(after)
    finally:
        structlog.configure(**saved)


def test_catalogue_is_consistent():
    for _, _, dims in signals.METRICS.values():
        assert all(d in signals.VALUES or d.startswith("http.") for d in dims)
    assert set(signals.OPERATIONS.values()) <= set(signals.METRICS)
    for dimension, names in signals.ALIASES.items():
        assert set(names.values()) <= signals.VALUES[dimension]
    assert runtime._active is None
