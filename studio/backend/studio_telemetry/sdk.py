# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Starts and stops the exporters, in the server process only."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional
from urllib.parse import urlsplit

import structlog

from . import runtime, signals

logger = structlog.get_logger(__name__)

ENDPOINT = "OTEL_EXPORTER_OTLP_ENDPOINT"
# Collectors refuse larger requests, 2 MiB in the strictest case known. A span here is about 1 KiB.
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_BATCH = 256
# A dead collector may hold up a server stop for this long and no longer.
SHUTDOWN_S = 3

_lock = threading.Lock()
_users = 0


def collector(environ = None) -> Optional[str]:
    """The base URL to export to, or None. Nothing else turns telemetry on."""
    environ = os.environ if environ is None else environ
    if environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        return None
    raw = environ.get(ENDPOINT, "").strip()
    if not raw:
        return None
    try:
        url = urlsplit(raw)
        valid = (
            url.scheme in ("http", "https")
            and url.hostname
            and url.port != 0
            and not (url.query or url.fragment)
            and raw.isprintable()
            and " " not in raw
        )
    except ValueError:
        valid = False
    if not valid:
        # The value may hold a credential, so it stays out of the log.
        logger.warning("Telemetry is off: %s is not an HTTP(S) base URL.", ENDPOINT)
        return None
    protocol = environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "").strip() or "http/protobuf"
    if protocol != "http/protobuf":
        logger.warning("Telemetry is off: OTEL_EXPORTER_OTLP_PROTOCOL must be http/protobuf.")
        return None
    return raw.rstrip("/")


def _resource(version):
    """Only what the deployment set. The SDK's host and process detectors can export paths."""
    from opentelemetry.sdk.resources import OTELResourceDetector, Resource

    found = dict(OTELResourceDetector().detect().attributes)
    return Resource(
        {
            "service.name": signals.SERVICE_NAME,
            **found,
            "service.version": found.get("service.version") or version or "unknown",
            "telemetry.sdk.language": "python",
            "telemetry.sdk.name": "opentelemetry",
        }
    )


class _Watched:
    """Counts failed exports and logs an outage once, without the URL or the error text."""

    def __init__(self, exporter, signal):
        self._exporter = exporter
        self._signal = signal
        self._failing = False

    def __getattr__(self, name):
        return getattr(self._exporter, name)

    def export(self, *args, **kwargs):
        try:
            result = self._exporter.export(*args, **kwargs)
            failed = result.name != "SUCCESS"
        except Exception:  # noqa: BLE001 -- an exporter bug must not end its thread
            result, failed = None, True
        if failed:
            runtime.count("studio.telemetry.export.failures", signal = self._signal)
        if failed != self._failing:
            self._failing = failed
            if failed:
                logger.warning("Telemetry export is failing.", signal = self._signal)
            else:
                logger.info("Telemetry export recovered.", signal = self._signal)
        return result

    def shutdown(self, *args, **kwargs):
        return self._exporter.shutdown(*args, **kwargs)


def _quiet_sdk_logs():
    """The SDK repeats the endpoint and raw errors on every failed batch. _Watched reports outages."""
    for name in ("opentelemetry.sdk", "opentelemetry.exporter"):
        log = logging.getLogger(name)
        log.propagate = False
        if not log.handlers:
            log.addHandler(logging.NullHandler())


def _collector_session():
    import requests

    def reject_redirect(response, **kwargs):
        # The SDK treats 3xx as success even when it does not follow the redirect.
        if 300 <= response.status_code < 400:
            response.close()
            raise requests.TooManyRedirects("Collector redirects are disabled")

    session = requests.Session()
    session.hooks["response"].append(reject_redirect)
    return session


def _build(endpoint, version):
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    class Reader(PeriodicExportingMetricReader):
        def _at_fork_reinit(self):
            """A forked child would export the server's metrics a second time."""

    _quiet_sdk_logs()
    resource = _resource(version)
    # Explicit endpoints, so the per-signal variables cannot send data anywhere else.
    spans = OTLPSpanExporter(
        endpoint = f"{endpoint}/v1/traces",
        session = _collector_session(),
        max_request_size = MAX_REQUEST_BYTES,
    )
    metrics = OTLPMetricExporter(
        endpoint = f"{endpoint}/v1/metrics",
        session = _collector_session(),
        max_request_size = MAX_REQUEST_BYTES,
        max_export_batch_size = 1000,
    )
    tracer_provider = TracerProvider(
        resource = resource,
        shutdown_on_exit = False,
        span_limits = SpanLimits(
            max_span_attributes = 32, max_events = 0, max_links = 0, max_span_attribute_length = 256
        ),
    )
    tracer_provider.add_span_processor(
        BatchSpanProcessor(_Watched(spans, "traces"), max_export_batch_size = MAX_BATCH)
    )
    meter_provider = MeterProvider(
        metric_readers = [Reader(_Watched(metrics, "metrics"))],
        resource = resource,
        shutdown_on_exit = False,
    )
    return runtime.Runtime(
        tracer_provider, meter_provider, str(resource.attributes["service.version"])
    )


def _forget_in_child():
    runtime._active = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child = _forget_in_child)


def startup(version = "", build = None) -> bool:
    """Called by the server's lifespan. A failure leaves telemetry off and Studio running.
    ``build`` lets tests supply in-memory providers."""
    global _users
    with _lock:
        if runtime._active is None:
            _users = 0
            endpoint = collector()
            if endpoint is None:
                return False
            try:
                runtime._active = (build or _build)(endpoint, version)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Telemetry is off: it could not start.", error = type(exc).__name__)
                return False
            logger.info("Telemetry export is on.")
        _users += 1
        return True


def shutdown(timeout = SHUTDOWN_S) -> None:
    """Send what is buffered, but never wait longer than ``timeout`` seconds."""
    global _users
    with _lock:
        active = runtime._active
        if active is None:
            return
        _users -= 1
        if _users > 0:
            return
        runtime._active = None
    stopping = [
        threading.Thread(target = provider.shutdown, name = "telemetry-stop", daemon = True)
        for provider in (active.tracer_provider, active.meter_provider)
    ]
    for thread in stopping:
        thread.start()
    end = time.monotonic() + timeout
    for thread in stopping:
        thread.join(max(0, end - time.monotonic()))
