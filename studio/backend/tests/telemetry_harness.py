# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-memory telemetry for tests. Use ``with recording() as seen:`` around instrumented code."""

from __future__ import annotations

from contextlib import contextmanager

import studio_telemetry
from studio_telemetry import runtime, sdk


class Recorded:
    def __init__(self, exporter, reader):
        self._exporter = exporter
        self._reader = reader

    @property
    def spans(self):
        return list(self._exporter.get_finished_spans())

    def named(self, name):
        return [span for span in self.spans if span.name == name]

    def one(self, name):
        found = self.named(name)
        assert len(found) == 1, (name, [span.name for span in self.spans])
        return found[0]

    def points(self, name):
        """[(attributes, value)], where a histogram's value is (count, sum)."""
        data = self._reader.get_metrics_data()
        return [
            (
                dict(point.attributes),
                (point.count, point.sum) if hasattr(point, "bucket_counts") else point.value,
            )
            for resource in (data.resource_metrics if data else ())
            for scope in resource.scope_metrics
            for metric in scope.metrics
            if metric.name == name
            for point in metric.data.data_points
        ]

    def total(self, name, **dims):
        wanted = {f"studio.{key}": value for key, value in dims.items()}
        return sum(
            value[0] if isinstance(value, tuple) else value
            for attributes, value in self.points(name)
            if wanted.items() <= attributes.items()
        )

    def exported_text(self):
        """Everything that would leave the process, for privacy assertions."""
        metrics = {name: self.points(name) for name in studio_telemetry.signals.METRICS}
        return "\n".join([*(span.to_json() for span in self.spans), repr(metrics)])


@contextmanager
def recording(monkeypatch, version = "test"):
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, reader = InMemorySpanExporter(), InMemoryMetricReader()
    resource = None

    def build(endpoint, version):
        nonlocal resource
        resource = sdk._resource(version)
        traces = TracerProvider(resource = resource, shutdown_on_exit = False)
        traces.add_span_processor(SimpleSpanProcessor(exporter))
        metrics = MeterProvider([reader], resource = resource, shutdown_on_exit = False)
        return runtime.Runtime(traces, metrics, version)

    monkeypatch.setenv(sdk.ENDPOINT, "http://collector.invalid:4318")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising = False)
    monkeypatch.delenv("OTEL_TRACES_SAMPLER", raising = False)
    assert studio_telemetry.startup(version, build = build)
    try:
        yield Recorded(exporter, reader)
    finally:
        studio_telemetry.shutdown()
