# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps the SigNoz assets in step with signals.py. Needs only pytest, and promtool for the last part."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding = "utf-8")


def _load(path):
    return json.loads(path.read_text(encoding = "utf-8"))


def _signals():
    path = ROOT.parent / "backend" / "studio_telemetry" / "signals.py"
    spec = importlib.util.spec_from_file_location("studio_signals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


signals = _signals()
DASHBOARD = _load(ROOT / "dashboard.json")
PANELS = DASHBOARD["spec"]["panels"]
ALERTS = {path.stem: _load(path) for path in sorted((ROOT / "alerts").glob("*.json"))}
PROMQL = {name: rule for name, rule in ALERTS.items() if rule["ruleType"] == "promql_rule"}
each_alert = pytest.mark.parametrize("name", ALERTS)

RESOURCE = {"service.name", "service.version"}
SPAN_FIELDS = {"name", "duration_nano", "has_error", "trace_id"}
SPANS = {"studio.job", "studio.queue.wait", *signals.OPERATIONS}
SUFFIXES = {"histogram": {"bucket", "count", "sum"}, "counter": {""}, "updown": {""}}


def stored(name):
    """(Studio metric, suffix) for a name as SigNoz stores it."""
    if name in signals.METRICS:
        return name, ""
    metric, _, suffix = name.rpartition(".")
    assert metric in signals.METRICS, f"{name} is not in signals.py"
    return metric, suffix


def labels_of(metric):
    return {signals.attribute(d) for d in signals.METRICS[metric][2]} | RESOURCE


def known_values(label, values):
    dimension = label.removeprefix("studio.")
    if dimension in signals.VALUES and dimension != "tool":
        assert set(values) <= signals.VALUES[dimension] | {signals.OTHER}, (label, values)


def builder_specs(panel):
    for query in panel["spec"]["queries"]:
        plugin = query["spec"]["plugin"]
        if plugin["kind"] == "signoz/CompositeQuery":
            yield from (
                q["spec"] for q in plugin["spec"]["queries"] if q["type"] == "builder_query"
            )
        else:
            yield plugin["spec"]


METRIC_SPECS = [
    pytest.param(panel, spec, id = f"{name}-{spec['name']}")
    for name, panel in PANELS.items()
    for spec in builder_specs(panel)
    if spec["signal"] == "metrics"
]


def check_filter(expression, allowed):
    bare = re.sub(r"'[^']*'", "''", expression)
    used = set(re.findall(r"(?<!\$)\b[a-z_]+(?:\.[a-z_]+)*\b", bare))
    assert used <= allowed, used - allowed
    for label, values in re.findall(r"([a-z_.]+) (?:IN|=|!=) (\([^)]*\)|'[^']*')", expression):
        known_values(label, re.findall(r"'([^']*)'", values))


# Dashboard


def test_dashboard_envelope():
    assert DASHBOARD["schemaVersion"] == "v6"
    # A fixed name would make a second import fail. An id or an owner would come from a live server.
    assert set(DASHBOARD) == {"schemaVersion", "generateName", "tags", "spec"}
    variables = {v["spec"]["name"] for v in DASHBOARD["spec"]["variables"]}
    assert set(re.findall(r"\$(\w+)", json.dumps(PANELS))) == variables


def test_layout_places_every_panel_once_without_overlap():
    placed = []
    for layout in DASHBOARD["spec"]["layouts"]:
        cells = set()
        for item in layout["spec"]["items"]:
            placed.append(item["content"]["$ref"].removeprefix("#/spec/panels/"))
            assert item["x"] >= 0 and item["width"] >= 1 and item["x"] + item["width"] <= 12
            own = {
                (x, y)
                for x in range(item["x"], item["x"] + item["width"])
                for y in range(item["y"], item["y"] + item["height"])
            }
            assert not own & cells, placed[-1]
            cells |= own
    assert sorted(placed) == sorted(PANELS)


def test_dashboard_shows_every_metric():
    shown = {stored(p.values[1]["aggregations"][0]["metricName"])[0] for p in METRIC_SPECS}
    assert shown == set(signals.METRICS)


@pytest.mark.parametrize(("panel", "spec"), METRIC_SPECS)
def test_metric_query_matches_the_instrument(panel, spec):
    (aggregation,) = spec["aggregations"]
    metric, suffix = stored(aggregation["metricName"])
    shape, unit, _ = signals.METRICS[metric]
    time, space = aggregation.get("timeAggregation"), aggregation["spaceAggregation"]
    assert suffix in SUFFIXES[shape]
    if suffix == "bucket":
        assert time is None and re.fullmatch(r"p\d\d", space)
    elif shape == "updown":
        assert time in ("max", "latest") and space == "sum"
    else:
        assert time in ("rate", "increase") and space == "sum"

    scalar = panel["spec"]["queries"][0]["kind"] == "scalar"
    wanted = ("last" if shape == "updown" else "sum") if scalar else None
    assert aggregation.get("reduceTo") == wanted

    allowed = labels_of(metric)
    assert {g["name"] for g in spec.get("groupBy", ())} <= allowed
    check_filter(spec["filter"]["expression"], allowed)

    shown = panel["spec"]["plugin"]["spec"].get("formatting", {}).get("unit")
    if spec.get("disabled"):
        assert shown == "percent" and "limit" not in spec
    elif suffix == "bucket":
        assert shown == unit
    elif suffix == "sum":
        assert shown == f"{unit}/s" and time == "rate"
    else:
        assert shown == ("reqps" if suffix == "count" and time == "rate" else None)


# Alerts


def test_alert_set_is_documented():
    for name in ALERTS:
        assert f"\n### {name}\n" in README


@each_alert
def test_alert_imports_paused_and_without_a_channel(name):
    rule = ALERTS[name]
    assert rule["schemaVersion"] == "v2alpha1" and rule["disabled"] is True
    assert rule["notificationSettings"]["usePolicy"] is True
    (tier,) = rule["condition"]["thresholds"]["spec"]
    assert "channels" not in tier and tier["name"] == rule["labels"]["severity"]
    assert "alertOnAbsent" not in rule["condition"]  # A Studio that is switched off is not a fault.


@each_alert
def test_alert_is_actionable(name):
    rule = ALERTS[name]
    notes = rule["annotations"]
    assert notes["runbook"] == f"studio/observability/README.md#{name}"
    assert notes["description"].startswith("1. ") and " 2. " in notes["description"]
    query = rule["condition"]["compositeQuery"]["queries"][0]["spec"]
    used = set(re.findall(r"\{\{\$([\w.]+)\}\}", notes["summary"])) - {"value", "threshold"}
    grouped = (
        set(re.findall(r'"([\w.]+)"', re.search(r"by \(([^)]*)\)", query["query"])[1]))
        if "query" in query
        else {g["name"] for g in query["groupBy"]}
    )
    assert used <= grouped


@each_alert
def test_alert_ignores_expected_outcomes(name):
    text = json.dumps(ALERTS[name]["condition"])
    assert "cancelled" not in text and "rejected" not in text
    query = ALERTS[name]["condition"]["compositeQuery"]["queries"][0]["spec"]
    counts_results = any(
        "outcome" in signals.METRICS[m][2]
        for m in signals.METRICS
        if f'"{m}.' in text.replace("\\", "")
    )
    assert not counts_results or "studio.outcome" in query["query"]


@pytest.mark.parametrize("name", PROMQL)
def test_promql_uses_known_signals_and_bounds(name):
    rule = PROMQL[name]
    condition = rule["condition"]
    query = condition["compositeQuery"]["queries"][0]["spec"]["query"]
    selectors = re.findall(r"\{([^}]*)\}", query)
    assert selectors
    for selector in selectors:
        metric, suffix = stored(re.match(r'"([^"]+)"', selector)[1])
        assert suffix in SUFFIXES[signals.METRICS[metric][0]]
        matchers = re.findall(r'"([\w.]+)"(?:=~|!~|!=|=)"([^"]*)"', selector)
        assert ("service.name", "unsloth-studio") in matchers
        for label, value in matchers:
            assert label in labels_of(metric)
            known_values(label, filter(None, value.split("|")))
        if suffix == "bucket":
            # Only at a bucket bound is "p95 above the target" exact.
            assert condition["compositeQuery"]["unit"] == signals.METRICS[metric][1] == "s"
            assert condition["thresholds"]["spec"][0]["target"] in signals.SECONDS
            assert " >= 20" in query
    assert condition["requireMinPoints"] and condition["requiredNumPoints"] >= 3


@pytest.mark.parametrize("name", sorted(set(ALERTS) - set(PROMQL)))
def test_span_alert_counts_repeated_failures(name):
    condition = ALERTS[name]["condition"]
    spec = condition["compositeQuery"]["queries"][0]["spec"]
    expression = spec["filter"]["expression"]
    check_filter(expression, {"service.name", "name", "studio.outcome", "studio.kind"})
    assert set(re.findall(r"'(studio\.[\w.]+)'", expression)) <= SPANS
    (tier,) = condition["thresholds"]["spec"]
    assert (
        tier["matchType"] == "in_total" and tier["op"] == "above_or_equal" and tier["target"] >= 3
    )


# Privacy


@pytest.mark.parametrize("path", sorted(ROOT.rglob("*.json")), ids = lambda p: p.name)
def test_no_deployment_data(path):
    text = path.read_text(encoding = "utf-8")
    assert not re.search(r"https?://|@[\w-]+\.|/Users/|/home/|\b\d{1,3}(\.\d{1,3}){3}\b", text)
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-", text)  # An id from a live server.


# Alert behaviour, with Prometheus' own engine

promtool = shutil.which("promtool")

ROUTE = {"http.request.method": "POST", "http.route": "/v1/x"}
CHAT = {"studio.kind": "chat", "studio.engine": "llama_cpp", "studio.device": "gpu"}
GPU = {"studio.queue": "gpu", "studio.kind": "chat", "studio.device": "gpu"}
HTTP = "http.server.request.duration.count"
INFERENCE = "studio.inference.duration.count"
WAIT = "studio.queue.wait.duration"
TTFT = "studio.inference.ttft"


def per_minute(metric, n, **labels):
    return metric, labels, f"0+{n}x60"


def level(metric, n, **labels):
    return metric, labels, f"{n}+0x60"


def slow(metric, n, above, seconds, **labels):
    """``n`` observations a minute, of which ``above`` are in the bucket past ``seconds``."""
    bounds = (*signals.SECONDS, float("inf"))
    for bound in bounds:
        below = n if bound > seconds else n - above
        yield per_minute(
            f"{metric}.bucket", below, **labels, le = "+Inf" if bound == bounds[-1] else f"{bound}"
        )
    yield per_minute(f"{metric}.count", n, **labels)


def results(metric, labels, **per_outcome):
    return [
        per_minute(metric, n, **labels, **{"studio.outcome": o}) for o, n in per_outcome.items()
    ]


OK_ROUTE = per_minute(HTTP, 9, **ROUTE, **{"http.response.status_code": "200"})


def bad_route(status, n):
    return per_minute(
        HTTP, n, **ROUTE, **{"http.response.status_code": status, "error.type": status}
    )


CASES = {
    "http-server-errors": {
        "500s": (True, [OK_ROUTE, bad_route("500", 3)]),
        "503s": (False, [OK_ROUTE, bad_route("503", 3)]),
        "few requests": (False, [bad_route("500", 1)]),
        "low share": (
            False,
            [
                per_minute(HTTP, 90, **ROUTE, **{"http.response.status_code": "200"}),
                bad_route("500", 3),
            ],
        ),
    },
    "queue-stalled": {
        "nothing runs": (
            True,
            [level("studio.queue.waiting", 2, **GPU), level("studio.queue.active", 0, **GPU)],
        ),
        "never ran": (True, [level("studio.queue.waiting", 1, **GPU)]),
        "one long job": (
            False,
            [level("studio.queue.waiting", 2, **GPU), level("studio.queue.active", 1, **GPU)],
        ),
        "other kind runs": (
            False,
            [
                level("studio.queue.waiting", 2, **GPU),
                level("studio.queue.active", 1, **{**GPU, "studio.kind": "image"}),
            ],
        ),
        "short jobs between samples": (
            False,
            [level("studio.queue.waiting", 2, **GPU), *results(f"{WAIT}.count", GPU, ok = 1)],
        ),
        "empty": (
            False,
            [level("studio.queue.waiting", 0, **GPU), level("studio.queue.active", 0, **GPU)],
        ),
    },
    "queue-wait-slow": {
        "slow": (True, [*slow(WAIT, 10, 1, 400, **GPU, **{"studio.outcome": "ok"})]),
        "fast": (False, [*slow(WAIT, 10, 1, 200, **GPU, **{"studio.outcome": "ok"})]),
        "flex": (
            False,
            [*slow(WAIT, 10, 1, 400, **GPU, **{"studio.outcome": "ok", "studio.tier": "flex"})],
        ),
        "cancelled": (False, [*slow(WAIT, 10, 9, 400, **GPU, **{"studio.outcome": "cancelled"})]),
    },
    "inference-failures": {
        "errors": (True, results(INFERENCE, CHAT, ok = 8, error = 1, timeout = 1)),
        "cancelled and rejected": (
            False,
            results(INFERENCE, CHAT, ok = 2, cancelled = 50, rejected = 50),
        ),
        "few": (False, results(INFERENCE, CHAT, error = 1)),
        "hidden by cancelled": (True, results(INFERENCE, CHAT, ok = 2, error = 1, cancelled = 50)),
    },
    "inference-ttft-slow": {
        "slow": (True, [*slow(TTFT, 10, 1, 40, **CHAT)]),
        "fast": (False, [*slow(TTFT, 10, 1, 20, **CHAT)]),
        "remote": (False, [*slow(TTFT, 10, 9, 40, **{**CHAT, "studio.device": "remote"})]),
    },
    "mcp-tool-failures": {
        "errors": (
            True,
            results("studio.mcp.tool.duration.count", {"studio.tool": "t"}, ok = 1, error = 1),
        ),
        "rejected": (
            False,
            results("studio.mcp.tool.duration.count", {"studio.tool": "t"}, ok = 1, rejected = 9),
        ),
    },
    "media-transfer-failures": {
        "errors": (
            True,
            results(
                "studio.media.transfer.duration.count",
                {"studio.direction": "upload"},
                ok = 1,
                error = 1,
            ),
        ),
        "cancelled": (
            False,
            results(
                "studio.media.transfer.duration.count",
                {"studio.direction": "upload"},
                ok = 1,
                cancelled = 9,
            ),
        ),
    },
    "telemetry-export-failures": {
        "lost": (
            True,
            [per_minute("studio.telemetry.export.failures", 1, **{"studio.signal": "traces"})],
        ),
        "none": (
            False,
            [level("studio.telemetry.export.failures", 2, **{"studio.signal": "traces"})],
        ),
    },
}


def test_every_promql_alert_has_cases():
    assert set(CASES) == set(PROMQL)


@pytest.mark.skipif(promtool is None, reason = "promtool is not installed")
@pytest.mark.parametrize(
    ("name", "case"),
    [(n, c) for n, cases in CASES.items() for c in cases],
    ids = lambda v: v.replace(" ", "-"),
)
def test_alert_condition(name, case, tmp_path):
    fires, series = CASES[name][case]
    condition = PROMQL[name]["condition"]
    (tier,) = condition["thresholds"]["spec"]
    operator = {"above": ">", "above_or_equal": ">="}[tier["op"]]
    query = condition["compositeQuery"]["queries"][0]["spec"]["query"]
    suite = {
        "evaluation_interval": "1m",
        "tests": [
            {
                "interval": "1m",
                "input_series": [
                    {
                        "series": "{%s}"
                        % ", ".join(
                            [f'"{metric}"', '"service.name"="unsloth-studio"']
                            + [f'"{k}"="{v}"' for k, v in labels.items()]
                        ),
                        "values": values,
                    }
                    for metric, labels, values in series
                ],
                "promql_expr_test": [
                    {
                        "expr": f"count(({query}) {operator} {tier['target']})",
                        "eval_time": "45m",
                        "exp_samples": [{"labels": "{}", "value": 1}] if fires else [],
                    }
                ],
            }
        ],
    }
    path = tmp_path / "suite.yml"
    path.write_text(json.dumps(suite), encoding = "utf-8")  # JSON is YAML.
    run = subprocess.run([promtool, "test", "rules", str(path)], capture_output = True, text = True)
    assert run.returncode == 0, run.stdout + run.stderr
