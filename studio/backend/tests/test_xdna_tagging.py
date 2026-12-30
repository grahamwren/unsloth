# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The WD adapter through the real host and worker. test_xdna_onnx.py describes the doubles."""

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from core.inference import xdna_onnx
from core.inference import xdna_onnx_worker as wire
from core.inference import xdna_tagging as xdna
from core.inference.image_tagging import Cancellation
from test_xdna_onnx import cancel_after, fails, gone, rig  # noqa: F401  (fixture and helpers)

LABELS = 8
PIXELS = np.zeros((1, 448, 448, 3), dtype = np.float32)


def test_compile_seal_and_serve_are_separate_processes(rig):
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    assert not rig.events("compiled")

    ready = xdna.prepare(rig.model, Cancellation())
    assert ready["labels"] == LABELS and ready["npu_ns"] >= xdna.MODEL.spec.min_npu_ns
    assert rig.modes() == ["serve", "serve", "compile", "seal", "serve"]
    [compiled] = rig.events("compiled")
    starts = {row["mode"]: row["pid"] for row in rig.events("start")}
    assert compiled["pid"] == starts["compile"] and len(set(starts.values())) == 3
    assert gone(starts["compile"]) and gone(starts["seal"])

    scores = xdna.predict(rig.model, PIXELS, Cancellation())
    assert scores.shape == (1, LABELS) and scores.dtype == np.float32
    assert scores[0, 0] == 0.25 and scores[0, -1] == 1
    xdna.predict(rig.model, PIXELS, Cancellation())
    assert len(rig.modes()) == 5  # the worker stayed warm
    assert xdna.status()["key"] == ready["key"]

    # A new Studio process reopens the artifact without compiling.
    xdna.close()
    assert xdna.status() == {} and gone(starts["serve"])
    xdna.predict(rig.model, PIXELS, Cancellation())
    assert len(rig.events("compiled")) == 1


def test_worker_environment_and_session_options(rig, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rocm/lib")
    xdna.prepare(rig.model, Cancellation())
    for row in rig.events("start"):
        assert "HF_TOKEN" not in row["env"] and "LD_LIBRARY_PATH" not in row["env"]
        assert row["env"]["HOME"].startswith(str(rig.cache))
        assert row["flags"] == ["-P", "-B"]
        assert len(row["argv"]) == 2 and "/" not in "".join(row["argv"])
    for row in rig.events("session"):
        assert row["provider"] == "VitisAIExecutionProvider" and row["fallback"] == 0
        assert set(row["options"]) == {"cacheDir", "cacheKey"}


def test_idle_npu_is_an_error_even_when_the_provider_is_listed(rig):
    rig.configure(npu_ns = 0)
    fails("npu-idle", xdna.prepare, rig.model, Cancellation())
    rig.configure()
    xdna.prepare(rig.model, Cancellation())
    rig.configure(npu_ns = xdna.MODEL.spec.min_npu_ns - 1)
    fails("npu-idle", xdna.predict, rig.model, PIXELS, Cancellation())
    assert xdna.status() == {}


@pytest.mark.parametrize(
    "state, code",
    [
        ({"available": ["CPUExecutionProvider"]}, "provider"),
        ({"provider": "CPUExecutionProvider"}, "provider"),
        ({"writes_cache": False}, "cache-empty"),
    ],
)
def test_prepare_refuses_an_unusable_runtime(rig, state, code):
    rig.configure(**state)
    fails(code, xdna.prepare, rig.model, Cancellation())
    assert not list(rig.cache.glob("*/manifest.json"))


@pytest.mark.parametrize(
    "state, code",
    [
        ({"crash": True}, "worker-exited"),
        ({"raises": True}, "internal"),
        ({"score": 1.5}, "output"),
    ],
)
def test_failed_inference_discards_the_worker_and_recovers(rig, state, code):
    xdna.prepare(rig.model, Cancellation())
    rig.configure(**state)
    fails(code, xdna.predict, rig.model, PIXELS, Cancellation())
    assert xdna.status() == {}
    rig.configure()
    assert xdna.predict(rig.model, PIXELS, Cancellation())[0, 0] == 0.25


def test_changed_inputs_and_damaged_artifacts_need_a_new_prepare(rig):
    first = xdna.prepare(rig.model, Cancellation())
    xdna.close()
    artifact = rig.cache / first["key"]
    assert (
        "compiled/report.json" not in json.loads((artifact / "manifest.json").read_text())["files"]
    )

    rig.configure(firmware = "2")
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    rig.configure()
    xdna.predict(rig.model, PIXELS, Cancellation())
    original = (rig.model / "model.onnx").read_bytes()
    (rig.model / "model.onnx").write_bytes(original + b" ")
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())

    (rig.model / "model.onnx").write_bytes(original)
    (artifact / "compiled" / "model.bin").write_bytes(b"truncated")
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    assert xdna.prepare(rig.model, Cancellation())["key"] == first["key"]
    assert len(rig.events("compiled")) == 2


def test_cancelled_compile_is_killed_and_never_reused(rig):
    rig.configure(compile_seconds = 60)
    start = time.monotonic()
    with pytest.raises(HTTPException) as caught:
        xdna.prepare(rig.model, cancel_after(rig, "compiled"))
    assert caught.value.status_code == 499 and time.monotonic() - start < 30
    assert gone(rig.events("compiled")[0]["pid"])
    rig.configure()
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    xdna.prepare(rig.model, Cancellation())


def test_cancelled_inference_keeps_a_worker_only_if_it_finishes(rig, monkeypatch):
    xdna.prepare(rig.model, Cancellation())
    pid = rig.host._resident.worker.process.pid
    for seconds, grace, survives in ((0.3, 20, True), (60, 0.1, False)):
        monkeypatch.setattr(xdna_onnx, "CANCEL_GRACE", grace)
        rig.configure(run_seconds = seconds)
        with pytest.raises(HTTPException) as caught:
            xdna.predict(rig.model, PIXELS, cancel_after(rig, "run", len(rig.events("run")) + 1))
        assert caught.value.status_code == 499
        assert gone(pid) is not survives


def test_timeout_stops_the_worker(rig, monkeypatch):
    xdna.prepare(rig.model, Cancellation())
    pid = rig.host._resident.worker.process.pid
    monkeypatch.setattr(xdna, "MODEL", replace(xdna.MODEL, infer_seconds = 0.2))
    rig.configure(run_seconds = 60)
    with pytest.raises(HTTPException) as caught:
        xdna.predict(rig.model, PIXELS, Cancellation())
    assert caught.value.status_code == 504 and gone(pid)
    assert caught.value.detail == "Image tagging timed out."


def test_idle_worker_exits(rig, monkeypatch):
    monkeypatch.setattr(xdna_onnx, "IDLE_SECONDS", 0.2)
    xdna.prepare(rig.model, Cancellation())
    pid = rig.events("start")[-1]["pid"]
    limit = time.monotonic() + 20
    while not gone(pid) and time.monotonic() < limit:
        time.sleep(0.02)
    assert gone(pid) and xdna.status() == {}


def test_predict_does_not_wait_for_a_build(rig):
    with rig.host._build:
        fails("preparing", xdna.predict, rig.model, PIXELS, Cancellation())
        fails("preparing", xdna.prepare, rig.model, Cancellation())
    assert rig.modes() == []


def test_a_blocked_process_prevents_another_launch(rig):
    rig.host._stuck = [SimpleNamespace(alive = lambda: True)]
    fails("stuck", xdna.predict, rig.model, PIXELS, Cancellation())
    assert rig.modes() == []


def test_shared_cache_directory_is_refused(rig):
    rig.cache.chmod(0o777)
    fails("cache-dir", xdna.prepare, rig.model, Cancellation())


def test_another_process_holding_the_artifact_blocks_a_rebuild(rig):
    key = xdna.prepare(rig.model, Cancellation())["key"]
    with pytest.raises(wire.WorkerError, match = "busy"):
        with wire.locked(rig.cache, key, exclusive = True):
            pass


def test_input_and_configuration_are_checked_before_launch(rig, monkeypatch):
    for bad in (PIXELS.astype(np.float64), PIXELS[:, :-1]):
        fails("input", xdna.predict, rig.model, bad, Cancellation())
    fails("model", xdna.predict, rig.cache, PIXELS, Cancellation())
    monkeypatch.setattr(xdna_onnx, "runtime", lambda: None)
    fails("not-configured", xdna.predict, rig.model, PIXELS, Cancellation())
    assert rig.modes() == []


def test_runtime_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(xdna_onnx.sys, "platform", "linux")
    monkeypatch.delenv(xdna.RUNTIME_ENV, raising = False)
    monkeypatch.setenv(xdna.CACHE_ENV, str(tmp_path))
    assert xdna.runtime() is None
    monkeypatch.setenv(xdna.RUNTIME_ENV, sys.executable)
    assert xdna.runtime() == xdna.Runtime(Path(sys.executable), tmp_path)
    monkeypatch.setenv(xdna.CACHE_ENV, "relative")
    assert xdna.runtime() is None
    monkeypatch.setenv(xdna.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(xdna_onnx.sys, "platform", "darwin")
    assert xdna.runtime() is None


# The graph rewrite, with this adapter's spec.


def wd_graph(
    path,
    batch = "batch",
    labels = 5,
    declared = None,
    static = True,
):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    nodes = [
        helper.make_node("ReduceMean", ["x"], ["pooled"], axes = [1, 2], keepdims = 0),
        # Like the real export, rebuild the batch dimension from Shape.
        helper.make_node("Shape", ["x"], ["dims"]),
        helper.make_node("Gather", ["dims", "zero"], ["n"], axis = 0),
        helper.make_node("Concat", ["n", "three" if static else "x_dim"], ["target"], axis = 0),
        helper.make_node("Reshape", ["pooled", "target"], ["features"]),
        helper.make_node("MatMul", ["features", "w"], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], ["y"]),
    ]
    if not static:
        # A data-dependent dimension that shape inference cannot resolve.
        nodes.insert(3, helper.make_node("NonZero", ["pooled"], ["found"]))
        nodes.insert(4, helper.make_node("Shape", ["found"], ["found_dims"]))
        nodes.insert(5, helper.make_node("Gather", ["found_dims", "one"], ["x_dim"], axis = 0))
    graph = helper.make_graph(
        nodes,
        "wd",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 448, 448, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch, declared or labels])],
        [
            numpy_helper.from_array(np.zeros((3, labels), np.float32), "w"),
            numpy_helper.from_array(np.array([0]), "zero"),
            numpy_helper.from_array(np.array([1]), "one"),
            numpy_helper.from_array(np.array([3]), "three"),
        ],
    )
    onnx.save(
        helper.make_model(graph, opset_imports = [helper.make_opsetid("", 17)], ir_version = 8), path
    )


def test_batch_is_fixed_on_input_and_output(tmp_path):
    onnx = pytest.importorskip("onnx")
    wd_graph(tmp_path / "in.onnx")
    wire.fix_graph(tmp_path / "in.onnx", tmp_path / "out.onnx", xdna.MODEL.spec)
    graph = onnx.load(tmp_path / "out.onnx").graph
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in (*graph.input, *graph.output, *graph.value_info)
    }
    assert shapes["x"] == [1, 448, 448, 3] and shapes["y"] == [1, 5]
    assert shapes["features"] == [1, 3]


@pytest.mark.parametrize("change", [{"batch": 2}, {"declared": 6}, {"static": False}])
def test_unexpected_graphs_are_refused(tmp_path, change):
    wd_graph(tmp_path / "in.onnx", **change)
    with pytest.raises(wire.WorkerError, match = "model"):
        wire.fix_graph(tmp_path / "in.onnx", tmp_path / "out.onnx", xdna.MODEL.spec)
    assert not (tmp_path / "out.onnx").exists()


def test_provisioned_npu():
    """Opt-in, on the target machine. Compiles for minutes if the cache is empty."""
    directory = os.environ.get("STUDIO_TEST_XDNA_WD_V3_DIR")
    if not directory or xdna.runtime() is None:
        pytest.skip("Set STUDIO_TEST_XDNA_WD_V3_DIR and the UNSLOTH_XDNA variables.")
    try:
        assert xdna.prepare(Path(directory), Cancellation())["npu_ns"] >= xdna.MODEL.spec.min_npu_ns
        first = xdna.predict(Path(directory), PIXELS, Cancellation())
        assert first.shape == (1, 10861)
        assert np.array_equal(first, xdna.predict(Path(directory), PIXELS, Cancellation()))
    finally:
        xdna.close()


def test_real_wd_static_graph_preserves_scores(tmp_path):
    """Exercise the compiler input without an AMD installation or any downloads."""
    directory = os.getenv("STUDIO_TEST_WD_V3_DIR")
    if not directory:
        pytest.skip("Set STUDIO_TEST_WD_V3_DIR to verify the provisioned ONNX file")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    source = Path(directory) / "model.onnx"
    fixed = tmp_path / "static.onnx"
    wire.fix_graph(source, fixed, xdna.MODEL.spec)
    pixels = np.random.default_rng(45).uniform(0, 255, PIXELS.shape).astype(np.float32)

    def scores(path):
        session = ort.InferenceSession(str(path), providers = ["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: pixels})[0]

    np.testing.assert_allclose(scores(fixed), scores(source), atol = 1e-5)
