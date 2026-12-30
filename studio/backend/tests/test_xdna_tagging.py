# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The host and worker run as real processes. Only AMD's runtime, driver and device are doubles."""

import json
import os
import shlex
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from core.inference import xdna_tagging as xdna
from core.inference import xdna_tagging_worker as wire
from core.inference.image_tagging import Cancellation

LABELS = 8
PIXELS = np.zeros(wire.SHAPE, dtype = np.float32)

# Stands in for the owner's launcher. State and events live in files, since the
# worker's environment is deliberately empty.
SHIM = """
import importlib.util, json, os, sys, time, types
from pathlib import Path
import numpy as np

here = Path(__file__).parent
flags, script, args = sys.argv[1:3], sys.argv[3], sys.argv[4:]
state = lambda: json.loads((here / "state.json").read_text())

def event(name, **extra):
    with open(here / "events", "a") as log:
        log.write(json.dumps({"event": name, "pid": os.getpid(), **extra}) + "\\n")

event("start", mode = args[0], flags = flags, env = dict(os.environ), argv = args)
busy = {"7": 0}

class Session:
    def __init__(self, path, sess_options, providers, enable_fallback = 1):
        [(name, options)] = providers
        event("session", provider = name, options = options, fallback = enable_fallback)
        cache = Path(options["cacheDir"]) / options["cacheKey"]
        if not (cache / "model.bin").exists():
            event("compiled")
            time.sleep(state().get("compile_seconds", 0))
            if state().get("writes_cache", True):
                cache.mkdir()
                (cache / "model.bin").write_bytes(b"compiled")
        if cache.exists():
            (cache / "report.json").write_text(str(time.time_ns()))

    def get_providers(self):
        return [state().get("provider", "VitisAIExecutionProvider"), "CPUExecutionProvider"]

    def disable_fallback(self): pass
    def get_inputs(self): return [types.SimpleNamespace(name = "x", shape = [1, 448, 448, 3])]
    def get_outputs(self): return [types.SimpleNamespace(name = "y", shape = [1, 8])]

    def run(self, outputs, feed):
        value = float(feed["x"][0, 0, 0, 0])
        event("run", value = value)
        if value != 255:
            if state().get("crash"):
                os._exit(3)
            if state().get("raises"):
                raise RuntimeError("/private/model.onnx")
            time.sleep(state().get("run_seconds", 0))
        busy["7"] += state().get("npu_ns", 130_000_000)
        scores = np.linspace(0, 1, 8, dtype = np.float32)[None].copy()
        scores[0, 0] = state().get("score", 0.25)
        return [scores]

sys.modules["onnxruntime"] = types.SimpleNamespace(
    __version__ = "1.30.0", SessionOptions = types.SimpleNamespace, InferenceSession = Session,
    get_available_providers = lambda: state().get("available", ["VitisAIExecutionProvider"]),
)
spec = importlib.util.spec_from_file_location("worker", script)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker.device_identity = lambda: {"fw_version": state().get("firmware", "1")}
worker.xrt_identity = lambda: {"libxrt": "2.26.89"}
worker.npu_clients = lambda: dict(busy)
worker.limit_locked_memory = lambda: None
worker.fix_batch = lambda source, target: target.write_bytes(source.read_bytes())
os._exit(worker.main(*args))
"""


@pytest.fixture
def rig(tmp_path, monkeypatch):
    home = tmp_path / "runtime"
    home.mkdir()
    (home / "shim.py").write_text(SHIM)
    launcher = home / "python"
    launcher.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(home / "shim.py"))} "$@"\n'
    )
    launcher.chmod(0o700)
    cache, model = tmp_path / "cache", tmp_path / "wd"
    cache.mkdir(mode = 0o700)
    model.mkdir()
    (model / "model.onnx").write_bytes(b"model")
    monkeypatch.setenv(xdna.RUNTIME_ENV, str(launcher))
    monkeypatch.setenv(xdna.CACHE_ENV, str(cache))
    monkeypatch.setattr(xdna, "runtime", lambda: xdna.Runtime(launcher, cache))
    tagger = xdna.Tagger()
    monkeypatch.setattr(xdna, "_tagger", tagger)

    def configure(**state):
        (home / "state.json").write_text(json.dumps(state))

    def events(name):
        path = home / "events"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [row for row in rows if row["event"] == name]

    configure()
    yield SimpleNamespace(
        configure = configure,
        events = events,
        model = model,
        cache = cache,
        tagger = tagger,
        modes = lambda: [row["mode"] for row in events("start")],
    )
    tagger.close()


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def fails(code, call, *args):
    with pytest.raises(xdna.XdnaError) as caught:
        call(*args)
    assert caught.value.code == code
    assert "/" not in str(caught.value)


def test_compile_seal_and_serve_are_separate_processes(rig):
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    assert not rig.events("compiled")

    ready = xdna.prepare(rig.model, Cancellation())
    assert ready["labels"] == LABELS and ready["npu_ns"] >= wire.MIN_NPU_NS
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
    rig.configure(npu_ns = wire.MIN_NPU_NS - 1)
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
    (rig.model / "model.onnx").write_bytes(b"other model")
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())

    (rig.model / "model.onnx").write_bytes(b"model")
    (artifact / "compiled" / "model.bin").write_bytes(b"truncated")
    fails("not-prepared", xdna.predict, rig.model, PIXELS, Cancellation())
    assert xdna.prepare(rig.model, Cancellation())["key"] == first["key"]
    assert len(rig.events("compiled")) == 2


def cancel_after(
    rig,
    event,
    count = 1,
):
    cancellation = Cancellation()

    def watch():
        limit = time.monotonic() + 20
        while len(rig.events(event)) < count and time.monotonic() < limit:
            time.sleep(0.01)
        cancellation.cancel()

    threading.Thread(target = watch, daemon = True).start()
    return cancellation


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
    pid = rig.tagger._worker.process.pid
    for seconds, grace, survives in ((0.3, 20, True), (60, 0.1, False)):
        monkeypatch.setattr(xdna, "CANCEL_GRACE", grace)
        rig.configure(run_seconds = seconds)
        with pytest.raises(HTTPException) as caught:
            xdna.predict(rig.model, PIXELS, cancel_after(rig, "run", len(rig.events("run")) + 1))
        assert caught.value.status_code == 499
        assert gone(pid) is not survives


def test_timeout_stops_the_worker(rig, monkeypatch):
    xdna.prepare(rig.model, Cancellation())
    pid = rig.tagger._worker.process.pid
    monkeypatch.setattr(xdna, "INFER_SECONDS", 0.2)
    rig.configure(run_seconds = 60)
    with pytest.raises(HTTPException) as caught:
        xdna.predict(rig.model, PIXELS, Cancellation())
    assert caught.value.status_code == 504 and gone(pid)


def test_idle_worker_exits(rig, monkeypatch):
    monkeypatch.setattr(xdna, "IDLE_SECONDS", 0.2)
    xdna.prepare(rig.model, Cancellation())
    pid = rig.events("start")[-1]["pid"]
    limit = time.monotonic() + 20
    while not gone(pid) and time.monotonic() < limit:
        time.sleep(0.02)
    assert gone(pid) and xdna.status() == {}


def test_predict_does_not_wait_for_a_build(rig):
    with rig.tagger._build:
        fails("preparing", xdna.predict, rig.model, PIXELS, Cancellation())
        fails("preparing", xdna.prepare, rig.model, Cancellation())
    assert rig.modes() == []


def test_a_blocked_process_prevents_another_launch(rig):
    rig.tagger._stuck = [SimpleNamespace(alive = lambda: True)]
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
    monkeypatch.setattr(xdna, "runtime", lambda: None)
    fails("not-configured", xdna.predict, rig.model, PIXELS, Cancellation())
    assert rig.modes() == []


def test_runtime_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(xdna.sys, "platform", "linux")
    monkeypatch.delenv(xdna.RUNTIME_ENV, raising = False)
    monkeypatch.setenv(xdna.CACHE_ENV, str(tmp_path))
    assert xdna.runtime() is None
    monkeypatch.setenv(xdna.RUNTIME_ENV, sys.executable)
    assert xdna.runtime() == xdna.Runtime(Path(sys.executable), tmp_path)
    monkeypatch.setenv(xdna.CACHE_ENV, "relative")
    assert xdna.runtime() is None
    monkeypatch.setenv(xdna.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(xdna.sys, "platform", "darwin")
    assert xdna.runtime() is None


# Worker units, using the text the driver printed on a Ryzen AI Max+ 395.

FDINFO = """drm-driver:\tamdxdna_accel_driver
drm-client-id:\t479
drm-pdev:\t0000:c3:00.1
drm-engine-npu:\t17337274502 ns
drm-total-memory:\t277464 KiB
"""


def test_npu_time_is_counted_once_per_client(tmp_path):
    (tmp_path / "9").write_text(FDINFO)
    (tmp_path / "10").write_text(FDINFO)
    (tmp_path / "11").write_text(FDINFO.replace("479", "480").replace("17337274502", "5"))
    (tmp_path / "12").write_text(
        FDINFO.replace("amdxdna_accel_driver", "amdgpu").replace("479", "1")
    )
    (tmp_path / "13").write_text("pos:\t0\nflags:\t02\n")
    clients = wire.npu_clients(tmp_path)
    assert clients == {"479": 17337274502, "480": 5}
    assert wire.npu_delta({"479": 17337274500, "3": 9}, clients) == 7
    assert wire.npu_delta(clients, clients) == 0


def test_device_identity_requires_xdna2(tmp_path):
    device = tmp_path / "class/accel/accel0/device"
    device.mkdir(parents = True)
    (device / "vendor").write_text("0x1022\n")
    (device / "device").write_text("0x1502\n")
    with pytest.raises(wire.WorkerError, match = "device"):
        wire.device_identity(tmp_path)
    (device / "device").write_text("0x17f0\n")
    (device / "fw_version").write_text("1.1.2.64\n")
    assert wire.device_identity(tmp_path)["fw_version"] == "1.1.2.64"


def test_memlock_uses_the_scoped_cap_or_refuses(monkeypatch):
    resource = pytest.importorskip("resource")
    applied = []
    monkeypatch.setattr(resource, "setrlimit", lambda which, value: applied.append(value))
    monkeypatch.setattr(resource, "getrlimit", lambda which: (0, wire.MEMLOCK - 1))
    with pytest.raises(wire.WorkerError, match = "memlock"):
        wire.limit_locked_memory()
    for hard in (wire.MEMLOCK, resource.RLIM_INFINITY):
        monkeypatch.setattr(resource, "getrlimit", lambda which: (0, hard))
        wire.limit_locked_memory()
    assert applied == [(wire.MEMLOCK, wire.MEMLOCK)] * 2


def test_frames_are_bounded():
    left, right = socket.socketpair()
    with left, right:
        wire.send(left, {"ok": True}, b"12345")
        with pytest.raises(ValueError):
            wire.receive(wire.exact_reader(right), 4)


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
    wire.fix_batch(tmp_path / "in.onnx", tmp_path / "out.onnx")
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
        wire.fix_batch(tmp_path / "in.onnx", tmp_path / "out.onnx")
    assert not (tmp_path / "out.onnx").exists()


def test_provisioned_npu():
    """Opt-in, on the target machine. Compiles for minutes if the cache is empty."""
    directory = os.environ.get("STUDIO_TEST_XDNA_WD_V3_DIR")
    if not directory or xdna.runtime() is None:
        pytest.skip("Set STUDIO_TEST_XDNA_WD_V3_DIR and the UNSLOTH_XDNA variables.")
    try:
        assert xdna.prepare(Path(directory), Cancellation())["npu_ns"] >= wire.MIN_NPU_NS
        first = xdna.predict(Path(directory), PIXELS, Cancellation())
        assert first.shape == (1, 10861)
        assert np.array_equal(first, xdna.predict(Path(directory), PIXELS, Cancellation()))
    finally:
        xdna.close()
