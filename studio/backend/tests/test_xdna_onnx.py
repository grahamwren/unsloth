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
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from core.inference import xdna_onnx as xdna
from core.inference import xdna_onnx_worker as wire
from core.inference import xdna_tagging
from core.inference.image_tagging import Cancellation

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
    # Runs the JSON stand-in for a graph, or a real ONNX graph on the CPU.
    def __init__(self, path, sess_options, providers, enable_fallback = 1):
        [(name, options)] = providers
        event("session", provider = name, options = options, fallback = enable_fallback)
        content = Path(path).read_bytes()
        self.real = self.graph = None
        if content.startswith(b"{"):
            self.graph = json.loads(content)
        else:
            self.real = real_ort.InferenceSession(path, providers = ["CPUExecutionProvider"])
        self.warm = False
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

    def values(self, side):
        return [types.SimpleNamespace(name = k, shape = v) for k, v in self.graph[side].items()]

    def get_inputs(self): return self.real.get_inputs() if self.real else self.values("inputs")
    def get_outputs(self): return self.real.get_outputs() if self.real else self.values("outputs")

    def run(self, outputs, feed):
        first = next(iter(feed.values()))
        event("run", value = float(first.flat[0]), inputs = {k: str(v.dtype) for k, v in feed.items()})
        if self.warm:
            if state().get("crash"):
                os._exit(3)
            if state().get("raises"):
                raise RuntimeError("/private/model.onnx")
            time.sleep(state().get("run_seconds", 0))
        self.warm = True
        busy["7"] += state().get("npu_ns", 130_000_000)
        if self.real:
            return self.real.run(outputs, feed)
        shapes = self.graph["outputs"]
        results = {}
        for name in outputs:
            if name == "y":
                results[name] = np.linspace(0, 1, 8, dtype = np.float32)[None].copy()
                results[name][0, 0] = state().get("score", 0.25)
            elif name == "vector":
                value = state().get("vector", -3.5)
                results[name] = np.full(shapes[name], value, np.dtype(state().get("dtype", "float32")))
            elif name == "count":
                results[name] = feed["mask"].sum(axis = 1, keepdims = True)
        return [results[name] for name in outputs]

if state().get("real"):
    sys.path[:0] = state()["runtime_paths"]
    import onnxruntime as real_ort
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
fix_graph = worker.fix_graph

def fix(source, target, spec):
    if source.read_bytes().startswith(b"{"):
        target.write_bytes(source.read_bytes())
    else:
        fix_graph(source, target, spec)

worker.fix_graph = fix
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
    graph = {"inputs": {"x": [1, 448, 448, 3]}, "outputs": {"y": [1, 8]}}
    (model / "model.onnx").write_text(json.dumps(graph))
    monkeypatch.setenv(xdna.RUNTIME_ENV, str(launcher))
    monkeypatch.setenv(xdna.CACHE_ENV, str(cache))
    monkeypatch.setattr(xdna, "runtime", lambda: xdna.Runtime(launcher, cache))
    host = xdna.Host()
    monkeypatch.setattr(xdna, "host", host)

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
        host = host,
        modes = lambda: [row["mode"] for row in events("start")],
    )
    host.close()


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


# A second model: two integer inputs, an unbounded float output and an integer output. A fixture,
# not a supported model.
TEXT = xdna.Model(
    wire.ModelSpec(
        id = "fixture/text-encoder",
        inputs = (
            wire.Tensor("tokens", "int64", (2, 6), "ids", low = 0, high = 9, warmup = 1),
            wire.Tensor("mask", "int64", (2, 6), "mask", low = 0, high = 1, warmup = 1),
        ),
        outputs = (
            wire.Tensor("embedding", "float32", (2, wire.AtMost(16)), "vector"),
            wire.Tensor("length", "int64", (2, 1), "count", low = 0, high = 6),
        ),
        min_npu_ns = 1_000_000,
    ),
    task = "Text encoding",
)
TOKENS = {
    "tokens": np.array([[2, 3, 4, 0, 0, 0], [5, 5, 0, 0, 0, 0]]),
    "mask": np.array([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]]),
}
PIXELS = np.zeros((1, 448, 448, 3), dtype = np.float32)


@pytest.fixture
def text(rig, tmp_path):
    directory = tmp_path / "text"
    directory.mkdir()
    graph = {
        # The graph's own order differs from the spec's.
        "inputs": {"mask": [2, 6], "ids": [2, 6]},
        "outputs": {"count": [2, 1], "vector": [2, 4]},
    }
    (directory / "model.onnx").write_text(json.dumps(graph))
    return directory


def test_named_typed_tensors_round_trip(rig, text):
    fails("not-prepared", rig.host.run, TEXT, text, TOKENS, Cancellation())
    ready = rig.host.prepare(TEXT, text, Cancellation())
    assert ready["shapes"] == {"embedding": (2, 4), "length": (2, 1)}
    results = rig.host.run(TEXT, text, TOKENS, Cancellation())
    assert list(results) == ["embedding", "length"]
    assert results["embedding"].dtype == np.float32 and (results["embedding"] == -3.5).all()
    assert results["length"].dtype == np.int64 and results["length"].tolist() == [[3], [2]]
    # The first inference of each session used this model's warmup.
    assert rig.events("run")[0] == {
        "event": "run",
        "pid": rig.events("compiled")[0]["pid"],
        "value": 1,
        "inputs": {"ids": "int64", "mask": "int64"},
    }


def test_switching_models_keeps_one_worker_and_both_artifacts(rig, text):
    host = rig.host
    first = xdna_tagging.prepare(rig.model, Cancellation())
    [(kind, instance, public, name)] = xdna_tagging.cached_models()
    assert (kind, public) == ("image-tagging", "SmilingWolf/wd-vit-tagger-v3")
    assert name == "NPU-assisted WD tagger"
    xdna_tagging.predict(rig.model, PIXELS, Cancellation())
    assert xdna_tagging.cached_models()[0][1] is instance

    second = host.prepare(TEXT, text, Cancellation())
    assert first["key"] != second["key"] and gone(instance.process.pid)
    assert xdna_tagging.status() == {} and xdna_tagging.cached_models() == []
    pid = host.resident(TEXT).worker.process.pid
    xdna_tagging.close()  # another adapter's worker is not its to stop
    assert host.status(TEXT)["key"] == second["key"] and not gone(pid)

    assert xdna_tagging.predict(rig.model, PIXELS, Cancellation())[0, 0] == 0.25
    assert gone(pid) and host.status(TEXT) == {}
    assert xdna_tagging.cached_models()[0][1] is not instance
    assert host.run(TEXT, text, TOKENS, Cancellation())["length"].tolist() == [[3], [2]]
    assert len(rig.events("compiled")) == 2
    host.close()
    assert host.status(TEXT) == {}


def test_monitor_reads_do_not_wait_for_a_busy_host(rig):
    assert xdna_tagging.cached_models() == []
    xdna_tagging.prepare(rig.model, Cancellation())
    with rig.host._lock, rig.host._build:
        assert len(xdna_tagging.cached_models()) == 1 and xdna_tagging.status()


def test_each_spec_has_its_own_artifact(rig, text):
    first = rig.host.prepare(TEXT, text, Cancellation())["key"]
    changed = replace(TEXT, spec = replace(TEXT.spec, min_npu_ns = 2_000_000))
    fails("not-prepared", rig.host.run, changed, text, TOKENS, Cancellation())
    assert rig.host.prepare(changed, text, Cancellation())["key"] != first
    # Host-side limits do not change the artifact.
    patient = replace(TEXT, infer_seconds = 99)
    rig.host.run(patient, text, TOKENS, Cancellation())
    assert len(rig.events("compiled")) == 2


def test_each_model_has_its_own_activity_threshold(rig, text):
    rig.configure(npu_ns = 1_000_000)
    rig.host.prepare(TEXT, text, Cancellation())
    fails("npu-idle", xdna_tagging.prepare, rig.model, Cancellation())
    rig.host.run(TEXT, text, TOKENS, Cancellation())
    rig.configure(npu_ns = 999_999)
    fails("npu-idle", rig.host.run, TEXT, text, TOKENS, Cancellation())
    assert rig.host.status(TEXT) == {}


@pytest.mark.parametrize("state", [{"vector": float("nan")}, {"dtype": "float64"}])
def test_outputs_must_match_the_spec(rig, text, state):
    rig.host.prepare(TEXT, text, Cancellation())
    rig.configure(**state)
    fails("output", rig.host.run, TEXT, text, TOKENS, Cancellation())
    assert rig.host.resident(TEXT) is None


@pytest.mark.parametrize(
    "change",
    [
        {"tokens": None},
        {"extra": np.zeros(1)},
        {"tokens": TOKENS["tokens"].tolist()},
        {"tokens": TOKENS["tokens"].astype(np.int32)},
        {"tokens": TOKENS["tokens"][:1]},
        {"tokens": TOKENS["tokens"] + 9},
        {"mask": TOKENS["mask"] - 1},
    ],
)
def test_inputs_must_match_the_spec_before_launch(rig, text, change):
    arrays = {name: value for name, value in {**TOKENS, **change}.items() if value is not None}
    fails("input", rig.host.run, TEXT, text, arrays, Cancellation())
    assert rig.modes() == []


def test_timeout_names_the_task(rig, text):
    rig.host.prepare(TEXT, text, Cancellation())
    rig.configure(run_seconds = 60)
    with pytest.raises(HTTPException) as caught:
        rig.host.run(replace(TEXT, infer_seconds = 0.2), text, TOKENS, Cancellation())
    assert (caught.value.status_code, caught.value.detail) == (504, "Text encoding timed out.")


def test_unsafe_specs_cannot_be_defined():
    tensor = TEXT.spec.inputs[0]
    for change in (
        {"name": ""},
        {"dtype": "object"},
        {"shape": (2, None)},
        {"shape": (0, 6)},
        {"shape": (1,) * 9},
        {"warmup": 0.5},
        {"high": float("inf")},
    ):
        with pytest.raises(ValueError):
            replace(tensor, **change)
    for change in (
        {"inputs": ()},
        {"inputs": (tensor, tensor)},
        {"inputs": (tensor, replace(tensor, name = "other", graph_name = None))},
        {"inputs": (replace(tensor, shape = (2, wire.AtMost(6))),)},
        {"inputs": (replace(tensor, warmup = 10),)},
        {"inputs": (replace(tensor, shape = (wire.MAX_BYTES,)),)},
        {"min_npu_ns": 0},
    ):
        with pytest.raises(ValueError):
            replace(TEXT.spec, **change)


def test_specs_and_tensors_survive_the_wire():
    raw = json.loads(json.dumps(asdict(TEXT.spec)))
    assert wire.parse_spec(raw) == TEXT.spec
    tensors = (wire.Tensor("a", "float16", ()), wire.Tensor("b", "bool", (2, 2), "b"))
    arrays = {"a": np.array(1.5, np.float16), "b": np.array([[True, False], [False, True]])}
    payload = wire.pack(tensors, arrays)
    result = wire.unpack(tensors, [(), (2, 2)], payload)
    assert result["a"] == 1.5 and np.array_equal(result["b"], arrays["b"])
    assert not result["b"].flags.writeable
    for bad in (payload[:-1], payload + b"0"):
        with pytest.raises(ValueError):
            wire.unpack(tensors, [(), (2, 2)], bad)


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


def text_graph(
    path,
    batch = "batch",
    mask_batch = "batch",
    kind = "INT64",
    width = 4,
    extra = False,
):
    """Mask token vectors and sum them, with symbolic batch and sequence dimensions."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    value = helper.make_tensor_value_info
    outputs = [
        value("count", TensorProto.INT64, [batch, 1]),
        value("vector", TensorProto.FLOAT, [batch, width]),
    ]
    if extra:
        outputs.append(value("weights", TensorProto.FLOAT, [batch, "sequence"]))
    table = np.arange(40, dtype = np.float32).reshape(10, 4) - 20
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "ids"], ["vectors"]),
            helper.make_node("Cast", ["mask"], ["weights"], to = TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["weights", "last"], ["wide"]),
            helper.make_node("Mul", ["vectors", "wide"], ["masked"]),
            helper.make_node("ReduceSum", ["masked", "one"], ["vector"], keepdims = 0),
            helper.make_node("ReduceSum", ["mask", "one"], ["count"], keepdims = 1),
        ],
        "text",
        [
            value("mask", TensorProto.INT64, [mask_batch, "sequence"]),
            value("ids", getattr(TensorProto, kind), [batch, "sequence"]),
        ],
        outputs,
        [
            numpy_helper.from_array(table, "table"),
            numpy_helper.from_array(np.array([2]), "last"),
            numpy_helper.from_array(np.array([1]), "one"),
        ],
    )
    onnx.save(
        helper.make_model(graph, opset_imports = [helper.make_opsetid("", 17)], ir_version = 8), path
    )


def test_a_real_multi_tensor_graph_runs_end_to_end(rig, tmp_path):
    """The real rewrite and ONNX Runtime on the CPU, with only NPU time simulated."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    directory = tmp_path / "real"
    directory.mkdir()
    text_graph(directory / "model.onnx")
    # The isolated worker drops PYTHONPATH. Pass just the installed test
    # dependencies to its launcher, including installs outside the base venv.
    rig.configure(
        real = True,
        runtime_paths = [str(Path(module.__file__).parent.parent) for module in (ort, onnx)],
    )
    ready = rig.host.prepare(TEXT, directory, Cancellation())
    assert ready["shapes"] == {"embedding": (2, 4), "length": (2, 1)}
    results = rig.host.run(TEXT, directory, TOKENS, Cancellation())
    # Rows 2 + 3 + 4 and 5 + 5 of the table.
    assert results["embedding"].tolist() == [[-24, -21, -18, -15], [0, 2, 4, 6]]
    assert results["length"].tolist() == [[3], [2]]


def test_symbolic_dimensions_take_the_spec_shape(tmp_path):
    onnx = pytest.importorskip("onnx")
    text_graph(tmp_path / "in.onnx")
    wire.fix_graph(tmp_path / "in.onnx", tmp_path / "out.onnx", TEXT.spec)
    graph = onnx.load(tmp_path / "out.onnx").graph
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in (*graph.input, *graph.output, *graph.value_info)
    }
    assert shapes["ids"] == shapes["mask"] == [2, 6]
    assert shapes["vector"] == [2, 4] and shapes["masked"] == [2, 6, 4]


@pytest.mark.parametrize(
    "change",
    [
        {"batch": 3},
        {"kind": "INT32"},
        {"width": 17},  # above AtMost(16)
        {"width": "width"},  # AtMost needs a size from the graph
        {"mask_batch": "sequence"},  # one symbol, two sizes
        {"extra": True},  # not in the spec
    ],
)
def test_graphs_that_differ_from_the_spec_are_refused(tmp_path, change):
    text_graph(tmp_path / "in.onnx", **change)
    with pytest.raises(wire.WorkerError, match = "model"):
        wire.fix_graph(tmp_path / "in.onnx", tmp_path / "out.onnx", TEXT.spec)
    assert not (tmp_path / "out.onnx").exists()
