# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One ONNX model on an AMD XDNA 2 NPU. Runs as a script inside the owner's Ryzen AI environment.

Never import Studio here: this interpreter has only the standard library, NumPy, ONNX and AMD's
ONNX Runtime. The host imports this module for model specs and the wire format, so keep the top
level stdlib-only.

One process does one job, named by its first argument:
  compile  fix the graph, compile it for the NPU and record a draft
  seal     reopen the draft in a fresh process and commit it if the NPU runs it
  serve    open a committed artifact and answer predictions until the socket closes
"""

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROVIDER = "VitisAIExecutionProvider"
MEMLOCK = 5 * 1024**3
# Part of the cache key. Raise it when the graph rewrite or session options change.
RECIPE = 2

MAX_TENSORS = 16  # per direction
MAX_RANK = 8
MAX_BYTES = 64 * 1024**2  # per direction
# NumPy name: (ONNX name, bytes per element)
DTYPES = {
    "float32": ("FLOAT", 4),
    "float16": ("FLOAT16", 2),
    "int64": ("INT64", 8),
    "int32": ("INT32", 4),
    "int8": ("INT8", 1),
    "uint8": ("UINT8", 1),
    "bool": ("BOOL", 1),
}

ERRORS = frozenset(
    {
        "busy",  # another process is using or building this artifact
        "cache-dir",
        "cache-empty",
        "device",
        "input",
        "internal",
        "memlock",
        "model",
        "npu-idle",  # inference finished without enough NPU time
        "output",
        "provider",
        "not-prepared",
        "xrt",
    }
)


class WorkerError(Exception):
    """Carries only a code from ERRORS. Runtime messages can contain the owner's paths."""


# Specs: data that server code writes and the host sends to the worker. Never build one from a request.


@dataclass(frozen = True)
class AtMost:
    """An output dimension that the graph itself fixes, up to `limit`."""

    limit: int


@dataclass(frozen = True)
class Tensor:
    name: str  # what callers use
    dtype: str  # a key of DTYPES
    shape: tuple  # ints, which also replace symbolic dimensions in the graph, or AtMost
    graph_name: str | None = None  # None takes the only tensor on its side of the graph
    low: float | None = None  # inclusive bounds on every element
    high: float | None = None
    warmup: float = 0  # inputs only: fills the inference that proves NPU use on every open

    def __post_init__(self):
        sizes = [d.limit if isinstance(d, AtMost) else d for d in self.shape]
        bounds = [value for value in (self.low, self.high) if value is not None]
        valid = (
            0 < len(self.name) <= 128
            and self.dtype in DTYPES
            and isinstance(self.shape, tuple)
            and len(sizes) <= MAX_RANK
            and all(type(size) is int and size > 0 for size in sizes)
            and all(math.isfinite(value) for value in (*bounds, self.warmup))
            and (self.dtype.startswith("float") or type(self.warmup) is int)
        )
        if not valid:
            raise ValueError(f"Invalid tensor spec {self.name!r}")

    @property
    def max_bytes(self):
        sizes = (d.limit if isinstance(d, AtMost) else d for d in self.shape)
        return math.prod(sizes) * DTYPES[self.dtype][1]

    def fits(self, shape):
        """Whether a fully static shape is one that this spec allows."""
        return len(shape) == len(self.shape) and all(
            type(size) is int
            and (0 < size <= want.limit if isinstance(want, AtMost) else size == want)
            for size, want in zip(shape, self.shape)
        )

    def accepts(self, array):
        """Whether an array has this dtype and shape and only finite values within bounds."""
        import numpy as np
        return bool(
            isinstance(array, np.ndarray)
            and array.dtype == np.dtype(self.dtype)
            and self.fits(array.shape)
            and (array.dtype.kind != "f" or np.isfinite(array).all())
            and (self.low is None or (array >= self.low).all())
            and (self.high is None or (array <= self.high).all())
        )


@dataclass(frozen = True)
class ModelSpec:
    id: str  # public name, never a path
    inputs: tuple
    outputs: tuple
    # Refuse an inference with less NPU time. Measure the model on the device and choose a value
    # that a mostly-CPU run cannot reach.
    min_npu_ns: int

    def __post_init__(self):
        for side in (self.inputs, self.outputs):
            valid = (
                isinstance(side, tuple)
                and 0 < len(side) <= MAX_TENSORS
                and len({tensor.name for tensor in side}) == len(side)
                and (len(side) == 1 or all(tensor.graph_name for tensor in side))
                and sum(tensor.max_bytes for tensor in side) <= MAX_BYTES
            )
            if not valid:
                raise ValueError(f"Invalid tensors in the spec of {self.id!r}")
        for tensor in self.inputs:
            low = -math.inf if tensor.low is None else tensor.low
            high = math.inf if tensor.high is None else tensor.high
            if any(isinstance(d, AtMost) for d in tensor.shape) or not low <= tensor.warmup <= high:
                raise ValueError(f"Invalid input {tensor.name!r} in the spec of {self.id!r}")
        if type(self.min_npu_ns) is not int or self.min_npu_ns <= 0:
            raise ValueError(f"{self.id!r} needs a positive NPU time")

    @property
    def input_bytes(self):
        return sum(tensor.max_bytes for tensor in self.inputs)

    @property
    def max_output_bytes(self):
        return sum(tensor.max_bytes for tensor in self.outputs)


def parse_spec(raw):
    """Undo asdict() and JSON."""

    def tensor(fields):
        shape = tuple(AtMost(**d) if isinstance(d, dict) else d for d in fields["shape"])
        return Tensor(**{**fields, "shape": shape})

    sides = {side: tuple(map(tensor, raw[side])) for side in ("inputs", "outputs")}
    return ModelSpec(**{**raw, **sides})


def pack(tensors, arrays):
    """Raw C-order bytes in spec order. Both ends know every dtype and shape."""
    return b"".join(arrays[tensor.name].tobytes() for tensor in tensors)


def unpack(tensors, shapes, payload):
    """Read-only arrays by name. ValueError if the size is not exactly that of the shapes."""
    import numpy as np

    arrays, offset = {}, 0
    for tensor, shape in zip(tensors, shapes, strict = True):
        count = math.prod(shape)
        array = np.frombuffer(payload, dtype = tensor.dtype, count = count, offset = offset)
        arrays[tensor.name] = array.reshape(shape)
        offset += array.nbytes
    if offset != len(payload):
        raise ValueError("Wrong payload size")
    return arrays


# Wire format: a length-prefixed JSON header, then `bytes` raw tensor bytes. Nothing is unpickled.


def send(
    sock,
    header,
    payload = b"",
):
    head = json.dumps({**header, "bytes": len(payload)}).encode()
    sock.sendall(struct.pack("!I", len(head)) + head)
    if payload:
        sock.sendall(payload)


def receive(read, limit):
    """Read one frame through read(count), which must return exactly that many bytes."""
    (length,) = struct.unpack("!I", read(4))
    if length > 65536:
        raise ValueError("Oversized header")
    header = json.loads(read(length))
    size = header["bytes"]
    if type(size) is not int or not 0 <= size <= limit:
        raise ValueError("Oversized payload")
    return header, read(size)


def exact_reader(sock):
    def read(count):
        data = bytearray()
        while len(data) < count:
            chunk = sock.recv(min(count - len(data), 1 << 20))
            if not chunk:
                raise EOFError
            data += chunk
        return bytes(data)

    return read


# Identity: anything that can make a compiled artifact incompatible belongs in the key.


def digest(path):
    with open(path, "rb") as handle:
        # Only the owner's runtime calls this, on Python 3.12.
        return hashlib.file_digest(handle, "sha256").hexdigest()  # novermin


def read_text(path):
    try:
        return path.read_text(encoding = "utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


def device_identity(sysfs = Path("/sys")):
    """The first XDNA 2 device, its firmware and its kernel driver."""
    for device in sorted(sysfs.glob("class/accel/accel*/device")):
        if [read_text(device / name) for name in ("vendor", "device")] == ["0x1022", "0x17f0"]:
            fields = ("device", "revision", "vbnv", "fw_version")
            return {name: read_text(device / name) for name in fields} | {
                "kernel": os.uname().release,
                "driver": [
                    read_text(sysfs / "module/amdxdna" / name) for name in ("version", "srcversion")
                ],
            }
    raise WorkerError("device")


def xrt_identity():
    """Hash the XRT libraries the loader really resolves, including the NPU plugin beside them."""
    import ctypes

    try:
        ctypes.CDLL("libxrt_coreutil.so.2")
        maps = Path("/proc/self/maps").read_text(encoding = "utf-8")
    except OSError:
        raise WorkerError("xrt") from None
    found = re.search(r"(/.*)/libxrt_coreutil\.so[^/\n]*$", maps, re.MULTILINE)
    if not found:
        raise WorkerError("xrt")
    libraries = {path.resolve() for path in Path(found[1]).glob("libxrt*.so*")}
    return {path.name: digest(path) for path in sorted(libraries) if path.is_file()}


def runtime_identity():
    from importlib.metadata import distributions

    import onnxruntime as ort

    if PROVIDER not in ort.get_available_providers():
        raise WorkerError("provider")
    return {
        "python": sys.version,
        "onnxruntime": ort.__version__,
        # The compiler spans several wheels, so any package change starts a new artifact.
        "packages": sorted({f"{d.name}=={d.version}" for d in distributions()}),
    }


def identity(model, spec):
    return {
        "recipe": RECIPE,
        "model": digest(model),
        "spec": asdict(spec),
        "runtime": runtime_identity(),
        "xrt": xrt_identity(),
        "device": device_identity(),
    }


def cache_key(facts):
    return hashlib.sha256(json.dumps(facts, sort_keys = True).encode()).hexdigest()[:32]


# Artifact: <root>/<key>/{model.onnx,compiled/...} with a draft.json, then a manifest.json.


def check_root(root):
    try:
        info = root.stat()
    except OSError:
        raise WorkerError("cache-dir") from None
    # The runtime loads compiled binaries from here.
    if not root.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise WorkerError("cache-dir")


@contextlib.contextmanager
def locked(root, key, exclusive):
    """Hold the artifact for this process's lifetime, so nothing rebuilds it underneath a reader."""
    import fcntl
    with open(root / f"{key}.lock", "w", encoding = "utf-8") as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkerError("busy") from None
        yield


def artifact_files(directory):
    paths = [directory / "model.onnx", *(directory / "compiled").rglob("*")]
    return {str(p.relative_to(directory)): digest(p) for p in sorted(paths) if p.is_file()}


def write_record(directory, name, record):
    temporary = directory / (name + ".tmp")
    with open(temporary, "w", encoding = "utf-8") as handle:
        json.dump(record, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(directory / name)


def verify_record(directory, name, key):
    try:
        record = json.loads((directory / name).read_text(encoding = "utf-8"))
        files = record["files"]
        intact = (
            record["key"] == key
            and "model.onnx" in files
            and all(digest(directory / path) == expected for path, expected in files.items())
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        intact = False
    if not intact:
        raise WorkerError("not-prepared")
    return files


def bind(tensors, values):
    """The graph value for each spec tensor. The graph must have exactly these values."""
    by_name = {value.name: value for value in values}
    names = [tensor.graph_name or next(iter(by_name), None) for tensor in tensors]
    if len(values) != len(tensors) or set(names) != set(by_name):
        raise WorkerError("model")
    return [by_name[name] for name in names]


def fix_graph(source, target, spec):
    """Give every input and output its spec shape and require static shapes throughout."""
    import onnx

    def shape(value):
        if not value.type.tensor_type.HasField("shape"):
            return [None]
        dims = value.type.tensor_type.shape.dim
        return [d.dim_value if d.HasField("dim_value") else None for d in dims]

    model = onnx.load(str(source), load_external_data = False)
    graph = model.graph
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer):
        raise WorkerError("model")
    symbols = {}
    for tensor, value in (
        *zip(spec.inputs, bind(spec.inputs, graph.input)),
        *zip(spec.outputs, bind(spec.outputs, graph.output)),
    ):
        declared = value.type.tensor_type
        if declared.elem_type != getattr(onnx.TensorProto, DTYPES[tensor.dtype][0]):
            raise WorkerError("model")
        for dim, size in zip(declared.shape.dim, tensor.shape):
            if dim.HasField("dim_value") or isinstance(size, AtMost):
                continue
            # One symbol is one size, wherever it appears.
            if dim.dim_param and symbols.setdefault(dim.dim_param, size) != size:
                raise WorkerError("model")
            dim.dim_value = size
        # Also refuses another rank, another fixed size and an unresolved AtMost.
        if not tensor.fits(shape(value)):
            raise WorkerError("model")
    # Stale symbolic shapes must not survive. Strict mode also rejects a wrong declared output.
    del graph.value_info[:]
    try:
        model = onnx.shape_inference.infer_shapes(
            model, check_type = True, strict_mode = True, data_prop = True
        )
        onnx.checker.check_model(model)
    except (onnx.shape_inference.InferenceError, onnx.checker.ValidationError):
        raise WorkerError("model") from None
    known = {v.name: shape(v) for v in (*model.graph.value_info, *model.graph.output)}
    outputs = [name for node in model.graph.node for name in node.output if name]
    if any(None in known.get(name, [None]) for name in outputs):
        raise WorkerError("model")
    onnx.save(model, str(target))


# Execution


def npu_clients(fdinfo = Path("/proc/self/fdinfo")):
    """NPU busy nanoseconds per DRM client of this process. Descriptors can share a client."""
    clients = {}
    for path in fdinfo.glob("*"):
        text = read_text(path)
        if not text or "drm-engine-npu" not in text:
            continue
        fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        if fields.get("drm-driver", "").strip().startswith("amdxdna"):
            # Same counter through each descriptor, so keep the latest reading.
            busy = int(fields["drm-engine-npu"].split()[0])
            client = fields["drm-client-id"].strip()
            clients[client] = max(busy, clients.get(client, 0))
    return clients


def npu_delta(before, after):
    return sum(max(0, busy - before.get(client, 0)) for client, busy in after.items())


@dataclass(frozen = True)
class Session:
    run: object
    spec: ModelSpec
    inputs: tuple  # graph names in spec order
    outputs: tuple
    shapes: tuple  # resolved output shapes in spec order


def open_session(directory, spec):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "model.onnx"),
        sess_options = options,
        providers = [
            (PROVIDER, {"cacheDir": str(directory), "cacheKey": "compiled"}),
        ],
        # ORT otherwise prints a provider error and quietly retries on the CPU.
        enable_fallback = 0,
    )
    # Necessary but not sufficient. Every inference also has to show NPU time.
    if session.get_providers()[:1] != [PROVIDER]:
        raise WorkerError("provider")
    session.disable_fallback()
    sources, results = (
        bind(spec.inputs, session.get_inputs()),
        bind(spec.outputs, session.get_outputs()),
    )
    for tensor, value in (*zip(spec.inputs, sources), *zip(spec.outputs, results)):
        if not tensor.fits(value.shape):
            raise WorkerError("model")
    return Session(
        session.run,
        spec,
        tuple(value.name for value in sources),
        tuple(value.name for value in results),
        tuple(tuple(value.shape) for value in results),
    )


def infer(session, arrays):
    """Return (outputs by name, NPU nanoseconds), or raise if the NPU did not do the work."""
    spec = session.spec
    feed = {name: arrays[tensor.name] for name, tensor in zip(session.inputs, spec.inputs)}
    before = npu_clients()
    results = session.run(list(session.outputs), feed)
    busy = npu_delta(before, npu_clients())
    if busy < spec.min_npu_ns:
        raise WorkerError("npu-idle")
    for tensor, shape, result in zip(spec.outputs, session.shapes, results, strict = True):
        if not tensor.accepts(result) or result.shape != shape:
            raise WorkerError("output")
    return {tensor.name: result for tensor, result in zip(spec.outputs, results)}, busy


def opened(directory, spec):
    """Open a session and prove acceleration with the warmup inputs before anyone relies on it."""
    import numpy as np

    session = open_session(directory, spec)
    warmup = {t.name: np.full(t.shape, t.warmup, dtype = t.dtype) for t in spec.inputs}
    _, busy = infer(session, warmup)
    return session, busy


def compile_artifact(model, root, spec):
    facts = identity(model, spec)
    key = cache_key(facts)
    directory = root / key
    with locked(root, key, exclusive = True):
        # Compiled files may embed this path, so build in place. The manifest is the commit.
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(mode = 0o700)
        fix_graph(model, directory / "model.onnx", spec)
        opened(directory, spec)  # Closed again here, so the cache is complete before it is hashed.
        files = artifact_files(directory)
        if len(files) < 2:
            raise WorkerError("cache-empty")
        write_record(directory, "draft.json", {"key": key, "identity": facts, "files": files})
    return {"key": key}


def seal_artifact(model, root, spec):
    facts = identity(model, spec)
    key = cache_key(facts)
    directory = root / key
    with locked(root, key, exclusive = True):
        files = verify_record(directory, "draft.json", key)
        _, busy = opened(directory, spec)
        # The runtime may rewrite reports or logs on each open. Later opens check only the rest.
        after = artifact_files(directory)
        stable = {path: value for path, value in files.items() if after.get(path) == value}
        if "model.onnx" not in stable or len(stable) < 2:
            raise WorkerError("cache-empty")
        write_record(directory, "manifest.json", {"key": key, "identity": facts, "files": stable})
    return {"key": key, "npu_ns": busy}


def serve(model, root, spec, sock):
    key = cache_key(identity(model, spec))
    directory = root / key
    if not directory.is_dir():
        raise WorkerError("not-prepared")
    with locked(root, key, exclusive = False):
        verify_record(directory, "manifest.json", key)
        session, busy = opened(directory, spec)
        send(sock, {"ok": True, "key": key, "outputs": session.shapes, "npu_ns": busy})
        read = exact_reader(sock)
        shapes = [tensor.shape for tensor in spec.inputs]
        while True:
            try:
                _, payload = receive(read, spec.input_bytes)
            except EOFError:
                return
            try:
                arrays = unpack(spec.inputs, shapes, payload)
            except ValueError:
                raise WorkerError("input") from None
            results, busy = infer(session, arrays)
            send(sock, {"ok": True, "npu_ns": busy}, pack(spec.outputs, results))


def limit_locked_memory():
    """Use the verified 5 GiB cap. Only the owner can raise the hard limit this inherits."""
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if hard != resource.RLIM_INFINITY and hard < MEMLOCK:
        raise WorkerError("memlock")
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (MEMLOCK, MEMLOCK))


def main(mode, fd):
    os.umask(0o077)
    sock = socket.socket(fileno = int(fd))
    os.set_inheritable(sock.fileno(), False)
    try:
        # Paths arrive here, not in argv, which other local users can list.
        job, _ = receive(exact_reader(sock), 0)
        model, root, spec = Path(job["model"]), Path(job["cache"]), parse_spec(job["spec"])
        check_root(root)
        limit_locked_memory()
        if mode == "serve":
            serve(model, root, spec, sock)
        else:
            job = {"compile": compile_artifact, "seal": seal_artifact}[mode]
            send(sock, {"ok": True, **job(model, root, spec)})
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return 0
    except Exception as exc:
        code = str(exc) if isinstance(exc, WorkerError) else "internal"
        with contextlib.suppress(OSError):
            send(sock, {"ok": False, "error": code, "type": type(exc).__name__})
        # The owner's --verbose run is the only one with a stderr to read.
        import traceback

        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    # Skip interpreter teardown: the reply is sent and vendor destructors can hang.
    status = main(*sys.argv[1:])
    with contextlib.suppress(OSError):
        sys.stderr.flush()
    os._exit(status)
