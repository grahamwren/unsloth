# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""WD ViT v3 on an AMD XDNA 2 NPU. Runs as a script inside the owner's Ryzen AI environment.

Never import Studio here: this interpreter has only the standard library, NumPy, ONNX and AMD's
ONNX Runtime. The host imports this module for the wire format, so keep the top level stdlib-only.

One process does one job, named by its first argument:
  compile  fix the graph, compile it for the NPU and record a draft
  seal     reopen the draft in a fresh process and commit it if the NPU runs it
  serve    open a committed artifact and answer predictions until the socket closes
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import sys
from pathlib import Path

SIZE = 448
SHAPE = (1, SIZE, SIZE, 3)
INPUT_BYTES = SIZE * SIZE * 3 * 4
PROVIDER = "VitisAIExecutionProvider"
MEMLOCK = 5 * 1024**3
# A full inference keeps the NPU busy for about 130 ms. Far less means the CPU did the work.
MIN_NPU_NS = 30_000_000
# Part of the cache key. Raise it when the graph rewrite or session options change.
RECIPE = 1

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


# Wire format: a length-prefixed JSON header, then `bytes` raw float32 bytes. Nothing is unpickled.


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
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_text(path):
    try:
        return path.read_text().strip()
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
        maps = Path("/proc/self/maps").read_text()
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


def identity(model):
    return {
        "recipe": RECIPE,
        "model": digest(model),
        "shape": SHAPE,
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
    with open(root / f"{key}.lock", "w") as handle:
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
    with open(temporary, "w") as handle:
        json.dump(record, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(directory / name)


def verify_record(directory, name, key):
    try:
        record = json.loads((directory / name).read_text())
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


def fix_batch(source, target):
    """Set the input and output batch to 1 and require static shapes throughout the graph."""
    import onnx

    def shape(value):
        dims = value.type.tensor_type.shape.dim
        return [d.dim_value if d.HasField("dim_value") else None for d in dims]

    model = onnx.load(str(source), load_external_data = False)
    graph = model.graph
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer):
        raise WorkerError("model")
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise WorkerError("model")
    for value, rank in ((graph.input[0], 4), (graph.output[0], 2)):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT or len(tensor.shape.dim) != rank:
            raise WorkerError("model")
        if shape(value)[0] not in (None, 1):
            raise WorkerError("model")
        tensor.shape.dim[0].dim_value = 1
    labels = shape(graph.output[0])[1]
    if tuple(shape(graph.input[0])) != SHAPE or not labels:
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


def open_session(directory):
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
    (source,), (output,) = session.get_inputs(), session.get_outputs()
    if tuple(source.shape) != SHAPE or len(output.shape) != 2 or output.shape[0] != 1:
        raise WorkerError("model")
    return session, source.name, output.shape[1]


def infer(session, name, labels, pixels):
    """Return (scores, NPU nanoseconds), or raise if the NPU did not do the work."""
    import numpy as np

    before = npu_clients()
    (scores,) = session.run(None, {name: pixels})
    busy = npu_delta(before, npu_clients())
    if busy < MIN_NPU_NS:
        raise WorkerError("npu-idle")
    if scores.shape != (1, labels) or scores.dtype != np.float32:
        raise WorkerError("output")
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise WorkerError("output")
    return scores, busy


def opened(directory):
    """Open a session and prove acceleration with one blank image before anyone relies on it."""
    import numpy as np

    session, name, labels = open_session(directory)
    _, busy = infer(session, name, labels, np.full(SHAPE, 255, dtype = np.float32))
    return session, name, labels, busy


def compile_artifact(model, root):
    facts = identity(model)
    key = cache_key(facts)
    directory = root / key
    with locked(root, key, exclusive = True):
        # Compiled files may embed this path, so build in place. The manifest is the commit.
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(mode = 0o700)
        fix_batch(model, directory / "model.onnx")
        opened(directory)  # Closed again here, so the cache is complete before it is hashed.
        files = artifact_files(directory)
        if len(files) < 2:
            raise WorkerError("cache-empty")
        write_record(directory, "draft.json", {"key": key, "identity": facts, "files": files})
    return {"key": key}


def seal_artifact(model, root):
    facts = identity(model)
    key = cache_key(facts)
    directory = root / key
    with locked(root, key, exclusive = True):
        files = verify_record(directory, "draft.json", key)
        busy = opened(directory)[-1]
        # The runtime may rewrite reports or logs on each open. Later opens check only the rest.
        after = artifact_files(directory)
        stable = {path: value for path, value in files.items() if after.get(path) == value}
        if "model.onnx" not in stable or len(stable) < 2:
            raise WorkerError("cache-empty")
        write_record(directory, "manifest.json", {"key": key, "identity": facts, "files": stable})
    return {"key": key, "npu_ns": busy}


def serve(model, root, sock):
    import numpy as np

    key = cache_key(identity(model))
    directory = root / key
    if not directory.is_dir():
        raise WorkerError("not-prepared")
    with locked(root, key, exclusive = False):
        verify_record(directory, "manifest.json", key)
        session, name, labels, busy = opened(directory)
        send(sock, {"ok": True, "key": key, "labels": labels, "npu_ns": busy})
        read = exact_reader(sock)
        while True:
            try:
                _, payload = receive(read, INPUT_BYTES)
            except EOFError:
                return
            if len(payload) != INPUT_BYTES:
                raise WorkerError("input")
            pixels = np.frombuffer(payload, dtype = np.float32).reshape(SHAPE)
            scores, busy = infer(session, name, labels, pixels)
            send(sock, {"ok": True, "npu_ns": busy}, scores.tobytes())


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
        model, root = Path(job["model"]), Path(job["cache"])
        check_root(root)
        limit_locked_memory()
        if mode == "serve":
            serve(model, root, sock)
        else:
            job = {"compile": compile_artifact, "seal": seal_artifact}[mode]
            send(sock, {"ok": True, **job(model, root)})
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
