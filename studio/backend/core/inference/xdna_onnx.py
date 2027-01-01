# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in NPU-assisted ONNX inference on AMD XDNA 2. See studio/XDNA_ONNX.md.

Adapters in server code define a Model and call `host`. run() returns the model's outputs or
raises. It never compiles and never falls back to the CPU. prepare() compiles once per graph,
spec, runtime and device.
"""

import contextlib
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from fastapi import HTTPException

from core.inference import xdna_onnx_worker as wire
from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
    spawn_on_lifetime_thread,
)

RUNTIME_ENV = "UNSLOTH_XDNA_RUNTIME"
CACHE_ENV = "UNSLOTH_XDNA_CACHE_DIR"

CANCEL_GRACE = 2  # let a running inference finish, which keeps the worker warm
IDLE_SECONDS = 300
EXIT_SECONDS = 5

log = logging.getLogger(__name__)


class XdnaError(RuntimeError):
    """The NPU path is unavailable. `code` is safe to log and never contains a path."""

    def __init__(self, code):
        self.code = code
        super().__init__(f"XDNA inference unavailable ({code})")


@dataclass(frozen = True)
class Model:
    """A spec and the host-side limits, which do not affect the compiled artifact."""

    spec: wire.ModelSpec
    task: str = "NPU inference"  # starts the client-visible timeout message
    compile_seconds: float = 900
    open_seconds: float = 60  # keep this below the compile time, so a silent recompile fails
    infer_seconds: float = 30  # other NPU clients can delay an inference


@dataclass(frozen = True)
class Runtime:
    launcher: Path
    cache: Path


def runtime():
    """The owner's configuration, or None when it is unset, invalid or not on Linux."""
    launcher, cache = (os.environ.get(name) for name in (RUNTIME_ENV, CACHE_ENV))
    if not (sys.platform == "linux" and launcher and cache):
        return None
    launcher, cache = Path(launcher), Path(cache)
    valid = (
        launcher.is_absolute()
        and launcher.is_file()
        and os.access(launcher, os.X_OK)
        and cache.is_absolute()
        and cache.is_dir()
    )
    return Runtime(launcher, cache) if valid else None


def worker_env(cache):
    """Studio's environment holds secrets and its own library paths. Pass neither."""
    env = {
        name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "TZ") if name in os.environ
    }
    scratch = cache / "home"
    scratch.mkdir(mode = 0o700, exist_ok = True)
    return env | {
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "USER": "studio",
        "LOGNAME": "studio",
        "PYTHONNOUSERSITE": "1",
    }


class Worker:
    """One child process and its socket. Every wait has a deadline and honors cancellation."""

    def __init__(
        self,
        mode,
        config,
        model,
        path,
        verbose = False,
    ):
        self.model = model
        self.sock, child = socket.socketpair()
        stream = None if verbose else subprocess.DEVNULL
        with child:

            def spawn():
                return subprocess.Popen(
                    # -P keeps this package's modules from shadowing the runtime's.
                    [str(config.launcher), "-P", "-B", wire.__file__, mode, str(child.fileno())],
                    stdin = subprocess.DEVNULL,
                    stdout = stream,
                    stderr = stream,
                    env = worker_env(config.cache),
                    cwd = "/",
                    pass_fds = (child.fileno(),),
                    start_new_session = True,
                    **child_popen_kwargs(),
                )

            try:
                # Linux ties the child to the thread that forks it, and request threads end.
                self.process = spawn_on_lifetime_thread(spawn)
            except OSError:
                self.sock.close()
                raise XdnaError("launcher") from None
        adopt_pid(self.process.pid)
        if is_process_shutting_down():
            self.close()
            raise XdnaError("shutdown")
        # Small enough for the socket buffer, so this cannot block on a slow launcher.
        self._send({"model": str(path), "cache": str(config.cache), "spec": asdict(model.spec)})

    def _send(
        self,
        header,
        payload = b"",
    ):
        self.sock.settimeout(EXIT_SECONDS)
        try:
            wire.send(self.sock, header, payload)
        except OSError:
            pass  # A worker that failed has already queued its reason, which reply() reads.

    def reply(
        self,
        seconds,
        cancellation,
        grace = 0,
    ):
        deadline = time.monotonic() + seconds
        cancelled_at = None
        self.sock.settimeout(0.05)

        def read(count):
            nonlocal cancelled_at
            data = bytearray()
            while len(data) < count:
                now = time.monotonic()
                if cancellation.cancelled or is_process_shutting_down():
                    cancelled_at = cancelled_at or now
                    if now >= cancelled_at + grace:
                        cancellation.check()
                        raise XdnaError("shutdown")
                if now >= deadline:
                    raise HTTPException(504, f"{self.model.task} timed out.")
                try:
                    chunk = self.sock.recv(min(count - len(data), 1 << 20))
                except TimeoutError:
                    continue
                if not chunk:
                    raise EOFError
                data += chunk
            return bytes(data)

        try:
            header, payload = wire.receive(read, self.model.spec.max_output_bytes)
        except (EOFError, OSError, ValueError, KeyError, TypeError):
            raise XdnaError("worker-exited") from None
        if header.get("ok") is not True:
            code = header.get("error")
            raise XdnaError(code if code in wire.ERRORS else "internal")
        return header, payload

    def request(self, payload):
        self._send({}, payload)

    def alive(self):
        return self.process.poll() is None

    def close(self, graceful = False):
        """Stop the whole process group. Returns False if the kernel has not released it yet."""
        self.sock.close()  # The worker exits at end of file.
        if graceful:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(EXIT_SECONDS)
        # The compiler can start helpers that outlive the leader.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, signal.SIGKILL)
        try:
            self.process.wait(EXIT_SECONDS)
        except subprocess.TimeoutExpired:
            return False
        forget_pid(self.process.pid)
        return True


@dataclass
class Resident:
    """The warm worker. The monitor reads it without the lock, so replace it as one object."""

    worker: Worker
    stamp: tuple
    key: str
    shapes: dict  # resolved output shapes by name
    npu_ns: int

    def status(self):
        return {"key": self.key, "shapes": dict(self.shapes), "npu_ns": self.npu_ns}


def _stamp(config, model, path):
    info = path.stat()
    return config, model.spec, str(path), info.st_ino, info.st_size, info.st_mtime_ns


@contextlib.contextmanager
def _acquire(lock, cancellation):
    while not lock.acquire(timeout = 0.05):
        cancellation.check()
    try:
        cancellation.check()
        yield
    finally:
        lock.release()


class Host:
    """At most one serving worker and one build worker, whichever models they run.

    Opening another model stops the resident one first, so their NPU memory never adds up.
    """

    def __init__(self):
        self._lock = threading.Lock()  # serving worker
        self._build = threading.Lock()
        self._resident = None
        self._stuck = []
        self._idle = None

    def _launch(
        self,
        mode,
        config,
        model,
        path,
        verbose = False,
    ):
        self._stuck = [worker for worker in self._stuck if worker.alive()]
        if self._stuck:
            # A process blocked in the driver still owns the NPU context and its memory.
            raise XdnaError("stuck")
        if is_process_shutting_down():
            raise XdnaError("shutdown")
        return Worker(mode, config, model, path, verbose)

    def _discard(
        self,
        worker,
        graceful = False,
    ):
        if not worker.close(graceful):
            self._stuck.append(worker)

    def _stop(self, graceful = False):
        resident, self._resident = self._resident, None
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        if resident is not None:
            self._discard(resident.worker, graceful)

    def _open(
        self,
        config,
        model,
        path,
        cancellation,
        verbose = False,
    ):
        stamp = _stamp(config, model, path)
        resident = self._resident
        if resident is not None and resident.worker.alive() and resident.stamp == stamp:
            return resident
        self._stop(graceful = True)
        worker = self._launch("serve", config, model, path, verbose)
        try:
            header, _ = worker.reply(model.open_seconds, cancellation)
            shapes = {
                tensor.name: tuple(shape)
                for tensor, shape in zip(model.spec.outputs, header["outputs"], strict = True)
            }
            resident = Resident(worker, stamp, header["key"], shapes, header["npu_ns"])
        except BaseException:
            self._discard(worker)
            raise
        self._resident = resident
        return resident

    def _expire_later(self):
        def expire():
            with self._lock:
                # A newer request replaced this timer while it waited for the lock.
                if self._idle is timer:
                    self._stop(graceful = True)

        if self._idle is not None:
            self._idle.cancel()
        timer = self._idle = threading.Timer(IDLE_SECONDS, expire)
        timer.daemon = True
        timer.start()

    def run(self, model, directory, arrays, cancellation):
        """Run one inference and return read-only output arrays by spec name.

        directory: trusted absolute path holding `model.onnx`. Never take it from a request.
        arrays: one array per input in the spec, with exactly its dtype and shape.
        cancellation: has `cancelled` and a raising `check()`, as `image_tagging.Cancellation`.
        Raises XdnaError when unavailable, HTTPException 499 on cancellation or 504 on timeout.
        """
        config, path = _inputs(directory)
        spec = model.spec
        if set(arrays) != {tensor.name for tensor in spec.inputs} or not all(
            tensor.accepts(arrays[tensor.name]) for tensor in spec.inputs
        ):
            raise XdnaError("input")
        cancellation.check()
        if self._build.locked():
            raise XdnaError("preparing")
        with _acquire(self._lock, cancellation):
            if self._build.locked():
                raise XdnaError("preparing")
            resident = self._open(config, model, path, cancellation)
            try:
                resident.worker.request(wire.pack(spec.inputs, arrays))
                header, payload = resident.worker.reply(
                    model.infer_seconds, cancellation, CANCEL_GRACE
                )
                try:
                    results = wire.unpack(spec.outputs, resident.shapes.values(), payload)
                except ValueError:
                    raise XdnaError("output") from None
                resident.npu_ns = header["npu_ns"]
            except BaseException:
                # A late reply would answer the next request, so never reuse this worker.
                self._stop()
                raise
            self._expire_later()
        cancellation.check()
        return results

    def prepare(
        self,
        model,
        directory,
        cancellation,
        verbose = False,
    ):
        """Ensure a compiled artifact exists and leave a warm worker. Returns its status.

        Blocks for minutes when it must compile.
        """
        config, path = _inputs(directory)
        if not self._build.acquire(blocking = False):
            raise XdnaError("preparing")
        try:
            with _acquire(self._lock, cancellation):
                try:
                    resident = self._open(config, model, path, cancellation, verbose)
                    self._expire_later()
                    return resident.status()
                except XdnaError as exc:
                    if exc.code != "not-prepared":
                        raise
            log.info("Compiling %s for XDNA. This takes several minutes.", model.spec.id)
            for mode, seconds in (
                ("compile", model.compile_seconds),
                ("seal", model.open_seconds),
            ):
                worker = self._launch(mode, config, model, path, verbose)
                try:
                    worker.reply(seconds, cancellation)
                except BaseException:
                    self._discard(worker)
                    raise
                self._discard(worker, graceful = True)
            with _acquire(self._lock, cancellation):
                resident = self._open(config, model, path, cancellation, verbose)
                self._expire_later()
                return resident.status()
        finally:
            self._build.release()

    def resident(self, model):
        """The live worker for this model, else None. Never blocks or starts one."""
        resident = self._resident
        if resident is None or resident.worker.model.spec != model.spec:
            return None
        return resident if resident.worker.alive() else None

    def status(self, model):
        """{"key", "shapes", "npu_ns"} while this model is resident, else {}. Never blocks."""
        resident = self.resident(model)
        return resident.status() if resident is not None else {}

    def close(self, model = None):
        """Stop the resident worker and release the NPU. With a model, only if it is that one."""
        with self._lock:
            resident = self._resident
            # Also clean up after a worker that already died.
            if resident and (model is None or resident.worker.model.spec == model.spec):
                self._stop(graceful = True)


def _inputs(directory):
    config = runtime()
    if config is None:
        raise XdnaError("not-configured")
    path = Path(directory) / "model.onnx"
    if not path.is_absolute() or not path.is_file():
        raise XdnaError("model")
    return config, path


# One per Studio process, shared by every adapter.
host = Host()
