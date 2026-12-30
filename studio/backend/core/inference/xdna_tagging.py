# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in NPU-assisted WD ViT v3 tagging on AMD XDNA 2. See studio/XDNA_TAGGING.md.

predict() returns the scores that the CPU session returns, or raises. It never compiles and never
falls back to the CPU. prepare() compiles once per model, runtime and device.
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
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException

from core.inference import xdna_tagging_worker as wire
from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
    spawn_on_lifetime_thread,
)

RUNTIME_ENV = "UNSLOTH_XDNA_RUNTIME"
CACHE_ENV = "UNSLOTH_XDNA_CACHE_DIR"

COMPILE_SECONDS = 900  # measured at 219 s
OPEN_SECONDS = 60  # measured at 2 s from cache. A silent recompile cannot finish in time.
INFER_SECONDS = 30  # measured at 0.13 s. Other NPU clients can delay it.
CANCEL_GRACE = 2  # let a running inference finish, which keeps the worker warm
IDLE_SECONDS = 300
EXIT_SECONDS = 5
MAX_SCORES = 4 * 100_000

log = logging.getLogger(__name__)


class XdnaError(RuntimeError):
    """The NPU path is unavailable. `code` is safe to log and never contains a path."""

    def __init__(self, code):
        self.code = code
        super().__init__(f"XDNA tagging unavailable ({code})")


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
        verbose = False,
    ):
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
        # Small enough for the socket buffer, so this cannot block on a slow launcher.
        self._send({"model": str(model), "cache": str(config.cache)})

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
                    raise HTTPException(504, "Image tagging timed out.")
                try:
                    chunk = self.sock.recv(min(count - len(data), 1 << 20))
                except TimeoutError:
                    continue
                if not chunk:
                    raise EOFError
                data += chunk
            return bytes(data)

        try:
            header, payload = wire.receive(read, MAX_SCORES)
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


def _stamp(model):
    info = model.stat()
    return str(model), info.st_ino, info.st_size, info.st_mtime_ns


@contextlib.contextmanager
def _acquire(lock, cancellation):
    while not lock.acquire(timeout = 0.05):
        cancellation.check()
    try:
        cancellation.check()
        yield
    finally:
        lock.release()


class Tagger:
    """At most one serving worker and one build worker per Studio process."""

    def __init__(self):
        self._lock = threading.Lock()  # serving worker
        self._build = threading.Lock()
        self._worker = None
        self._stamp = None
        self._stuck = []
        self._idle = None
        self.status = {}

    def _launch(
        self,
        mode,
        config,
        model,
        verbose = False,
    ):
        self._stuck = [worker for worker in self._stuck if worker.alive()]
        if self._stuck:
            # A process blocked in the driver still owns the NPU context and its memory.
            raise XdnaError("stuck")
        if is_process_shutting_down():
            raise XdnaError("shutdown")
        return Worker(mode, config, model, verbose)

    def _discard(
        self,
        worker,
        graceful = False,
    ):
        if not worker.close(graceful):
            self._stuck.append(worker)

    def _stop(self, graceful = False):
        worker, self._worker, self._stamp, self.status = self._worker, None, None, {}
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        if worker is not None:
            self._discard(worker, graceful)

    def _open(
        self,
        config,
        model,
        cancellation,
        verbose = False,
    ):
        stamp = (config, *_stamp(model))
        if self._worker is not None and self._worker.alive() and self._stamp == stamp:
            return self._worker
        self._stop(graceful = True)
        worker = self._launch("serve", config, model, verbose)
        try:
            header, _ = worker.reply(OPEN_SECONDS, cancellation)
        except BaseException:
            self._discard(worker)
            raise
        self._worker, self._stamp = worker, stamp
        self.status = {name: header[name] for name in ("key", "labels", "npu_ns")}
        return worker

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

    def predict(self, directory, pixels, cancellation):
        import numpy as np

        config, model = _inputs(directory)
        if pixels.shape != wire.SHAPE or pixels.dtype != np.float32:
            raise XdnaError("input")
        cancellation.check()
        if self._build.locked():
            raise XdnaError("preparing")
        with _acquire(self._lock, cancellation):
            if self._build.locked():
                raise XdnaError("preparing")
            worker = self._open(config, model, cancellation)
            try:
                worker.request(np.ascontiguousarray(pixels).tobytes())
                header, payload = worker.reply(INFER_SECONDS, cancellation, CANCEL_GRACE)
                if len(payload) != 4 * self.status["labels"]:
                    raise XdnaError("output")
            except BaseException:
                # A late reply would answer the next request, so never reuse this worker.
                self._stop()
                raise
            self.status["npu_ns"] = header["npu_ns"]
            self._expire_later()
        cancellation.check()
        return np.frombuffer(payload, dtype = np.float32).reshape(1, -1)

    def prepare(
        self,
        directory,
        cancellation,
        verbose = False,
    ):
        config, model = _inputs(directory)
        if not self._build.acquire(blocking = False):
            raise XdnaError("preparing")
        try:
            with _acquire(self._lock, cancellation):
                try:
                    self._open(config, model, cancellation, verbose)
                    self._expire_later()
                    return dict(self.status)
                except XdnaError as exc:
                    if exc.code != "not-prepared":
                        raise
            log.info("Compiling the XDNA tagging model. This takes several minutes.")
            for mode, seconds in (("compile", COMPILE_SECONDS), ("seal", OPEN_SECONDS)):
                worker = self._launch(mode, config, model, verbose)
                try:
                    worker.reply(seconds, cancellation)
                except BaseException:
                    self._discard(worker)
                    raise
                self._discard(worker, graceful = True)
            with _acquire(self._lock, cancellation):
                self._open(config, model, cancellation, verbose)
                self._expire_later()
                return dict(self.status)
        finally:
            self._build.release()

    def close(self):
        with self._lock:
            self._stop(graceful = True)


def _inputs(directory):
    config = runtime()
    if config is None:
        raise XdnaError("not-configured")
    model = Path(directory) / "model.onnx"
    if not model.is_absolute() or not model.is_file():
        raise XdnaError("model")
    return config, model


_tagger = Tagger()


def predict(directory, pixels, cancellation):
    """Tag one `wd_input` array on the NPU-assisted worker.

    directory: trusted absolute path holding the WD v3 `model.onnx`.
    pixels: float32 array of shape (1, 448, 448, 3), as `image_tagging.wd_input` returns.
    cancellation: an `image_tagging.Cancellation`.
    Returns a read-only float32 array of shape (1, labels) with probabilities in [0, 1].
    Raises XdnaError when unavailable, HTTPException 499 on cancellation or 504 on timeout.
    """
    return _tagger.predict(directory, pixels, cancellation)


def prepare(
    directory,
    cancellation,
    verbose = False,
):
    """Ensure a compiled artifact exists and leave a warm worker. Blocks for minutes when it must compile."""
    return _tagger.prepare(directory, cancellation, verbose)


def status():
    """{"key", "labels", "npu_ns"} for the resident worker, else {}. Never starts one."""
    worker = _tagger._worker
    return dict(_tagger.status) if worker is not None and worker.alive() else {}


def cached_models():
    from core.inference.image_tagging import WD_V3

    worker = _tagger._worker
    if worker is not None and worker.alive():
        return [("image-tagging", worker, WD_V3, "NPU-assisted WD tagger")]
    return []


def close():
    """Stop the resident worker and release the NPU."""
    _tagger.close()


def main(directory, *flags):
    """Owner command: python -m core.inference.xdna_tagging DIRECTORY [--verbose]"""
    from types import SimpleNamespace

    never = SimpleNamespace(cancelled = False, check = lambda: None)
    try:
        ready = prepare(Path(directory), never, verbose = "--verbose" in flags)
    except (XdnaError, HTTPException) as exc:
        return str(getattr(exc, "detail", exc))
    finally:
        close()
    print(
        f"Ready. The check used the NPU for {ready['npu_ns'] / 1e6:.0f} ms. Artifact {ready['key']}."
    )
    return 0


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit(main.__doc__)
    sys.exit(main(*sys.argv[1:]))
