# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-enabled GPU placement for image taggers and SAM 3. A guest beside chat: it never evicts a model."""

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from core.inference import tagging_gpu_worker as protocol
from core.inference.compute_placement import (
    Device,
    MemoryPool,
    Requirements,
    Resource,
    Status,
    Workload,
    place,
)

logger = logging.getLogger(__name__)

KIND = "image-tagging"
MODE_ENV = "UNSLOTH_TAGGER_DEVICE"
FLASH_ENV = "UNSLOTH_TAGGER_GPU_FLASH"
GPU_ENV = "UNSLOTH_TAGGER_GPU_ID"
IDLE_ENV = "UNSLOTH_TAGGER_GPU_IDLE_SECONDS"

BACKENDS = ("rocm", "cuda")

PROBE_TIMEOUT = 60
LOAD_TIMEOUT = 180
RUN_TIMEOUT = 60
CANCEL_GRACE = (
    5  # A kernel cannot be interrupted. Let a short one finish and keep the warm program.
)
RECHECK_SECONDS = 5

_REASONS = {
    "no-gpu": "No supported GPU was found, or several were and none was selected.",
    "provider-missing": "The configured Python environment has no GPU provider for this device.",
    "files": "The GPU model files are missing.",
    "mismatch": "The GPU model files are not the supported revision.",
    "incomplete": "The GPU model files do not match this model.",
    "no-device": "The GPU provider does not support this device.",
    "cpu-fallback": "The GPU provider cannot run the whole model.",
    "memory": "Not enough free GPU memory beside the loaded models.",
    "memory-unknown": "Free GPU memory cannot be measured on this device.",
    "over-budget": "The model used more GPU memory than its configured limit.",
    "training": "A training run is using the GPU.",
    "load-timeout": "The GPU did not prepare the model in time. Fill the compile cache first.",
    "flash": "The accelerated attention kernels gave wrong results on this device.",
    "failed": "The GPU worker failed.",
}
_TRANSIENT = {"memory", "training"}


@dataclass(frozen = True)
class Runtime:
    """How one model runs on a GPU. Its engine must exist in the worker."""

    engine: str
    python_env: str
    files: tuple[str, ...]
    open: Callable[[Path, Callable], tuple]
    limit_env: str
    limit_mib: int  # Free memory required to load, and the most the worker may then hold.
    verified: bool = False
    flash: bool = False
    scratch: bool = (
        False  # Frees its working memory after each request, so the next must find room again.
    )
    work: str = "tagging"
    # Owner setting for PyTorch's experimental ROCm attention kernels: auto (default), 1 or 0.
    aotriton_env: str = ""

    @property
    def python(self):
        """An unverified engine has no default interpreter, so naming one is the owner's opt-in."""
        return os.environ.get(self.python_env, "").strip() or (
            sys.executable if self.verified else None
        )

    @property
    def attention_policy(self):
        """``auto`` uses them on tested devices and falls back, ``on`` always and never falls back, or ``off``."""
        value = os.environ.get(self.aotriton_env, "").strip().lower() or "auto"
        policy = {"auto": "auto", "1": "on", "0": "off"}.get(value)
        if policy is None:
            logger.error("%s must be auto, 1 or 0. Using 0.", self.aotriton_env)
        return policy or "off"

    @property
    def budget_mib(self):
        return _number(self.limit_env, self.limit_mib)


class GpuUnavailable(Exception):
    def __init__(self, code):
        self.code = code if code in _REASONS else "failed"
        super().__init__(self.code)

    def as_http_exception(self, work = "tagging"):
        return HTTPException(
            503,
            f"GPU {work} unavailable. {_REASONS[self.code]}",
            headers = {"Retry-After": "10"} if self.code in _TRANSIENT else None,
        )


class StillRunning(RuntimeError):
    """A model is executing, so its GPU memory cannot be handed over yet."""


def mode():
    """``cpu`` (default), ``gpu`` (never uses the CPU) or ``auto`` (reports each CPU fallback)."""
    value = os.environ.get(MODE_ENV, "").strip().lower() or "cpu"
    if value not in ("cpu", "gpu", "auto"):
        logger.error("%s must be cpu, gpu or auto. Using cpu.", MODE_ENV)
        return "cpu"
    return value


def _number(name, default):
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        logger.error("%s must be a whole number. Using %s.", name, default)
        return default


def _device():
    """Return (inventory backend, physical index) of the one GPU this process may use."""
    from utils.hardware.hardware import (
        get_backend_visible_gpu_info,
        get_cross_vendor_inference_gpu_info,
    )

    info = get_backend_visible_gpu_info()
    if not info.get("devices"):
        info = get_cross_vendor_inference_gpu_info() or info
    cards = {
        card["index"]
        for card in info.get("devices") or ()
        if card.get("index_kind", info.get("index_kind")) == "physical"
    }
    chosen = os.environ.get(GPU_ENV, "").strip()
    if chosen:
        cards = {card for card in cards if str(card) == chosen}
    if info.get("backend") not in BACKENDS or len(cards) != 1:
        raise GpuUnavailable("no-gpu")
    return info["backend"], cards.pop()


def _environment(
    backend,
    index,
    flash = False,
):
    """Expose one GPU to the worker, which always addresses it as device 0."""
    # Pass runtime and cache locations only. Credentials and other device masks
    # from Studio must not leak into the standalone interpreter.
    names = (
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SystemRoot",
        "SYSTEMROOT",
        "USERPROFILE",
        "LOCALAPPDATA",
        "LD_LIBRARY_PATH",
        "XDG_CACHE_HOME",
        "ROCM_PATH",
        "HIP_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "TRITON_CACHE_DIR",
        "USER",
        "TORCHINDUCTOR_CACHE_DIR",
    )
    env = {name: os.environ[name] for name in names if name in os.environ}
    # TorchInductor calls getpass.getuser() during import. Containers may run
    # under a numeric UID without a passwd entry. Keep cache names per UID.
    if not env.get("USER") and hasattr(os, "getuid"):
        env["USER"] = f"uid-{os.getuid()}"
    if backend == "cuda":
        env.update(CUDA_DEVICE_ORDER = "PCI_BUS_ID", CUDA_VISIBLE_DEVICES = str(index))
    else:
        env["HIP_VISIBLE_DEVICES"] = str(index)
    env["HF_HUB_OFFLINE"] = "1"
    if flash and backend == "rocm":
        # Experimental in PyTorch. Studio's own value is dropped above, so the fallback runs without it.
        env[protocol.FLASH_ENV] = "1"
    return env


def _command(runtime, *operation):
    if not runtime.python or not Path(runtime.python).is_absolute():
        raise GpuUnavailable("provider-missing")
    # Isolated mode keeps Studio's modules and PYTHONPATH out of the owner's GPU environment.
    return [runtime.python, "-I", protocol.__file__, *operation]


_discovery_lock = threading.Lock()
_discovered = {}  # (engine, python) to (expiry or None, Resource or GpuUnavailable)


def discover(runtime):
    """The engine and device, found without loading weights. Cached after success."""
    key = runtime.engine, runtime.python
    with _discovery_lock:
        expiry, found = _discovered.get(key, (0, None))
        if expiry is not None and expiry <= time.monotonic():
            try:
                expiry, found = None, _discover(runtime)
            except GpuUnavailable as exc:
                expiry, found = time.monotonic() + 60, exc
            _discovered[key] = expiry, found
    if isinstance(found, GpuUnavailable):
        raise GpuUnavailable(found.code)
    return found


def _discover(runtime):
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    try:
        backend, index = _device()
        done = subprocess.run(
            _command(runtime, "probe", runtime.engine),
            env = _environment(backend, index),
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            timeout = PROBE_TIMEOUT,
            **windows_hidden_subprocess_kwargs(),
        )
        report = json.loads(done.stdout or b"{}")
    except GpuUnavailable:
        raise
    except Exception as exc:
        logger.error("GPU tagging probe failed (%s)", type(exc).__name__)
        raise GpuUnavailable("provider-missing") from None
    if backend not in report.get("backends", ()):
        raise GpuUnavailable("provider-missing")
    key = f"gpu:{index}"
    return Resource(
        Device("local", key),
        runtime.engine,
        backend,
        key,
        frozenset({KIND, *report.get("features", ())}),
    )


def gpu_index(resource):
    return int(resource.device.key.partition(":")[2])


def _admit(resource, need_mib):
    """Refuse unless the memory fits now. Never ask the arbiter to make room."""
    from core.inference import gpu_arbiter, gpu_residency
    from core.inference.gpu_scheduler import Busy
    from utils.cache_inventory import _any_training_active

    if _any_training_active():
        raise GpuUnavailable("training")
    # A model that is still loading has not allocated what it will use.
    if gpu_arbiter.handover_in_progress() or gpu_residency.chat_load_in_flight():
        raise Busy("A GPU model is loading.")
    index = gpu_index(resource)
    # Live free memory, less what loaded image and video models still expect to allocate.
    _, info = gpu_residency.can_load_alongside(KIND, {index: need_mib})
    free = info.get("free_mib", {}).get(index)
    if free is None:
        raise GpuUnavailable("memory-unknown")
    work = Workload(
        KIND,
        Requirements(
            resource.device,
            resource.runtime,
            resource.backend,
            frozenset({KIND}),
            need_mib,
        ),
    )
    pools = {("local", resource.pool): MemoryPool(None, free, gpu_residency.FIT_MARGIN_MIB)}
    if place(work, [resource], pools).status is not Status.READY:
        raise GpuUnavailable("memory")


def _held_mib(pid, backend):
    """GPU memory the driver attributes to this process alone, or None. Never a system-wide counter."""
    try:
        if backend == "cuda":
            rows = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                timeout = 5,
            ).stdout.splitlines()
            return (
                sum(
                    int(used)
                    for owner, used in (row.split(",") for row in rows)
                    if int(owner) == pid
                )
                or None
            )
        kfd = sum(
            int(path.read_text(encoding = "utf-8"))
            for path in Path(f"/sys/class/kfd/kfd/proc/{pid}").glob("vram_*")
        )
        clients = {}
        for path in Path(f"/proc/{pid}/fdinfo").iterdir():
            fields = dict(
                line.split(":", 1)
                for line in path.read_text(encoding = "utf-8").splitlines()
                if ":" in line
            )
            if "drm-client-id" in fields:
                # Duplicate descriptors repeat a client. An APU allocates from GTT as well as VRAM.
                clients[fields["drm-client-id"]] = 1024 * sum(
                    int(fields.get(f"drm-memory-{pool}", "0").split()[0])
                    for pool in ("vram", "gtt")
                )
        return max(kfd, sum(clients.values())) >> 20 or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Worker:
    """One model in one process. It stands in for an ONNX Runtime session."""

    def __init__(
        self,
        runtime,
        resource,
        path,
        cancellation,
        flash = False,
    ):
        from utils.process_lifetime import (
            adopt_pid,
            child_popen_kwargs,
            is_process_shutting_down,
            spawn_on_lifetime_thread,
        )
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        self.resource = resource
        self.work = runtime.work
        self.memory_mib = None
        self.loaded = None
        self.checked = time.monotonic()
        self.timer = None
        self.clean = False  # True between replies, when the process can take another request
        self._replies = queue.Queue()
        self.process = spawn_on_lifetime_thread(
            lambda: subprocess.Popen(
                _command(runtime, "serve"),
                env = _environment(resource.backend, gpu_index(resource), flash),
                stdin = subprocess.PIPE,
                stdout = subprocess.PIPE,
                stderr = subprocess.DEVNULL,
                **windows_hidden_subprocess_kwargs(),
                **child_popen_kwargs(),
            )
        )
        try:
            adopt_pid(self.process.pid)
            if is_process_shutting_down():
                raise GpuUnavailable("failed")
            threading.Thread(target = self._read, daemon = True, name = "tagging-gpu-replies").start()
            details, _ = self._call(
                {
                    "op": "load",
                    "engine": runtime.engine,
                    "backend": resource.backend,
                    "path": str(path),
                    "flash": flash,
                    "limit_mib": runtime.budget_mib,
                },
                b"",
                cancellation,
                LOAD_TIMEOUT,
                grace = 0,
            )
            self._inputs, self._outputs = (
                [SimpleNamespace(**port) for port in details[kind]]
                for kind in ("inputs", "outputs")
            )
            self.attention = details.get("attention")
            self.precision = details.get("precision")
            # Without a driver reading, the allocator's own figure is a measured lower bound.
            self.memory_mib = _held_mib(self.process.pid, resource.backend) or details.get(
                "reserved_mib"
            )
        except BaseException:
            self.close()
            raise

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def alive(self):
        return self.process.poll() is None

    def _read(self):
        try:
            while (reply := protocol.receive(self.process.stdout)) is not None:
                self._replies.put(reply)
        except (OSError, ValueError):
            pass
        self._replies.put(None)

    def _call(self, header, payload, cancellation, timeout, grace):
        """Wait for one reply. The caller must close the worker if this raises."""
        cancellation.check()
        self.clean = False
        deadline, cancelled = time.monotonic() + timeout, None
        try:
            protocol.send(self.process.stdin, header, payload)
        except (OSError, ValueError):
            raise GpuUnavailable("failed") from None
        while True:
            try:
                reply = self._replies.get(timeout = 0.05)
                break
            except queue.Empty:
                now = time.monotonic()
                if cancellation.cancelled:
                    cancelled = cancelled or now
                    if now - cancelled >= grace:
                        cancellation.check()
                if now >= deadline:
                    if header["op"] == "load":
                        raise GpuUnavailable("load-timeout") from None
                    raise HTTPException(504, f"Image {self.work} timed out.") from None
        if reply is None or not reply[0].get("ok"):
            answer = reply[0] if reply else {"code": "failed", "type": "WorkerExit"}
            logger.error(
                "GPU tagging worker failed: %s (%s)", answer.get("code"), answer.get("type")
            )
            raise GpuUnavailable(answer.get("code"))
        self.clean = True
        return reply

    def run(self, inputs, cancellation):
        import numpy as np

        (values,) = inputs.values()
        header, payload = self._call(
            {"op": "run", "shape": values.shape},
            values.tobytes(),
            cancellation,
            RUN_TIMEOUT,
            CANCEL_GRACE,
        )
        return np.frombuffer(payload, dtype = np.float32).reshape(header["shape"])

    def call(self, header, payload, cancellation, timeout):
        """One operation that the engine defines itself."""
        return self._call(header, payload, cancellation, timeout, CANCEL_GRACE)

    def close(self):
        from utils.process_lifetime import forget_pid

        if self.timer is not None:
            self.timer.cancel()
        self.process.kill()
        try:
            # The driver frees the memory during exit. Do not report it released any earlier.
            self.process.wait(timeout = 10)
        except subprocess.TimeoutExpired:
            logger.error("The GPU tagging worker has not exited")
            return
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except OSError:
                pass
        forget_pid(self.process.pid)


_workers = {}
_broken = {}  # Model to failure code. Retrying a failed compile would keep blocking model loads.
_standard = set()  # Models whose Flash Attention failed since Studio started
_using = threading.Lock()


def _close(model):
    worker = _workers.pop(model, None)
    if worker is not None:
        worker.close()
    return worker is not None


def _wants_flash(model, runtime, resource):
    if model in _standard:
        return False
    if not runtime.aotriton_env:
        return runtime.flash and os.environ.get(FLASH_ENV, "1").strip() != "0"
    policy = runtime.attention_policy
    return resource.backend == "rocm" and (
        policy == "on" or (policy == "auto" and protocol.AOTRITON in resource.features)
    )


def _load(model, runtime, resource, directory, cancellation):
    # The owner's explicit choice fails visibly. Only a default may be replaced.
    fallbacks = {"flash", "failed"}
    if runtime.aotriton_env:
        fallbacks = fallbacks | {"load-timeout"} if runtime.attention_policy == "auto" else set()

    def create(path):
        flash = _wants_flash(model, runtime, resource)
        try:
            worker = Worker(runtime, resource, path, cancellation, flash)
        except GpuUnavailable as exc:
            if not flash or exc.code not in fallbacks:
                raise
            # Includes a crash inside the experimental kernel. A new process starts without it.
            logger.warning(
                "Accelerated attention failed for GPU %s. Using standard attention.", runtime.work
            )
            _standard.add(model)
            worker = Worker(runtime, resource, path, cancellation)
        _workers[model] = worker
        return worker

    try:
        loaded = runtime.open(directory, create)
        worker = _workers[model]
        if (worker.memory_mib or 0) > runtime.budget_mib:
            raise GpuUnavailable("over-budget")
    except GpuUnavailable as exc:
        if exc.code not in _TRANSIENT:
            _broken[model] = exc.code
        raise
    # Monitor reports residency only from here, after a complete GPU inference.
    worker.loaded = loaded
    return worker


def _expire(model, worker):
    # Another model may be using the device when this timer fires. Wait for
    # the lease and expire only if this model has not been used again.
    with _using:
        if _workers.get(model) is worker and worker.timer is threading.current_thread():
            _close(model)


@contextmanager
def session(model, runtime, resource, directory, cancellation):
    """Yield the loaded tagger for one inference, under the scheduler's GPU lease."""
    with _using:
        try:
            worker = _workers.get(model)
            if worker is not None and not worker.alive():
                _close(model)
                worker = None
            if worker is None:
                if model in _broken:
                    raise GpuUnavailable(_broken[model])
                _admit(resource, runtime.budget_mib)
                worker = _load(model, runtime, resource, directory, cancellation)
            else:
                if worker.timer is not None:
                    worker.timer.cancel()
                if runtime.scratch:
                    _admit(resource, max(1, runtime.budget_mib - (worker.memory_mib or 0)))
                elif time.monotonic() - worker.checked >= RECHECK_SECONDS:
                    # Its weights are already counted. Chat still needs the safety margin.
                    _admit(resource, 1)
                    worker.checked = time.monotonic()
            yield worker.loaded
        except BaseException:
            # Any failure or new memory pressure frees the GPU. Only a cancelled request whose
            # inference still finished leaves a worker worth keeping.
            worker = _workers.get(model)
            if worker is not None and cancellation.cancelled and worker.clean and worker.loaded:
                _settle(model, worker)
            else:
                _close(model)
            raise
        _settle(model, worker)


def _settle(model, worker):
    idle = _number(IDLE_ENV, 300)
    if not idle:
        _close(model)
        return
    worker.timer = threading.Timer(idle, _expire, args = (model, worker))
    worker.timer.daemon = True
    worker.timer.start()


def release(gpus = None, wait = 5.0):
    """Free the idle taggers on these GPUs (None is every GPU). True if that freed memory.

    Raises StillRunning rather than killing work that another account may be waiting for."""
    if not _using.acquire(timeout = wait):
        used = {
            gpu_index(found)
            for _, found in list(_discovered.values())
            if isinstance(found, Resource)
        }
        if gpus is not None and used and used.isdisjoint(gpus):
            return False
        raise StillRunning("Image analysis is running on the GPU.")
    try:
        return any(
            [
                _close(model)
                for model, worker in list(_workers.items())
                if gpus is None or gpu_index(worker.resource) in gpus
            ]
        )
    finally:
        _using.release()


def shutdown():
    """Studio is exiting, so nothing is waiting for a running request."""
    for model in list(_workers):
        _close(model)


def residents():
    """Yield (model, process, {resource ID: GiB or None}) for loaded taggers. Never loads one."""
    for model, worker in list(_workers.items()):
        if worker.loaded and worker.alive():
            yield (
                model,
                worker.process,
                {
                    worker.resource.device.key: worker.memory_mib / 1024
                    if worker.memory_mib
                    else None
                },
            )


def status(
    model,
    runtime,
    provisioned = True,
):
    """Public readiness. ``ready`` means a runtime was found, not that this model has run."""
    try:
        if not provisioned:
            raise GpuUnavailable("files")
        backend = discover(runtime).backend
        if model in _broken:
            raise GpuUnavailable(_broken[model])
    except GpuUnavailable as exc:
        return {"status": "unavailable", "reason": _REASONS[exc.code]}
    report = {
        "status": "ready",
        "backend": backend,
        "engine": runtime.engine,
        "verified": runtime.verified,
    }
    if runtime.aotriton_env:
        report["attention_policy"] = runtime.attention_policy
        if model in _standard:
            report["attention_fallback"] = True
    worker = _workers.get(model)
    if worker and worker.loaded and worker.alive():
        report["status"] = "loaded"
        if worker.attention:
            report["attention"] = worker.attention
        if worker.precision:
            report["precision"] = worker.precision
    return report
