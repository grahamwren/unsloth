#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline, disposable Z-Image loader experiment. See zimage_stall.md."""

import argparse
import functools
import resource
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve()
REPO = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
CACHE_REPO = "models--" + REPO.replace("/", "--")
EXPLICIT = dict(
    model_kind = "pipeline",
    engine = "diffusers",
    local_files_only = True,
    speed_mode = "eager",
    transformer_quant = "none",
    cpu_offload = False,
)
PROFILES = {
    "auto": {},
    "explicit": EXPLICIT,
    **{key: {key: value} for key, value in EXPLICIT.items()},
    "no_prefetch": {},
    "mmap": {},
}
ENV = {
    "no_prefetch": {"UNSLOTH_DIFFUSION_PREFETCH": "0"},
    "mmap": {"UNSLOTH_SAFETENSORS_PREAD": "mmap"},
}


def cases(sweep = False):
    for profile in PROFILES if sweep else ("auto", "explicit"):
        for history in ("fresh", "evicted"):
            yield history, profile


def offline(event, args):
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "socket.sendto",
        "socket.sendmsg",
    }:
        raise PermissionError("offline")


def python_sample():
    frames = sys._current_frames()
    rows = []
    for thread in threading.enumerate()[:64]:
        frame = frames.get(thread.ident)
        stack = []
        while frame and len(stack) < 24:
            name = frame.f_code.co_name
            stack.append(
                [name if re.fullmatch(r"[a-zA-Z_]\w{0,79}", name) else "?", frame.f_lineno]
            )
            frame = frame.f_back
        rows.append(dict(tid = thread.native_id, stack = stack))
    return rows


def linux_sample(pid):
    """Outside the GIL. Kernel stacks often need extra permissions."""
    rows = []
    tasks = Path(f"/proc/{pid}/task")
    if not tasks.is_dir():
        return rows
    try:
        entries = sorted(tasks.iterdir())[:128]
    except OSError:
        return rows
    for task in entries:
        try:
            fields = (task / "stat").read_text(encoding = "utf-8").rsplit(")", 1)[1].split()
            row = dict(tid = int(task.name), state = fields[0], ticks = int(fields[11]) + int(fields[12]))
            rows.append(row)
            with (task / "stack").open(encoding = "utf-8") as stack:
                row["kernel"] = re.findall(r"\] (\w{1,80})\+", stack.read(4096))[:16]
        except (OSError, ValueError, IndexError):
            continue
    return rows


def native_stacks(pid):
    """Read only bounded profiler output in memory. Never retain raw frames."""
    if sys.platform == "darwin":
        command = ["/usr/bin/sample", str(pid), "1", "20", "-file", "/dev/stdout"]
    elif gdb := shutil.which("gdb"):
        command = [
            gdb,
            "-nx",
            "-q",
            "-batch",
            "-iex",
            "set auto-load off",
            "-iex",
            "set debuginfod enabled off",
            "-p",
            str(pid),
            "-ex",
            "set print frame-arguments none",
            "-ex",
            "thread apply all bt 16",
            "-ex",
            "detach",
        ]
    else:
        return {"capture": "unavailable", "stacks": []}
    try:
        proc = subprocess.Popen(
            command,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            env = {"PATH": os.defpath, "DEBUGINFOD_URLS": "", "LC_ALL": "C"},
            start_new_session = True,
        )
    except OSError:
        return {"capture": "unavailable", "stacks": []}
    with selectors.DefaultSelector() as selector, proc.stdout:
        selector.register(proc.stdout, selectors.EVENT_READ)
        raw = bytearray()
        end = time.monotonic() + 5
        complete = False
        try:
            while len(raw) < 512 * 1024 and time.monotonic() < end:
                if not selector.select(max(0, end - time.monotonic())):
                    break
                block = os.read(proc.stdout.fileno(), 8192)
                if not block:
                    complete = True
                    break
                raw.extend(block)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout = 2)
    stacks = parse_stacks(raw, sys.platform)
    capture = "complete" if complete else "truncated"
    return {"capture": capture if stacks else "unavailable", "stacks": stacks}


def parse_stacks(raw, platform):
    if platform == "darwin":
        header = r"Thread_(\d{1,20})"
        symbol = r"\d+ +([a-zA-Z_]\w{0,99}) +\(in "
    else:
        header = r"^Thread \d+ .*LWP (\d{1,20})\)"
        symbol = r"^#\d+\s+(?:0x[0-9a-f]+ in )?([a-zA-Z_]\w{0,99})\s*\("
    rows = []
    for line in raw.decode("ascii", "replace").splitlines():
        match = re.search(header, line)
        if match:
            if len(rows) >= 64:
                break
            rows.append(dict(tid = int(match[1]), stack = []))
        elif rows and len(rows[-1]["stack"]) < 16:
            match = re.search(symbol, line)
            if match:
                rows[-1]["stack"].append(match[1])
    return rows


def safe_native_stacks(pid):
    try:
        return native_stacks(pid)
    except (OSError, subprocess.TimeoutExpired):
        return {"capture": "unavailable", "stacks": []}


def tiny(root):
    import torch
    import diffusers
    from transformers import Qwen3Config, Qwen3Model, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models

    torch.manual_seed(0)
    pipe = diffusers.ZImagePipeline(
        transformer = diffusers.ZImageTransformer2DModel(
            dim = 64,
            n_layers = 1,
            n_refiner_layers = 1,
            n_heads = 4,
            n_kv_heads = 4,
            cap_feat_dim = 16,
            axes_dims = [4, 6, 6],
            axes_lens = [128, 32, 32],
        ),
        vae = diffusers.AutoencoderKL(
            block_out_channels = (16,), norm_num_groups = 4, latent_channels = 16
        ),
        text_encoder = Qwen3Model(
            Qwen3Config(
                vocab_size = 2,
                hidden_size = 16,
                intermediate_size = 32,
                num_hidden_layers = 2,
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 8,
            )
        ),
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object = Tokenizer(
                models.WordLevel({"<unk>": 0, "<pad>": 1}, unk_token = "<unk>")
            ),
            unk_token = "<unk>",
            pad_token = "<pad>",
        ),
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
    )
    folder = root / "hf" / "hub" / CACHE_REPO
    (folder / "refs").mkdir(parents = True)
    (folder / "refs" / "main").write_text("a" * 40, encoding = "utf-8")
    path = folder / "snapshots" / ("a" * 40)
    pipe.save_pretrained(path)
    return REPO


def spin():
    while True:
        pass


def inject_stall(backend, emit):
    import diffusers
    def stuck(*args, **kwargs):
        loading = backend._loading
        if not loading.expected_bytes:
            loading.expected_bytes = 1
            backend._progress_from(loading, 1)
            emit("synthetic_byte_count")
        threading.Thread(target = spin, daemon = True).start()
        spin()

    diffusers.ZImagePipeline.from_pretrained = stuck


def worker(history, profile, mode, delay):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.addaudithook(offline)
    sys.path.insert(0, str(HERE.parents[1] / "backend"))
    start = time.monotonic()
    write_lock = threading.Lock()

    def emit(event, **data):
        with write_lock:
            print(
                json.dumps(dict(event = event, s = round(time.monotonic() - start, 3), **data)),
                file = report,
                flush = True,
            )

    # Only this handle carries diagnostics. Silence native libraries as well as Python logs.
    report = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    backend = None
    metrics = dict

    def observer():
        for instruction in sys.stdin:
            if instruction.strip() == "cancel" and backend:
                emit("cancel_requested")
                threading.Thread(target = backend.unload, daemon = True).start()
            else:
                emit(
                    "sample",
                    threads = python_sample(),
                    **(metrics() if backend else {}),
                    cancel_set = bool(backend and backend._cancel_event.is_set()),
                )

    threading.Thread(target = observer, daemon = True).start()
    try:
        root = Path.cwd()
        repo = REPO if mode == "cached" else tiny(root)
        from core.inference import diffusion as d, diffusion_engine_router as router, gpu_arbiter

        backend = d.get_diffusion_backend()
        import torch

        if mode == "cached":
            if (
                not torch.version.hip
                or not torch.cuda.is_available()
                or torch.cuda.device_count() != 1
            ):
                emit("rocm_unavailable")
                return 1
            emit("rocm_ready")
        else:
            os.environ[router.CPU_GGUF_DIFFUSERS_FALLBACK_ENV] = "1"
            backend._pick_device_and_dtype = lambda *a, **k: ("cpu", torch.bfloat16)
        from core.inference import safetensors_pread

        def metrics():
            handle = getattr(backend, "_load_prefetch", None)
            decision = safetensors_pread.last_reader_decision or {}
            reader = decision.get("reader")
            return dict(
                prefetch_threads = len(handle.threads) if handle else 0,
                reader = reader if reader in ("mmap", "pread") else None,
            )

        def trace(name):
            original = getattr(backend, name)

            @functools.wraps(original)
            def measured(*args, **kwargs):
                emit(name + "_enter", **metrics())
                try:
                    return original(*args, **kwargs)
                finally:
                    emit(name + "_exit", **metrics())

            setattr(backend, name, measured)

        for method in ("load_pipeline", "_stop_load_prefetch", "_publish_state_locked"):
            trace(method)

        def load(options):
            safetensors_pread.last_reader_decision = None
            options = dict(options)
            engine = options.pop("engine", None)
            kind = d.resolve_model_kind(None, options.get("model_kind"))
            family = backend.validate_load_request(repo, model_kind = kind)
            pick = router.predict_engine(family, model_kind = kind, engine = engine)
            if pick != router.ENGINE_DIFFUSERS:
                emit("other_engine")
                raise RuntimeError
            emit("diffusers", pipeline = kind == "pipeline")
            backend.begin_load(repo, memory_mode = "low_vram", **options)
            last = None
            last_stage = None
            while True:
                progress = backend.load_progress()
                phase = progress["phase"]
                stage = progress.get("load_stage")
                if stage and stage != last_stage:
                    emit("stage", stage = stage, elapsed = progress.get("stage_elapsed_s"))
                    last_stage = stage
                if phase != last and phase in ("downloading", "finalizing", "ready", "error"):
                    emit(phase, **metrics(), fraction = progress.get("fraction"))
                    last = phase
                if phase == "ready":
                    if mode == "cached" and str(backend._state.device).split(":")[0] != "cuda":
                        emit("unexpected_device")
                        raise RuntimeError
                    if progress.get("stage_timings_s"):
                        emit("timings", seconds = progress["stage_timings_s"])
                    return
                if phase == "error":
                    raise RuntimeError
                time.sleep(0.1)

        if history == "evicted":
            emit("prime")
            load({})
            gpu_arbiter._evict_diffusion()
            if backend.is_loaded:
                raise RuntimeError
            emit("evicted")
            time.sleep(float(delay))
        os.environ.update(ENV.get(profile, {}))
        if mode == "stuck":
            inject_stall(backend, emit)
        emit("target")
        load(PROFILES[profile])
        backend.unload()
        emit("done")
    except Exception as exc:
        emit(
            "failed", reason = type(exc).__name__ if type(exc).__module__ == "builtins" else "backend"
        )
        return 1
    return 0


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        proc.kill()
    proc.wait(timeout = 2)


def run(
    history,
    profile,
    mode = "tiny",
    timeout = 90,
    delay = 10,
    cache = None,
):
    result = dict(history = history, profile = profile, mode = mode, events = [], native = [])
    with tempfile.TemporaryDirectory() as root:
        env = dict(
            PATH = os.environ["PATH"],
            HOME = root,
            TMPDIR = root,
            HF_HOME = root + "/hf",
            HF_HUB_OFFLINE = "1",
            TRANSFORMERS_OFFLINE = "1",
            HF_HUB_DISABLE_TELEMETRY = "1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN = "1",
            UNSLOTH_DIFFUSION_MLX = "0",
        )
        if mode == "cached":
            if not cache or not (Path(cache) / CACHE_REPO).is_dir():
                raise ValueError("missing local cache")
            env.update(USER = "probe", TORCHINDUCTOR_COMPILE_THREADS = "1")
            for key in (
                "LD_LIBRARY_PATH",
                "ROCM_PATH",
                "HIP_PATH",
                "HSA_OVERRIDE_GFX_VERSION",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
            ):
                if key in os.environ:
                    env[key] = os.environ[key]
            env["HF_HUB_CACHE"] = str(Path(cache).resolve())
        cmd = [sys.executable, "-I", str(HERE), "--child", history, profile, mode, str(delay)]
        proc = subprocess.Popen(
            cmd,
            cwd = root,
            env = env,
            start_new_session = True,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
        )
        events = result["events"]
        os.set_blocking(proc.stdout.fileno(), False)
        pending = b""

        def drain():
            nonlocal pending
            chunk = proc.stdout.read(1024 * 1024)
            if chunk:
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    events.append(json.loads(line))

        def wait(seconds, until_target = False):
            end = time.monotonic() + seconds
            while proc.poll() is None and time.monotonic() < end:
                drain()
                if until_target and any(e["event"] == "target" for e in events):
                    break
                time.sleep(0.05)
            drain()

        try:
            wait(max(30, timeout) + (delay if history == "evicted" else 0), until_target = True)
            if any(e["event"] == "target" for e in events):
                wait(timeout)
            if proc.poll() is None:
                result["status"] = "timeout"
                for instruction in (b"sample\n", b"cancel\n", b"sample\n"):
                    if proc.poll() is not None:
                        break
                    try:
                        proc.stdin.write(instruction)
                        proc.stdin.flush()
                    except BrokenPipeError:
                        break
                    wait(0.4)
                    if instruction == b"sample\n" and proc.poll() is None:
                        result["native"].append(
                            dict(tasks = linux_sample(proc.pid), **safe_native_stacks(proc.pid))
                        )
                        drain()
            else:
                result["status"] = (
                    "ok"
                    if proc.returncode == 0 and events and events[-1]["event"] == "done"
                    else "failed"
                )
        finally:
            try:
                kill_group(proc)
                result["reaped"] = True
            except subprocess.TimeoutExpired:
                result["reaped"] = False
            drain()
            proc.stdout.close()
            proc.stdin.close()
        result["exit_code"] = proc.returncode
    return result


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--mode", choices = ["tiny", "stuck", "cached"], default = "tiny")
    parser.add_argument("--cache", type = Path)
    parser.add_argument("--timeout", type = int, choices = range(1, 601), metavar = "1..600", default = 90)
    parser.add_argument("--delay", type = int, choices = range(0, 61), metavar = "0..60", default = 10)
    parser.add_argument("--sweep", action = "store_true")
    parser.add_argument("--history", choices = ("fresh", "evicted"))
    parser.add_argument("--profile", choices = PROFILES)
    args = parser.parse_args()
    if args.mode == "cached" and (not args.cache or not (args.cache / CACHE_REPO).is_dir()):
        parser.error("cached mode requires --cache with the local Z-Image Hub repository")
    ok = True
    for history, profile in cases(args.sweep or args.profile):
        if (args.history and args.history != history) or (args.profile and args.profile != profile):
            continue
        row = run(history, profile, args.mode, args.timeout, args.delay, args.cache)
        print(json.dumps(row), flush = True)
        if not row["reaped"]:
            return 1
        ok &= row["status"] == "ok"
    return int(not ok)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        if os.environ.get("HF_HUB_OFFLINE") != "1" or Path.home().resolve() != Path.cwd():
            sys.exit(2)
        sys.exit(worker(*sys.argv[2:]))
    sys.exit(main())
