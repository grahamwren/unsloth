# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standalone GPU inference process. Imports only the owner's runtime, never Studio's packages.

Exiting is the only release that returns compiled kernels and the HIP or CUDA context, so
Studio runs one of these per tagger. The owner can also run it by hand:

    python tagging_gpu_worker.py probe torch
    python tagging_gpu_worker.py check torch /srv/studio/wd/model.safetensors
    python tagging_gpu_worker.py check onnx /srv/studio/ram-plus/ram_plus.onnx
"""

import json
import os
import struct
import sys
import time
from importlib.util import find_spec

TORCH_DEVICE = "cuda"  # ROCm builds use this name too
FLASH_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"

# ONNX Runtime provider, and the plugin package that registers it when the wheel does not.
PROVIDERS = {
    "rocm": ("MIGraphXExecutionProvider", "onnxruntime_ep_migraphx"),
    "cuda": ("CUDAExecutionProvider", None),
}


_registered = {}  # Plugin package to provider names. A registered plugin looks built in.


class Unavailable(Exception):
    """A fixed code. Runtime messages can contain the owner's paths."""


def send(stream, header, payload = b""):
    raw = json.dumps({**header, "bytes": len(payload)}).encode()
    stream.write(struct.pack("<I", len(raw)) + raw)
    stream.write(payload)
    stream.flush()


def receive(stream):
    """Return (header, payload), or None once the other side has gone."""
    size = stream.read(4)
    if len(size) < 4:
        return None
    raw = stream.read(struct.unpack("<I", size)[0])
    try:
        header = json.loads(raw)
    except ValueError:
        return None
    payload = stream.read(header["bytes"])
    return (header, payload) if len(payload) == header["bytes"] else None


def register(ort, backend):
    """Make the provider available. Return the plugin's names, or None for a built-in provider."""
    provider, plugin = PROVIDERS[backend]
    if plugin in _registered:
        return _registered[plugin]
    if provider in ort.get_available_providers():
        return None
    if plugin is None or find_spec(plugin) is None:
        raise Unavailable("provider-missing")
    if find_spec("migraphx") is not None:
        # ROCm 10.0 needs its runtime initialized before the plugin library loads.
        import migraphx  # noqa: F401
    # The only plugin in PROVIDERS. Another needs its own written-out import.
    import onnxruntime_ep_migraphx

    names = list(onnxruntime_ep_migraphx.get_ep_names())
    for name, library in zip(names, onnxruntime_ep_migraphx.get_library_paths()):
        ort.register_execution_provider_library(name, str(library))
    _registered[plugin] = names
    return names


def onnx_session(ort, backend, path):
    """Create a session that runs entirely on the GPU, or raise."""
    provider, _ = PROVIDERS[backend]
    plugin = register(ort, backend)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    # WD exports a symbolic batch. Fixing it folds the shape operators that would need the CPU.
    options.add_free_dimension_override_by_name("batch_size", 1)
    # ONNX Runtime only warns about a missing provider, then runs the graph on the CPU.
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if plugin is None:
        settings = {"device_id": "0"}
        if backend == "cuda":
            # The defaults double the arena and tune convolutions with large scratch buffers.
            settings.update(arena_extend_strategy = "kSameAsRequested", cudnn_conv_algo_search = "HEURISTIC")
            getattr(ort, "preload_dlls", lambda: None)()
        providers = [(provider, settings)]
    else:
        devices = [
            device for device in ort.get_ep_devices()
            if device.ep_name in {provider, *plugin}
            and device.device.type == ort.OrtHardwareDeviceType.GPU
        ]
        if not devices:
            raise Unavailable("no-device")
        options.add_provider_for_devices(devices[:1], {})
        providers = None
    # enable_fallback covers a second path that retries on the CPU in Python.
    session = ort.InferenceSession(path, sess_options = options, providers = providers, enable_fallback = 0)
    session.disable_fallback()
    accepted = {provider, *(plugin or ())}
    if not accepted.intersection(session.get_providers()):
        raise Unavailable("cpu-fallback")
    # Older runtimes lack this report and rely on the strict option alone.
    report = getattr(session, "get_provider_graph_assignment_info", None)
    if report is not None and any(part.ep_name not in accepted for part in report()):
        raise Unavailable("cpu-fallback")
    return session


def open_onnx(header):
    """Not yet benchmarked on a Radeon. The owner opts in per model."""
    import numpy as np
    import onnxruntime as ort

    session = onnx_session(ort, header["backend"], header["path"])
    ports = {
        kind: [{"name": port.name, "type": port.type, "shape": port.shape} for port in found]
        for kind, found in (("inputs", session.get_inputs()), ("outputs", session.get_outputs()))
    }
    name = ports["inputs"][0]["name"]

    def run(values):
        (scores,) = session.run(None, {name: values})
        return scores

    # Compile and allocate now, so readiness and the memory reading describe real inference.
    run(np.zeros([size if isinstance(size, int) else 1 for size in ports["inputs"][0]["shape"]], np.float32))
    return run, {**ports, "runtime": ort.__version__}


def probe_onnx():
    import onnxruntime as ort

    found = []
    for backend in PROVIDERS:
        try:
            register(ort, backend)
            found.append(backend)
        except Exception:  # one broken plugin must not hide another provider
            continue
    return found


def wd_model(torch, path, device, dtype):
    """WD ViT v3 as ``logits(NHWC BGR 0-255 float32 array)``. Never consults the Hub."""
    import timm
    from safetensors.torch import load_file

    weights = load_file(path)
    with torch.device("meta"):
        model = timm.create_model(
            "vit_base_patch16_224", num_classes = weights["head.weight"].shape[0], img_size = 448,
            class_token = False, global_pool = "avg", fc_norm = False, act_layer = "gelu_tanh",
        )
    model.load_state_dict(weights, strict = True, assign = True)
    model = model.eval().to(device = device, dtype = dtype)

    def logits(values):
        pixels = torch.from_numpy(values).to(device).permute(0, 3, 1, 2)
        # Normalize in FP32. Casting raw pixel values first would lose precision.
        return model((pixels / 127.5 - 1).to(dtype)).float()

    return model, logits


def open_torch(header):
    """FP16 WD ViT v3 with every weight on the GPU, using Flash Attention when asked."""
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if header["backend"] not in probe_torch():
        raise Unavailable("no-device")
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    share = header["limit_mib"] * 2**20 / torch.cuda.get_device_properties(0).total_memory
    if share < 1:
        torch.cuda.set_per_process_memory_fraction(share)
    model, logits = wd_model(torch, header["path"], TORCH_DEVICE, torch.float16)
    if any(weight.device.type != TORCH_DEVICE for weight in model.parameters()):
        raise Unavailable("cpu-fallback")

    def infer(values, *kernels):
        # A named kernel fails if it is unavailable. PyTorch would otherwise pick another.
        with sdpa_kernel(list(kernels) or [
            SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
        ]):
            return logits(values)

    chosen = (SDPBackend.FLASH_ATTENTION,) if header["flash"] else ()
    sample = np.random.default_rng(0).uniform(0, 255, (1, 448, 448, 3)).astype(np.float32)
    first = infer(sample, *chosen)
    if first.device.type != TORCH_DEVICE or not torch.isfinite(first).all():
        raise Unavailable("failed")
    if chosen:
        # The ROCm kernel is experimental. Check it against plain attention on this very GPU.
        reference = infer(sample, SDPBackend.MATH)
        if torch.nn.functional.cosine_similarity(first, reference).item() < 0.999:
            raise Unavailable("flash")
    shape = list(first.shape)
    torch.cuda.empty_cache()

    def run(values):
        return infer(values, *chosen).sigmoid().cpu().numpy()

    run(sample)
    return run, {
        "inputs": [{"name": "input", "type": "tensor(float)", "shape": [1, 448, 448, 3]}],
        "outputs": [{"name": "output", "type": "tensor(float)", "shape": shape}],
        "runtime": torch.__version__, "device": torch.cuda.get_device_name(0),
        "attention": "flash" if chosen else "standard",
        "reserved_mib": torch.cuda.memory_reserved() >> 20,
    }


def probe_torch():
    import torch

    if find_spec("timm") is None or find_spec("safetensors") is None or not torch.cuda.is_available():
        return []
    return ["rocm" if torch.version.hip else "cuda"]


ENGINES = {"torch": (probe_torch, open_torch), "onnx": (probe_onnx, open_onnx)}


def failure(exc):
    if isinstance(exc, Unavailable):
        return str(exc)
    text = str(exc).lower()
    if isinstance(exc, MemoryError) or any(
        word in text for word in ("out of memory", "outofmemory", "failed to allocate", "bad_alloc")
    ):
        return "memory"
    if "fallback to cpu ep has been explicitly disabled" in text:
        return "cpu-fallback"
    return "failed"


def serve(requests, replies):
    import numpy as np

    run = None
    while (message := receive(requests)) is not None:
        header, payload = message
        try:
            if header["op"] == "load":
                run, details = ENGINES[header["engine"]][1](header)
                send(replies, {"ok": True, **details})
            else:
                # A copy, because PyTorch needs a writable array.
                values = np.frombuffer(payload, dtype = np.float32).reshape(header["shape"]).copy()
                scores = np.ascontiguousarray(run(values), dtype = np.float32)
                send(replies, {"ok": True, "shape": scores.shape}, scores.tobytes())
        except Exception as exc:
            send(replies, {"ok": False, "code": failure(exc), "type": type(exc).__name__})


def check(engine, path, *options):
    """Load and time one model. Pass ``standard`` to skip Flash Attention."""
    import numpy as np

    flash = engine == "torch" and "standard" not in options
    if flash:
        os.environ[FLASH_ENV] = "1"  # read when PyTorch loads
    (backend, *_) = ENGINES[engine][0]() or [None]
    if backend is None:
        raise Unavailable("provider-missing")
    start = time.monotonic()
    run, details = ENGINES[engine][1](
        {"backend": backend, "path": path, "flash": flash, "limit_mib": 1 << 20}
    )
    loaded, times = time.monotonic() - start, []
    shape = [size if isinstance(size, int) else 1 for size in details["inputs"][0]["shape"]]
    values = np.random.default_rng(0).random(shape, dtype = np.float32)
    for _ in range(20):
        start = time.monotonic()
        run(values)
        times.append((time.monotonic() - start) * 1000)
    return {
        **details, "backend": backend, "load_s": round(loaded, 2),
        "median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def main(arguments):
    command, *options = arguments
    if command == "check":
        # By hand, let the runtime's own error reach the owner.
        print(json.dumps(check(*options), indent = 2))
        return
    # Native libraries write to stdout. Keep the protocol on a private descriptor.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    if command == "probe":
        replies.write(json.dumps({"backends": ENGINES[options[0]][0]()}).encode() + b"\n")
        replies.flush()
    else:
        serve(sys.stdin.buffer, replies)


if __name__ == "__main__":
    main(sys.argv[1:])
