# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Standalone GPU inference process. Imports only the owner's runtime, never Studio's packages.

Exiting is the only release that returns compiled kernels and the HIP or CUDA context, so
Studio runs one of these per model. The owner can also run it by hand:

    python tagging_gpu_worker.py probe torch
    python tagging_gpu_worker.py check torch /srv/studio/wd/model.safetensors
    python tagging_gpu_worker.py check onnx /srv/studio/ram-plus/ram_plus.onnx
    python tagging_gpu_worker.py check sam3 /srv/models/sam3.1 photo.jpg cat "remote control"
"""

import json
import os
import re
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


def send(
    stream,
    header,
    payload = b"",
):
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
            settings.update(
                arena_extend_strategy = "kSameAsRequested", cudnn_conv_algo_search = "HEURISTIC"
            )
            getattr(ort, "preload_dlls", lambda: None)()
        providers = [(provider, settings)]
    else:
        devices = [
            device
            for device in ort.get_ep_devices()
            if device.ep_name in {provider, *plugin}
            and device.device.type == ort.OrtHardwareDeviceType.GPU
        ]
        if not devices:
            raise Unavailable("no-device")
        options.add_provider_for_devices(devices[:1], {})
        providers = None
    # enable_fallback covers a second path that retries on the CPU in Python.
    session = ort.InferenceSession(
        path, sess_options = options, providers = providers, enable_fallback = 0
    )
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
    run(
        np.zeros(
            [size if isinstance(size, int) else 1 for size in ports["inputs"][0]["shape"]],
            np.float32,
        )
    )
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
            "vit_base_patch16_224",
            num_classes = weights["head.weight"].shape[0],
            img_size = 448,
            class_token = False,
            global_pool = "avg",
            fc_norm = False,
            act_layer = "gelu_tanh",
        )
    model.load_state_dict(weights, strict = True, assign = True)
    model = model.eval().to(device = device, dtype = dtype)

    def logits(values):
        pixels = torch.from_numpy(values).to(device).permute(0, 3, 1, 2)
        # Normalize in FP32. Casting raw pixel values first would lose precision.
        return model((pixels / 127.5 - 1).to(dtype)).float()

    return model, logits


def claim_torch(torch, header):
    """Check the device and cap this process at the owner's memory limit."""
    if header["backend"] not in torch_backends(torch):
        raise Unavailable("no-device")
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    share = header["limit_mib"] * 2**20 / torch.cuda.get_device_properties(0).total_memory
    if share < 1:
        torch.cuda.set_per_process_memory_fraction(share)


def open_torch(header):
    """FP16 WD ViT v3 with every weight on the GPU, using Flash Attention when asked."""
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if header["backend"] not in probe_torch():
        raise Unavailable("no-device")
    claim_torch(torch, header)
    model, logits = wd_model(torch, header["path"], TORCH_DEVICE, torch.float16)
    if any(weight.device.type != TORCH_DEVICE for weight in model.parameters()):
        raise Unavailable("cpu-fallback")

    def infer(values, *kernels):
        # A named kernel fails if it is unavailable. PyTorch would otherwise pick another.
        with sdpa_kernel(
            list(kernels)
            or [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
        ):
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
        "runtime": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "attention": "flash" if chosen else "standard",
        "reserved_mib": torch.cuda.memory_reserved() >> 20,
    }


def torch_backends(torch):
    if not torch.cuda.is_available():
        return []
    return ["rocm" if torch.version.hip else "cuda"]


def probe_torch():
    import torch
    if find_spec("timm") is None or find_spec("safetensors") is None:
        return []
    return torch_backends(torch)


SAM3_TOKENS = 32  # The text encoder's fixed length, including the start and end tokens
# Older hipBLASLt builds return wrong 16-bit products on RX 9000. Studio's own fix cannot reach this process.
FP32_ONLY = ("gfx1200", "gfx1201")


AOTRITON = "aotriton"
# Devices where PyTorch's experimental ROCm attention was measured to be faster with matching results,
# and the oldest (ROCm, PyTorch) that was tested. Every load checks the kernels again.
AOTRITON_TESTED = {"gfx1151": ((7, 2), (2, 11))}


def device_architecture(torch):
    return getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").partition(":")[0]


def sam3_features():
    """Optional features this device is known to support. Only the host decides whether to use them."""
    import torch

    def version(text):
        return tuple(int(part) for part in re.findall(r"\d+", text or "")[:2])

    oldest = AOTRITON_TESTED.get(device_architecture(torch)) if torch.version.hip else None
    if (
        oldest
        and version(torch.version.hip) >= oldest[0]
        and version(torch.__version__) >= oldest[1]
    ):
        return [AOTRITON]
    return []


def open_sam3(header):
    """SAM 3 image model. ``begin`` encodes an image and its labels, ``find`` runs one label and
    ``end`` drops the image and its working memory, which is twice the size of the weights.

    Separate calls let Studio cancel between labels."""
    import numpy as np
    import torch
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import Sam3Model, Sam3Processor

    claim_torch(torch, header)
    if device_architecture(torch) in FP32_ONLY:
        dtype = torch.float32
    elif torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        raise Unavailable("no-device")
    local = {"local_files_only": True, "trust_remote_code": False}
    processor = Sam3Processor.from_pretrained(header["path"], **local)
    model, info = Sam3Model.from_pretrained(
        header["path"],
        use_safetensors = True,
        dtype = dtype,
        output_loading_info = True,
        **local,
    )
    # Transformers otherwise fills absent weights with random values and only warns.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise Unavailable("incomplete")
    model = model.eval().to(TORCH_DEVICE)
    if any(weight.device.type != TORCH_DEVICE for weight in model.parameters()):
        raise Unavailable("cpu-fallback")
    current = {}

    def begin(header, payload):
        current.clear()
        if any(
            len(ids) > SAM3_TOKENS for ids in processor.tokenizer(header["labels"])["input_ids"]
        ):
            return {"fits": False}, b""
        image = Image.frombytes("RGB", header["size"], payload)
        pixels = processor(images = image, return_tensors = "pt")["pixel_values"].to(
            TORCH_DEVICE, dtype
        )
        text = processor(text = header["labels"], return_tensors = "pt").to(TORCH_DEVICE)
        current.update(vision = model.get_vision_features(pixel_values = pixels), text = text)
        torch.cuda.synchronize()  # Kernels run asynchronously. Reply only once the GPU is idle.
        return {"fits": True}, b""

    def find(header, payload):
        row = slice(header["label"], header["label"] + 1)
        output = model(
            vision_embeds = current["vision"],
            input_ids = current["text"]["input_ids"][row],
            attention_mask = current["text"]["attention_mask"][row],
        )
        # The presence token says whether the label is in the image at all.
        presence = output.presence_logits[0].float().sigmoid()
        scores = output.pred_logits[0].float().sigmoid() * presence
        boxes = output.pred_boxes[0].float()
        if not (torch.isfinite(scores).all() and torch.isfinite(boxes).all()):
            raise Unavailable("failed")
        boxes = boxes.clamp(0, 1)
        keep = (scores > header["threshold"]) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
        matches = keep.nonzero()[:, 0]
        best = matches[scores[matches].argsort(descending = True, stable = True)][: header["limit"]]
        masks = output.pred_masks[0][best].float()
        if not torch.isfinite(masks).all():
            raise Unavailable("failed")
        # One row per match: score, box as fractions of the image, then mask probabilities.
        rows = torch.cat([scores[best, None], boxes[best], masks.sigmoid().flatten(1)], dim = 1)
        return {
            "matches": len(matches),
            "mask": list(masks.shape[1:]),
        }, rows.cpu().numpy().tobytes()

    def end(header, payload):
        current.clear()
        torch.cuda.empty_cache()
        return {}, b""

    def run(header, payload):
        return {"begin": begin, "find": find, "end": end}[header["op"]](header, payload)

    # Compile and allocate now, so readiness and the memory reading describe real inference.
    sample = np.full((64, 64, 3), 127, np.uint8)
    sample[16:48, 16:48] = (200, 30, 30)
    run({"op": "begin", "size": [64, 64], "labels": ["red square"]}, sample.tobytes())
    if header["flash"]:
        # These kernels are experimental. Check them against plain attention on this very GPU.
        pixels = processor(images = Image.fromarray(sample), return_tensors = "pt")["pixel_values"]
        pixels = pixels.to(TORCH_DEVICE, dtype)

        def encode():
            vision = model.get_vision_features(pixel_values = pixels)
            output = model(vision_embeds = vision, **current["text"])
            return [
                part.float().flatten()
                for part in (vision.fpn_hidden_states[-2], output.pred_boxes, output.pred_masks)
            ]

        accelerated = encode()
        with sdpa_kernel(SDPBackend.MATH):
            reference = encode()
        if any(
            not torch.isfinite(ours).all()
            or torch.nn.functional.cosine_similarity(ours, plain, dim = 0) < 0.99
            for ours, plain in zip(accelerated, reference)
        ):
            raise Unavailable("flash")
        del accelerated, reference
    run({"op": "find", "label": 0, "threshold": 0.0, "limit": 50}, b"")
    run({"op": "end"}, b"")
    return run, {
        "inputs": [],
        "outputs": [],
        "runtime": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        # What this process may use. PyTorch still picks the kernel for each call.
        "attention": AOTRITON if header["flash"] else "standard",
        "precision": str(dtype).removeprefix("torch."),
        "reserved_mib": torch.cuda.memory_reserved() >> 20,
    }


def probe_sam3():
    import torch
    if any(find_spec(name) is None for name in ("torchvision", "safetensors", "transformers")):
        return []
    # Releases before SAM 3 lack this module.
    return torch_backends(torch) if find_spec("transformers.models.sam3") is not None else []


ENGINES = {
    "torch": (probe_torch, open_torch),
    "onnx": (probe_onnx, open_onnx),
    "sam3": (probe_sam3, open_sam3),
}
FEATURES = {"sam3": sam3_features}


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
            elif header["op"] != "run":
                # The engine defines its own operations and replies.
                details, data = run(header, payload)
                send(replies, {"ok": True, **details}, data)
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
        **details,
        "backend": backend,
        "load_s": round(loaded, 2),
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def check_sam3(
    path,
    image,
    *labels,
    repeat = 10,
):
    """Load SAM 3, segment one image and time it. Images are read as stored, ignoring EXIF rotation."""
    import numpy as np
    import torch
    from PIL import Image

    (backend, *_) = probe_sam3() or [None]
    if backend is None:
        raise Unavailable("provider-missing")
    start = time.monotonic()
    flash = backend == "rocm" and os.environ.get(FLASH_ENV) == "1"
    run, details = open_sam3(
        {"backend": backend, "path": path, "flash": flash, "limit_mib": 1 << 20}
    )
    loaded = time.monotonic() - start
    torch.cuda.reset_peak_memory_stats()
    image, times = Image.open(image).convert("RGB"), {"image": [], "label": []}
    for _ in range(repeat):
        found = []
        start = time.monotonic()
        reply, _ = run({"op": "begin", "size": image.size, "labels": list(labels)}, image.tobytes())
        if not reply["fits"]:
            raise SystemExit("A label is too long.")
        times["image"].append((time.monotonic() - start) * 1000)
        for index, label in enumerate(labels):
            start = time.monotonic()
            reply, data = run({"op": "find", "label": index, "threshold": 0.5, "limit": 50}, b"")
            times["label"].append((time.monotonic() - start) * 1000)
            height, width = reply["mask"]
            for row in np.frombuffer(data, np.float32).reshape(-1, 5 + height * width):
                found.append(
                    {
                        "label": label,
                        "score": round(float(row[0]), 4),
                        "box": [
                            round(float(edge * side), 1)
                            for edge, side in zip(row[1:5], image.size * 2)
                        ],
                        "mask_area": round(float((row[5:] > 0.5).mean()), 6),
                    }
                )
    return {
        **details,
        "backend": backend,
        "load_s": round(loaded, 2),
        **{f"{name}_median_ms": round(float(np.median(taken)), 1) for name, taken in times.items()},
        "peak_reserved_mib": torch.cuda.max_memory_reserved() >> 20,
        "segments": found,
    }


def main(arguments):
    command, *options = arguments
    if command == "check":
        # By hand, let the runtime's own error reach the owner.
        engine, *rest = options
        print(json.dumps(check_sam3(*rest) if engine == "sam3" else check(engine, *rest), indent = 2))
        return
    # Native libraries write to stdout. Keep the protocol on a private descriptor.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    if command == "probe":
        report = {"backends": ENGINES[options[0]][0]()}
        if report["backends"] and options[0] in FEATURES:
            report["features"] = FEATURES[options[0]]()
        replies.write(json.dumps(report).encode() + b"\n")
        replies.flush()
    else:
        serve(sys.stdin.buffer, replies)


if __name__ == "__main__":
    main(sys.argv[1:])
