# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ostris v2 differential LoRA. Only training adds +B(A(x)) to Turbo and the learned LoRA.

Unlike an inference-time distillation patch, this preset is never needed for deployment.
https://huggingface.co/ostris/zimage_turbo_training_adapter
"""

import hashlib
import logging

REPO = "ostris/zimage_turbo_training_adapter"
REVISION = "654cd1bf8b3589d9442cb1c5e35221879e1af4f3"
FILENAME = "zimage_turbo_training_adapter_v2.safetensors"
SHA256 = "20a541d3e016ab8de0da076321b48b6cd9b3ffd072d9df830a068220ab2265f6"
RANK = 64
TURBO_BASES = {"tongyi-mai/z-image-turbo", "unsloth/z-image-turbo-unsloth-bnb-4bit"}
TARGETS = tuple(
    f"layers.{index}.{projection}"
    for index in range(30)
    for projection in (
        "adaLN_modulation.0",
        "attention.to_q",
        "attention.to_k",
        "attention.to_v",
        "attention.to_out.0",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
    )
)


def validate_adapter(mode, base_model, family):
    if mode == "off":
        return
    if mode != "ostris-v2":
        raise ValueError("zimage_training_adapter must be 'off' or 'ostris-v2'")
    if (family or "z-image").lower() != "z-image" or base_model.lower() not in TURBO_BASES:
        raise ValueError(
            "Ostris v2 requires Tongyi-MAI/Z-Image-Turbo or unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
        )


def download_adapter(token):
    from huggingface_hub import hf_hub_download
    from utils.hf_cache_settings import active_hf_hub_cache
    from utils.utils import hf_env_offline

    try:
        path = hf_hub_download(
            REPO,
            FILENAME,
            revision = REVISION,
            token = token or False,
            cache_dir = active_hf_hub_cache(),
            local_files_only = hf_env_offline(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {REPO}/{FILENAME} at {REVISION}. Check Hub access or cache "
            "the pinned file before training offline."
        ) from exc
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Invalid SHA-256 for {FILENAME}. Refresh the cached adapter.")
    return path


def _training_delta(a, b):
    import torch
    from torch.nn.functional import linear

    # No alpha tensors or network_alpha metadata in v2. alpha = rank gives unit scale.
    # Keep the input attached to autograd so earlier learned layers see this derivative.
    def add_delta(module, args, output):
        if module.training:
            # fp16 fallback keeps overflow-prone projections in fp32, including their residual.
            if getattr(module, "_unsloth_fp32_island", False):
                with torch.autocast(args[0].device.type, enabled = False):
                    delta = linear(linear(args[0].float(), a.float()), b.float())
            else:
                delta = linear(linear(args[0].to(a.dtype), a), b)
            return output + delta.to(output.dtype)
        return output

    return add_delta


def install_adapter(transformer, path, device):
    """Hook the outer projection after quantization, including PEFT-wrapped targets.

    Frozen tensors live outside the module state, optimizer, EMA and checkpoint. The
    trainer switches to eval for previews and restores train even on sampling errors.
    """
    import torch
    from safetensors import safe_open

    hooks = []
    with safe_open(path, framework = "pt", device = "cpu") as weights:
        expected = {
            f"diffusion_model.{name}.lora_{side}.weight" for name in TARGETS for side in "AB"
        }
        if set(weights.keys()) != expected:
            raise ValueError("Unexpected Ostris v2 adapter keys")
        for name in TARGETS:
            module = transformer.get_submodule(name)
            prefix = f"diffusion_model.{name}"
            a = weights.get_tensor(f"{prefix}.lora_A.weight")
            b = weights.get_tensor(f"{prefix}.lora_B.weight")
            if (
                a.shape != (RANK, module.in_features)
                or b.shape != (module.out_features, RANK)
                or a.dtype != torch.bfloat16
                or b.dtype != torch.bfloat16
            ):
                raise ValueError(f"Ostris v2 adapter does not match {name}")
            hooks.append((module, _training_delta(a.to(device), b.to(device))))
    for module, hook in hooks:
        module.register_forward_hook(hook)
    logging.getLogger(__name__).info(
        "Z-Image Turbo differential LoRA: %s/%s@%s, rank %d, scale +1, %d training-only projections",
        REPO,
        FILENAME,
        REVISION,
        RANK,
        len(hooks),
    )
