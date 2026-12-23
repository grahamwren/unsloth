# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU-only differential LoRA, with no Hub downloads."""

import hashlib
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from core.training import diffusion_zimage_adapter as adapter
from core.training.diffusion_checkpoint import CheckpointIdentity, identity_for_config
from core.training.diffusion_samples import plan_samples
from core.training.diffusion_train_common import _config_from_dict
from models.training import DiffusionTrainingStartRequest

BASE = "Tongyi-MAI/Z-Image-Turbo"
NF4 = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
REQUEST = dict(base_model = BASE, data_dir = "images", output_dir = "style")


@pytest.mark.parametrize("base", [BASE, NF4])
def test_style_request_and_resume(base):
    request = DiffusionTrainingStartRequest(
        **{**REQUEST, "base_model": base},
        zimage_training_adapter = "ostris-v2",
        train_steps = 150,
        resolution = 512,
        sample_every = 50,
    )
    cfg = _config_from_dict(request.model_dump()).normalized()
    assert cfg.resolved_family == "z-image"
    assert (cfg.lora_rank, cfg.learning_rate, cfg.train_batch_size, cfg.seed) == (16, 1e-4, 1, 42)
    plan = plan_samples(cfg, cfg.resolved_family, ["style"])
    assert (plan.steps, plan.guidance, plan.uses_cfg) == (9, 0, False)
    standard = replace(cfg, zimage_training_adapter = "off")
    assert plan_samples(standard, "z-image", ["style"]).steps == 8
    old = identity_for_config(standard).as_dict()
    old.pop("zimage_training_adapter")
    legacy = CheckpointIdentity.from_dict(old)
    assert legacy.mismatch_reason(identity_for_config(standard)) is None
    differential = identity_for_config(cfg)
    assert "training adapter" in legacy.mismatch_reason(differential)
    assert "training adapter" in differential.mismatch_reason(legacy)
    assert CheckpointIdentity.from_dict(differential.as_dict()) == differential


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_model": "Tongyi-MAI/Z-Image"},
        {"base_model": "other/Z-Image-Turbo"},
        {"base_model": "Tongyi-MAI/Z-Image-De-Turbo"},
        {"model_family": "sdxl"},
        {"zimage_training_adapter": "/tmp/foo.safetensors"},
    ],
)
def test_rejects_unverified_bases_and_adapters(overrides):
    payload = {**REQUEST, "zimage_training_adapter": "ostris-v2", **overrides}
    with pytest.raises(ValueError):
        DiffusionTrainingStartRequest(**payload)
    with pytest.raises(ValueError):
        _config_from_dict(payload).normalized()


def test_rocm_prequant_keeps_nf4(monkeypatch):
    from core.training import diffusion_dit_trainer as dit

    monkeypatch.setattr(dit, "torch_is_rocm", lambda: True)
    cfg = _config_from_dict(
        {
            **REQUEST,
            "base_model": NF4,
            "base_precision": "auto",
            "zimage_training_adapter": "ostris-v2",
        }
    ).normalized()
    assert dit._resolve_base_precision(cfg, dit._SPECS["z-image"], "cuda") == "nf4"


def test_request_schema():
    fields = DiffusionTrainingStartRequest.model_json_schema()["properties"]
    assert fields["zimage_training_adapter"]["enum"] == ["off", "ostris-v2"]
    assert fields["zimage_training_adapter"]["default"] == "off"


def test_download_is_pinned_offline_and_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "adapter"
    path.write_bytes(b"test")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    calls = []

    def fetch(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        return path

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    with pytest.raises(ValueError, match = "SHA-256"):
        adapter.download_adapter(None)
    assert calls == [
        (
            adapter.REPO,
            adapter.FILENAME,
            dict(
                revision = adapter.REVISION,
                local_files_only = True,
                token = False,
                cache_dir = str(tmp_path),
            ),
        )
    ]
    monkeypatch.setattr(adapter, "SHA256", hashlib.sha256(b"test").hexdigest())
    assert adapter.download_adapter("provided") == path
    assert calls[-1][-1]["token"] == "provided"

    def missing(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)
    with pytest.raises(RuntimeError, match = "pinned file"):
        adapter.download_adapter(None)


def test_frozen_delta_and_input_gradient_survive_checkpoint_recompute(tmp_path, monkeypatch):
    from torch.utils.checkpoint import checkpoint

    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias = False))
    model[0].weight.data.copy_(torch.eye(2))
    model.requires_grad_(False)
    monkeypatch.setattr(adapter, "TARGETS", ("0",))
    monkeypatch.setattr(adapter, "RANK", 1)
    path = tmp_path / "weights"
    tensors = {
        "diffusion_model.0.lora_A.weight": torch.tensor([[1, 2]], dtype = torch.bfloat16),
        "diffusion_model.0.lora_B.weight": torch.tensor([[3], [4]], dtype = torch.bfloat16),
    }
    save_file(tensors, path)
    adapter.install_adapter(model, path, "cpu")
    x = torch.tensor([[2.0, 3.0]], requires_grad = True)
    result = checkpoint(model, x, use_reentrant = False)
    torch.testing.assert_close(result, torch.tensor([[26.0, 35.0]]))
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[8.0, 15.0]]))
    torch.testing.assert_close(model.eval()(x), x)
    torch.testing.assert_close(model.train()(x), result)
    assert list(model.state_dict()) == ["0.weight"]
    torch.testing.assert_close(model[0].weight, torch.eye(2))
    assert model[0].weight.grad is None


@pytest.mark.parametrize("bad", ["missing", "shape", "dtype"])
def test_bad_adapter_is_never_partially_applied(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(adapter, "TARGETS", ("0", "1"))
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    weights = {
        f"diffusion_model.{i}.lora_{side}.weight": torch.ones(shape, dtype = torch.bfloat16)
        for i in range(2)
        for side, shape in [("A", (64, 2)), ("B", (2, 64))]
    }
    key = "diffusion_model.1.lora_B.weight"
    b = weights.pop(key)
    if bad != "missing":
        weights[key] = b.float() if bad == "dtype" else b[:1]
    path = tmp_path / "weights"
    save_file(weights, path)
    with pytest.raises(ValueError, match = "Ostris"):
        adapter.install_adapter(model, path, "cpu")
    assert not model[0]._forward_hooks


def test_real_diffusers_peft_export_has_only_learned_weights(tmp_path, monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    model = diffusers.ZImageTransformer2DModel(
        dim = 32,
        n_layers = 1,
        n_refiner_layers = 0,
        n_heads = 2,
        n_kv_heads = 2,
        axes_dims = [4, 6, 6],
    ).requires_grad_(False)
    model.add_adapter(peft.LoraConfig(r = 2, lora_alpha = 2, target_modules = ["to_q"]))
    monkeypatch.setattr(adapter, "TARGETS", adapter.TARGETS[:8])
    weights = {}
    for name in adapter.TARGETS:
        module = model.get_submodule(name)
        prefix = f"diffusion_model.{name}"
        weights[f"{prefix}.lora_A.weight"] = torch.ones(
            (64, module.in_features), dtype = torch.bfloat16
        )
        weights[f"{prefix}.lora_B.weight"] = torch.ones(
            (module.out_features, 64), dtype = torch.bfloat16
        )
    path = tmp_path / "weights"
    save_file(weights, path)
    adapter.install_adapter(model, path, "cpu")
    q = model.layers[0].attention.to_q
    x = torch.ones(1, 32)
    base = q.base_layer(x)
    model.train()
    torch.testing.assert_close(q(x), base + 2048)
    q(x).sum().backward()
    learned = [p for p in model.parameters() if p.requires_grad]
    assert len(learned) == 2 and all(p.grad is not None for p in learned)
    torch.optim.SGD(learned, lr = 0.01).step()
    model.eval()
    assert not torch.equal(q(x), base)
    torch.testing.assert_close(q(x), base + q.lora_B.default(q.lora_A.default(x)))
    exported = peft.get_peft_model_state_dict(model)
    assert set(exported) == {f"layers.0.attention.to_q.lora_{side}.weight" for side in "AB"}

    from core.training.diffusion_lora_fast import install_fast_lora, uninstall_fast_lora

    assert install_fast_lora(model) == 1
    with torch.autocast("cpu", dtype = torch.bfloat16):
        preview = model.eval().layers[0].attention.to_q(x)
        prediction = model.train().layers[0].attention.to_q(x)
    torch.testing.assert_close(prediction, preview + 2048)
    uninstall_fast_lora(model)
