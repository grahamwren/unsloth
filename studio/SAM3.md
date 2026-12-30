# SAM 3.1 segmentation on a GPU

Studio can run `unsloth/sam3.1` on a Radeon or NVIDIA GPU to find objects named by text labels in a
single image. It uses the same endpoints and request as [Grounded SAM](GROUNDED_SAM.md), which stays
available on the CPU. Video, tracking and box prompts are not supported.

It runs only on the GPU. If the GPU cannot take the work, the request fails with a reason. It never
falls back to the CPU or to Grounded SAM.

This is separate from **Mask from text** in Images, which downloads and manages its own copy.

## Provisioning

Studio never downloads these files for this service. The server owner provides them.

1. Use a Python environment with a ROCm or CUDA build of PyTorch, plus `torchvision`, `safetensors` and
   `transformers==5.5.4`. If that is not Studio's own environment, set `UNSLOTH_SAM3_GPU_PYTHON` to its
   interpreter's absolute path.
2. Read the [SAM License](https://huggingface.co/unsloth/sam3.1/blob/main/LICENSE), then download the pinned
   revision. It takes about 1.7 GB.

   ```bash
   hf download unsloth/sam3.1 --revision cd3538905f98152ba184d2791fc5aa5d06e2ae45 \
     --local-dir /srv/models/sam3.1 \
     config.json model.safetensors processor_config.json tokenizer.json tokenizer_config.json
   ```

   Studio requires this SHA-256 for `model.safetensors` and checks it before every load:
   `28cd71c60e3034fc05ab67aa6b960d5340087fc72e456f2989b50294dd6b4dc9`. It does not check the other files.
3. Check the device outside Studio. This segments one image ten times and prints the timings, memory and matches.

   ```bash
   HIP_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -I studio/backend/core/inference/tagging_gpu_worker.py \
     check sam3 /srv/models/sam3.1 photo.jpg cat "remote control"
   ```
4. Set `UNSLOTH_SAM3_DIR=/srv/models/sam3.1` and restart Studio. Setting it is the opt-in.

| Variable | Default | Meaning |
|---|---|---|
| `UNSLOTH_SAM3_DIR` | unset | Absolute model directory. Leave it unset to disable the service. |
| `UNSLOTH_SAM3_GPU_PYTHON` | Studio's Python | Interpreter for the worker. |
| `UNSLOTH_SAM3_GPU_MIB` | 8192 | Free memory needed to run, and the most the worker may hold. |
| `UNSLOTH_SAM3_ROCM_AOTRITON` | `auto` | [Faster attention on Radeon](#faster-attention-on-radeon). |
| `UNSLOTH_TAGGER_GPU_ID` | the only GPU | Physical index. Required when several GPUs are visible. Shared with GPU tagging. |
| `UNSLOTH_TAGGER_GPU_IDLE_SECONDS` | 300 | Idle time before the worker exits. Shared with GPU tagging. |

`UNSLOTH_TAGGER_DEVICE` does not affect this service.

## Access and model choice

Authentication is the same as for Grounded SAM. If the account has a model allowlist, it must permit
`unsloth/sam3.1`. Clients cannot choose a device, a path or an image URL.

If a request omits `model`, Studio uses SAM 3.1 when it is enabled for the account and Grounded SAM
otherwise. A GPU problem does not change that choice. Send
`grounded-sam/grounding-dino-tiny-sam2.1-hiera-tiny` to use the CPU instead.

`GET /v1/images/segmenters` marks the default with `recommended`. Its `acceleration.status` is `ready` when a
runtime was found, `loaded` after a complete GPU inference, or `unavailable` with a `reason`.

## Response

The fields are those of Grounded SAM, with these differences:

- `device` is `gpu`. Grounded SAM omits it.
- `mask_score` is omitted, because SAM 3 does not estimate mask quality.
- `score` is the match score multiplied by the model's estimate that the label is in the image at all.
- Each label is searched separately and overlapping boxes are not merged. The same object can appear under
  two labels.
- Masks are predicted at 288 × 288 and upsampled. Boxes are computed in BF16, so their edges can be
  off by several pixels on a large image. Use the mask for precise edges.

A label longer than 32 text tokens, including the start and end tokens, returns HTTP 422.

## Sharing the GPU

The model runs in the same kind of isolated process as [GPU tagging](IMAGE_TAGGING.md#sharing-the-gpu), under the
same rules. It runs beside chat, never unloads another model, is refused during training and exits
before a chat, image or video model loads.

- **Memory.** Working memory is returned after each request, and each request first checks that it is available
  again with 1 GiB to spare. If it is not, the worker exits and the request returns HTTP 503.
- **Queue.** Tagging and segmentation take turns on the same GPU, at most eight jobs and two per account.
- **Time limit.** Inference stops with HTTP 504 after 120 seconds, excluding model loading. That covers all labels.
- **Cancellation.** After a disconnect, Studio waits up to five seconds for the current label, skips the rest and
  keeps the model loaded. If the label takes longer, Studio ends the process.
- **Failures.** A load that fails for any reason except memory or training is not retried until Studio restarts.

## Measurements

The standalone check on a Radeon 8060S (gfx1151) with ROCm 7.2 and PyTorch 2.11 took 3.6 s to load,
1.2 s per image and 0.3 s per label. PyTorch held 2064 MiB between requests and 6178 MiB at the peak.

The CUDA path is untested. RX 9000 cards (gfx1200 and gfx1201) use FP32 instead of BF16, because
some ROCm releases return wrong 16-bit results there. That path is also untested and needs more memory,
so raise `UNSLOTH_SAM3_GPU_MIB` if a load reports too little.

### Faster attention on Radeon

PyTorch has experimental ROCm attention kernels behind `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. On the same Radeon
they cut the time per image from 1.22 s to 0.46 s and per label from 304 ms to 70 ms, under the same
memory limit. Masks of a test shape matched the default ones at over 99.98% IoU.

`UNSLOTH_SAM3_ROCM_AOTRITON` controls them for this worker only:

| Value | Behavior |
|---|---|
| `auto` (default) | Used on tested hardware: gfx1151 with ROCm 7.2 and PyTorch 2.11, or later versions of either. |
| `1` | Used on any Radeon. A failure is reported, not worked around. |
| `0` | Never used. |

At every load the worker compares the accelerated results with plain attention. In `auto`, if they differ, or
the worker crashes or does not load in time, Studio starts one clean worker with standard attention and keeps using
standard attention until it restarts. The setting has no effect on NVIDIA.

In the catalog, `acceleration.attention_policy` is `auto`, `on` or `off`. Once the model is loaded, `attention` is
`aotriton` or `standard`, and `attention_fallback` is `true` if `auto` had to fall back. `aotriton` means the kernels are
available to PyTorch, which still picks one for each call.

To compare on your own images, run the check above with and without
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` in front of it.

## Tests

From `studio/backend`, run `python -m pytest tests/test_sam3.py`. It needs no GPU or downloaded weights. With PyTorch,
torchvision and Transformers installed, it also compares the worker with Transformers' own
post-processing on a tiny random model.
