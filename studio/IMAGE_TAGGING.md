# Local image tagging

Studio can classify a single image with an owner-provisioned tagger. By default each
adapter runs an ONNX graph with ONNX Runtime on the CPU. The owner can
[move WD to the GPU](#gpu-placement), where it runs beside a loaded chat model.
The experimental [XDNA 2 worker](XDNA_TAGGING.md) takes precedence for WD when
`UNSLOTH_WD_VIT_TAGGER_V3_DEVICE=npu`. It reports `device=npu` and never falls back.

| Model ID | Use | Categories | Ratings | Directory variable |
|---|---|---|---|---|
| `xinyu1205/recognize-anything-plus-model` (RAM++) | General photos, recommended | `general` | none | `UNSLOTH_RAM_PLUS_DIR` |
| `SmilingWolf/wd-vit-tagger-v3` | Anime and illustration | `general`, `character`, `rating` | four | `UNSLOTH_WD_VIT_TAGGER_V3_DIR` |

## Provisioning

Install the optional `onnxruntime` CPU package in Studio's Python environment.
For each adapter, put its files in a directory controlled by the server owner, set
the directory variable to that absolute path in the server environment and restart
Studio. Leave a variable unset to disable its adapter.

### RAM++

The official repository publishes only a PyTorch pickle checkpoint, which Studio
never loads. Use the fp32 ONNX export from `imagent/ram-plus-onnx`, a third-party
conversion of that checkpoint. Run this once on any machine with network access,
then copy the directory to the server if needed:

```sh
UNSLOTH_RAM_PLUS_DIR=/srv/studio/ram-plus   # any absolute directory
base=https://huggingface.co/imagent/ram-plus-onnx/resolve/ceffc7a263e5d9cb24cec8216541c7b3c2221162
mkdir -p "$UNSLOTH_RAM_PLUS_DIR"
cd "$UNSLOTH_RAM_PLUS_DIR"
for file in ram_plus.onnx ram_tag_list.txt ram_tag_list_threshold.txt; do
  curl -fL -o "$file" "$base/$file"
done
shasum -a 256 -c <<'EOF'
4197a2cd19b6623e1286e9feda991e793fed7749ed9cee9793b174fee0eb844f  ram_plus.onnx
5d96d2f7225527480ad773aaac76b6e5c08a18adf6eae9ca7d2ab923d5e7bd8b  ram_tag_list.txt
b6f81d0de1bc7f9c251af512c413eae976c77dbfbadf700d4e3d90510f4c6447  ram_tag_list_threshold.txt
EOF
```

Studio checks the same SHA-256 values before it creates the session and refuses any
other file. This is deliberate. Other RAM++ exports have the same shapes but expect
different normalization or return different outputs, which a graph does not declare.
A mismatch returns HTTP 503 and logs `ArtifactMismatch`.

The tag list and thresholds are byte-identical to `ram/data` in
`xinyu1205/recognize-anything` at `7cb804a8609e9f4b1a50b7f31436d2df40bb9481`.
The graph was compared with the original PyTorch code and official checkpoint
(SHA-256 `497c1788…0e87d`) on that repository's four demo photos. The largest
probability difference was 3e-6 and the selected tags were identical.

The graph is 1.9 GB. On an M1 Max, a process that loaded it and tagged one image
peaked near 3.7 GiB of memory and each inference took about 2 seconds on two threads.

### WD ViT v3

Put trusted `model.onnx` and `selected_tags.csv` files from the **same revision**
of the WD ViT v3 repository in the directory.

On the CPU, the server loads one session per adapter lazily and reuses it until process exit, so
using both keeps both in memory. Restart after replacing a file. Each adapter checks
the input shape and vocabulary width. The WD adapter cannot detect a different vocabulary with the same number of labels.

An authenticated Studio session or API key, including an inference-only key,
can use taggers permitted by the account's model allowlist. Keyless requests
are refused. Clients cannot supply model paths or remote URLs. Neither endpoint
downloads files.

## GPU placement

GPU tagging is off until the server owner sets `UNSLOTH_TAGGER_DEVICE` and restarts Studio:

| Value | Behavior |
|---|---|
| `cpu` (default) | Never looks for a GPU. |
| `gpu` | Uses the GPU for each tagger enabled there. If it cannot, the request fails with HTTP 503 and a reason. |
| `auto` | Prefers the GPU. Falls back to CPU on GPU unavailability and reports `fallback_reason`. A queue timeout still returns 503. |

Clients cannot choose a device. Every result reports the `device` that ran it.

| Tagger | GPU engine | Status |
|---|---|---|
| WD ViT v3 | PyTorch FP16 | Benchmarked on a Radeon 8060S (gfx1151) with ROCm 7.2. The NVIDIA path is untested. |
| RAM++ | ONNX Runtime with MIGraphX or CUDA | Not benchmarked. Stays on the CPU unless you [opt in](#ram-on-a-gpu). |

### WD on a Radeon

1. Use Linux with access to `/dev/kfd` and `/dev/dri/renderD*`, and a Python environment with
   PyTorch 2.11.0+rocm7.2, timm 1.0.22, safetensors and NumPy. That combination was benchmarked.
2. Add `model.safetensors` beside `selected_tags.csv` in `UNSLOTH_WD_VIT_TAGGER_V3_DIR`. Both must come from
   revision `7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f`. Keep `model.onnx` there for `cpu` and `auto`.

   ```sh
   cd "$UNSLOTH_WD_VIT_TAGGER_V3_DIR"
   curl -fLO https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f/model.safetensors
   shasum -a 256 -c <<'EOF'
   ee78db0cd9f1c7e01578cc89661a10c73675d60c30e235e505c391f57ea4d4e5  model.safetensors
   298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217  selected_tags.csv
   EOF
   ```

   Studio checks the same values before each load.
3. If that environment is not Studio's own, set `UNSLOTH_WD_VIT_TAGGER_V3_GPU_PYTHON` to its interpreter's absolute path.
4. Check the device outside Studio. This loads the model, confirms that every weight is on the GPU and
   times 20 inferences. Repeat it with `standard` appended to time the fallback.

   ```sh
   HIP_VISIBLE_DEVICES=0 "$UNSLOTH_WD_VIT_TAGGER_V3_GPU_PYTHON" -I \
     studio/backend/core/inference/tagging_gpu_worker.py check torch "$UNSLOTH_WD_VIT_TAGGER_V3_DIR/model.safetensors"
   ```
5. Set `UNSLOTH_TAGGER_DEVICE` and restart Studio.

The worker first tries Flash Attention, which needs an experimental AOTriton switch on this Radeon. The switch
is set only in that worker. Before serving, the worker compares Flash with plain attention on the same input.
If they disagree, or the kernel fails or crashes, Studio starts a clean worker with standard FP16 attention.
Set `UNSLOTH_TAGGER_GPU_FLASH=0` to skip Flash.

In the benchmark, local time per image was 17 ms at the median with Flash, 39 ms with standard FP16 and
344 ms on the CPU. Of 128 photos, FP16 changed the tags selected at 0.35 on six.

### Options

| Variable | Default | Meaning |
|---|---|---|
| `UNSLOTH_TAGGER_GPU_ID` | the only GPU | Physical index. Required when several GPUs are visible. |
| `UNSLOTH_TAGGER_GPU_IDLE_SECONDS` | 300 | Idle time before the worker exits. 0 exits after every request. |
| `UNSLOTH_WD_VIT_TAGGER_V3_GPU_MIB` | 2048 | Free memory needed to load, and the most the worker may hold. |
| `UNSLOTH_RAM_PLUS_GPU_MIB` | 6144 | The same for RAM++. This is a guess, not a measurement. |

### Sharing the GPU

- **Chat keeps running.** Tagging overlaps chat replies and document search. It never unloads another model.
- **Memory comes first.** Before a load, and at most every five seconds while warm, Studio requires the limit above
  plus 1 GiB of free memory, after subtracting what loaded image and video models still expect to use. If chat
  grows into that margin, the next tagging request releases the tagger and is refused or uses the CPU.
- **Models take priority.** An idle tagger exits before a chat, image or video model loads or training starts.
  A running inference finishes first. Tagging is refused during training and waits while a chat model loads.
- **Release is complete.** Each tagger runs in its own process, so ending it returns all of its GPU memory.
- **Cancellation.** A GPU kernel cannot be interrupted. After a disconnect, Studio waits up to five seconds
  for it to finish and keeps the warm model, then ends the process. It ends a load immediately.
- **Failures.** A load that fails for any reason except memory or training is not retried until Studio restarts.

The catalog adds `acceleration` when GPU placement is on. Its `status` is `ready` when a runtime was found, `loaded`
after a complete GPU inference, `unavailable` with a reason, or `disabled`. Monitor lists the tagger under the GPU only
while it is loaded there. Its memory is the driver's figure for that process, or PyTorch's reserved memory if the
driver reports none. On an APU this overlaps host memory, so do not add it to the process size.

### RAM++ on a GPU

This path is unverified. Setting `UNSLOTH_RAM_PLUS_GPU_PYTHON` to an interpreter with a GPU build of ONNX Runtime
opts in. Run the `check onnx` command below first and compare its tags with the CPU's.

- **Radeon 8060S:** Check gfx1151 support for the exact ROCm release. AMD’s
  [install guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html) uses Python 3.12
  and the `onnxruntime-ep-migraphx` plugin, which Studio registers. This is a separate environment from WD's.
- **NVIDIA:** `onnxruntime-gpu`, with the CUDA and cuDNN versions it requires.

```sh
"$UNSLOTH_RAM_PLUS_GPU_PYTHON" -I studio/backend/core/inference/tagging_gpu_worker.py \
  check onnx "$UNSLOTH_RAM_PLUS_DIR/ram_plus.onnx"
```

ONNX Runtime normally runs unsupported operators, or a whole graph without a provider, on the CPU. The worker
disables that, so a partly supported graph is refused. MIGraphX compiles on load and Studio allows 180 seconds.
Built-in MIGraphX providers read `ORT_MIGRAPHX_MODEL_CACHE_PATH`. Whether AMD's plugin does is unconfirmed.

## Request

Set `STUDIO_URL` to the server origin and `STUDIO_API_KEY` to a Studio API key.
This example reads a local PNG and sends it as JSON. It omits `general_threshold`
so that RAM++ uses its own cutoffs.

```python
import base64
import os
from pathlib import Path

import requests

base = os.environ["STUDIO_URL"].rstrip("/") + "/v1/images"
headers = {"Authorization": "Bearer " + os.environ["STUDIO_API_KEY"]}
catalog = requests.get(base + "/taggers", headers=headers, timeout=10)
catalog.raise_for_status()
print(catalog.json()["data"])

image = base64.b64encode(Path("example.png").read_bytes()).decode("ascii")
result = requests.post(base + "/tags", headers=headers, timeout=150, json={
    "model": "xinyu1205/recognize-anything-plus-model",
    "image": "data:image/png;base64," + image,
    "top_k": 30,
})
result.raise_for_status()
print(result.json())
```

The catalog reports `model`, `available`, `recommended`, `categories` and
`capabilities` for each enabled model. `capabilities.ratings` is `false` for RAM++. Availability checks for the local files and runtime package.
The first inference validates the graph. Missing dependencies or incompatible
artifacts return HTTP 503. Disabled or disallowed IDs return HTTP 404.

The response contains `model`, `device`, `vocabulary_version` (SHA-256 of the vocabulary file),
`tags` with `label`, `category` and `score`, and `ratings` with `label` and `score`.
Labels retain the original spelling. Scores are independent probabilities. Tags are
ordered by descending score with vocabulary order breaking ties. Optional `top_k`
(1–1000) caps the combined list.

A tag is returned when its score is strictly above its threshold, from 0 to 1:

- **RAM++** has 4,585 English labels, all in `general`. Without `general_threshold`,
  each label uses its published cutoff (0.45 to 1, median 0.65). A cutoff of 1
  suppresses that label. Sending any `general_threshold`, including 0.35, replaces
  every cutoff with that value. RAM++ gives most labels a moderate score, so 0.35
  returned over 500 tags per demo photo. `character_threshold` has no effect and
  `ratings` is always empty. RAM++ does not assess content safety.
- **WD** defaults to 0.35 for general tags and 0.5 for characters. All four ratings
  are returned separately in CSV order.

## Limits and scheduling

Use a static PNG or JPEG data URL. The JSON body is limited to 8 MiB and the
decoded image to 12 million pixels with neither side exceeding 4096 pixels.
Studio applies EXIF orientation and scales 16-bit grayscale PNGs to 8 bits.
RAM++ preprocessing composites transparency over white, resizes to 384 × 384 without
preserving the aspect ratio and supplies ImageNet-normalized NCHW float32 RGB values.
WD preprocessing composites transparency over white, centers on a white square,
resizes to 448 × 448 with bicubic sampling and supplies NHWC float32 BGR values
in the range 0–255.

Each process accepts four simultaneous uploads and admits up to eight CPU vision
jobs shared by tagging and Grounded SAM, including at most two per account. GPU tagging and [SAM 3.1](SAM3.md)
share a separate queue with the same limits. One CPU job and one GPU job can run at the same time. Upload and queue waits each have a 30-second limit. A full queue
returns HTTP 429. After 60 seconds of inference Studio requests cooperative
termination from ONNX Runtime and reports HTTP 504 on timeout. Disconnects
also request termination. A worker keeps its slot until it exits. Initial session
creation cannot be interrupted and is outside the inference timeout. The GPU instead follows the [rules above](#sharing-the-gpu). Monitor shows **Image tagging** on the device in use and records terminal
outcomes without storing images or predictions.

Optional `service_tier` and `max_queue_ms` rank and bound the queue wait. See
[Service tiers](SERVICE_TIERS.md).

## Offline verification

With the optional runtime installed, set `STUDIO_TEST_WD_V3_DIR` to the absolute
directory containing the paired artifacts and run
`python -m pytest tests/test_image_tagging.py` from `studio/backend`. For RAM++, set
`STUDIO_TEST_RAM_PLUS_DIR` and run `tests/test_ram_plus_tagging.py`. Optionally set
`STUDIO_TEST_RAM_PLUS_PHOTO` to a photo and `STUDIO_TEST_RAM_PLUS_TAGS` to its expected
labels separated by `|`, the format printed by the original project. Each opt-in
inference test uses a generated PNG, an inference-only key and a temporary account database.
It checks the catalog, two predictions and model reuse without downloading weights.

`tests/test_tagging_gpu.py` covers GPU placement with real worker processes and a stand-in runtime, so it needs no GPU.
If `STUDIO_TEST_WD_V3_DIR` also holds `model.safetensors` and PyTorch, timm and ONNX Runtime are installed, it compares
the PyTorch model with the ONNX graph on the CPU.
