# Local image tagging

Studio can classify a single image with an owner-provisioned tagger. Each adapter
runs an ONNX graph on the CPU by default. WD also supports an experimental
[NPU-assisted worker on AMD XDNA 2](XDNA_TAGGING.md).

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

The server loads one session per adapter lazily and reuses it until process exit, so
using both keeps both in memory. Restart after replacing a file. Each adapter checks
the input shape and vocabulary width. The WD adapter cannot detect a different vocabulary with the same number of labels.

An authenticated Studio session or API key, including an inference-only key,
can use taggers permitted by the account's model allowlist. Keyless requests
are refused. Clients cannot supply model paths or remote URLs. Neither endpoint
downloads files.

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

The response contains `model`, `vocabulary_version` (SHA-256 of the vocabulary file),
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
jobs shared by tagging and Grounded SAM, including at most two per account. One CPU job runs at a time independently
of GPU jobs. Upload and queue waits each have a 30-second limit. A full queue
returns HTTP 429. After 60 seconds of inference Studio requests cooperative
termination from ONNX Runtime and reports HTTP 504 on timeout. Disconnects
also request termination. A worker keeps its slot until it exits. Initial session
creation cannot be interrupted and is outside the inference timeout. Monitor shows **Image tagging** on the CPU and records terminal
outcomes without storing images or predictions.

## Offline verification

With the optional runtime installed, set `STUDIO_TEST_WD_V3_DIR` to the absolute
directory containing the paired artifacts and run
`python -m pytest tests/test_image_tagging.py` from `studio/backend`. For RAM++, set
`STUDIO_TEST_RAM_PLUS_DIR` and run `tests/test_ram_plus_tagging.py`. Optionally set
`STUDIO_TEST_RAM_PLUS_PHOTO` to a photo and `STUDIO_TEST_RAM_PLUS_TAGS` to its expected
labels separated by `|`, the format printed by the original project. Each opt-in
test uses a generated PNG, an inference-only key and a temporary account database.
It checks the catalog, two predictions and model reuse without downloading weights.
