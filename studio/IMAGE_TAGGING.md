# Local image tagging

Studio can classify a single image with an owner-provisioned tagger. The first
adapter is `SmilingWolf/wd-vit-tagger-v3` using ONNX Runtime on the CPU.

## Provisioning

1. Install the optional `onnxruntime` CPU package in Studio's Python environment.
2. Put trusted `model.onnx` and `selected_tags.csv` files from the **same revision**
   of the WD ViT v3 repository in a directory controlled by the server owner.
3. Set `UNSLOTH_WD_VIT_TAGGER_V3_DIR` to that absolute directory in the server
   environment and restart Studio. Leave it unset to disable the adapter.

The server loads one session lazily and reuses it until process exit. Restart after
replacing either file. The adapter checks the input shape and vocabulary width.
It cannot detect a different vocabulary with the same number of labels.

An authenticated Studio session or API key, including an inference-only key,
can use taggers permitted by the account's model allowlist. Keyless requests
are refused. Clients cannot supply model paths or remote URLs. Neither endpoint
downloads files.

## Request

Set `STUDIO_URL` to the server origin and `STUDIO_API_KEY` to a Studio API key.
This example reads a local PNG and sends it as JSON.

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
    "model": "SmilingWolf/wd-vit-tagger-v3",
    "image": "data:image/png;base64," + image,
    "general_threshold": 0.35,
    "character_threshold": 0.5,
    "top_k": 30,
})
result.raise_for_status()
print(result.json())
```

The catalog reports `model`, `available`, `categories` and `capabilities` for each
enabled model. Availability checks for the local files and runtime package.
The first inference validates the graph. Missing dependencies or incompatible
artifacts return HTTP 503. Disabled or disallowed IDs return HTTP 404.

The response contains `model`, `vocabulary_version` (SHA-256 of the CSV bytes),
`tags` with `label`, `category` and `score`, and `ratings` with `label` and `score`.
Labels retain the original spelling. Scores are independent probabilities.
By default, general tags must score strictly above 0.35 and characters strictly
above 0.5. Both thresholds accept values from 0 to 1. Tags are ordered by
descending score with CSV order breaking ties. Optional `top_k` (1–1000) caps
the combined list. All four ratings are returned separately in CSV order.

## Limits and scheduling

Use a static PNG or JPEG data URL. The JSON body is limited to 8 MiB and the
decoded image to 12 million pixels with neither side exceeding 4096 pixels.
Studio applies EXIF orientation and scales 16-bit grayscale PNGs to 8 bits.
WD preprocessing composites transparency over white, centers on a white square,
resizes to 448 × 448 with bicubic sampling and supplies NHWC float32 BGR values
in the range 0–255.

Each process accepts four simultaneous uploads and admits up to eight tagging
jobs, including at most two per account. One CPU job runs at a time independently
of GPU jobs. Upload and queue waits each have a 30-second limit. A full queue
returns HTTP 429. After 60 seconds of inference Studio requests cooperative
termination from ONNX Runtime and reports HTTP 504 on timeout. Disconnects
also request termination. A worker keeps its slot until it exits. Initial session
creation cannot be interrupted and is outside the inference timeout. Monitor shows **Image tagging** on the CPU and records terminal
outcomes without storing images or predictions.

## Offline verification

With the optional runtime installed, set `STUDIO_TEST_WD_V3_DIR` to the absolute
directory containing the paired artifacts and run
`python -m pytest tests/test_image_tagging.py` from `studio/backend`. The opt-in
test uses a generated PNG, an inference-only key and a temporary account database.
It checks the catalog, two predictions and model reuse without downloading weights.
