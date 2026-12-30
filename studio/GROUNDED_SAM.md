# Local text-prompted segmentation

Studio can find objects named by text labels in a single image and return a scored
box and a pixel mask for each. It runs Grounded SAM on the CPU through Transformers:
`IDEA-Research/grounding-dino-tiny` turns labels into boxes and
`facebook/sam2.1-hiera-tiny` turns each box into a mask.

With a supported GPU, [SAM 3.1](SAM3.md) serves the same endpoint and becomes the default.

## Provisioning

Studio never downloads these models. The server owner provides both.

1. Use Studio's Python 3.10+ environment, which pins `transformers==5.5.4`. It also
   needs `torch` and `torchvision`. The no-torch install cannot run this service.
2. Download the files below into two directories controlled by the server owner.
   Both repositories are Apache-2.0. The weights take about 850 MB.

   ```bash
   hf download IDEA-Research/grounding-dino-tiny \
     --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
     --local-dir /srv/models/grounding-dino-tiny \
     config.json model.safetensors preprocessor_config.json tokenizer.json tokenizer_config.json
   hf download facebook/sam2.1-hiera-tiny \
     --revision de431c4043854a71d8101e17995dfe596bf101a5 \
     --local-dir /srv/models/sam2.1-hiera-tiny \
     config.json model.safetensors preprocessor_config.json
   ```

3. Check the weights with `shasum -a 256`. These are the verified revisions:

   | `model.safetensors` | SHA-256 |
   |---|---|
   | grounding-dino-tiny | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |
   | sam2.1-hiera-tiny | `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7` |

4. Set both absolute directories in the server environment and restart Studio.
   Leave either unset to disable the service.

   ```bash
   UNSLOTH_GROUNDING_DINO_TINY_DIR=/srv/models/grounding-dino-tiny
   UNSLOTH_SAM2_1_HIERA_TINY_DIR=/srv/models/sam2.1-hiera-tiny
   ```

Only `model.safetensors` is read for weights. Pickle checkpoints, adapters, remote
code and configurations that name a second backbone repository are not used. Loading
fails if any weight is missing. Studio does not verify the hashes itself.

Both models load on the first request and stay in memory until the process exits.
Restart after replacing a file.

## Access

An authenticated Studio session or API key can use the service. Keyless requests are
refused. If the account has a model allowlist, it must permit **both** component
repositories. The composite model ID below does not need its own entry. Clients
cannot supply model paths or image URLs.

## Request

```python
import base64
import os
from pathlib import Path

import requests

base = os.environ["STUDIO_URL"].rstrip("/") + "/v1/images"
headers = {"Authorization": "Bearer " + os.environ["STUDIO_API_KEY"]}
catalog = requests.get(base + "/segmenters", headers=headers, timeout=10)
catalog.raise_for_status()
print(catalog.json()["data"])

image = base64.b64encode(Path("example.png").read_bytes()).decode("ascii")
result = requests.post(base + "/segments", headers=headers, timeout=240, json={
    "model": "grounded-sam/grounding-dino-tiny-sam2.1-hiera-tiny",
    "image": "data:image/png;base64," + image,
    "labels": ["cat", "remote control"],
    "box_threshold": 0.35,
    "max_detections": 20,
})
result.raise_for_status()
for index, segment in enumerate(result.json()["segments"]):
    print(segment["label"], segment["score"], segment["box"])
    Path(f"mask-{index}.png").write_bytes(base64.b64decode(segment["mask"].split(",", 1)[1]))
```

| Field | Rules |
|---|---|
| `model` | Optional. Omit it for the model that `GET /segmenters` marks `recommended`: SAM 3.1 if it is enabled for the account, otherwise Grounded SAM. |
| `labels` | 1 to 32 unique phrases of 1 to 64 characters. Lowercased, with whitespace collapsed. No `.`, `?` or control characters. |
| `box_threshold` | 0.05 to 1, default 0.35. Detections must score strictly above it. |
| `max_detections` | 1 to 50, default 20. |
| `service_tier`, `max_queue_ms` | Optional queue preferences. See [Service tiers](SERVICE_TIERS.md). |

The detector was trained on English. Labels it cannot tokenize, such as emoji, and
label lists over 256 tokens in total return HTTP 422.

## Response

`model`, `width`, `height`, `truncated` and `segments`, best score first:

- `label`: the normalized request label whose text matched the box most strongly.
- `score`: the detector's confidence, from 0 to 1.
- `box`: `[x0, y0, x1, y1]` as floating-point pixel edges, clipped to the image.
- `mask`: a 1-bit PNG data URL of `width` × `height`. White is the object.
- `mask_score`: SAM's own estimate of the mask's overlap with the object (IoU).

`width`, `height`, boxes and masks all use the original resolution **after** EXIF
orientation is applied, with the origin at the top left. A viewer that ignores EXIF
shows some photos rotated relative to these coordinates.

Boxes of the same label that overlap by more than 0.8 IoU are reduced to the best
one. Different labels may share an object. `truncated` is true when `max_detections`
dropped further matches. An image with no matches returns an empty `segments` list.
SAM predicts masks at 256 × 256 and Studio upsamples them, so fine edges are smooth.

## Limits

- Static PNG or JPEG data URL. JSON body up to 8 MiB, image up to 12 million pixels
  and 4096 pixels per side, aspect ratio up to 16:1. Transparency becomes white.
- Encoded masks up to 8 MiB in total. Beyond that the request returns HTTP 413.
- Inference stops with HTTP 504 after 120 seconds, excluding model loading.
  Disconnects and the deadline take effect before the next model layer or mask.
  Loading cannot be interrupted.
- PyTorch uses its default CPU thread count. Set `OMP_NUM_THREADS` to lower it.

Disabled, disallowed or unknown models return HTTP 404. Missing files or packages and
failed inference return HTTP 503.

On an M1 Max, a request took 1 to 4 seconds and the process peaked at 3.1 GiB,
including a 12-megapixel image with 50 masks. The first request also loads the models.

## Offline verification

From `studio/backend`, set `STUDIO_TEST_GROUNDING_DINO_TINY_DIR` and
`STUDIO_TEST_SAM2_1_HIERA_TINY_DIR` to the two directories and run
`python -m pytest tests/test_grounded_sam.py`. The opt-in test blocks network access
and checks the box and mask of a generated shape.
