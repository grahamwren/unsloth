# NPU-assisted WD tagging on AMD XDNA 2

An opt-in worker that runs WD ViT v3 on the NPU of a Ryzen AI 300 or Max system. It is
**NPU-assisted**, not NPU-only: in the verified build 466 operators ran on the NPU in one
partition and one ran on the CPU. Pre- and postprocessing also stay on the CPU.

The owner can select this worker for the existing WD tagger. It has a separate queue
with one active tagging job, up to eight admitted and at most two per account. It can
run alongside CPU segmentation and GPU chat. Contention with other NPU applications,
including FastFlowLM, has not been measured. RAM++ retains its own placement.

This is an adapter on the generic [XDNA ONNX backend](XDNA_ONNX.md), which owns the worker,
compiler and cache.

**Upgrading:** artifacts compiled before that backend existed are not reused. Run step 3 of the
setup again, or tagging returns HTTP 503 with `not-prepared`.

## Requirements

Studio never downloads, installs or redistributes AMD software. The server owner installs it
and accepts AMD's terms.

| Component | Verified |
|---|---|
| Device | Ryzen AI Max+ 395 (PCI `1022:17f0`). Only this PCI ID is accepted. |
| Ryzen AI for Linux | 1.9, with `onnxruntime-vitisai` 1.30 |
| XRT | 2.26.89 |
| Python | 3.12, in an environment separate from Studio's |
| Locked memory | hard limit of 5 GiB or more on the Studio process |

The Ryzen AI environment also needs `onnx` and `numpy`. The worker inherits Studio's hard
locked-memory limit, refuses to start below 5 GiB and caps itself at exactly 5 GiB. It does not
change any other process. The cap is a ceiling. The driver reported 271 MiB for this model.

## Setup

1. Write an executable launcher that activates the runtime and replaces itself with Python.
   Studio passes no library paths, tokens or other settings to the worker, so everything the
   runtime needs belongs here. Adjust the paths to your installation:

   ```bash
   #!/bin/bash
   source /opt/xilinx/xrt/setup.sh >/dev/null
   source /opt/ryzen-ai/venv/bin/activate
   export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:$RYZEN_AI_INSTALLATION_PATH/onnxruntime/lib:$LD_LIBRARY_PATH"
   exec python "$@"
   ```

   Keep `exec`. Studio tracks and stops the process it started.

2. Create a private cache directory owned by the Studio user. A directory writable by others is
   refused, because the runtime loads compiled binaries from it. Allow about 500 MB per artifact.

   ```bash
   install -d -m 700 /srv/studio/xdna-cache
   export UNSLOTH_XDNA_RUNTIME=/srv/studio/xdna-python
   export UNSLOTH_XDNA_CACHE_DIR=/srv/studio/xdna-cache
   ```

3. Compile once, from `studio/backend` in Studio's own environment, as the Studio user and with
   the same limits and devices. The directory holds the trusted `model.onnx`:

   ```bash
   python -m core.inference.xdna_tagging /srv/models/wd-vit-tagger-v3 --verbose
   ```

   Compilation took 219 seconds and peaked at 4.74 GiB. `--verbose` shows the runtime's own
   output, which can contain local paths. Otherwise that output is discarded.

4. After the hardware smoke test below, set these variables in the Studio environment
   alongside the launcher and cache settings from step 2. Restart Studio.

   ```bash
   export UNSLOTH_WD_VIT_TAGGER_V3_DIR=/srv/models/wd-vit-tagger-v3
   export UNSLOTH_WD_VIT_TAGGER_V3_DEVICE=npu
   ```

   Keep the matching `selected_tags.csv` beside `model.onnx`. Use the existing
   [tagging API](IMAGE_TAGGING.md). The catalog reports `device: npu` for WD.
   Availability checks configuration and file presence only. An unprepared cache
   returns HTTP 503. Requests never trigger compilation or switch to CPU. Unset
   the device variable and restart to restore CPU inference.

## Interface

`core.inference.xdna_tagging`:

```python
predict(directory: Path, pixels: np.ndarray, cancellation: Cancellation) -> np.ndarray
prepare(directory: Path, cancellation: Cancellation, verbose = False) -> dict
runtime() -> Runtime | None   # valid configuration, checked without starting anything
status() -> dict              # {"key", "labels", "npu_ns"} of the resident worker, else {}
cached_models() -> list       # monitor rows for the resident worker, else []. Never blocks.
close() -> None
```

`predict` takes the array from `image_tagging.wd_input` and an `image_tagging.Cancellation`. It
returns float32 probabilities of shape `(1, labels)`, the same contract as the CPU session's
output, so it can replace `run_session` in `wd_predict`:

```python
labels, version = wd_vocabulary(directory / "selected_tags.csv")
scores = xdna_tagging.predict(directory, wd_input(image), cancellation)
```

The caller must still compare the label count with the vocabulary, as `wd_predict` does. Calls
are blocking and run one at a time.

Scores are not identical to the CPU's. Over 128 photos the top general tag matched on 124, and
62 of about 1,767 decisions at the 0.35 cutoff changed.

| Exception | Meaning |
|---|---|
| `HTTPException` 499 | the request was cancelled |
| `HTTPException` 504 | a deadline passed |
| `XdnaError` | unavailable. `code` is safe to log and never contains a path. |

| `code` | Cause |
|---|---|
| `not-configured`, `launcher` | a variable is unset or invalid, or the launcher did not start |
| `not-prepared` | no artifact matches the current model, runtime and device. Run `prepare`. |
| `preparing`, `busy` | this or another process is building or using the artifact |
| `memlock`, `cache-dir`, `device`, `xrt`, `provider` | a requirement above is not met |
| `model`, `input` | the graph is not WD v3 at 448 × 448, or the array has another shape or type or is not finite |
| `npu-idle` | inference finished without enough NPU time |
| `cache-empty`, `output`, `internal`, `worker-exited` | the runtime failed |
| `stuck` | an earlier worker is blocked in the driver and cannot be killed yet |
| `shutdown` | Studio is stopping |

`predict` never compiles and never falls back to the CPU. Whether to use the CPU tagger after an
`XdnaError` is the caller's decision, and it should be visible to the user.

## How acceleration is verified

ONNX Runtime lists the Vitis AI provider even when a graph runs on the CPU, and by default it
retries on the CPU after a provider error. The worker disables that retry. It also reads the
driver's `drm-engine-npu` counter for its own process before and after **every** inference and
fails with `npu-idle` below 30 ms of NPU time. The verified build used about 130 ms per image.
One operator legitimately runs on the CPU, so ONNX Runtime's strict no-CPU option cannot be used.

## Compiled artifacts

The graph's input and output batch dimensions are set to 1. Shape inference must then resolve
every tensor to a static shape. Three processes follow, each exiting before the next:

1. **compile** builds the artifact with the provider's `cacheDir` and `cacheKey` and leaves
   every other provider option at its default.
2. **seal** reopens it in a fresh process, checks NPU time and commits a manifest of SHA-256
   digests. Files that the runtime rewrites on each open are left out of the manifest.
3. **serve** opens only a committed artifact whose digests match.

The artifact name is a hash of the model's SHA-256, its spec, Python, ONNX Runtime and all
package versions, the XRT libraries that actually load, the NPU's revision and firmware, and the
kernel and driver versions. A change to any of these returns `not-prepared` instead of reusing an
artifact. AMD says the cache must not be shared across provider or driver versions.

Old artifacts are not deleted. With Studio stopped, remove their directories from the cache. Also
do this if you replace runtime files without changing a package version.

## Process lifecycle

- One serving worker per Studio process starts on demand and stays warm. Another XDNA model
  replaces it. A fresh process opened
  the cache in 1.9 seconds and used 842 MiB. It exits after 5 idle minutes or on `close()`.
- Deadlines: 15 minutes to compile, 60 seconds to open, 30 seconds per inference. The open
  deadline also stops a runtime that ignores its cache and recompiles.
- Cancelling a build or an opening worker kills it. An uncommitted build is never reused. A
  running inference gets 2 seconds to finish so that the worker stays warm, then is killed.
- After any error or timeout the worker is discarded, so a late reply cannot reach another
  request. Stopping covers the whole process group. On Linux workers also stop if Studio dies.
- Paths travel over a private socket, not the command line. Images and scores are never
  written to disk.

## Verification status

Speed, memory and operator counts come from a one-off benchmark on the device above. This
worker itself has been tested only against doubles for AMD's runtime, driver and device. An
earlier version of its graph rewrite was checked against the real WD v3 model on the CPU. The
current generic rewrite has been tested only on small graphs. Before enabling it, run this on the target
from `studio/backend`:

```bash
STUDIO_TEST_XDNA_WD_V3_DIR=/srv/models/wd-vit-tagger-v3 \
  python -m pytest tests/test_xdna_tagging.py -k provisioned
```
