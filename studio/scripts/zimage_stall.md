# Offline Z-Image load probe

Use the Python interpreter from an existing Studio installation with Torch,
Diffusers, Transformers and Tokenizers. Run from the repository root. No server,
MCP client, prompts, model downloads or live process IDs are needed.

```sh
# Four independent controls with tiny, random CPU weights
python studio/scripts/zimage_stall.py

# Exercise the watchdog. Expect a timeout and exit status 1.
python studio/scripts/zimage_stall.py --mode stuck --history evicted --profile auto --timeout 5

# Add one-setting comparisons to the four controls
python studio/scripts/zimage_stall.py --sweep --delay 0

# Standard library tests, then tests that also exercise Studio
python -m unittest discover -s studio/scripts -p test_zimage_stall.py
ZIMAGE_INTEGRATION=1 python studio/scripts/test_zimage_stall.py -v
```

Each line of stdout is one JSON result. To retain it privately, set `umask 077`
and redirect stdout to a new file. The script creates a temporary home, working
directory and HF cache per case. It starts a separate process group, strips
inherited application settings and credentials, sets HF and Transformers offline,
disables implicit tokens and telemetry and rejects Python socket connections,
name lookups and datagram sends. The Python hook cannot police native libraries
or subprocesses. For a real checkpoint use a disposable, network-disabled Linux
container with no Studio service, a single exposed device and a **read-only**
copy of the complete Hub cache including refs, snapshots, blobs and companions.
Do not point this at an active installation's writable cache.

```sh
# Only inside the isolated container with all dependencies and weights already present
python studio/scripts/zimage_stall.py --mode cached --cache /mnt/hub --timeout 90
python studio/scripts/zimage_stall.py --mode cached --cache /mnt/hub --timeout 90 --sweep
```

Cached mode uses the fixed repo ID `unsloth/Z-Image-Turbo-unsloth-bnb-4bit`.
A missing repo directory fails before launching. Cached runs require one visible
ROCm device and verify that Studio selected it. They preserve the launcher's
ROCm and HIP paths, dynamic library path and device visibility settings, set
a synthetic user and limit Inductor compilation to one thread. Instrumented
builds also emit sampled stage transitions and final stage durations. The tiny fixture uses the same
ID in its temporary cache, with a dense random ZImagePipeline and small Qwen3
text encoder. It enables Studio's CPU fallback and requests CPU bfloat16. No
bitsandbytes or HIP kernels are exercised by the fixture. All modes bypass the
HTTP, MCP, admission and download-plan layers. The router predicts the engine
and the probe only proceeds for Diffusers.

## What changes

| History | Automatic | Explicit |
| --- | --- | --- |
| Fresh | First image load | First image load |
| Evicted | Automatic prime, image eviction, delay, automatic reload | Same prime, eviction and delay, explicit reload |

Eviction calls `gpu_arbiter._evict_diffusion` and checks that the resident is
gone. The default delay is ten seconds. This isolates image teardown and reuse
of the backend. It omits Qwen4 GGUF allocation, the four chat slots, 162 attempts,
chat teardown and the resulting resource pressure. Fresh means a new Python
process. The OS file cache can stay warm across cases.

All cases use `memory_mode=low_vram`. The explicit profile adds
`model_kind=pipeline`, `engine=diffusers`, `local_files_only=true`,
`speed_mode=eager`, `transformer_quant=none` and `cpu_offload=false`.
The sweep adds each field individually to automatic, then separately disables
prefetch or selects mmap. The I/O switches apply only to the target. Select a
single cell with `--history fresh|evicted` and `--profile` followed by
`auto`, `explicit`, a field name, `no_prefetch` or `mmap`.

Some controls should coincide. Offline policy already forces local-only,
CPU offload defaults to false, and this repo resolves to a pipeline. An omitted
transformer quant can enter hardware selection while "none" declines automatic
conversion. Neither setting changes the stored quantization of the checkpoint.
Compare target-to-ready time within a history and compare histories at the same
profile. Repeat any apparent difference before attributing a cause.

## Reading a timeout

Event times are monotonic seconds from worker startup. Setup gets the larger of
30 seconds and the requested timeout, plus the eviction delay when applicable.
The target gets its own timeout (1–600 seconds, default 90), including final
unload and worker exit. Check for `target`, `ready` and `done` before calling a
timeout a load stall. MCP's `wait_s` only bounds the caller's wait for a job.
This supervisor enforces a separate process deadline.

On timeout the parent requests a Python sample, requests a real backend unload
on another thread, then requests a second sample. Each request gets 400 ms.
The two native captures each get up to five seconds plus bounded process cleanup.
Finally the parent kills the worker group and waits up to two seconds for exit.
If the worker remains alive, the probe emits `reaped: false` and stops the matrix.
A GIL stall can prevent Python samples or cancellation. Only `cancel_set=true`
confirms the flag was observed. A blocked kernel task can delay OS cleanup.

* Python samples include up to 64 native thread IDs and 24 function names and
  line numbers per thread, innermost first. No source, filenames, frame values,
  error messages or library logs are included.
* Linux reports up to 128 task IDs, states, cumulative user plus system CPU
  ticks and optional kernel symbols. Compare tick deltas for the same ID.
  GDB, when present, or macOS sample may supply native symbols. The probe
  bounds raw profiler reads to 512 KiB in memory and retains up to 16 simple
  symbols for each of 64 threads. Permissions and stripped binaries can leave
  stacks empty. No privilege escalation is required.
* Pipeline, prefetch-stop and state-publication boundaries distinguish time
  constructing the pipeline from cleanup or a post-publication wait. The
  prefetch count is the handle's thread count, not a CPU measurement. The
  reader field reports the ROCm pressure gate's last decision when available.
  A null value makes no claim about which reader ran.
* Stuck mode replaces only the target's ZImagePipeline.from_pretrained with
  two Python spins. When the offline estimate is absent it marks a synthetic
  one-byte total via Studio's progress calculation. This tests the 100% latch.
  Python spins share the GIL on standard CPython and cannot reproduce two
  simultaneous native cores.

## Evidence and limits

The local checkout at `1b37f8f4d9` has the same diffusion loader, engine router,
GPU arbiter, fast-load and pread sources as `9935de12a1`. In the loader,
`_progress_from` switches to finalizing at 99.9% of expected bytes.
`load_pipeline` calls `from_pretrained` inside the reader and host-bnb scopes
and stops prefetch in a finally block. Stopping the file reader sets an event.
The subsequent early-probe join is a separate wait. The unload path signals
cancellation before acquiring the construction lock. A call that never returns
can therefore survive cancellation while unload waits. Neither the progress
label nor the configured eight prefetch threads identifies that call.

The local CPU experiment tests this mechanism. It cannot establish the cause
of the Linux 8060S stall or show that eager speed, disabled quantization or
another individual field fixes it. Comparable native stacks and CPU tick
deltas from the actual hardware are needed to distinguish compute, I/O,
kernel compilation, a lock wait or teardown.

### Local observations

One macOS CPU run with the ten-second gap gave these target-to-ready times.
They include polling at 100 ms intervals and exclude fixture creation, priming,
the delay and unload. These are control observations, not speed estimates for
the original model.

| History | Automatic | Explicit |
| --- | ---: | ---: |
| Fresh | 0.44 s | 0.58 s |
| Evicted | 0.12 s | 0.24 s |

All 20 cells in a separate zero-delay sweep reached ready. The small shards
do not exercise the production eight-reader workload. In the stuck control
after eviction, the finalizing latch was simulated. The same two native IDs
had Python spin frames before and after the cancellation flag changed. One
stack included the real `load_pipeline` call at the pipeline constructor.
The supervisor reaped the worker with SIGKILL. Native sampling was unavailable
under the local macOS sandbox, so this is Python stack evidence only.
