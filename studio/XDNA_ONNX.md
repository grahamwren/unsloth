# ONNX models on AMD XDNA 2

`core.inference.xdna_onnx` runs trusted ONNX graphs on the NPU in the owner's separate Ryzen AI
environment. It is a library for adapters in Studio's server code, with no route of its own.
[WD tagging](XDNA_TAGGING.md) is the only adapter. Its page covers requirements, the launcher, the
cache directory and the environment variables, which all adapters share.

The standalone WD benchmark used real hardware. The integrated worker still needs an
XDNA hardware run. The second model is a multi-input ONNX test fixture executed on CPU.

| File | Role |
|---|---|
| `xdna_onnx.py` | `Host`: starts, supervises and stops workers inside Studio |
| `xdna_onnx_worker.py` | specs, wire format, graph rewrite, cache, NPU check. Runs in the owner's runtime. |
| `xdna_tagging.py` | the WD adapter: a spec, plus names and shapes for its callers |

## Defining a model

```python
from core.inference import xdna_onnx
from core.inference.xdna_onnx_worker import AtMost, ModelSpec, Tensor

ENCODER = xdna_onnx.Model(
    ModelSpec(
        id = "owner/encoder",
        inputs = (
            Tensor("tokens", "int64", (1, 128), "input_ids", low = 0, high = 30521, warmup = 1),
            Tensor("mask", "int64", (1, 128), "attention_mask", low = 0, high = 1, warmup = 1),
        ),
        outputs = (Tensor("embedding", "float32", (1, AtMost(1024))),),
        min_npu_ns = 5_000_000,  # measure this on the device
    ),
    task = "Text encoding",
)

xdna_onnx.host.prepare(ENCODER, directory, cancellation)  # compiles, takes minutes
result = xdna_onnx.host.run(ENCODER, directory, {"tokens": ids, "mask": mask}, cancellation)
result["embedding"]
```

This example is illustrative, not a supported model.

`directory` holds `model.onnx` with embedded weights. The spec and directory must come from server
code and owner configuration, never from a request. A spec is data only. The host downloads
nothing, and the worker loads no custom code.

| `Tensor` field | Meaning |
|---|---|
| `name` | the key that callers use |
| `dtype` | `float32`, `float16`, `int64`, `int32`, `int8`, `uint8` or `bool`. Never converted. |
| `shape` | the exact size of each dimension. An output can use `AtMost(n)` for a size that the graph fixes. |
| `graph_name` | the name in the graph. Optional if it is the only tensor on its side. |
| `low`, `high` | inclusive bounds. Set them on token IDs and other indices. |
| `warmup` | the value that fills this input for the check on every open |

Each side allows 16 tensors and 64 MiB in total, with at most 8 dimensions per tensor. Floats must
be finite in both directions. The host checks inputs before it starts or contacts a worker, and
the worker checks every output.

`Model` adds the limits that do not affect the artifact: `compile_seconds`, `open_seconds`,
`infer_seconds` and the `task` that starts a timeout message. Keep `open_seconds` below the
compile time, so that a runtime which ignores its cache is stopped.

## Shape resolution

The graph must have exactly the inputs and outputs in the spec, with the same types. Symbolic
dimensions take the spec's size, and one symbol must have one size everywhere. A fixed dimension
must already match. Shape inference must then give every tensor in the main graph a static shape.
Anything else fails with `model`, before compilation. For several sizes, define several specs.
Each has its own artifact.

## Proof of NPU use

A listed provider does not prove acceleration, so the worker reads the driver's busy counter for
its own process around **every** inference, including the warmup. Less than `min_npu_ns` fails
with `npu-idle`. There is no CPU fallback. Measure the full model on the device, then choose a
threshold that a mostly-CPU run cannot reach. The counter proves NPU work, not that every operator
ran there.

## Artifacts and switching

The cache key hashes the graph, the whole `ModelSpec`, the Python, ONNX Runtime and package
versions, the XRT libraries, and the NPU, firmware, kernel and driver. A change to any of them
returns `not-prepared`. `run` never compiles.

One `host` is shared by every adapter in a Studio process and keeps at most one worker. Opening
another model stops the resident one first, then loads from its own artifact without compiling.
Alternating between models therefore pays the open time on each switch. While any model
compiles, `run` fails with `preparing` for all of them. Each worker is capped at 5 GiB of locked
memory.

`host.status(MODEL)` and `host.resident(MODEL)` take no lock and start nothing, so a monitor can
poll them. `host.close(MODEL)` stops the worker only if it runs that model. `host.close()` stops
any worker. Studio calls it at shutdown. Register each adapter in `npu_adapters.py` for Monitor.

Error codes, cancellation and process cleanup are the same as for [WD tagging](XDNA_TAGGING.md).
