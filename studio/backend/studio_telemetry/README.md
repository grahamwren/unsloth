# Studio telemetry

Optional OpenTelemetry traces and metrics, sent over OTLP/HTTP to a collector you run.
**Nothing is sent, and the SDK is not even imported, until you set a collector URL.** It works with
any OTLP collector.

## Turn it on

| Variable | Meaning |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | The only switch. An HTTP(S) base URL, such as `http://collector.example:4318`. Studio sends to `<base>/v1/traces` and `<base>/v1/metrics`. |
| `OTEL_SDK_DISABLED=true` | Keeps telemetry off whatever else is set. |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` or unset. Any other value keeps telemetry off. |
| `OTEL_EXPORTER_OTLP_HEADERS` | Headers for the collector, such as an access key. |
| `OTEL_SERVICE_NAME` | Defaults to `unsloth-studio`. |
| `OTEL_RESOURCE_ATTRIBUTES` | For example `service.version=<commit>,deployment.environment.name=trial`. Without `service.version`, Studio sends its own version. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Defaults to every trace. |
| `OTEL_METRIC_EXPORT_INTERVAL` | Milliseconds, 60000 by default. |
| `UNSLOTH_STUDIO_OTEL_TRUST_INCOMING=1` | Continue the `traceparent` of incoming requests. Use it only where every caller is trusted. |

- A blank or malformed URL keeps telemetry off and logs one warning without the value.
- There is no default address and no discovery.
- Endpoint variables for a single signal are ignored, so there is only ever one destination.
- Restart Studio after a change. Set the variable to nothing and restart to turn it off again.

## What leaves the process

Only the names in [`signals.py`](signals.py), with values from the fixed sets there, plus numbers,
status codes and route templates such as `/v1/images/{id}`. An unknown value is sent as `other`.

Never sent: prompts, outputs, media, file paths, model names, account or request IDs, URLs, query
strings, headers, bodies, exception text and log lines. Attributes you put in
`OTEL_RESOURCE_ATTRIBUTES` are sent as they are.

Logs stay on stdout. While telemetry is on, each JSON line has `service.version`, and lines written
during a traced request have `trace_id` and `span_id`. Uvicorn's own lines do not.

## Limits

- Export runs on background threads. When the collector is slow or down, the 2048-span queue drops
  its oldest spans and work continues. Studio logs the outage once, and once more when it recovers.
- Stopping Studio waits at most 3 seconds for the last batch.
- Requests are at most 2 MiB and redirects are not followed, so headers reach only your collector.
  Studio reports a redirect as an export failure. Configure the final collector URL directly.
- Only the server process exports. Training, export and inference workers do not, so their time
  appears in the span of the job that runs them.
- Requests the UI repeats every few seconds have metrics but no spans.

## Signals

| Span | Covers |
|---|---|
| `<METHOD> <route>` | One HTTP request, until its body ends |
| `studio.job` | Work that needs a turn, from submission to the end |
| `studio.queue.wait` | The wait inside a job |
| `studio.model.load`, `studio.model.evict` | Loading a model, and unloading one to make room |
| `studio.inference`, `studio.mcp.tool`, `studio.media.transfer` | Inference, one MCP tool call, one media upload or download |

| Metric | Type and unit | Dimensions |
|---|---|---|
| `http.server.request.duration` | histogram, s | `http.request.method`, `http.route`, `http.response.status_code`, `error.type` |
| `http.server.active_requests` | gauge | `http.request.method` |
| `studio.queue.wait.duration` | histogram, s | `queue`, `kind`, `device`, `tier`, `outcome` |
| `studio.queue.waiting`, `studio.queue.active` | gauge | `queue`, `kind`, `device` |
| `studio.queue.contention` | counter | `queue`, `kind`, `device`, `reason` |
| `studio.job.duration` | histogram, s | `queue`, `kind`, `device`, `outcome`, `error.type` |
| `studio.model.load.duration` | histogram, s | `kind`, `engine`, `device`, `outcome`, `error.type` |
| `studio.model.evict.duration` | histogram, s | `kind`, `outcome`, `error.type` |
| `studio.model.lifecycle` | counter | `event`, `reason` |
| `studio.inference.duration` | histogram, s | `kind`, `engine`, `device`, `outcome`, `error.type` |
| `studio.inference.ttft` | histogram, s | `kind`, `engine`, `device` |
| `studio.inference.tokens` | counter | `kind`, `engine`, `device`, `direction` |
| `studio.mcp.tool.duration` | histogram, s | `tool`, `outcome`, `error.type` |
| `studio.media.transfer.duration` | histogram, s | `direction`, `kind`, `outcome`, `error.type` |
| `studio.media.transfer.bytes` | histogram, By | `direction`, `kind`, `outcome` |
| `studio.telemetry.export.failures` | counter | `signal` |

An upload handed off via HTTP 307 has one transfer span with `studio.reason=handoff`.
The byte count includes body bytes sent on both hops, including partial sends. It
does not confirm that storage accepted the file. Check the per-file upload result.

Studio's own dimensions carry a `studio.` prefix on the wire, such as `studio.queue`. `outcome` is
`ok`, `error`, `cancelled`, `timeout` or `rejected`.

### Reading the inference signals

- Chat and tagging durations include time waiting for a turn. Queue spans can overlap
  inference spans, so adding those durations double-counts the wait.
- Token counts come from the engine. Missing counts and time to first token on
  non-streaming calls are omitted. The generate stream does not report token counts.
- Chat and embedding measurements rely on the API monitor. Disabling it removes those
  inference signals. Early refusals may appear only in HTTP metrics.
- Long transcriptions count once per part. Internal retrieval embeddings and video
  generation have no inference span. Video still has queue measurements.
- The Decisions MCP endpoint records the tool call and the inference it invokes.
  Engine and device labels are omitted when placement is unknown.

### Reading the queue signals

- `queue` is the turn that was waited for: `gpu`, `cpu` and `npu` (the scheduler), `llama` (slots of a
  loaded GGUF model), `embedding` (service tiers), `image` and `video` (the request queues). A video
  waits in `video` and then in `gpu`, as two jobs of one trace.
- `device=gpu` means the GPU queue. On a host without a GPU, that work still runs on the CPU. Jobs of
  the other request queues have no device.
- `contention` counts a wait once per reason, not once per poll.
- A cancelled job stays in `active` until its thread ends, because it still holds the device.
- A training job covers the launch, not the run. Image and video jobs include encoding.
- A load request for a model that is already loaded counts as a short, successful load.
- Embedding leases have metrics and no spans, as indexing takes one for every batch.

## Instrument new code

```python
import studio_telemetry as telemetry

with telemetry.operation("studio.inference", kind = "chat", engine = "llama_cpp") as op:
    op.measure("studio.inference.ttft", seconds)

op = telemetry.start("studio.inference", kind = "chat")   # ends elsewhere: streams, threads
op.finish(error)                                          # on every path, counts once

job = telemetry.queued("gpu", kind = "chat", device = "gpu")
job.granted()
with job.attached():                                      # spans inside become its children
    ...
job.finish(error)

kept = telemetry.capture()                                # with work another task will run
with telemetry.attached(kept):
    ...
```

- Add a name or value to `signals.py` first. Never pass anything that a user or client typed.
- `asyncio.to_thread` and `copy_context` carry the parent along. A plain `Thread`, or a task that
  outlives the request, needs `capture` and `attached`.
- Inside an async generator use `start` and `finish`, and enter `attached` only between two `yield`s.
- A worker task that serves many requests must start inside `telemetry.detached()`, or everything it
  does joins the trace of the request that started it.
- `telemetry.inject(headers)` is for servers that Studio started itself. Never use it for a URL that a
  user gave.
- Test with `tests/telemetry_harness.py`, including one failure and one privacy assertion.
