# Studio dashboard and alerts for SigNoz

Files to import into a SigNoz that you run or rent. Studio never reads them, and nothing here sends data.
The signals themselves are described in [`studio_telemetry/README.md`](../backend/studio_telemetry/README.md).

| File | Content |
|---|---|
| [`dashboard.json`](dashboard.json) | Queues, models, inference, HTTP, MCP, media transfers and failures |
| [`alerts/`](alerts) | Ten alert rules, one per file |
| [`tests/`](tests) | Checks the files against `signals.py` and the alert conditions against `promtool` |

**Not yet tried against live Studio data.** The files match the published SigNoz v0.158.0 API schema
(dashboard `v6`, alert rules `v2alpha1`, which needs v0.150.0 or newer). The thresholds are starting
points, not measured limits.

**Most panels stay empty for now.** In the release these files were written for, only the HTTP
metrics and spans are connected. The queue, model, inference, MCP and transfer signals are defined
in `signals.py`, but no Studio code sends them yet. Their panels are empty and their alerts cannot fire
until it does.

## Before you import

1. Turn telemetry on in Studio with `OTEL_EXPORTER_OTLP_ENDPOINT`.
2. Give each Studio its own `service.instance.id`, for example
   `OTEL_RESOURCE_ATTRIBUTES=service.instance.id=studio-1,service.version=<commit>`. Studio sends no host
   name, so without it two servers write into the same series and the counts are wrong.
3. Keep `OTEL_METRIC_EXPORT_INTERVAL` at 2 minutes or less. The shortest alert looks at 10 minutes.
4. If you changed `OTEL_SERVICE_NAME`, replace `unsloth-studio` in `alerts/*.json`. On the dashboard, pick
   the name in the **Service** list.

## Import

**Dashboard:** in SigNoz open **Dashboards → New dashboard → Import JSON** and upload `dashboard.json`.
Every import makes a new dashboard.

**Alerts:** SigNoz has no import button for rules, so use its API. The key needs permission to create rules.

```bash
export SIGNOZ_URL=https://signoz.example
read -rs SIGNOZ_API_KEY

for rule in studio/observability/alerts/*.json; do
  curl --fail-with-body -sS "$SIGNOZ_URL/api/v2/rules" \
    -H @<(printf 'SigNoz-Api-Key: %s' "$SIGNOZ_API_KEY") \
    -H 'Content-Type: application/json' --data-binary @"$rule" | jq -r '.data | "\(.id) \(.alert)"'
done | tee studio-alert-ids.txt
```

Keep `studio-alert-ids.txt` out of the repository. You need it for the rollback. Running the loop twice
creates every rule twice.

The rules arrive **paused** and send through your organization's routing policies, because channel names
differ everywhere. Add a policy that matches the label `service = "unsloth-studio"`, or open a rule and
choose a channel. Without one of these, an alert fires but reaches nobody.

## Verify, then switch on

1. Send a few requests to Studio and wait two export intervals. **HTTP requests** must show a number, and
   **Release** must list your version.
2. In **Metrics**, check type and unit: `http.server.request.duration.bucket` is a histogram in `s`.
   Studio's gauges (`studio.queue.waiting`, `studio.queue.active`) must be non-monotonic sums. If they are
   monotonic, the collector changes them.
3. For each connected signal, do the work once (chat, a model load, an MCP call, an upload) and compare the
   panel with what you did. Cancel one answer: it must appear as `cancelled` and not as a failure.
4. Open each rule and check that its query draws a line, or that nothing is expected to match.
5. To test the delivery, lower one threshold, switch the rule on, wait for the message and restore the
   threshold. `POST /api/v2/rules/test` also sends a real message.
6. Switch the rules on one by one. After a week, set the thresholds from what you saw.
7. Write down the release, the checks, the gaps and the alert IDs.

## Rollback

- **Too noisy:** disable the rule in **Alerts**. Studio needs no restart.
- **Remove the rules:** the loop below deletes only what the import created.
- **Remove the dashboard:** **Actions → Delete dashboard**. This cannot be undone.
- **Stop sending:** empty `OTEL_EXPORTER_OTLP_ENDPOINT` and restart Studio. Stored data stays in SigNoz
  until its retention ends.

```bash
while read -r id _; do
  curl --fail-with-body -sS -X DELETE "$SIGNOZ_URL/api/v2/rules/$id" \
    -H @<(printf 'SigNoz-Api-Key: %s' "$SIGNOZ_API_KEY")
done < studio-alert-ids.txt
```

## Find the log of a trace

Studio sends traces and metrics only. Its logs stay on stdout, so **the logs tab of a trace in SigNoz is
empty** unless you ship the logs yourself. To go from a failed span to its traceback, copy the `trace_id`
and search on the Studio machine:

```bash
rg '<trace_id>' ~/.unsloth/studio/logs/server/
```

What that search cannot find:

- Uvicorn's own lines and plain `print` output have no `trace_id`.
- Requests that the UI repeats every few seconds have no span, so their lines have no `trace_id` either.
- A native install (launchd, systemd or desktop) keeps its copy in the folder above, newest 20 files. With
  `UNSLOTH_STUDIO_NO_FILE_LOG=1` there is no copy. The launchd service sends stdout to `/dev/null`.
- Training, export and inference workers log without the trace of the job that started them.

To ship logs, read stdout or that folder with your collector's `filelog` receiver, parse the JSON lines and map
`trace_id` and `span_id` to the log's trace context
([SigNoz guide](https://signoz.io/docs/traces-management/guides/correlate-traces-and-logs/)). Decide this
with care: log lines are not filtered the way the telemetry is. They can hold paths, model names and the
startup API key.

## Alerts

*Failed* always means the outcome `error` or `timeout`. `cancelled` (a user stopped it) and `rejected`
(Studio refused it, such as a full queue or a 4xx) are expected, and no alert counts them. The steps to
take are also in the text of each alert.

| Alert | Fires when | Minimum traffic |
|---|---|---|
| `http-server-errors` | over 10% of a route's requests fail for 5 min | 20 requests and 5 failures in 10 min |
| `queue-stalled` | jobs wait 15 min, none runs, none is admitted | 1 waiting job |
| `queue-wait-slow` | p95 wait over 5 min, for 10 min | 20 waits in 30 min |
| `job-failures` | training or export jobs of one kind fail | 3 failures in 6 h |
| `model-failures` | loads or evictions fail | 3 failures in 30 min |
| `inference-failures` | over 10% of finished inferences fail for 5 min | 20 finished and 5 failures in 15 min |
| `inference-ttft-slow` | p95 first token of local chat over 30 s, for 10 min | 20 first tokens in 30 min |
| `mcp-tool-failures` | over 25% of a tool's finished calls fail for 5 min | 10 finished and 5 failures in 30 min |
| `media-transfer-failures` | over 20% of finished transfers fail for 5 min | 10 finished and 5 failures in 30 min |
| `telemetry-export-failures` | batches are lost for 5 min | 3 batches in 15 min |

### http-server-errors

503 is left out because Studio uses it for "busy" and "still loading". A lasting 503 is therefore silent:
look at **Server failures by route**. The rule works per route because UI polling would hide a broken route
in a total. Start with a failed span of the route and its first failed child.

### queue-stalled

Read **Contention by reason**. `chat_active` and `handoff` mean that a loaded chat model holds the device:
unload it, or wait. `slots_busy` points at the inference server process. With no reason at all, a job
probably holds its place without running: save the log, then restart Studio.

### queue-wait-slow

Compare waiting with admitted jobs. Few admitted jobs and many `evicted` or `handoff` events mean that models
are being swapped. Admitted jobs at the limit mean too much demand: move batch work to the `flex` tier.
Flex and background tiers, training and export do not count, because waiting is normal for them.

### job-failures

Open the failed `studio.job` spans. `out_of_memory`: free the device or lower the batch size. `timeout`: the
job may never have started, so check the wait inside it. `internal`: read the traceback in the log.

### model-failures

Start with failed evictions, because the memory they keep makes later loads fail. Then read `error.type`:
`out_of_memory` needs a smaller model or a free device, `timeout` points at the disk or the engine process.

### inference-failures

`connection` and `unavailable` mean that the engine process ended. Engine `external` means that the provider
fails, not Studio. `out_of_memory`: lower the context size or the parallel slots.

### inference-ttft-slow

If **Tokens per second** fell too, the device is shared or the model moved to the CPU. If not, prompts are long
or requests wait for a slot. Many loads at the same time mean that models are being swapped.

### mcp-tool-failures

Open a failed `studio.mcp.tool` span. A failed inference or load inside it is the cause, and that alert comes
first. If only one tool fails, read its traceback in the log.

### media-transfer-failures

`denied` and `not_found`: check free space and permissions of the Studio data folder. `connection` and
`timeout`: check the network, and the body size limit of a proxy.

### telemetry-export-failures

Inference goes on. Dashboards and the other alerts may be incomplete. Check the collector's log, the access
key and its request size limit (Studio sends up to 2 MiB).

## Limits

- **First failures count late.** A counter that appears for the first time has no earlier value, so its first
  export does not count in rates and in the alerts that use metrics. Model and job alerts count spans instead
  and do not have this gap, but they need every trace. With a sampler in `OTEL_TRACES_SAMPLER`, they miss
  failures.
- **Percentiles are estimates** inside fixed buckets. The duration alerts use targets that are bucket bounds
  (30 s, 300 s), where "p95 above the target" is exact. Waits and work over 30 minutes read as 30 minutes.
- **No alert for silence.** Studio is often switched off on purpose. To watch a server that must always run,
  check its health endpoint from outside. A total collector outage is also invisible here.
- **Small installations rarely reach the minimums.** Use the dashboard there, or lower them.

## Change these files

Edit the JSON, or edit in SigNoz and copy it back without IDs, owners, addresses and channel names.

```bash
python -m pytest studio/observability/tests
```

The tests need only `pytest`. With Prometheus' `promtool` 3.x on the `PATH`, they also run every PromQL alert
on made-up series, including cancelled, rejected and low traffic. Otherwise those are skipped. CI does not run
this folder yet.
