# Studio API and MCP

When adding or changing a Studio API feature, consider how an MCP client will
discover, call and test it. Prefer extending an existing tool when the operation
already fits. Add a focused tool for a distinct task. Keep server administration
and implementation details private unless agents need them.

- Keep the API usable without the UI. Share typed request and result contracts,
  forward the caller's credentials, and preserve account scope and resource limits.
- Expose capabilities, actionable errors and relevant job state without leaking
  host paths, credentials or other accounts' data.
- For MCP changes, update the tool catalog, access settings, localized labels and
  `studio/MCP.md`. Test the registered tool through the MCP transport, including
  permissions, invalid inputs and compatibility with existing callers.
- If a new API feature intentionally stays outside MCP, explain why in the change
  summary so future work can revisit the decision.

# Studio observability

Every new service, feature and substantial behavior change must include
observability in its acceptance criteria. Reuse existing signals where they
answer the operational questions. Document any gaps or inapplicable signals.

- Emit structured logs, operational metrics and distributed traces for important
  decisions, latency, failures and recovery. Include health and readiness checks
  for services. Identify the service and release consistently, correlate logs
  with traces and propagate context across trusted HTTP calls and queued work.
- Use configurable OpenTelemetry and OTLP. Export is off by default. Bound
  overhead and metric cardinality. A collector outage must never block inference.
- Allowlist safe fields. Never export prompts, model outputs, media, file paths,
  credentials, signed URLs or raw request and response bodies. Never forward
  trace context to arbitrary user-provided URLs.
- Add CI tests for emitted signals, redaction and behavior with export disabled
  or unavailable. Review relevant dashboards and actionable alerts.
- During rollout, exercise the changed behavior and verify the service's own
  logs, metrics and traces in SigNoz. Record the release, checks, coverage gaps
  and rollback steps. Local tests alone do not establish live coverage.
