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
