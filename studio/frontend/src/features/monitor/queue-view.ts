// SPDX-License-Identifier: AGPL-3.0-only
export type Schedule = {
  scope: "instance" | "account";
  resources: {
    id: string;
    kind: "gpu" | "cpu" | "npu";
    name: string;
    detail?: string;
    residents?: {
      id: string;
      name: string;
      runtime?: string;
      memory_gib?: number;
      memory_estimated?: boolean;
      slots?: number;
      busy_slots?: number;
    }[];
  }[];
  jobs: {
    id: string;
    kind: string;
    label?: string;
    model_id?: string;
    model_label?: string;
    reason?: string;
    blocked_by?: string[];
    gpu_scope?: "any";
    service_tier?: "default" | "flex" | "priority";
    state: "running" | "waiting";
    age_s: number | null;
    running_s: number | null;
    resource_ids: string[];
  }[];
};

export function duration(seconds: number | null) {
  if (seconds == null) return "—";
  const n = Math.floor(seconds);
  if (n < 60) return `${n}s`;
  if (n < 3600) return `${Math.floor(n / 60)}m ${n % 60}s`;
  return `${Math.floor(n / 3600)}h ${Math.floor((n % 3600) / 60)}m`;
}
export function title(kind: string) {
  return kind.replaceAll(/[-_]/g, " ").replace(/^./, (c) => c.toUpperCase());
}

export function queueView(
  data: Schedule,
  device: string,
  filter: string,
  query: string,
) {
  const search = query.trim().toLowerCase().replace(/^#/, "");
  const { resources, jobs } = data;
  const selected = resources.find((r) => r.id === device);
  const types = new Map(resources.map((r) => [r.id, r.kind]));
  const names = new Map(resources.map((r) => [r.id, r.name]));
  const targets = (j: Schedule["jobs"][number]) =>
    j.gpu_scope === "any"
      ? j.state === "waiting"
        ? "Any GPU"
        : "GPU-wide reservation"
      : j.resource_ids.map((id) => names.get(id) ?? id).join(", ") ||
        "Unspecified";
  const matching = jobs.filter(
    (j) =>
      (!selected || j.resource_ids.includes(selected.id)) &&
      [
        j.kind,
        title(j.kind),
        j.label,
        j.model_label,
        j.reason,
        j.service_tier,
        j.id,
        targets(j),
        ...j.resource_ids.map((id) => names.get(id)),
        ...j.resource_ids.map((id) => types.get(id)),
      ]
        .join(" ")
        .toLowerCase()
        .includes(search),
  );
  const running = matching.filter((j) => j.state === "running");
  const waiting = matching.filter((j) => j.state === "waiting");
  const rows =
    filter === "running"
      ? running
      : filter === "waiting"
        ? waiting
        : [...running, ...waiting];

  return { selected, targets, matching, running, waiting, rows };
}

type Job = Schedule["jobs"][number];
export function explainJob(job: Job, jobs: Job[]) {
  if (job.state === "waiting") {
    const blockers = jobs
      .filter((j) => j.id !== job.id && job.blocked_by?.includes(j.id))
      .map((j) => `#${j.id.slice(-8)}`);
    return [
      job.reason || "Waiting reason unavailable",
      blockers.length ? `Blocked by ${blockers.join(", ")}` : "",
    ]
      .filter(Boolean)
      .join(" · ");
  }
  if (job.reason) return job.reason;
  const parallel = jobs.filter(
    (j) =>
      j.id !== job.id &&
      j.state === "running" &&
      j.resource_ids.some((id) => job.resource_ids.includes(id)),
  );
  const shared =
    job.model_id && parallel.some((j) => j.model_id === job.model_id);
  const separate =
    job.model_id &&
    parallel.some((j) => j.model_id && j.model_id !== job.model_id);
  return [
    shared ? "Shares loaded weights" : null,
    separate ? "Running alongside another model" : null,
  ]
    .filter(Boolean)
    .join(" · ");
}
