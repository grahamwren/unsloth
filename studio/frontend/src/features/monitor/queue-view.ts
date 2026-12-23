// SPDX-License-Identifier: AGPL-3.0-only
export type Schedule = {
  scope: "instance" | "account";
  resources: {
    id: string;
    kind: "gpu" | "cpu" | "npu";
    name: string;
    detail?: string;
  }[];
  jobs: {
    id: string;
    kind: string;
    label?: string;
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
    j.resource_ids.map((id) => names.get(id) ?? id).join(", ") || "Unspecified";
  const matching = jobs.filter(
    (j) =>
      (!selected || j.resource_ids.includes(selected.id)) &&
      [
        j.kind,
        title(j.kind),
        j.label,
        j.id,
        targets(j),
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
