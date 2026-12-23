// SPDX-License-Identifier: AGPL-3.0-only
import { useState } from "react";
import { ChevronDown, Clock3, Play, Search, X } from "lucide-react";
import { CpuIcon, GpuIcon, RamMemoryIcon } from "@hugeicons/core-free-icons";
import { IconChip, COLORS, SURFACE } from "./monitor-parts";
import "./queue.css";
import { type Schedule, duration, title, queueView } from "./queue-view";
export function Queue({ data }: { data: Schedule }) {
  const [device, select] = useState("");
  const [filter, setFilter] = useState("all");
  const [query, search] = useState("");
  const [open, expand] = useState("");
  const { resources, jobs } = data;
  const { selected, targets, matching, running, waiting, rows } = queueView(
    data,
    device,
    filter,
    query,
  );
  function reset() {
    select("");
    search("");
    setFilter("all");
  }
  return (
    <section className="sched" aria-label="Scheduler">
      <div className="sq-head">
        <h2>Compute resources</h2>
        <span>{data.scope === "instance" ? "All accounts" : "Your jobs"}</span>
      </div>
      <div className="sq-devices">
        {resources.map((r) => {
          const Icon =
            r.kind === "gpu"
              ? GpuIcon
              : r.kind === "npu"
                ? RamMemoryIcon
                : CpuIcon;
          const assigned = jobs.filter((j) => j.resource_ids.includes(r.id));
          const active = assigned.filter((j) => j.state === "running").length;
          return (
            <button
              key={r.id}
              className={`sq-device ${SURFACE}`}
              type="button"
              aria-pressed={selected === r}
              onClick={() => select(selected === r ? "" : r.id)}
            >
              <IconChip icon={Icon} tint={COLORS.primary} />
              <span className="sq-name">
                <small>{r.kind.toUpperCase()}</small>
                <strong>{r.name}</strong>
                {r.detail && <span>{r.detail}</span>}
              </span>
              <span className="sq-counts">
                <span data-active={active > 0}>{active} running</span>
                <span>{assigned.length - active} waiting</span>
              </span>
            </button>
          );
        })}
      </div>
      {!resources.length && <p>No compute resources reported.</p>}
      <div className="sq-tools">
        <fieldset aria-label="Job state">
          {(
            [
              ["all", "All jobs", matching.length],
              ["running", "Running", running.length],
              ["waiting", "Waiting", waiting.length],
            ] as const
          ).map(([id, text, n]) => (
            <button
              type="button"
              key={id}
              aria-pressed={filter === id}
              onClick={() => setFilter(id)}
            >
              {text} <span>{n}</span>
            </button>
          ))}
        </fieldset>
        <label>
          <Search size={16} />
          <input
            type="search"
            placeholder="Find a job or device"
            aria-label="Find a job or device"
            value={query}
            onChange={(e) => search(e.target.value)}
          />
        </label>
      </div>
      {selected && (
        <button
          aria-label={`Clear resource filter for ${selected.name}`}
          className="sq-clear"
          type="button"
          onClick={() => select("")}
        >
          {selected.name}
          <X size={14} />
        </button>
      )}
      <div className={`sq-list ${SURFACE}`}>
        <div className="sq-line sq-columns" aria-hidden="true">
          <span>Workload</span>
          <span>Status</span>
          <span>Compute resource</span>
          <span>Time in state</span>
        </div>
        {rows.map((j) => {
          const active = j.state === "running";
          const Icon = active ? Play : Clock3;
          return (
            <div className="sq-job" key={j.id}>
              <button
                type="button"
                className="sq-line"
                aria-expanded={open === j.id}
                onClick={() => expand(open === j.id ? "" : j.id)}
              >
                <strong>
                  {j.label || title(j.kind)}
                  <small>
                    {j.label ? `${title(j.kind)} · ` : ""}#{j.id.slice(-8)}
                  </small>
                </strong>
                <span className="sq-state" data-active={active}>
                  <Icon size={13} fill={active ? "currentColor" : "none"} />
                  {active ? "Running" : "Waiting"}
                </span>
                <span className="sq-target">{targets(j)}</span>
                <span className="sq-time">
                  {duration(active ? j.running_s : j.age_s)}
                </span>
                <ChevronDown size={15} />
              </button>
              {open === j.id && (
                <dl>
                  <div>
                    <dt>Job ID</dt>
                    <dd>{j.id}</dd>
                  </div>
                  <div>
                    <dt>Time since submission</dt>
                    <dd>{duration(j.age_s)}</dd>
                  </div>
                  <div>
                    <dt>{active ? "Running on" : "Requested resources"}</dt>
                    <dd>{targets(j)}</dd>
                  </div>
                </dl>
              )}
            </div>
          );
        })}
        {!rows.length && (
          <div className="sq-empty">
            {jobs.length ? (
              <>
                <p>No matching jobs</p>
                <button type="button" onClick={reset}>
                  Clear filters
                </button>
              </>
            ) : (
              "No running or waiting jobs"
            )}
          </div>
        )}
      </div>
      {jobs.some((j) => !j.resource_ids.length) && (
        <p>Device counts exclude jobs with unspecified resources.</p>
      )}
      <p>
        Running jobs appear first. Waiting jobs may start in a different order
        as resources become available.
      </p>
    </section>
  );
}
