// SPDX-License-Identifier: AGPL-3.0-only
import { useState } from "react";
import { ChevronDown, Clock3, Play, Search, X } from "lucide-react";
import { CpuIcon, GpuIcon, RamMemoryIcon } from "@hugeicons/core-free-icons";
import {
  IconChip,
  COLORS,
  DIVIDER,
  formatClock,
  SURFACE,
} from "./monitor-parts";
import "./queue.css";
import {
  type Schedule,
  duration,
  title,
  queueView,
  explainJob,
} from "./queue-view";
import type { MonitorWidget } from "./monitor-grid";
import type { useLiveQueue } from "./live-queue";
import { TimeSeriesChart } from "./time-series";
import { Segmented, StatTile } from "./monitor-controls";
import { JobHistory } from "./job-history";

export function useQueueWidgets(
  queue: ReturnType<typeof useLiveQueue>,
  windowMs: number,
) {
  const { data, points, failed, paused, retry } = queue;
  const [device, select] = useState("");
  const widgets: MonitorWidget[] = [];
  const status = paused
    ? { label: "Paused", tone: "idle" as const }
    : failed
      ? { label: "Reconnecting", tone: "error" as const }
      : data
        ? { label: "Live", tone: "live" as const }
        : { label: "Connecting", tone: "idle" as const };
  const jobs = data?.jobs ?? [];
  const waiting = jobs.filter((j) => j.state === "waiting");
  const running = jobs.length - waiting.length;
  const resources = data?.resources ?? [];
  const summary = () =>
    data
      ? [
          `Queue · ${running} running · ${waiting.length} waiting`,
          ...resources.map(
            (r) =>
              `${r.name} · ${jobs.filter((j) => j.resource_ids.includes(r.id)).length} jobs`,
          ),
        ].join("\n")
      : "Queue unavailable";
  const end = points.at(-1)?.t ?? 0;
  const visible = points.filter((p) => p.t >= end - windowMs);
  const peak = Math.max(
    0,
    ...visible.map((p) => Math.max(p.running, p.waiting)),
  );
  const waits = waiting.flatMap((j) => (j.age_s == null ? [] : [j.age_s]));
  widgets.push({
    id: "queue-activity",
    span: 4,
    title: "Queue activity",
    element: data ? (
      <section className={`${SURFACE} flex flex-col overflow-hidden`}>
        <div className="flex flex-col gap-2 px-5 py-4 @max-5xl/monitor:px-3 @max-5xl/monitor:py-3">
          <div className="flex items-center justify-between text-ui-12 text-muted-foreground">
            <span className="font-mono">Queue activity</span>
            {data.scope === "instance" ? "All accounts" : "Your jobs"}
          </div>
          <div className="relative">
            <TimeSeriesChart
              ariaLabel="Running and waiting jobs over time"
              className="h-36 w-full @max-5xl/monitor:h-20"
              times={visible.map((p) => p.t)}
              series={[
                {
                  label: "Running",
                  color: COLORS.primary,
                  values: visible.map((p) => p.running),
                },
                {
                  label: "Waiting",
                  color: COLORS.secondary,
                  values: visible.map((p) => p.waiting),
                },
              ]}
              windowMs={windowMs}
              max={Math.max(1, peak)}
              gridLines={3}
              formatTime={(t) => formatClock(t)}
              formatValue={(n) => String(n ?? "–")}
            />
            {!peak && (
              <div className="pointer-events-none absolute inset-0 grid place-items-center text-ui-12 text-muted-foreground">
                No jobs observed in this window
              </div>
            )}
          </div>
        </div>
        <dl
          className={`grid grid-cols-2 gap-px border-t bg-border/60 @lg/page:grid-cols-4 dark:bg-background ${DIVIDER}`}
        >
          <StatTile
            label="Running"
            accent={COLORS.primary}
            value={String(running)}
          />
          <StatTile
            label="Waiting"
            accent={COLORS.secondary}
            value={String(waiting.length)}
          />
          <StatTile
            label="Longest wait"
            value={waits.length ? duration(Math.max(...waits)) : "–"}
          />
          <StatTile
            label="Resources in use"
            value={String(
              new Set(
                jobs
                  .filter((j) => j.state === "running" && !j.gpu_scope)
                  .flatMap((j) => j.resource_ids),
              ).size,
            )}
            unit={`/ ${resources.length}`}
          />
        </dl>
      </section>
    ) : failed ? (
      <p role="alert">
        Couldn’t refresh the queue.{" "}
        <button type="button" className="underline" onClick={retry}>
          Retry
        </button>
      </p>
    ) : (
      <output>{paused ? "Paused" : "Loading queue…"}</output>
    ),
  });
  if (data) {
    if (resources.length)
      widgets.push({
        id: "queue-devices",
        span: 4,
        title: "Compute resources",
        element: (
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,15rem),1fr))] gap-3 @max-5xl/monitor:gap-2.5">
            {resources.map((r) => {
              const assigned = jobs.filter((j) =>
                j.resource_ids.includes(r.id),
              );
              const reservations = assigned.filter(
                (j) => j.state === "running" && j.gpu_scope === "any",
              ).length;
              const active = assigned.filter(
                (j) => j.state === "running",
              ).length;
              return (
                <button
                  type="button"
                  key={r.id}
                  aria-pressed={device === r.id}
                  onClick={() => select(device === r.id ? "" : r.id)}
                  className={`${SURFACE} flex min-w-0 flex-col gap-2 p-4 text-left @max-5xl/monitor:p-3 hover:ring-1 hover:ring-ring aria-pressed:ring-2 aria-pressed:ring-ring`}
                >
                  <span className="flex w-full items-center gap-2 text-ui-13 font-medium">
                    <IconChip
                      icon={
                        r.kind === "cpu"
                          ? CpuIcon
                          : r.kind === "gpu"
                            ? GpuIcon
                            : RamMemoryIcon
                      }
                      tint={COLORS.primary}
                    />
                    {r.kind.toUpperCase()}
                    <span className="ml-auto text-ui-11 font-normal text-muted-foreground">
                      {r.detail}
                    </span>
                  </span>
                  <span
                    className="w-full truncate text-ui-12 text-muted-foreground"
                    title={r.name}
                  >
                    {r.name}
                  </span>
                  <span className="flex flex-wrap gap-x-5 text-ui-12 text-muted-foreground">
                    <span>
                      <b className="font-heading text-ui-21 font-semibold text-foreground">
                        {active - reservations}
                      </b>{" "}
                      running
                    </span>
                    <span>
                      <b className="font-heading text-ui-21 font-semibold text-foreground">
                        {assigned.length - active}
                      </b>{" "}
                      waiting
                    </span>
                  </span>
                  {reservations > 0 && (
                    <span className="text-ui-12">
                      {reservations} GPU-wide{" "}
                      {reservations === 1 ? "reservation" : "reservations"}
                    </span>
                  )}
                  {r.residents && r.residents.length > 1 && (
                    <span className="text-ui-12">
                      {r.residents.length} models loaded together
                    </span>
                  )}
                  {r.residents?.map((model) => {
                    const slots = model.slots ?? 0;
                    const bars = Math.min(slots, 64);
                    const filled =
                      slots > 0
                        ? Math.round(((model.busy_slots ?? 0) * bars) / slots)
                        : 0;
                    const activeJobs = assigned.filter(
                      (job) =>
                        job.state === "running" && job.model_id === model.id,
                    );
                    return (
                      <span
                        key={model.id}
                        className="flex w-full min-w-0 flex-col gap-1 border-t border-border/60 pt-2 text-ui-11 text-muted-foreground"
                      >
                        <span className="flex items-baseline justify-between gap-2">
                          <span
                            className="truncate font-mono text-foreground"
                            title={model.name}
                          >
                            {model.name}
                          </span>
                          {model.runtime && (
                            <span className="shrink-0">{model.runtime}</span>
                          )}
                          {model.memory_gib != null && (
                            <span className="shrink-0 tabular-nums">
                              {model.memory_estimated ? "Est. " : ""}
                              {model.memory_gib.toFixed(1)} GiB
                            </span>
                          )}
                        </span>
                        {model.slots != null &&
                          model.slots > 0 &&
                          model.busy_slots != null && (
                            <>
                              <span
                                className="flex h-1.5 gap-1 overflow-hidden rounded-full"
                                aria-hidden="true"
                              >
                                {Array.from({ length: bars }, (_, i) => (
                                  <span
                                    key={`slot-${model.id}-${i}`}
                                    className="flex-1"
                                    style={{
                                      backgroundColor:
                                        i < filled
                                          ? COLORS.primary
                                          : "var(--muted)",
                                    }}
                                  />
                                ))}
                              </span>
                              <span>
                                {model.busy_slots}/{model.slots} slots busy
                              </span>
                            </>
                          )}
                        {activeJobs.length === 1 && <span>1 running job</span>}
                        {activeJobs.length > 1 && (
                          <span>
                            {activeJobs.length} jobs share these weights
                          </span>
                        )}
                      </span>
                    );
                  })}
                  {Array.from(
                    new Set(
                      assigned
                        .filter((j) => j.state === "waiting")
                        .map((j) => j.reason || "Waiting reason unavailable"),
                    ),
                  ).map((reason) => (
                    <span
                      key={reason}
                      className="w-full border-t border-border/60 pt-2 text-ui-12 text-muted-foreground"
                    >
                      Waiting · {reason}
                    </span>
                  ))}
                </button>
              );
            })}
          </div>
        ),
      });
    widgets.push({
      id: "queue-current",
      title: "Live jobs",
      span: 4,
      element: <Queue data={data} device={device} select={select} />,
    });
  }
  widgets.push({
    id: "queue-history",
    title: "Recent jobs",
    span: 4,
    element: (
      <JobHistory
        paused={paused}
        training={jobs.some((j) => j.kind.includes("training"))}
      />
    ),
  });
  return { widgets, status, summary, stale: false };
}

function Queue({
  data,
  device,
  select,
}: { data: Schedule; device: string; select: (id: string) => void }) {
  const [filter, setFilter] = useState("all");
  const [query, search] = useState("");
  const [open, expand] = useState("");
  const { jobs } = data;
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
    <section
      aria-label="Live jobs"
      className={`sched ${SURFACE} overflow-hidden`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 p-4 @max-5xl/monitor:p-3">
        <Segmented
          legend="Job state"
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: `All jobs ${matching.length}` },
            { value: "running", label: `Running ${running.length}` },
            { value: "waiting", label: `Waiting ${waiting.length}` },
          ]}
        />
        <label className="flex h-8 items-center gap-2 rounded-full border border-border/60 px-3 text-ui-12 text-muted-foreground">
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
      <div className="sq-list">
        {rows.length > 0 && (
          <div className="sq-line sq-columns" aria-hidden="true">
            <span>Workload</span>
            <span>Status</span>
            <span>Compute resource</span>
            <span>Time in state</span>
          </div>
        )}
        {rows.map((j) => {
          const active = j.state === "running";
          const explanation = explainJob(j, jobs);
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
                  {j.label || j.model_label || title(j.kind)}
                  <small>
                    {j.label || j.model_label ? `${title(j.kind)} · ` : ""}#
                    {j.id.slice(-8)}
                    {j.service_tier ? ` · ${title(j.service_tier)}` : ""}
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
                {explanation && (
                  <span className="col-span-full text-ui-12 text-muted-foreground">
                    {explanation}
                  </span>
                )}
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
                  {j.service_tier && (
                    <div>
                      <dt>Service tier</dt>
                      <dd>{title(j.service_tier)}</dd>
                    </div>
                  )}
                  <div>
                    <dt>
                      {j.gpu_scope
                        ? "Reservation scope"
                        : active
                          ? "Running on"
                          : "Requested resources"}
                    </dt>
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
    </section>
  );
}
