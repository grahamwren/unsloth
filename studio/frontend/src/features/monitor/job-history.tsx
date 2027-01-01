// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { authFetch } from "@/features/auth";
import { useState, useEffect } from "react";
import { Segmented } from "./monitor-controls";
import { SURFACE } from "./monitor-parts";
import { duration, title } from "./queue-view";
import { recentJobs, trainingHistory, type PastJob } from "./job-history-data";
import type { DiffusionTrainingRunSummary } from "../images/api";
import type { TrainingRunSummary } from "../training/types/history";

async function history<T>(
  url: string,
  key: "jobs" | "runs",
  signal: AbortSignal,
): Promise<T[]> {
  const res = await authFetch(url, { signal, cache: "no-store" });
  if (!res.ok) throw new Error("History unavailable");
  const records = (await res.json())[key];
  if (!Array.isArray(records)) throw new Error("Invalid history");
  return records;
}

const historyKey = "unsloth_monitor_job_history";
function savedFilter() {
  try {
    const saved = window.localStorage.getItem(historyKey);
    return saved === "failed" || saved === "hidden" ? saved : "recent";
  } catch {
    return "recent";
  }
}

export function JobHistory({
  paused,
  training,
}: { paused: boolean; training: boolean }) {
  const [filter, setFilter] = useState<string>(savedFilter);
  const [past, setPast] = useState<PastJob[]>();
  const [missing, setMissing] = useState<string[]>([]);
  const [more, setMore] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const failed = filter === "failed";
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh on manual retry and when training starts or ends.
  useEffect(() => {
    if (paused || filter === "hidden") return;
    const controller = new AbortController();
    let timer: number;
    async function read() {
      if (!document.hidden) {
        const signal = AbortSignal.any([
          controller.signal,
          AbortSignal.timeout(12000),
        ]);
        const results = await Promise.allSettled([
          history<PastJob>(
            `/api/inference/schedule/history?failed_only=${failed}&limit=${failed ? 250 : 50}`,
            "jobs",
            signal,
          ),
          history<TrainingRunSummary>(
            `/api/train/runs?limit=20&offset=0&failed_only=${failed}`,
            "runs",
            signal,
          ),
          history<DiffusionTrainingRunSummary>(
            `/api/train/diffusion/runs?limit=20&failed_only=${failed}`,
            "runs",
            signal,
          ),
        ]);
        if (controller.signal.aborted) return;
        const [events, llm, images] = results;
        setPast([
          ...(events.status === "fulfilled" ? events.value : []),
          ...trainingHistory(
            llm.status === "fulfilled" ? llm.value : [],
            images.status === "fulfilled" ? images.value : [],
          ),
        ]);
        setMissing(
          ["scheduler", "training", "image training"].filter(
            (_, i) => results[i].status === "rejected",
          ),
        );
      }
      if (!controller.signal.aborted) timer = window.setTimeout(read, 30000);
    }
    void read();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [filter, failed, paused, refresh, training]);
  const rows = recentJobs(past ?? [], failed);
  return (
    <section
      className={`${SURFACE} flex min-w-0 flex-col overflow-hidden text-ui-12`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 p-4 @max-5xl/monitor:p-3">
        <h2 className="text-ui-13 font-medium">Your job history</h2>
        <Segmented
          legend="Previous jobs"
          value={filter}
          onChange={(next) => {
            if (next === filter) return;
            if (!paused) {
              setPast(undefined);
              setMissing([]);
            }
            setFilter(next);
            try {
              window.localStorage.setItem(historyKey, next);
            } catch {
              // Keep the selection for this visit when storage is blocked.
            }
            setMore(false);
          }}
          options={[
            { value: "recent", label: "Recent" },
            { value: "failed", label: "Failures" },
            { value: "hidden", label: "Hide" },
          ]}
        />
      </div>
      {filter !== "hidden" && (
        <>
          {missing.length > 0 && (
            <p className="px-4 pb-3 text-muted-foreground">
              History unavailable for {missing.join(", ")}.{" "}
              <button
                type="button"
                disabled={paused}
                className="underline"
                onClick={() => setRefresh((n) => n + 1)}
              >
                Retry
              </button>
            </p>
          )}
          {!rows.length && missing.length === 0 && (
            <p className="px-4 pb-4 text-muted-foreground">
              {!past
                ? paused
                  ? "Paused"
                  : "Loading history…"
                : failed
                  ? "No recent failures"
                  : "No previous jobs recorded"}
            </p>
          )}
          {rows.slice(0, more ? undefined : 5).map((j) => (
            <div
              key={j.id}
              className="grid grid-cols-[1fr_auto] items-center gap-x-4 gap-y-1 border-t border-border/60 px-4 py-3 @lg/page:grid-cols-[2fr_1fr_1fr_1fr]"
            >
              <div className="min-w-0">
                <div className="truncate font-medium" title={j.label}>
                  {j.label || title(j.kind)}
                </div>
                {j.label && j.label !== title(j.kind) && (
                  <span className="text-muted-foreground">{title(j.kind)}</span>
                )}
              </div>
              <span
                className={
                  j.state === "failed" ? "font-medium text-destructive" : ""
                }
              >
                {title(j.state)}
              </span>
              <span className="text-muted-foreground">
                {j.ended_at
                  ? new Date(j.ended_at * 1000).toLocaleString(undefined, {
                      month: "short",
                      day: "numeric",
                      hour: "numeric",
                      minute: "2-digit",
                    })
                  : "–"}
              </span>
              <span className="text-right tabular-nums">
                {duration(j.duration_s)}
              </span>
              {j.reason && (
                <details className="col-span-full min-w-0 text-muted-foreground">
                  <DisclosureSummary className="text-muted-foreground">
                    {j.reason.split("\n")[0]}
                  </DisclosureSummary>
                  <p className="whitespace-pre-wrap break-words py-2">
                    {j.reason}
                  </p>
                </details>
              )}
            </div>
          ))}
          {rows.length > 5 && (
            <button
              type="button"
              className="self-center p-3 text-muted-foreground"
              onClick={() => setMore(!more)}
            >
              {more ? "Show fewer" : `Show all ${rows.length}`}
            </button>
          )}
        </>
      )}
    </section>
  );
}
