// SPDX-License-Identifier: AGPL-3.0-only
import { authFetch } from "@/features/auth";
import { useEffect, useState } from "react";
import type { Schedule } from "./queue-view";
import {
  retainWindowMs,
  useMonitorWindowStore,
  pageRefreshMs,
} from "./window-store";

export type QueuePoint = { t: number; running: number; waiting: number };
export function useLiveQueue(enabled: boolean, paused: boolean) {
  const [points, setPoints] = useState<QueuePoint[]>([]);
  const [attempt, retry] = useState(0);
  const refresh = pageRefreshMs(useMonitorWindowStore((s) => s.refreshMs));
  const keep = retainWindowMs(useMonitorWindowStore((s) => s.customMinutes));
  const [data, setData] = useState<Schedule>();
  const [failed, setFailed] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: retry starts a fresh request even when the parameters are unchanged.
  useEffect(() => {
    if (!enabled || paused) return;
    const controller = new AbortController();
    let timer: number | undefined;
    let busy = false;
    async function poll() {
      window.clearTimeout(timer);
      if (document.hidden || busy || controller.signal.aborted) return;
      busy = true;
      let delay = refresh;
      try {
        const response = await authFetch("/api/inference/schedule", {
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(10000),
          ]),
          cache: "no-store",
        });
        if (!response.ok) throw new Error("Queue unavailable");
        const snapshot: Schedule = await response.json();
        if (!Array.isArray(snapshot.jobs) || !Array.isArray(snapshot.resources))
          throw new Error("Invalid queue");
        if (controller.signal.aborted) return;
        const t = Date.now();
        const running = snapshot.jobs.filter(
          (j) => j.state === "running",
        ).length;
        setPoints((old) => [
          ...old.filter((p) => p.t >= t - keep),
          { t, running, waiting: snapshot.jobs.length - running },
        ]);
        setData(snapshot);
        setFailed(false);
      } catch {
        if (controller.signal.aborted) return;
        setData(undefined);
        setFailed(true);
        delay = 10000;
      } finally {
        busy = false;
        if (!controller.signal.aborted && !document.hidden)
          timer = window.setTimeout(poll, delay);
      }
    }
    void poll();
    document.addEventListener("visibilitychange", poll);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", poll);
    };
  }, [enabled, paused, refresh, keep, attempt]);
  return { data, points, failed, paused, retry: () => retry((n) => n + 1) };
}
