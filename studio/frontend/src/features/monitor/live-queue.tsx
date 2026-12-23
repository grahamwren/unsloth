// SPDX-License-Identifier: AGPL-3.0-only
import { authFetch } from "@/features/auth";
import { useSessionKey } from "@/features/auth/account-session";
import { useEffect, useState } from "react";
import { Queue } from "./queue";
import type { Schedule } from "./queue-view";
import { MONITOR_ROOT } from "./monitor-parts";

export function LiveQueue() {
  const session = useSessionKey();
  const [attempt, retry] = useState(0);
  return (
    <QueueSession
      key={`${session}-${attempt}`}
      onRetry={() => retry((n) => n + 1)}
    />
  );
}

function QueueSession({ onRetry }: { onRetry: () => void }) {
  const [data, setData] = useState<Schedule>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    let busy = false;
    async function poll() {
      window.clearTimeout(timer);
      if (document.hidden || busy || controller.signal.aborted) return;
      busy = true;
      let delay = 2000;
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
  }, []);
  if (failed)
    return (
      <p role="alert">
        Couldn’t refresh the queue.{" "}
        <button type="button" className="underline" onClick={onRetry}>
          Retry
        </button>
      </p>
    );
  if (!data) return <output>Loading queue…</output>;
  return (
    <div className={MONITOR_ROOT}>
      <Queue data={data} />
    </div>
  );
}
