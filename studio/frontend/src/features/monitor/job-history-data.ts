// SPDX-License-Identifier: AGPL-3.0-only
import type { DiffusionTrainingRunSummary } from "../images/api";
import type { TrainingRunSummary } from "../training/types/history";

export type PastJob = {
  id: string;
  kind: string;
  state: "failed" | "completed" | "cancelled" | "stopped";
  reason?: string;
  label?: string;
  ended_at: number | null;
  duration_s: number | null;
};

export function trainingHistory(
  llm: TrainingRunSummary[],
  images: DiffusionTrainingRunSummary[],
): PastJob[] {
  const jobs: PastJob[] = [];
  for (const run of llm) {
    if (run.status === "running") continue;
    jobs.push({
      id: `train-${run.id}`,
      kind: "training",
      label: run.display_name || run.model_name,
      state: run.status === "error" ? "failed" : run.status,
      ended_at: run.ended_at ? Date.parse(run.ended_at) / 1000 : null,
      duration_s: run.duration_seconds,
      reason:
        run.status === "error" ? (run.error_message ?? undefined) : undefined,
    });
  }
  for (const run of images) {
    if (
      !["error", "failed", "completed", "stopped", "cancelled"].includes(
        run.status,
      )
    )
      continue;
    const state =
      run.status === "error" ? "failed" : (run.status as PastJob["state"]);
    jobs.push({
      id: `image-${run.job_id}`,
      kind: "image-training",
      label: run.adapter || run.base_model || undefined,
      state,
      ended_at: run.ended_at ?? null,
      duration_s:
        run.ended_at && run.started_at
          ? Math.max(0, run.ended_at - run.started_at)
          : null,
      reason: state === "failed" ? run.message : undefined,
    });
  }
  return jobs;
}

export function recentJobs(jobs: PastJob[], failed: boolean) {
  return jobs
    .filter((j) => !failed || j.state === "failed")
    .sort((a, b) => (b.ended_at || 0) - (a.ended_at || 0));
}
