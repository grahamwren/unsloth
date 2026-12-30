// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  duration,
  explainJob,
  queueView,
  type Schedule,
} from "../src/features/monitor/queue-view.ts";

const snapshot: Schedule = {
  scope: "account",
  resources: [
    { id: "g", kind: "gpu", name: "Radeon" },
    { id: "n", kind: "npu", name: "XDNA" },
  ],
  jobs: [
    {
      id: "waiting-1",
      kind: "image-training",
      state: "waiting",
      age_s: 85,
      running_s: null,
      resource_ids: ["g"],
    },
    {
      id: "mixed-2",
      kind: "chat",
      state: "running",
      age_s: 53,
      running_s: 3,
      resource_ids: ["g", "n"],
    },
    {
      id: "unknown-3",
      kind: "embedding",
      state: "running",
      age_s: null,
      running_s: null,
      resource_ids: [],
    },
    {
      id: "waiting-4",
      kind: "decision",
      state: "waiting",
      age_s: 1,
      running_s: null,
      resource_ids: ["n"],
    },
  ],
};
test("queue groups running first without reordering competing waiters", () => {
  const view = queueView(snapshot, "", "all", "");
  assert.deepEqual(
    view.rows.map((j) => j.id),
    ["mixed-2", "unknown-3", "waiting-1", "waiting-4"],
  );
  assert.equal(view.targets(view.rows[1]), "Unspecified");
  assert.equal(view.targets(view.rows[0]), "Radeon, XDNA");
});
test("multi-device jobs appear once and match either resource, preserving status counts", () => {
  for (const id of ["n", "g"]) {
    const view = queueView(snapshot, id, "running", "");
    assert.equal(view.waiting.length, 1);
    assert.deepEqual(
      view.rows.map((j) => j.id),
      ["mixed-2"],
    );
  }
});
test("search matches resource type, name, workload and displayed job ID", () => {
  for (const term of ["GPU", "radeon", "image training", "#waiting-1"]) {
    assert.deepEqual(
      queueView(snapshot, "", "waiting", term).rows.map((j) => j.id),
      ["waiting-1"],
    );
  }
  assert.equal(queueView(snapshot, "missing", "all", "").rows.length, 4);
  assert.equal(queueView(snapshot, "n", "waiting", "Radeon").rows.length, 0);
});
test("unreported times never imply zero wait", () => {
  assert.deepEqual([null, 0, 65, 3900].map(duration), [
    "—",
    "0s",
    "1m 5s",
    "1h 5m",
  ]);
});

import {
  recentJobs,
  trainingHistory,
} from "../src/features/monitor/job-history-data.ts";

test("only simultaneous jobs on a common resource explain parallelism", () => {
  const chat = { ...snapshot.jobs[1], resource_ids: ["g"], model_id: "q" };
  const peer = { ...chat, id: "peer" };
  const image = { ...peer, model_id: "z", id: "image" };
  assert.equal(
    explainJob(chat, [
      chat,
      { ...peer, resource_ids: ["n"] },
      snapshot.jobs[0],
    ]),
    "",
  );
  assert.equal(explainJob(chat, [chat, peer]), "Shares loaded weights");
  assert.equal(
    explainJob(chat, [chat, image]),
    "Running alongside another model",
  );
  assert.equal(explainJob({ ...chat, model_id: undefined }, [image]), "");
});

test("blockers must be visible and distinct, including jobs ahead in the queue", () => {
  const waiting = {
    ...snapshot.jobs[0],
    reason: "Slots full",
    blocked_by: ["hidden", "waiting-1", "mixed-2"],
  };
  assert.equal(
    explainJob(waiting, snapshot.jobs),
    "Slots full · Blocked by #mixed-2",
  );
  assert.equal(
    explainJob(snapshot.jobs[0], snapshot.jobs),
    "Waiting reason unavailable",
  );
});

test("past attempts use the same time units and preserve failures", () => {
  const runs = trainingHistory(
    [
      { id: "1", status: "running" },
      {
        id: "2",
        status: "error",
        ended_at: "2026-01-01T00:00:00Z",
        error_message: "Failed",
      },
    ] as Parameters<typeof trainingHistory>[0],
    [
      {
        job_id: "a",
        status: "completed",
        ended_at: 1767225605,
        started_at: 1767225600,
      },
      { job_id: "b", status: "running" },
    ] as Parameters<typeof trainingHistory>[1],
  );
  assert.deepEqual(
    recentJobs(runs, false).map((j) => j.id),
    ["image-a", "train-2"],
  );
  assert.equal(runs[1].duration_s, 5);
  assert.deepEqual(
    recentJobs(runs, true).map((j) => j.reason),
    ["Failed"],
  );
});

test("scheduler evidence takes precedence over inferred sharing", () => {
  const chat = {
    ...snapshot.jobs[1],
    model_id: "q",
    reason: "Running in parallel with shared model weights.",
  };
  assert.equal(explainJob(chat, [chat, { ...chat, id: "peer" }]), chat.reason);
  const priority = { ...snapshot.jobs[0], id: "first" };
  const waiting = {
    ...snapshot.jobs[0],
    reason: "Another queued job has priority.",
    blocked_by: ["first"],
  };
  assert.equal(
    explainJob(waiting, [priority, waiting]),
    "Another queued job has priority. · Blocked by #first",
  );
});

test("a GPU-wide request is selectable without claiming execution on every device", () => {
  const request = {
    ...snapshot.jobs[0],
    gpu_scope: "any" as const,
    resource_ids: ["g", "second"],
  };
  const data = { ...snapshot, jobs: [request] };
  const view = queueView(data, "g", "waiting", "radeon");
  assert.deepEqual(view.rows, [request]);
  assert.equal(view.targets(request), "Any GPU");
  assert.equal(
    view.targets({ ...request, state: "running" }),
    "GPU-wide reservation",
  );
  assert.deepEqual(queueView(data, "n", "all", "").rows, []);
});

test("finds jobs by service tier", () => {
  const jobs = snapshot.jobs.map((job, i) =>
    i === 0 ? { ...job, service_tier: "flex" as const } : job,
  );
  const { matching } = queueView({ ...snapshot, jobs }, "", "all", "flex");
  assert.deepEqual(matching.map((job) => job.id), [snapshot.jobs[0].id]);
});
