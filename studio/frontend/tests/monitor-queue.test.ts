// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  duration,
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
