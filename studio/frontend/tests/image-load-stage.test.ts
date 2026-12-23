// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  imageLoadStatus,
  waitForImageCleanup,
} from "../src/features/images/lib/load-stage.ts";
import { isLoadInFlightPhase } from "../src/lib/swap-save-phase.ts";

const cached = {
  phase: "finalizing",
  bytes_total: 100,
  bytes_downloaded: 100,
  fraction: 1,
  error: null,
} as const;

test("cached bytes never imply readiness or device transfer", () => {
  assert.equal(imageLoadStatus(cached).progressPercent, null);
  assert.doesNotMatch(imageLoadStatus(cached).title, /GPU|Ready/);
  const stage = imageLoadStatus({
    ...cached,
    load_stage: "quantization",
    stage_elapsed_s: 42.1,
  });
  assert.match(
    imageLoadStatus({ ...cached, load_stage: "reading_weights" }).title,
    /Reading weights/,
  );
  assert.match(stage.title, /Quantizing/);
  assert.match(stage.message, /42s/);
  assert.equal(
    imageLoadStatus({
      ...cached,
      phase: "downloading",
      bytes_downloaded: 30,
      fraction: 0.3,
    }).progressPercent,
    30,
  );
});

test("cancellation is busy through cleanup, including a stuck worker", async () => {
  assert.ok(isLoadInFlightPhase("cancelling"));
  const draining = {
    ...cached,
    phase: "cancelling",
    cancel_elapsed_s: 125,
    cancel_stuck: true,
  } as const;
  const events: string[] = [];
  const phases = [draining, draining, { ...cached, phase: null }];
  await waitForImageCleanup(
    async () => {
      const next = phases.shift();
      assert.ok(next);
      return next;
    },
    (p) => events.push(imageLoadStatus(p).message),
    async () => {},
  );
  assert.equal(events.length, 2);
  assert.match(events[1], /125s/);
  assert.equal(imageLoadStatus(draining).progressPercent, null);
});

test("a lost status response does not finish cleanup, and session changes end polling", async () => {
  let calls = 0;
  await waitForImageCleanup(
    async () => {
      if (++calls === 1) throw new Error("offline");
      return { ...cached, phase: null };
    },
    () => {},
    async () => {},
  );
  assert.equal(calls, 2);
  await assert.rejects(
    waitForImageCleanup(
      async () => {
        throw new DOMException("Session changed", "AbortError");
      },
      () => {},
      async () => assert.fail("must not retry after sign out"),
    ),
    { name: "AbortError" },
  );
});

test("failed cleanup never reports a successful unload", async () => {
  await assert.rejects(
    waitForImageCleanup(
      async () => ({ ...cached, phase: "error", error: "Cleanup failed" }),
      () => {},
      async () => assert.fail("cleanup failure is terminal"),
    ),
    /Cleanup failed/,
  );
});
