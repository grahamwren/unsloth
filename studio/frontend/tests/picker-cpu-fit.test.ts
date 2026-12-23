// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { checkVramFit } from "../src/lib/vram.ts";

const PICKERS = readFileSync(
  new URL("../src/features/model-picker/components/model-selector/pickers.tsx", import.meta.url),
  "utf8",
);
const start = PICKERS.indexOf("function checkpointFit(");
assert.notEqual(start, -1);
const end = PICKERS.indexOf("\n}\n", start) + 2;
const checkpointFit = new Function(
  "checkVramFit",
  ts.transpileModule(PICKERS.slice(start, end), { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText +
    "; return checkpointFit;",
)(checkVramFit);

// What /api/system reports on a GGUF-only Mac (no torch, so no MLX device).
const CPU = { available: false, backend: "cpu", budgetKnown: true, memoryTotalGb: 0 };

test("a checkpoint cannot run on a CPU backend, so its row dims", () => {
  assert.equal(checkpointFit(130, CPU, true), "exceeds");
  assert.equal(checkpointFit(0, CPU, true), "exceeds");
});

test("a checkpoint keeps its old verdicts everywhere else", () => {
  // Still loading the inventory: no verdict yet.
  assert.equal(checkpointFit(130, { ...CPU, budgetKnown: false }, true), null);
  // Task pickers keep their own rules.
  assert.equal(checkpointFit(130, CPU, false), null);
  const cuda = { available: true, backend: "cuda", budgetKnown: true, memoryTotalGb: 80 };
  assert.equal(checkpointFit(130, cuda, true), "exceeds");
  assert.equal(checkpointFit(20, cuda, true), "fits");
  assert.equal(checkpointFit(130, { ...cuda, available: false, backend: "mlx" }, true), null);
});

test("with no GPU a GGUF that fits in RAM keeps its warning but is not dimmed", () => {
  // The verdict still reaches the row, so the RAM fallback mark shows.
  assert.doesNotMatch(PICKERS, /fit === "ram" && budget\.memoryTotalGb <= 0/);
  assert.match(
    PICKERS,
    /const dimmed = exceeds && !\(vramStatus === "ram" && !\(gpuGb && gpuGb > 0\)\);/,
  );
});

test("a shared checkpoint is judged against the live budget including zero", () => {
  const apu = { ...CPU, available: true, backend: "rocm", memoryTotalGb: 112, unifiedLoadBudgetGb: 12 };
  assert.equal(checkpointFit(13, apu, true), "exceeds");
  assert.equal(checkpointFit(11, apu, true), "tight");
  assert.equal(checkpointFit(1, { ...apu, unifiedLoadBudgetGb: 0 }, true), "exceeds");
});

test("shared picker warnings never promise that offloading will work", async () => {
  const { pickerFitVerdict } = await import("../src/features/model-picker/components/model-selector/fit-verdict.ts");
  for (const status of ["marginal", "partial", "oom"] as const) {
    const verdict = pickerFitVerdict(status, 0);
    assert.ok(verdict);
    assert.doesNotMatch(verdict.hintKey, /offloadsHint|overBudgetHint/);
  }
  assert.equal(pickerFitVerdict("oom", null)?.hintKey, "composerModelPicker.fit.offloadsHint");
});

test("a host-based estimate alone cannot establish GPU fit on capped ROCm", async () => {
  const { pickerFitVerdict } = await import("../src/features/model-picker/components/model-selector/fit-verdict.ts");
  for (const status of ["oom", "exceeds", "partial", "marginal", "tight"] as const) {
    const verdict = pickerFitVerdict(status, 10.25, true);
    assert.equal(verdict?.labelKey, "picker.fitUncertain");
    assert.equal(verdict?.hintKey, "picker.hostEstimateHint");
  }
  assert.equal(pickerFitVerdict("oom", 10.25)?.hintKey, "modelConfigPage.memoryEstimate.advisory.sharedExceeds");
});
