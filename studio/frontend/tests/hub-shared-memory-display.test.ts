// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

import { hubGpuMemory } from "../src/features/hub/lib/gpu-memory.ts";

const hubPage = readSrc("features/hub/hub-page.tsx");
const apu = {
  available: true,
  dedicatedMemoryTotalGb: 0,
  memorySharedGb: 112,
  unifiedHostLimitGb: 16,
  unifiedLoadBudgetGb: 12,
  systemRamAvailableHostGb: 15.25,
  systemRamAvailableKnown: true,
};

test("the Hub labels a capped host estimate separately from GPU capacity", () => {
  const { value, label, details } = hubGpuMemory(apu);
  assert.equal(value, "12 GiB");
  assert.equal(label, "host estimate");
  assert.match(details, /112 GiB/);
  assert.match(details, /16 GiB/);
  assert.match(details, /15.25 GiB/);
  assert.doesNotMatch(details, /0 GiB VRAM|\+/);
});

test("only a measured reservation is labeled, with sub-GiB precision", () => {
  const measured = hubGpuMemory({
    ...apu,
    dedicatedMemoryTotalGb: 0.5,
    unifiedHostLimitGb: undefined,
  });
  assert.match(measured.details, /512 MiB/);
  assert.equal(hubGpuMemory({ ...apu, unifiedLoadBudgetGb: 0 }).value, "0 GiB");
  assert.equal(
    hubGpuMemory({ ...apu, unifiedLoadBudgetGb: null }).value,
    "112 GiB",
  );
  assert.equal(
    hubGpuMemory({ ...apu, memorySharedGb: 0, dedicatedMemoryTotalGb: 24 })
      .label,
    "VRAM",
  );
  assert.equal(hubGpuMemory({ ...apu, available: false }).value, "Unavailable");
});

test("the Hub GPU chip falls back to the GGUF inventory when training sees no GPU", () => {
  assert.match(
    hubPage,
    /const headerGpu = gpu\.available \? gpu : inferenceGpu;/,
  );
});

test("only a GGUF selection shows its binding reserve alongside the shared budget", async () => {
  const { sharedGgufLimitGb } = await import("../src/lib/gguf-fit.ts");
  const budget = sharedGgufLimitGb({
    gpuGb: 16,
    unifiedLoadBudgetGb: 12,
    budgetFraction: 0.5,
  });
  assert.equal(budget, 8);
  const gguf = hubGpuMemory(apu, budget);
  assert.equal(gguf.value, "8 GiB");
  assert.match(gguf.details, /12 GiB/);
  assert.match(gguf.details, /reserve/);
  assert.equal(hubGpuMemory(apu).value, "12 GiB");
  assert.equal(
    sharedGgufLimitGb({
      gpuGb: 32,
      unifiedLoadBudgetGb: 32,
      budgetFraction: 1,
    }),
    31.5,
  );
});

test("8060S residency is independent of the conservative container estimate", async () => {
  const { reportedGpuResidencyGb } = await import(
    "../src/features/hub/lib/gpu-memory.ts"
  );
  const status = {
    resident_on_gpu: true,
    resident_mib: 44807,
    gpu_weights_mib: 36488,
    host_weights_mib: 40033.4,
    disk_table_mib: 39063,
  };
  const resident = reportedGpuResidencyGb(status);
  assert.equal(resident, 44807 / 1024);
  const device = {
    ...apu,
    systemRamAvailableHostGb: 13.63,
    unifiedLoadBudgetGb: 10.25,
  };
  const header = hubGpuMemory(device, undefined, false, resident);
  assert.equal(header.value, "43.76 GiB");
  assert.match(header.label, /model.*GPU/i);
  assert.match(header.details, /112 GiB/);
  assert.match(header.details, /16 GiB/);
  assert.match(header.details, /13.63 GiB/);
  assert.match(header.details, /10.25 GiB/);
  assert.match(header.details, /conservative/i);
  assert.equal(
    reportedGpuResidencyGb({ ...status, resident_on_gpu: false }),
    undefined,
  );
  assert.equal(reportedGpuResidencyGb({ resident_mib: 44807 }), undefined);
  assert.equal(
    reportedGpuResidencyGb({ ...status, resident_mib: NaN }),
    undefined,
  );
});
