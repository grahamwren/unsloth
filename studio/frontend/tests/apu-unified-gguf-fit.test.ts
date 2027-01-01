// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Non-Apple shared pools: a quant that only fits by eating the OS reserve reads `marginal` (#13947).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { classifyGgufFit } from "../src/lib/gguf-fit.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const GiB = 1024 ** 3;

let snapshot: unknown = null;
const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [
        typeof initial === "function" ? initial() : initial,
        () => {},
      ],
      useEffect: () => {},
      useMemo: (read: () => unknown) => read(),
    },
    "./use-system": { getCachedSystemInfo: () => snapshot },
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

const bytesRequiring = (requiredGb: number) => ((requiredGb - 1) / 1.15) * GiB;

type Gpu = ReturnType<typeof hooks.useInferenceGpuInfo>;

function inferenceOn(
  gpu: Record<string, unknown>,
  { totalGb = 125, availableGb = 118, deviceBackend = "rocm" } = {},
): Gpu {
  snapshot = {
    status: "ready",
    device_backend: deviceBackend,
    gpu,
    inference_gpu: gpu,
    memory: { total_gb: totalGb, available_gb: availableGb },
  };
  return hooks.useInferenceGpuInfo();
}

function strixHaloRocm(opts?: Parameters<typeof inferenceOn>[1]) {
  return inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          index_kind: "physical",
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 120,
        },
      ],
    },
    opts,
  );
}

function strixHaloVulkan() {
  return inferenceOn({
    available: true,
    backend: "vulkan",
    index_kind: "vulkan",
    devices: [
      {
        index: 0,
        index_kind: "vulkan",
        name: "AMD Radeon 8060S (RADV GFX1151)",
        memory_total_gb: 117,
        vram_free_gb: 117,
        shared_memory: true,
      },
    ],
  });
}

function fitOn(gpu: Gpu, requiredGb: number, ceiling = false) {
  return classifyGgufFit(bytesRequiring(requiredGb), {
    gpuGb: gpu.memoryTotalGb,
    systemRamGb: gpu.systemRamAvailableGb,
    gpuCount: gpu.deviceCount,
    unifiedLoadBudgetGb: ceiling
      ? gpu.unifiedLoadCeilingGb
      : gpu.unifiedLoadBudgetGb,
  });
}

test("a ROCm Strix Halo pool keeps max(2 GiB, 20%) for the OS", () => {
  const gpu = strixHaloRocm();
  assert.equal(gpu.memoryTotalGb, 120);
  assert.equal(gpu.unifiedLoadBudgetGb, 94);
  assert.equal(gpu.unifiedLoadCeilingGb, 94);
  assert.equal(fitOn(gpu, 80), "fits");
  assert.equal(fitOn(gpu, 110), "marginal");
  assert.notEqual(fitOn(gpu, 130), "fits");
  assert.notEqual(fitOn(gpu, 130), "marginal");
});

test("the 8060S pod keeps physical GTT telemetry but prices GGUF loads within its 16 GiB limit", async () => {
  const { chatGgufFit, loadScopedGpu } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  for (const [availableGb, vramFreeGb, expected] of [
    [15.25, 108.66, 12],
    [13.63, 67, 10.25],
    [9.01, 103.57, 5.75],
    [3, 103.57, 0],
    [0, 103.57, 0],
    [NaN, 103.57, 0],
  ]) {
    const gpu = inferenceOn({
      available: true,
      backend: "rocm",
      devices: [{
        index: 0, name: "AMD Radeon 8060S Graphics", memory_total_gb: 112,
        vram_free_gb: vramFreeGb, shared_memory: true, unified_memory: true,
        shared_memory_host_backed_gb: 112,
      }],
    }, { totalGb: 16, availableGb });
    assert.equal(gpu.memoryTotalGb, 112);
    assert.equal(gpu.systemRamAvailableGb, 0);
    assert.equal(gpu.unifiedLoadBudgetGb, expected);
    assert.equal(gpu.unifiedLoadCeilingGb, expected);
    const picker = loadScopedGpu(gpu, false);
    assert.equal(picker.memoryTotalGb, 16);
    for (const loadFreesResident of [false, true]) {
      for (const [size, verdict] of [
        [2, expected > 0 ? "fits" : "marginal"],
        [8, expected >= 10.2 ? "fits" : "marginal"],
        [18, "oom"],
      ] as const) {
        assert.equal(
          chatGgufFit(size * GiB, gpu, { loadFreesResident }),
          verdict === "fits" ? null : verdict,
        );
        assert.equal(fitOn(picker, size * 1.15 + 1, loadFreesResident), verdict);
      }
    }
  }
});

test("the Vulkan iGPU row the reporter loads through gets the same reserve", () => {
  const gpu = strixHaloVulkan();
  assert.equal(gpu.unifiedLoadBudgetGb, 94.5);
  assert.equal(fitOn(gpu, 80), "fits");
  assert.equal(fitOn(gpu, 110), "marginal");
});

test("a GTT pool capped below RAM leaves the OS its room outside the pool", () => {
  // min(100.5, 0.5 + 120 free - 20.1) = 100.4, not 100.5 - 20.
  const gpu = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 100.5,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 100,
        },
      ],
    },
    { totalGb: 125, availableGb: 120 },
  );
  assert.equal(gpu.unifiedLoadBudgetGb, 100.25);
  assert.equal(fitOn(gpu, 90), "fits");
});

test("free memory held elsewhere narrows the budget, and an unload is never credited", () => {
  const gpu = strixHaloRocm({ availableGb: 18 });
  assert.equal(gpu.unifiedLoadBudgetGb, 0);
  assert.equal(gpu.unifiedLoadCeilingGb, 0);
  assert.equal(fitOn(gpu, 50, true), "marginal");

  const withUsed = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          visible_ordinal: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 120,
          vram_used_gb: 60,
        },
      ],
    },
    { availableGb: 18 },
  );
  assert.equal(withUsed.unifiedLoadCeilingGb, 0);
});

test("a Linux APU with a BIOS carve-out still keeps the OS reserve", () => {
  const small = inferenceOn({
    available: true,
    backend: "rocm",
    devices: [
      {
        index: 0,
        name: "AMD Radeon 8060S",
        memory_total_gb: 120,
        unified_memory: true,
        shared_memory: true,
        shared_memory_host_backed_gb: 119.5,
      },
    ],
  });
  assert.equal(small.unifiedLoadBudgetGb, 94.5);
  assert.equal(fitOn(small, 110), "marginal");

  const large = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 56,
        },
      ],
    },
    { totalGb: 61, availableGb: 50 },
  );
  assert.equal(large.unifiedLoadBudgetGb, 90);
});

test("small pools keep at least 2 GiB", () => {
  const gpu = inferenceOn(
    {
      available: true,
      backend: "vulkan",
      devices: [
        { index: 0, name: "Intel UHD", memory_total_gb: 6, shared_memory: true },
      ],
    },
    { totalGb: 8, availableGb: 7, deviceBackend: "cpu" },
  );
  assert.equal(gpu.unifiedLoadBudgetGb, 5);
});

test("a carve-out (dedicated) APU, a discrete card and a mixed host stay null", () => {
  const carveOut = inferenceOn({
    available: true,
    backend: "rocm",
    devices: [
      {
        index: 0,
        name: "AMD Radeon 8060S",
        memory_total_gb: 96,
        unified_memory: true,
        shared_memory_host_backed_gb: 0,
      },
    ],
  });
  assert.equal(carveOut.unifiedLoadBudgetGb, null);
  assert.equal(carveOut.unifiedLoadCeilingGb, null);

  const discrete = inferenceOn(
    {
      available: true,
      backend: "cuda",
      devices: [{ index: 0, name: "RTX 4090", memory_total_gb: 24 }],
    },
    { deviceBackend: "cuda" },
  );
  assert.equal(discrete.unifiedLoadBudgetGb, null);
  assert.equal(fitOn(discrete, 23), "fits");

  const mixed = inferenceOn({
    available: true,
    backend: "vulkan",
    devices: [
      { index: 0, name: "RX 7900 XTX", memory_total_gb: 24 },
      { index: 1, name: "AMD Radeon 780M", memory_total_gb: 30, shared_memory: true },
    ],
  });
  assert.equal(mixed.unifiedLoadBudgetGb, null);
});

test("the tight-fit hint no longer names a Mac", () => {
  const en = readFileSync(
    new URL("../src/i18n/locales/en.ts", import.meta.url),
    "utf8",
  );
  const hint = en.match(/unifiedTightFitHint:\s*"([^"]*)"/)?.[1];
  assert.ok(hint);
  assert.doesNotMatch(hint, /\bMac\b/);
});

test("the chat header and quant picker can spill beyond a capped ROCm heap without counting GTT twice", async () => {
  const { chatGgufFit } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  const gpu = inferenceOn({
    available: true,
    backend: "rocm",
    devices: [{
      index: 0, name: "AMD Radeon 8060S", memory_total_gb: 64,
      shared_memory: true, unified_memory: true, shared_memory_host_backed_gb: 32,
    }],
  }, { totalGb: 95, availableGb: 72 });
  assert.equal(gpu.systemRamAvailableGb, 40);
  for (const loadFreesResident of [false, true]) {
    for (const [need, verdict] of [[76, "partial"], [96, "oom"]] as const) {
      assert.equal(fitOn(gpu, need, loadFreesResident), verdict);
      assert.equal(chatGgufFit(bytesRequiring(need), gpu, { loadFreesResident }), verdict);
    }
  }
});

test("the optional chat memory bar can use a verified 96 GiB VRAM heap, never a GTT window", async () => {
  const modelMemory = await import("../src/lib/model-memory.ts");
  const hooksForBar = loadWithStubs<typeof import("../src/hooks/use-model-memory.ts")>(
    new URL("../src/hooks/use-model-memory.ts", import.meta.url),
    {
      react: {
        useState: () => [null, () => {}],
        useMemo: (read: () => unknown) => read(),
        useEffect: () => {},
        useSyncExternalStore: () => 0,
      },
      "./use-gpu-info": hooks,
      "@/features/chat/api/chat-api": {},
      "@/features/chat/lib/gpu-placement": { plannedGpuMemoryMode: () => "auto" },
      "@/features/chat/stores/chat-runtime-keys": {},
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: Object.assign(() => true, { getState: () => ({}) }),
        readPersistedSpeculativeType: () => undefined,
      },
      "@/features/hub/lib/model-identity": {
        normalizeModelIdentity: String,
        normalizeGgufVariantIdentity: String,
      },
      "@/features/model-picker/model-config/per-model-config": { listPerModelConfigs: () => [] },
      "@/features/settings/api/vram-budget": {},
      "@/lib/model-memory": modelMemory,
    },
  );
  const gpu = inferenceOn({
    available: true, backend: "rocm", devices: [{
      index: 0, name: "AMD Radeon 8060S", memory_total_gb: 96,
      unified_memory: true, shared_memory: false, shared_memory_host_backed_gb: 0,
      vram_free_gb: 96 - 48_780_070_912 / GiB,
    }],
  }, { totalGb: 32_626_808 / 1024 ** 2, availableGb: 18_319_112 / 1024 ** 2 });
  const bar = (size: number) => hooksForBar.useModelMemory(
    { repoId: "example/test-GGUF", quant: "Q4_K_M", sizeBytes: size * GiB },
    gpu.memoryTotalGb,
  );
  assert.equal(bar(38).status, "fits");
  assert.equal(bar(98).status, "model-exceeds");
  assert.equal(fitOn(gpu, 100), "partial");
  assert.equal(fitOn(gpu, 120), "oom");
  strixHaloRocm();
  assert.equal(bar(38).status, "unknown");
});

test("Fits on device excludes shared loads above the live budget even below the host limit", async () => {
  const { hfModelFitsDevice } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  const gpu = { memoryTotalGb: 16, systemRamAvailableGb: 0, unifiedLoadBudgetGb: 12 };
  const gguf = { id: "example/model-GGUF", isGguf: true, estimatedSizeBytes: 10 * GiB };
  assert.equal(hfModelFitsDevice(gguf, gpu), false);
  assert.equal(hfModelFitsDevice({ ...gguf, estimatedSizeBytes: 8 * GiB }, gpu), true);
  assert.equal(hfModelFitsDevice(gguf, { ...gpu, unifiedLoadBudgetGb: 0 }), false);
  assert.equal(hfModelFitsDevice({ id: "example/model", totalParams: 13e9 }, gpu,
    { hostPooledMemory: true }), false);
});

test("the shared filter also honors a lower saved GPU budget", async () => {
  const { hfModelFitsDevice } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  const row = { id: "example/model-GGUF", isGguf: true, estimatedSizeBytes: bytesRequiring(14) };
  const gpu = { memoryTotalGb: 16, systemRamAvailableGb: 0, unifiedLoadBudgetGb: 15 };
  assert.equal(hfModelFitsDevice(row, gpu, { budgetFraction: 0.8 }), false);
  assert.equal(hfModelFitsDevice(row, gpu, { budgetFraction: 0.97 }), true);
});

test("Hub checkpoint estimates track shared memory pressure and stay silent before probing", async () => {
  const { useHubModelVram } = loadWithStubs<typeof import("../src/features/hub/hooks/use-hub-model-vram.ts")>(
    new URL("../src/features/hub/hooks/use-hub-model-vram.ts", import.meta.url),
    {
      react: { useMemo: (read: () => unknown) => read() },
      "@/lib/vram": await import("../src/lib/vram.ts"),
    },
  );
  const model = { totalParams: 13e9, isGguf: false } as Parameters<typeof useHubModelVram>[0];
  const gpu = strixHaloRocm({ totalGb: 16, availableGb: 15.25 });
  assert.deepEqual(useHubModelVram(model, gpu).vramInfo, {
    est: 13.1, status: "exceeds", sharedBudgetGb: 12, hostEstimate: true,
  });
  assert.equal(useHubModelVram(model, strixHaloRocm()).vramInfo?.status, "fits");
  assert.equal(useHubModelVram(model, { ...gpu, available: false, budgetKnown: false }).vramInfo, null);
});

test("media scoped loads respect the host ceiling even with a large GTT window", async () => {
  const { hfModelFitsDevice, loadScopedGpu } = await import("../src/features/model-picker/components/model-selector/recommended-fit.ts");
  const gpu = loadScopedGpu(strixHaloRocm({ totalGb: 16, availableGb: 15.25 }), true);
  assert.equal(gpu.memoryTotalGb, 16);
  for (const size of [20, 40]) {
    assert.equal(hfModelFitsDevice({ id: "media/test-GGUF", isGguf: true, estimatedSizeBytes: size * GiB }, gpu,
      { mediaLoad: true, hostPooledMemory: true }), false);
  }
});
