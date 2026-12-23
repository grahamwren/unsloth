// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuInfo } from "@/hooks/use-gpu-info";

function memory(gib: number): string {
  return gib > 0 && gib < 1
    ? `${Math.round(gib * 1024)} MiB`
    : `${Number(gib.toFixed(2))} GiB`;
}

export function hubGpuMemory(
  gpu: Pick<
    GpuInfo,
    | "available"
    | "dedicatedMemoryTotalGb"
    | "memorySharedGb"
    | "unifiedHostLimitGb"
    | "unifiedLoadBudgetGb"
    | "systemRamAvailableHostGb"
    | "systemRamAvailableKnown"
  >,
) {
  const dedicated = gpu.dedicatedMemoryTotalGb;
  const shared = gpu.memorySharedGb;
  if (!gpu.available || !(shared > 0)) {
    return {
      value: gpu.available && dedicated > 0 ? memory(dedicated) : "Unavailable",
      label: "VRAM",
      details: "",
    };
  }
  const budget = gpu.unifiedLoadBudgetGb;
  const details = [
    `The GPU reports a shared memory ceiling of ${memory(shared)}. This memory comes from system RAM.`,
    dedicated > 0 &&
      (budget == null
        ? `Dedicated VRAM is ${memory(dedicated)}.`
        : `The GPU also has ${memory(dedicated)} of reserved memory.`),
    gpu.unifiedHostLimitGb != null &&
      `Studio is limited to ${memory(gpu.unifiedHostLimitGb)} of RAM. A container limit can be lower than physical RAM.`,
    gpu.systemRamAvailableKnown &&
      `${memory(gpu.systemRamAvailableHostGb)} of RAM is currently available.`,
    budget != null &&
      "The model budget leaves room for the system and changes with memory use.",
  ]
    .filter(Boolean)
    .join(" ");
  if (budget != null)
    return { value: memory(budget), label: "Studio budget", details };
  return {
    value:
      dedicated > 0
        ? `${memory(dedicated)} VRAM · ${memory(shared)}`
        : memory(shared),
    label: "shared",
    details,
  };
}
