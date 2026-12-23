// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuInfo } from "@/hooks/use-gpu-info";

function memory(gib: number): string {
  return gib > 0 && gib < 1
    ? `${Math.round(gib * 1024)} MiB`
    : `${Number(gib.toFixed(2))} GiB`;
}

/** The server reports the footprint directly. Weights and mapped tables overlap it. */
export function reportedGpuResidencyGb(status: {
  resident_on_gpu?: boolean | null;
  resident_mib?: number | null;
}): number | undefined {
  const mib = status.resident_mib;
  return status.resident_on_gpu === true &&
    mib != null &&
    Number.isFinite(mib) &&
    mib > 0
    ? mib / 1024
    : undefined;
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
  ggufLimitGb?: number,
  replacesResident = false,
  residentGb?: number,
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
  const budget = ggufLimitGb ?? gpu.unifiedLoadBudgetGb;
  if (gpu.unifiedHostLimitGb != null) {
    const details = [
      residentGb != null &&
        `Studio reports ${memory(residentGb)} resident on the GPU for the active model.`,
      `The GPU reports a ${memory(shared)} shared memory ceiling. Free GPU memory may be lower.`,
      `The container RAM limit is ${memory(gpu.unifiedHostLimitGb)}.`,
      gpu.systemRamAvailableKnown &&
        `${memory(gpu.systemRamAvailableHostGb)} of RAM is available.`,
      budget != null &&
        `The fit filter uses a conservative ${memory(budget)} estimate based on host RAM and the system reserve.`,
      ggufLimitGb != null &&
        gpu.unifiedLoadBudgetGb != null &&
        ggufLimitGb < gpu.unifiedLoadBudgetGb &&
        `The GGUF budget setting and reserve reduce the estimate from ${memory(gpu.unifiedLoadBudgetGb)}.`,
      "GPU allocations can exceed the container RAM limit. Actual fit depends on the driver and workload.",
    ]
      .filter(Boolean)
      .join(" ");
    if (residentGb != null)
      return {
        value: memory(residentGb),
        label: "active model on GPU",
        details,
      };
    return budget == null
      ? { value: memory(shared), label: "shared ceiling", details }
      : { value: memory(budget), label: "host estimate", details };
  }
  const details = [
    `The GPU reports a shared memory ceiling of ${memory(shared)}. This memory comes from system RAM.`,
    dedicated > 0 &&
      (budget == null
        ? `Dedicated VRAM is ${memory(dedicated)}.`
        : `The GPU also has ${memory(dedicated)} of reserved memory.`),
    replacesResident &&
      "The estimate includes memory released when Studio unloads the current model.",
    gpu.systemRamAvailableKnown &&
      `${memory(gpu.systemRamAvailableHostGb)} of RAM is currently available.`,
    ggufLimitGb != null &&
      gpu.unifiedLoadBudgetGb != null &&
      ggufLimitGb < gpu.unifiedLoadBudgetGb &&
      `The GPU budget setting and reserve leave ${memory(ggufLimitGb)} for GGUF weights and runtime overhead out of ${memory(gpu.unifiedLoadBudgetGb)} of usable shared memory.`,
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
