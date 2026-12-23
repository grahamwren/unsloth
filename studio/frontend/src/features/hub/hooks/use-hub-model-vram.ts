// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo } from "react";
import type { GpuInfo } from "@/hooks/use-gpu-info";
import {
  type VramFitStatus,
  checkVramFit,
  estimateLoadingVram,
} from "@/lib/vram";
import type { SelectedModelView } from "../types";

export interface ModelVramInfo {
  est: number;
  sharedBudgetGb?: number;
  status: VramFitStatus;
}

export function useHubModelVram(
  selectedModel: SelectedModelView | null,
  gpu: GpuInfo,
): { vramInfo: ModelVramInfo | null } {
  const vramInfo = useMemo<ModelVramInfo | null>(() => {
    if (!selectedModel || selectedModel.isGguf || !selectedModel.totalParams) {
      return null;
    }
    const est = estimateLoadingVram(selectedModel.totalParams, "qlora");
    if (!gpu.available && !gpu.budgetKnown) return null;
    const sharedBudgetGb =
      gpu.unifiedLoadBudgetGb == null
        ? undefined
        : Math.min(gpu.memoryTotalGb, gpu.unifiedLoadBudgetGb);
    const status = checkVramFit(
      est,
      gpu.available ? (sharedBudgetGb ?? gpu.memoryTotalGb) : 0,
    );
    return { est, status, sharedBudgetGb };
  }, [gpu, selectedModel]);

  return { vramInfo };
}
