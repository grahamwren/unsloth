// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../../../i18n/en/surfaces.ts";
import type { TranslationKey } from "../../../../i18n/messages.ts";
import type { PickerFitStatus } from "./media-picker-fit";

export interface FitVerdict {
  labelKey: TranslationKey;
  tone: string;
  hintKey: TranslationKey;
}

export const AMBER = "!text-yellow-600 dark:!text-yellow-400";
export const ORANGE = "!text-orange-600 dark:!text-orange-300";

/** Over the VRAM Budget but under the card: `_select_gpus` hands it to --fit every time. */
export const MIGHT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.overBudget",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.overBudgetHint",
};
/** Past the card; llama-server never refuses a GGUF on size, --fit offloads. */
export const OFFLOADS: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  hintKey: "composerModelPicker.fit.offloadsHint",
};
/** checkVramFit's 75-100% band, the only source of `tight`: fits on the card with no --fit. */
export const DEVICE_TIGHT: FitVerdict = {
  labelKey: "composerModelPicker.fit.tightFit",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.tightFitHint",
};
/** A torch load has no --fit: the pipeline goes wholly on the device. */
export const WONT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  // "memory", not "VRAM": this also covers diffusion refusals on a shared pool.
  hintKey: "composerModelPicker.fit.wontFitHint",
};

/** tight/exceeds come only from torch or QLoRA estimates, which never offload. */
export const VRAM_VERDICT: Record<PickerFitStatus, FitVerdict | null> = {
  fits: null,
  offload: {
    labelKey: "composerModelPicker.fit.ramOffloading",
    tone: AMBER,
    hintKey: "composerModelPicker.fit.ramOffloadingHint",
  },
  marginal: MIGHT_FIT,
  tight: DEVICE_TIGHT,
  partial: OFFLOADS,
  ram: null,
  streamed: {
    labelKey: "composerModelPicker.fit.streamed",
    tone: AMBER,
    hintKey: "composerModelPicker.fit.streamedHint",
  },
  oom: OFFLOADS,
  exceeds: WONT_FIT,
};

export function pickerFitVerdict(
  status: PickerFitStatus | null | undefined,
  sharedBudgetGb?: number | null,
  hostEstimate = false,
): FitVerdict | null {
  if (!status) return null;
  if (
    hostEstimate &&
    (status === "oom" ||
      status === "exceeds" ||
      status === "partial" ||
      status === "marginal" ||
      status === "tight")
  ) {
    return {
      labelKey: "picker.fitUncertain",
      hintKey: "picker.hostEstimateHint",
      tone: AMBER,
    };
  }
  if (sharedBudgetGb != null) {
    if (status === "oom") {
      return {
        ...WONT_FIT,
        hintKey: "modelConfigPage.memoryEstimate.advisory.sharedExceeds",
      };
    }
    if (status === "marginal" || status === "partial") {
      return {
        labelKey: "picker.unifiedTightFit",
        tone: AMBER,
        hintKey: "picker.unifiedTightFitHint",
      };
    }
  }
  return VRAM_VERDICT[status];
}

export function isOverBudget(status?: PickerFitStatus | null): boolean {
  return (
    status === "partial" ||
    status === "ram" ||
    status === "oom" ||
    status === "exceeds"
  );
}
