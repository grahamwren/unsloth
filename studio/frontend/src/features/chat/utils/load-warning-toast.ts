// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export const LOAD_WARNING_TOAST_ID = "model-load-warning";

// Older servers send the preflight estimate even on /status. Newer ones
// report measured placement. Both can append unrelated, actionable notices.
// Consume only known leading clauses and keep the original API text intact.
const apuEstimate =
  /^Loading this model on your unified-memory APU may need about \d+ GB of system RAM\. About \d+ GB is available\. The OS may stop the load if it runs out of memory\. Loading anyway\. If it does not complete, use a smaller or more quantized GGUF, or free memory\./;
const weights = /^Loaded \d+\.\d GiB of model weights\./;
const tables =
  /^(?:On your unified-memory APU, )?\d+\.\d GiB of lookup tables are read on demand\. Cached rows, KV cache and compute buffers (?:also use memory|use additional memory)\./;
const pressure =
  /^Host RAM looked tight before loading\. Longer requests may increase memory pressure\./;
const autoMapping =
  /^Unsloth turned on memory mapping, which llama\.cpp leaves off by default on this integrated GPU\./;
const lockOverride =
  /^Keep model in memory is on, but locking a model this large into RAM would make the OS stop the load, so Unsloth loaded it memory-mapped without the lock\./;

function popupText(message: string): string {
  const afterEstimate = message.replace(apuEstimate, "").trimStart();
  const afterWeights = afterEstimate.replace(weights, "").trimStart();
  const afterPressure = afterWeights.replace(pressure, "").trimStart();
  const afterTables = afterPressure.replace(tables, "").trimStart();
  if (!apuEstimate.test(message) && !tables.test(afterPressure)) return message;
  return afterTables
    .replace(pressure, "")
    .trimStart()
    .replace(autoMapping, "")
    .trimStart()
    .replace(lockOverride, "")
    .trimStart();
}

export function showLoadWarning(
  warning: string | null | undefined,
  title = "Model loaded with a warning",
): void {
  const description = warning && popupText(warning);
  if (!description) {
    toast.dismiss(LOAD_WARNING_TOAST_ID);
    return;
  }
  toast.warning(title, {
    id: LOAD_WARNING_TOAST_ID,
    description,
    duration: 12000,
    closeButton: true,
  });
}
