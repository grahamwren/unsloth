// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  compactHaystackHasTerms,
  compactSearchHaystack,
  compactSearchTerms,
} from "../../../lib/search-match.ts";
import type { NpuModel } from "../../npu/api";
import { decisionRuntimeLabel } from "../../settings/lib/decision-model-labels.ts";
import type { SystemOneBackend } from "../../settings/api/systemone";
import type { FormatFilterValue } from "./format-filters";
import type { HubCapabilityFilter } from "./model-capabilities";

export interface DecisionVariant {
  name: string;
  label: string | null;
  repo: string;
  backend: Exclude<SystemOneBackend, "auto">;
  size_bytes: number;
  cached: boolean;
  available: boolean;
}

const decisionFormats = {
  fastflowlm: "npu",
  "llama.cpp": "gguf",
  pytorch: "checkpoint",
  mlx: "mlx",
} as const;

function decisionDevice(row: DecisionVariant) {
  if (row.backend === "fastflowlm") return "AMD XDNA 2 NPU · Linux";
  if (row.backend === "mlx") return "Apple GPU";
  if (row.backend === "pytorch" && row.name.startsWith("clef"))
    return "NVIDIA / AMD GPU";
  return "CPU / GPU";
}

export function decisionDetails(row: DecisionVariant) {
  return [
    "Decision",
    row.backend === "llama.cpp" && "GGUF",
    row.backend === "pytorch" && "Safetensors",
    decisionRuntimeLabel(row.backend),
    decisionDevice(row),
    `${(row.size_bytes / 1e9).toFixed(2)} GB`,
    row.cached ? "On device" : "Not installed",
    !row.available && "Runtime unavailable",
  ]
    .filter(Boolean)
    .join(" · ");
}

export function decisionRows(
  variants: DecisionVariant[],
  format: FormatFilterValue,
  onDevice: boolean,
  query: string,
  capabilities: readonly HubCapabilityFilter[],
) {
  if (capabilities.length && !capabilities.includes("decision")) return [];
  const terms = compactSearchTerms(query);
  return variants.filter((row) => {
    if (onDevice && !row.cached) return false;
    const kind = decisionFormats[row.backend];
    if (
      format === "recommended"
        ? !row.available
        : format !== "all" && format !== kind
    )
      return false;
    return compactHaystackHasTerms(
      compactSearchHaystack(
        "Decision",
        row.name,
        row.label,
        row.repo,
        row.backend,
        kind,
        decisionDevice(row),
        kind === "checkpoint" ? "Safetensors" : "",
      ),
      terms,
    );
  });
}

export function matchesNpuChat(
  model: Pick<NpuModel, "supports_vision" | "supports_reasoning">,
  picks: readonly HubCapabilityFilter[],
) {
  return (
    picks.length === 0 ||
    (picks.includes("vision") && model.supports_vision) ||
    (picks.includes("reasoning") && model.supports_reasoning) ||
    (picks.includes("text") &&
      !model.supports_vision &&
      !model.supports_reasoning)
  );
}

export interface DecisionInventory {
  session: string | null;
  rows: DecisionVariant[];
  failed: boolean;
}

export function failedCatalog(
  previous: DecisionInventory,
  session: string,
  status?: number,
): DecisionInventory {
  const retain =
    previous.session === session && status !== 401 && status !== 403;
  return { session, rows: retain ? previous.rows : [], failed: true };
}

/** A local section replaces the terminal empty message, never the remote search's controls. */
export function discoverPlaceholder(state: {
  decisionOnly: boolean;
  suppressEmptyState: boolean;
  online: boolean;
  searchError: string | null;
  hasMore: boolean;
  isLoading: boolean;
}) {
  if (!state.decisionOnly) {
    if (!state.online) return "offline";
    if (state.searchError) return "error";
    if (state.hasMore) return "more";
    if (state.isLoading) return "loading";
  }
  return state.suppressEmptyState ? null : "empty";
}
