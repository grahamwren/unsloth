// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { useOwnerSessionMark } from "@/features/auth/account-session";
import {
  isDecisionDownload,
  useNpuCatalogStore,
} from "@/features/npu/npu-catalog-store";
import { decisionRuntimeLabel } from "@/features/settings/lib/decision-model-labels";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useInventoryVersion } from "../stores/inventory-events";
import {
  decisionDetails,
  failedCatalog,
  type DecisionInventory,
  type DecisionVariant,
} from "../lib/decision-variants";

const EMPTY: DecisionInventory = { session: null, rows: [], failed: false };

export function useDecisionCatalog(models: boolean, tab: string) {
  const session = useOwnerSessionMark();
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  const settingsOpen = useSettingsDialogStore((s) => s.open);
  const pulling = useNpuCatalogStore((s) =>
    Object.keys(s.progress).some(isDecisionDownload),
  );
  const inventoryVersion = useInventoryVersion();
  const [inventory, setInventory] = useState(EMPTY);
  useEffect(() => {
    if (!session || !models) {
      setInventory(EMPTY);
      return;
    }
    if (settingsOpen) return;
    const controller = new AbortController();
    const { signal } = controller;
    const fail = (status?: number) => {
      if (!signal.aborted)
        setInventory((prev) => failedCatalog(prev, session, status));
    };
    void authFetch("/api/settings/systemone/catalog", { signal })
      .then(async (res) => {
        if (!res.ok) return fail(res.status);
        const rows = await res.json();
        if (!Array.isArray(rows)) return fail();
        if (!signal.aborted) setInventory({ session, rows, failed: false });
      })
      .catch(() => fail());
    return () => controller.abort();
  }, [session, models, tab, settingsOpen, pulling, inventoryVersion, attempt]);
  const current =
    models && session && inventory.session === session ? inventory : EMPTY;
  return { rows: current.rows, failed: current.failed, retry };
}

export function DecisionCatalog({
  rows,
  showAll,
}: {
  rows: DecisionVariant[];
  showAll: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const limit = 3;
  const ordered = [...rows].sort((a, b) => Number(b.cached) - Number(a.cached));
  return (
    <section aria-label="Decision models" className="mt-3 flex flex-col gap-1">
      <div className="flex items-center justify-between px-3 text-ui-13 font-medium">
        Decision models ({rows.length})
        {!showAll && rows.length > limit && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setExpanded(!expanded)}
            aria-expanded={expanded}
          >
            {expanded ? "Show fewer" : "Show all"}
          </Button>
        )}
      </div>
      {(showAll || expanded ? ordered : ordered.slice(0, limit)).map((row) => {
        const runtime = decisionRuntimeLabel(row.backend);
        const name = row.label ?? row.name;
        return (
          <div
            key={row.name + "/" + row.backend}
            className="catalog-row flex items-center gap-3 rounded-md px-3 py-2"
          >
            <div className="min-w-0 flex-1">
              <div className="text-ui-13 font-medium">{name}</div>
              <div className="text-ui-12 text-muted-foreground">
                {decisionDetails(row)}
              </div>
            </div>
            <Button
              size="sm"
              variant="outline"
              aria-label={`Configure ${name} with ${runtime}`}
              onClick={() =>
                useSettingsDialogStore.getState().openDialog("api-keys", {
                  scrollTarget: "api-keys-decision-api",
                  decisionVariant: {
                    model: row.name,
                    backend: row.backend,
                    available: row.available,
                  },
                })
              }
            >
              Configure
            </Button>
          </div>
        );
      })}
    </section>
  );
}
