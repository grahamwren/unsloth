// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { cn } from "@/lib/utils";
import { useId, type ReactElement } from "react";

export function Segmented<T extends string | number>({
  legend,
  value,
  options,
  onChange,
}: {
  legend: string;
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (value: T) => void;
}): ReactElement {
  const group = useId();
  return (
    <fieldset className="flex min-w-0">
      <legend className="sr-only">{legend}</legend>
      <div className="hub-tab-toggle inline-flex h-8 items-center rounded-full">
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            aria-pressed={value === option.value}
            onClick={() => onChange(option.value)}
            className={cn(
              "relative inline-flex h-8 items-center rounded-full px-3 text-ui-12 font-medium tabular-nums transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
              value === option.value
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {value === option.value && <SegmentedPill group={group} />}
            <span className="cap-centered">{option.label}</span>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

export function StatTile({
  label,
  value,
  unit,
  hint,
  accent,
}: {
  label: string;
  value: string;
  unit?: string;
  hint?: string;
  accent?: string;
}): ReactElement {
  return (
    <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5 @max-5xl/monitor:px-3 @max-5xl/monitor:py-2">
      <span className="flex items-center gap-1.5 truncate text-ui-12 text-muted-foreground @max-5xl/monitor:text-ui-11">
        {accent && (
          <span
            className="size-1.5 shrink-0 rounded-full"
            style={{ backgroundColor: accent }}
          />
        )}
        {label}
      </span>
      <span className="flex items-baseline gap-1">
        <span
          className={cn(
            "truncate font-heading text-ui-21 @max-5xl/monitor:text-ui-16 font-semibold leading-tight tracking-[-0.02em] tabular-nums",
            value === "–" ? "text-muted-foreground/60" : "text-foreground",
          )}
        >
          {value}
        </span>
        {unit && value !== "–" && (
          <span className="text-ui-12 text-muted-foreground">{unit}</span>
        )}
      </span>
      <span className="min-h-[1lh] truncate text-ui-11 text-muted-foreground @max-5xl/monitor:hidden">
        {hint}
      </span>
    </div>
  );
}
