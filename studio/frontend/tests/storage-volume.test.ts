// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";

test("small caches keep their actual width and zero bytes have no slice", () => {
  const { StorageBar } = loadWithStubs<{
    StorageBar: (props: unknown) => StubElement;
  }>(
    new URL(
      "../src/features/settings/components/storage-overview.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      "@/components/ui/tooltip": {},
      "@/lib/utils": { cn: (...args: string[]) => args.join(" ") },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
    },
  );
  const tree = StorageBar({
    totalBytes: 1e12,
    segments: [
      { key: "cache", bytes: 3e6 },
      { key: "models", bytes: 0 },
    ],
  });
  const [bar] = tree.props.children as StubElement[];
  const [cache, models] = bar.props.children as StubElement[];
  assert.equal(models, null);
  assert.doesNotMatch(String(cache.props.className), /min-w-1/);
  assert.deepEqual(cache.props.style, { width: `${(3e6 / 1e12) * 100}%` });
});

test("the breakdown preserves free space even when an inventory is stale", () => {
  const { volumeBreakdown } = loadWithStubs<{
    volumeBreakdown: (volume: unknown) => unknown;
  }>(
    new URL(
      "../src/features/settings/components/storage-overview.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      "@/components/ui/tooltip": {},
      "@/lib/utils": {},
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
    },
  );
  const volume = {
    totalBytes: 1000,
    freeBytes: 400,
    modelBytes: 500,
    cacheBytes: 3,
  };
  assert.deepEqual(volumeBreakdown(volume), {
    models: 500,
    caches: 3,
    other: 97,
    free: 400,
  });
  assert.deepEqual(volumeBreakdown({ ...volume, freeBytes: 800 }), {
    models: 200,
    caches: 0,
    other: 0,
    free: 800,
  });
  assert.equal(volumeBreakdown({ ...volume, freeBytes: null }), null);
});
