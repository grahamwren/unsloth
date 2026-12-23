// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();
Object.assign(window, { dispatchEvent: () => true });

const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { loadSystemOneSettings, updateSystemOneSettings } = await import(
  "../src/features/settings/api/systemone.ts"
);

test("revoking the last additional model preserves the default", async (t) => {
  t.after(() => setAuthFetchHandler(null));
  const extra = "d1-omni:2b";
  const model = "d1:2b";
  setAuthFetchHandler((_input, init) => {
    if (init?.method === "PUT") {
      assert.deepEqual(JSON.parse(String(init.body)), {
        enabled_models: [],
        expected_enabled_models: [extra],
        expected_model: model,
      });
    }
    return Response.json({
      model,
      models: [],
      selectable_models: [model, extra],
      enabled_models: init?.method === "PUT" ? [] : [extra],
    });
  });
  const current = await loadSystemOneSettings();
  assert.deepEqual(current.selectableModels, [model, extra]);
  const updated = await updateSystemOneSettings({
    enabledModels: [],
    expectedEnabledModels: current.enabledModels,
    expectedModel: current.model,
  });
  assert.deepEqual(updated.enabledModels, []);
  assert.equal(updated.model, model);
});
