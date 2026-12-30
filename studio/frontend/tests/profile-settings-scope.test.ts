// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createContext, createElement, useContext, type ReactNode } from "react";
import * as jsx from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

test("Settings and the sidebar share one profile after credential bootstrap", () => {
  // Render the real gate without initializing the application router or starting auth.
  const root = readFileSync(new URL("../src/app/routes/__root.tsx", import.meta.url), "utf8");
  const gate = root.slice(root.indexOf("function CredentialBootstrapGate("), root.indexOf("const CHAT_ONLY_ALLOWED"));
  const { outputText } = ts.transpileModule(gate, {
    fileName: "gate.tsx",
    compilerOptions: { jsx: ts.JsxEmit.React, target: ts.ScriptTarget.ES2022 },
  });
  const Profile = createContext("missing");
  const SettingsDialog = () => "settings:" + useContext(Profile);
  const Sidebar = () => "sidebar:" + useContext(Profile);
  const { SettingsDialogMount } = loadWithStubs(
    new URL("../src/features/settings/settings-dialog-mount.tsx", import.meta.url),
    {
      "react/jsx-runtime": jsx,
      "./settings-dialog": { SettingsDialog },
      "@/components/floating-monitor": { FloatingMonitor: () => null },
    },
  ) as typeof import("../src/features/settings/settings-dialog-mount.tsx");
  let ready = false;
  let providers = 0;
  const Gate = new Function(
    "React", "useState", "useRef", "useEffect", "RouteFallback",
    "SettingsDialogMount", "UsageDialogMount", "TailscaleProfileProvider",
    outputText + "\nreturn CredentialBootstrapGate;",
  )(
    { createElement, Fragment: jsx.Fragment }, () => [ready], () => ({}), () => {},
    () => "loading", SettingsDialogMount, () => null,
    ({ children }: { children: ReactNode }) =>
      createElement(Profile.Provider, { value: String(++providers) }, children),
  );
  const render = (active: boolean) =>
    renderToStaticMarkup(createElement(Gate, { active }, createElement(Sidebar)));
  assert.equal(render(true), "loading");
  assert.equal(providers, 1);
  ready = true;
  assert.equal(render(true), "settings:2sidebar:2");
  assert.equal(providers, 2);
  assert.doesNotMatch(render(false), /settings:|loading/);
  assert.equal(root.match(/<TailscaleProfileProvider>/g)?.length, 1);
});
