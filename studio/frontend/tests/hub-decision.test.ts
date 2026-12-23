// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  decisionDetails,
  matchesNpuChat,
  decisionRows,
  type DecisionVariant,
} from "../src/features/hub/lib/decision-variants.ts";

const npu: DecisionVariant = {
  name: "d1-omni:2b",
  label: "d1 Omni 2B (NPU)",
  backend: "fastflowlm",
  repo: "FastFlowLM/D1-Omni-2B-NPU2",
  size_bytes: 4_084_926_669,
  cached: true,
  available: true,
};
const gguf: DecisionVariant = {
  name: "d1-omni-2b",
  label: "d1 Omni 2B",
  backend: "llama.cpp",
  repo: "LiquidAI/d1-Omni-2B-GGUF",
  size_bytes: 2_172_345_280,
  cached: false,
  available: true,
};

test("Discover and On Device distinguish Omni NPU and GGUF in either cache state", () => {
  for (const cached of [true, false]) {
    const rows = [
      { ...npu, cached },
      { ...gguf, cached: !cached },
    ];
    const installed = cached ? rows[0] : rows[1];
    assert.deepEqual(decisionRows(rows, "all", false, "d1 omni", []), rows);
    assert.deepEqual(decisionRows(rows, "all", true, "", []), [installed]);
    for (const format of ["npu", "gguf"] as const) {
      const variant = format === "npu" ? rows[0] : rows[1];
      assert.deepEqual(decisionRows(rows, format, false, "", ["decision"]), [
        variant,
      ]);
      assert.deepEqual(
        decisionRows(rows, format, true, "", []),
        variant.cached ? [variant] : [],
      );
    }
  }
});

test("Recommended lists supported runtimes and keeps Decision independent of format", () => {
  const torch = { ...gguf, name: "clef", backend: "pytorch" as const };
  const mlx = { ...torch, backend: "mlx" as const };
  const rows = [
    npu,
    gguf,
    torch,
    mlx,
    { ...npu, name: "d1:2b", available: false },
  ];
  assert.deepEqual(
    decisionRows(rows, "recommended", false, "", []),
    rows.slice(0, 4),
  );
  assert.deepEqual(
    decisionRows(rows, "checkpoint", false, "gpu", ["decision"]),
    [torch],
  );
  assert.deepEqual(decisionRows(rows, "mlx", false, "", []), [mlx]);
  assert.deepEqual(decisionRows(rows, "all", false, "GPU", []), [
    gguf,
    torch,
    mlx,
  ]);
  assert.deepEqual(decisionRows(rows, "all", false, "", ["text"]), []);
  assert.deepEqual(decisionRows(rows, "unsloth", false, "", []), []);
});

test("the two Omni cards label their own device, runtime, bytes and installation", () => {
  assert.equal(
    decisionDetails(npu),
    "Decision · FastFlowLM · AMD XDNA 2 NPU · Linux · 4.08 GB · On device",
  );
  assert.equal(
    decisionDetails(gguf),
    "Decision · GGUF · llama.cpp · CPU / GPU · 2.17 GB · Not installed",
  );
});

test("NPU chat rows stay separate when combining Decision with other capabilities", () => {
  const vision = { supports_vision: true, supports_reasoning: false };
  assert.equal(matchesNpuChat(vision, []), true);
  assert.equal(matchesNpuChat(vision, ["decision"]), false);
  assert.equal(matchesNpuChat(vision, ["decision", "vision"]), true);
  assert.equal(matchesNpuChat(vision, ["decision", "text"]), false);
});
