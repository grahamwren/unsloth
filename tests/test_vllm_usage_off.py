# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The vLLM engines Unsloth starts do not report usage, and the caller's own environment is left as it was."""

import ast
import contextlib
import importlib.util
import os
import pathlib

import pytest

_UNSLOTH = pathlib.Path(__file__).resolve().parents[1] / "unsloth"
_NAME = "VLLM_NO_USAGE_STATS"

# By path: `import unsloth` needs a GPU.
_spec = importlib.util.spec_from_file_location("_vllm_usage", _UNSLOTH / "_vllm_usage.py")
usage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usage)


@pytest.mark.parametrize("before", [None, ""])
def test_off_only_while_the_engine_is_built(monkeypatch, before):
    monkeypatch.delenv(_NAME, raising = False)
    if before is not None:
        monkeypatch.setenv(_NAME, before)
    with pytest.raises(RuntimeError):
        with usage.vllm_usage_stats_off():
            assert os.environ[_NAME] == "1"
            raise RuntimeError("the engine failed to start")
    assert os.environ.get(_NAME) == before


def test_overlapping_engine_builds_restore_only_after_last_exit(monkeypatch):
    monkeypatch.delenv(_NAME, raising = False)
    with contextlib.ExitStack() as first, contextlib.ExitStack() as second:
        first.enter_context(usage.vllm_usage_stats_off())
        second.enter_context(usage.vllm_usage_stats_off())
        first.close()
        assert os.environ.get(_NAME) == "1"
    assert _NAME not in os.environ


@pytest.mark.parametrize("chosen", ["0", "1"])
def test_an_explicit_choice_is_kept(monkeypatch, chosen):
    monkeypatch.setenv(_NAME, chosen)
    with usage.vllm_usage_stats_off():
        assert os.environ[_NAME] == chosen
    assert usage.vllm_server_env()[_NAME] == chosen


def test_the_server_env_is_a_copy(monkeypatch):
    monkeypatch.delenv(_NAME, raising = False)
    env = usage.vllm_server_env()
    assert env[_NAME] == "1" and env["PATH"] == os.environ["PATH"]
    assert _NAME not in os.environ


@pytest.mark.parametrize("path", ["models/llama.py", "models/vision.py"])
def test_every_load_vllm_call_is_covered(path):
    tree = ast.parse((_UNSLOTH / path).read_text(encoding = "utf-8"))

    def calls(node):
        return [
            n.lineno
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "load_vllm"
        ]

    covered = [
        line
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(ast.unparse(item.context_expr) == "vllm_usage_stats_off()" for item in node.items)
        for line in calls(node)
    ]
    assert covered and covered == calls(tree)


def test_the_synthetic_data_server_gets_the_env():
    tree = ast.parse((_UNSLOTH / "dataprep/synthetic.py").read_text(encoding = "utf-8"))
    launches = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.Popen"
    ]
    assert len(launches) == 1
    assert {k.arg: ast.unparse(k.value) for k in launches[0].keywords}["env"] == "vllm_server_env()"
