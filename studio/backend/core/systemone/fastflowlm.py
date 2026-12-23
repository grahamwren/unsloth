# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decision-only FastFlowLM server. Only the owner download endpoint writes model files."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from packaging.version import InvalidVersion, Version

from core.inference.flm_files import (
    FlmModelFiles,
    download_files,
    read_model_files,
    read_model_repo,
)
from core.inference.flm_host import _free_port
from core.inference.npu_local_models import find_flm_list
from utils.native_path_leases import child_env_without_native_path_secret

from .catalog import CHECKPOINTS, FASTFLOWLM, FLM_MINIMUM, Checkpoint
from .native_worker import NativeError, NativeInputError, native_answer


@dataclass(frozen = True)
class Package:
    binary: Path
    root: Path
    files: FlmModelFiles


def package(checkpoint: Checkpoint) -> Package:
    from core.inference.npu_backend import get_npu_backend

    tag = checkpoint.name
    if tag not in FLM_MINIMUM or CHECKPOINTS[tag] != checkpoint:
        raise NativeError("Unknown FastFlowLM decision model.")
    backend = get_npu_backend()
    hardware = backend.hardware()
    if (
        sys.platform != "linux"
        or not hardware.get("supported")
        or hardware.get("family") != "XDNA2"
    ):
        raise NativeError("FastFlowLM decisions need an enabled AMD XDNA 2 NPU on Linux.")
    binary, root, version = backend.decision_runtime()
    minimum = FLM_MINIMUM[tag]
    try:
        supported = version and Version(version) >= Version(minimum)
    except InvalidVersion:
        supported = False
    if not binary or not supported:
        raise NativeError(f"{tag} needs FastFlowLM {minimum} or later. Check the NPU installation.")
    listing = find_flm_list(binary)
    # Packaged Linux installs may keep both manifests under share/flm.
    files = read_model_files(listing, root, tag)
    # read_model_files skips files missing from the hash manifest. Fail closed here:
    # a partial manifest must never make serve fetch a missing file.
    required = {
        "config.json",
        "model.q4nx",
        "vision_weight.q4nx",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "calibration.json",
    }
    if checkpoint.audio:
        required.add("audio_weight.q4nx")
    if (
        not files
        or read_model_repo(listing, tag)[0] != checkpoint.source
        or not required.issubset(file.name for file in files.files)
        or not files.folder.resolve().is_relative_to(root.resolve())
        or any(Path(file.name).name != file.name or file.size <= 0 for file in files.files)
    ):
        raise NativeError(f"FastFlowLM has no complete decision manifest for {tag}.")
    return Package(binary, root, files)


def plan(checkpoint: Checkpoint) -> dict:
    try:
        files = package(checkpoint).files
    except NativeError as exc:
        return dict(files = [], size_bytes = 0, cached = False, error = str(exc))
    return dict(
        files = [f.name for f in files.files],
        size_bytes = files.total,
        cached = files.complete(),
        fastflowlm = checkpoint.name,
    )


def download(checkpoint: Checkpoint) -> None:
    for _ in download_files(package(checkpoint).files):
        pass


def modalities(checkpoint: Checkpoint) -> list[str]:
    return ["text", "image", "audio"] if checkpoint.audio else ["text", "image"]


class DecisionAgent:
    backend = FASTFLOWLM

    def __init__(self, checkpoint: Checkpoint, installed: Package, cancelled):
        self.tag = checkpoint.name
        port = _free_port()
        env = child_env_without_native_path_secret()
        env.pop("FLM_CONFIG_PATH", None)
        env.update(FLM_MODEL_PATH = str(installed.root), FLM_DISABLE_UPDATE_CHECK = "1")
        self.client = httpx.Client(
            base_url = f"http://127.0.0.1:{port}", trust_env = False, timeout = 120
        )
        self.process = None
        try:
            self.process = subprocess.Popen(
                [
                    str(installed.binary),
                    "serve",
                    "--decision",
                    self.tag,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                env = env,
                start_new_session = True,
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            )
            self._ready(checkpoint, cancelled)
        except BaseException:
            self.close()
            raise

    def _ready(self, checkpoint, cancelled):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and self.process.poll() is None:
            if cancelled():
                raise NativeError("FastFlowLM load cancelled.")
            try:
                response = self.client.get("/v1/systemone/models", timeout = 1)
                if response.is_success:
                    rows = response.json()["data"]
                    if (
                        not isinstance(rows, list)
                        or len(rows) != 1
                        or rows[0]["id"] != self.tag
                        or rows[0]["api"] != "systemone"
                        or not set(modalities(checkpoint)).issubset(rows[0]["modalities"])
                        or not {"choice", "score", "noul"}.issubset(rows[0]["question_types"])
                    ):
                        raise NativeError(
                            "FastFlowLM reported a different model or input modalities."
                        )
                    return
            except httpx.TransportError:
                pass
            except (KeyError, TypeError, ValueError) as exc:
                raise NativeError("Invalid FastFlowLM decision model report.") from exc
            time.sleep(0.1)
        raise NativeError(
            "FastFlowLM could not start. Check the NPU driver, available memory and Linux "
            "locked-memory limit (memlock). Passing flm validate alone may be insufficient."
        )

    def close(self):
        self.client.close()
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout = 5)

    def decide(self, state, questions, images, audio):
        body = {
            "model": self.tag,
            "state": state,
            "questions": {
                name: {k: v for k, v in q.items() if v is not None} for name, q in questions.items()
            },
            "media": [
                {"type": kind, "data": url}
                for kind, items in (("image", images), ("audio", audio))
                for url in items or ()
            ],
        }
        if self.process.poll() is not None:
            raise NativeError("FastFlowLM stopped.")
        try:
            response = self.client.post("/v1/systemone", json = body)
            if response.status_code in (400, 413, 422):
                raise NativeInputError(str(response.json()["detail"])[:500])
            response.raise_for_status()
            data = response.json()
            tokens = data["usage"]["input_tokens"]
            if type(tokens) is not int or tokens < 0:
                raise ValueError
            answers = {}
            for name, question in questions.items():
                answer = data["answers"][name]
                if answer["type"] != question["type"]:
                    raise ValueError
                answers[name] = native_answer(question, answer)
        except httpx.HTTPError as exc:
            raise NativeError("FastFlowLM failed to answer the decision request.") from exc
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise NativeError("FastFlowLM returned an invalid decision response.") from exc
        return {"answers": answers, "input_tokens": tokens, "truncated": False}
