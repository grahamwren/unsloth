# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Content-free terminal outcomes. A load owns its nested leases and retries."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from fastapi import HTTPException

import studio_telemetry as telemetry
from utils.account_context import AccountContext, current_account, run_as

_KEEP = 250  # Per account, separately for failures and other outcomes.
_writer = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "schedule-history")
# Reserve capacity for failures even during bursts of successful work.
_slots = {"failed": threading.BoundedSemaphore(128), "other": threading.BoundedSemaphore(128)}
current_chat = ContextVar("schedule_chat", default = None)
_active = ContextVar("schedule_history", default = None)
_logger = logging.getLogger(__name__)
_KINDS = {
    "audio",
    "chat",
    "decision",
    "decisions",
    "diffusion",
    "embedding",
    "export",
    "training",
    "image-training",
    "image-tagging",
    "image-segmentation",
    "video",
    "model-load",
    "image-load",
    "video-load",
    "stt-load",
}
_LOADS = {"model-load", "image-load", "video-load", "stt-load"}
_MEMORY = "Insufficient memory. Free memory or try a smaller model."
_REASONS = {
    400: "Check the model and request settings.",
    401: "Check authentication and model access.",
    403: "Check permissions and model access.",
    404: "Check the model name, download and access.",
    409: "Check active jobs and model settings before retrying.",
    422: "Check the request settings.",
    429: "Queue full. Retry later.",
    503: "Service busy or unavailable. Retry later.",
    507: "Check free disk space.",
}


def _outcome(error):
    if error is None:
        return "completed", None
    status = error.status_code if isinstance(error, HTTPException) else None
    detail = error.detail if isinstance(error, HTTPException) else error
    code = detail.get("code") if isinstance(detail, dict) else None
    message = detail.get("message", "") if isinstance(detail, dict) else detail
    # Never serialize arbitrary detail objects, tracebacks or request data.
    if isinstance(message, BaseException):
        message = message.args[0] if message.args else ""
    text = message[:4096].lower() if isinstance(message, str) else ""
    if status == 409 and "an image or video model took the gpu" in text:
        return "failed", "Unload the image or video model and retry the load."
    if (
        isinstance(error, asyncio.CancelledError)
        or status == 499
        or ((status == 409 or isinstance(error, RuntimeError)) and "cancelled" in text)
    ):
        return "cancelled", None
    if (
        isinstance(error, MemoryError)
        or code in ("unified-memory-load", "out_of_memory")
        or any(
            word in text
            for word in (
                "out of memory",
                "insufficient memory",
                "insufficient free memory",
                "not enough memory",
                "not enough free",
                "insufficient vram",
            )
        )
    ):
        return "failed", _MEMORY
    if code == "multi_model_always" or "loading this model would unload" in text:
        return "failed", "Unload the resident model before retrying."
    if "gated repo" in text or "token rejected" in text or "unauthorized" in text:
        return "failed", "Check repository access and your Hub token."
    if "unsupported quantization" in text:
        return "failed", "Choose a quantization supported by the engine."
    if "trust_remote_code" in text:
        return "failed", "Review the model’s remote code requirements."
    if code == "managed_engine_load_failed":
        return "failed", "Model engine failed to start. Check the engine log."
    if isinstance(error, FileNotFoundError) or "no such file" in text:
        return "failed", "Check that the model files are downloaded."
    if "no space left" in text:
        return "failed", _REASONS[507]
    if isinstance(error, TimeoutError) or "timed out" in text:
        return "failed", "Operation timed out. Retry later."
    return "failed", _REASONS.get(status, "Check the Studio log for details.")


def _visible_label(candidate):
    if not candidate:
        return None
    try:
        from huggingface_hub.utils import validate_repo_id
        from hub.services.models import account_access

        validate_repo_id(candidate)
        if Path(candidate).exists() or candidate.lower().endswith(
            (".gguf", ".safetensors", ".ckpt", ".bin", ".pt", ".pth", ".onnx")
        ):
            return None
        if not account_access.model_allowed(candidate):
            return None
        if (
            current_account().is_owner
            and not account_access.policy.installation_has_managed_accounts()
        ):
            return candidate
        if account_access.repo_is_public(candidate, offline = True):
            return candidate
    except Exception:
        pass
    return None


def _write(kind, state, reason, candidate, ended, duration):
    from storage.studio_db import get_connection
    label = _visible_label(candidate)
    with closing(get_connection(busy_timeout_seconds = 0.15, _manage_keeper = False)) as db, db:
        db.execute(
            """INSERT INTO schedule_history (id, kind, state, label, reason, ended_at, duration_s)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (uuid.uuid4().hex, kind, state, label, reason, ended, duration),
        )
        db.execute(
            """DELETE FROM schedule_history WHERE rowid IN (
                SELECT rowid FROM schedule_history WHERE (state = 'failed') = ?
                ORDER BY rowid DESC LIMIT -1 OFFSET ?
            )""",
            (state == "failed", _KEEP),
        )


def _persist(slot, account, *fields):
    try:
        if isinstance(account, str):
            # An explicit scheduler owner may differ from the dispatcher's account.
            # Resolve it off-loop. A deleted account must never fall back to owner.
            from auth.storage import get_account_by_id
            account = get_account_by_id(account)
            if account is None:
                return
        run_as(account, _write, *fields)
    except Exception:
        _logger.debug("Could not save schedule history")
    finally:
        slot.release()


def _read(failed_only, limit):
    from storage.studio_db import get_connection

    with closing(get_connection(busy_timeout_seconds = 0.5)) as db:
        rows = db.execute(
            """SELECT id, kind, state, label, reason, ended_at, duration_s FROM schedule_history
               WHERE (? = 0 OR state = 'failed') ORDER BY ended_at DESC, rowid DESC LIMIT ?""",
            (failed_only, limit),
        ).fetchall()
    result = []
    labels = {row["label"] for row in rows}
    allowed = {label for label in labels if _visible_label(label)}
    for row in rows:
        item = dict(row)
        if item["label"] not in allowed:
            del item["label"]
        if not item["reason"]:
            del item["reason"]
        result.append(item)
    return result


async def recent(failed_only, limit):
    # Serialize with the writer so a refresh after a completed request sees its outcome.
    return await asyncio.get_running_loop().run_in_executor(
        _writer, run_as, current_account(), _read, failed_only, limit
    )


class _Attempt:
    def __init__(
        self,
        kind,
        model,
        *,
        account = None,
        start = None,
    ):
        self.account = account or current_account()
        self.kind = kind if kind in _KINDS else "gpu"
        self.start = time.monotonic() if start is None else start
        self.deferred = False
        self._lock = threading.Lock()
        self.finished = False
        self.trace = (
            telemetry.start("studio.model.load", kind = kind) if kind in _LOADS else telemetry.OFF
        )
        self.candidate = (
            model
            if isinstance(model, str)
            and re.fullmatch(r"[a-zA-Z0-9][\w.-]{0,95}/[a-zA-Z0-9][\w.-]{0,95}", model, re.ASCII)
            else None
        )

    def finish(self, error = None):
        with self._lock:
            if self.finished:
                return
            self.finished = True
        try:
            state, reason = _outcome(error)
            self._finish_trace(error, state, reason)
            # Training owns its run history. Routine embedding leases would flood the feed.
            if state == "completed" and self.kind in ("training", "image-training", "embedding"):
                return
            slot = _slots["failed" if state == "failed" else "other"]
            if not slot.acquire(blocking = False):
                return
            try:
                _writer.submit(
                    _persist,
                    slot,
                    self.account,
                    self.kind,
                    state,
                    reason,
                    self.candidate,
                    time.time(),
                    time.monotonic() - self.start,
                )
            except Exception:
                slot.release()
                raise
        except Exception:
            _logger.debug("Could not enqueue schedule history")

    def _finish_trace(self, error, state, reason):
        # Engines report some failures as text, which only _outcome can read.
        self.trace.finish(
            error,
            outcome = "cancelled" if state == "cancelled" else None,
            error_type = "out_of_memory" if reason == _MEMORY else None,
        )


class ChatAttempt(_Attempt):
    def __init__(self, account = None):
        super().__init__("chat", None, account = account)

    def settled(self, status):
        if status == "cancelled":
            self.finish(asyncio.CancelledError())
        else:
            self.finish(None if status == "completed" else "failed")


class VideoAttempt(_Attempt):
    """One clip, shared by queue admission, rendering and the optional encoding tail."""

    def __init__(
        self,
        account,
        *,
        queued = False,
    ):
        super().__init__("video", None, account = account)
        if not queued:
            self.enqueued()
            self.trace.granted()

    def enqueued(self):
        """Only once the queue took the clip, since a refused one never finishes."""
        self.trace = telemetry.queued("video", kind = "video")

    def rendered(self, error):
        from core.inference.video_families import VIDEO_CANCELLED_MSG
        self.finish(asyncio.CancelledError() if error == VIDEO_CANCELLED_MSG else error)


def image_finished(job):
    # One queue worker serves many accounts, including cancellations outside a request.
    if not isinstance(job.account, AccountContext):
        return
    error = None
    if job.status == "cancelled":
        error = asyncio.CancelledError()
    elif job.status == "failed":
        error = job.error or "failed"
    elapsed = max(0, job.finished_at - job.created_at)
    _Attempt("diffusion", None, account = job.account, start = time.monotonic() - elapsed).finish(error)


@contextmanager
def track(
    kind,
    model = None,
    *,
    account = None,
):
    # A live chat owns any nested chat leases, but a model load is a separate job.
    chat = current_chat.get()
    if (
        kind == "chat"
        and chat is not None
        and chat.owns_lease(account or current_account().account_id)
    ):
        yield None
        return
    parent = _active.get()
    if parent is not None and not parent.finished:
        yield None
        return
    caller = current_account()
    owner = account if account and account != caller.account_id else caller
    attempt = _Attempt(kind, model, account = owner)
    token = _active.set(attempt)
    try:
        with attempt.trace.attached():
            yield attempt
    except BaseException as exc:
        attempt.finish(exc)
        raise
    else:
        if not attempt.deferred:
            attempt.finish()
    finally:
        _active.reset(token)


def load(kind):
    """Cover automatic switches too. An explicit route may already own the attempt."""

    def decorate(run):
        @wraps(run)
        async def wrapper(request, *args, **kwargs):
            with track(kind, request.model_path):
                return await run(request, *args, **kwargs)

        return wrapper

    return decorate


def scheduled(run):
    @wraps(run)
    async def wrapper(self, kind, work, **kwargs):
        with track(kind, kwargs.get("model"), account = kwargs.get("account")) as attempt:
            result = await run(self, kind, work, **kwargs)
            if result is False and kind == "training" and attempt is not None:
                # A rejected launch returns False instead of raising.
                attempt.finish("Training launch failed")
            return result

    return wrapper


def media_worker(
    engine,
    epoch,
    run,
    load = None,
):
    """The POST only starts a thread. Engines report errors via progress, including
    when the prior model remains resident. A superseding load owns a different epoch."""
    attempt = _active.get()
    if attempt is None or attempt.kind not in ("image-load", "video-load"):
        return run
    attempt.deferred = True
    if load is not None:
        load.finish_cancel = lambda error: attempt.finish(error or asyncio.CancelledError())

    @wraps(run)
    def worker(*args, **kwargs):
        try:
            with attempt.trace.attached():
                result = run(*args, **kwargs)
        except BaseException as exc:
            if load is None or load.cancel_started is None:
                attempt.finish(exc)
            raise
        if load is not None and load.cancel_started is not None:
            # The reaper owns the attempt through worker exit and teardown.
            return result
        loading = engine._loading
        if engine._load_token != epoch:
            attempt.finish(asyncio.CancelledError())
        elif loading is None:
            attempt.finish()
        else:
            attempt.finish(getattr(loading, "error", None) or "Load did not complete")
        return result

    return worker
