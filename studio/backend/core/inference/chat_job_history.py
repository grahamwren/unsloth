# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Follow a local chat from live registration through the producer's terminal result."""

import asyncio
import json
from functools import wraps

from fastapi import HTTPException
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse

from core.inference import job_history
from core.inference.sse import SSEDecoder
from core.inference.sse_control_frames import is_sse_error
from utils.account_context import current_account


def proxy_teardown(event):
    # Managed proxies also set their stop flag on normal closure. Preserve
    # cancellation as it stood before that cleanup, including for JSON callers.
    outcome = job_history.current_chat.get()
    if outcome is not None and outcome.event is event and not event.is_set():
        outcome.event = None


def registered(event):
    # A lease exit is not a result. Trackers can overlap, exit twice or exit before
    # a final error chunk. Only a live local chat starts a history attempt.
    outcome = job_history.current_chat.get()
    if outcome is None or outcome.attempt is not None:
        return
    if getattr(event, "durable", False):
        # Only the supervisor can observe the final transaction.
        outcome.attempt = getattr(event, "chat_attempt", None)
        outcome.supervised = True
    else:
        outcome.attempt = job_history.ChatAttempt(outcome.account)
    outcome.event = event


class _Outcome:
    def __init__(self):
        # A lazy stream may first register under a different consumer context.
        self.account = current_account()
        self.attempt = None
        self.event = None
        self.supervised = False
        self.saw_finish = False

    def owns_lease(self, account_id):
        return (
            self.attempt is not None
            and not self.attempt.finished
            and self.account.account_id == account_id
        )

    def observe(self, data):
        if data.strip() == "[DONE]":
            self.finish()
            return
        # Normal token chunks need no JSON decoding. Never persist the payload.
        if (
            '"error"' not in data
            and '"response.' not in data
            and (
                '"finish_reason"' not in data
                or '"finish_reason":null' in data
                or '"finish_reason": null' in data
            )
        ):
            return
        try:
            obj = json.loads(data)
        except (ValueError, RecursionError):
            return
        if not isinstance(obj, dict):
            return
        if is_sse_error(obj.get("error")) or obj.get("type") == "response.failed":
            self.finish("failed")
        elif obj.get("type") in ("response.completed", "response.incomplete"):
            self.finish()
        elif isinstance(obj.get("choices"), list):
            # A managed engine may omit [DONE]. Wait for EOF so a later error wins.
            for choice in obj["choices"]:
                if not isinstance(choice, dict):
                    continue
                reason = choice.get("finish_reason")
                if reason == "error":
                    self.finish("failed")
                elif reason:
                    self.saw_finish = True

    def finish(self, error = None):
        if self.supervised or self.attempt is None:
            return
        if isinstance(error, (GeneratorExit, ClientDisconnect)) or (
            error is None and self.event is not None and self.event.is_set()
        ):
            error = asyncio.CancelledError()
        self.attempt.finish(error)


class _ChatStream:
    """Keep the original iterator's cancellation and close protocol, even across tasks."""

    def __init__(self, inner, outcome):
        self.inner = inner
        self.outcome = outcome
        self.decoder = SSEDecoder()

    def __aiter__(self):
        return self

    async def __anext__(self):
        # Some producers register on the first pull. A token held across a yield
        # would leak into the consumer and could be reset from a different task.
        token = job_history.current_chat.set(self.outcome)
        try:
            chunk = await self.inner.__anext__()
        except StopAsyncIteration:
            for data in self.decoder.flush():
                self.outcome.observe(data)
            # A waiting disconnect can return normally with only keepalives.
            self.outcome.finish(None if self.outcome.saw_finish else asyncio.CancelledError())
            raise
        except BaseException as exc:
            self.outcome.finish(exc)
            raise
        finally:
            job_history.current_chat.reset(token)
        if self.outcome.attempt is not None and not self.outcome.attempt.finished:
            for data in self.decoder.feed(chunk):
                self.outcome.observe(data)
        return chunk

    async def aclose(self):
        self.outcome.finish(asyncio.CancelledError())
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    async def athrow(self, error):
        self.outcome.finish(error)
        throw = getattr(self.inner, "athrow", None)
        if throw is not None:
            return await throw(error)
        await self.aclose()
        raise error


def track(run):
    @wraps(run)
    async def wrapper(*args, **kwargs):
        outcome = _Outcome()
        token = job_history.current_chat.set(outcome)
        try:
            response = await run(*args, **kwargs)
        except BaseException as exc:
            outcome.finish(exc)
            raise
        finally:
            job_history.current_chat.reset(token)
        if outcome.supervised:
            return response
        if getattr(response, "status_code", 200) >= 400:
            outcome.finish(HTTPException(response.status_code))
        elif isinstance(response, StreamingResponse):
            response.body_iterator = _ChatStream(response.body_iterator, outcome)
            cleanup = getattr(response, "_unstarted_cleanup", None)
            if cleanup is not None:

                async def unstarted():
                    outcome.finish(asyncio.CancelledError())
                    await cleanup()

                response._unstarted_cleanup = unstarted
        elif outcome.attempt is not None:
            # Some engines relay a JSON error in a 200 response.
            body = getattr(response, "body", None)
            if isinstance(body, bytes) and b'"error"' in body:
                outcome.observe(body.decode("utf-8", "replace"))
            outcome.finish()
        return response

    return wrapper
