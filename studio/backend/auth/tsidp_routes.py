# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Browser-bound, single-use tsidp transactions. One Studio process, no IdP token storage."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import secrets
import threading
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from utils.client_ip import client_ip

from . import storage, tsidp, tsidp_sessions

router = APIRouter(prefix = "/tsidp")
_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
_CALLBACK = "__Host-studio-tsidp"
_COMPLETE = "__Host-studio-tsidp-complete"


@dataclass(frozen = True, repr = False)
class Ticket:
    expires: float
    mode: str
    digest: str
    challenge: tsidp.Challenge | None = None
    profile: dict[str, str] | None = None
    preview: bytes | None = None
    preview_id: str | None = None


_tickets: dict[str, Ticket] = {}
_lock = threading.Lock()
_MAX_TICKETS = 512
_STARTS_PER_MINUTE = 12
_starts: dict[str, tuple[float, int]] = {}


def _admit_start(peer):
    # Bound both unauthenticated discovery traffic and outstanding starts.
    now = time.monotonic()
    with _lock:
        for expired in [key for key, (end, _) in _starts.items() if end <= now]:
            del _starts[expired]
        if peer not in _starts and len(_starts) >= 2048:
            return False
        end, count = _starts.get(peer, (now + 60, 0))
        if count >= _STARTS_PER_MINUTE:
            return False
        _starts[peer] = (end, count + 1)
        return True


def _issue(
    response,
    cookie,
    cfg,
    mode,
    seconds,
    *,
    replace = None,
    **kwargs,
):
    key = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _lock:
        for expired in [k for k, t in _tickets.items() if t.expires <= now]:
            del _tickets[expired]
        # Incomplete starts cannot consume capacity reserved for verified logins.
        if replace in _tickets and _tickets[replace].challenge:
            del _tickets[replace]
        is_start = cookie == _CALLBACK
        if sum((t.challenge is not None) == is_start for t in _tickets.values()) >= _MAX_TICKETS:
            raise ValueError
        _tickets[key] = Ticket(now + seconds, mode, cfg.digest, **kwargs)
    response.set_cookie(
        cookie, key, max_age = seconds, secure = True, httponly = True, samesite = "lax", path = "/"
    )
    return response


def _take(
    request,
    cookie,
    state,
    preview_id = None,
):
    key = request.cookies.get(cookie)
    with _lock:
        ticket = _tickets.get(key)
        if (
            not ticket
            or ticket.expires <= time.monotonic()
            or ticket.mode != state.mode
            or ticket.digest != state.config.digest
        ):
            raise ValueError
        if cookie == _CALLBACK:
            values = request.query_params.getlist("state")
            if (
                not ticket.challenge
                or len(values) != 1
                or not hmac.compare_digest(ticket.challenge.state, values[0])
            ):
                raise ValueError
        elif not ticket.profile or ticket.preview_id != preview_id:
            raise ValueError
        return _tickets.pop(key)


def _state(request):
    if getattr(request.app.state, "desktop_owned", False) or getattr(
        request.app.state, "is_colab", False
    ):
        raise ValueError
    state = storage.login_state()
    if not state.config:
        raise ValueError
    if request.method == "POST" and (
        request.headers.getlist("origin") != [state.config.public_origin]
        or request.headers.getlist("x-studio-tsidp") != ["1"]
    ):
        raise ValueError
    if state.mode == "fresh":
        if request.method != "POST":
            raise ValueError
        storage.initialize_login_mode()
        active = storage.login_state()
        if active.mode != "active" or active.config != state.config:
            raise ValueError
        return active
    return state


def _error():
    return JSONResponse({"detail": "Tailscale sign-in failed."}, status_code = 400, headers = _HEADERS)


@router.post("/start")
async def start(request: Request):
    try:
        state = await run_in_threadpool(_state, request)
        if not _admit_start(client_ip(request)):
            return JSONResponse(
                {"detail": "Too many sign-in attempts."},
                status_code = 429,
                headers = {**_HEADERS, "Retry-After": "60"},
            )
        challenge = tsidp.Challenge()
        url = await tsidp.authorization_url(state.config, challenge)
        response = JSONResponse({"authorization_url": url}, headers = _HEADERS)
        return _issue(
            response,
            _CALLBACK,
            state.config,
            state.mode,
            300,
            replace = request.cookies.get(_CALLBACK),
            challenge = challenge,
        )
    except Exception:
        # Provider exceptions may contain credentials or authorization responses.
        return _error()


@router.get("/callback")
async def callback(request: Request):
    try:
        # Uvicorn formats its access line from the scope when the response starts.
        # Cache the parsed query on the request and remove it from that scope.
        params = request.query_params
        request.scope["query_string"] = b""
        state = await run_in_threadpool(_state, request)
        ticket = _take(request, _CALLBACK, state)
        (code,) = params.getlist("code")
        if (
            not code
            or len(code) > 2048
            or "error" in params
            or params.getlist("iss") not in ([], [state.config.issuer])
        ):
            raise ValueError
        profile = await tsidp.exchange(
            state.config, ticket.challenge, code, tsidp_sessions.has_userinfo
        )
        response = RedirectResponse("/login?oidc=complete", status_code = 303, headers = _HEADERS)
        response.delete_cookie(_CALLBACK, secure = True, httponly = True)
        return _issue(response, _COMPLETE, state.config, state.mode, 90, profile = profile)
    except Exception:
        return RedirectResponse("/login?oidc=error", status_code = 303, headers = _HEADERS)


def _finish(request, preview_id = None):
    state = _state(request)
    ticket = _take(request, _COMPLETE, state, preview_id)
    result = tsidp_sessions.redeem(
        ticket.mode,
        ticket.digest,
        ticket.profile,
        ticket.preview,
        user_agent = request.headers.get("user-agent"),
    )
    if isinstance(result, tuple):
        summary, preview = result
        # Cookies are shared by tabs. Bind the button to the preview that tab displayed.
        nonce = secrets.token_urlsafe(24)
        response = JSONResponse({**summary, "preview_id": nonce}, headers = _HEADERS)
        return _issue(
            response,
            _COMPLETE,
            state.config,
            state.mode,
            180,
            profile = ticket.profile,
            preview = preview,
            preview_id = nonce,
        )
    if preview_id:
        request.app.state.bootstrap_password = None
    response = JSONResponse(result.model_dump(), headers = _HEADERS)
    response.delete_cookie(_COMPLETE, secure = True, httponly = True)
    return response


@router.post("/complete")
def complete(request: Request):
    try:
        return _finish(request)
    except Exception:
        return _error()


@router.post("/cutover")
async def cutover(request: Request):
    try:
        body = await request.json()
        if body.get("confirm") is True and isinstance(body.get("preview_id"), str):
            return await run_in_threadpool(_finish, request, body["preview_id"])
    except Exception:
        pass
    return _error()
