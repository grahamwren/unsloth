# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fetch an image an MCP caller names by https link: one GET to an origin the owner listed, at an
address checked here. A link can be a credential, so no error or log line repeats any part of it.

Uses http.client, not httpx or urllib: it reads no proxy settings, follows no redirect, keeps no
cookies, sends the path and query as given, and logs nothing (httpx logs whole URLs at INFO)."""

from __future__ import annotations

import asyncio
import http.client
import io
import ipaddress
import os
import re
import socket
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import NamedTuple, Optional

from fastmcp.exceptions import ToolError

from loggers import get_logger
from studio_mcp.caller import Caller
from studio_mcp.media_pins import (
    HTTPS_PORT,
    HttpsOrigin,
    MediaPinError,
    media_pins,
    parse_https_origin,
    split_entries,
)
from utils.account_context import OWNER_ACCOUNT_ID

logger = get_logger(__name__)

IMAGE_URL_ORIGINS_ENV = "UNSLOTH_STUDIO_MCP_IMAGE_URL_ORIGINS"
MAX_URL_CHARS = 8192
MAX_IMAGE_PIXELS = 64_000_000
# DNS, connect, TLS and the whole body together.
FETCH_TIMEOUT_S = 20.0
_USER_AGENT = "UnslothStudio/1.0"

INSTEAD = "Send data_url or an Unsloth Studio id instead."
OFF = (
    f"Image links are off. The Unsloth Studio owner lists the allowed origins in {IMAGE_URL_ORIGINS_ENV}. "
    + INSTEAD
)
MISCONFIGURED = (
    "Image links are off: their server settings are not valid. The owner can see why in the server log. "
    + INSTEAD
)
NOT_IN_CHAT = "An Unsloth Studio chat cannot fetch image links with this tool. " + INSTEAD
BAD_URL = (
    "url must be an https:// link of at most 8192 characters, with no user name and with spaces and "
    "non-ASCII characters percent-encoded."
)
NOT_ALLOWED = "That image link's origin is not one the Unsloth Studio owner allows. " + INSTEAD
OWNER_ONLY = (
    "That image link is on a private network, which a managed account may not reach unless the owner "
    "allows private addresses for managed accounts. " + INSTEAD
)
UNRESOLVED = "The image server's name could not be resolved."
NOT_PUBLIC = "The image server's name does not resolve to public addresses only, so nothing was fetched."
TIMED_OUT = f"The image link did not finish within {FETCH_TIMEOUT_S:.0f} seconds."
BAD_TLS = "The image server's TLS certificate could not be verified."
FAILED = "The image link could not be fetched: the connection failed."
REDIRECTED = "The image link redirects, and redirects are not followed. Send the final link."
ENCODED = "The image server compressed its answer, which is not supported."
TRUNCATED = "The image link ended before the whole image arrived."
UNREADABLE = "The image link's image could not be read."

# Everything http.client would refuse or rewrite is refused here, before any lookup.
_URL = re.compile(r"(https://[^/?#@\\]+)([/?][!-\[\]-~]*)?", re.IGNORECASE)
# Its own workers: a slow image server must not use up the threads the rest of Studio shares.
_workers = ThreadPoolExecutor(max_workers = 8, thread_name_prefix = "mcp-image-url")


class ImageUrl(NamedTuple):
    origin: HttpsOrigin
    target: str


@lru_cache(maxsize = 8)
def _parse_origins(raw: str) -> frozenset[HttpsOrigin]:
    return frozenset(parse_https_origin(entry) for entry in split_entries(raw))


def allowed_origins() -> frozenset[HttpsOrigin]:
    return _parse_origins(os.environ.get(IMAGE_URL_ORIGINS_ENV, ""))


def enabled() -> bool:
    try:
        media_pins()
        return bool(allowed_origins())
    except MediaPinError:
        return False


def parse_url(url: str) -> ImageUrl:
    """The path and query stay byte for byte as given, because a signature covers them."""
    # A fragment is never sent.
    match = _URL.fullmatch(url.partition("#")[0]) if len(url) <= MAX_URL_CHARS else None
    if match is None:
        raise ToolError(BAD_URL)
    try:
        origin = parse_https_origin(match.group(1))
    except MediaPinError:
        raise ToolError(BAD_URL) from None
    target = match.group(2) or "/"
    return ImageUrl(origin, target if target.startswith("/") else f"/{target}")


def _pin_for(caller: Caller, url: ImageUrl) -> Optional[str]:
    """Refuse an origin this caller may not fetch from; else its pinned address, None for DNS."""
    from utils import network_firewall
    from utils.managed_provider_url_settings import get_managed_private_provider_urls_allowed

    if not caller.profile.image_urls:
        raise ToolError(NOT_IN_CHAT)
    try:
        origins, pins = allowed_origins(), media_pins()
    except MediaPinError as exc:
        logger.warning("MCP image links are off: %s", exc)
        raise ToolError(MISCONFIGURED) from None
    if not origins:
        raise ToolError(OFF)
    if url.origin not in origins or network_firewall.blocks(url.origin.host):
        raise ToolError(NOT_ALLOWED)
    pin = pins.get(url.origin)
    if (
        pin is not None
        and caller.account_id != OWNER_ACCOUNT_ID
        and not get_managed_private_provider_urls_allowed()
    ):
        raise ToolError(OWNER_ONLY)
    return pin


def _public_addresses(origin: HttpsOrigin, deadline: float, stop: threading.Event) -> list[str]:
    from core.inference.tools import _RESOLVE_FAILED, _resolve_with_budget

    ok, reason, addresses = _resolve_with_budget(origin.host, origin.port, deadline, stop)
    if not ok:
        if reason.startswith(_RESOLVE_FAILED):
            raise ToolError(UNRESOLVED)
        raise ToolError(NOT_PUBLIC if reason.startswith("Blocked") else TIMED_OUT)
    for address in map(ipaddress.ip_address, addresses):
        # The shared check admits a local proxy's fake addresses, and 6to4 can carry a private one.
        if not address.is_global or getattr(address, "sixtofour", None) is not None:
            raise ToolError(NOT_PUBLIC)
    return addresses


def _read_image(response: http.client.HTTPResponse, max_bytes: int, deadline: float, stop) -> bytes:
    from core.inference.tools import _read_capped_body

    if 300 <= response.status < 400:
        raise ToolError(REDIRECTED)
    if response.status != 200:
        expired = " A signed link may have expired." if response.status in (400, 401, 403) else ""
        raise ToolError(f"The image server answered HTTP {response.status}.{expired}")
    if (response.getheader("Content-Encoding") or "identity").strip().lower() != "identity":
        raise ToolError(ENCODED)
    too_large = f"The image link's image is larger than {max_bytes // (1024 * 1024)} MiB"
    # None when chunked, which http.client checks for truncation itself.
    declared = response.length
    if declared is not None and declared > max_bytes:
        raise ToolError(too_large)
    error, data = _read_capped_body(response, max_bytes + 1, FETCH_TIMEOUT_S, deadline, stop)
    if error is not None:
        raise ToolError(TIMED_OUT)
    if len(data) > max_bytes:
        raise ToolError(too_large)
    if declared is not None and len(data) != declared:
        raise ToolError(TRUNCATED)
    return data


def _hang_up(sock: socket.socket) -> None:
    try:
        # SSLSocket.shutdown would drop the TLS state under the reading thread.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass


def _get(url: ImageUrl, pin: Optional[str], max_bytes: int, stop: threading.Event) -> bytes:
    from core.inference.tools import _PinnedHTTPSConnection, _tls_ctx

    deadline = time.monotonic() + FETCH_TIMEOUT_S
    host, port = url.origin
    addresses = [pin] if pin is not None else _public_addresses(url.origin, deadline, stop)
    connection = _PinnedHTTPSConnection(
        addresses[0],
        port = port,
        sni_hostname = host,
        addresses = addresses,
        context = _tls_ctx,
        timeout = max(deadline - time.monotonic(), 0.001),
    )
    watchdog = None
    try:
        connection.connect()
        # Socket timeouts restart with every byte, so slow headers need a clock of their own.
        watchdog = threading.Timer(
            max(deadline - time.monotonic(), 0), _hang_up, [connection.sock]
        )
        watchdog.daemon = True
        watchdog.start()
        headers = {
            "Host": host if port == HTTPS_PORT else f"{host}:{port}",
            "User-Agent": _USER_AGENT,
            "Accept": "image/png, image/jpeg, image/webp",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        connection.request("GET", url.target, headers = headers)
        with connection.getresponse() as response:
            return _read_image(response, max_bytes, deadline, stop)
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, ssl.SSLCertVerificationError):
            raise ToolError(BAD_TLS) from None
        if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
            raise ToolError(TIMED_OUT) from None
        raise ToolError(TRUNCATED if isinstance(exc, http.client.IncompleteRead) else FAILED) from None
    finally:
        if watchdog is not None:
            watchdog.cancel()
        connection.close()


async def fetch_image(caller: Caller, url: str, max_bytes: int) -> bytes:
    parsed = parse_url(url)
    pin = await asyncio.to_thread(_pin_for, caller, parsed)
    stop = threading.Event()
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _workers, _get, parsed, pin, max_bytes, stop
        )
    finally:
        # A cancelled call must not keep downloading.
        stop.set()


def check_pixels(data: bytes, max_pixels: int, max_side: Optional[int]) -> None:
    """From the header, before anything allocates the pixels."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats = ["PNG", "JPEG", "WEBP"]) as image:
            width, height = image.size
            if width * height > max_pixels or (max_side and max(width, height) > max_side):
                side = f" and {max_side} px per side" if max_side else ""
                raise ToolError(
                    f"The image link's image is {width}x{height}; the limit is {max_pixels:,} pixels{side}."
                )
            image.verify()
    except ToolError:
        raise
    # PIL raises many types on a broken file.
    except Exception:
        raise ToolError(UNREADABLE) from None
