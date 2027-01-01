# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Uploads of an account's own media to signed URLs the agent brings.

``plan`` checks every URL before a tool does any work, and ``send`` reports each file on its own, so
one bad upload never loses a generated image. URLs live only in the call that brought them."""

from __future__ import annotations

import asyncio
import os
import re
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence, Union
from urllib.parse import quote

from fastmcp.exceptions import ToolError

from studio_mcp import signed_put, video_queue
from studio_mcp.caller import Caller
from studio_mcp.errors import tool_error
from studio_mcp.forward import forward
from studio_mcp.media import SIGNED_BASES
from studio_mcp.media_pins import MEDIA_PINS_ENV as PINS_ENV, MediaPinError, media_pins
from studio_mcp.outputs import UploadStatus
from studio_mcp.profile import SENDS_MEDIA_OUT, CallerProfile
from studio_mcp.signed_put import Destination, Origin, PutError
from studio_mcp.tools import try_json
from utils import mcp_access

ORIGINS_ENV = "UNSLOTH_STUDIO_MCP_UPLOAD_ORIGINS"
REDIRECTS_ENV = "UNSLOTH_STUDIO_MCP_UPLOAD_REDIRECTS"
# Shared with media downloads. A pin only says where a host is; the origin list still decides access.
MASTER_TOOL = "upload_media"
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
ITEM_S = 120.0
# Under the 240 s a client is told to allow for a long call.
CALL_S = 200.0
# Bodies held in memory at once, for the whole server.
MAX_IN_FLIGHT = 4

URLS_DESCRIPTION = (
    "Signed HTTPS PUT URLs for your own storage, one per {what} in result order. Each PUT replaces "
    "what is at its URL. ``uploads`` reports each one; a failed upload never fails the call."
)

MESSAGES = {
    "not_found": "This account's gallery has no such item.",
    "not_ready": "The video has not finished. Wait for it with get_job, then upload it.",
    "read_failed": "Unsloth Studio could not read the item.",
    "too_large": f"Larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB one upload takes.",
    "unreachable": "The storage could not be reached.",
    "address_refused": "The storage's name points at an address uploads never go to, such as loopback or link-local.",
    "private_refused": "The storage is on a private network, which a managed account may not reach unless the owner allows private addresses for managed accounts.",
    "tls_failed": "The storage's TLS certificate could not be verified.",
    "timeout": "The upload ran out of time.",
    "connection_lost": "The storage closed the connection before it took the whole file.",
    "redirect_refused": "The storage answered with a redirect the server owner does not allow.",
    "rejected": "The storage refused the upload. The URL may have expired or been signed for another method or Content-Type.",
    "unconfirmed": "The whole file was sent but the storage did not confirm it. Check there before trying again.",
}

_MIME = re.compile(r"(?:image|audio|video)/[A-Za-z0-9.+-]{1,64}")


def _entries(name: str) -> list[str]:
    return [entry for entry in re.split(r"[\s,]+", os.environ.get(name, "")) if entry]


def _allowed_origins() -> frozenset[Origin]:
    """The operator's list; one bad entry refuses them all, since a typo must not widen or hide it."""
    entries = _entries(ORIGINS_ENV)
    if not entries:
        raise tool_error(
            "Uploads are off. The server owner turns them on by listing storage origins in "
            f"{ORIGINS_ENV}.",
            tag = "uploads_off",
        )
    origins = [signed_put.parse_origin(entry) for entry in entries]
    if None in origins:
        raise tool_error(
            f"Uploads are off: {ORIGINS_ENV} has an entry that is not an exact https://host[:port].",
            tag = "uploads_off",
        )
    return frozenset(origins)


def _redirects(allowed: frozenset[Origin]) -> dict[Origin, Origin]:
    """The owner's ``from=to`` pairs. The first must be an upload origin already. The second takes
    files only through its pair, and no direct upload unless it is listed too."""
    pairs: dict[Origin, Origin] = {}
    for entry in _entries(REDIRECTS_ENV):
        source, _, target = (signed_put.parse_origin(part) for part in entry.partition("="))
        if (
            None in (source, target)
            or source == target
            or source not in allowed
            or (pairs.setdefault(source, target) != target)
        ):
            raise tool_error(
                f"Uploads are off: {REDIRECTS_ENV} takes https://from=https://to pairs of two "
                f"different origins, one per first origin, which must be in {ORIGINS_ENV}.",
                tag = "uploads_off",
            )
    return pairs


def narrow(parameters: dict[str, Any], profile: CallerProfile) -> dict[str, Any]:
    """The schema without ``upload_urls`` for a caller that may not send media out."""
    if SENDS_MEDIA_OUT not in profile.refused:
        return parameters
    properties = {k: v for k, v in parameters["properties"].items() if k != "upload_urls"}
    return {**parameters, "properties": properties}


def _pins() -> dict[Origin, str]:
    try:
        return dict(media_pins())
    except MediaPinError:
        raise tool_error(f"Uploads are off: invalid {PINS_ENV}.", tag = "uploads_off") from None


def _private_allowed(account_id: str) -> bool:
    from utils.account_context import OWNER_ACCOUNT_ID
    from utils.managed_provider_url_settings import get_managed_private_provider_urls_allowed
    return account_id == OWNER_ACCOUNT_ID or get_managed_private_provider_urls_allowed()


def _permitted(destination: Destination) -> bool:
    """Whether the account may use the destination and, if it can hand off, where that leads. What
    DNS says is checked when each is dialled, so a name is looked up once."""
    from utils import network_firewall
    return all(
        not network_firewall.blocks(hop.origin[0]) and (hop.pin is None or hop.private_allowed)
        for hop in (destination, destination.handoff)
        if hop is not None
    )


async def plan(caller: Caller, urls: Sequence[Any]) -> list[Destination]:
    """The checked destinations, in order. Refuses the whole call, naming a URL only by position."""
    if SENDS_MEDIA_OUT in caller.profile.refused:
        raise tool_error("Uploads are not available in a chat.", tag = "uploads_off")
    if not await asyncio.to_thread(mcp_access.tool_enabled, MASTER_TOOL):
        raise tool_error(
            f"Uploads are off: {MASTER_TOOL} is turned off in Settings > Agents.", tag = "uploads_off"
        )
    allowed, pins = _allowed_origins(), _pins()
    redirects = _redirects(allowed)
    private = await asyncio.to_thread(_private_allowed, caller.account_id)
    destinations: list[Destination] = []
    seen: dict[Any, int] = {}
    for index, url in enumerate(urls):
        destination = signed_put.parse_destination(url, pins)
        if destination is None:
            raise ToolError(
                f"Upload URL {index} is not a signed https:// URL of an object, without user info, "
                f"a fragment or spaces, up to {signed_put.MAX_URL_CHARS} characters."
            )
        target = redirects.get(destination.origin)
        handoff = None if target is None else Destination(target, b"", pins.get(target), private)
        destination = replace(destination, private_allowed = private, handoff = handoff)
        if destination.origin not in allowed or not await asyncio.to_thread(
            _permitted, destination
        ):
            raise tool_error(
                f"Upload URL {index} is not on a storage origin the server owner allows.",
                tag = "upload_origin_refused",
            )
        first = seen.setdefault(destination.object_path, index)
        if first != index:
            raise ToolError(
                f"Upload URLs {first} and {index} write to the same path, so one file would replace "
                "the other. Give each file its own."
            )
        destinations.append(destination)
    return destinations


@dataclass(frozen = True)
class GalleryItem:
    kind: str
    id: str


@dataclass(frozen = True)
class Bytes:
    data: bytes = field(repr = False)
    mime: str
    id: Optional[str] = None


Source = Union[GalleryItem, Bytes]


class _Capped:
    """The Studio app, with any answer over the cap dropped instead of collected in memory."""

    def __init__(self, app: Any, cap: int) -> None:
        self.app, self.cap, self.size = app, cap, 0

    @property
    def exceeded(self) -> bool:
        return self.size > self.cap

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        async def counted(message: Any) -> None:
            if message["type"] == "http.response.body":
                self.size += len(message.get("body", b""))
                if self.exceeded:
                    message = {**message, "body": b""}
            await send(message)

        await self.app(scope, receive, counted)


async def _read(caller: Caller, item: GalleryItem) -> Bytes:
    """The original file through the gallery route, so the account's own access applies."""
    if item.kind == "video" and video_queue.is_queue_id(item.id):
        raise PutError("not_ready")
    capped = _Capped(caller.studio_app, MAX_UPLOAD_BYTES)
    path = f"{SIGNED_BASES[item.kind]}/{quote(item.id, safe = '')}/file"
    response = await forward(replace(caller, studio_app = capped), "GET", path)
    if response.status_code == 404:
        if item.kind == "video":
            job = await try_json(caller, f"/v1/videos/{quote(item.id, safe = '')}")
            if isinstance(job, dict) and job.get("status") in ("queued", "in_progress"):
                raise PutError("not_ready")
        raise PutError("not_found")
    if response.status_code != 200:
        raise PutError("read_failed")
    if capped.exceeded:
        raise PutError("too_large")
    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if not response.content or not _MIME.fullmatch(mime) or not mime.startswith(f"{item.kind}/"):
        raise PutError("read_failed")
    return Bytes(response.content, mime, item.id)


_slots: "weakref.WeakKeyDictionary[Any, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _slot() -> asyncio.Semaphore:
    return _slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(MAX_IN_FLIGHT))


async def _send_one(
    caller: Caller, index: int, source: Source, destination: Destination, expires: float
) -> UploadStatus:
    clock = asyncio.get_running_loop().time
    sized: dict[str, Any] = {}

    def failed(code: str, http_status: Optional[int] = None) -> UploadStatus:
        return UploadStatus(
            index = index,
            id = source.id,
            status = "unconfirmed" if code == "unconfirmed" else "failed",
            error = code,
            message = MESSAGES[code],
            http_status = http_status,
            **sized,
        )

    try:
        await asyncio.wait_for(_slot().acquire(), max(0.0, expires - clock()))
    except asyncio.TimeoutError:
        return failed("timeout")
    try:
        item_expires = min(expires, clock() + ITEM_S)
        if isinstance(source, GalleryItem):
            body = await asyncio.wait_for(_read(caller, source), item_expires - clock())
        else:
            body = source
        sized.update(mime_type = body.mime, bytes = len(body.data))
        if len(body.data) > MAX_UPLOAD_BYTES:
            raise PutError("too_large")
        status = await signed_put.put(
            destination, body.data, body.mime, timeout = item_expires - clock()
        )
        return UploadStatus(
            index = index, id = source.id, status = "uploaded", http_status = status, **sized
        )
    except PutError as exc:
        return failed(exc.code, exc.http_status)
    except asyncio.TimeoutError:
        return failed("timeout")
    except Exception:  # noqa: BLE001 - its text could carry the URL, and the other files go on
        return failed("unconfirmed" if sized else "read_failed")
    finally:
        _slot().release()


async def send(
    caller: Caller, sources: Sequence[Source], destinations: Sequence[Destination]
) -> list[UploadStatus]:
    """Pairs files and URLs by position. A URL left over is not touched, and a file left over is
    reported as ``no_url``, so neither is ever matched to something else."""
    expires = asyncio.get_running_loop().time() + CALL_S
    results = await asyncio.gather(
        *(
            _send_one(caller, index, source, destination, expires)
            for index, (source, destination) in enumerate(zip(sources, destinations))
        )
    )
    paired = len(results)
    results += [
        UploadStatus(index = index, id = source.id, status = "no_url")
        for index, source in enumerate(sources[paired:], paired)
    ]
    results += [
        UploadStatus(index = index, status = "unused") for index in range(paired, len(destinations))
    ]
    return results
