# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One HTTPS PUT to a signed URL, over a connection pinned to a checked address, or to the
Tailscale address the owner fixed for that host.

The URL is a credential: it goes on the wire byte for byte and nowhere else. ``PutError`` carries a
fixed code and never the URL, the host or anything the storage answered. No proxy, cookie or
credential is ever used, because nothing here knows how to send one. A redirect is refused, except
one 307 to the exact origin the owner paired with the destination's."""

from __future__ import annotations

import asyncio
import re
import socket
import ssl
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Optional
from urllib.parse import unquote_to_bytes

import h11

from studio_mcp.addresses import Reach, reach
from studio_mcp.telemetry import Transfer, because, remote_status, transfer

MAX_URL_CHARS = 8192
DNS_S = 5.0
CONNECT_S = 10.0
# No progress for this long while sending is a dead connection.
STALL_S = 30.0
# After a broken send, how long to look for the answer that explains it.
LAST_WORDS_S = 2.0
# How long a server that may hand off gets to do so before the body is sent. One that answers and
# closes with the body still arriving resets the connection, which can destroy its answer.
HANDOFF_S = 5.0
CHUNK = 64 * 1024
MAX_RESPONSE_BYTES = 64 * 1024

_HOST = r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?"
_ORIGIN = re.compile(rf"https://({_HOST})(?::([0-9]{{1,5}}))?", re.IGNORECASE)
# Visible ASCII only, no fragment, no backslash, no user info, and an object to write to.
_URL = re.compile(rf"https://({_HOST})(?::([0-9]{{1,5}}))?(/[!-\"$-\[\]-~]+)", re.IGNORECASE)

Origin = tuple[str, int]

# What each code counts as in telemetry. ``rejected`` counts as the storage's own status.
_CAUSES = {
    "unreachable": ConnectionError,
    "tls_failed": ConnectionError,
    "connection_lost": ConnectionError,
    "unconfirmed": ConnectionError,
    "timeout": TimeoutError,
    "address_refused": 403,
    "private_refused": 403,
    "redirect_refused": 403,
}


class PutError(Exception):
    """``code`` says what failed; ``http_status`` is the storage's answer, when it gave one."""

    def __init__(
        self,
        code: str,
        http_status: Optional[int] = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.http_status = http_status
        if code in _CAUSES:
            because(self, _CAUSES[code])
        elif http_status is not None:
            because(self, remote_status(http_status))


@dataclass(frozen = True)
class Destination:
    origin: Origin = field(repr = False)
    # Path and query exactly as given: rewriting an escape would break the signature.
    target: bytes = field(repr = False)
    # The owner's fixed address for this origin, used instead of DNS.
    pin: Optional[str] = field(default = None, repr = False)
    # Whether DNS may lead to a private address: the owner named the origin and the account may.
    private_allowed: bool = False
    # Where one 307 may send the file instead. Its target is empty until the Location names it.
    handoff: Optional["Destination"] = field(default = None, repr = False)

    @property
    def object_path(self) -> tuple[Origin, bytes]:
        """What two URLs share when they write the same object under different signatures."""
        # Compare decoded object keys only. The signed request target stays opaque.
        return self.origin, unquote_to_bytes(self.target.split(b"?", 1)[0])


@dataclass(frozen = True)
class _Answer:
    status: int
    # A Location is a signed URL too, so it stays out of every repr.
    locations: tuple[bytes, ...] = field(default = (), repr = False)


def _origin(match: "re.Match[str]") -> Optional[Origin]:
    port = int(match[2]) if match[2] else 443
    return (match[1].lower(), port) if 0 < port < 65536 else None


def parse_origin(text: str) -> Optional[Origin]:
    """An exact ``https://host[:port]``: no path, wildcard or user info."""
    match = _ORIGIN.fullmatch(text)
    return _origin(match) if match else None


def parse_destination(url: object, pins: Mapping[Origin, str] = {}) -> Optional[Destination]:
    if not isinstance(url, str) or len(url) > MAX_URL_CHARS:
        return None
    match = _URL.fullmatch(url)
    origin = _origin(match) if match else None
    # A bare "/?..." names a bucket, not an object.
    if origin is None or match[3].startswith("/?"):
        return None
    return Destination(origin, match[3].encode("ascii"), pins.get(origin))


async def _checked_addresses(destination: Destination) -> list[str]:
    """Every address from one lookup, in order; one that may not be dialled refuses the name."""
    host, port = destination.origin
    try:
        infos = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(host, port, type = socket.SOCK_STREAM), DNS_S
        )
    except (OSError, UnicodeError, asyncio.TimeoutError):
        raise PutError("unreachable") from None
    addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    if not addresses:
        raise PutError("unreachable")
    found = set(map(reach, addresses))
    if None in found:
        raise PutError("address_refused")
    if Reach.PRIVATE in found and not destination.private_allowed:
        raise PutError("private_refused")
    return addresses


async def _dial(destination: Destination) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connects to a checked address, never to the name, which could resolve anew; TLS still
    verifies the name."""
    host, port = destination.origin
    pin = destination.pin
    addresses = [pin] if pin is not None else await _checked_addresses(destination)
    context = ssl.create_default_context()
    context.set_alpn_protocols(["http/1.1"])
    for address in addresses:
        try:
            return await asyncio.wait_for(
                asyncio.open_connection(address, port, ssl = context, server_hostname = host),
                CONNECT_S,
            )
        except ssl.SSLError:
            raise PutError("tls_failed") from None
        except (OSError, asyncio.TimeoutError):
            continue
    raise PutError("unreachable")


async def _answer(reader: asyncio.StreamReader, http: h11.Connection) -> _Answer:
    """The final status and any Location. The rest is dropped unread: it may repeat the URL."""
    received = 0
    try:
        while True:
            event = http.next_event()
            if isinstance(event, h11.Response):
                locations = tuple(value for name, value in event.headers if name == b"location")
                return _Answer(event.status_code, locations)
            if isinstance(event, h11.InformationalResponse):
                continue
            if event is not h11.NEED_DATA or received > MAX_RESPONSE_BYTES:
                break
            data = await reader.read(CHUNK)
            received += len(data)
            http.receive_data(data)
    except (OSError, h11.ProtocolError):
        pass
    raise PutError("connection_lost")


async def _drained(
    writer: asyncio.StreamWriter, answer: "asyncio.Task[_Answer]", limit: float
) -> bool:
    """True once the connection takes more, False if the answer comes first: a server that has
    answered may never read the rest."""
    drain = asyncio.ensure_future(writer.drain())
    try:
        done, _ = await asyncio.wait(
            {drain, answer}, timeout = limit, return_when = asyncio.FIRST_COMPLETED
        )
    finally:
        drain.cancel()
    if not done:
        raise asyncio.TimeoutError
    if drain not in done:
        return False
    drain.result()
    return True


def _handed_off(destination: Destination, answer: _Answer) -> Optional[Destination]:
    """Where a 307 sends the file, if it names one object on the paired origin and nothing else."""
    handoff = destination.handoff
    if handoff is None or answer.status != 307 or len(answer.locations) != 1:
        return None
    named = parse_destination(answer.locations[0].decode("latin-1"))
    if named is None or named.origin != handoff.origin:
        return None
    return replace(handoff, target = named.target)


async def put(destination: Destination, data: bytes, mime: str, *, timeout: float) -> int:
    """PUT the bytes within ``timeout`` seconds, an allowed handoff included, and return the 2xx
    status, or raise PutError. Never retries: a second PUT could replace what the first one stored."""
    with transfer("upload", mime.partition("/")[0]) as moved:
        return await _put(destination, data, mime, timeout, moved)


async def _put(
    destination: Destination, data: bytes, mime: str, timeout: float, moved: Transfer
) -> int:
    clock = asyncio.get_running_loop().time
    expires = clock() + timeout

    def left(limit: float = timeout) -> float:
        return max(0.0, min(limit, expires - clock()))

    answer, sent = await _exchange(destination, data, mime, left, moved)
    handed_off = _handed_off(destination, answer)
    if handed_off is not None:
        # It has no handoff of its own, so a second redirect is refused below.
        moved.handed_off()
        answer, sent = await _exchange(handed_off, data, mime, left, moved)
    status = answer.status
    if 300 <= status < 400:
        raise PutError("redirect_refused", status)
    if not 200 <= status < 300:
        raise PutError("rejected", status)
    if not sent:
        raise PutError("unconfirmed")
    return status


async def _exchange(
    destination: Destination, data: bytes, mime: str, left: Callable[..., float], moved: Transfer
) -> tuple[_Answer, bool]:
    """One PUT on its own connection: the answer, and whether the whole body went out first."""
    host, port = destination.origin
    try:
        reader, writer = await asyncio.wait_for(_dial(destination), left())
    except asyncio.TimeoutError:
        raise PutError("timeout") from None
    http = h11.Connection(our_role = h11.CLIENT)
    answer = asyncio.create_task(_answer(reader, http))
    sent = False
    try:
        try:
            writer.write(
                http.send(
                    h11.Request(
                        method = b"PUT",
                        target = destination.target,
                        headers = [
                            ("Host", host if port == 443 else f"{host}:{port}"),
                            ("Content-Type", mime),
                            ("Content-Length", str(len(data))),
                            ("Connection", "close"),
                        ],
                    )
                )
            )
            if destination.handoff is not None:
                await asyncio.wait({answer}, timeout = left(HANDOFF_S))
            for start in range(0, len(data), CHUNK):
                # An early answer refuses or hands off; the rest of the body would go nowhere.
                if answer.done():
                    break
                chunk = data[start : start + CHUNK]
                writer.write(http.send(h11.Data(data = chunk)))
                if not await _drained(writer, answer, left(STALL_S)):
                    break
                moved.bytes += len(chunk)
            else:
                http.send(h11.EndOfMessage())
                sent = True
        except asyncio.TimeoutError:
            raise PutError("timeout") from None
        except (OSError, h11.ProtocolError):
            pass
        try:
            return await asyncio.wait_for(answer, left() if sent else left(LAST_WORDS_S)), sent
        except (asyncio.TimeoutError, PutError):
            # With the whole body sent, the object may well exist.
            raise PutError("unconfirmed" if sent else "connection_lost") from None
    finally:
        answer.cancel()
        if answer.done() and not answer.cancelled():
            answer.exception()
        writer.transport.abort()
