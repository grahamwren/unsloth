# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One HTTPS PUT to a signed URL, over a connection pinned to a checked public address, or to the
Tailscale address the owner fixed for that host.

The URL is a credential: it goes on the wire byte for byte and nowhere else. ``PutError`` carries a
fixed code and never the URL, the host or anything the storage answered. No redirect, proxy, cookie
or credential is ever used, because nothing here knows how to follow or send one."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import ssl
from dataclasses import dataclass, field
from typing import Mapping, Optional
from urllib.parse import unquote_to_bytes

import h11

MAX_URL_CHARS = 8192
DNS_S = 5.0
CONNECT_S = 10.0
# No progress for this long while sending is a dead connection.
STALL_S = 30.0
# After a broken send, how long to look for the answer that explains it.
LAST_WORDS_S = 2.0
CHUNK = 64 * 1024
MAX_RESPONSE_BYTES = 64 * 1024

_HOST = r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?"
_ORIGIN = re.compile(rf"https://({_HOST})(?::([0-9]{{1,5}}))?", re.IGNORECASE)
# Visible ASCII only, no fragment, no backslash, no user info, and an object to write to.
_URL = re.compile(rf"https://({_HOST})(?::([0-9]{{1,5}}))?(/[!-\"$-\[\]-~]+)", re.IGNORECASE)
_GLOBAL_V6 = ipaddress.ip_network("2000::/3")
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

Origin = tuple[str, int]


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


@dataclass(frozen = True)
class Destination:
    origin: Origin = field(repr = False)
    # Path and query exactly as given: rewriting an escape would break the signature.
    target: bytes = field(repr = False)
    # The owner's fixed address for this origin, used instead of DNS.
    pin: Optional[str] = field(default = None, repr = False)

    @property
    def object_path(self) -> tuple[Origin, bytes]:
        """What two URLs share when they write the same object under different signatures."""
        # Compare decoded object keys only. The signed request target stays opaque.
        return self.origin, unquote_to_bytes(self.target.split(b"?", 1)[0])


def _origin(match: "re.Match[str]") -> Optional[Origin]:
    port = int(match[2]) if match[2] else 443
    return (match[1].lower(), port) if 0 < port < 65536 else None


def parse_origin(text: str) -> Optional[Origin]:
    """An exact ``https://host[:port]``: no path, wildcard or user info."""
    match = _ORIGIN.fullmatch(text)
    return _origin(match) if match else None


def parse_pin(text: str) -> Optional[tuple[Origin, str]]:
    """``https://host=100.x.y.z``: a hostname on port 443 and its Tailscale IPv4 address."""
    name, _, address = text.partition("=")
    origin = parse_origin(name)
    # A top-level label starts with a letter, which an address never does.
    if origin is None or origin[1] != 443 or not origin[0].rsplit(".", 1)[-1][:1].isalpha():
        return None
    try:
        ip = ipaddress.IPv4Address(address)
    except ValueError:
        return None
    return (origin, str(ip)) if ip in _TAILSCALE else None


def parse_destination(url: object, pins: Mapping[Origin, str] = {}) -> Optional[Destination]:
    if not isinstance(url, str) or len(url) > MAX_URL_CHARS:
        return None
    match = _URL.fullmatch(url)
    origin = _origin(match) if match else None
    # A bare "/?..." names a bucket, not an object.
    if origin is None or match[3].startswith("/?"):
        return None
    return Destination(origin, match[3].encode("ascii"), pins.get(origin))


def is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if ip.version == 6:
        if ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        elif ip not in _GLOBAL_V6 or ip.sixtofour is not None or ip.teredo is not None:
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def public_addresses(host: str, port: int) -> list[str]:
    """Every address of ``host``, in order; one that is not public refuses the name."""
    try:
        infos = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(host, port, type = socket.SOCK_STREAM), DNS_S
        )
    except (OSError, UnicodeError, asyncio.TimeoutError):
        raise PutError("unreachable") from None
    addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    if not addresses:
        raise PutError("unreachable")
    if not all(is_public(address) for address in addresses):
        raise PutError("address_refused")
    return addresses


async def _dial(destination: Destination) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connects to a checked address, never to the name, which could resolve anew; TLS still
    verifies the name."""
    host, port = destination.origin
    pin = destination.pin
    addresses = [pin] if pin is not None else await public_addresses(host, port)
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


async def _answer(reader: asyncio.StreamReader, http: h11.Connection) -> int:
    """The final status. Its headers and body are dropped unread: they may repeat the URL."""
    received = 0
    try:
        while True:
            event = http.next_event()
            if isinstance(event, h11.Response):
                return event.status_code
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


async def put(destination: Destination, data: bytes, mime: str, *, timeout: float) -> int:
    """PUT the bytes within ``timeout`` seconds and return the 2xx status, or raise PutError. Never
    retries: a second PUT could replace what the first one stored."""
    clock = asyncio.get_running_loop().time
    expires = clock() + timeout

    def left(limit: float = timeout) -> float:
        return max(0.0, min(limit, expires - clock()))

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
            for start in range(0, len(data), CHUNK):
                # An early answer is a refusal; the rest of the body would go nowhere.
                if answer.done():
                    break
                writer.write(http.send(h11.Data(data = data[start : start + CHUNK])))
                await asyncio.wait_for(writer.drain(), left(STALL_S))
            else:
                http.send(h11.EndOfMessage())
                sent = True
        except asyncio.TimeoutError:
            raise PutError("timeout") from None
        except (OSError, h11.ProtocolError):
            pass
        try:
            status = await asyncio.wait_for(answer, left() if sent else left(LAST_WORDS_S))
        except (asyncio.TimeoutError, PutError):
            # With the whole body sent, the object may well exist.
            raise PutError("unconfirmed" if sent else "connection_lost") from None
    finally:
        answer.cancel()
        if answer.done() and not answer.cancelled():
            answer.exception()
        writer.transport.abort()
    if 300 <= status < 400:
        raise PutError("redirect_refused", status)
    if not 200 <= status < 300:
        raise PutError("rejected", status)
    if not sent:
        raise PutError("unconfirmed")
    return status
