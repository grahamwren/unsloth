# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exact HTTPS origins, and the owner's fixed Tailscale address for one. A pin only says where an
origin is dialled: each direction keeps its own allowlist, and a pin never adds an origin to one."""

from __future__ import annotations

import ipaddress
import os
import re
from functools import lru_cache
from types import MappingProxyType
from typing import Mapping, NamedTuple

MEDIA_PINS_ENV = "UNSLOTH_STUDIO_MCP_MEDIA_PINS"
HTTPS_PORT = 443

_TAILNET = ipaddress.IPv4Network("100.64.0.0/10")
# Tailscale's own services, and a cloud metadata address, live here; never a peer.
_TAILNET_SERVICES = ipaddress.IPv4Network("100.100.100.0/24")
_ORIGIN = re.compile(r"https://([a-z0-9.-]{1,253})(?::([0-9]{1,5}))?", re.IGNORECASE)
_LABEL = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")


class MediaPinError(ValueError):
    """The message names the setting's rule, never its value."""


class HttpsOrigin(NamedTuple):
    host: str
    port: int = HTTPS_PORT


def parse_https_origin(text: str) -> HttpsOrigin:
    """``https://host[:port]`` and nothing else: no user, path, wildcard, IP address or bare name."""
    match = _ORIGIN.fullmatch(text)
    host = match.group(1).lower() if match else ""
    labels = host.split(".")
    # A last label with a digit first is how every spelling of an IPv4 address ends.
    if len(labels) < 2 or not all(map(_LABEL.fullmatch, labels)) or labels[-1][0].isdigit():
        raise MediaPinError("An origin is https:// and an exact host name, such as https://media.example.com.")
    port = int(match.group(2) or HTTPS_PORT)
    if not 1 <= port <= 65535:
        raise MediaPinError("An origin's port is 1 to 65535.")
    return HttpsOrigin(host, port)


def split_entries(raw: str) -> list[str]:
    return [entry.strip() for entry in raw.split(",") if entry.strip()]


def _pinned_ip(text: str) -> str:
    try:
        address = ipaddress.IPv4Address(text)
    except ValueError:
        address = None
    if address is None or address not in _TAILNET or address in _TAILNET_SERVICES:
        raise MediaPinError("A pin's address is one machine's Tailscale IPv4 address, in 100.64.0.0/10.")
    return str(address)


@lru_cache(maxsize = 8)
def parse_media_pins(raw: str) -> Mapping[HttpsOrigin, str]:
    """``https://host=100.x.y.z`` entries, comma separated. One bad entry refuses them all."""
    pins: dict[HttpsOrigin, str] = {}
    for entry in split_entries(raw):
        name, separator, address = entry.partition("=")
        if not separator:
            raise MediaPinError("A pin is https://host=100.x.y.z.")
        origin = parse_https_origin(name.strip())
        if origin.port != HTTPS_PORT:
            raise MediaPinError("A pinned origin uses port 443.")
        ip = _pinned_ip(address.strip())
        if pins.setdefault(origin, ip) != ip:
            raise MediaPinError("An origin is pinned to two addresses.")
    return MappingProxyType(pins)


def media_pins() -> Mapping[HttpsOrigin, str]:
    return parse_media_pins(os.environ.get(MEDIA_PINS_ENV, ""))
