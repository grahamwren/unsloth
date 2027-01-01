# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which resolved addresses an MCP media transfer may dial. Whether a caller may use a private one is
the transfer's own decision; an address that is neither public nor private is never dialled."""

from __future__ import annotations

import ipaddress
from enum import Enum
from typing import Optional

TAILNET = ipaddress.IPv4Network("100.64.0.0/10")
# Tailscale's own services, and a cloud metadata address, live here; never a peer.
TAILNET_SERVICES = ipaddress.IPv4Network("100.100.100.0/24")

# LAN, Kubernetes pods and services, and tailnet peers.
_PRIVATE = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    TAILNET,
    ipaddress.ip_network("fc00::/7"),
)
# Inside the ranges above, or public, but a platform's own endpoint and never a media server.
_NEVER = (
    TAILNET_SERVICES,
    ipaddress.ip_network("168.63.129.16/32"),  # Azure's host agent
    ipaddress.ip_network("fd7a:115c:a1e0::53/128"),  # Tailscale DNS
    ipaddress.ip_network("fd7a:115c:a1e0:b1a::/64"),  # Tailscale 4via6, which can carry any IPv4
    ipaddress.ip_network("fd00:ec2::/32"),  # AWS metadata
    ipaddress.ip_network("fd20:ce::/32"),  # Google Cloud metadata
    ipaddress.ip_network("fd00:42::42/128"),  # Scaleway metadata
    ipaddress.ip_network("fdfe:dcba:9876::/64"),  # a local proxy's fake addresses
)
_GLOBAL_V6 = ipaddress.ip_network("2000::/3")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class Reach(Enum):
    PUBLIC = "public"
    PRIVATE = "private"


def reach(address: str) -> Optional[Reach]:
    """None for loopback, link-local, metadata, platform services and anything else never dialled."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return None
    if any(ip in network for network in _NEVER):
        return None
    if any(ip in network for network in _PRIVATE):
        return Reach.PRIVATE
    if ip.version == 6:
        if ip in _NAT64:
            # A translated private address would skip the rules for private ones.
            carried = reach(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
            return carried if carried is Reach.PUBLIC else None
        if ip not in _GLOBAL_V6 or ip.sixtofour is not None or ip.teredo is not None:
            return None
    return Reach.PUBLIC if ip.is_global and not ip.is_multicast and not ip.is_reserved else None
