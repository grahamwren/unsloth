# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from studio_mcp.addresses import Reach, reach


@pytest.mark.parametrize(
    "address",
    ["93.184.216.34", "2606:4700::1111", "64:ff9b::5db8:d822", "100.63.255.255", "100.128.0.1"],
)
def test_public(address):
    assert reach(address) is Reach.PUBLIC


@pytest.mark.parametrize(
    "address",
    [
        "10.96.0.10",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.1.1",
        "100.64.0.10",
        "100.127.1.2",
        "fd12:3456::1",
        "fd7a:115c:a1e0::1",
    ],
)
def test_lan_kubernetes_and_tailnet_addresses_are_private(address):
    assert reach(address) is Reach.PRIVATE


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.8.8.8",
        "::1",
        "0.0.0.0",
        "::",
        "169.254.169.254",
        "fe80::1%en0",
        # Metadata and platform services, some inside private or public ranges.
        "100.100.100.100",
        "100.100.100.200",
        "fd7a:115c:a1e0::53",
        "fd00:ec2::254",
        "fd20:ce::254",
        "fd00:42::42",
        "168.63.129.16",
        # IPv4 carried in IPv6.
        "::ffff:93.184.216.34",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.5",
        "64:ff9b::a00:1",
        "64:ff9b::7f00:1",
        "64:ff9b::a83f:8110",
        "2002:a00:1::",
        "fd7a:115c:a1e0:b1a:0:7:a9fe:a9fe",
        "198.18.0.7",
        "fdfe:dcba:9876::1",
        "192.0.2.1",
        "172.32.0.1%x",
        "224.0.1.1",
        "ff0e::1",
        "240.0.0.1",
        "255.255.255.255",
        "",
        "nonsense",
    ],
)
def test_never_dialled(address):
    assert reach(address) is None
