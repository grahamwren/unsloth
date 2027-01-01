# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from studio_mcp.media_pins import (
    MEDIA_PINS_ENV,
    HttpsOrigin,
    MediaPinError,
    media_pins,
    parse_https_origin,
    parse_media_pins,
)


def test_pins_map_exact_origins_to_one_address(monkeypatch):
    monkeypatch.delenv(MEDIA_PINS_ENV, raising = False)
    assert media_pins() == {}
    monkeypatch.setenv(
        MEDIA_PINS_ENV,
        " https://Media.Example.com=100.64.0.10, https://b.example.com:443=100.127.1.2,",
    )
    assert media_pins() == {
        HttpsOrigin("media.example.com"): "100.64.0.10",
        HttpsOrigin("b.example.com"): "100.127.1.2",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "https://media.example.com",
        "media.example.com=100.64.0.10",
        "http://media.example.com=100.64.0.10",
        "https://media.example.com:8443=100.64.0.10",
        "https://media.example.com/bucket=100.64.0.10",
        "https://user@media.example.com=100.64.0.10",
        "https://*.example.com=100.64.0.10",
        "https://100.64.0.10=100.64.0.10",
        # Outside 100.64.0.0/10, or a Tailscale service or metadata address inside it.
        "https://media.example.com=100.63.255.255",
        "https://media.example.com=100.128.0.1",
        "https://media.example.com=10.0.0.5",
        "https://media.example.com=127.0.0.1",
        "https://media.example.com=8.8.8.8",
        "https://media.example.com=100.100.100.100",
        "https://media.example.com=100.100.100.200",
        "https://media.example.com=fd7a:115c:a1e0::1",
        "https://media.example.com=100.64.0.0/16",
        "https://media.example.com=100.64.0.10=x",
        "https://media.example.com=100.64.0.10,https://media.example.com=100.64.0.11",
        "https://good.example.com=100.64.0.10,nonsense",
    ],
)
def test_one_bad_entry_refuses_every_pin_and_is_not_quoted(raw):
    with pytest.raises(MediaPinError) as error:
        parse_media_pins(raw)
    assert "100.64.0.1" not in str(error.value)


def test_origins_are_exact():
    assert parse_https_origin("HTTPS://Media.Example.COM") == ("media.example.com", 443)
    assert parse_https_origin("https://media.example.com:8443") == ("media.example.com", 8443)
    for bad in (
        "https://localhost",
        "https://media.example.com.",
        "https://media.example.com/",
        "https://media.example.com:0",
        "https://media.example.com:70000",
        "https://a..example.com",
        "https://127.1",
        "https://1.0x7f",
        "https://-a.example.com",
        "https://m\u00e9dia.example.com",
        "",
    ):
        with pytest.raises(MediaPinError):
            parse_https_origin(bad)
