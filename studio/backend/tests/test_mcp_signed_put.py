# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The upload transport against a real TLS server on loopback; nothing leaves this computer."""

from __future__ import annotations

import asyncio
import datetime
import ssl
from dataclasses import replace

import pytest

from studio_mcp import signed_put
from studio_mcp.media_pins import MediaPinError, parse_media_pins
from studio_mcp.signed_put import PutError, parse_destination, parse_origin

HOST = "storage.example.com"
# Where test_mcp_upload_redirects.py hands uploads off to.
OBJECTS_HOST = "objects.example.com"
PIN = "100.64.0.10"
# Escapes, case and order a normalizing client would change.
TARGET = "/my-bucket/a%2Fb%2fc//../fox.png?X-Amz-Signature=ab%2B%2f&X-Amz-Expires=60&empty=&a=1+2"
URL = f"https://{HOST}{TARGET}"
# Before any test swaps it.
OPEN_CONNECTION = asyncio.open_connection
OK = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"


@pytest.fixture(scope = "module")
def certificate(tmp_path_factory):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days = 1))
        .not_valid_after(now + datetime.timedelta(days = 1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(HOST), x509.DNSName(OBJECTS_HOST)]),
            critical = False,
        )
        .add_extension(x509.BasicConstraints(ca = True, path_length = None), critical = True)
        # macOS, whose trust store Studio uses there, insists on it.
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical = False)
        .sign(key, hashes.SHA256())
    )
    folder = tmp_path_factory.mktemp("tls")
    (folder / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (folder / "key.pem").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return folder


class Storage:
    """Reads one request, answers with ``answer`` and records what came over the wire."""

    def __init__(
        self,
        folder,
        answer = OK,
        *,
        early = False,
        hang = False,
    ):
        self.answer, self.early, self.hang = answer, early, hang
        self.head, self.body, self.sni, self.connections = b"", b"", None, 0
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        # Under truststore, the plain context inside: the wrapper would verify the client.
        self.context = getattr(context, "_ctx", context)
        self.context.sslobject_class = ssl.SSLObject
        self.context.load_cert_chain(folder / "cert.pem", folder / "key.pem")
        self.context.sni_callback = lambda _sock, name, _ctx: setattr(self, "sni", name)

    async def handle(self, reader, writer):
        self.connections += 1
        try:
            self.head = await reader.readuntil(b"\r\n\r\n")
            length = next(
                int(line.split(b":")[1])
                for line in self.head.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            if not self.early:
                self.body = await reader.readexactly(length)
            if self.hang:
                await asyncio.sleep(30)
            writer.write(self.answer)
            await writer.drain()
            if self.early:
                await reader.read()
        except (OSError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


def upload(
    monkeypatch,
    storage,
    *,
    url = URL,
    data = b"png",
    pins = None,
    resolved = None,
    private = False,
    timeout = 10,
):
    """PUT with the real client; only the dialled address is swapped for the loopback server's."""
    dialled, looked_up = [], []

    async def run():
        server = await asyncio.start_server(storage.handle, "127.0.0.1", 0, ssl = storage.context)
        port = server.sockets[0].getsockname()[1]

        async def connect(address, asked, **kwargs):
            dialled.append((address, asked, kwargs["server_hostname"]))
            return await OPEN_CONNECTION("127.0.0.1", port, **kwargs)

        async def lookup(host, port, **kwargs):
            looked_up.append(host)
            return [(0, 0, 0, "", (address, port)) for address in resolved or ["93.184.216.34"]]

        monkeypatch.setattr(signed_put.asyncio, "open_connection", connect)
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup, raising = False)
        try:
            destination = replace(parse_destination(url, pins or {}), private_allowed = private)
            return await signed_put.put(destination, data, "image/png", timeout = timeout)
        finally:
            server.close()

    try:
        outcome = asyncio.run(run())
    except PutError as exc:
        outcome = (exc.code, exc.http_status)
        assert exc.__cause__ is None and "X-Amz" not in repr(exc)
    return outcome, dialled, looked_up


@pytest.fixture
def trusted(certificate, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate / "cert.pem"))
    return certificate


def test_the_request_is_exact_and_carries_nothing_extra(monkeypatch, trusted):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    storage, data = Storage(trusted), bytes(range(256)) * 1024
    outcome, dialled, _ = upload(monkeypatch, storage, data = data)
    assert outcome == 200 and storage.body == data and storage.sni == HOST
    assert dialled == [("93.184.216.34", 443, HOST)]
    line, *headers = storage.head.decode().strip().split("\r\n")
    assert line == f"PUT {TARGET} HTTP/1.1"
    assert sorted(h.lower() for h in headers) == sorted(
        [
            f"host: {HOST}",
            "content-type: image/png",
            f"content-length: {len(data)}",
            "connection: close",
        ]
    )


def test_a_pin_skips_dns_for_its_origin_and_keeps_host_sni_and_tls(monkeypatch, trusted):
    pins = parse_media_pins(f"https://{HOST}={PIN}")
    storage = Storage(trusted)
    outcome, dialled, looked_up = upload(monkeypatch, storage, pins = pins)
    assert outcome == 200 and looked_up == []
    assert dialled == [(PIN, 443, HOST)] and storage.sni == HOST
    assert f"Host: {HOST}\r\n".lower() in storage.head.decode().lower()
    assert storage.head.startswith(f"PUT {TARGET} HTTP/1.1\r\n".encode())


def test_a_pin_does_not_cover_another_host_or_port(monkeypatch, trusted):
    pins = parse_media_pins(f"https://{HOST}={PIN}")
    for url in (f"https://other.example.com{TARGET}", f"https://{HOST}:8443{TARGET}"):
        assert parse_destination(url, pins).pin is None
        storage = Storage(trusted)
        outcome, dialled, looked_up = upload(
            monkeypatch, storage, url = url, pins = pins, resolved = [PIN]
        )
        assert outcome == ("private_refused", None) and looked_up and not dialled


def test_a_pinned_server_still_needs_a_valid_certificate(monkeypatch, certificate):
    pins = parse_media_pins(f"https://{HOST}={PIN}")
    storage = Storage(certificate)
    outcome, _, _ = upload(monkeypatch, storage, pins = pins)
    assert outcome == ("tls_failed", None) and storage.head == b""


def test_a_certificate_for_another_name_is_refused(monkeypatch, trusted):
    pins = parse_media_pins(f"https://other.example.com={PIN}")
    storage = Storage(trusted)
    outcome, _, _ = upload(
        monkeypatch, storage, url = f"https://other.example.com{TARGET}", pins = pins
    )
    assert outcome == ("tls_failed", None) and storage.head == b""


@pytest.mark.parametrize(
    "answer,expected",
    [
        (b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n", 201),
        (b"HTTP/1.1 100 Continue\r\n\r\n" + OK, 200),
        (b"HTTP/1.1 307 Moved\r\nLocation: https://x.example/\r\n\r\n", ("redirect_refused", 307)),
        (b"HTTP/1.1 403 Forbidden\r\nContent-Length: 3\r\n\r\nsig", ("rejected", 403)),
        (b"HTTP/1.1 503 Slow Down\r\nContent-Length: 0\r\n\r\n", ("rejected", 503)),
        (b"", ("unconfirmed", None)),
        (b"nonsense\r\n\r\n", ("unconfirmed", None)),
        (b"HTTP/1.1 200 OK\r\nX: " + b"x" * 200_000, ("unconfirmed", None)),
    ],
)
def test_answers(monkeypatch, trusted, answer, expected):
    storage = Storage(trusted, answer)
    outcome, _, _ = upload(monkeypatch, storage)
    assert outcome == expected and storage.connections == 1


def test_an_early_refusal_stops_the_body(monkeypatch, trusted):
    storage = Storage(trusted, b"HTTP/1.1 403 No\r\nContent-Length: 0\r\n\r\n", early = True)
    outcome, _, _ = upload(monkeypatch, storage, data = b"x" * (32 * 1024 * 1024))
    assert outcome in (("rejected", 403), ("connection_lost", None))


def test_no_answer_in_time_is_unconfirmed(monkeypatch, trusted):
    outcome, _, _ = upload(monkeypatch, Storage(trusted, hang = True), timeout = 1)
    assert outcome == ("unconfirmed", None)


@pytest.mark.parametrize("private", [True, False])
@pytest.mark.parametrize(
    "addresses",
    [
        ["127.0.0.1"],
        ["::1"],
        ["93.184.216.34", "169.254.169.254"],
        [PIN, "127.0.0.1"],
        ["10.0.0.5", "fe80::1"],
        ["100.100.100.100"],
    ],
)
def test_one_unsafe_address_refuses_the_name(monkeypatch, trusted, addresses, private):
    outcome, dialled, _ = upload(monkeypatch, Storage(trusted), resolved = addresses, private = private)
    assert outcome == ("address_refused", None) and not dialled


@pytest.mark.parametrize("addresses", [["10.0.0.5"], [PIN], ["93.184.216.34", "10.0.0.5"]])
def test_a_private_address_needs_permission_and_is_dialled_from_one_lookup(
    monkeypatch, trusted, addresses
):
    outcome, dialled, _ = upload(monkeypatch, Storage(trusted), resolved = addresses)
    assert outcome == ("private_refused", None) and not dialled
    storage = Storage(trusted)
    outcome, dialled, looked_up = upload(monkeypatch, storage, resolved = addresses, private = True)
    assert outcome == 200 and looked_up == [HOST] and storage.sni == HOST
    assert dialled == [(addresses[0], 443, HOST)]
    assert f"host: {HOST}\r\n" in storage.head.decode().lower()


@pytest.mark.parametrize(
    "url",
    [
        f"http://{HOST}/a",
        f"https://user@{HOST}/a",
        f"https://user:pw@{HOST}/a",
        f"https://{HOST}/a#b",
        f"https://{HOST}/a b",
        f"https://{HOST}/a\r\nX: y",
        f"https://{HOST}/é",
        f"https://{HOST}\\@evil.example/a",
        f"https://{HOST}",
        f"https://{HOST}/",
        f"https://{HOST}/?X-Amz-Signature=a",
        f"https://{HOST}:0/a",
        f"https://{HOST}:99999/a",
        "https://[::1]/a",
        f"https://{HOST}./a",
        f"https://{HOST}/" + "a" * signed_put.MAX_URL_CHARS,
        "/etc/passwd",
        "",
        None,
        7,
    ],
)
def test_refused_urls(url):
    assert parse_destination(url) is None


def test_a_destination_never_prints_its_url():
    destination = parse_destination(URL, {(HOST, 443): PIN})
    assert not any(part in repr(destination) for part in ("Amz", HOST, PIN))


def test_origins_are_exact():
    assert (
        parse_origin(f"https://{HOST.upper()}:443")
        == parse_origin(f"https://{HOST}")
        == (HOST, 443)
    )
    for text in (
        f"http://{HOST}",
        f"https://{HOST}/",
        "https://*.example.com",
        HOST,
        "https://",
        "*",
    ):
        assert parse_origin(text) is None, text


def test_pins_take_one_hostname_and_a_tailscale_ipv4():
    assert parse_media_pins(f"https://{HOST}={PIN}") == {(HOST, 443): PIN}
    assert parse_media_pins("https://a.example=100.127.255.254")
    for text in (
        f"https://{HOST}",
        f"https://{HOST}=",
        f"{HOST}={PIN}",
        f"http://{HOST}={PIN}",
        f"https://{HOST}:8443={PIN}",
        f"https://{HOST}/={PIN}",
        f"https://*.example.com={PIN}",
        f"https://100.64.0.11={PIN}",
        f"https://{HOST}={PIN}:443",
        f"https://{HOST}=100.128.0.1",
        f"https://{HOST}=100.63.255.255",
        f"https://{HOST}=10.0.0.1",
        f"https://{HOST}=127.0.0.1",
        f"https://{HOST}=93.184.216.34",
        f"https://{HOST}=fd7a:115c:a1e0::1",
        f"https://{HOST}=::ffff:{PIN}",
        f"https://{HOST}=other.example.com",
    ):
        with pytest.raises(MediaPinError):
            parse_media_pins(text)
