# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image links over the real MCP transport and a real TLS server on loopback. Only name lookup and
the last dial are replaced, so the pinned address, SNI, certificate and raw request are the real ones."""

import asyncio
import datetime
import inspect
import io
import json
import logging
import socket
import ssl
import threading
import time

import pytest
from PIL import Image

import mcp_server
from core.inference import tools as inference_tools
from studio_mcp import image_urls
from studio_mcp.inputs import ImageInput, takes_image_urls
from studio_mcp.media_pins import MEDIA_PINS_ENV
from studio_mcp.profile import AGENT, CHAT

from .mcp_harness import (
    JPEG,
    REMOTE,
    bodies,
    call_to,
    data_url,
    fake_studio,
    make_caller,
    run_tool,
    session,
)

HOST = "media.example.com"
ORIGIN = f"https://{HOST}"
PUBLIC_IP = "93.184.216.34"
PIN = "100.64.0.10"
SECRET = "X-Amz-Signature=5ec2e7"
# Path-style S3: encoded slashes, dot segments, "//", an empty value and order all have to survive.
TARGET = f"/bucket/a%2Fb//../c%20d+e;v=1/cat.png?X-Amz-Credential=k%2F20260101&{SECRET}&x-id=GetObject&e=&&t=%7E~"
URL = ORIGIN + TARGET
TAGS = "/v1/images/tags"
TAGGED = {"model": "m", "tags": [{"label": "cat", "score": 0.9}], "ratings": []}


# Studio swaps in truststore's context, which asks the operating system and cannot serve.
_OpenSSLContext = getattr(inspect.getmodule(ssl.SSLContext), "_original_SSLContext", ssl.SSLContext)


def _picture(size = (40, 20), fmt = "PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format = fmt)
    return buffer.getvalue()


PICTURE = _picture()


def _answer(
    body = PICTURE,
    status = "200 OK",
    *headers,
    length = None,
):
    length = len(body) if length is None else length
    lines = [f"HTTP/1.1 {status}", f"Content-Length: {length}", *headers, "", ""]
    return "\r\n".join(lines).encode() + body


@pytest.fixture(scope = "module")
def certificate(tmp_path_factory):
    """(the CA to trust, the server's chain and key)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key, key = (ec.generate_private_key(ec.SECP256R1()) for _ in range(2))
    ca_name, name = (
        x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, text)])
        for text in ("Test CA", HOST)
    )

    def issue(subject, public_key, *extensions):
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(ca_name)
            .public_key(public_key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days = 1))
            .not_valid_after(now + datetime.timedelta(days = 1))
        )
        for extension, critical in extensions:
            builder = builder.add_extension(extension, critical = critical)
        return builder.sign(ca_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)

    # Python 3.13 checks chains strictly: key usage and key identifiers are required.
    signing = dict.fromkeys(
        (
            "digital_signature",
            "content_commitment",
            "key_encipherment",
            "data_encipherment",
            "key_agreement",
            "encipher_only",
            "decipher_only",
        ),
        False,
    )
    ca = issue(
        ca_name,
        ca_key.public_key(),
        (x509.BasicConstraints(ca = True, path_length = None), True),
        (x509.KeyUsage(key_cert_sign = True, crl_sign = True, **signing), True),
        (x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False),
    )
    leaf = issue(
        name,
        key.public_key(),
        (x509.SubjectAlternativeName([x509.DNSName(HOST)]), False),
        # macOS, whose own trust store Studio uses, asks for this one.
        (x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), False),
        (x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False),
    )
    folder = tmp_path_factory.mktemp("tls")
    (folder / "ca.pem").write_bytes(ca)
    (folder / "server.pem").write_bytes(
        leaf
        + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return folder / "ca.pem", folder / "server.pem"


class MediaHost:
    """Answers each connection with ``answer`` and records what reached it."""

    def __init__(self, certificate):
        self.answer = _answer()
        self.requests, self.sni, self.dialled, self.lookups = [], [], [], []
        self.addresses = [PUBLIC_IP]
        context = _OpenSSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate[1])
        context.sni_callback = lambda _sock, name, _context: self.sni.append(name)
        self._context = context
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target = self._serve, daemon = True).start()

    def _serve(self):
        while True:
            try:
                raw, _peer = self._listener.accept()
            except OSError:
                return
            threading.Thread(target = self._reply, args = (raw,), daemon = True).start()

    def _reply(self, raw):
        try:
            with self._context.wrap_socket(raw, server_side = True) as sock:
                request = b""
                while b"\r\n\r\n" not in request:
                    chunk = sock.recv(65536)
                    if not chunk:
                        return
                    request += chunk
                self.requests.append(request.decode("latin-1"))
                if callable(self.answer):
                    self.answer(sock)
                else:
                    sock.sendall(self.answer)
        except OSError:
            pass

    def close(self):
        self._listener.close()


@pytest.fixture
def media(monkeypatch, certificate):
    host = MediaHost(certificate)
    dial, lookup = socket.create_connection, socket.getaddrinfo

    def create_connection(address, *args, **kwargs):
        if address[0] in (PUBLIC_IP, PIN, *host.addresses):
            host.dialled.append(address)
            address = ("127.0.0.1", host.port)
        return dial(address, *args, **kwargs)

    def getaddrinfo(name, port, *args, **kwargs):
        if name != HOST:
            return lookup(name, port, *args, **kwargs)
        host.lookups.append(name)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in host.addresses]

    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    # Verifies the chain and the name by default.
    trusting = _OpenSSLContext(ssl.PROTOCOL_TLS_CLIENT)
    trusting.load_verify_locations(certificate[0])
    monkeypatch.setattr(inference_tools, "_tls_ctx", trusting)
    # A proxy would see the link; it must not be asked.
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, ORIGIN)
    monkeypatch.delenv(MEDIA_PINS_ENV, raising = False)
    yield host
    host.close()


def _tag(
    monkeypatch,
    url = URL,
    **client,
):
    return run_tool(
        monkeypatch, {("POST", TAGS): TAGGED}, "tag_image", {"image": {"url": url}}, **client
    )


def _refused(result, studio):
    assert result["isError"] is True and studio.state.calls == [], result
    text = json.dumps(result)
    assert HOST not in text and "Signature" not in text and "bucket" not in text, text
    return result["content"][0]["text"]


def _fetch(max_bytes = 1024 * 1024, caller = None):
    return asyncio.run(image_urls.fetch_image(caller or make_caller(), URL, max_bytes))


def test_a_signed_link_is_fetched_once_with_its_path_and_query_untouched(
    monkeypatch, media, caplog
):
    caplog.set_level(logging.DEBUG)
    result, studio = _tag(monkeypatch, **REMOTE)
    assert result["isError"] is False, result
    assert bodies(studio, TAGS)[0]["image"] == data_url(PICTURE, "image/png")
    # The one forwarded call: nothing was added to a gallery.
    assert [call[1] for call in studio.state.calls] == [TAGS]
    (request,) = media.requests
    line, *headers = request.rstrip().split("\r\n")
    assert line == f"GET {TARGET} HTTP/1.1"
    assert {h.split(":")[0].lower() for h in headers} == {
        "host",
        "user-agent",
        "accept",
        "accept-encoding",
        "connection",
    }
    assert f"Host: {HOST}" in headers
    assert media.sni == [HOST] and media.dialled == [(PUBLIC_IP, 443)] and media.lookups == [HOST]
    assert "5ec2e7" not in caplog.text and "bucket" not in caplog.text


def test_a_pinned_origin_is_dialled_at_its_address_without_dns(monkeypatch, media):
    monkeypatch.setenv(MEDIA_PINS_ENV, f"{ORIGIN}={PIN}")
    result, _studio = _tag(monkeypatch)
    assert result["isError"] is False, result
    assert media.dialled == [(PIN, 443)] and media.lookups == [] and media.sni == [HOST]
    assert f"GET {TARGET} HTTP/1.1\r\nHost: {HOST}\r\n" in media.requests[0]


@pytest.mark.parametrize("origins", ["", "https://other.example.com"])
def test_a_pin_alone_never_grants_access(monkeypatch, media, origins):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, origins)
    monkeypatch.setenv(MEDIA_PINS_ENV, f"{ORIGIN}={PIN}")
    message = _refused(*_tag(monkeypatch))
    assert message == (image_urls.NOT_ALLOWED if origins else image_urls.OFF)
    assert media.dialled == media.lookups == []


def test_a_pin_covers_only_its_own_origin(monkeypatch, media):
    monkeypatch.setenv(MEDIA_PINS_ENV, f"https://other.example.com={PIN}")
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"{ORIGIN}, {ORIGIN}:8443")
    assert _tag(monkeypatch)[0]["isError"] is False
    # Nor another port of the pinned host.
    monkeypatch.setenv(MEDIA_PINS_ENV, f"{ORIGIN}={PIN}")
    assert _tag(monkeypatch, f"{ORIGIN}:8443/a.png")[0]["isError"] is False
    assert media.dialled == [(PUBLIC_IP, 443), (PUBLIC_IP, 8443)] and len(media.lookups) == 2


PRIVATE = [[PIN], ["10.0.0.5"], ["192.168.1.9"], ["fd7a:115c:a1e0::1"], [PUBLIC_IP, "10.0.0.5"]]
UNSAFE = [
    ["127.0.0.1"],
    ["::1"],
    ["169.254.169.254"],
    ["198.18.0.7"],
    ["100.100.100.100"],
    ["fd00:ec2::254"],
    ["::ffff:10.0.0.5"],
    ["64:ff9b::a00:5"],
    ["2002:a00:5::1"],
    [PUBLIC_IP, "127.0.0.1"],
    ["10.0.0.5", "169.254.169.254"],
]


@pytest.mark.parametrize("addresses", PRIVATE)
def test_an_exact_origin_may_resolve_to_a_private_address(monkeypatch, media, addresses):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"*,{ORIGIN}")
    media.addresses = addresses
    result, _studio = _tag(monkeypatch, **REMOTE)
    assert result["isError"] is False, result
    assert media.dialled == [(addresses[0], 443)] and media.lookups == [HOST]
    assert media.sni == [HOST]
    assert f"GET {TARGET} HTTP/1.1\r\nHost: {HOST}\r\n" in media.requests[0]


@pytest.mark.parametrize("origins", ["*", ORIGIN, f"*,{ORIGIN}"])
@pytest.mark.parametrize("addresses", UNSAFE)
def test_one_unsafe_address_refuses_any_origin(monkeypatch, media, addresses, origins):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, origins)
    media.addresses = addresses
    assert _refused(*_tag(monkeypatch)) == image_urls.ADDRESS_REFUSED
    assert media.dialled == [] and len(media.lookups) == 1


@pytest.mark.parametrize("url", [URL, f"{ORIGIN}:8443/a.png"])
def test_the_star_allows_any_public_origin(monkeypatch, media, url):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, "*,https://objects.example.com")
    result, _studio = _tag(monkeypatch, url)
    assert result["isError"] is False, result
    assert media.lookups == [HOST] and len(media.dialled) == 1


@pytest.mark.parametrize("addresses", PRIVATE)
def test_the_star_never_reaches_a_private_address(monkeypatch, media, addresses):
    # Neither a pin, nor the same host listed on another port, widens it.
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"*,{ORIGIN}:8443")
    monkeypatch.setenv(MEDIA_PINS_ENV, f"{ORIGIN}={PIN}")
    media.addresses = addresses
    assert _refused(*_tag(monkeypatch)) == image_urls.ADDRESS_REFUSED
    assert media.dialled == []


@pytest.mark.parametrize(
    "entry", ["**", "https://*", "*.example.com", "https://*.example.com", "*:443"]
)
def test_the_star_stands_alone(monkeypatch, media, entry):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"*,{entry}")
    assert _refused(*_tag(monkeypatch)) == image_urls.MISCONFIGURED


def test_the_star_follows_no_redirect(monkeypatch, media):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, "*")
    media.answer = _answer(b"", "307 Temporary Redirect", f"Location: {ORIGIN}/b.png")
    assert _refused(*_tag(monkeypatch)) == image_urls.REDIRECTED
    assert len(media.requests) == 1


@pytest.mark.parametrize("name", [image_urls.IMAGE_URL_ORIGINS_ENV, MEDIA_PINS_ENV])
def test_a_bad_setting_turns_links_off_and_logs_no_value(monkeypatch, media, caplog, name):
    monkeypatch.setenv(name, "https://*.internal-name.example")
    assert _refused(*_tag(monkeypatch)) == image_urls.MISCONFIGURED
    assert "internal-name" not in caplog.text and media.dialled == []


@pytest.mark.parametrize(
    "url",
    [
        f"http://{HOST}/a.png",
        f"https://user:pw@{HOST}/a.png",
        f"https://{HOST}\\@evil.example/a.png",
        f"https://{HOST}/a b.png",
        f"https://{HOST}/a\r\nX: y",
        f"https://{HOST}/\u00e9.png",
        f" https://{HOST}/a.png",
        "https://93.184.216.34/a.png",
        "https://[::1]/a.png",
        "https://localhost/a.png",
        "file:///etc/passwd",
        f"https://{HOST}/{'a' * 8192}",
    ],
)
def test_other_links_are_refused_before_any_lookup(monkeypatch, media, url):
    assert _refused(*_tag(monkeypatch, url)) == image_urls.BAD_URL
    assert media.lookups == media.dialled == []


@pytest.mark.parametrize(
    "url", [f"https://sub.{HOST}/a", f"https://{HOST}.evil.example/a", f"https://{HOST}:444/a"]
)
def test_the_origin_match_is_exact(monkeypatch, media, url):
    assert _refused(*_tag(monkeypatch, url)) == image_urls.NOT_ALLOWED


def test_the_target_keeps_odd_but_legal_spellings():
    for url, target in (
        ("https://a.example.com", "/"),
        ("https://a.example.com?x=1", "/?x=1"),
        ("https://A.example.com/b?", "/b?"),
        ("https://a.example.com/b?q#frag", "/b?q"),
    ):
        parsed = image_urls.parse_url(url)
        assert parsed.origin.host == "a.example.com" and parsed.target == target


@pytest.mark.parametrize("origins", [ORIGIN, "*"])
def test_the_owners_blocked_websites_win(monkeypatch, media, origins):
    from utils import network_firewall

    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, origins)
    monkeypatch.setattr(network_firewall, "blocked_domains", lambda: ("example.com",))
    assert _refused(*_tag(monkeypatch)) == image_urls.NOT_ALLOWED


@pytest.mark.parametrize(
    "answer,message",
    [
        (_answer(b"", "302 Found", "Location: https://127.0.0.1/x"), "redirect"),
        (_answer(b"no", "403 Forbidden"), "HTTP 403. A signed link may have expired."),
        (_answer(b"no", "500 Oops"), "HTTP 500."),
        (_answer(PICTURE, "206 Partial Content"), "HTTP 206."),
        (_answer(PICTURE, "200 OK", "Content-Encoding: gzip"), "compressed"),
        (_answer(b"", length = 6 * 1024 * 1024 + 1), "larger than 6 MiB"),
        (_answer(length = len(PICTURE) + 9), "ended before"),
        (_answer(b"<html>not a picture</html>"), "Images must be PNG, JPEG"),
        (_answer(_picture(fmt = "WEBP")), "Images must be PNG, JPEG"),
        (_answer(JPEG), "could not be read"),
        (_answer(_picture((4097, 1))), "4096 px per side"),
        (_answer(_picture((4000, 3001))), "12,000,000 pixels"),
        (b"garbage\r\n\r\n", "connection failed"),
        (b"", "connection failed"),
    ],
)
def test_a_bad_answer_is_an_error_without_the_link(monkeypatch, media, answer, message):
    media.answer = answer
    assert message in _refused(*_tag(monkeypatch))
    assert len(media.requests) == 1


def test_an_undeclared_length_is_still_capped(media):
    body = b"%x\r\n" % 4096 + b"x" * 4096 + b"\r\n"
    media.answer = (
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + body * 8 + b"0\r\n\r\n"
    )
    assert len(_fetch(64 * 1024)) == 8 * 4096
    with pytest.raises(Exception, match = "larger than"):
        _fetch(8 * 4096 - 1)


def test_an_untrusted_or_misnamed_certificate_is_refused(monkeypatch, media):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, "https://other.example.com")
    monkeypatch.setenv(MEDIA_PINS_ENV, f"https://other.example.com={PIN}")
    assert _refused(*_tag(monkeypatch, "https://other.example.com/a.png")) == image_urls.BAD_TLS
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, ORIGIN)
    monkeypatch.setattr(inference_tools, "_tls_ctx", ssl.create_default_context())
    assert _refused(*_tag(monkeypatch)) == image_urls.BAD_TLS
    assert media.requests == []


@pytest.mark.parametrize("start", [b"HTTP/1.1 200 OK\r\nX-Slow: ", _answer(b"", length = 1000)])
def test_a_server_that_trickles_is_cut_off_at_the_deadline(monkeypatch, media, start):
    monkeypatch.setattr(image_urls, "FETCH_TIMEOUT_S", 0.6)

    def trickle(sock):
        sock.sendall(start)
        for _ in range(100):
            time.sleep(0.05)
            sock.sendall(b"x")

    media.answer = trickle
    began = time.monotonic()
    with pytest.raises(Exception, match = "did not finish"):
        _fetch()
    assert time.monotonic() - began < 2.5


def test_managed_accounts_reach_a_pin_only_when_the_owner_allows_private_addresses(
    monkeypatch, media
):
    from utils import managed_provider_url_settings as settings

    managed = make_caller(account_id = "acct-2")
    assert _fetch(caller = managed) == PICTURE
    monkeypatch.setenv(MEDIA_PINS_ENV, f"{ORIGIN}={PIN}")
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: False)
    with pytest.raises(Exception, match = "managed account"):
        _fetch(caller = managed)
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: True)
    assert _fetch(caller = managed) == PICTURE


def test_managed_accounts_reach_private_dns_only_when_the_owner_allows_it(monkeypatch, media):
    from utils import managed_provider_url_settings as settings

    managed = make_caller(account_id = "acct-2")
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"*,{ORIGIN}")
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: False)
    assert _fetch(caller = managed) == PICTURE
    media.dialled.clear()
    for addresses in PRIVATE:
        media.addresses = addresses
        with pytest.raises(Exception, match = "managed account"):
            _fetch(caller = managed)
    assert media.dialled == []
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: True)
    assert _fetch(caller = managed) == PICTURE
    # The permission covers origins the owner named, not the star.
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, "*")
    with pytest.raises(Exception, match = "may not use"):
        _fetch(caller = managed)


def test_a_chat_neither_sees_nor_may_use_links(monkeypatch, media):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, f"*,{ORIGIN}")
    tools = asyncio.run(mcp_server.create_studio_mcp(CHAT).list_tools())
    assert not [tool.name for tool in tools if takes_image_urls(tool.parameters)]
    assert "gallery_id" in json.dumps(next(t for t in tools if t.name == "tag_image").parameters)
    with pytest.raises(Exception, match = "chat cannot fetch"):
        _fetch(caller = make_caller(profile = CHAT))
    assert media.lookups == []


IMAGE_TOOLS = {
    "tag_image",
    "segment_image",
    "segment_and_upload",
    "chat",
    "system_one",
    "generate_image",
    "generate_video",
    "datasets",
}


@pytest.mark.parametrize("on", [ORIGIN, "*", ""])
def test_image_tools_disclose_external_reads_and_writes(monkeypatch, media, on):
    monkeypatch.setenv(image_urls.IMAGE_URL_ORIGINS_ENV, on)
    tools = {t.name: t for t in asyncio.run(mcp_server.create_studio_mcp(AGENT).list_tools())}
    assert {
        name for name, tool in tools.items() if takes_image_urls(tool.parameters)
    } == IMAGE_TOOLS
    for name in IMAGE_TOOLS:
        can_upload = name in {"segment_and_upload", "generate_image"}
        assert tools[name].annotations.openWorldHint is (bool(on) or can_upload), name
    assert tools["tag_image"].annotations.readOnlyHint is True
    assert tools["studio_status"].annotations.openWorldHint is False
    # The shared annotation constants are not edited in place.
    assert mcp_server.vision.READ_ONLY.openWorldHint is False


LINK = {"url": URL}
SEGMENTED = {"model": "m", "width": 40, "height": 20, "segments": []}
VIDEO = {"id": "v", "status": "queued"}
USES = [
    ("segment_image", {"image": LINK, "labels": ["cat"]}, "/v1/images/segments", SEGMENTED, 1),
    ("chat", {"prompt": "x", "images": [LINK, LINK]}, "/v1/chat/completions", {}, 2),
    (
        "system_one",
        {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}, "images": [LINK]},
        "/v1/systemone",
        {"answers": {}},
        1,
    ),
    (
        "generate_image",
        {"prompt": "x", "init_image": LINK, "mask_image": LINK, "reference_images": [LINK]},
        "/api/inference/images/generate",
        {},
        3,
    ),
    (
        "generate_video",
        {"prompt": "x", "first_frame": LINK, "last_frame": LINK},
        "/v1/videos",
        VIDEO,
        2,
    ),
    ("generate_video", {"prompt": "x", "reference_images": [LINK]}, "/v1/videos", VIDEO, 1),
]


@pytest.mark.parametrize("tool,args,route,answer,count", USES)
def test_every_image_tool_sends_the_fetched_bytes_never_the_link(
    monkeypatch, media, tool, args, route, answer, count
):
    _result, studio = run_tool(monkeypatch, {("POST", route): answer}, tool, args)
    sent = call_to(studio, route)[3].decode()
    assert sent.count(data_url(PICTURE, "image/png")) == count == len(media.requests)
    assert HOST not in sent


def test_a_dataset_takes_links(monkeypatch, media):
    route = "/api/train/diffusion/dataset"
    args = {"action": "upload_images", "name": "a", "images": [LINK]}
    result, studio = run_tool(monkeypatch, {("POST", route): {"name": "a"}}, "datasets", args)
    assert result["isError"] is False, result
    body = call_to(studio, route)[3]
    assert PICTURE in body and HOST.encode() not in body


def test_one_call_takes_a_bounded_number_of_links(monkeypatch, media):
    args = {"prompt": "x", "images": [LINK] * 65}
    result, studio = run_tool(monkeypatch, {}, "chat", args)
    assert "at most 64 image links" in _refused(result, studio)
    assert media.lookups == []


@pytest.mark.parametrize(
    "image",
    [
        {"url": URL, "gallery_id": "a"},
        {"url": URL, "frame": 3},
        {"url": URL, "typo": 1},
        {"url": [URL]},
        {"image_url": URL},
        URL,
    ],
)
def test_a_refused_argument_does_not_quote_the_link(monkeypatch, media, image, caplog):
    result, studio = run_tool(monkeypatch, {}, "tag_image", {"image": image})
    assert "image" in _refused(result, studio)
    assert "5ec2e7" not in caplog.text


def test_a_link_is_one_source_and_stays_out_of_reprs():
    assert "5ec2e7" not in repr(ImageInput(url = URL))
    assert ImageInput(url = " ", gallery_id = "a").url is None


def test_existing_sources_need_no_setting(monkeypatch, media):
    monkeypatch.delenv(image_urls.IMAGE_URL_ORIGINS_ENV)
    with session(monkeypatch, fake_studio({("POST", TAGS): TAGGED})) as call:
        inline = {"data_url": data_url(PICTURE, "image/png")}
        assert call("tag_image", {"image": inline})["isError"] is False
        assert "Image links are off" in json.dumps(call("tag_image", {"image": LINK}))
