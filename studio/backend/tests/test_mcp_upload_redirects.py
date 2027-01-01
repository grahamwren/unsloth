# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One 307 from a files server to its object store, over real TLS on loopback, and who may use it."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time

import pytest
from fastmcp.exceptions import ToolError

from studio_mcp import signed_put, uploads
from utils import mcp_access

from .mcp_harness import PNG, make_caller, run_tool
from .test_mcp_signed_put import HOST as FILES_HOST
from .test_mcp_signed_put import OBJECTS_HOST, OK, TARGET, Storage, certificate, trusted
from .test_mcp_uploads import MEDIA

__all__ = ["certificate", "trusted"]

FILES, OBJECTS = f"https://{FILES_HOST}", f"https://{OBJECTS_HOST}"
FILES_URL = f"{FILES}/files/fox.png?sig=s3cr3t-files"
LOCATION = f"{OBJECTS}{TARGET}"
FILES_PIN, OBJECTS_PIN = "100.64.0.10", "100.64.0.11"
# Before any test swaps it.
OPEN_CONNECTION = asyncio.open_connection
BIG = b"x" * (32 * 1024 * 1024)


def moved(*locations, status = "307 Temporary Redirect"):
    lines = "".join(f"Location: {location}\r\n" for location in locations)
    return f"HTTP/1.1 {status}\r\n{lines}Content-Length: 0\r\n\r\n".encode("latin-1")


class FilesServer(Storage):
    """Answers from the headers alone, then closes or just sits there. Reads no more of the body
    than it takes to record in ``body`` whether any came before the answer."""

    def __init__(
        self,
        folder,
        answer,
        *,
        close = True,
        delay = 0.0,
    ):
        super().__init__(folder, answer)
        self.close, self.delay = close, delay

    async def handle(self, reader, writer):
        self.connections += 1
        try:
            self.head = await reader.readuntil(b"\r\n\r\n")
            await asyncio.sleep(self.delay)
            try:
                self.body = await asyncio.wait_for(reader.read(1), 0.05)
            except asyncio.TimeoutError:
                pass
            writer.write(self.answer)
            await writer.drain()
            if not self.close:
                await asyncio.sleep(30)
        except OSError:
            pass
        finally:
            writer.close()


@pytest.fixture
def configured(monkeypatch):
    # The object store is in the pair only, so nothing may be uploaded to it directly.
    monkeypatch.setenv(uploads.ORIGINS_ENV, FILES)
    monkeypatch.setenv(uploads.REDIRECTS_ENV, f"{FILES}={OBJECTS}")
    monkeypatch.delenv(uploads.PINS_ENV, raising = False)
    mcp_access._reset_cache()
    yield
    mcp_access._reset_cache()


def upload(
    monkeypatch,
    files,
    objects,
    *,
    data = b"png",
    mime = "image/png",
    url = FILES_URL,
    resolved = None,
    account = "owner",
):
    """Plans and sends one file; only dialled addresses are swapped for loopback."""
    dialled = []

    async def run():
        servers = {
            host: await asyncio.start_server(storage.handle, "127.0.0.1", 0, ssl = storage.context)
            for host, storage in ((FILES_HOST, files), (OBJECTS_HOST, objects))
        }

        async def connect(address, asked, *, server_hostname, **kwargs):
            dialled.append((address, asked, server_hostname))
            server = servers.get(server_hostname, servers[OBJECTS_HOST])
            port = server.sockets[0].getsockname()[1]
            return await OPEN_CONNECTION(
                "127.0.0.1", port, server_hostname = server_hostname, **kwargs
            )

        async def lookup(host, port, **kwargs):
            return [(0, 0, 0, "", ((resolved or {}).get(host, "93.184.216.34"), port))]

        monkeypatch.setattr(signed_put.asyncio, "open_connection", connect)
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup, raising = False)
        try:
            caller = make_caller(account_id = account)
            destinations = await uploads.plan(caller, [url])
            (row,) = await uploads.send(caller, [uploads.Bytes(data, mime)], destinations)
            return row
        finally:
            for server in servers.values():
                server.close()

    row = asyncio.run(run())
    assert not any(part in repr(row) for part in ("s3cr3t", "Amz", "example.com"))
    return row, dialled


def outcome(row):
    return row.status, row.error, row.http_status


UPLOADED = ("uploaded", None, 200)
REFUSED = ("failed", "redirect_refused", 307)


def test_the_same_put_goes_to_the_exact_location(monkeypatch, trusted, configured):
    files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
    data = bytes(range(256)) * 1024
    row, dialled = upload(monkeypatch, files, objects, data = data, mime = "audio/wav")
    assert outcome(row) == UPLOADED and (row.mime_type, row.bytes) == ("audio/wav", len(data))
    assert [name for _, _, name in dialled] == [FILES_HOST, OBJECTS_HOST]
    assert objects.body == data and objects.sni == OBJECTS_HOST
    line, *headers = objects.head.decode().strip().split("\r\n")
    assert line == f"PUT {TARGET} HTTP/1.1"
    assert sorted(h.lower() for h in headers) == [
        "connection: close",
        f"content-length: {len(data)}",
        "content-type: audio/wav",
        f"host: {OBJECTS_HOST}",
    ]


@pytest.mark.parametrize("data", [b"png", BIG], ids = ["small", "large"])
def test_a_files_server_that_closes_after_the_headers(monkeypatch, trusted, configured, data):
    """No body may be on its way when it closes: that resets the connection and can lose the 307."""
    files, objects = FilesServer(trusted, moved(LOCATION), delay = 0.3), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects, data = data)
    assert outcome(row) == UPLOADED and objects.body == data and files.body == b""
    assert (files.connections, objects.connections) == (1, 1)


def test_a_late_handoff_interrupts_a_body_nobody_reads(monkeypatch, trusted, configured):
    """The body has started and fills the socket; the answer must not wait for the stall limit."""
    monkeypatch.setattr(signed_put, "HANDOFF_S", 0.0)
    files = FilesServer(trusted, moved(LOCATION), close = False, delay = 0.5)
    objects, started = Storage(trusted), time.monotonic()
    row, _ = upload(monkeypatch, files, objects, data = BIG)
    assert outcome(row) == UPLOADED and objects.body == BIG and files.body
    assert time.monotonic() - started < signed_put.STALL_S / 2


def test_a_server_that_wants_the_body_first_still_gets_it(monkeypatch, trusted, configured):
    monkeypatch.setattr(signed_put, "HANDOFF_S", 0.1)
    files, objects = Storage(trusted), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == UPLOADED and files.body == b"png" and not objects.connections
    files = Storage(trusted, moved(LOCATION))
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == UPLOADED and files.body == objects.body == b"png"


@pytest.mark.parametrize(
    "answer",
    [
        moved(),
        moved(LOCATION, LOCATION),
        moved(TARGET),
        moved(f"//{OBJECTS_HOST}{TARGET}"),
        moved(f"http://{OBJECTS_HOST}{TARGET}"),
        moved(f"{OBJECTS}:8443{TARGET}"),
        moved(f"https://user@{OBJECTS_HOST}{TARGET}"),
        moved(f"{OBJECTS}/"),
        moved(f"{LOCATION}#x"),
        moved(f"{LOCATION}\xe9"),
        moved(f"https://sub.{OBJECTS_HOST}{TARGET}"),
        moved(f"{FILES}{TARGET}"),
        moved("https://elsewhere.example/a?sig=s3cr3t"),
    ],
)
def test_other_locations_are_refused(monkeypatch, trusted, configured, answer):
    objects = Storage(trusted)
    row, dialled = upload(monkeypatch, FilesServer(trusted, answer), objects)
    assert outcome(row) == REFUSED and len(dialled) == 1 and not objects.connections


@pytest.mark.parametrize("status", [300, 301, 302, 303, 308])
def test_only_307_hands_off(monkeypatch, trusted, configured, status):
    objects = Storage(trusted)
    files = FilesServer(trusted, moved(LOCATION, status = f"{status} Moved"))
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == ("failed", "redirect_refused", status) and not objects.connections


def test_a_second_redirect_is_refused(monkeypatch, trusted, configured):
    # Even where the second origin has a pair of its own.
    monkeypatch.setenv(uploads.ORIGINS_ENV, f"{FILES},{OBJECTS}")
    monkeypatch.setenv(uploads.REDIRECTS_ENV, f"{FILES}={OBJECTS},{OBJECTS}={FILES}")
    files, objects = FilesServer(trusted, moved(LOCATION)), FilesServer(trusted, moved(FILES_URL))
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == REFUSED and (files.connections, objects.connections) == (1, 1)


def test_a_pair_works_one_way_and_only_when_set(monkeypatch, trusted, configured):
    monkeypatch.setenv(uploads.ORIGINS_ENV, f"{FILES},{OBJECTS}")
    objects, files = FilesServer(trusted, moved(FILES_URL)), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects, url = LOCATION)
    assert outcome(row) == REFUSED and not files.connections
    monkeypatch.delenv(uploads.REDIRECTS_ENV)
    files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == REFUSED and not objects.connections


def test_each_origin_is_dialled_at_its_own_pin(monkeypatch, trusted, configured):
    monkeypatch.setenv(uploads.PINS_ENV, f"{FILES}={FILES_PIN},{OBJECTS}={OBJECTS_PIN}")
    files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
    row, dialled = upload(monkeypatch, files, objects)
    assert outcome(row) == UPLOADED
    assert dialled == [(FILES_PIN, 443, FILES_HOST), (OBJECTS_PIN, 443, OBJECTS_HOST)]


def test_each_origin_may_resolve_to_a_private_address(monkeypatch, trusted, configured):
    files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
    resolved = {FILES_HOST: FILES_PIN, OBJECTS_HOST: "10.96.0.10"}
    row, dialled = upload(monkeypatch, files, objects, resolved = resolved)
    assert outcome(row) == UPLOADED
    assert dialled == [(FILES_PIN, 443, FILES_HOST), ("10.96.0.10", 443, OBJECTS_HOST)]


@pytest.mark.parametrize("address", ["127.0.0.1", "169.254.169.254", "100.100.100.100"])
def test_neither_hop_reaches_an_unsafe_address(monkeypatch, trusted, configured, address):
    for hop, (host, dials) in enumerate([(FILES_HOST, 0), (OBJECTS_HOST, 1)]):
        files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
        row, dialled = upload(monkeypatch, files, objects, resolved = {host: address})
        assert outcome(row) == ("failed", "address_refused", None), hop
        assert len(dialled) == dials and not objects.connections


@pytest.mark.parametrize("private_host,dials", [(FILES_HOST, 0), (OBJECTS_HOST, 1)])
def test_a_managed_account_needs_private_access_for_what_dns_says(
    monkeypatch, trusted, configured, private_host, dials
):
    from utils import managed_provider_url_settings as settings

    def attempt(allowed):
        monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: allowed)
        files, objects = FilesServer(trusted, moved(LOCATION)), Storage(trusted)
        return upload(
            monkeypatch, files, objects, resolved = {private_host: OBJECTS_PIN}, account = "managed"
        )

    row, dialled = attempt(False)
    assert outcome(row) == ("failed", "private_refused", None) and len(dialled) == dials
    row, dialled = attempt(True)
    assert outcome(row) == UPLOADED and len(dialled) == 2


def test_a_pair_allows_no_direct_upload(monkeypatch, configured):
    item = {"kind": "image", "id": "img-1", "upload_url": LOCATION}
    result, studio = run_tool(monkeypatch, MEDIA, "upload_media", {"items": [item]})
    assert result["isError"] and studio.state.calls == []
    assert result["content"][0]["text"].startswith("[upload_origin_refused] ")


@pytest.fixture
def servers(monkeypatch, trusted):
    """Both servers on a loop of their own, behind private DNS names, for a real MCP request."""
    storages = {FILES_HOST: FilesServer(trusted, moved(LOCATION)), OBJECTS_HOST: Storage(trusted)}
    addresses = {FILES_HOST: FILES_PIN, OBJECTS_HOST: "10.96.0.10"}
    loop, lookups, dialled = asyncio.new_event_loop(), [], []
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()

    def on_loop(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(10)

    listening = {
        host: on_loop(asyncio.start_server(storage.handle, "127.0.0.1", 0, ssl = storage.context))
        for host, storage in storages.items()
    }
    lookup = socket.getaddrinfo

    def getaddrinfo(name, port, *args, **kwargs):
        if name not in addresses:
            return lookup(name, port, *args, **kwargs)
        lookups.append(name)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addresses[name], port))]

    async def connect(address, asked, *, server_hostname, **kwargs):
        dialled.append((address, asked, server_hostname))
        port = listening[server_hostname].sockets[0].getsockname()[1]
        return await OPEN_CONNECTION("127.0.0.1", port, server_hostname = server_hostname, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(signed_put.asyncio, "open_connection", connect)
    yield storages, lookups, dialled
    for server in listening.values():
        loop.call_soon_threadsafe(server.close)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)


def test_the_registered_tool_uploads_through_private_dns_without_pins(
    monkeypatch, configured, servers, caplog
):
    caplog.set_level(logging.DEBUG)
    storages, lookups, dialled = servers
    item = {"kind": "image", "id": "img-1", "upload_url": FILES_URL}
    result, _ = run_tool(monkeypatch, MEDIA, "upload_media", {"items": [item]})
    assert result["structuredContent"]["uploads"][0]["status"] == "uploaded", result
    assert storages[OBJECTS_HOST].body == PNG
    assert lookups == [FILES_HOST, OBJECTS_HOST]
    assert dialled == [(FILES_PIN, 443, FILES_HOST), ("10.96.0.10", 443, OBJECTS_HOST)]
    for storage in storages.values():
        assert (
            b"authorization" not in storage.head.lower() and b"cookie" not in storage.head.lower()
        )
    assert "s3cr3t" not in caplog.text and "Amz" not in caplog.text


def test_the_object_store_needs_its_own_valid_certificate(monkeypatch, trusted, configured):
    unnamed = "https://unnamed.example.com"
    monkeypatch.setenv(uploads.REDIRECTS_ENV, f"{FILES}={unnamed}")
    files, objects = FilesServer(trusted, moved(f"{unnamed}{TARGET}")), Storage(trusted)
    row, _ = upload(monkeypatch, files, objects)
    assert outcome(row) == ("failed", "tls_failed", None) and objects.head == b""


@pytest.mark.parametrize(
    "answer,expected",
    [
        (b"HTTP/1.1 403 No\r\nContent-Length: 0\r\n\r\n", ("failed", "rejected", 403)),
        (b"", ("unconfirmed", "unconfirmed", None)),
    ],
)
def test_the_object_store_has_the_last_word(monkeypatch, trusted, configured, answer, expected):
    row, _ = upload(monkeypatch, FilesServer(trusted, moved(LOCATION)), Storage(trusted, answer))
    assert outcome(row) == expected


def test_both_requests_share_one_timeout(monkeypatch, trusted, configured):
    monkeypatch.setattr(uploads, "ITEM_S", 2.0)
    files = FilesServer(trusted, moved(LOCATION), delay = 1.5)
    started = time.monotonic()
    row, _ = upload(monkeypatch, files, Storage(trusted, hang = True))
    assert row.error == "unconfirmed" and time.monotonic() - started < 3


def test_the_location_is_never_logged_or_printed(monkeypatch, trusted, configured, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("PYTHONASYNCIODEBUG", "1")
    upload(
        monkeypatch, FilesServer(trusted, moved(LOCATION)), FilesServer(trusted, moved(LOCATION))
    )
    assert "Amz" not in caplog.text and "s3cr3t" not in caplog.text
    answer = signed_put._Answer(307, (LOCATION.encode(),))
    (destination,) = asyncio.run(uploads.plan(make_caller(), [FILES_URL]))
    assert not any(part in repr((answer, destination)) for part in ("Amz", "s3cr3t", "example.com"))


@pytest.mark.parametrize(
    "redirects",
    [
        FILES,
        f"{FILES}=",
        f"{FILES}={FILES}",
        f"{FILES} = {OBJECTS}",
        f"{FILES}={OBJECTS}/",
        f"{FILES}=http://{OBJECTS_HOST}",
        f"{FILES}=https://*.example.com",
        f"{FILES}={OBJECTS}={OBJECTS}",
        f"{FILES}=*",
        # A pair does not make its first side an upload origin.
        f"https://unlisted.example.com={OBJECTS}",
        f"{FILES}={OBJECTS},{FILES}=https://third.example.com",
        f"{FILES}={OBJECTS},nonsense",
    ],
)
def test_one_bad_pair_turns_uploads_off(monkeypatch, configured, redirects):
    monkeypatch.setenv(uploads.ORIGINS_ENV, f"{FILES},{OBJECTS},https://third.example.com")
    monkeypatch.setenv(uploads.REDIRECTS_ENV, redirects)
    item = {"kind": "image", "id": "img-1", "upload_url": FILES_URL}
    result, studio = run_tool(monkeypatch, MEDIA, "upload_media", {"items": [item]})
    assert result["isError"] and studio.state.calls == []
    text = result["content"][0]["text"]
    assert text.startswith("[uploads_off] ") and uploads.REDIRECTS_ENV in text
    assert "example.com" not in json.dumps(result)


def test_a_blocked_object_store_refuses_the_files_server(monkeypatch, configured):
    from utils import network_firewall
    monkeypatch.setattr(network_firewall, "blocks", lambda host: host == OBJECTS_HOST)
    with pytest.raises(ToolError, match = "upload_origin_refused"):
        asyncio.run(uploads.plan(make_caller(), [FILES_URL]))


def test_a_managed_account_needs_private_access_for_the_object_store(monkeypatch, configured):
    from utils import managed_provider_url_settings as settings

    monkeypatch.setenv(uploads.PINS_ENV, f"{OBJECTS}={OBJECTS_PIN}")
    caller = make_caller(account_id = "managed")
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: False)
    with pytest.raises(ToolError, match = "upload_origin_refused"):
        asyncio.run(uploads.plan(caller, [FILES_URL]))
    monkeypatch.setattr(settings, "get_managed_private_provider_urls_allowed", lambda: True)
    (destination,) = asyncio.run(uploads.plan(caller, [FILES_URL]))
    assert destination.pin is None and destination.handoff.pin == OBJECTS_PIN


def test_the_registered_tool_passes_the_pair_to_the_transport(monkeypatch, configured):
    seen = []

    async def put(destination, data, mime, *, timeout):
        seen.append((destination.origin, destination.handoff.origin, data, mime))
        return 200

    monkeypatch.setattr(signed_put, "put", put)
    item = {"kind": "image", "id": "img-1", "upload_url": FILES_URL}
    result, _ = run_tool(monkeypatch, MEDIA, "upload_media", {"items": [item]})
    assert result["structuredContent"]["uploads"][0]["status"] == "uploaded"
    assert seen == [((FILES_HOST, 443), (OBJECTS_HOST, 443), PNG, "image/png")]
