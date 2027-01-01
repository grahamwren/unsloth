# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CLI also uses this policy before the Studio environment is loaded. Stdlib only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

MARKER = "tsidp.version"
MARKER_SQL = "(SELECT value FROM app_secrets WHERE key = 'tsidp.version')"
MAX_BYTES = 65536
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"


@dataclass(frozen = True)
class Config:
    issuer: str
    public_origin: str
    client_id: str
    client_secret: str = field(repr = False)
    owner_subject: str
    accounts: dict[str, str]
    digest: str

    @property
    def callback(self):
        return self.public_origin + "/api/auth/tsidp/callback"

    def binding(self, account_id):
        subject = (
            self.owner_subject
            if account_id == "owner"
            else next((sub for sub, uid in self.accounts.items() if uid == account_id), None)
        )
        if not subject:
            return None
        return hashlib.sha256(f"{self.issuer}\0{subject}\0{account_id}".encode()).hexdigest()


@dataclass(frozen = True)
class State:
    mode: str
    config: Config | None = None

    @property
    def local(self):
        return self.mode in ("off", "pending", "invalid")


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _origin(value):
    if not re.fullmatch(rf"https://{_LABEL}(?:\.{_LABEL})+(?::[1-9][0-9]{{0,4}})?", value):
        raise ValueError
    url = urlsplit(value)
    if url.port == 443 or len(url.hostname) > 253 or url.hostname.split(".")[-1].isdigit():
        raise ValueError


def _subject(value):
    return bool(re.fullmatch(r"userid:[1-9][0-9]{0,18}", value)) and int(value[7:]) < 2**63


def _read(path: Path):
    # Distinguish absence from broken links, unreadable or partially written files.
    try:
        before = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(before.st_mode) or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        info = os.fstat(handle.fileno())
        if (
            not os.path.samestat(before, info)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) not in (0o400, 0o600)
            or info.st_nlink != 1
        ):
            raise ValueError
        raw = handle.read(MAX_BYTES + 1)
        after = path.lstat()
        if (
            len(raw) > MAX_BYTES
            or not os.path.samestat(info, after)
            or info.st_ctime_ns != after.st_ctime_ns
            or info.st_mtime_ns != after.st_mtime_ns
        ):
            raise ValueError
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook = _object)
    if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj.pop("version") != 1:
        raise ValueError
    cfg = Config(**obj, digest = hashlib.sha256(raw).hexdigest())
    _origin(cfg.issuer)
    _origin(cfg.public_origin)
    if cfg.issuer == cfg.public_origin or not _subject(cfg.owner_subject):
        raise ValueError
    if not all(
        re.fullmatch(r"[A-Za-z0-9._~-]{1,512}", s) for s in (cfg.client_id, cfg.client_secret)
    ):
        raise ValueError
    if not isinstance(cfg.accounts, dict) or cfg.owner_subject in cfg.accounts:
        raise ValueError
    for subject, account_id in cfg.accounts.items():
        if not _subject(subject) or not re.fullmatch("[0-9a-f]{32}", account_id):
            raise ValueError
    if len(set(cfg.accounts.values())) != len(cfg.accounts):
        raise ValueError
    return cfg


def read(
    root,
    marker,
    *,
    fresh = False,
):
    try:
        cfg = _read(root / "tsidp.json")
    except (OSError, ValueError, TypeError, RecursionError):
        # A draft file cannot turn off an existing installation's login or
        # its bootstrap exposure gate. Fresh and activated homes fail closed.
        return State("invalid" if marker is None and not fresh else "unavailable")
    if marker is None:
        if cfg is None:
            return State("off")
        return State("fresh" if fresh else "pending", cfg)
    if marker == "1" and cfg is not None:
        return State("active", cfg)
    return State("unavailable")


def state(conn, root):
    marker, fresh = conn.execute(
        f"SELECT {MARKER_SQL}, NOT EXISTS (SELECT 1 FROM auth_user)"
    ).fetchone()
    return read(root, marker, fresh = fresh)
