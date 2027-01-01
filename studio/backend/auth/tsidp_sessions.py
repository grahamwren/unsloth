# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bind a verified tsidp subject, retiring old authority in the same auth.db transaction."""

import hashlib
import json
import secrets
from contextlib import closing
from datetime import datetime, timezone

from models.users import Token
from tsidp_config import MARKER
from utils.user_agent import describe_user_agent

from . import policy, storage
from .authentication import create_access_token, new_refresh_token_value


def _cutover_preview(conn, cfg):
    now = datetime.now(timezone.utc).isoformat()
    rows = conn.execute(
        """SELECT id, name, key_prefix, expires_at, access FROM api_keys
           WHERE username = ? AND account_id IS NULL AND is_internal = 0 AND is_active = 1
           AND (expires_at IS NULL OR expires_at > ?) ORDER BY id""",
        (storage.DEFAULT_ADMIN_USERNAME, now),
    ).fetchall()
    keys = [dict(name = r["name"], key_prefix = r["key_prefix"]) for r in rows]
    snapshot = [storage._current_generation(conn, storage.DEFAULT_ADMIN_USERNAME)]
    snapshot.extend(tuple(row) for row in rows)
    managed = {}
    mapped_ids = set(cfg.accounts.values())
    for row in conn.execute(
        """SELECT u.account_id, u.username, k.id, k.name, k.key_prefix, k.expires_at, k.access
           FROM auth_user u LEFT JOIN api_keys k ON k.account_id = u.account_id
             AND k.is_active = 1 AND k.is_internal = 0
             AND (k.expires_at IS NULL OR k.expires_at > ?)
           WHERE u.role = 'user' AND u.is_active = 1 ORDER BY u.account_id, k.id""",
        (now,),
    ):
        snapshot.append(tuple(row))
        uid = row["account_id"]
        entry = managed.setdefault(
            uid, dict(username = row["username"], mapped = uid in mapped_ids, keys = [])
        )
        if row["id"] is not None:
            entry["keys"].append(dict(name = row["name"], key_prefix = row["key_prefix"]))
    summary = {"legacy_keys": keys, "managed_accounts": list(managed.values())}
    return summary, hashlib.sha256(json.dumps(snapshot).encode()).digest()


def _cutover(conn, cfg):
    for row in conn.execute("SELECT account_id FROM auth_user").fetchall():
        uid = row["account_id"]
        conn.execute(
            """UPDATE auth_user SET password_salt = '', password_hash = 'disabled',
               account_password_salt = NULL, account_password_hash = NULL,
               jwt_secret = ?, account_jwt_secret = ?, must_change_password = 0,
               setup_code_hash = NULL, setup_code_expires_at = NULL WHERE account_id = ?""",
            (secrets.token_urlsafe(64), None if uid == "owner" else secrets.token_urlsafe(64), uid),
        )
        # Legacy managed keys may resume on first proof only for the cutover identity.
        if uid != "owner" and (binding := cfg.binding(uid)):
            conn.execute("INSERT INTO app_secrets VALUES (?, ?)", ("tsidp.pending." + uid, binding))
    conn.execute("DELETE FROM refresh_tokens")
    conn.execute("DELETE FROM refresh_token_reuse")
    conn.execute(
        "DELETE FROM app_secrets WHERE key IN (?, ?)",
        (storage._DESKTOP_SECRET_HASH_KEY, storage._DESKTOP_SECRET_CREATED_AT_KEY),
    )
    conn.execute("INSERT INTO app_secrets VALUES (?, '1')", (MARKER,))


def _bind(conn, uid, username, binding):
    verified = "tsidp.verified." + uid
    pending = "tsidp.pending." + uid
    previous = conn.execute("SELECT value FROM app_secrets WHERE key = ?", (verified,)).fetchone()
    if previous and previous[0] == binding:
        return
    conn.execute("DELETE FROM app_secrets WHERE key = ?", ("tsidp.profile." + uid,))
    initial = conn.execute("SELECT value FROM app_secrets WHERE key = ?", (pending,)).fetchone()
    if previous or (uid != "owner" and (not initial or initial[0] != binding)):
        storage._delete_refresh_rows(conn, username)
        storage._retire_account_keys(conn, uid)
        conn.execute(
            "UPDATE auth_user SET jwt_secret = ?, account_jwt_secret = ? WHERE account_id = ?",
            (secrets.token_urlsafe(64), None if uid == "owner" else secrets.token_urlsafe(64), uid),
        )
    conn.execute("DELETE FROM app_secrets WHERE key = ?", (pending,))
    conn.execute("INSERT OR REPLACE INTO app_secrets VALUES (?, ?)", (verified, binding))


def _session(conn, username, uid, binding, user_agent):
    secret = storage._current_secret(conn, username)
    raw, expires = new_refresh_token_value()
    session_id = storage.new_session_id()
    device = describe_user_agent(user_agent)
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        storage._INSERT_REFRESH_TOKEN,
        (
            storage._fenced_hash(storage._hash_token(raw), username),
            username,
            expires,
            0,
            storage.credential_generation(secret),
            session_id,
            device.browser,
            device.system,
            now,
            now,
        ),
    )
    return Token(
        access_token = create_access_token(
            username, secret = secret, binding = binding, session_id = session_id
        ),
        refresh_token = raw,
        token_type = "bearer",
        must_change_password = False,
        account_id = uid,
    )


def has_userinfo(uid, binding, fields):
    # A read-only hint before HTTP. Redemption still verifies and merges under the write lock.
    with closing(storage.get_connection()) as conn:
        row = conn.execute(
            """SELECT value FROM app_secrets WHERE key = ?
               AND EXISTS (SELECT 1 FROM app_secrets WHERE key = ? AND value = ?)""",
            ("tsidp.profile." + uid, "tsidp.verified." + uid, binding),
        ).fetchone()
        return bool(row and set(fields).issubset(json.loads(row[0])))


def _import_profile(conn, uid, profile):
    # _bind drops the previous identity's data. The first committed value wins per field.
    key = "tsidp.profile." + uid
    row = conn.execute("SELECT value FROM app_secrets WHERE key = ?", (key,)).fetchone()
    previous = json.loads(row[0]) if row else {}
    merged = {**profile, **previous}
    if merged != previous:
        conn.execute("INSERT OR REPLACE INTO app_secrets VALUES (?, ?)", (key, json.dumps(merged)))


def current_profile(account):
    if account.via_api_key or not account.credential_gen:
        return None
    with closing(storage.get_connection()) as conn, conn:
        # Snapshot the profile and generation together in case of concurrent reassignment.
        conn.execute("BEGIN")
        if storage._current_generation(conn, account.username) != account.credential_gen:
            return None
        row = conn.execute(
            "SELECT value FROM app_secrets WHERE key = ?", ("tsidp.profile." + account.account_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None


def redeem(
    mode,
    digest,
    profile,
    confirmation = None,
    *,
    user_agent = None,
):
    """A preview has no side effects. A changed config, mode or key list requires a new start."""
    with policy.account_mutation(), closing(storage.get_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        state = storage.login_state(conn)
        cfg = state.config
        if state.mode != mode or not cfg or cfg.digest != digest:
            raise ValueError
        subject = profile["sub"]
        uid = "owner" if subject == cfg.owner_subject else cfg.accounts.get(subject)
        if not uid or (uid != "owner" and mode != "active"):
            raise ValueError
        row = conn.execute(
            "SELECT username, role, is_active FROM auth_user WHERE account_id = ?", (uid,)
        ).fetchone()
        if row is None:
            if (
                uid != "owner"
                or mode != "active"
                or conn.execute("SELECT 1 FROM auth_user").fetchone()
            ):
                raise ValueError
            username = storage.DEFAULT_ADMIN_USERNAME
            conn.execute(
                """INSERT INTO auth_user (username, account_id, role, created_at,
                   password_salt, password_hash, jwt_secret)
                   VALUES (?, 'owner', 'owner', ?, '', 'disabled', ?)""",
                (username, datetime.now(timezone.utc).isoformat(), secrets.token_urlsafe(64)),
            )
        else:
            username = row["username"]
            if (
                not row["is_active"]
                or row["role"] != ("owner" if uid == "owner" else "user")
                or (uid == "owner") != (username == storage.DEFAULT_ADMIN_USERNAME)
            ):
                raise ValueError
        if mode == "pending":
            summary, preview = _cutover_preview(conn, cfg)
            if confirmation is None:
                return summary, preview
            if confirmation != preview:
                raise ValueError
            _cutover(conn, cfg)
        elif confirmation is not None:
            raise ValueError
        binding = cfg.binding(uid)
        _bind(conn, uid, username, binding)
        _import_profile(conn, uid, profile)
        session = _session(conn, username, uid, binding, user_agent)
    if mode == "pending":
        storage.clear_local_login_files()
    return session
