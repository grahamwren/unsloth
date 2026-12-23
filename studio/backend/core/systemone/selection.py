# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner grants for additional installed Decision checkpoints. The default is always implicit."""

from __future__ import annotations

from core.inference.load_policy import LoadPolicy, current_load_policy
from core.systemone import catalog, laya_runtime
from utils import systemone_settings as settings
from utils.account_context import is_owner_context

ENABLED_MODELS_KEY = "systemone_enabled_models"


def locked() -> bool:
    return settings.enabled_locked() or settings.model_locked() or settings.device_locked()


def grants() -> list[str] | None:
    """None means the installation has never configured sharing. An empty list revokes it."""
    stored = settings._owner_setting(ENABLED_MODELS_KEY)
    if stored is None:
        return None
    if locked() or not isinstance(stored, list):
        return []
    # Keep uninstalled entries visible for revocation. Never surface paths or private names.
    return list(dict.fromkeys(n for n in stored if isinstance(n, str) and _supported(n)))


def enabled_models() -> list[str]:
    return grants() or []


def caller_grants() -> list[str] | None:
    names = grants()
    if names is None and is_owner_context() and current_load_policy() is LoadPolicy.ANY:
        return None  # Legacy unrestricted owner selection.
    return names or []


def _supported(name: str) -> bool:
    # Only runtimes with offline inference and transitions isolated from chat may participate.
    entry = catalog.CHECKPOINTS.get(name)
    return entry is not None and isolated_runtime(entry)


def isolated_runtime(checkpoint: catalog.Checkpoint) -> bool:
    return checkpoint.backend == "fastflowlm"


def selectable(name: str) -> bool:
    if not _supported(name) or locked():
        return False
    checkpoint = catalog.CHECKPOINTS[name]
    return (
        laya_runtime.effective_backend(checkpoint)[0] == checkpoint.backend
        and laya_runtime.is_cached(checkpoint)
    )


def selectable_models() -> list[str]:
    return [name for name in catalog.CHECKPOINTS if selectable(name)]


def validate(names: list[str]) -> list[str]:
    if locked():
        raise ValueError("Decision API model sharing is locked by the environment.")
    # Removing a grant must still work when another shared package is missing.
    requested = set(names)
    only_removing = requested < set(enabled_models())
    if len(requested) != len(names) or (not only_removing and not all(map(selectable, names))):
        raise ValueError("Choose distinct, installed Decision API models supported on this device.")
    return names
