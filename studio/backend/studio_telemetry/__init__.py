# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Optional OpenTelemetry for Studio. Off until OTEL_EXPORTER_OTLP_ENDPOINT is set. See README.md.

Importing this package never imports OpenTelemetry, and while telemetry is off every call is a no-op.
"""

from .runtime import (
    OFF,
    attached,
    capture,
    count,
    detached,
    enabled,
    inject,
    log_fields,
    operation,
    queued,
    record,
    start,
)
from .sdk import shutdown, startup
from .signals import register_values

__all__ = [
    "OFF",
    "attached",
    "capture",
    "count",
    "detached",
    "enabled",
    "inject",
    "log_fields",
    "operation",
    "queued",
    "record",
    "register_values",
    "shutdown",
    "start",
    "startup",
]
