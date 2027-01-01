# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""vLLM reports usage to its maintainers by default; the engines Unsloth starts do not.

VLLM_NO_USAGE_STATS=0 keeps vLLM's reporting. Engines the caller builds are not touched.
"""

import contextlib
import os
import threading

_NO_USAGE_STATS = "VLLM_NO_USAGE_STATS"
_lock = threading.Lock()
_builders = 0
_previous = None


def vllm_server_env():
    """A copy of the environment for a `vllm serve` child."""
    env = dict(os.environ)
    if not env.get(_NO_USAGE_STATS, "").strip():
        env[_NO_USAGE_STATS] = "1"
    return env


@contextlib.contextmanager
def vllm_usage_stats_off():
    """Around the engine build, which is when vLLM reads the variable and starts its workers."""
    global _builders, _previous
    # Engine builds can overlap and finish in any order. Lock only the env change.
    with _lock:
        if not _builders:
            _previous = os.environ.get(_NO_USAGE_STATS)
            if not (_previous or "").strip():
                os.environ[_NO_USAGE_STATS] = "1"
        _builders += 1
    try:
        yield
    finally:
        with _lock:
            _builders -= 1
            if (
                not _builders
                and not (_previous or "").strip()
                and os.environ.get(_NO_USAGE_STATS) == "1"
            ):
                if _previous is None:
                    os.environ.pop(_NO_USAGE_STATS, None)
                else:
                    os.environ[_NO_USAGE_STATS] = _previous
