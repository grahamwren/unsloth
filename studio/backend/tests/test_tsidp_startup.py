# SPDX-License-Identifier: AGPL-3.0-only
"""A test runner may already have imported PyJWT with all algorithms enabled."""

import os
from pathlib import Path
import subprocess
import sys


def test_configured_idp_can_verify_rsa_on_cold_start(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from utils.paths import auth_db_path
path = auth_db_path().with_name("tsidp.json")
path.parent.mkdir(exist_ok=True, parents=True)
path.touch(exist_ok=False)
from auth import authentication
assert "RS256" in authentication.jwt.algorithms.get_default_algorithms()
""",
        ],
        cwd = Path(__file__).resolve().parents[1],
        env = {**os.environ, "HOME": str(tmp_path), "UNSLOTH_STUDIO_HOME": str(tmp_path)},
        check = True,
        timeout = 30,
    )
