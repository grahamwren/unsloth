# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone tests. Use unittest discovery with -s studio/scripts."""

import json
import os
import signal
import unittest
from unittest.mock import patch

import zimage_stall as probe


class ProbeTests(unittest.TestCase):
    def test_matrix_and_single_changes(self):
        self.assertEqual(
            list(probe.cases()),
            [
                ("fresh", "auto"),
                ("evicted", "auto"),
                ("fresh", "explicit"),
                ("evicted", "explicit"),
            ],
        )
        self.assertEqual(len(set(probe.cases(True))), 20)
        for history, profile in list(probe.cases(True))[4:]:
            self.assertEqual(len(probe.PROFILES[profile]) + len(probe.ENV.get(profile, {})), 1)

    def test_sample_omits_locals_and_paths(self):
        secret = "PRIVATE_CANARY"
        sample = probe.python_sample()
        self.assertTrue(any(t["tid"] and t["stack"] for t in sample))
        self.assertLessEqual(len(sample), 64)
        for thread in sample:
            self.assertLessEqual(len(thread["stack"]), 24)
        self.assertNotIn(secret, json.dumps(sample))
        self.assertNotIn("/", json.dumps(sample))

    def test_no_network_or_implicit_cache(self):
        for event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
            with self.assertRaises(PermissionError):
                probe.offline(event, ())
        with self.assertRaises(ValueError):
            probe.run("fresh", "auto", "cached")

    def test_native_samples_discard_arguments_modules_addresses_and_thread_names(self):
        gdb = (
            b'Thread 4 (Thread 0x1 (LWP 123) "PRIVATE"):\n'
            + 20 * b'#0  0x123 in read (secret="PRIVATE") at /home/user/file.c:1\n'
        )
        mac = b"  123 Thread_123: PRIVATE\n" + 20 * b"   + 10 read  (in /home/user/PRIVATE) + 28\n"
        for platform, raw in (("linux", gdb), ("darwin", mac)):
            self.assertEqual(
                probe.parse_stacks(raw, platform), [{"tid": 123, "stack": ["read"] * 16}]
            )

    def test_native_sampling_optional(self):
        with patch.object(probe, "native_stacks", side_effect = PermissionError):
            self.assertEqual(probe.safe_native_stacks(1), {"capture": "unavailable", "stacks": []})

    def test_unreaped_worker_preserves_output_and_stops_matrix(self):
        import subprocess
        import io

        def simulate_timeout(proc):
            proc.wait(timeout = 5)
            raise subprocess.TimeoutExpired("worker", 2)

        output = io.StringIO()
        with (
            patch.object(probe, "kill_group", simulate_timeout),
            patch.object(probe.sys, "argv", ["probe"]),
            patch("sys.stdout", output),
            patch.object(probe, "HERE", probe.Path(os.devnull)),
        ):
            self.assertEqual(probe.main(), 1)
        row = json.loads(output.getvalue())
        self.assertFalse(row["reaped"])
        self.assertEqual(row["history"], "fresh")


@unittest.skipUnless(os.environ.get("ZIMAGE_INTEGRATION") == "1", "needs Studio Python")
class LoaderTests(unittest.TestCase):
    def test_controls(self):
        for history, profile in probe.cases():
            with self.subTest(history = history, profile = profile):
                row = probe.run(history, profile, delay = 0, timeout = 30)
                self.assertEqual(row["status"], "ok", row)
                names = [event["event"] for event in row["events"]]
                self.assertEqual(names.count("ready"), 1 + (history == "evicted"))
                self.assertEqual(names.count("evicted"), int(history == "evicted"))
                self.assertIn("_publish_state_locked_exit", names)

    def test_stall_survives_cancel_but_not_watchdog(self):
        row = probe.run("evicted", "auto", "stuck", timeout = 5, delay = 10)
        self.assertEqual(row["status"], "timeout")
        self.assertEqual(row["exit_code"], -signal.SIGKILL)
        names = [event["event"] for event in row["events"]]
        self.assertIn("finalizing", names[names.index("target") :])
        samples = [event for event in row["events"] if event["event"] == "sample"]
        self.assertEqual([event["cancel_set"] for event in samples], [False, True])
        self.assertEqual(len(row["native"]), 2)
        spins = []
        for event in samples:
            frames = {t["tid"]: [f[0] for f in t["stack"]] for t in event["threads"]}
            self.assertTrue(
                any("load_pipeline" in stack and "spin" in stack for stack in frames.values())
            )
            spins.append({tid for tid, stack in frames.items() if "spin" in stack})
        self.assertEqual(len(spins[0]), 2)
        self.assertEqual(spins[0], spins[1])
        self.assertNotIn("/", json.dumps(row))


if __name__ == "__main__":
    unittest.main()
