# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU-only lifecycle and privacy checks for the image loader's watchdog."""

import queue
import threading
import unittest
from unittest.mock import patch

from core.inference import image_load_watchdog as watchdog


class ImageLoadWatchdogTests(unittest.TestCase):
    def setUp(self):
        self.records = queue.Queue()
        log = patch.object(watchdog.logger, "warning", self.record)
        log.start()
        self.addCleanup(log.stop)

    def record(self, template, *args):
        self.records.put(template % args)

    def start_watch(self, timeout = 60):
        watch = watchdog.ImageLoadWatchdog(stall_seconds = timeout)
        watch.start()
        self.addCleanup(self.finish, watch)
        return watch

    def finish(self, watch):
        watch.close()
        watch._monitor.join(2)
        self.assertFalse(watch._monitor.is_alive())

    def test_success_and_late_calls_are_silent(self):
        watch = self.start_watch()
        watch.progress("downloading")
        watch.progress("finalizing")
        watch.close()
        watch.before_cancel()
        watch.start()
        self.finish(watch)
        self.assertTrue(self.records.empty())

    def test_long_prefetch_is_sampled_only_on_cancellation(self):
        watch = self.start_watch(0.05)
        watch.progress("prefetching")
        with self.assertRaises(queue.Empty):
            self.records.get(timeout = 0.15)
        watch.before_cancel()
        self.finish(watch)
        self.assertIn("reason=before_cancel phase=prefetching", self.records.get_nowait())

    def test_stalls_once_per_transition_with_a_load_wide_cap(self):
        watch = self.start_watch(0.05)
        for phase in ("finalizing", "placement", "cleanup"):
            watch.progress(phase)
            record = self.records.get(timeout = 2)
            self.assertIn(f"reason=stall phase={phase} elapsed_s=", record)
            self.assertIn(f"thread_id={threading.get_ident()} ", record)
            self.assertIn(f"native_id={threading.get_native_id()} ", record)
            watch.progress(phase)
            with self.assertRaises(queue.Empty):
                self.records.get(timeout = 0.12)
        watch.progress("planning")
        with self.assertRaises(queue.Empty):
            self.records.get(timeout = 0.12)
        watch.before_cancel()
        self.finish(watch)
        self.assertIn("reason=before_cancel phase=planning", self.records.get_nowait())

    def test_cancel_samples_the_worker_before_return_even_if_logging_blocks(self):
        worker = threading.current_thread()
        logged = threading.Event()
        release = threading.Event()

        def blocked_log(*args):
            logged.set()
            release.wait(3)
            self.record(*args)

        watch = self.start_watch()
        watch.progress("finalizing")
        stack = patch.object(watchdog, "_worker_stack", return_value = "sample")
        with patch.object(watchdog.logger, "warning", blocked_log), stack as sample:
            try:
                caller = threading.Thread(target = watch.before_cancel)
                caller.start()
                caller.join(1)
                self.assertFalse(caller.is_alive())
                sample.assert_called_once_with(worker.ident)
                self.assertTrue(logged.wait(1))
                watch.before_cancel()
                watch.close()
            finally:
                release.set()
                self.finish(watch)
        record = self.records.get_nowait()
        self.assertIn("reason=before_cancel phase=finalizing", record)
        self.assertIn(f"native_id={worker.native_id} stack=sample", record)
        self.assertTrue(self.records.empty())

    def test_transition_and_close_discard_in_flight_samples(self):
        for close in (False, True):
            entered = threading.Event()
            release = threading.Event()

            def delayed_stack(ident):
                entered.set()
                release.wait(3)
                return "obsolete"

            with patch.object(watchdog, "_worker_stack", delayed_stack):
                watch = self.start_watch(0.05)
                try:
                    self.assertTrue(entered.wait(2))
                    if close:
                        watch.close()
                    else:
                        watch.progress("finalizing")
                finally:
                    release.set()
                if not close:
                    self.assertIn("phase=finalizing", self.records.get(timeout = 2))
                self.finish(watch)
                self.assertTrue(self.records.empty())

    def test_cancel_supersedes_a_pending_stall(self):
        entered = threading.Event()
        release = threading.Event()

        def snapshot(ident):
            if threading.current_thread() is threading.main_thread():
                return "current"
            entered.set()
            release.wait(3)
            return "stale"

        with patch.object(watchdog, "_worker_stack", snapshot):
            watch = self.start_watch(0.05)
            try:
                self.assertTrue(entered.wait(2))
                watch.before_cancel()
            finally:
                release.set()
                self.finish(watch)
        record = self.records.get_nowait()
        self.assertIn("reason=before_cancel", record)
        self.assertIn("stack=current", record)
        self.assertTrue(self.records.empty())

    def test_untrusted_metadata_source_and_locals_are_excluded(self):
        watch = self.start_watch()
        watch.progress("/private/secret_stage")
        namespace = {"watch": watch}
        source = """
def secret_function(depth):
    prompt = 'secret_prompt'
    if depth:
        return secret_function(depth - 1)
    watch.before_cancel()  # secret_source
secret_function(50)
"""
        exec(compile(source, "/private/secret_path/secret_model.py", "exec"), namespace)
        self.finish(watch)
        record = self.records.get_nowait()
        self.assertIn("phase=unknown", record)
        self.assertNotIn("secret", record)
        self.assertNotIn("/", record)
        frames = record.split("stack=")[1].split(" <- ")
        self.assertEqual(len(frames), watchdog._MAX_FRAMES)
        for frame in frames:
            self.assertRegex(frame, r"^\?\.\?:\d+$")

    def test_known_loader_frames_retain_useful_labels(self):
        watch = self.start_watch()
        source = "def load_pipeline():\n    watch.before_cancel()\nload_pipeline()"
        exec(compile(source, "/private/diffusion.py", "exec"), {"watch": watch})
        self.finish(watch)
        self.assertIn("diffusion.load_pipeline:2", self.records.get_nowait())

    def test_unavailable_frames_do_not_break_cancel_or_log_exception_details(self):
        watch = self.start_watch()
        with patch.object(watchdog.sys, "_current_frames", side_effect = RuntimeError("secret")):
            watch.before_cancel()
        self.finish(watch)
        self.assertTrue(self.records.empty())
