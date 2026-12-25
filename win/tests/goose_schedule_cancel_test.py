"""Run identity and cancellation safety with an in-memory scheduler."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from goose_schedules import SchedulerError, Schedules


class ScheduleCancelTests(unittest.TestCase):
    def setUp(self):
        self.active = "run-A"
        self.runtime = SimpleNamespace(
            snapshot=lambda: {"available": True}, request=self.request,
            schedule_approval=lambda _: {"provider_enabled": True},
            provider_key_available=lambda _: True)
        self.schedules = Schedules(SimpleNamespace(scheduler=self.runtime, closing=False, scheduler_relay=None))

    def request(self, method, params=None):
        if method == "schedules/list":
            return {"jobs": [{"id": "daily", "paused": False, "cron": "0 9 * * *",
                              "currentlyRunning": bool(self.active)}]}
        if method == "schedules/running-job/inspect":
            self.assertEqual(params, {"jobId": "daily"})
            return {"running": bool(self.active), "sessionId": self.active}
        if method == "schedules/sessions/list":
            return {"sessions": [{"sessionId": "run-A"}, {"sessionId": "run-B"}]}
        self.fail(f"Unexpected native call: {method}")

    def detail(self):
        return self.schedules.detail("daily")

    def cancel(self, session):
        return self.schedules.change("cancel-run", {"id": "daily", "session_id": session})

    def test_job_only_runtime_cannot_cancel_even_a_matching_run(self):
        shown = self.detail()["active"]
        self.assertEqual(shown["session_id"], "run-A")
        self.assertFalse(shown["can_cancel"])
        with self.assertRaisesRegex(SchedulerError, "cannot safely"):
            self.cancel(shown["session_id"])
        self.assertEqual(self.detail()["runs"][0]["state"], "running")

    def test_stale_ended_missing_and_malformed_targets(self):
        self.runtime.cancel_run_if_current = Mock(return_value=True)
        shown = self.detail()["active"]["session_id"]
        self.active = "run-B"
        for target in (shown, None, "", 42, "run/B"):
            with self.assertRaises(SchedulerError):
                self.cancel(target)
        self.active = None
        with self.assertRaises(SchedulerError):
            self.cancel("run-B")
        self.runtime.cancel_run_if_current.assert_not_called()

    def test_native_transition_after_inspect_must_refuse(self):
        def conditional(job, expected):
            self.active = "run-B"
            self.assertEqual((job, expected), ("daily", "run-A"))
            return expected == self.active

        self.runtime.cancel_run_if_current = conditional
        with self.assertRaises(SchedulerError):
            self.cancel("run-A")
        self.assertFalse(self.schedules.cancelling)
        self.assertEqual(self.detail()["runs"][1]["state"], "running")

    def test_pending_is_idempotent_and_never_implies_interruption(self):
        self.runtime.cancel_run_if_current = Mock(return_value=True)
        self.assertTrue(self.detail()["active"]["can_cancel"])
        for _ in range(2):
            self.assertTrue(self.cancel("run-A")["cancellation_requested"])
            detail = self.detail()
            self.assertTrue(detail["active"]["cancelling"])
            self.assertEqual(detail["runs"][0]["state"], "running")
        self.runtime.cancel_run_if_current.assert_called_once_with("daily", "run-A")
        self.active = "run-B"
        detail = self.detail()
        self.assertFalse(detail["active"]["cancelling"])
        self.assertEqual([row["state"] for row in detail["runs"]], ["unknown", "running"])


if __name__ == "__main__":
    unittest.main()
