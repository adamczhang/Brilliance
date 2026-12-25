"""Native scheduler persistence, consent, and concurrency without inference."""

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from goose_runtime_contract import SchedulerPaths
from goose_scheduler_runtime import GooseSchedulerRuntime, SchedulerError
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER as LOCAL
from user_data import store_json


def recipe():
    return {"title": "Test", "description": "Example", "prompt": "Ready?", "extensions": [],
            "settings": {"goose_provider": LOCAL, "goose_model": "test"}}


@unittest.skipUnless(os.name == "nt", "Desktop uses Windows ownership locks")
class SchedulerTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = SchedulerPaths(base / "scheduler", base / "workspace", base / "owner")
        self.relay = Mock()
        self.relay.skip_for_session.return_value = None
        self.runtime = GooseSchedulerRuntime("not-started", self.paths, relay=self.relay, keyring=False)
        self.addCleanup(self.runtime.stop)
        self.runtime.start()
        self.assertTrue(self.runtime.health(), self.runtime.snapshot())
        self.runtime.create("first", "0 0 1 1 *", recipe())

    def jobs(self):
        return self.runtime.request("schedules/list")["jobs"]

    def history(self, name="first"):
        return self.runtime.request("schedules/sessions/list", {"scheduleId": name})["sessions"]

    def test_atomic_replacement_and_restricted_tools(self):
        runtime = self.runtime
        with self.assertRaises(SchedulerError):
            runtime.create("other", "61 * * * *", recipe(), replaces="first")
        self.assertEqual([job["id"] for job in self.jobs()], ["first"])
        unsafe = recipe()
        unsafe["extensions"] = [{"type": "platform", "name": "developer"}]
        with self.assertRaises(ValueError):
            runtime.create("other", "0 0 1 1 *", unsafe, replaces="first")
        self.assertFalse(self.jobs()[0]["paused"])
        runtime.create("other", "0 0 1 1 *", recipe(), replaces="first")
        self.assertEqual([job["id"] for job in self.jobs()], ["other"])

    def test_concurrent_runs_skip_overlap_and_capacity(self):
        runtime = self.runtime
        runtime.create("second", "0 0 1 1 *", recipe())
        runtime.create("third", "0 0 1 1 *", recipe())
        active = threading.Barrier(3)
        done = threading.Event()

        def block(*args):
            active.wait(5)
            done.wait(5)
            return {"status": "completed", "tokens": 15}

        with patch("goose_scheduler_runtime.execute", block), ThreadPoolExecutor(2) as workers:
            results = [workers.submit(runtime.run_now, name) for name in ("first", "second")]
            try:
                active.wait(5)
                with self.assertRaises(SchedulerError):
                    runtime.run_now("first")
                with self.assertRaises(SchedulerError):
                    runtime.run_now("third")
                with runtime._lock:
                    now = time.time()
                    with runtime._db:
                        runtime._db.execute("UPDATE schedules SET due=?", (now,))
                    runtime._dispatch(now)
                self.assertIn("still active", self.history()[0]["message"])
                self.assertIn("limit", self.history("third")[0]["message"])
                runtime.request("schedules/pause", {"scheduleId": "first"})
                self.assertTrue(self.jobs()[0]["currentlyRunning"])
            finally:
                done.set()
            self.assertEqual([f.result()["status"] for f in results], ["completed", "completed"])
        self.assertTrue(runtime.restart())
        self.assertIsNone(self.jobs()[0]["nextRun"])
        self.assertEqual(self.history()[1]["tokens"], 15)

    def test_interrupt_missed_deadline_and_no_replay(self):
        runtime = self.runtime
        with runtime._lock, runtime._db:
            runtime._db.execute("INSERT INTO runs(id,job,started,state) VALUES('old','first',1,'running')")
            runtime._db.execute("UPDATE schedules SET due=1")
        with patch("goose_scheduler_runtime.execute") as launch:
            for _ in range(2):
                self.assertTrue(runtime.restart())
                self.assertEqual([r["state"] for r in self.history()], ["skipped", "interrupted"])
            launch.assert_not_called()

    def test_changed_snapshot_or_workspace_never_launches(self):
        runtime = self.runtime
        with patch("goose_scheduler_runtime.execute") as launch:
            self.paths.workspace.rename(self.paths.root.parent / "old")
            self.paths.workspace.mkdir()
            self.assertEqual(runtime.run_now("first")["status"], "failed")
            runtime.create("new", "0 0 1 1 *", recipe())
            with runtime._lock, runtime._db:
                runtime._db.execute("UPDATE schedules SET recipe='{}' WHERE id='new'")
            self.assertEqual(runtime.run_now("new")["status"], "failed")
            launch.assert_not_called()

    def test_limit_setting(self):
        settings = self.paths.root / "brilliance-scheduler.json"
        store_json(settings, {"max_concurrent": 1})
        self.assertTrue(self.runtime.restart())
        self.assertEqual(self.runtime.limit, 1)
        store_json(settings, {"max_concurrent": 0})
        self.assertFalse(self.runtime.restart())

    def test_migration_retries_rollback_cleanup_without_reimport(self):
        self.runtime.stop()
        root = self.paths.root
        (root / "schedules.sqlite3").unlink()
        jobs, consents = [], {}
        for ident in ("pause", "delete", "replace"):
            source = root / "data/scheduled_recipes" / (ident + ".yaml")
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(json.dumps(recipe()).encode())
            jobs.append(dict(id=ident, source=str(source), cron="0 0 1 1 *", paused=ident != "pause"))
            consents[ident] = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                   provider=LOCAL, model="test")
        path, journal = root / "data/schedule.json", root / "brilliance-resume.json"
        store_json(path, jobs)
        store_json(journal, ["delete", "replace"])
        store_json(root / "brilliance-consent.json", consents)
        history = root / "data/sessions/sessions.db"
        history.parent.mkdir(exist_ok=True)
        db = sqlite3.connect(history)
        try:
            db.executescript("""
                CREATE TABLE sessions(id,created_at,accumulated_total_tokens,schedule_id);
                CREATE TABLE messages(id,role,content_json,session_id);
                INSERT INTO sessions VALUES ('bad',NULL,1,'pause'),('ok','2026-12-01',2,'pause');
                INSERT INTO messages VALUES (1,'assistant','bad json','ok'),
                  (2,'assistant','[null,{"type":"text","text":null},{"type":"text","text":"kept"}]','ok');
            """)
        finally:
            db.close()

        def parse(owner, rows):
            for row in rows:
                row["recipe"] = json.loads(row.pop("yaml"))

        def fail_journal(target, value):
            if target == journal:
                raise PermissionError()
            store_json(target, value)

        with patch("goose_schedule_store.import_recipes", parse), \
                patch("goose_schedule_store.store_json", fail_journal):
            self.assertFalse(self.runtime.restart())
        self.assertTrue(all(job["paused"] for job in json.loads(path.read_bytes())))
        with patch("goose_schedule_store.import_recipes") as reimport:
            self.assertTrue(self.runtime.restart(), self.runtime.snapshot())
            reimport.assert_not_called()
        self.assertEqual(len(self.jobs()), 3)
        self.assertTrue(all(not job["paused"] for job in self.jobs()))
        self.assertEqual(self.runtime.session_preview("pause", "ok"), "Assistant\n\nkept")
        self.assertEqual(len(self.history("pause")), 1)
        self.runtime.request("schedules/pause", {"scheduleId": "pause"})
        self.runtime.delete("delete")
        self.runtime.create("new", "0 0 1 1 *", recipe(), replaces="replace")
        self.assertTrue(self.runtime.restart())
        self.assertEqual({job["id"]: job["paused"] for job in self.jobs()}, {"pause": True, "new": False})
        self.assertEqual(json.loads(journal.read_bytes()), [])
        self.assertEqual(json.loads(path.read_bytes()), [{**job, "paused": True} for job in jobs])

    def test_migrate_once_preserves_consent_and_unrecognized_timing(self):
        self.runtime.stop()
        root = self.paths.root
        (root / "schedules.sqlite3").unlink()
        source = root / "data/scheduled_recipes/legacy.yaml"
        source.parent.mkdir(parents=True)
        source.write_bytes(json.dumps(recipe()).encode())
        consent = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "provider": LOCAL, "model": "test", "presentation": {"title": "Saved recipe"}}
        store_json(root / "brilliance-consent.json", {"legacy": consent})
        jobs = [{"id": "legacy", "source": str(source), "paused": False, "cron": "0 8 * * MON#2"}]
        store_json(root / "data/schedule.json", jobs)
        original = source.read_bytes()
        source.write_bytes(b"changed")
        self.assertFalse(self.runtime.restart())
        self.assertEqual(json.loads((root / "data/schedule.json").read_bytes()), jobs)
        source.write_bytes(original)

        def parse(owner, rows):
            for row in rows:
                row["recipe"] = json.loads(row.pop("yaml"))

        with patch("goose_schedule_store.import_recipes", parse):
            self.assertTrue(self.runtime.restart())
        self.assertEqual(self.runtime.schedule_approval("legacy")["title"], "Saved recipe")
        self.assertTrue(self.jobs()[0]["paused"])
        self.runtime.request("schedules/update", {"scheduleId": "legacy", "cron": "0 8 * * MON"})
        self.runtime.request("schedules/unpause", {"scheduleId": "legacy"})
        self.assertTrue(self.runtime.restart())
        self.assertFalse(self.jobs()[0]["paused"])
        self.assertEqual(self.jobs()[0]["cron"], "0 8 * * MON")
        self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
