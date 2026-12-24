"""Dashboard readiness and Goose context recovery, with no engine or Goose executable."""

import base64
import copy
import sys
import json
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from attachments import MAX_ATTACHMENT_BYTES, data_url, media_urls
from catalog import Catalog, integrated_adapter
from dashboard import (FIRST_START_FILE, WELCOME_DOCUMENTS, CompletionMetrics, Dashboard, DownloadRun, EstimateRefused, Handler, Server,
                       client_api_key, context_overflow, desktop_control, download_time, estimate_reply,
                       first_start_note, first_start_state, fit_notice, model_file, plan_budget, plan_estimate,
                       record_first_start, user_dir, welcome_document, working_folder)
from goose_chat import GooseChat, GooseError, Session
from goose_models import LOCAL_PROVIDER
from goose_scheduler_runtime import GooseSchedulerRuntime
from history import History
from updates import Updates
from user_data import UserData, load_json, store_json


class ReadinessTests(unittest.TestCase):
    def dashboard(self, observe):
        options = SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None,
                                  observe=18111 if observe else None, engine_port=18111,
                                  goose="missing-goose-acp.exe", port=18110)
        app = Dashboard(options)
        if not observe:
            app.process = SimpleNamespace(running=lambda: True)
            app.stage = "starting"
        return app

    def test_download_gate_starts_engine_clock_once(self):
        app = self.dashboard(False)
        app.process, app.stage, app.adapters = None, "downloading", []
        with tempfile.TemporaryDirectory() as folder:
            app.download = DownloadRun(Path(folder), {})
            with patch("dashboard.time.monotonic", return_value=300):
                self.assertIsNone(app.status()["load_elapsed"])
                app.download.gate.touch()
                self.assertEqual(app.status()["load_elapsed"], 0)
                self.assertEqual(app.engine_log_changed, 300)
            with patch("dashboard.time.monotonic", return_value=309):
                self.assertEqual(app.status()["load_elapsed"], 9)

    def test_status_log_cache_redaction_and_change(self):
        app = self.dashboard(False)
        app.process, app.stage, app.adapters, app.key = None, "failed", [], "fixture"
        with tempfile.TemporaryDirectory() as folder, patch("dashboard.explain_failure") as explain:
            log = Path(folder) / "launcher.log"
            app.logs = (log,)
            log.write_text("fixture failed", encoding="utf-8")
            compact = app.status(include_log=False)
            self.assertTrue(compact["has_log"])
            self.assertEqual(compact["log"], "")
            self.assertEqual(app.status()["log"], "[redacted] failed")
            explain.assert_called_once()
            log.write_text("another message", encoding="utf-8")
            self.assertEqual(app.status()["log"], "another message")
            self.assertEqual(explain.call_count, 2)

    def test_cancelled_or_failed_download_does_not_refresh_catalog(self):
        for code in (130, 1):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as folder:
                app = self.dashboard(False)
                app.process, app.stage, app.generation = None, "downloading", 7
                app.serve_command = Mock(return_value=["launcher"])
                app.download = DownloadRun(Path(folder), {"destination": folder})
                if code == 130:
                    app.download.cancel()
                with patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
                        patch("dashboard.subprocess.run", return_value=SimpleNamespace(returncode=code)):
                    app.launch([], Path(folder) / "launcher.log", app.download, generation=7)
                self.assertEqual(app.stage, "idle" if code == 130 else "failed")
                self.assertIsNone(app.completed_download)

    def test_saved_schedules_start_once_and_pending_start_respects_close(self):
        verify = Mock()
        runtime = GooseSchedulerRuntime(verify, SimpleNamespace())
        runtime._json = Mock(return_value=(Mock(), [{"id": "daily"}]))
        with patch("goose_scheduler_runtime.threading.Thread") as worker:
            runtime.prepare()
            runtime.activate()
            worker.assert_called_once()
            worker.return_value.start.assert_called_once()
            self.assertEqual(runtime.snapshot()["state"], "starting")
            self.assertTrue(runtime.stop())
            worker.call_args.kwargs["target"]()
            verify.assert_not_called()
            self.assertEqual(runtime.snapshot()["state"], "stopped")

    def test_scheduler_empty_start_and_failed_drain(self):
        app = self.dashboard(False)
        app.process = None
        runtime = GooseSchedulerRuntime("fixture", SimpleNamespace())
        runtime._json = Mock(return_value=(Mock(), []))
        with patch.object(runtime, "_start") as start:
            app.register_goose_runtime(runtime, on_demand=True)
            self.assertEqual(runtime.snapshot()["state"], "idle")
            start.assert_not_called()
        runtime._process = Mock()
        runtime._process.poll.return_value = None
        runtime._consents = {"daily": {}, "paused": {}}
        journal = Mock()
        runtime._json.return_value = journal, ["daily"]
        runtime._jobs = Mock(side_effect=[OSError(), [{"id": "daily", "paused": True},
                                                       {"id": "paused", "paused": True}]])
        with patch.object(runtime, "_call") as request, patch.object(runtime, "_ensure_monitor"):
            self.assertFalse(app.start_drain())
            self.assertFalse(app.recipe_runs.closed)
            app.resume_after_failed_update()
            self.assertTrue(runtime.snapshot()["available"])
            self.assertFalse(runtime._closing)
            request.assert_called_once_with("schedules/unpause", {"scheduleId": "daily"})
            journal.unlink.assert_called_once()

    def test_old_start_cannot_consume_recovery_request(self):
        runtime = GooseSchedulerRuntime(Mock(), SimpleNamespace())
        runtime._json = Mock(return_value=(Mock(), [{"id": "daily"}]))
        with patch("goose_scheduler_runtime.threading.Thread") as worker, \
                patch.object(runtime, "_start", side_effect=lambda: runtime._status("disabled")) as start:
            runtime.prepare()
            old = worker.call_args.kwargs["target"]
            self.assertTrue(runtime.drain())
            runtime.resume_after_drain()
            new = worker.call_args.kwargs["target"]
            old()
            start.assert_not_called()
            new()
            old()
            start.assert_called_once_with()
            self.assertEqual(runtime.snapshot()["state"], "disabled")

    def test_failed_partial_resume_closes_relay_and_process_and_keeps_journal(self):
        for failure in ("missing approval", "request", "invalid journal", "cleanup timeout"):
            with self.subTest(failure=failure):
                relay, journal, process, job = Mock(), Mock(), Mock(), Mock()
                runtime = GooseSchedulerRuntime(Mock(), SimpleNamespace(), relay=relay)
                runtime._closing = True
                runtime._process, runtime._job = process, job
                process.poll.return_value = None
                job.attached = True
                runtime._consents = {"daily": {}, "weekly": {}}
                runtime._json = Mock(return_value=(journal, ["daily", "weekly"]))
                runtime._jobs = Mock(return_value=[{"id": name, "paused": True} for name in runtime._consents])
                runtime._call = Mock()
                if failure == "missing approval":
                    del runtime._consents["weekly"]
                elif failure == "invalid journal":
                    runtime._json.return_value = journal, {}
                else:
                    runtime._call.side_effect = [None, OSError()]
                if failure == "cleanup timeout":
                    process.wait.side_effect = subprocess.TimeoutExpired("scheduler", 5)
                runtime.resume_after_drain()
                relay.disable.assert_called_once()
                job.close.assert_called_once()
                process.wait.assert_called_once()
                journal.unlink.assert_not_called()
                self.assertEqual(runtime.snapshot()["state"], "disabled")
                if failure == "cleanup timeout":
                    self.assertIn("Retry Quit", runtime.snapshot()["message"])
                else:
                    self.assertIsNone(runtime._process)
                if failure == "missing approval":
                    runtime._call.assert_called_once_with("schedules/unpause", {"scheduleId": "daily"})

    def test_recommendations_survive_disappearing_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            win = Path(folder)
            (win / "profiles").mkdir()
            (win / "tools").mkdir()
            (win / "tools/recommended_quants.py").write_text(
                "def setup_list(root): return {'recommended': [{'profile': 'fixture'}]}, []\n", encoding="utf-8")
            profile = win / "profiles" / "removed.yaml"
            profile.touch()
            catalog = Catalog(win, win)
            self.assertIn("fixture", catalog.recommendations())
            previous = catalog._checkout_recommendations
            with patch.object(Path, "glob", return_value=[profile]):
                profile.unlink()
                self.assertIn("fixture", catalog.recommendations())
            self.assertIsNot(catalog._checkout_recommendations, previous)

    def test_loading_and_other_non_serving_models_stay_out_of_chat(self):
        for observe in (False, True):
            app = self.dashboard(observe)
            for state, expected in (("loading", "loading"), ("cold", "not_ready"),
                                    ("parked", "not_ready"), ("closing", "not_ready"), ("failed", "failed")):
                with self.subTest(observe=observe, state=state):
                    app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": state}]})
                    status = app.status()
                    self.assertEqual(status["stage"], expected)
                    self.assertFalse(status["ready"])
                    self.assertEqual(status["models"], [])
                    with self.assertRaisesRegex(ValueError, "no longer loaded"):
                        app.chat_session("tiny", provider_selection={
                            "provider": LOCAL_PROVIDER, "model": "tiny", "local": True})
            app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": "resident"},
                                                         {"id": "slow", "state": "loading"}]})
            self.assertEqual(app.status()["models"], ["tiny"])

    def test_connection_and_key_failures_have_distinct_stages(self):
        app = self.dashboard(True)
        for error, stage in ((PermissionError("set the key"), "unauthorized"),
                             (ValueError("check the port"), "unavailable")):
            app.read_engine = Mock(side_effect=error)
            status = app.status()
            self.assertEqual((status["stage"], status["message"], status["ready"]), (stage, str(error), False))

    def test_failed_update_reopens_sandbox_after_scheduler_stops(self):
        for drained in (True, False):
            with self.subTest(drained=drained):
                app = self.dashboard(False)
                app.process = None
                app.scheduler = Mock()
                app.scheduler.drain.return_value = drained
                offered = {"confirmation": "fixture"}
                app.updates.read_offer = Mock(return_value={"outcome": "available", "candidate": offered})
                app.updates.install_package = Mock(return_value=subprocess.CompletedProcess([], 1, "", "failed"))
                app.updates.install(offered, True)
                self.assertFalse(app.closing)
                self.assertFalse(app.recipe_runs.closed)
                self.assertIsNone(app.chat.composer.current(None))
                self.assertEqual(app.updates.phase, "idle")
                self.assertTrue(app.updates.error)
                if drained:
                    app.updates.install_package.assert_called_once_with("fixture")
                else:
                    app.updates.install_package.assert_not_called()
                app.scheduler.resume_after_drain.assert_called_once_with()

    def test_engine_probe_keeps_original_endpoint_across_switch(self):
        app = self.dashboard(False)
        app.key = "fixture"
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200

        def switched(_size):
            app.engine_port, app.key = 18112, "replacement"
            app.advance_engine_generation()
            return b'{"data":[{"id":"old","state":"ready"}]}'

        response.read.side_effect = switched
        with patch("dashboard.http.client.HTTPConnection", return_value=connection) as connect:
            status = app.status()
        self.assertFalse(status["ready"])
        self.assertEqual(status["engine_port"], 18112)
        self.assertTrue(connect.called)
        self.assertTrue(all(call.args[1] == 18111 for call in connect.call_args_list))

    def test_stop_completes_during_status_without_generation_change(self):
        app = self.dashboard(False)
        app.stage = "stopping"

        def stopped():
            if app.refresh.call_count == 2:
                app.process, app.stage, app.message = None, "idle", "Model stopped."

        app.refresh = Mock(side_effect=stopped)
        status = app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertTrue(status["can_start"])
        self.assertIsNone(status["active"])

    def test_malformed_model_list_is_unavailable_not_loading(self):
        app = self.dashboard(True)
        with patch("dashboard.http.client.HTTPConnection") as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            for payload in (b'{}', b'{"data":{}}', b'not json', b'\xff'):
                response.read.return_value = payload
                status = app.status()
                self.assertEqual(status["stage"], "unavailable")
                self.assertIn("invalid model list", status["message"])
            response.read.return_value = b'{"data":[]}'
            self.assertEqual(app.status()["stage"], "not_ready")

    def test_private_and_client_keys_are_redacted(self):
        app = self.dashboard(False)
        app.generation = 3
        for enabled, key in ((False, "dashboard-private-fixture"), (True, "user-owned-fixture")):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as scratch:
                app.api_enabled, app.key = enabled, key
                log = Path(scratch) / "server.log"
                log.write_text(f"Diagnostic {key}", encoding="utf-8")
                app.logs = (log,)
                app.read_engine = Mock(return_value={"data": [{"id": "exact-model-id", "state": "resident"}]})
                status = app.status()
                self.assertNotIn(key, repr(status))
                self.assertIn("[redacted]", status["log"])
                self.assertEqual(status["client_api"], {
                    "base_url": "http://127.0.0.1:18111/v1", "model": "exact-model-id"
                } if enabled else None)

    def test_running_server_reports_actual_placement_and_monitor_access(self):
        app = self.dashboard(False)
        app.profile_name, app.profile_model, app.profile_title = "tiny-1card", "tiny", "Tiny Chat"
        app.generation, app.requested_buses, app.key = 5, [3], "temporary-monitor-fixture"
        card = {"card": 0, "name": "Radeon fixture", "bdf": "0000:03:00.0",
                "integrated": False, "vram_bytes": 32 << 30}
        responses = {
            "/v1/models": {"data": [{"id": "tiny", "state": "resident", "capabilities": {"chat": True}}]},
            "/server_info?model=tiny": None,
            "/admin/fleet": {"models": [{"id": "tiny", "cards": [0], "vram_bytes_by_card": {"0": 14 << 30}}],
                             "cards": [card]},
        }
        app.read_engine = Mock(side_effect=lambda route, _key, _port: responses[route])
        active = app.status()["active"]
        self.assertEqual((active["profile"], active["title"], active["chat_model"]),
                         ("tiny-1card", "Tiny Chat", "tiny"))
        self.assertEqual((active["devices"], active["model_vram"]), ([card], {"0": 14 << 30}))
        self.assertNotIn(app.key, repr(active))
        notice = "Reading experts from disk can make responses much slower."
        responses["/v1/models"]["data"][0]["capabilities"]["vram_fit_notice"] = notice
        self.assertIn(notice, app.status()["message"])
        with patch("dashboard.webbrowser.open", return_value=True) as browser:
            with self.assertRaisesRegex(ValueError, "server changed"):
                app.live_monitor({"action": "open", "generation": 4})
            browser.assert_not_called()
            app.live_monitor({"action": "open", "generation": 5, "url": "https://example.invalid"})
            browser.assert_called_once_with("http://127.0.0.1:18111/dashboard")
        with self.assertRaisesRegex(ValueError, "server changed"):
            app.stop(expected_generation=4)
        self.assertEqual(app.live_monitor({"action": "copy-key", "generation": 5}), {"key": app.key})
        app.api_enabled = True
        with self.assertRaisesRegex(ValueError, "key you configured"):
            app.live_monitor({"action": "copy-key", "generation": 5})

    def test_live_limits_follow_the_ready_model_and_ignore_stale_or_missing_readings(self):
        app = self.dashboard(False)
        app.profile_model = "a/b"
        app.requested_limits = {"max_model_len": 156000, "max_num_seqs": 1}
        notice = ("Other programs use 1.81 GiB of VRAM. Serving 1 request at a time with 89900 tokens "
                  "of context instead of 1 x 156000.")
        card = {"id": "a/b", "state": "resident", "max_model_len": 89900,
                "capabilities": {"max_num_seqs": 1, "vram_fit_notice": notice}}
        fleet = {"id": "a/b", "state": "resident", "max_num_seqs": 1}
        info = {"server": {"model": "a/b", "max_model_len": 89900, "max_num_seqs": 1},
                "engine": {"max_num_batched_tokens": 2048, "container": "private-path"}}
        replies = {"/v1/models": {"data": [{"id": "other", "state": "ready"}, card]},
                   "/admin/fleet": {"models": [fleet]}, "/server_info?model=a%2Fb": info}
        app.read_engine = Mock(side_effect=lambda route, *_: replies[route])
        status = app.status()
        self.assertIn(notice, status["message"])
        expected = {"requested": app.requested_limits, "max_model_len": 89900, "max_num_seqs": 1,
                    "max_num_batched_tokens": 2048, "max_in_flight": None}
        self.assertEqual(status["active"]["limits"], expected)
        self.assertNotIn("private-path", repr(status))
        for size in (0, 460 * 1024 ** 2):
            info["engine"]["prefill_staging_bytes"] = size
            self.assertEqual(app.status()["active"]["limits"], {**expected, "prefill_staging_bytes": size})
        del info["engine"]["prefill_staging_bytes"]
        # The notice need not survive. The numbers do, and the notice alone never supplies them.
        card["capabilities"] = {}
        self.assertEqual(app.status()["active"]["limits"], expected)
        info["server"]["model"] = "other"
        self.assertEqual(app.status()["active"]["limits"], {**expected, "max_num_batched_tokens": None})
        fleet["state"] = "cold"
        card.update(max_model_len=True, capabilities={"max_num_seqs": "1", "vram_fit_notice": notice})
        self.assertEqual(app.status()["active"]["limits"], {**expected, "max_num_batched_tokens": None,
                                                          "max_model_len": None, "max_num_seqs": None})
        card["state"] = "loading"
        status = app.status()
        self.assertTrue(status["ready"])  # only the other model
        self.assertIsNone(status["active"]["limits"])
        self.assertNotIn(notice, status["message"])

    def test_switch_during_server_info_discards_both_sides_of_the_comparison(self):
        app = self.dashboard(False)
        app.profile_model = "tiny"
        app.requested_limits = {"max_model_len": 230000, "max_num_seqs": 2}

        def read(route, *_):
            if route == "/v1/models":
                return {"data": [{"id": "tiny", "state": "resident", "max_model_len": 110000}]}
            if route == "/admin/fleet":
                return {}
            self.assertEqual(route, "/server_info?model=tiny")
            app.advance_engine_generation()
            return {"server": {"model": "tiny", "max_num_seqs": 1}, "engine": {"max_num_batched_tokens": 512}}

        app.read_engine = read
        status = app.status()
        self.assertEqual(status["generation"], 1)
        self.assertIsNone(status["active"]["limits"])
        self.assertIsNone(app.requested_limits)

    def test_observe_has_no_launch_request_and_distinguishes_slots_from_the_live_cap(self):
        app = self.dashboard(True)
        app.read_engine = lambda route, *_: {
            "/v1/models": {"data": [{"id": "tiny", "state": "ready"}]},
            "/server_info?model=tiny": {"server": {"model": "tiny", "max_num_seqs": 2, "max_in_flight": 1,
                                                  "max_model_len": 125000}, "engine": {"max_num_batched_tokens": -1}},
        }.get(route)
        self.assertEqual(app.status()["active"]["limits"],
                         {"requested": None, "max_model_len": 125000, "max_num_seqs": 2,
                          "max_in_flight": 1, "max_num_batched_tokens": None})

    def test_switch_checks_before_stop_without_loading_or_reserving_the_current_port(self):
        app = self.dashboard(False)
        with tempfile.TemporaryDirectory() as scratch, patch("dashboard.subprocess.run") as check, \
                patch("dashboard.host_memory") as memory:
            root = Path(scratch)
            model = root / "other model.rad"
            model.touch()
            profile = root / "profiles/other.yaml"
            profile.parent.mkdir()
            profile.write_text("server:\n  process-per-card: true\nmodels:\n  other:\n    model: other.rad\n"
                               "    tp: 2\n    host-pool-mib: 2048\n    expert-ram-mib: 1024\n"
                               "    prefix-cache-mib: 1024\n    host-headroom-mib: 7168\n", encoding="utf-8")
            app.root = root / "state"
            app.catalog = Catalog(root, root / "user")
            current = app.process
            body = {"profile": "other", "model_path": str(model), "buses": "3,9", "context": 4096,
                    "expected_generation": app.generation, "engine_port": app.engine_port, "drafting": "off"}
            with self.assertRaisesRegex(ValueError, "server changed"):
                app.check_switch({**body, "expected_generation": -1})
            with self.assertRaisesRegex(ValueError, "existing local"):
                app.check_switch({**body, "model_path": str(root / "missing.rad")})
            with socket.socket() as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen()
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    app.check_switch({**body, "engine_port": occupied.getsockname()[1]})
            check.assert_not_called()
            check.return_value = SimpleNamespace(returncode=1, stdout=b"")
            with self.assertRaisesRegex(ValueError, "validation"):
                app.check_switch(body)
            check.return_value = SimpleNamespace(returncode=0, stdout=b"serve: WARNING: sidecar is missing: x")
            with self.assertRaisesRegex(ValueError, "missing"):
                app.check_switch(body)
            check.return_value = SimpleNamespace(returncode=0, stdout=b"")
            need = (21 << 30) + (40 << 20)  # with the 40 MiB a job of two shares (catalog.PPC_ROWS_MIB)
            memory.return_value = {"available": need - 1}
            with self.assertRaisesRegex(ValueError, "21.0 GiB"):
                app.check_switch(body)
            memory.return_value = {"available": need}
            with patch("dashboard.check_engine_port") as probe:
                app.check_switch(body)
                probe.assert_not_called()
            args = check.call_args.args[0]
            self.assertEqual(Path(args[args.index("-File") + 1]).name, "serve.ps1")
            self.assertIn("-Check", args)
            self.assertIn("-SwitchCheck", args)
            self.assertEqual(args[args.index("-Bus") + 1], "3,9")
            self.assertNotIn("-Fetch", args)
            self.assertIn(str(model), args)
            self.assertFalse(Path(args[args.index("-Profile") + 1]).exists())
            # When blank, the launcher must check settings.json and the caller mask itself.
            check.return_value = SimpleNamespace(returncode=1, stdout=b"")
            for buses in ("", "0x03,255"):
                with self.assertRaisesRegex(ValueError, "PCI"):
                    app.check_switch({**body, "buses": buses})
                args = check.call_args.args[0]
                self.assertIn("-SwitchCheck", args)
                if buses:
                    self.assertEqual(args[args.index("-Bus") + 1], "3,255")
                else:
                    self.assertNotIn("-Bus", args)
            with self.assertRaisesRegex(ValueError, "distinct"):
                app.check_switch({**body, "buses": "3,0x03"})
            self.assertIs(app.process, current)
            self.assertEqual(app.generation, body["expected_generation"])
            self.assertEqual(app.stage, "starting")

    def test_download_reports_the_launchers_file_and_patch_only_for_this_pid_and_generation(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            path = str(root / "fetched β.rad")
            good = {"generation": 7, "pid": 4242, "model_path": path, "plugin": "fast"}
            for report, expected in ((good, (path, "fast")), ({**good, "plugin": ""}, (path, "")),
                                     ({**good, "pid": 42}, ("", "")), ({**good, "generation": 6}, ("", "")),
                                     (None, ("", "")), ("bad JSON", ("", ""))):
                with self.subTest(report=report), tempfile.TemporaryDirectory(dir=root) as run:
                    app = self.dashboard(False)
                    app.process, app.stage, app.generation = None, "downloading", 7
                    app.key, app.adapters = "fixture", []
                    app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": "resident"}]})
                    app.serve_command = Mock(return_value=["launcher"])
                    app.download = DownloadRun(Path(run), {"destination": str(root)})
                    log = Path(run) / "launcher.log"

                    def launch(*args, stdout, **kwargs):
                        app.download.gate.touch()
                        self.assertEqual(app.status()["stage"], "launching")
                        if report is not None:
                            value = json.dumps(report, ensure_ascii=False) if isinstance(report, dict) else report
                            Path(run, "server.log.identity.json").write_text(value, encoding="utf-8")
                        stdout.write(b"4242\n")
                        return SimpleNamespace(returncode=0)

                    with patch("dashboard.host_memory", return_value=None), \
                            patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
                            patch("dashboard.subprocess.run", side_effect=launch), \
                            patch("dashboard.EngineProcess", return_value=FakeEngine()):
                        self.assertEqual(app.status()["stage"], "downloading")
                        app.launch(["-Fetch"], log, app.download, generation=7)
                        status = app.status()
                    self.assertTrue(status["can_stop"])
                    self.assertEqual(status["completed_download"], 7)
                    active = status["active"]
                    self.assertEqual((active["model_path"], active["plugin"]), expected)

    def test_user_managed_key_sources(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            key_file = root / "api key.txt"
            key_file.write_bytes(b"\xef\xbb\xbfmy-test-key\r\n")
            self.assertEqual(client_api_key(root, f"file:{key_file}"), "my-test-key")
            with patch.dict(os.environ, {"TEST_DASHBOARD_CLIENT_KEY": "other-user-key"}):
                (root / "settings.json").write_text('{"api_key":"env:TEST_DASHBOARD_CLIENT_KEY"}', encoding="utf-8")
                self.assertEqual(client_api_key(root, ""), "other-user-key")
            key_file.write_text("first\nsecond", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "single nonempty line"):
                client_api_key(root, f"file:{key_file}")
            with self.assertRaisesRegex(ValueError, "user-managed key"):
                client_api_key(root, "off")

    def test_renderer_http_never_contains_managed_engine_credential(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            app = self.dashboard(False)
            app.key = "known-fixture-generated-private-key"
            app.logs = (root / "server.log",)
            app.logs[0].write_text(f"Engine trace {app.key}", encoding="utf-8")
            app.read_engine = Mock(return_value={"data": [{"id": "fixture-model", "state": "resident"}]})
            # Give every renderer-side store a disposable root.
            app.data = UserData(root / "dashboard")
            app.desktop = True
            app.model_scan.start = Mock()
            app.chat.history = History(root / "dashboard")
            app.benchmarks.root = root / "dashboard/benchmarks"
            with Server(0, app) as server:
                background = threading.Thread(target=server.serve_forever, daemon=True)
                background.start()
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
                try:
                    for path in ("/", "/api/status", "/api/chat", "/api/catalog", "/api/preferences",
                                 "/api/update", "/api/benchmarks", "/api/chat/history", *WELCOME_DOCUMENTS):
                        conn.request("GET", path, headers={"X-Brilliance-Dashboard": "1"})
                        result = conn.getresponse()
                        payload = result.read()
                        self.assertEqual(result.status, 200, path)
                        self.assertNotIn(app.key.encode(), payload, path)
                        if path == "/api/status":
                            self.assertIn(b"[redacted]", payload)
                        if path in WELCOME_DOCUMENTS:
                            self.assertEqual(payload, welcome_document(path).read_bytes())
                        if path == "/api/guide/agent":
                            self.assertIn(b"# Operate Brilliance with a local agent", payload)
                        if path == "/api/guide/server":
                            self.assertIn(b"# Brilliance Server", payload)
                    app.model_scan.start.assert_not_called()
                    conn.request("POST", "/api/live-monitor", b'{"action":"copy-key","generation":0}',
                                 headers={"Content-Type": "application/json", "X-Brilliance-Dashboard": "1",
                                          "Origin": "https://example.invalid"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 403)
                    self.assertNotIn(app.key.encode(), reply.read())
                finally:
                    conn.close()
                    server.shutdown()
                    background.join()


class FakeEngine:
    """A model server process that leaves when told to: stands in for an engine still draining."""

    def __init__(self):
        self.pid = 4242
        self.left = threading.Event()
        self.closed = 0

    def running(self):
        return not self.left.is_set()

    def close(self):
        self.closed += 1


class StopLifecycleTests(unittest.TestCase):
    """dpol-lifecycle (B1): a stop that outlasts stop-server.ps1's wait (exit 3) stays "stopping" with its
    elapsed time, Stop isn't offered again, and no second Ctrl-Break is sent, not even on close. The stop
    script is faked: no engine is wedged."""

    def setUp(self):
        options = SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None, observe=None,
                                  engine_port=18111, goose="missing-goose-acp.exe", port=18110)
        self.app = Dashboard(options)
        self.engine = FakeEngine()
        self.app.process, self.app.stage = self.engine, "starting"
        for name, value in (("STOP_POLL_S", 0.01), ("STOP_WAIT_S", 0.2)):
            patcher = patch(f"dashboard.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.left.set)

    def stop_script(self, code):
        result = SimpleNamespace(returncode=code, stdout=b"stop: 4242 still running after 120 s. Not killed; ask the user.",
                                 stderr=b"")
        patcher = patch("dashboard.subprocess.run", return_value=result)
        run = patcher.start()
        self.addCleanup(patcher.stop)
        return run

    def wait_for(self, check, what):
        deadline = time.monotonic() + 5
        while not check():
            if time.monotonic() > deadline:
                self.fail(f"timed out waiting for {what}")
            time.sleep(0.01)

    def test_a_timed_out_stop_keeps_waiting_with_no_second_ctrl_break(self):
        run = self.stop_script(3)
        self.app.stop()
        self.wait_for(lambda: self.app.stop_waiting, "the stop to time out")
        status = self.app.status()
        self.assertEqual(status["stage"], "stopping")
        self.assertTrue(status["stop_waiting"])
        self.assertIsInstance(status["stop_elapsed"], int)
        self.assertEqual(status["message"], "The engine is finishing its work and freeing the cards.")
        self.assertFalse(status["can_stop"])
        self.assertFalse(status["can_start"])
        self.assertIsNone(status["load_elapsed"])
        with self.assertRaisesRegex(ValueError, "no running dashboard-managed model"):
            self.app.stop()
        time.sleep(0.1)
        self.assertEqual(self.app.stage, "stopping")
        self.engine.left.set()
        self.app.worker.join(5)
        status = self.app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertTrue(status["can_start"])
        self.assertIsNone(status["stop_elapsed"])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.engine.closed, 1)
        self.assertIn("stop-server.ps1", " ".join(run.call_args.args[0]))

    def test_close_during_a_timed_out_stop_sends_nothing_more(self):
        run = self.stop_script(3)
        self.app.stop()
        self.wait_for(lambda: self.app.stop_waiting, "the stop to time out")
        self.assertFalse(self.app.start_drain())    # the engine is still draining: the close gives up
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.app.stage, "stopping")
        self.engine.left.set()
        self.app.resume_after_failed_update()
        status = self.app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.engine.closed, 1)

    def test_a_stop_that_never_reached_the_engine_can_be_retried(self):
        run = self.stop_script(1)
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual(self.app.stage, "starting")
        self.assertIn("You can retry Stop", self.app.message)
        self.assertIsNone(self.app.break_sent)
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual(run.call_count, 2)

    def test_a_prompt_stop_finishes(self):
        run = self.stop_script(0)
        result = run.return_value
        run.side_effect = lambda *args, **kwargs: (self.engine.left.set(), result)[1]   # the engine leaves in time
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual((self.app.stage, self.app.message, self.app.process), ("idle", "Model stopped.", None))
        self.assertEqual(run.call_count, 1)


class FirstStartTests(unittest.TestCase):
    """u-2: the first start of an unpacked copy is the launcher's decision (serve.ps1 -Background writes it to
    the load's own first-start.json; win/libexec/settings.ps1, "the first start"). The companion shows the
    launcher's note once its engine log has been silent for the launcher's threshold, and records the copy
    in the launcher's marker only once the model is ready."""

    NOTE = "Windows Security is checking the new files. This happens once after unpacking and can take a few minutes."

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.user = self.root / "user"
        self.run_dir = self.user / "dashboard" / "0123456789abcdef"
        self.run_dir.mkdir(parents=True)
        self.state_file = self.run_dir / FIRST_START_FILE
        self.engine_log = self.run_dir / "server.log"
        self.marker = self.user / "first-start.txt"
        options = SimpleNamespace(model_dir=[], state_dir=self.user / "dashboard", exe=None, observe=None,
                                  engine_port=18111, goose="missing-goose-acp.exe", port=18110, user_dir=self.user)
        self.app = Dashboard(options)
        self.clock = [1000.0]
        patcher = patch("dashboard.time.monotonic", lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def decision(self, first, quiet_s=20):
        # As Write-BrlFirstStartState writes it (ConvertTo-Json -Compress, UTF-8 without a byte-order mark).
        return {"schema": 1, "first_start": first, "copy": "2026.12.14+abc123",
                "marker": str(self.marker), "quiet_s": quiet_s, "note": self.NOTE}

    def begin_load(self, decision):
        """A load as load() sets it up: the launcher has written its head lines and its decision."""
        app = self.app
        app.process, app.stage = SimpleNamespace(running=lambda: True), "starting"
        app.logs = (self.run_dir / "launcher.log", self.engine_log)
        app.launch_started = self.clock[0]
        app.first_start_file, app.first_start = self.state_file, None
        app.engine_log_size, app.engine_log_changed = None, self.clock[0]
        app.first_start_said = app.first_start_recorded = False
        self.engine_log.write_text("serve: 2026-12-14 C:\\pkg\\bin\\radiance.exe --config a.yaml\n", encoding="utf-8")
        if decision is not None:
            self.state_file.write_text(json.dumps(decision) + "\n", encoding="utf-8")

    def status_at(self, seconds, ready=False):
        self.clock[0] = 1000.0 + seconds
        with patch.object(self.app, "read_engine", side_effect=ValueError("not listening yet")):
            if not ready:
                return self.app.status()
        with patch.object(self.app, "read_engine", return_value={"data": [{"id": "a", "status": {"value": "loaded"}}]}), \
             patch.object(self.app, "available_ids", return_value=["a"]):
            return self.app.status()

    def test_the_decision_is_read_only_when_whole(self):
        self.assertIsNone(first_start_state(self.state_file))
        self.state_file.write_text('{"schema":1,"first_start":tr', encoding="utf-8")
        self.assertIsNone(first_start_state(self.state_file), "a file still being written")
        for broken in ({**self.decision(True), "schema": 2}, {**self.decision(True), "first_start": "yes"},
                       {**self.decision(True), "quiet_s": 0}, {**self.decision(True), "note": ""},
                       {k: v for k, v in self.decision(True).items() if k != "marker"}):
            self.state_file.write_text(json.dumps(broken), encoding="utf-8")
            self.assertIsNone(first_start_state(self.state_file), broken)
        self.state_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(self.decision(True)).encode())
        self.assertEqual(first_start_state(self.state_file), self.decision(True))

    def test_first_start_and_silence_shows_the_launchers_note(self):
        self.begin_load(self.decision(True))
        self.assertIsNone(self.status_at(1)["first_start_note"])
        status = self.status_at(20.5)
        self.assertEqual(status["stage"], "loading")
        self.assertIsNone(status["first_start_note"], "19.5 s since the log last grew")
        self.assertEqual(self.status_at(21.5)["first_start_note"], self.NOTE)
        # The engine's own stall report (120 s) adds lines; the note stays for the rest of this load.
        with self.engine_log.open("a", encoding="utf-8") as log:
            log.write("W startup: nothing has been logged for 120 s since the line above.\n")
        self.assertEqual(self.status_at(122)["first_start_note"], self.NOTE)

    def test_a_log_that_keeps_growing_gets_no_note(self):
        self.begin_load(self.decision(True))
        for second in range(0, 120, 10):
            with self.engine_log.open("a", encoding="utf-8") as log:
                log.write(f"I radiance: step {second}\n")
            self.assertIsNone(self.status_at(second)["first_start_note"])

    def test_a_later_start_never_shows_the_note(self):
        self.begin_load(self.decision(False))
        self.assertIsNone(self.status_at(1)["first_start_note"])
        self.assertIsNone(self.status_at(600)["first_start_note"], "a long silence on a later start says nothing")
        self.assertIsNone(self.status_at(601, ready=True)["first_start_note"])
        self.assertFalse(self.marker.exists(), "a later start writes no marker")

    def test_no_decision_no_note(self):
        """An earlier load's file is never read (each load has a new folder), and none written yet means none."""
        (self.user / "dashboard" / "fedcba9876543210").mkdir()
        (self.user / "dashboard" / "fedcba9876543210" / FIRST_START_FILE).write_text(json.dumps(self.decision(True)))
        self.begin_load(None)
        self.assertIsNone(self.status_at(300)["first_start_note"])

    def test_the_marker_is_written_only_after_ready(self):
        self.begin_load(self.decision(True))
        self.status_at(30)
        self.assertFalse(self.marker.exists(), "not while the model is still starting")
        status = self.status_at(150, ready=True)
        self.assertEqual(status["stage"], "ready")
        self.assertIsNone(status["first_start_note"])
        self.assertEqual(self.marker.read_bytes(), b"2026.12.14+abc123\n")
        self.marker.write_text("edited\n", encoding="utf-8")
        self.status_at(151, ready=True)
        self.assertEqual(self.marker.read_text(encoding="utf-8"), "edited\n", "recorded once per load")

    def test_a_failed_first_start_records_nothing(self):
        self.begin_load(self.decision(True))
        self.status_at(30)
        self.app.process = SimpleNamespace(running=lambda: False, close=lambda: None)
        status = self.status_at(31)
        self.assertEqual(status["stage"], "failed")
        self.assertIsNone(status["first_start_note"])
        self.assertFalse(self.marker.exists())

    def test_the_note_waits_while_bytes_are_read_and_outside_a_load(self):
        state, reading = self.decision(True), True
        self.assertIsNone(first_start_note(state, "loading", True, reading))
        for stage in ("idle", "downloading", "ready", "failed", "stopping"):
            self.assertIsNone(first_start_note(state, stage, True, False), stage)
        for stage in ("launching", "starting", "loading"):
            self.assertEqual(first_start_note(state, stage, True, False), self.NOTE, stage)
        self.assertIsNone(first_start_note(state, "loading", False, False), "not before the silence")
        self.assertIsNone(first_start_note(None, "loading", True, False))

    def test_only_the_launchers_marker_in_this_user_folder_is_written(self):
        self.assertFalse(record_first_start({**self.decision(True), "marker": str(self.root / "elsewhere.txt")}, self.user))
        self.assertFalse(record_first_start({**self.decision(True), "first_start": False}, self.user))
        self.assertFalse(self.marker.exists())
        self.assertTrue(record_first_start(self.decision(True), self.user))
        self.assertEqual(self.marker.read_bytes(), b"2026.12.14+abc123\n")

    def test_the_launcher_is_told_where_to_write_the_decision(self):
        result = SimpleNamespace(returncode=1)
        log = self.run_dir / "launcher.log"
        with patch.dict(os.environ, {"BRILLIANCE_FIRST_START_STATE": str(self.root / "stale.json")}), \
                patch("dashboard.subprocess.run", return_value=result) as run, \
                patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True):
            self.app.key = "k"
            self.app.launch(["-Profile", "a.yaml"], log, first_start=self.state_file)
            self.assertEqual(run.call_args.kwargs["env"]["BRILLIANCE_FIRST_START_STATE"], str(self.state_file))
            self.app.launch(["-Profile", "a.yaml"], log)
            self.assertNotIn("BRILLIANCE_FIRST_START_STATE", run.call_args.kwargs["env"],
                             "a value left in the environment never reaches the launcher")


class ContextRecoveryTests(unittest.TestCase):
    def test_usage_chunk_preserves_reported_decode_rate(self):
        metrics = CompletionMetrics(True)
        metrics.feed(b'data: {"choices":[{"delta":{"content":"usage"}}]}\n\ndata: {"usage":')
        self.assertIsNone(metrics.latest)
        metrics.feed(b'{"prompt_tokens":45,"completion_tokens":9},"timings":{"predicted_per_second":88.9}}\n\n')
        self.assertEqual(metrics.latest, {"prompt": 45, "completion": 9, "decode": 88.9})

    def test_cancel_and_provider_error_retire_acp_and_its_credential(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                app = GooseChat(["stub"], Path("unused"), "http://localhost:18110")
                session = app.current = Session(app, "tiny", "key", 4096)
                session.acp = acp = Mock()
                if cancelled:
                    acp.reply.return_value = {"stopReason": "cancelled"}
                else:
                    acp.reply.side_effect = GooseError("fixture rejected this prompt")
                app.worker = Mock()
                session.turn = threading.Event()
                session.state = "ready"
                session.busy = True
                session.cancelling = cancelled
                session.user_message = {"id": "user", "role": "user", "text": "visible instruction"}
                session.messages.append(session.user_message)
                if not cancelled:
                    session.reply = {"id": "reply", "role": "goose", "text": "fixture rejected this prompt"}
                    session.messages.append(session.reply)
                old_relay = session.token
                session.run_prompt((1, None))
                self.assertEqual(session.messages[-1]["text"], "visible instruction")
                self.assertEqual(session.messages[-1]["status"], "cancelled" if cancelled else "failed")
                self.assertTrue(session.context_reset)
                self.assertFalse(session.busy)
                self.assertEqual(session.state, "starting")
                self.assertIsNone(app.provider_session(old_relay))
                app.worker.assert_called_once_with(session.reopen, acp)


OVERFLOW_BODY = json.dumps({"error": {
    "message": "This model's maximum context length is 8192 tokens: the request (8573 tokens) exceeds the available "
               "context size (8192 tokens) and leaves nothing to generate into; shorten the prompt by at least 382 tokens",
    "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
    "n_prompt_tokens": 8573, "n_ctx": 8192}})


class ContextOverflowTests(unittest.TestCase):
    def test_small_context_names_the_setting_and_keeps_the_agent_phrase(self):
        error = context_overflow(OVERFLOW_BODY)
        self.assertEqual(error["code"], "context_length_exceeded")
        self.assertEqual((error["n_ctx"], error["n_prompt_tokens"]), (8192, 8573))
        message = error["message"]
        self.assertIn("maximum context length is 8192 tokens", message)
        self.assertIn("8,192 tokens of context", message)
        self.assertIn("This request needs 8,573 tokens.", message)
        self.assertIn("Open Local Models, then Context", message)
        self.assertIn("16,384 or more", message)
        # Goose HTML-escapes the text it shows.
        self.assertFalse(set("{<>&") & set(message), message)

    def test_large_context_suggests_a_new_chat_not_16k(self):
        body = json.loads(OVERFLOW_BODY)
        body["error"].update(n_ctx=32768, n_prompt_tokens=33000)
        message = context_overflow(json.dumps(body))["message"]
        self.assertIn("maximum context length is 32768 tokens", message)
        self.assertIn("Start a new chat", message)
        self.assertNotIn("16,384", message)

    def test_other_errors_pass_through(self):
        for raw in ("", "not json", "[]", json.dumps({"error": "plain"}),
                    json.dumps({"error": {"code": "invalid_value", "message": "x"}}),
                    json.dumps({"error": {"code": "context_length_exceeded", "message": "x"}})):
            self.assertIsNone(context_overflow(raw), raw)

    def test_relay_replaces_engine_overflow_body_and_logs_max_tokens(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import dashboard as dashboard_module
        received = []

        class Engine(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                payload = OVERFLOW_BODY.encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        self.addCleanup(engine.server_close)
        self.addCleanup(engine.shutdown)
        app = ReadinessTests.dashboard(None, True)
        app.engine_port = engine.server_port
        session = SimpleNamespace(model="tiny", context=8192, engine_key="engine-secret", connections=set(),
                                  inference_active=lambda: True, forward_attachments=lambda _messages: None,
                                  cleaned=lambda value, limit=None: value[:limit])
        app.chat.provider_session = lambda token, _generation: session if token == "relay-token" else None
        dashboard_module._logged_max_tokens.clear()
        with Server(0, app) as server, patch("sys.stderr") as stderr:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for _ in range(2):
                    body = json.dumps({"model": "tiny", "max_tokens": 4096, "stream": True,
                                       "messages": [{"role": "user", "content": "hello"}]})
                    conn.request("POST", "/goose/v1/chat/completions", body,
                                 {"Authorization": "Bearer relay-token", "Content-Type": "application/json"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 400)
                    error = json.loads(reply.read())["error"]
                    self.assertEqual(error["code"], "context_length_exceeded")
                    self.assertIn("maximum context length is 8192 tokens", error["message"])
                    self.assertIn("16,384 or more", error["message"])
                    self.assertNotIn("Server HTTP", error["message"])
            finally:
                conn.close()
                server.shutdown()
                background.join()
        self.assertEqual(len(received), 2)
        logged = "".join(str(call.args[0]) for call in stderr.write.call_args_list)
        self.assertEqual(logged.count("Goose request max_tokens: 4096"), 1, logged)
        self.assertNotIn("hello", logged)


class ChatModeTests(unittest.TestCase):
    def test_mode_defaults_and_saved_chats(self):
        chat = GooseChat(["stub"], Path("unused"), "http://localhost:18110")
        self.assertEqual(Session(chat, "tiny", "key", 4096).mode, "agent")  # recipes and schedules
        self.assertEqual(Session(chat, "tiny", "key", 4096, mode="chat").mode, "chat")
        # A saved chat keeps its mode; one saved before modes existed was an Agent chat.
        def record(letter, **mode):
            return {"id": letter * 32, "title": "t", "messages": [], **mode}

        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("a", mode="chat"), mode="agent").mode, "chat")
        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("b"), mode="chat").mode, "agent")
        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("c", mode="bogus")).mode, "agent")
        session = Session(chat, "tiny", "key", 4096, mode="chat")
        self.assertEqual(session.snapshot(1)["mode"], "chat")

    def test_mode_is_saved_with_the_chat(self):
        with tempfile.TemporaryDirectory() as temp:
            chat = GooseChat(["stub"], Path(temp) / "goose", "http://localhost:18110", History(Path(temp)))
            session = chat.current = Session(chat, "tiny", "key", 4096, mode="chat")
            session.messages.append({"id": "user", "role": "user", "text": "hello"})
            session.archive()
            record = chat.saved(session.id)
            self.assertEqual(record["mode"], "chat")
            self.assertEqual(Session(chat, "tiny", "key", 4096, record=record).mode, "chat")

    def test_drop_removes_developer_and_verifies(self):
        from goose_extensions import CHAT_MODE_DROPS, GooseExtensions
        self.assertEqual(CHAT_MODE_DROPS, ("developer", "summon", "tom", "extensionmanager"))
        extensions = GooseExtensions()
        live = {"developer": {"key": "developer"}, "summon": {"key": "summon"}, "fixture-mcp": {"key": "fixture-mcp"}}
        calls = []

        def request(_acp, method, params=None, timeout=12):
            calls.append((method, params))
            return {}

        extensions.request = request
        extensions.session_entries = lambda _acp, _id, _timeout=12: {"fixture-mcp": {"key": "fixture-mcp"}}
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        # Only the loaded defaults are removed; an extension the user added stays.
        self.assertEqual((list(kept), error), (["fixture-mcp"], ""))
        self.assertEqual(calls, [("session/extensions/remove", {"sessionId": "s1", "extensionKey": key})
                                 for key in ("developer", "summon")])
        extensions.session_entries = lambda _acp, _id, _timeout=12: live
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        self.assertIn("kept some tools", error)

        def refuse(*_args, **_kwargs):
            raise GooseError("fixture")

        extensions.request = refuse
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        self.assertIs(kept, live)
        self.assertIn("could not turn off", error)

    def test_drop_keeps_setups_and_restore_adds_them_back(self):
        from goose_extensions import CHAT_MODE_DROPS, GooseExtensions
        extensions = GooseExtensions()
        developer = {"type": "platform", "name": "developer", "timeout": 30}
        live = {"developer": {"key": "developer"}, "fixture-mcp": {"key": "fixture-mcp"}}
        calls = []

        def request(_acp, method, params=None, timeout=12):
            calls.append((method, params, timeout))
            if method == "session/extensions/list":
                return {"extensions": [{"extensionKey": "developer", "extension": developer},
                                       {"extensionKey": "fixture-mcp", "extension": {"type": "mcp"}}]}
            return {}

        extensions.request = request
        extensions.session_entries = lambda _acp, _id, _timeout=12: {"fixture-mcp": {"key": "fixture-mcp"}}
        saved = {}
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live, saved)
        self.assertEqual((list(kept), error, saved), (["fixture-mcp"], "", {"developer": developer}))
        # Agent: the saved setup comes back; a default without one uses Goose's enabled entry or its platform
        # extension; a default the user turned off in Goose's settings stays off.
        calls.clear()
        installed = {"summon": {"enabled": True, "extension": {"type": "platform", "name": "summon", "description": "s"}},
                     "tom": {"enabled": False, "extension": {"type": "platform", "name": "tom"}}}
        everything = {key: {"key": key} for key in ("developer", "summon", "extensionmanager", "fixture-mcp")}
        extensions.session_entries = lambda _acp, _id, _timeout=12: everything
        kept, error = extensions.restore(None, "s1", CHAT_MODE_DROPS, {"fixture-mcp": {}}, saved, installed)
        self.assertEqual((kept, error), (everything, ""))
        self.assertEqual(calls, [
            ("session/extensions/add", {"sessionId": "s1", "extension": developer}, 35),
            ("session/extensions/add", {"sessionId": "s1", "extension": installed["summon"]["extension"]}, 305),
            ("session/extensions/add", {"sessionId": "s1", "extension": {"type": "platform", "name": "extensionmanager"}}, 305)])
        extensions.session_entries = lambda _acp, _id, _timeout=12: {}
        self.assertIn("did not turn all", extensions.restore(None, "s1", CHAT_MODE_DROPS, {}, saved, installed)[1])

        def refuse(*_args, **_kwargs):
            raise GooseError("fixture")

        extensions.request = refuse
        self.assertIn("could not turn the tools back on",
                      extensions.restore(None, "s1", CHAT_MODE_DROPS, {}, saved, installed)[1])

    def mode_session(self, temp, mode):
        chat = GooseChat(["stub"], Path(temp) / "goose", "http://localhost:18110", History(Path(temp)))
        session = chat.current = Session(chat, "tiny", "key", 4096, mode=mode)
        session.acp, session.session_id, session.state = Mock(), "acp-fixture", "ready"
        session.messages.append({"id": "user", "role": "user", "text": "hello"})
        session.archive()
        fake = Mock()
        fake.request.return_value = {"tools": [], "availableCommands": []}
        chat.settings = SimpleNamespace(extensions=fake)
        return chat, session, fake

    def test_switch_mode_changes_extensions_and_history(self):
        with tempfile.TemporaryDirectory() as temp:
            chat, session, fake = self.mode_session(temp, "chat")
            fake.session_entries.return_value = {}
            fake.restore.return_value = ({"developer": {"key": "developer"}}, "")
            session.mode_restore = {"developer": {"type": "platform", "name": "developer"}}
            session.switch_mode("agent", {"tom": {}})
            self.assertEqual(session.mode, "agent")
            self.assertEqual(fake.restore.call_args.args[2:],
                             (("developer", "summon", "tom", "extensionmanager"), {}, session.mode_restore, {"tom": {}}))
            self.assertEqual(list(session.live_extensions), ["developer"])
            self.assertEqual(chat.saved(session.id)["mode"], "agent")  # History remembers the latest mode.
            fake.session_entries.return_value = {"developer": {"key": "developer"}}
            fake.drop.return_value = ({}, "")
            session.switch_mode("chat", {})
            self.assertIs(fake.drop.call_args.args[4], session.mode_restore)
            self.assertEqual((session.mode, session.live_extensions, chat.saved(session.id)["mode"]), ("chat", {}, "chat"))
            revision = session.extension_revision
            session.switch_mode("chat", {})  # already Chat: nothing to do
            self.assertEqual(session.extension_revision, revision)
            # A refused change keeps the mode, shows the error and leaves History as it was.
            fake.restore.return_value = ({}, "Goose could not turn the tools back on for this chat. Open Extensions to add them.")
            with self.assertRaises(GooseError):
                session.switch_mode("agent", {})
            self.assertEqual((session.mode, chat.saved(session.id)["mode"]), ("chat", "chat"))
            self.assertIn("could not turn the tools back on", session.snapshot(1)["extension_error"])
            with self.assertRaises(ValueError):
                session.switch_mode("plain", {})
            session.launch_setup = object()
            with self.assertRaisesRegex(ValueError, "recipe chat"):
                session.switch_mode("agent", {})

    def test_failed_restore_reads_actual_tools_and_requires_explicit_recovery(self):
        from goose_extensions import GooseExtensions

        with tempfile.TemporaryDirectory() as temp:
            chat, session, _ = self.mode_session(temp, "chat")
            extensions = chat.settings.extensions = GooseExtensions()
            extensions.session_entries = Mock(side_effect=[{}, {"developer": {}}, {"developer": {}}, {}])
            def request(_acp, method, params, timeout=12):
                if method == "session/extensions/add" and params["extension"]["name"] == "summon":
                    raise GooseError("second add")
                if method == "session/extensions/list":
                    return {"extensions": [{"extensionKey": "developer", "extension": {
                        "type": "platform", "name": "developer"}}]}
                return {}

            extensions.request = request
            with self.assertRaisesRegex(GooseError, "turn the tools back on"):
                session.switch_mode("agent", {})
            self.assertEqual(session.live_extensions, {"developer": {}})
            with self.assertRaises(GooseError):
                session.prompt("blocked")
            session.projection.commands = [{"name": "compact"}]
            session.messages.append({"id": "answer", "role": "goose", "text": "previous answer"})
            self.assertFalse(session.context_view.ready_to_compact(session))
            session.acp.begin.assert_not_called()
            # Choosing the prior mode must verify again, even after a partial restore.
            session.switch_mode("chat", {})
            self.assertFalse(session.policy_error)
            self.assertTrue(session.context_view.ready_to_compact(session))
            self.assertNotIn("developer", session.live_extensions)
            self.assertIn("could not refresh", session.extension_error)

    def test_set_mode_waits_for_an_idle_chat_and_reads_settings_for_agent(self):
        with tempfile.TemporaryDirectory() as temp:
            chat, session, fake = self.mode_session(temp, "chat")
            session.switch_mode = Mock()
            installed = {"developer": {"enabled": True}}
            fake.config_entries.return_value = (installed, {})
            client = Mock()
            client.return_value.__enter__ = Mock(return_value="settings-acp")
            client.return_value.__exit__ = Mock(return_value=False)
            chat.settings.client = client
            self.assertEqual(chat.action({"session": session.id, "mode": "agent"}, "mode"), {"ok": True, "mode": "chat"})
            session.switch_mode.assert_called_once_with("agent", installed)
            session.switch_mode.reset_mock()
            chat.set_mode(session.id, "chat")
            session.switch_mode.assert_called_once_with("chat", {})
            session.busy = True
            with self.assertRaisesRegex(GooseError, "ready"):
                chat.set_mode(session.id, "agent")
            with self.assertRaises(GooseError):
                chat.set_mode("not-a-chat", "agent")

    def test_mode_route_reaches_the_chat(self):
        app = ReadinessTests().dashboard(False)
        app.chat_action = Mock(return_value={"ok": True, "mode": "agent"})
        with Server(0, app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                conn.request("POST", "/api/chat/mode", json.dumps({"session": "a" * 32, "mode": "agent"}),
                             {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"})
                reply = conn.getresponse()
                self.assertEqual((reply.status, json.loads(reply.read())), (202, {"ok": True, "mode": "agent"}))
                self.assertEqual(app.chat_action.call_args.args, ({"session": "a" * 32, "mode": "agent"}, "mode"))
            finally:
                conn.close()
                server.shutdown()
                background.join()

    def test_session_route_takes_chat_agent_or_nothing(self):
        app = ReadinessTests().dashboard(False)
        app.chat_session = Mock(return_value="b" * 32)
        with Server(0, app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for body, status, mode in (({"model": "tiny"}, 202, "chat"), ({"model": "tiny", "mode": "agent"}, 202, "agent"),
                                           ({"model": "tiny", "mode": "chat"}, 202, "chat"),
                                           ({"model": "tiny", "mode": "plain"}, 400, None)):
                    body.update(provider=LOCAL_PROVIDER, local=True)
                    app.chat_session.reset_mock()
                    conn.request("POST", "/api/chat/session", json.dumps(body),
                                 {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"})
                    reply = conn.getresponse()
                    reply.read()
                    self.assertEqual(reply.status, status, body)
                    if mode:
                        self.assertEqual(app.chat_session.call_args.kwargs["mode"], mode)
                    else:
                        app.chat_session.assert_not_called()
            finally:
                conn.close()
                server.shutdown()
                background.join()


class AttachmentTests(unittest.TestCase):
    def session(self, folder, vision=True, media=()):
        chat = GooseChat(["stub"], folder / "goose", "http://127.0.0.1:18110", History(folder))
        session = chat.current = Session(chat, "qwen", "key", 4096, vision=vision, media=media)
        session.acp = Mock()
        session.session_id = "acp-fixture"
        session.state = "ready"
        session.accepts_images = vision
        session.accepts_text_files = True
        chat.worker = Mock()
        return chat, session

    def test_prompt_sends_acp_image_and_saves_only_attachment_metadata(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            encoded = base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
            image = {"mimeType": "image/png", "data": encoded, "name": r"C:\photos\sample.png"}
            chat.action({"session": session.id, "text": "  Describe this.  ", "images": [image]}, "prompt")
            session.acp.begin.assert_called_once_with("session/prompt", {"sessionId": "acp-fixture", "prompt": [
                {"type": "text", "text": "Describe this."},
                {"type": "image", "mimeType": "image/png", "data": encoded},
            ]})
            with self.assertRaisesRegex(GooseError, "did not forward"):
                session.check_images([{"role": "user", "content": "Describe this."}])
            session.check_images([{"role": "user", "content": [{"type": "image_url",
                                  "image_url": {"url": f"data:image/png;base64,{encoded}"}}]}])
            session.acp.reply.return_value = {"stopReason": "end_turn"}
            session.run_prompt((1, None))
            saved = chat.saved(session.id)
            self.assertEqual(saved["messages"][0]["images"], [{"name": "sample.png", "mimeType": "image/png"}])
            self.assertEqual(saved["locator"], {"store_id": session.id, "session_id": "acp-fixture"})
            self.assertNotIn(encoded, json.dumps(saved))

    def test_input_limits_and_model_capability(self):
        encoded = base64.b64encode(b"GIF89a" + b"0" * (MAX_ATTACHMENT_BYTES // 2)).decode()
        valid = {"name": "one.gif", "mimeType": "image/gif", "data": encoded}
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            for images, error in (([valid] * 5, "4 files"), ([valid] * 2, "4 MiB"),
                                  ([{**valid, "data": "invalid"}], "supported image"),
                                  ([{**valid, "mimeType": "image/jpeg"}], "supported image"),
                                  ([{"mimeType": "text/plain", "data": "/w=="}], "Save text attachments as UTF-8"),
                                  ([{"mimeType": "application/pdf", "data": "eA=="}], "supported image")):
                with self.subTest(error=error), self.assertRaisesRegex(GooseError, error):
                    chat.action({"session": session.id, "text": "", "images": images}, "prompt")
            session.accepts_images = False
            with self.assertRaisesRegex(GooseError, "cannot accept image"):
                chat.action({"session": session.id, "text": "Image?", "images": [valid]}, "prompt")
            with self.assertRaisesRegex(GooseError, "cannot accept video"):
                chat.action({"session": session.id, "text": "", "attachments": [
                    {"mimeType": "video/mp4", "data": "eA=="}]}, "prompt")
            session.acp.begin.assert_not_called()
            self.assertEqual(session.messages, [])

    def test_image_only_turn_has_a_history_title(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            image = {"name": "fixture.webp", "mimeType": "image/webp",
                     "data": base64.b64encode(b"RIFF\x00\x00\x00\x00WEBPfixture").decode()}
            chat.action({"session": session.id, "text": "", "images": [image]}, "prompt")
            self.assertEqual(session.acp.begin.call_args.args[1]["prompt"], [
                {"type": "image", "mimeType": image["mimeType"], "data": image["data"]}])
            self.assertEqual(chat.saved(session.id)["title"], "Image attachment")

    def test_media_references_are_restored_across_chat_resume_and_removed_by_history(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch), media=("video", "audio"))
            video = b"\x00\x00\x00\x18ftypmp42fixture"
            audio = b"RIFF\x00\x00\x00\x00WAVEfixture"
            files = [{"name": "clip.mp4", "mimeType": "video/mp4", "data": base64.b64encode(video).decode()},
                     {"name": "tone.wav", "mimeType": "audio/wav", "data": base64.b64encode(audio).decode()},
                     {"name": "notes.txt", "mimeType": "text/plain", "data": "Zml4dHVyZSBub3Rlcw=="}]
            chat.action({"session": session.id, "text": "Summarize.", "attachments": files}, "prompt")
            parts = session.acp.begin.call_args.args[1]["prompt"]
            self.assertEqual(parts[-1], {"type": "resource", "resource": {
                "uri": "attachment:///notes.txt", "mimeType": "text/plain", "text": "fixture notes",
            }})
            wire_text = "\n".join(part["text"] for part in parts[:-1])
            fake = [{"role": "user", "content": "Goose dropped the marker"}]
            with self.assertRaisesRegex(GooseError, "did not forward"):
                session.forward_attachments(fake)
            messages = [{"role": "user", "content": wire_text}]
            session.forward_attachments(messages)
            self.assertEqual(list(media_urls(messages[0], "video")), [data_url("video/mp4", video)])
            self.assertEqual(list(media_urls(messages[0], "audio")), [data_url("audio/wav", audio)])
            self.assertNotIn("brilliance-media", json.dumps(messages))
            session.acp.reply.return_value = {"stopReason": "end_turn"}
            session.run_prompt((1, None))
            record = chat.saved(session.id)
            self.assertNotIn(base64.b64encode(video).decode(), json.dumps(record))
            resumed = Session(chat, "qwen", "key", 4096, record=record, media=("video", "audio"))
            messages = [{"role": "user", "content": wire_text}, {"role": "user", "content": "Another question."}]
            resumed.forward_attachments(messages)
            self.assertEqual(list(media_urls(messages[0], "video")), [data_url("video/mp4", video)])
            self.assertEqual(messages[1]["content"], "Another question.")
            owned = session.media_folder / record["messages"][0]["attachments"][0]["ref"]
            owned.write_bytes(video[:-1] + b"z")
            with self.assertRaisesRegex(GooseError, "saved media attachment is invalid"):
                resumed.forward_attachments([{"role": "user", "content": wire_text}])
            chat.current = None
            chat.delete_native = Mock()
            chat.delete(session.id)
            chat.collect()
            self.assertFalse(session.media_folder.exists())

    def test_status_trusts_only_explicit_capabilities_of_served_chat_models(self):
        app = ReadinessTests().dashboard(True)
        app.read_engine = Mock(side_effect=lambda path, *_: {"data": [
            {"id": "vision", "state": "resident", "capabilities": {"chat": True, "image": True, "video": True}},
            {"id": "text", "state": "resident", "capabilities": {"chat": True, "image": False}},
            {"id": "generator", "state": "ready", "capabilities": {"chat": False, "image": True}},
            {"id": "loading", "state": "loading", "capabilities": {"chat": True, "image": True}},
            {"id": "unknown", "state": "resident"},
        ]} if path == "/v1/models" else None)
        status = app.status()
        self.assertEqual(status["attachment_models"], {"vision": ["image", "video"], "text": [],
                                                       "generator": [], "unknown": []})
        self.assertEqual(status["chat_models"], ["vision", "text", "unknown"])
        self.assertEqual(list(app.model_routes.relay().models), status["chat_models"])
        self.assertTrue(app.scheduler_engine_readiness("unknown").ready)
        self.assertFalse(app.scheduler_engine_readiness("generator").ready)
        generator = app.read_engine("/v1/models")["data"][2]
        app.read_engine = Mock(return_value={"data": [generator]})
        status = app.status()
        self.assertTrue(status["ready"])
        self.assertEqual(status["models"], ["generator"])
        self.assertEqual(status["active"]["model"], "generator")
        self.assertEqual(status["active"]["chat_model"], "")
        self.assertEqual(status["chat_models"], [])
        with patch.object(app.chat, "bind") as bind:
            with self.assertRaises(GooseError):
                app.chat_session("generator")
            bind.assert_not_called()


class DesktopProtocolTests(unittest.TestCase):
    def test_welcome_has_desktop_agent_and_server_actions(self):
        welcome = (Path(__file__).resolve().parents[1] / "dashboard/index.html").read_text(encoding="utf-8")
        brand = '<span class="brand-word">Brilliance<span aria-hidden="true">!</span></span>'
        self.assertIn(f"<h2>{brand} Desktop App</h2>", welcome)
        self.assertIn("<h2>Agent-driven</h2>", welcome)
        self.assertIn(f"<h2>{brand} Server</h2>", welcome)
        self.assertIn('"Brilliance Server.cmd" &lt;profile&gt;', welcome)
        self.assertIn('id="welcome-hide" type="checkbox"', welcome)

    def test_tray_request_reports_the_native_outcome(self):
        app = ReadinessTests().dashboard(False)
        server = Mock(dashboard=app)
        app.shutdown = Mock(return_value=True)

        def native_host(request):
            command, enabled, token = request.split()
            self.assertEqual((command, enabled), ("TRAY", "1"))
            # A private desktop can reject the icon. A late reply for another request is ignored.
            desktop_control(server, [f"TRAY_RESULT {'0' * 16} 1\n",
                                     f"TRAY_RESULT {token} 0\n", "QUIT\n"], Mock())

        with patch("dashboard.desktop_report", side_effect=native_host):
            self.assertFalse(app.set_tray(True))
        self.assertEqual(app.tray_results, {})

    def test_rejected_drain_keeps_companion_alive_for_retry(self):
        server = Mock()
        server.dashboard.download_pending.return_value = False
        server.dashboard.shutdown.side_effect = [False, True]
        report = Mock()
        desktop_control(server, ["ignored\n", "QUIT\n", "QUIT\n"], report)
        report.assert_called_once_with("DRAIN_FAILED")
        server.shutdown.assert_called_once_with()

    def test_close_requires_confirmation_during_a_download(self):
        server = Mock()
        server.dashboard.download_pending.return_value = True
        report = Mock()

        def commands():
            yield "QUIT\n"
            server.dashboard.shutdown.assert_not_called()
            report.assert_called_once_with("CONFIRM_DOWNLOAD_CANCEL")
            yield "QUIT_CANCEL_DOWNLOAD\n"

        desktop_control(server, commands(), report)
        server.dashboard.shutdown.assert_called_once_with()
        server.shutdown.assert_called_once_with()

    def test_parent_eof_drains(self):
        server = Mock()
        server.dashboard.shutdown.return_value = False
        report = Mock()
        desktop_control(server, [], report)
        report.assert_called_once_with("DRAIN_FAILED")
        server.shutdown.assert_not_called()

    def test_desktop_start_binds_ephemeral_port_and_exits_after_quit_or_eof(self):
        script = Path(__file__).resolve().parents[1] / "dashboard/dashboard.py"
        for command in ("QUIT\n", ""):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as scratch:
                result = subprocess.run([sys.executable, "-B", str(script), "--desktop", "--port", "0",
                                         "--user-dir", scratch, "--observe", "18111"],
                                        input=command, capture_output=True, text=True, timeout=12)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stdout, r"^READY [1-9][0-9]+\s+$")


class HistoryTests(unittest.TestCase):
    def test_damaged_legacy_history_does_not_block_current_chats(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            history = History(folder)
            history.legacy.write_bytes(b"damaged SQLite database")
            chat_id = "f" * 32
            messages = [{"role": "user", "text": "Still usable"}]
            history.save(chat_id, "tiny", None, None, messages)
            self.assertEqual(history.read(chat_id)[0]["messages"], messages)
            self.assertEqual(history.legacy.read_bytes(), b"damaged SQLite database")

    def test_damaged_choices_recover_and_future_schema_is_preserved(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            data = UserData(folder)
            path = folder / "models.json"
            for raw in (b'{"selected":', b'{"schema":1,"recent":null}'):
                path.write_bytes(raw)
                choice = {"profile": "tiny", "path": "tiny.rad"}
                data.remember("models", choice)
                self.assertEqual(data.read()["models"]["recent"], [choice])
                backups = [p.read_bytes() for p in folder.glob("models.json.*.corrupt.bak")]
                self.assertIn(raw, backups)
            future = b'{"schema":2,"recent":[]}'
            path.write_bytes(future)
            with self.assertRaisesRegex(ValueError, "unsupported data schema"):
                data.remember("models", choice)
            self.assertEqual(path.read_bytes(), future)

    def test_reopen_delete_and_retention(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            history = History(folder)
            history.limit = 2
            messages = [{"id": "one", "role": "user", "text": "Saved title\nsecond line"}]
            ids = [f"{i:032x}" for i in range(4)]
            for item in ids[:2]:
                history.save(item, "tiny", "example", "goose-capsule", messages)
            # Age this chat independently from the capacity window.
            path = history.path(ids[0])
            store_json(path, {**history.record(path), "updated": 0})
            self.assertEqual(history.save(ids[2], "tiny", None, "capsule", messages), ids[:1])
            path = history.path(ids[1])
            record = history.record(path)
            store_json(path, {**record, "updated": record["updated"] - 1000})
            self.assertEqual(history.save(ids[3], "tiny", None, "capsule", messages), ids[1:2])
            reopened = History(folder)
            record, _ = reopened.read(ids[3])
            self.assertEqual((record["title"], record["messages"], record["locator"]),
                             ("Saved title", messages, {"store_id": ids[3], "session_id": "capsule"}))
            reopened.save(ids[3], "tiny", None, None, messages, events=[{"kind": "permission_decision"}])
            self.assertIsNone(reopened.read(ids[3])[0]["locator"])
            self.assertEqual(reopened.read(ids[3])[0]["events"], [{"kind": "permission_decision"}])
            reopened.delete(ids[3])
            self.assertIsNone(reopened.read(ids[3])[0])
            self.assertEqual([row["id"] for row in reopened.list()[0]], ids[2:3])
            with self.assertRaisesRegex(ValueError, "saved chat"):
                reopened.read("../outside")

    def test_preferences_migrate_and_back_up_old_data(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            preferences = folder / "preferences.json"
            original = b'{"view":"models","welcome_seen":true}'
            preferences.write_bytes(original)
            data = UserData(folder)
            self.assertEqual(data.read()["preferences"],
                             {"schema": 1, "view": "models", "welcome_seen": True, "welcome_hidden": False,
                              "theme": "dark", "model_scan": {}, "discover_hidden": False})
            self.assertEqual(preferences.with_suffix(".json.schema-0.bak").read_bytes(), original)
            self.assertFalse((folder / "contacts.json").exists())
            data.set_welcome_hidden(True)
            data.theme("light")
            UserData(folder).view("monitor")
            self.assertTrue(UserData(folder).read()["preferences"]["welcome_hidden"])
            self.assertEqual(UserData(folder).read()["preferences"]["theme"], "light")
            with self.assertRaisesRegex(ValueError, "hide the welcome screen"):
                data.set_welcome_hidden("false")
            UserData(folder).set_welcome_hidden(False)
            self.assertFalse(data.read()["preferences"]["welcome_hidden"])
            data.remember("workspaces", "test")
            data.remember("workspaces", "")
            self.assertEqual(data.read()["workspaces"], {"schema": 1, "selected": "", "recent": ["test"]})

    def test_navigation_view_writes_skip_repeats_and_stale_sequences(self):
        # Code review 0.4.4, finding 4: every hash change rewrote and flushed preferences.json, and
        # requests racing through the threaded companion could store an earlier view last.
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            data = UserData(folder)
            data.read()
            saved = lambda: json.loads((folder / "preferences.json").read_text(encoding="utf-8"))["view"]
            with patch("user_data.store_json", wraps=store_json) as stores:
                self.assertTrue(data.view("models", "a1", 1))
                self.assertFalse(data.view("models", "a1", 2), "the saved page is not rewritten")
                self.assertTrue(data.view("recipes", "a1", 4))
                self.assertFalse(data.view("chat", "a1", 3), "an older navigation arriving late is ignored")
                self.assertFalse(data.view("chat", "a1", 4), "a repeated sequence is ignored")
                self.assertTrue(data.view("chat", "b2", 1), "another page has its own sequence")
                self.assertTrue(data.view("models"), "requests without a sequence still work")
            self.assertEqual(stores.call_count, 4)
            self.assertEqual(saved(), "models")
            for client, sequence in (("a1", None), (None, 3), ("a/1", 5), ("a1", True), ("a1", -1),
                                     ("x" * 65, 9), (7, 9)):
                with self.subTest(client=client, sequence=sequence), \
                        self.assertRaisesRegex(ValueError, "Dashboard page"):
                    data.view("chat", client, sequence)
            self.assertEqual(saved(), "models")


class UpdateStatusTests(unittest.TestCase):
    def notice_fixture(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        app = SimpleNamespace(user=root / "user", closing=False, tray_request=Mock(return_value=True))
        (root / "MANIFEST.json").write_text(json.dumps({
            "brilliance": "2026.12.18", "source_commit": "a" * 40, "source_dirty": False
        }), encoding="utf-8")
        updates = Updates(app, root, True)
        offer = {"kind": "flat", "channel": "stable", "automatic": True, "checked": 100,
                 "outcome": "available", "candidate": {"version": "2026.12.19", "checksum": True}}
        return updates, app, offer

    def test_notifications_require_opt_in_fresh_checks_and_one_acceptance_per_version(self):
        updates, app, offer = self.notice_fixture()
        updates.notify_release(offer)
        app.tray_request.assert_not_called()
        updates.preferences({"automatic": True, "channel": "stable", "notify": True})
        updates.read_offer = Mock(return_value=offer)
        updates.invoke = Mock(return_value=SimpleNamespace(returncode=0))
        updates.refresh_automatic(offer)
        app.tray_request.assert_not_called()
        updates.refresh_automatic(dict(offer, checked=99))
        updates.check()
        app.tray_request.assert_called_once_with("UPDATE 2026.12.19")
        reopened = Updates(app, updates.package, True)
        reopened.notify_release(offer)
        app.tray_request.assert_called_once()
        offer["candidate"]["version"] = "2026.12.20"
        reopened.notify_release(offer)
        app.tray_request.assert_called_with("UPDATE 2026.12.20")
        reopened.preferences({"automatic": False, "channel": "stable", "notify": True})
        self.assertFalse(Updates(app, updates.package, True).notify)

    def test_notification_filters_and_native_failure_retry(self):
        updates, app, offer = self.notice_fixture()
        updates.preferences({"automatic": True, "channel": "stable", "notify": True})
        for fields in ({"kind": "scoop"}, {"stale": True}, {"error": "offline"}, {"automatic": False},
                       {"channel": "prerelease"},  # Response from before a switch to stable.
                       {"outcome": "offline"}, {"outcome": "current"}, {"outcome": "missing-checksum"},
                       {"candidate": None}, {"candidate": dict(offer["candidate"], checksum=False)},
                       {"candidate": dict(offer["candidate"], prerelease=True)},
                       {"candidate": dict(offer["candidate"], version="1.2.3\nQUIT")}):
            updates.notify_release(dict(offer, **fields))
        app.tray_request.assert_not_called()
        app.tray_request.side_effect = [False, TimeoutError(), True]
        for _ in range(4):
            updates.notify_release(offer)
        self.assertEqual(app.tray_request.call_count, 3)
        browser = Updates(app, updates.package, False)
        with self.assertRaises(ValueError):
            browser.preferences({"automatic": True, "channel": "stable", "notify": True})
        with self.assertRaises(ValueError):
            updates.preferences({"automatic": True, "channel": "stable", "notify": "true"})

    def test_idle_reads_spawn_updater_only_when_cache_or_preferences_change(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            app = SimpleNamespace(user=root / "user", lock=threading.Lock(), refresh=Mock(), process=None, stage="idle")
            updates = Updates(app, root, True)
            updates.identity = {"kind": "package", "version": "0.4.2"}
            updates.read_offer = Mock(return_value={"kind": "flat", "automatic": True})
            for _ in range(4):
                updates.snapshot()
            updates.read_offer.assert_called_once_with("-DashboardStatus")
            updates.preferences({"channel": "prerelease", "automatic": False})
            for _ in range(4):
                updates.snapshot()
            self.assertEqual(updates.read_offer.call_count, 2)
            settings = json.loads(updates.settings_file.read_bytes())
            self.assertEqual(settings, {"schema": 1, "update_channel": "prerelease", "update_check": False})
            updates.cache_file.parent.mkdir(parents=True)
            updates.cache_file.write_text("{}", encoding="utf-8")
            updates.snapshot()
            self.assertEqual(updates.read_offer.call_count, 3)


class AdapterKindTests(unittest.TestCase):
    def test_integrated_graphics_is_never_a_card(self):
        gib = 1 << 30
        cases = [("AMD Radeon AI PRO R9700", 32 * gib, True, False),
                 ("AMD Radeon RX 9060 XT", 16 * gib, True, False),
                 ("AMD Radeon RX 7600M XT", 8 * gib, True, False),
                 # An APU whose firmware carve-out is exactly 2 GiB.
                 ("AMD Radeon(TM) Graphics", 2 * gib, True, True),
                 ("Some AMD adapter", 2 * gib, True, True),
                 ("Some AMD adapter", 512 << 20, True, True),
                 ("AMD Radeon 890M Graphics", 4 * gib, True, True),
                 ("AMD Radeon Vega 8", 4 * gib, True, True),
                 # Shared system memory only: no dedicated size recorded.
                 ("Some AMD adapter", None, True, True),
                 # The driver key couldn't be read: don't hide what may be a card.
                 ("AMD Radeon RX 9070", None, False, False)]
        for name, memory, known, integrated in cases:
            with self.subTest(name=name, memory=memory, known=known):
                self.assertIs(integrated_adapter(name, memory, known), integrated)

    def test_estimate_refuses_integrated_graphics(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        app = Dashboard(SimpleNamespace(desktop=True, user_dir=Path(scratch.name) / "user", state_dir=None,
                                        observe=None, engine_port=8001, port=1, exe=None, goose=None, model_dir=[]))
        igpu = {"bus": 33, "name": "AMD Radeon(TM) Graphics", "bytes": 2 << 30,
                "integrated": integrated_adapter("AMD Radeon(TM) Graphics", 2 << 30)}
        with patch("dashboard.windows_adapters", return_value=[igpu]), \
                self.assertRaisesRegex(ValueError, "discrete GPU"):
            app.run_estimate("tiny", None, "Built-in", Path("tiny.rad"), 33, None, None, "off", 0)


class MemoryEstimateTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.profile = root / "profiles/tiny.yaml"
        self.profile.parent.mkdir()
        self.model = root / "tiny.rad"
        self.model.write_bytes(b"RAD1")
        self.profile.write_text(f"models:\n  tiny:\n    model: {self.model.as_posix()}\n"
                                "    tp: 1\n    max-model-len: 32768\n    max-num-seqs: 8\n", encoding="utf-8")
        package = patch("dashboard.WIN", root)
        package.start()
        self.addCleanup(package.stop)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs",
                                             observe=None, engine_port=8001, port=1, exe=None, goose=None,
                                             model_dir=[]))
        self.app.powershell = Mock(side_effect=lambda _path, args: args)
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        self.body = {"profile": "tiny", "generation": 0, "buses": "0x03", "drafting": "off",
                     "context": 16384, "parallel": 4}
        self.adapters = [{"bus": 3, "name": "fixture", "bytes": 32 << 30, "integrated": False}]
        self.rank = {"rank": 0, "bdf": "0000:03:00.0", "integrated": False,
                     "weights_pool_bytes": 2 << 30, "kv_budget_bytes": 3 << 30,
                     "arena_and_scratch_bytes": 128 << 20, "batch_and_tier_staging_bytes": 4 << 20,
                     "expert_prefetch_bytes": 0}

    def launcher(self, args, **kwargs):
        run = Path(args[args.index("-EstimateDir") + 1])
        self.assertEqual(args[args.index("-Model") + 1], str(self.model))
        self.assertEqual(args[args.index("-Bus") + 1], "3")
        self.assertEqual(args[args.index("-Draft") + 1], "off")
        self.assertFalse(set(args) & {"-Background", "-Fetch", "-Port", "-ApiKey"})
        config = Path(args[args.index("-Profile") + 1])
        self.assertEqual(config.parent, run)
        tuned = config.read_text(encoding="utf-8")
        self.assertIn("max-model-len: 16384", tuned)
        self.assertIn("max-num-seqs: 4", tuned)
        self.assertTrue(self.app.estimating)
        budget = {"version": 1, "max_model_len": 16384, "max_num_seqs": 4, "ranks": [self.rank]}
        plan = {"admitted": True, "world": 1, "shape": "one", "device_budgets": budget}
        (run / "plan.rank0.json").write_text(json.dumps(plan), encoding="utf-8")
        return Mock(**{"wait.return_value": 0})

    def run_with_fixture(self, launcher):
        with patch("dashboard.windows_adapters", return_value=self.adapters), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.Popen", side_effect=launcher) as popen:
            result = self.app.estimate(self.body)
            popen.assert_called_once()
            return result

    def native_profile(self, folder="libexec"):
        profile = self.model.parent / folder / "native-local.yaml"
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_text("models:\n  local-model:\n    model: tiny.rad\n    tp: 1\n"
                           "    max-num-seqs: 1\n    max-model-len: 8192\n", encoding="utf-8")
        return profile

    def test_native_is_separate_and_never_detects_or_fetches_its_placeholder(self):
        source = self.native_profile()
        scanned = [{"path": str(self.model), "name": self.model.name, "bytes": 4}]
        self.app.adapters = self.adapters
        with patch.object(self.app.model_scan, "catalog", return_value=scanned), \
                patch("dashboard.host_memory", return_value=None), patch("dashboard.header_stream") as header, \
                patch("dashboard.model_plugins") as plugins:
            view = self.app.catalog_view()
            header.assert_not_called()
            self.assertFalse(plugins.mock_calls)
        self.assertEqual([p["profile"] for p in view["profiles"]], ["tiny"])
        self.assertEqual(view["local_models"][0]["profile"], "tiny")
        native = view["native_profile"]
        self.assertEqual((native["profile"], native["source"], native["gpus"]), ("native-local", "Built-in", 1))
        self.assertEqual(native["downloads"], [])
        entry, = native["entries"]
        self.assertEqual((entry["id"], entry["configured"], entry["detected"], entry["detected_bytes"]),
                         ("local-model", "", None, None))
        self.assertEqual(entry["defaults"], {"tp": "1", "max-model-len": "8192", "max-num-seqs": "1"})
        body = {"profile": "native-local"}
        options = self.app.launch_options(body)
        self.assertEqual(options[1].path, source)
        with self.assertRaisesRegex(ValueError, "no available automatic download"):
            self.app.review_download(options)
        with patch("dashboard.check_engine_port") as port:
            for extra in ({}, {"model_path": " "}, {"confirmation": "0" * 64}, {"discover": {}}):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "local .rad"):
                    self.app.start({**body, **extra})
            port.assert_not_called()
        packaged = self.native_profile("libexec/brilliance")
        self.assertEqual(self.app.launch_options(body)[1].path, packaged)

    def test_plugin_description_is_opt_in_and_preserves_scanned_preset_checks(self):
        native = self.native_profile()

        def get(**query):
            handler = SimpleNamespace(command="GET", server=SimpleNamespace(dashboard=self.app), json=Mock(),
                                      path="/api/model-file?" + urlencode({"path": str(self.model), **query}))
            Handler.route(handler)
            return handler.json.call_args.args

        base = {"path": str(self.model), "bytes": 4}
        choices = {"choices": [{"id": "dev_v2", "label": "Developer"}], "selected": "auto",
                   "reason": "Choose a plugin", "required": True}
        with patch("dashboard.model_plugins.describe", return_value=choices) as describe, \
                patch.object(self.app, "scanned_file", return_value=False) as scanned:
            self.assertEqual(get(), (200, base))
            with self.assertRaisesRegex(ValueError, "Scan again"):
                get(preset="tiny", plugins_for="native-local")
            scanned.return_value = True
            with patch("dashboard.check_local_preset", side_effect=ValueError("mismatch")) as check, \
                    self.assertRaisesRegex(ValueError, "mismatch"):
                get(preset="tiny", plugins_for="native-local")
            check.assert_called_once_with(self.model, str(self.model))
            with patch("dashboard.check_local_preset", side_effect=ValueError("incompatible manual file")), \
                    self.assertRaisesRegex(ValueError, "incompatible manual file"):
                get(plugins_for="tiny")
            with self.assertRaisesRegex(ValueError, "no longer available"):
                get(plugins_for="../tiny")
            describe.assert_not_called()
            self.assertEqual(get(plugins_for="native-local"), (200, {**base, "plugins": choices}))
            describe.assert_called_once_with(self.model, native.read_text(encoding="utf-8"), self.model.parent)
            self.assertEqual(get(preset="tiny", plugins_for="tiny"), (200, {**base, "plugins": choices}))
            self.assertEqual(describe.call_args.args[1], self.profile.read_text(encoding="utf-8"))

    def test_native_plugin_reaches_estimate_load_and_same_profile_switch(self):
        native = self.native_profile("libexec/brilliance")
        self.body.update(profile="native-local", model_path=str(self.model), plugin="dev_v2-fast")

        def capture(args, **kwargs):
            self.assertEqual(args[args.index("-Plugin") + 1], self.body["plugin"])
            return self.launcher(args, **kwargs)

        with patch("dashboard.model_plugins.validate") as validate, \
                patch.object(self.app, "scanned_file", return_value=True) as scanned:
            self.assertEqual(self.run_with_fixture(capture)["ranks"], [self.rank])
            self.assertEqual(scanned.call_args_list, [call(self.model), call(self.model)])
            with patch("dashboard.check_engine_port"), patch("dashboard.threading.Thread") as worker:
                self.app.start(self.body)
            launch = worker.call_args.kwargs["args"][0]
            self.assertEqual(launch[launch.index("-DesktopGeneration") + 1], str(self.app.generation))
            self.assertEqual(worker.call_args.kwargs["args"][-1], self.app.generation)
            self.assertEqual((self.app.loaded_model_path, self.app.loaded_plugin), ("", ""))
            self.assertEqual(launch[launch.index("-Plugin") + 1], "dev_v2-fast")
            self.assertEqual(launch[launch.index("-Model") + 1], str(self.model))
            self.assertNotIn("-Fetch", launch)
            current = self.app.process = FakeEngine()
            self.app.stage = "ready"
            switch = {**self.body, "expected_generation": self.app.generation, "plugin": "off"}
            with patch("dashboard.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"")) as check, \
                    patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
                    patch("dashboard.host_memory", return_value={"available": 64 << 30}):
                self.app.check_switch(switch)
            args = check.call_args.args[0]
            self.assertEqual(check.call_args.kwargs["env"]["BRILLIANCE_DESKTOP_FETCH_PLAN"], "offline")
            self.assertEqual(Path(check.call_args.kwargs["env"]["BRILLIANCE_HF_CACHE"]),
                             Path(self.app.catalog.download_root).resolve())
            self.assertIn("-Check", args)
            self.assertEqual(args[args.index("-Plugin") + 1], "off")
            self.assertIs(self.app.process, current)
            self.assertEqual(validate.call_args_list, [
                call(self.model, native.read_text(encoding="utf-8"), self.model.parent, plugin)
                for plugin in ("dev_v2-fast", "dev_v2-fast", "off")])

    def test_invalid_or_ambiguous_plugin_stops_before_planning_launch_or_switch(self):
        with patch("dashboard.model_plugins.validate", side_effect=ValueError("ambiguous")) as validate, \
                patch.object(self.app, "run_estimate") as plan, patch("dashboard.check_engine_port") as port, \
                patch("dashboard.subprocess.run") as check:
            for plugin in (None, False, 1, [], "", "A", "démo", "0x", "-off", "a\n", "a" * 49):
                with self.subTest(plugin=plugin), self.assertRaisesRegex(ValueError, "valid plugin"):
                    self.app.start({**self.body, "plugin": plugin})
            validate.assert_not_called()
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                self.app.estimate({**self.body, "plugin": "auto"})
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                self.app.start({**self.body, "plugin": "missing"})
            current = self.app.process = FakeEngine()
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                self.app.check_switch({**self.body, "expected_generation": self.app.generation})
            self.assertEqual([c.args[-1] for c in validate.call_args_list], ["auto", "missing", ""])
            self.assertIs(self.app.process, current)
            self.assertTrue(current.running())
            plan.assert_not_called()
            port.assert_not_called()
            check.assert_not_called()

    def test_benchmark_uses_resolved_matched_file_without_a_plugin_override(self):
        body = {"profile": "tiny", "model_path": str(self.model)}
        resolved = self.app.launch_options(body)
        with patch.object(self.app, "launch_options") as resolve, patch("dashboard.check_engine_port"), \
                patch("dashboard.model_plugins.validate") as validate, patch("dashboard.threading.Thread") as worker, \
                patch.object(self.app.data, "remember_load") as remember:
            self.app.start(body, benchmark_options=resolved)
        resolve.assert_not_called()
        remember.assert_not_called()
        validate.assert_called_once_with(self.model, resolved[2], self.model.parent, "")
        args = worker.call_args.kwargs["args"][0]
        self.assertEqual(args[args.index("-Model") + 1], str(self.model))
        self.assertNotIn("-Plugin", args)

    def test_real_launch_options_reach_one_private_plan_command(self):
        result = self.run_with_fixture(self.launcher)
        self.assertEqual(result["ranks"], [self.rank])
        self.assertEqual(result["generation"], 0)
        self.assertFalse(self.app.estimating)

    def test_launch_freezes_overrides_and_profile_defaults_independently(self):
        with patch("dashboard.check_engine_port"), patch("dashboard.threading.Thread"):
            self.app.start({**self.body, "context": 156000, "parallel": None})
        self.profile.write_text("changed after launch", encoding="utf-8")
        self.app.stage, self.app.process = "starting", FakeEngine()
        self.app.read_engine = lambda route, *_: {"data": [
            {"id": "tiny", "state": "resident", "max_model_len": 89900, "capabilities": {"max_num_seqs": 1}}
        ]} if route == "/v1/models" else None
        active = self.app.status()["active"]
        self.assertEqual(active["launch_settings"], {"context": 156000, "parallel": None,
                         "buses": "3", "drafting": "off", "engine_port": 8001,
                         "api": False, "custom_key": False})
        limits = active["limits"]
        self.assertEqual(limits["requested"], {"max_model_len": 156000, "max_num_seqs": 8})
        self.assertEqual((limits["max_model_len"], limits["max_num_seqs"]), (89900, 1))

    def test_plan_and_load_share_local_inputs_but_not_launch_state(self):
        stale = {"BRILLIANCE_FIRST_START_STATE", "BRILLIANCE_FETCH_GATE", "BRILLIANCE_FETCH_STATE",
                 "BRILLIANCE_DASHBOARD_ENGINE_KEY"}
        self.app.exe = self.profile.parent / "fixture.exe"
        planned = []

        def capture(args, **kwargs):
            planned.extend(args)
            self.assertFalse(stale.intersection(kwargs["env"]))
            self.assertEqual(kwargs["env"]["BRILLIANCE_DESKTOP_FETCH_PLAN"], "offline")
            self.assertEqual(Path(kwargs["env"]["BRILLIANCE_HF_CACHE"]), Path(self.app.catalog.download_root).resolve())
            self.assertEqual(kwargs["env"]["BRILLIANCE_PIN_LIMIT_GIB"], "1")
            return self.launcher(args, **kwargs)

        with patch.dict(os.environ, {**dict.fromkeys(stale, "stale"), "BRILLIANCE_PIN_LIMIT_GIB": "1"}):
            self.run_with_fixture(capture)
        with patch("dashboard.check_engine_port"), patch("dashboard.threading.Thread") as worker:
            self.app.start(self.body)
        launch = worker.call_args.kwargs["args"][0]
        self.assertNotIn("-Plugin", planned)
        self.assertNotIn("-Plugin", launch)
        for flag in ("-Model", "-Bus", "-Draft", "-Exe"):
            self.assertEqual(planned[planned.index(flag) + 1], launch[launch.index(flag) + 1])
        configs = [Path(args[args.index("-Profile") + 1]) for args in (planned, launch)]
        self.assertNotEqual(*configs)
        self.assertEqual(configs[0].read_bytes(), configs[1].read_bytes())
        self.assertNotIn("-EstimateDir", launch)
        self.assertIn("-Background", launch)

    def test_missing_estimate_output_reports_exit_without_admission(self):
        with self.assertRaisesRegex(ValueError, r"No readable plan\.rank0\.json.*exit code 2.*launcher\.log"):
            self.run_with_fixture(lambda *_args, **_kwargs: Mock(**{"wait.return_value": 2}))
        self.assertFalse(self.app.estimating)

    def test_scanned_override_reaches_planner_with_or_without_detected_file(self):
        detected = self.model
        self.model = detected.with_name("Swift Qwen4 35B & variant.rad")
        self.model.write_bytes(b"RAD1")
        self.body["model_path"] = str(self.model)
        scanned = [{"path": str(self.model), "name": self.model.name, "bytes": 4}]
        with patch.object(self.app.model_scan, "catalog", return_value=scanned), \
                patch("dashboard.windows_adapters", return_value=self.adapters), \
                patch("dashboard.host_memory", return_value=None):
            row = self.app.catalog_view()["local_models"][0]
            self.assertIsNone(row["profile"])
            self.assertEqual((row["preset_family"], row["preset_scale"]), ("qwen4-35b", "35b"))
            self.assertEqual(self.run_with_fixture(self.launcher)["ranks"], [self.rank])
            detected.unlink()
            self.assertEqual(self.run_with_fixture(self.launcher)["ranks"], [self.rank])

            def rescan(*args, **kwargs):
                process = self.launcher(*args, **kwargs)
                scanned.clear()
                return process

            with self.assertRaisesRegex(ValueError, "scanned model file changed"):
                self.run_with_fixture(rescan)
            with patch.object(self.app, "run_estimate") as run, self.assertRaisesRegex(ValueError, "scanned model"):
                self.app.estimate(self.body)
            run.assert_not_called()

    def test_preset_guards_use_headers_and_leave_unknown_names_usable(self):
        def header(arch, version=2, offset=248):
            blob = b"\0" + arch + b"\0"
            return struct.pack("<4sIQQ32xQQ176x", b"RAD1", version, 248 + len(blob), 1, offset, len(blob)) + blob

        self.model.write_bytes(header(b"one"))
        other = self.model.with_name("unrelated filename.rad")
        self.body["model_path"] = str(other)
        with patch.object(self.app, "scanned_file", return_value=True), patch.object(self.app, "run_estimate") as run:
            other.write_bytes(header(b"two"))
            with self.assertRaisesRegex(ValueError, "different architectures"):
                self.app.estimate(self.body)
            with patch("dashboard.check_engine_port", side_effect=AssertionError("reached launch")), \
                    self.assertRaisesRegex(ValueError, "different architectures"):
                self.app.start(self.body)
            with patch.object(self.app, "refresh"), patch.object(self.app, "process", Mock()), \
                    patch("dashboard.subprocess.run", side_effect=AssertionError("reached switch preflight")), \
                    self.assertRaisesRegex(ValueError, "different architectures"):
                self.app.check_switch({**self.body, "expected_generation": self.app.generation})
            other.write_bytes(header(b"one", version=1))
            with self.assertRaisesRegex(ValueError, "unsupported .rad format"):
                self.app.estimate(self.body)
            run.assert_not_called()
            for data in (header(b"one"), header(b"two", offset=2**64 - 1), b"RAD1"):
                other.write_bytes(data)
                self.app.estimate(self.body)
                self.assertEqual(run.call_args.args[3], other)
            self.assertEqual(run.call_count, 3)

    def test_replaced_file_and_wrong_runtime_bus_are_rejected(self):
        self.rank["bdf"] = "0000:09:00.0"
        with self.assertRaisesRegex(ValueError, "selected discrete PCI bus"):
            self.run_with_fixture(self.launcher)
        self.rank["bdf"] = "0000:03:00.0"

        def replace_file(*args, **kwargs):
            process = self.launcher(*args, **kwargs)
            self.model.write_bytes(b"RAD1 replacement")
            return process

        with self.assertRaisesRegex(ValueError, "model file.*changed"):
            self.run_with_fixture(replace_file)
        self.assertFalse(self.app.estimating)

    def test_refusals_do_not_start_a_process(self):
        with patch.object(self.app, "run_estimate") as run:
            for overrides, message in (
                ({"context": True}, "Context tokens"),
                ({"parallel": 0}, "Parallel requests"),
                ({"buses": ""}, "explicitly"),
                ({"buses": "3,9"}, "runs on 1 GPU"),
                ({"generation": 1}, "generation changed"),
                ({"confirmation": "download"}, "only local"),
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                    self.app.estimate({**self.body, **overrides})
            self.app.process = Mock(**{"running.return_value": True})
            with self.assertRaisesRegex(ValueError, "Stop the running model"):
                self.app.estimate(self.body)
            self.app.process = None
            self.app.benchmarks.active.return_value = True
            with self.assertRaisesRegex(ValueError, "BetterBench"):
                self.app.estimate(self.body)
            run.assert_not_called()

    def test_timeout_holds_the_operation_slot_until_the_launcher_exits(self):
        process = Mock(**{"wait.side_effect": subprocess.TimeoutExpired("estimate", 145),
                          "poll.return_value": None})
        with self.assertRaisesRegex(ValueError, "waiting for the driver"):
            self.run_with_fixture(lambda *_a, **_kw: process)
        with self.assertRaisesRegex(ValueError, "estimate to finish"):
            self.app.queue_benchmark({})
        with self.assertRaisesRegex(ValueError, "estimate to finish"):
            self.app.start({"profile": "tiny"})
        self.app.benchmarks.enqueue.assert_not_called()
        process.poll.return_value = 124
        with self.app.lock:
            self.assertFalse(self.app.estimate_running())

    def plan_launcher(self, plan, returncode=0, during=None):
        """A launcher that writes `plan` as the engine's figures file and exits with `returncode`."""
        def launch(args, **_kwargs):
            run = Path(args[args.index("-EstimateDir") + 1])
            self.assertEqual(Path(args[args.index("-Profile") + 1]).name, "tiny.yaml")
            (run / "plan.rank0.json").write_text(json.dumps(plan), encoding="utf-8")
            if during:
                during()
            return Mock(**{"wait.return_value": returncode})
        return launch

    def reply_with_fixture(self, launcher, adapters=None):
        with patch("dashboard.windows_adapters", side_effect=adapters or (lambda: self.adapters)), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.Popen", side_effect=launcher):
            return estimate_reply(self.app, self.body)

    def test_the_reply_adds_the_plan_report_to_the_same_fields(self):
        result = self.run_with_fixture(self.plan_launcher(report_plan()))
        self.assertEqual(result.keys(), {"generation", "version", "max_model_len", "max_num_seqs", "ranks",
                                         "plan_state", "plan", "requested"})
        self.assertEqual(result["requested"], {"max_model_len": 16384, "max_num_seqs": 4})
        self.assertEqual((result["generation"], result["max_num_seqs"], result["plan_state"]), (0, 4, "ok"))
        self.assertIs(result["plan"]["verdict"]["ok"], True)
        legacy = self.run_with_fixture(self.launcher)
        self.assertEqual((legacy["plan_state"], legacy["plan"], legacy["ranks"]), ("legacy", None, [self.rank]))
        future = self.run_with_fixture(self.plan_launcher(edited(report_plan(), *REPORT, "schema", "major", value=2)))
        self.assertEqual((future["plan_state"], future["plan"], future["max_num_seqs"]), ("unsupported-major", None, 4))

    def test_estimate_reports_both_reductions_without_changing_live_settings(self):
        self.body.update(context=156000, parallel=2)
        plan = report_plan(context=156000, parallel=2, effective=1)
        plan["plan_report"]["settings"][1] = setting("--max-model-len", "tokens", 156000, 89900,
                                                     changed_by="busy-card-fit")
        plan["device_budgets"]["max_model_len"] = 89900
        plan["plan_report"]["fit_notice"] = None
        result = self.run_with_fixture(self.plan_launcher(plan))
        self.assertEqual(result["requested"], {"max_model_len": 156000, "max_num_seqs": 2})
        self.assertEqual((result["max_model_len"], result["max_num_seqs"]), (89900, 1))
        self.assertNotIn("max_num_batched_tokens", result)
        self.assertIsNone(self.app.requested_limits)

    def test_legacy_estimate_keeps_explicit_profile_requests_but_does_not_guess_auto_context(self):
        self.body.update(context=None, parallel=None)
        plan = report_plan(context=89900, parallel=1)
        del plan["plan_report"]
        result = self.run_with_fixture(self.plan_launcher(plan))
        self.assertEqual(result["requested"], {"max_model_len": 32768, "max_num_seqs": 8})
        self.profile.write_text(self.profile.read_text(encoding="utf-8").replace("32768", "0"), encoding="utf-8")
        self.body["parallel"] = 1
        result = self.run_with_fixture(self.plan_launcher(plan))
        self.assertEqual(result["requested"], {"max_model_len": None, "max_num_seqs": 1})

    def test_an_attributed_busy_card_fit_answers_with_the_adjusted_setting(self):
        result = self.run_with_fixture(self.plan_launcher(report_plan(effective=2)))
        self.assertEqual(result["max_num_seqs"], 2)
        self.assertEqual(result["plan"]["changed"], [{"key": "--max-num-seqs", "requested": 4, "effective": 2,
                                                      "changed_by": "busy-card-fit"}])
        with self.assertRaisesRegex(ValueError, "different context or parallel"):
            self.run_with_fixture(self.plan_launcher(edited(report_plan(effective=2), *REPORT, value=DROP)))
        self.assertFalse(self.app.estimating)

    def test_a_coherent_refusal_is_still_http_400_with_the_same_error(self):
        plan = report_plan(admitted=False, others=0)
        status, reply = self.reply_with_fixture(self.plan_launcher(plan, returncode=1))
        self.assertEqual(status, 400)
        self.assertEqual(reply.keys(), {"error", "generation", "refused", "plan_state", "plan"})
        self.assertEqual(reply["error"], f"Memory estimate refused. {REFUSAL}")
        self.assertEqual((reply["generation"], reply["refused"], reply["plan_state"]), (0, True, "ok"))
        self.assertEqual(reply["plan"]["limiting"], {"resource": "host-ram", "code": "host-floor"})
        self.assertEqual(reply["plan"]["shortfall"], 10 * GIB)
        self.assertFalse(self.app.estimating)
        # A refusal the report does not describe raises the plain error, as before.
        with self.assertRaises(ValueError) as caught:
            self.reply_with_fixture(self.plan_launcher(edited(plan, *REPORT, value=DROP), returncode=1))
        self.assertIs(type(caught.exception), ValueError)
        self.assertEqual(str(caught.exception), reply["error"])
        self.assertEqual(self.reply_with_fixture(self.plan_launcher(report_plan()))[0], 200)

    def test_the_route_sends_refusal_facts_and_plain_errors_as_before(self):
        plan = report_plan(admitted=False, others=0)
        replies = []
        with patch("dashboard.windows_adapters", return_value=self.adapters), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.Popen") as popen, Server(0, self.app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for launched, returncode in ((plan, 1), (edited(plan, *REPORT, value=DROP), 1), (report_plan(), 0)):
                    popen.side_effect = self.plan_launcher(launched, returncode)
                    conn.request("POST", "/api/model-memory-estimate", json.dumps(self.body),
                                 {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"})
                    reply = conn.getresponse()
                    replies.append((reply.status, json.loads(reply.read())))
            finally:
                conn.close()
                server.shutdown()
                background.join()
        (status, refused), (plain_status, plain), (ok_status, ok) = replies
        self.assertEqual((status, plain_status, ok_status), (400, 400, 200))
        self.assertEqual(plain, {"error": f"Memory estimate refused. {REFUSAL}"})
        self.assertEqual(refused["error"], plain["error"])
        self.assertEqual((refused["refused"], refused["plan_state"], refused["generation"]), (True, "ok", 0))
        self.assertFalse(refused.keys() & {"version", "max_model_len", "max_num_seqs", "ranks"})
        self.assertEqual((ok["plan_state"], ok["max_num_seqs"]), ("ok", 4))

    def test_changes_while_planning_discard_even_a_reported_refusal(self):
        refused = report_plan(admitted=False, others=0)

        def advance():
            with self.app.lock:
                self.app.advance_engine_generation()

        with self.assertRaisesRegex(ValueError, "engine changed while planning") as caught:
            self.reply_with_fixture(self.plan_launcher(refused, returncode=1, during=advance))
        self.assertIs(type(caught.exception), ValueError)
        self.body["generation"] = 1
        with self.assertRaisesRegex(ValueError, "model file.*changed") as caught:
            self.reply_with_fixture(self.plan_launcher(
                refused, returncode=1, during=lambda: self.model.write_bytes(b"RAD1 replacement")))
        self.assertIs(type(caught.exception), ValueError)
        moved = [{**self.adapters[0], "name": "replaced"}]
        with self.assertRaisesRegex(ValueError, "GPU inventory changed") as caught:
            self.reply_with_fixture(self.plan_launcher(report_plan(effective=2)), adapters=[self.adapters, moved])
        self.assertIs(type(caught.exception), ValueError)
        self.assertFalse(self.app.estimating)


GIB = 1 << 30
REFUSAL = ("host memory check [host-floor]: not enough evidence of fit; the plan needs 24.0 GiB available "
           "(6.0 GiB floor included), 14.0 GiB is available")
FIT_NOTICE_TEXT = "other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4"
# The refusal as the engine writes plan.refusal: "host admission (<stage>): " + hb::refusal(reason, detail).
PREFIXED_REFUSAL = "host admission (before the pools): " + REFUSAL
# The producer's concise busy-card notice for the RAM-store fallback (under the 240-character display limit).
RAM_FALLBACK_NOTICE = ("Other programs are using GPU memory. The plan could not reserve RAM for experts. "
                       "Reading them from disk can make responses much slower.")
DROP = object()
UNITS = {"vram": 2048, "pool": 896, "ram": 192, "drive": 0, "mapped": 0}
BYTES = {"vram": 16 * GIB, "pool": 7 * GIB, "ram": 1536 << 20, "drive": 0, "mapped": 0}
BUDGET_KEYS = {"version", "max_model_len", "max_num_seqs", "ranks"}


def setting(key, unit, requested, effective, source="profile", changed_by=None):
    return {"key": key, "unit": unit, "requested": requested, "effective": effective, "source": source,
            "changed": requested != effective, "changed_by": changed_by}


def report_plan(*, admitted=True, model="tiny.rad", profile="tiny.yaml", bus=3, context=16384, parallel=4,
                effective=None, others=2 * GIB):
    """A synthetic plan.rank0.json: the legacy fields plus a plan_report 1.0 block shaped like the BRT W2 contract
    fixtures (plan.rank0.success.json, plan.rank0.refusal.json). Invented figures, not measurements."""
    effective = parallel if effective is None else effective
    bdf = f"0000:{bus:02x}:00.0"
    available = 90 * GIB if admitted else 14 * GIB
    block = {
        "schema": {"name": "brilliance.plan-report", "major": 1, "minor": 0},
        "units": {"memory": "bytes", "time": "utc-iso8601-ms"},
        "captured_utc": "2026-12-14T21:05:41.512Z",
        "producer": {"command": "radiance --estimate-gpu-memory", "plan_only": True, "reserves": False,
                     "grants": False},
        "identity": {"model": model, "revision": None, "served_name": "tiny", "profile": profile},
        "snapshot": {"source": "engine-host-probe", "from_utc": "2026-12-14T21:05:38.020Z",
                     "to_utc": "2026-12-14T21:05:38.031Z", "ram": {"total": 125 * GIB, "available": available},
                     "pin": {"visible_cards": 1, "shared_budget": 100 * GIB, "proc_pin_cap": 98 * GIB},
                     "cards": [{"rank": 0, "id": f"pci-bus:{bus}", "bdf": bdf, "integrated": False,
                                "vram": 32 * GIB, "other_processes": others, "vram_free": None}]},
        "layout": {"requested": {"shape": "one", "world": 1, "ranks": 1},
                   "effective": {"shape": "one", "world": 1, "ranks": 1}, "changed": False},
        "settings": [setting("--tp", "count", 1, 1),
                     setting("--max-model-len", "tokens", context, context),
                     setting("--max-num-seqs", "count", parallel, effective,
                             changed_by="busy-card-fit" if effective != parallel else None),
                     setting("--host-pool-mib", "mib", 8192, 8192),
                     setting("--weights-disk-tier", "bool", True, True, "default-or-resolved")],
        "fit_notice": FIT_NOTICE_TEXT if effective != parallel else None,
        "ranks": [{"rank": 0, "card": f"pci-bus:{bus}", "planned": admitted,
                   "experts": ({"bytes": dict(BYTES), "units": dict(UNITS)} if admitted
                               else {"bytes": None, "units": None}),
                   "budgets": {"pool": 8 * GIB, "ram_share": 2 * GIB if admitted else None,
                               "ram_store_allocated": None, "vram_committed": 25 * GIB, "vram_pools": 24 * GIB}}],
        "host": {"charges": {"pinned": 8 * GIB, "pageable": 2 * GIB, "misc": 8 * GIB}, "floor": 6 * GIB,
                 "required_available": 24 * GIB, "available": available,
                 "shortfall": 0 if admitted else 10 * GIB, "pins_lower_bound": False},
        "verdict": {"ok": admitted, "code": "" if admitted else "host-floor",
                    "stage": "from-the-plans" if admitted else "before-the-pools",
                    "text": "" if admitted else REFUSAL,
                    "limiting": None if admitted else {"resource": "host-ram", "code": "host-floor"},
                    "estimate_only": True},
        "candidate": None,
        "unknown": [{"field": "snapshot.cards[0].vram_free", "reason": "vram-not-read"}]
        + ([] if admitted else [{"field": "ranks[0].experts", "reason": "not-planned"}]),
        "not_measured": ["card_vram_in_use", "card_live_local_budget"],
    }
    plan = {"shape": "one", "world": 1, "admitted": admitted, "refusal": "" if admitted else REFUSAL,
            "proc_cap": 98 * GIB, "avail": available, "pins": 8 * GIB, "prefix_tier": 0, "ram_store": 2 * GIB,
            "ranks": [{"rank": 0, "planned": admitted, "pool_budget": 8 * GIB}]}
    if admitted:
        plan["device_budgets"] = {"version": 1, "max_model_len": context, "max_num_seqs": effective, "ranks": [
            {"rank": 0, "bdf": bdf, "integrated": False, "weights_pool_bytes": 20 * GIB,
             "kv_budget_bytes": 4 * GIB, "arena_and_scratch_bytes": 768 << 20,
             "batch_and_tier_staging_bytes": 64 << 20, "expert_prefetch_bytes": 256 << 20}]}
    plan["plan_report"] = block
    return plan


def edited(plan, *steps, value):
    """A copy of `plan` with the value at `steps` replaced (or removed with DROP)."""
    plan = copy.deepcopy(plan)
    target = plan
    for step in steps[:-1]:
        target = target[step]
    if value is DROP:
        del target[steps[-1]]
    else:
        target[steps[-1]] = value
    return plan


def uncaptured(plan):
    """`plan` as an engine with no requested copy of the settings writes it (plan_report.h): the requested layout,
    every settings row's requested, changed and changed_by null, and the four requested-not-captured unknowns."""
    plan = copy.deepcopy(plan)
    block = plan["plan_report"]
    block["layout"].update(requested=None, changed=None)
    for row in block["settings"]:
        row.update(requested=None, changed=None, changed_by=None)
    block["unknown"][1:1] = [{"field": field, "reason": "requested-not-captured"} for field in NOT_CAPTURED]
    return plan


def engine_shaped(plan, notice=RAM_FALLBACK_NOTICE):
    """`plan` with the settings rows a real engine writes beside the explicit overrides: the two GPU budgets no flag
    sets, requested as the placeholder zero and resolved at startup; the pinned pool resolved upward at startup (the
    embedding's share); and, on an admission, the drive tier the busy-card fit turned on. Invented figures."""
    plan = copy.deepcopy(plan)
    block = plan["plan_report"]
    block["settings"][3] = setting("--host-pool-mib", "mib", 8192, 8806, changed_by="startup-resolution")
    if plan["admitted"]:
        block["settings"][4] = setting("--weights-disk-tier", "bool", False, True, "default-or-resolved",
                                       changed_by="busy-card-fit")
    block["settings"] += [setting("--vram-weights-mib", "mib", 0, 19968, "default-or-resolved",
                                  changed_by="startup-resolution"),
                          setting("--vram-kv-mib", "mib", 0, 4096, "default-or-resolved",
                                  changed_by="startup-resolution")]
    block["fit_notice"] = notice
    return plan


NOT_CAPTURED = ["layout.requested", "layout.changed", "settings[*].requested", "settings[*].changed"]
REPORT = ("plan_report",)
SEQS = REPORT + ("settings", 2)
HOST = REPORT + ("host",)


class PlanReportTests(unittest.TestCase):
    """The Desktop's reader of the engine's plan report (schema 1.x): synthetic plans only."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run_dir = Path(scratch.name)

    def write(self, plan):
        (self.run_dir / "plan.rank0.json").write_text(json.dumps(plan), encoding="utf-8")

    def read(self, plan, returncode=0, context=16384, parallel=4, bus=3):
        self.write(plan)
        return plan_estimate(self.run_dir, returncode, bus, context, parallel, "tiny.rad", "tiny.yaml")

    def legacy(self, plan, returncode=0, context=16384, parallel=4, bus=3):
        self.write(plan)
        return plan_budget(self.run_dir, returncode, bus, context, parallel)

    def error(self, call):
        try:
            call()
        except ValueError as error:
            return error
        self.fail("no error was raised")

    def test_success_reads_the_report_beside_the_same_budgets(self):
        plan = report_plan(effective=2)
        result = self.read(plan, parallel=None)
        self.assertEqual({key: result[key] for key in BUDGET_KEYS}, self.legacy(plan, parallel=None))
        self.assertEqual(result.keys(), BUDGET_KEYS | {"plan_state", "plan"})
        self.assertEqual(result["plan_state"], "ok")
        self.assertEqual(result["plan"], {
            "minor": 0, "snapshot_to": "2026-12-14T21:05:38.031Z",
            "cards": {"pci-bus:3": {"other_processes": 2 * GIB}},
            "required_available": 24 * GIB, "available": 90 * GIB, "shortfall": 0, "pins_lower_bound": False,
            "verdict": {"ok": True, "code": "", "stage": "from-the-plans"}, "limiting": None,
            "changed": [{"key": "--max-num-seqs", "requested": 4, "effective": 2, "changed_by": "busy-card-fit"}],
            "ranks": [{"rank": 0, "planned": True, "units": UNITS, "bytes": BYTES}],
            "unknown": ["snapshot.cards[0].vram_free"], "fit_notice": FIT_NOTICE_TEXT})

    def test_legacy_file_reads_exactly_as_today(self):
        plan = edited(report_plan(), *REPORT, value=DROP)
        result = self.read(plan)
        self.assertEqual(result, {**self.legacy(plan), "plan_state": "legacy", "plan": None})
        result = self.read(edited(report_plan(), *REPORT, value=None))
        self.assertEqual((result["plan_state"], result["plan"]), ("legacy", None))

    def test_future_major_and_malformed_blocks_keep_the_legacy_budgets(self):
        schema = REPORT + ("schema",)
        cases = [((*schema, "major"), 2, "unsupported-major"), ((*schema, "major"), 0, "unsupported-major"),
                 ((*schema, "major"), -1, "unsupported-major"),
                 (REPORT, "1.0", "malformed"), (REPORT, [], "malformed"), (REPORT, {}, "malformed"),
                 (schema, DROP, "malformed"), (schema, "1.0", "malformed"),
                 ((*schema, "name"), "brilliance.machine-report", "malformed"), ((*schema, "name"), DROP, "malformed"),
                 ((*schema, "major"), "1", "malformed"), ((*schema, "major"), True, "malformed"),
                 ((*schema, "major"), 1.0, "malformed"), ((*schema, "major"), None, "malformed"),
                 ((*schema, "minor"), -1, "malformed"), ((*schema, "minor"), False, "malformed"),
                 ((*schema, "minor"), DROP, "malformed")]
        for steps, value, state in cases:
            with self.subTest(steps=steps, value=value):
                plan = edited(report_plan(), *steps, value=value)
                result = self.read(plan)
                self.assertEqual(result, {**self.legacy(plan), "plan_state": state, "plan": None})
        # A newer minor only adds facts.
        plan = edited(report_plan(), *schema, "minor", value=7)
        plan["plan_report"]["future"] = {"anything": [1, 2]}
        self.assertEqual(self.read(plan)["plan"]["minor"], 7)

    def test_a_report_about_another_request_is_never_shown(self):
        snapshot_card = REPORT + ("snapshot", "cards", 0)
        cases = [(REPORT + ("identity", "model"), "other.rad"), (REPORT + ("identity", "model"), None),
                 (REPORT + ("identity", "profile"), "other.yaml"), (REPORT + ("identity",), DROP),
                 (REPORT + ("producer", "grants"), True), (REPORT + ("producer", "reserves"), None),
                 (REPORT + ("producer", "plan_only"), False), (REPORT + ("producer",), DROP),
                 (REPORT + ("layout", "effective", "world"), 2), (REPORT + ("layout", "effective", "world"), True),
                 (REPORT + ("layout", "requested", "shape"), "split"), (REPORT + ("layout", "changed"), True),
                 (REPORT + ("verdict", "ok"), False), (REPORT + ("verdict", "ok"), 1),
                 (REPORT + ("verdict", "estimate_only"), DROP),
                 (snapshot_card + ("id",), "pci-bus:9"), (snapshot_card + ("id",), None),
                 (snapshot_card + ("bdf",), "0000:03:00.1"), (snapshot_card + ("bdf",), "C:\\cards\\3"),
                 (snapshot_card + ("integrated",), True), (snapshot_card + ("rank",), 1),
                 (REPORT + ("snapshot", "cards"), []), (REPORT + ("ranks", 0, "card"), "pci-bus:9"),
                 (REPORT + ("ranks", 0, "rank"), False), (REPORT + ("ranks", 0, "planned"), "yes"),
                 (REPORT + ("ranks",), [])]
        for steps, value in cases:
            with self.subTest(steps=steps, value=value):
                plan = edited(report_plan(), *steps, value=value)
                result = self.read(plan)
                self.assertEqual(result, {**self.legacy(plan), "plan_state": "malformed", "plan": None})
        plan = report_plan()
        plan["plan_report"]["snapshot"]["cards"].append(copy.deepcopy(plan["plan_report"]["snapshot"]["cards"][0]))
        self.assertEqual(self.read(plan)["plan_state"], "malformed")
        # The model and profile file names are compared exactly.
        self.write(report_plan())
        result = plan_estimate(self.run_dir, 0, 3, 16384, 4, "TINY.rad", "tiny.yaml")
        self.assertEqual(result["plan_state"], "malformed")

    def test_malformed_optional_facts_read_as_unknown_never_zero(self):
        plan = report_plan()
        block = plan["plan_report"]
        block["ranks"][0]["experts"]["units"] = {"vram": -1, "pool": True, "ram": "5", "drive": 2**53,
                                                 "mapped": 2**53 - 1}
        block["ranks"][0]["experts"]["bytes"] = {"vram": 0}
        block["snapshot"]["cards"][0]["other_processes"] = None
        block["host"].update(required_available="24", available=-1, shortfall=None)
        block["settings"] = "none"
        block["unknown"] = "x"
        block["verdict"].update(stage="middle", limiting="host")
        for stamp in ("yesterday", "2026-13-01T00:00:00Z", "2026-02-30T00:00:00.000Z", "2026-12-14T24:00:00Z",
                      "2026-12-14T21:05:38.031+00:00", "2026-12-14 21:05:38Z", 1765746338031, None):
            with self.subTest(stamp=stamp):
                block["snapshot"]["to_utc"] = stamp
                result = self.read(plan)
                self.assertEqual({key: result[key] for key in BUDGET_KEYS}, self.legacy(plan))
                facts = result["plan"]
                self.assertEqual(result["plan_state"], "ok")
                self.assertIsNone(facts["snapshot_to"])
                self.assertEqual(facts["ranks"][0]["units"],
                                 {"vram": None, "pool": None, "ram": None, "drive": None, "mapped": 2**53 - 1})
                self.assertEqual(facts["ranks"][0]["bytes"],
                                 {"vram": 0, "pool": None, "ram": None, "drive": None, "mapped": None})
                self.assertEqual(facts["cards"], {"pci-bus:3": {"other_processes": None}})
                self.assertEqual((facts["required_available"], facts["available"], facts["shortfall"]),
                                 (None, None, None))
                self.assertIsNone(facts["changed"])
                self.assertIsNone(facts["unknown"])
                self.assertEqual(facts["verdict"], {"ok": True, "code": "", "stage": None})
                self.assertIsNone(facts["limiting"])
        # Exact stamps with no fraction and with nine digits are read.
        for stamp in ("2026-12-14T21:05:38Z", "2026-12-14T21:05:38.123456789Z"):
            block["snapshot"]["to_utc"] = stamp
            self.assertEqual(self.read(plan)["plan"]["snapshot_to"], stamp)
        # A rank the engine did not plan has no tier figures: its zeros are not readings.
        plan = edited(report_plan(), *REPORT, "ranks", 0, "planned", value=False)
        plan["plan_report"]["ranks"][0]["experts"] = {"bytes": dict.fromkeys(BYTES, 0),
                                                      "units": dict.fromkeys(UNITS, 0)}
        self.assertEqual(self.read(plan)["plan"]["ranks"],
                         [{"rank": 0, "planned": False, "units": None, "bytes": None}])
        # Two rows for one setting: the changes are unknown, not empty.
        plan = report_plan()
        plan["plan_report"]["settings"].append(copy.deepcopy(plan["plan_report"]["settings"][2]))
        self.assertIsNone(self.read(plan)["plan"]["changed"])
        plan["plan_report"]["settings"] = [setting(f"--x{n}", "count", 1, 1) for n in range(65)]
        self.assertIsNone(self.read(plan)["plan"]["changed"])
        plan["plan_report"]["settings"] = []
        self.assertEqual(self.read(plan)["plan"]["changed"], [])

    def test_fit_notice_is_display_only_and_never_carries_names_or_markup(self):
        for text in (FIT_NOTICE_TEXT, "x", "ab " * 80, "card busy (2.0 GiB, 6%); serving 2 + 1, isn't it"):
            with self.subTest(text=text):
                self.assertEqual(fit_notice(text), text)
        for text in ("ab " * 80 + "a", "", "see C:\\Brilliance\\radiance.exe", "/opt/radiance holds 2 GiB",
                     "radiance.exe holds 2.0 GiB", "<b>2 GiB</b>", '{"held": 1}', "[held]", "C:model",
                     "key sk-ant-" + "0123456789abcdefghijklmnop", "held=2", "line\nbreak", "tab\there", "café",
                     "@user", "a & b", "`cmd`", "$HOME", 5, None, ["x"], {"text": "x"}):
            with self.subTest(text=text):
                self.assertIsNone(fit_notice(text))
        plan = edited(report_plan(), *REPORT, "fit_notice", value="python.exe holds 2.0 GiB")
        self.assertIsNone(self.read(plan)["plan"]["fit_notice"])

    def test_the_ram_fallback_notice_survives_beside_engine_shaped_settings(self):
        # The producer's RAM-store fallback notice fits the unchanged 240-character limit and privacy checks; one
        # character more is still withheld.
        self.assertLess(len(RAM_FALLBACK_NOTICE), 240)
        self.assertEqual(fit_notice(RAM_FALLBACK_NOTICE), RAM_FALLBACK_NOTICE)
        padded = RAM_FALLBACK_NOTICE + " ab" * ((240 - len(RAM_FALLBACK_NOTICE)) // 3)
        self.assertEqual((len(padded), fit_notice(padded)), (240, padded))
        self.assertIsNone(fit_notice(padded + "c"))
        result = self.read(engine_shaped(report_plan(effective=1)), parallel=4)
        self.assertEqual((result["plan_state"], result["max_num_seqs"]), ("ok", 1))
        self.assertEqual(result["plan"]["fit_notice"], RAM_FALLBACK_NOTICE)
        # The explicit parallel override keeps its requested and planned values with the engine's reason. The drive
        # tier stays unattributed. The pool keeps the engine's figures; the GPU budgets no flag sets carry their
        # effective values and no requested zero.
        self.assertEqual(result["plan"]["changed"], [
            {"key": "--max-num-seqs", "requested": 4, "effective": 1, "changed_by": "busy-card-fit"},
            {"key": "--host-pool-mib", "requested": 8192, "effective": 8806, "changed_by": "startup-resolution"},
            {"key": "--weights-disk-tier", "requested": False, "effective": True, "changed_by": None},
            {"key": "--vram-weights-mib", "requested": None, "effective": 19968, "changed_by": "startup-resolution"},
            {"key": "--vram-kv-mib", "requested": None, "effective": 4096, "changed_by": "startup-resolution"}])
        # The same notice and budgets on the engine's real, prefixed refusal: the error stays as written.
        plan = engine_shaped(report_plan(admitted=False, others=0))
        plan["refusal"] = plan["plan_report"]["verdict"]["text"] = PREFIXED_REFUSAL
        error = self.error(lambda: self.read(plan, returncode=1))
        self.assertIsInstance(error, EstimateRefused)
        self.assertEqual(str(error), f"Memory estimate refused. {PREFIXED_REFUSAL}")
        self.assertEqual(str(error), str(self.error(lambda: self.legacy(plan, returncode=1))))
        self.assertEqual((error.plan["verdict"], error.plan["fit_notice"]),
                         ({"ok": False, "code": "host-floor", "stage": "before-the-pools"}, RAM_FALLBACK_NOTICE))
        self.assertEqual(error.plan["changed"], [
            {"key": "--host-pool-mib", "requested": 8192, "effective": 8806, "changed_by": "startup-resolution"},
            {"key": "--vram-weights-mib", "requested": None, "effective": 19968, "changed_by": "startup-resolution"},
            {"key": "--vram-kv-mib", "requested": None, "effective": 4096, "changed_by": "startup-resolution"}])

    def test_derived_zero_gpu_budgets_never_read_as_requested(self):
        # Whatever requested copy the engine writes for a GPU budget no flag sets, none is reported; an unchanged
        # row stays out of the changes, and the guards on the row are unchanged.
        for key in ("--vram-weights-mib", "--vram-kv-mib"):
            for requested, effective, shown in ((0, 19968, True), (0, 1, True), (20480, 20480, False), (0, 0, False)):
                with self.subTest(key=key, requested=requested, effective=effective):
                    plan = report_plan()
                    plan["plan_report"]["settings"].append(
                        setting(key, "mib", requested, effective, "default-or-resolved",
                                changed_by="startup-resolution" if requested != effective else None))
                    changed = self.read(plan)["plan"]["changed"]
                    self.assertEqual(changed, [{"key": key, "requested": None, "effective": effective,
                                                "changed_by": "startup-resolution"}] if shown else [])
            plan = report_plan()
            row = setting(key, "mib", 0, 19968, "default-or-resolved", changed_by="startup-resolution")
            plan["plan_report"]["settings"].append({**row, "changed": False})   # incoherent: changes unknown
            self.assertIsNone(self.read(plan)["plan"]["changed"])
        # Not captured: no changes at all, the budgets included.
        self.assertIsNone(self.read(uncaptured(engine_shaped(report_plan())))["plan"]["changed"])

    def test_the_facts_carry_no_paths_markup_or_raw_json(self):
        plan = report_plan(admitted=False, others=0)
        block = plan["plan_report"]
        block["unknown"] += [{"field": "C:\\Users\\me\\x", "reason": "r"}, {"field": "<script>", "reason": "r"},
                             {"field": "/home/user/model.rad", "reason": "r"}, {"field": {"a": 1}}, "raw"]
        block["settings"] += [setting("--max-num-seqs; rm -rf /", "count", 1, 2),
                              setting("--prefix-cache-mib", "mib", "C:\\model.rad", {"raw": 1},
                                      changed_by="<b>busy</b>")]
        block["verdict"]["limiting"] = {"resource": "C:\\x", "code": "<i>", "extra": "/etc/passwd"}
        block["fit_notice"] = "radiance.exe at C:\\Brilliance"
        block["snapshot"]["to_utc"] = "<b>2026</b>"
        block["identity"]["served_name"] = "C:\\Users\\me\\secret-key"
        error = self.error(lambda: self.read(plan, returncode=1))
        self.assertIsInstance(error, EstimateRefused)
        facts = error.plan
        # The five unreadable entries still count, as other figures, but none of their text is copied.
        self.assertEqual(facts["unknown"], ["snapshot.cards[0].vram_free", "ranks[0].experts"] + ["other"] * 5)
        self.assertEqual(facts["changed"], [{"key": "--prefix-cache-mib", "requested": None, "effective": None,
                                             "changed_by": None}])
        self.assertEqual(facts["limiting"], {"resource": None, "code": None})
        self.assertIsNone(facts["fit_notice"])
        self.assertIsNone(facts["snapshot_to"])
        shown = json.dumps(facts)
        for text in ("\\\\", "/", "<", ">", "rm -rf", "Users", "secret", "raw", "passwd", "radiance"):
            self.assertNotIn(text, shown)

    def test_an_attributed_busy_card_fit_is_an_adjustment(self):
        for effective in (3, 2, 1):   # one below the request, and the lowest positive value
            with self.subTest(effective=effective):
                result = self.read(report_plan(effective=effective), parallel=4)
                self.assertEqual(result["max_num_seqs"], effective)
                self.assertEqual(result["plan"]["changed"], [{"key": "--max-num-seqs", "requested": 4,
                                                              "effective": effective, "changed_by": "busy-card-fit"}])
                # The legacy reader still refuses it, as before.
                with self.assertRaisesRegex(ValueError, "different context or parallel"):
                    self.legacy(report_plan(effective=effective), parallel=4)
        # Context the same way, from a command-line request.
        plan = report_plan()
        plan["plan_report"]["settings"][1] = setting("--max-model-len", "tokens", 16384, 8192, "cli", "busy-card-fit")
        plan["device_budgets"]["max_model_len"] = 8192
        self.assertEqual(self.read(plan, context=16384)["max_model_len"], 8192)
        # With no explicit override, any positive value is accepted as before, and the change is shown.
        self.assertEqual(self.read(report_plan(effective=2), parallel=None)["max_num_seqs"], 2)

    def test_every_other_override_mismatch_keeps_the_existing_error(self):
        base = report_plan(effective=2)
        card = REPORT + ("snapshot", "cards", 0)
        cases = [(SEQS + ("changed_by",), "startup-resolution"), (SEQS + ("changed_by",), None),
                 (SEQS + ("changed_by",), DROP), (SEQS + ("requested",), 8), (SEQS + ("requested",), None),
                 (SEQS + ("requested",), 4.0), (SEQS + ("requested",), "4"), (SEQS + ("effective",), 3),
                 (SEQS + ("effective",), 4), (SEQS + ("effective",), True), (SEQS + ("source",), "environment"),
                 (SEQS + ("source",), "default-or-resolved"), (SEQS + ("source",), None),
                 (SEQS + ("unit",), "tokens"), (SEQS + ("changed",), False), (SEQS + ("changed",), "true"),
                 (SEQS + ("key",), "--max-num-seq"), (card + ("other_processes",), 0),
                 (card + ("other_processes",), None), (card + ("other_processes",), -1),
                 (REPORT + ("host", "shortfall"), None), (REPORT + ("host", "shortfall"), 1),
                 (REPORT + ("verdict", "code"), "host-floor"), (REPORT + ("verdict", "code"), None),
                 (REPORT + ("verdict", "stage"), "before-the-pools"),
                 (REPORT + ("verdict", "limiting"), {"resource": "vram", "code": "vram"}),
                 (REPORT + ("identity", "model"), "other.rad"), (REPORT + ("identity", "profile"), "x.yaml"),
                 (REPORT + ("producer", "grants"), True), (REPORT + ("producer", "plan_only"), None),
                 (card + ("id",), "pci-bus:9"), (card + ("bdf",), "0000:03:00.1"),
                 (REPORT + ("layout", "effective", "world"), True), (REPORT + ("schema", "major"), 2),
                 (REPORT + ("schema", "name"), "other"), (REPORT,), (REPORT + ("verdict", "ok"), False),
                 (REPORT + ("settings",), "none"), (("device_budgets", "max_num_seqs"), 3),
                 (("device_budgets", "max_num_seqs"), 5)]
        for case in cases:
            steps, value = (case[0], case[1]) if len(case) == 2 else (case[0], DROP)
            with self.subTest(steps=steps, value=value):
                with self.assertRaisesRegex(ValueError, "different context or parallel settings"):
                    self.read(edited(base, *steps, value=value), parallel=4)
        # The notice alone never attributes a change.
        plan = edited(base, *SEQS, "changed_by", value=None)
        self.assertEqual(plan["plan_report"]["fit_notice"], FIT_NOTICE_TEXT)
        with self.assertRaisesRegex(ValueError, "different context or parallel settings"):
            self.read(plan, parallel=4)
        # Two rows for the key, a zero effective value, a raise instead of a lowering, and the other setting.
        plan = copy.deepcopy(base)
        plan["plan_report"]["settings"].append(copy.deepcopy(plan["plan_report"]["settings"][2]))
        for plan, parallel, context in ((plan, 4, 16384), (report_plan(effective=0), 4, 16384),
                                        (report_plan(parallel=4, effective=6), 4, 16384),
                                        (base, 4, 8192), (base, 3, 16384)):
            with self.subTest(parallel=parallel, context=context), \
                    self.assertRaisesRegex(ValueError, "different context or parallel settings"):
                self.read(plan, parallel=parallel, context=context)

    def test_a_coherent_refusal_keeps_the_error_and_adds_its_facts(self):
        plan = report_plan(admitted=False, others=0)
        legacy = self.error(lambda: self.legacy(plan, returncode=1))
        error = self.error(lambda: self.read(plan, returncode=1))
        self.assertIsInstance(error, EstimateRefused)
        self.assertEqual(str(error), str(legacy))
        self.assertEqual(str(error), f"Memory estimate refused. {REFUSAL}")
        self.assertEqual(error.plan, {
            "minor": 0, "snapshot_to": "2026-12-14T21:05:38.031Z", "cards": {"pci-bus:3": {"other_processes": 0}},
            "required_available": 24 * GIB, "available": 14 * GIB, "shortfall": 10 * GIB, "pins_lower_bound": False,
            "verdict": {"ok": False, "code": "host-floor", "stage": "before-the-pools"},
            "limiting": {"resource": "host-ram", "code": "host-floor"}, "changed": [],
            "ranks": [{"rank": 0, "planned": False, "units": None, "bytes": None}],
            "unknown": ["snapshot.cards[0].vram_free", "ranks[0].experts"], "fit_notice": None})
        error.generation = 7
        self.assertEqual(error.reply(), {"error": str(legacy), "generation": 7, "refused": True,
                                         "plan_state": "ok", "plan": error.plan})
        # The engine's own log line still words the error.
        (self.run_dir / "plan.stderr.log").write_text("I starting\nE[plan] host memory check failed\n",
                                                      encoding="utf-8")
        legacy = self.error(lambda: self.legacy(plan, returncode=3))
        error = self.error(lambda: self.read(plan, returncode=3))
        self.assertIsInstance(error, EstimateRefused)
        self.assertEqual(str(error), str(legacy))
        self.assertEqual(str(error), "Memory estimate refused. host memory check failed")

    def test_host_floor_survives_generic_card_advice_when_only_plan_has_detail(self):
        (self.run_dir / "plan.stderr.log").write_text(
            "E out of VRAM with other processes holding some of it\n", encoding="utf-8")
        plan = report_plan(admitted=False, others=0)
        plan["refusal"] = "host memory check [host-floor]: room for pins: 5.95 GiB"
        error = self.error(lambda: self.legacy(plan, returncode=1))
        self.assertIn("5.95 GiB", str(error))
        self.assertNotIn("VRAM", str(error))

    def test_pool_placement_detail_survives_generic_card_advice(self):
        row = "1304 x expert (4.86 GiB): the host pool is full and no --weights-disk-tier was given"
        (self.run_dir / "plan.stderr.log").write_text(
            "  DID NOT FIT\n    " + row + "\nE out of VRAM with other processes holding some of it\n",
            encoding="utf-8")
        error = self.error(lambda: self.legacy(report_plan(admitted=False, others=0), returncode=1))
        self.assertIn(row, str(error))

    def test_an_incoherent_refusal_keeps_the_plain_error(self):
        refused = report_plan(admitted=False, others=0)
        cases = [(refused, 0), (edited(refused, *REPORT, "verdict", "text", value="other words"), 1),
                 (edited(refused, "refusal", value="other words"), 1),
                 (edited(refused, "refusal", value=""), 1),
                 (edited(refused, *REPORT, "verdict", "ok", value=True), 1),
                 (edited(refused, *REPORT, "verdict", "code", value=""), 1),
                 (edited(refused, *REPORT, "verdict", "code", value="Host Floor!"), 1),
                 (edited(refused, *REPORT, "verdict", "stage", value="later"), 1),
                 (edited(refused, *REPORT, "verdict", "estimate_only", value=False), 1),
                 (edited(refused, *REPORT, "snapshot", "cards", value=[]), 1),   # before the bus is known
                 (edited(refused, *REPORT, "ranks", 0, "card", value=None), 1),
                 (edited(refused, *REPORT, "identity", "model", value="other.rad"), 1),
                 (edited(refused, *REPORT, "schema", "major", value=2), 1),
                 (edited(refused, *REPORT, value=DROP), 1),
                 (edited(refused, "admitted", value=DROP), 1),
                 (edited(refused, "admitted", value=0), 1),
                 # A report never turns a failed exit into an admission or a refusal it does not describe.
                 (report_plan(), 1), (report_plan(), -1)]
        for plan, returncode in cases:
            with self.subTest(returncode=returncode, plan=plan.get("refusal")):
                legacy = self.error(lambda: self.legacy(plan, returncode=returncode))
                error = self.error(lambda: self.read(plan, returncode=returncode))
                self.assertIs(type(error), ValueError)
                self.assertEqual(str(error), str(legacy))
                self.assertTrue(str(error).startswith("Memory estimate refused. "))
        error = self.error(lambda: self.read(refused, returncode=124))
        self.assertIs(type(error), ValueError)
        self.assertEqual(str(error), "The GPU memory estimate timed out while planning.")
        (self.run_dir / "plan.rank0.json").unlink()
        error = self.error(lambda: plan_estimate(self.run_dir, 1, 3, 16384, 4, "tiny.rad", "tiny.yaml"))
        self.assertIs(type(error), ValueError)
        (self.run_dir / "plan.rank0.json").write_text("{not json", encoding="utf-8")
        error = self.error(lambda: plan_estimate(self.run_dir, 1, 3, 16384, 4, "tiny.rad", "tiny.yaml"))
        self.assertIs(type(error), ValueError)

    def malformed(self, plan, **request):
        """Assert the reply is the legacy budgets with plan_state "malformed" and no facts."""
        result = self.read(plan, **request)
        self.assertEqual(result, {**self.legacy(plan, **request), "plan_state": "malformed", "plan": None})

    # Review F2: the changes shown agree with the budgets returned and with the request.
    def test_changes_shown_always_agree_with_the_returned_budgets(self):
        # The review's counterexample: no override, the row says 2 planned, the legacy budget says 3.
        plan = report_plan(effective=2)
        plan["device_budgets"]["max_num_seqs"] = 3
        self.malformed(plan, parallel=None)
        self.assertEqual(self.read(plan, parallel=None)["max_num_seqs"], 3)
        # The exact value is shown; one below and one above it are not.
        for legacy, state in ((2, "ok"), (1, "malformed"), (3, "malformed")):
            with self.subTest(legacy=legacy):
                plan = edited(report_plan(effective=2), "device_budgets", "max_num_seqs", value=legacy)
                result = self.read(plan, parallel=None)
                self.assertEqual((result["max_num_seqs"], result["plan_state"]), (legacy, state))
        # Context the same way, whatever the engine's reason.
        for by in ("startup-resolution", "busy-card-fit", None):
            with self.subTest(by=by):
                plan = report_plan()
                plan["plan_report"]["settings"][1] = setting("--max-model-len", "tokens", 16384, 8192, changed_by=by)
                plan["device_budgets"]["max_model_len"] = 4096
                self.malformed(plan, context=None)
                plan["device_budgets"]["max_model_len"] = 8192
                self.assertEqual(self.read(plan, context=None)["plan_state"], "ok")
        # A row requested at another value than the explicit override is about another request.
        plan = report_plan()
        plan["plan_report"]["settings"][2] = setting("--max-num-seqs", "count", 8, 4, changed_by="startup-resolution")
        self.malformed(plan, parallel=4)
        self.assertEqual(self.read(plan, parallel=None)["plan"]["changed"],
                         [{"key": "--max-num-seqs", "requested": 8, "effective": 4, "changed_by": "startup-resolution"}])
        plan = report_plan()
        plan["plan_report"]["settings"][1] = setting("--max-model-len", "tokens", 32768, 16384,
                                                     changed_by="startup-resolution")
        self.malformed(plan, context=16384)
        # So is a refusal: it keeps the plain error and shows no facts.
        refused = edited(report_plan(admitted=False, others=0), *SEQS, "requested", value=8)
        error = self.error(lambda: self.read(refused, returncode=1, parallel=4))
        self.assertIs(type(error), ValueError)
        self.assertEqual(str(error), f"Memory estimate refused. {REFUSAL}")
        self.assertIsInstance(self.error(lambda: self.read(refused, returncode=1, parallel=None)), EstimateRefused)
        # A value the engine did not report is unknown, not a disagreement.
        for steps in (SEQS + ("effective",), SEQS + ("requested",)):
            with self.subTest(steps=steps):
                plan = edited(report_plan(), *steps, value=None)
                plan["plan_report"]["settings"][2]["changed"] = True
                result = self.read(plan)
                self.assertEqual((result["plan_state"], result["max_num_seqs"]), ("ok", 4))
                self.assertEqual(result["plan"]["changed"][0]["changed_by"], None)

    def test_the_busy_card_reason_is_shown_only_when_the_fit_holds(self):
        shown = {"key": "--max-num-seqs", "requested": 4, "effective": 2, "changed_by": "busy-card-fit"}
        base = report_plan(effective=2)
        self.assertEqual(self.read(base, parallel=None)["plan"]["changed"], [shown])
        card = REPORT + ("snapshot", "cards", 0)
        # The review's second counterexample (no other program on the card) and every other missing condition.
        cases = [(card + ("other_processes",), 0), (card + ("other_processes",), None),
                 (card + ("other_processes",), -1), (card + ("other_processes",), "2"),
                 (HOST + ("shortfall",), None), (HOST + ("required_available",), None),
                 (HOST + ("available",), DROP), (REPORT + ("verdict", "code"), "busy"),
                 (REPORT + ("verdict", "code"), None), (REPORT + ("verdict", "stage"), "before-the-pools"),
                 (REPORT + ("verdict", "stage"), None),
                 (REPORT + ("verdict", "limiting"), {"resource": "vram", "code": "vram"}),
                 (SEQS + ("unit",), "tokens"), (SEQS + ("unit",), None)]
        for steps, value in cases:
            with self.subTest(steps=steps, value=value):
                result = self.read(edited(base, *steps, value=value), parallel=None)
                self.assertEqual((result["plan_state"], result["max_num_seqs"]), ("ok", 2))
                self.assertEqual(result["plan"]["changed"], [{**shown, "changed_by": None}])
                # And the adjustment is never accepted on it.
                with self.assertRaisesRegex(ValueError, "different context or parallel settings"):
                    self.read(edited(base, *steps, value=value), parallel=4)
        # A raise is never the busy-card fit, nor is a lowering of a setting the fit does not set.
        raised = report_plan(parallel=4, effective=6)
        self.assertEqual(raised["plan_report"]["settings"][2]["changed_by"], "busy-card-fit")
        self.assertEqual(self.read(raised, parallel=None)["plan"]["changed"],
                         [{"key": "--max-num-seqs", "requested": 4, "effective": 6, "changed_by": None}])
        pool = report_plan()
        pool["plan_report"]["settings"][3] = setting("--host-pool-mib", "mib", 8192, 4096, changed_by="busy-card-fit")
        self.assertEqual(self.read(pool)["plan"]["changed"],
                         [{"key": "--host-pool-mib", "requested": 8192, "effective": 4096, "changed_by": None}])
        # The engine's other reason is shown as it is.
        pool["plan_report"]["settings"][3]["changed_by"] = "startup-resolution"
        self.assertEqual(self.read(pool)["plan"]["changed"][0]["changed_by"], "startup-resolution")
        # A refusal never shows the fit's reason.
        refused = report_plan(admitted=False)
        refused["plan_report"]["settings"][2] = setting("--max-num-seqs", "count", 4, 2, changed_by="busy-card-fit")
        error = self.error(lambda: self.read(refused, returncode=1, parallel=4))
        self.assertIsInstance(error, EstimateRefused)
        self.assertEqual(error.plan["changed"], [{**shown, "changed_by": None}])

    def test_a_row_that_contradicts_itself_shows_no_changes(self):
        # A row with an unreadable key is not shown, and never breaks the reading.
        plan = report_plan()
        plan["plan_report"]["settings"].append({**setting("--x", "count", 1, 2), "key": ["--max-num-seqs"]})
        result = self.read(plan)
        self.assertEqual((result["plan_state"], result["plan"]["changed"]), ("ok", []))
        for changed in (True, False, None, "true", DROP):
            for requested, effective in ((8192, 8192), (8192, 4096)):
                if changed is (requested != effective):
                    continue
                with self.subTest(changed=changed, requested=requested, effective=effective):
                    plan = report_plan()
                    row = setting("--host-pool-mib", "mib", requested, effective)
                    if changed is DROP:
                        del row["changed"]
                    else:
                        row["changed"] = changed
                    plan["plan_report"]["settings"][3] = row
                    result = self.read(plan)
                    self.assertEqual({key: result[key] for key in BUDGET_KEYS}, self.legacy(plan))
                    self.assertEqual(result["plan_state"], "ok")
                    self.assertIsNone(result["plan"]["changed"])

    # Review F3: a report with no requested copy of the settings is valid; its requested values are unknown.
    def test_a_report_without_requested_values_reads_them_as_unknown(self):
        plan = uncaptured(report_plan())
        result = self.read(plan)
        self.assertEqual({key: result[key] for key in BUDGET_KEYS}, self.legacy(plan))
        self.assertEqual(result["plan_state"], "ok")
        facts = result["plan"]
        self.assertIsNone(facts["changed"])   # unknown, not "no changes"
        self.assertEqual(facts["unknown"], ["snapshot.cards[0].vram_free", *NOT_CAPTURED])
        self.assertEqual((facts["verdict"]["ok"], facts["ranks"][0]["bytes"], facts["snapshot_to"]),
                         (True, BYTES, "2026-12-14T21:05:38.031Z"))
        # No adjustment rests on a requested value the engine did not capture: the existing error stays.
        lowered = uncaptured(report_plan(effective=2))
        with self.assertRaisesRegex(ValueError, "different context or parallel settings"):
            self.read(lowered, parallel=4)
        result = self.read(lowered, parallel=None)
        self.assertEqual((result["max_num_seqs"], result["plan_state"], result["plan"]["changed"]), (2, "ok", None))
        # A coherent refusal keeps its facts.
        refused = uncaptured(report_plan(admitted=False, others=0))
        error = self.error(lambda: self.read(refused, returncode=1))
        self.assertIsInstance(error, EstimateRefused)
        self.assertEqual(str(error), f"Memory estimate refused. {REFUSAL}")
        self.assertEqual((error.plan["changed"], error.plan["shortfall"]), (None, 10 * GIB))
        # Anything short of the whole rule is malformed, as before.
        layout = REPORT + ("layout",)
        marks = REPORT + ("unknown",)
        not_captured = uncaptured(report_plan())
        cases = [edited(not_captured, *layout, "changed", value=False),
                 edited(not_captured, *layout, "requested", value={"shape": "one", "world": 1, "ranks": 1}),
                 edited(not_captured, *layout, "requested", value=DROP),
                 edited(not_captured, *layout, "changed", value=DROP),
                 edited(not_captured, *marks, value=report_plan()["plan_report"]["unknown"]),
                 edited(not_captured, *marks, 1, value={"field": "layout.requested", "reason": "label-withheld"}),
                 edited(not_captured, *marks, 2, value={"field": "layout.changed", "reason": "requested-not-captured!"}),
                 edited(not_captured, *marks, 2, value=DROP), edited(not_captured, *marks, value="x"),
                 edited(not_captured, *marks, 2, value={"field": ["layout.changed"], "reason": {"r": 1}}),
                 edited(not_captured, *SEQS, "requested", value=4), edited(not_captured, *SEQS, "changed", value=False),
                 edited(report_plan(), *layout, "requested", value=None),
                 edited(edited(report_plan(), *layout, "requested", value=None), *layout, "changed", value=None)]
        for plan in cases:
            with self.subTest(layout=plan["plan_report"]["layout"]):
                self.malformed(plan)

    # Review F6: the host figures are shown only when they agree with each other.
    def test_host_figures_are_shown_only_when_they_agree(self):
        refused = report_plan(admitted=False, others=0)

        def shown(plan):
            error = self.error(lambda: self.read(plan, returncode=1))
            self.assertIsInstance(error, EstimateRefused)
            self.assertEqual(str(error), f"Memory estimate refused. {REFUSAL}")
            return error.plan["required_available"], error.plan["available"], error.plan["shortfall"]

        self.assertEqual(shown(refused), (24 * GIB, 14 * GIB, 10 * GIB))
        # The review's counterexample (Short by 0 B) and one byte either side of the true shortfall.
        for shortfall in (0, 10 * GIB - 1, 10 * GIB + 1, 24 * GIB):
            with self.subTest(shortfall=shortfall):
                self.assertEqual(shown(edited(refused, *HOST, "shortfall", value=shortfall)), (None, None, None))
        # A shortfall standing without both of its figures.
        for key, value in (("required_available", None), ("available", None), ("available", DROP),
                           ("required_available", "24")):
            with self.subTest(key=key, value=value):
                self.assertEqual(shown(edited(refused, *HOST, key, value=value)), (None, None, None))
        # An unknown shortfall stays unknown; it is never computed here.
        self.assertEqual(shown(edited(refused, *HOST, "shortfall", value=None)), (24 * GIB, 14 * GIB, None))
        # Exactly enough, and one byte short.
        exact = edited(edited(refused, *HOST, "available", value=24 * GIB), *HOST, "shortfall", value=0)
        self.assertEqual(shown(exact), (24 * GIB, 24 * GIB, 0))
        short = edited(edited(refused, *HOST, "available", value=24 * GIB - 1), *HOST, "shortfall", value=1)
        self.assertEqual(shown(short), (24 * GIB, 24 * GIB - 1, 1))
        # An admission with a shortfall, stated or implied, is malformed; its legacy budgets are kept.
        for changes in ({"shortfall": 1}, {"shortfall": 10 * GIB}, {"shortfall": None, "available": 24 * GIB - 1},
                        {"shortfall": 0, "available": 24 * GIB - 1}, {"shortfall": 1, "available": 24 * GIB - 1}):
            with self.subTest(changes=changes):
                plan = report_plan()
                plan["plan_report"]["host"].update(changes)
                self.malformed(plan)
        for changes, figures in (({"shortfall": 0, "available": 24 * GIB}, (24 * GIB, 24 * GIB, 0)),
                                 ({"shortfall": None}, (24 * GIB, 90 * GIB, None)),
                                 ({"shortfall": 0, "required_available": None}, (None, None, None))):
            with self.subTest(changes=changes):
                plan = report_plan()
                plan["plan_report"]["host"].update(changes)
                facts = self.read(plan)["plan"]
                self.assertEqual((facts["required_available"], facts["available"], facts["shortfall"]), figures)

    # Review F8: every unknown entry counts; only fields of the engine's own grammar are named.
    def test_every_unknown_entry_is_counted_and_none_is_copied_unread(self):
        engine = ["cards[pci-bus:3].vram_free", "settings[*].requested", "candidate.cards[pci-bus:12].vram_free",
                  "cards[unidentified].vram_free", "snapshot.cards[0].id", "ranks[0].budgets.ram_store_allocated",
                  "host.shortfall", "candidate", "x" * 128]
        unreadable = ["C:x", "C:\\x", "c:/x", "/x", "a..b", ".a", "a.", "[0]", "a[]", "a[pci-bus:]", "a[Pci:3]",
                      "a[0", "a[*]x", "a:b", "a b", "a\n", "x" * 129, "", "<b>", "a[0]]"]
        plan = report_plan()
        plan["plan_report"]["unknown"] = ([{"field": field, "reason": "r"} for field in engine + unreadable]
                                          + [{"field": 5}, {"reason": "r"}, "raw", None])
        facts = self.read(plan)["plan"]
        self.assertEqual(facts["unknown"], engine + ["other"] * (len(unreadable) + 4))
        shown = json.dumps(facts)
        for text in ("C:", "c:", "\\\\", "/", "<", "raw", "x" * 129):
            self.assertNotIn(text, shown)
        # Entries past the first 64 count as other figures: the list is never cut short.
        for count in (63, 64, 65, 70, 1024):
            with self.subTest(count=count):
                plan["plan_report"]["unknown"] = [{"field": f"ranks[{n}].vram", "reason": "r"} for n in range(count)]
                unknown = self.read(plan)["plan"]["unknown"]
                self.assertEqual(unknown, [f"ranks[{n}].vram" for n in range(min(count, 64))]
                                 + ["other"] * max(0, count - 64))
        plan["plan_report"]["unknown"] = [{"field": "candidate", "reason": "r"}] * 1025
        self.assertIsNone(self.read(plan)["plan"]["unknown"])
        plan["plan_report"]["unknown"] = []
        self.assertEqual(self.read(plan)["plan"]["unknown"], [])


CAPTURES = Path(__file__).resolve().parent / "data"


def capture(name):
    """A plan.rank0.json the engine wrote in BRT job b5cb (estimate10, d1b270faa), kept byte for byte: file names,
    PCI addresses and figures only."""
    return json.loads((CAPTURES / f"plan-report-b5cb-{name}.json").read_text(encoding="utf-8"))


def startup(key, effective, requested=None):
    return {"key": key, "requested": requested, "effective": effective, "changed_by": "startup-resolution"}


# The facts plan_facts gives for the two captures on bus 3. Both admissions leave pins out of the RAM need
# (pins_lower_bound true); the dense one also did not record its checkpoint pins. The routed profile asks for an
# 8,960 MiB pool (m28-A-11422.yaml, host-pool-mib: 8960) and the engine plans 9,930 MiB; the dense pool is a derived
# default (requested 0, default-or-resolved), so it has no request.
CAPTURED = {
    "dense": {
        "model": "qwen3.8-27b-iq4r-l-v4.rad", "profile": "qwen27-preview.yaml", "context": 32768, "parallel": 5,
        "facts": {
            "minor": 0, "snapshot_to": "2026-12-15T07:10:16.836Z", "cards": {"pci-bus:3": {"other_processes": 2674688}},
            "required_available": 15763371528, "available": 103227105280, "shortfall": 0, "pins_lower_bound": True,
            "verdict": {"ok": True, "code": "", "stage": "from-the-plans"}, "limiting": None,
            "changed": [startup("--host-pool-mib", 616), startup("--vram-weights-mib", 17203),
                        startup("--vram-kv-mib", 11971)],
            "ranks": [{"rank": 0, "planned": True, "units": dict.fromkeys(UNITS, 0), "bytes": dict.fromkeys(BYTES, 0)}],
            "unknown": ["snapshot.cards[0].vram_free", "candidate.checkpoint_pins"], "fit_notice": None}},
    "routed": {
        "model": "qwen4-35b-a3b-iq4r-v4-df2.rad", "profile": "m28-A-11422.yaml", "context": 65536, "parallel": 1,
        "facts": {
            "minor": 0, "snapshot_to": "2026-12-15T07:10:25.747Z", "cards": {"pci-bus:3": {"other_processes": 2674688}},
            "required_available": 28272399112, "available": 103546843136, "shortfall": 0, "pins_lower_bound": True,
            "verdict": {"ok": True, "code": "", "stage": "from-the-plans"}, "limiting": None,
            "changed": [startup("--host-pool-mib", 9930, 8960), startup("--vram-weights-mib", 8105),
                        startup("--vram-kv-mib", 821)],
            "ranks": [{"rank": 0, "planned": True,
                       "units": {"vram": 3546, "pool": 5690, "ram": 1004, "drive": 0, "mapped": 0},
                       "bytes": {"vram": 5626395648, "pool": 9028254720, "ram": 1593034752, "drive": 0, "mapped": 0}}],
            "unknown": ["snapshot.cards[0].vram_free"], "fit_notice": None}},
}
POOL = REPORT + ("settings", 4)


class CapturedPlanReportTests(unittest.TestCase):
    """BRT W2 review F1-F3: the reader against the two plan reports a real engine wrote (dense and routed), not only
    synthetic ones."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run_dir = Path(scratch.name)

    def write(self, plan):
        (self.run_dir / "plan.rank0.json").write_text(json.dumps(plan), encoding="utf-8")

    def read(self, name, plan=None, returncode=0, explicit=True):
        case = CAPTURED[name]
        self.write(capture(name) if plan is None else plan)
        context, parallel = (case["context"], case["parallel"]) if explicit else (None, None)
        return plan_estimate(self.run_dir, returncode, 3, context, parallel, case["model"], case["profile"])

    def test_the_captured_reports_read_exactly(self):
        for name, case in CAPTURED.items():
            for explicit in (True, False):
                with self.subTest(name=name, explicit=explicit):
                    result = self.read(name, explicit=explicit)
                    self.assertEqual(result["plan_state"], "ok")
                    self.assertEqual(result["plan"], case["facts"])
                    self.write(capture(name))
                    legacy = plan_budget(self.run_dir, 0, 3, case["context"] if explicit else None,
                                         case["parallel"] if explicit else None)
                    self.assertEqual({key: result[key] for key in BUDGET_KEYS}, legacy)
                    self.assertEqual((result["max_model_len"], result["max_num_seqs"]),
                                     (case["context"], case["parallel"]))
        # The captures carry file names, PCI addresses and figures only: no path, user or engine text reaches the facts.
        shown = json.dumps([case["facts"] for case in CAPTURED.values()])
        for text in ("\\", "/", ":\\", "Users", "@", "radiance", ".rad", ".yaml"):
            self.assertNotIn(text, shown)

    def test_the_lower_bound_flag_is_read_only_as_a_bool(self):
        for name in CAPTURED:
            for value, expected in ((True, True), (False, False), (None, None), (DROP, None), (1, None), (0, None),
                                    ("true", None), ("false", None), ([True], None), ({"value": True}, None)):
                with self.subTest(name=name, value=value):
                    plan = edited(capture(name), *HOST, "pins_lower_bound", value=value)
                    result = self.read(name, plan)
                    self.assertIs(result["plan"]["pins_lower_bound"], expected)
                    # The flag changes nothing else: the same need, verdict, budgets and changes.
                    self.assertEqual({**result["plan"], "pins_lower_bound": True}, CAPTURED[name]["facts"])
                    self.assertEqual(result["plan_state"], "ok")

    def test_the_pool_request_is_shown_only_when_the_profile_or_command_line_set_it(self):
        for source, requested, expected in (
                ("profile", 8960, 8960), ("cli", 8960, 8960), ("cli", 1, 1),
                ("environment", 8960, None), ("default-or-resolved", 8960, None), (None, 8960, None),
                (DROP, 8960, None), ("Profile", 8960, None), ("profile; rm", 8960, None),
                ("profile", 0, None), ("cli", 0, None), ("profile", True, None), ("profile", "8960", None),
                ("profile", 8960.0, None), ("profile", -1, None), ("profile", 2**53, None), ("profile", None, None)):
            with self.subTest(source=source, requested=requested):
                plan = edited(capture("routed"), *POOL, "requested", value=requested)
                plan = edited(plan, *POOL, "source", value=source)
                pool = self.read("routed", plan)["plan"]["changed"][0]
                self.assertEqual(pool, startup("--host-pool-mib", 9930, expected))
        # The GPU budgets no flag sets stay planned-only whatever source a row claims.
        plan = capture("routed")
        for index in (9, 10):
            plan["plan_report"]["settings"][index]["source"] = "profile"
        self.assertEqual(self.read("routed", plan)["plan"]["changed"], CAPTURED["routed"]["facts"]["changed"])
        # The dense pool's derived default stays planned-only even if a profile claimed the zero.
        plan = edited(capture("dense"), *POOL, "source", value="profile")
        self.assertEqual(self.read("dense", plan)["plan"]["changed"][0], startup("--host-pool-mib", 616))
        # Context and parallel rows keep their requested copies, as before.
        plan = edited(capture("routed"), *REPORT, "settings", 3, "effective", value=2)
        plan["plan_report"]["settings"][3]["changed"] = True
        plan["device_budgets"]["max_num_seqs"] = 2
        self.assertEqual(self.read("routed", plan, explicit=False)["plan"]["changed"][0],
                         {"key": "--max-num-seqs", "requested": 1, "effective": 2, "changed_by": None})

    def test_candidate_agreement_never_changes_the_verdict_or_budgets(self):
        expected = {name: self.read(name) for name in CAPTURED}
        for name in CAPTURED:
            for candidate in ({"ok": False, "code": "host-floor", "reference_path": "host-admission", "agree": False,
                               "difference": "pinned 1 byte higher", "unverified_cards": []},
                              {"ok": True, "agree": "yes"}, None, DROP):
                with self.subTest(name=name, candidate=candidate):
                    result = self.read(name, edited(capture(name), *REPORT, "candidate", value=candidate))
                    self.assertEqual(result, expected[name])
                    self.assertNotIn("candidate", result["plan"])
                    self.assertNotIn("agree", json.dumps(result))

    def test_a_refusal_with_a_lower_bound_keeps_the_error_and_says_so(self):
        plan = capture("routed")
        plan.update(admitted=False, refusal=REFUSAL)
        del plan["device_budgets"]
        block = plan["plan_report"]
        block["verdict"].update(ok=False, code="host-floor", stage="before-the-pools", text=REFUSAL,
                                limiting={"resource": "host-ram", "code": "host-floor"})
        block["host"].update(available=20 * GIB, shortfall=28272399112 - 20 * GIB)
        self.write(plan)
        try:
            plan_budget(self.run_dir, 1, 3, 65536, 1)
        except ValueError as error:
            legacy = error
        with self.assertRaises(EstimateRefused) as caught:
            self.read("routed", plan, returncode=1)
        self.assertEqual(str(caught.exception), str(legacy))
        self.assertEqual(str(caught.exception), f"Memory estimate refused. {REFUSAL}")
        facts = caught.exception.plan
        self.assertEqual(
            (facts["required_available"], facts["available"], facts["shortfall"], facts["pins_lower_bound"]),
            (28272399112, 20 * GIB, 28272399112 - 20 * GIB, True))
        self.assertEqual(facts["verdict"], {"ok": False, "code": "host-floor", "stage": "before-the-pools"})
        # The same file with a zero exit is still the plain error, never an admission.
        with self.assertRaises(ValueError) as plain:
            self.read("routed", plan, returncode=0)
        self.assertIs(type(plain.exception), ValueError)


class FirstStartCatalogTests(unittest.TestCase):
    """The first catalog on a new PC: it never waits on the engine's machine report, which runs outside the
    request; status says when the reading finishes, and a failed reading is tried again only while Desktop is idle."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "profiles").mkdir()
        (root / "profiles/tiny.yaml").write_text("models:\n  tiny:\n    model: tiny.rad\n    tp: 1\n",
                                                  encoding="utf-8")
        engine = root / "radiance.exe"
        engine.write_bytes(b"")
        for patcher in (patch("dashboard.WIN", root), patch("dashboard.windows_adapters", return_value=[]),
                        patch("dashboard.host_memory", return_value=None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs",
                                             observe=None, engine_port=8001, port=1, exe=engine, goose=None,
                                             model_dir=[]))
        self.addCleanup(self.app.chat.shutdown)
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        self.budget = {"floor": 6 * GIB, "ppc_floor": 6 * GIB, "misc": 8 * GIB, "leader_misc": 8 * GIB,
                       "follower_misc": 2 * GIB, "staging_reserve": 0, "caps": [],
                       "rooms": {1: 3 * GIB}, "report": None}

    def test_the_catalog_returns_while_the_machine_report_is_held(self):
        gate, started = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def held(_exe):
            started.set()
            gate.wait(10)
            return self.budget

        with patch("catalog.machine_budget", side_effect=held) as reader:
            began = time.monotonic()
            view = self.app.catalog_view()
            self.assertLess(time.monotonic() - began, 5)
            self.assertTrue(started.wait(5))
            self.assertEqual(view["memory_reading"], "reading")
            self.assertEqual([item["profile"] for item in view["profiles"]], ["tiny"])
            self.assertTrue(view["profiles"][0]["host_estimated"])
            self.assertEqual(self.app.status()["memory_reading"], "reading")
            gate.set()
            self.assertEqual(self.app.catalog.read_budget(wait=5), (self.budget, "read"))
            self.assertEqual(self.app.status()["memory_reading"], "read")
            view = self.app.catalog_view()
        reader.assert_called_once()
        item, = view["profiles"]
        self.assertEqual((view["memory_reading"], item["host_estimated"], item["pin_room"]), ("read", False, 3 * GIB))

    def test_status_tries_a_failed_reading_again_only_while_idle(self):
        with patch("catalog.machine_budget", side_effect=[None, self.budget]) as reader, \
                patch("catalog.BUDGET_RETRY_S", (0,)):
            self.assertEqual(self.app.catalog.read_budget(wait=5), (None, "unavailable"))
            self.assertEqual(self.app.catalog_view()["memory_reading"], "unavailable")
            # A request for the catalog never retries; nor does status while a model loads.
            self.assertEqual(reader.call_count, 1)
            self.app.stage = "launching"
            self.assertEqual(self.app.status()["memory_reading"], "unavailable")
            self.assertEqual(reader.call_count, 1)
            self.app.stage = "idle"
            self.app.status()
            self.assertEqual(self.app.catalog.read_budget(wait=5), (self.budget, "read"))
            self.assertEqual(self.app.status()["memory_reading"], "read")
            view = self.app.catalog_view()
        self.assertEqual(reader.call_count, 2)
        self.assertFalse(view["profiles"][0]["host_estimated"])


class MemorySnapshotTests(unittest.TestCase):
    """POST /api/model-memory-snapshot: a fresh host-only machine reading for the estimate panel (D3)."""
    READING = {"captured_utc": "2026-12-14T21:30:55.410Z", "available": 20 * GIB,
               "cards": {"pci-bus:3": {"other_processes": 9 * GIB}}}

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=Path(scratch.name) / "user", state_dir=None,
                                             observe=None, engine_port=8001, port=1, exe=None, goose=None,
                                             model_dir=[]))

    def until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, "the requests did not start waiting")
            time.sleep(0.01)

    @staticmethod
    def counted_future():
        """dashboard.Future, recording each wait for a reading."""
        waits = []

        class Counted(Future):
            def result(self, timeout=None):
                waits.append(timeout)
                return super().result(timeout)

        return Counted, waits

    def test_each_refresh_reads_the_machine_afresh(self):
        with patch("dashboard.machine_snapshot", return_value=self.READING) as read:
            for _ in range(2):
                self.assertEqual(self.app.memory_snapshot({"generation": 0}),
                                 {"generation": 0, "snapshot": self.READING})
        self.assertEqual(read.call_args_list, [call(self.app.catalog.exe)] * 2)
        self.assertIsNone(self.app.reading)

    def test_unavailable_telemetry_is_null(self):
        with patch("dashboard.machine_snapshot", return_value=None):
            self.assertEqual(self.app.memory_snapshot({"generation": 0}), {"generation": 0, "snapshot": None})

    def test_only_the_current_generation_and_no_other_input_is_taken(self):
        with patch("dashboard.machine_snapshot", return_value=self.READING) as read:
            for body in ({}, {"generation": 1}, {"generation": -1}, {"generation": True}, {"generation": "0"},
                         {"generation": None}, {"generation": 0.0}, {"generation": 0, "exe": "C:\\x.exe"},
                         {"generation": 0, "args": ["--gpus", "0"]}):
                with self.subTest(body=body), self.assertRaises(ValueError):
                    self.app.memory_snapshot(body)
            for name, value in (("observe", True), ("desktop", False), ("closing", True)):
                with self.subTest(name=name), patch.object(self.app, name, value), self.assertRaises(ValueError):
                    self.app.memory_snapshot({"generation": 0})
        read.assert_not_called()

    def test_a_reading_that_ends_after_a_change_is_discarded(self):
        def changed(_exe):
            with self.app.lock:
                self.app.advance_engine_generation()
            return self.READING

        with patch("dashboard.machine_snapshot", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.app.memory_snapshot({"generation": 0})
        self.assertIsNone(self.app.reading)
        with patch("dashboard.machine_snapshot", return_value=self.READING):
            self.assertEqual(self.app.memory_snapshot({"generation": 1})["generation"], 1)
            with self.assertRaisesRegex(ValueError, "generation changed"):
                self.app.memory_snapshot({"generation": 0})

    def test_concurrent_refreshes_share_one_reading_with_no_lock_held(self):
        started, release = threading.Event(), threading.Event()
        results = []

        def slow(_exe):
            started.set()
            release.wait(5)
            return self.READING

        def ask():
            results.append(self.app.memory_snapshot({"generation": 0}))

        counted, waits = self.counted_future()
        with patch("dashboard.machine_snapshot", side_effect=slow) as read, patch("dashboard.Future", counted):
            first = threading.Thread(target=ask)
            first.start()
            self.assertTrue(started.wait(5))
            # The process runs with the lock free, so status ticks and other routes go on.
            self.assertTrue(self.app.lock.acquire(timeout=1))
            self.app.lock.release()
            others = [threading.Thread(target=ask) for _ in range(2)]
            for thread in others:
                thread.start()
            self.until(lambda: len(waits) == 2)
            release.set()
            for thread in (first, *others):
                thread.join(5)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(results, [{"generation": 0, "snapshot": self.READING}] * 3)
        self.assertIsNone(self.app.reading)

    def test_a_reading_from_an_older_generation_is_never_shared(self):
        started, release = threading.Event(), threading.Event()
        active, peak, outcomes = [0], [0], {}

        def reading(_exe):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            try:
                if not started.is_set():
                    started.set()
                    release.wait(5)
                return self.READING
            finally:
                active[0] -= 1

        def ask(generation):
            try:
                outcomes[generation] = self.app.memory_snapshot({"generation": generation})
            except ValueError as error:
                outcomes[generation] = str(error)

        counted, waits = self.counted_future()
        with patch("dashboard.machine_snapshot", side_effect=reading) as read, patch("dashboard.Future", counted):
            old = threading.Thread(target=ask, args=(0,))
            old.start()
            self.assertTrue(started.wait(5))
            with self.app.lock:
                self.app.advance_engine_generation()
            new = threading.Thread(target=ask, args=(1,))
            new.start()
            self.until(lambda: len(waits) == 1)
            release.set()
            old.join(5)
            new.join(5)
        self.assertEqual((read.call_count, peak[0]), (2, 1))
        self.assertRegex(outcomes[0], "changed while reading")
        self.assertEqual(outcomes[1], {"generation": 1, "snapshot": self.READING})

    def test_a_stuck_reading_reads_as_unavailable(self):
        started, release = threading.Event(), threading.Event()
        owner = []

        def stuck(_exe):
            started.set()
            release.wait(5)
            return self.READING

        with patch("dashboard.machine_snapshot", side_effect=stuck), patch("dashboard.SNAPSHOT_WAIT_S", 0.05):
            first = threading.Thread(target=lambda: owner.append(self.app.memory_snapshot({"generation": 0})))
            first.start()
            self.assertTrue(started.wait(5))
            self.assertEqual(self.app.memory_snapshot({"generation": 0}), {"generation": 0, "snapshot": None})
            release.set()
            first.join(5)
        self.assertEqual(owner, [{"generation": 0, "snapshot": self.READING}])

    # Review F5: no machine reading starts beside an estimate, a load, a stop, a download or BetterBench.
    def test_no_reading_starts_while_desktop_is_busy(self):
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        busy = [("process", Mock()), ("stage", "launching"), ("stage", "starting"), ("stage", "downloading"),
                ("stage", "stopping"), ("estimating", True), ("lingering_estimate", Mock(**{"poll.return_value": None}))]
        with patch("dashboard.machine_snapshot", return_value=self.READING) as read:
            for name, value in busy:
                with self.subTest(name=name, value=value), patch.object(self.app, name, value):
                    self.assertEqual(self.app.memory_snapshot({"generation": 0}), {"generation": 0, "snapshot": None})
                    self.assertIsNone(self.app.reading)
            self.app.benchmarks.active.return_value = True
            self.assertEqual(self.app.memory_snapshot({"generation": 0}), {"generation": 0, "snapshot": None})
            read.assert_not_called()
            # The existing errors still come first.
            for name, value in (("closing", True), ("generation", 1)):
                with self.subTest(name=name), patch.object(self.app, name, value), \
                        self.assertRaisesRegex(ValueError, "generation changed"):
                    self.app.memory_snapshot({"generation": 0})
            read.assert_not_called()
            # Idle, after a failed start, and once a lingering launcher has exited, a reading starts.
            self.app.benchmarks.active.return_value = False
            for stage in ("idle", "failed"):
                with self.subTest(stage=stage), patch.object(self.app, "stage", stage):
                    self.assertEqual(self.app.memory_snapshot({"generation": 0}),
                                     {"generation": 0, "snapshot": self.READING})
            with patch.object(self.app, "lingering_estimate", Mock(**{"poll.return_value": 124})):
                self.assertEqual(self.app.memory_snapshot({"generation": 0})["snapshot"], self.READING)
        self.assertEqual(read.call_count, 3)

    def test_a_reading_in_flight_holds_no_operation_slot_and_no_lock(self):
        # Load and estimates are gated only by their own checks: a reading never sets the estimate or load state,
        # and the busy check that refused a new reading never refuses a reading already running.
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        started, release = threading.Event(), threading.Event()
        results = []

        def slow(_exe):
            started.set()
            release.wait(5)
            return self.READING

        counted, waits = self.counted_future()
        with patch("dashboard.machine_snapshot", side_effect=slow) as read, patch("dashboard.Future", counted):
            first = threading.Thread(target=lambda: results.append(self.app.memory_snapshot({"generation": 0})))
            first.start()
            self.assertTrue(started.wait(5))
            self.assertTrue(self.app.lock.acquire(timeout=1))
            try:
                self.assertEqual((self.app.estimate_running(), self.app.process, self.app.stage), (False, None, "idle"))
                self.app.estimating = True   # an estimate starts while the reading runs
            finally:
                self.app.lock.release()
            # A second ask joins the reading already running; it starts no other.
            second = threading.Thread(target=lambda: results.append(self.app.memory_snapshot({"generation": 0})))
            second.start()
            self.until(lambda: len(waits) == 1)
            release.set()
            first.join(5)
            second.join(5)
            # With the estimate still running, a fresh ask starts nothing.
            self.assertEqual(self.app.memory_snapshot({"generation": 0}), {"generation": 0, "snapshot": None})
        self.assertEqual(read.call_count, 1)
        self.assertEqual(results, [{"generation": 0, "snapshot": self.READING}] * 2)
        self.assertIsNone(self.app.reading)

    def test_status_ticks_never_start_a_reading(self):
        self.app.adapters = []
        with patch("dashboard.machine_snapshot") as read:
            for _ in range(3):
                self.app.status()
        read.assert_not_called()

    def test_the_route_keeps_the_local_json_conventions(self):
        replies = []
        good = {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"}
        with patch("dashboard.machine_snapshot", return_value=self.READING) as read, Server(0, self.app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for headers, body in ((good, b'{"generation":0}'),
                                      ({**good, "X-Brilliance-Dashboard": "0"}, b'{"generation":0}'),
                                      ({**good, "Origin": "https://example.invalid"}, b'{"generation":0}'),
                                      ({**good, "Content-Type": "text/plain"}, b'{"generation":0}'),
                                      (good, b'{"generation":0,"path":"C:\\\\x"}'), (good, b"[0]")):
                    conn.request("POST", "/api/model-memory-snapshot", body, headers)
                    reply = conn.getresponse()
                    replies.append((reply.status, json.loads(reply.read())))
                conn.request("GET", "/api/model-memory-snapshot", headers={"X-Brilliance-Dashboard": "1"})
                reply = conn.getresponse()
                replies.append((reply.status, json.loads(reply.read())))
            finally:
                conn.close()
                server.shutdown()
                background.join()
        self.assertEqual(replies[0], (200, {"generation": 0, "snapshot": self.READING}))
        self.assertEqual([status for status, _ in replies[1:]], [403, 403, 400, 400, 400, 404])
        self.assertEqual(read.call_count, 1)


class LocalPathTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_archived_fetch_whatif_refuses_before_listing(self):
        win = Path(__file__).resolve().parents[1]
        env = dict(os.environ, BRILLIANCE_NO_UPDATE_CHECK="1", BRILLIANCE_SERVE_TEST_NO_START="1",
                   BRILLIANCE_SERVE_TEST_DEVICES="0:33:1,1:6:0,2:3:0,3:9:0,4:32:0", ROCR_VISIBLE_DEVICES="99",
                   HF_ENDPOINT="http://127.0.0.1:1", HF_TOKEN="")
        env.pop("HIP_VISIBLE_DEVICES", None)
        for name in ("gemma4-12b-1card", "gemma4-31b-1card"):
            with self.subTest(profile=name), tempfile.TemporaryDirectory() as store:
                result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                         "-File", win / "serve.ps1", name, "-Fetch", "-WhatIf", "-NoPrompt",
                                         "-ModelDir", store, "-Exe", sys.executable], env=env, capture_output=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                output = b" ".join((result.stdout + result.stderr).split())
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(b"Not downloadable: the source repository is archived. Use a local copy.", output)
                self.assertNotIn(b"serve: -Fetch: keptn/", output)
                self.assertEqual(list(Path(store).iterdir()), [])

    def test_download_sizes_sum_shared_files_once_and_report_unknown_sources(self):
        app = ReadinessTests().dashboard(False)
        sources = [
            {"repo": "org/tiny", "revision": "pinned", "file": "tiny.rad"},
            {"repo": "org/tiny", "revision": "pinned", "file": "SHA256SUMS"},
            {"repo": "org/extra", "revision": "pinned", "file": "draft.rad"},
            {"repo": "org/private", "revision": "pinned", "file": "template.jinja"},
        ]

        def listing(args, **_):
            name = args[-2]
            if name == "template.jinja":
                raise subprocess.CalledProcessError(3, args, stderr=b"fixture private listing failure")
            files = ([{"path": "tiny.rad.part-00", "bytes": 100}, {"path": "SHA256SUMS", "bytes": 7}]
                     if name == "tiny.rad" else [{"path": name, "bytes": 7 if name == "SHA256SUMS" else 50}])
            return SimpleNamespace(stdout=b"hfget-json: " + json.dumps({"files": files}).encode("ascii"))

        destination = Path("unused")
        with patch("dashboard.os.name", "nt"), patch.object(app, "powershell", side_effect=lambda _path, args: args), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.run", side_effect=listing):
            sizes = app.download_sizes(sources, destination)
        self.assertEqual((sizes["known_bytes"], sizes["unknown_sources"]), (157, 1))
        self.assertEqual([file["bytes"] for file in sizes["files"]], [107, 7, 50, None])

    def test_builtin_model_downloads_are_pinned(self):
        win = Path(__file__).resolve().parents[1]
        explicit = {"minicpm5-2b-1card", "gemma4-12b-1card", "gemma4-31b-1card", "ltx-2.5-1card",
                    "qwen-image-1card", "qwen27-iq8r-1card", "qwen27-iq8r-2card", "qwen36-35b-2card"}
        with tempfile.TemporaryDirectory() as scratch:
            profiles = Catalog(win, Path(scratch)).profiles({})
            self.assertTrue(explicit <= profiles.keys(), explicit - profiles.keys())
            for name, profile in profiles.items():
                if profile.source != "Built-in":
                    continue
                with self.subTest(profile=name):
                    info = profile.info([], win)
                    models = [item for item in info["downloads"] if item["kind"] == "model"]
                    if name in explicit:
                        self.assertEqual(len(models), 1)
                        self.assertIsNone(info["generated_fetch"])
                        self.assertRegex(models[0]["revision"], r"^[0-9a-f]{40}$")
                        self.assertEqual(models[0]["file"], Path(info["entries"][0]["configured"]).name)
                    for model in models:
                        self.assertRegex(model["revision"], r"^[0-9a-f]{7,40}$")

    def test_recommendations_include_the_first_test_profile(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            file = root / "libexec/brilliance/recommended.json"
            file.parent.mkdir(parents=True)
            first = {"family": "MiniCPM5-2B", "profile": "minicpm5-2b-1card", "download_gib": 3.04}
            file.write_text(json.dumps({"recommended": [], "first_test": first}), encoding="utf-8")
            profile = root / "profiles" / "minicpm5-2b-1card.yaml"
            profile.parent.mkdir()
            profile.touch()
            catalog = Catalog(root, root / "user")
            self.assertEqual(catalog.recommendations(), {"minicpm5-2b-1card": {**first, "first_test": True}})
            self.assertEqual(catalog.profiles()["minicpm5-2b-1card"].title, "MiniCPM5-2B")

    def test_desktop_store_follows_install_and_explicit_config(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            version = root / "versions" / "test"
            version.mkdir(parents=True)
            (version / "MANIFEST.json").write_text("{}")
            user = user_dir(version)
            self.assertEqual(user, root / "user")
            user.mkdir()
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": "", "XDG_CACHE_HOME": "",
                                         "LOCALAPPDATA": str(root / "local")}):
                self.assertEqual(Catalog(version, user, desktop=True).download_root, str(user / "models"))
                self.assertEqual(Catalog(version, user).download_root, str(root / "local/radiance/hf"))
                (user / "settings.json").write_text(json.dumps({"model_dir": str(root / "configured")}))
                self.assertEqual(Catalog(version, user, desktop=True).download_root, str(root / "configured"))
                with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "shared")}):
                    self.assertEqual(Catalog(version, user, desktop=True).download_root, str(root / "shared"))

    def test_download_review_time_and_package_folder(self):
        # The review's download time at common home speeds, from the fetcher's sizes or else the catalog's
        # estimate for the model file.
        self.assertEqual(download_time(int(76.1 * 1024 ** 3)), "about 1.8 h at 100 Mbit/s, about 11 min at 1 Gbit/s")
        self.assertEqual(download_time(int(3.04 * 1024 ** 3)), "about 4 min at 100 Mbit/s, about 1 min at 1 Gbit/s")
        self.assertEqual(download_time(int(257.85 * 1024 ** 3)), "about 6.2 h at 100 Mbit/s, about 37 min at 1 Gbit/s")
        self.assertEqual(download_time(1000 * 1024 ** 3), "about 24 h at 100 Mbit/s, about 2.4 h at 1 Gbit/s")
        for unknown in (None, 0, -1, 1.5):
            self.assertIsNone(download_time(unknown))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            package = root / "Brilliance"
            user = package / "user"
            (package / "profiles").mkdir(parents=True)
            (package / "profiles/tiny.yaml").write_text(
                "# brilliance-fetch: org/tiny 0123456789abcdef0123456789abcdef01234567 tiny.rad\nmodels:\n  tiny:\n"
                "    model: not-present/tiny.rad\n", encoding="utf-8")
            (package / "libexec/brilliance").mkdir(parents=True)
            (package / "libexec/brilliance/recommended.json").write_text(json.dumps(
                {"recommended": [{"profile": "tiny", "family": "Tiny", "download_gib": 76.1}]}), encoding="utf-8")
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            env = {"BRILLIANCE_HF_CACHE": "", "LOCALAPPDATA": str(root / "local"), "XDG_CACHE_HOME": ""}
            with patch("dashboard.WIN", package), patch.dict(os.environ, env):
                app = Dashboard(opts)
                options = app.launch_options({"profile": "tiny"})
                # The desktop default, user/models, is inside the portable folder: the review says deleting
                # that folder deletes the models. Another folder is not.
                review = app.review_download(options)
                self.assertEqual(Path(review["destination"]), user / "models")
                self.assertTrue(review["inside_package"])
                self.assertNotIn("download_time", review)
                self.assertTrue(app.review_download(options, str(package / "models"))["inside_package"])
                if os.name == "nt":  # Windows compares folder names without case
                    self.assertTrue(app.review_download(options, str(package).upper() + "\\Models")["inside_package"])
                self.assertFalse(app.review_download(options, str(root / "store"))["inside_package"])
                self.assertFalse(app.review_download(options, str(root / "Brilliance-models"))["inside_package"])
                known = {"files": [{**f, "bytes": int(76.1 * 1024 ** 3)} for f in review["files"]],
                         "known_bytes": int(76.1 * 1024 ** 3), "unknown_sources": 0}
                with patch.object(app, "download_sizes", return_value=known):
                    sized = app.review_download(options, resolve_sizes=True)
                self.assertEqual(sized["download_time"], "about 1.8 h at 100 Mbit/s, about 11 min at 1 Gbit/s")
                # The Hub did not answer: the catalog's 76.1 GiB for the model file gives the same time.
                unanswered = {"files": [{**f, "bytes": None} for f in review["files"]],
                              "known_bytes": 0, "unknown_sources": 1}
                with patch.object(app, "download_sizes", return_value=unanswered):
                    estimated = app.review_download(options, resolve_sizes=True)
                self.assertEqual(estimated["download_time"], sized["download_time"])
            # The page shows both: the folder note under the folder field, the time under the size.
            page = (Path(__file__).resolve().parents[1] / "dashboard/index.html").read_text(encoding="utf-8")
            script = (Path(__file__).resolve().parents[1] / "dashboard/dashboard.js").read_text(encoding="utf-8")
            self.assertLess(page.index('id="download-destination"'), page.index('id="download-package"'))
            self.assertIn("Deleting the Brilliance folder deletes these models.", page)
            self.assertLess(page.index('id="download-size"'), page.index('id="download-time"'))
            self.assertIn('$("download-package").hidden = !review.inside_package;', script)
            self.assertIn("Download time: ${review.download_time}.", script)

    def test_download_review_and_detected_model_launch(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/tiny.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text("# brilliance-fetch: org/tiny main tiny.rad\nmodels:\n  tiny:\n"
                               "    model: not-present/tiny.rad\n", encoding="utf-8")
            model = user / "models/org/tiny/tiny.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "tiny"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "configured")}):
                app = Dashboard(opts)
                options = app.launch_options(body)
                self.assertEqual(Path(options[3]["entries"][0]["detected"]), model)
                original = app.review_download(options)
                chosen = str(root / "new destination")
                changed = app.review_download(options, chosen)
                self.assertEqual(changed["destination"], chosen)
                self.assertGreater(changed["free_bytes"], 0)
                with self.assertRaisesRegex(ValueError, "details changed"):
                    app.start({**body, "download_dir": chosen, "confirmation": original["confirmation"]})
                self.assertFalse(Path(chosen).exists())
                with patch.object(app, "launch") as launcher:
                    app.start(body)
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model)
                # Simulate the fetcher's completion signal without a network transfer.
                download = Dashboard(opts)
                proof = download.review_download(download.launch_options(body), chosen)["confirmation"]
                finished = threading.Event()
                with patch.object(download, "launch", side_effect=lambda *_: finished.wait(5)) as launcher:
                    download.start({**body, "download_dir": chosen, "confirmation": proof})
                    self.assertEqual(download.stage, "downloading")
                    self.assertTrue(download.download_pending())
                    self.assertTrue(download.status()["download"]["can_cancel"])
                    closer = threading.Thread(target=download.shutdown)
                    closer.start()
                    try:
                        closer.join(0.1)
                        self.assertTrue(closer.is_alive())
                        self.assertTrue(download.download.gate.is_file())
                        self.assertTrue(download.status()["download"]["cancelling"])
                    finally:
                        finished.set()
                        closer.join(3)
                    self.assertFalse(closer.is_alive())
                    args = launcher.call_args.args[0]
                    self.assertEqual(args[args.index("-ModelDir") + 1], chosen)
                with patch("updates.subprocess.run") as run:
                    app.updates.invoke(root / "unused.ps1", [])
                    env = run.call_args.kwargs["env"]
                    self.assertTrue(Path(env["LOCALAPPDATA"]).is_relative_to(user))
                    self.assertTrue(Path(env["TEMP"]).is_dir())
                    self.assertEqual(Path(env["AMD_COMGR_CACHE_DIR"]), user / "cache/comgr")
                    self.assertEqual(Path(env["PSModuleAnalysisCachePath"]), user / "cache/powershell-module-analysis")
                    self.assertEqual(env.get("USERPROFILE"), os.environ.get("USERPROFILE"))

    def test_download_moves_and_rechecks_the_effective_companions(self):
        with tempfile.TemporaryDirectory() as scratch, patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": ""}):
            root = Path(scratch)
            user, win = root / "user", root / "package"
            a, b = user / "models", root / "store B"
            profile = win / "profiles/vision.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text("# brilliance-fetch: org/base main m.rad\nmodels:\n  vision:\n"
                               "    model: absent/m.rad\n    weight-sidecar: absent/s.rad\n"
                               "    # brilliance-fetch-sidecar: org/side main s.rad\n"
                               "    draft-model: absent/d.rad\n    # brilliance-fetch-draft: org/draft main d.rad\n",
                               encoding="utf-8")
            model = a / "org/base/m.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            drafter = a / "org/draft/d.rad"
            drafter.parent.mkdir(parents=True)
            drafter.touch()
            manifest = drafter.with_name(".hfget-manifest-d.rad")
            manifest.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "vision"}
            with patch("dashboard.WIN", win), patch("dashboard.check_engine_port"), \
                    patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True):
                app = Dashboard(opts)
                options = app.launch_options(body)
                first = app.review_download(options)
                second = app.review_download(options, str(b))
                self.assertEqual([f["kind"] for f in first["files"]], ["sidecar"])
                self.assertEqual([f["kind"] for f in second["files"]], ["draft", "sidecar"])
                self.assertEqual(app.review_download(options, str(a))["confirmation"], first["confirmation"])
                self.assertFalse(b.exists())
                with patch.object(app, "launch") as launch:
                    for change in (lambda: drafter.write_bytes(b"new"), lambda: model.write_bytes(b"new"),
                                   lambda: manifest.unlink()):
                        proof = app.review_download(app.launch_options(body))["confirmation"]
                        change()
                        with self.assertRaisesRegex(ValueError, "details changed"):
                            app.start({**body, "confirmation": proof})
                    launch.assert_not_called()
                manifest.touch()

                # Stand in for serve, leaving only the reviewed files and their manifests.
                def serve(args, **kwargs):
                    env = kwargs.get("env")
                    if "-ProcessId" in args:
                        process.running.return_value = False
                    elif "-Fetch" in args:
                        plan = json.loads(env["BRILLIANCE_DESKTOP_FETCH_PLAN"])
                        calls.append((args, env))
                        for source in plan["files"]:
                            file = Path(plan["destination"]) / source["repo"] / source["file"]
                            file.parent.mkdir(parents=True, exist_ok=True)
                            file.touch()
                            file.with_name(".hfget-manifest-" + file.name).touch()
                        kwargs["stdout"].write(b"123\n")
                    else:
                        calls.append((args, env))
                        kwargs["stdout"].write(b"123\n")
                    return SimpleNamespace(returncode=0)

                for folder in (b, a):
                    with self.subTest(folder=folder), patch("dashboard.subprocess.run", side_effect=serve), \
                            patch("dashboard.EngineProcess") as engine:
                        calls = []
                        process = engine.return_value
                        process.running.return_value = True
                        app = Dashboard(opts)
                        app.catalog.budget = None
                        app.powershell = lambda _, args: args
                        review = app.review_download(app.launch_options(body), str(folder))
                        app.start({**body, "download_dir": str(folder), "confirmation": review["confirmation"]})
                        app.worker.join()
                        args, env = calls[0]
                        self.assertEqual(Path(args[args.index("-Model") + 1]), model)
                        self.assertEqual(Path(env["BRILLIANCE_HF_CACHE"]), folder)
                        self.assertEqual(json.loads(env["BRILLIANCE_DESKTOP_FETCH_PLAN"])["files"], review["files"])
                        app.stop()
                        app.worker.join()
                        self.assertEqual(app.stage, "idle")
                        restarted = Dashboard(opts)
                        restarted.catalog.budget = None
                        restarted.powershell = app.powershell
                        self.assertEqual(restarted.launch_options(body)[3]["missing_companions"], [])
                        self.assertEqual(Path(restarted.serve_environment("other")["BRILLIANCE_HF_CACHE"]), a)
                        restarted.start(body)
                        restarted.worker.join()
                        args, env = calls[1]
                        self.assertNotIn("-Fetch", args)
                        self.assertNotIn("-ModelDir", args)
                        self.assertEqual(Path(env["BRILLIANCE_HF_CACHE"]), folder)
                        self.assertEqual(env["BRILLIANCE_DESKTOP_FETCH_PLAN"], "offline")
                        if folder == b:
                            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "new base")}):
                                self.assertEqual(Dashboard(opts).catalog.store_for("vision"), str(root / "new base"))

    def test_a_missing_looper_adapter_is_reviewed_alone_and_found_by_its_repository(self):
        """plugload-2612: a Looper profile whose model is here and whose adapter is not offers the adapter's
        download alone (serve.ps1 -Model with -Fetch), and an adapter in the model folder needs nothing."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/loop.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                "# brilliance-fetch: org/base main base.rad\nmodels:\n  base:\n    model: C:/brl-no-such-root/hf/org/base/base.rad\n"
                "    tp: 1\n    plugin-options:\n      qwen4exp_fp8:\n        looper-mode: hc-cascade\n"
                "        looper-adapter: C:/brl-no-such-root/hf/ad/apt/a.safetensors\n"
                "        # brilliance-fetch-adapter: ad/apt 0123abc a.safetensors\n", encoding="utf-8")
            model = user / "models/org/base/base.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "loop"}
            env = {"BRILLIANCE_HF_CACHE": "", "RADIANCE_HOME": str(root / "elsewhere"), "RADIANCE_KERNELS": "libref"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, env):
                app = Dashboard(opts)
                options = app.launch_options(body)
                info = options[3]
                self.assertEqual(Path(info["entries"][0]["detected"]), model)
                self.assertEqual([d["file"] for d in info["downloads"]], ["base.rad", "a.safetensors", "a.json"])
                self.assertEqual([d["file"] for d in info["missing_companions"]], ["a.safetensors", "a.json"])
                review = app.review_download(options)
                self.assertTrue(review["companions_only"])
                self.assertIsNone(review["model_gib"])
                self.assertEqual([f["file"] for f in review["files"]], ["a.safetensors", "a.json"])
                with patch.object(app, "launch") as launcher:
                    app.start({**body, "confirmation": review["confirmation"]})
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model.resolve())
                # The app serves its own plugins: a RADIANCE_HOME or RADIANCE_KERNELS left in the
                # environment is not passed to serve.ps1.
                child = app.child_environment()
                self.assertNotIn("RADIANCE_HOME", child)
                self.assertNotIn("RADIANCE_KERNELS", child)
                # The adapter in the model folder, by its repository, with its .json: nothing to offer.
                adapter = user / "models/ad/apt/a.safetensors"
                adapter.parent.mkdir(parents=True)
                adapter.touch()
                self.assertEqual(len(app.launch_options(body)[3]["missing_companions"]), 2)  # no .json yet
                adapter.with_suffix(".json").write_text("{}")
                self.assertEqual(app.launch_options(body)[3]["missing_companions"], [])

    def test_a_missing_template_or_drafter_is_reviewed_alone(self):
        """plugload-2612: a model that is here but whose chat template is not (a profile written for
        D:\\models\\hf) offers the template's download alone; one beside the model needs nothing. A missing
        drafter is offered the same way unless drafting is off, and a complete fetch of it in the store counts."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/tmpl.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                "# brilliance-fetch: org/base main base.rad\nmodels:\n  base:\n    model: C:/brl-no-such-root/hf/org/base/base.rad\n"
                "    tp: 1\n    override-chat-template: C:/brl-no-such-root/hf/org/base/t.jinja\n"
                "    # brilliance-fetch-template: org/base main t.jinja\n"
                "    draft-model: C:/brl-no-such-root/hf/org/eagle/d.rad\n"
                "    # brilliance-fetch-draft: org/eagle main d.rad\n", encoding="utf-8")
            model = user / "models/org/base/base.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "tmpl"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": ""}):
                app = Dashboard(opts)
                options = app.launch_options(body)
                info = options[3]
                self.assertEqual(Path(info["entries"][0]["detected"]), model)
                self.assertNotIn("_companions", info)
                self.assertEqual(sorted(d["file"] for d in info["missing_companions"]), ["d.rad", "t.jinja"])
                review = app.review_download(options)
                self.assertTrue(review["companions_only"])
                self.assertEqual(sorted(f["file"] for f in review["files"]), ["d.rad", "t.jinja"])
                with patch.object(app, "launch") as launcher:
                    app.start({**body, "confirmation": review["confirmation"]})
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model.resolve())
                # With drafting off the drafter is not needed: the template alone.
                off = app.launch_options({**body, "drafting": "off"})
                self.assertEqual([f["file"] for f in app.review_download(off)["files"]], ["t.jinja"])
                # The template beside the model (a fetched repository brings it there): only the drafter.
                (model.parent / "t.jinja").write_text("{{ messages }}")
                self.assertEqual([d["file"] for d in app.launch_options(body)[3]["missing_companions"]], ["d.rad"])
                off = app.launch_options({**body, "drafting": "off"})
                self.assertFalse(app.review_download(off)["companions_only"])
                self.assertEqual(app.review_download(off)["files"], [])  # never re-fetch the local model
                # The drafter in the store without its manifest is not a complete fetch; with it, nothing is missing.
                drafter = user / "models/org/eagle/d.rad"
                drafter.parent.mkdir(parents=True)
                drafter.touch()
                self.assertEqual([d["file"] for d in app.launch_options(body)[3]["missing_companions"]], ["d.rad"])
                (drafter.parent / ".hfget-manifest-d.rad").write_text("{}")
                self.assertEqual(app.launch_options(body)[3]["missing_companions"], [])

    def test_manifest_rejects_license_filename_and_private_build_path(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from package_audit import Report, check_manifest
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "MANIFEST.json"
            manifest = {"brilliance": "0.4.2", "source_commit": "f" * 40, "source_dirty": False,
                        "files": {}, "package": "LICENSE.txt", "build_tree": scratch}
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = Report()
            check_manifest(scratch, report)
            self.assertEqual(len(report.errors), 2)
            del manifest["build_tree"]
            manifest["package"] = "Brilliance-0.4.2-fffffff-win64"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = Report()
            check_manifest(scratch, report)
            self.assertTrue(any("missing or mismatched Brilliance Runtime" in e for e in report.errors))
            import hashlib
            host, rank = "runtime/brt/radiance.exe", "bin/radiance.exe"
            manifest["brilliance_runtime"] = dict(schema=2, mode="integrated", device="brt-hip",
                                                  supervisor=host, rank=rank, source_commit=manifest["source_commit"])
            for rel, data in ((host, b"supervisor"), (rank, b"worker"),
                              ("dashboard/model_plugins.py", b"resolver"), ("libexec/brilliance/native-local.yaml", b"preset")):
                file = Path(scratch) / rel
                file.parent.mkdir(parents=True)
                file.write_bytes(data)
                manifest["files"][rel] = hashlib.sha256(data).hexdigest()
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = Report()
            check_manifest(scratch, report)
            self.assertEqual(report.errors, [])

    def test_only_existing_files_and_folders_pass(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model.rad"
            with self.assertRaisesRegex(ValueError, "existing local .rad file"):
                model_file(str(model))
            model.touch()
            self.assertEqual(model_file(str(model)), model.resolve())
            self.assertEqual(working_folder(str(root)), root.resolve())
            with self.assertRaisesRegex(ValueError, "existing local working folder"):
                working_folder(str(model))

    def test_catalog_list_reads_each_profile_once_and_indexes_local_models(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            profiles = root / "profiles"
            profiles.mkdir()
            one = profiles / "alpha.yaml"
            two = profiles / "beta.yaml"
            one.write_text("# Alpha Model\nmodels:\n  alpha:\n    model: D:/models/hf/o/r/alpha.rad\n    tp: 1\n",
                           encoding="utf-8")
            two.write_text("# Beta Model\nmodels:\n  beta:\n    model: D:/models/hf/o/r/dup.rad\n    tp: 1\n",
                           encoding="utf-8")
            catalog = Catalog(root, root / "user")
            catalog.model_scan = SimpleNamespace(catalog=lambda: [
                {"name": "ALPHA.rad", "path": str(root / "a/ALPHA.rad"), "bytes": 123},
                {"name": "dup.rad", "path": str(root / "a/dup.rad"), "bytes": 456},
                {"name": "dup.rad", "path": str(root / "b/dup.rad"), "bytes": 789},
            ])
            reads = []
            real_read_text = Path.read_text

            def counting_read(self_path, *args, **kwargs):
                if self_path.suffix == ".yaml":
                    reads.append(self_path)
                return real_read_text(self_path, *args, **kwargs)

            with patch.object(Path, "read_text", counting_read):
                listed = catalog.list()["profiles"]
            self.assertEqual(reads.count(one), 1)
            self.assertEqual(reads.count(two), 1)
            by_name = {item["profile"]: item for item in listed}
            self.assertEqual(by_name["alpha"]["entries"][0]["detected"], str(root / "a/ALPHA.rad"))
            self.assertEqual(by_name["alpha"]["entries"][0]["detected_bytes"], 123)
            self.assertIsNone(by_name["beta"]["entries"][0]["detected"])

    def test_status_caches_adapters_once_under_lock(self):
        app = ReadinessTests().dashboard(False)
        app.process = None
        app.stage = "idle"
        adapter = [{"bus": 3, "name": "Radeon fixture", "bytes": 32 << 30, "integrated": False}]
        with patch("dashboard.windows_adapters", return_value=adapter) as detect:
            first = app.status()
            second = app.status()
        self.assertEqual(detect.call_count, 1)
        self.assertEqual(first["adapters"], adapter)
        self.assertEqual(second["adapters"], adapter)


if __name__ == "__main__":
    unittest.main()
