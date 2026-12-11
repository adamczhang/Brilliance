"""Dashboard readiness and Goose context recovery, with no engine or Goose executable."""

import base64
import sys
import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from attachments import MAX_ATTACHMENT_BYTES, data_url, media_urls
from catalog import Catalog
from dashboard import (WELCOME_DOCUMENTS, CompletionMetrics, Dashboard, Server, client_api_key,
                       desktop_control, model_file, user_dir, welcome_document, working_folder)
from goose_chat import GooseChat, GooseError, Session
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
                    with self.assertRaisesRegex(ValueError, "no longer served"):
                        app.chat_session("tiny")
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
            "/admin/fleet": {"models": [{"id": "tiny", "cards": [0], "vram_bytes_by_card": {"0": 14 << 30}}],
                             "cards": [card]},
        }
        app.read_engine = Mock(side_effect=lambda route, _key: responses[route])
        active = app.status()["active"]
        self.assertEqual((active["profile"], active["title"], active["chat_model"]),
                         ("tiny-1card", "Tiny Chat", "tiny"))
        self.assertEqual((active["devices"], active["model_vram"]), ([card], {"0": 14 << 30}))
        self.assertNotIn(app.key, repr(active))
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
        self.assertEqual(app.status()["attachment_models"], {"vision": ["image", "video"], "text": [],
                                                             "generator": [], "unknown": []})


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
                              "theme": "dark", "model_scan": {}})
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

    def test_real_launch_options_reach_one_private_plan_command(self):
        result = self.run_with_fixture(self.launcher)
        self.assertEqual(result["ranks"], [self.rank])
        self.assertEqual(result["generation"], 0)
        self.assertFalse(self.app.estimating)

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
                ({"buses": "3,9"}, "explicitly"),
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
        with self.assertRaisesRegex(ValueError, "estimation to finish"):
            self.app.queue_benchmark({})
        with self.assertRaisesRegex(ValueError, "estimation to finish"):
            self.app.start({"profile": "tiny"})
        self.app.benchmarks.enqueue.assert_not_called()
        process.poll.return_value = 124
        with self.app.lock:
            self.assertFalse(self.app.estimate_running())


class LocalPathTests(unittest.TestCase):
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
            self.assertEqual(catalog.recommendations(), {"minicpm5-2b-1card": first})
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


if __name__ == "__main__":
    unittest.main()
