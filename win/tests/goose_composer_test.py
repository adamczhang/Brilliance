"""Stage 8 host checks over the real Dashboard routes and mocked Goose ACP."""

import base64
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from dashboard import Dashboard, Server
from goose_composer import ROUTE
from goose_file_refs import listing, references
from goose_foundation_test import wait_for


COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_composer_fixture.py"))]
RECIPES = "/api/goose/recipes"


class ComposerTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name).resolve()
        self.workspace = self.root / "Selected workspace"
        self.workspace.mkdir()
        self.app = Dashboard(SimpleNamespace(user_dir=self.root, state_dir=self.root, model_dir=[], observe=7,
                                            exe=None, goose=None, port=0, engine_port=7))
        self.app.data.remember("workspaces", str(self.workspace))
        self.chat = self.app.chat
        self.chat.command = self.chat.settings.command = COMMAND
        self.addCleanup(self.chat.shutdown)
        self.server = Server(0, self.app)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def api(self, path, body=None, status=200):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None,
                         {"X-Brilliance-Dashboard": "1", "Content-Type": "application/json"})
            response = conn.getresponse()
            value = json.loads(response.read())
            self.assertEqual(response.status, status, value)
            return value
        finally:
            conn.close()

    def bind(self, record=None, workspace=None):
        self.chat.bind("fixture", "", None, workspace or self.workspace, record, local=False, provider="fixture")
        snapshot = wait_for(self.chat.snapshot, lambda state: state["state"] == "ready")
        self.session = snapshot["session"]
        return snapshot

    def act(self, action, text="", draft=None, status=200, **fields):
        return self.api(ROUTE, {"action": action, "id": draft or secrets.token_hex(16), "session": self.session,
                               "text": text, **fields}, status)

    def hold(self, text="hold"):
        self.act("send", text)
        return wait_for(self.chat.snapshot, lambda state: state["composer"]["run_id"])["composer"]["run_id"]

    def native(self, action, **fields):
        session = self.chat.current
        return session.acp.request("test/" + action, {"sessionId": session.session_id, **fields}, 4)

    def idle(self):
        return wait_for(self.chat.snapshot, lambda state: not state["busy"] and not state["operating"])

    def queue(self, text, draft=None, **fields):
        draft = draft or secrets.token_hex(16)
        self.act("queue", text, draft, **fields)
        return draft

    def save_recipe(self):
        return self.api(RECIPES + "/save", {"fields": {
            "title": "Weekly review", "description": "Review the week", "instructions": "Summarize the fixture.",
        }})["id"]

    def test_discovery_without_registration_and_recipe_guard_both_routes(self):
        with patch.dict(self.app.feature_routes):
            del self.app.feature_routes[("GET", RECIPES + "/shortcuts")]
            found = self.api(ROUTE + "/commands")["commands"]
        self.assertEqual({command["kind"] for command in found}, {"builtin", "recipe", "skill", "prompt"})
        self.assertNotIn("weekly", {command["name"] for command in found})
        self.bind()
        current = self.chat.current
        recipe = self.save_recipe()
        snapshot = self.api(RECIPES + "/entry?" + urlencode({"id": recipe}))
        base = {"id": recipe, "digest": snapshot["digest"]}
        self.assertIn("already in use", self.api(RECIPES + "/shortcut", {**base, "shortcut": "status"}, 400)["error"])
        self.api(RECIPES + "/shortcut", {**base, "shortcut": "weekly"})
        commands = self.api(ROUTE + "/commands?" + urlencode({"session": self.session}))["commands"]
        self.assertEqual(next(item for item in commands if item["name"] == "weekly")["recipe_id"], recipe)
        self.assertEqual(next(item for item in commands if item["name"] == "status")["kind"], "builtin")
        review = self.act("send", "  /WEEKLY report=Friday  ")["recipe"]
        self.assertEqual(review["recipe_id"], recipe)
        self.assertEqual(review["arguments"], "report=Friday")
        typed_native = self.api("/api/chat/prompt", {"session": self.session, "text": "/Daily"}, 202)["recipe"]
        self.assertEqual(typed_native["source_path"], "C:/fixture/daily.yaml")
        self.assertIsNone(self.native("last")["prompt"])
        self.assertEqual(current.messages, [])
        self.api(RECIPES + "/shortcut", {**base, "shortcut": "", "previous": "weekly"})
        self.assertIn("no longer available", self.act("send", "/weekly", recipe_name="weekly", status=400)["error"])
        self.act("send", "/prompts")
        self.assertEqual(self.idle()["messages"][-1]["text"], "Fixture response")

    def test_fifo_edit_reorder_remove_deduplicate_and_recheck(self):
        self.bind()
        self.hold()
        first = self.queue("first")
        second = self.queue("second")
        discarded = self.queue("remove")
        self.queue("duplicate request", first)
        self.act("begin-edit", draft=second)
        self.act("edit", "second revised", second)
        self.act("move", draft=second, direction=-1)
        self.act("remove", draft=discarded)
        self.assertEqual([item["id"] for item in self.chat.snapshot()["composer"]["queue"]], [second, first])
        self.native("release")
        done = wait_for(self.chat.snapshot, lambda state: not state["busy"] and not state["composer"]["queue"])
        self.assertEqual([row["text"] for row in done["messages"] if row["role"] == "user"],
                         ["hold", "second revised", "first"])
        self.hold()
        encoded = base64.b64encode(b"separate attachment").decode()
        guarded = self.queue("keep attached", attachments=[{"name": "source.txt", "mimeType": "text/plain", "data": encoded}])
        with self.chat.lock:
            self.chat.current.accepts_text_files = False
        self.native("release")
        paused = wait_for(self.chat.snapshot, lambda state: bool(state["composer"]["paused"]))["composer"]
        self.assertIn("cannot accept text", paused["paused"])
        self.assertEqual(paused["queue"][0]["id"], guarded)

    def test_terminal_cancel_error_switch_and_quit_hold_drafts(self):
        self.bind()
        self.hold()
        kept = self.queue("keep in originating chat")
        origin = self.session
        cleanup_entered = threading.Event()
        release_cleanup = threading.Event()
        delete_native = self.chat.delete_native

        def hold_cleanup(locator):
            cleanup_entered.set()
            release_cleanup.wait(6)
            delete_native(locator)

        with patch.object(self.chat, "delete_native", hold_cleanup):
            try:
                self.api("/api/chat/cancel", {"session": origin}, 202)
                reopened = wait_for(self.chat.snapshot, lambda state: state["state"] == "ready" and not state["busy"])
                self.assertEqual(reopened["composer"]["queue"][0]["id"], kept)
                self.assertTrue(reopened["composer"]["paused"])
                other = self.bind()
                self.assertFalse(other["composer"]["queue"])
                self.assertTrue(cleanup_entered.wait(3))
                self.api("/api/chat/resume", {"id": origin}, 202)
                self.assertEqual(self.api("/api/chat")["state"], "starting")
                self.assertFalse(self.chat.current.opening.wait(.15))
            finally:
                release_cleanup.set()
            reopened = wait_for(self.chat.snapshot, lambda state: state["state"] == "ready")
        self.session = reopened["session"]
        self.assertEqual(self.session, origin)
        self.assertEqual(reopened["composer"]["queue"][0]["id"], kept)
        self.act("resume", draft=kept)
        self.assertFalse(self.idle()["composer"]["queue"])
        self.hold()
        pending = self.queue("hold on failure")
        self.native("release", reason="error")
        failed = wait_for(self.chat.snapshot, lambda state: state["state"] == "ready" and not state["busy"])
        self.assertTrue(failed["composer"]["paused"])
        self.assertEqual(failed["composer"]["queue"][0]["id"], pending)
        self.chat.shutdown()
        self.assertEqual(self.chat.composer.states, {})

    def test_active_edit_and_queued_recipe_pause_before_dispatch(self):
        self.bind()
        self.hold()
        queued = self.queue("/daily report=weekly")
        self.act("begin-edit", draft=queued)
        self.native("release")
        self.assertIn("editing", self.idle()["composer"]["paused"])
        self.act("edit", "/daily report=monthly", queued)
        recipe = self.act("resume", draft=queued)["recipe"]
        self.assertEqual(recipe["draft_id"], queued)
        self.assertEqual(recipe["arguments"], "report=monthly")
        self.assertEqual(self.native("last")["prompt"][0]["text"], "hold")
        self.chat.composer.consume_recipe_draft(self.session, queued)
        self.assertFalse(self.chat.snapshot()["composer"]["queue"])
        self.hold()
        automatic = self.queue("/daily")
        self.native("release")
        state = wait_for(self.chat.snapshot, lambda snapshot: "recipe shortcut" in snapshot["composer"]["paused"])
        self.assertEqual(state["composer"]["queue"][0]["id"], automatic)
        self.assertEqual(self.native("last")["prompt"][0]["text"], "hold")

    def test_steer_accept_apply_fail_and_race(self):
        self.bind()
        run = self.hold("hold-late")
        submitted = secrets.token_hex(16)
        self.act("steer", "change direction", submitted, run_id=run)
        self.act("steer", "change direction", submitted, run_id=run)
        receipts = self.chat.snapshot()["composer"]["steers"]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["status"], "accepted")
        self.native("apply")
        self.assertEqual(self.chat.snapshot()["composer"]["steers"][0]["status"], "applied")
        self.assertEqual(self.chat.snapshot()["messages"][-1]["anchor"]["message_id"], receipts[0]["message_id"])
        self.native("release")
        self.idle()
        run = self.hold("hold-early")
        self.act("steer", "fast correction", run_id=run)
        self.assertEqual(self.chat.snapshot()["composer"]["steers"][-1]["status"], "applied")
        self.native("release")
        self.idle()
        run = self.hold("hold-unapplied")
        self.act("steer", "restore this", run_id=run)
        self.native("release")
        state = self.idle()["composer"]
        self.assertEqual(state["steers"][-1]["status"], "failed")
        self.assertEqual(state["queue"][0]["text"], "restore this")
        run = self.hold("hold-race")
        self.assertIn("choose Queue or Send", self.act("steer", "not dispatched", run_id=run, status=400)["error"])
        self.idle()
        self.assertNotIn("not dispatched", [item["text"] for item in self.chat.snapshot()["messages"]])
        self.assertIn("choose Queue or Send", self.act("steer", "old run", run_id=run, status=400)["error"])

    def test_steer_a_queued_draft_and_restore_it_in_order_if_unapplied(self):
        self.bind()
        run = self.hold("hold-late")
        first = self.queue("draft before correction")
        correction = self.queue("queued correction")
        self.act("steer", draft=correction, run_id=run)
        state = self.chat.snapshot()["composer"]
        self.assertEqual([row["id"] for row in state["queue"]], [first])
        self.assertEqual(state["steers"][-1]["status"], "accepted")
        self.native("apply")
        snapshot = self.chat.snapshot()
        self.assertEqual(snapshot["composer"]["steers"][-1]["status"], "applied")
        self.assertEqual(snapshot["messages"][-1]["text"], "queued correction")
        self.act("remove", draft=first)
        self.native("release")
        self.idle()

        run = self.hold("hold-unapplied")
        first = self.queue("keep first")
        correction = self.queue("restore here")
        last = self.queue("keep last")
        self.act("steer", draft=correction, run_id=run)
        self.native("release")
        state = self.idle()["composer"]
        self.assertEqual([row["id"] for row in state["queue"]], [first, correction, last])
        self.assertEqual(state["steers"][-1]["status"], "failed")
        self.assertTrue(state["paused"])

    def test_file_references_metadata_windows_paths_and_revalidation(self):
        self.bind()
        folder = self.workspace / "Project notes"
        folder.mkdir()
        file = folder / "résumé with spaces.md"
        file.write_text("private file contents marker", encoding="utf-8")
        ref = "Project notes/résumé with spaces.md"
        result = self.api(ROUTE + "/files?" + urlencode({"session": self.session, "q": "Project notes/ré"}))
        self.assertEqual(result["files"], [{"path": ref, "directory": False}])
        self.assertNotIn("contents marker", json.dumps(result))
        self.act("send", "Review", references=[ref.replace("/", "\\")])
        state = self.idle()
        user = state["messages"][0]
        self.assertEqual(user["file_refs"], [ref])
        self.assertIn(ref, self.native("last")["prompt"][0]["text"])
        self.assertNotIn("contents marker", self.native("last")["prompt"][0]["text"])
        self.assertEqual(len(self.native("last")["prompt"]), 1)
        self.hold()
        queued = self.queue("later reference", references=[ref])
        file.unlink()
        self.native("release")
        state = wait_for(self.chat.snapshot, lambda state: bool(state["composer"]["paused"]))
        self.assertEqual(state["composer"]["queue"][0]["id"], queued)
        self.assertIn("unavailable", state["composer"]["paused"])

    def test_listing_limits_and_junction_escape(self):
        other = self.root / "other"
        other.mkdir()
        (other / "confidential.txt").touch()
        link = self.workspace / "outside"
        if os.name == "nt":
            result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(other)], capture_output=True,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            link.symlink_to(other, target_is_directory=True)
        for path in ("outside/confidential.txt", "../other/confidential.txt", "C:/file", r"\\server\file",
                     "NUL.txt", "story.txt:stream", "/absolute", "invalid./file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                references(self.workspace, [path])
        with self.assertRaises(ValueError):
            listing(self.workspace, "outside/")
        self.assertFalse(listing(self.workspace, "")["files"])
        for index in range(75):
            (self.workspace / f"item-{index:02d}").touch()
        self.assertEqual(len(listing(self.workspace, "item-")["files"]), 60)
        with patch("goose_file_refs.MAX_SCANNED", 5):
            bounded = listing(self.workspace, "item-")
            self.assertTrue(bounded["truncated"])
            self.assertLessEqual(len(bounded["files"]), 5)
        with patch("goose_file_refs.MAX_SCANNED", 0):
            self.assertEqual(listing(self.workspace, "item-74")["files"], [{"path": "item-74", "directory": False}])

    @unittest.skipUnless(os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME"), "Headless Chromium executable not supplied")
    def test_dashboard_keyboard_shortcuts_queue_and_steer_in_both_themes(self):
        self.bind()
        # Exercise the facade's legacy `chat` mode and persisted inverse naming flag.
        self.chat.settings.prepare()
        config = self.chat.settings.config
        settings = json.loads(config.read_text(encoding="utf-8"))
        settings["GOOSE_MODE"] = "chat"
        config.write_text(json.dumps(settings), encoding="utf-8")
        (self.workspace / "résumé notes.txt").touch()
        recipe = self.save_recipe()

        def fixture_action(_, body):
            action = body["action"]
            if action in ("apply", "release"):
                self.native(action)
            if action == "diagnostics":
                with self.chat.lock:
                    self.chat.current.context = 4096
                    self.chat.current.record_metrics({"prompt": 15, "completion": 3, "decode": 21.5})
            return {"ok": True}

        self.app.register_feature_route("POST", "/api/goose/composer-test", fixture_action)
        script = Path(__file__).with_name("goose_composer_browser_test.mjs")
        call = subprocess.run(["node", str(script), os.environ["BRILLIANCE_COMPOSER_TEST_CHROME"],
                               f"http://127.0.0.1:{self.server.server_port}/", str(self.root / "browser"), recipe],
                              capture_output=True, text=True, encoding="utf-8", timeout=100,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        saved = json.loads(config.read_text(encoding="utf-8"))
        self.assertEqual(saved["GOOSE_MODE"], "smart_approve")
        self.assertIs(saved["GOOSE_DISABLE_SESSION_NAMING"], False)


if __name__ == "__main__":
    unittest.main()
