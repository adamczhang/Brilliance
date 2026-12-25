"""Headless Sandbox checks with an isolated ACP provider and temporary workspace."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dashboard"))
from dashboard import Dashboard, Server
from goose_foundation_test import wait_for


class ExtraChat(unittest.TestCase):
    def setUp(self):
        self.chrome = os.environ.get("BRILLIANCE_COMPOSER_TEST_CHROME")
        if not self.chrome or not Path(self.chrome).is_file():
            self.fail("Set BRILLIANCE_COMPOSER_TEST_CHROME to the headless Chromium executable.")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.workspace = self.root / "Selected workspace"
        self.workspace.mkdir()
        (self.workspace / "Second folder").mkdir()
        (self.workspace / "note.txt").write_text("Only a local fixture attachment.", encoding="utf-8")
        (self.root / "downloads").mkdir()
        command = [sys.executable, "-B", "-u", str(HERE / "extra_chat_acp_fixture.py")]
        for guard in (patch("dashboard.goose_command", return_value=command),
                      patch("dashboard.GooseCli.find", return_value=None),
                      patch("dashboard.windows_adapters", return_value=[]),
                      patch("goose_settings.GooseKeyring", side_effect=AssertionError("No keyring")),
                      patch("dashboard.Dashboard.read_engine", side_effect=AssertionError("No engine"))):
            guard.start()
            self.addCleanup(guard.stop)
        app = Dashboard(SimpleNamespace(user_dir=self.root, state_dir=self.root, model_dir=[],
                                        observe=None, exe=None, goose=None, port=0, engine_port=7))
        self.app = app
        self.addCleanup(app.chat.shutdown)
        app.data.set_discover_hidden(True)
        app.catalog.configured_dirs = (str(self.workspace),)
        app.catalog_view = lambda: dict(profiles=[], local_models=[], roots=[str(self.workspace)], drives=[],
                                        default_profile=None, native_profile=None, load_settings={},
                                        download_root=str(self.root / "downloads"))
        app.data.remember("workspaces", str(self.workspace))
        app.chat.bind("fixture", "", None, self.workspace, local=False, provider="fixture")
        wait_for(app.chat.snapshot, lambda data: data["state"] == "ready")
        self.server = Server(0, app)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def browser(self, scenario):
        result = subprocess.run(
            ["node", str(HERE / "extra_chat_browser_test.mjs"), self.chrome,
             f"http://127.0.0.1:{self.server.server_port}/", str(self.root / "profile"),
             scenario, str(self.workspace), str(self.root / "downloads")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(result.stdout, end="", flush=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("COMPLETE " + scenario, result.stdout)

    def test_workspace(self):
        self.browser("workspace")
        self.assertEqual(self.app.data.read()["workspaces"]["selected"], str(self.workspace / "Second folder"))

    def test_composer(self):
        self.browser("composer")
        user = self.app.chat.snapshot()["messages"][0]
        self.assertEqual(user["attachments"][0]["name"], "note.txt")
        session = self.app.chat.current
        database = self.app.chat.stores.store(session.store_id) / "data" / "sessions" / "sessions.db"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            stored = db.execute("SELECT conversation FROM sessions WHERE id = ?", (session.session_id,)).fetchone()
        resource = json.loads(stored[0])[0]["content"][1]["resource"]
        self.assertEqual(resource["uri"], "attachment:///note.txt")
        self.assertEqual(resource["text"], "Only a local fixture attachment.")

    def test_settings(self):
        self.browser("settings")
        settings = json.loads(self.app.chat.settings.config.read_text(encoding="utf-8"))
        self.assertEqual(settings["GOOSE_MODE"], "smart_approve")
        self.assertIs(settings["GOOSE_DISABLE_SESSION_NAMING"], False)
        self.assertEqual(settings["GOOSE_PROVIDER"], "fixture")
        self.assertEqual(settings["GOOSE_MODEL"], "fixture-next")
        self.assertEqual((self.workspace / ".goosehints").read_text(encoding="utf-8"), "Fixture hint only")

    def test_history(self):
        self.browser("history")

    def test_conversation(self):
        self.browser("conversation")

    def test_recipes(self):
        self.browser("recipes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
