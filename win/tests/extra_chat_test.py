"""Local Desktop HTTP boundary. No engine, µPi executable or external service is started."""

import base64
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dashboard"))
from attachments import MAX_IMAGE_BYTES
from dashboard import Dashboard, Server

CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")
EMPTY = {"messages": [], "running": False, "error": ""}
IMAGE = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="


class ChatApiTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = self.root / "Workspace with spaces"
        self.workspace.mkdir()
        self.app = Dashboard(SimpleNamespace(desktop=True, model_dir=[], exe=None, port=0,
                                             upi=self.root / "missing.exe", user_dir=self.root / "user",
                                             state_dir=self.root / "state", observe=18111, engine_port=18112))
        self.addCleanup(self.app.chat.shutdown)
        self.app.key = "local-fixture-key"
        self.cards = {"data": [
            {"id": "cold", "state": "loading"},
            {"id": "generator", "state": "ready", "capabilities": {"chat": False, "image": True}},
            {"id": "tiny", "object": "model", "owned_by": "radiance", "state": "resident", "max_model_len": 8192,
             "capabilities": {"chat": True, "image": True, "tools": False}},
        ]}
        self.app.read_engine = Mock(return_value=self.cards)
        self.server = self.enterContext(Server(0, self.app))
        # Join outstanding browser requests before the temporary user folder
        # is removed. A preferences request can still hold its Windows lock.
        self.server.daemon_threads = False
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, path="/api/chat", body=None, expected=200, **headers):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request("POST" if body is not None else "GET", path,
                         None if body is None else json.dumps(body),
                         {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1",
                          "Authorization": "Bearer " + self.server.api_token, **headers})
            reply = conn.getresponse()
            payload = reply.read()
            self.assertNotIn(self.app.key.encode(), payload)
            self.assertEqual(reply.status, expected, payload[:300])
            return json.loads(payload)
        finally:
            conn.close()

    def test_only_the_selected_loopback_engine_supplies_model_and_credentials(self):
        self.assertEqual(self.request(), EMPTY)
        with patch.object(self.app.chat, "start") as start:
            self.assertEqual(self.request("/api/chat/send", {"message": "Local µPi"}), EMPTY)
            start.assert_called_once_with(message="Local µPi", base_url="http://127.0.0.1:18111/v1",
                                          api_key=self.app.key, model="tiny", images=[], mode="chat", workspace="",
                                          max_model_len=8192, accepts_images=True)
            self.app.read_engine.assert_called_once_with("/v1/models", self.app.key, 18111)
            start.reset_mock()
            body = {"message": "Describe", "images": [IMAGE], "mode": "agent", "workspace": str(self.workspace)}
            self.request("/api/chat/send", body)
            start.assert_called_once_with(**body, base_url="http://127.0.0.1:18111/v1",
                                          api_key=self.app.key, model="tiny", max_model_len=8192, accepts_images=True)

    def test_invalid_messages_and_cross_origin_requests_never_reach_the_engine(self):
        with patch.object(self.app.chat, "start") as start:
            for field in ("provider", "model", "base_url", "api_key", "session", "tools"):
                with self.subTest(field=field):
                    self.request("/api/chat/send", {"message": "hi", field: "outside"}, 400)
            for body in ({}, {"message": " "}, {"message": 1}, {"message": "a\0b"},
                         {"message": "hi", "mode": "tool"}, {"message": "hi", "workspace": []}):
                self.request("/api/chat/send", body, 400)
            for suffix in ("/send", "/stop", "/reset"):
                self.request("/api/chat" + suffix, {"message": "hi"}, 403, Origin="https://example.invalid")
            self.request(expected=403, **{"X-Brilliance-Dashboard": "0"})
            start.assert_not_called()
            self.app.read_engine.assert_not_called()

    def test_images_need_valid_inline_data_and_explicit_model_support(self):
        with patch.object(self.app.chat, "start") as start:
            for images in ([IMAGE] * 5, ["https://example.invalid/a.gif"], ["file:///a.gif"], [None], IMAGE,
                           [IMAGE.replace("gif", "png")], ["data:image/png;base64,!!!"],
                           ["data:image/png;base64,iVBORw0KGgo="], ["data:image/gif;base64,R0lGODlh"],
                           ["data:image/jpeg;base64,/9j/"], ["data:image/webp;base64,UklGRgAAAABXRUJQ"]):
                with self.subTest(images=images):
                    self.request("/api/chat/send", {"images": images}, 400)
            gif = base64.b64decode(IMAGE.partition(",")[2])
            large = "data:image/gif;base64," + base64.b64encode(gif + bytes(MAX_IMAGE_BYTES // 2)).decode()
            with self.assertRaisesRegex(ValueError, "4 MiB"):
                self.app.send_chat({"images": [large, large]})
            self.app.read_engine.assert_not_called()
            for capabilities in ({"chat": True, "image": False}, None):
                self.cards["data"][-1]["capabilities"] = capabilities
                self.assertIn("image", self.request("/api/chat/send", {"images": [IMAGE]}, 400)["error"])
            start.assert_not_called()
            # A legacy server still accepts text.
            self.cards["data"][-1].pop("max_model_len")
            self.request("/api/chat/send", {"message": "hello"})
            self.assertEqual(start.call_args.kwargs["model"], "tiny")
            self.assertFalse(start.call_args.kwargs["accepts_images"])
            self.assertIsNone(start.call_args.kwargs["max_model_len"])

    def test_stale_send_cannot_restart_chat_after_stop_reset_or_switch(self):
        for action in ("stop", "reset", "switch"):
            def interrupt(*_args):
                if action == "switch":
                    self.app.advance_engine_generation()
                else:
                    self.assertEqual(self.request("/api/chat/" + action, {}), EMPTY)
                return self.cards

            self.app.read_engine.side_effect = interrupt
            with self.subTest(action=action), patch.object(self.app.chat, "start") as start:
                failure = self.request("/api/chat/send", {"message": "late"}, 400)
                self.assertIn("changed", failure["error"])
                start.assert_not_called()

    def test_no_worker_without_bundled_executable(self):
        self.assertIn("µPi", self.request("/api/chat/send", {"message": "hello"}, 400)["error"])
        self.assertEqual(self.request(), EMPTY)

    def test_workspace_preferences_refuse_links_before_resolution(self):
        path = "/api/preferences/workspace"
        original = self.request(path, {"path": str(self.workspace)})["workspaces"]
        self.assertEqual(original["selected"], str(self.workspace))
        link = self.root / "junction"
        child = link / "child"
        child.mkdir(parents=True)
        lstat = Path.lstat

        def reparse_info(folder):
            if folder == link:
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return lstat(folder)

        # Simulate a junction without creating one or following any real link.
        with patch.object(Path, "lstat", reparse_info):
            for folder in (link, child):
                self.assertIn("Links", self.request(path, {"path": str(folder)}, 400)["error"])
        self.assertEqual(self.app.data.read()["workspaces"], original)
        self.assertEqual(self.request(path, {"path": ""})["workspaces"]["selected"], "")

    def test_verified_models_are_bound_to_the_selected_installation(self):
        path = "/api/verified-models"
        empty = {"schema": 1, "models": []}
        self.app.engine_root = None
        self.assertEqual(self.request(path), empty)
        self.app.engine_root = self.root
        self.assertEqual(self.request(path), empty)
        registry = self.root / "libexec/brilliance/verified-models.json"
        registry.parent.mkdir(parents=True)
        registry.write_bytes((HERE.parent / "libexec/verified-models.json").read_bytes())
        source = json.loads(registry.read_bytes())["models"]
        rows = self.request(path)["models"]
        self.assertTrue(rows)
        self.assertEqual([(m["repo"], m["file"], m["revision"]) for m in rows],
                         [(m["repo"], m["file"], m["revision"]) for m in source])
        self.assertTrue(all(m["download_profile"] is None for m in rows), "no profiles installed")
        registry.write_bytes(b"{")
        self.assertEqual(self.request(path), empty)
        self.app.read_engine.assert_not_called()

    @unittest.skipUnless(CHROME, "Headless Chromium executable not supplied")
    def test_composer(self):
        # Exercise the real renderer, HTTP handlers and image validation without launching a worker.
        state = dict(EMPTY)

        def start(**options):
            prompt = options["message"]
            user = {"role": "user", "content": prompt}
            if options.get("images"):
                user["image_count"] = len(options["images"])
            reply = ("Local <b>answer</b>" if prompt == "Describe this" else
                     "**Bold** and *italic* and `code` and [external](https://example.invalid)\n\n"
                     "```python\nprint(1)\n```\n\n> quoted\n\n---\n\n| a | b |\n| --- | --- |\n| 1 | 2 |")
            state.update(messages=[user, {"role": "assistant", "content": reply}], running=True,
                         scope=dict(mode=options.get("mode", "chat"), workspace=options.get("workspace", "")))

        self.app.chat = Mock()
        self.app.chat.start.side_effect = start
        self.app.chat.snapshot.side_effect = state.copy
        self.app.chat.stop.side_effect = lambda: state.update(running=False)
        def reset():
            state.clear()
            state.update(EMPTY)

        self.app.chat.reset.side_effect = reset
        self.app.cached_adapters = Mock(return_value=[])
        self.app.read_engine.side_effect = lambda path, *_: self.cards if path == "/v1/models" else None
        result = subprocess.run(
            ["node", str(HERE / "extra_chat_browser_test.mjs"), CHROME,
             f"http://127.0.0.1:{self.server.server_port}/", str(self.root / "profile"), str(self.workspace)],
            input=self.server.api_token, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", timeout=90,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("COMPLETE composer", result.stdout)
        calls = self.app.chat.start.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual((calls[0].kwargs["message"], calls[0].kwargs["mode"]), ("Describe this", "chat"))
        self.assertEqual(len(calls[0].kwargs["images"]), 1)
        self.assertTrue(calls[0].kwargs["images"][0].startswith("data:image/png;base64,"))
        self.assertEqual((calls[1].kwargs["message"], calls[1].kwargs["mode"]), ("Format this", "chat"))
        self.assertEqual((calls[2].kwargs["workspace"], calls[2].kwargs["mode"]), (str(self.workspace), "agent"))
        self.assertEqual(calls[2].kwargs["images"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
