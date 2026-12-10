"""Stage 5 regression checks using mocked ACP, stdio MCP and HTTP MCP."""

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from goose_foundation_test import COMMAND, wait_for
from goose_chat import GooseChat
from goose_extensions import validate_extension
from history import History


MCP_RESPONSE = {"jsonrpc": "2.0", "id": 1, "result": {
    "protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
    "serverInfo": {"name": "mock", "version": "1"},
}}


class MockMcp(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.methods.append(request["method"])
        data = json.dumps(MCP_RESPONSE).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cli = None
        self.chat = GooseChat(COMMAND, self.root / "goose", "http://127.0.0.1:1", History(self.root),
                              full_cli=lambda: self.cli)
        self.addCleanup(self.chat.shutdown)
        self.settings = self.chat.settings

    def settings_update(self, action, **params):
        self.settings.update({"action": action, **params}, None)

    def snapshot(self):
        return self.settings.snapshot("", None)["extensions"]

    def begin(self, record=None):
        self.chat.bind("fixture-model", "", 4096, record=record)
        return wait_for(self.chat.snapshot, lambda snapshot: snapshot["state"] == "ready")["session"]

    def add(self, session, key):
        row = next(row for row in self.chat.extension_action(session)["available"] if row["key"] == key)
        return self.chat.extension_action(session, {"action": "add", "key": key, "consent": row["consent"]})

    def test_catalog_defaults_live_and_reopen(self):
        cards = {row["id"]: row for row in self.snapshot()["catalog"]}
        self.assertTrue(cards["todo"]["available"])
        self.assertFalse(cards["memory"]["available"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.settings_update("extension-install", key="memory")
        self.cli = self.root / "mock package" / "tools" / "goose" / "goose.exe"
        self.settings_update("extension-install", key="memory")
        memory = next(row for row in self.snapshot()["extensions"] if row["key"] == "memory")
        self.assertFalse(memory["enabled"])
        self.assertEqual(memory["args"], ["mcp", "memory"])
        self.assertEqual(memory["command"], str(self.cli))
        session = self.begin()
        self.assertNotIn("memory", [row["key"] for row in self.chat.extension_action(session)["active"]])
        active = self.add(session, "memory")["active"]
        self.assertTrue(next(row["loaded"] for row in active if row["key"] == "memory"))
        self.assertIn("memory__fixture-tool", self.chat.current.extension_tools)
        self.assertIn("fixture-command", [row["name"] for row in self.chat.snapshot()["projection"]["commands"]])
        native = self.chat.current.session_id
        self.chat.action({"session": session, "text": "fixture"}, "prompt")
        wait_for(self.chat.snapshot, lambda snapshot: not snapshot["busy"])
        saved = self.chat.saved(session)
        self.chat.shutdown()
        self.assertEqual(self.begin(saved), session)
        self.assertEqual(self.chat.current.session_id, native)
        self.assertIn("memory", [row["key"] for row in self.chat.extension_action(session)["active"]])
        self.chat.extension_action(session, {"action": "remove", "key": "memory"})
        self.assertNotIn("memory", [row["key"] for row in self.chat.extension_action(session)["active"]])
        self.settings_update("extension", key="memory", enabled=True)
        new_chat = self.begin()
        self.assertNotEqual(new_chat, session)
        self.assertIn("memory", [row["key"] for row in self.chat.extension_action(new_chat)["active"]])
        self.settings_update("extension", key="memory", enabled=False)
        self.assertIn("memory", [row["key"] for row in self.chat.extension_action(new_chat)["active"]])

    def test_stdio_args_validation_and_activation(self):
        argument = 'hello "quoted" 世界'
        script = ("import json,sys; request=json.loads(sys.stdin.readline()); "
                  "assert request['method']=='initialize'; "
                  f"assert sys.argv[1:]=={[argument, '0', '']!r}; "
                  f"print(json.dumps({MCP_RESPONSE!r}))")
        body = {"name": "stdio-fixture", "transport": "stdio", "timeout": 25, "command": sys.executable,
                "args": ["-c", script, argument, "0", ""], "env": []}
        for invalid in ({"transport": "sse"}, {"timeout": True}, {"timeout": 0}, {"command": '"app.exe"'},
                        {"env": [{"name": "DUP"}, {"name": "dup"}]}):
            with self.assertRaises(ValueError):
                validate_extension({**body, **invalid})
        self.settings_update("extension-save", **body)
        session = self.begin()
        self.assertTrue(any(row["key"] == "stdio-fixture" and row["loaded"]
                            for row in self.add(session, "stdio-fixture")["active"]))

    def test_http_headers_are_write_only_and_legacy_fields_survive(self):
        mcp = ThreadingHTTPServer(("127.0.0.1", 0), MockMcp)
        self.addCleanup(mcp.server_close)
        try:
            mcp.methods = []
            worker = threading.Thread(target=mcp.serve_forever, daemon=True)
            worker.start()
            endpoint = f"http://127.0.0.1:{mcp.server_port}/mcp"
            body = {"transport": "http", "name": "http-fixture", "endpoint": endpoint, "timeout": 15,
                    "headers": [{"name": "Authorization", "value": "fixture-private-value"}]}
            self.settings_update("extension-save", **body)
            config = json.loads(self.settings.config.read_bytes())
            self.assertNotIn("fixture-private-value", str(config))
            original = config["extensions"]["http-fixture"]["headers"]
            self.assertRegex(original["Authorization"], r"^\$\{BRL_MCP_HEADER_[0-9A-F]+\}$")
            config["extensions"]["http-fixture"]["unknown_field"] = {"keep": True}
            self.settings.config.write_text(json.dumps(config), encoding="utf-8")
            self.settings_update("extension-save", **{**body, "key": "http-fixture", "timeout": 21,
                                                       "headers": [{"name": "Authorization"}]})
            self.settings_update("extension", key="http-fixture", enabled=False)
            saved = json.loads(self.settings.config.read_bytes())["extensions"]["http-fixture"]
            self.assertEqual(saved["unknown_field"], {"keep": True})
            self.assertEqual(saved["headers"], original)
            self.assertNotIn("BRL_MCP_HEADER", json.dumps(self.snapshot()))
            session = self.begin()
            self.assertTrue(any(row["key"] == "http-fixture" for row in self.add(session, "http-fixture")["active"]))
            self.assertEqual(mcp.methods, ["initialize"])
            self.assertNotIn("fixture-private-value", json.dumps(self.chat.extension_action(session)))
        finally:
            mcp.shutdown()
            worker.join()

    def test_failed_activation_stale_consent_and_prompt_exclusion(self):
        body = {"transport": "http", "name": "failed-fixture", "endpoint": "https://example.invalid/mcp",
                "timeout": 15, "headers": []}
        self.settings_update("extension-save", **body)
        session = self.begin()
        available = self.chat.extension_action(session)["available"]
        consent = next(row["consent"] for row in available if row["key"] == "failed-fixture")
        self.settings_update("extension-save", **{**body, "key": "failed-fixture", "timeout": 25})
        with self.assertRaisesRegex(ValueError, "setup changed"):
            self.chat.extension_action(session, {"action": "add", "key": "failed-fixture", "consent": consent})
        with self.assertRaisesRegex(ValueError, "could not complete") as exc:
            self.add(session, "failed-fixture")
        self.assertNotIn("fixture-private-value", str(exc.exception))
        self.assertNotIn("failed-fixture", [row["key"] for row in self.chat.extension_action(session)["active"]])
        self.chat.action({"session": session, "text": "permission"}, "prompt")
        wait_for(self.chat.snapshot, lambda snapshot: snapshot["busy"] and bool(snapshot["tools"]))
        with self.assertRaisesRegex(ValueError, "ready"):
            self.chat.extension_action(session)
        self.chat.action({"session": session}, "cancel")

    def test_provider_template_overlay_rebind_and_delete(self):
        service = self.settings.custom_providers
        with self.settings.client() as acp:
            self.assertEqual(service.catalog(acp)[0]["id"], "fixture-template")
            template = service.template(acp, "fixture-template")
        self.assertFalse(template["models"][0]["vision"])
        body = {"name": "Fixture", "engine": "openai", "endpoint": "http://127.0.0.1:9012/v1",
                "requires_auth": True, "api_key": "mock-key-never-persisted", "models": [
                    {"id": "image-model", "vision": True}, {"id": "text-model", "vision": False},
                ]}
        self.settings_update("custom-provider-save", **body)
        provider = "custom_fixture"
        self.assertTrue(service.model_vision(provider, "image-model"))
        self.assertFalse(service.model_vision(provider, "text-model"))
        with self.settings.client() as acp:
            public = service.public(acp, provider)
        self.assertTrue(public["key_set"])
        self.assertNotIn(body["api_key"], json.dumps(public))
        session = self.begin()
        native = self.chat.current.session_id
        overlay = self.chat.stores.store(session) / "config/custom_providers/custom_fixture.json"
        self.assertTrue(json.loads(overlay.read_bytes())["models"][0]["supports_vision"])
        self.assertNotIn(body["api_key"], overlay.read_text())
        self.settings_update("custom-provider-save", **{**body, "id": provider, "api_key": "",
                                                         "endpoint": "http://127.0.0.1:9013/v1"})
        self.chat.idle(lambda active: active.refresh_provider_registry(), chat_id=session)
        self.assertEqual(self.chat.current.session_id, native)
        self.assertEqual(json.loads(overlay.read_bytes())["base_url"], "http://127.0.0.1:9013/v1")
        self.settings_update("custom-provider-remove", id=provider)
        self.chat.idle(lambda active: active.refresh_provider_registry(), chat_id=session)
        self.assertEqual(self.chat.current.session_id, native)
        self.assertFalse(overlay.exists())


if __name__ == "__main__":
    unittest.main()
