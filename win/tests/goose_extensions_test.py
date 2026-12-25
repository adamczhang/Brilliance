"""Stage 5 regression checks using mocked ACP, stdio MCP and HTTP MCP."""

import json
import sqlite3
from contextlib import closing
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from goose_foundation_test import COMMAND, wait_for
from goose_chat import GooseChat
from goose_extensions import CATALOG, GooseExtensions, validate_extension
from goose_recipe_runs import reviewed_extensions
from goose_schedules import unattended_extensions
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
        self.chat = GooseChat(COMMAND, self.root / "goose", "http://127.0.0.1:1", History(self.root))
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
        self.assertTrue(cards["memory"]["available"])
        self.assertTrue(cards["tutorial"]["available"])
        self.settings_update("extension-install", key="memory")
        memory = next(row for row in self.snapshot()["extensions"] if row["key"] == "memory")
        self.assertFalse(memory["enabled"])
        self.assertEqual(memory["args"][-2], "memory")
        self.assertEqual(memory["command"], sys.executable)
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

    def test_reviewed_recipe_uses_native_tools_but_schedules_stay_restricted(self):
        for key in ("memory", "tutorial"):
            recipe = {"extensions": [{"type": "builtin", "name": key}]}
            wire, names = reviewed_extensions(recipe, self.settings)
            self.assertEqual(names, {key})
            server = wire[0]["server"]
            self.assertEqual(server["command"], sys.executable)
            self.assertEqual(server["args"], self.settings.extensions.native_command(key)["args"])
            self.assertTrue(wire[0]["bundled"])
            with self.assertRaisesRegex(ValueError, "Todo"):
                unattended_extensions(recipe)

    def test_rebind_history_is_scoped_and_idempotent(self):
        extensions = self.settings.extensions
        path = self.root / "data/sessions/sessions.db"
        path.parent.mkdir(parents=True)
        saved = dict(type="stdio", name="memory", bundled=True, timeout=17,
                     cmd=str(self.root / "old/goose.exe"), args=["mcp", "memory"])
        custom = {**saved, "bundled": False}
        payload = {"enabled_extensions.v0": {"extensions": [saved, custom]}, "unrelated": {"keep": 1}}
        original = json.dumps(payload)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE sessions(id TEXT PRIMARY KEY,extension_data TEXT,description TEXT)")
            db.executemany("INSERT INTO sessions VALUES(?,?,?)",
                           [(key, original, "Keep") for key in ("a", "b")])
        for _ in range(2):
            extensions.migrate_session(self.root, "a")
        with closing(sqlite3.connect(path)) as db:
            first, second = db.execute("SELECT * FROM sessions ORDER BY id").fetchall()
        self.assertEqual(second, ("b", original, "Keep"))
        saved.update(extensions.native_command("memory"))
        self.assertEqual(first[2], "Keep")
        self.assertEqual(json.loads(first[1]), payload)

    def test_rebind_only_bundled_extensions_and_keep_enablement(self):
        self.settings.prepare()
        raw = json.loads(self.settings.config.read_bytes())
        extensions = raw["extensions"]
        for key in ("memory", "tutorial", "custom"):
            extensions[key] = dict(type="stdio", name=key, args=["mcp", key],
                                   cmd=str(self.root / "old/goose.exe"), enabled=key == "memory",
                                   bundled=key != "custom", timeout=25)
        self.settings.config.write_text(json.dumps(raw), encoding="utf8")
        self.settings.prepare_for_chat()
        updated = json.loads(self.settings.config.read_bytes())["extensions"]
        for key in ("memory", "tutorial"):
            self.assertEqual(updated[key], {**extensions[key], **self.settings.extensions.native_command(key)})
        self.assertEqual(updated["custom"], extensions["custom"])
        updated["memory"]["args"][3] = str(self.root / "old/goose_native_mcp.py")
        updated["tutorial"]["bundled"] = False
        updated["tutorial"]["args"] = ["mcp", "tutorial"]
        updated["tutorial"]["cmd"] = str(self.root / "custom/goose.exe")
        self.settings.config.write_text(json.dumps({**raw, "extensions": updated}), encoding="utf8")
        self.settings.prepare_for_chat()
        again = json.loads(self.settings.config.read_bytes())["extensions"]
        self.assertEqual(again["tutorial"], updated["tutorial"])
        self.assertEqual(again["memory"]["args"], self.settings.extensions.native_command("memory")["args"])

    def test_rebind_capitalized_names_and_goose_exe_case(self):
        extensions = self.settings.extensions
        memory_native = extensions.native_command("memory")
        tutorial_native = extensions.native_command("tutorial")
        legacy_memory = dict(type="stdio", name="Memory", bundled=True, enabled=True, timeout=41,
                             cmd=str(self.root / "old" / "GoOsE.eXe"), args=["mcp", "Memory"])
        legacy_tutorial = dict(type="stdio", name="Tutorial", bundled=True, enabled=False, timeout=32,
                               cmd=str(self.root / "old" / "Goose.exe"), args=["mcp", "Tutorial"])
        ours_memory = dict(type="stdio", name="Memory", bundled=True, enabled=True,
                           cmd=str(self.root / "old-python.exe"),
                           args=["-I", "-B", "-u", str(self.root / "old" / "Goose_Native_MCP.py"), "Memory",
                                 str(self.root / "old-global")])
        unbundled = {**legacy_memory, "bundled": False, "cmd": str(self.root / "old" / "Goose.exe")}
        custom_cmd = {**legacy_memory, "cmd": str(self.root / "wrapper.exe"), "args": ["--serve"]}
        lookalike = {**legacy_memory, "name": "memory-notes", "args": ["mcp", "memory-notes"]}
        untouched = [unbundled, custom_cmd, lookalike]
        untouched_before = json.loads(json.dumps(untouched))
        batch = [legacy_memory, legacy_tutorial, ours_memory, *(item.copy() for item in untouched)]
        self.assertTrue(extensions.rebind(batch))
        self.assertEqual(legacy_memory, {**memory_native, "name": "Memory", "bundled": True,
                                         "enabled": True, "timeout": 41})
        self.assertEqual(legacy_tutorial, {**tutorial_native, "name": "Tutorial", "bundled": True,
                                           "enabled": False, "timeout": 32})
        self.assertEqual(ours_memory, {**memory_native, "name": "Memory", "bundled": True, "enabled": True})
        self.assertEqual(batch[3:], untouched_before)
        self.assertFalse(extensions.rebind(batch))

        path = self.root / "data/sessions/sessions.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        session_legacy = dict(type="stdio", name="Memory", bundled=True, enabled=True,
                              cmd=str(self.root / "old" / "gOoSe.ExE"), args=["mcp", "Memory"])
        session_custom = {**session_legacy, "bundled": False}
        payload = {"enabled_extensions.v0": {"extensions": [session_legacy, session_custom]}, "other": [1, 2]}
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE sessions(id TEXT PRIMARY KEY,extension_data TEXT)")
            db.execute("INSERT INTO sessions VALUES(?,?)", ("cap", json.dumps(payload)))
        extensions.migrate_session(self.root, "cap")
        with closing(sqlite3.connect(path)) as db:
            saved = json.loads(db.execute("SELECT extension_data FROM sessions WHERE id='cap'").fetchone()[0])
        expected_item = {**memory_native, "name": "Memory", "bundled": True, "enabled": True}
        self.assertEqual(saved, {"enabled_extensions.v0": {"extensions": [expected_item, session_custom]}, "other": [1, 2]})

    def test_capitalized_config_upgrade_keeps_settings_and_current_descriptions(self):
        self.settings.prepare()
        extensions = self.settings.extensions
        config = json.loads(self.settings.config.read_bytes())
        config["extensions"] = {
            "Memory": dict(type="stdio", name="Memory", bundled=True, enabled=True, timeout=42,
                           cmd=str(self.root / "old" / "GoOsE.eXe"), args=["mcp", "Memory"],
                           description="Outdated memory description", user_extra={"keep": True}),
            "Tutorial": {**extensions.native_command("tutorial"), "name": "Tutorial", "bundled": True,
                         "enabled": False, "timeout": 31, "description": "Outdated tutorial description"},
            "custom": dict(type="stdio", name="custom", bundled=False, enabled=True, timeout=15,
                           cmd=sys.executable, args=["-c", "pass"], description="My custom tool"),
        }
        self.settings.config.write_text(json.dumps(config), encoding="utf-8")
        self.settings.prepare_for_chat()

        saved = json.loads(self.settings.config.read_bytes())["extensions"]
        for key in ("Memory", "Tutorial"):
            self.assertEqual(saved[key]["cmd"], sys.executable)
            self.assertEqual(saved[key]["args"], extensions.native_command(key.lower())["args"])
        self.assertIs(saved["Memory"]["enabled"], True)
        self.assertEqual(saved["Memory"]["timeout"], 42)
        self.assertEqual(saved["Memory"]["user_extra"], {"keep": True})
        self.assertIs(saved["Tutorial"]["enabled"], False)
        self.assertEqual(saved["Tutorial"]["timeout"], 31)
        self.assertEqual(saved["custom"], config["extensions"]["custom"])

        rows = {row["key"]: row for row in self.snapshot()["extensions"]}
        self.assertEqual(set(rows), {"memory", "tutorial", "custom"})
        self.assertIn("user-wide notes", CATALOG["memory"][1])
        self.assertEqual(rows["memory"]["description"], CATALOG["memory"][1])
        self.assertEqual(rows["memory"]["catalog_id"], "memory")
        self.assertIs(rows["memory"]["enabled"], True)
        self.assertEqual(rows["tutorial"]["description"], CATALOG["tutorial"][1])
        self.assertEqual(rows["tutorial"]["catalog_id"], "tutorial")
        self.assertEqual(rows["custom"]["description"], "My custom tool")
        self.assertNotIn("catalog_id", rows["custom"])

        self.settings_update("extension", key="memory", enabled=False)
        saved = json.loads(self.settings.config.read_bytes())["extensions"]
        self.assertIs(saved["Memory"]["enabled"], False)
        self.assertEqual(saved["Memory"]["user_extra"], {"keep": True})
        self.settings_update("extension-remove", key="tutorial")
        saved = json.loads(self.settings.config.read_bytes())["extensions"]
        self.assertNotIn("Tutorial", saved)
        self.assertIn("Memory", saved)
        self.assertEqual({row["key"] for row in self.snapshot()["extensions"]}, {"memory", "custom"})

    def test_session_entries_normalize_live_keys_and_descriptions(self):
        class StubAcp:
            @staticmethod
            def request(method, params=None, timeout=12):
                assert method.endswith("session/extensions/list")
                return {"extensions": [
                    {"extensionKey": "Memory", "extension": {
                        "type": "mcp", "bundled": True, "description": "stale note text",
                        "server": {"type": "stdio", "name": "Memory", "command": "python.exe",
                                   "args": ["-u", "goose_native_mcp.py", "memory"]}}},
                    {"extensionKey": "custom-tool", "extension": {
                        "type": "mcp", "bundled": False, "description": "Custom live description",
                        "server": {"type": "stdio", "name": "custom-tool", "command": "custom.exe", "args": []}}},
                ]}

        live = GooseExtensions().session_entries(StubAcp(), "session-1")
        self.assertEqual(set(live), {"memory", "custom-tool"})
        self.assertEqual(live["memory"]["name"], "Memory")
        self.assertEqual(live["memory"]["description"], CATALOG["memory"][1])
        self.assertEqual(live["custom-tool"]["description"], "Custom live description")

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
