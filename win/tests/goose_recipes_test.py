"""Recipe library, Dashboard routes and wire fixtures. No provider or GPU needed."""

import json
import os
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from dashboard import Dashboard, Server
from goose_acp import PREFIX
from goose_recipes import MAX_LINK, MAX_RECIPE, RecipeLibrary
from goose_settings import GooseSettings


COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_recipes_acp_fixture.py"))]
YAML_FIXTURE = "title: Imported YAML\ndescription: Fixture document\ninstructions: Sort the list.\n"
DRAFT = {"title": "Meeting checklist", "description": "Workspace notes", "instructions": "Organize notes."}
HEADER = {"X-Brilliance-Dashboard": "1", "Content-Type": "application/json"}


class RecipeTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.chat = SimpleNamespace(root=self.root / "goose", command=COMMAND, current=None,
                                    lock=threading.RLock(), missing="Fixture unavailable")
        self.library = RecipeLibrary(self.chat)

    def save(self, **fields):
        return self.library.save({"fields": {**DRAFT, **fields}})["id"]

    def target(self, identifier):
        return {"id": identifier, "digest": self.library.lookup(identifier).digest}

    def import_recipe(self, content, kind="yaml"):
        return self.library.import_preview({"format": kind, "content": content})

    def test_create_edit_reload_delete_and_refresh(self):
        acp = Mock()
        self.chat.current = SimpleNamespace(acp=acp)
        identifier = self.save()
        self.assertEqual(self.library.list("CHECKLIST")["recipes"][0]["id"], identifier)
        self.assertEqual(self.library.list("unknown")["recipes"], [])
        target = self.target(identifier)
        self.library.save({**target, "fields": {"title": "Planning checklist", "activities": ["Plan"]}})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.library.save({**target, "fields": {"title": "Overwritten"}})
        reopened = RecipeLibrary(self.chat)
        self.assertEqual(reopened.entry(identifier)["fields"]["title"], "Planning checklist")
        self.assertEqual(reopened.lookup(identifier).recipe["activities"], ["Plan"])
        reopened.delete(self.target(identifier))
        self.assertEqual(reopened.list("")["recipes"], [])
        self.assertEqual(acp.request.call_count, 3)
        acp.request.assert_called_with(PREFIX + "recipes/list", {}, 8)

    def test_shortcut_collisions_and_delete_impact(self):
        first = self.save()
        second = self.save()
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.library.list("")["recipes"]), 2)
        for taken in ("/compact", "/summarize"):
            with self.assertRaisesRegex(ValueError, "in use"):
                self.library.shortcut({**self.target(first), "shortcut": taken})
        self.library.shortcut({**self.target(first), "shortcut": "/CHECKLIST"})
        with self.assertRaisesRegex(ValueError, "in use"):
            self.library.shortcut({**self.target(second), "shortcut": "checklist"})
        self.assertEqual(self.library.resolve_shortcut("checklist"), first)
        with self.assertRaisesRegex(ValueError, "shortcut changed"):
            self.library.delete(self.target(first))
        self.library.shortcut({**self.target(first), "shortcut": "", "previous": "checklist"})
        self.assertIsNone(self.library.resolve_shortcut("checklist"))
        self.library.shortcut({**self.target(first), "shortcut": "checklist"})
        self.library.delete({**self.target(first), "shortcut": "checklist"})
        self.assertEqual(self.library.shortcuts(), {"shortcuts": []})
        self.assertEqual((self.library.root.parent / "fixture-shortcuts.json").read_text(), "{}")

    def test_import_preview_share_round_trips_and_private_values(self):
        self.save(title="Child")
        draft = {
            **DRAFT,
            "version": "1.0.0",
            "author": {"metadata": "Fixture author"},
            "prompt": "Process {{ topic }}",
            "parameters": [{"key": "topic", "description": "Topic", "input_type": "string",
                            "requirement": "optional", "default": "local-default"}],
            "settings": {"goose_model": "fixture", "temperature": 0.2, "max_turns": 9},
            "response": {"json_schema": {"type": "object"}},
            "sub_recipes": [{"name": "child", "path": "child.yaml", "values": {"token": "local-child-value"}}],
            "extensions": [
                {"type": "streamable_http", "name": "sample", "uri": "https://example.invalid/mcp?token=private-query",
                 "headers": {"Authorization": "fixture-credential"}, "envs": {"FIXTURE": "secret-env"},
                 "auth_id": "fixture-id", "client_secret_key": "local-secret-key", "available_tools": ["sort"]},
                {"type": "stdio", "name": "local", "cmd": "fixture-executable", "args": ["fixture-secret-arg"]},
            ],
            "retry": {"max_retries": 1, "checks": [{"type": "shell", "command": "fixture-test"}]},
        }
        preview = self.import_recipe(json.dumps(draft))
        self.assertEqual(len(self.library.list("")["recipes"]), 1)
        self.assertIn("relative to the library", preview["warnings"][0])
        self.assertNotIn("fixture-credential", repr(preview))
        self.assertNotIn("private-query", repr(preview))
        self.assertNotIn("local-child-value", repr(preview))
        self.assertEqual(preview["advanced"]["sub_recipes"][0]["path"], "child.yaml")
        self.assertEqual(preview["advanced"]["retry"]["shell_checks"], 1)
        identifier = self.library.save({"import_token": preview["import_token"], "fields": {}})["id"]
        entry = self.library.entry(identifier)
        edited_extensions = entry["fields"]["extensions"]
        edited_extensions[0]["available_tools"] = ["sort", "list"]
        self.library.save({**self.target(identifier), "fields": {
            "description": "Edited", "goose_model": "updated", "extensions": edited_extensions}})
        snapshot = self.library.lookup(identifier)
        for field in ("author", "sub_recipes", "retry", "response", "parameters"):
            self.assertEqual(snapshot.recipe[field], draft[field])
        self.assertEqual(snapshot.recipe["extensions"][0]["headers"], {"Authorization": "fixture-credential"})
        self.assertEqual(snapshot.recipe["extensions"][1]["args"], ["fixture-secret-arg"])
        self.assertEqual(snapshot.recipe["settings"], {"goose_model": "updated", "temperature": 0.2, "max_turns": 9})
        target = self.target(identifier)
        share = self.library.share(target)
        link = self.library.share(target, link=True)["link"]
        for secret in ["fixture-credential", "local-child-value", "local-default", "private-query",
                       "local-secret-key", "secret-env", "fixture-secret-arg", "fixture-executable", "fixture-id"]:
            self.assertNotIn(secret, share["yaml"])
        recipe = json.loads(share["yaml"])
        self.assertEqual(recipe["parameters"][0]["requirement"], "required")
        self.assertEqual(recipe["extensions"][0]["uri"], "https://example.invalid/mcp")
        self.assertEqual(recipe["sub_recipes"][0]["path"], "child.yaml")
        self.assertNotIn("retry", recipe)
        self.assertEqual(self.import_recipe(share["yaml"])["fields"], self.import_recipe(link, "link")["fields"])
        self.assertEqual(self.import_recipe(YAML_FIXTURE)["fields"]["title"], "Imported YAML")
        self.library.save({**target, "fields": {"goose_model": "next"}})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.library.share(target, link=True)

    def test_malformed_oversized_and_unmanaged_references(self):
        self.assertFalse(self.library.list("")["recipes"])
        for content, message in [
            ("bogus: .", "could not parse"),
            ("a" * (MAX_RECIPE + 1), "UTF-8 bytes"),
            ("{% include 'relative.yaml' %}", "original folder"),
            (json.dumps({**DRAFT, "sub_recipes": [{"name": "evil", "path": "../outside.yaml"}]}), "relative YAML"),
            (json.dumps({**DRAFT, "sub_recipes": [{"name": "remote", "path": r"\\server\share\child.yaml"}]}), "relative YAML"),
        ]:
            with self.assertRaisesRegex(ValueError, message) as error:
                self.import_recipe(content)
            self.assertNotIn("sensitive-fixture-error", str(error.exception))
        for content in ["https://example.invalid/?config=abc", "goose://recipe?config=ab&other=1",
                        "goose://recipe?config=" + "a" * MAX_LINK, "goose://recipe?config=not!base64"]:
            with self.assertRaises(ValueError):
                self.import_recipe(content, "link")
        preview = self.import_recipe(json.dumps({**DRAFT, "instructions": "Hide \U000e0020 a tag."}))
        self.assertIn("hidden characters", preview["warnings"][0])
        with self.assertRaisesRegex(ValueError, "hidden characters"):
            self.library.save({"import_token": preview["import_token"], "fields": {}})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.library.lookup("0000000000000000")
        self.assertEqual(self.library.list("")["recipes"], [])

    def test_extension_endpoint_change_discards_old_credential(self):
        identifier = self.save(extensions=[{"type": "streamable_http", "name": "fixture",
                                            "uri": "https://old.invalid/mcp",
                                            "headers": {"Authorization": "fixture-secret"}}])
        self.library.save({**self.target(identifier), "fields": {"extensions": [
            {"type": "streamable_http", "name": "fixture", "uri": "https://new.invalid/mcp"},
        ]}})
        self.assertNotIn("headers", self.library.lookup(identifier).recipe["extensions"][0])

    def test_environment_overrides_inherited_recipe_search_path(self):
        settings = GooseSettings(self.chat.root / "settings", COMMAND)
        private = self.chat.root / "a-chat" / "acp"
        with patch.dict(os.environ, {"GOOSE_RECIPE_PATH": "outside-library"}):
            env = settings.environment(private)
        self.assertEqual(Path(env["GOOSE_RECIPE_PATH"]), self.library.root)
        self.assertEqual(Path(env["GOOSE_PATH_ROOT"]), private)
        self.assertNotIn("GOOSE_ADDITIONAL_CONFIG_FILES", env)

    def test_dashboard_uses_shared_loopback_auth(self):
        with (Server(0) as server, patch("dashboard.goose_command", return_value=COMMAND)):
            options = SimpleNamespace(port=server.server_port, engine_port=1, observe=1, model_dir=[],
                                      user_dir=self.root, state_dir=self.root, exe=None, goose=None)
            server.dashboard = Dashboard(options)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                self.addCleanup(connection.close)
                connection.request("GET", "/api/goose/recipes")
                response = connection.getresponse()
                self.assertEqual(response.status, 403)
                response.read()
                connection.request("POST", "/api/goose/recipes/save", json.dumps({"fields": DRAFT}), HEADER)
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                identifier = json.load(response)["id"]
                connection.request("GET", "/api/goose/recipes/entry?id=" + identifier, headers=HEADER)
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["fields"]["title"], DRAFT["title"])
                for asset in ("goose_recipes.js", "goose_recipes.css"):
                    connection.request("GET", "/" + asset)
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertTrue(response.read())
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
