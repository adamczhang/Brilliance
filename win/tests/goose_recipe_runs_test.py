"""Consent, cancellation and source-chat regressions over the companion routes."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from dashboard import Dashboard, Server
from goose_file_refs import GooseError, references
from goose_composer import Draft
from goose_foundation_test import wait_for
from goose_models import LOCAL_PROVIDER, Relay, Selection
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER

COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_recipe_runs_acp_fixture.py"))]
URL = "/api/goose/recipe-run/"
HEADER = {"X-Brilliance-Dashboard": "1", "Content-Type": "application/json"}
MODEL = "fixture-model"


def parameter(key="topic", kind="string", **fields):
    return {"key": key, "input_type": kind, "description": "Enter " + key,
            "requirement": "required", **fields}


class RecipeRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.workspace = self.root / "Project"
        self.workspace.mkdir()
        self.app = Dashboard(SimpleNamespace(user_dir=self.root, state_dir=self.root, model_dir=[],
                                            observe=1, exe=None, goose=None, port=0, desktop=True))
        self.app.data.set_welcome_hidden(True)
        self.app.data.remember("workspaces", str(self.workspace))
        self.chat = self.app.chat
        self.chat.command = self.chat.settings.command = COMMAND
        self.relay = Relay(self.app.generation, "fixture", {MODEL: {"context": 4096, "media": ()}})
        self.app.model_routes.relay = lambda: self.relay
        self.server = Server(0, self.app)
        self.chat.provider_url = f"http://127.0.0.1:{self.server.server_port}"
        self.consents = {}
        worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.chat.shutdown)
        self.addCleanup(self.app.recipe_runs.shutdown)

    def api(self, path, body, expected=200, headers=HEADER):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=12)
        try:
            conn.request("POST", path, json.dumps(body), headers)
            reply = conn.getresponse()
            data = json.loads(reply.read())
            self.assertEqual(reply.status, expected, data)
            return data
        finally:
            conn.close()

    def recipe(self, title="Recipe run fixture", **fields):
        definition = {"title": title, "description": "A short recipe.", "instructions": "Use the approved inputs.",
                      "prompt": "Use {{ topic }}.", "parameters": [parameter()], **fields}
        imported = self.app.recipes.import_preview({"format": "yaml", "content": json.dumps(definition)})
        return self.app.recipes.save({"import_token": imported["import_token"], "fields": {}})["id"]

    def prepare(self, identifier, **body):
        return self.api(URL + "prepare", {"id": identifier, **body})["review"]

    def bind(self, review, values, expected=200, **fields):
        binding = self.api(URL + "bind", {"review": review, "provider": LOCAL_PROVIDER, "model": MODEL,
                                      "workspace": str(self.workspace), "parameters": values, **fields}, expected)
        if "consent" in binding:
            self.consents[review] = binding["consent"]
        return binding

    def approve(self, review, expected=200, confirmed=True, dependencies=False):
        return self.api(URL + "approve", {"review": review, "consent": self.consents.get(review),
            "confirmed": confirmed, "reviewed_dependencies": dependencies}, expected)

    def state(self, review, expected):
        return wait_for(lambda: self.api(URL + "status", {"review": review}),
                        lambda value: value["state"] == expected)

    def source(self):
        self.chat.bind(MODEL, "fixture", 4096, self.workspace)
        wait_for(self.chat.snapshot, lambda state: state["state"] == "ready")
        return self.chat.current

    def test_early_callback_initial_prompt_once_and_source_preserved(self):
        original = self.source()
        review = self.prepare(self.recipe(), source=original.id)
        binding = self.bind(review, {"topic": "literal: words\n- no YAML injection"})
        self.assertEqual(binding["definition"]["prompt"], "Use literal: words\n- no YAML injection.")
        self.approve(review)
        self.approve(review, 400)
        result = self.state(review, "done")
        current = wait_for(self.chat.snapshot, lambda state: state.get("session") == result["session"]
                           and not state["busy"] and len(state["messages"]) == 2)
        self.assertEqual(current["recipe_source"], original.id)
        self.assertEqual((self.chat.current.root / "acp" / "fixture-prompt-count").read_text(), "prompt\n")
        self.assertFalse(original.acp.closed)
        self.api(URL + "return", {"session": current["session"]})
        self.assertIs(self.chat.current, original)
        self.assertEqual(original.messages, [])

    def launch_instructions(self, identifier):
        token = self.prepare(identifier)
        self.bind(token, {})
        self.approve(token)
        self.state(token, "done")
        self.api(URL + "cancel", {"review": token})  # Dismiss the completed review as the UI does.
        return self.chat.current

    def test_nine_abandoned_blank_sources_release_clients_and_leases(self):
        recipe = self.recipe(prompt=None, parameters=[])
        source = self.source()
        for _ in range(9):
            self.assertFalse(source.messages)
            active = self.launch_instructions(recipe)
            self.assertEqual(set(self.chat.parked), {source.id})
            next_source = self.source()
            self.assertFalse(self.chat.parked)
            self.assertFalse(self.chat.history.recipe_sources)
            for old in (source, active):
                self.assertTrue(old.closed.wait(8))
                self.assertTrue(old.acp.closed)
                self.assertIsNone(old.lease)
            source = next_source

    def test_nested_return_and_abandonment(self):
        recipe = self.recipe(prompt=None, parameters=[])
        original = self.source()
        parent = self.launch_instructions(recipe)
        child = self.launch_instructions(recipe)
        self.api(URL + "return", {"session": child.id})
        self.assertIs(self.chat.current, parent)
        self.assertEqual(set(self.chat.parked), {original.id})
        self.api(URL + "return", {"session": parent.id})
        self.assertIs(self.chat.current, original)
        self.assertFalse(original.acp.closed)
        parent = self.launch_instructions(recipe)
        self.launch_instructions(recipe)
        self.source()
        self.assertFalse(self.chat.parked)
        self.assertTrue(original.closed.wait(8))
        self.assertTrue(parent.closed.wait(8))

    def test_failed_replacement_does_not_abandon_source(self):
        original = self.source()
        self.launch_instructions(self.recipe(prompt=None, parameters=[]))
        self.chat.bind(MODEL, "fixture", 4096, self.root / "missing-folder")
        state = wait_for(self.chat.snapshot, lambda s: s["state"] == "failed")
        self.assertEqual(state["recipe_source"], original.id)
        self.api(URL + "return", {"session": state["session"]})
        self.assertIs(self.chat.current, original)
        self.assertFalse(original.acp.closed)

    def test_provider_failure_does_not_replay_approved_initial_prompt(self):
        review = self.prepare(self.recipe(prompt="Provider failure", parameters=[]))
        self.bind(review, {})
        self.approve(review)
        self.state(review, "done")
        state = wait_for(self.chat.snapshot, lambda s: s["recipe_detached"] and s["state"] == "ready")
        self.assertFalse(state["recipe_source"])
        self.assertFalse(state["recipe_active"])
        self.assertEqual(state["mode"], "chat")
        count = self.chat.current.root / "acp" / "fixture-prompt-count"
        self.assertEqual(count.read_text(), "prompt\n")
        self.approve(review, 400)

    def test_stop_detaches_recipe_and_never_replays_prompt(self):
        original = self.source()
        active = self.launch_instructions(self.recipe(prompt=None, parameters=[], extensions=[]))
        self.assertTrue(self.chat.snapshot()["recipe_active"])
        self.assertTrue(active.recipe_instructions)
        with self.assertRaisesRegex(ValueError, "recipe chat"):
            self.chat.set_mode(active.id, "chat")
        self.api("/api/chat/prompt", {"session": active.id, "text": "Hold for Stop"}, 202)
        folder = active.root / "acp"
        wait_for(lambda: (folder / "fixture-prompt-count").exists(), bool)
        self.api("/api/chat/cancel", {"session": active.id}, 202)
        state = wait_for(self.chat.snapshot, lambda s: s["recipe_detached"] and s["state"] == "ready")
        self.assertEqual(state["mode"], "chat")
        self.assertFalse(state["recipe_active"])
        self.assertFalse(state["recipe_instructions"])
        self.assertEqual(state["recipe_source"], original.id)
        self.assertEqual(json.loads((folder / "fixture-recovery").read_text()), {"enabledExtensions": []})
        self.assertEqual(active.live_extensions, {})
        self.assertFalse(active.extension_error)
        self.assertEqual((folder / "fixture-prompt-count").read_text(), "prompt\n")
        self.assertTrue(self.chat.saved(active.id)["recipe_detached"])

    def test_failed_detached_setup_can_return_without_replaying(self):
        original = self.source()
        active = self.launch_instructions(self.recipe(prompt=None, parameters=[]))
        folder = active.root / "acp"
        (folder / "fixture-retain-tool").touch()
        self.api("/api/chat/prompt", {"session": active.id, "text": "Provider failure"}, 202)
        state = wait_for(self.chat.snapshot, lambda s: s["state"] == "failed")
        self.assertTrue(state["recipe_detached"])
        self.assertIn("empty extension set", state["error"])
        self.assertEqual((folder / "fixture-prompt-count").read_text(), "prompt\n")
        self.api(URL + "return", {"session": active.id})
        self.assertIs(self.chat.current, original)
        self.assertFalse(original.acp.closed)

    def test_missing_invalid_denial_and_unauthenticated(self):
        identifier = self.recipe(parameters=[parameter(kind="number")])
        unauth = self.api(URL + "prepare", {"id": identifier}, 403, {"Content-Type": "application/json"})
        self.assertIn("error", unauth)
        review = self.prepare(identifier)
        for values in ({}, {"topic": "NaN"}, {"topic": "5", "extra": "1"}):
            self.bind(review, values, 400)
        old = self.bind(review, {"topic": "-2.5e1"})["consent"]
        self.bind(review, {"topic": "3.5"})
        self.api(URL + "approve", {"review": review, "consent": old, "confirmed": True}, 400)
        self.approve(review, 400, confirmed=False)
        self.assertEqual(self.api(URL + "cancel", {"review": review})["state"], "cancelled")
        self.assertIsNone(self.chat.current)
        self.assertIsNone(self.chat.recipe_opening)

    def test_cancelling_setup_keeps_source_and_cleans_private_store(self):
        original = self.source()
        review = self.prepare(self.recipe("Cancel setup"))
        self.bind(review, {"topic": "nonsecret fixture"})
        self.approve(review)
        session = self.chat.recipe_opening
        wait_for(lambda: (session.root / "acp" / "fixture-setup").exists(), bool)
        cancelled = self.api(URL + "cancel", {"review": review})
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertTrue(session.closed.wait(8))
        wait_for(lambda: not session.root.exists(), bool)
        self.assertIs(self.chat.current, original)
        self.assertFalse(original.acp.closed)

    def test_changed_recipe_dependency_and_extension_failures(self):
        identifier = self.recipe()
        review = self.prepare(identifier)
        self.bind(review, {"topic": "ticket"})
        digest = self.app.recipes.lookup(identifier).digest
        self.app.recipes.save({"id": identifier, "digest": digest, "fields": {"title": "New title"}})
        self.assertIn("changed", self.approve(review, 400)["error"])

        file = self.workspace / "input.txt"
        file.write_text("Reviewed fixture data.", encoding="utf-8")
        file_recipe = self.recipe(parameters=[parameter(kind="file")])
        reviewed = self.prepare(file_recipe)
        data = self.bind(reviewed, {"topic": "input.txt"})
        self.assertEqual(data["dependencies"], [{"label": "topic", "content": "Reviewed fixture data."}])
        self.assertIn("referenced file contents", self.approve(reviewed, 400)["error"])
        file.write_text("Replacement data.", encoding="utf-8")
        self.assertIn("changed", self.approve(reviewed, 400, dependencies=True)["error"])

        original = self.source()
        extension = self.prepare(self.recipe("Extension failure", extensions=[{"type": "platform", "name": "todo"}]))
        self.bind(extension, {"topic": "ticket"})
        self.approve(extension)
        self.assertIn("extension", self.state(extension, "failed")["error"])
        self.assertIs(self.chat.current, original)
        self.assertFalse(original.acp.closed)

    def test_synced_inputs_hints_and_composer_recheck(self):
        source = self.workspace / "sub" / "input.txt"
        source.parent.mkdir()
        source.write_text("Reviewed input", encoding="utf-8")
        (self.workspace / ".goosehints").write_text("Test hints", encoding="utf-8")
        review = self.prepare(self.recipe(parameters=[parameter(kind="file")]))
        real = Path.lstat
        tag = 0x9000301A

        def synced(item):
            attrs = real(item)
            if not item.is_relative_to(self.workspace):
                return attrs
            return SimpleNamespace(st_mode=attrs.st_mode, st_nlink=attrs.st_nlink,
                                   st_file_attributes=0x400, st_reparse_tag=tag)

        with patch.object(Path, "lstat", synced):
            self.assertEqual(self.chat.settings.read_hints(self.workspace)["hints"], "Test hints")
            self.assertEqual(references(self.workspace, ["sub/input.txt"]), ["sub/input.txt"])
            data = self.bind(review, {"topic": "sub/input.txt"})
            self.assertEqual(data["provider_label"], "Brilliance (local)")
            source.write_text("Changed input", encoding="utf-8")
            self.assertIn("Referenced input topic changed", self.approve(review, 400, dependencies=True)["error"])
            tag = 0xA0000003
            self.assertIn("hints_error", self.chat.settings.read_hints(self.workspace))
            with self.assertRaises(GooseError):
                references(self.workspace, ["sub/input.txt"])

    def test_shortcut_removes_only_the_activated_draft(self):
        source = self.source()
        recipe = self.recipe()
        snapshot = self.app.recipes.lookup(recipe)
        self.app.recipes.shortcut({"id": recipe, "digest": snapshot.digest, "shortcut": "read-fixture"})
        first = Draft("1" * 32, "/read-fixture", [], [])
        second = Draft("2" * 32, "keep this draft", [], [])
        queue = self.chat.composer.state(source).queue
        queue.extend((first, second))
        get_review = lambda: self.prepare(recipe, source=source.id, draft_id=first.id, shortcut="read-fixture")
        first.refs.append("notes.md")
        denied = self.api(URL + "prepare", {"id": recipe, "source": source.id, "draft_id": first.id,
                                          "shortcut": "read-fixture"}, 400)
        self.assertIn("reviewed recipe parameters", denied["error"])
        self.assertEqual(queue, [first, second])
        first.refs.clear()
        stale = get_review()
        self.bind(stale, {"topic": "before edit"})
        self.chat.composer.action({"session": source.id, "id": first.id, "text": "/read-fixture edited"}, "edit")
        self.assertIn("changed", self.approve(stale, 400)["error"])
        first = queue[0]
        self.assertEqual(first.text, "/read-fixture edited")
        declined = get_review()
        self.api(URL + "cancel", {"review": declined})
        self.assertEqual(queue, [first, second])
        approved = get_review()
        self.bind(approved, {"topic": "reviewed"})
        self.approve(approved)
        self.state(approved, "done")
        self.assertEqual(queue, [second])
        self.assertEqual(self.chat.saved(source.id)["messages"], [])
        self.assertNotIn(second.text, json.dumps(self.chat.saved(source.id)))

    def test_refuse_secret_schema_and_missing_subrecipe(self):
        private = self.recipe(prompt="Use {{ api_key }}.", parameters=[
            parameter("api_key", default="private-fixture-value")])
        failure = self.api(URL + "prepare", {"id": private}, 400)
        self.assertIn("secret", failure["error"])
        self.assertNotIn("private-fixture-value", json.dumps(failure))
        self.assertFalse(self.app.recipe_runs.reviews)
        missing = self.recipe(sub_recipes=[{"name": "child", "path": "missing.yaml"}])
        self.assertIn("sub-recipe", self.api(URL + "prepare", {"id": missing}, 400)["error"])

    def test_approved_subrecipe_is_pinned(self):
        child = {"title": "Child input", "description": "Reviewed text.", "instructions": "Review the source."}
        self.app.recipes.root.mkdir(parents=True)
        (self.app.recipes.root / "input.yaml").write_text(json.dumps(child), encoding="utf-8")
        recipe = self.recipe(sub_recipes=[{"name": "child", "path": "input.yaml"}])
        review = self.prepare(recipe)
        binding = self.bind(review, {"topic": "public fixture"})
        self.assertEqual(binding["dependencies"][0]["content"], json.dumps(child))
        self.approve(review, dependencies=True)
        self.state(review, "done")
        pinned = self.chat.current.root / "acp" / "config" / "recipes" / "input.yaml"
        self.assertEqual(json.loads(pinned.read_bytes()), child)

    def test_instruction_only_and_scheduler_snapshot(self):
        recipe = self.recipe(prompt=None, parameters=[], instructions="Plan the day.")
        token = self.prepare(recipe)
        self.bind(token, {})
        self.approve(token)
        result = self.state(token, "done")
        live = self.chat.snapshot()
        self.assertEqual(live["recipe_instructions"], "Plan the day.")
        self.assertEqual(live["messages"], [])
        self.assertEqual(self.chat.saved(result["session"])["title"], "Recipe run fixture")
        scheduled = self.prepare(recipe)
        preview = self.app.recipe_runs.bind({"review": scheduled, "parameters": {}}, scheduled=True,
                                  workspace=self.workspace, selection=Selection(LOCAL_PROVIDER, MODEL))
        self.approve(scheduled, 400)
        approval = {"review": scheduled, "consent": preview["consent"], "confirmed": True}
        bound = self.app.recipe_runs.approve(approval, scheduled=True)
        self.assertEqual(bound.recipe["settings"], {"goose_provider": SCHEDULER_RADIANCE_PROVIDER, "goose_model": MODEL})
        self.assertEqual(bound.recipe["extensions"], [])
        self.assertEqual(bound.workspace, self.workspace)
        with self.assertRaisesRegex(ValueError, "approve"):
            self.app.recipe_runs.approve(approval, scheduled=True)

    @unittest.skipUnless(os.getenv("BRILLIANCE_RECIPES_RUN_BROWSER"), "scheduled headless check")
    def test_browser(self):
        source = self.source()
        recipe = self.recipe(title="Browser fixture")
        snapshot = self.app.recipes.lookup(recipe)
        self.app.recipes.shortcut({"id": recipe, "digest": snapshot.digest, "shortcut": "recipe-fixture"})
        browser = subprocess.run(["node", str(Path(__file__).with_name("goose_recipe_runs_browser_test.mjs")),
                                  os.environ["BRILLIANCE_RECIPES_RUN_BROWSER"],
                                  f"http://127.0.0.1:{self.server.server_port}/#chat", str(self.root / "browser"),
                                  source.id, os.environ["TEMP"]], capture_output=True, text=True, encoding="utf-8",
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.assertEqual(browser.returncode, 0, browser.stdout + browser.stderr)
        print(browser.stdout)


if __name__ == "__main__":
    unittest.main()
