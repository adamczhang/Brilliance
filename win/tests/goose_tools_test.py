"""Tool permission and elicitation contracts through a mock ACP peer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from goose_foundation_test import wait_for
from goose_chat import GooseChat
from goose_session_transfer import PRIVATE_TOOL_RESULT, Transfers, read_transfer
from goose_tools import GooseError, form_schema, permissions, request, respond
from goose_tools_mcp_fixture import SCHEMA
from history import History


COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_tools_acp_fixture.py"))]
SYNTHETIC_ANSWER = {"city": "Fixture City Ω", "count": 2, "confirm": False, "color": "blue", "extras": ["map"]}


class ToolTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.chat = GooseChat(COMMAND, self.root / "goose", "http://127.0.0.1:1", History(self.root))
        self.addCleanup(self.chat.shutdown)
        self.chat.bind("mock", "", 1000, local=False, provider="fixture-provider")
        self.chat_id = self.wait(lambda value: value["state"] == "ready")["session"]
        self.native_file = self.chat.stores.store(self.chat.current.store_id) / "fixture-native.json"

    def wait(self, condition):
        return wait_for(self.chat.snapshot, condition)

    def prompt(self, scenario):
        self.chat.action({"session": self.chat_id, "text": scenario}, "prompt")

    def ready(self):
        return self.wait(lambda value: value["state"] == "ready" and not value["busy"])

    def pending_form(self):
        return self.wait(lambda value: value["elicitation"]["forms"])["elicitation"]["forms"][0]

    def native_result(self):
        return json.loads(self.native_file.read_bytes())["fixture-session"][-1][-1]

    def test_accept_validates_and_omits_payload_in_app_history_and_replay(self):
        self.prompt("duplicate")
        card = self.pending_form()
        self.assertEqual(card["requester"], "Fixture MCP")
        self.assertEqual(card["tool"], "tool-0")
        body = {"session": self.chat_id, "request": card["id"], "action": "accept"}
        for bad in ({"city": "Example"}, {**SYNTHETIC_ANSWER, "count": 1.5},
                    {**SYNTHETIC_ANSWER, "color": "unknown"}, {**SYNTHETIC_ANSWER, "extras": ["map", "map"]},
                    {**SYNTHETIC_ANSWER, "confirm": 0}, {**SYNTHETIC_ANSWER, "unknown": "Example"}):
            with self.assertRaisesRegex(GooseError, "Check|only"):
                respond(self.chat, {**body, "content": bad})
        self.assertEqual(len(self.chat.snapshot()["elicitation"]["forms"]), 1)
        respond(self.chat, {**body, "content": SYNTHETIC_ANSWER})
        snapshot = self.ready()
        with self.assertRaisesRegex(GooseError, "no longer pending"):
            respond(self.chat, {**body, "content": SYNTHETIC_ANSWER})
        self.assertEqual(self.native_result(), {"action": "accept", "content": SYNTHETIC_ANSWER})
        self.assertTrue(snapshot["tools"][0]["form_result_private"])
        self.assertEqual(snapshot["tools"][0]["anchor"]["message_id"], "tool-0-request")
        self.assertEqual(snapshot["tools"][0]["result_anchor"]["message_id"], "tool-0-result")
        self.assertNotIn("Fixture City", json.dumps(snapshot))
        self.assertNotIn("Fixture City", json.dumps(self.chat.saved(self.chat_id)))
        self.chat.reset().wait(5)
        self.chat.bind("mock", "", 1000, local=False, provider="fixture-provider",
                       record=self.chat.saved(self.chat_id))
        reopened = self.ready()
        self.assertEqual(reopened["tools"][0]["title"], "Fixture question")
        self.assertTrue(reopened["tools"][0]["form_result_private"])
        self.assertNotIn("Fixture City", json.dumps(reopened))
        self.assertEqual(reopened["elicitation"]["forms"], [])
        self.assertEqual(reopened["tools"][0].get("permission"), None)
        self.chat.reset().wait(5)
        self.chat.delete(self.chat_id)
        self.wait(lambda _: not self.native_file.exists())

    def test_explicit_decline_and_cancel(self):
        for action in ("decline", "cancel"):
            self.prompt("question")
            card = self.pending_form()
            respond(self.chat, {"session": self.chat_id, "request": card["id"], "action": action})
            self.ready()
            self.assertEqual(self.native_result(), {"action": action})

    def test_remote_error_after_submit_omits_form_content(self):
        self.prompt("error-after-form")
        card = self.pending_form()
        respond(self.chat, {"session": self.chat_id, "request": card["id"], "action": "accept",
                            "content": SYNTHETIC_ANSWER})
        snapshot = self.wait(lambda value: bool(value["error"]))
        self.assertEqual(snapshot["error"], "Goose reported an error after receiving a tool form answer.")
        self.assertNotIn("Fixture City", json.dumps(snapshot))

    def test_malformed_secret_url_and_wrong_session(self):
        for case, action in (("malformed", "decline"), ("secret", "decline"),
                             ("url", "cancel"), ("mismatch", "cancel")):
            self.prompt(case)
            snapshot = self.ready()
            self.assertEqual(snapshot["elicitation"]["forms"], [])
            self.assertEqual(self.native_result(), {"action": action})
            self.assertNotIn("https://example.invalid", json.dumps(snapshot))
        notes = [note["message"] for note in snapshot["elicitation"]["notices"]]
        self.assertTrue(any("URL-mode" in note for note in notes))
        self.assertTrue(any("secret" in note for note in notes))

    def test_secret_schema_variants(self):
        for name, settings in (("field", {"writeOnly": True}), ("field", {"title": "API key"}),
                               ("access_token", {}), ("field", {"format": "password"})):
            with self.assertRaisesRegex(GooseError, "secret"):
                form_schema({"type": "object", "properties": {name: {"type": "string", **settings}}},
                            lambda text, limit: text[:limit])

    def test_deadline_expires_and_chat_stop_cancels(self):
        with patch("goose_tools.FORM_TIMEOUT", 0.05):
            self.prompt("question")
            self.wait(lambda snap: any("expired" in note["message"] for note in snap["elicitation"]["notices"]))
            self.ready()
        self.assertEqual(self.native_result(), {"action": "cancel"})
        self.prompt("question")
        card = self.pending_form()
        self.chat.action({"session": self.chat_id}, "cancel")
        self.wait(lambda value: not value["elicitation"]["forms"])
        with self.assertRaisesRegex(GooseError, "no longer pending"):
            respond(self.chat, {"session": self.chat_id, "request": card["id"], "action": "accept",
                                "content": SYNTHETIC_ANSWER})

    def test_disconnect_disposes_form(self):
        self.prompt("disconnect")
        snapshot = self.wait(lambda value: value["state"] == "failed")
        self.assertEqual(snapshot["failure"], "disconnected")
        self.assertEqual(snapshot["elicitation"]["forms"], [])
        self.assertFalse(self.chat.current.elicitation.pending)

    def test_permissions_inventory_and_verified_durable_change(self):
        current = self.ready()
        selector = {"session": self.chat_id, "extension_revision": current["extension_revision"]}
        tool = permissions(self.chat, selector)["groups"][0]["tools"][0]
        self.assertEqual(tool["permission"], "ask_before")
        edit = {**selector, "tool": tool["name"], "permission": "never_allow"}
        self.assertEqual(permissions(self.chat, edit, write=True)["scope"], "global")
        self.assertEqual(permissions(self.chat, selector)["groups"][0]["tools"][0]["permission"], "never_allow")
        saved = self.chat.settings.config.parent / "permission.yaml"
        self.assertEqual(json.loads(saved.read_bytes()), {tool["name"]: "never_allow"})
        with self.assertRaisesRegex(GooseError, "Confirm"):
            permissions(self.chat, {**edit, "permission": "always_allow"}, write=True)
        with self.assertRaisesRegex(GooseError, "listed tool"):
            permissions(self.chat, {**edit, "tool": "unlisted"}, write=True)

    def test_partial_permission_write_blocks_prompts_until_readback(self):
        current = self.ready()
        edit = {"session": self.chat_id, "extension_revision": current["extension_revision"],
                "tool": "fixture__question", "permission": "never_allow"}

        def fail_live(acp, method, params):
            if method.endswith("/set") and acp is self.chat.current.acp:
                raise GooseError("Unverified live state")
            return request(acp, method, params)

        with patch("goose_tools.request", side_effect=fail_live):
            with self.assertRaisesRegex(GooseError, "saved globally"):
                permissions(self.chat, edit, write=True)
        with self.assertRaisesRegex(GooseError, "Reapply"):
            self.prompt("question")
        permissions(self.chat, edit, write=True)
        self.assertFalse(self.chat.current.tool_permission_error)

    def test_exports_redact_private_tool_results_from_native_rows(self):
        def result(tool_id, text):
            return {"type": "toolResponse", "id": tool_id, "toolResult": {
                "status": "success", "value": {"content": [{"type": "text", "text": text}]}}}

        source = {"working_dir": ".", "conversation": [{"id": "native", "role": "assistant", "created": 1,
            "content": [result("protected", "Synthetic form value"), result("public", "Ordinary tool result")]}]}
        transfer = Transfers(self.chat)
        base = {"id": self.chat_id, "title": "Fixture", "model": "mock",
                "messages": [{"role": "goose", "text": "Done"}]}
        with patch.object(transfer, "native_export", return_value=json.dumps(source)):
            for protected in (["protected"], True):
                for kind in ("brilliance", "goose", "markdown"):
                    record = {**base, "private_form_tools": protected}
                    exported = transfer.build_export(record, None, kind, False)["content"]
                    self.assertIn(PRIVATE_TOOL_RESULT, exported)
                    self.assertNotIn("Synthetic form value", exported)
                    wire_format = "markdown" if kind == "markdown" else "json"
                    portable, _ = read_transfer(exported, wire_format, False)
                    if kind != "markdown":
                        payload = json.dumps(portable.native)
                        self.assertIn(PRIVATE_TOOL_RESULT, payload)
                        self.assertEqual("Ordinary tool result" in payload, protected is not True)

    def test_existing_allow_and_deny_callbacks_use_native_option_ids(self):
        for option in ("yes", "no"):
            self.prompt("permission")
            snapshot = self.wait(lambda value: any(tool.get("permission") for tool in value["tools"]))
            tool = snapshot["tools"][-1]
            self.chat.action({"session": self.chat_id, "request": tool["permission"]["id"], "option": option},
                             "permission")
            self.ready()
            self.assertEqual(self.native_result()["outcome"], {"outcome": "selected", "optionId": option})


if __name__ == "__main__":
    unittest.main()
