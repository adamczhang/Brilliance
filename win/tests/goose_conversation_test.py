"""Conversation mutation tests against a durable, scoped mock ACP child."""

import base64
import json
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from attachments import GooseError
from goose_chat import GooseChat
from goose_conversation import TRUNCATE, inventory
from goose_conversation_acp_fixture import row, store, write
from goose_sessions_store import Locator
from history import History
from user_data import store_json

COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_conversation_acp_fixture.py"))]
SOURCE = "1" * 32
NATIVE = Locator(SOURCE, "original")


def eventually(test, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = test()
        if result:
            return result
        time.sleep(.03)
    raise AssertionError("The conversation fixture did not settle.")


def display(message):
    return {"id": message["id"], "role": "user" if message["role"] == "user" else "goose",
            "text": message["content"][0].get("text", ""),
            "anchor": {"message_id": message["id"], "created": message["created"]}}


class ConversationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.history = History(self.root)
        self.chat = GooseChat(COMMAND, self.root / "goose", "http://127.0.0.1:18080", self.history)
        self.addCleanup(self.chat.shutdown)
        self.native_root = self.chat.stores.store(SOURCE)
        self.workspace = self.chat.stores.chat_root(SOURCE, "workspace")
        self.workspace.mkdir(parents=True)
        self.rows = [row("user", "First seed", 100), row("assistant", "First answer", 101),
                     row("user", "Second seed", 102), row("assistant", "Second answer", 103)]
        self.record = None

    def seed(self, *, messages=None, events=(), imported=False):
        with closing(store(self.native_root)) as db:
            with db:
                db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, conversation TEXT)")
            write(db, NATIVE.session_id, self.rows)
        self.history.save(SOURCE, "fixture", None, NATIVE, messages or list(map(display, self.rows)),
                          working_folder=str(self.workspace), workspace_id=SOURCE, events=list(events),
                          needs_provider=imported, imported=imported, provider="openai", local=True)
        self.record = self.chat.saved(SOURCE)

    def open(self, identifier=SOURCE):
        self.chat.bind("fixture", "", 4096, record=self.chat.saved(identifier), vision=True, media=("audio", "video"))
        return self.ready(identifier)

    def ready(self, identifier=SOURCE):
        def stable():
            snapshot = self.chat.snapshot()
            if snapshot.get("session") != identifier:
                return False
            if snapshot["state"] == "failed":
                self.fail(snapshot["error"])
            return snapshot if snapshot["state"] == "ready" and not snapshot["busy"] else False
        return eventually(stable)

    def choice(self, i, action="fork", record=None):
        record = record or self.chat.saved(SOURCE)
        return {"session": record["id"], "generation": record["generation"],
                "message": record["messages"][i]["id"], "action": action}

    def review(self, choice):
        return self.chat.conversation.request(choice, commit=False)

    def commit(self, choice, review=None, **fields):
        return self.chat.conversation.request({**choice, "fingerprint": (review or {}).get("fingerprint"),
                                               **fields}, commit=True)

    def calls(self, method):
        path = self.native_root / "conversation-calls.jsonl"
        return [entry for line in path.read_text(encoding="utf-8").splitlines()
                if (entry := json.loads(line))[0] == method] if path.exists() else []

    def stored_rows(self, identifier):
        with closing(store(self.native_root)) as db:
            return json.loads(db.execute("SELECT conversation FROM sessions WHERE id=?", (identifier,)).fetchone()[0])

    def test_inventory_rejects_linked_rollback_journal(self):
        self.seed()
        self.assertEqual(inventory(self.chat.stores, SOURCE), {"original"})
        original = Path.lstat

        def linked_journal(path):
            if path.name == "sessions.db-journal":
                return SimpleNamespace(st_mode=0o100600, st_file_attributes=0x400, st_reparse_tag=0xA000000C)
            return original(path)

        with patch.object(Path, "lstat", linked_journal), self.assertRaises(ValueError):
            inventory(self.chat.stores, SOURCE)

    def test_fork_uses_exclusive_time_and_keeps_tool_rows(self):
        tool_request = {**row("assistant", "", 101), "content": [{"type": "toolRequest", "id": "call"}]}
        tool_response = {**row("user", "", 101), "content": [{"type": "toolResponse", "id": "call"}]}
        steer = row("user", "Stay with the first prompt", 101, steer=True)
        visible = list(map(display, self.rows))
        visible[1]["anchor"]["created"] += 1  # Goose streamed the row across a native second.
        self.rows[1:1] = [tool_request, tool_response, steer]
        self.seed(messages=visible)
        choice = self.choice(1)
        plan = self.review(choice)
        self.assertEqual((plan["retained"], plan["retained_native"]), (2, 5))
        branch = self.commit(choice, plan)
        child = self.chat.saved(branch["id"])
        self.assertEqual(self.stored_rows(child["locator"]["session_id"]), self.rows[:5])
        self.assertEqual(self.stored_rows(NATIVE.session_id), self.rows)
        self.assertEqual(child["workspace_id"], SOURCE)
        self.assertEqual(child["messages"][1]["anchor"]["created"], 101)
        self.assertEqual(self.calls("session/fork")[0][2]["cutoff"], 102)

    def test_ambiguous_and_stale(self):
        self.rows[2]["created"] = 101
        self.seed()
        self.open()
        edit = self.choice(2, "edit")
        with self.assertRaisesRegex(GooseError, "same timestamp"):
            self.review(edit)
        fork = self.choice(1)
        plan = self.review(fork)
        self.assertTrue(plan["adjusted"])
        self.assertEqual(plan["retained"], 4)
        with self.assertRaisesRegex(GooseError, "new preview"):
            self.commit(fork, {"fingerprint": "stale"})
        with self.assertRaisesRegex(GooseError, "changed"):
            self.review({**fork, "generation": 0})
        self.assertFalse(self.calls("session/fork"))

    def test_unanchored_legacy_reply_can_preview_the_next_supported_turn(self):
        messages = list(map(display, self.rows))
        messages[1].pop("anchor")
        self.seed(messages=messages)
        choice = self.choice(1)
        plan = self.review(choice)
        self.assertTrue(plan["adjusted"])
        self.assertEqual(plan["retained_native"], 4)
        self.assertEqual(self.stored_rows(NATIVE.session_id), self.rows)

    def test_compaction_retains_native_summary_and_display_rows(self):
        initial = list(map(display, self.rows))
        self.rows[0]["metadata"]["agentVisible"] = False
        self.rows[1]["metadata"]["agentVisible"] = False
        command = row("user", "/compact", 102)
        summary = row("assistant", "A private compaction summary", 102, compactionSummary=True, userVisible=False)
        self.rows[2]["created"] = 104
        self.rows[3]["created"] = 105
        self.rows[2:2] = [command, summary]
        initial[2:] = list(map(display, self.rows[4:]))
        notice = {"kind": "context_notice", "data": {"after": initial[1]["id"],
                  "native_messages": [command["id"], summary["id"]], "text": "Compacted"}}
        self.seed(messages=initial, events=[notice])
        choice = self.choice(1)
        plan = self.review(choice)
        self.assertTrue(plan["adjusted"] and plan["context_notice"], plan)
        self.assertEqual(plan["retained"], 2)
        self.assertEqual(plan["retained_native"], 4)
        branch = self.commit(choice, plan)
        child = self.chat.saved(branch["id"])
        self.assertEqual(child["events"], [notice])
        self.assertEqual(self.stored_rows(child["locator"]["session_id"]), self.rows[:4])
        reopened = self.open(branch["id"])
        self.assertEqual([item["text"] for item in reopened["messages"]], ["First seed", "First answer"])
        self.assertEqual(reopened["context"]["notices"][0]["text"], "Compacted")

    def test_busy_and_import_provider_gate(self):
        self.seed(imported=True)
        choice = self.choice(1)
        with self.assertRaisesRegex(GooseError, "confirm a provider"):
            self.review({**choice, "providerSelection": {"local": True, "provider": "openai", "model": "fixture"}})
        self.record["needs_provider"] = False
        store_json(self.history.path(SOURCE), self.record)
        with self.chat.stores.bind(store_id=SOURCE):
            with self.assertRaisesRegex(GooseError, "still closing"):
                self.review(choice)
        self.assertEqual(self.review(choice)["retained"], 2)

    def check_branch_modes(self, mode):
        self.seed()
        store_json(self.history.path(SOURCE), {**self.record, "mode": mode})
        self.assertEqual(self.open()["mode"], mode)
        fork = self.choice(1)
        child = self.commit(fork, self.review(fork))["id"]
        edit = self.choice(2, "edit")
        recovery = self.commit(edit, self.review(edit), text="replacement", keepAttachments=False)["recovery"]
        self.ready()
        for identifier in (child, recovery):
            with self.subTest(branch=identifier):
                self.assertEqual(self.chat.saved(identifier)["mode"], mode)
                self.assertEqual(self.open(identifier)["mode"], mode)

    def test_chat_fork_and_before_edit_reopen_in_chat(self):
        self.check_branch_modes("chat")

    def test_agent_fork_and_before_edit_reopen_in_agent(self):
        self.check_branch_modes("agent")

    def test_fork_keeps_private_form_tool_policy(self):
        self.seed()
        for policy in (["native-private-tool"], True):
            record = self.chat.saved(SOURCE)
            store_json(self.history.path(SOURCE), {**record, "private_form_tools": policy})
            choice = self.choice(1)
            child = self.chat.saved(self.commit(choice, self.review(choice))["id"])
            self.assertEqual(child["private_form_tools"], policy)

    def test_fork_rpc_failure_cleans_anonymous_session(self):
        self.seed()
        choice = self.choice(1)
        plan = self.review(choice)
        (self.native_root / "fail-fork").touch()
        with self.assertRaisesRegex(GooseError, "Fork failed"):
            self.commit(choice, plan)
        child_id = self.calls("session/fork")[0][2]["child"]
        eventually(lambda: any(call[1] == child_id for call in self.calls("session/delete")))
        self.assertTrue(self.chat.cleanup_idle.wait(8))
        self.assertEqual([record["id"] for record in self.history.list()[0]], [SOURCE])
        self.assertEqual(self.stored_rows(NATIVE.session_id), self.rows)
        (self.native_root / "wrong-fork").touch()
        with self.assertRaisesRegex(GooseError, "exact reviewed"):
            self.commit(choice, plan)
        eventually(lambda: not self.history.cleanup_keys())

    def test_edit_failure_recovers_prefix_then_explicitly_retries(self):
        self.seed()
        store_json(self.history.path(SOURCE), {**self.record, "private_form_tools": True})
        self.open()
        edit = self.choice(2, "edit")
        plan = self.review(edit)
        verdict = self.commit(edit, plan, text="fail replacement", keepAttachments=False)
        recovered = self.ready()
        self.assertEqual([item["text"] for item in recovered["messages"]], ["First seed", "First answer"])
        self.assertEqual(recovered["edit_draft"]["text"], "fail replacement")
        recovery = self.chat.saved(verdict["recovery"])
        self.assertIs(recovery["private_form_tools"], True)
        self.assertEqual(self.stored_rows(recovery["locator"]["session_id"]), self.rows)
        self.assertEqual([item[1] for item in self.calls(TRUNCATE)], [NATIVE.session_id])
        self.assertEqual(len(self.calls("session/prompt")), 1)
        with self.assertRaisesRegex(GooseError, "discard"):
            self.chat.action({"session": SOURCE, "text": "unreviewed extra turn"}, "prompt")
        again = {"session": SOURCE, "generation": recovered["generation"], "action": "retry"}
        self.assertEqual(self.review(again)["text"], "fail replacement")
        self.commit(again, text="replacement succeeds", keepAttachments=False)
        finished = self.ready()
        self.assertIsNone(finished["edit_draft"])
        self.assertEqual(finished["messages"][2]["text"], "replacement succeeds")
        self.assertEqual([item[2]["ids"] for item in self.calls("session/prompt")],
                         [[msg["id"] for msg in self.rows[:2]]] * 2)
        self.assertEqual([item[1] for item in self.calls(TRUNCATE)], [NATIVE.session_id])

    def test_reopen_after_unknown_truncate_never_resends(self):
        self.seed()
        self.open()
        edit = self.choice(2, "edit")
        plan = self.review(edit)
        (self.native_root / "drop-truncate").touch()
        with self.assertRaisesRegex(GooseError, "replacement could not start"):
            self.commit(edit, plan, text="restore draft", keepAttachments=False)
        recovered = self.open()
        self.assertEqual([x["text"] for x in recovered["messages"]], ["First seed", "First answer"])
        self.assertEqual(recovered["edit_draft"]["text"], "restore draft")
        self.assertEqual(len(self.calls("session/prompt")), 0)
        self.assertEqual([call[1] for call in self.calls(TRUNCATE)], [NATIVE.session_id])

    def test_empty_prefix_and_reuse_text_preflight(self):
        self.rows[0]["content"].append({"type": "text", "text": "--- Resource: attachment:///note.txt ---\nhello\n---\n"})
        messages = list(map(display, self.rows))
        messages[0]["attachments"] = [{"kind": "text", "name": "note.txt", "mimeType": "text/plain"}]
        self.seed(messages=messages)
        self.open()
        edit = self.choice(0, "edit")
        plan = self.review(edit)
        self.assertEqual(plan["retained_native"], 0)
        self.commit(edit, plan, text="Edit first with text", keepAttachments=True)
        self.ready()
        self.assertEqual(self.calls("session/prompt")[0][2]["ids"], [])
        new = self.stored_rows(NATIVE.session_id)[0]["content"]
        self.assertEqual(new[1]["resource"]["text"], "hello")
        self.assertEqual([call[1] for call in self.calls(TRUNCATE)].count(NATIVE.session_id), 1)

    def test_audio_video_sidecars_independent_and_verified(self):
        messages = list(map(display, self.rows))
        refs = ("a" * 32, "b" * 32, "c" * 32)
        data = (b"RIFF....WAVEfixture", b"....ftypfixture", b"RIFF....WAVEother")
        labels = (("audio", "clip.wav", "audio/wav"), ("video", "clip.mp4", "video/mp4"),
                  ("audio", "excluded.wav", "audio/wav"))
        folder = self.chat.stores.chat_root(SOURCE, "attachments")
        folder.mkdir()
        for ref, blob, (kind, name, mime) in zip(refs, data, labels):
            index = 2 if ref == refs[-1] else 0
            self.rows[index]["content"].append({"type": "text", "text": "[[brilliance-media:" + ref + "]]"})
            messages[index].setdefault("attachments", []).append({"ref": ref, "kind": kind, "name": name,
                                                                  "mimeType": mime, "size": len(blob)})
            (folder / ref).write_bytes(blob)
        self.seed(messages=messages)
        fork = self.choice(1)
        result = self.commit(fork, self.review(fork))
        child_folder = self.chat.stores.chat_root(result["id"], "attachments")
        self.assertEqual({path.name for path in child_folder.iterdir()}, set(refs[:2]))
        self.open(result["id"])
        forwarded = [{"role": "user", "content": [{"type": "text", "text": block["text"]}
                                                  for block in self.rows[0]["content"]]}]
        self.chat.current.forward_attachments(forwarded)
        self.assertEqual([part["type"] for part in forwarded[0]["content"]], ["text", "audio_url", "video_url"])
        self.assertIn(base64.b64encode(data[1]).decode(), forwarded[0]["content"][2]["video_url"]["url"])
        self.open()
        edit = self.choice(2, "edit")
        result = self.commit(edit, self.review(edit), text="new prompt without suffix media", keepAttachments=False)
        self.ready()
        self.assertFalse((folder / refs[-1]).exists())
        self.assertEqual(self.chat.stores.chat_root(result["recovery"], "attachments", refs[-1]).read_bytes(), data[-1])

    def test_expiry_in_both_branch_orders(self):
        self.seed()
        fork = self.choice(1)
        one = self.commit(fork, self.review(fork))["id"]
        two = self.commit(fork, self.review(fork))["id"]
        for identifier in (one, SOURCE, two):
            record = self.chat.saved(identifier)
            store_json(self.history.path(identifier), {**record, "updated": 0})
            self.chat.saved()
            eventually(lambda: not self.history.path(identifier).exists() and not self.history.cleanup_keys())
            self.assertEqual(self.workspace.exists(), identifier != two)
            self.assertEqual(self.native_root.exists(), identifier != two)

    def test_malformed_conversation_journal_does_not_stall_cleanup(self):
        self.seed()
        bad_key = "a" * 32
        with self.history.locked():
            self.history.cleanup_write(bad_key, {"intent": "conversation-edit", "locator": None, "source": None})
            self.history.cleanup_write("b" * 32, {"intent": "conversation-edit", "locator": NATIVE.json(),
                                                  "source": "9" * 32})
            self.history.cleanup_write("c" * 32, {"intent": "conversation-copy", "store_id": SOURCE})
        with self.chat.lock:
            self.chat.expire()
        self.assertTrue(self.chat.cleanup_idle.wait(8))
        with self.chat.lock:
            self.assertFalse(self.chat.collecting)
        record = self.chat.saved(SOURCE)
        store_json(self.history.path(SOURCE), {**record, "updated": 0})
        self.chat.saved()
        eventually(lambda: not self.history.path(SOURCE).exists())
        self.assertTrue(self.chat.cleanup_idle.wait(8))
        self.assertTrue({bad_key, "b" * 32, "c" * 32}.issubset(self.history.cleanup_keys()))
        with self.chat.lock:
            self.assertFalse(self.chat.collecting)

    def test_collect_resets_idle_state_after_unexpected_error(self):
        with self.chat.lock:
            self.chat.collecting = True
            self.chat.cleanup_idle.clear()
        original = self.chat.conversation.collect_abandoned

        def fail():
            raise RuntimeError("fixture unexpected error")

        self.chat.conversation.collect_abandoned = fail
        try:
            with self.assertRaisesRegex(RuntimeError, "fixture unexpected error"):
                self.chat.collect()
        finally:
            self.chat.conversation.collect_abandoned = original
        self.assertTrue(self.chat.cleanup_idle.is_set())
        with self.chat.lock:
            self.assertFalse(self.chat.collecting)


if __name__ == "__main__":
    unittest.main()
