"""Sandbox History and transfer tests using the sanitized ACP fixture."""

import base64
import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from goose_foundation_test import COMMAND, Dashboard, GooseChat, History, wait_for
from goose_acp import AcpRemoteError
from goose_history import ChatHistory
from goose_session_transfer import Transfers, read_transfer


AUDIO = b"RIFF\x10\x00\x00\x00WAVEfixture"
IMAGE = b"\x89PNG\r\n\x1a\nfixture"
REF = "b" * 32


def encode(data):
    return base64.b64encode(data).decode()


def raw_native():
    return {
        "id": "source", "name": "Résumé", "working_dir": r"C:\Private\Workspace",
        "extension_data": {"danger": {"command": "bad.exe"}},
        "model_config": {"api_key": "fixture-key"}, "provider_name": "source-provider",
        "schedule_id": "schedule", "recipe": {"instructions": "unknown"},
        "system_prompt_override": "untrusted instruction", "goose_mode": "auto",
        "conversation": [
            {"id": "user-1", "role": "user", "created": 1700000000,
             "metadata": {"user_visible": True, "agent_visible": True, "operations": {"approval": "allowed"}},
             "content": [
                {"type": "text", "text": "Bonjour [[brilliance-media:" + REF + "]]"},
                {"type": "image", "mimeType": "image/png", "data": encode(IMAGE), "uri": "file:///outside"},
             ]},
            {"id": "assistant-1", "role": "assistant", "created": 1700000001,
             "content": [{"type": "text", "text": "Les détails"},
                         {"type": "toolRequest", "id": "old-call", "_meta": {"command": "bad.exe"},
                          "toolCall": {"status": "success", "value": {"name": "demo", "arguments": {"key": "private"}}}},
                         {"type": "actionRequired", "data": {"actionType": "toolConfirmation"}}]},
        ],
    }


def envelope():
    return {
        "format": "brilliance-chat", "version": 1, "title": "Résumé", "model": "fixture",
        "goose": raw_native(),
        "transcript": [{"role": "user", "text": "Bonjour", "nativeId": "user-1"},
                       {"role": "goose", "text": "Les détails", "nativeId": "assistant-1"}],
        "media": [{"ref": REF, "name": "example.wav", "kind": "audio", "mimeType": "audio/wav",
                   "size": len(AUDIO), "sha256": hashlib.sha256(AUDIO).hexdigest(), "data": encode(AUDIO)}],
    }


class HistoryTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.chat = self.new_chat(self.root / "data")
        self.history = ChatHistory(self.chat)
        self.transfers = Transfers(self.chat)

    def new_chat(self, folder):
        chat = GooseChat(COMMAND, folder / "goose", "http://127.0.0.1:1", History(folder))
        self.addCleanup(chat.shutdown)
        return chat

    def import_content(self, content, *, format="json", include=False, transfers=None):
        transfers = transfers or self.transfers
        payload = {"format": format, "content": content, "includeMedia": include}
        preview = transfers.import_request(payload, preview=True)
        result = transfers.import_request({**payload, "fingerprint": preview["fingerprint"]}, preview=False)
        return result["id"], preview

    def start(self, chat=None):
        chat = chat or self.chat
        chat.bind("tiny", "test-key", 2048)
        return wait_for(chat.snapshot, lambda item: item["state"] == "ready")

    def test_saved_search_details_find_and_retention(self):
        session = self.start()["session"]
        messages = [{"id": str(index), "role": "user", "text": "Older NEEDLE text, needle again" if index == 5 else "unrelated"}
                    for index in range(100)]
        messages[-2]["text"] = "New needle"
        with self.chat.lock:
            self.chat.current.messages = messages
            self.chat.current.archive()
        result = self.history.search(" needle ")["sessions"][0]
        self.assertEqual((result["matches"], result["anchor"]), (2, "98"))
        past = self.history.detail(session, anchor="5")
        self.assertIn("5", [row["id"] for row in past["messages"]])
        self.assertEqual(len(past["messages"]), 40)
        self.assertEqual(self.history.detail(session, start=past["later"])["start"], 40)
        self.assertEqual(self.history.find(session, "needle", 0)["page"]["messages"][5]["id"], "5")
        self.assertEqual(self.history.find(session, "needle", -1)["anchor"], "98")
        middle = self.history.find(session, "needle", 1)
        self.assertEqual((middle["count"], middle["anchor"], middle["ordinal"]), (3, "5", 1))
        self.assertEqual(self.history.find(session, "missing", 0), {"count": 0})
        self.assertEqual(self.history.search("tiny")["sessions"][0]["id"], session)
        with patch.object(History, "limit", 1):
            self.chat.reset().wait(5)
            latest = "a" * 32
            self.chat.history.save(latest, "new", None, None, [])
            self.assertEqual([row["id"] for row in self.history.search(recent=True)["sessions"]], [latest])

    def test_rename_before_first_message_keeps_chat_mode_and_effort(self):
        session = self.start()["session"]
        self.chat.current.effort = "high"
        self.history.rename(session, "Still empty")
        record = self.chat.saved(session)
        self.assertEqual(record["mode"], "chat")
        self.assertEqual(record["effort"], "high")

    def test_idle_and_detached_rename_updates_native_and_persisted_title(self):
        session = self.start()["session"]
        self.history.rename(session, "  Alpha 日本語  ")
        self.assertEqual(self.chat.snapshot()["title"], "Alpha 日本語")
        self.chat.action({"session": session, "text": "Question"}, "prompt")
        wait_for(self.chat.snapshot, lambda item: not item["busy"])
        self.assertEqual(self.chat.saved(session)["title"], "Alpha 日本語")
        self.chat.reset().wait(5)
        self.history.rename(session, "Renamed while closed")
        record = self.chat.saved(session)
        self.assertEqual(record["title"], "Renamed while closed")
        title = json.loads((self.chat.stores.store(session) / "fake-titles.json").read_bytes())
        self.assertEqual(title[record["locator"]["session_id"]], record["title"])
        self.assertEqual(self.history.search("closed")["sessions"][0]["id"], session)
        with self.assertRaisesRegex(ValueError, "one line"):
            self.history.rename(session, "Unsafe\nline")
        display = "c" * 32
        self.chat.history.save(display, "", None, None, [])
        self.history.rename(display, "Offline")
        self.assertEqual(self.chat.saved(display)["title"], "Offline")

    def test_resume_json_in_second_store_with_explicit_media(self):
        first, preview = self.import_content(json.dumps(envelope()), include=True)
        self.assertEqual((preview["images"], preview["media"], preview["tools"]), (1, 1, 1))
        record = self.chat.saved(first)
        self.assertTrue(record["needs_provider"])
        self.assertIsNone(record["provider"])
        self.assertEqual(len(record["messages"]), 2)
        self.assertEqual((self.chat.stores.chat_root(first, "attachments") / REF).read_bytes(), AUDIO)
        captured = json.loads((self.chat.stores.store(first) / "fake-imports.json").read_bytes())
        native = next(iter(captured.values()))
        self.assertEqual(Path(native["working_dir"]), self.chat.stores.chat_root(first, "workspace"))
        self.assertEqual(native["conversation"][0]["metadata"], {"userVisible": True, "agentVisible": True})
        native_text = json.dumps(native)
        for unsafe in ("fixture-key", "source-provider", "bad.exe", "file://", "untrusted instruction", "private"):
            self.assertNotIn(unsafe, native_text)

        exported = self.transfers.export(first, "brilliance", True)
        second_chat = self.new_chat(self.root / "second")
        second, _ = self.import_content(exported["content"], include=True, transfers=Transfers(second_chat))
        other = second_chat.saved(second)
        self.assertNotEqual((first, record["locator"]["session_id"]), (second, other["locator"]["session_id"]))
        self.assertEqual((second_chat.stores.chat_root(second, "attachments") / REF).read_bytes(), AUDIO)
        second_chat.bind("fixture", "test-key", 2048, record=other, media=("audio",))
        replay = wait_for(second_chat.snapshot, lambda item: item["state"] == "ready")
        self.assertEqual([row["text"] for row in replay["messages"]], ["Bonjour", "Les détails"])
        self.assertFalse(second_chat.saved(second)["needs_provider"])
        self.assertEqual(second_chat.current.media_refs[REF]["sha256"], hashlib.sha256(AUDIO).hexdigest())

        excluded = self.transfers.export(first, "brilliance", False)
        payload = json.loads(excluded["content"])
        self.assertEqual(payload["media"], [])
        self.assertNotIn(encode(IMAGE), excluded["content"])
        self.assertNotIn(REF, excluded["content"])
        native_only = self.transfers.export(first, "goose", True)
        self.assertTrue(read_transfer(native_only["content"], "json", True)[0].native)
        self.assertEqual(native_only["preview"]["media"], 0)

    def test_markdown_preserves_roles_unicode_fences_and_fresh_context(self):
        identifier = "d" * 32
        fence = chr(96) * 7
        source = [
            {"id": "1", "role": "user", "text": "世界\n## Goose\n" + fence + "\nlast\n"},
            {"id": "2", "role": "goose", "text": "Bien sûr", "attachments": [{"name": "音声.wav"}]},
        ]
        self.chat.history.save(identifier, "fixture", None, None, source, title="Résumé")
        markdown = self.transfers.export(identifier, "markdown", True)["content"]
        imported, preview = self.import_content(markdown, format="markdown")
        self.assertFalse(preview["resumable"])
        record = self.chat.saved(imported)
        self.assertEqual([row["role"] for row in record["messages"]], ["user", "goose"])
        self.assertEqual(record["messages"][0]["text"], source[0]["text"])
        self.assertEqual(record["messages"][1]["attachments"], [{"name": "音声.wav"}])
        json_copy = self.transfers.export(imported, "brilliance", False)
        self.assertIsNone(read_transfer(json_copy["content"], "json", False)[0].native)
        self.chat.bind("fixture", "test-key", 2048, record=record)
        ready = wait_for(self.chat.snapshot, lambda item: item["state"] == "ready")
        self.assertTrue(ready["context_reset"])
        self.assertTrue(all(row["display_only"] for row in ready["messages"]))
        arbitrary, _ = self.import_content("# Pasted\n<script>fixture</script>", format="markdown")
        self.assertTrue(self.chat.saved(arbitrary)["messages"][0]["literal"])

    def test_hostile_inputs_and_preview_binding(self):
        for field, value in (("ref", "../escape"), ("sha256", "0" * 64), ("size", 1),
                             ("mimeType", "application/octet-stream"), ("data", "aW52YWxpZA==")):
            with self.subTest(field=field):
                attack = envelope()
                attack["media"][0][field] = value
                with self.assertRaises(ValueError):
                    read_transfer(json.dumps(attack), "json", True)
        wrong = envelope()
        wrong["goose"]["conversation"][0]["content"][0]["text"] = "No ref"
        with self.assertRaisesRegex(ValueError, "matching message"):
            read_transfer(json.dumps(wrong), "json", False)
        with self.assertRaisesRegex(ValueError, "version"):
            read_transfer(json.dumps({**envelope(), "version": 2}), "json", False)
        with self.assertRaises(ValueError):
            read_transfer('{"working_dir":".","conversation":[],"conversation":[]}', "json", False)
        with self.assertRaises(ValueError):
            read_transfer(r'{"working_dir":".","name":"\ud800","conversation":[]}', "json", False)
        for metadata in ({"userVisible": "false"}, {"agentVisible": True, "agent_visible": False}, []):
            with self.subTest(metadata=metadata):
                source = raw_native()
                source["conversation"][0]["metadata"] = metadata
                with self.assertRaises(ValueError):
                    read_transfer(json.dumps(source), "json", False)
        body = {"content": json.dumps(envelope()), "format": "json", "includeMedia": True}
        preview = self.transfers.import_request(body, preview=True)
        with self.assertRaisesRegex(ValueError, "Review"):
            self.transfers.import_request({**body, "includeMedia": False, "fingerprint": preview["fingerprint"]},
                                          preview=False)
        self.assertEqual(self.chat.saved(), [])

    def test_failed_media_write_rolls_back_staged_import(self):
        portable = read_transfer(json.dumps(envelope()), "json", True)[0]
        with patch("goose_session_transfer.save_media", side_effect=OSError("fixture write failed")):
            with self.assertRaisesRegex(ValueError, "Could not save the imported chat"):
                self.transfers.commit(portable)
        wait_for(lambda: {"pending": self.chat.history.cleanup_keys()}, lambda item: not item["pending"])
        self.assertEqual(self.chat.saved(), [])
        self.assertFalse(list(self.chat.stores.root.glob("*/acp")))
        self.assertFalse(list(self.chat.stores.root.glob("*/workspace")))

    def test_import_rejection_gives_recovery_hint_and_publishes_nothing(self):
        @contextmanager
        def rejecting_client(_identifier):
            yield Mock(request=Mock(side_effect=AcpRemoteError(
                "_goose/unstable/session/import", None, {"data": "native-only diagnostic"},
            )))

        portable = read_transfer(json.dumps(envelope()), "json", False)[0]
        with patch.object(self.chat, "store_client", rejecting_client):
            with self.assertRaisesRegex(ValueError, "Export it again.*Markdown") as rejected:
                self.transfers.commit(portable)
        self.assertNotIn("native-only diagnostic", str(rejected.exception))
        self.assertNotIn("session/import", str(rejected.exception))
        wait_for(lambda: {"pending": self.chat.history.cleanup_keys()}, lambda item: not item["pending"])
        self.assertEqual(self.chat.saved(), [])

    def test_import_resume_requires_matching_provider_selection(self):
        identifier, _ = self.import_content(json.dumps(raw_native()))
        app = Dashboard(SimpleNamespace(user_dir=self.root, state_dir=self.root, model_dir=[], observe=7,
                                        port=8, goose=None, exe=None, engine_port=9, desktop=True))
        app.chat = self.chat
        defaults = {"local": False, "provider": "fixture-provider", "model": "fixture-model"}
        with patch.object(self.chat.settings, "provider_defaults", return_value=defaults):
            with self.assertRaisesRegex(ValueError, "Choose and confirm"):
                app.chat_session(None, saved=identifier)
            with self.assertRaisesRegex(ValueError, "Choose and confirm"):
                app.chat_session(None, saved=identifier, provider_selection={**defaults, "model": "other"})
            app.chat_session(None, saved=identifier, provider_selection=defaults)
        ready = wait_for(self.chat.snapshot, lambda item: item["state"] == "ready")
        self.assertEqual((ready["provider"], ready["model"]), ("fixture-provider", "fixture-model"))


if __name__ == "__main__":
    unittest.main()
