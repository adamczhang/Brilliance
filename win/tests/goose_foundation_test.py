"""ACP transport, projection, history and lifecycle fixtures with no real Goose state."""

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from dashboard import Dashboard, Server
from goose_acp import Acp, AcpDisconnected, AcpTimeout, initialize
from goose_chat import GooseChat
from goose_events import Projection, reconcile
from goose_runtime_contract import SchedulerEndpoint
from goose_sessions_store import Locator, SessionStores
from goose_settings import private_environment
from history import History
from user_data import store_json


COMMAND = [sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_acp_fixture.py"))]
CUSTOM = "_goose/unstable/session/update"


def wait_for(snapshot, condition):
    limit = time.monotonic() + 6
    while time.monotonic() < limit:
        value = snapshot()
        if condition(value):
            return value
        time.sleep(.015)
    raise AssertionError(snapshot())


class FoundationTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)

    def chat(self):
        chat = GooseChat(COMMAND, self.root / "goose", "http://127.0.0.1:1", History(self.root))
        self.addCleanup(chat.shutdown)
        return chat

    def test_fragmented_interleaved_transport_expiry_and_disconnect(self):
        events = []
        acp = Acp(COMMAND, self.root, private_environment(self.root), lambda _, event: events.append(event))
        self.addCleanup(acp.close)
        initialize(acp)
        first = acp.begin("test/interleave", {})
        second = acp.begin("test/interleave", {})
        self.assertEqual(acp.reply("test/interleave", *second, 3)["value"], "second")
        self.assertEqual(acp.reply("test/interleave", *first, 3)["value"], "first")
        with self.assertRaises(AcpTimeout):
            acp.request("test/timeout", {}, .03)
        self.assertEqual(acp.request("test/late", {}, 3)["value"], "current")
        with self.assertRaises(AcpDisconnected):
            acp.request("test/exit", {"sessionId": "fixture"}, 3)
        acp.close()
        self.assertEqual(events, [None])
        self.assertEqual(acp.pending, {})

    def test_callback_is_scoped_and_finishes_at_most_once(self):
        acp = Acp(COMMAND, self.root, private_environment(self.root), lambda *_: None)
        self.addCleanup(acp.close)
        cancel = {"result": {"outcome": {"outcome": "cancelled"}}}
        callback = acp.register_callback(5, "a", cancel, 10)
        self.assertIsNotNone(callback)
        self.assertIsNone(acp.register_callback(5, "b", cancel, 10))
        acp.cancel_scope("b")
        self.assertIn(5, acp.callbacks)
        acp.cancel_scope("a")
        self.assertFalse(acp.answer(callback, cancel))
        expiry = acp.register_callback("next", "a", cancel, .01)
        wait_for(lambda: tuple(acp.callbacks), lambda pending: not pending)
        self.assertFalse(acp.answer(expiry, cancel))

    def test_resume_replays_before_reply_keeps_identity_and_accepts_idle_config(self):
        chat = self.chat()
        history = chat.history
        identifier = "1" * 32
        native = chat.stores.store(identifier)
        native.mkdir(parents=True)
        (native / "fake-native.json").write_text(json.dumps({
            "old-session": [["user", "Old question", "u1", 11], ["agent", "Old answer", "a1", 12]],
        }), encoding="utf-8")
        legacy_media = native / "attachments"
        legacy_media.mkdir()
        ref = "3" * 32
        media = b"RIFF....WAVEfixture"
        (legacy_media / ref).write_bytes(media)
        chat.history.folder.mkdir()
        created = int(time.time() * 1000)
        messages = [{"id": "old-1", "role": "user", "text": "Old question", "time": 1,
                     "attachments": [{"ref": ref, "name": "legacy.wav", "mimeType": "audio/wav", "kind": "audio"}]},
                    {"id": "old-2", "role": "goose", "text": "Old answer", "time": 2},
                    {"id": "old-3", "role": "user", "text": "Interrupted", "time": 3, "status": "interrupted"}]
        store_json(history.path(identifier), {"schema": 1, "id": identifier, "model": "fixture", "workspace": None,
                                              "title": "Legacy title", "acp_session": "old-session",
                                              "created": 7, "updated": created, "messages": messages})
        record = chat.saved(identifier)
        self.assertEqual(record["locator"], {"store_id": identifier, "session_id": "old-session"})
        chat.bind("fixture", "", 4096, record=record, media=("audio",))
        snapshot = wait_for(chat.snapshot, lambda status: status["state"] == "ready")
        self.assertEqual([item["id"] for item in snapshot["messages"]], ["old-1", "old-2", "old-3"])
        self.assertEqual(snapshot["messages"][0]["anchor"], {"message_id": "u1", "created": 11})
        self.assertTrue(snapshot["messages"][2]["display_only"])
        self.assertEqual(snapshot["projection"]["config_options"][0]["currentValue"], "fixture")
        self.assertEqual(snapshot["projection"]["message_usage"]["a1"]["outputTokens"], 2)
        self.assertEqual(chat.saved(identifier)["updated"], created)
        chat.idle(lambda session: session.acp.request("session/set_mode", {
            "sessionId": session.session_id, "modeId": "approve"}, 3), chat_id=identifier, expected_generation=0)
        self.assertEqual(chat.snapshot()["projection"]["mode"]["currentModeId"], "approve")

        # The native record still contains marker references to the 0.4.2 directory.
        inputs = [{"role": "user", "content": f"[[brilliance-media:{ref}]]"}]
        chat.current.forward_attachments(inputs)
        self.assertEqual(inputs[0]["content"][0]["type"], "audio_url")
        chat.action({"session": identifier, "text": "permission"}, "prompt")
        prompt = wait_for(chat.snapshot, lambda x: x["tools"] and "permission" in x["tools"][-1])
        permission = prompt["tools"][-1]["permission"]
        self.assertEqual(prompt["projection"]["info"]["activeRunId"], "run-fixture")
        chat.action({"session": identifier, "request": permission["id"], "option": "once"}, "permission")
        done = wait_for(chat.snapshot, lambda status: not status["busy"])
        self.assertEqual(done["messages"][-1]["text"], "Fixture answer")
        self.assertEqual(done["messages"][-1]["anchor"]["message_id"], "a2")
        self.assertEqual(done["generation"], 1)
        with self.assertRaisesRegex(ValueError, "changed"):
            history.save(identifier, "fixture", None, Locator.read(record["locator"]), messages, expected_generation=0)

    def test_disconnect_keeps_locator_and_stop_retires_partial_context(self):
        chat = self.chat()
        chat.bind("fixture", "", 4096)
        first = wait_for(chat.snapshot, lambda s: s["projection"]["config_options"] and
                         s["projection"]["config_options"][0]["currentValue"] == "updated-idle")
        identifier = first["session"]
        self.assertEqual(first["projection"]["commands"][0]["name"], "compact")
        chat.action({"session": identifier, "text": "hello"}, "prompt")
        wait_for(chat.snapshot, lambda s: not s["busy"])
        initial = chat.saved(identifier)["locator"]
        chat.action({"session": identifier, "text": "disconnect"}, "prompt")
        lost = wait_for(chat.snapshot, lambda s: not s["busy"] and s["failure"] == "disconnected")
        self.assertEqual(chat.saved(identifier)["locator"], initial)
        self.assertTrue(lost["messages"][-1]["display_only"])
        chat.bind("fixture", "", 4096, record=chat.saved(identifier))
        ready = wait_for(chat.snapshot, lambda s: s["state"] == "ready")
        self.assertFalse(ready["context_reset"])
        self.assertEqual(chat.saved(identifier)["locator"], initial)
        self.assertEqual([m["text"] for m in ready["messages"]], ["hello", "Fixture answer", "disconnect"])
        chat.action({"session": identifier, "text": "permission"}, "prompt")
        pending = wait_for(chat.snapshot, lambda s: s["tools"] and "permission" in s["tools"][-1])
        self.assertTrue(pending["cancel_resets_context"])
        chat.action({"session": identifier}, "stop")
        stopped = wait_for(chat.snapshot, lambda s: s["state"] == "ready" and s["context_reset"])
        self.assertFalse(stopped["cancel_resets_context"])
        self.assertEqual(stopped["messages"][-1]["status"], "cancelled")
        self.assertNotEqual(chat.saved(identifier)["locator"], initial)

    def test_deleted_chat_cannot_be_reopened_from_stale_snapshot(self):
        chat = self.chat()
        identifier = "5" * 32
        chat.history.save(identifier, "fixture", None, None, [{"id": "old", "role": "user", "text": "Old"}])
        stale = chat.saved(identifier)
        chat.history.delete(identifier)
        chat.bind("fixture", "", 1, record=stale)
        failed = wait_for(chat.snapshot, lambda s: s["state"] == "failed")
        self.assertIn("saved chat changed", failed["error"])
        self.assertIsNone(chat.history.read(identifier)[0])

    def test_absent_native_session_keeps_display_without_reusing_context(self):
        chat = self.chat()
        identifier = "4" * 32
        chat.history.save(identifier, "fixture", None, Locator(identifier, "missing"),
                          [{"id": "old", "role": "user", "text": "Original"}])
        chat.bind("fixture", "", 1, record=chat.saved(identifier))
        snapshot = wait_for(chat.snapshot, lambda s: s["state"] == "ready")
        self.assertTrue(snapshot["context_reset"])
        self.assertTrue(snapshot["messages"][0]["display_only"])
        self.assertTrue(chat.saved(identifier)["locator"]["session_id"].startswith("native-"))

    def test_crash_journal_replays_and_keeps_fork_store_and_workspace(self):
        history = History(self.root)
        stores = SessionStores(self.root / "goose")
        source, fork = "1" * 32, "2" * 32
        origin = Locator(source, "origin")
        branch = Locator(source, "branch")
        messages = [{"id": "a", "role": "user", "text": "fixture"}]
        history.save(source, "fixture", None, origin, messages)
        history.save(fork, "fixture", None, branch, messages, workspace_id=source)
        stores.store(source).mkdir(parents=True)
        workspace = stores.chat_root(source, "workspace")
        workspace.mkdir()
        (workspace / "keep.txt").touch()
        fake_delete = Mock()
        with patch.object(history, "remove", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                history.delete(source)
        reopened = History(self.root)
        self.assertIsNone(reopened.read(source)[0])
        with stores.bind(chat_id=fork, store_id=source, workspace_id=source):
            stores.collect(reopened, fake_delete)
            fake_delete.assert_not_called()
        stores.collect(reopened, fake_delete)
        fake_delete.assert_called_once_with(origin)
        self.assertTrue(workspace.is_dir())
        self.assertTrue(stores.store(source).is_dir())
        reopened.delete(fork)
        fake_delete.side_effect = OSError("interrupted native request")
        stores.collect(reopened, fake_delete)
        self.assertTrue(reopened.cleanup_keys())
        fake_delete.side_effect = None
        stores.collect(History(self.root), fake_delete)
        self.assertEqual(fake_delete.call_args.args, (branch,))
        self.assertFalse(stores.store(source).exists())
        self.assertFalse(workspace.exists())

    def test_sqlite_backup_and_timestamps_survive_migration(self):
        history = History(self.root)
        identifier = "a" * 32
        with closing(sqlite3.connect(history.legacy)) as db, db:
            db.execute("CREATE TABLE chats (id, title, model, workspace, acp_session, messages, created, updated)")
            db.execute("INSERT INTO chats VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (identifier, "title", "fixture", None, "native", "[]", 19, int(time.time() * 1000)))
        record, _ = history.read(identifier)
        self.assertEqual((record["schema"], record["created"], record["locator"]["store_id"]), (2, 19, identifier))
        self.assertTrue(history.legacy.with_name("history.sqlite3.schema-0.bak").is_file())

    def test_private_escape_blocks_cleanup_and_preserves_selected_folder(self):
        history = History(self.root)
        stores = SessionStores(self.root / "goose")
        identifier = "b" * 32
        external = self.root / "chosen"
        external.mkdir()
        (external / "keep.txt").touch()
        history.save(identifier, "fixture", str(external), None, [{"role": "user", "text": "fixture"}])
        stores.chat_root(identifier).mkdir(parents=True)
        if os.name == "nt":
            import subprocess
            result = subprocess.run(["cmd", "/c", "mklink", "/J", str(stores.chat_root(identifier, "acp")), str(external)],
                                    capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            stores.chat_root(identifier, "acp").symlink_to(external, target_is_directory=True)
        history.delete(identifier)
        delete = Mock()
        stores.collect(history, delete)
        self.assertTrue((external / "keep.txt").is_file())
        self.assertTrue(history.cleanup_keys())
        delete.assert_not_called()

    def test_loopback_registration_settings_and_scheduler_drain(self):
        app = Dashboard(SimpleNamespace(user_dir=self.root, state_dir=self.root, model_dir=[], observe=7,
                                        exe=None, goose=None, port=0, engine_port=7))
        app.chat.settings.command = COMMAND
        self.assertEqual(app.chat.settings.provider_defaults()["provider"], "fixture-provider")
        config_before = app.chat.settings.config.read_bytes()
        self.assertEqual(app.chat.settings.app_settings()["schema"], 1)
        self.assertEqual(app.chat.settings.config.read_bytes(), config_before)
        app.register_feature_route("POST", "/api/goose/test", lambda _, payload: {"echo": payload["text"]})
        app.register_feature_asset("goose_fixture.css")
        with self.assertRaises(ValueError):
            app.register_feature_route("POST", "/api/goose/test", Mock())
        self.assertNotIn("fixture-only", repr(SchedulerEndpoint("http://127.0.0.1:81", "fixture-only")))
        with self.assertRaises(ValueError):
            SchedulerEndpoint("http://0.0.0.0:81", "fixture-only")
        with Server(0, app) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                with_headers = {"X-Brilliance-Dashboard": "1", "Content-Type": "application/json"}
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                for headers, code in (({}, 403), (with_headers, 200)):
                    conn.request("POST", "/api/goose/test", '{"text":"fixture"}', headers)
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, code)
                    if code == 200:
                        self.assertEqual(json.loads(reply.read()), {"echo": "fixture"})
                    else:
                        reply.read()
                conn.close()
            finally:
                server.shutdown()
                worker.join()
        runtime = Mock()
        app.register_goose_runtime(runtime)
        runtime.drain.side_effect = [False, True]
        self.assertFalse(app.start_drain())
        runtime.stop.assert_not_called()
        self.assertTrue(app.start_drain())
        runtime.stop.assert_called_once()

    def test_all_tagged_projection_kinds_and_opaque_fields_are_bounded(self):
        engine = Projection(lambda text, limit=None: text[:limit])
        def update(tag, **fields):
            engine.apply(CUSTOM if tag in ("status_message", "message_usage", "live_voice_interaction_ended")
                         else "session/update", {"sessionUpdate": tag, **fields})

        update("user_message_chunk", messageId="user", content={"type": "image", "mimeType": "image/png", "data": "omit"})
        update("agent_message_chunk", messageId="agent", content={"type": "text", "text": "answer"})
        update("agent_thought_chunk", messageId="agent", content={"type": "text", "text": "thought", "signature": "omit"})
        update("tool_call", toolCallId="tool", title="Fixture", kind="read")
        update("tool_call_update", toolCallId="tool", status="completed", rawOutput={"opaque": "omit"},
               content=[{"type": "diff", "path": "notes", "oldText": "a", "newText": "b"}])
        update("plan", entries=[{"content": "plan", "priority": "medium", "status": "pending"}])
        update("config_option_update", configOptions=[{"id": "provider", "type": "select", "currentValue": "local"}])
        update("current_mode_update", currentModeId="approve")
        update("available_commands_update", availableCommands=[{"name": "compact", "input": {"hint": "arg"}}])
        update("session_info_update", title="Title", _meta={"goose": {"activeRunId": "run",
                                                                      "queuedSteer": {"messageId": "steer1"}}})
        update("usage_update", used=20, size=25, cost={"amount": 2, "currency": "USD"})
        engine.apply(CUSTOM, {"sessionUpdate": "usage_update", "contextLimit": 128, "accumulatedCost": .3})
        update("status_message", status={"type": "progress", "message": "Working"})
        update("message_usage", messageId="agent", usage={"outputTokens": 3})
        update("live_voice_interaction_ended", interactionId="voice", outcome="stopped")
        for i in range(40):
            update("future_" + str(i), danger="omit")
        snapshot = engine.snapshot()
        self.assertEqual(engine.messages[0]["blocks"], [{"type": "image", "mimeType": "image/png"}])
        self.assertEqual(engine.tools["tool"]["title"], "Fixture")
        self.assertEqual(engine.tools["tool"]["content"][0]["type"], "diff")
        for field in ("plan", "config_options", "mode", "commands", "info", "usage", "status", "thoughts",
                      "message_usage", "live_voice", "unknown_updates"):
            self.assertTrue(snapshot[field], field)
        self.assertEqual(snapshot["info"]["queuedMessageId"], "steer1")
        self.assertEqual(len(snapshot["unknown_updates"]), 32)
        self.assertNotIn("omit", json.dumps([engine.messages, engine.tools, snapshot]))

    def test_text_attachment_replay_preserves_labels_without_exposing_file_bytes(self):
        projection = Projection(lambda text, limit=None: text[:limit])
        for text in ("Question", "--- Resource: attachment:///notes.txt ---\nfile content\n---\n"):
            projection.apply("session/update", {
                "sessionUpdate": "user_message_chunk", "messageId": "native",
                "content": {"type": "text", "text": text},
            })
        previous = [{"id": "old", "role": "user", "text": "Question",
                     "attachments": [{"name": "notes.txt", "mimeType": "text/plain", "kind": "text"}]}]
        rows = reconcile(previous, projection.messages)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "old")
        self.assertEqual(rows[0]["attachments"], previous[0]["attachments"])
        self.assertNotIn("file content", json.dumps(rows))

    def test_idle_setting_lease_blocks_prompt_and_generation_gates_relay(self):
        chat = self.chat()
        chat.bind("fixture", "", 1, engine_generation=7)
        wait_for(chat.snapshot, lambda s: s["state"] == "ready")
        session = chat.current
        self.assertIs(chat.provider_session(session.token, 7), session)
        self.assertIsNone(chat.provider_session(session.token, 8))
        def operation(active):
            with self.assertRaisesRegex(ValueError, "current turn"):
                chat.action({"session": active.id, "text": "blocked"}, "prompt")
            return "done"

        self.assertEqual(chat.idle(operation, expected_generation=0), "done")

    def test_ambiguous_legacy_messages_do_not_gain_native_ids(self):
        old = [{"id": str(i), "role": "user", "text": "same"} for i in range(2)]
        native = [{"id": "native", "role": "user", "text": "same", "anchor": {"message_id": "n", "created": 2}}]
        result = reconcile(old, native)
        self.assertEqual([row["id"] for row in result if row.get("display_only")], ["0", "1"])
        self.assertFalse(any("anchor" in row for row in result if row.get("display_only")))


if __name__ == "__main__":
    unittest.main()
