"""Context usage and manual compaction with the stage 1 ACP wire fixture."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from goose_foundation_test import COMMAND, CUSTOM, wait_for
from attachments import GooseError
from goose_chat import GooseChat
from goose_context import REPORT, compact, report
from goose_events import Projection
from history import History


class ContextTests(unittest.TestCase):
    def conversation(self, scenario, *, local=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        chat = GooseChat(COMMAND, root / "goose", "http://127.0.0.1:1", History(root))
        self.addCleanup(chat.shutdown)
        chat.bind("fixture", "", 4096, local=local)
        ready = wait_for(chat.snapshot, lambda data: data["state"] == "ready")
        chat.action({"session": ready["session"], "text": scenario}, "prompt")
        finished = wait_for(chat.snapshot, lambda data: not data["busy"])
        self.assertFalse(finished["error"])
        return chat, finished

    def test_thought_chunks_usage_and_report_breakdown(self):
        chat, data = self.conversation("context basic")
        context = data["context"]
        self.assertEqual(context["usage"], {
            "used": 24, "limit": 4096,
            "totals": {"accumulatedInputTokens": 22, "accumulatedOutputTokens": 2},
            "cost": {"amount": .0004, "currency": "USD", "source": "estimated", "partial": False}})
        self.assertEqual(len(data["messages"]), 2)
        self.assertEqual(data["messages"][-1]["thought"], "A thought")
        self.assertEqual(data["messages"][-1]["text"], "Fixture answer")
        self.assertEqual(data["messages"][-1]["message_usage"]["inputTokens"], 22)
        self.assertNotIn("opaque signature", json.dumps(data))
        result = report(chat, context["identity"])
        self.assertEqual(result["model"]["contextLimit"], 4096)
        self.assertEqual(result["segments"][0]["parts"][0]["tokenCount"], 23)
        self.assertNotIn("opaque fixture content", json.dumps(result))

    def test_missing_invalid_and_duplicated_usage_keep_distinct_values(self):
        projection = Projection(lambda text, limit=None: text[:limit])
        standard = "session/update"

        def usage(method, **fields):
            projection.apply(method, {"sessionUpdate": "usage_update", **fields})

        def message(key, **fields):
            projection.apply(CUSTOM, {"sessionUpdate": "message_usage", "messageId": key, "usage": fields})

        usage(standard, used=-2, size=True)
        self.assertIsNone(projection.context_usage.snapshot(False)["used"])
        self.assertIsNone(projection.context_usage.snapshot(True)["cost"])
        usage(standard, used=0, size=32)
        self.assertEqual(projection.context_usage.snapshot(True)["used"], 0)
        message("one", cost=.01, costSource="estimated", outputTokens=3)
        message("one", cost=.02, costSource="provider_reported", outputTokens=3)
        message("one", cost=.01, costSource="estimated", outputTokens=3)
        usage(standard, used=9, size=20, cost={"amount": .02, "currency": "USD"})
        usage(CUSTOM, used=9, contextLimit=20, accumulatedCost=.02, accumulatedInputTokens=8)
        usage(standard)
        result = projection.context_usage.snapshot(False)
        self.assertEqual((result["used"], result["limit"]), (9, 20))
        self.assertEqual(result["cost"], {"amount": .02, "currency": "USD", "source": "provider_reported",
                                          "partial": False})
        self.assertEqual(projection.message_usage["one"]["cost"], .02)
        message("unpriced", inputTokens=6)
        self.assertTrue(projection.context_usage.snapshot(False)["cost"]["partial"])

    def test_partial_or_empty_thought_is_kept_separate_from_answer(self):
        projection = Projection(lambda text, limit=None: text[:limit])
        for content in [{"type": "text", "text": ""}, {"type": "encrypted", "text": "opaque"}]:
            projection.apply("session/update", {"sessionUpdate": "agent_thought_chunk", "content": content})
        self.assertFalse(projection.messages)
        for text in ["first", " ", "part"]:
            projection.apply("session/update", {"sessionUpdate": "agent_thought_chunk",
                                               "content": {"type": "text", "text": text}})
        self.assertEqual(len(projection.messages), 1)
        self.assertEqual((projection.messages[0]["thought"], projection.messages[0]["text"]), ("first part", ""))

    def test_compact_preserves_transcript_on_live_success_and_replay(self):
        chat, data = self.conversation("context compact", local=True)
        self.assertTrue(data["context"]["can_compact"])
        compact(chat, data["context"]["identity"])
        finished = wait_for(chat.snapshot, lambda item: not item["operating"])
        self.assertEqual(finished["messages"], data["messages"])
        self.assertEqual(finished["generation"], data["generation"] + 1)
        self.assertEqual(finished["context"]["usage"]["used"], 11)
        notices = finished["context"]["notices"]
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0]["after"], data["messages"][-1]["id"])
        self.assertFalse(notices[0]["failed"])
        with self.assertRaisesRegex(GooseError, "conversation or model changed"):
            compact(chat, data["context"]["identity"])
        record = chat.saved(data["session"])
        self.assertTrue(chat.reset().wait(3))
        chat.bind("fixture", "", 4096, record=record)
        resumed = wait_for(chat.snapshot, lambda item: item["state"] == "ready")
        self.assertEqual(resumed["context"]["notices"], notices)
        self.assertEqual(len(resumed["messages"]), 2)
        self.assertTrue(resumed["messages"][0]["display_only"])
        self.assertEqual(resumed["messages"][-1]["thought"], "A thought")

    def test_compaction_failure_keeps_native_session_and_allows_follow_up(self):
        chat, data = self.conversation("context failure")
        native = chat.current.session_id
        compact(chat, data["context"]["identity"])
        finished = wait_for(chat.snapshot, lambda item: not item["operating"])
        self.assertEqual(finished["messages"], data["messages"])
        failure = finished["context"]["notices"][-1]
        self.assertTrue(failure["failed"])
        self.assertIn("Fixture summarizer unavailable", failure["text"])
        self.assertEqual(chat.current.session_id, native)
        chat.action({"session": finished["session"], "text": "follow up"}, "prompt")
        latest = wait_for(chat.snapshot, lambda item: not item["busy"])
        self.assertFalse(latest["error"])
        self.assertEqual(len(latest["messages"]), 4)

    def test_provider_managed_and_method_unavailable_are_session_scoped(self):
        chat, data = self.conversation("context managed")
        self.assertTrue(report(chat, data["context"]["identity"])["providerManagesContext"])
        self.assertFalse(chat.snapshot()["context"]["can_compact"])
        with self.assertRaisesRegex(GooseError, "manages its own context"):
            compact(chat, data["context"]["identity"])
        unsupported, state = self.conversation("context unsupported")
        self.assertTrue(report(unsupported, state["context"]["identity"])["unavailable"])
        self.assertEqual(unsupported.snapshot()["context"]["report"], "unavailable")
        self.assertEqual(chat.snapshot()["context"]["report"], "managed")

    def test_model_switch_clears_window_only_and_rejects_stale_report(self):
        chat, data = self.conversation("context basic")
        original = data["context"]["usage"]
        entered, released = threading.Event(), threading.Event()
        result = []

        def request(method, *_args):
            self.assertEqual(method, REPORT)
            entered.set()
            self.assertTrue(released.wait(3))
            return {"model": {"contextLimit": 4096}, "totalTokens": 6}

        def fetch():
            try:
                report(chat, data["context"]["identity"])
            except GooseError as error:
                result.append(str(error))

        with patch.object(chat.current.acp, "request", side_effect=request):
            worker = threading.Thread(target=fetch)
            worker.start()
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaisesRegex(GooseError, "Wait"):
                    compact(chat, data["context"]["identity"])
                with chat.lock:
                    chat.current.model = "new-model"
            finally:
                released.set()
                worker.join()
        self.assertRegex(result[0], "conversation or model changed")
        current = chat.snapshot()["context"]["usage"]
        self.assertIsNone(current["used"])
        self.assertIsNone(current["limit"])
        self.assertEqual((current["totals"], current["cost"]), (original["totals"], original["cost"]))


if __name__ == "__main__":
    unittest.main()
