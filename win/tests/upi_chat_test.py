"""Headless µPi RPC contract tests. No engine, executable, network or real user state."""

import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import upi_chat


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


class Rpc:
    """In-memory pipes. A None reply keeps a turn open until abort."""

    def __init__(self, args, *, cwd, env, **kwargs):
        self.args, self.cwd, self.env = args, cwd, env
        self.stdin = self.stdout = self
        self.events = queue.Queue()
        self.commands = []
        self.closed = False
        self.model = dict(provider="brilliance", api="openai-completions", baseUrl="http://127.0.0.1:8123/v1",
                          id=args[args.index("--model") + 1].split("/", 1)[1])
        self.replies = []
        self.prompts = queue.Queue()

    def __iter__(self):
        while True:
            event = self.events.get(timeout=3)
            if event is None:
                return
            yield json.dumps(event).encode() + b"\n"

    def write(self, line):
        cmd = json.loads(line)
        self.commands.append(cmd)
        kind = cmd["type"]
        response = dict(type="response", command=kind, success=True)
        if kind == "get_state":
            self.events.put(dict(response, data=dict(model=self.model)))
        elif kind == "abort":
            self.events.put(dict(type="agent_settled", aborted=True))
            self.events.put(response)
        elif kind == "prompt":
            self.prompts.put(cmd)
            self.events.put(dict(response, data=dict(disposition="started")))
            reply = self.replies.pop(0) if self.replies else "Done"
            if reply is None:
                return
            if isinstance(reply, dict):
                self.events.put(reply)
                return
            if isinstance(reply, list):
                for event in reply:
                    self.events.put(event)
                return
            self.events.put(dict(type="message_update", assistantMessageEvent=dict(type="thinking_delta", delta="hidden")))
            self.events.put(dict(type="message_update", assistantMessageEvent=dict(type="text_delta", delta=reply)))
            message = dict(role="assistant", stopReason="stop",
                           content=[dict(type="thinking"), dict(type="text", text=reply)])
            self.events.put(dict(type="message_end", message=message))
            self.events.put(dict(type="agent_settled", aborted=False))

    def flush(self):
        pass

    def close(self):
        self.closed = True
        self.events.put(None)

    def wait(self, timeout=None):
        return 0


class LocalChat(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.exe = self.root / "upi.exe"
        self.exe.touch()
        self.chat = upi_chat.Chat(exe=self.exe, user=self.root)
        self.addCleanup(self.chat.shutdown)
        self.procs = []
        self.replies = []
        self.override = {}

        def launch(*args, **kwargs):
            proc = Rpc(*args, **kwargs)
            proc.model.update(self.override)
            proc.replies = self.replies
            self.procs.append(proc)
            return proc

        stub = patch.object(upi_chat.subprocess, "Popen", side_effect=launch)
        stub.start()
        self.addCleanup(stub.stop)

    def start(self, **options):
        params = dict(message="hello", model="local/model", api_key="fixture-value", images=[], accepts_images=True,
                      base_url="http://127.0.0.1:8123/v1", mode="chat", workspace="")
        self.chat.start(**{**params, **options})

    def result(self):
        self.chat._thread.join(3)
        snapshot = self.chat.snapshot()
        self.assertFalse(snapshot["running"])
        return snapshot

    def test_isolated_stream_images_and_history(self):
        sentinel = self.root / "settings.json"
        sentinel.write_bytes(b"original")
        self.replies.append("one\u2028two")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "ambient", "HTTPS_PROXY": "ambient",
                                     "PIG_HOME": "ambient", "PIG_PIGLET_NAME": "ambient"}):
            self.start(message="hi\n/quit", images=["data:image/png;base64," + PNG])
            first = self.result()
        self.assertEqual(first["error"], "")
        self.assertEqual(first["messages"][-1], dict(role="assistant", content="one\u2028two"))
        proc, = self.procs
        self.assertEqual(proc.args[0], str(self.exe))
        for flag in ("--offline", "--no-tools", "--no-session", "--no-extensions", "--no-mcp",
                     "--no-context-files", "--no-approve", "--no-skills", "--no-prompt-templates"):
            self.assertIn(flag, proc.args)
        self.assertNotIn("ambient", proc.env.values())
        self.assertEqual(proc.env["NO_PROXY"], "127.0.0.1")
        self.assertEqual(proc.env["BRILLIANCE_LOCAL_KEY"], "fixture-value")
        self.assertNotIn("fixture-value", str(proc.args))
        self.assertNotIn("fixture-value", str(proc.commands))
        config = Path(proc.env["PIG_CODING_AGENT_DIR"])
        provider = json.loads((config / "models.json").read_bytes())["providers"]["brilliance"]
        self.assertEqual(provider["baseUrl"], proc.model["baseUrl"])
        self.assertEqual(provider["apiKey"], "$BRILLIANCE_LOCAL_KEY")
        self.assertTrue(config.is_relative_to(proc.cwd))
        self.assertEqual(proc.commands[1]["images"], [dict(type="image", mimeType="image/png", data=PNG)])
        first["messages"][0]["content"] = "changed"
        self.start(message="again")
        history = self.result()["messages"]
        self.assertEqual([m["content"] for m in history], ["hi\n/quit", "one\u2028two", "again", "Done"])
        self.assertEqual(len(self.procs), 1)
        self.start(model="other")
        self.assertEqual(len(self.result()["messages"]), 2)
        self.assertTrue(proc.closed)
        self.assertFalse(proc.cwd.exists())
        self.chat.reset()
        self.assertEqual(self.chat.snapshot(), dict(messages=[], error="", running=False))
        self.assertEqual(sentinel.read_bytes(), b"original")
        self.assertFalse(self.procs[-1].cwd.exists())

    def test_session_tracks_served_context_and_image_support(self):
        def configured_model():
            config = Path(self.procs[-1].env["PIG_CODING_AGENT_DIR"])
            return json.loads((config / "models.json").read_bytes())["providers"]["brilliance"]["models"][0]

        with self.assertRaisesRegex(ValueError, "images"):
            self.start(accepts_images=False, images=["data:image/png;base64," + PNG])
        self.assertEqual(self.procs, [])
        cases = [(True, 32768, 4096, False), (2048, 5120, 1024, False), (4096, 6144, 2048, False),
                 (8192, 8192, 4096, False), (131072, 131072, 4096, False), (131072, 131072, 4096, True)]
        for length, context, output, images in cases:
            self.start(max_model_len=length, accepts_images=images)
            self.assertFalse(self.result()["error"])
            self.assertEqual(configured_model(), dict(id="local/model", contextWindow=context,
                                                      maxTokens=output,
                                                      input=["text", "image"] if images else ["text"]))
        self.assertEqual(len(self.procs), len(cases))
        self.assertTrue(all(proc.closed for proc in self.procs[:-1]))

    def test_refuses_bad_input_before_launch(self):
        for url in ("http://localhost:0", "http://127.0.0.1:90000", "http://127.0.0.1:8@remote/v1",
                    "https://remote/v1", "http://127.0.0.1:8/v1?redirect=1"):
            with self.assertRaises(ValueError):
                self.start(base_url=url)
        for image in ("https://remote/image.png", "data:text/plain;base64,QQ==", "data:image/jpeg;base64,%"):
            with self.assertRaises(ValueError):
                self.start(images=[image])
        with self.assertRaises(ValueError):
            self.start(mode="agent")
        self.exe.unlink()
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(self.procs, [])

    def test_mismatch_sends_no_prompt(self):
        for item in (dict(provider="another"), dict(id="other"), dict(baseUrl="https://remote/v1"),
                     dict(api="another")):
            self.override = item
            self.start()
            self.assertIn("No prompt sent", self.result()["error"])
            self.assertEqual(self.procs[-1].commands, [dict(type="get_state")])

    def test_never_relays_diagnostics_or_key(self):
        self.replies.extend(["echo fixture-value", dict(type="error", error="fixture-value"),
                             dict(type="message_end", message=dict(role="assistant", stopReason="error",
                                                                   errorMessage="fixture-value"))])
        self.start()
        self.assertNotIn("fixture-value", str(self.result()))
        for _ in range(2):
            self.start()
            state = self.result()
            self.assertTrue(state["error"])
            self.assertNotIn("fixture-value", str(state))

    def test_abort_then_continue(self):
        self.start()
        self.result()
        proc, = self.procs
        proc.prompts.get_nowait()
        self.replies.append(None)
        self.start(message="slow")
        self.assertEqual(proc.prompts.get(timeout=2)["message"], "slow")
        with self.assertRaises(ValueError):
            self.start()
        self.chat.stop()
        self.assertFalse(self.result()["error"])
        self.assertEqual(proc.commands[-1], dict(type="abort"))
        self.start()
        self.assertEqual(self.result()["messages"][-1]["content"], "Done")
        self.assertEqual(len(self.procs), 1)

    def test_stop_during_verification_serializes_write_and_flush(self):
        entered, release = threading.Event(), threading.Event()
        trace = []
        write = Rpc.write

        def gated_write(proc, line):
            kind = json.loads(line)["type"]
            trace.append(kind)
            if kind == "get_state":
                entered.set()
                release.wait(5)
            write(proc, line)

        with patch.object(Rpc, "write", gated_write), patch.object(Rpc, "flush", lambda _: trace.append("flush")):
            self.start()
            self.assertTrue(entered.wait(2))
            client = self.chat._active
            stopper = threading.Thread(target=self.chat.stop, daemon=True)
            stopper.start()
            try:
                self.assertTrue(client.cancel.wait(2))
                self.assertTrue(client.writing.locked())
                self.assertEqual(trace, ["get_state"])
            finally:
                release.set()
                stopper.join(3)
            self.assertFalse(stopper.is_alive())
            self.assertFalse(self.result()["error"])
            self.assertEqual(trace, ["get_state", "flush", "abort", "flush"])

    def test_reset_during_slow_launch_is_bounded_and_late_client_is_isolated(self):
        entered, release = threading.Event(), threading.Event()
        launch = upi_chat._launch

        def slow_launch(*args):
            entered.set()
            release.wait(8)
            return launch(*args)

        with patch.object(upi_chat, "_launch", slow_launch):
            self.start(message="discard")
            worker = self.chat._thread
            self.assertTrue(entered.wait(2))
        reset = threading.Thread(target=self.chat.reset, daemon=True)
        reset.start()
        try:
            reset.join(3)
            self.assertFalse(reset.is_alive(), "reset waited for a launch with no process to abort")
            self.assertEqual(self.chat.snapshot(), dict(messages=[], error="", running=False))
            self.start(message="new")
            current = self.result()
            self.assertEqual(current["messages"][-1]["content"], "Done")
        finally:
            release.set()
            worker.join(3)
            reset.join(3)
        self.assertFalse(worker.is_alive())
        fresh, late = self.procs
        self.assertEqual(late.commands, [])
        self.assertTrue(late.closed)
        self.assertFalse(late.cwd.exists())
        self.assertFalse(fresh.closed)
        self.assertEqual(self.chat.snapshot(), current)

    def test_error_keeps_completed_steps_without_activity_or_diagnostics(self):
        self.replies.extend(['{"tool":"read","path":"fixture-value.txt"}',
                             dict(type="error", error="fixture-value")])
        self.start(mode="agent", workspace=str(self.root))
        state = self.result()
        self.assertTrue(state["error"])
        self.assertNotIn("fixture-value", str(state))
        self.assertEqual(state["messages"][-1], dict(role="assistant", content="", steps=[
            dict(tool="read", path="[redacted].txt", ok=False)]))

    def test_stop_after_inspection_keeps_only_completed_steps(self):
        self.start(mode="agent", workspace=str(self.root))
        self.result()
        proc, = self.procs
        proc.prompts.get_nowait()
        self.replies.extend(['{"tool":"list","path":"."}', None])
        self.start(mode="agent", workspace=str(self.root))
        proc.prompts.get(timeout=2)
        proc.prompts.get(timeout=2)
        self.chat.stop()
        state = self.result()
        self.assertFalse(state["error"])
        self.assertEqual(state["messages"][-1], dict(role="assistant", content="", steps=[
            dict(tool="list", path=".", ok=True)]))

    def test_incomplete_reply_cannot_invoke_workspace_operations(self):
        operation = '{"tool":"read","path":"note.txt"}'
        delta = dict(type="message_update", assistantMessageEvent=dict(type="text_delta", delta=operation))
        with patch.object(upi_chat, "_inspect", return_value="private") as inspect:
            for reason, aborted in (("aborted", True), ("length", False), ("stop", True)):
                message = dict(role="assistant", stopReason=reason, content=[dict(type="text", text=operation)])
                self.replies.append([delta, dict(type="message_end", message=message),
                                     dict(type="agent_settled", aborted=aborted)])
                self.start(mode="agent", workspace=str(self.root))
                state = self.result()
                self.assertFalse(state["error"])
                # Incomplete tool JSON is never shown as an answer or recorded as a step;
                # the empty assistant row is popped, leaving only the user turn.
                self.assertEqual(state["messages"][-1], dict(role="user", content="hello"))
                self.assertNotIn("steps", str(state))
                self.assertNotIn('"tool"', str(state))
                inspect.assert_not_called()

    def test_image_turns_keep_attachment_info_without_raw_payload(self):
        images = ["data:image/png;base64," + PNG] * 2
        self.replies.extend(["One", "Two"])
        self.start(message="   ", images=images)
        state = self.result()
        user = state["messages"][0]
        self.assertEqual(user["content"], "[2 images]")
        self.assertEqual(user["image_count"], 2)
        self.assertNotIn(PNG, str(state))
        self.start(message="Describe both", images=images)
        user = self.result()["messages"][2]
        self.assertEqual(user["content"], "Describe both")
        self.assertEqual(user["image_count"], 2)
        self.assertNotIn(PNG, str(self.chat.snapshot()))

    def test_bounded_agent(self):
        folder = self.root / "workspace"
        folder.mkdir()
        (folder / "note.txt").write_bytes(b"hello workspace")
        (self.root / "outside.txt").write_bytes(b"private")
        (folder / ".hidden.txt").write_bytes(b"private")
        os.link(self.root / "outside.txt", folder / "alias.txt")
        for path in ("../outside.txt", str(self.root / "outside.txt"), r"\\host\share\file.txt",
                     ".hidden.txt", "alias.txt", "note.txt:stream", "note.txt/../note.txt"):
            result = upi_chat._inspect(folder, dict(tool="read", path=path))
            self.assertTrue(result.startswith("Unavailable"), path)
        self.replies.extend(['{"tool":"list","path":"."}', '{"tool":"read","path":"note.txt"}', "Answer"])
        self.start(mode="agent", workspace=str(folder))
        state = self.result()
        answer = state["messages"][-1]
        self.assertEqual(answer["content"], "Answer")
        self.assertEqual(answer["steps"], [
            dict(tool="list", path=".", ok=True),
            dict(tool="read", path="note.txt", ok=True),
        ])
        self.assertNotIn("hello workspace", str(state))
        self.assertNotIn('"tool"', answer["content"])
        self.assertEqual(state["scope"], dict(mode="agent", workspace=str(folder)))
        self.assertNotIn("fixture-value", str(state))
        self.chat.reset()
        self.assertNotIn("scope", self.chat.snapshot(), "reset removed the working folder")
        proc, = self.procs
        self.assertIn("--no-tools", proc.args)
        self.assertNotEqual(proc.cwd, folder)
        self.assertIn("note.txt", proc.commands[2]["message"])
        self.assertIn("hello workspace", proc.commands[3]["message"])
        self.replies.extend(['{"tool":"list","path":"."}'] * 7)
        self.start(mode="agent", workspace=str(folder))
        state = self.result()
        self.assertIn("six", state["error"])
        self.assertEqual(state["messages"][-1], dict(role="assistant", content="", steps=[
            dict(tool="list", path=".", ok=True)] * 6))


if __name__ == "__main__":
    unittest.main()
