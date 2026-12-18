"""DSH contract and Agent lifecycle. No DeepSeek installation or app control."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from goose_foundation_test import COMMAND, wait_for
import goose_computer_use as cua
from goose_chat import GooseChat
from attachments import GooseError
from goose_extensions import validate_extension
from goose_recipe_runs import reviewed_extensions
from goose_schedules import SchedulerError, unattended_extensions
from history import History


EXE = r"C:\Trusted Apps\DSH\dsh.exe"


def hello(capabilities):
    return (json.dumps({"method": "initialize", "params": {"capabilities": capabilities}}) + "\n").encode()


class LaunchTests(unittest.TestCase):
    def test_only_local_dsh_commands(self):
        self.assertEqual(cua.invocation(EXE), ([EXE, "--profile", "cua-mcp"], EXE))
        with patch.dict(os.environ, {"SystemRoot": r"C:\Windows"}):
            line, cmd = cua.invocation(EXE.replace(".exe", ".cmd"))
            self.assertEqual(line, r'cmd.exe /d /v:off /s /c ""C:\Trusted Apps\DSH\dsh.cmd" --profile cua-mcp"')
            self.assertEqual(Path(cmd).name, "cmd.exe")
        for bad in ("dsh", r".\dsh.exe", r"\\host\share\dsh.bat", r"C:\%TMP%\dsh.cmd",
                    r"C:\!evil!\dsh.cmd", r"C:\x & calc\dsh.cmd", r'C:\bad"\dsh.bat',
                    r"C:\tools\other.exe", EXE + " --help"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cua.invocation(bad)

    def test_no_defaults_recipes_or_schedules(self):
        with self.assertRaisesRegex(ValueError, "Agent"):
            validate_extension({"name": cua.KEY, "transport": "stdio", "timeout": 30,
                                "command": EXE, "args": cua.PROFILE})
        recipe = {"extensions": [{"type": "stdio", "name": cua.KEY, "cmd": EXE, "args": cua.PROFILE}]}
        with self.assertRaisesRegex(ValueError, "Agent"):
            reviewed_extensions(recipe, None)
        with self.assertRaises(SchedulerError):
            unattended_extensions(recipe)
        session = SimpleNamespace(mode="agent", launch_setup=None, recipe_origin=True)
        self.assertIsNone(cua.offer(session)[0])
        session.recipe_origin = False
        session.acp = SimpleNamespace()
        self.assertIsNone(cua.offer(session)[0])

    def test_native_goose_probes_discovery_before_initialize(self):
        probe = b'{"jsonrpc":"2.0","id":42,"method":"server/discover","params":{}}\n'
        init = hello({"elicitation": {"form": {}}})
        for message, expected in ((init, 0), (hello({}), 1), (probe, 1)):
            output = io.TextIOWrapper(io.BytesIO())
            with patch.object(cua, "consume_ticket", return_value=True), \
                    patch.object(cua.subprocess, "Popen") as run, patch.object(sys, "stdout", output):
                child = run.return_value.__enter__.return_value
                child.wait.return_value = 0
                self.assertEqual(cua.launch(["fixture", EXE], io.BytesIO(probe + message)), expected)
                response = json.loads(output.buffer.getvalue())
                self.assertEqual((response["id"], response["error"]["code"]), (42, -32601))
                if expected:
                    run.assert_not_called()
                else:
                    child.stdin.write.assert_called_once_with(init)
            output.close()

    def test_requires_mcp_early_or_modern_form_support(self):
        for value in ({}, {"form": {}}, {"url": {}, "form": {}}):
            self.assertTrue(cua.supports_forms(hello({"elicitation": value})))
        for request in (hello({}), hello({"elicitation": {"url": {}}}), hello({"elicitation": True}),
                        b"{}\n", b"not-json\n", b'{"method":"tools/call"}\n'):
            self.assertFalse(cua.supports_forms(request))
            with patch.object(cua, "consume_ticket", return_value=True), patch.object(cua.subprocess, "Popen") as run:
                self.assertNotEqual(cua.launch(["fixture", EXE], io.BytesIO(request)), 0)
                run.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Windows launch ticket")
    def test_elicit_only_once_and_never_on_replay(self):
        data = hello({"elicitation": {"form": {}}}) + b'{"method":"notifications/initialized"}\n'
        with patch.dict(os.environ, {cua.CONSENT: "allow", "GOOSE_FAKE_TOKEN": "private"}), \
                patch.object(cua.subprocess, "Popen") as run:
            child = run.return_value.__enter__.return_value
            child.wait.return_value = 0
            with cua.launch_ticket() as ticket:
                wire = cua.extension(EXE, ticket)
                self.assertEqual(wire["server"]["env"], [])
                self.assertEqual(cua.launch([ticket, EXE], io.BytesIO(data)), 0)
                self.assertNotEqual(cua.launch([ticket, EXE], io.BytesIO(data)), 0)
            self.assertNotEqual(cua.launch([ticket, EXE], io.BytesIO(data)), 0)
            with cua.launch_ticket() as unused:
                pass
            self.assertFalse(cua.consume_ticket(unused))
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], [EXE, "--profile", "cua-mcp"])
            env = run.call_args.kwargs["env"]
            self.assertEqual(env[cua.CONSENT], "elicit")
            self.assertNotIn("GOOSE_FAKE_TOKEN", env)
            self.assertEqual(b"".join(call.args[0] for call in child.stdin.write.call_args_list), data)


@unittest.skipUnless(sys.platform == "win32", "Desktop integration")
class AgentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.chat = GooseChat(COMMAND, root / "goose", "http://127.0.0.1:1", History(root))
        self.addCleanup(self.chat.shutdown)
        self.find = self.enterContext(patch.object(cua, "find_dsh", return_value=EXE))
        self.session = self.begin()

    def begin(self, record=None):
        self.chat.bind("fixture-model", "", 4096, record=record, mode="agent")
        return wait_for(self.chat.snapshot, lambda row: row["state"] == "ready")["session"]

    def offer(self):
        return self.chat.extension_action(self.session)["computer_use"]

    def add(self, consent, **extra):
        return self.chat.extension_action(self.session, {"action": "add", "key": cua.KEY,
                                         "consent": consent, "confirmed": True, **extra})

    def test_requires_review_in_same_chat_and_mode(self):
        self.assertFalse(self.chat.snapshot()["computer_use"])
        self.find.return_value = None
        self.assertIn("Install", self.offer()["unavailable"])
        self.find.return_value = EXE
        consent = self.offer()["consent"]
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.add(consent, confirmed=False)
        self.find.return_value = EXE.replace(".exe", ".cmd")
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.add(consent)
        self.find.return_value = EXE
        self.chat.set_mode(self.session, "chat")
        with self.assertRaisesRegex(ValueError, "Agent"):
            self.add(consent)
        self.chat.set_mode(self.session, "agent")
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.add(consent)
        result = self.add(self.offer()["consent"])
        self.assertIsNone(result["computer_use"])
        self.assertNotIn(cua.EVENT, str(result))
        self.assertTrue(self.chat.snapshot()["computer_use"])
        self.assertNotIn(cua.KEY, json.loads(self.chat.settings.config.read_bytes())["extensions"])
        with self.chat.lock:
            state = self.chat.composer.state(self.chat.current)
            state.queue.append(object())
            self.chat.composer.auto_dispatch(self.chat.current)
            state.queue.clear()
            self.assertIn("Computer Use", state.pause)
        self.chat.set_mode(self.session, "chat")
        self.chat.set_mode(self.session, "agent")
        self.assertFalse(self.chat.snapshot()["computer_use"])

    def test_saved_chat_does_not_reconnect(self):
        consent = self.offer()["consent"]
        self.add(consent)
        self.chat.action({"session": self.session, "text": "fixture"}, "prompt")
        wait_for(self.chat.snapshot, lambda snapshot: not snapshot["busy"])
        saved = self.chat.saved(self.session)
        self.chat.shutdown()
        self.assertEqual(self.begin(saved), self.session)
        self.assertFalse(self.chat.snapshot()["computer_use"])
        self.assertNotEqual(self.offer()["consent"], consent)
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.add(consent)

    def test_ambiguous_activation_blocks_prompts_until_verified(self):
        consent = self.offer()["consent"]
        extensions = self.chat.settings.extensions
        original = extensions.request

        def lose_ack(acp, method, *args):
            response = original(acp, method, *args)
            if method == "session/extensions/add":
                raise GooseError("lost acknowledgement")
            return response

        with patch.object(extensions, "request", side_effect=lose_ack):
            with self.assertRaisesRegex(GooseError, "unverified"):
                self.add(consent)
        self.assertIn("unverified", self.chat.current.inference_block())
        self.chat.extension_action(self.session, {"action": "remove", "key": cua.KEY})
        self.assertFalse(self.chat.current.inference_block())


if __name__ == "__main__":
    unittest.main()
