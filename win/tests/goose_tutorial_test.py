"""Offline native Tutorial MCP behavior and its sample stdio server (no network, no GPU)."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

import goose_tutorial as tutorial

SLUGS = ("build-mcp-extension", "first-game")
FORBIDDEN = (
    "goose mcp",
    "goose run",
    "goose configure",
    "goose.exe",
    "pip install",
    "curl ",
    "powershell",
    "cmd.exe",
    "https://",
    "http://",
)


class TutorialTests(unittest.TestCase):
    def test_instructions_offer_both_original_slugs_and_offline_contract(self):
        text = tutorial.instructions()
        self.assertIsInstance(text, str)
        self.assertIn("Available tutorials:", text)
        self.assertIn("load_tutorial", text)
        for slug in SLUGS:
            self.assertIn(f"- {slug}: ", text)
        self.assertIn("offline", text.lower())
        self.assertIn("consent", text.lower())
        self.assertIn("checkpoint", text.lower())
        for bad in FORBIDDEN:
            self.assertNotIn(bad, text.lower())

    def test_tools_match_supported_names(self):
        expected = [{
            "name": "load_tutorial",
            "description": "Load a specific tutorial by name. The tutorial will be returned "
                           "as markdown content that provides step by step instructions.",
            "inputSchema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "required": ["name"],
                "properties": {
                    "name": {
                        "description": "Name of the tutorial to load, e.g. "
                                       "'first-game' or 'build-mcp-extension'",
                        "type": "string",
                    }
                },
                "type": "object",
            },
        }]
        tools = tutorial.tools()
        self.assertEqual(tools, expected)
        # A caller must not be able to mutate the shared descriptor.
        tools[0]["name"] = "changed"
        tools[0]["inputSchema"]["required"].append("extra")
        self.assertEqual(tutorial.tools(), expected)

    def test_call_returns_text_block_for_each_slug(self):
        for slug in SLUGS:
            with self.subTest(slug=slug):
                result = tutorial.call("load_tutorial", {"name": slug}, None)
                self.assertNotIsInstance(result, Exception)
                self.assertNotIn("isError", result)
                self.assertEqual(len(result["content"]), 1)
                block = result["content"][0]
                self.assertEqual(block["type"], "text")
                self.assertEqual(block["annotations"], {"audience": ["assistant"]})
                text = block["text"]
                self.assertTrue(text.startswith("# "))
                self.assertGreaterEqual(len(re.findall(r"[Cc]heckpoint", text)), 2)
                self.assertIn("consent", text.lower())
                self.assertIn("Ask", text)
                for bad in FORBIDDEN:
                    self.assertNotIn(bad, text.lower())

    def test_call_accepts_optional_meta_and_returns_fresh_content(self):
        first = tutorial.call("load_tutorial", {"name": "first-game"})
        second = tutorial.call("load_tutorial", {"name": "first-game"}, {"progressToken": 1})
        self.assertEqual(first, second)
        first["content"][0]["text"] = "mutated"
        self.assertNotEqual(tutorial.call("load_tutorial", {"name": "first-game"})["content"][0]["text"],
                            "mutated")

    def test_guides_are_distinct_original_interactive_walkthroughs(self):
        game = tutorial.call("load_tutorial", {"name": "first-game"})["content"][0]["text"]
        mcp = tutorial.call("load_tutorial", {"name": "build-mcp-extension"})["content"][0]["text"]
        self.assertNotEqual(game, mcp)
        self.assertIn("Guess the Number", game)
        self.assertIn("one guess per turn", game.lower())
        self.assertIn("local_echo", mcp)
        self.assertIn("stdio", mcp)
        self.assertIn("tools/list", mcp)
        self.assertIn("tools/call", mcp)
        self.assertIn("Goose settings", mcp)
        # Neither guide copies the upstream initialize instructions.
        self.assertNotIn("tutorial extension is enabled", (game + mcp))

    def test_invalid_input_raises_value_error(self):
        bad = (
            ("unknown_tool", {"name": "first-game"}, None),
            ("load_tutorial", None, None),
            ("load_tutorial", [], None),
            ("load_tutorial", {"name": "first-game"}, "meta"),
            ("load_tutorial", {}, None),
            ("load_tutorial", {"name": 7}, None),
            ("load_tutorial", {"name": ""}, None),
            ("load_tutorial", {"name": "   "}, None),
            ("load_tutorial", {"name": "nonexistent-tutorial"}, None),
            ("load_tutorial", {"name": "../first-game"}, None),
            ("load_tutorial", {"name": "FIRST-GAME"}, None),
        )
        for name, arguments, meta in bad:
            with self.subTest(name=name, arguments=arguments, meta=meta):
                with self.assertRaises(ValueError):
                    tutorial.call(name, arguments, meta)

    def test_unknown_slug_error_matches_upstream_message(self):
        with self.assertRaisesRegex(ValueError, re.escape("Could not locate tutorial 'missing'")):
            tutorial.call("load_tutorial", {"name": "missing"})

    def test_sample_server_echoes_utf8_over_ansi_pipes(self):
        # The sample server.py must survive Windows ANSI-codepage pipes (cp1252)
        # when Goose sends non-ASCII UTF-8 JSON lines and reads UTF-8 back.
        text = tutorial.call("load_tutorial", {"name": "build-mcp-extension"})["content"][0]["text"]
        code = re.search(r"```python\n(.*?)\n```", text, re.S)
        self.assertIsNotNone(code)
        message = "café — 日本語 ✨"
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "local_echo", "arguments": {"message": message}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
        ]
        payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests).encode("utf-8")
        env = dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="cp1252")
        with tempfile.TemporaryDirectory(prefix="tutorial echo ") as tmp:
            server = Path(tmp) / "server.py"
            server.write_text(code.group(1) + "\n", encoding="utf-8")
            proc = subprocess.run([sys.executable, "-B", "-u", str(server)], input=payload,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  env=env, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertEqual(proc.stderr, b"")
        replies = [json.loads(line.decode("utf-8")) for line in proc.stdout.splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2, 3])
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "brilliance-local-echo")
        self.assertEqual(replies[1]["result"]["tools"][0]["name"], "local_echo")
        self.assertEqual(replies[2]["result"]["content"][0]["text"], "Local echo: " + message)
        self.assertIn(message.encode("utf-8"), proc.stdout)


if __name__ == "__main__":
    unittest.main()
