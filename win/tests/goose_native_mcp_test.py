"""Offline stdio MCP transport for Brilliance's bundled extensions (no GPU, no network)."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

import goose_native_mcp as mcp
import goose_tutorial as tutorial


def encode(request):
    if isinstance(request, bytes):
        return request
    return (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")


def run(requests, name="tutorial", extension=tutorial):
    source = io.BytesIO(b"".join(encode(item) for item in requests))
    sink = io.BytesIO()
    status = mcp.serve(name, extension, source, sink)
    return status, [json.loads(line) for line in sink.getvalue().splitlines()], sink.getvalue()


def initialize(ident=1, version="2024-11-05"):
    return {"jsonrpc": "2.0", "id": ident, "method": "initialize",
            "params": {"protocolVersion": version}}


def request(ident, method, params=None):
    item = {"jsonrpc": "2.0", "id": ident, "method": method}
    if params is not None:
        item["params"] = params
    return item


class StubExtension:
    def __init__(self, error=None):
        self.error = error

    def instructions(self):
        return "Café — 日本語"

    def tools(self):
        return [{"name": "echo"}]

    def call(self, name, arguments, meta=None):
        if self.error is not None:
            raise self.error
        return {"content": [{"type": "text", "text": arguments.get("text", "")}]}


class FramingTests(unittest.TestCase):
    def test_ndjson_round_trip_and_notifications(self):
        status, replies, raw = run([
            initialize(1),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            request("tools", "tools/list"),
            request(0, "tools/call", {"name": "load_tutorial", "arguments": {"name": "first-game"}}),
            {"jsonrpc": "2.0", "method": "ping"},
            request(2, "ping"),
        ])
        self.assertEqual(status, 0)
        self.assertEqual([reply["id"] for reply in replies], [1, "tools", 0, 2])
        self.assertTrue(all(reply["jsonrpc"] == "2.0" for reply in replies))
        self.assertIn("Available tutorials:", replies[0]["result"]["instructions"])
        self.assertEqual(replies[0]["result"]["serverInfo"],
                         {"name": "brilliance-tutorial", "version": "1"})
        self.assertEqual(replies[1]["result"]["tools"], tutorial.tools())
        self.assertTrue(replies[2]["result"]["content"][0]["text"].startswith("# Build your first game"))
        self.assertEqual(replies[3]["result"], {})
        self.assertTrue(raw.isascii())
        self.assertTrue(raw.endswith(b"\n"))

    def test_malformed_lines_and_invalid_ids_are_sanitized(self):
        cases = [
            b"not json\n",
            b"[]\n",
            b'{"jsonrpc": "1.0", "id": 1, "method": "ping"}\n',
            b'{"jsonrpc": "2.0", "id": [1], "method": "ping"}\n',
            b'{"jsonrpc": "2.0", "id": true, "method": "ping"}\n',
            b'{"jsonrpc": "2.0", "id": 1.5, "method": "ping"}\n',
            b'{"jsonrpc": "2.0", "id": null, "method": "ping"}\n',
            b"\xff\xfe\n",
        ]
        status, replies, raw = run(cases + [request("after", "ping")])
        self.assertEqual(status, 0)
        self.assertEqual(len(replies), len(cases) + 1)
        for reply in replies[:-1]:
            self.assertIsNone(reply["id"])
            self.assertEqual(reply["error"],
                             {"code": -32602, "message": "Invalid request or unavailable extension"})
        self.assertEqual(replies[-1], {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertTrue(raw.isascii())

    def test_crlf_and_utf8_input_produce_ascii_lines(self):
        payload = (
            json.dumps(initialize(1), ensure_ascii=False) + "\r\n"
            + json.dumps(request("é", "tools/call", {"name": "load_tutorial",
                                                     "arguments": {"name": "first-game"}}),
                         ensure_ascii=False) + "\r\n"
        ).encode("utf-8")
        status, replies, raw = run([payload])
        self.assertEqual(status, 0)
        self.assertEqual([reply["id"] for reply in replies], [1, "é"])
        self.assertTrue(raw.isascii())

    def test_non_ascii_extension_output_is_ascii_framed(self):
        status, replies, raw = run([
            initialize(1),
            request(2, "tools/call", {"name": "echo", "arguments": {"text": "café 日本語"}}),
        ], extension=StubExtension())
        self.assertEqual(status, 0)
        self.assertTrue(raw.isascii())
        self.assertEqual(replies[0]["result"]["instructions"], "Café — 日本語")
        self.assertEqual(replies[1]["result"]["content"][0]["text"], "café 日本語")


class LimitTests(unittest.TestCase):
    def test_oversized_line_stops_with_status_1(self):
        status, replies, raw = run([b" " * (mcp.MAX_LINE + 1) + b"\n", initialize(1)])
        self.assertEqual(status, 1)
        self.assertEqual(replies, [])
        self.assertEqual(raw, b"")

    def test_oversized_without_newline_at_eof(self):
        status, replies, raw = run([b"x" * (mcp.MAX_LINE + 1)])
        self.assertEqual(status, 1)
        self.assertEqual(replies, [])

    def test_exact_max_line_with_crlf_is_accepted(self):
        payload = json.dumps(initialize(1)).encode("ascii")
        for ending in (b"\n", b"\r\n"):
            with self.subTest(ending=ending):
                line = payload + b" " * (mcp.MAX_LINE - len(payload)) + ending
                self.assertEqual(len(line.rstrip(b"\r\n")), mcp.MAX_LINE)
                status, replies, _ = run([line])
                self.assertEqual(status, 0)
                self.assertEqual(len(replies), 1)
                self.assertEqual(replies[0]["id"], 1)


class LifecycleTests(unittest.TestCase):
    def test_methods_before_initialize(self):
        status, replies, _ = run([
            request(1, "tools/list"),
            request(2, "tools/call", {"name": "load_tutorial", "arguments": {"name": "first-game"}}),
            request(3, "resources/list"),
            request(4, "ping"),
            initialize(5),
            request(6, "tools/list"),
        ])
        self.assertEqual(status, 0)
        for reply in replies[:3]:
            self.assertEqual(reply["error"],
                             {"code": -32602, "message": "Invalid request or unavailable extension"})
        self.assertEqual(replies[3]["result"], {})
        self.assertIn("instructions", replies[4]["result"])
        self.assertEqual(replies[5]["result"]["tools"], tutorial.tools())

    def test_protocol_version_fallback_and_supported_versions(self):
        for version in mcp.VERSIONS:
            with self.subTest(version=version):
                _, replies, _ = run([initialize(1, version)])
                self.assertEqual(replies[0]["result"]["protocolVersion"], version)
        for params in ({"protocolVersion": "1999-01-01"}, {"protocolVersion": None},
                       {"protocolVersion": ["2024-11-05"]}, {}):
            with self.subTest(params=params):
                _, replies, _ = run([request(1, "initialize", params)])
                self.assertEqual(replies[0]["result"]["protocolVersion"], mcp.VERSIONS[0])
        _, replies, _ = run([{"jsonrpc": "2.0", "id": 1, "method": "initialize"}])
        self.assertEqual(replies[0]["result"]["protocolVersion"], mcp.VERSIONS[0])

    def test_ping_and_unknown_method(self):
        status, replies, _ = run([
            request(1, "ping"),
            initialize(2),
            request(3, "ping"),
            request(4, "resources/list"),
            initialize(5),
        ])
        self.assertEqual(status, 0)
        self.assertEqual(replies[0]["result"], {})
        self.assertEqual(replies[2]["result"], {})
        self.assertEqual(replies[3]["error"], {"code": -32601, "message": "Method not found"})
        self.assertEqual(replies[4]["error"], {"code": -32601, "message": "Method not found"})


class ErrorTests(unittest.TestCase):
    def test_extension_errors_never_leak_details(self):
        secret = "private fixture error details"
        for error in (ValueError(secret), RuntimeError(secret), OSError(secret),
                      KeyError(secret), TypeError(secret)):
            with self.subTest(error=type(error).__name__):
                status, replies, raw = run([
                    initialize(1),
                    request(2, "tools/call", {"name": "echo", "arguments": {"text": secret}}),
                ], extension=StubExtension(error))
                self.assertEqual(status, 0)
                self.assertEqual(len(replies), 2)
                self.assertTrue(raw.isascii())
                result = replies[1]["result"]
                self.assertTrue(result["isError"])
                self.assertEqual(result["content"][0]["text"],
                                 "Choose first-game or build-mcp-extension.")
                self.assertNotIn(secret, raw.decode("ascii"))

    def test_tool_call_shape_and_memory_hint(self):
        status, replies, _ = run([
            initialize(1),
            request(2, "tools/call", {"name": "load_tutorial", "arguments": []}),
            request(3, "tools/call", {"name": "load_tutorial", "arguments": {}, "_meta": []}),
            request(4, "tools/call", {"name": 7, "arguments": {}}),
            request(5, "tools/call", {"name": "missing", "arguments": {}}),
        ])
        self.assertEqual(status, 0)
        for reply in replies[1:4]:
            self.assertEqual(reply["error"]["code"], -32602)
        self.assertTrue(replies[4]["result"]["isError"])
        self.assertEqual(replies[4]["result"]["content"][0]["text"],
                         "Choose first-game or build-mcp-extension.")

        status, replies, _ = run([
            initialize(1),
            request(2, "tools/call", {"name": "missing", "arguments": {}}),
        ], name="memory", extension=StubExtension(RuntimeError("secret path")))
        self.assertEqual(status, 0)
        self.assertIn("256 KiB", replies[1]["result"]["content"][0]["text"])
        self.assertNotIn("secret path", str(replies))


class MainTests(unittest.TestCase):
    def test_main_tutorial(self):
        payload = (json.dumps(initialize(1)) + "\n" + json.dumps(request(2, "ping")) + "\n").encode("ascii")
        sink = io.BytesIO()
        with patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
             patch.object(sys, "stdout", SimpleNamespace(buffer=sink)):
            status = mcp.main(["tutorial"])
        self.assertEqual(status, 0)
        replies = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2])
        self.assertIn("Available tutorials:", replies[0]["result"]["instructions"])
        self.assertEqual(replies[1]["result"], {})

    def test_main_memory_absolute_path(self):
        with tempfile.TemporaryDirectory(prefix="native memory ") as tmp:
            folder = str(Path(tmp).resolve())
            payload = (json.dumps(initialize(1)) + "\n").encode("ascii")
            sink = io.BytesIO()
            with patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
                 patch.object(sys, "stdout", SimpleNamespace(buffer=sink)):
                status = mcp.main(["memory", folder])
        self.assertEqual(status, 0)
        replies = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "brilliance-memory")
        self.assertIn("Ask before saving", replies[0]["result"]["instructions"])

    def test_main_invalid_path_and_arguments(self):
        bad = ([], ["unknown"], ["tutorial", "extra"], ["memory"], ["memory", "relative/memory"],
               ["memory", "relative/memory", "extra"], ["memory", "C:relative"])
        for argv in bad:
            with self.subTest(argv=argv):
                sink = io.BytesIO()
                with patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b""))), \
                     patch.object(sys, "stdout", SimpleNamespace(buffer=sink)):
                    self.assertEqual(mcp.main(argv), 2)
                self.assertEqual(sink.getvalue(), b"")


if __name__ == "__main__":
    unittest.main()
