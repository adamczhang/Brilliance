"""Offline checks for the support command, redaction and the v1 review boundary."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import support  # noqa: E402

CONTRACT = WIN / "support/contract/v1"
POLICY = json.loads((CONTRACT / "policy.json").read_bytes())


class Redaction(unittest.TestCase):
    def test_excerpts_credentials_and_diagnostics(self):
        value = ("[DEBUG] req fixture last user: sample excerpt\r\n"
                 "I config.yaml: model fixture = C:/Users/Synthetic/models/sample.rad\n"
                 "I config.yaml: server host [fe80::1%3], port 8000\n"
                 "I proxy https://example:placeholder@example.invalid/service\n"
                 "D[1] req fixture last user: another excerpt\n"
                 "I rank 0000:03:00.0 prompt_tokens=12 --api-key 'sample opaque text'")
        for keep in (True, False):
            counts = Counter()
            clean = support._hide(value, counts, log=True, keep=keep)
            self.assertEqual("sample excerpt" in clean, keep)
            self.assertEqual("another excerpt" in clean, keep)
            self.assertEqual(counts["debug_prompt"], 0 if keep else 2)
            self.assertNotRegex(clean, "Synthetic|fe80|placeholder|opaque")
            self.assertIn("0000:03:00.0 prompt_tokens=12", clean)
            self.assertIn("/models/sample.rad", clean)
            with patch.object(support, "_cards", side_effect=OSError):
                env = support._environment(clean)
            self.assertEqual(env["gpu"], "unknown")
            self.assertEqual(len(env["resolved_settings"]), 2)
            self.assertNotRegex(json.dumps(env), "Synthetic|fe80")

    def test_multi_card_metadata(self):
        data = ("DriverVersion=1.2\0Name=Adapter A\0\0"
                "Name=Adapter B\0DriverVersion=1.3\0")
        with patch.dict(sys.modules, {"_wmi": Mock()}):
            sys.modules["_wmi"].exec_query.return_value = data
            self.assertEqual(list(support._cards()), [{"name": "Adapter A", "driver": "1.2"},
                                                       {"name": "Adapter B", "driver": "1.3"}])

    def test_blocks_and_folded_values(self):
        value = ("server:\r\n  private-settings: # mapping\r\n    value: hidden\r\n"
                 "  password: >-\r\n    first\r\n\r\n    second\r\n  port: 8000\r\n")
        clean = support._hide(value, Counter(), profile=True)
        self.assertNotRegex(clean, "first|second|hidden")
        self.assertIn("port: 8000\r\n", clean)

    def test_bench_bounds_types_and_unicode(self):
        row = {"prompt_id": "\U0001f600" * 512, "completion_tokens": 2147483647, "error": "HTTP 401: example\nbody"}
        bench = {"schema": 2, "single_stream": {"fixture": [row]}, "env": {"HOST": "example.invalid"}}
        data = support._bench(json.dumps(bench), POLICY, Counter(), False)
        clean = json.loads(data)
        self.assertEqual(clean["env"]["HOST"], "[redacted]")
        self.assertEqual(clean["single_stream"]["fixture"][0]["error"], "HTTP 401: [redacted]")
        for key, item in (("prompt_id", row["prompt_id"] + "x"), ("completion_tokens", True),
                          ("completion_tokens", 1.5), ("completion_tokens", 2147483648), ("ok", 1),
                          ("ttft_ms", -1), ("ttft_ms", 1e13), ("update_gaps_ms", [True]),
                          ("update_gaps_ms", [None]), ("extra", 1)):
            with self.subTest(key=key), patch.dict(row, {key: item}), self.assertRaises(support.ReportError):
                support._bench(json.dumps(bench), POLICY, Counter(), False)
        for text in ('{"schema":2,"schema":2}', '{"schema":2,"env":{"a":NaN}}',
                     '{"schema":2,"env":{"a":"\\u0000"}}', '{"schema":2,"env":{"a":"\\ud800"}}'):
            with self.assertRaises((support.ReportError, UnicodeError)):
                support._bench(text, POLICY, Counter(), False)


class Command(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("RAD_TEST_TMPDIR") or WIN.parent / "build-win/host/tmp")
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "review here"
        self.log = self.root / "crash.log"
        self.log.write_text("Brilliance 0.4.0\n", encoding="utf-8")
        self.prepare = ["-Log", str(self.log), "-OutputDirectory", str(self.out)]
        self.ticket = self.root / "ticket.json"
        self.responses = json.loads((CONTRACT / "fixtures/responses.json").read_bytes())
        self.ticket.write_text(json.dumps(self.responses["ticket"]), encoding="utf-8")
        self.upload = ["-Upload", "-PreparedReport", str(self.out / "report.json"), "-TicketFile", str(self.ticket)]

    def invoke(self, argv, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = support.main(WIN, argv)
        self.assertEqual(status, expected)
        self.assertNotIn(self.responses["ticket"]["ticket"], stdout.getvalue() + stderr.getvalue())
        return stdout.getvalue(), stderr.getvalue()

    def test_no_submission_without_explicit_consent(self):
        with patch.object(support, "_send") as send, patch.dict(os.environ, BRILLIANCE_SUPPORT_ENDPOINT=""):
            self.invoke(self.prepare)
            self.assertIn("isn't available", self.invoke(self.upload + ["-ConfirmUpload"], 1)[1])
            for url in ("http://example.invalid", "https://user@example.invalid", "https://example.invalid/?unexpected",
                        "http://127.0.0.1:1#fragment", "http://127.0.0.1.example.invalid"):
                os.environ["BRILLIANCE_SUPPORT_ENDPOINT"] = url
                self.assertIn("HTTPS", self.invoke(self.upload + ["-ConfirmUpload"], 1)[1])
            os.environ["BRILLIANCE_SUPPORT_ENDPOINT"] = "https://example.invalid"
            with patch.object(sys, "stdin", io.StringIO("yes\n")):
                _, prompt = self.invoke(self.upload, 1)
            self.assertIn(POLICY["consent_text"], prompt)
            self.assertIn("Upload cancelled", prompt)
            self.invoke(self.prepare + ["-ConfirmUpload"], 1)
            send.assert_not_called()
            self.assertTrue(self.ticket.exists())

    def test_expert_summary_stays_local(self):
        self.log.write_text("I tiers: rank 0 routed experts: VRAM 11.45 GiB (3072), pinned pool 0 B (0), "
                            "RAM store 0 B (0 of a 0 B budget), drive 0 B (0); file tier: C:/private/Synthetic\n",
                            encoding="utf-8")
        output, info = self.invoke(self.prepare)
        self.assertEqual(json.loads(output), json.loads((self.out / "manifest.json").read_bytes()))
        self.assertIn("INFO: Rank 0", info)
        self.assertIn("VRAM 11.45 GiB (3072)", info)
        self.assertIn("file reads unknown", info)
        self.assertNotIn("Synthetic", info)
        self.assertNotIn("Observed RAM copies", (self.out / "report.json").read_text(encoding="utf-8"))

    def test_report_mismatch_and_conflicting_receipt_preserve_ticket(self):
        self.invoke(self.prepare)
        receipt = self.out / "receipt.json"
        receipt.write_bytes(b"{}")
        manifest_path = self.out / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        body = (self.out / "report.json").read_bytes()
        with patch.object(support, "_send", return_value=self.responses["200"]) as send, \
                patch.dict(os.environ, BRILLIANCE_SUPPORT_ENDPOINT="https://example.invalid"):
            manifest["include_conversation"] = True
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertIn("disagree", self.invoke(self.upload + ["-ConfirmUpload"], 1)[1])
            send.assert_not_called()
            manifest["include_conversation"] = False
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output, diagnostic = self.invoke(self.upload + ["-ConfirmUpload"], 1)
            self.assertEqual(json.loads(output), self.responses["200"])
            self.assertIn("retained", diagnostic)
            self.assertTrue(self.ticket.exists())
            self.assertEqual(receipt.read_bytes(), b"{}")
            self.assertEqual(sha256(send.call_args.args[2]).hexdigest(), manifest["upload_sha256"])
            self.assertEqual(send.call_args.args[2], body)

    def test_force_preserves_unrelated_files(self):
        self.invoke(self.prepare)
        extra = self.out / "keep.txt"
        extra.write_bytes(b"unrelated")
        self.assertIn("other files", self.invoke(self.prepare + ["-Force"], 1)[1])
        self.assertEqual(extra.read_bytes(), b"unrelated")
        self.assertEqual(list(self.root.glob(".brilliance-support-*")), [])

    def test_public_only_when_envelope_too_large(self):
        with patch.object(support, "_object", return_value={**POLICY, "max_envelope_bytes": 1}):
            output, diagnostic = self.invoke(self.prepare)
        self.assertIsNone(json.loads(output)["upload_sha256"])
        self.assertIn("private upload limits", diagnostic)
        self.assertFalse((self.out / "report.json").exists())
        self.assertTrue((self.out / self.log.name).exists())


if __name__ == "__main__":
    unittest.main()
