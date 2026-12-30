"""Offline fixtures for the Python fetcher. No sockets or installed models."""
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from engine import hfget


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data if isinstance(data, bytes) else json.dumps(data).encode())
        self.status = status
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key] = value


def file(name, body):
    return dict(type="file", path=name, size=len(body), lfs={"oid": hashlib.sha256(body).hexdigest()})


class FetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "store & cache"
        self.state = self.root / "status.json"
        self.gate = self.root / "gate"
        self.alias = self.root / "map.json"
        self.note = self.root / "resolved.txt"
        self.repo = "test/model"
        env = patch.dict(os.environ, HF_ENDPOINT="https://hub.invalid", HF_TOKEN="",
                         BRILLIANCE_FETCH_STATE=str(self.state), BRILLIANCE_FETCH_GATE=str(self.gate),
                         BRILLIANCE_REPO_ALIASES_TEST=str(self.alias), HFGET_JOBS="2")
        env.start()
        self.addCleanup(env.stop)
        opener = patch("urllib.request.build_opener")
        self.open = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.rev = "a" * 40

    def invoke(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = hfget.main([self.repo, str(self.dest), "main", *args])
        return code, out.getvalue()

    def respond(self, listing, *responses):
        self.open.side_effect = [Response({"sha": self.rev}), Response(listing), *responses]

    def test_large_eta_and_live_bytes(self):
        p = hfget.Progress(hfget.Options(self.repo))
        for elapsed, total, done, rate, eta in (
                (10, 42789744640 + 100000, 100000, 10000, 4278975),
                (1, 10, 3, 3, 3), (10, 50, 100, 10, 0), (0.5, 10000, 5000, 0, None),
                (10, 10000, 1000 - 200, 80, 115)):
            p.total, p.done, p.phase = total, 0, ""
            with patch.object(hfget.time, "monotonic", return_value=p.started + elapsed):
                p.publish("transferring", done)
            self.assertEqual(json.loads(self.state.read_text()), dict(
                repository=self.repo, phase="transferring", bytes=done, total=total, rate=rate, eta=eta))

    def test_metadata_only_paged_and_ascii(self):
        self.gate.touch()
        entry = file("folder/文.rad", b"x")
        self.open.side_effect = [Response({"sha": self.rev}),
                                 Response([], Link='<https://hub.invalid/tree?cursor=2>; rel="next"'),
                                 Response([entry])]
        code, output = self.invoke("-PlanJson", "-ResolvedTo", str(self.note))
        self.assertEqual(code, 0, output)
        self.assertIn("/tree/" + self.rev, self.open.call_args_list[1].args[0].full_url)
        self.assertIn(r"\u6587", output)
        self.assertEqual(json.loads(output.split("hfget-json: ")[1]),
                         {"files": [{"path": entry["path"], "bytes": 1}]})
        self.assertFalse(self.dest.exists() or self.state.exists() or self.note.exists())

    def test_redirects_do_not_leak_authorization(self):
        request = Request("https://hub.invalid/a", headers={"Range": "bytes=3-"})
        request.add_unredirected_header("Authorization", "Bearer fixture")
        redirect = hfget.Redirect()
        for target, expected in (("https://hub.invalid/b", "Bearer fixture"),
                                 ("https://cdn.invalid/b", None), ("https://hub.invalid:444/b", None)):
            req = redirect.redirect_request(request, None, 302, "", {}, target)
            self.assertEqual(req.get_header("Authorization"), expected)
            self.assertEqual(req.get_header("Range"), "bytes=3-")
        with self.assertRaises(hfget.Failure):
            redirect.redirect_request(request, None, 302, "", {}, "http://hub.invalid/a")

    def test_hostile_page_and_redacted_errors(self):
        os.environ["HF_TOKEN"] = "fixture-auth"
        self.open.side_effect = [Response({}), Response([], Link='<https://hub.invalid@evil.invalid/>; rel="next"')]
        code, output = self.invoke("-Plan")
        self.assertEqual(code, 1, output)
        self.assertEqual(self.open.call_count, 2)
        self.assertNotIn("fixture-auth", output)
        self.open.side_effect = [Response({}), OSError("secret-signed-url?signature=fixture-auth")]
        code, output = self.invoke("-Plan")
        self.assertEqual(code, 3, output)
        self.assertNotIn("secret-signed-url", output)
        self.assertNotIn("fixture-auth", output)

    def test_no_bearer_on_cleartext_mirrors(self):
        os.environ.update(HF_TOKEN="fixture-auth", HF_ENDPOINT="http://mirror.invalid")
        code, output = self.invoke("-Plan")
        self.assertEqual(code, 2, output)
        self.assertNotIn("fixture-auth", output)
        self.open.assert_not_called()

    def test_plan_and_out_of_space_preserve_old_copy(self):
        self.dest.mkdir()
        path = self.dest / "m.rad"
        path.write_bytes(b"x")
        mark = self.dest / ".hfget-manifest-m.rad"
        record = hashlib.sha256(b"x").hexdigest() + "\tm.rad\n"
        mark.write_text(record)
        self.respond([file("m.rad", b"yy")])
        self.assertEqual(self.invoke("m.rad", "-Plan")[0], 0)
        self.respond([file("m.rad", b"yy")])
        with patch.object(hfget.shutil, "disk_usage") as space:
            space.return_value.free = 1
            self.assertEqual(self.invoke("m.rad")[0], 3)
        self.assertEqual(path.read_bytes(), b"x")
        self.assertEqual(mark.read_text(), record)
        self.assertFalse((self.dest / ".hfget-partial-m.rad").exists())

    def test_split_verified_and_reused(self):
        parts = {"sub/s.rad.part-00": b"a", "sub/s.rad.part-01": b"b"}
        sums = {**parts, "sub/s.rad": b"ab"}
        sums_text = "".join(f"{hashlib.sha256(body).hexdigest()}  {Path(name).name}\n"
                            for name, body in sums.items())
        files = {**parts, "sub/SHA256SUMS": sums_text.encode()}
        listing = [file(name, body) for name, body in files.items()]
        os.environ["HFGET_JOBS"] = "1"
        self.respond(listing, *(Response(body) for body in files.values()))
        code, output = self.invoke("sub/s.rad")
        self.assertEqual(code, 0, output)
        self.assertEqual((self.dest / "sub/s.rad").read_bytes(), b"ab")
        self.assertFalse(any((self.dest / p).exists() for p in parts))
        self.respond(listing)
        code, output = self.invoke("sub/s.rad")
        self.assertEqual(code, 0, output)
        self.assertIn("0 bytes (0.00 GiB) to fetch", output)
        self.assertEqual(self.open.call_count, 7)

    def test_bad_listing_fails_before_any_transfer(self):
        for item in [file(n, b"") for n in ("../x", "x.", "a:b", "NUL.txt", "a/.hfget-partial",
                                           "a/.hfget-joined-x", "a#b", "a\\b", "M.RAD")] + [
                {"type": "file", "path": "x", "size": n} for n in (-1, True, "12", None)] + [
                dict(file("x", b""), lfs={"oid": "invalid"})]:
            with self.subTest(item=item):
                self.respond([file("m.rad", b"a"), item])
                code, output = self.invoke("m.rad")
                self.assertEqual(code, 1, output)
                self.assertFalse(self.dest.exists())

    @patch.object(hfget, "RETRY_DELAY", 0)
    def test_retry_range_integrity_and_warm_cache(self):
        entry = file("m.rad", b"abcdef")
        self.respond([entry], Response(b"abc"), Response(b"def", 206, **{"Content-Range": "bytes 3-5/6"}))
        code, output = self.invoke("m.rad")
        self.assertEqual(code, 0, output)
        self.assertEqual(self.open.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual((self.dest / "m.rad").read_bytes(), b"abcdef")
        self.assertEqual(json.loads(self.state.read_text())["bytes"], 6)
        self.respond([entry])
        self.assertEqual(self.invoke("m.rad")[0], 0)
        self.assertEqual(self.open.call_count, 6)
        self.respond([file("m.rad", b"654321")], Response(b"abcdef"))
        code, output = self.invoke("m.rad")
        self.assertEqual(code, 1, output)
        self.assertFalse((self.dest / "m.rad").exists())
        self.assertFalse((self.dest / ".hfget-manifest-m.rad").exists())
        self.assertTrue((self.dest / ".hfget-partial-m.rad").exists())

    def test_ignored_or_wrong_range_never_appends(self):
        self.dest.mkdir()
        part = self.dest / "m.rad"
        part.write_bytes(b"abc")
        for response in (Response(b"abcdef"), Response(b"def", 206, **{"Content-Range": "bytes 0-2/6"})):
            self.respond([file("m.rad", b"abcdef")], response)
            self.assertEqual(self.invoke("m.rad")[0], 1)
            self.assertEqual(part.read_bytes(), b"abc")
            self.assertFalse((self.dest / ".hfget-manifest-m.rad").exists())

    def test_reviewed_destination_pinned_and_offline_resolution(self):
        self.alias.write_text(json.dumps({"renamed": [{"from": "old/model", "to": self.repo}]}))
        self.dest = self.root / self.repo
        held = self.root / "old/model"
        held.mkdir(parents=True)
        (held / "m.rad").write_bytes(b"x")
        (held / ".hfget-manifest-m.rad").write_text(hashlib.sha256(b"x").hexdigest() + "\tm.rad\n")
        self.respond([file("m.rad", b"x")])
        code, output = self.invoke("m.rad", "-ReviewedDest")
        self.assertEqual(code, 1, output)
        self.assertIn("The download details changed", output)
        self.open.side_effect = [OSError(), OSError()]
        self.assertEqual(self.invoke("m.rad", "-ResolvedTo", str(self.note))[0], 3)
        self.assertEqual(self.note.read_bytes(), str(held).encode())
        self.assertFalse(self.dest.exists())

    def test_failure_waits_for_other_owned_writer(self):
        barrier = threading.Barrier(2)
        stopped = threading.Event()

        def writer(hub, prefix, work):
            barrier.wait(timeout=5)
            if work.entry.path == "a":
                raise hfget.Failure("fixture failure")
            if hub.progress.stop.wait(5):
                stopped.set()

        self.respond([file("a", b"x"), file("b", b"y")])
        with patch.object(hfget, "download", writer):
            self.assertEqual(self.invoke()[0], 1)
        self.assertTrue(stopped.is_set())
        self.assertEqual([p.name for p in self.dest.iterdir()], [".hfget-partial"])


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout))
