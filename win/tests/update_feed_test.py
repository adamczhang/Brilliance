"""Offline updater feed, trust, settings and notice tests for the host suite."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
sys.path.insert(0, str(WIN / "tools"))
import brl_version
from engine import update, update_feed as feed


def release(version, suffix="-full", **fields):
    name = f"Brilliance-{version}-abcdef1-win64{suffix}.zip"
    return {"tag_name": "v" + version, "draft": False, "prerelease": "-" in version,
            "assets": [{"name": name}, {"name": name + ".sha256"}], **fields}


class ReleaseSelection(unittest.TestCase):
    def test_newer_other_edition_does_not_report_up_to_date(self):
        for edition, suffix, other in (("full", "-full", "-server"), ("server", "-server", "-full"),
                                       ("full", "-cpu", "-server-cpu"), ("server", "-server-cpu", "-cpu")):
            info = SimpleNamespace(edition=edition, suffix=suffix)
            releases = [release("2026.12.27", suffix), release("2026.12.28", other)]
            with self.subTest(suffix=suffix), patch.object(feed, "releases", return_value=releases):
                with self.assertRaisesRegex(RuntimeError, f"no matching {edition.title()} package"):
                    update._candidate(info, feed.version("2026.12.27"), False, False)

    def test_unreadable_token_counts_as_elevated(self):
        with patch.object(feed.ctypes, "WinDLL", create=True) as dll:
            dll.return_value.CreateWellKnownSid.return_value = 1
            dll.return_value.CheckTokenMembership.return_value = 0
            self.assertTrue(feed.elevated())
            dll.side_effect = OSError("unavailable")
            self.assertTrue(feed.elevated())

    def test_order_matches_release_tools_and_installed_respin(self):
        versions = ["0.3.0-alpha.2", "0.3.0-alpha.10", "v0.4.6", "0.10.0", "2026.12.18-1",
                    "2026.12.18-r2", "2026.12.18", "2027.01.03-rc", "2027.01.03-rc.1"]
        for a, b in itertools.product(versions, repeat=2):
            self.assertEqual(feed.compare(feed.version(a), feed.version(b)), brl_version.compare(a, b), (a, b))
        v = feed.installed_version(" v2026.12.18-r2 ")
        self.assertEqual(v.text, "2026.12.18-r2")
        self.assertEqual(feed.compare(v, feed.version("2026.12.18")), 0)
        self.assertEqual(feed.installed_version("2026.12.19-r2").pre, "r2")
        hotfix = feed.installed_version("2026.12.30-r2")
        self.assertEqual(feed.compare(hotfix, feed.version("2026.12.30")), 0)
        self.assertLess(feed.compare(hotfix, feed.version("2026.12.31")), 0)
        for bad in (None, 5, {}, "v", "1.2", "v1.2.3/other", "1.2.3+build"):
            self.assertIsNone(feed.version(bad))

    def test_channels_and_exact_asset_pairing(self):
        stable = release("2026.12.20")
        preview = release("2026.12.22-rc.1")
        rows = [release("2026.12.25", draft=True), release("2026.12.24", ""), preview, stable,
                release("2026.12.21", prerelease=True), release("2026.12.21-rc", prerelease=False)]
        self.assertIs(feed.select(rows, False, "-full").release, stable)
        self.assertIs(feed.select(rows, True, "-full").release, preview)
        self.assertIsNone(feed.select(rows, False, "-server"))
        for suffix in ("-server", "-cpu", "-server-cpu", "-gfx1200-preview"):
            row = release("2026.12.19", suffix)
            chosen = feed.select(rows + [row], True, suffix)
            self.assertIs(chosen.zip, row["assets"][0])
            self.assertIs(chosen.sha, row["assets"][1])
            self.assertEqual(feed.asset_pattern(chosen.version.text, suffix).match(chosen.zip["name"])[1],
                             "abcdef1")
        newer = release("2026.12.23")
        newer["assets"][1]["name"] += "\n"
        self.assertIsNone(feed.select(rows + [newer], False, "-full").sha)

    def test_unsafe_or_unrelated_assets_are_skipped(self):
        row = release("1.2.3")
        name = row["assets"][0]["name"]
        for invalid in (name + "\n", "../" + name, name.upper(), name.replace("abcdef1", "abc123"),
                        name.replace("1.2.3", "1x2x3"), name.replace("full", "server"), None):
            self.assertIsNone(feed.select([{**row, "assets": [None, {"name": invalid}]}], True, "-full"))

    def test_migration_needs_boolean_release_flags(self):
        row = release("1.2.3")
        for field in ("draft", "prerelease"):
            for value in (None, 0, True):
                self.assertIsNone(feed.select([{**row, field: value}], False, "-full", True))
        self.assertIsNotNone(feed.select([row], False, "-full", True))


class FeedTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get("RAD_TEST_TMPDIR") or WIN.parent / "artifacts")
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=scratch, prefix="feed check ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.layout = SimpleNamespace(kind="flat", version="0.4.6", user_dir=self.root / "user")
        self.settings = self.layout.user_dir / "settings.json"
        self.source = self.root / "releases #1.json"
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(self.root), BRILLIANCE_NO_UPDATE_CHECK="",
                                     BRILLIANCE_UPDATE_API=self.source.as_uri()))
        self.enterContext(patch.object(feed, "elevated", return_value=False))
        # Even a regression in feed selection must not make real requests.
        self.opener = self.enterContext(patch.object(feed, "build_opener"))
        self.opener.return_value.open.side_effect = AssertionError("unexpected network request")
        self.spawn = self.enterContext(patch.object(feed.subprocess, "Popen"))
        self.cache = self.root / "Brilliance" / "update-check-full.json"

    def notice(self, show=True, start=False, wait=True):
        with redirect_stdout(StringIO()) as out:
            feed.notice(self.layout, "-full", show, start, wait)
        return out.getvalue().strip()

    def test_offline_feed_and_streamed_asset(self):
        row = release("0.4.7")
        self.source.write_text(json.dumps(row), encoding="utf-8-sig")
        self.assertEqual(feed.releases(15), [row])
        dest = self.root / "staged"
        feed.get(self.source.as_uri(), dest, 30)
        self.assertEqual(dest.read_bytes(), self.source.read_bytes())
        with self.assertRaises(FileExistsError):
            feed.get(self.source.as_uri(), dest, 30)
        self.opener.assert_not_called()

    def test_elevated_ignores_override_and_restricts_initial_hosts(self):
        feed.elevated.return_value = True
        self.assertEqual(feed.feed(), feed.API)
        for url in (self.source.as_uri(), "https://github.com.example.org/a", "http://github.com/a",
                    "https://github.com:444/a", "https://@github.com/a", "https://github.com\\@example.org/a",
                    "https://release-assets.githubusercontent.com/a", "https://api.github.com%2f.example.org/a"):
            with self.subTest(url=url), self.assertRaisesRegex(RuntimeError, "https address on GitHub"):
                feed.get(url, self.root / "staged", 30)
        self.opener.assert_not_called()

    def test_redirect_policy(self):
        req = Request("https://github.com/download")
        for asset in (False, True):
            redirect = feed._GitHubRedirect(asset)
            for url in ("http://github.com/a", "https://github.com:123/a", "https://a@github.com/a",
                        "https://github.com.evil.example/a", "https://invalid.githubusercontent.com/a",
                        "file:///abc"):
                with self.assertRaises(RuntimeError):
                    redirect.redirect_request(req, None, 302, "", {}, url)
            allowed = "https://api.github.com:443/download"
            self.assertEqual(redirect.redirect_request(req, None, 302, "", {}, allowed).full_url, allowed)
        cdn = "https://release-assets.githubusercontent.com/asset?signature=fixture"
        self.assertEqual(feed._GitHubRedirect(True).redirect_request(req, None, 302, "", {}, cdn).full_url, cdn)
        with self.assertRaises(RuntimeError):
            feed._GitHubRedirect(False).redirect_request(req, None, 302, "", {}, cdn)

    def test_github_request_and_rate_limit(self):
        feed.elevated.return_value = True
        with patch.object(feed, "_github_opener") as opener:
            get = opener.return_value.open
            get.return_value = BytesIO(b"[]")
            self.assertEqual(feed.releases(5), [])
            req = get.call_args.args[0]
            self.assertEqual(req.full_url, feed.API)
            self.assertEqual(req.get_header("User-agent"), "Brilliance-updater")
            self.assertEqual(req.get_header("Accept"), "application/vnd.github+json")
            self.assertEqual(get.call_args.kwargs["timeout"], 5)
            get.side_effect = HTTPError(feed.API, 403, "Forbidden", {"X-RateLimit-Remaining": "0"}, BytesIO())
            with self.assertRaisesRegex(RuntimeError, "within the hour"):
                feed.releases(5)

    def test_settings_upgrade_and_scoop(self):
        self.layout.user_dir.mkdir()
        original = '{"custom":{"title":"caf\u00e9"},"cards":{"1":3},"update_channel":"old"}'.encode("utf-8-sig")
        self.settings.write_bytes(original)
        feed.set_channel(self.layout, "prerelease")
        self.assertEqual(feed.channel(self.layout), "prerelease")
        expected = {**json.loads(original), "schema": 1, "update_channel": "prerelease"}
        self.assertEqual(json.loads(self.settings.read_bytes()), expected)
        self.layout.kind = "scoop"
        self.assertEqual(feed.channel(self.layout), "stable")
        feed.set_channel(self.layout, "stable")
        self.assertEqual(self.settings.with_suffix(".json.schema-0.bak").read_bytes(), original)

    def test_settings_refusals(self):
        self.layout.user_dir.mkdir()
        for data, channel in (("{}", "nightly"), ("{", "stable"), ('{"schema":2}', "prerelease")):
            self.settings.write_text(data, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                feed.set_channel(self.layout, channel)
            self.assertEqual(self.settings.read_text(encoding="utf-8"), data)

    def test_throttle_cache_isolation_and_offline_retention(self):
        self.assertEqual(self.notice(), "")
        self.assertFalse(self.cache.exists())
        rows = [release("0.4.7"), release("0.4.8-rc.2"), release("0.4.9", "-server")]
        self.source.write_text(json.dumps(rows), encoding="utf-8")
        with patch.object(feed.time, "time", return_value=100000) as clock:
            self.assertEqual(self.notice(False, True), "")
            saved = json.loads(self.cache.read_bytes())
            self.assertTrue(saved["ok"])
            self.assertEqual(saved["stable"]["version"], "0.4.7")
            self.assertEqual(saved["prerelease"]["version"], "0.4.8-rc.2")
            feed.refresh("-server")
            server = json.loads(feed.cache_path("-server").read_bytes())
            self.assertEqual(server["stable"]["version"], "0.4.9")
            self.source.unlink()
            clock.return_value += 86399
            self.notice(False, True)
            self.assertEqual(json.loads(self.cache.read_bytes()), saved)
            clock.return_value += 1
            self.notice(False, True)
        failed = json.loads(self.cache.read_bytes())
        self.assertFalse(failed["ok"])
        self.assertTrue(failed["error"])
        self.assertEqual(failed["stable"], saved["stable"])
        self.assertEqual(self.notice(), "Brilliance 0.4.7 is available: .\\Updater.exe -Update")
        feed.set_channel(self.layout, "prerelease")
        self.assertIn("0.4.8-rc.2 (pre-release)", self.notice())
        self.layout.kind = "scoop"
        self.assertEqual(self.notice(), "Brilliance 0.4.7 is available: scoop update brilliance")
        self.spawn.assert_not_called()

    def test_malformed_cache_and_opt_out(self):
        self.cache.parent.mkdir()
        for row in (release("0.4.7", ""), release("0.4.7", "-server"), release("0.4.7-rc")):
            offer = {"version": row["tag_name"][1:], "asset": row["assets"][0]["name"]}
            self.cache.write_text(json.dumps({"stable": offer}), encoding="utf-8")
            self.assertEqual(self.notice(), "")
        self.cache.unlink()
        with patch.dict(os.environ, BRILLIANCE_NO_UPDATE_CHECK="1"):
            self.assertEqual(self.notice(True, True), "")
        self.layout.user_dir.mkdir()
        self.settings.write_text('{"UPDATE_CHECK":false,"port":-1}', encoding="utf-8")
        self.assertEqual(self.notice(True, True), "")
        self.settings.unlink()
        self.layout.kind = "source"
        self.assertEqual(self.notice(True, True), "")
        self.assertFalse(self.cache.exists())
        self.assertIsNone(feed.cache_path("-bad/../../file"))

    def test_attempt_precedes_background_dispatch_and_limits_retries(self):
        with patch.object(feed.time, "time", return_value=100000):
            self.notice(False, True, False)
            self.assertEqual(json.loads(self.cache.read_bytes())["attempted"], 100000)
            self.notice(False, True, False)
        self.spawn.assert_called_once()
        command = self.spawn.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
        self.assertEqual(command[-2:], ["--refresh", "-full"])
        self.opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
