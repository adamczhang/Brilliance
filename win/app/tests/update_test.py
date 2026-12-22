"""Windows updater checks against local, GitHub-shaped release metadata."""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


WIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WIN / "dashboard"))
from updates import Updates
SHELL = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
CMD = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def identity(package, version, commit="2" * 40, dirty=False, files=None):
    write_json(package / "MANIFEST.json", {"brilliance": version, "source_commit": commit,
                                           "source_dirty": dirty, "files": files or {}})


def release(root, version, checksum=True, commit="1234abc"):
    package = f"Brilliance-{version}-{commit}-win64.zip"
    zip_asset = {"name": package, "size": 120, "browser_download_url": (root / package).as_uri()}
    sha_asset = {"name": f"{package}.sha256", "size": 64,
                 "browser_download_url": (root / f"{package}.sha256").as_uri()}
    return {"tag_name": f"v{version}", "prerelease": "-" in version, "draft": False,
            "assets": [zip_asset, sha_asset] if checksum else [zip_asset],
            "html_url": "https://example.invalid/release"}


def run_ps(script, *args, env=None):
    return subprocess.run([str(SHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-File", str(script), *map(str, args)], env=env, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=120,
                          creationflags=subprocess.CREATE_NO_WINDOW)


class ServerLauncherTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="launcher ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "Portable \u65e5\u672c !"
        self.root.mkdir()
        self.launcher = self.root / "Brilliance Server.cmd"
        shutil.copyfile(WIN / "app" / self.launcher.name, self.launcher)
        (self.root / "serve.ps1").write_text(
            "param($Profile, [int]$Bus, $Model, $Env, [switch]$WhatIf)\n"
            "[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)\n"
            "@{profile=$Profile; bus=$Bus; model=$Model; env=$Env; whatif=[bool]$WhatIf} | ConvertTo-Json -Compress\n"
            "exit 37\n", encoding="ascii")

    def call_launcher(self, code_page, *args):
        command = subprocess.list2cmdline([str(self.launcher), *args])
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        return subprocess.run(
            f'"{CMD}" /d /v:off /s /c "chcp {code_page} >nul && {command}"',
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
            startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=15)

    def test_forwards_profile_switches_text_and_exit_status(self):
        model = r"C:\models\a & b!" + "\u65e5\u672c.rad"
        for code_page in (437, 65001):
            with self.subTest(code_page=code_page):
                result = self.call_launcher(code_page, "test-profile", "-Bus", "6", "-Model", model,
                                            "-Env", "ONE=one two", "-WhatIf")
                self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
                self.assertEqual(json.loads(result.stdout),
                                 {"profile": "test-profile", "bus": 6, "model": model,
                                  "env": "ONE=one two", "whatif": True})

    def test_help_uses_active_catalog_and_never_calls_serve(self):
        for base, profile in ((self.root, "flat-profile"), (self.root / "current", "active-profile")):
            write_json(base / "libexec/brilliance/recommended.json", {
                "first_test": {"profile": f"{profile}-first"},
                "recommended": [{"profile": profile}, {"profile": f"{profile}-first"}],
            })
        for expected in ("flat-profile", "active-profile"):
            if expected == "active-profile":
                shutil.copyfile(self.root / "serve.ps1", self.root / "current/serve.ps1")
            result = self.call_launcher(437)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")
            for text in (expected, 'PowerShell:', 'Command Prompt:', 'docs\\PREVIEW.md',
                         'Brilliance Desktop.exe', 'Press any key'):
                self.assertIn(text, result.stdout)
            self.assertEqual(result.stdout.splitlines().count(f"  {expected}-first"), 1)
            self.assertIn(f"  {expected}", result.stdout.splitlines())
            self.assertNotIn('{"', result.stdout)

    def test_explicit_empty_profile_with_switches_still_calls_serve(self):
        result = self.call_launcher(437, "", "-WhatIf")
        self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["whatif"])


class UpdateCheckTests(unittest.TestCase):
    def setUp(self):
        # An elevated updater ignores the fixture feed and would ask GitHub.
        self.assertFalse(ctypes.windll.shell32.IsUserAnAdmin(), "run this test from a shell that is not elevated")
        scratch = tempfile.TemporaryDirectory(prefix="update é ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.package = self.root / "Portable 日本"
        self.package.mkdir()
        identity(self.package, "0.4.2")
        self.updater = self.package / "libexec/brilliance/update.ps1"
        self.updater.parent.mkdir(parents=True)
        shutil.copyfile(WIN / "libexec/update.ps1", self.updater)
        self.feed = self.root / "feed.json"
        self.settings = self.package / "user/settings.json"
        self.env = {**os.environ, "LOCALAPPDATA": str(self.root / "profile"), "TEMP": str(self.root),
                    "TMP": str(self.root), "BRILLIANCE_UPDATE_API": self.feed.as_uri(),
                    "BRILLIANCE_UPDATE_TEST_PROCS": "none"}
        self.env.pop("BRILLIANCE_NO_UPDATE_CHECK", None)

    def status(self, mode="-DashboardCheck"):
        result = run_ps(self.updater, "-PackageDir", self.package, mode, env=self.env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def test_flat_and_versioned_updates_preserve_launchers_and_user_data(self):
        launchers = ("Brilliance Desktop.exe", "Brilliance Server.cmd")
        desktop = (*launchers, "bin/BrillianceDashboard.exe", "bin/WebView2Loader.dll",
                   "tools/dashboard.ps1", "dashboard/dashboard.py", "runtime/python/python.exe",
                   "tools/goose/goose-acp.exe")
        scheduler = ("dashboard/goose_runtime_contract.py", "dashboard/goose_scheduler_runtime.py",
                     "dashboard/goose_scheduler_relay.py", "tools/goose/goose.exe", "tools/goose/LICENSE.txt",
                     "tools/goose/msvcp140.dll", "tools/goose/vcruntime140.dll", "tools/goose/vcruntime140_1.dll")
        common = ("bin/radiance.exe", "serve.ps1", "libexec/brilliance/settings.ps1",
                  "profiles/test.yaml", "share/radiance/test.txt", *desktop)

        def populate(folder, version, guides, omit=()):
            required = common if version == "0.4.2" else (*common, *scheduler)
            for name in (name for name in (*required, *guides) if name not in omit):
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"{name} {version}", encoding="utf-8")
            files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
            identity(folder, version, files=files)

        populate(self.package, "0.4.2", ["SUPPORT.md"], omit=launchers)
        settings = self.package / "user/dashboard/preferences.json"
        write_json(settings, {"schema": 1, "view": "monitor", "welcome_hidden": True})
        original = settings.read_bytes()
        for version in ("0.4.3", "0.4.4"):
            stage = self.root / version
            script = stage / "libexec/brilliance/update.ps1"
            script.parent.mkdir(parents=True)
            shutil.copyfile(WIN / "libexec/update.ps1", script)
            populate(stage, version, ["README.txt", "docs/SUPPORT.md", "docs/AGENT-INSTRUCTIONS.md", "docs/SERVER.md"])
            entry = release(self.root, version)
            archive = self.root / entry["assets"][0]["name"]
            with zipfile.ZipFile(archive, "w") as out:
                for path in stage.rglob("*"):
                    if path.is_file():
                        out.write(path, path.relative_to(stage))
            entry["assets"][0]["size"] = archive.stat().st_size
            checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
            Path(str(archive) + ".sha256").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
            write_json(self.feed, [entry])
            active = self.package if version == "0.4.3" else self.package / "current"

            def invoke(package, *args):
                run = run_ps(package / "libexec/brilliance/update.ps1", "-PackageDir", package, *args, env=self.env)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                return run.stdout

            offer = json.loads(invoke(active, "-DashboardCheck"))
            invoke(active, "-ExpectedUpdate", offer["candidate"]["confirmation"])
            current = self.package / "current"
            for name in launchers:
                self.assertEqual((self.package / name).read_text(encoding="utf-8"), f"{name} 0.4.3")
            invoke(current, "-DashboardFinish")
            self.assertEqual((self.package / "docs/SUPPORT.md").read_bytes(), (stage / "docs/SUPPORT.md").read_bytes())
            self.assertTrue((self.package / "docs/AGENT-INSTRUCTIONS.md").is_file())
            self.assertTrue((self.package / "docs/SERVER.md").is_file())
            self.assertTrue((self.package / "README.txt").is_file())
            self.assertEqual(settings.read_bytes(), original)
            invoke(current, "-Rollback")
            self.assertTrue((current / "SUPPORT.md").is_file())
            self.assertFalse((current / "docs/SUPPORT.md").exists())
            self.assertEqual(settings.read_bytes(), original)
            for name in launchers:
                self.assertEqual((self.package / name).read_text(encoding="utf-8"), f"{name} 0.4.3")

    def test_desktop_alert_for_fresh_release_only(self):
        write_json(self.feed, [release(self.root, "2026.12.19"), release(self.root, "2026.12.20-rc.1")])
        app = SimpleNamespace(user=self.package / "user", closing=False, tray_request=Mock(return_value=True),
                              child_environment=lambda: self.env,
                              powershell=lambda script, args: [str(SHELL), "-NoProfile", "-NonInteractive",
                                                               "-ExecutionPolicy", "Bypass", "-File", str(script), *args])
        self.env["LOCALAPPDATA"] = str(app.user / "dashboard/cache")
        updates = Updates(app, self.package, True)
        updates.preferences({"automatic": True, "notify": True, "channel": "stable"})
        updates.initial_check()
        self.assertFalse(updates.error, updates.error)
        app.tray_request.assert_called_once_with("UPDATE 2026.12.19")
        updates.preferences({"automatic": True, "notify": True, "channel": "prerelease"})
        updates.initial_check()  # The daily throttle returns a cached prerelease.
        app.tray_request.assert_called_once()
        updates.check()
        app.tray_request.assert_called_with("UPDATE 2026.12.20-rc.1")
        self.feed.unlink()
        updates.check()
        self.assertEqual(updates.offer["outcome"], "offline")
        self.assertEqual(app.tray_request.call_count, 2)
        self.assertFalse((self.package / ".update-tmp").exists())

    def test_channels_delivery_and_cached_staleness(self):
        versions = [release(self.root, "0.4.3"), release(self.root, "0.4.5-rc.1")]
        write_json(self.feed, versions)
        regular = self.status()
        self.assertEqual((regular["outcome"], regular["candidate"]["version"]), ("available", "0.4.3"))
        token = regular["candidate"]["confirmation"]
        self.assertRegex(token, r"^[0-9a-f]{64}$")
        self.assertEqual(token, self.status("-DashboardStatus")["candidate"]["confirmation"])
        self.feed.unlink()
        offline = self.status()
        self.assertEqual(offline["outcome"], "offline")
        self.assertTrue(offline["stale"])
        self.assertEqual(offline["candidate"]["version"], "0.4.3")
        write_json(self.feed, versions)
        write_json(self.settings, {"update_channel": "prerelease", "update_check": False})
        before = self.settings.read_bytes()
        newer = self.status()
        self.assertEqual(newer["candidate"]["version"], "0.4.5-rc.1")
        self.assertFalse(newer["automatic"])
        self.assertEqual(before, self.settings.read_bytes())
        self.assertFalse((self.package / "versions").exists())
        self.assertFalse((self.package / ".update-tmp").exists())

    def test_date_versions_rank_above_semantic_versions(self):
        # Releases after 0.4.6 are named by their ship date (README, "Version names").
        identity(self.package, "0.4.6")
        write_json(self.feed, [release(self.root, "0.3.0-alpha.5"), release(self.root, "0.4.6"),
                               release(self.root, "2026.12.13"), release(self.root, "0.4.7")])
        offer = self.status()
        self.assertEqual((offer["outcome"], offer["current"], offer["candidate"]["version"]),
                         ("available", "0.4.6", "2026.12.13"))
        self.assertEqual(offer["candidate"]["asset"], "Brilliance-2026.12.13-1234abc-win64.zip")
        write_json(self.feed, [release(self.root, "2026.12.31"), release(self.root, "2027.01.05"),
                               release(self.root, "2027.01.06-rc1")])
        self.assertEqual(self.status()["candidate"]["version"], "2027.01.05")
        write_json(self.settings, {"update_channel": "prerelease"})
        self.assertEqual(self.status()["candidate"]["version"], "2027.01.06-rc1")
        self.settings.unlink()
        identity(self.package, "2027.01.05")
        write_json(self.feed, [release(self.root, "2027.01.05"), release(self.root, "0.4.9")])
        self.assertEqual(self.status()["outcome"], "current")

    def test_current_missing_checksum_ownership_and_offer_change(self):
        write_json(self.feed, [release(self.root, "0.4.2")])
        self.assertEqual(self.status()["outcome"], "current")
        write_json(self.feed, [release(self.root, "0.4.3", checksum=False)])
        self.assertEqual(self.status()["outcome"], "missing-checksum")
        write_json(self.feed, [release(self.root, "0.4.3")])
        token = self.status()["candidate"]["confirmation"]
        write_json(self.feed, [release(self.root, "0.4.3", commit="4567def")])
        result = run_ps(self.updater, "-PackageDir", self.package, "-ExpectedUpdate", token, env=self.env)
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertFalse((self.package / ".update-tmp").exists())
        write_json(self.root / "install.json", {})
        write_json(self.root / "manifest.json", {})
        write_json(self.settings, {"update_channel": "prerelease"})
        self.env["BRILLIANCE_NO_UPDATE_CHECK"] = "1"
        scoop = self.status()
        self.assertEqual((scoop["kind"], scoop["channel"], scoop["automatic"]), ("scoop", "stable", False))
        self.assertEqual(run_ps(self.updater, "-PackageDir", self.package, env=self.env).returncode, 1)

    def test_snapshot_releases_lock_during_read_offer_and_coalesces(self):
        app = SimpleNamespace(user=self.package / "user", closing=False, tray_request=Mock(return_value=True),
                              lock=threading.Lock(), refresh=lambda: None, process=None, stage="idle",
                              child_environment=lambda: self.env,
                              powershell=lambda script, args: [str(SHELL), "-NoProfile", "-NonInteractive",
                                                               "-ExecutionPolicy", "Bypass", "-File", str(script), *args])
        updates = Updates(app, self.package, True)
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def slow_offer(mode):
            calls.append(mode)
            entered.set()
            release.wait(5)
            return {"kind": "versioned", "outcome": "current", "channel": "stable", "automatic": False}

        updates.read_offer = slow_offer
        t1 = threading.Thread(target=updates.snapshot)
        t2 = threading.Thread(target=updates.snapshot)
        t1.start()
        self.assertTrue(entered.wait(5))
        t2.start()
        release.set()
        t1.join(5)
        t2.join(5)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(len(calls), 1)
        self.assertEqual(updates.offer["channel"], "stable")

        entered.clear()
        release.clear()
        updates.offer_stamp = None
        t3 = threading.Thread(target=updates.snapshot)
        t3.start()
        self.assertTrue(entered.wait(5))
        self.assertTrue(updates.lock.acquire(blocking=False))
        updates.lock.release()
        updates.preferences({"channel": "prerelease", "automatic": True, "notify": False})
        release.set()
        t3.join(5)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(updates.offer_stamp)
        updates.read_offer = lambda _mode: {"kind": "versioned", "outcome": "current",
                                            "channel": "prerelease", "automatic": True}
        self.assertEqual(updates.snapshot()["offer"]["channel"], "prerelease")

        # A manual check may complete while an old status read is blocked.
        # Even a cache hit with unchanged timestamps must win over the old read.
        entered.clear()
        release.clear()
        updates.offer_stamp = None
        current = {"kind": "versioned", "outcome": "current", "channel": "prerelease"}
        updates.read_offer = lambda mode: current if mode == "-DashboardCheck" else slow_offer(mode)
        finished = threading.Event()
        updates.notify_release = lambda _offer: finished.set()
        reader = threading.Thread(target=updates.snapshot)
        reader.start()
        try:
            self.assertTrue(entered.wait(5))
            updates.schedule("check", {})
            self.assertTrue(finished.wait(5))
        finally:
            release.set()
            reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assertIs(updates.offer, current)


if __name__ == "__main__":
    unittest.main()
