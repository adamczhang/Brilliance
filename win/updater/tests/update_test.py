"""Windows updater checks against local, GitHub-shaped release metadata."""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


WIN = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WIN / "tests"), str(WIN)]
from dashboard_fixture import install_manager
from engine import update, update_feed

SHELL = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
CMD = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"


def scratch_directory(prefix):
    base = Path(os.environ.get("RAD_TEST_TMPDIR") or WIN.parent / "artifacts" / "updater-test")
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base.resolve())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def identity(package, version, commit="2" * 40, dirty=False, files=None):
    manifest = {"brilliance": version, "source_commit": commit, "source_dirty": dirty, "files": files or {}}
    if version != "0.4.2":
        manifest.update(edition="full", package=f"Brilliance-{version}-{commit[:7]}-win64-full")
        manifest["brilliance_runtime"] = dict(
            schema=2, mode="integrated", device="brt-hip", source_commit=commit,
            supervisor="runtime/brt/radiance.exe", rank="bin/radiance.exe")
    write_json(package / "MANIFEST.json", manifest)


def release(root, version, checksum=True, commit="2222222", suffix="-full"):
    package = f"Brilliance-{version}-{commit}-win64{suffix}.zip"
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
        scratch = scratch_directory("launcher ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "Portable \u65e5\u672c !"
        self.root.mkdir()
        self.launcher = self.root / "Brilliance Server.cmd"
        shutil.copyfile(WIN / "app" / self.launcher.name, self.launcher)
        install_manager(self.root)

    def record_serve(self):
        (self.root / "engine/manage.py").write_text(
            "import json, sys\n"
            "assert sys.flags.isolated and sys.dont_write_bytecode\n"
            "print(json.dumps(sys.argv[1:]))\n"
            "sys.exit(37)\n", encoding="ascii")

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
        self.record_serve()
        model = r"C:\models\a & b!" + "\u65e5\u672c.rad"
        for code_page in (437, 65001):
            with self.subTest(code_page=code_page):
                result = self.call_launcher(code_page, "test-profile", "-Bus", "6", "-Model", model,
                                            "-Env", "ONE=one two", "-WhatIf")
                self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
                self.assertEqual(json.loads(result.stdout), [
                    "serve", "test-profile", "-Bus", "6", "-Model", model,
                    "-Env", "ONE=one two", "-WhatIf"])

    def test_help_uses_active_catalog_and_never_calls_serve(self):
        for name, expected in (("", "flat-profile"), ("current.old", "previous-profile"),
                               ("current", "active-profile")):
            base = self.root / name
            if name:
                install_manager(base)
            if name == "current":
                (base / "Brilliance Desktop.exe").touch()
            write_json(base / "libexec/brilliance/recommended.json", {
                "first_test": {"profile": f"{expected}-first"},
                "recommended": [{"profile": expected}, {"profile": f"{expected}-first"}],
            })
            result = self.call_launcher(437)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")
            for text in (expected, '"Brilliance Server.cmd"', 'README.txt', 'docs\\SERVER.md'):
                self.assertIn(text, result.stdout)
            self.assertEqual('Brilliance Desktop.exe' in result.stdout, expected == "active-profile")
            self.assertEqual(result.stdout.splitlines().count(f"  {expected}-first"), 1)
            self.assertIn(f"  {expected}", result.stdout.splitlines())
            self.assertNotIn('{"', result.stdout)

    def test_explicit_empty_profile_with_switches_still_calls_serve(self):
        self.record_serve()
        result = self.call_launcher(437, "", "-WhatIf")
        self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout), ["serve", "", "-WhatIf"])


class UpdateCheckTests(unittest.TestCase):
    """Offline whole-product CLI update and rollback (no in-app updater)."""

    def setUp(self):
        # An elevated updater ignores the fixture feed and would ask GitHub.
        self.assertFalse(ctypes.windll.shell32.IsUserAnAdmin() or update_feed.elevated(),
                         "run this test from a shell that is not elevated")
        scratch = scratch_directory("update é ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.package = self.root / "Portable 日本"
        self.package.mkdir()
        identity(self.package, "0.4.2")
        self.updater = self.package / "libexec/brilliance/update.ps1"
        self.updater.parent.mkdir(parents=True)
        shutil.copyfile(WIN / "libexec/update.ps1", self.updater)
        self.feed = self.root / "feed.json"
        self.env = {**os.environ, "LOCALAPPDATA": str(self.root / "profile"), "TEMP": str(self.root),
                    "TMP": str(self.root), "BRILLIANCE_UPDATE_API": self.feed.as_uri(),
                    "BRILLIANCE_UPDATE_TEST_PROCS": "none"}
        self.env.pop("BRILLIANCE_NO_UPDATE_CHECK", None)

    def invoke(self, package, *args, status=0):
        # The native updater launches the physical active package even through current.
        package = package.resolve()
        run = subprocess.run(
            [package / "runtime/python/python.exe", "-I", "-B", package / "engine/manage.py", "update", *args],
            env=self.env, cwd=package, stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(run.returncode, status, run.stdout + run.stderr)
        return run.stdout if status == 0 else run.stdout + run.stderr

    def test_forward_update_preserves_existing_ownership_contracts(self):
        def problems(before, after):
            return list(update._check_release(
                {"components": after}, "", "", "", {"components": before},
                repair=False, migration=False))

        legacy = {"schema": 1}
        combined = dict(legacy, providers={"radiance": "engine", "ktq": "ktq"})
        split = dict(combined, schema=2, provider_versions=update.PROVIDER_VERSIONS)
        self.assertEqual(problems(combined, dict(combined, schema=2)),
                         ["an update requires current provider versions"])
        current = dict(split, products={"server": {}, "updater": {}})
        managed = {"components": current, "files": {"engine/manage.py": "hash"}}
        self.assertEqual(list(update._check_release(
            {"components": current, "files": {}}, "", "", "", managed, repair=False, migration=False)),
            ["missing Server product manager"])
        for before, after, reason in (
                (combined, legacy, "missing components.providers contract"),
                (split, combined, "cannot downgrade components schema"),
                (current, split, "missing components.products contract")):
            with self.subTest(reason=reason):
                self.assertEqual(problems(before, after), [reason])
                self.assertEqual(problems(after, before), [])
                self.assertEqual(problems(before, before), [])

    def test_notice_and_legacy_preview_use_local_full_offer(self):
        install_manager(self.package)
        write_json(self.feed, [release(self.root, "0.4.4", suffix="-server"), release(self.root, "0.4.3")])
        self.invoke(self.package, "-StartRefresh", "-WaitRefresh")
        self.feed.unlink()
        notice = self.invoke(self.package, "-Notice")
        self.assertIn("Brilliance 0.4.3", notice)
        self.assertIn("Updater.exe -Update", notice)
        write_json(self.feed, [release(self.root, "0.4.3")])
        run = run_ps(self.package / "serve.ps1", "-Update", "-WhatIf", env=self.env)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0.4.3", run.stdout)
        self.assertFalse((self.package / "versions").exists())

    def test_flat_and_versioned_updates_preserve_launchers_and_user_data(self):
        # Recreate the legacy 0.4.2 through 0.4.4 payloads required by rollback validation.
        launchers = ("Brilliance Desktop.exe", "Brilliance Server.cmd")
        desktop = (*launchers, "Updater.exe", "bin/BrillianceDashboard.exe", "bin/WebView2Loader.dll",
                   "tools/dashboard.ps1", "dashboard/dashboard.py",
                   "tools/goose/goose-acp.exe")
        scheduler = ("dashboard/goose_runtime_contract.py", "dashboard/goose_scheduler_runtime.py",
                     "dashboard/goose_scheduler_relay.py", "tools/goose/goose.exe", "tools/goose/LICENSE.txt",
                     "tools/goose/msvcp140.dll", "tools/goose/vcruntime140.dll", "tools/goose/vcruntime140_1.dll")
        common = ("bin/radiance.exe", "libexec/brilliance/settings.ps1",
                  "profiles/test.yaml", "share/radiance/test.txt", *desktop)

        def populate(folder, version, guides, omit=()):
            install_manager(folder)
            required = common if version == "0.4.2" else (
                *common, *scheduler, "runtime/brt/radiance.exe", "dashboard/model_plugins.py",
                "libexec/brilliance/native-local.yaml")
            for name in (name for name in (*required, *guides) if name not in omit):
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"{name} {version}", encoding="utf-8")
            files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
            identity(folder, version, files=files)

        populate(self.package, "0.4.2", ["SUPPORT.md"], omit=launchers)
        root_updater = self.package / "Updater.exe"
        original_updater = root_updater.read_bytes()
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
            sidecar = Path(str(archive) + ".sha256")
            # Only Full is downloadable. An older updater would follow the plain ZIP.
            entry["assets"][:0] = release(self.root, version, suffix="")["assets"]
            write_json(self.feed, [release(self.root, "0.5.1", suffix=""),
                                   release(self.root, "0.5.0", suffix="-server"), entry])
            active = self.package if version == "0.4.3" else self.package / "current"

            if version == "0.4.3":
                self.assertIn(archive.name, self.invoke(active, "-WhatIf"))
                sidecar.write_text(f"{'0' * 64}  {archive.name}\n", encoding="ascii")
                self.assertIn("SHA-256", self.invoke(active, status=1))
                self.assertFalse((self.package / "versions").exists())
                self.assertFalse((self.package / "update-state.json").exists())
                self.assertEqual(settings.read_bytes(), original)
            sidecar.write_text(f"{checksum}  {archive.name}\n", encoding="ascii")

            # External CLI install: no Dashboard status, confirmation or finish hooks.
            self.assertIn(f"downloading {archive.name}", self.invoke(active))
            current = self.package / "current"
            self.assertEqual(current.resolve(), self.package / "versions" / version)
            if version == "0.4.3":
                self.assertTrue((self.package / "runtime/python/python.exe").is_file())
            for name in launchers:
                self.assertEqual((self.package / name).read_text(encoding="utf-8"), f"{name} 0.4.3")
            self.assertEqual(root_updater.read_bytes(), original_updater)
            self.assertEqual((self.package / "versions/0.4.2/Updater.exe").read_bytes(), original_updater)
            self.assertEqual((self.package / "docs/SUPPORT.md").read_bytes(), (stage / "docs/SUPPORT.md").read_bytes())
            self.assertTrue((self.package / "docs/AGENT-INSTRUCTIONS.md").is_file())
            self.assertTrue((self.package / "docs/SERVER.md").is_file())
            self.assertTrue((self.package / "README.txt").is_file())
            self.assertEqual(settings.read_bytes(), original)

            # Both repair implementations must accept the exact same staged Full release.
            package = current.resolve()
            inspected = json.loads(self.invoke(package, "-Inspect"))
            self.assertTrue(inspected["ok"], inspected)
            self.assertEqual(inspected["version"], version)
            if version == "0.4.3":
                # Break only this fixture's active interpreter. Recovery must work without it.
                (package / "runtime/python/python.exe").unlink()
                recovery = run_ps(package / "libexec/brilliance/update.ps1",
                                  "-PackageDir", package, "-Repair", env=self.env)
                self.assertEqual(recovery.returncode, 0, recovery.stdout + recovery.stderr)
            else:
                (package / "docs/SERVER.md").write_bytes(b"damaged")
                (package / "libexec/brilliance/update.ps1").unlink()
                failed = json.loads(self.invoke(package, "-Verify", status=1))
                self.assertEqual([item["path"] for item in failed["corrupt"]], ["docs/SERVER.md"])
                self.assertEqual(failed["missing"], ["libexec/brilliance/update.ps1"])
                self.invoke(package, "-Repair")
            verified = json.loads(self.invoke(package, "-Verify"))
            self.assertTrue(verified["ok"], verified)
            self.assertEqual(verified["verified"], verified["managed"])
            self.assertEqual(settings.read_bytes(), original)
            self.invoke(current, "-Rollback")
            self.assertEqual(current.resolve(), self.package / "versions/0.4.2")
            self.assertFalse((self.package / "runtime/python/python.exe").exists())
            self.assertTrue((current / "SUPPORT.md").is_file())
            self.assertFalse((current / "docs/SUPPORT.md").exists())
            self.assertEqual(settings.read_bytes(), original)
            self.assertEqual(root_updater.read_bytes(), original_updater)
            for name in launchers:
                self.assertEqual((self.package / name).read_text(encoding="utf-8"), f"{name} 0.4.3")

    def test_no_in_app_updater_endpoints_or_notification_hooks(self):
        dashboard = (WIN / "dashboard/dashboard.py").read_text(encoding="utf-8")
        html = (WIN / "dashboard/index.html").read_text(encoding="utf-8")
        host = (WIN / "app/host.cpp").read_text(encoding="utf-8")
        for name, text in (("dashboard.py", dashboard), ("index.html", html), ("host.cpp", host)):
            with self.subTest(name=name):
                self.assertNotIn("/api/update", text)
                self.assertNotIn('"UPDATE ', text)
                self.assertNotIn("RELEASE_NOTES", text)
        self.assertFalse((WIN / "dashboard/updates.py").exists())
        self.assertFalse((WIN / "dashboard/updates.js").exists())


if __name__ == "__main__":
    unittest.main()
