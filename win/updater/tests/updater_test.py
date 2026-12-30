"""Strictly headless host regression for the standalone whole-product Updater.exe.

Runs with stdlib Python only (CTest: python -I -B). Pass --exe PATH to check a built
Updater.exe; with no arguments it looks in the usual local build output directories.
All invocations use hidden, inert local Python and PowerShell entry points. No build,
feed, GPU, elevation, network, console allocation or changes outside a temporary directory.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "win/tests"))
from dashboard_fixture import install_manager


FAKE_MANAGE = """import json, os, sys
with open("calls.log", "a", encoding="utf-8") as log:
    print(json.dumps([sys.executable, os.getcwd(), sys.flags.isolated, sys.dont_write_bytecode,
                      *sys.orig_argv[1:]]), file=log)
if os.environ.get("FAKE_UP_TO_DATE"):
    print("update: Brilliance 0.4.2 is up to date (stable releases)")
sys.exit(int(os.environ.get("FAKE_INSTALL_EXIT", "0")))
"""

# Previous installations: serve.ps1 -Update drives the whole package.
FAKE_SERVE = """param([switch]$Update, [switch]$WhatIf, [switch]$Rollback)
$ErrorActionPreference = 'Stop'
$Utf8 = New-Object Text.UTF8Encoding($false)
[Console]::OutputEncoding = $Utf8
$log = Join-Path $PSScriptRoot 'calls.log'
$keys = @($PSBoundParameters.Keys | Sort-Object) -join ','
$line = "$keys|cwd=$((Get-Location).Path)|file=$PSCommandPath"
[IO.File]::AppendAllText($log, $line + "`n", $Utf8)
if ($WhatIf -and $env:FAKE_WHATIF_EXIT) { Write-Host "fake: preview exit $env:FAKE_WHATIF_EXIT"; exit [int]$env:FAKE_WHATIF_EXIT }
if ($env:FAKE_INSTALL_EXIT -and -not $WhatIf) { Write-Host "fake: install exit $env:FAKE_INSTALL_EXIT"; exit [int]$env:FAKE_INSTALL_EXIT }
if ($env:FAKE_UP_TO_DATE) { Write-Host "update: Brilliance 0.4.2 is up to date (stable releases; the newest is 0.4.2)"; exit 0 }
if ($WhatIf) { Write-Host "update: fake offer Brilliance 2026.12.28" }
else { Write-Host "update: fake whole package applied" }
exit 0
"""

# Recovery and earlier installations: active package script, -PackageDir <absolute>, no -Update.
# Wrong switches (including -Update) and missing -PackageDir fail immediately.
FAKE_CANONICAL = """[CmdletBinding()]
param(
  [string]$PackageDir = '',
  [switch]$WhatIf,
  [switch]$Rollback,
  [switch]$Notice,
  [switch]$StartRefresh,
  [switch]$WaitRefresh,
  [switch]$Inspect,
  [switch]$Verify,
  [switch]$Repair
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Utf8 = New-Object Text.UTF8Encoding($false)
[Console]::OutputEncoding = $Utf8
if (-not $PackageDir -or -not (Test-Path -LiteralPath $PackageDir -PathType Container)) {
  Write-Host "fake canonical: invalid -PackageDir"; exit 1
}
$keys = @($PSBoundParameters.Keys | Sort-Object) -join ','
if ($keys -match 'Update') { Write-Host "fake canonical: -Update is not accepted"; exit 1 }
$line = "$keys|pkg=$PackageDir|cwd=$((Get-Location).Path)|file=$PSCommandPath"
[IO.File]::AppendAllText((Join-Path $PackageDir 'calls.log'), $line + "`n", $Utf8)
if ($Notice -or $StartRefresh) { exit 0 }
if ($Inspect -or $Verify) { Write-Host '{"ok":true}'; exit 0 }
if ($WhatIf -and $env:FAKE_WHATIF_EXIT) { Write-Host "fake: preview exit $env:FAKE_WHATIF_EXIT"; exit [int]$env:FAKE_WHATIF_EXIT }
if ($env:FAKE_INSTALL_EXIT -and -not $WhatIf) { Write-Host "fake: install exit $env:FAKE_INSTALL_EXIT"; exit [int]$env:FAKE_INSTALL_EXIT }
if ($env:FAKE_UP_TO_DATE) { Write-Host "update: Brilliance 0.4.2 is up to date (stable releases; the newest is 0.4.2)"; exit 0 }
if ($WhatIf) { Write-Host "update: fake offer Brilliance 2026.12.28" }
else { Write-Host "update: fake whole package applied" }
exit 0
"""


def find_exe():
    env = os.environ.get("BRILLIANCE_UPDATER_EXE")
    candidates = []
    if env:
        candidates.append(Path(env))
    build = os.environ.get("RAD_BUILD_DIR") or os.environ.get("CMAKE_BINARY_DIR")
    if build:
        candidates.extend(Path(build) / sub for sub in ("Updater.exe", "updater-test/Updater.exe", "updater/Updater.exe"))
    candidates.extend([
        REPO / "build-win" / "host" / "updater-test" / "Updater.exe",
        REPO / "build-win" / "hip" / "updater" / "Updater.exe",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def norm(path):
    return os.path.normcase(os.path.normpath(str(path)))


def scratch_base():
    configured = os.environ.get("RAD_TEST_TMPDIR")
    if configured:
        base = Path(configured)
    else:
        job = os.environ.get("RED_SCHED_JOB", "").split("-")
        suffix = job[2] if len(job) > 2 else str(os.getpid())
        base = REPO / "artifacts" / "updater-test" / suffix
    base.mkdir(parents=True, exist_ok=True)
    return base


class UpdaterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXE:
            raise unittest.SkipTest("no built Updater.exe found; pass --exe PATH")
        assert EXE.is_file()

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="case-", dir=scratch_base())
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.other_cwd = self.scratch / "elsewhere"
        self.other_cwd.mkdir()
        self.root = self.make_package(self.scratch / "Brilliance 日本 !")
        self.exe = self.root / "Updater.exe"

    def clear_calls(self, root=None):
        (root or self.root).joinpath("calls.log").unlink(missing_ok=True)

    def install_exe(self, root):
        root.mkdir(parents=True, exist_ok=True)
        exe = root / "Updater.exe"
        shutil.copy2(EXE, exe)
        return exe

    def make_package(self, root, exe=True):
        """Legacy flat package: root\\serve.ps1 -Update."""
        root.mkdir(parents=True, exist_ok=True)
        if exe:
            self.install_exe(root)
        (root / "serve.ps1").write_text(FAKE_SERVE, encoding="ascii")
        return root

    def make_modern(self, root, exe=True, hidden=False):
        """New flat package: canonical libexec\\brilliance\\update.ps1, no serve.ps1."""
        root.mkdir(parents=True, exist_ok=True)
        if exe:
            self.install_exe(root)
        self.write_canonical(root, hidden=hidden)
        return root

    def write_canonical(self, package, hidden=False):
        script = package / "libexec" / "brilliance" / "update.ps1"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(FAKE_CANONICAL, encoding="ascii")
        if hidden:
            subprocess.run(["attrib", "+h", str(script)], capture_output=True, timeout=15,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        return script

    def make_python(self, root):
        self.make_modern(root)
        install_manager(root)
        (root / "serve.ps1").unlink()
        (root / "engine/manage.py").write_text(FAKE_MANAGE, encoding="ascii")
        return root

    def assert_python_calls(self, root, *options):
        calls = self.calls(root)
        self.assertEqual(len(calls), len(options), calls)
        for line, expected in zip(calls, options):
            python, cwd, isolated, no_bytecode, *argv = json.loads(line)
            self.assertEqual(norm(python), norm(root / "runtime/python/python.exe"))
            self.assertEqual(norm(cwd), norm(root))
            self.assertEqual((isolated, no_bytecode), (1, True))
            self.assertEqual(argv, ["-I", "-B", str(root / "engine/manage.py"), "update", *expected])

    def junction(self, link, target):
        made = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(made.returncode, 0, made.stdout + made.stderr)

    def call(self, exe, *args, cwd=None, env=None):
        run_env = os.environ.copy()
        for key in ("FAKE_WHATIF_EXIT", "FAKE_INSTALL_EXIT", "FAKE_UP_TO_DATE"):
            run_env.pop(key, None)
        if env:
            run_env.update(env)
        return subprocess.run(
            [str(exe), *args], cwd=str(cwd or self.other_cwd), env=run_env,
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
            timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)

    def calls(self, root):
        log = root / "calls.log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def parse_call(self, line):
        head, *rest = line.split("|")
        return head, dict(item.split("=", 1) for item in rest)

    def assert_call(self, line, root, keys):
        head, parts = self.parse_call(line)
        self.assertEqual(head, keys)
        self.assertEqual(norm(parts["cwd"]), norm(root))
        self.assertEqual(norm(parts["file"]), norm(root / "serve.ps1"))

    def assert_canonical_call(self, line, package, keys):
        head, parts = self.parse_call(line)
        self.assertEqual(head, keys)
        self.assertEqual(norm(parts["pkg"]), norm(package))
        self.assertEqual(norm(parts["cwd"]), norm(package))
        self.assertEqual(norm(parts["file"]),
                         norm(package / "libexec" / "brilliance" / "update.ps1"))

    def assert_refused(self, result, *args):
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("whole-product", result.stdout + result.stderr)

    # ------------------------------------------------------------------ legacy installs
    def test_help_never_calls_cli(self):
        for flag in ("-Help", "-?", "--help"):
            with self.subTest(flag=flag):
                result = self.call(self.exe, flag)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("whole-product", result.stdout)
                self.assertIn("Full stays Full and Server stays Server", result.stdout)
                self.assertIn("-Rollback", result.stdout)
                self.assertIn("-Repair", result.stdout)
                self.assertIn("-Recovery", result.stdout)
                self.assertEqual(self.calls(self.root), [])

    def test_refuses_component_updates_and_arbitrary_args(self):
        refused = [
            ("-Component", "Desktop"), ("-Update", "-Desktop"), ("-Desktop",),
            ("-KTQ",), ("-Update", "-KTQ"), ("-Update", "-Channel", "prerelease"),
            ("-Update", "-Prerelease"), ("-Update", "-ExpectedUpdate", "abc"),
            ("-Update", "-Command", "Write-Host hi"), ("-Update", "-Yes"),
            ("-Update", "-Rollback"), ("-Rollback", "-WhatIf"),
            ("-WhatIf", "extra"), ("some.zip",), ("--force",),
            ("-Notice", "-Update"), ("-Notice", "-Verify"), ("-Inspect", "-Verify"), ("-Inspect", "-Repair"), ("-Verify", "-Repair"),
            ("-Update", "-Inspect"), ("-Update", "-Verify"), ("-Update", "-Repair"),
            ("-WhatIf", "-Repair"), ("-Rollback", "-Inspect"), ("-Inspect", "extra"),
            ("-Recovery",), ("-Recovery", "-Component", "Desktop"), ("-Recovery", "-Update", "-KTQ"),
            ("-Recovery", "-PackageDir", "."), ("-Recovery", "-Inspect", "-Repair"),
            ("-Recovery", "-Recovery", "-Verify"), ("-Recovery", "-Help"),
        ]
        for args in refused:
            with self.subTest(args=args):
                result = self.call(self.exe, *args)
                self.assert_refused(result)
                self.assertEqual(self.calls(self.root), [])

    def test_whatif_checks_from_exe_location_not_cwd(self):
        result = self.call(self.exe, "-WhatIf")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("fake offer", result.stdout)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update,WhatIf")
        self.clear_calls()
        for args in (("-WhatIf",), ("-Update", "-WhatIf")):
            with self.subTest(args=args):
                fresh = self.make_package(self.scratch / f"alt {' '.join(a.strip('-') for a in args)} 日本")
                alt_result = self.call(fresh / "Updater.exe", *args)
                self.assertEqual(alt_result.returncode, 0, alt_result.stdout + alt_result.stderr)
                self.assertEqual(len(self.calls(fresh)), 1)

    def test_headless_explicit_updates_and_guided_refusal(self):
        result = self.call(self.exe, "-Update")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update")
        self.clear_calls()

        rollback = self.call(self.exe, "-Rollback")
        self.assertEqual(rollback.returncode, 0, rollback.stdout + rollback.stderr)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0].split("|")[0], "Rollback,Update")
        self.clear_calls()

        guided = self.call(self.exe)
        self.assertEqual(guided.returncode, 3, guided.stdout + guided.stderr)
        self.assertIn("interactive console", guided.stdout + guided.stderr)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update,WhatIf")

    def test_install_failure_propagates_headless(self):
        result = self.call(self.exe, "-Update", env={"FAKE_INSTALL_EXIT": "17"})
        self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
        self.assertIn("install exit 17", result.stdout)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update")

    def test_exits_propagate_and_failed_check_blocks_install(self):
        preview = self.call(self.exe, "-WhatIf", env={"FAKE_WHATIF_EXIT": "42"})
        self.assertEqual(preview.returncode, 42, preview.stdout + preview.stderr)
        self.assertIn("preview exit 42", preview.stdout)
        self.clear_calls()

        update = self.call(self.exe, env={"FAKE_WHATIF_EXIT": "42"})
        self.assertEqual(update.returncode, 42, update.stdout + update.stderr)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update,WhatIf")

    def test_side_by_side_and_version_folder_layouts(self):
        for layout in ("current-junction", "versions"):
            with self.subTest(layout=layout):
                root = self.make_package(self.scratch / f"root {layout} 日本")
                (root / "update-state.json").write_text("{}\n", encoding="ascii")
                versions = root / "versions" / "2026.12.20"
                versions.mkdir(parents=True)
                if layout == "versions":
                    exe = versions / "Updater.exe"
                    shutil.copy2(EXE, exe)
                else:
                    self.junction(root / "current", versions)
                    exe = root / "current" / "Updater.exe"
                    shutil.copy2(EXE, exe)
                result = self.call(exe, "-WhatIf")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                calls = self.calls(root)
                self.assertEqual(len(calls), 1, calls)
                self.assert_call(calls[0], root, "Update,WhatIf")
                self.assertEqual(self.calls(versions), [])

    def test_versions_folder_without_side_by_side_marker_stays_local(self):
        plain = self.make_package(self.scratch / "plain 日本", exe=False)
        version = plain / "versions" / "1.0"
        version.mkdir(parents=True)
        exe = self.make_package(version)
        result = self.call(exe / "Updater.exe", "-WhatIf")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.calls(plain), [])
        calls = self.calls(version)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], version, "Update,WhatIf")

    def test_up_to_date_skips_prompt_and_install(self):
        env = {"FAKE_UP_TO_DATE": "1"}
        explicit = self.call(self.exe, "-Update", env=env)
        self.assertEqual(explicit.returncode, 0, explicit.stdout + explicit.stderr)
        self.assertIn("is up to date", explicit.stdout)
        self.assertNotIn("completed", explicit.stdout)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update")
        self.clear_calls()

        guided = self.call(self.exe, env=env)
        self.assertEqual(guided.returncode, 0, guided.stdout + guided.stderr)
        self.assertIn("is up to date", guided.stdout)
        self.assertNotIn("interactive console", guided.stdout + guided.stderr)
        calls = self.calls(self.root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], self.root, "Update,WhatIf")

    def test_legacy_redirected_old_rollback(self):
        root = self.make_package(self.scratch / "old rollback 日本")
        (root / "update-state.json").write_text('{"active":"2026.12.28","previous":"0.4.2"}\n',
                                                encoding="ascii")
        active = root / "versions" / "2026.12.28"
        previous = root / "versions" / "0.4.2"
        for version in (active, previous):
            version.mkdir(parents=True)
            shutil.copy2(EXE, version / "Updater.exe")
        self.junction(root / "current", active)
        self.junction(root / "current.old", previous)
        result = self.call(root / "current.old" / "Updater.exe", "-Rollback")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_call(calls[0], root, "Rollback,Update")
        self.assertEqual(self.calls(previous), [])

    def test_legacy_new_modes_fail_closed(self):
        for flag in ("-Notice", "-Inspect", "-Verify", "-Repair"):
            with self.subTest(flag=flag):
                result = self.call(self.exe, flag)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("new", result.stdout + result.stderr)
                self.assertEqual(self.calls(self.root), [])

    def test_missing_serve_ps1_fails_closed(self):
        empty = self.scratch / "no package"
        empty.mkdir()
        exe = self.install_exe(empty)
        result = self.call(exe, "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("serve.ps1", result.stdout + result.stderr)

    # ------------------------------------------------------------------ packaged Python
    def test_python_commands_and_guided_preview(self):
        root = self.make_python(self.scratch / "Python 日本 !")
        exe = root / "Updater.exe"
        for args, calls in (
            (("-Update",), [()]),
            (("-Update", "-WhatIf"), [("-WhatIf",)]),
            (("-Notice",), [("-StartRefresh", "-WaitRefresh"), ("-Notice",)]),
            (("-WhatIf",), [("-WhatIf",)]),
            (("-Rollback",), [("-Rollback",)]),
            (("-Inspect",), [("-Inspect",)]),
            (("-Verify",), [("-Verify",)]),
            (("-Repair",), [("-Repair",)]),
        ):
            with self.subTest(args=args):
                self.clear_calls(root)
                result = self.call(exe, *args, env={"PYTHONHOME": str(self.other_cwd)})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_python_calls(root, *calls)
        for env, status in (({}, 3), ({"FAKE_UP_TO_DATE": "1"}, 0)):
            self.clear_calls(root)
            result = self.call(exe, env=env)
            self.assertEqual(result.returncode, status, result.stdout + result.stderr)
            self.assert_python_calls(root, ("-WhatIf",))

    def test_python_uses_active_package_even_from_previous(self):
        root = self.make_python(self.scratch / "versioned")
        old = self.make_python(root / "versions/0.4.2")
        active = self.make_python(root / "versions/0.4.3")
        (root / "update-state.json").write_text('{"active":"0.4.3","previous":"0.4.2"}')
        self.junction(root / "current.old", old)
        self.junction(root / "current", active)
        for package in (root, old, root / "current.old"):
            self.clear_calls(active)
            result = self.call(package / "Updater.exe", "-Inspect")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assert_python_calls(active, ("-Inspect",))
            self.assertEqual(self.calls(root) + self.calls(old), [])
        (root / "current").unlink()
        result = self.call(root / "Updater.exe", "-Rollback")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_python_calls(old, ("-Rollback",))

    def test_python_failure_never_replayed(self):
        root = self.make_python(self.scratch / "failed operation")
        for args, expected in ((("-Update",), ()), (("-Repair",), ("-Repair",)),
                               ((), ("-WhatIf",)), (("-Notice",), ("-StartRefresh", "-WaitRefresh"))):
            with self.subTest(args=args):
                self.clear_calls(root)
                result = self.call(root / "Updater.exe", *args, env={"FAKE_INSTALL_EXIT": "19"})
                self.assertEqual(result.returncode, 19, result.stdout + result.stderr)
                self.assert_python_calls(root, expected)

    def test_python_can_repair_missing_recovery_without_legacy_dispatch(self):
        root = self.make_python(self.scratch / "missing recovery")
        self.make_package(root, exe=False)  # A legacy shim must not own this operation.
        (root / "libexec/brilliance/update.ps1").unlink()
        exe = root / "Updater.exe"
        for flag in ("-Verify", "-Repair"):
            self.clear_calls(root)
            result = self.call(exe, flag)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assert_python_calls(root, (flag,))
        self.clear_calls(root)
        result = self.call(exe, "-Recovery", "-Repair")
        self.assertEqual(result.returncode, 1)
        self.assertIn("update.ps1", result.stderr)
        self.assertEqual(self.calls(root), [])
        python = root / "runtime/python/python.exe"
        python.write_bytes(b"not an executable")
        for missing in (False, True):
            if missing:
                python.unlink()
            result = self.call(exe, "-Update")
            self.assertEqual(result.returncode, 1)
            self.assertIn("update.ps1", result.stderr)
            self.assertEqual(self.calls(root), [])

    def test_recovery_before_and_after_python_start(self):
        root = self.make_python(self.scratch / "recovery")
        exe = root / "Updater.exe"
        runtime = root / "runtime/python"
        # A real interpreter that cannot import encodings has already started.
        (runtime / "python._pth").write_text("missing-stdlib\n", encoding="ascii")
        result = self.call(exe, "-Update")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("-Recovery -Verify", result.stderr)
        self.assertEqual(self.calls(root), [])
        result = self.call(exe, "-Recovery", "-Repair")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.calls(root)), 1)
        self.assert_canonical_call(self.calls(root)[0], root, "PackageDir,Repair")
        # An invalid image and a missing file cannot have started a transaction.
        python = runtime / "python.exe"
        python.write_bytes(b"not an executable")
        for missing in (False, True):
            self.clear_calls(root)
            if missing:
                python.unlink()
            result = self.call(exe, "-Update")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(self.calls(root)), 1)
            self.assert_canonical_call(self.calls(root)[0], root, "PackageDir")
        # The legacy serve.ps1 shim must never stand in for independent recovery.
        result = self.call(self.exe, "-Recovery", "-Update")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.calls(self.root), [])

    def test_redirected_python_paths_never_trigger_fallback(self):
        root = self.make_python(self.scratch / "redirects")
        for name in ("engine", "engine/manage.py", "runtime", "runtime/python", "runtime/python/python.exe"):
            with self.subTest(name=name):
                path = root / name
                saved = path.with_name(path.name + ".saved")
                path.rename(saved)
                self.junction(path, saved if saved.is_dir() else self.other_cwd)
                result = self.call(root / "Updater.exe", "-WhatIf")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("redirected", result.stderr)
                self.assertEqual(self.calls(root), [])
                path.unlink()
                saved.rename(path)

    # ---------------------------------------------------------- canonical PowerShell
    def test_modern_whatif_needs_no_serve(self):
        root = self.make_modern(self.scratch / "modern 日本 !", hidden=True)
        self.assertFalse((root / "serve.ps1").exists())
        exe = root / "Updater.exe"
        for args, expected in ((("-WhatIf",), "PackageDir,WhatIf"),
                               (("-Update", "-WhatIf"), "PackageDir,WhatIf")):
            with self.subTest(args=args):
                self.clear_calls(root)
                result = self.call(exe, *args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("fake offer", result.stdout)
                calls = self.calls(root)
                self.assertEqual(len(calls), 1, calls)
                self.assert_canonical_call(calls[0], root, expected)

    def test_modern_update_and_guided_refusal(self):
        root = self.make_modern(self.scratch / "modern update 日本")
        exe = root / "Updater.exe"
        result = self.call(exe, "-Update")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], root, "PackageDir")
        self.clear_calls(root)

        result = self.call(exe, "-Update", env={"FAKE_INSTALL_EXIT": "19"})
        self.assertEqual(result.returncode, 19, result.stdout + result.stderr)
        self.assertEqual(len(self.calls(root)), 1)
        self.clear_calls(root)

        result = self.call(exe, env={"FAKE_WHATIF_EXIT": "37"})
        self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
        self.assertEqual(len(self.calls(root)), 1)
        self.clear_calls(root)

        guided = self.call(exe)
        self.assertEqual(guided.returncode, 3, guided.stdout + guided.stderr)
        self.assertIn("interactive console", guided.stdout + guided.stderr)
        calls = self.calls(root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], root, "PackageDir,WhatIf")
        self.clear_calls(root)

        for up_to_date in (True, False):
            with self.subTest(up_to_date=up_to_date):
                self.clear_calls(root)
                env = {"FAKE_UP_TO_DATE": "1"} if up_to_date else None
                result = self.call(exe, "-Update", env=env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(len(self.calls(root)), 1, self.calls(root))
                if up_to_date:
                    self.assertIn("is up to date", result.stdout)
                self.clear_calls(root)
                result = self.call(exe, env={"FAKE_UP_TO_DATE": "1"})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("is up to date", result.stdout)
                calls = self.calls(root)
                self.assertEqual(len(calls), 1, calls)
                self.assert_canonical_call(calls[0], root, "PackageDir,WhatIf")

    def test_modern_rollback(self):
        root = self.make_modern(self.scratch / "modern rollback 日本")
        result = self.call(root / "Updater.exe", "-Rollback")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(root)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], root, "PackageDir,Rollback")

    def test_modern_notice_only_refreshes_and_reads(self):
        root = self.make_modern(self.scratch / "notice")
        result = self.call(root / "Updater.exe", "-Notice")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(root)
        self.assertEqual(len(calls), 2, calls)
        self.assert_canonical_call(calls[0], root, "PackageDir,StartRefresh,WaitRefresh")
        self.assert_canonical_call(calls[1], root, "Notice,PackageDir")

    def test_modern_exclusive_modes(self):
        root = self.make_modern(self.scratch / "modern modes 日本")
        exe = root / "Updater.exe"
        for flag in ("-Inspect", "-Verify", "-Repair"):
            with self.subTest(flag=flag):
                self.clear_calls(root)
                result = self.call(exe, flag)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if flag in ("-Inspect", "-Verify"):
                    self.assertEqual(result.stdout.strip(), '{"ok":true}')
                calls = self.calls(root)
                self.assertEqual(len(calls), 1, calls)
                self.assert_canonical_call(
                    calls[0], root, ",".join(sorted(("PackageDir", flag.lstrip("-")))))

    def test_modern_versioned_redirect_and_moved_paths(self):
        root = self.make_modern(self.scratch / "versioned modern 日本", exe=True)
        active = root / "versions" / "2026.12.28"
        previous = root / "versions" / "2026.12.27"
        for package in (active, previous):
            self.write_canonical(package)
            shutil.copy2(EXE, package / "Updater.exe")
        # A decoy inert script in the inactive version must never be called.
        (previous / "libexec" / "brilliance" / "update.ps1").write_text(
            "Write-Host 'wrong version'; exit 9\n", encoding="ascii")
        (root / "update-state.json").write_text('{"active":"2026.12.28","previous":"2026.12.27"}\n',
                                                encoding="ascii")
        self.junction(root / "current", active)
        self.junction(root / "current.old", previous)
        self.assertFalse((root / "serve.ps1").exists())

        for label, exe in (
            ("root", root / "Updater.exe"),
            ("current", root / "current" / "Updater.exe"),
            ("current.old", root / "current.old" / "Updater.exe"),
            ("active version", active / "Updater.exe"),
            ("previous version", previous / "Updater.exe"),
        ):
            with self.subTest(location=label):
                self.clear_calls(active)
                result = self.call(exe, "-Inspect")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("wrong version", result.stdout)
                calls = self.calls(active)
                self.assertEqual(len(calls), 1, calls)
                self.assert_canonical_call(calls[0], active, "Inspect,PackageDir")

        # A moved or renamed installation folder resolves -PackageDir from its new location.
        self.clear_calls(active)
        moved = self.scratch / "moved install 日本 !"
        moved.mkdir()
        shutil.copytree(root / "versions", moved / "versions", symlinks=True)
        shutil.copy2(EXE, moved / "Updater.exe")
        shutil.copy2(root / "update-state.json", moved / "update-state.json")
        moved_active = moved / "versions" / "2026.12.28"
        self.junction(moved / "current", moved_active)
        result = self.call(moved / "Updater.exe", "-Verify")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(moved_active)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], moved_active, "PackageDir,Verify")
        self.assertEqual(self.calls(active), [])

    def test_unsafe_topology_refused(self):
        root = self.make_modern(self.scratch / "unsafe 日本")
        (root / "versions").mkdir()
        outside = self.scratch / "outside"
        outside.mkdir()
        self.write_canonical(outside)
        self.junction(root / "current", outside)
        result = self.call(root / "Updater.exe", "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("unsafe", result.stdout + result.stderr)
        self.assertEqual(self.calls(root), [])
        self.assertEqual(self.calls(outside), [])
        (root / "current").unlink()
        self.clear_calls(root)

        # A target inside versions but one level too deep is also outside immediate versions.
        nested = root / "versions" / "2026.12.28" / "nested"
        nested.mkdir(parents=True)
        self.write_canonical(nested)
        self.junction(root / "current", root / "versions" / "2026.12.28")
        self.junction(root / "current.old", nested)
        result = self.call(root / "Updater.exe", "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("unsafe", result.stdout + result.stderr)
        self.assertEqual(self.calls(root / "versions" / "2026.12.28"), [])
        self.assertEqual(self.calls(nested), [])
        (root / "current.old").unlink()
        (root / "current").unlink()
        self.clear_calls(root)

        # A real current folder where a versioned install needs a junction is malformed.
        bad_current = root / "current"
        bad_current.mkdir()
        self.write_canonical(bad_current)
        result = self.call(root / "Updater.exe", "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("junction", result.stdout + result.stderr)
        self.assertEqual(self.calls(bad_current), [])
        self.assertIn("malformed", result.stdout + result.stderr)

    def test_malformed_and_redirected_topology_refused(self):
        root = self.make_modern(self.scratch / "topology 日本")
        active = root / "versions" / "2026.12.28"
        active.mkdir(parents=True)
        self.write_canonical(active)
        shutil.copy2(EXE, active / "Updater.exe")
        self.junction(root / "current", active)
        outside = self.scratch / "outside topology"
        outside.mkdir()
        self.write_canonical(outside)
        exe = root / "Updater.exe"
        self.assertEqual(self.call(exe, "-WhatIf").returncode, 0)
        self.clear_calls(active)

        # versions itself redirected.
        real_versions = root / "versions"
        moved_versions = self.scratch / "versions elsewhere"
        shutil.copytree(real_versions, moved_versions)
        shutil.rmtree(real_versions)
        self.junction(real_versions, moved_versions)
        result = self.call(exe, "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("redirected", result.stdout + result.stderr)
        self.assertEqual(self.calls(moved_versions / "2026.12.28"), [])
        (real_versions).unlink()
        shutil.move(str(moved_versions), str(real_versions))

        # Active package's libexec / libexec\\brilliance ancestors redirected.
        for relative in ("libexec", "libexec\\brilliance"):
            with self.subTest(redirected=relative):
                parts = relative.split("\\")
                original = active.joinpath(*parts)
                elsewhere = self.scratch / ("redirected " + parts[-1])
                shutil.copytree(original, elsewhere)
                shutil.rmtree(original)
                self.junction(original, elsewhere)
                result = self.call(exe, "-WhatIf")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("redirected", result.stdout + result.stderr)
                target = elsewhere / "update.ps1" if len(parts) == 2 else elsewhere / "brilliance" / "update.ps1"
                self.assertFalse(target.with_name("calls.log").exists())
                original.unlink()
                shutil.move(str(elsewhere), str(original))
                self.clear_calls(active)

        # A root libexec junction to current\\libexec is normal on versioned installs.
        shutil.rmtree(root / "libexec")
        self.junction(root / "libexec", active / "libexec")
        result = self.call(exe, "-WhatIf")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(active)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], active, "PackageDir,WhatIf")
        self.clear_calls(active)

        # versions folder without current / current.old must not fall back to root.
        (root / "current").unlink()
        result = self.call(exe, "-WhatIf")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("current", result.stdout + result.stderr)
        self.assertEqual(self.calls(root), [])
        self.assertEqual(self.calls(active), [])

    def test_interrupted_upgrade_current_old(self):
        root = self.make_modern(self.scratch / "interrupted 日本")
        previous = root / "versions" / "2026.12.27"
        previous.mkdir(parents=True)
        self.write_canonical(previous)
        shutil.copy2(EXE, previous / "Updater.exe")
        self.junction(root / "current.old", previous)
        self.assertFalse((root / "current").exists())
        result = self.call(root / "Updater.exe", "-Inspect")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(previous)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], previous, "Inspect,PackageDir")
        self.clear_calls(previous)

        result = self.call(root / "current.old" / "Updater.exe", "-Rollback")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls(previous)
        self.assertEqual(len(calls), 1, calls)
        self.assert_canonical_call(calls[0], previous, "PackageDir,Rollback")

    def test_modern_script_redirect_refused(self):
        root = self.make_modern(self.scratch / "redirected script", exe=True)
        outside = self.scratch / "script elsewhere"
        outside.mkdir()
        fake = outside / "update.ps1"
        fake.write_text(FAKE_CANONICAL, encoding="ascii")
        script = root / "libexec" / "brilliance" / "update.ps1"
        script.unlink()
        self.junction(script, fake)
        for args in (("-Inspect",), ("-Recovery", "-Repair")):
            result = self.call(root / "Updater.exe", *args)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("redirected", result.stdout + result.stderr)
            self.assertEqual(self.calls(outside), [])


class ResultPrinter(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"RESULT {test._testMethodName} pass", flush=True)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        print(f"RESULT {test._testMethodName} fail", flush=True)

    def addError(self, test, err):
        super().addError(test, err)
        print(f"RESULT {getattr(test, '_testMethodName', test.id())} fail", flush=True)

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        print(f"RESULT {getattr(test, '_testMethodName', test.id())} skip {reason}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Check Updater.exe against local fake packages.")
    parser.add_argument("--exe", type=Path, help="path to the built Updater.exe")
    args = parser.parse_args()
    global EXE
    EXE = args.exe.resolve() if args.exe else find_exe()
    if args.exe and not EXE.is_file():
        parser.error(f"missing updater executable: {EXE}")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(UpdaterTests)
    runner = unittest.TextTestRunner(verbosity=0, resultclass=ResultPrinter)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
