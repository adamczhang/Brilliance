"""Headless WebView2 discovery for a win/app/build.ps1 -TestHooks SDK build."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


HOST = "bin/BrillianceDashboard.exe"
LOADER = "bin/WebView2Loader.dll"
TEST_HOOK = "BRILLIANCE_D4_TEST".encode("utf-16-le") + b"\0\0"


def probe(root, active, name, expected, *, mode="runtime"):
    log = root / "user/dashboard/host-test.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, "BRILLIANCE_D4_TEST": mode, "TEMP": str(root), "TMP": str(root)}
    env.pop("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", None)
    result = subprocess.run([active / HOST, "--install-root", root], cwd=root, env=env,
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
    trace = log.read_text(encoding="utf-8").strip() if log.exists() else ""
    if expected is None:
        required = ("ERROR Brilliance Desktop could not find a usable Microsoft Edge WebView2 Runtime",
                    "Evergreen Standalone Installer (x64)",
                    "https://developer.microsoft.com/microsoft-edge/webview2/#download-section",
                    "x64 Fixed Version", "msedgewebview2.exe", str(root / "WebView2Runtime"),
                    "reopen Brilliance Desktop.exe")
        passed = result.returncode == 1 and all(text in trace for text in required)
    else:
        passed = result.returncode == 0 and re.fullmatch("RUNTIME " + expected, trace)
    if not passed or "WINDOW " in trace or (root / "user/dashboard/companion.log").exists():
        raise AssertionError(f"{name} returned {result.returncode}: {trace!r}")
    print(f"RESULT {name} pass {trace.splitlines()[0]}", flush=True)


def run(built, package, root):
    host = built / HOST
    # A release host ignores BRILLIANCE_D4_TEST and could show a real window.
    if TEST_HOOK not in host.read_bytes():
        raise RuntimeError("Use a separate -TestHooks build for --out.")
    if package and TEST_HOOK in (package / HOST).read_bytes():
        raise RuntimeError("The package contains a test-hook Desktop host.")

    active = root / "versions/1"
    (active / "bin").mkdir(parents=True)
    shutil.copy2(host, active / HOST)
    shutil.copy2((package or built) / LOADER, active / LOADER)
    probe(root, active, "webview2-evergreen", r"evergreen \d+\.\d+\.\d+\.\d+")
    probe(root, active, "webview2-missing", None, mode="missing")

    # Keep the installed runtime and the original SDK/package loader untouched.
    # The fixture returns a distinct version for every directory it is asked about.
    shutil.copy2(built / "build/probe-loader.dll", active / LOADER)
    bundled = active / "runtime/webview2"
    private = root / "WebView2Runtime"
    for folder, version in ((root, "120.0.0.1"), (bundled, "121.0.0.2"), (private, "122.0.0.3")):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "version.txt").write_text(version, encoding="ascii")
    (bundled / "msedgewebview2.exe").touch()
    (private / "msedgewebview2.exe").touch()
    probe(root, active, "webview2-system-first", r"evergreen 120\.0\.0\.1")
    probe(root, active, "webview2-bundled-first", r"fixed 121\.0\.0\.2", mode="missing")

    (root / "version.txt").write_text("130.0.0.1 canary", encoding="ascii")
    (bundled / "version.txt").write_text("130.0.0.2 beta", encoding="ascii")
    probe(root, active, "webview2-skip-previews", r"fixed 122\.0\.0\.3")
    (root / "version.txt").unlink()
    (bundled / "version.txt").unlink()
    probe(root, active, "webview2-private-after-probe-failure", r"fixed 122\.0\.0\.3")
    (private / "version.txt").write_text("0.0.0.0", encoding="ascii")
    probe(root, active, "webview2-invalid-version", None)
    (private / "version.txt").write_text("122.0.0.3", encoding="ascii")
    (private / "nested").mkdir()
    (private / "msedgewebview2.exe").rename(private / "nested/msedgewebview2.exe")
    probe(root, active, "webview2-nested-executable", None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="short Desktop test build output path")
    parser.add_argument("--package", type=Path, help="use the loader from this extracted Full or Desktop package")
    options = parser.parse_args()
    built = options.out.resolve()
    with tempfile.TemporaryDirectory(prefix="wv é ", dir=built) as scratch:
        run(built, options.package, Path(scratch))
