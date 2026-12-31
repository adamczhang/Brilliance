"""Run the portable launcher tests in a host test job."""

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import _winapi


KERNEL = ctypes.WinDLL("kernel32", use_last_error=True)
USER = ctypes.WinDLL("user32", use_last_error=True)
WINDOW_CALLBACK = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
USER.EnumWindows.argtypes = (WINDOW_CALLBACK, wintypes.LPARAM)
USER.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
USER.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
USER.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
USER.IsWindowVisible.argtypes = (wintypes.HWND,)
USER.IsIconic.argtypes = (wintypes.HWND,)
USER.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
KERNEL.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
KERNEL.OpenProcess.restype = wintypes.HANDLE
KERNEL.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
KERNEL.WaitForSingleObject.restype = wintypes.DWORD
KERNEL.CloseHandle.argtypes = (wintypes.HANDLE,)


def check(name, result, detail=""):
    print(f"RESULT {name} {'pass' if result else 'fail'} {detail}", flush=True)
    if not result:
        raise RuntimeError(detail or name)


def wait_for(predicate, description, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {description}.")


def stage(built, destination):
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built / "Brilliance Desktop.exe", destination)
    shutil.copytree(built / "bin", destination / "bin")


def trace(root):
    path = root / "user/dashboard/host-test.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def marker(root, prefix):
    return next((line for line in trace(root).splitlines() if line.startswith(prefix)), "")


def make_env(mode, root):
    scratch = root / "user/dashboard/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    return {**os.environ, "BRILLIANCE_D4_TEST": mode,
            "TEMP": str(scratch), "TMP": str(scratch),
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": "--disable-gpu --disable-gpu-compositing"}


def bootstrap(root, env):
    return subprocess.Popen([root / "Brilliance Desktop.exe"], cwd=root, env=env,
                            creationflags=subprocess.CREATE_NO_WINDOW)


def host(root, env):
    return subprocess.Popen([root / "bin/BrillianceDashboard.exe", "--install-root", root],
                            cwd=root, env=env, creationflags=subprocess.CREATE_NO_WINDOW)


def find_window(pid):
    target = None

    @WINDOW_CALLBACK
    def find(window, _):
        nonlocal target
        candidate = wintypes.DWORD()
        USER.GetWindowThreadProcessId(window, ctypes.byref(candidate))
        if candidate.value != pid:
            return True
        class_name = ctypes.create_unicode_buffer(256)
        USER.GetClassNameW(window, class_name, len(class_name))
        if not class_name.value.startswith("BrillianceDashboard."):
            return True
        target = window
        return False

    USER.EnumWindows(find, 0)
    return target


def close_window(pid):
    target = find_window(pid)
    if target and not USER.PostMessageW(target, 0x0010, 0, 0):  # WM_CLOSE
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(target)


def test_instance(root):
    env = make_env("instance", root)
    first = host(root, env)
    try:
        wait_for(lambda: marker(root, "WINDOW "), "the first native window")
        window = find_window(first.pid)
        title = ctypes.create_unicode_buffer(256)
        if window:
            USER.GetWindowTextW(window, title, len(title))
        check("native-window-title", title.value == "Brilliance Desktop")
        second = bootstrap(root, env)
        check("second-bootstrap", second.wait(10) == 0)
        wait_for(lambda: marker(root, "FOCUS"), "focus from the second launch")
        check("single-instance", trace(root).count("WINDOW ") == 1 and first.poll() is None)
    finally:
        if first.poll() is None:
            close_window(first.pid)
            first.wait(35)


def test_early_focus(built, root, version):
    # Only the private desktop can exercise a visibly restored startup window.
    if "UAT_LOG_FILE" not in os.environ:
        print("RESULT early-focus skip requires private_desktop.py", flush=True)
        return
    from packaged_desktop import require_private_desktop
    require_private_desktop()
    stage(built, root)
    _winapi.CreateJunction(str(version / "runtime"), str(root / "runtime"))
    _winapi.CreateJunction(str(version / "tools"), str(root / "tools"))
    (root / "dashboard").mkdir()
    shutil.copy2(Path(__file__).with_name("desktop_fixture.py"), root / "dashboard/dashboard.py")
    env = make_env("uat", root)
    env.update(BRILLIANCE_D4_FIXTURE_HOLD_STARTUP="1", WEBVIEW2_PIPE_FOR_SCRIPT_DEBUGGER="fixture",
               WEBVIEW2_WAIT_FOR_SCRIPT_DEBUGGER="1")
    env["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] += (
        " --remote-debugging-port=0 --remote-debugging-pipe --force-renderer-accessibility")
    first = host(root, env)
    try:
        wait_for(lambda: marker(root, "WINDOW "), "the starting window")
        window = find_window(first.pid)
        check("startup-visible", window and USER.IsWindowVisible(window))
        check("startup-minimize", USER.PostMessageW(window, 0x0112, 0xF020, 0))  # SC_MINIMIZE
        wait_for(lambda: USER.IsIconic(window), "minimize during startup")
        check("startup-relaunch", bootstrap(root, env).wait(10) == 0)
        wait_for(lambda: marker(root, "FOCUS") and not USER.IsIconic(window), "restore before READY")
        check("early-focus", USER.IsWindowVisible(window) and trace(root).count("WINDOW ") == 1
              and not marker(root, "READY ") and first.poll() is None)
    finally:
        if first.poll() is None:
            close_window(first.pid)
            first.wait(20)
    check("startup-clean-environment-and-quit", first.returncode == 0 and marker(root, "EXIT ") == "EXIT 0")


def test_runtime(built, scratch, without_webview2):
    absent = scratch / "missing"
    stage(built, absent)
    missing = host(absent, make_env("missing", absent))
    check("missing-webview2-exit", missing.wait(10) == 1)
    recovery = trace(absent)
    check("missing-webview2-recovery",
          "could not find a usable Microsoft Edge WebView2 Runtime" in recovery
          and "Evergreen Standalone Installer (x64)" in recovery and "https://developer.microsoft.com/" in recovery
          and "x64 Fixed Version" in recovery and "msedgewebview2.exe" in recovery
          and str(absent / "WebView2Runtime") in recovery)

    if without_webview2:
        print("RESULT evergreen skip SDK-free build", flush=True)
        return
    present = scratch / "evergreen"
    stage(built, present)
    evergreen = host(present, make_env("runtime", present))
    check("evergreen", evergreen.wait(15) == 0 and bool(marker(present, "RUNTIME evergreen ")),
          trace(present).strip())


def stage_renderer(version, options):
    # Use the exact local D1 files. The temporary bridge adds only the desktop
    # stdio protocol pending the shared companion writer's integration.
    renderer = version / "dashboard"
    shutil.copytree(options.d1 / "win/dashboard", renderer, ignore=shutil.ignore_patterns("__pycache__"))
    if "--desktop" in (renderer / "dashboard.py").read_text(encoding="utf-8"):
        source = "native"
    else:
        (renderer / "dashboard.py").rename(renderer / "d1_dashboard.py")
        shutil.copy2(Path(__file__).with_name("desktop_fixture.py"), renderer / "dashboard.py")
        source = "D1 with test bridge"
    shutil.copytree(options.python, version / "runtime/python",
                    ignore=shutil.ignore_patterns("*.pdb", "__pycache__", "site-packages"))
    shutil.copytree(options.d1 / "win/engine", version / "engine", ignore=shutil.ignore_patterns("__pycache__"))
    libexec = version / "libexec/brilliance"
    libexec.mkdir(parents=True, exist_ok=True)
    shutil.copy2(options.d1 / "win/libexec/model-catalog.json", libexec)
    upi = version / "tools/upi/upi.exe"
    upi.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(options.upi, upi)
    return source


def test_renderer(root, version, options):
    mode = stage_renderer(version, options)
    retry = mode != "native"
    env = make_env("smoke", root)
    prefs = root / "user/dashboard/preferences.json"
    prefs.write_text(json.dumps({"schema": 1, "model_scan": {"folders": [str(root)],
                     "exclude": [r"D:\wt", "E:\\", r"F:\MEMORY VAULT"]}}), encoding="utf-8")
    if retry:
        env["BRILLIANCE_D4_FIXTURE_DRAIN_FAILURE"] = "1"
    check("d1-bootstrap", bootstrap(root, env).wait(10) == 0)
    pid = int(wait_for(lambda: marker(root, "WINDOW "), "the WebView2 host").split()[1])
    process = KERNEL.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        wait_for(lambda: marker(root, "NAVIGATED") or marker(root, "ERROR "), "WebView2 navigation", 50)
        check("d1-native-webview2-navigation", bool(marker(root, "NAVIGATED")), mode)
        if retry:
            wait_for(lambda: marker(root, "DRAIN_FAILED"), "a refused drain")
            check("companion-retained-on-failed-drain", KERNEL.WaitForSingleObject(process, 0) == 258)
            check("retry-close", close_window(pid))
        check("companion-graceful-exit", KERNEL.WaitForSingleObject(process, 20000) == 0
              and marker(root, "EXIT ") == "EXIT 0")
        check("data-outside-version", (root / "user/dashboard/webview2").is_dir()
              and (root / "user/dashboard/companion.log").exists() and not (version / "user").exists())
    finally:
        if KERNEL.WaitForSingleObject(process, 0) == 258:
            close_window(pid)
            KERNEL.WaitForSingleObject(process, 20000)
        KERNEL.CloseHandle(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--d1", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--upi", type=Path)
    parser.add_argument("--without-webview2", action="store_true")
    options = parser.parse_args()
    if not options.without_webview2 and not all((options.d1, options.python, options.upi)):
        parser.error("The WebView2 run requires --d1, --python and --upi.")

    built = options.out.resolve()
    scratch = Path(tempfile.mkdtemp(prefix="tests-", dir=built))
    flat = scratch / "flat"
    stage(built, flat)
    root = scratch / "Brilliance 日本語 é with spaces"
    version = root / "versions/0.4.2"
    # Match Package::MaxActivePath before the private desktop can block on a modal.
    if len(str(version.resolve()).encode("utf-16-le")) // 2 > 146:
        parser.error("The versioned test root exceeds 146 UTF-16 units. Use a shorter --out path.")
    stage(built, version)
    shutil.copy2(built / "Brilliance Desktop.exe", root)
    _winapi.CreateJunction(str(version), str(root / "current"))
    interrupted = scratch / "interrupted"
    previous = interrupted / "versions/0.4.1"
    stage(built, previous)
    _winapi.CreateJunction(str(previous), str(interrupted / "current.old"))
    paths = subprocess.run([built / "build/paths.exe", flat, root, version, interrupted],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=subprocess.CREATE_NO_WINDOW)
    print(paths.stdout + paths.stderr, end="", flush=True)
    paths.check_returncode()
    test_instance(flat)
    test_runtime(built, scratch, options.without_webview2)
    if options.without_webview2:
        print("RESULT d1-native-webview2-navigation skip SDK-free build", flush=True)
    else:
        test_renderer(root, version, options)
        test_early_focus(built, scratch / "cold", version)


if __name__ == "__main__":
    main()
