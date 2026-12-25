"""Launch a clean Desktop ZIP on a private desktop and drive its native window."""

import ctypes as ct
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

from run import USER, wait_for


USER.FindWindowW.argtypes = (w.LPCWSTR, w.LPCWSTR)
USER.FindWindowW.restype = w.HWND
USER.CharUpperBuffW.argtypes = (w.LPWSTR, w.DWORD)
USER.IsWindowVisible.argtypes = (w.HWND,)
USER.SetThreadDpiAwarenessContext.argtypes = (ct.c_void_p,)
USER.SetThreadDpiAwarenessContext.restype = ct.c_void_p
USER.GetDpiForWindow.argtypes = (w.HWND,)
USER.GetDpiForWindow.restype = w.UINT
USER.GetClientRect.argtypes = (w.HWND, ct.POINTER(w.RECT))
USER.GetWindowRect.argtypes = (w.HWND, ct.POINTER(w.RECT))
USER.SetWindowPos.argtypes = (w.HWND, w.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.UINT)
USER.GetThreadDesktop.argtypes = (w.DWORD,)
USER.GetThreadDesktop.restype = w.HANDLE
USER.GetUserObjectInformationW.argtypes = (
    w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD, ct.POINTER(w.DWORD)
)
KERNEL = ct.WinDLL("kernel32")
OPENER = build_opener(ProxyHandler({}))
PS = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"


def require_private_desktop():
    desktop = USER.GetThreadDesktop(KERNEL.GetCurrentThreadId())
    name = ct.create_unicode_buffer(256)
    needed = w.DWORD()
    if not USER.GetUserObjectInformationW(desktop, 2, name, ct.sizeof(name), ct.byref(needed)):
        raise ct.WinError(ct.get_last_error())
    if not name.value.startswith("brilliance-uat-"):
        raise RuntimeError("Run this test through the private desktop launcher.")


def extract_candidate(archive, destination):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split() == [
        digest, archive.name
    ], "Candidate ZIP SHA-256 mismatch"
    destination.mkdir(parents=True)
    with ZipFile(archive) as package:
        package.extractall(destination)
    manifest = json.loads((destination / "MANIFEST.json").read_bytes())
    name = re.fullmatch(r"Brilliance-(\d+\.\d+\.\d+)-([0-9a-f]{7,40})-win64\.zip", archive.name)
    assert name, "Expected a versioned Brilliance Desktop ZIP"
    assert manifest["brilliance"] == name[1] and not manifest["source_dirty"]
    assert manifest["source_commit"].startswith(name[2])
    print(f"ZIP SHA-256 {digest}, source {manifest['source_commit']}", flush=True)
    return manifest


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def isolated_env(work, debug_port, *, gpu=False):
    if ct.windll.shell32.IsUserAnAdmin():
        raise RuntimeError("Run the Desktop fixture without elevation so its local update feed applies")
    # Inherit only Windows startup and scheduler variables. External providers
    # and feeds come from explicit loopback fixtures.
    env = {key: value for key, value in os.environ.items()
           if key.upper() in {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS",
                              "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "SYSTEMDRIVE",
                              "PROCESSOR_ARCHITECTURE", "USERNAME", "OS"}
           or key.startswith(("RED_SCHED_", "BRILLIANCE_BROKER_"))}
    system = Path(env.get("SystemRoot", env.get("SYSTEMROOT", r"C:\Windows")))
    env["PATH"] = ";".join(map(str, (system / "System32", system, PS.parent)))
    for key, subdir in (("LOCALAPPDATA", "local"), ("APPDATA", "roaming"),
                        ("TEMP", "temp"), ("TMP", "temp"), ("USERPROFILE", "home")):
        directory = work / subdir
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    feed = work / "feed.json"
    if not feed.exists():
        write_json(feed, [])
    env.update(BRILLIANCE_UPDATE_API=feed.as_uri(), BRILLIANCE_NO_UPDATE_CHECK="1",
               GOOSE_TELEMETRY_OFF="1", GOOSE_DISABLE_KEYRING="1",
               WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=(
                   "--disable-gpu --disable-gpu-compositing "
                   f"--remote-debugging-port={debug_port}"
               ))
    if not gpu:
        env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


class Desktop:
    def __init__(self, root, env):
        require_private_desktop()
        self.root = root.resolve()
        self.env = env
        self.log = self.root / "user/dashboard/companion.log"
        self.port = None
        root_text = ct.create_unicode_buffer(str(self.root))
        USER.CharUpperBuffW(root_text, len(root_text.value))
        tag = 14695981039346656037
        for index in range(len(root_text.value)):
            tag = ((tag ^ ord(root_text[index])) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        self.window_class = f"BrillianceDashboard.{tag}"

    def hwnd(self):
        return USER.FindWindowW(self.window_class, None)

    def visible(self):
        return bool(USER.IsWindowVisible(self.hwnd()))

    def post(self, message, wparam=0, lparam=0):
        window = self.hwnd()
        if not window or not USER.PostMessageW(window, message, wparam, lparam):
            raise RuntimeError(f"Could not send native Desktop message {message:#x}")

    def api(self, path, body=None):
        headers = {"X-Brilliance-Dashboard": "1"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = Request(f"http://127.0.0.1:{self.port}/api/{path}", headers=headers,
                          data=None if body is None else json.dumps(body).encode())
        with OPENER.open(request, timeout=3) as response:
            return json.load(response)

    def start(self):
        previous = self.log.stat().st_mtime_ns if self.log.exists() else None
        bootstrap = subprocess.Popen([self.root / "Brilliance Desktop.exe"], cwd=self.root,
                                     env=self.env, creationflags=subprocess.CREATE_NO_WINDOW)
        assert bootstrap.wait(15) == 0, "Desktop bootstrap failed"

        def port():
            if self.log.exists() and self.log.stat().st_mtime_ns != previous:
                matches = re.findall(r"127\.0\.0\.1:(\d+)/",
                                     self.log.read_text(encoding="utf-8", errors="replace"))
                if matches:
                    return int(matches[-1])
            return None

        self.port = wait_for(port, "packaged companion port", 35)
        wait_for(self.visible, "native WebView2 window", 45)
        return self.port

    def resize_client(self, width, height):
        if not USER.SetThreadDpiAwarenessContext(ct.c_void_p(-4)):  # Per-Monitor V2
            raise ct.WinError(ct.get_last_error())
        window = self.hwnd()
        dpi = USER.GetDpiForWindow(window)
        client = w.RECT()
        frame = w.RECT()
        if not dpi or not USER.GetClientRect(window, ct.byref(client)) or not USER.GetWindowRect(window, ct.byref(frame)):
            raise RuntimeError("Could not measure the native Desktop window.")
        print(f"Desktop client before resize: {client.right}x{client.bottom} physical px, DPI {dpi}", flush=True)
        frame_width = frame.right - frame.left - client.right
        frame_height = frame.bottom - frame.top - client.bottom
        target_width = round(width * dpi / 96) + frame_width
        target_height = round(height * dpi / 96) + frame_height
        if not USER.SetWindowPos(window, None, 0, 0, target_width, target_height, 0x0016):
            raise ct.WinError(ct.get_last_error())
        return dpi

    def close_window(self):
        self.post(0x0010)  # WM_CLOSE

    def quit(self):
        if self.hwnd():
            self.post(0x0111, 0x1120)  # WM_COMMAND, native Quit command
            wait_for(lambda: not self.hwnd(), "native Quit", 100)
        if self.port:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    self.api("status")
                except URLError:
                    break
                time.sleep(0.15)
            else:
                raise RuntimeError("Packaged companion did not exit.")
        self.port = None
