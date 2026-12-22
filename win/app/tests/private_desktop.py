"""Run a Python script on a private Windows desktop without touching the owner's desktop.

The script's log is echoed to this process's stdout when it ends, so a scheduled job sees its RESULT
lines. A wrapper that starts this with CREATE_NO_WINDOW must pass its own stdout handle
(stdout=sys.stdout): otherwise the child gets a hidden console of its own and the echo never
reaches the job log (a job once recorded exit 1 with no arms that way). The echo is
written as UTF-8 whatever the pipe's code page.
"""
import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import sys


class Startup(c.Structure):
    _fields_ = [
        ("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR),
        *[(n, w.DWORD) for n in ("x", "y", "cx", "cy", "charsx", "charsy", "fill", "flags")],
        ("show", w.WORD), ("reserved_size", w.WORD), ("reserved_data", c.c_void_p),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE),
    ]


class Info(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: private_desktop.py <log> <script.py> [args...]")
    u = c.WinDLL("user32", use_last_error=True)
    u.CreateDesktopW.argtypes = [w.LPCWSTR, w.LPCWSTR, c.c_void_p, w.DWORD, w.DWORD, c.c_void_p]
    u.CreateDesktopW.restype = w.HANDLE
    u.CloseDesktop.argtypes = [w.HANDLE]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateProcessW.argtypes = [
        w.LPCWSTR, w.LPWSTR, c.c_void_p, c.c_void_p, w.BOOL, w.DWORD,
        c.c_void_p, w.LPCWSTR, c.POINTER(Startup), c.POINTER(Info),
    ]
    kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    kernel.GetExitCodeProcess.argtypes = [w.HANDLE, c.POINTER(w.DWORD)]
    kernel.CloseHandle.argtypes = [w.HANDLE]

    desktop_name = f"brilliance-uat-{os.getpid()}"
    desktop = u.CreateDesktopW(desktop_name, None, None, 0, 0x01FF, None)
    if not desktop:
        raise c.WinError(c.get_last_error())

    log_file = Path(sys.argv[1]).resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    os.environ["UAT_LOG_FILE"] = str(log_file)

    si = Startup()
    si.cb = c.sizeof(si)
    si.desktop = desktop_name
    pi = Info()
    cmd_line = subprocess.list2cmdline([sys.executable, "-B", *sys.argv[2:]])
    buf = c.create_unicode_buffer(cmd_line)
    code = w.DWORD(1)
    try:
        if not kernel.CreateProcessW(None, buf, None, None, False, 0x08000000, None, None, c.byref(si), c.byref(pi)):
            raise c.WinError(c.get_last_error())
        kernel.CloseHandle(pi.thread)
        kernel.WaitForSingleObject(pi.process, 0xFFFFFFFF)
        kernel.GetExitCodeProcess(pi.process, c.byref(code))
        kernel.CloseHandle(pi.process)
    finally:
        u.CloseDesktop(desktop)

    if log_file.exists():
        # A pipe's default code page (cp1252) cannot encode every note (an arrow did once):
        # the echo then raised and the job log lost every RESULT line.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(log_file.read_text(encoding="utf-8", errors="replace"), flush=True)
    elif code.value:
        # The script has no console on the private desktop, so a refusal before its log exists would end the job
        # with a bare exit code (a 2026-12-21 session ended that way in 11 s).
        print(f"private_desktop: {Path(sys.argv[2]).name} exited {code.value} before writing {log_file.name}; "
              "run it with the same arguments from a console to read its refusal", flush=True)
    sys.exit(code.value)


if __name__ == "__main__":
    main()
