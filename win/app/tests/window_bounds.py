"""Check first-open and restored bounds in the packaged native Windows host."""

import argparse
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from packaged_desktop import Desktop, USER, extract_candidate, isolated_env, require_private_desktop, write_json


class MonitorInfo(ct.Structure):
    _fields_ = [("size", w.DWORD), ("monitor", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]


USER.MonitorFromWindow.argtypes = (w.HWND, w.DWORD)
USER.MonitorFromWindow.restype = w.HANDLE
USER.GetMonitorInfoW.argtypes = (w.HANDLE, ct.POINTER(MonitorInfo))
USER.IsZoomed.argtypes = (w.HWND,)
USER.IsZoomed.restype = w.BOOL


@contextmanager
def coordinates(dpi):
    context = -1 if dpi == 96 else -4  # Match the tested window's DPI awareness.
    previous = USER.SetThreadDpiAwarenessContext(ct.c_void_p(context))
    if not previous:
        raise ct.WinError(ct.get_last_error())
    try:
        yield
    finally:
        USER.SetThreadDpiAwarenessContext(previous)


def read_geometry(app, dpi):
    with coordinates(dpi):
        window = app.hwnd()
        outer, client = w.RECT(), w.RECT()
        info = MonitorInfo(size=ct.sizeof(MonitorInfo))
        monitor = USER.MonitorFromWindow(window, 2)  # MONITOR_DEFAULTTONEAREST
        assert USER.GetWindowRect(window, ct.byref(outer))
        assert USER.GetClientRect(window, ct.byref(client))
        assert USER.GetMonitorInfoW(monitor, ct.byref(info))

        def rect(value):
            return [value.left, value.top, value.right, value.bottom]

        return {"dpi": USER.GetDpiForWindow(window), "bounds": rect(outer), "work": rect(info.work),
                "client": [client.right, client.bottom], "maximized": bool(USER.IsZoomed(window))}


def verify_bounds(result, dpi, *, small=False, saved=None, saved_dpi=None, expect_maximized=False):
    assert result["dpi"] == dpi, result
    left, top, right, bottom = result["work"]
    if small:
        right, bottom = min(right, left + 1500), min(bottom, top + 1000)
    have_left, have_top, have_right, have_bottom = result["bounds"]
    if expect_maximized:
        assert result["maximized"], result
        assert have_right - have_left >= right - left and have_bottom - have_top >= bottom - top, result
        assert left - 16 <= have_left <= left + 16 and top - 16 <= have_top <= top + 16, result
        return
    assert left <= have_left < have_right <= right and top <= have_top < have_bottom <= bottom, result
    if saved:
        scale = dpi if saved_dpi is None else saved_dpi
        width = min(max((saved[2] - saved[0]) * dpi // scale, 390 * dpi // 96), right - left)
        height = min(max((saved[3] - saved[1]) * dpi // scale, 520 * dpi // 96), bottom - top)
        expected_left = min(max(saved[0], left), right - width)
        expected_top = min(max(saved[1], top), bottom - height)
        assert result["bounds"] == [expected_left, expected_top, expected_left + width, expected_top + height]
    else:
        expected = [min(1120 * dpi // 96, right - left), min(760 * dpi // 96, bottom - top)]
        assert [have_right - have_left, have_bottom - have_top] == expected, result


def run_case(archive, scratch, name, dpi, *, hook=None, small=False, saved=None,
             saved_dpi=None, maximized=False, expect_maximized=False, expect_saved_maximized=False):
    root = scratch / name / "App"
    extract_candidate(archive, root)
    environment = isolated_env(root.parent / "environment", 0)
    environment["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--disable-gpu --disable-gpu-compositing"
    state = root / "user/dashboard"
    models = root.parent / "empty-models"
    models.mkdir()
    write_json(state / "preferences.json", {"schema": 1,
               "theme": "dark", "model_scan": {"folders": [str(models)], "exclude": []}})
    if saved:
        values = list(saved)
        if saved_dpi is not None or maximized or expect_saved_maximized:
            values += [saved_dpi or dpi, 1 if maximized else 0]
        (state / "window-bounds.txt").write_text(" ".join(map(str, values)) + "\n", encoding="ascii")
    if hook:
        shutil.copyfile(hook, root / "bin/BrillianceDashboard.exe")
        environment["BRILLIANCE_D4_TEST"] = "uat"
        if dpi == 96:
            environment["BRILLIANCE_D4_TEST_DPI96"] = "1"
        if small:
            environment["BRILLIANCE_D4_TEST_SMALL_WORK_AREA"] = "1"

    app = Desktop(root, environment)
    try:
        app.start()
        geometry = read_geometry(app, dpi)
        verify_bounds(geometry, dpi, small=small, saved=saved, saved_dpi=saved_dpi,
                      expect_maximized=expect_maximized)
        css_width = round(geometry["client"][0] * 96 / dpi)
        if hook:
            screenshot = root.parent / "window.png"
            subprocess.run(["node.exe", Path(__file__).with_suffix(".mjs"), str(app.port),
                            str(css_width), screenshot], env={**os.environ, "BRILLIANCE_D4_TEST_STATE": str(state)},
                           check=True, timeout=60, stdout=sys.stdout, stderr=sys.stderr,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        print(f"RESULT {name} pass {json.dumps({**geometry, 'css_width': css_width})}", flush=True)
        return geometry
    except Exception:
        print(f"RESULT {name} fail", flush=True)
        raise
    finally:
        app.quit()
        if expect_saved_maximized:
            fields = (state / "window-bounds.txt").read_text(encoding="ascii").split()
            assert len(fields) >= 6 and fields[5] == "1", fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("hook", type=Path)
    args = parser.parse_args()
    require_private_desktop()
    tree = Path(__file__).resolve().parents[3]
    scratch = tree / "artifacts/dpi" / os.environ["RED_SCHED_JOB"].split("-")[2]
    archive = args.zip.resolve(strict=True)
    hook = args.hook.resolve(strict=True)
    native = run_case(archive, scratch, "production-200pct", 192)
    run_case(archive, scratch, "first-window-200pct", 192, hook=hook)
    run_case(archive, scratch, "first-window-100pct", 96, hook=hook)
    run_case(archive, scratch, "first-window-small-area", 192, hook=hook, small=True)
    left, top, _, _ = native["work"]
    run_case(archive, scratch, "restore-saved-bounds", 192, hook=hook,
             saved=[left + 180, top + 100, left + 1980, top + 1200])
    run_case(archive, scratch, "restore-clamped-bounds", 192, hook=hook, small=True,
             saved=[left + 600, top + 350, left + 2200, top + 1550])
    # A saved window from a lower scale can be smaller than the new minimum.
    run_case(archive, scratch, "restore-near-edge", 192, hook=hook, small=True,
             saved=[left + 1000, top + 400, left + 1450, top + 950])
    run_case(archive, scratch, "restore-maximized", 192, hook=hook,
             saved=[left + 180, top + 100, left + 1980, top + 1200],
             maximized=True, expect_maximized=True, expect_saved_maximized=True)
    # Saved on a 100% monitor, restored on a 200% monitor: size must scale, not inflate.
    run_case(archive, scratch, "restore-cross-dpi", 192, hook=hook,
             saved=[left + 90, top + 60, left + 1210, top + 820], saved_dpi=96)


if __name__ == "__main__":
    with open(os.environ["UAT_LOG_FILE"], "w", encoding="utf-8", buffering=1) as stream:
        sys.stdout = sys.stderr = stream
        try:
            main()
        except Exception:
            traceback.print_exc(file=stream)
            raise SystemExit(1) from None
