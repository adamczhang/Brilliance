"""Drive the real host and its companion pipe on an isolated Windows desktop."""
import os
from pathlib import Path
import shutil
import sys
import tempfile

from run import USER, check, close_window, find_window, host, make_env, marker, stage, wait_for
from tray_fixture import private_notification_area

COMPANION = """
from pathlib import Path
root = Path("user/dashboard")
for version in ("1.2.3/../../bad", "2026.12.20-rc.1"):
    print("UPDATE", version, "0123456789abcdef", flush=True)
    result = input()
    with (root / "results").open("a") as output:
        print(result, file=output)
assert input() == "QUIT"
"""


def main(built, runtime):
    scratch = Path(tempfile.mkdtemp(dir=built))
    root = scratch / "portable"
    stage(built, root)
    shutil.copytree(runtime, root / "runtime/python",
                    ignore=shutil.ignore_patterns("*.pdb", "__pycache__", "site-packages", "tcl", "Scripts"))
    (root / "dashboard").mkdir()
    (root / "dashboard/dashboard.py").write_text(COMPANION, encoding="ascii")
    (root / "tools/goose").mkdir(parents=True)
    (root / "tools/goose/goose-acp.exe").touch()
    state = root / "user/dashboard"
    with private_notification_area():
        proc = host(root, make_env("notice", root))
        try:
            path = state / "results"
            wait_for(lambda: path.exists() and len(path.read_text().splitlines()) == 2,
                     "native notification acknowledgement", 15)
            check("update-notice-ack", path.read_text().splitlines() == [
                "TRAY_RESULT 0123456789abcdef 0", "TRAY_RESULT 0123456789abcdef 1"])
            # NIN_BALLOONUSERCLICK. The test host records the target instead
            # of opening a browser, even if the mock feed contained a URL.
            window = find_window(proc.pid)
            check("update-notice-click", USER.PostMessageW(window, 0x8001, 1, 0x405))
            target = wait_for(lambda: marker(root, "RELEASE_NOTES "), "release notes target", 5)
            check("update-notice-target", target ==
                  "RELEASE_NOTES https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.20-rc.1")
            check("update-notice-tray-independent", not (state / "tray-enabled").exists())
        finally:
            if proc.poll() is None:
                close_window(proc.pid)
                proc.wait(15)
        check("update-notice-exit", proc.returncode == 0)


if __name__ == "__main__":
    with open(os.environ["UAT_LOG_FILE"], "w", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        try:
            main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
        except Exception:
            import traceback
            traceback.print_exc()
            raise SystemExit(1)
