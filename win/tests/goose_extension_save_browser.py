"""Drive the dashboard's extension editor in headless Chromium with mock ACP."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("--dashboard", type=Path,
                        default=Path(__file__).resolve().parents[1] / "dashboard")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.dashboard.resolve()))
    from dashboard import Dashboard, Server

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        app = Dashboard(SimpleNamespace(user_dir=root, state_dir=root, model_dir=[],
                                        observe=1, exe=None, goose=None, port=0, desktop=True))
        app.data.set_welcome_hidden(True)
        app.chat.command = app.chat.settings.command = [
            sys.executable, "-B", "-u", str(Path(__file__).with_name("goose_acp_fixture.py")),
        ]
        with Server(0, app) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                browser = subprocess.run([
                    "node", str(Path(__file__).with_suffix(".mjs")), args.browser,
                    f"http://127.0.0.1:{server.server_port}/#chat", str(root / "browser"),
                    "baseline" if args.baseline else "fixed",
                ], capture_output=True, text=True, encoding="utf-8",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                print(browser.stdout, end="", flush=True)
                print(browser.stderr, end="", flush=True)
                browser.check_returncode()
            finally:
                server.shutdown()
                worker.join()
                app.chat.shutdown()


if __name__ == "__main__":
    main()
