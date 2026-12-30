"""Test-only stdio bridge around the unmodified D1 renderer and HTTP server."""

import argparse
import os
from pathlib import Path
import sys
import threading


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--desktop", action="store_true", required=True)
    options.add_argument("--port", type=int, required=True, choices=[0])
    options.add_argument("--user-dir", type=Path, required=True)
    options.add_argument("--state-dir", type=Path, required=True)
    options.add_argument("--upi", type=Path, required=True)
    received = options.parse_args()
    root = received.state_dir.parent.parent
    assert received.user_dir == root / "user"
    assert Path(sys.executable).is_file() and received.upi.is_file()
    assert received.upi == Path(__file__).resolve().parents[1] / "tools/upi/upi.exe"

    from d1_dashboard import Dashboard, Server

    with Server(0, None) as server:
        received.port = server.server_port
        received.model_dir = []
        received.engine_port = 18338
        received.observe = None
        received.exe = None
        server.dashboard = Dashboard(received)

        listener = threading.Thread(target=server.serve_forever)
        listener.start()
        try:
            print(f"READY {server.server_port}", flush=True)
            retry = os.environ.get("BRILLIANCE_D4_FIXTURE_DRAIN_FAILURE") == "1"
            for line in sys.stdin:
                if line.strip() != "QUIT":
                    raise ValueError("Unexpected launcher instruction")
                if retry:
                    retry = False
                    print("DRAIN_FAILED", flush=True)
                    continue
                break
        finally:
            server.shutdown()
            listener.join()
            server.dashboard.shutdown()


if __name__ == "__main__":
    main()
