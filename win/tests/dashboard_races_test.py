"""Dashboard click races from the 0.4.4 Desktop code review and click stress test, in headless Chromium.

The browser script holds chosen API replies so each race happens every run instead of only when a
click lands inside a few milliseconds:
- Scan settings must not open over another page (live defect: Detect local models, then Sandbox).
- History actions must not reach the previously shown chat while another one loads or fails.
- Editing only the engine port or API mode must keep a finished or pending memory estimate.
- A burst of navigation saves only the final view, once.
- A hidden Sandbox keeps chat state current without repainting the transcript or fast polling.
"""

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from dashboard import Dashboard, Server  # noqa: E402

CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")


@unittest.skipUnless(CHROME, "Headless Chromium executable not supplied")
class DashboardRaceBrowserTests(unittest.TestCase):
    def setUp(self):
        # A failed step can leave a request thread holding the Dashboard's .lock while cleanup runs.
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = self.root = Path(scratch.name).resolve()
        profile = root / "profiles/tiny.yaml"
        profile.parent.mkdir()
        self.model = root / "tiny.rad"
        self.model.write_bytes(b"RAD1")
        profile.write_text(f"models:\n  tiny:\n    model: {self.model.as_posix()}\n"
                           "    tp: 1\n    max-model-len: 32768\n    max-num-seqs: 8\n", encoding="utf-8")
        state = root / "user/dashboard"
        (state / "threads").mkdir(parents=True)
        (state / "preferences.json").write_text(json.dumps(
            {"schema": 1, "view": "chat", "welcome_hidden": True, "theme": "dark", "model_scan": {}}), encoding="utf-8")
        workspace = root / "workspace"
        workspace.mkdir()
        self.chats = []
        for index in range(2):
            chat = secrets.token_hex(16)
            now = int(time.time() * 1000) - index
            record = {"schema": 1, "id": chat, "title": f"Race chat {index + 1}", "model": "tiny", "local": True,
                      "provider": "brilliance-radiance", "generation": 0, "locator": None, "workspace_id": None,
                      "created": now, "updated": now, "working_folder": str(workspace), "workspace": str(workspace),
                      "messages": [{"id": f"u{index}", "role": "user", "text": f"Race message {index + 1}",
                                    "time": now, "display_only": True}]}
            (state / "threads" / f"{chat}.json").write_text(json.dumps(record), encoding="utf-8")
            self.chats.append(chat)

        for patcher in (patch("dashboard.WIN", root),
                        patch("dashboard.windows_adapters", return_value=[
                            {"bus": 3, "name": "fixture", "bytes": 32 << 30, "integrated": False}]),
                        # Only the Dashboard module's view of subprocess; the test still needs real ones.
                        patch("dashboard.subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": self.launcher}))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs",
                                             observe=None, engine_port=8001, port=1, exe=None, goose=None,
                                             model_dir=[]))
        self.app.powershell = Mock(side_effect=lambda _path, args: args)
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        self.addCleanup(self.app.chat.shutdown)
        self.estimates = 0
        self.server = Server(0, self.app)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def launcher(self, args, **kwargs):
        # Stands in for serve.ps1 -EstimateDir: writes the one-rank plan the Dashboard reads back.
        if not isinstance(args, list) or "-EstimateDir" not in args:
            return subprocess.Popen(args, **kwargs)
        self.estimates += 1
        run = Path(args[args.index("-EstimateDir") + 1])
        rank = {"rank": 0, "bdf": "0000:03:00.0", "integrated": False, "weights_pool_bytes": 2 << 30,
                "kv_budget_bytes": 3 << 30, "arena_and_scratch_bytes": 128 << 20,
                "batch_and_tier_staging_bytes": 4 << 20, "expert_prefetch_bytes": 0}
        config = Path(args[args.index("-Profile") + 1]).read_text(encoding="utf-8")
        context = int(re.search(r"max-model-len: (\d+)", config)[1])
        parallel = int(re.search(r"max-num-seqs: (\d+)", config)[1])
        budget = {"version": 1, "max_model_len": context, "max_num_seqs": parallel, "ranks": [rank]}
        (run / "plan.rank0.json").write_text(json.dumps(
            {"admitted": True, "world": 1, "shape": "one", "device_budgets": budget}), encoding="utf-8")
        return Mock(**{"wait.return_value": 0})

    def test_click_races(self):
        # Optional comma list of steps: scan, estimate, history, sandbox, view. Default: all.
        steps = os.environ.get("DASHBOARD_RACE_STEPS", "")
        chosen = set(steps.split(",")) if steps else {"estimate", "view"}
        script = Path(__file__).with_name("dashboard_races_browser_test.mjs")
        call = subprocess.run(["node", str(script), CHROME, f"http://127.0.0.1:{self.server.server_port}/",
                               str(self.root / "browser"), *self.chats, *([steps] if steps else [])],
                              capture_output=True, text=True, encoding="utf-8", timeout=150,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        report = json.loads(call.stdout.strip().splitlines()[-1])
        if "view" in chosen:
            writes = report["view_writes"]
            self.assertEqual([write["view"] for write in writes], ["recipes"], report)
            self.assertIsInstance(writes[0]["sequence"], int)
            saved = json.loads((self.root / "user/dashboard/preferences.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["view"], "recipes")
        if "estimate" in chosen:
            self.assertEqual(self.estimates, 2, "an engine-port or API edit never needs a second estimate")


if __name__ == "__main__":
    unittest.main()
