"""Dashboard click races from the 0.4.4 Desktop code review and click stress test, in headless Chromium.

The browser script holds chosen API replies so each race happens every run instead of only when a
click lands inside a few milliseconds:
- Scan settings must not open over another page (live defect: Detect local models, then Chat).
- Editing only the engine port or API mode must keep a finished or pending memory estimate.
- Estimate details (canned replies): requested against effective settings, tiers, refusals with their
  shortfall, legacy and newer formats, the 600 s and 256 MiB stale thresholds and one below, and memory
  readings that arrive late. Readings happen only on a new plan or Check memory now, never on a status
  tick, and none of it changes Load. Rows shaped as the engine writes them: GPU budgets no flag sets and
  the resolved pinned pool show only their planned values, the RAM fallback notice survives the
  240-character limit, and a stage-prefixed refusal keeps its error, at 390 and 728 pixels in the dark theme.
- Navigation updates the current page without writing the previous session's view.
- Chat stops polling when hidden and fetches the latest transcript on return.
- First start: a first catalog request that is held, then fails, shows a visible wait and error where the list
  goes; the page asks again until the list arrives, and once more when the machine reading finishes.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")


class ExtrasAssets(BaseHTTPRequestHandler):
    """No Dashboard instance, API handlers, scheduler or child launcher."""

    folder = Path(__file__).resolve().parents[1] / "dashboard"
    assets = {"/": (folder / "index.html", "text/html")}
    for pattern, mime in (("*.js", "text/javascript"), ("*.css", "text/css")):
        for asset in folder.glob(pattern):
            assets["/" + asset.name] = asset, mime

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path not in self.assets:
            self.server.unexpected.append("GET")
            self.send_error(404)
            return
        asset, mime = self.assets[self.path]
        data = asset.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'none'; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.server.unexpected.append("POST")
        self.send_error(405)


@unittest.skipUnless(CHROME, "Headless Chromium executable not supplied")
class DashboardRaceBrowserTests(unittest.TestCase):
    def setUp(self):
        # A failed step can leave a request thread holding the Dashboard's .lock while cleanup runs.
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = self.root = Path(scratch.name).resolve()
        steps = self.steps = os.environ.get("DASHBOARD_RACE_STEPS", "")
        if "extras" in (step.strip() for step in steps.split(",")):
            self.assertEqual(steps, "extras", "Run extras alone with the static-only fixture")
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), ExtrasAssets)
            self.server.unexpected = []
            self.start_server()
            return

        from dashboard import Dashboard, Server

        profile = root / "profiles/tiny.yaml"
        profile.parent.mkdir()
        (profile.parent / "absent.yaml").write_text(
            "# brilliance-fetch: fixture/absent abc1234 absent.rad\nmodels:\n  absent:\n"
            f"    model: {root.as_posix()}/absent.rad\n    tp: 1\n", encoding="utf-8")
        self.model = root / "tiny.rad"
        self.model.write_bytes(b"RAD1")
        if "catalog" in (step.strip() for step in steps.split(",")):
            # The local-file profile, so "Open .rad…" has something to open once the catalog arrives.
            native = root / "libexec/native-local.yaml"
            native.parent.mkdir()
            native.write_text("models:\n  local-model:\n    model: native-local-requires-model.rad\n    tp: 1\n"
                              "    max-num-seqs: 1\n    max-model-len: 8192\n", encoding="utf-8")
        profile.write_text(f"models:\n  tiny:\n    model: {self.model.as_posix()}\n"
                           "    tp: 1\n    max-model-len: 32768\n    max-num-seqs: 8\n", encoding="utf-8")
        state = root / "user/dashboard"
        state.mkdir(parents=True)
        (state / "preferences.json").write_text(json.dumps(
            {"schema": 1, "view": "chat", "welcome_hidden": True, "theme": "dark", "model_scan": {}}), encoding="utf-8")
        workspace = root / "workspace"
        workspace.mkdir()
        run = {"result": "pass", "date": "2026-12-01", "build": "a" * 40, "edition": "server", "profile": "absent",
               "provider": "radiance", "reader": "fixture", "extensions": [], "cards": 1, "hardware": "fixture",
               "buses": [3], "checks": ["chat"], "limitations": []}
        model = {"id": "absent", "name": "Missing fixture", "repo": "fixture/absent", "file": "absent.rad",
                 "runs": [run], "limitations": [], "download_profile": "absent", "format": "rad"}

        (root / "bin").mkdir(exist_ok=True)
        (root / "bin/radiance.exe").touch()
        for patcher in (patch("dashboard.WIN", root),
                        patch("verified_models.catalog", return_value={"schema": 1, "models": [model]}),
                        patch("desktop_engine.resolve_engine", lambda options, win, user=None: {
                            "connected": True, "root": str(win),
                            "exe": str(getattr(options, "exe", None) or Path(win) / "bin/radiance.exe"),
                            "selection": None, "installation": str(win), "source": "packaged",
                            "reason": "", "detail": ""}),
                        patch("dashboard.windows_adapters", return_value=[
                            {"bus": 3, "name": "fixture", "bytes": 32 << 30, "integrated": False}]),
                        # Only the Dashboard module's view of subprocess; the test still needs real ones.
                        patch("dashboard.subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": self.launcher}))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs",
                                             observe=None, engine_port=8001, port=1, exe=None, upi=None,
                                             model_dir=[]))
        self.app.manage_command = Mock(side_effect=lambda command, args: [command, *args])
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        self.addCleanup(self.app.chat.shutdown)
        self.estimates = 0
        self.server = Server(0, self.app)
        self.start_server()

    def start_server(self):
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def launcher(self, args, **kwargs):
        # Stands in for manage.py serve -EstimateDir: writes the one-rank plan the Dashboard reads back.
        if not isinstance(args, list) or "-EstimateDir" not in args:
            return subprocess.Popen(args, **kwargs)
        self.assertEqual(args[0], "serve")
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
        # Optional comma list of steps: scan, picker, review, estimate, plan, chat, status, polling, catalog,
        # view.
        # The default is unchanged. DASHBOARD_RACE_STEPS=extras runs separately.
        steps = self.steps
        chosen = set(steps.split(",")) if steps else {"estimate", "plan", "view"}
        script = Path(__file__).with_name("dashboard_races_browser_test.mjs")
        call = subprocess.run(["node", str(script), CHROME, f"http://127.0.0.1:{self.server.server_port}/",
                               str(self.root / "browser"), *([steps] if steps else [])],
                              input="" if steps == "extras" else self.server.api_token,
                              capture_output=True, text=True, encoding="utf-8", timeout=150,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        report = json.loads(call.stdout.strip().splitlines()[-1])
        if "extras" in chosen:
            self.assertEqual(self.server.unexpected, [])
            self.assertNotIn("/updates.js", ExtrasAssets.assets)
            self.assertEqual(report["extras"], [
                "bench-launch", "bench-cancel", "bench-save-report", "bench-save-data",
                "open-monitor", "copy-monitor-key", "open-settings", "engine-select",
                "engine-clear", "engine-open-settings",
            ])
            print(json.dumps(report))
        if "catalog" in chosen:
            self.assertIsNotNone(report["catalog"], report)
            if "catalog" in steps.split(","):
                self.assertTrue(report["catalog"]["native"], "the fixture's local-file profile is in the catalog")
        if "view" in chosen:
            self.assertEqual(report["view_writes"], [], report)
            self.assertEqual(report["current_view"], "#benchmarks")
            saved = json.loads((self.root / "user/dashboard/preferences.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["view"], "chat", "navigation leaves old preferences untouched")
        if "estimate" in chosen:
            self.assertEqual(self.estimates, 2, "an engine-port or API edit never needs a second estimate")
        if "plan" in chosen:
            plan = report["plan"]
            self.assertIsNotNone(plan, report)
            self.assertGreater(plan["estimates"], 0, report)
            self.assertGreater(plan["readings"], 0, report)
            # Every memory reading the page asked for was one of the step's own; a legacy estimate made none.
            self.assertEqual(plan["probes"], plan["readings"], report)
            if "estimate" not in chosen:
                self.assertEqual(self.estimates, 0, "canned plan replies must not start a plan process")


if __name__ == "__main__":
    unittest.main()
