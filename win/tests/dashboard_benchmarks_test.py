"""Dashboard BetterBench admission and results without running an engine or measurement."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import benchmark_cli
import desktop_engine
import model_plugins
import repo_aliases
from benchmark_runner import engine_port, run
from benchmarks import Benchmarks, process_alive, scheduler_script
from dashboard import Dashboard, KEY_NAME, desktop_control
from user_data import load_json, store_json

JOB = "1208-191700-1234-dashboard-betterbench"
SCHEDULER = """from pathlib import Path
import json
import sys

operation, *args = sys.argv[1:]
directory = Path.cwd()
if operation == "submit":
    opts = args[:args.index("--")]
    if opts[opts.index("--cls") + 1] != "M" or "--hold" not in opts:
        raise SystemExit("measurement must be held")
    directory.joinpath("submitted.json").write_text(json.dumps(args), encoding="utf-8")
    directory.joinpath("job-state").write_text("held", encoding="utf-8")
    print("1208-191700-1234-dashboard-betterbench (held until the manager approves)")
elif operation in ("ls", "show"):
    submitted = json.loads(directory.joinpath("submitted.json").read_bytes())
    job = {key: submitted[submitted.index("--" + key) + 1] for key in ("owner", "kind", "cls", "title", "cwd")}
    job.update(id="1208-191700-1234-dashboard-betterbench", state=directory.joinpath("job-state").read_text(encoding="utf-8"),
               cmd=submitted[submitted.index("--") + 1:], buses=[int(b) for b in submitted[submitted.index("--buses") + 1].split(",")])
    if operation == "ls":
        assert args == ["--all"]
        print(job["state"], job["id"], "M bus 6", job["title"])
    else:
        assert args == [job["id"]]
        print(json.dumps(job))
        print("--- log tail ---")
elif operation == "cancel":
    directory.joinpath("job-state").write_text("cancelled", encoding="utf-8")
else:
    raise SystemExit(f"unexpected scheduler operation: {operation}")
"""


class BenchmarksTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="dashboard betterbench é ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.win = Path(__file__).resolve().parents[1]
        self.model = self.root / "owned model.rad"
        self.model.write_bytes(b"fixture only")
        self.scheduler = self.root / "redsched.py"
        self.scheduler.write_text(SCHEDULER, encoding="utf-8")
        options = SimpleNamespace(user_dir=self.root / "user", state_dir=self.root / "state", port=8322,
                                  engine_port=8300, model_dir=[], observe=None, exe=None, upi=None)
        self.app = Dashboard(options)
        self.app.catalog.budget = None  # Never probe a real checkout executable in this host fixture.
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {"BRILLIANCE_DASHBOARD_SCHEDULER": str(self.scheduler),
                                "BRILLIANCE_DASHBOARD_RED_SCHEDULER": "",
                                "BRILLIANCE_BETTERBENCH_PYTHON": sys.executable}).start()
        self.body = {"profile": "minicpm5-2b-1card", "model_path": str(self.model), "buses": "6",
                     "quick": True, "phases": ["decode"], "ram": 8, "estimate": 4.5}

    def install_patches(self, *names):
        for name in names:
            home = self.root / "share" / ("radiance-" + name)
            (home / "kernels").mkdir(parents=True)
            (home / "kernels/fixture.dll").touch()
            (home / "brilliance-plugin.json").write_text(json.dumps(
                dict(id=name, label=name, arch="fixture", quant="", kernel="fixture")), encoding="utf-8")
        # Use real manifest discovery and native validation with synthetic model metadata.
        installed = model_plugins.installed
        patch.object(model_plugins, "installed", side_effect=lambda root: installed(self.root)).start()
        patch.object(model_plugins, "identity", return_value={"arch": "fixture", "quant": ""}).start()

    def test_unresolved_patch_and_pipeline_never_submit(self):
        self.install_patches("fast", "other")
        with patch("benchmarks.scheduler_command") as command:
            for override in ({}, {"plugin": "auto"}, {"plugin": "missing"}, {"plugin": ""}, {"plugin": 1}):
                with self.subTest(override=override), self.assertRaisesRegex(ValueError, "plugin"):
                    self.app.queue_benchmark({**self.body, **override})
            with self.assertRaisesRegex(ValueError, "pipeline"):
                self.app.queue_benchmark({**self.body, "profile": "qwen4-35b-pp2tp2"})
            command.assert_not_called()
        self.assertFalse(self.app.benchmarks.runs())

    def test_competing_patches_and_off_survive_queue(self):
        self.install_patches("fast", "other")
        for choice in ("off", "fast", "other"):
            with self.subTest(choice=choice):
                response = self.app.queue_benchmark({**self.body, "plugin": choice})
                folder = self.app.benchmarks.directory(response["id"])
                config = load_json(folder / "run.json", {})
                self.assertEqual(config["launch"]["plugin"], choice)
                self.assertEqual(config["selected_plugin"], choice)
                self.app.benchmarks.cancel(response["id"])

    def test_worker_rechecks_auto_resolution_before_start(self):
        self.install_patches("fast")
        self.body["plugin"] = "auto"
        folder = self.direct_worker()
        config = load_json(folder / "run.json", {})
        self.assertEqual(config["launch"]["plugin"], "auto")
        self.assertEqual(config["selected_plugin"], "fast")
        (self.root / "share/radiance-fast/kernels/fixture.dll").unlink()
        with patch("benchmark_runner.run_cli"):
            self.assertEqual(run(folder), 1)
        self.app.start.assert_not_called()
        self.assertIn("patch selection changed", self.app.benchmarks.snapshot(folder)["message"])

    def test_worker_rejects_disappeared_explicit_choice(self):
        self.install_patches("fast", "other")
        self.body["plugin"] = "other"
        folder = self.direct_worker()
        (self.root / "share/radiance-other/kernels/fixture.dll").unlink()
        with patch("benchmark_runner.run_cli"):
            self.assertEqual(run(folder), 1)
        self.app.start.assert_not_called()
        self.assertIn("No compatible installed model plugin named other", self.app.benchmarks.snapshot(folder)["message"])

    def test_submit_held_restore_and_cancel(self):
        response = self.app.queue_benchmark(self.body)
        self.assertEqual((response["job"], response["phase"]), (JOB, "held"))
        folder = self.app.benchmarks.directory(response["id"])
        args = json.loads((folder / "submitted.json").read_bytes())
        self.assertEqual(args[args.index("--buses") + 1], "6")
        self.assertEqual(args[args.index("--ram") + 1], "8")
        self.assertEqual(args[args.index("--est") + 1], "4.5")
        self.assertEqual(args[args.index("--runbook") + 1], "dashboard-betterbench")
        self.assertTrue(args[-2].endswith("benchmark_runner.py"))
        self.assertNotIn("approve", args)
        with self.assertRaisesRegex(ValueError, "current BetterBench"):
            self.app.queue_benchmark(self.body)
        restored = Benchmarks(self.app, self.win)
        waiting = restored.listing()["runs"][0]
        self.assertEqual(waiting["message"], "Waiting for manager approval.")
        self.assertTrue(waiting["can_cancel"])
        self.assertNotIn("betterbench_python", waiting)
        restored.cancel(response["id"])
        self.assertEqual(restored.listing()["runs"][0]["phase"], "cancelled")
        self.assertFalse(restored.active())

    def test_interruption_before_dispatch_releases_guard(self):
        def interrupt(path, value):
            if value.get("dispatched") is True:
                raise SystemExit
            store_json(path, value)

        with patch("benchmarks.store_json", side_effect=interrupt), patch("benchmarks.scheduler_command") as command:
            with self.assertRaises(SystemExit):
                self.app.queue_benchmark(self.body)
            restored = Benchmarks(self.app, self.win)
            self.assertFalse(restored.active())
            self.assertIn("before scheduler submission", restored.runs()[0]["message"])
            command.assert_not_called()

    def interrupted_submission(self):
        def interrupt(path, value):
            if value.get("job") == JOB:
                raise PermissionError("job publication interrupted")
            store_json(path, value)

        with patch("benchmarks.store_json", side_effect=interrupt), self.assertRaisesRegex(ValueError, "interrupted"):
            self.app.queue_benchmark(self.body)
        folder = next(self.app.benchmarks.root.glob("*/run.json")).parent
        run = load_json(folder / "run.json", {})
        self.assertEqual(run["submission"], folder.name)
        self.assertIsNone(run["job"])
        self.assertEqual(load_json(folder / "status.json", {})["phase"], "submitting")
        return folder

    def test_accepted_before_publication_reattaches_and_tracks_terminal_state(self):
        folder = self.interrupted_submission()
        restored = Benchmarks(self.app, self.win)
        record = restored.snapshot(folder)
        self.assertEqual((record["job"], record["phase"], record["can_cancel"]), (JOB, "held", True))
        self.assertEqual(load_json(folder / "run.json", {})["job"], JOB)
        (folder / "job-state").write_text("running", encoding="utf-8")
        self.assertTrue(restored.active())
        (folder / "job-state").write_text("cancelled", encoding="utf-8")
        self.assertFalse(restored.active())

    def test_unconfirmed_submit_timeout_keeps_guard_until_verified(self):
        with patch("benchmarks.scheduler_command", side_effect=subprocess.TimeoutExpired("submit", 12)):
            with self.assertRaisesRegex(ValueError, "timed out"):
                self.app.queue_benchmark(self.body)
            restored = Benchmarks(self.app, self.win)
            self.assertTrue(restored.active())
            with self.assertRaisesRegex(ValueError, "current BetterBench"):
                self.app.queue_benchmark(self.body)

    def test_explicit_scheduler_refusal_does_not_reserve_slot(self):
        refusal = SimpleNamespace(returncode=2, stdout="REFUSED: invalid request", stderr="")
        with patch("benchmarks.scheduler_command", return_value=refusal):
            with self.assertRaisesRegex(ValueError, "REFUSED"):
                self.app.queue_benchmark(self.body)
            self.assertFalse(self.app.benchmarks.active())

    def test_missing_ambiguous_or_unverified_submission_stays_active(self):
        folder = self.interrupted_submission()
        restored = Benchmarks(self.app, self.win)
        row = f"held {JOB} M BetterBench fixture [{folder.name}]\n"
        for output in ("", "malformed", row + row, row):
            with self.subTest(output=output), patch("benchmarks.time.time", return_value=1e12), \
                    patch("benchmarks.scheduler_command", return_value=SimpleNamespace(returncode=0, stdout=output)) as command, \
                    patch("benchmarks.read_scheduler_job", return_value={"id": JOB, "state": "done"}) as show:
                self.assertTrue(restored.active())
                self.assertIsNone(load_json(folder / "run.json", {})["job"])
                self.assertEqual(command.call_args.args[1], ["ls", "--all"])
                self.assertEqual(show.call_count, int(output == row))
        with patch("benchmarks.scheduler_command", side_effect=subprocess.TimeoutExpired("ls", 12)):
            self.assertTrue(restored.active())
            self.assertFalse(restored.snapshot(folder)["can_cancel"])
        with patch("benchmarks.store_json", side_effect=PermissionError("still unavailable")):
            self.assertTrue(restored.active())
        self.assertIsNone(load_json(folder / "run.json", {})["job"])

    def test_unreadable_or_legacy_idless_submission_keeps_guard(self):
        folder = self.interrupted_submission()
        restored = Benchmarks(self.app, self.win)
        config = load_json(folder / "run.json", {})
        for key in ("submission", "dispatched", "worker"):
            del config[key]
        store_json(folder / "run.json", config)
        with patch("benchmarks.scheduler_command") as command:
            self.assertTrue(restored.active())
            command.assert_not_called()
        (folder / "run.json").write_text("{", encoding="utf-8")
        self.assertTrue(restored.active())
        self.assertFalse(restored.runs()[0]["can_cancel"])

    def test_configured_scheduler_is_required_and_job_needs_its_assignment(self):
        os.environ["BRILLIANCE_DASHBOARD_SCHEDULER"] = str(self.root / "missing.py")
        with self.assertRaisesRegex(ValueError, "local scheduler is unavailable"):
            scheduler_script()
        os.environ["BRILLIANCE_DASHBOARD_SCHEDULER"] = str(self.scheduler)
        with self.assertRaisesRegex(ValueError, "runs on 1 GPU"):
            self.app.queue_benchmark({**self.body, "buses": "6,32"})
        result = self.app.queue_benchmark(self.body)
        folder = self.app.benchmarks.directory(result["id"])
        config = load_json(folder / "run.json", {})
        with patch.dict(os.environ, {"RED_SCHED_JOB": "other-job", "RED_SCHED_BUSES": "6"}):
            with self.assertRaisesRegex(ValueError, "admitted"):
                engine_port(config, folder)
        with patch.dict(os.environ, {"RED_SCHED_JOB": JOB, "RED_SCHED_BUSES": "6", "RED_SCHED_PORT": "8011"}):
            self.assertEqual(engine_port(config, folder), 8011)

    def test_quit_waits_for_own_worker_and_allows_retry(self):
        os.environ.pop("BRILLIANCE_DASHBOARD_SCHEDULER")
        worker = Mock(pid=1234)
        worker.poll.return_value = None
        with patch("benchmarks.subprocess.Popen", return_value=worker):
            self.app.queue_benchmark(self.body)
        server = Mock(dashboard=self.app)
        report = Mock()

        def commands():
            yield "QUIT"
            report.assert_called_once_with("BENCHMARK_RUNNING")
            server.shutdown.assert_not_called()
            self.assertFalse(self.app.closing)
            worker.terminate.assert_not_called()
            worker.kill.assert_not_called()
            worker.poll.return_value = 0
            yield "QUIT"

        desktop_control(server, commands(), report)
        server.shutdown.assert_called_once_with()

    def test_unconfigured_scheduler_uses_direct_path_and_ignores_legacy_setting(self):
        os.environ.pop("BRILLIANCE_DASHBOARD_SCHEDULER")
        self.assertIsNone(scheduler_script())
        self.assertGreater(engine_port({"scheduler": None}, self.root), 0)
        os.environ["BRILLIANCE_DASHBOARD_RED_SCHEDULER"] = str(self.scheduler)
        self.assertIsNone(scheduler_script())

    def test_scheduler_terminal_state_replaces_stale_progress(self):
        folder = self.app.benchmarks.directory(self.app.queue_benchmark(self.body)["id"])
        for state in ("failed", "done"):
            (folder / "job-state").write_text(state, encoding="utf-8")
            record = self.app.benchmarks.snapshot(folder)
            self.assertEqual(record["phase"], "failed")
            self.assertIn(JOB, record["message"])
            self.assertNotIn("Waiting for manager approval", record["message"])
        store_json(folder / "status.json", {"schema": 1, "phase": "failed", "message": "Specific worker error"})
        self.assertEqual(self.app.benchmarks.snapshot(folder)["message"], "Specific worker error")

    def test_missing_cli_is_caught_before_submission(self):
        package = self.root / "incomplete"
        (package / "dashboard").mkdir(parents=True)
        (package / "dashboard/benchmark_runner.py").write_bytes(b"")
        self.app.benchmarks.package = package
        with patch("benchmarks.scheduler_command") as submit, self.assertRaisesRegex(ValueError, "benchmark_cli"):
            self.app.queue_benchmark(self.body)
        submit.assert_not_called()

    def test_standalone_desktop_without_betterbench_keeps_history(self):
        folder = self.app.benchmarks.directory(self.app.queue_benchmark(self.body)["id"])
        store_json(folder / "status.json", {"schema": 1, "phase": "done"})
        store_json(folder / "summary.json", {"schema": 1, "decode": []})
        os.environ.pop("BRILLIANCE_BETTERBENCH_PYTHON")
        desktop = self.root / "standalone"
        python = desktop / "runtime/python/python.exe"
        python.parent.mkdir(parents=True)
        python.touch()
        bench = Benchmarks(self.app, desktop)
        listing = bench.listing()
        self.assertIn("Brilliance Full", listing["error"])
        self.assertIn("BRILLIANCE_BETTERBENCH_PYTHON", listing["error"])
        self.assertTrue(listing["runs"][0]["has_result"])
        self.assertEqual(bench.result(folder.name)["decode"], [])
        self.assertFalse(bench.active())
        with patch("benchmarks.scheduler_command") as submit, self.assertRaises(ValueError) as failure:
            bench.enqueue(self.body)
        self.assertEqual(str(failure.exception), listing["error"])
        submit.assert_not_called()

    def test_runtime_belongs_to_desktop_independently_of_selected_server(self):
        os.environ.pop("BRILLIANCE_BETTERBENCH_PYTHON")
        desktop = self.root / "full"
        server = self.root / "server"
        bench = Benchmarks(SimpleNamespace(user=self.app.user, engine_root=server, observe=False), desktop)
        runtime = desktop / "runtime/python"
        runtime.mkdir(parents=True)
        (runtime / "python.exe").touch()
        for name in ("betterbench", "numpy"):
            self.assertIn("BetterBench", bench.listing()["error"])
            package = runtime / "Lib/site-packages" / name
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("raise AssertionError('unexpected import')", encoding="utf-8")
        self.assertEqual(bench.listing()["error"], "")
        os.environ["BRILLIANCE_BETTERBENCH_PYTHON"] = "relative/python.exe"
        self.assertIn("Correct or clear", bench.listing()["error"])
        os.environ["BRILLIANCE_BETTERBENCH_PYTHON"] = sys.executable
        self.assertEqual(bench.listing()["error"], "")

    def direct_worker(self):
        os.environ.pop("BRILLIANCE_DASHBOARD_SCHEDULER")
        with patch("benchmarks.subprocess.Popen", return_value=SimpleNamespace(pid=123)):
            result = self.app.queue_benchmark(self.body)
        folder = self.app.benchmarks.directory(result["id"])
        patch("benchmark_runner.engine_port", return_value=8011).start()
        patch("benchmark_runner.Dashboard", return_value=self.app).start()
        patch("benchmark_runner.subprocess.CREATE_NO_WINDOW", 0, create=True).start()
        self.app.start = Mock()
        self.app.logs = (folder / "engine/fixture/launcher.log", folder / "engine/fixture/server.log")
        self.app.shutdown = Mock(return_value=True)
        self.app.key = "temporary-fixture-key"
        self.app.child_environment = Mock(return_value={KEY_NAME: "inherited", "BETTERBENCH_API_KEY": "old"})
        self.app.status = Mock(return_value={
            "stage": "ready", "ready": True, "models": ["minicpm5-2b"],
            "active": {"chat_model": "minicpm5-2b", "model_path": str(self.model), "provider": "radiance"}})
        return folder

    def test_worker_keeps_the_selected_server_after_desktop_selection_changes(self):
        server = self.root / "selected server"
        for name in (*desktop_engine.MANIFEST_KEYS, *desktop_engine.MANAGEMENT_FILES,
                     "libexec/brilliance/repo-aliases.json"):
            path = server / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        store_json(server / "MANIFEST.json", {"files": {k: "a" * 64 for k in desktop_engine.MANIFEST_KEYS}})
        profile = server / "profiles/fixture.yaml"
        profile.parent.mkdir()
        profile.write_text("models:\n  fixture:\n    model: placeholder.rad\n    tp: 1\n", encoding="utf-8")
        user = self.app.user
        desktop_engine.write_selection(user, str(server))
        self.addCleanup(repo_aliases.bind, self.win)
        options = SimpleNamespace(user_dir=user, state_dir=self.root / "state", desktop=True,
                                  engine_port=8300, model_dir=[], observe=None, exe=None)
        desktop = Dashboard(options)
        desktop.catalog.budget = None
        os.environ.pop("BRILLIANCE_DASHBOARD_SCHEDULER")
        with patch("benchmarks.subprocess.Popen", return_value=Mock(pid=123)):
            result = desktop.queue_benchmark({**self.body, "profile": "fixture"})
        folder = desktop.benchmarks.directory(result["id"])
        desktop_engine.write_selection(user, None)
        with patch("benchmark_runner.engine_port", return_value=8011), patch("catalog.machine_budget") as probe, \
                patch.object(desktop_engine, "validate_installation", wraps=desktop_engine.validate_installation) as validate, \
                patch("benchmark_runner.run_cli") as cli, \
                patch.object(Dashboard, "start", autospec=True, side_effect=ValueError("fixture stop")) as start:
            self.assertEqual(run(folder), 1)
        validate.assert_called_once()
        self.assertEqual(Path(validate.call_args.args[0]), server)
        probe.assert_not_called()
        cli.assert_called_once()
        self.assertEqual(Path(cli.call_args.args[0]), Path(sys.executable).resolve())
        self.assertEqual(cli.call_args.args[-1], ["--check"])
        worker, launch = start.call_args.args
        self.assertEqual(launch["model_path"], str(self.model))
        self.assertEqual(worker.engine_port, 8011)
        self.assertEqual(worker.serve_command([]), [str(server / desktop_engine.PYTHON), "-I", "-B",
                                                    str(server / desktop_engine.MANAGER), "serve"])
        self.assertEqual(start.call_args.kwargs["benchmark_options"][1].path, profile)

    def test_worker_with_no_pinned_engine_cannot_use_desktop_selection(self):
        options = SimpleNamespace(user_dir=self.app.user, desktop=True, engine_root=None,
                                  state_dir=self.root / "state", engine_port=8300, model_dir=[], observe=None, exe=None)
        with patch.object(desktop_engine, "read_selection") as selection, \
                self.assertRaisesRegex(ValueError, "benchmark has no local"):
            Dashboard(options)
        selection.assert_not_called()

    def test_early_worker_exit_names_log_without_reading_it(self):
        folder = self.direct_worker()
        (folder / "worker.log").write_text("private detail", encoding="utf-8")
        with patch("benchmarks.process_alive", return_value=False), patch("benchmarks.time.time", return_value=1e12):
            record = self.app.benchmarks.snapshot(folder)
        self.assertEqual(record["phase"], "failed")
        self.assertIn(f"{folder.name}/worker.log", record["message"])
        self.assertNotIn("private detail", record["message"])

    def test_uncertain_worker_exit_keeps_the_guard(self):
        kernel = Mock()
        with patch("benchmarks.os", name="os") as platform, \
                patch("ctypes.WinDLL", return_value=kernel, create=True), \
                patch("ctypes.get_last_error", create=True) as last_error:
            platform.name = "nt"
            kernel.OpenProcess.return_value = None
            last_error.return_value = 5  # ERROR_ACCESS_DENIED
            self.assertTrue(process_alive(123))
            last_error.return_value = 87
            self.assertFalse(process_alive(123))
            kernel.OpenProcess.return_value = 456
            for result in (-1, 258, 0):
                kernel.WaitForSingleObject.return_value = result
                self.assertEqual(process_alive(123), result != 0)
            self.assertEqual(kernel.CloseHandle.call_count, 3)

    def test_worker_uses_the_queued_desktop_store(self):
        self.app.desktop = True
        name = self.body["profile"]
        self.body["profile"] = "experimental/" + name  # A saved alias accepted by launch_options.
        store = self.root / "reviewed store"
        self.app.remember_store(name, str(store))
        folder = self.direct_worker()
        self.assertEqual(load_json(folder / "run.json", {})["download_store"], str(store))
        self.app.catalog.download_root = str(self.root / "scheduler default")
        with patch("benchmark_runner.subprocess.run", return_value=SimpleNamespace(returncode=1)):
            self.assertEqual(run(folder), 1)
        self.assertEqual(self.app.serve_environment(name)["BRILLIANCE_HF_CACHE"], str(store))

    def test_runtime_failure_precedes_engine_and_has_no_api_key(self):
        folder = self.direct_worker()
        with patch("benchmark_runner.subprocess.run", return_value=SimpleNamespace(returncode=1)) as cli:
            self.assertEqual(run(folder), 1)
        self.app.start.assert_not_called()
        cli.assert_called_once()
        self.assertEqual(cli.call_args.args[0][-1], "--check")
        self.assertIn("-I", cli.call_args.args[0])
        self.assertFalse({KEY_NAME, "BETTERBENCH_API_KEY"}.intersection(cli.call_args.kwargs["env"]))
        record = self.app.benchmarks.snapshot(folder)
        self.assertEqual(record["phase"], "failed")
        self.assertIn("runtime check failed", record["message"])
        self.assertIn("betterbench.log", record["message"])

    def test_model_failure_redacts_key_and_drain_survives_status_error(self):
        folder = self.direct_worker()
        self.app.status.return_value = {"stage": "failed", "ready": False, "message": "Server exited.",
                                        "cause": {"summary": "Fixture failure " + self.app.key, "line": "private"}}
        self.app.shutdown.side_effect = [False, True]

        def store(path, record):
            if record["phase"] == "draining":
                raise PermissionError("fixture")
            store_json(path, record)

        with patch("benchmark_runner.store_json", side_effect=store), patch("benchmark_runner.time.sleep"), \
                patch("benchmark_runner.subprocess.run", return_value=SimpleNamespace(returncode=0)) as cli:
            self.assertEqual(run(folder), 1)
        cli.assert_called_once()
        self.assertEqual(self.app.shutdown.call_count, 2)
        message = self.app.benchmarks.snapshot(folder)["message"]
        self.assertIn("Model startup failed. Fixture failure [redacted]", message)
        self.assertIn("engine/fixture/", message)
        self.assertNotIn(self.app.key, message)
        self.assertNotIn("private", message)

    def test_host_refusal_keeps_the_correct_remedy_without_raw_logs(self):
        folder = self.direct_worker()
        self.app.status.return_value = {"stage": "failed", "ready": False, "message": "Server exited.",
            "cause": {"cause": "host-ram", "summary": "Insufficient system RAM.",
                      "next": "Close memory-heavy programs.", "line": "private log"}}
        with patch("benchmark_runner.subprocess.run", return_value=SimpleNamespace(returncode=0)):
            self.assertEqual(run(folder), 1)
        message = self.app.benchmarks.snapshot(folder)["message"]
        self.assertIn("Insufficient system RAM. Close memory-heavy programs.", message)
        self.assertNotIn("private log", message)

    def test_measurement_needs_summary_even_with_zero_exit(self):
        folder = self.direct_worker()
        with patch("benchmark_runner.subprocess.run", return_value=SimpleNamespace(returncode=0)) as cli:
            self.assertEqual(run(folder), 1)
        self.assertEqual(cli.call_count, 2)
        self.assertEqual(cli.call_args.kwargs["env"]["BETTERBENCH_API_KEY"], self.app.key)
        self.assertNotIn(self.app.key, cli.call_args.args[0])
        self.app.shutdown.assert_called_once()
        self.assertIn("without writing a summary", self.app.benchmarks.snapshot(folder)["message"])

    def test_worker_refuses_a_different_or_non_chat_model_and_drains(self):
        self.body["provider"] = "radiance"
        folder = self.direct_worker()
        ready = self.app.status.return_value
        for models, change, reason in (
                (["other"], {"chat_model": "other"}, "selected chat model"),
                (["minicpm5-2b", "other"], {}, "selected chat model"),
                (ready["models"], {"chat_model": ""}, "selected chat model"),
                (ready["models"], {"model_path": str(self.root / "other.rad")}, "different model file"),
                (ready["models"], {"provider": "ktq"}, "different model provider")):
            with self.subTest(models=models, change=change), patch("benchmark_runner.run_cli") as cli:
                self.app.status.return_value = {**ready, "models": models, "active": {**ready["active"], **change}}
                self.app.shutdown.reset_mock()
                self.assertEqual(run(folder), 1)
                cli.assert_called_once()
                self.assertEqual(cli.call_args.args[-1], ["--check"])
                self.app.shutdown.assert_called_once()
                record = self.app.benchmarks.snapshot(folder)
                self.assertIn(reason, record["message"])
                self.assertFalse(record["has_result"])

    def test_model_changed_during_import_check_cannot_start(self):
        folder = self.direct_worker()

        def replace_model(*args, **kwargs):
            self.model.write_bytes(b"replacement with a different size")
            return SimpleNamespace(returncode=0)

        with patch("benchmark_runner.subprocess.run", side_effect=replace_model):
            self.assertEqual(run(folder), 1)
        self.app.start.assert_not_called()
        self.assertIn("model file changed", self.app.benchmarks.snapshot(folder)["message"])

    def test_successful_measurement_finishes_after_drain(self):
        folder = self.direct_worker()
        observed = []

        def measure(args, **kwargs):
            if args[-1] != "--check":
                observed.append(self.app.benchmarks.snapshot(folder)["phase"])
                self.assertEqual(args[args.index("--model") + 1], "minicpm5-2b")
                self.assertEqual(args[args.index("--endpoint") + 1], "http://127.0.0.1:8011/v1")
                self.assertEqual(args[-2:], ["--decode", "--quick"])
                store_json(folder / "summary.json", {"schema": 1, "decode": []})
            return SimpleNamespace(returncode=0)

        def stop():
            observed.append(self.app.benchmarks.snapshot(folder)["phase"])
            return True

        self.app.shutdown.side_effect = stop
        with patch("benchmark_runner.subprocess.run", side_effect=measure):
            self.assertEqual(run(folder), 0)
        self.app.shutdown.assert_called_once()
        self.assertEqual(observed, ["running", "draining"])
        record = self.app.benchmarks.snapshot(folder)
        self.assertTrue(record["has_result"])
        self.assertEqual(record["model"], "minicpm5-2b")
        self.assertEqual(record["model_file"], self.model.name)

    def test_waiting_model_guard_and_completed_results(self):
        response = self.app.queue_benchmark(self.body)
        run_id = response["id"]
        folder = self.app.benchmarks.directory(run_id)
        with self.assertRaisesRegex(ValueError, "before loading a model"):
            self.app.start(self.body)
        store_json(folder / "status.json", {"schema": 1, "phase": "done", "model": "exact-id"})
        store_json(folder / "summary.json", {"schema": 1, "decode": [{"category": "fixture", "decode_med": 23}]})
        self.assertEqual(self.app.benchmarks.result(run_id)["decode"][0]["decode_med"], 23)
        self.assertFalse(self.app.benchmarks.active())
        with self.assertRaisesRegex(ValueError, "Choose a BetterBench run"):
            self.app.benchmarks.directory("../outside")


FAKE_CLI = """import json, sys
from pathlib import Path

def main(argv):
    out = Path(argv[argv.index("--out") + 1])
    out.write_text(json.dumps({"betterbench_version": "fixture", "env": {"cpu": {"model": "Fixture CPU", "logical_cpus": 8},
                                                                       "memory_bytes": 2 ** 34}}), encoding="utf-8")
"""
FAKE_REPORT = """def single_rows(results):
    return [{"category": "fixture", "runs": 1, "decode_med": 23.0, "batched": True,
             "tok_per_update": 3, "update_p50": 12, "tail_ok": False, "itl_med": None}]

def prefill_rows(results):
    return []

def concurrency_rows(results):
    return []

def combined_score(results, single):
    return {"decode": 23.0, "ttft_p50": float("nan")}
"""
FAKE_HARDWARE = """
def hardware_summary(env):
    cpu = env.get("cpu") or {}
    return {"CPU": cpu.get("model", ""), "GPU": "", "Memory": "%d GiB" % (env["memory_bytes"] // 2 ** 30)}
"""


class BenchmarkSummaryTests(unittest.TestCase):
    """benchmark_cli.py's summary.json against the installed BetterBench's report API."""

    def test_check_only_imports_and_nonzero_cli_result_stops_export(self):
        main = Mock(return_value=7)
        modules = {"betterbench": Mock(), "betterbench.cli": SimpleNamespace(main=main),
                   "betterbench.report": Mock()}
        with patch.dict(sys.modules, modules):
            with patch.object(sys, "argv", ["benchmark_cli.py", "--check"]):
                benchmark_cli.main()
                main.assert_not_called()
            with patch.object(sys, "argv", ["benchmark_cli.py", "unused.json", "run"]), \
                    self.assertRaises(SystemExit) as caught:
                benchmark_cli.main()
            self.assertEqual(caught.exception.code, 7)

    def summary(self, report):
        with tempfile.TemporaryDirectory(prefix="betterbench summary é ") as scratch:
            root = Path(scratch)
            package = root / "site" / "betterbench"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "cli.py").write_text(FAKE_CLI, encoding="utf-8")
            (package / "report.py").write_text(report, encoding="utf-8")
            out = root / "results.json"
            cli = Path(__file__).resolve().parents[1] / "dashboard" / "benchmark_cli.py"
            subprocess.run([sys.executable, "-B", str(cli), str(out), "run", "--out", str(out)], check=True,
                           env={**os.environ, "PYTHONPATH": str(root / "site")}, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return json.loads((root / "summary.json").read_text(encoding="utf-8"))

    def test_hardware_line_from_betterbench_26_12(self):
        summary = self.summary(FAKE_REPORT + FAKE_HARDWARE)
        self.assertEqual(summary["schema"], 1)
        self.assertEqual(summary["hardware"], {"CPU": "Fixture CPU", "GPU": "", "Memory": "16 GiB"})
        self.assertIsNone(summary["combined"]["ttft_p50"])

    def test_stream_updates_without_hardware_summary(self):
        summary = self.summary(FAKE_REPORT)
        self.assertNotIn("hardware", summary)
        self.assertEqual(summary["decode"][0]["decode_med"], 23.0)
        row = summary["decode"][0]
        self.assertTrue(row["batched"])
        self.assertEqual((row["tok_per_update"], row["update_p50"]), (3, 12))
        self.assertFalse(row["tail_ok"])
        self.assertIsNone(row["itl_med"])


class BenchmarksClientContractTests(unittest.TestCase):
    script = (Path(__file__).resolve().parents[1] / "dashboard" / "benchmarks.js").read_text(encoding="utf-8")

    def test_blank_estimate_falls_back_to_preset_minutes(self):
        self.assertIn("estimate: $(\"bench-minutes\").valueAsNumber || ($(\"bench-preset\").value === \"quick\" ? 5 : 30),",
                      self.script)

    def test_unused_integrated_choice_explains_its_disabled_state(self):
        self.assertIn('const unused = button.dataset.integrated === "true" && index < 0;', self.script)
        self.assertIn('button.disabled = invalid || unused;', self.script)
        self.assertIn('(unused ? " · not used for models" : "");', self.script)
        self.assertIn('button.textContent = (index >= 0 ? `${index + 1}. ` : "") + button.title +', self.script)


if __name__ == "__main__":
    unittest.main()
