"""Windows build planner and scheduler contract. Never submit a real job."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build


def invoke(*args):
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(io.StringIO()):
        build.main(args)
    return json.loads(output.getvalue())


def single(*args):
    job, = invoke(*args)["jobs"]
    return job


def selected(*, targets=(), checks=(), full=False, runbooks=()):
    return dict(full=full, targets=list(targets), checks=list(checks),
                runbooks=list(runbooks), reasons=[], paths=[])


class BuildCLI(unittest.TestCase):
    def setUp(self):
        # A regression in argument handling must never enqueue anything, even
        # when CTest itself runs in an admitted job on a development machine.
        mock = patch.object(build.subprocess, "run", side_effect=AssertionError("unexpected process"))
        self.run_process = mock.start()
        self.addCleanup(mock.stop)

    def rejected(self, *args):
        with self.assertRaises(SystemExit) as exc:
            invoke(*args)
        self.assertEqual(exc.exception.code, 2)

    def test_preview_and_build_costs(self):
        for verb, options, ram, chips in (
            ("host", [], 20, None),
            ("hip", [], 36, "gfx1201,gfx1200"),
            ("hip", ["--gpu-targets", "both"], 36, "gfx1201,gfx1200"),
            ("hip", ["--gpu-targets", "gfx1201"], 32, "gfx1201"),
            ("hip", ["--gpu-targets", "gfx1200"], 32, "gfx1200"),
        ):
            with self.subTest(options=options):
                result = invoke(verb, *options)
                self.assertEqual(result, invoke(verb, "--plan", *options))
                self.assertEqual((result["mode"], result["cls"], result["slots"]), ("plan", "C", 1))
                job, = result["jobs"]
                self.assertEqual((job["runbook"], job["ram"]), (verb + "-build", ram))
                self.assertEqual(Path(job["tree"]), build.ROOT / "build-win" / verb)
                self.assertNotIn("-Jobs", job["script"])
                self.assertIn("-Flavor " + verb, job["script"])
                if chips:
                    self.assertIn(chips, job["script"])
                else:
                    self.assertNotIn("-GpuTargets", job["script"])
        self.run_process.assert_not_called()

    def test_provider_paths_are_arguments(self):
        stage = Path("artifacts") / "provider $(example)"
        cache = Path("artifacts") / "test cache"
        item = single("provider", "ktq", "--flavor", "hip", "--gpu-targets", "gfx1201",
                      "--stage-dir", str(stage), "--compiler-cache", "ccache", "--cache-root", str(cache))
        self.assertEqual(item["kind"], "hip-build")
        self.assertIn("-Provider ktq", item["script"])
        self.assertIn("-StageDir $args[1]", item["script"])
        self.assertNotIn("$(example)", item["script"])
        self.assertEqual(item["args"], [str(build.ROOT / cache), str(build.ROOT / stage)])
        self.assertIn("-CompilerCache off", single("host", "--compiler-cache", "off")["script"])
        self.assertIn("-Provider engine", single("provider", "engine")["script"])

    def test_reject_unsafe_or_incompatible_options(self):
        for args in (
            ["host", "--jobs", "1"], ["host", "--submit"], ["host", "--sub", "--owner", "dev"],
            ["host", "--owner", "../other"], ["host", "--after", "fake"], ["host", "--run"],
            ["host", "--compiler-cache", "ccache", "--cache-root", ".."],
            ["hip", "--gpu-targets", "gfx1201;Write-Output"], ["host", "--gpu-targets", "both"],
            ["provider", "engine", "--gpu-targets", "both"], ["provider", "not-a-provider"],
            ["provider", "ktq", "--stage-dir", "dist"], ["provider", "ktq", "--stage-dir", ".."],
            ["test", "--name", "a|b"], ["test", "--name", "a,b"], ["test", "--flavor", "hip"],
            ["package", "--edition", "Server", "--betterbench-dir", "."],
            ["verify", "--model", "test.rad", "--zip", "*.zip"],
            ["verify", "--model", "other.bin", "--zip", "build.zip"],
            ["affected", "--base", "--help"], ["affected", "--path", "../foo"],
            ["affected", "--submit", "--owner", "desk", "--release"],
            ["affected", "--submit", "--owner", "desk", "--flavor", "hip"],
        ):
            with self.subTest(args=args):
                self.rejected(*args)
        self.run_process.assert_not_called()

    def test_host_tests_and_packaging(self):
        full = single("test")
        self.assertEqual((full["runbook"], full["ram"], full["args"]), ("host-suite", 39, []))
        self.assertIn("[Environment]::ProcessorCount", full["script"])
        self.assertIn("--no-tests=error", full["script"])
        named = single("test", "--name", "mem_test", "--name", "engine_quiet_test")
        self.assertEqual(named["args"], ["mem_test,engine_quiet_test"])
        self.assertEqual((named["runbook"], named["kind"], named["ram"]), ("host-tests", "host-suite", 39))
        self.assertIn("-cnotcontains", named["script"])
        self.assertEqual(single("test", "--name", "oot_plugins")["runbook"], "oot-plugins")
        for edition in ("Full", "Server", "Both"):
            item = single("package", "--edition", edition)
            self.assertIn("-Edition " + edition, item["script"])
            self.assertEqual(Path(item["tree"]), build.ROOT / "build-win" / "hip")
        check = single("verify", "--zip", "test package.zip", "--model", "fixture.rad")
        self.assertEqual((check["runbook"], check["ports"], check["ram"]), ("package-check", 1, 8))
        self.assertIn("$env:RED_SCHED_PORT", check["script"])
        self.assertIn("package-check.ps1", check["script"])
        self.assertNotIn("-NoServe", check["script"])

    def test_plugin_builds_find_the_compiler_linker_before_git_tools(self):
        script = single("test", "--name", "oot_plugins")["script"]
        path, = [line for line in script.splitlines() if line.startswith("$env:PATH =")]
        self.assertEqual(path, '$env:PATH = "$rocm/lib/llvm/bin;$rocm/bin;$env:PATH;$git"')

    @patch.object(build.affected, "select")
    def test_selection_and_manual_followups(self, choose):
        choose.return_value = selected()
        self.assertEqual(invoke("affected", "--submit", "--owner", "dev")["jobs"], [])
        choose.return_value = selected(checks=["install_tools_test"], runbooks=["desktop-package"])
        result = invoke("affected", "--path", "README.md")
        choose.assert_called_with(build.ROOT, "host", base="HEAD", paths=["README.md"], release=False)
        self.assertEqual(result["manual"], ["desktop-package"])
        self.assertEqual([j["runbook"] for j in result["jobs"]], ["host-tests"])
        choose.return_value = selected(full=True, targets=["stale"], checks=["stale"], runbooks=["device-test"])
        result = invoke("affected", "--release")
        self.assertEqual(result["manual"], ["device-test", "host-suite"])
        self.assertEqual([j["runbook"] for j in result["jobs"]], ["host-build"])
        self.assertNotIn("-Target", result["jobs"][0]["script"])
        self.run_process.assert_not_called()

    def test_no_local_fallback(self):
        with patch.object(build, "SCHEDULER", build.ROOT / "no-scheduler.py"), \
                patch.dict(os.environ, {"RED_SCHED_JOB": "fake", "RED_SCHED_SLOTS": "1"}):
            self.rejected("host", "--submit", "--owner", "dev")
        self.run_process.assert_not_called()

    def test_green_needs_clean_head_and_fixed_recipe(self):
        for args in (["host", "--fresh"], ["hip", "--on", "green"],
                     ["provider", "ktq", "--on", "green"], ["package", "--on", "green"],
                     ["affected", "--flavor", "hip", "--on", "green"],
                     ["host", "--on", "green", "--compiler-cache", "off"],
                     ["host", "--on", "green", "--keep-going"]):
            self.rejected(*args)
        self.run_process.assert_not_called()
        self.run_process.side_effect = [subprocess.CompletedProcess([], 0, b"a" * 40),
                                        subprocess.CompletedProcess([], 0, b"?? new.py\n")]
        self.rejected("host", "--on", "green", "--submit", "--owner", "dev")
        self.assertEqual(len(self.run_process.call_args_list), 2)
        self.assertTrue(all(c.args[0][0] == "git" for c in self.run_process.call_args_list))

    @patch.object(build, "committed_head", return_value="b" * 40)
    def test_green_plans_and_submission(self, head):
        kept = single("host", "--on", "green")
        self.assertEqual((kept["objective"], kept["fresh"], kept["ram"]), ("host-build", False, 16))
        self.assertEqual(single("host", "--on", "green", "--fresh")["ram"], 24)
        full = single("test", "--on", "green")
        self.assertEqual((full["objective"], full["ram"], full["fresh"]), ("host-build-test", 35, True))
        self.rejected("test", "--name", "literal.name", "--on", "green")
        self.run_process.assert_not_called()
        with patch.object(build, "SCHEDULER", Path(__file__)), \
                patch.dict(os.environ, {"REDSCHED_CONFIG": "", "REDSCHED_STATE": ""}), \
                patch.object(build, "local_command", side_effect=AssertionError("local worker")):
            self.run_process.side_effect = [subprocess.CompletedProcess([], 0, "0101-000001-abcd-dev (queued)\n")]
            item = single("test", "--on", "green", "--name", "build_cli_test", "--fresh",
                          "--submit", "--owner", "dev")
            self.assertEqual(item["id"], "0101-000001-abcd-dev")
            cmd, = self.run_process.call_args.args
            for key, value in (("--on", "green"), ("--objective", "host-test"), ("--runbook", "green-objective"),
                               ("--project", "Brilliance"), ("--commit", head.return_value),
                               ("--tests", "^(build_cli_test)$")):
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertIn("--fresh", cmd)
            self.assertTrue({"--", "--kind", "--tree", "--snapshot"}.isdisjoint(cmd))

    @patch.object(build, "committed_head", return_value="c" * 40)
    def test_green_typo_cannot_pass_on_another_tests_match(self, head):
        jobs = invoke("test", "--on", "green", "--name", "build_cli_test",
                      "--name", "build_cli_tes", "--name", "build_cli_test")["jobs"]
        self.assertEqual([job["tests"] for job in jobs], ["^(build_cli_test)$", "^(build_cli_tes)$"])
        # Model the worker's --no-tests=error with just the real test registered.
        self.assertEqual([bool(re.search(job["tests"], "build_cli_test")) for job in jobs],
                         [True, False])
        self.run_process.assert_not_called()

    @patch.object(build, "committed_head", return_value="c" * 40)
    @patch.object(build.affected, "select")
    def test_green_affected_uses_bounded_objectives(self, choose, head):
        checks = [f"test_name_{n}" for n in range(5)]
        choose.return_value = selected(checks=checks[:4])
        jobs = invoke("affected", "--on", "green")["jobs"]
        self.assertEqual([(j["objective"], j["tests"]) for j in jobs],
                         [("host-test", f"^({name})$") for name in checks[:4]])
        choose.return_value = selected(targets=["foo"], checks=checks, runbooks=["device-test"])
        result = invoke("affected", "--on", "green", "--base", "main")
        self.assertEqual(result["manual"], ["device-test"])
        self.assertEqual(result["jobs"], invoke("test", "--on", "green")["jobs"])
        explicit = [arg for name in checks for arg in ("--name", name)]
        jobs = invoke("test", "--on", "green", *explicit)["jobs"]
        self.assertEqual([j["tests"] for j in jobs], [f"^({name})$" for name in checks])
        choose.return_value = selected(full=True)
        result = invoke("affected", "--on", "green")
        self.assertEqual(result["manual"], ["host-suite"])
        self.assertEqual(result["jobs"][0]["objective"], "host-build")
        self.run_process.assert_not_called()

    @patch.object(build.affected, "select")
    def test_submit_chain_and_fail_closed(self, choose):
        choose.return_value = selected(targets=["foo", "bar"], checks=["harness_test"])
        first = "0101-000000-0123-dev"
        second = "0101-000001-abcd-dev"
        dependency = "0101-000000-9999-other"
        command = ("affected", "--owner", "dev", "--submit", "--after", dependency)
        (build.ROOT / "artifacts").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build.ROOT / "artifacts") as tmp, \
                patch.object(build, "ROOT", Path(tmp).resolve()), \
                patch.object(build, "SCHEDULER", Path(__file__)), \
                patch.dict(os.environ, {"REDSCHED_CONFIG": "", "REDSCHED_STATE": ""}):
            self.run_process.side_effect = [
                subprocess.CompletedProcess([], 0, f"note: accepted\n{first} (queued)\n"),
                subprocess.CompletedProcess([], 0, f"{second} (queued)\n")]
            jobs = invoke(*command)["jobs"]
            self.assertEqual([j["id"] for j in jobs], [first, second])
            self.assertEqual(jobs[0]["args"], ["foo,bar"])
            self.assertIn("-split ','", jobs[0]["script"])
            for call, after in zip(self.run_process.call_args_list, (dependency, first)):
                cmd, = call.args
                self.assertEqual(cmd[:3], [sys.executable, str(build.SCHEDULER), "submit"])
                for key, value in (("--after", after), ("--cls", "C"), ("--slots", "1")):
                    self.assertEqual(cmd[cmd.index(key) + 1], value)
                self.assertEqual(cmd[cmd.index("--tree") + 1], str(build.ROOT / "build-win" / "host"))
                self.assertIn("RED_SCHED_JOB", Path(cmd[cmd.index("-File") + 1]).read_text())
                self.assertNotIn("shell", call.kwargs)
            for rc, message in ((2, "REFUSED"), (0, "no receipt"), (0, f"{dependency} (queued)")):
                self.run_process.reset_mock()
                self.run_process.side_effect = [subprocess.CompletedProcess([], rc, message)]
                self.rejected(*command)
                self.run_process.assert_called_once()


if __name__ == "__main__":
    unittest.main()
