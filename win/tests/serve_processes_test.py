"""Host-only checks for process management. No model, GPU or listening socket."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from engine import pipeline, processes, serve, settings


class ExpertStreamingTests(unittest.TestCase):
    placement = ("I[{0}] tiers: rank {0} routed experts: VRAM 16.53 GiB (3544), pinned pool 19.25 GiB (4207), "
                 "RAM store 6.00 GiB (1287 of a 6.00 GiB budget), drive 12.32 GiB (2482); file tier: "
                 "128.00 MiB pinned windows, 1012.60 MiB VRAM layer buffers\n")
    mover = "I[{0}] mover: 22 dispatches, 2580 promotions, 1538 demotions, 0 prefetches\n"
    reads = "  file tier: 20628 demand reads (26.40 GiB), each a blocking pread in the middle of a dispatch.\n"
    copies = ("  expert ram: 10048 weights copied from RAM (11.81 GiB) and 20628 relaid from the drive "
              "(25.78 GiB) into the read windows, 13.61 s filling them\n")

    def test_one_process_multiple_ranks(self):
        log = (self.placement.format(0) + self.placement.format(1) + self.mover.format(1) +
               "  0 found no free move record\n" + self.reads + self.copies +
               "  file stager: 787 routed layers read, 6741 units, 33.09 GiB in 0 preads\n" +
               self.mover.format(0) + "I[1] unrelated message\n" + self.reads +
               self.mover.format(0).replace("[0]", "") + self.copies)
        first, missing, second, observed = processes.expert_streaming(log)
        self.assertIn("Rank 0", first)
        self.assertIn("VRAM 16.53 GiB (3544), pinned RAM 19.25 GiB (4207)", first)
        self.assertIn("RAM store 6.00 GiB (1287), drive 12.32 GiB (2482)", first)
        self.assertEqual(missing.count("unknown"), 2)
        self.assertIn("Rank 1", second)
        self.assertEqual(observed, "Observed RAM copies (weights) 10048 (11.81 GiB), file reads 20628 (26.40 GiB)")

    def test_latest_report_and_new_session(self):
        log = self.placement.format(0) + self.mover.format(0) + self.copies + self.reads
        latest = processes.expert_streaming(log + self.mover.format(0) + self.reads)
        self.assertIn("unknown", latest[1])
        self.assertNotIn("10048", latest[1])
        self.assertEqual(processes.expert_streaming(log + self.placement.format(0))[1].count("unknown"), 2)
        self.assertEqual(processes.expert_streaming(log + "I Brilliance Runtime: engine 1 opened session 2\n"), [])
        self.assertEqual(processes.expert_streaming(self.copies + self.reads), [])
        self.assertEqual(processes.expert_streaming(self.placement.format(0).replace("I[0]", "I[1]")), [])

    def test_missing_startup_and_dense_models(self):
        placement, observed = processes.expert_streaming(self.mover.format(2) + self.reads)
        self.assertIn("Rank 2", placement)
        self.assertIn("unknown", placement)
        self.assertIn("file reads 20628", observed)
        dense = ("I tiers: rank 0 routed experts: VRAM 0 B (0), pinned pool 0 B (0), "
                 "RAM store 0 B (0 of a 0 B budget), drive 0 B (0); file tier: 0 B pinned windows")
        self.assertEqual(processes.expert_streaming(dense), [])

    def test_single_rank_mapped(self):
        log = self.placement.format(0).replace("; file tier", ", mapped 64.00 MiB (9); file tier")
        placement, observed = processes.expert_streaming((log + self.mover.format(0) + self.copies).replace("[0]", ""))
        self.assertIn("mapped 64.00 MiB (9)", placement)
        self.assertIn("10048 (11.81 GiB), file reads unknown", observed)

    def test_fixed_transfers_and_explicit_zero(self):
        final = ("I expert transfers: rank 0, 123 RAM weights (0.53 GiB), 0 file reads (0.00 GiB), "
                 "0.03 GiB prefill staged, 0 promotions, 1.35 s waiting on windows\n")
        startup, observed = processes.expert_streaming(final)
        self.assertIn("unknown", startup)
        self.assertIn("123 (0.53 GiB), file reads 0 (0.00 GiB)", observed)
        self.assertIn("prefill staged 0.03 GiB, promotions 0, staging window wait 1.35 s", observed)
        legacy = self.placement.format(0) + self.mover.format(0) + self.reads
        self.assertEqual(processes.expert_streaming(legacy + final)[1], observed)
        self.assertFalse(processes.expert_streaming(final.replace("I ", "I[2] ")))
        self.assertFalse(processes.expert_streaming(final.replace("1.35", "secret")))
        self.assertFalse(processes.expert_streaming(final.replace("windows", "windows extra")))


class ProcessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get("RAD_TEST_TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.config = self.root / "some profile.yaml"
        self.config.touch()
        self.log = self.root / "stage 0.log"
        self.output = io.StringIO()
        stream = redirect_stdout(self.output)
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def test_background_options_are_child_only(self):
        before = os.environ.copy()
        with patch.object(processes, "background", return_value=1234) as launch:
            result = processes.main(self.root, "background", [
                "-Bin", str(self.bin), "-Config", str(self.config), "-Log", str(self.log),
                "-pPc", "-Devices", "0,2", "-RadianceHome", "directory", "-Append"])
        self.assertEqual(result, 0)
        self.assertEqual(self.output.getvalue(), "1234\n")
        launch.assert_called_once_with(self.bin / "radiance.exe", self.config, self.log, dict(
            before, BRILLIANCE_PPC="1", HIP_VISIBLE_DEVICES="0,2", RADIANCE_HOME="directory"), True)
        self.assertEqual(os.environ.copy(), before)

    def test_bad_background_paths_refused_before_preview_or_log_write(self):
        plan = dict(exe=self.bin / "radiance.exe", yaml=self.config)
        for preview in (True, False):
            for mark in ("!", "%"):
                log = self.root / f"logs{mark}" / "test.log"
                args = SimpleNamespace(check=False, estimatedir=None, advise=False,
                                       background=True, log=log, whatif=preview)
                with self.subTest(preview=preview, mark=mark), patch.object(serve, "child_environment"), \
                        patch.object(serve, "preview") as show, patch.object(processes, "background") as start, \
                        redirect_stdout(self.output):
                    self.assertEqual(serve.launch(self.root, args, SimpleNamespace(data={}), plan, None), 2)
                    self.assertFalse(log.parent.exists())
                    show.assert_not_called()
                    start.assert_not_called()

    def test_refuse_before_creating_log_or_starting_helper(self):
        log = self.root / "bad%" / "startup.log"
        with patch.object(subprocess, "Popen") as popen:
            with self.assertRaisesRegex(processes.PathRefusal, "path contains ! or %"):
                processes.background(self.bin / "radiance.exe", self.config, log, {})
            popen.assert_not_called()
        self.assertFalse(log.parent.exists())

    @unittest.skipUnless(os.name == "nt", "Windows process APIs")
    def test_current_image_and_command_line(self):
        pid = os.getpid()
        self.assertTrue(processes.running(pid))
        self.assertTrue(processes.image_path(pid).samefile(sys.executable))
        self.assertIn(Path(sys.executable).name.lower(), processes.command_line(pid).lower())

    @unittest.skipUnless(os.name == "nt", "Windows hidden console")
    def test_background_records_exit_and_preserves_preamble(self):
        # A short-lived system executable refuses --config without touching a GPU.
        shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32/whoami.exe", self.bin / "radiance.exe")
        self.log.write_bytes(b"preamble\r\n")
        pid = processes.background(self.bin / "radiance.exe", self.config, self.log, os.environ.copy())
        self.assertGreater(pid, 0)
        end = time.monotonic() + 15
        while time.monotonic() < end and b"radiance exit status" not in self.log.read_bytes():
            time.sleep(0.05)
        text = self.log.read_bytes()
        self.assertTrue(text.startswith(b"preamble\r\n"))
        self.assertRegex(text, rb"radiance exit status [1-9]\d*\r\n$")

    def test_setup_launch_and_stop_only_use_sibling_build_in_checkout(self):
        root = self.root / "win"
        marker = root / "cmake/RadWindows.cmake"
        built = self.root / "build-win/hip/bin/radiance.exe"
        for path in (marker, built):
            path.parent.mkdir(parents=True)
            path.touch()
        args = serve.parse(["-Setup", "-NoPrompt"])
        with patch.object(processes, "image_path", return_value=None), \
                patch.object(serve.cards, "probe", return_value=[]) as probe:
            self.assertEqual(serve.executable(root, args), built)
            self.assertIn(built, processes._candidates(root, 12))
            (root / "MANIFEST.json").touch()
            self.assertNotIn(built, processes._candidates(root, 12))
            settings._setup_cards(root, args, {}, False)
            probe.assert_called_once_with(root / "bin/radiance.exe", setup=True)
            with self.assertRaises(FileNotFoundError):
                serve.executable(root, args)

    def test_background_passes_the_selected_executable_to_the_waiter(self):
        selected = self.bin / "custom build.exe"
        selected.touch()
        (self.bin / "radiance.exe").touch()
        args = serve.parse(["-Exe", str(selected), "-Background", "-Log", str(self.log)])
        plan = dict(exe=serve.executable(self.root, args), yaml=self.config, report=[])
        with patch.object(serve, "child_environment", return_value={}), \
                patch.object(settings, "first_start"), patch.dict(os.environ, BRILLIANCE_FETCH_GATE=""), \
                patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(subprocess, "Popen") as start:
            start.return_value.stdout = io.BytesIO(b"123\r\n")
            self.assertEqual(serve.launch(self.root, args, settings.Settings(self.root), plan, self.output), 0)
        cmd = start.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--log-server") + 1], selected)

    def test_stop_only_sends_break_to_supervisor_even_when_rank_remains(self):
        rows = [(51, 50, "radiance.exe"), (52, 51, "Radiance.exe"), (53, 51, "other.exe")]
        sender = self.bin / "radiance.exe"
        sender.touch()
        with patch.object(processes, "snapshot", return_value=rows), \
                patch.object(processes, "running", side_effect=lambda p: p == 52), \
                patch.object(processes, "_send", side_effect=[1, 0]) as send:
            self.assertEqual(processes.stop(self.root, 51, exe=sender), 3)
        self.assertEqual(send.call_args_list, [call(sender), call(sender, "51")])
        self.assertIn("rank process(es) 52 still running", self.output.getvalue())

    def test_peer_exit_during_console_attach_still_checks_ranks(self):
        sender = self.bin / "radiance.exe"
        sender.touch()
        rows = [(51, 50, "radiance.exe"), (52, 51, "radiance.exe")]
        for rank_alive in (False, True):
            with self.subTest(rank_alive=rank_alive), patch.object(processes, "snapshot", return_value=rows), \
                    patch.object(processes, "running", side_effect=[True, False, rank_alive]) as alive, \
                    patch.object(processes, "_send", side_effect=[1, 2]) as send, \
                    patch.object(processes.time, "sleep"):
                self.assertEqual(processes.stop(self.root, 51, exe=sender), 3 if rank_alive else 0)
                self.assertEqual(alive.call_args_list, [call(51), call(51), call(52)])
                self.assertEqual(send.call_args_list, [call(sender), call(sender, "51")])
        self.assertIn("exited before Ctrl-Break could attach", self.output.getvalue())

    def test_console_failure_with_live_target_or_sender_error_still_fails(self):
        sender = self.bin / "radiance.exe"
        sender.touch()
        for code in (2, 4, 5):
            with self.subTest(code=code), patch.object(processes, "snapshot", return_value=[(19, 1, "radiance.exe")]), \
                    patch.object(processes, "running", return_value=code == 2), \
                    patch.object(processes, "_send", side_effect=[1, code]) as send:
                self.assertEqual(processes.stop(self.root, 19, wait_s=0, exe=sender), 1)
                self.assertEqual(send.call_args_list, [call(sender), call(sender, "19")])

    def test_no_fallback_kill_on_timeout_or_old_sender(self):
        sender = self.bin / "radiance.exe"
        sender.touch()
        with patch.object(processes, "snapshot", return_value=[(19, 1, "radiance.exe")]), \
                patch.object(processes, "_send", side_effect=[2, 1, 0]) as send:
            self.assertEqual(processes.stop(self.root, 19, exe=sender), 1)
            self.assertIn("Nothing was sent", self.output.getvalue())
            self.assertEqual(processes.stop(self.root, 19, wait_s=0, exe=sender), 3)
            self.assertIn("still running after 0 s. Not killed", self.output.getvalue())
            self.assertEqual(send.call_args_list, [call(sender), call(sender), call(sender, "19")])

    def test_reload_scopes_and_legacy_temporary_copy(self):
        profile = self.root / "brilliance-old profile-7.yaml"
        with patch.dict(os.environ, TEMP=str(self.root)), \
                patch.object(processes, "command_line", return_value=f'app --config "{profile}"'), \
                patch.object(processes, "_set_event", side_effect=[False, True]) as signal:
            self.assertEqual(processes.main(self.root, "reload", ["-ProcessId", "77"]), 0)
        self.assertIn(f"rereads {profile}", self.output.getvalue())
        self.assertIn("temporary copy", self.output.getvalue())
        self.assertEqual(signal.call_args_list, [call(r"Global\Brilliance-Reload-77"),
                                                 call(r"Local\Brilliance-Reload-77")])

    def test_reload_absent(self):
        with patch.object(processes, "command_line", return_value=""), \
                patch.object(processes, "running", return_value=False), \
                patch.object(processes, "_set_event", return_value=False):
            self.assertEqual(processes.reload_server(34), 2)
        self.assertIn("use POST /admin/reload on its port", self.output.getvalue())

    def pipeline_args(self):
        profile = self.root / "profiles" / "sample.yaml"
        profile.parent.mkdir()
        profile.write_text("# brilliance-env: RADIANCE_PIPE_REQUIRED=1\n", encoding="utf-8")
        return ["-Profile", "experimental/sample", "-First", "1,2", "-Last", "3,4",
                "-Port", "8123", "-Cut", "12", "-Env", "EXTRA=1", "-StaggerS", "0"]

    def test_pipeline_uses_active_user_profile_and_last_directive(self):
        root = self.root / "current"
        (self.root / "versions").mkdir()
        user = self.root / "user/profiles/same.yaml"
        packaged = root / "profiles/same.yaml"
        for path in (user, packaged):
            path.parent.mkdir(parents=True)
            path.write_text("# brilliance-env: RADIANCE_PIPE_REQUIRED=1\n")
        self.assertEqual(pipeline._profile(root, "experimental/same"), user)
        for text in ("# example RADIANCE_PIPE_REQUIRED=1\n",
                     "# brilliance-env: RADIANCE_PIPE_REQUIRED=1,RADIANCE_PIPE_REQUIRED=0\n"):
            user.write_text(text)
            with self.assertRaisesRegex(ValueError, "not a pipeline profile"):
                pipeline._profile(root, "same")
        self.assertEqual(pipeline._profile(root, str(packaged)), packaged)

    def test_pipeline_never_drains_a_pid_from_diagnostics(self):
        def failed(cmd, stdout, stderr, **kwargs):
            stderr.write(b"error\r\n1234\r\n")
            return type("Failed", (), {"wait": lambda self: 1})()

        with patch.object(pipeline, "_listeners", return_value=[]), \
                patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(subprocess, "Popen", side_effect=failed), \
                patch.object(processes, "running", side_effect=bool), \
                patch.object(processes, "stop") as stop:
            self.assertEqual(processes.main(self.root, "pipeline", self.pipeline_args()), 1)
        stop.assert_not_called()
        state = json.loads((self.root / "logs/pipe-8123.json").read_text())
        self.assertEqual(state["stage0"], 0)

    def test_pipeline_rejects_occupied_stage_port_before_launch(self):
        with patch.object(pipeline, "_listeners", return_value=[(8125, 80)]), \
                patch.object(subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "port 8125 is in use"):
                processes.main(self.root, "pipeline", self.pipeline_args())
        launch.assert_not_called()

    def test_pipeline_stage_order_pid_capture_and_failed_load_cleanup(self):
        commands = []

        def fake_launch(cmd, stdout, **kwargs):
            index = len(commands)
            commands.append(cmd)
            stdout.write(f"{index + 100}\r\n".encode())
            kwargs["stderr"].write(b"serve: started\r\n9999\r\n")
            log = cmd[cmd.index("-Log") + 1]
            log.write_text("listening on loopback" if not index else "radiance exit status 1")
            return type("Started", (), {"wait": lambda self: 0})()

        with patch.object(pipeline, "_listeners", return_value=[]), \
                patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(subprocess, "Popen", side_effect=fake_launch), \
                patch.object(processes, "running", return_value=True), \
                patch.object(processes, "stop", return_value=3) as stop:
            self.assertEqual(processes.main(self.root, "pipeline", self.pipeline_args()), 1)
        self.assertEqual(len(commands), 2)
        for index, cmd in enumerate(commands):
            self.assertEqual(cmd[:5], [sys.executable, "-I", "-B", self.root / "engine/manage.py", "serve"])
            self.assertEqual(cmd[cmd.index("-Port") + 1], str(8124 + index))
            self.assertEqual(cmd[cmd.index("-Bus") + 1], ("1,2", "3,4")[index])
            settings = cmd[cmd.index("-Env") + 1]
            self.assertIn(f"RADIANCE_PIPE_STAGE={index}/2", settings)
            self.assertIn("RADIANCE_PIPE_CUT=12,EXTRA=1", settings)
        self.assertEqual([c.args[1] for c in stop.call_args_list], [101, 100])
        state = json.loads((self.root / "logs/pipe-8123.json").read_text())
        self.assertEqual((state["stage0"], state["stage1"], state["proxy"]), (100, 101, 0))

    def test_stop_proxy_before_stages_and_keep_state_on_failure(self):
        state = self.root / "state.json"
        state.write_text(json.dumps(dict(stage0=100, stage1=101, proxy=102, port=8123)))
        args = ["-State", str(state), "-Stop", "-Exe", "radiance.exe"]
        active = {100, 101, 102}

        def drain(root, pid, exe):
            active.remove(pid)
            return 0

        with patch.object(processes, "running", side_effect=active.__contains__), \
                patch.object(processes, "command_line", return_value="unrelated process") as cmd, \
                patch.object(processes, "stop", side_effect=drain) as stop:
            self.assertEqual(processes.main(self.root, "pipeline", args), 3)
            self.assertTrue(state.exists())
            self.assertEqual([c.args[1] for c in stop.call_args_list], [101, 100])
            active.update({100, 101})
            cmd.return_value = r'python -I -B "C:\tools\pipe_proxy.py" --port 8123 --first 8124'
            stop.reset_mock()
            self.assertEqual(processes.main(self.root, "pipeline", args), 0)
            self.assertEqual([c.args[1] for c in stop.call_args_list], [102, 101, 100])
            self.assertFalse(state.exists())


if __name__ == "__main__":
    unittest.main()
