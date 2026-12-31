"""New-user quality of life in the Desktop app: profile fit hints, load progress, plain-language load
failures. Host only: no GPU, no network, no radiance process."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from dashboard import Dashboard, load_state  # noqa: E402
from profile_fit import GIB, profile_fit  # noqa: E402
from load_failures import explain  # noqa: E402

R9700 = {"bus": 3, "name": "AMD Radeon AI PRO R9700", "bytes": int(31.86 * GIB), "integrated": False}
RX9070 = {"bus": 3, "name": "AMD Radeon RX 9070", "bytes": 16 * GIB, "integrated": False}
CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")
SHA = "a" * 40
IGPU = {"bus": 33, "name": "AMD Radeon(TM) Graphics", "bytes": 2 * GIB, "integrated": True}


def item(profile, tp, download_gib, placement=None, host_bytes=None, repo=None, file=None):
    downloads = [{"kind": "model", "repo": repo, "file": file, "url": f"https://huggingface.co/{repo}"}] if repo else []
    return {"profile": profile, "title": profile, "source": "Built-in", "recommended": True,
            "download_gib": download_gib, "host_bytes": host_bytes, "downloads": downloads,
            "entries": [{"id": profile, "capability": None, "configured": f"D:/models/hf/{repo}/{file}",
                         "detected": None, "detected_bytes": None, "placement": placement,
                         "defaults": {"tp": str(tp)}}]}


class ProfileFitTests(unittest.TestCase):
    def test_card_count_first(self):
        fit = profile_fit(item("big-4card", 4, 250), [R9700])
        self.assertEqual((fit["state"], fit["cards_needed"], fit["cards"]), ("short", 4, 1))
        self.assertEqual(fit["reason"], "Needs 4 GPUs (this PC has 1).")
        self.assertEqual(profile_fit(item("big-4card", 4, 250), [{**R9700, "bus": b} for b in (3, 6, 9, 32)])["state"],
                         "short")  # 250 GiB over 4 cards is more than 1.5 x 31.9 GiB each

    def test_vram_rule_tells_16_from_32_gb_cards(self):
        qwen = item("qwen4-35b-1card-mtp", 1, 39.85)
        self.assertEqual(profile_fit(qwen, [R9700])["state"], "fits")
        short = profile_fit(qwen, [RX9070])
        self.assertEqual(short["state"], "short")
        self.assertIn("GPU memory", short["reason"])
        self.assertEqual(profile_fit(item("minicpm5-2b-1card", 1, 3.0), [RX9070])["state"], "fits")

    def test_host_ram_profiles(self):
        flash = item("flashnext-1card", 1, 113.3, placement="expert_tiered", host_bytes=60 * GIB)
        self.assertEqual(profile_fit(flash, [R9700], host_total=128 * GIB)["state"], "fits")
        short = profile_fit(flash, [R9700], host_total=32 * GIB)
        self.assertEqual(short["state"], "short")
        self.assertEqual(short["reason"], "Needs about 60 GiB of system RAM (this PC has 32 GiB).")
        for need, total in ((60 * GIB, None), (None, 128 * GIB), (None, None)):
            fit = profile_fit(dict(flash, host_bytes=need), [R9700], total)
            self.assertEqual(fit["state"], "unknown")
            self.assertIn("RAM", fit["reason"])

    def test_integrated_graphics_and_no_cards_are_unknown(self):
        for adapters in ([], [IGPU], None):
            with self.subTest(adapters=adapters):
                fit = profile_fit(item("minicpm5-2b-1card", 1, 3.0), adapters)
                self.assertEqual(fit["state"], "unknown")
                self.assertEqual(fit["cards"], 0)


class CatalogFitTests(unittest.TestCase):
    def test_catalog_rows_carry_the_fit_hint(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        app = Dashboard(SimpleNamespace(desktop=True, user_dir=Path(scratch.name) / "user", state_dir=None,
                                        observe=None, engine_port=8001, port=1, exe=None, upi=None, model_dir=[]))
        app.catalog.list = Mock(return_value={"profiles": [item("minicpm5-2b-1card", 1, 3.0),
                                                           item("big-4card", 4, 250)], "local_models": []})
        app.adapters = [R9700, IGPU]
        with patch("dashboard.host_memory", return_value={"total": 128 * GIB, "available": 90 * GIB}):
            view = app.catalog_view()
        self.assertEqual([p["fit"]["state"] for p in view["profiles"]], ["fits", "short"])
        self.assertEqual(view["profiles"][0]["fit"]["cards"], 1)


class FailureCauseTests(unittest.TestCase):
    def test_known_causes(self):
        cases = {
            "port": "E server: cannot bind 127.0.0.1:8000: the port is already in use; another server is listening",
            "path": "serve-bg: stopped: Brilliance can't start from a folder whose path contains ! or %: "
                    "C:\\Apps\\Brilliance!\\bin. Move or rename the folder.",
            "key": "-ApiKey takes 'off', 'env:NAME' or 'file:PATH' (a key itself does not belong on a command line)",
            "architecture": "E no architecture plugin claims 'qwen9'. C:/b/share/radiance/architectures offers: gemma4",
            "missing-file": "throw: -Model D:/x/model.rad: no such file",
            "host-ram": "E load refused: a load needs the host memory it pins, and 3 GiB is not enough",
            "vram": "E hip: out of memory allocating the KV cache on card 0",
        }
        for cause, line in cases.items():
            with self.subTest(cause=cause):
                tail = "\nAt C:\\b\\serve.ps1:855 char:5\n" if cause == "key" else "\nI exiting\n"
                found = explain("I starting\nI reading weights\n" + line + tail)
                self.assertEqual(found["cause"], cause)
                self.assertTrue(found["summary"] and found["next"])
                self.assertEqual(found["line"], line)
                if cause == "missing-file":
                    self.assertIn("Model file and select Replace…", found["next"])

    def test_host_and_placement_failures_precede_generic_vram_advice(self):
        hint = "\nE out of VRAM with other processes holding some of it: try a smaller cache"
        for error in ("E host admission refused: host memory check [host-floor]: not enough evidence of fit",
                      "E The smaller GPU layout still needs more system memory: 17.44 GiB available"):
            self.assertEqual(explain(error + hint)["cause"], "host-ram")
        row = "    1304 x expert (4.86 GiB): the host pool is full and no --weights-disk-tier was given"
        result = explain("  DID NOT FIT\n" + row + hint)
        self.assertEqual(result["cause"], "host-pool")
        self.assertIn("1304 weight units (4.86 GiB)", result["summary"])
        result = explain("E host admission refused: host memory check [host-floor]: room for pins: 5.95 GiB." + hint)
        self.assertEqual(result["cause"], "host-ram")
        self.assertIn("5.95 GiB", result["summary"])
        self.assertIsNone(explain("I example\n" + row))

    def test_windows_commit_refusal_and_reading_failure(self):
        plan = ("process-per-card: planned Windows commit 191.86 GiB across ranks (host pools, stores and tables "
                "69.40 GiB, staging or pending pins 12.00 GiB, hipMalloc pools 110.46 GiB). Available system commit ")
        hint = "\nE process-per-card: rank 2 stopped: out of memory"
        self.assertEqual(explain(hint)["cause"], "memory")
        self.assertEqual(explain("I " + plan + "220.24 GiB" + hint)["cause"], "memory")
        result = explain("E " + plan + "177.22 GiB. Stopped before allocating the pools." + hint)
        self.assertEqual(result["cause"], "commit")
        self.assertIn("191.86 GiB", result["summary"])
        self.assertIn("177.22 GiB", result["summary"])
        self.assertIn("page file", result["next"])
        result = explain("E " + plan + "unknown. Stopped before allocating the pools." + hint)
        self.assertIn("could not be read", result["summary"])
        self.assertNotIn("page file", result["next"])

    def test_ppc_memory_limits_and_staging(self):
        incomplete = "E load: 76983 staged weight(s) were never delivered; the model cannot run"
        self.assertEqual(explain(incomplete)["cause"], "incomplete-load")
        for cause, line in (
                ("host-ram", "the 4 ranks together need 120.00 GiB of host memory"),
                ("pin-cap", "rank 2 would pin 20.00 GiB beside the 3.00 GiB it holds"),
                ("pin-cap", "the job would pin 80.00 GiB, over the 76.00 GiB job limit"),
                ("memory-reading", "the machine's available memory could not be read")):
            self.assertEqual(explain("E process-per-card: the job does not fit: process-per-card: " + line)["cause"],
                             cause)
        staging = ("E[2] load: no 64.00 MiB pinned staging window (the load needs 8). At failure: "
                   "available RAM 15.00 GiB, available Windows commit 0.10 GiB of 288.00 GiB")
        self.assertEqual(explain(staging + "\n" + incomplete)["cause"], "staging")
        for error in ("CreateFileMapping: Windows error 1455", "CreateFileMapping failed (error 1455)"):
            result = explain("E " + error + "\n" + staging)
            self.assertEqual(result["cause"], "commit")
            self.assertIn("1455", result["summary"])
        self.assertEqual(explain("E error 14550\n" + staging)["cause"], "staging")

    def test_allocation_errors_can_mention_vram_without_running_out_of_it(self):
        pin = ("E rad_dev_alloc(64.00 MiB pinned): out of memory. Now 10.00 GiB of RAM is available "
               "and 2.00 GiB of commit (RAM + page file, which this process's VRAM is charged to as well)")
        card = ("E rad_dev_alloc(512.00 MiB): out of memory, though the card had room for it. "
                "Now 0.25 GiB of commit is available")
        self.assertEqual(explain(pin)["cause"], "pin")
        self.assertEqual(explain(card)["cause"], "allocation")
        for error in (pin, card):
            self.assertEqual(explain(error + ": commit is what ran short")["cause"], "commit")
        self.assertEqual(explain("E hipHostRegister: hipErrorOutOfMemory")["cause"], "pin")
        self.assertEqual(explain("E hipMalloc: hipErrorOutOfMemory")["cause"], "vram")
        self.assertEqual(explain("E rad_dev_alloc: hipErrorOutOfMemory")["cause"], "memory")
        self.assertEqual(explain("E rad_dev_alloc(4.00 GiB) on card 0: the driver has 1.00 GiB left to give "
                                 "on it")["cause"], "vram")

    def test_a_missing_plugin_is_named(self):
        """plugload-2612: serve.ps1's plugin checks and the engine's plugin refusals name the plugin."""
        cases = [
            ("profile ling-sante-exl3-m300-2card needs the kernel plugin ktqi (ktqi.dll in its kernels: list), "
             "which is not in this Brilliance's plugin homes (C:\\b\\share\\radiance\\kernels).", "ktqi plugin"),
            ("W --kernels (or RADIANCE_KERNELS) names 'glm', which is no kernel library in C:/b/share/radiance/kernels, "
             "so nothing loads in its place; the kernel libraries there are: libr4d", "glm plugin"),
            ("profile ernie55-2card-iqr names libr4d_ernie55 in kernels:, and this Brilliance has no ERNIE-5.5 plugin "
             "home (share\\radiance-ernie55 beside bin\\, with kernels\\libr4d_ernie55.dll)", "ERNIE-5.5 plugin home"),
            ("profile qwen4-35b-1card-df2-hc-cascade sets looper options, and this Brilliance has no Looper plugin home "
             "(share\\radiance-looper beside bin\\, with architectures\\qwen4exp_fp8.dll); see docs\\LOOP.md", "Looper plugin home"),
            ("E plugin 'C:/b/share/radiance/kernels/ktqi.dll' was built against ABI version 48; this engine is version "
             "50 -- refused", "ktqi plugin"),
        ]
        for line, name in cases:
            with self.subTest(name=name):
                tail = "\nAt C:\\b\\serve.ps1:930 char:5\n"
                found = explain("I starting\n" + line + tail)
                self.assertEqual(found["cause"], "plugin")
                self.assertIn(name, found["summary"])
                self.assertIn("Extract the full Brilliance Server ZIP into a new folder.", found["next"])
        adapter = explain("stopped: the Looper adapter of 'qwen4-35b-a3b' is missing: D:/models/hf/0xBakeer/x/a.safetensors "
                          "is not there, and no copy of 0xBakeer/x/a.safetensors is in the model folders (C:\\m); "
                          ".\\serve.ps1 p -Fetch fetches it\nAt C:\\b\\serve.ps1:1850 char:5\n")
        self.assertEqual(adapter["cause"], "plugin")
        self.assertIn("couldn't find the Looper adapter", adapter["summary"])
        self.assertIn("matching .json", adapter["next"])
        self.assertIn("looper-adapter", adapter["next"])

    def test_resolved_paths_are_not_load_failures(self):
        adapter = "serve: the Looper adapter of 'qwen4', D:/hf/x/a.safetensors, is not there; "
        resolved = (
            adapter + "using C:/models/x/a.safetensors (found by its repository, org/x, in the model folder)",
            adapter + "\r\nusing C:/models/x/a.safetensors (its brilliance-fetch-adapter line)",
            adapter + "us\r\ning C:/models/x/a.safetensors (its brilliance-fetch-adapter line)",
            "serve: the chat template of 'q', D:/x/t.jinja, is not\nthere; using C:/t.jinja, beside the model",
            "serve: the weight sidecar of 'q', D:/x/a, is not there; using C:/a, beside the model",
            "serve: the drafter of 'q', D:/x/b, is not there; serving the copy a complete fetch left, C:/b",
            "serve: the profile's model: D:/old/m.rad is not there; using C:/new/m.rad, the same file under org/new",
        )
        error = "E hip: out of memory allocating the KV cache on card 0"
        for message in resolved:
            with self.subTest(message=message):
                self.assertIsNone(explain(message))
                result = explain(message + "\n" + error)
                self.assertEqual((result["cause"], result["line"]), ("vram", error))
        self.assertEqual(explain(resolved[0], rank_errors=["E Windows error 1455"])["cause"], "commit")
        missing = "E tokenizer: cannot open vocab.json"
        self.assertEqual(explain(resolved[0] + "\n" + missing)["line"], missing)
        clipped = "serve: the Looper adapter of 'q',\nD:/a.safetensors, is not there;\nusing C:/a.safetensors"
        self.assertIsNone(explain(clipped, limit=2))

    def test_launcher_advice_cannot_hide_a_load_refusal(self):
        warning = "serve: WARNING: the drafter of 'q' is missing: D:/draft.rad is not there."
        note = "serve: note: model q's model: D:/m.rad is not there; the same file is C:/m.rad, under org/new"
        pair = ("serve: WARNING: the Looper adapter of 'q', C:/a.safetensors, "
                "has no a.json beside it; the Looper reads both")
        self.assertIn("turn off drafting", explain(warning)["next"])
        self.assertEqual(explain(note)["cause"], "missing-file")
        self.assertIn("matching .json", explain(pair)["next"])
        for advisory in (warning, note, pair):
            with self.subTest(advisory=advisory):
                self.assertEqual(explain(advisory + "\nE hipMalloc: out of memory")["cause"], "vram")
                self.assertEqual(explain(advisory, rank_errors=["E Windows error 1455"])["cause"], "commit")
        stopped = "Brilliance: stopped: the weight sidecar of 'q' is missing (w.bin)"
        self.assertIn("companion file", explain(pair + "\n" + stopped)["summary"])

    def test_unresolved_paths_still_report_the_missing_file(self):
        for line in ("Brilliance: stopped: the Looper adapter of 'q' is missing (D:/a.safetensors); set looper-adapter:",
                     "serve: WARNING: the Looper adapter of 'q' is missing: D:/a.safetensors is not there."):
            result = explain(line)
            self.assertEqual(result["cause"], "plugin")
            self.assertIn("looper-adapter", result["next"])
        for line in ("the file x is not there; fetch it first",
                     "Brilliance: the model: C:/m.rad is not there after the fetch"):
            self.assertEqual(explain(line)["cause"], "missing-file")

    def test_a_wrapped_launcher_stop_is_read_whole(self):
        """plugload-2612 (b307): serve.ps1 started by the app (-Background) writes its thrown message wrapped
        at the console width, the phrase split over lines; the At line wraps too. The cause still names
        the plugin and the next step."""
        log = ("serve: settings: model folder D:\\models\\hf (BRILLIANCE_HF_CACHE)\r\n"
               "profile D:\\Apps\\Brilliance \r\n"
               "2\\profiles\\ling-sante-exl3-m300-2card.yaml needs \r\n"
               "the kernel plugin ktqi (ktqi.dll in its kernels: list), which is not in this Brilliance's plugin homes \r\n"
               "(D:\\Apps\\Brilliance \r\n"
               "2\\bin\\..\\share\\radiance\\kernels). Extract the whole \r\n"
               "Brilliance ZIP again into a new folder; security software may have removed the file\r\n"
               "At D:\\Apps\\Brilliance \r\n"
               "2\\serve.ps1:975 char:86\r\n"
               "+ ... { Write-Warning \"$why; a start would stop here\" } else { throw $why }\r\n"
               "+                                                              ~~~~~~~~~~\r\n"
               "    + CategoryInfo          : OperationStopped: (profile C:\\User...emoved the file:String) [], RuntimeException\r\n"
               "    + FullyQualifiedErrorId : profile D:\\Apps\\Brilliance 2\\profiles\\ling-sante-exl3-m300-2card.yaml needs the kernel plugin ktqi (ktqi.dll in  \r\n"
               "   its kernels: list), which is not in this Brilliance's plugin homes (D:\\Apps\\Brilliance 2\\   \r\n"
               " bin\\..\\share\\radiance\\kernels). Extract the who    \r\n"
               "le Brilliance ZIP again into a new folder; security software may have removed the file\r\n")
        cause = explain(log)
        self.assertIsNotNone(cause)
        self.assertEqual(cause["cause"], "plugin")
        self.assertEqual(cause["summary"], "This model needs the ktqi plugin, which this Brilliance is missing.")
        self.assertIn("Extract the full Brilliance Server ZIP into a new folder.", cause["next"])
        # A wrapped Looper adapter stop is read whole too.
        adapter = explain("serve: cards (-Bus 3): HIP_VISIBLE_DEVICES=2\n"
                          "stopped: the Looper adapter of 'qwen4' is missing: C:/x/hf/a/b/ad.safetensors is \n"
                          "not there; .\\serve.ps1 p -Fetch fetches it\nAt C:\\Program Files\\Brilliance \n"
                          "0.4\\serve.ps1:1850 char:5\n+     throw \"stopped\"\n")
        self.assertEqual(adapter["cause"], "plugin")
        self.assertIn("couldn't find the Looper adapter", adapter["summary"])

    def test_information_lines_never_decide(self):
        self.assertIsNone(explain("I pinned host memory: 12 GiB\nI the model file is not open yet\n"))
        self.assertIsNone(explain(""))
        self.assertIsNone(explain(None))
        self.assertIsNone(explain("E something new went wrong\n"))


class LoadStatusTests(unittest.TestCase):
    def dashboard(self):
        app = Dashboard(SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None, observe=None,
                                        engine_port=18111, upi="missing-upi.exe", port=18110))
        app.process = SimpleNamespace(running=lambda: True)
        app.stage = "starting"
        app.profile_model = "tiny"
        app.launch_started = 0.0
        return app

    def test_refused_connection_while_starting_is_not_an_error(self):
        app = self.dashboard()
        app.read_engine = Mock(side_effect=ValueError("Could not connect to the server at 127.0.0.1:18111."))
        with patch("dashboard.time.monotonic", return_value=42.0):
            status = app.status()
        self.assertEqual(status["stage"], "loading")
        self.assertNotIn("Could not connect", status["message"])
        self.assertEqual(status["load_elapsed"], 42)
        self.assertIsNone(status["cause"])

    def test_refused_connection_after_ready_is_reported(self):
        app = self.dashboard()
        app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": "resident"}]})
        self.assertEqual(app.status()["stage"], "ready")
        app.read_engine = Mock(side_effect=ValueError("Could not connect to the server at 127.0.0.1:18111."))
        status = app.status()
        self.assertEqual(status["stage"], "unavailable")
        self.assertIn("Could not connect", status["message"])

    def test_load_progress_comes_from_the_fleet(self):
        app = self.dashboard()
        fleet = {"models": [{"id": "tiny", "load_progress": {"phase": "reading", "read_bytes": 3 << 30,
                                                             "total_bytes": 12 << 30}}]}
        app.read_engine = Mock(side_effect=lambda path, *_: {"data": [{"id": "tiny", "state": "loading"}]}
                               if path == "/v1/models" else fleet)
        status = app.status()
        self.assertEqual(status["stage"], "loading")
        self.assertEqual(status["load_progress"], {"phase": "reading", "read_bytes": 3 << 30, "total_bytes": 12 << 30})

    def test_load_state_is_checked(self):
        self.assertIsNone(load_state({"phase": "<b>"}))
        self.assertIsNone(load_state("reading"))
        self.assertEqual(load_state({"phase": "reading", "read_bytes": 9, "total_bytes": 4}), {"phase": "reading"})
        self.assertEqual(load_state({"phase": "starting", "read_bytes": True, "total_bytes": 4}), {"phase": "starting"})

    def test_failed_load_names_its_cause(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        launcher = Path(scratch.name) / "launcher.log"
        fallback = ("serve: the Looper adapter of 'qwen4', D:/hf/x/a.safetensors, is not there; "
                    "using C:/models/x/a.safetensors (found by its repository, org/x, in the model folder)")
        launcher.write_text(fallback + "\n", encoding="utf-8")
        log = Path(scratch.name) / "server.log"
        log.write_text("I loading\nE hip: out of memory allocating the KV cache on card 0\n", encoding="utf-8")
        app = self.dashboard()
        app.process = None
        app.stage, app.message, app.logs = "failed", "The server exited. See the server log.", (launcher, log)
        status = app.status()
        self.assertIn(fallback, status["log"])
        self.assertEqual(status["cause"]["cause"], "vram")
        self.assertEqual(status["message"], "The server exited. See the server log.")

    def test_only_current_failed_launch_includes_redacted_follower_errors(self):
        app = self.dashboard()
        app.process, app.stage, app.key = None, "failed", "fixture-key"
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            server = run / "server.log"
            app.logs = (run / "launcher.log", server)
            server.write_text("E process-per-card: rank 2 stopped: out of memory\n", encoding="utf-8")
            (run / "other.rank1.log").write_text("E Windows error 1455", encoding="utf-8")
            self.assertEqual(app.status()["cause"]["cause"], "memory")
            follower = run / "server.rank2.log"
            follower.write_text("I unrelated details\nE load: no 64.00 MiB pinned staging window "
                                "(the load needs 8); free host memory fixture-key\n"
                                "E process-per-card: rank 2 stopped: out of memory\n", encoding="utf-8")
            status = app.status()
            self.assertEqual(status["cause"]["cause"], "staging")
            self.assertIn("server.rank2.log", status["cause"]["line"])
            self.assertNotIn("fixture-key", status["cause"]["line"])
            self.assertIn("[redacted]", status["log"])
            self.assertNotIn("unrelated details", status["log"])
            server.unlink()
            self.assertEqual(app.status()["cause"]["cause"], "staging")
            self.assertEqual(app.recent_logs(app.logs, app.key, app.generation, False), ("", None))
            server.write_text("E CreateFileMapping: Windows error 1455\n", encoding="utf-8")
            self.assertEqual(app.status()["cause"]["cause"], "commit")

    def test_expert_summary_matches_ppc_session_without_exposing_follower_log(self):
        app = self.dashboard()
        app.process, app.stage = None, "idle"
        start = ("I process-per-card: rank {0} of 2 (job j59368-51199312.s1), one card in this process\n"
                 "I[{0}] tiers: rank {0} routed experts: VRAM 20.66 GiB (2821), pinned pool 6.96 GiB (948), "
                 "RAM store 0 B (0 of a 0 B budget), drive 6.82 GiB (967); file tier: 128.00 MiB pinned windows\n")
        report = ("I[1] mover: 29 dispatches, 561 promotions, 447 demotions, 0 prefetches\n"
                  "  file tier: 5580 demand reads (10.12 GiB), each a blocking pread\n"
                  "  expert ram: 0 weights copied from RAM (0.00 GiB) and 5580 relaid from the drive (9.95 GiB)\n"
                  "I private C:/private/Synthetic/model.rad\n")
        with tempfile.TemporaryDirectory() as folder:
            server = Path(folder) / "server.log"
            follower = server.with_name("server.rank1.log")
            app.logs = (server,)
            server.write_text(start.format(0) + "ordinary output\n" * 900, encoding="utf-8")
            follower.write_text(start.format(1) + report, encoding="utf-8")
            self.assertFalse(app.status(include_log=False)["expert_streaming"])
            status = app.status()
            self.assertNotIn("tiers:", status["log"])
            lines = status["expert_streaming"]
            self.assertEqual(len(lines), 4)
            self.assertIn("Rank 1", lines[2])
            self.assertIn("RAM store 0 B (0)", lines[2])
            self.assertIn("0 (0.00 GiB), file reads 5580 (10.12 GiB)", lines[3])
            self.assertNotRegex(str(status), "Synthetic|j59368")
            follower.write_text(start.format(1).replace(".s1", ".s2") + report, encoding="utf-8")
            self.assertEqual(app.status()["expert_streaming"], lines[:2])
            server.write_text("I next launch\n", encoding="utf-8")
            self.assertFalse(app.status()["expert_streaming"])


def fixture_profile(name, repo, file, tp, extra=""):
    return (f"# brilliance-fetch: {repo} {SHA} {file}\n"
            f"models:\n  {name}:\n    model: D:/absent/{file}\n    tp: {tp}\n{extra}")


@unittest.skipUnless(CHROME, "BRILLIANCE_COMPOSER_TEST_CHROME is not set")
class QolBrowserTests(unittest.TestCase):
    """The new-user help at desktop width and 390 px, over a three-profile package on a one-card PC."""

    def test_new_user_help_in_browser(self):
        previous = sys.modules.pop("dashboard", None)
        if previous is not None:
            self.addCleanup(sys.modules.__setitem__, "dashboard", previous)
        else:
            self.addCleanup(sys.modules.pop, "dashboard", None)
        from dashboard import Dashboard as Fresh, Server
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        package = root / "package"
        (package / "profiles").mkdir(parents=True)
        (package / "docs").mkdir()
        for name in ("SERVER", "PERFORMANCE", "REFERENCE", "TROUBLESHOOTING", "AGENT-INSTRUCTIONS", "TERMS-OF-USE"):
            (package / f"docs/{name}.md").write_text(f"# Fixture {name}", encoding="utf-8")
        (package / "README.txt").write_text("# Fixture README\n[Memory](docs/PREVIEW.md)", encoding="utf-8")
        (package / "docs/PREVIEW.md").write_text(
            "[Models](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md#memory)", encoding="utf-8")
        (package / "docs/SUPPORT.md").write_text("## Memory\n[Looper](../docs/LOOP.md)", encoding="utf-8")
        (package / "docs/LOOP.md").write_text("# Fixture Looper", encoding="utf-8")
        (package / "libexec/brilliance").mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "DASHBOARD.md", package / "docs/DASHBOARD.md")
        profiles = {
            "minicpm5-2b-1card": ("openbmb/MiniCPM5-2B-rad", "minicpm5-2b-iq8r.rad", 1, "MiniCPM5-2B", 3.04),
            "qwen4-35b-1card-df2": ("davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2", "qwen4-35b-a3b-iq4r-v4-df2.rad", 1,
                                    "Qwen4-35B-A3B", 39.85),
            "qwen4-35b-1card-mtp": ("davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4", "qwen4-35b-a3b-iq4r-v4.rad", 1, None, None),
            "flashnext-4card": ("keptn/flash-next-rad", "flash-next.rad", 4, "Flash-Next", 120.0),
        }
        for name, (repo, file, tp, _, _) in profiles.items():
            (package / f"profiles/{name}.yaml").write_text(fixture_profile(name, repo, file, tp), encoding="utf-8")
        name = "minicpm5-2b-1card"
        repo, file = profiles[name][:2]
        digest = hashlib.sha256((package / f"profiles/{name}.yaml").read_bytes()).hexdigest()
        run = dict(case="test", date="2026-12-28", build="b" * 40, edition="server", hardware="fixture",
                   profile=name, profile_sha256=digest, mode="profile", provider="radiance", version="2.14.0",
                   reader="llama_fp8", extensions=[], buses=[3], ppc=False, checks=["chat"], limitations=[], result="pass")
        record = dict(name="MiniCPM5-2B", repo=repo, file=file, source="rad", revision=SHA, bytes=None,
                      sha256=None, limitations=[], download_profile=name, runs=[run])
        (package / "libexec/brilliance/verified-models.json").write_text(
            json.dumps(dict(schema=1, models=[record])), encoding="utf-8")
        (package / "libexec/brilliance/recommended.json").write_text(json.dumps({"recommended": [
            {"profile": name, "family": family, "download_gib": size}
            for name, (_, _, _, family, size) in profiles.items() if size]}), encoding="utf-8")
        state = root / "user/dashboard"
        state.mkdir(parents=True)
        # Saved results remain usable in a Desktop package without a benchmark runtime.
        saved = state / "benchmarks" / ("d" * 32)
        saved.mkdir(parents=True)
        for filename, data in {
            "run": dict(created=1700000000, launch=dict(profile=name, buses="3"), phases=["decode"], quick=True),
            "status": dict(phase="done"),
            "summary": dict(combined=dict(decode=42), decode=[], prefill=[], concurrency=[]),
        }.items():
            (saved / f"{filename}.json").write_text(json.dumps(dict(schema=1, **data)), encoding="utf-8")
        (state / "preferences.json").write_text(json.dumps(
            {"schema": 1, "view": "chat", "welcome_hidden": True, "theme": "dark", "model_scan": {}}), encoding="utf-8")
        (package / "bin").mkdir(exist_ok=True)
        (package / "bin/radiance.exe").touch()
        for patcher in (patch("dashboard.WIN", package),
                        patch("desktop_engine.resolve_engine", return_value={
                            "connected": True, "root": str(package), "exe": str(package / "bin/radiance.exe"),
                            "selection": None, "installation": str(package), "source": "packaged",
                            "reason": "", "detail": ""}),
                        patch("dashboard.windows_adapters", return_value=[R9700, IGPU]),
                        patch("dashboard.host_memory", return_value={"total": 64 * GIB, "available": 40 * GIB}),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store"), "XDG_CACHE_HOME": "",
                                                "BRILLIANCE_BETTERBENCH_PYTHON": "", "BRILLIANCE_DASHBOARD_SCHEDULER": "",
                                                "LOCALAPPDATA": str(root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        app = Fresh(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs", observe=None,
                                    engine_port=0, port=1, exe=None, upi=None, model_dir=[]))
        self.addCleanup(app.chat.shutdown)
        sizes = lambda files, _path: {"files": [{**f, "bytes": int(3.04 * GIB)} for f in files],  # noqa: E731
                                      "known_bytes": len(files) * int(3.04 * GIB), "unknown_sources": 0}
        patcher = patch.object(app, "download_sizes", side_effect=sizes)
        patcher.start()
        self.addCleanup(patcher.stop)
        server = Server(0, app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        script = Path(__file__).with_name("dashboard_qol_browser_test.mjs")
        call = subprocess.run(["node", str(script), CHROME, f"http://127.0.0.1:{server.server_port}/",
                               str(root / "browser")], capture_output=True, text=True, encoding="utf-8",
                              timeout=240, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(call.stderr, file=sys.stderr)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        report = json.loads(call.stdout.strip().splitlines()[-1])
        self.assertCountEqual(report["results"], [
            "verified-models", "help-and-folders", "bench-history", "verified-review", "gpu-picker-igpu", "glossary-terms",
            "load-progress", "load-failure-cause", "first-start-note", "still-stopping", "key-refusal-clears",
            "chat-mode-choice", "qol-layout",
        ])
        self.assertEqual(report["launch_calls"], 0)
        self.assertTrue(all(report[f"screenshot_{where}_{width}"] for where in ("chat", "models") for width in (1280, 390)))
        # Nothing was downloaded or started.
        self.assertEqual(app.stage, "idle")
        self.assertFalse((root / "store").exists())


if __name__ == "__main__":
    unittest.main()
