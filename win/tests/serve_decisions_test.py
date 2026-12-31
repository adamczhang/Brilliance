"""Host-only launcher decisions. Synthetic inventory, plugin trees and old headers."""

from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import activation, cards, deprecation, model_plugins, serve, settings
from engine.model_files import ModelEntry


class Decisions(unittest.TestCase):
    def test_resolution_report_uses_final_model_choices_only(self):
        files = Namespace(served=[ModelEntry("one", "chosen.rad", "-Model"),
                                  ModelEntry("two", "store/m.rad", "model folder")],
                          env={"BRILLIANCE_SERVER_API_KEY": "private"})
        route = Namespace(provider="ktq", plugin="ktq_patch")
        self.assertEqual(list(serve.resolution_report(files, route)), [
            "serve: model one = chosen.rad (from -Model)",
            "serve: model two = store/m.rad (from model folder)",
            "serve: provider ktq (model plugin ktq_patch)"])

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=os.getenv("RAD_TEST_TMPDIR") or None)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).absolute()
        self.exe = self.root / "bin/radiance.exe"
        self.yaml = self.root / "fleet.yaml"
        self.stock = self.root / "share/radiance"
        self.ktq = self.root / "share/radiance-ktq"
        self.args = Namespace(profile="test", cpu=False, plugin="", fetch=False, install=False,
                              check=False, whatif=False, switchcheck=False, bus=[], device=[], bound=set())
        self.settings = settings.Settings(self.root / "settings.json")
        self.output = StringIO()
        output = redirect_stdout(self.output)
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        env = patch.dict(os.environ, {"BRILLIANCE_SERVE_TEST_DEVICES": "0:33:1,1:9:0,2:0:0,3:3:0"})
        env.start()
        self.addCleanup(env.stop)
        for name in ("HIP_VISIBLE_DEVICES", "BRILLIANCE_SERVE_HIP_TIMEOUT_S", "BRL_BRT_PRIVATE_IMPL"):
            os.environ.pop(name, None)

    def select(self, lines=()):
        with patch.object(tempfile, "gettempdir", return_value=str(self.root)):
            return cards.select_cards(WIN, self.args, self.exe, self.yaml, list(lines),
                                      self.settings, self.settings.summary)

    def test_mask_precedence_and_saved_bus_zero(self):
        self.settings.data["cards"] = {"1": [0], "order": [3, 9]}
        self.assertEqual(self.select().mask, "2")
        self.assertIn("cards 0 for 1 card (settings.json)", self.settings.summary)
        self.assertEqual(self.select(["    tp: 2"]).mask, "3,1")
        os.environ["HIP_VISIBLE_DEVICES"] = "1,3"
        answer = self.select()
        self.assertEqual(answer.mask, "1,3")
        self.assertIn("PCI bus 9 (0x09), HIP ordinal 0 with the caller's mask", answer.card_lines[1])
        self.args.bus = ["0x03,0000:09:00.0"]
        self.assertEqual(self.select().mask, "3,1")
        self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], "1,3")

    def test_no_unrequested_cpu_or_gpu_probe(self):
        self.assertEqual(self.select().mask, "1,2,3")
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        with self.assertRaisesRegex(RuntimeError, "would see no card"):
            self.select()
        with patch.object(cards, "probe", side_effect=AssertionError("unexpected inventory")):
            self.args.check = True
            self.select()
            self.args.cpu, self.args.check = True, False
            self.assertEqual(self.select().mask, "-1")

    def test_switch_and_estimate_require_unambiguous_discrete_cards(self):
        self.args.check = self.args.switchcheck = True
        self.args.bus = ["9,9"]
        with self.assertRaisesRegex(RuntimeError, "unique discrete"):
            self.select(["    tp: 2"])
        self.args.switchcheck = self.args.check = False
        self.args.bound = {"estimatedir"}
        self.args.bus = ["33"]
        with self.assertRaisesRegex(RuntimeError, "unambiguous discrete"):
            self.select()
        self.args.bus = ["9"]
        os.environ["BRILLIANCE_SERVE_TEST_DEVICES"] = "0:9:0,1:9:0"
        with self.assertRaisesRegex(RuntimeError, "unambiguous discrete"):
            self.select()
        os.environ["BRILLIANCE_SERVE_TEST_DEVICES"] = "0:9:-1"
        with self.assertRaisesRegex(RuntimeError, "Unknown HIP device type"):
            self.select()

    def test_prune_preserves_other_sections_and_reselects_after_drop(self):
        self.args.bus = "3"
        lines = ["models:", "  plain:", "    model: example", "  wide:", "    tp: 2",
                 "    looper-mode: off", "server:", "  port: 8080"]
        reduced = self.select(lines)
        self.assertEqual(reduced.lines[1:], lines[:3] + lines[-2:])
        self.assertEqual(reduced.yaml.read_bytes(), ("\n".join(reduced.lines) + "\n").encode())
        state = activation.prepare(WIN, self.args, self.exe, reduced.lines, "")
        self.assertFalse(state.looper)
        self.assertEqual(self.select(lines + ["groups:"]).yaml, self.yaml)
        self.assertEqual(self.select(lines[:3] + ["    cards: 1"] + lines[3:]).yaml, self.yaml)

    @patch("engine.cards.subprocess.Popen")
    def test_probe_timeout_never_terminates_or_holds_pipes(self, popen):
        os.environ.pop("BRILLIANCE_SERVE_TEST_DEVICES")
        os.environ.update(BRILLIANCE_SERVE_TEST_HIP_PROBE="fake.exe",
                          BRILLIANCE_SERVE_HIP_TIMEOUT_S="3", HIP_VISIBLE_DEVICES="1")
        child = popen.return_value
        child.pid = 567
        child.returncode = None
        child.wait.side_effect = subprocess.TimeoutExpired("fake.exe", 3)
        with self.assertRaisesRegex(RuntimeError, "helper pid 567, left running"):
            self.select()
        for stream in ("stdin", "stdout", "stderr"):
            self.assertEqual(popen.call_args.kwargs[stream], subprocess.DEVNULL)
        self.assertEqual(popen.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"], "1")
        child.wait.side_effect = [subprocess.TimeoutExpired("fake.exe", 3), 0]
        self.args.bound = {"estimatedir"}
        self.args.bus = "9"
        with self.assertRaisesRegex(RuntimeError, "did not answer in time"):
            self.select()
        child.wait.assert_called_with()
        self.assertNotIn("HIP_VISIBLE_DEVICES", popen.call_args.kwargs["env"])
        child.kill.assert_not_called()
        child.terminate.assert_not_called()

    @patch("engine.cards.subprocess.Popen")
    def test_probe_refusal_is_fatal_even_without_bus(self, popen):
        os.environ.pop("BRILLIANCE_SERVE_TEST_DEVICES")
        os.environ["BRILLIANCE_SERVE_TEST_HIP_PROBE"] = "fake.exe"
        popen.return_value.wait.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "refused to start the card probe"):
            self.select()

    def activate(self, lines=(), served=(), inherited=""):
        state = activation.prepare(WIN, self.args, self.exe, lines, inherited)
        self.env, self.sources = {}, {}
        return activation.activate(state, self.args, served, self.env, self.sources)

    def test_split_catalog_ktq_and_stale_dll(self):
        catalog = self.root / "libexec/brilliance/package.tsv"
        catalog.parent.mkdir(parents=True)
        shutil.copyfile(WIN / "cmake/package.tsv", catalog)
        (self.root / "radiance_home").mkdir()
        (self.stock / "kernels").mkdir(parents=True)
        (self.stock / "kernels/libr4d.dll").touch()
        with self.assertRaisesRegex(RuntimeError, r"needs share\\radiance-ktq\\"):
            self.activate(["  kernels: ktqi,libr4d"])
        for name in model_plugins.PROVIDER_DLLS["ktq"]:
            path = self.ktq / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(self.activate().homes, [str(self.stock)])
        self.assertNotIn("RADIANCE_HOME", self.env)
        for kernel in ("ktqi", "libr4d_bailing", "libr4d_heph", "libr4d_nemochonk",
                       "libr4d_hy4flash", "libr4d_museglimmer"):
            with self.subTest(kernel=kernel):
                result = self.activate([f"  kernels: {kernel},libr4d"])
                self.assertEqual(result.homes, [str(self.ktq), str(self.stock)])
                self.assertEqual(self.env, {"RADIANCE_HOME": ";".join(result.homes)})
        (self.ktq / "kernels/unexpected.dll").touch()
        with self.assertRaisesRegex(RuntimeError, "Unexpected plugin"):
            self.activate(["  kernels: ktqi"])
        (self.stock / "kernels/ktqi.dll").touch()
        with self.assertRaisesRegex(RuntimeError, "Stale provider DLL"):
            self.activate()

    def test_combined_home_stays_implicit(self):
        (self.stock / "kernels").mkdir(parents=True)
        (self.stock / "kernels/ktqi.dll").touch()
        self.assertEqual(self.activate(["  kernels: ktqi"]).homes, [str(self.stock)])
        self.assertNotIn("RADIANCE_HOME", self.env)

    def test_resolver_uses_effective_model_and_executable_homes(self):
        model = self.root / "override.rad"
        model.touch()
        self.stock.mkdir(parents=True)
        decision = dict(selected="off", required=False, provider="radiance", choices=[])
        with patch.object(model_plugins, "resolve", return_value=(decision, ["libref"], "")) as resolve:
            entry = ModelEntry("example", str(model), "-Model")
            result = self.activate(["server:"], [entry])
            resolve.assert_called_once_with(model, "server:", WIN, "", homes=[self.stock], preview=False)
            self.assertEqual((result.plugin, result.provider), ("off", "radiance"))
            self.assertEqual(self.env["BRILLIANCE_SERVER_KERNELS"], "libref")

    def test_deprecated_header_and_fleet_override(self):
        path = self.root / "renamed.rad"
        strings = b"\0inkling2\0draft.model_type\0inkling2_dspark\0"
        header = bytearray(232)
        struct.pack_into("<4sIQQ", header, 0, b"RAD1", 2, 232 + len(strings) + 24, 1)
        struct.pack_into("<4Q", header, 56, 232, len(strings), 232 + len(strings), 1)
        row = struct.pack("<QIIQ", strings.index(b"draft."), 2, 0, strings.index(b"inkling2_dspark"))
        path.write_bytes(header + strings + row)
        entry = ModelEntry("old", str(path))
        fleet = [entry, ModelEntry("other", "")]
        deprecation.check_models(fleet)
        self.assertIn("serve: note: the profile's model for 'old'", self.output.getvalue())
        entry.source = "-Model"
        with self.assertRaisesRegex(RuntimeError, "draft.model_type inkling2_dspark"):
            deprecation.check_models(fleet)
        path.write_bytes(header + strings + row[:-1])
        deprecation.check_models([entry])  # Never infer retirement from a truncated table.

    def test_deprecations_are_specific(self):
        advice = deprecation.removed_profile("FLASHNEXT-CODER-GGUF-1CARD.yaml")
        self.assertIn("GGUF Coder", advice)
        self.assertIn("flashnext-1card", advice)
        self.assertIn("separate", advice)
        self.assertIn("deepseek41-4card-wave4", deprecation.removed_profile("deepseek41-tp2x2.psd1"))
        self.assertIn("Profiles removed in 0.4.1", deprecation.removed_profile("QWEN27-8K-PLAIN.yaml"))
        self.assertIsNone(deprecation.removed_profile("qwen27-preview"))
        with self.assertRaisesRegex(RuntimeError, "brilliance-fetch line: .*Inkling 2 Mini"):
            deprecation.check_fetch("StillDeadcode/inkling-2-mini-iq8r")
        deprecation.check_fetch("StillDeadcode/inkling-2-mini-iq4r-v4")
        quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        (self.root / "config.json").write_text(json.dumps({"text_config": {"quantization_config": quant}}))
        with self.assertRaisesRegex(RuntimeError, "block-FP8 checkpoint"):
            deprecation.check_models([ModelEntry("renamed", str(self.root))])


if __name__ == "__main__":
    unittest.main()
