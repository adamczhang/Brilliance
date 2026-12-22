"""Desktop density: profile titles and families over the checkout's own profiles, the pipeline command,
the shorter buttons and scan line, glossary marks beside their fields, and History's model titles and
one-click load. Host only: no GPU, no network, no radiance process (launches are faked in the page)."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
from catalog import Catalog, fallback_title, family_and_variant  # noqa: E402

GIB = 1024 ** 3
CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")
CARDS = [{"bus": b, "name": "AMD Radeon AI PRO R9700", "bytes": int(31.86 * GIB), "integrated": False}
         for b in (3, 6, 9, 32)] + [{"bus": 33, "name": "AMD Radeon(TM) Graphics", "bytes": 2 * GIB, "integrated": True}]


def shipped_profiles():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as user, \
            patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(Path(user) / "store")}):
        return Catalog(WIN, Path(user)).list()["profiles"]


class CatalogFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = shipped_profiles()

    def test_no_profile_shows_its_file_name(self):
        raw = [item["profile"] for item in self.items
               if item["title"] == item["profile"].split("/")[-1] and item["profile"] != "sandbox"]
        self.assertEqual(raw, [])

    def test_family_rows_tell_apart(self):
        # A row shows its label (variant, else "Recommended", else the title) and its GPU count.
        families = defaultdict(list)
        for item in self.items:
            if item.get("family"):
                label = item.get("variant") or ("Recommended" if item.get("recommended") else item["title"])
                families[item["family"]].append((label, item.get("gpus")))
        self.assertGreater(len(families), 10)
        for family, rows in families.items():
            with self.subTest(family=family):
                self.assertEqual([row for row, n in Counter(rows).items() if n > 1], [])

    def test_mistral_family(self):
        rows = {item["profile"]: (item["title"], item.get("variant"))
                for item in self.items if item.get("family") == "Mistral Medium 3.5 128B"}
        self.assertEqual(rows["mistral-medium-35-4card"], ("Mistral Medium 3.5 128B", ""))
        self.assertEqual(rows["mistral-medium-35-4card-eagle"], ("Mistral Medium 3.5 128B", "EAGLE drafter"))
        self.assertEqual(rows["mistral-medium-35-4card-q4ks-eagle"][1], "Q4KS · EAGLE drafter")
        self.assertEqual(rows["mistral-medium-35-4card-vision"][1], "pictures")

    def test_16gb_and_pipeline_variants(self):
        by = {item["profile"]: item for item in self.items}
        self.assertEqual(by["qwen4-35b-1card-16g"]["variant"], "16 GB cards")
        self.assertEqual(by["qwen4-35b-1card-df2"]["variant"], "")
        self.assertEqual(by["experimental/qwen4-35b-pp2tp2"]["variant"], "PP2xTP2 pipeline")

    def test_deepseek_1214_sampling(self):
        for path in (WIN / "profiles").rglob("deepseek41-*.yaml"):
            with self.subTest(profile=path.name):
                lines = path.read_text(encoding="utf-8").splitlines()
                for key, value in (("temp", "1.0"), ("top-p", "0.95"), ("top-k", "20")):
                    self.assertEqual([line for line in lines if line.strip().startswith(key + ":")],
                                     [f"    {key}: {value}"])

    def test_pearcenator_prefill_is_explicit(self):
        by = {item["profile"]: item for item in self.items}
        profiles = Catalog(WIN, WIN / "user").profiles()
        for tp in (2, 4):
            base = ("experimental/" if tp == 2 else "") + f"deepseek41-{tp}card-wave4"
            name = f"experimental/deepseek41-{tp}card-pearcenator"
            item = by[name]
            self.assertFalse(item["recommended"])
            self.assertEqual(item["variant"], "Pearcenator prefill with DSpark")
            self.assertEqual(item["source"], "Experimental")
            for key in ("family", "downloads", "pin_ranks", "gpus", "host_bytes", "host_pool_mib"):
                self.assertEqual(item[key], by[base][key], key)

            def body(key):
                return profiles[key].path.read_text(encoding="utf-8").split("# brilliance-fetch:", 1)[1]

            self.assertEqual(body(name), body(base).replace("kernels: libr4d,", "kernels: pearce_r4d,libr4d,")
                             .replace("expert-profile: ./", "expert-profile: ../"))

    def test_deepseek_1214_experiments(self):
        by = {item["profile"]: item for item in self.items}
        profiles = Catalog(WIN, WIN / "user").profiles()
        heat = WIN / "profiles/ds41-1214-live-expert-profile-43l.json"
        self.assertTrue(heat.is_file(), heat)
        for removed in ("deepseek41-4card", "experimental/deepseek41-4card-heat", "red/deepseek41-4card-b32"):
            self.assertNotIn(removed, profiles)
        for tp, variant, label in ((4, "wave4", ""), (2, "wave4", "Experimental DSpark"),
                                   (4, "pool36", "Experimental 36 GiB host pool"),
                                   (4, "heat36", "36 GiB BF16, drafting off")):
            stock = "deepseek41-4card-heat36" if tp == 4 else "deepseek41-2card"
            built_in = tp == 4 and variant != "pool36"
            name = ("" if built_in else "experimental/") + f"deepseek41-{tp}card-{variant}"
            with self.subTest(profile=name):
                item = by[name]
                draft44 = tp == 4 and variant == "wave4"
                self.assertEqual(item["recommended"], draft44)
                self.assertEqual((item["source"], item["gpus"]), ("Built-in" if built_in else "Experimental", tp))
                self.assertEqual(item["variant"], label)
                if tp == 4:
                    self.assertIn("90 GiB" if draft44 else "98 GiB", item["profile_warning"])
                    self.assertEqual(item["host_pool_mib"], 45056 if draft44 else 36864)
                self.assertEqual(item["host_bytes"], by[stock]["host_bytes"] - (8 if draft44 else 0) * GIB)
                for key in ("family", "downloads", "pin_ranks"):
                    self.assertEqual(item[key], by[stock][key], key)

                # Keep the entire stock configuration except for the declared experiment.
                def settings(profile):
                    return [line for line in profile.splitlines() if line.strip() and not line.lstrip().startswith("#")]

                expected = settings(profiles[stock].path.read_text(encoding="utf-8"))
                if tp == 4:
                    expected.remove("    expert-profile: ./" + heat.name)
                if variant != "pool36":
                    expected.append("    expert-profile: " + ("./" if built_in else "../") + heat.name)
                if variant == "wave4":
                    expected[expected.index("  kernels: libr4d,libref")] = "  kernels: libr4d,spechub,libref"
                    expected.remove("    kv-cache-dtype: bf16")
                    expected.remove("    num-speculative-tokens: 0")
                    expected.extend(["    kv-cache-dtype: fp8", "    num-speculative-tokens: 5",
                                     "    draft-coupling: on", "    draft-depth: fixed",
                                     "    draft-verify: traversal", "    checkpoint-draft-window: true",
                                     "    draft-hybrid: off    # Radiance 2.12.0 turns it on by default; "
                                     "these proofs ran without it"])
                    if tp == 4:
                        expected[expected.index("    host-pool-mib: 36864")] = "    host-pool-mib: 45056"
                        expected[expected.index("    expert-ram-mib: 24576")] = "    expert-ram-mib: 8192"
                        expected.append("    expert-pin-top: 0.0245")
                profile = profiles[name]
                source = profile.path.read_text(encoding="utf-8")
                self.assertCountEqual(settings(source), expected)
                # Desktop relocates the YAML for a fetch or a context override.
                tuned = profile.tuned(source, 8192, None)
                if variant == "pool36":
                    self.assertNotIn("expert-profile:", tuned)
                    continue
                self.assertIn("    expert-profile: " + json.dumps(heat.resolve().as_posix(), ensure_ascii=False),
                              tuned.splitlines())

    def test_fallback_title_strips_name_words(self):
        titles = {"big-4card": "Big Model 100B"}
        self.assertEqual(fallback_title("big-4card-eagle", titles), "Big Model 100B")
        self.assertIsNone(fallback_title("other-1card", titles))

    def test_family_and_variant_on_a_small_set(self):
        entries = [{"profile": "big-4card", "title": "Big", "recommended": True},
                   {"profile": "big-4card-eagle", "title": "Big", "recommended": False},
                   {"profile": "big-4card-16g", "title": "Big, 16 GB cards", "recommended": True}]
        family_and_variant(entries, {"big-4card": {"family": "Big"}, "big-4card-16g": {"family": "Big, 16 GB cards"}})
        self.assertEqual([(e["family"], e["variant"]) for e in entries],
                         [("Big", ""), ("Big", "EAGLE drafter"), ("Big", "16 GB cards")])


@unittest.skipUnless(CHROME, "BRILLIANCE_COMPOSER_TEST_CHROME is not set")
class DensityBrowserTests(unittest.TestCase):
    """The checkout's own catalog on a four-card PC, at desktop width and 390 px."""

    def test_density_in_browser(self):
        previous = sys.modules.pop("dashboard", None)
        if previous is not None:
            self.addCleanup(sys.modules.__setitem__, "dashboard", previous)
        else:
            self.addCleanup(sys.modules.pop, "dashboard", None)
        from dashboard import Dashboard, Server
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        state = root / "user/dashboard"
        state.mkdir(parents=True)
        (state / "preferences.json").write_text(json.dumps(
            {"schema": 1, "view": "models", "welcome_hidden": True, "theme": "dark", "model_scan": {}}), encoding="utf-8")
        for patcher in (patch("dashboard.windows_adapters", return_value=CARDS),
                        patch("dashboard.host_memory", return_value={"total": 192 * GIB, "available": 150 * GIB}),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store"), "XDG_CACHE_HOME": "",
                                                "LOCALAPPDATA": str(root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs", observe=None,
                                        engine_port=0, port=1, exe=None, goose=None, model_dir=[]))
        self.addCleanup(app.chat.shutdown)
        server = Server(0, app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        script = Path(__file__).with_name("dashboard_density_browser_test.mjs")
        call = subprocess.run(["node", str(script), CHROME, f"http://127.0.0.1:{server.server_port}/",
                               str(root / "browser")], capture_output=True, text=True, encoding="utf-8",
                              timeout=240, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(call.stderr, file=sys.stderr)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        report = json.loads(call.stdout.strip().splitlines()[-1])
        self.assertIn("local-preset", report["results"])
        self.assertIn("benchmark-patches", report["results"])
        self.assertIn("reload", report["results"])
        self.assertIn("shared-selection", report["results"])
        self.assertEqual(len(report["results"]), 11, report)
        # Nothing was downloaded or started by the server.
        self.assertEqual(app.stage, "idle")
        self.assertFalse((root / "store").exists())


if __name__ == "__main__":
    unittest.main()
