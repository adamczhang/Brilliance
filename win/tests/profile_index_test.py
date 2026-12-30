"""Shipped profile identities, capabilities and legacy storage contracts."""
from pathlib import Path
import sys
import unittest

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import model_files, profile_index


class Presets(unittest.TestCase):
    def test_complete_unambiguous_index(self):
        stems = {path.stem for path in (WIN / "profiles").glob("*.yaml")}
        self.assertEqual(stems, profile_index.preset_ids())
        self.assertFalse(stems.intersection(model_files.RENAMED))
        keys, options = set(), set()
        for stem in sorted(stems):
            with self.subTest(stem=stem):
                item = profile_index.describe(stem)
                key = item["canonical"]
                self.assertRegex(key, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                self.assertNotIn(key, keys)
                self.assertNotIn(key, model_files.RENAMED)
                keys.add(key)
                self.assertEqual(model_files.canonical_profile(key.upper()), stem)
                self.assertEqual(model_files.canonical_profile(stem), stem)
                self.assertEqual(profile_index.describe(key), item)
                self.assertEqual(profile_index.resolve("my/" + key), "my/" + key)
                option = item["family"], item["offload"], item["cache"]
                self.assertNotIn(option, options)
                options.add(option)
                self.assertEqual(key, "-".join(filter(None, option)))
                if stem != "sandbox":
                    self.assertRegex(item["hardware"], r"^[124]x(?:16|32)g$")
                    self.assertIn("-" + item["quant"].lower() + "-" + item["hardware"], key)
        for old, new in model_files.RENAMED.items():
            self.assertIn(new, stems)
            self.assertEqual(model_files.canonical_profile(old), new)
        self.assertIsNone(profile_index.describe("my-custom-profile"))

    def test_original_pairs(self):
        pairs = [key for key in profile_index.preset_ids() if key.endswith("-stream")]
        self.assertEqual(len(pairs), 40)
        for key in pairs:
            original = profile_index.describe(key.removesuffix("-stream"))
            stream = profile_index.describe(key)
            for field in ("family", "context", "slots", "cache"):
                self.assertEqual(original[field], stream[field], (key, field))
            self.assertEqual((original["offload"], stream["offload"]), ("pinned", "stream"))
            self.assertGreater(stream["store_mib"], 0)
            self.assertTrue(stream["opt_in"])
            self.assertFalse(original["opt_in"])
        for suffix in ("", "-ppc", "-ppc-decode-mtp"):
            self.assertEqual(profile_index.describe("glm53-flash-4card" + suffix)["cache"], "fixed")
        for stem in ("qwen27-preview", "minicpm5-2b-1card", "sandbox"):
            self.assertIsNone(profile_index.describe(stem)["offload"])

    def test_small_card_choices(self):
        for cap in (14, 15):
            base = "qwen4-35b-1card-16g" + ("-brad" if cap == 15 else "")
            for mode in ("", "-stream", "-disk", "-pinned-fixed", "-stream-fixed", "-disk-fixed"):
                item = profile_index.describe(base + mode)
                self.assertEqual(item["hardware"], "1x16g")
                self.assertEqual(item["opt_in"], bool(mode))
                self.assertEqual((item["context"], item["slots"]), (65536, 2))
                self.assertEqual(item["budget_mib"], cap * 1024)
                self.assertEqual(item["cache"], "fixed" if mode.endswith("-fixed") else "dynamic")
                if cap == 15:
                    self.assertEqual(item["credit"], "jazzatar")
                    self.assertIn("-df2-cap15g-", item["canonical"])

    def test_reject_policy_or_layout_drift(self):
        key = "qwen4-35b-1card-16g-disk"
        text = (WIN / "profiles" / (key + ".yaml")).read_text(encoding="utf-8")
        for old, new in (("tp: 1", "tp: 2"), ("expert-ram-mib: 0", "expert-ram-mib: 16"),
                         ("deterministic: false", "deterministic: true"),
                         ("weights-file-relayout: true", "weights-file-relayout: false"),
                         ("weights-disk-tier: true", "weights-disk-tier: false")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                profile_index.describe_yaml(key, text.replace(old, new))


if __name__ == "__main__":
    unittest.main()
