"""Profile labels, installed files, load controls and shared BetterBench settings.
Host only. The browser fakes launches and benchmarks."""
import json
import os
import re
import shutil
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
from catalog import (FETCH, Catalog, Profile, canonical_profile, fallback_title, family_and_variant,
                     versioned_local_dir)  # noqa: E402
from engine.model_files import fetch_dest  # noqa: E402

GIB = 1024 ** 3
CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")


def isolated_profile_info(path, root):
    """Read a built-in profile with its configured path redirected into a temporary store."""
    source = path.read_text(encoding="utf-8-sig").replace("D:/models/hf/", root.as_posix() + "/hf/")
    return Profile(path, "Muse Glimmer 1.5 30B", "Built-in", 26.68).info([root], WIN, source=source)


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

    def test_single_builtin_catalog(self):
        builtins = {item["profile"]: item for item in self.items if item["source"] == "Built-in"}
        self.assertFalse(any("/" in name for name in builtins))
        self.assertFalse(builtins["minicpm5-2b-1card"]["recommended"])
        self.assertEqual({name for name, item in builtins.items()
                          if name.startswith("nemochonk-nano-") and item["recommended"]},
                         {"nemochonk-nano-iq2r-xl-df2-1card", "nemochonk-nano-ktq-next-m382-2card"})
        self.assertFalse(builtins["nemochonk-nano-2card"]["recommended"])
        for name in ("hy41-ktq-2card", "hy41-4card", "hy41-ktq-4card", "hy41-iqr-4card"):
            self.assertEqual(builtins[name]["recommended"], name in {"hy41-ktq-2card", "hy41-iqr-4card"})
            self.assertEqual(builtins[name]["family"], "Hy4.1 Flash")
        self.assertEqual(canonical_profile("experimental/nemochonk-flash-pruned-4card"), "nemochonk-flash-pruned-4card")
        self.assertEqual(canonical_profile("experimental/hy4-2card-m300-batch2048"), "hy4-2card-m300-batch2048-legacy")
        self.assertEqual(canonical_profile("custom/other"), "custom/other")

    def test_builtin_providers_and_extension_roles(self):
        rows = {item["profile"]: item for item in self.items if item["source"] == "Built-in"}
        self.assertEqual({item.get("provider") for item in rows.values()}, {"radiance", "ktq"})
        self.assertNotIn("flashnext-coder-gguf-1card", rows)
        self.assertEqual(rows["hy41-ktq-2card"]["provider"], "ktq")
        self.assertEqual(rows["minicpm5-2b-1card"]["provider"], "radiance")
        self.assertEqual(rows["qwen4-35b-1card-df2"]["optional_extensions"], ["qwen4"])
        self.assertIn("looper", rows["flashnext-2card-looper"]["required_extensions"])
        self.assertFalse(any("gguf-coder" in row["experimental_modes"] for row in rows.values()))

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

    def test_stream_companions_keep_their_source_family_and_model(self):
        by = {item["profile"]: item for item in self.items}
        for path in (WIN / "profiles").rglob("*-stream.yaml"):
            name = path.relative_to(WIN / "profiles").with_suffix("").as_posix()
            with self.subTest(profile=name):
                stream = by[name]
                base = by[name.removesuffix("-stream")]
                self.assertEqual(stream["stream_base"], base["profile"])
                self.assertFalse(stream["recommended"])
                for key in ("source", "family", "title", "gpus", "downloads"):
                    self.assertEqual(stream[key], base[key], key)
                self.assertEqual(stream["entries"][0]["configured"], base["entries"][0]["configured"])
                self.assertEqual(stream["variant"], " · ".join(filter(None, (
                    base["variant"], "Optional expert streaming"))))

    def test_mistral_family(self):
        rows = {item["profile"]: (item["title"], item.get("variant"))
                for item in self.items if item.get("family") == "Mistral Medium 3.5 128B"}
        self.assertEqual(rows["mistral-medium-35-4card"], ("Mistral Medium 3.5 128B", ""))
        self.assertEqual(rows["mistral-medium-35-4card-eagle"], ("Mistral Medium 3.5 128B", "EAGLE drafter"))
        self.assertEqual(rows["mistral-medium-35-4card-q4ks-eagle"][1], "Q4KS · EAGLE drafter")
        self.assertEqual(rows["mistral-medium-35-4card-vision"][1], "pictures")

    def test_glimmer_m595_recommended_and_m555_still_available(self):
        rows = {item["profile"]: item for item in self.items if item["family"] == "Muse Glimmer 1.5 30B"}
        base = "muse-glimmer-1.5-30b-ktq"
        self.assertEqual({name for name, row in rows.items() if row["recommended"]},
                         {base + "-1card-m595", base + "-2card-m595"})
        self.assertEqual(rows[base + "-1card"]["variant"], "KTQ · M500")
        self.assertEqual(rows[base + "-2card"]["variant"], "KTQ · H650")
        item = rows[base + "-2card-m555"]
        self.assertEqual((item["variant"], item["gpus"], item["download_gib"]),
                         ("KTQ · M555", 2, 25.58))
        model, = item["entries"]
        self.assertEqual(model["id"], "muse-glimmer-1.5")
        download, = item["downloads"]
        self.assertEqual((download["repo"], download["revision"], download["file"]),
                         ("keptn/muse-glimmer-1.5-30b-ktq", "16fc920c6f5c94c0a53bae26ee6de13d23841b5d",
                          "muse-glimmer-1.5-30b-ktq-v1-m555-dflash2.rad"))
        self.assertTrue(model["configured"].endswith("/" + download["file"]))

    def test_glimmer_qad_is_a_separate_one_card_choice(self):
        rows = {item["profile"]: item for item in self.items if item["family"] == "Muse Glimmer 1.5 30B"}
        stem = "muse-glimmer-1.5-30b-qad-iq4r-1card"
        item = rows[stem]
        self.assertEqual((item["variant"], item["provider"], item["gpus"], item["download_gib"]),
                         ("QAD · IQ4R", "radiance", 1, 18.97))
        entry, = item["entries"]
        download, = item["downloads"]
        self.assertEqual(entry["id"], "muse-glimmer-1.5")
        self.assertEqual(entry["defaults"], {"tp": "1", "max-model-len": "32768", "max-num-seqs": "1"})
        self.assertEqual(entry["configured"], f"D:/models/hf/{download['repo']}/{download['file']}")

    def test_glimmer_m595_shared_download(self):
        rows = {item["profile"]: item for item in self.items if item["family"] == "Muse Glimmer 1.5 30B"}
        for cards in (1, 2):
            item = rows[f"muse-glimmer-1.5-30b-ktq-{cards}card-m595"]
            self.assertEqual((item["gpus"], item["download_gib"], item["variant"]), (cards, 26.68, ""))
            entry, = item["entries"]
            download, = item["downloads"]
            self.assertEqual(entry["id"], "muse-glimmer-1.5")
            self.assertEqual((download["repo"], download["revision"], download["file"]),
                             ("ktquant/muse-glimmer-1.5-30b-ktq", "a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4",
                              "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"))
            self.assertTrue(entry["configured"].endswith("/" + download["file"]))

    def test_glimmer_m595_v23_additional_production_profiles(self):
        rows = {item["profile"]: item for item in self.items}
        repo = "ktquant/muse-glimmer-1.5-30b-ktq"
        rev = "e2166990a64c2cd77a291304dcf4b59078b74210"
        remote = "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"
        for card in (1, 2):
            old = f"muse-glimmer-1.5-30b-ktq-{card}card-m595"
            new = f"{old}-v23"
            self.assertIn(old, rows)
            self.assertIn(new, rows)
            prev, item = rows[old], rows[new]
            # v2.2 stays recommended; v2.3 is an additional, non-recommended choice.
            self.assertTrue(prev["recommended"])
            self.assertFalse(item["recommended"])
            self.assertEqual((item["family"], item["title"]), ("Muse Glimmer 1.5 30B", "Muse Glimmer 1.5 30B"))
            self.assertEqual((prev["variant"], item["variant"]), ("", "KTQ · M595 v2.3"))
            self.assertEqual(item["gpus"], card)
            self.assertEqual((prev["download_gib"], item["download_gib"]), (26.68, 26.68))
            download, = item["downloads"]
            self.assertEqual(download["kind"], "model")
            self.assertEqual((download["repo"], download["revision"], download["file"]), (repo, rev, remote))
            self.assertEqual(download["url"], f"https://huggingface.co/{repo}/tree/{rev}")
            configured = item["entries"][0]["configured"].replace("\\", "/")
            self.assertTrue(configured.endswith("/v2.3/" + remote), configured)
            self.assertEqual(versioned_local_dir(download), "v2.3")
            self.assertEqual(prev["entries"][0]["defaults"], item["entries"][0]["defaults"])
            # Production settings only: the v2.3 YAML differs from v2.2 solely in the
            # release header, fetch identity and nested model path (no scratch limits).
            def settings(name):
                text = (WIN / "profiles" / f"{name}.yaml").read_text(encoding="utf-8-sig")
                return [line for line in text.splitlines()
                        if line.startswith("    ") and not line.strip().startswith("model:")]
            self.assertEqual(settings(new), settings(old))
            text = (WIN / "profiles" / f"{new}.yaml").read_text(encoding="utf-8-sig")
            self.assertIn("Requires radiance-ktq r0.7.9 minimum", text)
            self.assertIn("28,646,641,664 bytes", text)
            self.assertIn("SHA-256 a074ffba77df6706760271af22e193e408ae12b71141e629cb095c979df83270", text)
            for limit in ("max-num-seqs: 8", "max-model-len: 1048576", "prefix-cache-mib: 4096",
                          "checkpoint-slots: 32", "default-max-tokens: 16384"):
                self.assertIn("    " + limit, text)

    def test_glimmer_m595_same_filename_different_paths(self):
        rows = {item["profile"]: item for item in self.items}
        name = "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"
        old = rows["muse-glimmer-1.5-30b-ktq-2card-m595"]
        new = rows["muse-glimmer-1.5-30b-ktq-2card-m595-v23"]
        # The remote file is bare at both revisions; only the local v2.3 folder isolates the releases.
        self.assertEqual(old["downloads"][0]["file"], name)
        self.assertEqual(new["downloads"][0]["file"], name)
        self.assertNotEqual(old["downloads"][0]["revision"], new["downloads"][0]["revision"])
        self.assertIsNone(versioned_local_dir(old["downloads"][0]))
        self.assertEqual(versioned_local_dir(new["downloads"][0]), "v2.3")
        self.assertIsNone(versioned_local_dir({**new["downloads"][0], "revision": old["downloads"][0]["revision"]}))
        self.assertIsNone(versioned_local_dir({**new["downloads"][0], "repo": "other/repo"}))
        self.assertIsNone(versioned_local_dir({**new["downloads"][0], "file": "other.rad"}))
        self.assertTrue(old["entries"][0]["configured"].endswith("/" + name))
        self.assertTrue(new["entries"][0]["configured"].endswith("/v2.3/" + name))
        self.assertNotEqual(old["entries"][0]["configured"], new["entries"][0]["configured"])
        # With both releases on disk, each profile finds its own file (and byte count).
        # Tiny fixtures plus a selective stat override: never allocate 26 GiB test files.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as user:
            root = Path(user) / "store"
            folder = root / "ktquant" / "muse-glimmer-1.5-30b-ktq"
            (folder / "v2.3").mkdir(parents=True)
            (folder / name).write_bytes(b"v22")
            (folder / "v2.3" / name).write_bytes(b"v23")
            sizes = {str(folder / name).casefold(): 28646588416,
                     str(folder / "v2.3" / name).casefold(): 28646641664}
            real_stat = Path.stat

            class StubStat:
                def __init__(self, real, size):
                    self._real = real
                    self.st_size = size

                def __getattr__(self, key):
                    return getattr(self._real, key)

            def stat(self, *args, **kwargs):
                result = real_stat(self, *args, **kwargs)
                size = sizes.get(str(self).casefold())
                return StubStat(result, size) if size is not None else result

            with patch.object(Path, "stat", stat):
                for card in (1, 2):
                    for suffix, expected, size in (("", folder / name, 28646588416),
                                                   ("-v23", folder / "v2.3" / name, 28646641664)):
                        filename = f"muse-glimmer-1.5-30b-ktq-{card}card-m595{suffix}.yaml"
                        info = isolated_profile_info(WIN / "profiles" / filename, root)
                        entry = info["entries"][0]
                        self.assertEqual(Path(entry["detected"]), expected, filename)
                        self.assertEqual(entry["detected_bytes"], size, filename)
                        self.assertEqual(info["download_gib"], 26.68, filename)

    def test_glimmer_m595_v23_does_not_match_loose_v22_file(self):
        name = "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as user:
            root = Path(user) / "store"
            repo_folder = root / "ktquant" / "muse-glimmer-1.5-30b-ktq"
            repo_folder.mkdir(parents=True)
            (root / name).write_bytes(b"v22")
            (repo_folder / name).write_bytes(b"v22")
            for card in (1, 2):
                v23 = isolated_profile_info(
                    WIN / "profiles" / f"muse-glimmer-1.5-30b-ktq-{card}card-m595-v23.yaml", root)
                self.assertIsNone(v23["entries"][0]["detected"])
                v22 = isolated_profile_info(
                    WIN / "profiles" / f"muse-glimmer-1.5-30b-ktq-{card}card-m595.yaml", root)
                self.assertEqual(Path(v22["entries"][0]["detected"]), repo_folder / name)

    def test_fetch_v23_remote_and_cli_mapping(self):
        line = ("# brilliance-fetch: ktquant/muse-glimmer-1.5-30b-ktq "
                "e2166990a64c2cd77a291304dcf4b59078b74210 "
                "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad")
        match = FETCH.fullmatch(line)
        self.assertIsNotNone(match)
        self.assertEqual((match.group(2), match.group(3), match.group(4), match.group(5)),
                         ("ktquant/muse-glimmer-1.5-30b-ktq", "e2166990a64c2cd77a291304dcf4b59078b74210",
                          "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad", None))
        # Use the launcher's strict, offline lookup in a schema-1 package. The two
        # revisions have the same remote filename and must never overwrite one another.
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            catalog = root / "libexec/brilliance/model-catalog.json"
            components = root / "engine/components.py"
            catalog.parent.mkdir(parents=True)
            components.parent.mkdir()
            shutil.copyfile(WIN / "libexec/model-catalog.json", catalog)
            shutil.copyfile(WIN / "engine/components.py", components)
            repo, revision, name = match.group(2, 3, 4)

            def lookup(rev=revision):
                return fetch_dest(root, root / "store", repo, rev, name, strict=True)

            v23 = lookup()
            v22 = lookup("a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4")
            self.assertEqual(v23.catalog["local_dir"], "v2.3")
            self.assertEqual(v23.catalog["bytes"], 28646641664)
            self.assertEqual(v23.catalog["sha256"],
                             "a074ffba77df6706760271af22e193e408ae12b71141e629cb095c979df83270")
            self.assertEqual(v23.catalog["min_ktq"], "r0.7.9")
            self.assertEqual(v22.dest, root / "store" / repo)
            self.assertEqual(v23.dest, v22.dest / "v2.3")
            self.assertEqual(v23.path, v23.dest / name)
            self.assertNotEqual(v22.path, v23.path)
            catalog.write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "catalog is missing or invalid"):
                lookup()
            catalog.unlink()
            with self.assertRaisesRegex(ValueError, "catalog is missing or invalid"):
                lookup()
            components.unlink()
            self.assertEqual(lookup().dest, v23.dest)  # legacy packages use bundled metadata

    def test_pruned_flash_and_deepseek_v2(self):
        by = {row["profile"]: row for row in self.items}
        self.assertEqual(by["nemochonk-flash-pruned-iq3r-gptq-4card"]["variant"], "Pruned IQ3R GPTQ")
        self.assertIn("102 GiB", by["nemochonk-flash-pruned-iq3r-gptq-4card"]["profile_warning"])
        for profile, size in (("nemochonk-flash-pruned-4card", 160.46),
                              ("deepseek41-4card-pearcenator-v2", 236.20)):
            with self.subTest(profile=profile):
                row = by[profile]
                self.assertEqual((row["gpus"], row["pin_ranks"], row["download_gib"]), (4, 4, size))
                self.assertTrue(row["recommended"])
                self.assertTrue(row["entries"][0]["configured"].endswith("/" + row["downloads"][0]["file"]))
                self.assertIn("78 GiB" if profile.startswith("deepseek") else "100 GiB", row["profile_warning"])

    def test_16gb_and_pipeline_variants(self):
        by = {item["profile"]: item for item in self.items}
        self.assertEqual(by["qwen4-35b-1card-16g"]["variant"], "16 GB cards")
        alternate = by["qwen4-35b-1card-16g-brad"]
        self.assertEqual(alternate["variant"], "16 GB cards · 15 GiB GPU budget")
        self.assertFalse(alternate["recommended"])
        self.assertEqual(alternate["downloads"], by["qwen4-35b-1card-16g"]["downloads"])
        self.assertEqual(by["qwen4-35b-1card-df2"]["variant"], "")
        self.assertEqual(by["qwen4-35b-pp2tp2"]["variant"], "PP2xTP2 pipeline")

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
            base = f"deepseek41-{tp}card-wave4"
            name = f"deepseek41-{tp}card-pearcenator"
            item = by[name]
            self.assertFalse(item["recommended"])
            self.assertEqual(item["variant"], "Pearcenator prefill with DSpark")
            self.assertEqual(item["source"], "Built-in")
            for key in ("family", "downloads", "pin_ranks", "gpus", "host_bytes", "host_pool_mib"):
                self.assertEqual(item[key], by[base][key], key)

            def body(key):
                return profiles[key].path.read_text(encoding="utf-8").split("# brilliance-fetch:", 1)[1]

            self.assertEqual(body(name), body(base).replace("kernels: libr4d,", "kernels: pearce_r4d,libr4d,"))

    def test_deepseek_1214_profiles(self):
        by = {item["profile"]: item for item in self.items}
        profiles = Catalog(WIN, WIN / "user").profiles()
        heat = WIN / "profiles/ds41-1214-live-expert-profile-43l.json"
        self.assertTrue(heat.is_file(), heat)
        for removed in ("deepseek41-4card", "deepseek41-4card-heat", "red/deepseek41-4card-b32"):
            self.assertNotIn(removed, profiles)
        for tp, variant, label in ((4, "wave4", "Wave 4 DSpark"), (2, "wave4", "Wave 4 DSpark"),
                                   (4, "pool36", "42 GiB BF16, no recording"),
                                   (4, "heat36", "42 GiB BF16, recorded experts")):
            stock = "deepseek41-4card-heat36" if tp == 4 else "deepseek41-2card"
            name = f"deepseek41-{tp}card-{variant}"
            with self.subTest(profile=name):
                item = by[name]
                draft52 = tp == 4 and variant == "wave4"
                self.assertFalse(item["recommended"])
                self.assertEqual((item["source"], item["gpus"]), ("Built-in", tp))
                self.assertEqual(item["variant"], label)
                if tp == 4:
                    self.assertIn("90 GiB" if draft52 else "80 GiB", item["profile_warning"])
                    self.assertEqual(item["host_pool_mib"], 53248 if draft52 else 43008)
                self.assertEqual(item["host_bytes"], by[stock]["host_bytes"] + (10 if draft52 else 0) * GIB)
                for key in ("family", "downloads", "pin_ranks"):
                    self.assertEqual(item[key], by[stock][key], key)

                # Check the complete settings, allowing only the documented differences.
                def settings(profile):
                    return [line for line in profile.splitlines() if line.strip() and not line.lstrip().startswith("#")]

                expected = settings(profiles[stock].path.read_text(encoding="utf-8"))
                if tp == 4:
                    expected.remove("    expert-profile: ./" + heat.name)
                if variant != "pool36":
                    expected.append("    expert-profile: " + "./" + heat.name)
                if variant == "wave4":
                    kernels = "  kernels: libr4d," + ("libavx," if tp == 4 else "") + "libref"
                    expected[expected.index(kernels)] = kernels.replace("libr4d,", "libr4d,spechub,")
                    expected.remove("    kv-cache-dtype: bf16")
                    expected.remove("    num-speculative-tokens: 0")
                    expected.extend(["    kv-cache-dtype: fp8", "    num-speculative-tokens: 5",
                                     "    draft-coupling: on", "    draft-depth: fixed",
                                     "    draft-verify: traversal", "    checkpoint-draft-window: true",
                                     "    draft-hybrid: off    # Radiance 2.12.0 turns it on by default; "
                                     "these proofs ran without it"])
                    if tp == 4:
                        expected[expected.index("    host-pool-mib: 43008")] = "    host-pool-mib: 53248"
                        expected.append("    draft-expert-placement: vram")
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

    def test_local_vendor_titles_use_the_same_hy41_family(self):
        entries = [{"profile": "hy41-iqr-4card", "title": "Hy4.1 Flash", "recommended": True},
                   {"profile": "red/hy41-iqr-4card-b32", "title": "Pearcenator IQR", "recommended": False},
                   {"profile": "red/hy41-ktq-4card-b32", "title": "Dyluhn KTQ", "recommended": False}]
        family_and_variant(entries, {"hy41-iqr-4card": {"family": "Hy4.1 Flash"}})
        self.assertEqual({e["family"] for e in entries}, {"Hy4.1 Flash"})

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
                                        engine_port=0, port=1, exe=None, upi=None, model_dir=[]))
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
        self.assertCountEqual(report["results"], [
            "installed-files", "short-buttons", "model-providers", "benchmark-patches",
            "scan-line", "glossary-inline", "local-preset", "expert-settings", "reload", "shared-selection",
            "visual-polish",
        ])
        # Nothing was downloaded or started by the server.
        self.assertEqual(app.stage, "idle")
        self.assertFalse((root / "store").exists())


if __name__ == "__main__":
    unittest.main()
