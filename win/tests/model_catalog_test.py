"""Tests for the stage 3 model catalog source and generator (stdlib only, no Desktop imports)."""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
TOOL = WIN / "tools" / "model_catalog.py"
SOURCE = WIN / "libexec" / "model-catalog.json"
PROFILES = WIN / "profiles"

_spec = importlib.util.spec_from_file_location("model_catalog", TOOL)
model_catalog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model_catalog)

KNOWN_REVISIONS = {
    "1007820b4a4b2842905cf66fb5945b253cb47e2b",
    "258e3772e50d3a79adf72911777bf7d88489b4ef",
    "55a158458c48806f745b01dc5112ec418991bf88",
    "63284199ed6e50766f19020ba6730072c9f84607",
    "7e0ab045480837be892988ef5bc6808ded0737e3",
    "b2cc2604d3030ede81749d50f21e8d001f5c7340",
    "c35045ed934d625d2cd12712ba92fff1dea16952",
    "bf2c21ea870f4a6e978609d59a2ce56e47d50bdc",
    "33ce285c5efb83f2dd819afb6ad4d589d76ae9ff",
    "3a006e789ba65bf03668cd455ec4e477ed02da71",
    "bbfe74f8c95c39353072cc727fd380566df14641",
    "40b413d454d254c9ee8747bb3e6ec3e3d74af52f",
    "56f4a30001c89cef3c8cda023dea960d8818c090",
    "e1eca628d2c9b855d82e0e402a0f1e2d1c54f49e",
    "472a709314553e215275d34685f6848e42a4b6e3",
    "11bc838b60d36f8c5e60165e7e9f05cba9570017",
    "6e0e1ad31e24051eb59482c971890188511fae0e",
    "16fc920c6f5c94c0a53bae26ee6de13d23841b5d",
    "a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4",
    "e2166990a64c2cd77a291304dcf4b59078b74210",
    "a9a26d7b790a1c94ff9f315a5e392419c22c1d29",
    "50f2f4ff3e0e54f6613e276d434c31243bd34371",
    "65e6540f35e0cd196385f21a917ae71ea6d92256",
    "9974d467bb246b76f7f2783e1abf1f70a88e7268",
    "68675b76221ad90de109982d763fd0b489ea6e60",
}
VARIANT_KEYS = {
    "eagle", "mtp", "df2", "dflash2", "dfly", "dspark", "vision", "16g", "brad",
    "b32", "ppc", "decode", "oneproc", "looper", "ktq", "pp2tp2", "fixed", "hc",
    "wave4", "pearcenator", "pool36", "heat36", "cascade", "nodraft", "preview",
    "m555", "m595", "v23", "iqr", "qad",
}
FETCH_RE = re.compile(
    r"^\s*#\s*brilliance-fetch(?:-(?:draft|sidecar|template|adapter))?\s*:\s*(\S+)\s+(\S+)(?:\s+(\S+))?"
)
RECOMMENDED = {
    "first_test": {"family": "MiniCPM5-2B", "profile": "minicpm5-2b-1card", "download_gib": 3.04},
    "recommended": [{"family": "Muse Glimmer", "profile": "muse-glimmer-1.5-30b-ktq-1card-m595-v23",
                     "tp": 1, "download_gib": 26.68}],
    "suggested": {"1": "qwen4-35b-1card-df2"},
}


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run(*args):
    return subprocess.run([sys.executable, "-I", "-B", str(TOOL), *map(str, args)],
                          capture_output=True, text=True)


class ExpertVariantTest(unittest.TestCase):
    """Check the shipped single-model YAMLs without importing Desktop or a YAML library."""

    @staticmethod
    def _read(stem):
        return (PROFILES / (stem + ".yaml")).read_text(encoding="utf-8-sig")

    def _value(self, text, key, default=None):
        values = re.findall(rf"^ +{key}:[ \t]+([^ \t#\r\n]+)", text, re.MULTILINE)
        if not values and default is not None:
            return default
        self.assertEqual(len(values), 1, key)
        return values[0]

    @staticmethod
    def _non_policy_lines(text):
        # Keep the exact model ID, nested plugin options and launcher comment directives.
        return [line.rstrip() for line in text.splitlines()
                if line.strip() and (not line.lstrip().startswith("#") or
                                     line.lstrip().startswith("# brilliance-"))
                and not re.match(r"^    (deterministic|weights-disk-tier|weights-file-relayout|expert-ram-mib):", line)]

    def test_original_stream_pairs(self):
        fixed = {"glm53-flash-4card-ppc", "glm53-flash-4card-ppc-decode-mtp"}
        for path in PROFILES.glob("*-stream.yaml"):
            stem = path.stem.removesuffix("-stream")
            with self.subTest(stem=stem):
                base, stream = self._read(stem), self._read(path.stem)
                for key in ("model", "tp", "placement"):
                    self.assertEqual(self._value(stream, key), self._value(base, key), key)
                self.assertEqual(self._value(stream, "weights-disk-tier"), "true")
                self.assertGreater(int(self._value(stream, "expert-ram-mib")), 0)
                self.assertLess(int(self._value(stream, "host-pool-mib")),
                                int(self._value(base, "host-pool-mib")))
                for text in (base, stream):
                    self.assertEqual(self._value(text, "deterministic", "false"),
                                     "true" if stem in fixed else "false")

    def test_expert_variants_preserve_source_layout(self):
        policies = _read_json(SOURCE)["profile_providers"]
        for path in PROFILES.glob("*.yaml"):
            match = re.fullmatch(r"(.+)-(disk|disk-fixed|stream-fixed|pinned-fixed)", path.stem)
            if not match:
                continue
            stem, mode = match.groups()
            with self.subTest(profile=path.stem):
                pinned = mode == "pinned-fixed"
                # ERNIE TP2 and other large models already stream in the unsuffixed profile.
                source = stem
                if not pinned and (PROFILES / (stem + "-stream.yaml")).is_file():
                    source += "-stream"
                original, variant = self._read(source), self._read(path.stem)
                self.assertEqual(self._non_policy_lines(variant), self._non_policy_lines(original))
                self.assertEqual(policies[path.stem], policies[source])
                self.assertEqual(self._value(variant, "placement"), "expert_tiered")
                self.assertEqual(self._value(variant, "deterministic"),
                                 "true" if mode.endswith("-fixed") else "false")
                self.assertEqual(self._value(variant, "weights-disk-tier"), "false" if pinned else "true")
                self.assertEqual(self._value(variant, "expert-ram-mib"),
                                 self._value(original, "expert-ram-mib") if mode == "stream-fixed" else "0")
                if not pinned:
                    self.assertEqual(self._value(original, "weights-disk-tier"), "true")
                    self.assertGreater(int(self._value(original, "expert-ram-mib")), 0)

    def test_qwen_two_slot_caps_and_glm_exceptions(self):
        for suffix, cap, pool in (("", "14336", "8960"), ("-brad", "15360", "12288")):
            for mode in ("", "-stream", "-disk", "-pinned-fixed", "-stream-fixed", "-disk-fixed"):
                stem = "qwen4-35b-1card-16g" + suffix + mode
                with self.subTest(profile=stem):
                    data = self._read(stem)
                    self.assertEqual(self._value(data, "gpu-memory-mib"), cap)
                    self.assertEqual(self._value(data, "max-num-seqs"), "2")
                    self.assertEqual(self._value(data, "max-model-len"), "65536")
                    self.assertEqual(self._value(data, "host-pool-mib"),
                                     pool if mode in ("", "-pinned-fixed") else "4096")
                    if not mode:
                        for key in ("weights-disk-tier", "expert-ram-mib"):
                            self.assertEqual(self._value(data, key, "auto"), "auto")
        for stem in ("glm53-flash-4card-ppc", "glm53-flash-4card-ppc-decode-mtp"):
            self.assertFalse((PROFILES / (stem + "-disk.yaml")).exists())
            self.assertEqual(self._value(self._read(stem + "-disk-fixed"), "deterministic"), "true")
        self.assertEqual(self._value(self._read("glm53-flash-4card-ppc-decode-disk"), "deterministic"), "false")


class ModelCatalogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="brl-model-catalog-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.source = model_catalog.load_source(SOURCE)

    def _make_stage(self, *, real_profiles=True):
        stage = self.tmp / "stage"
        (stage / "profiles").mkdir(parents=True)
        if real_profiles:
            for yaml in sorted(PROFILES.glob("*.yaml")):
                shutil.copy2(yaml, stage / "profiles" / yaml.name)
        _write_json(stage / "libexec" / "brilliance" / "recommended.json", RECOMMENDED)
        return stage

    def _source_copy(self, mutate=None):
        data = _read_json(SOURCE)
        if mutate:
            mutate(data)
        path = self.tmp / "source.json"
        _write_json(path, data)
        return path

    def test_source_real_fixture(self):
        """Check the download hints, variant labels and profile provenance against the source."""
        self.assertEqual(self.source["schema"], 1)
        self.assertEqual(self.source["version"], "1.0.0")
        downloads = self.source["downloads"]
        self.assertEqual(len(downloads), len(KNOWN_REVISIONS))
        self.assertEqual({d["revision"] for d in downloads}, KNOWN_REVISIONS)
        self.assertEqual(set(self.source["variants"]), VARIANT_KEYS)

        # Every entry's real repo/revision/file comes from a packaged profile's fetch line.
        seen = set()
        for yaml in sorted(PROFILES.rglob("*.yaml")):
            for line in yaml.read_text(encoding="utf-8-sig").splitlines():
                m = FETCH_RE.match(line)
                if m:
                    seen.add((m.group(1), m.group(2), m.group(3)))
        for d in downloads:
            self.assertIn((d["repo"], d["revision"], d["file"]), seen)
            self.assertGreater(d["bytes"], 0)
            self.assertTrue(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", d["repo"]))

        by_rev = {d["revision"]: d for d in downloads}
        v23 = by_rev["e2166990a64c2cd77a291304dcf4b59078b74210"]
        self.assertEqual((v23["repo"], v23["revision"], v23["file"], v23["local_dir"]),
                         ("ktquant/muse-glimmer-1.5-30b-ktq",
                          "e2166990a64c2cd77a291304dcf4b59078b74210",
                          "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad", "v2.3"))
        self.assertEqual(v23["min_ktq"], "r0.7.9")
        self.assertEqual(v23["sha256"], "a074ffba77df6706760271af22e193e408ae12b71141e629cb095c979df83270")
        self.assertEqual(v23["bytes"], 28646641664)
        # Unknown checksums stay absent rather than invented.
        self.assertNotIn("sha256", by_rev["33ce285c5efb83f2dd819afb6ad4d589d76ae9ff"])
        self.assertNotIn("sha256", by_rev["bbfe74f8c95c39353072cc727fd380566df14641"])

    def test_generate_package_catalog_and_check(self):
        stage = self._make_stage()
        gen = _run("--stage", stage)
        self.assertEqual(gen.returncode, 0, gen.stderr)
        data_path = stage / "libexec" / "brilliance" / "model-catalog.json"
        cat_path = stage / "profiles" / "catalog.json"
        self.assertEqual(_read_json(data_path), model_catalog.load_source(SOURCE))
        self.assertEqual(model_catalog.render(_read_json(data_path)), data_path.read_text(encoding="utf-8"))

        cat = _read_json(cat_path)
        self.assertEqual(cat["schema"], 1)
        self.assertEqual(cat["version"], "1.0.0")
        self.assertEqual(cat["engine_api"], 1)
        self.assertEqual(cat["first_test"], RECOMMENDED["first_test"])
        self.assertEqual(cat["recommended"], RECOMMENDED["recommended"])
        self.assertEqual(cat["suggested"], RECOMMENDED["suggested"])
        self.assertEqual(cat["variants"], self.source["variants"])
        self.assertEqual(cat["provider_aliases"], {})

        stems = {p.stem for p in PROFILES.glob("*.yaml")}
        self.assertEqual(set(cat["profiles"]), stems)
        self.assertEqual(set(self.source["profile_providers"]), stems)
        for stem, entry in cat["profiles"].items():
            policy = self.source["profile_providers"][stem]
            self.assertEqual(entry["provider"], policy["provider"], stem)
            for field in ("required_extensions", "optional_extensions", "experimental_modes"):
                self.assertEqual(entry[field], policy.get(field, []), stem)
            self.assertTrue(entry["title"], stem)
            self.assertEqual(entry["engine_api"], 1)
            self.assertEqual(entry["yaml_sha256"],
                             hashlib.sha256((stage / "profiles" / (stem + ".yaml")).read_bytes()).hexdigest())
            self.assertIsInstance(entry["tp"], int)
            self.assertIsInstance(entry["plugins"], list)
            self.assertIsInstance(entry["kernels"], list)
            self.assertIsInstance(entry["companions"], list)

        v23 = cat["profiles"]["muse-glimmer-1.5-30b-ktq-1card-m595-v23"]
        self.assertEqual(v23["min_ktq"], "r0.7.9")
        self.assertEqual(v23["plugin_requirements"], {"radiance-ktq": {"min": "r0.7.9"}})
        self.assertEqual(v23["download"]["local_dir"], "v2.3")
        self.assertEqual(v23["download"]["bytes"], 28646641664)
        self.assertEqual(v23["download"]["sha256"], "a074ffba77df6706760271af22e193e408ae12b71141e629cb095c979df83270")

        qad = cat["profiles"]["muse-glimmer-1.5-30b-qad-iq4r-1card"]
        self.assertEqual((qad["provider"], qad["plugin_requirements"], qad["companions"]), ("radiance", {}, []))
        self.assertEqual(qad["download"], {
            "repo": "magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4",
            "revision": "c35045ed934d625d2cd12712ba92fff1dea16952",
            "file": "Muse-Glimmer-1.5-30B-INT4-QAD-IQ4R-V4-DFlash2-Vision.rad",
            "bytes": 20371193856,
            "sha256": "0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45",
            "min_ktq": None, "local_dir": None, "archived": False,
        })

        # Companion downloads from YAML keep unknown sizes/checksums explicit.
        vision = cat["profiles"]["mistral-medium-35-4card-vision"]
        self.assertTrue(vision["companions"])
        for companion in vision["companions"]:
            self.assertIn(companion["kind"], {"draft", "sidecar", "template", "adapter"})
            self.assertIn("bytes", companion)
            self.assertIn("sha256", companion)
        self.assertTrue(cat["profiles"]["gemma4-12b-1card"]["download"]["archived"])

        before = (data_path.read_bytes(), cat_path.read_bytes())
        check = _run("--stage", stage, "--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual((data_path.read_bytes(), cat_path.read_bytes()), before)
        gen2 = _run("--stage", stage)
        self.assertEqual(gen2.returncode, 0, gen2.stderr)
        self.assertEqual((data_path.read_bytes(), cat_path.read_bytes()), before)

        # A plausible but incorrect pin must fail even in a well-formed, canonical catalog.
        original = qad["download"]
        for change in ({"bytes": original["bytes"] - 1}, {"sha256": "0" * 64}):
            with self.subTest(change=change):
                qad["download"] = {**original, **change}
                cat_path.write_bytes(model_catalog.render(cat).encode("utf-8"))
                with self.assertRaisesRegex(model_catalog.CatalogError, "does not match the source"):
                    model_catalog.check_stage(self.source, stage)

    def test_provider_routes(self):
        cat = model_catalog.build_catalog(self.source, self._make_stage())
        profiles = cat["profiles"]
        # Check EXL3 and KTQ even when neither the stem nor kernels reveal
        # the provider. These are fixture checks, never runtime file detection.
        for name, row in profiles.items():
            if name == "sandbox":
                continue
            yaml = (PROFILES / (name + ".yaml")).read_text(encoding="utf-8-sig")
            ktq = bool(re.search(r"^    model:.*(?:ktq|exl3)", yaml, re.I | re.M))
            self.assertEqual(row["provider"] == "ktq", ktq, name)
            self.assertNotIn("q4g_kernels", row["kernels"], name)
        self.assertEqual({row["provider"] for row in profiles.values()}, {"radiance", "ktq"})
        self.assertNotIn("flashnext-coder-gguf-1card", profiles)
        self.assertEqual(profiles["muse-glimmer-1.5-30b-ktq-1card"]["kernels"], [])
        self.assertIn("libr4d_heph", profiles["nemochonk-nano-ktq-next-m382-2card"]["kernels"])
        for name, required in {
            "glm53-flash-4card": [], "relic-y2k-20b-iq8r-v4-1card": [],
            "deepseek41-4card-wave4": [], "deepseek41-4card-pearcenator": ["pearcenator"],
            "ernie55-u21-2card": ["ernie55"],
            "nemotron-cascade-3-30b-iq4r-1card": ["nemotronnano"],
            "nemotron-cascade-3-30b-iq6r-1card": [],
            "nemochonk-nano-2card": ["nemochonk"],
            "nemochonk-nano-ktq-next-m382-2card": ["nemochonk"],
            "nemochonk-flash-iq3r-4card": ["nemochonk", "tp4lab"],
            "nemochonk-nano-iq2r-xl-df2-1card": ["nemochonk", "mesh"],
            "nemosand-nano-4card": ["nemochonk", "nemosand"],
            "flashnext-2card-looper": ["looper"],
            "qwen4-35b-1card-df2-hc-cascade": ["looper"],
            "qwen4-35b-2card-df2-fixed-q4p": ["qwen4"],
            "qwen4-35b-1card-ktq-m464": [],
        }.items():
            self.assertEqual(profiles[name]["required_extensions"], required, name)
            self.assertEqual(profiles[name]["optional_extensions"], [], name)
        v2 = profiles["deepseek41-4card-pearcenator-v2"]
        self.assertEqual((v2["required_extensions"], v2["optional_extensions"]), ([], ["pearcenator"]))
        for name in ("qwen4-35b-1card-df2", "qwen4-35b-2card-df2-fixed-ctl"):
            self.assertEqual(profiles[name]["optional_extensions"], ["qwen4"])
            self.assertEqual(profiles[name]["required_extensions"], [])
        for name, mode in (("flashnext-2card-looper", "flash-next"),
                           ("qwen4-35b-1card-df2-hc-cascade", "hc-cascade"),
                           ("flashnext-pp2tp2", "pp2xtp2"), ("qwen4-35b-pp2tp2", "pp2xtp2"),
                           ("deepseek41-4card-pearcenator-v2-uneven", "uneven-links")):
            self.assertIn(mode, profiles[name]["experimental_modes"])
        members = profiles["sandbox"]["member_profiles"]
        self.assertEqual({profiles[m]["provider"] for m in members}, {"radiance", "ktq"})
        self.assertIn("nemotron-cascade-3-30b-iq4r-1card", members)

    def test_native_defaults_survive_matching_catalog_and_yaml_edits(self):
        for stem, ext, kernel, mode in (
                ("qwen4-35b-1card-df2", "qwen4", "libr4d_qwen4", "qwen4-kernels"),
                ("deepseek41-4card-pearcenator-v2", "pearcenator", "pearce_r4d", "pearcenator-prefill"),
                ("nemotron-cascade-3-30b-iq6r-1card", "nemotronnano", "", "")):
            row = {"provider": "radiance", "required_extensions": [ext],
                   "experimental_modes": [mode] if mode else []}
            with self.subTest(stem=stem), self.assertRaisesRegex(model_catalog.CatalogError, ext):
                model_catalog._profile_dependencies({"profile_providers": {stem: row}}, stem,
                                                    {"kernels": [kernel] if kernel else []}, "", {stem})

    def test_provider_drift_rejected(self):
        stage = self._make_stage()
        rows = self.source["profile_providers"]
        for name, change in (
            ("minicpm5-2b-1card", None),
            ("hy4-2card-m300", {"provider": "radiance"}),
            ("muse-glimmer-1.5-30b-ktq-1card-m595-v23", {"provider": "radiance"}),
            ("nemosand-nano-4card", {"required_extensions": ["nemosand"]}),
            ("nemochonk-flash-iq3r-4card", {"required_extensions": ["nemochonk"]}),
            ("qwen4-35b-1card-df2-hc-cascade", {"experimental_modes": ["flash-next"]}),
            ("flashnext-pp2tp2", {"experimental_modes": []}),
        ):
            with self.subTest(name=name):
                policies = rows.copy()
                if change is None:
                    del policies[name]
                else:
                    policies[name] = {**rows[name], **change}
                with self.assertRaisesRegex(model_catalog.CatalogError, re.escape(name)):
                    model_catalog.build_catalog({**self.source, "profile_providers": policies}, stage)

    def test_retired_kernel_cannot_be_staged_as_radiance(self):
        stem = "minicpm5-2b-1card"
        with self.assertRaisesRegex(model_catalog.CatalogError, "unsupported kernel"):
            model_catalog._profile_dependencies(self.source, stem, {"kernels": ["q4g_kernels", "libr4d"]},
                                                "", {stem})

    def test_bad_source_inputs(self):
        bad_cases = [
            lambda d: d.update(schema=2),
            lambda d: d.update(version="bad"),
            lambda d: d.pop("downloads"),
            lambda d: d.update(extra=1),
            lambda d: d["downloads"][0].update(bytes=0),
            lambda d: d["downloads"][0].update(bytes=True),
            lambda d: d["downloads"][0].update(repo="not-a-repo"),
            lambda d: d["downloads"][0].update(sha256="abc"),
            lambda d: d["downloads"][0].update(min_ktq="latest"),
            lambda d: d["downloads"][0].update(unknown="x"),
            lambda d: d["downloads"].append(dict(d["downloads"][0])),
            lambda d: d["downloads"][0].update(local_dir="../escape"),
            lambda d: d["downloads"][0].update(local_dir="/abs"),
            lambda d: d["downloads"][0].update(local_dir="C:escape"),
            lambda d: d["downloads"][0].update(local_dir="a/./b"),
            lambda d: d["downloads"][0].update(local_dir="a/../b"),
            lambda d: d["downloads"][0].update(file="../model.rad"),
            lambda d: d["variants"].update({"BAD-KEY": "x"}),
            lambda d: d.update(provider_aliases={"q4g": "gguf"}),
            lambda d: d.update(profile_providers={}),
            lambda d: d["profile_providers"]["sandbox"].update(provider="gguf"),
            lambda d: d["profile_providers"]["sandbox"].update(provider="q4g"),
            lambda d: d["profile_providers"]["sandbox"].update(required_extensions=["glm"]),
            lambda d: d["profile_providers"]["sandbox"].update(optional_extensions="qwen4"),
            lambda d: d["profile_providers"]["sandbox"].update(experimental_modes=["a", "a"]),
            lambda d: d["profile_providers"]["qwen4-35b-1card-df2"].update(required_extensions=["qwen4"]),
        ]
        for mutate in bad_cases:
            with self.subTest(mutate=mutate.__code__.co_firstlineno):
                with self.assertRaises(model_catalog.CatalogError):
                    model_catalog.load_source(self._source_copy(mutate))

    def test_duplicate_local_dir_rejected(self):
        """Two downloads sharing a local_dir are ambiguous."""
        def mutate(data):
            a, b = data["downloads"][0], data["downloads"][1]
            b["local_dir"] = a["local_dir"] = "v2.3"
        # This source has no local_dir; set the same one on two distinct downloads.
        source = self._source_copy(mutate)
        # Generator must reject a duplicate local_dir explicitly.
        with self.assertRaises(model_catalog.CatalogError):
            model_catalog.load_source(source)

    def test_bad_stage_inputs_and_check_drift(self):
        stage = self._make_stage(real_profiles=False)
        self.assertEqual(_run("--stage", stage).returncode, 1)
        shutil.copy2(PROFILES / "minicpm5-2b-1card.yaml", stage / "profiles" / "minicpm5-2b-1card.yaml")
        small_rec = {"first_test": RECOMMENDED["first_test"],
                     "recommended": [{"profile": "minicpm5-2b-1card"}], "suggested": {}}
        rec_path = stage / "libexec" / "brilliance" / "recommended.json"
        _write_json(rec_path, small_rec)
        self.assertEqual(_run("--stage", stage).returncode, 0)

        # Generation supports partial development trees. A package must be complete.
        partial = _run("--stage", stage, "--check")
        self.assertEqual(partial.returncode, 1)
        self.assertIn("missing packaged presets", partial.stderr)

        # Missing recommended.json.
        rec_path.unlink()
        self.assertEqual(_run("--stage", stage, "--check").returncode, 1)
        _write_json(rec_path, small_rec)

        # recommended.json naming an unknown profile.
        bad_rec = dict(small_rec, recommended=[{"profile": "no-such-profile"}])
        _write_json(rec_path, bad_rec)
        self.assertEqual(_run("--stage", stage).returncode, 1)
        _write_json(rec_path, small_rec)

        # Malformed fetch directive and unknown fetch kind.
        yaml = stage / "profiles" / "minicpm5-2b-1card.yaml"
        original = yaml.read_text(encoding="utf-8-sig")
        yaml.write_text(original + "\n# brilliance-fetch-bogus: owner/repo rev file\n", encoding="utf-8")
        self.assertEqual(_run("--stage", stage).returncode, 1)
        yaml.write_text(original, encoding="utf-8")

        # --check detects drift in the source copy, YAML content and catalog without mutating.
        cat_path = stage / "profiles" / "catalog.json"
        data_path = stage / "libexec" / "brilliance" / "model-catalog.json"
        before = (cat_path.read_bytes(), data_path.read_bytes())
        data_path.write_text(data_path.read_text(encoding="utf-8").replace('"1.0.0"', '"9.9.9"', 1), encoding="utf-8")
        self.assertEqual(_run("--stage", stage, "--check").returncode, 1)
        data_path.write_bytes(before[1])

        yaml.write_text("# Brilliance profile: changed\n" + original, encoding="utf-8")
        self.assertEqual(_run("--stage", stage, "--check").returncode, 1)
        self.assertEqual(cat_path.read_bytes(), before[0])
        self.assertEqual(data_path.read_bytes(), before[1])

        cat_path.write_text(cat_path.read_text(encoding="utf-8").replace('"engine_api": 1', '"engine_api": 2', 1),
                            encoding="utf-8")
        self.assertEqual(_run("--stage", stage, "--check").returncode, 1)


if __name__ == "__main__":
    unittest.main()
