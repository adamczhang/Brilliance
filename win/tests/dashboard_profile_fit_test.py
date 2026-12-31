"""Local profile fit, pinned inputs, plugin availability and installation metadata."""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import model_plugins  # noqa: E402
import catalog  # noqa: E402
from profile_fit import family, item_gpus, profile_fit, shipped_plugins  # noqa: E402

GIB = 1 << 30
SHA = "a" * 40


def connected_engine(options, win, user=None):
    """Inert fixture roots stand in for a connected engine; production validation stays strict."""
    root = Path(win)
    (root / "bin").mkdir(exist_ok=True)
    (root / "bin/radiance.exe").touch()
    return {"connected": True, "root": str(root),
            "exe": str(getattr(options, "exe", None) or root / "bin/radiance.exe"),
            "selection": None, "installation": str(root), "source": "packaged", "reason": "", "detail": ""}
CARDS = [{"bus": bus, "name": "R9700", "bytes": 32 * GIB, "integrated": False} for bus in (3, 6, 9, 32)]


def profile(name, repo, file, tp=1, title=None, source="Built-in", recommended=False, kinds=()):
    downloads = [{"kind": "model", "repo": repo, "revision": SHA, "file": file,
                  "url": f"https://huggingface.co/{repo}/tree/{SHA}"}]
    downloads += [{"kind": kind, "repo": f"{repo}-{kind}", "revision": SHA, "file": f"{kind}.rad", "url": ""}
                  for kind in kinds]
    return {"profile": name, "title": title or name, "source": source, "recommended": recommended,
            "downloads": downloads,
            "entries": [{"id": name, "capability": None, "configured": f"D:/models/hf/{repo}/{file}",
                         "detected": None, "detected_bytes": None, "defaults": {"tp": str(tp)}}]}


QWEN4_2 = profile("qwen4-35b-iq8r-2card", "StillDeadcode/qwen4-35b-a3b-iq8r-rtn", "qwen4-35b-a3b-iq8r-df2.rad",
                  tp=2, title="Qwen4-35B-A3B IQ8R")


class LocalProfileTests(unittest.TestCase):
    def test_checkout_catalog_fit_and_capabilities(self):
        import catalog
        win = Path(__file__).resolve().parents[1]
        self.assertIn("nemosand", shipped_plugins(win))
        self.assertEqual(family("ornith-1.5-35b-a3b-w4a8")["key"], "ornith-1.5")
        with tempfile.TemporaryDirectory() as user:
            cat = catalog.Catalog(win, Path(user))
            rows = {p["profile"]: p for p in cat.list(budget=None, reading="unavailable")["profiles"]}
        for name, row in rows.items():
            if name.endswith("-16g"):
                self.assertGreater(row["download_gib"] or 0, 0, name)
        for name in ("flux3-klein-1card", "krea2-turbo-1card", "ideogram-46-dev-iq8r-v4-1card"):
            self.assertEqual(rows[name]["entries"][0]["capability"], "Images")
            if not name.startswith("ideogram"):
                self.assertFalse(rows[name]["downloads"])
        self.assertEqual(rows["muse-glimmer-1.5-30b-ktq-2card"]["family"],
                         rows["muse-glimmer-1.5-30b-ktq-2card-m555"]["family"])
        for cards in (1, 2):
            item = rows[f"muse-glimmer-1.5-30b-ktq-{cards}card-m595"]
            self.assertEqual(item["family"], rows["muse-glimmer-1.5-30b-ktq-2card"]["family"])
            self.assertEqual(item["entries"][0]["capability"],
                             rows["muse-glimmer-1.5-30b-ktq-2card-m555"]["entries"][0]["capability"])
        for path in (win / "profiles").rglob("*.yaml"):
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.lstrip().startswith("expert-profile:"):
                    recording = catalog.scalar(line.split(":", 1)[1])
                    self.assertTrue((path.parent / recording).is_file(), str(path))
        item = rows["flashnext-2card-512k"]
        self.assertEqual((item["host_pool_mib"], item["prefix_cache_mib"]), (18432, 8192))
        item.update(pin_room=12 * GIB, pin_ranks=2)
        self.assertIn("13312 MiB", profile_fit(item, CARDS)["reason"])
        # An even KV split would fit in 13 GiB. Replicated groups can push a rank up to 17 GiB.
        self.assertEqual(profile_fit(dict(item, pin_room=13 * GIB), CARDS, 128 * GIB)["state"], "unknown")
        self.assertEqual(profile_fit(dict(item, pin_room=17 * GIB), CARDS, 128 * GIB)["state"], "fits")


    def test_fit_counts_only_usable_model_cards(self):
        item = {"gpus": 2, "download_gib": 40}
        for excluded in ({"bus": 33, "bytes": 512 << 20, "integrated": True},
                         {"bus": 33, "bytes": 2 * GIB, "integrated": False}):
            self.assertEqual(profile_fit(item, [excluded])["state"], "unknown")
            fit = profile_fit(item, CARDS + [excluded])
            self.assertEqual((fit["state"], fit["cards"], fit["vram_bytes"]), ("fits", 4, 128 * GIB))
            self.assertEqual((fit["cards_needed"], fit["need_bytes"]), (2, 40 * GIB))
            self.assertEqual(profile_fit(item, CARDS[:1] + [excluded])["state"], "short")
        self.assertEqual(profile_fit({"gpus": 4, "download_gib": 277}, CARDS)["state"], "short")

    def test_family_from_names(self):
        cases = {"qwen4-35b-a3b-iq4r-v4.rad": "qwen4-35b", "qwen3.8-next-flash-iqr-v4": "flashnext",
                 "swift1.5-qwen3.8-next-flash-fp8": "flashnext", "qwen3.8-27b-iq2r-v4": "qwen27",
                 "gemma4-31b-a4": "gemma4", "deepseek-v4.1-flash": "deepseek41", "hy4-flash-exl3": "hy4",
                 "ling-3.0-flash-sante-w4a8": "ling", "inkling-2-mini": "inkling2", "embeddinggemma-2": "embeddinggemma",
                 "nemotron-3.5-bolt-74b": "nemotron",
                 "nemotron-labs-cascade-3-30b-a3b-radiance-iq6r": "nemotron-cascade", "nmcasc-iq4r-v4.rad": "nemotron-cascade",
                 "cascade-3-30b-a3b-rad-iq4r-v4": "nemotron-cascade", "hc-cascade-v4.0-qwen4-35b-a3b": "qwen4-35b",
                 "cyber-frost-35b-iq8r": None}
        for text, key in cases.items():
            with self.subTest(text=text):
                found = family(text)
                self.assertEqual(found and found["key"], key)

    def test_packed_family_hints_require_the_matching_reader(self):
        plugins = shipped_plugins(Path(__file__).resolve().parents[1])
        for stem, quant, reader in (
                ("muse-glimmer-1.5-30b", "ktq", "museglimmer_ktq"),
                ("gemma4-31b", "ktq", "gemma4_ktq"),
                ("nemotron-3.5-rerank", "ktq", "nemotron35_embed_ktq"),
                ("qwen4-35b", "ktq", "qwen4_ktq"),
                ("ling-3.0-flash-sante", "exl3", "bailing_ktq")):
            with self.subTest(stem=stem):
                packed = family(f"{stem}-{quant}-v1.rad")
                native = family(f"{stem}-iq8r.rad")
                self.assertEqual(packed["plugins"], (reader,))
                self.assertNotEqual(packed["key"], native["key"])
                self.assertNotIn(reader, native["plugins"])
                self.assertIn(reader, plugins)

    def test_hy41_ktq_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-ktq-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "KTQ", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(profile_fit(item, CARDS)["need_bytes"], 161565141384 - 87136961984)
            self.assertEqual(item["download_gib"], 150.47)

    def test_hy41_int4_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "INT4", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(profile_fit(item, CARDS)["need_bytes"], 215406645248 - 126721231872)
            self.assertEqual(item["download_gib"], 200.61)

    def test_hy41_iqr_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-iqr-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "IQR", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(profile_fit(item, CARDS)["need_bytes"], 164831170560 - 64680629280)
            self.assertEqual(item["download_gib"], 153.51)

    def test_disk_tables_count_toward_file_size_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.rad").write_bytes(bytes(200))
            profile = catalog.Profile(root / "local.yaml", "Local", "Local test", None)
            source = """# brilliance-disk-ngram: 200 118
models:
  hy41-flash-int4:
    model: model.rad
    tp: 4
    placement: all_vram
    ngram-placement: disk
"""
            item = profile.info([root], root, source)
            self.assertEqual(item["entries"][0]["detected_bytes"], 200)
            self.assertEqual(profile_fit(item, CARDS)["need_bytes"], 82)
            packed = source.replace("hy41-flash-int4", "hy41-flash-ktq").replace("    ngram-placement: disk", "")
            self.assertEqual(profile_fit(profile.info([root], root, packed), CARDS)["need_bytes"], 82)
            other = packed.replace("hy41-flash-ktq", "hy41-flash-int4")
            self.assertEqual(profile_fit(profile.info([root], root, other), CARDS)["need_bytes"], 200)
            for change in ("201 118", "200 201", "200 200", "bad"):
                mismatch = profile.info([root], root, source.replace("200 118", change))
                self.assertEqual(profile_fit(mismatch, CARDS)["need_bytes"], 200)
            ram = profile.info([root], root, source.replace("placement: disk", "placement: ram"))
            self.assertEqual(profile_fit(ram, CARDS)["need_bytes"], 200)
            item["entries"][0].update(detected_bytes=200 * GIB, disk_ngram_bytes=118 * GIB)
            self.assertEqual(profile_fit(item, CARDS)["state"], "fits")
            self.assertEqual(profile_fit(item, CARDS[:2])["state"], "short")
            smaller = [dict(card, bytes=16 * GIB) for card in CARDS]
            self.assertEqual(profile_fit(item, smaller)["state"], "short")

    def test_pipeline_rows_count_stages_times_tp(self):
        # flashnext-pp2tp2 is two TP2 stages (tools\serve-pipe.ps1): four GPUs, about 28 GiB of weights a card.
        repo, file = "StillDeadcode/qwen3.8-next-flash-iqr-v4", "qwen3.8-next-flash-iqr-v4.rad"
        pipe = {**profile("flashnext-pp2tp2", repo, file, tp=2, title="Qwen3.8-Flash-Next",
                          source="Built-in"), "pipeline": True, "gpus": 4}
        pipe["entries"][0]["detected_bytes"] = int(113.32 * GIB)   # on this PC: the profile's own fit applies
        fit4 = profile_fit(pipe, CARDS)
        self.assertEqual((fit4["state"], fit4["cards_needed"]), ("fits", 4))
        two = profile_fit(pipe, CARDS[:2])
        self.assertEqual((two["state"], two["reason"]), ("short", "Needs 4 GPUs (this PC has 2)."))
        # Without the catalog's gpus field (an older reply), the pipeline marker still doubles tp.
        bare = {k: v for k, v in pipe.items() if k != "gpus"}
        self.assertEqual(item_gpus(bare), 4)
        self.assertEqual(item_gpus(QWEN4_2), 2)


class DashboardFixture(unittest.TestCase):
    """A Dashboard over a temporary two-profile installation."""

    def setUp(self):
        previous = sys.modules.pop("dashboard", None)
        if previous is not None:
            self.addCleanup(sys.modules.__setitem__, "dashboard", previous)
        else:
            self.addCleanup(sys.modules.pop, "dashboard", None)
        from dashboard import Dashboard
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = self.root = Path(scratch.name)
        package = root / "package"
        (package / "profiles").mkdir(parents=True)
        (package / "libexec/brilliance").mkdir(parents=True)
        source_catalog = Path(catalog.__file__).resolve().parents[1] / "libexec/model-catalog.json"
        if source_catalog.is_file():
            (package / "libexec/brilliance/model-catalog.json").write_text(
                source_catalog.read_text(encoding="utf-8"), encoding="utf-8")
        (package / "share/radiance/architectures").mkdir(parents=True)
        for plugin in ("qwen4exp_fp8", "gemma4"):
            (package / f"share/radiance/architectures/{plugin}.dll").touch()
        (package / "profiles/gemma4-31b-1card.yaml").write_text(
            "# brilliance-fetch: keptn/gemma4-31b-a4 " + SHA + " gemma4-31b-a4.rad\n"
            "models:\n  gemma4-31b:\n    model: D:/absent/gemma4-31b-a4.rad\n    tp: 1\n", encoding="utf-8")
        (package / "profiles/qwen4-35b-1card-df2.yaml").write_text(
            "# brilliance-fetch: davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 " + SHA + " qwen4-35b-a3b-iq4r-v4-df2.rad\n"
            "models:\n  qwen4-35b:\n    model: D:/absent/qwen4-35b-a3b-iq4r-v4-df2.rad\n    tp: 1\n"
            "    # brilliance-fetch-draft: org/drafter " + SHA + " drafter.rad\n"
            "    draft-model: D:/absent/drafter.rad\n", encoding="utf-8")
        for patcher in (patch("dashboard.WIN", package),
                        patch("desktop_engine.resolve_engine", connected_engine),
                        patch("dashboard.windows_adapters", return_value=CARDS[:1]),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store"), "XDG_CACHE_HOME": "",
                                                "LOCALAPPDATA": str(root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        options = SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs", observe=None,
                                  engine_port=0, port=1, exe=None, upi=None, model_dir=[])
        self.app = Dashboard(options)
        self.addCleanup(self.app.chat.shutdown)


class DashboardProfileTests(DashboardFixture):
    def test_provider_is_checked_without_overriding_the_preset(self):
        from benchmarks import benchmark_patch
        from dashboard import plugin_choice
        path = self.root / "fixture.rad"
        for provider, selected in (("radiance", "looper"), ("ktq", "ktq")):
            with self.subTest(provider=provider), patch("dashboard.model_plugins.validate",
                    return_value={"provider": provider, "selected": selected}) as validate:
                self.assertEqual(plugin_choice({"provider": provider}, path, "preset", self.root), "")
                validate.assert_called_once_with(path, "preset", self.root, "")
                self.assertEqual(benchmark_patch({"provider": provider}, path, "preset", self.root), selected)
                self.assertEqual(plugin_choice({"plugin": selected}, path, "preset", self.root), selected)
                self.assertEqual(plugin_choice({"provider": provider, "plugin": selected},
                                               path, "preset", self.root), selected)
                other = "ktq" if provider == "radiance" else "radiance"
                with self.assertRaisesRegex(ValueError, "provider does not match"):
                    plugin_choice({"provider": other}, path, "preset", self.root)
        with patch("dashboard.model_plugins.validate") as validate:
            for invalid in (None, "", "gguf", "q4g", "looper", "auto", ["ktq"], {}):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "provider"):
                    plugin_choice({"provider": invalid}, path, "preset", self.root)
            with self.assertRaisesRegex(ValueError, "Download"):
                plugin_choice({"provider": "ktq"}, None, "preset", self.root)
            validate.assert_not_called()

    def test_provider_in_launcher_identity_requires_matching_process(self):
        from dashboard import launch_identity
        log = self.root / "launcher.log"
        path = str(self.root / "model.rad")
        report = {"pid": 12, "generation": 5, "model_path": path, "plugin": "looper"}
        for extra, expected in (({}, ""), ({"provider": "radiance"}, "radiance"), ({"provider": "gguf"}, "")):
            (self.root / "server.log.identity.json").write_text(json.dumps({**report, **extra}), encoding="utf-8")
            self.assertEqual(launch_identity(log, 12, 5), (path, "looper", expected))
            self.assertEqual(launch_identity(log, 12, 6), ("", "", ""))
            self.assertEqual(launch_identity(log, 13, 5), ("", "", ""))

    def test_relic_one_card_profile_pins_the_published_conversion(self):
        name = "relic-y2k-20b-iq8r-v4-1card"
        win = Path(__file__).resolve().parents[1]
        source = (win / f"profiles/{name}.yaml").read_text(encoding="utf-8")
        package = self.root / "package"
        (package / f"profiles/{name}.yaml").write_text(source.replace("brl://hf/", "absent/hf/"), encoding="utf-8")
        (package / "share/radiance/architectures/relicy2k.dll").touch()
        profiles = self.app.catalog_view()["profiles"]
        item = next(p for p in profiles if p["profile"] == name)
        repo = "dad-vibes/ChatY2K-IQ8R-V4-Radiance"
        file = "relic-y2k-20b-chat-iq8r-v4.rad"
        revision = "bfd2e2d36329f412dee3700325c81f053902ef8d"
        self.assertEqual((item["gpus"], item["entries"][0]["id"]), (1, "relicy2k"))
        model, = item["downloads"]
        self.assertEqual((model["kind"], model["repo"], model["file"], model["revision"]),
                         ("model", repo, file, revision))
        review = self.app.review_download(self.app.launch_options({"profile": name, "buses": "3"}))
        self.assertEqual(review["files"], [dict(model, dest=str(Path(review["destination"]) / repo))])
        plugins = shipped_plugins(package)
        self.assertIn("relicy2k", plugins)
        flat = self.root / "store" / file
        flat.parent.mkdir(parents=True, exist_ok=True)
        flat.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), flat)
        local = self.root / "store" / repo / file
        local.parent.mkdir(parents=True)
        local.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_nano_iq8r_profile_uses_the_pinned_download(self):
        name = "nemochonk-nano-2card"
        repo = "1337Hero/nemochonk-nano-native-radiance"
        file = "nemochonk-nano-iq8r.rad"
        revision = "a917529abc0e5ae385d600b3dcab8bd0980ad584"
        win = Path(__file__).resolve().parents[1]
        source = (win / f"profiles/{name}.yaml").read_text(encoding="utf-8")
        package = self.root / "package"
        (package / f"profiles/{name}.yaml").write_text(source.replace("brl://hf/", "absent/"), encoding="utf-8")
        (package / "share/radiance/architectures/mistrallarge5.dll").touch()
        profiles = self.app.catalog_view()["profiles"]
        item = next(p for p in profiles if p["profile"] == name)
        self.assertEqual((item["gpus"], item["entries"][0]["id"]), (2, "nemochonk-nano"))
        self.assertIsNone(item["entries"][0]["capability"])
        model, = item["downloads"]
        self.assertEqual((model["kind"], model["repo"], model["file"], model["revision"]),
                         ("model", repo, file, revision))
        review = self.app.review_download(self.app.launch_options({"profile": name, "buses": "3,9"}))
        self.assertEqual(review["files"], [dict(model, dest=str(Path(review["destination"]) / repo))])
        self.assertIn("mistrallarge5", shipped_plugins(package))
        local = self.root / "store" / repo / file
        local.parent.mkdir(parents=True)
        local.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_shipped_plugins_require_complete_split_provider_homes(self):
        package = self.root / "package"
        for provider, files in model_plugins.PROVIDER_DLLS.items():
            for name in files:
                path = package / "share" / ("radiance-" + provider) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        self.assertTrue({"nemochonk_ktq", "gemma4"} <= shipped_plugins(package))
        (package / "share/radiance-ktq/kernels/ktqi.dll").unlink()
        (package / "share/radiance/architectures/nemochonk_ktq.dll").touch()
        self.assertEqual(shipped_plugins(package), {"gemma4", "qwen4exp_fp8"})

    def test_nemochonk_profiles_only_offer_the_pinned_profiles(self):
        cases = (
            ("nemochonk-nano-ktq", 2, "nemochonk_ktq",
             "keptn/nemochonk-nano-95B-a7b-preview-ktq", "65e6540f35e0cd196385f21a917ae71ea6d92256",
             "nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad", 54690541568,
             "5ba3772fe486b935efce5634945a98013bbcac7b2f8b65cf9a4af8a81f9c8412"),
            ("nemochonk-flash", 4, "mistrallarge5",
             "EuLocal-Ai/NemoChonk-Flash-422B-A24B-IQ8R-Radiance", "68675b76221ad90de109982d763fd0b489ea6e60",
             "nemochonk-flash-422b-a24b-preview-iq8r.rad", 246696266440,
             "79024f1d1b2c28d33f7f1c7f1496dceba3e5b79366f98f0444d769a775cc5d23"),
        )
        win = Path(__file__).resolve().parents[1]
        package = self.root / "package"
        for route, cards, arch, repo, revision, file, size, digest in cases:
            name = f"{route}-{cards}card"
            relative = f"profiles/{name}.yaml"
            source = (win / relative).read_text(encoding="utf-8")
            self.assertIn(digest, source)
            mtp_name = name + "-mtp"
            mtp_file = f"profiles/{mtp_name}.yaml"
            mtp = (win / mtp_file).read_text(encoding="utf-8")
            depth, window = (4, "adaptive") if arch == "nemochonk_ktq" else (2, "fixed")
            expected = source.replace("num-speculative-tokens: 0",
                                      f"num-speculative-tokens: {depth}\n    draft-window: {window}")
            self.assertEqual(mtp.split("server:", 1)[1], expected.split("server:", 1)[1])
            self.assertIn(digest, mtp)
            (package / mtp_file).write_text(mtp.replace("brl://hf/", "absent/"), encoding="utf-8")
            for key, value in (("process-per-card", "false"), ("tp-wire", "exact"),
                               ("num-speculative-tokens", "0"),
                               ("mm-max-patches", "12100" if arch == "nemochonk_ktq" else "0")):
                self.assertRegex(source, rf"(?m)^ +{key}: +{value}[ \t]*(?:#.*)?$")
            (package / relative).write_text(source.replace("brl://hf/", "absent/"), encoding="utf-8")
            (package / f"share/radiance/architectures/{arch}.dll").touch()
            profiles = self.app.catalog_view()["profiles"]
            item = next(p for p in profiles if p["profile"] == name)
            alternate = next(p for p in profiles if p["profile"] == mtp_name)
            self.assertEqual(alternate["downloads"], item["downloads"])
            self.assertFalse(alternate["recommended"])
            self.assertEqual(alternate["gpus"], cards)
            self.assertEqual((item["source"], item["recommended"], item["gpus"], item["pin_ranks"]),
                             ("Built-in", False, cards, 1))
            model, = item["entries"]
            self.assertEqual((model["id"], model["capability"]), (route, None))
            download, = item["downloads"]
            self.assertEqual((download["kind"], download["repo"], download["revision"], download["file"]),
                             ("model", repo, revision, file))
            self.assertEqual(item["download_gib"], round(size / GIB, 2))
            self.assertIn(arch, shipped_plugins(win))
            local = self.root / "store" / repo / file
            local.parent.mkdir(parents=True)
            local.touch()
            selected = self.app.launch_options({"profile": name})[3]
            self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_pruned_flash_requires_the_mesh_architecture_and_kernels(self):
        package = self.root / "package"
        (package / "share/radiance/architectures/mistrallarge5.dll").touch()
        mesh = package / "share/radiance-mesh"
        for file in ("architectures/mistrallarge5.dll", "kernels/libr4d_mesh.dll"):
            self.assertNotIn("radiance-mesh", shipped_plugins(package))
            (mesh / file).parent.mkdir(parents=True)
            (mesh / file).touch()
        self.assertIn("radiance-mesh", shipped_plugins(package))

    def test_archived_source_needs_a_local_copy(self):
        note = "Not downloadable: the source repository is archived. Use a local copy."
        for name in ("gemma4-12b-1card", "gemma4-31b-1card"):
            with self.subTest(profile=name):
                source = (Path(__file__).resolve().parents[1] / f"profiles/{name}.yaml").read_text(encoding="utf-8")
                profile_path = self.root / f"package/profiles/{name}.yaml"
                profile_path.write_text(source.replace("brl://hf/", "absent/"), encoding="utf-8")
                profiles = self.app.catalog_view()["profiles"]
                item = next(item for item in profiles if item["profile"] == name)
                self.assertIsNone(item["entries"][0]["detected"])
                model = item["downloads"][0]
                self.assertEqual(model["unavailable"], note)
                body = {"profile": name}
                with patch.object(self.app, "download_sizes") as sizes, self.assertRaises(ValueError) as error:
                    self.app.review_download(self.app.launch_options(body), resolve_sizes=True)
                self.assertEqual(str(error.exception), note)
                sizes.assert_not_called()

                local = self.root / "store" / model["repo"] / model["file"]
                local.parent.mkdir(parents=True)
                local.touch()
                with patch.object(self.app, "stage", "idle"), patch.object(self.app, "launch") as launcher:
                    self.app.start(body)
                    self.app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertNotIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), local)

    def test_selected_installation_drives_versioned_download_folder(self):
        package = self.root / "package"
        row = {"repo": "davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2", "revision": SHA,
               "file": "qwen4-35b-a3b-iq4r-v4-df2.rad", "bytes": 40 * GIB, "local_dir": "v2.4"}
        data = {"schema": 1, "version": "1.2.3", "downloads": [row],
                "variants": dict(catalog.VARIANT_WORDS)}
        (package / "libexec/brilliance").mkdir(parents=True, exist_ok=True)
        (package / "libexec/brilliance/model-catalog.json").write_text(json.dumps(data), encoding="utf-8")
        self.app.catalog.model_metadata = catalog.load_model_catalog(package)
        options = self.app.launch_options({"profile": "qwen4-35b-1card-df2", "buses": "3"})
        review = self.app.review_download(options)
        primary = next(d for d in review["files"] if d["kind"] == "model")
        self.assertEqual(Path(primary["dest"]), Path(review["destination"]) / row["repo"] / "v2.4")
        self.assertEqual(review["model_gib"], 40.0)

    def test_glimmer_qad_download_review_and_scanned_file_selection(self):
        win = Path(__file__).resolve().parents[1]
        package = self.root / "package"
        base = "muse-glimmer-1.5-30b-"
        qad = base + "qad-iq4r-1card"
        names = [base + "iq4r-2card", base + "ktq-1card", base + "u5-1card", qad]
        scanned = []
        for name in names:
            relative = f"profiles/{name}.yaml"
            source = (win / relative).read_text(encoding="utf-8")
            (package / relative).write_text(source.replace("brl://hf/", "absent/"), encoding="utf-8")
            download, = catalog.profile_downloads(source, "Built-in")
            local = self.root / "store" / download["repo"] / download["file"]
            local.parent.mkdir(parents=True)
            if name == qad:
                # All three other Glimmer files are present. Only the QAD file should be offered.
                review = self.app.review_download(self.app.launch_options({"profile": qad, "buses": "3"}))
                dest = Path(review["destination"]) / download["repo"]
                self.assertEqual(review["files"], [dict(download, dest=str(dest))])
                self.assertEqual(review["model_gib"], 18.97)
            local.touch()
            scanned.append({"name": local.name, "path": str(local), "bytes": 0})
        with patch.object(self.app.model_scan, "catalog", return_value=scanned):
            view = self.app.catalog_view()
            self.assertEqual([m["profile"] for m in view["local_models"]], names)
            self.assertEqual([view["preferred_profiles"][m["name"].casefold()] for m in scanned], names)

    def test_scanned_release_never_becomes_another_revisions_local_copy(self):
        package = self.root / "package"
        win = Path(__file__).resolve().parents[1]
        base = "muse-glimmer-1.5-30b-ktq-1card-m595"
        newer = base + "-v23"
        for name in (base, newer):
            relative = f"profiles/{name}.yaml"
            source = (win / relative).read_text(encoding="utf-8")
            (package / relative).write_text(source.replace("brl://hf/", "absent/"), encoding="utf-8")
        folder = self.root / "store" / ModelCatalogMetadataTests.REPO
        local = folder / "v2.3" / ModelCatalogMetadataTests.FILE
        local.parent.mkdir(parents=True)
        local.touch()
        loose = self.root / local.name
        loose.touch()
        scanned = [{"name": local.name, "path": str(local), "bytes": 0}]
        with patch.object(self.app.model_scan, "catalog", return_value=scanned):
            view = self.app.catalog_view()
            rows = {row["profile"]: row for row in view["profiles"]}
            self.assertTrue(all(rows[name]["revision_sensitive"] for name in (base, newer)))
            self.assertIsNone(rows[base]["entries"][0]["detected"])
            self.assertEqual(view["local_models"][0]["profile"], newer)
            self.assertNotIn(local.name, view["preferred_profiles"])
            self.assertIn("model", [f["kind"] for f in self.app.review_download(
                self.app.launch_options({"profile": base}))["files"]])
            old = folder / local.name
            old.touch()
            scanned.extend({"name": p.name, "path": str(p), "bytes": 0} for p in (old, loose))
            self.assertEqual([m["profile"] for m in self.app.catalog_view()["local_models"]], [newer, base, None])


class ModelCatalogMetadataTests(unittest.TestCase):
    """External model metadata: installation overrides, exact triples and safe local folders."""

    REPO = "ktquant/muse-glimmer-1.5-30b-ktq"
    REV = "e2166990a64c2cd77a291304dcf4b59078b74210"
    FILE = "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"

    @staticmethod
    def write_catalog(root, data, layout="packaged"):
        name = "libexec/brilliance/model-catalog.json" if layout == "packaged" else "libexec/model-catalog.json"
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_provider_hints_are_installation_specific_and_display_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "minicpm5-2b-1card"
            for folder in (root / "profiles", root / "user/profiles"):
                folder.mkdir(parents=True)
                (folder / f"{name}.yaml").write_text("models:\n  tiny:\n    model: tiny.rad\n    tp: 1\n",
                                                     encoding="utf-8")

            def profiles():
                data = catalog.Catalog(root, root / "user").list()
                return {item["profile"]: item for item in data["profiles"]}

            self.assertNotIn("provider", profiles()[name])
            base = {"schema": 1, "version": "1.0.0", "downloads": [], "variants": {}}
            self.write_catalog(root, base)
            self.assertNotIn("provider", profiles()[name])
            self.write_catalog(root, {**base, "profile_providers": {name: {"provider": "ktq"}}})
            self.assertEqual(profiles()[name]["provider"], "ktq")
            self.assertEqual(profiles()[name]["required_extensions"], [])
            row = {"provider": "radiance", "required_extensions": ["mesh"], "optional_extensions": [],
                   "experimental_modes": ["mesh"]}
            generated = {"schema": 1, "version": "1.0.0", "recommended": [],
                         "profiles": {name: {**row, "title": "Injected", "kernels": ["untrusted"]},
                                      "custom/" + name: row}}
            (root / "profiles/catalog.json").write_text(json.dumps(generated), encoding="utf-8")
            items = profiles()
            self.assertEqual({key: items[name][key] for key in row}, row)
            self.assertNotIn("provider", items["custom/" + name])
            self.assertNotEqual(items[name]["title"], "Injected")
            self.assertNotIn("kernels", items[name])
            for bad in ({"provider": "q4g"}, {"provider": "gguf"},
                        {"provider": "ktq", "required_extensions": "mesh"},
                        {"provider": "radiance", "experimental_modes": [{}]}):
                self.assertEqual(catalog.profile_providers({name: bad}), {})

    def test_installation_overrides_bytes_local_dir_and_variants(self):
        variants = dict(catalog.VARIANT_WORDS, eagle="Selected EAGLE")
        primary = {"repo": self.REPO, "revision": self.REV, "file": self.FILE}
        for layout in ("packaged", "source"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.write_catalog(root, {
                    "schema": 1, "version": "1.2.3",
                    "downloads": [{**primary, "bytes": 99999999999, "local_dir": "v2.4"}],
                    "variants": variants,
                }, layout)
                loaded = catalog.load_model_catalog(root)
                self.assertEqual(loaded.version, "1.2.3")
                self.assertEqual(loaded.pinned_bytes(primary), 99999999999)
                self.assertEqual(catalog.versioned_local_dir(primary, root), "v2.4")
                self.assertEqual(loaded.variants["eagle"], "Selected EAGLE")
                # Exact (repo, revision, file) only: another repo sharing revision and file is unmatched.
                other = {**primary, "repo": "someone-else/muse-glimmer-1.5-30b-ktq"}
                self.assertIsNone(catalog.versioned_local_dir(other, root))
                self.assertIsNone(catalog.versioned_local_dir(other))
                # Legacy compatibility views stay intact for roots without a catalog of their own.
                self.assertEqual(catalog.BUILTIN_BYTES[(self.REV, self.FILE)], 28646641664)
                self.assertEqual(catalog.VERSIONED_LOCAL[(self.REPO, self.REV, self.FILE)], "v2.3")
                # Catalog helpers receive the selected installation's word labels.
                cat = catalog.Catalog(root, root / "user")
                self.assertEqual(cat.model_metadata.version, "1.2.3")
                entries = [
                    {"profile": "hy41-flash-df2", "title": "Hy4.1 Flash", "family": "Hy4.1",
                     "recommended": True, "variant": ""},
                    {"profile": "hy41-flash-eagle-df2", "title": "Hy4.1 Flash", "family": "Hy4.1",
                     "recommended": False, "variant": ""},
                ]
                recs = {"hy41-flash-df2": {"family": "Hy4.1"}}
                catalog.family_and_variant(entries, recs, cat.model_metadata.variants)
                self.assertIn("Selected EAGLE", entries[1]["variant"])

    def test_unsafe_local_dir_is_rejected(self):
        primary = {"repo": self.REPO, "revision": self.REV, "file": self.FILE}
        for bad in ("../v2.2", "v2.3/../v2.2", "v2.3\\..\\v2.2", "/etc", "C:v2.3",
                    ".", "..", "", "CON", "NUL", "v2.3\x00", "v2.3/evil"):
            with self.subTest(local_dir=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                row = {"repo": "new-org/new-model", "revision": "abcdef1234567890",
                       "file": "new.rad", "bytes": 4242424242, "local_dir": bad}
                data = {"schema": 1, "version": "1.2.3", "downloads": [row],
                        "variants": dict(catalog.VARIANT_WORDS)}
                self.assertIsNone(catalog.parse_model_catalog(data))
                self.write_catalog(root, data)
                loaded = catalog.load_model_catalog(root)
                self.assertEqual(loaded, catalog.load_model_catalog(None))
                self.assertIsNone(catalog.versioned_local_dir(row, root))
                self.assertIsNone(loaded.pinned_bytes(row))
                # The trusted v2.3 mapping stays intact and never collapses onto v2.2.
                self.assertEqual(catalog.versioned_local_dir(primary, root), "v2.3")

    def test_profiles_catalog_json_supersedes_recommended_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profiles").mkdir()
            (root / "libexec/brilliance").mkdir(parents=True)
            old = {"recommended": [{"profile": "old-profile", "family": "Old"}],
                   "first_test": {"profile": "old-first", "family": "Old"}}
            new = {"schema": 1, "version": "1.0.0",
                   "recommended": [{"profile": "new-profile", "family": "New"}],
                   "first_test": {"profile": "new-first", "family": "New"}}
            (root / "libexec/brilliance/recommended.json").write_text(json.dumps(old), encoding="utf-8")
            (root / "profiles/catalog.json").write_text(json.dumps(new), encoding="utf-8")
            recs = catalog.Catalog(root, root / "user").recommendations()
            self.assertIn("new-profile", recs)
            self.assertNotIn("old-profile", recs)
            self.assertTrue(recs["new-first"]["first_test"])
            # A damaged schema falls back to the legacy recommended.json.
            (root / "profiles/catalog.json").write_text(json.dumps({**new, "schema": 2}), encoding="utf-8")
            recs = catalog.Catalog(root, root / "user").recommendations()
            self.assertIn("old-profile", recs)
            self.assertNotIn("new-profile", recs)


if __name__ == "__main__":
    unittest.main()
