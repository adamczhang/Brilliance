"""Container metadata selection and patch precedence without a device or plugin execution."""
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
import model_plugins as mp
import catalog


class ModelPlugins(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "unrelated-file.rad"
        self.rad()

    def rad(self, arch="qwen4exp", quant="", model="qwen4_moe", scheme=b"plain", layers=40, width=2048, layer_alias=None, draft=None):
        strings = bytearray(b"\0")

        def ref(text):
            p = len(strings)
            strings.extend(text.encode() + b"\0")
            return p

        h = [b"RAD1", 2] + [0] * 30
        h[3], h[5] = ref(arch), ref(quant)
        keys = [("model_type", 2, ref(model)), ("n_layers", 1, layers), ("n_embd", 1, width)]
        if draft:
            keys.append(("draft.architectures", 2, ref(draft)))
        if layer_alias is not None:
            keys.append(("n_layers", 2, ref(layer_alias)))
        meta = b"".join(mp.KV.pack(ref(name), t, 0, v) for name, t, v in keys)
        h[8], h[9] = mp.HEADER.size, len(strings)
        h[10], h[11] = h[8] + h[9], len(keys)
        h[16], h[17] = h[10] + len(meta), 2
        h[2] = h[16] + h[17] * mp.ENC_SIZE
        self.path.write_bytes(mp.HEADER.pack(*h) + strings + meta +
                              b"plain".ljust(mp.ENC_SIZE, b"\0") + scheme.ljust(mp.ENC_SIZE, b"\0"))

    def patch(self, name="second", **change):
        home = self.root / "share" / ("radiance-" + name)
        (home / "kernels").mkdir(parents=True)
        (home / "kernels" / "fast.dll").touch()
        row = dict(id=name, label="Developer B", arch="qwen4exp", quant="", kernel="fast")
        (home / "brilliance-plugin.json").write_text(json.dumps({**row, **change}), encoding="utf8")

    def choose(self, source="", plugin=""):
        return mp.resolve(self.path, source, self.root, plugin)

    def install(self, *files):
        for name in ("bin/radiance.exe", *files):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def activate(self, source, *, tree=None, inherited=""):
        from engine import activation

        catalog_path = self.root / "libexec/brilliance/package.tsv"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WIN / "cmake/package.tsv", catalog_path)
        args = SimpleNamespace(profile="test", plugin="", cpu=False, fetch=False, install=False,
                               check=False, whatif=False)
        state = activation.prepare(self.root, args, (tree or self.root) / "bin/radiance.exe",
                                   source.splitlines(), inherited, explicit_home=bool(inherited))
        env = {}
        entry = SimpleNamespace(name="test", model=str(self.path))
        return activation.activate(state, args, [entry], env, {}), env

    def test_native_directory_keeps_provider_and_rejects_packed_overrides(self):
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        with self.assertRaisesRegex(ValueError, "config.json"):
            mp.resolve(checkpoint, "", self.root)
        (checkpoint / "config.json").write_text('{"model_type":"qwen3_asr"}', encoding="utf-8")
        decision, kernels, home = mp.resolve(checkpoint, "", self.root, "radiance")
        self.assertEqual((decision["provider"], decision["fixed"], kernels, home), ("radiance", True, None, ""))
        for plugin, source in (("ktq", ""), ("", "  kernels: ktqi,libr4d"), ("", "# brilliance-plugin: mesh")):
            with self.assertRaisesRegex(ValueError, "native Radiance"):
                mp.resolve(checkpoint, source, self.root, plugin)

    def test_provider_and_model_patch_are_independent(self):
        self.patch()
        profile = "server:\n  kernels: libr4d_qwen4,libr4d,spechub\n"
        self.assertEqual(mp.describe(self.path, profile, self.root)["provider"], "radiance")
        decision = mp.validate(self.path, profile, self.root, "second")
        self.assertEqual((decision["provider"], decision["selected"]), ("radiance", "second"))
        decision, order, home = self.choose(profile, "radiance")
        self.assertEqual((decision["provider"], decision["selected"], order, home),
                         ("radiance", "off", ["libr4d", "spechub"], ""))
        self.assertEqual(self.choose("# brilliance-plugin: second\n" + profile, "radiance")[1], order)
        self.rad("deepseek41")
        self.assertEqual(self.choose(profile.replace("libr4d_qwen4", "pearce_r4d"), "radiance")[1], order)
        for name in ("radiance", "ktq", "gguf", "q4g"):
            self.patch(name)
        self.assertFalse({"radiance", "ktq", "gguf", "q4g"} & {r["id"] for r in mp.installed(self.root)})

    def test_deepseek_v2_native_and_explicit_prefill(self):
        self.rad("deepseek41", model="deepseek_v41", layers=40, width=5120)
        base = Path(__file__).resolve().parents[1] / "profiles/deepseek41-4card-pearcenator-v2"
        profile = base.with_suffix(".yaml").read_text(encoding="utf-8")
        stock = ["libr4d", "spechub", "libavx", "libref"]
        self.assertEqual(mp.profile_choice(profile)[1], stock)
        self.assertEqual(self.choose(profile)[0]["selected"], "off")
        self.assertEqual(self.choose(profile, "pearcenator")[1:], (["pearce_r4d", *stock], ""))
        for suffix in ("-equal", "-uneven"):
            tuned = base.with_name(base.name + suffix + ".yaml").read_text(encoding="utf-8")
            self.assertEqual(self.choose(tuned)[0]["selected"], "pearcenator")
            self.assertEqual(self.choose(tuned, "off")[1], stock)
        self.install("share/radiance/kernels/libr4d.dll")
        with self.assertRaisesRegex(ValueError, "pearce_r4d"):
            self.choose(profile, "pearcenator")
        self.install("share/radiance/kernels/pearce_r4d.dll")
        self.assertEqual(self.choose(profile, "pearcenator")[0]["provider"], "radiance")

    def test_provider_conflicts_and_native_gguf_imports(self):
        for arch, quant in (("qwen4exp", "gguf_ftype_15"), ("mistral3", "gguf_ftype_14"),
                            ("bailinghybrid", "gguf_ftype_25"), ("hyv3", "gguf_ftype_15")):
            self.rad(arch, quant)
            self.assertEqual(self.choose()[0]["provider"], "radiance")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.choose(plugin="ktq")
        for arch, quant, scheme in (("qwen4exp", "future", b"plain"), ("unknown", "ktq", b"ktqi"),
                                    ("mistral3", "gguf", b"plain"), ("qwen4exp", "gguf", b"exl3i"),
                                    ("hyv4flash", "gguf_ftype_15", b"ktqi")):
            self.rad(arch, quant, scheme=scheme)
            with self.subTest(arch=arch, quant=quant), self.assertRaises(ValueError):
                self.choose()
        self.rad(quant="ktq")
        with self.assertRaisesRegex(ValueError, "KTQ"):
            self.choose(plugin="radiance")
        self.path.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "Raw GGUF"):
            self.choose()

    def test_kernel_aliases_obey_provider_and_patch_selection(self):
        for alias in ("r4d_qwen4", "libr4d_qwen4.dll", r"custom\libr4d_qwen4.dll"):
            profile = f"server:\n  kernels: {alias},libr4d,spechub\n"
            self.assertEqual(self.choose(profile)[0]["selected"], "qwen4")
            self.assertEqual(self.choose(profile, "off")[1:], (["libr4d", "spechub"], ""))
        with self.assertRaisesRegex(ValueError, "unsupported kernels"):
            self.choose("  kernels: q4g_kernels.dll,libr4d")
        for alias in ("libktqi.dll", "r4d_museglimmer", "kernels/libr4d_heph.dll"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "KTQ profile"):
                self.choose(f"  kernels: {alias},libr4d")
        with self.assertRaisesRegex(ValueError, "KTQ profile"):
            self.choose("  kernels: ktqi,libr4d\n    looper-mode: hc-cascade")
        self.rad("museglimmer", "ktq", scheme=b"ktqi")
        decision, order, _ = self.choose("  kernels: r4d_museglimmer,ktqi.dll,libr4d")
        self.assertEqual((decision["selected"], order), ("ktq", None))

    def test_registered_quantization_requires_an_exact_match(self):
        self.rad(quant="vendor_v1")
        self.patch(quant="vendor_v1", n_layers=40)
        self.assertEqual(self.choose()[0]["selected"], "second")
        for choice in ("off", "radiance", "ktq"):
            with self.assertRaisesRegex(ValueError, "Unknown .rad quantization"):
                self.choose(plugin=choice)
        self.rad(quant="vendor_v1", layers=48)
        with self.assertRaisesRegex(ValueError, "Unknown .rad quantization"):
            self.choose()

    def test_profile_selected_developer_reader_keeps_its_home_and_kernel_order(self):
        self.rad(quant="vendor_v1")
        self.patch(quant="vendor_v1", architecture="vendor_reader")
        self.install("share/radiance/kernels/libr4d.dll", "share/radiance-second/architectures/vendor_reader.dll")
        route, env = self.activate("server:\n  kernels: fast,libr4d\n")
        self.assertEqual(route.plugin, "second")
        self.assertEqual(route.homes, [str(self.root / "share/radiance-second"), str(self.root / "share/radiance")])
        self.assertEqual(env, {"RADIANCE_HOME": ";".join(route.homes)})
        self.patch("third", quant="vendor_v1")
        with self.assertRaisesRegex(RuntimeError, "Multiple matching patches"):
            self.activate("server:\n  kernels: fast,libr4d\n")

    def test_cascade_reader_follows_container_architecture(self):
        self.install("share/radiance/architectures/nemotronh.dll")
        self.rad("nemotronh")
        self.assertEqual(self.choose()[0]["provider"], "radiance")
        self.rad("nemotronnano")
        with self.assertRaisesRegex(ValueError, "nemotronnano.dll"):
            self.choose()
        self.install("share/radiance/architectures/nemotronnano.dll")
        self.assertEqual(self.choose()[0]["provider"], "radiance")

    def test_nemotron_readers_require_the_matching_packed_architecture(self):
        self.install("share/radiance/kernels/libr4d.dll", "share/radiance/kernels/ktqi.dll")
        for arch, reader in (("mistral3", "nemotron35_embed_ktq"), ("gemma4", "gemma4_ktq")):
            self.rad(arch)
            self.assertEqual(self.choose()[0]["provider"], "radiance")
            self.rad(arch, "ktq", scheme=b"ktqi")
            with self.assertRaisesRegex(ValueError, reader):
                self.choose()
            self.install(f"share/radiance/architectures/{reader}.dll")
            for quant, scheme in (("ktq", b"ktqi"), ("exl3", b"exl3i")):
                self.rad(arch, quant, scheme=scheme)
                decision, order, _ = self.choose()
                self.assertEqual(decision["provider"], "ktq")
                self.assertEqual(order[0], "ktqi")

    def test_provider_files_are_checked_in_the_active_homes(self):
        self.install("share/radiance/kernels/libr4d.dll")
        self.rad("museglimmer", "ktq", scheme=b"ktqi")
        for missing in ("architectures/museglimmer_ktq.dll", "kernels/libr4d_museglimmer.dll", "kernels/ktqi.dll"):
            with self.assertRaisesRegex(ValueError, missing):
                self.choose()
            self.install("share/radiance/" + missing)
        self.assertEqual(self.choose()[0]["provider"], "ktq")
        with self.assertRaisesRegex(ValueError, "museglimmer_ktq.dll"):
            mp.resolve(self.path, "", self.root, homes=[self.root / "external"])

    def test_split_ktq_uses_one_complete_home(self):
        self.install("share/radiance/kernels/libr4d.dll")
        self.assertEqual(set(mp.PROVIDER_DLLS), {"ktq"})
        self.install(*(f"share/radiance-ktq/{name}" for name in mp.PROVIDER_DLLS["ktq"]))
        self.rad("museglimmer", "ktq", scheme=b"ktqi")
        decision, order, home = self.choose()
        self.assertEqual((decision["provider"], order[:2], home),
                         ("ktq", ["libr4d_museglimmer", "ktqi"], ""))
        profile = "  kernels: libr4d_museglimmer,ktqi,libr4d\n"
        self.assertIsNone(self.choose(profile)[1])
        # The executable can belong to a different installation than the resolver.
        stock = self.root / "share/radiance"
        self.assertEqual(mp.resolve(self.path, profile, self.root / "other", homes=[stock])[0]["provider"], "ktq")
        self.install("share/radiance-ktq/kernels/unexpected.dll")
        with self.assertRaisesRegex(ValueError, "Unexpected plugin"):
            self.choose()
        (self.root / "share/radiance-ktq/kernels/unexpected.dll").unlink()
        (self.root / "share/radiance-ktq/architectures/bailing_ktq.dll").unlink()
        with self.assertRaisesRegex(ValueError, "radiance-ktq/architectures/bailing_ktq.dll"):
            self.choose()
        self.install("share/radiance/architectures/bailing_ktq.dll")
        with self.assertRaisesRegex(ValueError, "Stale provider DLL"):
            self.choose()

    def test_split_nemosand_still_needs_stock_support(self):
        self.rad("nemosand", "ktq", layers=40, width=3072)
        profile = "  kernels: sand_mem,libr4d_nemochonk,nano_r4d,ktqi,libr4d\n"
        self.install(*(f"share/radiance-ktq/{name}" for name in mp.PROVIDER_DLLS["ktq"]))
        for name in ("architectures/nemosand.dll", "kernels/sand_mem.dll", "kernels/nano_r4d.dll"):
            with self.assertRaisesRegex(ValueError, name):
                self.choose(profile)
            self.install("share/radiance/" + name)
        decision, order, home = self.choose(profile)
        self.assertEqual((decision["provider"], decision["selected"], order, home),
                         ("ktq", "nemosand", None, ""))

    def test_explicit_homes_cannot_borrow_an_inactive_ktq_reader(self):
        self.rad(quant="ktq", scheme=b"ktqi")
        self.install("share/radiance/kernels/libr4d.dll", "custom/kernels/ktqi.dll",
                     *(f"share/radiance-ktq/{name}" for name in mp.PROVIDER_DLLS["ktq"]))
        stock, custom = self.root / "share/radiance", self.root / "custom"
        source = "server:\n  kernels: ktqi,libr4d\n"
        with self.assertRaisesRegex(RuntimeError, "qwen4_ktq.dll"):
            self.activate(source, inherited=f"{custom};{stock}")
        provider = self.root / "share/radiance-ktq"
        route, env = self.activate(source, inherited=f"{provider};{stock}")
        self.assertEqual(route.homes, [str(provider), str(stock)])
        self.assertNotIn("RADIANCE_HOME", env)
        (provider / "architectures/qwen4_ktq.dll").unlink()
        self.install("custom/architectures/qwen4_ktq.dll")
        route, env = self.activate(source, inherited=f"{custom};{stock}")
        self.assertEqual(route.homes, [str(custom), str(stock)])
        self.assertNotIn("RADIANCE_HOME", env)

    def test_ernie_and_nano_keep_required_kernels(self):
        self.rad("ernie55", model="ernie5_5_moe")
        for choice in ("", "auto", "radiance", "ernie55"):
            info, order, home = self.choose(plugin=choice)
            self.assertEqual((info["provider"], info["selected"], order[0], home),
                             ("radiance", "ernie55", "libr4d_ernie55", ""))
        with self.assertRaisesRegex(ValueError, "libr4d_ernie55"):
            self.choose(plugin="off")
        self.install("share/radiance/architectures/ernie55.dll")
        with self.assertRaisesRegex(ValueError, "libr4d_ernie55.dll"):
            self.choose()
        self.rad("mistrallarge5", layers=72, width=3072)
        with self.assertRaisesRegex(ValueError, "nano_r4d.dll"):
            self.choose()
        self.install("share/radiance/kernels/nano_r4d.dll", "share/radiance/architectures/mistrallarge5.dll")
        self.assertEqual(self.choose(plugin="radiance")[1][0], "nano_r4d")

    def test_mesh_requires_both_private_files_even_with_stock_architecture(self):
        self.rad("mistrallarge5", layers=92, width=5632)
        source = "# brilliance-plugin: mesh\nserver:\n  kernels: nano_r4d,libr4d\n"
        self.install("share/radiance/kernels/nano_r4d.dll", "share/radiance/architectures/mistrallarge5.dll")
        for missing in ("architectures/mistrallarge5.dll", "kernels/libr4d_mesh.dll"):
            with self.assertRaisesRegex(ValueError, "radiance-mesh/" + missing):
                self.choose(source, "auto")
            self.install("share/radiance-mesh/" + missing)
        self.assertEqual(self.choose(source, "auto")[1], ["libr4d_mesh", "nano_r4d", "libr4d"])
        with self.assertRaisesRegex(ValueError, "nano_r4d"):
            self.choose(source.replace("nano_r4d", "libr4d_mesh"))

    def test_bundled_shadows_follow_executable_and_never_mix_split_and_build_homes(self):
        self.rad("mistrallarge5", layers=92, width=5632)
        tree = self.root / "selected"
        stock = tree / "share/radiance"
        self.install("selected/bin/radiance.exe", "selected/share/radiance/kernels/nano_r4d.dll",
                     "selected/share/radiance/kernels/libr4d.dll",
                     "selected/share/radiance/architectures/mistrallarge5.dll")
        for name in ("mesh", "tp4lab"):
            source = f"# brilliance-plugin: {name}\nserver:\n  kernels: nano_r4d,libr4d\n"
            files = ["architectures/mistrallarge5.dll"]
            if name == "mesh":
                files.append("kernels/libr4d_mesh.dll")
            for folder in (f"share/radiance-{name}", f"selected/radiance_home_{name}"):
                self.install(*(f"{folder}/{file}" for file in files))
            build = tree / f"radiance_home_{name}"
            package = tree / f"share/radiance-{name}"
            route, _ = self.activate(source, tree=tree)
            self.assertEqual(route.homes, [str(build), str(stock)])
            split = tree / "share/radiance-ktq"
            split.mkdir()
            with self.assertRaisesRegex(RuntimeError, f"model plugin {name} needs"):
                self.activate(source, tree=tree)
            self.install(*(f"selected/share/radiance-{name}/{file}" for file in files))
            route, env = self.activate(source, tree=tree)
            self.assertEqual(route.homes, [str(package), str(stock)])
            self.assertEqual(env["RADIANCE_HOME"], ";".join(route.homes))
            split.rmdir()

    def test_split_overlay_does_not_fall_back_to_a_build_tree(self):
        self.install("share/radiance/kernels/libr4d.dll", "radiance_home_qwen4/kernels/libr4d_qwen4.dll")
        source = "server:\n  kernels: libr4d_qwen4,libr4d\n"
        with self.assertRaisesRegex(RuntimeError, "no RadianceQwen4 plugin home"):
            self.activate(source)
        self.install("share/radiance-qwen4/kernels/libr4d_qwen4.dll")
        route, _ = self.activate(source)
        self.assertEqual(route.homes[0], str(self.root / "share/radiance-qwen4"))

    def test_gfx1100_source_build_uses_stock_and_keeps_developer_choices(self):
        self.root = self.root / "win"
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr3d.dll").touch()
        self.assertEqual(self.choose()[0]["choices"], [])
        self.assertIsNone(self.choose()[1])
        self.assertEqual(self.choose(plugin="off")[1][0], "libr3d")
        with self.assertRaises(ValueError):
            self.choose(plugin="qwen4")
        source = "server:\n  kernels: libr4d_qwen4,libr4d,spechub\n"
        self.assertIsNone(self.choose(source)[1])
        self.assertEqual(self.choose(source, "off")[1], ["libr3d", "spechub"])
        self.patch()
        self.assertEqual(self.choose()[1][:2], ["fast", "libr3d"])
        self.rad(quant="ktq", scheme=b"ktqi")
        with self.assertRaisesRegex(ValueError, "RDNA4"):
            self.choose()

    def test_effective_kernel_homes_override_launcher_location(self):
        rdna3, rdna4 = self.root / "external", self.root / "stock"
        for home, name in [(rdna3, "libr3d.dll"), (rdna4, "libr4d.dll")]:
            (home / "kernels").mkdir(parents=True)
            (home / "kernels" / name).touch()
        self.assertEqual(mp.resolve(self.path, "", self.root, homes=[rdna3])[0]["choices"], [])
        self.assertEqual(mp.resolve(self.path, "", self.root, homes=[rdna4])[0]["choices"][0]["id"], "qwen4")
        with self.assertRaisesRegex(ValueError, "RDNA3 and RDNA4"):
            mp.resolve(self.path, "", self.root, homes=[rdna4, rdna3])

    def test_installed_package_wins_over_neighboring_source_build(self):
        self.root = self.root / "win"
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr3d.dll").touch()
        (self.root / "bin").mkdir(parents=True)
        (self.root / "bin/radiance.exe").touch()
        self.assertEqual(self.choose()[0]["choices"][0]["id"], "qwen4")
        self.assertEqual(self.choose(plugin="off")[1][0], "libr4d")

    def test_model_geometry_and_quant_are_not_filename_guesses(self):
        self.assertEqual(self.choose()[0]["selected"], "off")
        self.assertEqual(self.choose(plugin="qwen4")[0]["selected"], "qwen4")
        self.rad(model="qwen4_exp", layers=48)
        self.assertFalse(self.choose()[0]["choices"])
        self.rad(quant="ktq", scheme=b"ktqi")
        self.assertEqual(self.choose()[0]["selected"], "ktq")
        with self.assertRaises(ValueError):
            self.choose(plugin="qwen4")

    def test_hy41_packed_tables(self):
        self.root = self.root / "win"
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr4d_hy4flash.dll").touch()
        self.rad("hyv4flash", model="hy_v4_flash", scheme=b"ktq_eblock")
        self.assertEqual(self.choose()[1], ["libr4d_hy4flash", "ktqi", *mp.STANDARD])
        self.assertEqual(self.choose()[0]["provider"], "ktq")
        self.rad("hyv4flash", model="hy_v4_flash", scheme=b"exl3i")
        self.assertEqual(self.choose()[1], ["ktqi", *mp.STANDARD])
        self.rad("hyv4flash", model="hy_v4_flash")
        self.assertFalse(self.choose()[0]["choices"])

    def test_hy41_native_experts_keep_stock_kernels(self):
        self.rad("hyv4flash", model="hy_v4_flash", layers=42, width=3072)
        info, override, home = self.choose("server:\n  kernels: libr4d,libavx\n")
        self.assertEqual((info["selected"], override, home), ("off", None, ""))

    def test_mixed_experts(self):
        self.rad("hyv4flash", model="hy_v4_flash", scheme=b"exl3i")
        self.assertIn("ktqi", self.choose()[1])
        with self.assertRaisesRegex(ValueError, "EXL3"):
            self.choose(plugin="off")
        self.rad("bailinghybrid", quant="exl3")
        self.assertEqual(self.choose()[0]["selected"], "ktq")
        self.rad("bailinghybrid")
        self.assertFalse(self.choose()[0]["choices"])

    def test_glimmer_ktq_requires_its_delta_kernels(self):
        self.rad("museglimmer", quant="ktq", model="muse_glimmer", scheme=b"ktqi")
        decision, order, home = self.choose()
        self.assertEqual((decision["selected"], order, home), ("ktq", ["libr4d_museglimmer", "ktqi", *mp.STANDARD], ""))
        with self.assertRaisesRegex(ValueError, "libr4d_museglimmer"):
            self.choose("server:\n  kernels: libr4d,ktqi\n")
        self.assertIsNone(self.choose("server:\n  kernels: libr4d,ktqi,libr4d_museglimmer\n")[1])
        self.rad("bailinghybrid", quant="ktq", scheme=b"ktqi")
        self.assertEqual(self.choose()[1], ["libr4d_bailing", "ktqi", *mp.STANDARD])

    def test_ling_ktq_adds_libr4d_bailing(self):
        # radiance-ktq r0.7.0's bailing_ktq fuses its grouped router through libr4d_bailing.
        self.rad("bailinghybrid", quant="exl3", model="bailing_hybrid", scheme=b"exl3i")
        decision, order, home = self.choose()
        self.assertEqual((decision["selected"], order, home), ("ktq", ["libr4d_bailing", "ktqi", *mp.STANDARD], ""))
        # The shipped Ling exl3 presets name it in their own lists.
        for name in ("ling-sante-exl3-m300-2card", "ling-sante-exl3-m300-2card-depth2", "ling-sante-exl3-m300-4card"):
            source = (WIN / f"profiles/{name}.yaml").read_text(encoding="utf-8")
            self.assertEqual(mp.profile_choice(source)[1], ["libr4d", "libavx", "ktqi", "libr4d_bailing"], name)
            self.assertIsNone(self.choose(source, "auto")[1])

    def test_nemosand_requires_the_joined_container_and_adapter(self):
        self.rad("nemosand", quant="ktq", model="nemosand", scheme=b"ktqi", layers=40, width=3072)
        for suffix in ("2card", "2card-long", "2card-no-draft", "4card", "4card-no-draft"):
            source = (WIN / f"profiles/nemosand-nano-{suffix}.yaml").read_text(encoding="utf-8")
            self.assertEqual(self.choose(source)[0]["selected"], "nemosand")
            self.assertEqual(self.choose(source, "ktq")[0]["provider"], "ktq")
            with self.assertRaises(ValueError):
                self.choose(source.replace("sand_mem,", ""))
        self.rad("mistrallarge5", quant="ktq", model="mistrallarge5", scheme=b"ktqi", layers=40, width=3072)
        with self.assertRaises(ValueError):
            self.choose(source)

    def test_nano_next_requires_the_heph_kernel_by_encoding(self):
        self.rad("mistrallarge5", quant="ktq", scheme=b"heph.d1/mxfp4/e2s2048")
        self.assertEqual(self.choose()[1][:4], ["libr4d_heph", "libr4d_nemochonk", "nano_r4d", "ktqi"])
        with self.assertRaisesRegex(ValueError, "libr4d_heph"):
            self.choose("server:\n  kernels: nano_r4d,ktqi,libr4d\n")
        for cards in (2, 4):
            profile = WIN / f"profiles/nemochonk-nano-ktq-next-m382-{cards}card.yaml"
            source = profile.read_text(encoding="utf-8")
            self.assertEqual(self.choose(source)[0]["selected"], "ktq")
            self.assertIn("libr4d_heph", mp.profile_choice(source)[1])
            self.assertIn("expert-split: " + ("width" if cards == 2 else "experts"), source)

    def test_nemochonk_ktq_adds_libr4d_nemochonk(self):
        # Without a NemoChonk preset the generic KTQ path still loads nemochonk_ktq's delta kernels
        # and the model family's nano_r4d, ahead of stock kernels in the shipped preset's order.
        self.rad("mistrallarge5", quant="ktq", model="mistrallarge5", scheme=b"ktqi", layers=72, width=3072)
        for choice in ("", "auto", "ktq"):
            decision, order, home = self.choose(plugin=choice)
            self.assertEqual((decision["selected"], order, home),
                             ("ktq", ["libr4d_nemochonk", "nano_r4d", "ktqi", *mp.STANDARD], ""))
            preset = (WIN / "profiles/nemochonk-nano-ktq-2card.yaml").read_text(encoding="utf-8")
            self.assertEqual(order[:3], mp.profile_choice(preset)[1][:3])
            self.assertEqual(len(order), len(set(order)))
        with self.assertRaisesRegex(ValueError, "KTQ"):
            self.choose(plugin="off")

    def test_ktq_auto_order_missing_dlls_custom_lists_and_scope(self):
        # nano_r4d is only added for mistrallarge5, not other KTQ families.
        self.rad("museglimmer", quant="ktq", model="muse_glimmer", scheme=b"ktqi")
        self.assertNotIn("nano_r4d", self.choose()[1])
        self.rad("mistrallarge5", quant="ktq", model="mistrallarge5", scheme=b"ktqi", layers=72, width=3072)
        # Explicit plugin override on a custom list leads with KTQ libraries and keeps the rest's order once each.
        custom = "server:\n  kernels: spechub,libr4d,ktqi,libr4d_nemochonk,libavx,ktqi\n"
        _, order, _ = self.choose(custom, "ktq")
        self.assertEqual(order, ["libr4d_nemochonk", "nano_r4d", "ktqi", "spechub", "libr4d", "libavx"])
        # Without a plugin argument the profile's own list and order are kept untouched.
        with self.assertRaisesRegex(ValueError, "nano_r4d"):
            self.choose(custom)
        complete = custom.replace("spechub,", "spechub,nano_r4d,")
        for choice in ("", "auto"):
            self.assertIsNone(self.choose(complete, choice)[1])

    def test_multiple_choices_require_selection(self):
        self.patch()
        self.assertTrue(self.choose()[0]["required"])
        for choice in ("", "auto"):
            with self.assertRaisesRegex(ValueError, "second"):
                mp.validate(self.path, "", self.root, choice)
        _, order, home = self.choose(plugin="second")
        self.assertEqual((order[0], home), ("fast", "second"))
        self.assertFalse(self.choose(plugin="off")[0]["required"])

    def test_off_drops_private_kernel_but_keeps_a_stock_fallback(self):
        self.patch()
        custom = "server:\n  kernels: fast,libr4d,spechub\n"
        self.assertEqual(self.choose(custom)[1:], (None, "second"))
        self.assertEqual(self.choose(custom, "off")[1:], (["libr4d", "spechub"], ""))
        self.install("share/radiance/kernels/libfast.dll")
        self.assertEqual(self.choose(custom, "off")[1:], (["fast", "libr4d", "spechub"], ""))

    def test_profile_and_command_precedence(self):
        self.patch()
        profile = "server:\n  kernels: libr4d_qwen4,libr4d,spechub\n"
        self.assertEqual(self.choose(profile)[1:], (None, ""))
        self.assertEqual(self.choose(profile, "off")[1], ["libr4d", "spechub"])
        self.assertEqual(self.choose("# brilliance-plugin: second\n" + profile)[1],
                         ["fast", "libr4d", "spechub"])
        self.assertEqual(self.choose(profile, "auto"), self.choose(profile))
        self.assertEqual(self.choose("# brilliance-plugin: second\n" + profile, "qwen4")[1][0],
                         "libr4d_qwen4")

    def test_shipped_qwen4_defaults_and_auto_override(self):
        for name in ("2card-df2", "iq8r-df2-2card", "2card-df2-fixed", "1card-df2-fixed",
                     "1card-df2", "1card-16g", "1card-mtp"):
            source = (WIN / "profiles" / f"qwen4-35b-{name}.yaml").read_text(encoding="utf8")
            with self.subTest(name=name):
                directive, kernels = mp.profile_choice(source)
                expected = "qwen4" if directive == "qwen4" or "libr4d_qwen4" in kernels else "off"
                self.assertEqual(self.choose(source)[0]["selected"], expected)
                self.assertEqual(self.choose(source, "auto"), self.choose(source))
                if directive == "qwen4":
                    self.assertEqual(self.choose(source, "auto")[1][0], "libr4d_qwen4")
                else:
                    self.assertIsNone(self.choose(source, "auto")[1])
                self.assertNotIn("libr4d_qwen4", self.choose(source, "off")[1])

    def test_nano_native_metadata_and_kernel_list(self):
        self.rad(arch="mistrallarge5", model="mistrallarge5", layers=72, width=3072, layer_alias="72")
        self.assertEqual(mp.identity(self.path)["n_layers"], 72)
        source = (WIN / "profiles/nemochonk-nano-2card.yaml").read_text(encoding="utf-8")
        expected = ["nano_r4d", "libr4d", "libgeneric", "libavx", "libref"]
        for choice in ("", "auto", "off"):
            _, order, _ = self.choose(source, choice)
            self.assertEqual(order or mp.profile_choice(source)[1], expected)
        rdna3 = self.root / "rdna3"
        (rdna3 / "kernels").mkdir(parents=True)
        (rdna3 / "kernels/libr3d.dll").touch()
        with self.assertRaisesRegex(ValueError, "RDNA4"):
            mp.resolve(self.path, source, self.root, homes=[rdna3])
        for arch, value in (("mistrallarge5", "71"), ("mistrallarge5", "072"), ("qwen4exp", "72")):
            self.rad(arch=arch, layers=72, layer_alias=value)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                mp.identity(self.path)
        self.rad()
        with self.assertRaisesRegex(ValueError, "NemoChonk"):
            self.choose(source)

    def test_packed_gguf_cannot_fall_back_to_stock_or_a_developer_reader(self):
        self.rad(quant="gguf", layers=48, width=2560)
        self.patch(quant="gguf")
        for choice in ("", "auto", "off", "radiance", "ktq", "gguf", "q4g", "second"):
            with self.subTest(choice=choice), self.assertRaisesRegex(mp.UnsupportedFormat, "Packed GGUF"):
                self.choose(plugin=choice)
        with self.assertRaisesRegex(mp.UnsupportedFormat, "Packed GGUF"):
            mp.resolve(self.path, "  kernels: q4g_kernels,libr4d\n", self.root, preview=True)

    def test_retired_choices_and_kernel_lists_cannot_override_native_profiles(self):
        for choice in ("gguf", "q4g"):
            with self.assertRaisesRegex(ValueError, "No compatible installed model plugin"):
                self.choose(plugin=choice)
        for kernels in ("q4g_kernels,libr4d", "ktqi,q4g_kernels,libr4d"):
            with self.assertRaisesRegex(ValueError, "unsupported kernels"):
                self.choose(f"server:\n  kernels: {kernels}\n")

    def test_nemochonk_kernel_order_and_claims(self):
        folder = WIN / "profiles"
        ktq = (folder / "nemochonk-nano-ktq-2card.yaml").read_text(encoding="utf-8")
        flash = (folder / "nemochonk-flash-4card.yaml").read_text(encoding="utf-8")
        stock = (WIN / "profiles/nemochonk-nano-2card.yaml").read_text(encoding="utf-8")
        order = ["nano_r4d", "libr4d", "libgeneric", "libavx", "libref"]
        self.assertEqual(mp.profile_choice(flash)[1], order)
        self.assertEqual(mp.profile_choice(ktq)[1], ["libr4d_nemochonk", "nano_r4d", "ktqi", *order[1:]])
        for quant in ("ktq", "exl3"):
            self.rad(arch="mistrallarge5", quant=quant, layers=72, width=3072, layer_alias="72")
            for choice in ("", "auto", "ktq"):
                decision, override, home = self.choose(ktq, choice)
                self.assertEqual((decision["selected"], decision["fixed"], override, home), ("ktq", True, None, ""))
            with self.assertRaisesRegex(ValueError, "requires the KTQ"):
                self.choose(ktq, "off")
            for preset in (stock, flash):
                with self.assertRaisesRegex(ValueError, "KTQ"):
                    self.choose(preset)
        self.rad(arch="mistrallarge5", layers=72, width=3072)
        with self.assertRaisesRegex(ValueError, "Nano or Flash"):
            self.choose(flash)
        self.rad(arch="mistrallarge5", layers=92, width=5632, layer_alias="92")
        with self.assertRaisesRegex(ValueError, "Nano or Flash"):
            self.choose(stock)
        with self.assertRaisesRegex(ValueError, "KTQ"):
            self.choose(ktq)
        for choice in ("", "auto", "off"):
            _, override, home = self.choose(flash, choice)
            self.assertEqual((override or mp.profile_choice(flash)[1], home), (order, ""))
        self.rad(arch="qwen4exp", quant="ktq")
        rdna3 = self.root / "rdna3"
        (rdna3 / "kernels").mkdir(parents=True)
        (rdna3 / "kernels/libr3d.dll").touch()
        for preset in (ktq, flash):
            with self.assertRaisesRegex(ValueError, "NemoChonk"):
                self.choose(preset)
            with self.assertRaisesRegex(ValueError, "RDNA4"):
                mp.resolve(self.path, preset, self.root, homes=[rdna3])

    def test_tp4lab_flash_is_directive_only(self):
        folder = WIN / "profiles"
        tp4 = (folder / "nemochonk-flash-iq3r-4card.yaml").read_text(encoding="utf-8")
        flash = (folder / "nemochonk-flash-4card.yaml").read_text(encoding="utf-8")
        order = ["nano_r4d", "libr4d", "libgeneric", "libavx", "libref"]
        self.assertEqual(mp.profile_choice(tp4), ("tp4lab", order))
        self.rad(arch="mistrallarge5", quant="w8a8_fwht128", model="mistrallarge5", layers=92, width=5632,
                 layer_alias="92")
        for choice in ("", "auto", "tp4lab"):
            decision, override, home = self.choose(tp4, choice)
            self.assertEqual((decision["selected"], decision["fixed"], override, home), ("tp4lab", True, order, "tp4lab"))
        for choice in ("off", "radiance", "mesh"):
            with self.assertRaisesRegex(ValueError, "requires the tp4lab"):
                self.choose(tp4, choice)
        # The same claim never selects the second DLL on its own.
        for choice in ("", "auto", "off"):
            self.assertNotEqual(self.choose(flash, choice)[2], "tp4lab")
        self.assertEqual(self.choose(flash, "tp4lab")[2], "tp4lab")
        self.rad(arch="mistrallarge5", model="mistrallarge5", layers=72, width=3072)
        with self.assertRaisesRegex(ValueError, "92 layers"):
            self.choose(tp4)
        self.rad(arch="mistrallarge5", quant="ktq", layers=92, width=5632)
        with self.assertRaisesRegex(ValueError, "KTQ"):
            self.choose(tp4)
        self.rad()
        with self.assertRaisesRegex(ValueError, "NemoChonk"):
            self.choose(tp4)
        self.patch("tp4lab", arch="mistrallarge5", kernel="fast")
        self.assertNotIn("tp4lab", [r["id"] for r in mp.installed(self.root)])

    def test_mesh_nano_requires_the_dflash2_drafter(self):
        folder = WIN / "profiles"
        plain = (folder / "nemochonk-nano-2card.yaml").read_text(encoding="utf-8")
        flash = (folder / "nemochonk-flash-pruned-iq3r-gptq-4card.yaml").read_text(encoding="utf-8")
        self.assertIn("expert-split: width", flash)
        self.assertIn("expert-profile: nemochonk-flash-expert-profile.json", flash)
        for count in (1, 2):
            nano = (folder / f"nemochonk-nano-iq2r-xl-df2-{count}card.yaml").read_text(encoding="utf-8")
            self.rad(arch="mistrallarge5", model="mistrallarge5", layers=72, width=3072, draft="DFlash2DraftModel")
            self.assertEqual("# brilliance-env: RADIANCE_ML5_WRN_FUSE=0" in nano, count == 2)
            self.assertIn("vision-tower-placement: ram", nano)
            decision, order, home = self.choose(nano)
            self.assertEqual((decision["selected"], order[0], home), ("mesh", "libr4d_mesh", "mesh"))
            with self.assertRaisesRegex(ValueError, "DFlash2"):
                self.choose(plain)
            with self.assertRaisesRegex(ValueError, "92 layers"):
                self.choose(flash)
            for layers in (72, 92):
                self.rad(arch="mistrallarge5", model="mistrallarge5", layers=layers)
                with self.assertRaisesRegex(ValueError, "Nano DFlash2"):
                    self.choose(nano)
            self.assertEqual(self.choose(flash)[2], "mesh")

    def test_mesh_is_directive_only_and_puts_its_kernels_first(self):
        stock = ["nano_r4d", "libr4d", "spechub", "libgeneric", "libavx", "libref"]
        order = ["libr4d_mesh"] + stock
        body = "server:\n  kernels: %s\nmodels:\n  flash:\n    tp: 4\n"
        mesh = "# brilliance-plugin: mesh\n" + body % ",".join(order)
        self.assertEqual(mp.profile_choice(mesh), ("mesh", order))
        flash = dict(arch="mistrallarge5", quant="w8a8_fwht128", model="mistrallarge5", layers=92, width=5632,
                     layer_alias="92")
        self.rad(**flash)
        pruned = (WIN / "profiles/nemochonk-flash-pruned-4card.yaml").read_text(encoding="utf-8")
        decision, kernels, home = self.choose(pruned)
        self.assertEqual((decision["selected"], kernels[0], home), ("mesh", "libr4d_mesh", "mesh"))
        self.assertIn("vision-tower-placement: ram", pruned)
        self.assertIn("num-speculative-tokens: 3", pruned)
        self.assertIn("deterministic: false", pruned)
        self.assertIn("draft-expert-placement: vram", pruned)
        self.assertTrue((WIN / "profiles/nemochonk-flash-expert-profile.json").is_file())
        # nano_r4d ahead of libr4d_mesh, or no libr4d_mesh, is put right.
        for kernels in (order, stock, stock[:1] + ["libr4d_mesh"] + stock[1:]):
            source = "# brilliance-plugin: mesh\n" + body % ",".join(kernels)
            for choice in ("", "auto", "mesh"):
                decision, override, home = self.choose(source, choice)
                self.assertEqual((decision["selected"], decision["fixed"], override, home),
                                 ("mesh", True, order, "mesh"))
        for choice in ("off", "radiance", "tp4lab"):
            with self.assertRaisesRegex(ValueError, "requires the mesh"):
                self.choose(mesh, choice)
        # The same claim never selects this DLL on its own, and its kernels never run under another one.
        plain = body % ",".join(stock)
        for choice in ("", "auto", "off"):
            self.assertNotEqual(self.choose(plain, choice)[2], "mesh")
        with self.assertRaisesRegex(ValueError, "only with the mesh"):
            self.choose(body % ",".join(order))
        self.assertEqual(self.choose(plain, "mesh")[1:], (order, "mesh"))
        self.rad(arch="mistrallarge5", model="mistrallarge5", layers=72, width=3072)
        with self.assertRaisesRegex(ValueError, "92 layers"):
            self.choose(mesh)
        self.rad(arch="mistrallarge5", quant="ktq", layers=92, width=5632)
        with self.assertRaisesRegex(ValueError, "KTQ"):
            self.choose(mesh)
        self.patch("mesh", arch="mistrallarge5", kernel="fast")
        self.assertNotIn("mesh", [r["id"] for r in mp.installed(self.root)])

    def test_looper_is_profile_only_and_preserves_kernel_discovery(self):
        self.patch()
        self.patch("looper")
        self.patch("masquerade", kernel="loopk")
        (self.root / "share/radiance-masquerade/kernels/loopk.dll").touch()
        for name in ("flashnext-2card-looper", "flashnext-4card-looper", "qwen4-35b-1card-df2-hc-cascade"):
            with self.subTest(name=name):
                source = (WIN / "profiles" / (name + ".yaml")).read_text(encoding="utf8")
                qwen4 = name.startswith("qwen4")
                self.rad(layers=48 if qwen4 else 40, width=2560 if qwen4 else 2048)
                with self.assertRaisesRegex(ValueError, "This Looper preset needs"):
                    self.choose(source)
                self.rad(model="qwen4_moe" if qwen4 else "qwen4_exp",
                         layers=40 if qwen4 else 48, width=2048 if qwen4 else 2560)
                for choice in ("", "auto", "looper"):
                    decision, order, home = self.choose(source, choice)
                    self.assertEqual((decision["selected"], order, home), ("looper", None, ""))
                    self.assertEqual([r["id"] for r in decision["choices"]], ["looper"])
                    self.assertFalse(decision["required"])
                    self.assertTrue(decision["fixed"])
                for choice in ("qwen4", "off", "second", "opencast"):
                    with self.assertRaisesRegex(ValueError, "requires Looper"):
                        self.choose(source, choice)
                local = source.replace("D:/models/hf/", self.root.as_posix() + "/hf/")
                profile = catalog.Profile(WIN / "profiles" / (name + ".yaml"), name, "Built-in", None)
                downloads = profile.info([], self.root, local)["downloads"]
                self.assertEqual([d["kind"] for d in downloads], ["model", "adapter", "adapter"])
                for download in downloads:
                    self.assertRegex(download["revision"], r"^[a-f0-9]{40}$")
                missing, _ = catalog.companion_plan(local, downloads, None, None, self.root)
                self.assertEqual([d["kind"] for d in missing], ["adapter", "adapter"])
                self.assertEqual(Path(missing[0]["file"]).with_suffix(".json").name, missing[1]["file"])
        stock = "# looper-mode: hc-cascade\n"
        self.assertEqual([r["id"] for r in self.choose(stock)[0]["choices"]], ["qwen4", "second"])
        for name in ("looper", "loopk", "opencast"):
            with self.assertRaises(ValueError):
                self.choose(stock, name)

    def test_looper_off_keeps_schema_and_rejects_incompatible_models_and_rdna3(self):
        source = ("server:\n  kernels: libr4d,loopk\nmodels:\n  a:\n    plugin-options:\n"
                  "      qwen4exp_fp8:\n        looper-mode: 'off'\n")
        self.assertEqual(self.choose(source)[0]["selected"], "looper")
        self.assertIsNone(self.choose(source)[1])
        kdir = self.root / "stock/kernels"
        kdir.mkdir(parents=True)
        (kdir / "libr3d.dll").touch()
        with self.assertRaisesRegex(ValueError, "RDNA4"):
            mp.resolve(self.path, source, self.root, homes=[kdir.parent])
        for arch, quant in (("ernie55", ""), ("qwen4exp", "ktq")):
            self.rad(arch, quant)
            with self.assertRaisesRegex(ValueError, "compatible Flash-Next"):
                self.choose(source)

    def test_container_folder_is_not_a_plugin_home(self):
        (self.root / "brilliance-plugin.json").write_text("{}", encoding="utf8")
        self.patch(kernel="../fast")
        self.patch("opencast")
        self.assertEqual([r["id"] for r in self.choose()[0]["choices"]], ["qwen4"])
        self.path.write_bytes(b"RAD1")
        self.assertFalse(self.choose()[0]["choices"])
        with self.assertRaises(ValueError):
            self.choose(plugin="qwen4")

    def test_bounded_reads(self):
        h = list(mp.HEADER.unpack(self.path.read_bytes()[:mp.HEADER.size]))
        for i in (3, 8, 11, 16, 17):
            bad = h.copy()
            bad[i] = 2**63
            with self.path.open("r+b") as stream:
                stream.write(mp.HEADER.pack(*bad))
            self.assertFalse(self.choose()[0]["choices"])

    def test_dashboard_shims_reach_one_canonical_engine_module(self):
        from engine import ktq_packs, model_plugins as canonical
        import ktq_packs as shim_packs

        self.assertIs(mp, canonical)
        self.assertEqual(Path(mp.__file__).resolve(), (WIN / "engine" / "model_plugins.py").resolve())
        self.assertIs(shim_packs, ktq_packs)
        self.assertEqual(Path(ktq_packs.__file__).resolve(), (WIN / "engine" / "ktq_packs.py").resolve())

    def test_standalone_engine_resolver_in_isolated_python(self):
        # Only root/engine and stdlib exist here: no dashboard/, no user_data/, no PYTHONPATH.
        cwd = self.root
        isolated = cwd / "isolated"
        engine = isolated / "engine"
        engine.mkdir(parents=True)
        for name in ("__init__.py", "model_header.py", "ktq_packs.py", "model_plugins.py"):
            shutil.copyfile(WIN / "engine" / name, engine / name)
        model = isolated / "model.rad"
        self.path.replace(model)
        self.path = model
        self.rad(quant="gguf_ftype_15")  # Outside the built-in qwen4 claim.
        self.root = isolated  # patch() installs the developer manifest under the isolated root.
        self.patch(quant="gguf_ftype_15")
        config = isolated / "profile.yaml"
        config.write_text("server:\n  host: 127.0.0.1\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(engine / "model_plugins.py"),
             str(model), str(config), "-"],
            capture_output=True, text=True, cwd=str(cwd), check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        decision = json.loads(proc.stdout)
        self.assertEqual(decision["provider"], "radiance")
        self.assertEqual(decision["selected"], "second")
        self.assertEqual(decision["kernels"][0], "fast")
        self.assertEqual(decision["home"], "second")


def load_sandbox_profile():
    spec = importlib.util.spec_from_file_location("sandbox_profile", WIN / "tools" / "sandbox_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sandbox_entries(text):
    return {m.group(1) for m in re.finditer(r"(?m)^  (\S+):.*# profiles/", text)}


class SandboxProfiles(unittest.TestCase):
    def setUp(self):
        self.sp = load_sandbox_profile()

    def test_tiered_experts_adapt_except_glm_defaults_and_fixed_choices(self):
        # Single-process GLM avoids file reads. Base PPC favors first-token latency.
        # MTP favors total request time. The separate PPC decode profile stays dynamic.
        fixed = {"glm53-flash-4card", "glm53-flash-4card-ppc", "glm53-flash-4card-ppc-decode-mtp"}
        for path in (WIN / "profiles").rglob("*.yaml"):
            if path.name == "sandbox.yaml":
                continue  # Generated fleet, checked separately against the source profiles.
            _, body, _ = self.sp.blocks(path)
            settings = dict(re.findall(r"(?m)^    ([\w-]+):[ \t]+([^\s#]+)", "\n".join(body)))
            if settings.get("placement") != "expert_tiered":
                continue
            with self.subTest(profile=path.name):
                base = path.stem.removesuffix("-stream").removesuffix("-b32")
                opt_in = path.stem.endswith(("-pinned-fixed", "-stream-fixed", "-disk-fixed"))
                expected = "true" if opt_in or base in fixed else "false"
                self.assertEqual(settings.get("deterministic", "false"), expected)

    def test_loader_skipped_dlls_match_sandbox_exclusions(self):
        cpp = (WIN.parent / "core/plugin/loader.cpp").read_text(encoding="utf-8")
        m = re.search(r"if \(hierarchy\.empty\(\) && \((.*?)\)\) continue;", cpp, re.S)
        self.assertIsNotNone(m)
        skipped = set(re.findall(r'"([^"]+)\.dll"', m.group(1)))
        self.assertEqual(skipped, set(self.sp.EMPTY_HIERARCHY_SKIPS))

    def test_shipped_sandbox_drops_dependents_and_keeps_standalone(self):
        entries = sandbox_entries(self.sp.render())
        dropped = {
            "nemochonk-nano-ktq-2card", "nemochonk-nano-ktq-2card-mtp",
            "muse-glimmer-1.5-30b-ktq-1card", "muse-glimmer-1.5-30b-ktq-2card",
            "muse-glimmer-1.5-30b-ktq-2card-h700", "muse-glimmer-1.5-30b-ktq-2card-m555",
            "muse-glimmer-1.5-30b-ktq-2card-m595",
            "muse-glimmer-1.5-30b-ktq-1card-m595",
            "nemosand-nano-2card", "nemosand-nano-2card-long", "nemosand-nano-2card-no-draft",
            "ernie55-2card-iqr", "qwen4-35b-2card-df2-fixed-q4p",
        }
        self.assertFalse(dropped & entries, sorted(dropped & entries))
        # Libraries the empty hierarchy does discover (ktqi, nano_r4d, libr4d_bailing,
        # libr4d_hy4flash) and non-KTQ Glimmer keep their entries.
        kept = {
            "glm53-flash-4card",
            "nemochonk-nano-2card", "ling-sante-exl3-m300-2card", "hy41-ktq-2card",
            "qwen4-35b-1card-ktq-m464", "muse-glimmer-1.5-30b-2card",
            "muse-glimmer-1.5-30b-u5-1card", "minicpm5-2b-1card",
        }
        self.assertTrue(kept.issubset(entries), sorted(kept - entries))

    def test_synthetic_profiles_and_no_false_drops(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        saved = self.sp.PROFILES
        self.addCleanup(setattr, self.sp, "PROFILES", saved)
        self.sp.PROFILES = str(folder)

        def write(name, model, kernels=None, extra_server=""):
            server = "server:\n  host: 127.0.0.1\n"
            if kernels:
                server += "  kernels: " + kernels + "\n"
            server += extra_server
            (folder / f"{name}.yaml").write_text(
                server + f"models:\n  {name}:\n    model: {model}\n    tp: 1\n", encoding="utf-8")

        write("nano-ktq-explicit", "D:/m/nano.rad",
              "libr4d_nemochonk,nano_r4d,ktqi,libr4d", "  process-per-card: false\n")
        write("muse-ktq-kernels", "D:/m/other-name.rad", "ktqi,libr4d_museglimmer,libr4d")
        write("muse-ktq-auto", "D:/m/Muse-Glimmer-1.5-KTQ/model.rad")
        write("muse-native", "D:/m/muse-glimmer-1.5-30b/model.rad")
        write("pearce-oneproc", "D:/m/ds.rad", "pearce_r4d,libr4d,spechub",
              "  process-per-card: false\n")
        write("ling-exl3", "D:/m/ling.rad", "libr4d,libavx,ktqi,libr4d_bailing")
        write("hy41-ktq", "D:/m/hy4.rad", "libr4d,ktqi,libr4d_hy4flash,libavx,spechub")
        entries = sandbox_entries(self.sp.render())
        self.assertEqual(entries, {"muse-native", "ling-exl3", "hy41-ktq"})


if __name__ == "__main__":
    unittest.main()
