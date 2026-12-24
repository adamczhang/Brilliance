"""Container metadata selection and patch precedence without a device or plugin execution."""
import json
from pathlib import Path
import sys
import tempfile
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
        self.assertEqual(self.choose()[0]["choices"], [])
        self.assertIn("RDNA4", self.choose()[0]["off_warning"])

    def test_effective_kernel_homes_override_launcher_location(self):
        rdna3, rdna4 = self.root / "external", self.root / "stock"
        for home, name in [(rdna3, "libr3d.dll"), (rdna4, "libr4d.dll")]:
            (home / "kernels").mkdir(parents=True)
            (home / "kernels" / name).touch()
        self.assertEqual(mp.resolve(self.path, "", self.root, homes=[rdna3])[0]["choices"], [])
        self.assertEqual(mp.resolve(self.path, "", self.root, homes=[rdna4])[0]["selected"], "qwen4")
        with self.assertRaisesRegex(ValueError, "RDNA3 and RDNA4"):
            mp.resolve(self.path, "", self.root, homes=[rdna4, rdna3])

    def test_installed_package_wins_over_neighboring_source_build(self):
        self.root = self.root / "win"
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr3d.dll").touch()
        (self.root / "bin").mkdir(parents=True)
        (self.root / "bin/radiance.exe").touch()
        self.assertEqual(self.choose()[0]["selected"], "qwen4")
        self.assertEqual(self.choose(plugin="off")[1][0], "libr4d")

    def test_model_geometry_and_quant_are_not_filename_guesses(self):
        self.assertEqual(self.choose()[0]["selected"], "qwen4")
        self.rad(model="qwen4_exp", layers=48)
        self.assertFalse(self.choose()[0]["choices"])
        self.rad(quant="ktq", scheme=b"ktqi")
        self.assertEqual(self.choose()[0]["selected"], "ktq")
        with self.assertRaises(ValueError):
            self.choose(plugin="qwen4")

    def test_mixed_experts(self):
        self.rad("hyv4flash", model="hy_v4_flash", scheme=b"exl3i")
        self.assertIn("ktqi", self.choose()[1])
        self.assertNotIn("ktqi", self.choose(plugin="off")[1])
        self.assertIn("EXL3", self.choose(plugin="off")[0]["off_warning"])
        self.rad("bailinghybrid", quant="exl3")
        self.assertEqual(self.choose()[0]["selected"], "ktq")
        self.rad("bailinghybrid")
        self.assertFalse(self.choose()[0]["choices"])

    def test_glimmer_ktq_adds_its_delta_kernels_when_installed(self):
        # radiance-ktq r0.7.7's museglimmer_ktq needs ktqi and libr4d_museglimmer; an explicit list
        # loads only what it names, so the delta library follows ktqi when a kernel home has it.
        self.root = self.root / "win"
        self.rad("museglimmer", quant="ktq", model="muse_glimmer", scheme=b"ktqi")
        self.assertEqual(self.choose()[1], [*mp.STANDARD, "ktqi"])
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr4d_museglimmer.dll").touch()
        decision, order, home = self.choose()
        self.assertEqual((decision["selected"], order, home), ("ktq", [*mp.STANDARD, "ktqi", "libr4d_museglimmer"], ""))
        self.assertNotIn("libr4d_museglimmer", self.choose(plugin="off")[1])
        # An explicit profile list is kept as written, and other KTQ architectures are unchanged.
        self.assertIsNone(self.choose("server:\n  kernels: libr4d,ktqi\n")[1])
        self.rad("bailinghybrid", quant="ktq", scheme=b"ktqi")
        self.assertEqual(self.choose()[1], [*mp.STANDARD, "ktqi"])
        external = self.root / "external"
        (external / "kernels").mkdir(parents=True)
        (external / "kernels" / "libr4d.dll").touch()
        self.rad("museglimmer", quant="ktq", model="muse_glimmer", scheme=b"ktqi")
        self.assertEqual(mp.resolve(self.path, "", self.root, homes=[external])[1], [*mp.STANDARD, "ktqi"])

    def test_ling_ktq_adds_libr4d_bailing_when_installed(self):
        # radiance-ktq r0.7.0's bailing_ktq fuses its grouped router through libr4d_bailing.
        self.root = self.root / "win"
        self.rad("bailinghybrid", quant="exl3", model="bailing_hybrid", scheme=b"exl3i")
        self.assertEqual(self.choose()[1], [*mp.STANDARD, "ktqi"])
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr4d_bailing.dll").touch()
        (kernels / "libr4d_museglimmer.dll").touch()
        decision, order, home = self.choose()
        self.assertEqual((decision["selected"], order, home), ("ktq", [*mp.STANDARD, "ktqi", "libr4d_bailing"], ""))
        self.assertNotIn("libr4d_bailing", self.choose(plugin="off")[1])
        # The shipped Ling exl3 presets name it in their own lists.
        for name in ("ling-sante-exl3-m300-2card", "ling-sante-exl3-m300-2card-depth2", "ling-sante-exl3-m300-4card"):
            source = (WIN / f"profiles/{name}.yaml").read_text(encoding="utf-8")
            self.assertEqual(mp.profile_choice(source)[1], ["libr4d", "libavx", "ktqi", "libr4d_bailing"], name)

    def test_nemosand_requires_the_joined_container_and_adapter(self):
        self.rad("nemosand", quant="ktq", model="nemosand", scheme=b"ktqi", layers=40, width=3072)
        for suffix in ("2card", "2card-long", "2card-no-draft", "4card", "4card-no-draft"):
            source = (WIN / f"profiles/nemosand-nano-{suffix}.yaml").read_text(encoding="utf-8")
            self.assertEqual(self.choose(source)[0]["selected"], "nemosand")
            with self.assertRaises(ValueError):
                self.choose(source.replace("sand_mem,", ""))
        self.rad("mistrallarge5", quant="ktq", model="mistrallarge5", scheme=b"ktqi", layers=40, width=3072)
        with self.assertRaises(ValueError):
            self.choose(source)

    def test_nemochonk_ktq_adds_libr4d_nemochonk_when_installed(self):
        # Without a NemoChonk preset the generic KTQ path still loads nemochonk_ktq's delta kernels.
        self.root = self.root / "win"
        self.rad("mistrallarge5", quant="ktq", model="mistrallarge5", scheme=b"ktqi", layers=72, width=3072)
        self.assertEqual(self.choose()[1], [*mp.STANDARD, "ktqi"])
        kernels = self.root.parent / "build-win/hip/radiance_home/kernels"
        kernels.mkdir(parents=True)
        (kernels / "libr4d_nemochonk.dll").touch()
        decision, order, home = self.choose()
        self.assertEqual((decision["selected"], order, home), ("ktq", [*mp.STANDARD, "ktqi", "libr4d_nemochonk"], ""))
        self.assertNotIn("libr4d_nemochonk", self.choose(plugin="off")[1])

    def test_multiple_choices_require_selection(self):
        self.patch()
        self.assertTrue(self.choose()[0]["required"])
        for choice in ("", "auto"):
            with self.assertRaisesRegex(ValueError, "second"):
                mp.validate(self.path, "", self.root, choice)
        _, order, home = self.choose(plugin="second")
        self.assertEqual((order[0], home), ("fast", "second"))
        self.assertFalse(self.choose(plugin="off")[0]["required"])

    def test_profile_and_command_precedence(self):
        self.patch()
        profile = "server:\n  kernels: libr4d_qwen4,libr4d,spechub\n"
        self.assertEqual(self.choose(profile)[1:], (None, ""))
        self.assertEqual(self.choose(profile, "off")[1], ["libr4d", "spechub"])
        self.assertEqual(self.choose("# brilliance-plugin: second\n" + profile)[1],
                         ["fast", "libr4d", "spechub"])
        self.assertTrue(self.choose(profile, "auto")[0]["required"])
        self.assertEqual(self.choose("# brilliance-plugin: second\n" + profile, "qwen4")[1][0],
                         "libr4d_qwen4")

    def test_shipped_qwen4_defaults_and_auto_override(self):
        for name in ("2card-df2", "iq8r-df2-2card", "2card-df2-fixed", "1card-df2-fixed",
                     "1card-df2", "1card-16g", "1card-mtp"):
            source = (WIN / "profiles" / f"qwen4-35b-{name}.yaml").read_text(encoding="utf8")
            with self.subTest(name=name):
                standard = "2card" in name or "fixed" in name
                self.assertEqual(self.choose(source)[0]["selected"], "off" if standard else "qwen4")
                self.assertEqual(self.choose(source, "auto")[0]["selected"], "qwen4")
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

    def test_coder_is_explicit_and_does_not_override_stock_qwen(self):
        preset = (WIN / "profiles/flashnext-coder-gguf-1card.yaml").read_text(encoding="utf-8")
        self.assertEqual(mp.profile_choice(preset)[1][0], "q4g_kernels")
        with self.assertRaisesRegex(ValueError, "IQ1_M"):
            self.choose(preset)
        self.rad(quant="gguf", layers=48, width=2560)
        for choice in ("", "auto", "q4g"):
            decision, order, home = self.choose(preset, choice)
            self.assertEqual((decision["selected"], decision["fixed"], order, home), ("q4g", True, None, ""))
        for choice in ("off", "qwen4", "looper"):
            with self.assertRaisesRegex(ValueError, "requires the GGUF"):
                self.choose(preset, choice)
        with self.assertRaisesRegex(ValueError, "Coder GGUF profile"):
            self.choose()
        self.rad(quant="gguf", layers=40)
        with self.assertRaisesRegex(ValueError, "IQ1_M"):
            self.choose(preset)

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
        for choice in ("", "tp4lab"):
            decision, override, home = self.choose(tp4, choice)
            self.assertEqual((decision["selected"], decision["fixed"], override, home), ("tp4lab", True, order, "tp4lab"))
        for choice in ("off", "auto", "ktq", "mesh"):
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
            for choice in ("", "mesh"):
                decision, override, home = self.choose(source, choice)
                self.assertEqual((decision["selected"], decision["fixed"], override, home),
                                 ("mesh", True, order, "mesh"))
        for choice in ("off", "auto", "ktq", "tp4lab"):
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


if __name__ == "__main__":
    unittest.main()
