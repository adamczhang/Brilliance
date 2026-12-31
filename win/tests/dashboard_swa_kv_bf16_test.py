"""Desktop opt-in BF16 sliding-window KV for Glimmer INT8 profiles, host only.

One Desktop checkbox (`swa_kv`, a strict boolean defaulting to False) opts into BF16
sliding-window KV without manual plugin selection. Profile.info exposes the scoped
`swa_kv_plugin` only for eligible single-model Glimmer INT8 profiles with no existing
plugin-options; Profile.tuned adds only that plugin option to a temporary launch copy,
leaving dtype and the shipped profiles unchanged.
"""
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "tests"))
sys.path.insert(0, str(WIN / "dashboard"))
from catalog import Profile, models_in  # noqa: E402
from dashboard import Dashboard  # noqa: E402
from dashboard_fixture import install_manager  # noqa: E402
from user_data import UserData  # noqa: E402

NATIVE_IQ8R = "muse-glimmer-1.5-30b-2card"
KTQ_1CARD = "muse-glimmer-1.5-30b-ktq-1card-m595"
BF16_2CARD = "muse-glimmer-1.5-30b-ktq-2card-m595"
MODEL = "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"
NATIVE_PLUGIN = "museglimmer"
KTQ_PLUGIN = "museglimmer_ktq"
OPTION = "swa-kv-bf16"
R9700 = {"bus": 3, "name": "AMD Radeon AI PRO R9700", "bytes": 32 * 1024**3, "integrated": False}


def connected_engine(options, win, user=None):
    """Inert fixture roots stand in for a connected engine; production validation stays strict."""
    root = Path(win)
    (root / "bin").mkdir(exist_ok=True)
    (root / "bin/radiance.exe").touch()
    return {"connected": True, "root": str(root),
            "exe": str(getattr(options, "exe", None) or root / "bin/radiance.exe"),
            "selection": None, "installation": str(root), "source": "packaged", "reason": "", "detail": ""}


def shipped(name):
    path = WIN / "profiles" / f"{name}.yaml"
    return Profile(path, "Built-in", "Built-in test", None), path.read_text(encoding="utf-8-sig")


def info(profile, source):
    return profile.info((), WIN, source)


def dtype_lines(config):
    return [line.strip() for line in config.splitlines() if re.match(r"^    kv-cache-dtype:\s*", line)]


def plugin_options(config):
    """The model entry's plugin-options (flow or block YAML), without a YAML dependency."""
    lines = config.splitlines()
    result = {}
    for i, line in enumerate(lines):
        head = re.fullmatch(r"    plugin-options:\s*(\{.*\})?\s*(?:#.*)?", line)
        if not head:
            continue
        if head[1]:
            for arch, body in re.findall(r"([\w-]+)\s*:\s*\{([^{}]*)\}", head[1]):
                result[arch] = {k.strip(): v.strip().strip("\"'") for k, v in
                                (pair.split(":", 1) for pair in body.split(",") if ":" in pair)}
            continue
        j = i + 1
        while j < len(lines):
            arch = re.fullmatch(r"      ([\w-]+):\s*(\{.*\})?\s*(?:#.*)?", lines[j])
            if arch:
                if arch[2]:
                    body = arch[2][1:-1]
                    result[arch[1]] = {k.strip(): v.strip().strip("\"'") for k, v in
                                       (pair.split(":", 1) for pair in body.split(",") if ":" in pair)}
                else:
                    opts, k = {}, j + 1
                    while k < len(lines):
                        opt = re.fullmatch(r"        ([\w-]+):\s*(.*?)\s*(?:#.*)?", lines[k])
                        if opt:
                            opts[opt[1]] = opt[2].strip().strip("\"'")
                            k += 1
                        elif not lines[k].strip() or lines[k].lstrip().startswith("#"):
                            k += 1
                        else:
                            break
                    result[arch[1]] = opts
                    j = k
                    continue
            elif lines[j].strip() and not lines[j].lstrip().startswith("#"):
                break
            j += 1
    return result


def synthetic(model="muse-glimmer-1.5-30b", dtype="i8", extra=""):
    dtype_line = f"    kv-cache-dtype: {dtype}\n" if dtype else ""
    return (f"models:\n  {model}:\n    model: D:/models/{model}.rad\n"
            f"    tp: 1\n{dtype_line}{extra}")


class ShippedProfileTests(unittest.TestCase):
    def test_native_iq8r_and_ktq_1card_m595_offer_their_own_plugin(self):
        for name, plugin in ((NATIVE_IQ8R, NATIVE_PLUGIN), (KTQ_1CARD, KTQ_PLUGIN)):
            with self.subTest(profile=name):
                profile, source = shipped(name)
                self.assertEqual(info(profile, source)["entries"][0].get("swa_kv_plugin"), plugin)
                self.assertEqual(dtype_lines(source), ["kv-cache-dtype: i8"])
                base = profile.tuned(source, None, None)
                self.assertEqual(profile.tuned(source, None, None, False), base)
                self.assertEqual(plugin_options(base), {})
                opted = profile.tuned(source, None, None, True)
                self.assertEqual(plugin_options(opted), {plugin: {OPTION: "true"}})
                self.assertEqual(dtype_lines(opted), dtype_lines(source))
                # Only the scoped plugin option is added to the temporary launch copy.
                self.assertEqual([line for line in base.splitlines() if line not in opted.splitlines()], [])
                added = [line for line in opted.splitlines() if line not in base.splitlines()]
                self.assertTrue(added)
                self.assertTrue(all("plugin-options" in line or OPTION in line or line.strip() == f"{plugin}:"
                                    for line in added))
                self.assertEqual(opted.count(OPTION), 1)
                self.assertEqual(profile.path.read_text(encoding="utf-8-sig"), source)

    def test_2card_m595_bf16_is_unchanged_and_refuses_opt_in(self):
        profile, source = shipped(BF16_2CARD)
        self.assertFalse(info(profile, source)["entries"][0].get("swa_kv_plugin"))
        self.assertEqual(dtype_lines(source), ["kv-cache-dtype: bf16"])
        base = profile.tuned(source, None, None)
        self.assertEqual(profile.tuned(source, None, None, False), base)
        self.assertEqual(plugin_options(base), {})
        self.assertNotIn(OPTION, base)
        with self.assertRaises(ValueError):
            profile.tuned(source, None, None, True)
        self.assertEqual(profile.path.read_text(encoding="utf-8-sig"), source)

    def test_shipped_glimmer_inventory_is_consistent(self):
        for path in sorted((WIN / "profiles").glob("muse-glimmer-*.yaml")):
            with self.subTest(profile=path.name):
                source = path.read_text(encoding="utf-8-sig")
                entry = info(Profile(path, "Built-in", "Built-in test", None), source)["entries"][0]
                dtype = [line.split(":", 1)[1].strip() for line in dtype_lines(source)]
                self.assertEqual(len(dtype), 1, path.name)
                if dtype[0] == "i8" and not plugin_options(source):
                    self.assertEqual(entry.get("swa_kv_plugin"),
                                     KTQ_PLUGIN if "ktq" in path.name.lower() else NATIVE_PLUGIN, path.name)
                else:
                    self.assertFalse(entry.get("swa_kv_plugin"), path.name)


class EligibilityTests(unittest.TestCase):
    def profile(self, source):
        return Profile(WIN / "profiles/synthetic-test.yaml", "Built-in", "Built-in test", None)

    def test_only_eligible_single_model_glimmer_int8_profiles_offer_the_plugin(self):
        two_models = ("models:\n  a:\n    model: D:/models/muse-glimmer-a.rad\n    kv-cache-dtype: i8\n"
                      "  b:\n    model: D:/models/muse-glimmer-b.rad\n    kv-cache-dtype: i8\n")
        cases = (
            ("native i8", synthetic(), NATIVE_PLUGIN),
            ("ktq i8", synthetic(model="muse-glimmer-1.5-30b-ktq", dtype="i8"), KTQ_PLUGIN),
            ("absent dtype", synthetic(dtype=""), None),
            ("unsupported dtype", synthetic(dtype="fp8"), None),
            ("bf16 dtype", synthetic(dtype="bf16"), None),
            ("non-Glimmer i8", synthetic(model="qwen4-35b-a3b"), None),
            ("existing option", synthetic(extra=f"    plugin-options: {{{NATIVE_PLUGIN}: {{{OPTION}: false}}}}\n"), None),
            ("other options", synthetic(extra="    plugin-options: {other: {key: value}}\n"), None),
            ("two models", two_models, None),
        )
        for label, source, plugin in cases:
            with self.subTest(case=label):
                profile = self.profile(source)
                self.assertEqual(info(profile, source)["entries"][0].get("swa_kv_plugin"), plugin)
                if len(list(models_in(source.splitlines()))) != 1:
                    with self.assertRaises(ValueError):
                        profile.tuned(source, None, None, False)
                    with self.assertRaises(ValueError):
                        profile.tuned(source, None, None, True)
                    continue
                self.assertEqual(profile.tuned(source, None, None, False), profile.tuned(source, None, None))
                if plugin is None:
                    with self.assertRaises(ValueError):
                        profile.tuned(source, None, None, True)
                    plain = profile.tuned(source, None, None, False)
                    # Existing plugin options are preserved, not replaced or dropped.
                    self.assertEqual(plugin_options(plain), plugin_options(source))
                    if OPTION not in source:
                        self.assertNotIn(OPTION, plain)
                else:
                    self.assertEqual(plugin_options(profile.tuned(source, None, None, True)),
                                     {plugin: {OPTION: "true"}})

    def test_tuned_takes_a_strict_boolean(self):
        profile, source = shipped(KTQ_1CARD)
        for bad in ("true", "false", 1, 0, KTQ_PLUGIN, ["true"]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    profile.tuned(source, None, None, bad)


@contextmanager
def package(profiles):
    with tempfile.TemporaryDirectory(dir=os.environ.get("RAD_TEST_TMPDIR")) as scratch:
        root = Path(scratch)
        win = root / "package"
        (win / "profiles").mkdir(parents=True)
        (win / "libexec/brilliance").mkdir(parents=True)
        for name, text in profiles.items():
            (win / f"profiles/{name}.yaml").write_text(text, encoding="utf-8")
        (win / "libexec/brilliance/recommended.json").write_text(json.dumps({"recommended": []}), encoding="utf-8")
        yield root, win


@unittest.skipUnless(os.name == "nt", "Windows paths and launcher arguments")
class DashboardSwaKvTests(unittest.TestCase):
    def setUp(self):
        named = {name: shipped(name)[1] for name in (NATIVE_IQ8R, KTQ_1CARD, BF16_2CARD)}
        named["qwen4-i8"] = synthetic(model="qwen4-35b-a3b", dtype="i8")
        self.stack = package(named)
        self.root, self.win = self.stack.__enter__()
        self.addCleanup(self.stack.__exit__, None, None, None)
        reference = re.search(r"(?m)^    model: brl://hf/(.+)$", named[KTQ_1CARD])[1]
        self.model = self.root / "store" / reference
        self.assertEqual(self.model.name, MODEL)
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"RAD0" + b"\0" * 64)
        self.adapters = [R9700]
        for patcher in (patch("dashboard.WIN", self.win),
                        patch("desktop_engine.resolve_engine", connected_engine),
                        patch("dashboard.windows_adapters", side_effect=lambda: self.adapters),
                        patch("dashboard.host_memory", return_value={"total": 64 * 1024**3,
                                                                     "available": 40 * 1024**3}),
                        patch("dashboard.check_engine_port", lambda port: None),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(self.root / "store"),
                                                "XDG_CACHE_HOME": "", "LOCALAPPDATA": str(self.root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.opts = SimpleNamespace(desktop=True, user_dir=self.root / "user", state_dir=self.root / "runs",
                                    observe=None, engine_port=18338, port=1, exe=None,
                                    upi="missing-upi.exe", model_dir=[])
        self.app = Dashboard(self.opts)
        self.app.catalog.exe = None  # The placeholder is not a machine-report helper.
        self.addCleanup(self.app.chat.shutdown)
        self.launched = []
        patcher = patch.object(Dashboard, "launch", lambda app, args, log, download=None, first_start=None,
                               generation=None: self.launched.append(args))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.model_scan.catalog = lambda: [{"name": MODEL, "path": str(self.model), "bytes": 68}]

    def body(self, **changes):
        return {"profile": KTQ_1CARD, "model_path": "", "buses": "", "context": None,
                "parallel": None, "engine_port": None, "drafting": "default", "api": False, "api_auth": "",
                **changes}

    def start(self, **changes):
        self.app.start(self.body(**changes))
        self.app.worker.join()
        self.app.worker = None
        self.app.stage, self.app.process = "idle", None

    def config_of(self, args):
        return Path(args[args.index("-Profile") + 1]).read_text(encoding="utf-8")

    def test_strict_boolean_and_ineligible_profiles_refuse_opt_in(self):
        for bad in ("true", "false", 1, 0, None, KTQ_PLUGIN, ["true"]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    self.app.launch_options(self.body(swa_kv=bad))
                with self.assertRaises(ValueError):
                    self.start(swa_kv=bad)
        self.assertEqual(self.launched, [])
        for name in (BF16_2CARD, "qwen4-i8"):
            with self.subTest(profile=name):
                with self.assertRaises(ValueError):
                    self.app.launch_options(self.body(profile=name, swa_kv=True))
                with self.assertRaises(ValueError):
                    self.start(profile=name, swa_kv=True)
        self.assertEqual(self.launched, [])

    def test_launch_writes_only_the_scoped_option_and_settings_roundtrip(self):
        source = shipped(KTQ_1CARD)[1]
        self.start()
        args = self.launched[-1]
        self.assertEqual(args[args.index("-Profile") + 1], str(self.win / "profiles" / f"{KTQ_1CARD}.yaml"))
        self.assertEqual(self.config_of(args), source)
        self.assertNotIn("-Plugin", args)
        self.assertIs(self.app.launch_settings.get("swa_kv", False), False)
        saved = UserData(self.root / "user/dashboard").load_settings()
        self.assertIs(saved[KTQ_1CARD].get("swa_kv", False), False)

        self.start(swa_kv=True)
        args = self.launched[-1]
        config = self.config_of(args)
        self.assertNotEqual(args[args.index("-Profile") + 1], str(self.win / "profiles" / f"{KTQ_1CARD}.yaml"))
        self.assertEqual(plugin_options(config), {KTQ_PLUGIN: {OPTION: "true"}})
        self.assertEqual(dtype_lines(config), dtype_lines(source))
        self.assertNotIn("-Plugin", args)
        self.assertEqual((self.win / "profiles" / f"{KTQ_1CARD}.yaml").read_text(encoding="utf-8"), source)
        self.assertIs(self.app.launch_settings["swa_kv"], True)
        self.assertIs(UserData(self.root / "user/dashboard").load_settings()[KTQ_1CARD]["swa_kv"], True)
        self.assertIs(self.app.catalog_view()["load_settings"][KTQ_1CARD]["swa_kv"], True)

        self.start(swa_kv=False)
        args = self.launched[-1]
        self.assertEqual(self.config_of(args), source)
        self.assertNotIn("-Plugin", args)
        self.assertIs(self.app.launch_settings.get("swa_kv", False), False)
        self.assertIs(UserData(self.root / "user/dashboard").load_settings()[KTQ_1CARD].get("swa_kv", False), False)

    def test_legacy_settings_shape_still_launches_with_the_default(self):
        source = shipped(KTQ_1CARD)[1]
        data = UserData(self.root / "user/dashboard")
        legacy = {"buses": "", "context": None, "parallel": None, "drafting": "default"}
        data.remember_load({"profile": KTQ_1CARD, "path": ""}, legacy)
        self.assertEqual(data.load_settings()[KTQ_1CARD], legacy)
        self.start()
        self.assertEqual(self.config_of(self.launched[-1]), source)
        self.assertIs(self.app.launch_settings.get("swa_kv", False), False)

    def test_estimate_and_switch_use_the_same_tuned_copy(self):
        install_manager(self.win)
        captured = []
        estimate = {"profile": KTQ_1CARD, "model_path": "", "buses": "3", "context": None,
                    "parallel": None, "drafting": "default", "swa_kv": True,
                    "generation": self.app.generation}
        with patch.object(Dashboard, "run_estimate", side_effect=lambda *a, **kw: captured.append((a, kw))):
            self.app.estimate(estimate)
        self.assertEqual(len(captured), 1)
        args, kwargs = captured[0]
        self.assertTrue(kwargs.get("swa_kv") is True or any(a is True for a in args))

        checked = []
        def fake_run(argv, **_kwargs):
            # The temporary switch copy is removed when check_switch returns.
            checked.append((argv, self.config_of(argv)))
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        process = SimpleNamespace(running=lambda: True, close=lambda: None)
        with patch.object(Profile, "switch_host_bytes", return_value=0), \
                patch("dashboard.subprocess.run", side_effect=fake_run):
            self.app.process = process
            self.app.check_switch(self.body(swa_kv=True, expected_generation=self.app.generation))
        self.assertEqual(len(checked), 1)
        args, config = checked[0]
        self.assertEqual(args[:5], [str(self.win / "runtime/python/python.exe"), "-I", "-B",
                                    str(self.win / "engine/manage.py"), "serve"])
        self.assertIn("-SwitchCheck", args)
        self.assertNotIn("-Plugin", args)
        self.assertEqual(plugin_options(config), {KTQ_PLUGIN: {OPTION: "true"}})
        self.assertEqual(dtype_lines(config), ["kv-cache-dtype: i8"])
        self.assertEqual((self.win / "profiles" / f"{KTQ_1CARD}.yaml").read_text(encoding="utf-8"),
                         shipped(KTQ_1CARD)[1])


class CheckboxUiTests(unittest.TestCase):
    def test_one_checkbox_with_no_manual_plugin_choice(self):
        page = (WIN / "dashboard/index.html").read_text(encoding="utf-8")
        script = (WIN / "dashboard/dashboard.js").read_text(encoding="utf-8")
        tags = re.findall(r"<input\b[^>]*>", page)
        boxes = [tag for tag in tags if re.search(r'\bid="swa-kv"', tag)]
        self.assertEqual(len(boxes), 1)
        self.assertIn('type="checkbox"', boxes[0])
        self.assertNotIn('<select id="swa-kv"', page)
        self.assertNotIn('<option value="museglimmer"', page)
        self.assertNotIn('<option value="museglimmer_ktq"', page)
        self.assertIn('"swa-kv"', script)
        self.assertIn(".checked", script)
        self.assertIn("swa_kv:", script)


if __name__ == "__main__":
    unittest.main()
