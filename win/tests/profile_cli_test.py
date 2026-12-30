"""Offline Server discovery, alias and Setup contracts. No engine, model or card needed."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import manage, model_files, pipeline, profile_cli, profile_index, serve, service, settings


LEGACY = "qwen4-35b-1card-16g-brad"
PUBLIC = "qwen4-35b-iq4r-v4-1x16g-df2-cap15g-pinned-dynamic"


class ProfileCLI(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.getenv("RAD_TEST_TMPDIR") or WIN.parent / "artifacts")
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.user = self.root / "user"
        self.builtin = self.put("profiles/" + LEGACY + ".yaml")
        self.enterContext(patch.dict(os.environ, {settings.SELECTOR: ""}))
        self.enterContext(patch.object(serve, "run", side_effect=AssertionError("unexpected launch")))

    def put(self, name, text="server:\n  host: 127.0.0.1\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(manage.main(self.root, ["serve", *args]), 0)
        return out.getvalue()

    def test_storage_identity_and_legacy_migrations(self):
        self.assertEqual(profile_index.describe(LEGACY)["canonical"], PUBLIC)
        for name in (LEGACY, PUBLIC, PUBLIC + ".yaml", "experimental/" + PUBLIC):
            self.assertEqual(serve.profile(self.root, self.user, name)[0], self.builtin)
        self.assertEqual(model_files.canonical_profile(PUBLIC), LEGACY)
        self.assertEqual(model_files.canonical_profile("custom/" + PUBLIC), "custom/" + PUBLIC)
        self.assertEqual(model_files.canonical_profile_map({PUBLIC: 1, LEGACY: 2}), {LEGACY: 2})
        self.assertEqual(model_files.canonical_profile_map({PUBLIC: 1}), {LEGACY: 1})
        self.assertEqual(service._name(PUBLIC, ""), service._name(LEGACY, ""))
        self.assertEqual(service._name("custom/" + PUBLIC, ""), service._name(LEGACY, ""))
        self.assertEqual(service._name(PUBLIC, "Custom")[0], "Custom")
        self.assertEqual(service._name(str(self.root / (PUBLIC + ".yaml")), "")[1], PUBLIC)
        self.builtin.write_text("# brilliance-env: RADIANCE_PIPE_REQUIRED=1\n", encoding="utf-8")
        self.assertEqual(pipeline._profile(self.root, PUBLIC), self.builtin)
        self.assertIn("serve-pipe.ps1", self.cli("-ProfileInfo", PUBLIC))

    def test_glimmer_qad_discovery_and_fetch_identity(self):
        stem = "muse-glimmer-1.5-30b-qad-iq4r-1card"
        public = "muse-glimmer-1-5-30b-qad-iq4r-v4-1x32g-df2"
        path = WIN / "profiles" / (stem + ".yaml")
        text = path.read_text(encoding="utf-8")
        installed = self.put("profiles/" + path.name, text)
        self.assertEqual(serve.profile(self.root, self.user, public)[0], installed)
        self.assertIn(public, self.cli("-ListProfiles", "Glimmer QAD"))
        info = self.cli("-ProfileInfo", public)
        self.assertEqual(info, self.cli("-ProfileInfo", stem))
        for phrase in ("QAD-IQ4R-V4", "DFlash2", "32,768 tokens", "Credit: magiccodingman"):
            self.assertIn(phrase, info)

        spec, = model_files.profile_downloads(text, "Built-in")
        store = self.root / "store"
        target = model_files.download_target(self.root, store, spec, strict=True)
        self.assertEqual(target.path, store / spec["repo"] / spec["file"])
        self.assertIsNotNone(target.catalog)
        self.assertIn(f"{target.catalog['bytes']:,} bytes", text)
        self.assertIn(f"SHA-256 {target.catalog['sha256']}", text)
        for change in ({"repo": "other/glimmer"}, {"revision": "main"},
                       {"file": spec["file"].replace("IQ4R", "IQ3R")}):
            with self.subTest(change=change):
                other = model_files.download_target(self.root, store, {**spec, **change}, strict=True)
                self.assertIsNone(other.catalog)
        self.assertFalse(store.exists())

    def test_private_legacy_filename_before_rename(self):
        old = "mistral-medium-35-4card-b32"
        current = self.put("profiles/" + model_files.RENAMED[old] + ".yaml")
        private = self.put(str(Path("profiles") / "red" / (old + ".yaml")))
        self.assertEqual(model_files.find_profile(self.root, self.user, old), private)
        private.unlink()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(model_files.find_profile(self.root, self.user, old), current)

    def test_user_precedence_and_explicit_paths(self):
        private = self.put("user/profiles/" + LEGACY + ".yaml", "server:\n  api-key: fixture-hidden\n")
        red = self.put(str(Path("profiles") / "red" / (LEGACY + ".yaml")))
        find = lambda name: model_files.find_profile(self.root, self.user, name)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(find(PUBLIC), private)
            self.assertEqual(find("custom/" + LEGACY), private)
            self.assertEqual(find("red/" + PUBLIC), red)
            self.assertEqual(find(str(self.builtin)), self.builtin)
            self.assertEqual(list(model_files.profile_paths(self.root, self.user)), [private])
        info = self.cli("-ProfileInfo", PUBLIC)
        self.assertIn(str(private), info)
        self.assertNotIn("fixture-hidden", info)
        self.assertNotIn("pinned host RAM", info)
        self.assertIn(f'"{self.builtin}" -Check', self.cli("-ProfileInfo", str(self.builtin)))
        self.assertIn("Custom override", self.cli("-ListProfiles", PUBLIC))
        self.assertIn("Custom override", profile_cli.recommendation(self.root, LEGACY)[1])
        private = private.rename(private.with_name(PUBLIC + ".yaml"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(find(LEGACY), private)
            self.assertEqual(find(PUBLIC), private)
            self.assertEqual(list(model_files.profile_paths(self.root, self.user)), [private])
        external = self.put("other/" + LEGACY + ".yaml")
        self.assertNotIn("pinned host RAM", self.cli("-ProfileInfo", str(external)))

    def test_offline_discovery_and_policy(self):
        self.put("user/settings.json", "invalid settings do not prevent discovery")
        self.put("profiles/other.yaml")
        for search in ("QWEN 16g", LEGACY, PUBLIC):
            output = self.cli("-listprofiles", search)
            self.assertEqual(output.count(PUBLIC), 1)
            self.assertNotIn("other", output)
        self.assertEqual(self.cli("-ProfileInfo", PUBLIC), self.cli("-ProfileInfo", LEGACY))
        output = self.cli("-ProfileInfo", LEGACY)
        for phrase in (LEGACY, PUBLIC, "15,360 MiB", "65,536 tokens", "2 slots", "Expert offloading: pinned",
                       "Dynamic expert caching: dynamic", "running server", "-Check"):
            self.assertIn(phrase, output)
        report = "\n".join(profile_cli.launch_report(self.root, self.builtin))
        self.assertIn(PUBLIC, report)
        self.assertIn("before overrides", report)
        self.assertEqual(profile_cli.launch_report(self.root, self.user / self.builtin.name), [])
        for args in (["-ProfileInfo"], ["-ListProfiles", "-Fetch"], ["-ListProfiles", "-ProfileInfo", PUBLIC],
                     ["-ProfileInfo", PUBLIC, "-Check"], ["-ListProfiles", "nonexistent"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.cli(*args)
        with self.assertRaisesRegex(FileNotFoundError, "-ListProfiles"):
            self.cli("-ProfileInfo", "unknown-profile")

    def test_setup_help_and_saved_default(self):
        self.put("libexec/brilliance/recommended.json", json.dumps({
            "first_test": {"profile": "quick"},
            "recommended": [{"profile": key, "tp": 1, "download_gib": 21} for key in (LEGACY, PUBLIC)],
            "suggested": {"1": LEGACY},
        }))
        self.put("user/settings.json", json.dumps({"schema": 1, "port": 8921, "other": 3}))
        help_text = self.cli("--help")
        for phrase in ("-ListProfiles", "-ProfileInfo", PUBLIC):
            self.assertIn(phrase, help_text)
        self.assertEqual(help_text.count(PUBLIC), 1)
        with patch.object(settings, "_setup_cards", return_value=1):
            output = self.cli("-Setup", "-NoPrompt", "-Profile", PUBLIC)
        self.assertIn(PUBLIC + " -Fetch (21 GiB to download)", output)
        self.assertEqual(output.count(PUBLIC), 1)
        shown = self.cli("-Show")
        self.assertIn("default profile", shown)
        self.assertIn(PUBLIC, shown)
        saved = settings.read(self.root).data
        self.assertEqual(saved, {"schema": 1, "port": 8921, "other": 3, "profile_default": LEGACY})
        for value in (LEGACY, PUBLIC):
            self.put("user/settings.json", json.dumps({"profile_default": value}))
            args = serve.parse([])
            settings.apply(self.root, args)
            self.assertEqual(serve.profile(self.root, self.user, args.profile)[0], self.builtin)


if __name__ == "__main__":
    unittest.main()
