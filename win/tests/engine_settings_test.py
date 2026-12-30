"""Launcher settings and first-start behavior without an engine, card, account edit or network."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import settings as s


def options(**values):
    defaults = dict(profile="", model="", modelname="", draft="", sidecar="", modeldir="", port=0, listen="",
                    apikey="", exe="", bus="", channel="", updatecheck="", logdir="", noprompt=False, setup=False,
                    show=False, install=False, uninstall=False, background=False, fetch=False, bound=set(values))
    return argparse.Namespace(**{**defaults, **values})


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.getenv("RAD_TEST_TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "pkg here"
        self.root.mkdir()
        self.path = self.root / "user/settings.json"
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))
        self.enterContext(patch.dict(os.environ, {"BRILLIANCE_SERVE_TEST_DEVICES": "0:33:1,1:9:0,2:3:0"}))
        for name in ("BRILLIANCE_HF_CACHE", "BRILLIANCE_NO_UPDATE_CHECK", "HIP_VISIBLE_DEVICES",
                     "BRL_BRT_PRIVATE_IMPL", "BRILLIANCE_SERVE_TEST_INTERACTIVE", "BRILLIANCE_SETTINGS_API_KEY"):
            os.environ.pop(name, None)

    def save(self, data):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_bytes(json.dumps(data).encode("utf-8"))


class SettingsTests(Fixture):
    def test_precedence_and_profile_sources(self):
        self.save({"model_dir": "saved", "port": 8111, "listen": "lan", "api_key": "env:USER_KEY",
                   "cards": {"order": [9, 3], "1": [0]}, "profile_default": "experimental/alpha"})
        os.environ.update(BRILLIANCE_HF_CACHE="cache", BRILLIANCE_SERVER_PORT="1234",
                          BRILLIANCE_SERVER_HOST="0.0.0.0", BRILLIANCE_NO_UPDATE_CHECK="1",
                          HIP_VISIBLE_DEVICES="2", BRILLIANCE_SERVER_API_KEY="off")
        args = options(listen="local")
        saved = s.apply(self.root, args)
        self.assertEqual((args.profile, args.port, args.listen, args.apikey), ("alpha", 8111, "127.0.0.1", "env:USER_KEY"))
        self.assertEqual(saved.model_dir, "cache")
        self.assertEqual(saved.settings_hf_cache, "")
        self.assertEqual(saved.cards_for(1), [0])
        self.assertEqual(saved.cards_for(2), [9, 3])
        self.assertIsNone(saved.cards_for(3))
        self.assertEqual(s.effective(saved)["cards"][1], "HIP_VISIBLE_DEVICES")
        self.assertEqual(s.effective(saved)["update_check"], (False, "BRILLIANCE_NO_UPDATE_CHECK"))
        self.assertEqual(set(saved.sources), {"BRILLIANCE_SERVER_PORT", "BRILLIANCE_SERVER_API_KEY"})
        explicit = options(modeldir="explicit", fetch=True, port=9000, apikey="off")
        self.assertEqual(s.apply(self.root, explicit).model_dir, "explicit")
        self.assertEqual((explicit.port, explicit.apikey), (9000, "off"))
        self.save({})
        blank = options(profile="beta")
        s.apply(self.root, blank)
        self.assertEqual((blank.listen, blank.port, blank.apikey), ("", 0, ""))

    def test_native_model_takes_precedence_over_default(self):
        self.save({"profile_default": "alpha"})
        folder = self.root / "libexec/brilliance"
        folder.mkdir(parents=True)
        profile = folder / "native-local.yaml"
        profile.touch()
        model = self.root / "selected.rad"
        model.touch()
        args = options(model=str(model))
        s.apply(self.root, args)
        self.assertEqual(Path(args.profile), profile)
        with self.assertRaisesRegex(ValueError, "choose a profile"):
            s.apply(self.root, options(model=str(model), fetch=True))

    def test_schema_backup_preserves_original_bytes_once_and_refuses_concurrent_change(self):
        self.save({"unknown": [1, {"nested": True}]})
        raw = b"\xef\xbb\xbf" + self.path.read_bytes() + b"\r\n"
        self.path.write_bytes(raw)
        original = s.read(self.root)
        s.write_settings(original, {**original.data, "port": 8123})
        self.assertEqual(Path(str(self.path) + ".schema-0.bak").read_bytes(), raw)
        self.assertEqual(s.read(self.root).data["unknown"], original.data["unknown"])
        self.assertFalse(self.path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with self.assertRaisesRegex(ValueError, "changed"):
            s.write_settings(original, {"port": 8124})
        self.save({"schema": 2, "port": 8001})
        with self.assertRaisesRegex(ValueError, "does not rewrite"):
            s.write_settings(s.read(self.root), {"port": 9000})
        self.assertEqual(s.read(self.root).data["port"], 8001)

    def test_credentials_do_not_reach_arguments_reports_or_files(self):
        key = self.root / "key.txt"
        fake = "fixture-only-value"
        key.write_bytes(b"\xef\xbb\xbf" + fake.encode() + b"\r\n")
        args = options(setup=True, noprompt=True, apikey="file:" + str(key), profile="alpha")
        self.assertEqual(s.setup(self.root, args), 0)
        launch = options()
        saved = s.apply(self.root, launch)
        self.assertEqual(launch.apikey, "env:BRILLIANCE_SETTINGS_API_KEY")
        self.assertEqual(saved.secret_env["BRILLIANCE_SETTINGS_API_KEY"], fake)
        self.assertNotIn("BRILLIANCE_SETTINGS_API_KEY", os.environ)
        for public in (repr(saved), repr(launch), self.output.getvalue(), self.path.read_text(encoding="utf-8")):
            self.assertNotIn(fake, public)
        for bad in (b"", b"\xff", b"one\ntwo", b"a\0b"):
            key.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "api_key file"):
                s.apply(self.root, options())
        for invalid in (fake, [fake], {"value": fake}, "env:bad-name"):
            self.save({"api_key": invalid})
            with self.assertRaises(ValueError) as refused:
                s.read(self.root)
            self.assertNotIn(fake, str(refused.exception))

    def test_invalid_settings_are_rejected_without_rewriting(self):
        for data in ({"schema": True}, {"port": False}, {"update_check": 1}, {"listen": "not a host"},
                     {"cards": {"1": [True]}}, {"cards": {"order": [9, 9]}}, {"cards": {"2": [3]}},
                     {"profile_default": "experimental/../profile"}, {"api_key": "off", "API_KEY": "off"}):
            self.save(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                s.read(self.root)

    def test_interactive_correction_and_cancel(self):
        os.environ["BRILLIANCE_SERVE_TEST_INTERACTIVE"] = "1"
        answers = [str(self.root / "models"), "33", "0x09,3", "65536", "", "bad", "", "literal", "",
                   "", "", "y", "y"]
        with patch("builtins.input", side_effect=answers):
            self.assertEqual(s.setup(self.root, options(setup=True)), 0)
        self.assertIn("would be set", self.output.getvalue())
        self.assertNotIn("literal", self.output.getvalue())
        self.assertEqual(s.read(self.root).cards_for(2), [9, 3])
        before = self.path.read_bytes()
        with patch("builtins.input", side_effect=[""] * 7 + ["n"]):
            self.assertEqual(s.setup(self.root, options(setup=True)), 1)
        self.assertEqual(self.path.read_bytes(), before)

    def test_user_directory(self):
        versions = self.root / "versions"
        versions.mkdir()
        for name in ("current", "current.old"):
            self.assertEqual(s.user_dir(self.root / name), self.root / "user")
        copy = versions / "v1"
        copy.mkdir()
        self.assertEqual(s.user_dir(copy), copy / "user")
        (copy / "MANIFEST.json").touch()
        self.assertEqual(s.user_dir(copy), self.root / "user")
        (copy / "MANIFEST.json").unlink()
        (self.root / "update-state.json").touch()
        self.assertEqual(s.user_dir(copy), self.root / "user")


class FirstStartTests(Fixture):
    def setUp(self):
        super().setUp()
        self.manifest = self.root / "MANIFEST.json"
        self.marker = self.path.parent / "first-start.txt"
        self.state = self.root / "first-start.json"
        self.manifest.write_bytes(b'{"brilliance":"v1","source_commit":"abc","variant":"cpu"}')
        self.env = {"BRILLIANCE_FIRST_START": "stale", "BRILLIANCE_FIRST_START_STATE": str(self.state)}

    def test_no_first_start_in_checkout_or_with_unreadable_identity(self):
        self.manifest.unlink()
        self.assertFalse(s.first_start_state(self.root)["first_start"])
        for raw in (b"not json", b"[]", b'{"brilliance":"v1"}', b'{"brilliance":1,"source_commit":"abc"}'):
            self.manifest.write_bytes(raw)
            self.assertFalse(s.first_start_state(self.root)["first_start"])

    def test_desktop_handoff_replaces_stale_decision_and_leaves_marker_for_ready(self):
        self.state.write_bytes(b"stale")
        with s.first_start(self.root, options(background=True), self.env):
            self.assertEqual(self.env["BRILLIANCE_FIRST_START"], "1")
            data = json.loads(self.state.read_text(encoding="utf-8"))
            self.assertEqual(data, {"schema": 1, "first_start": True, "copy": "v1+abc cpu",
                                    "marker": str(self.marker), "quiet_s": 20,
                                    "note": "Windows Security is checking the new files. This happens once "
                                            "after unpacking and can take a few minutes."})
            self.assertFalse(self.marker.exists())
        self.marker.parent.mkdir()
        self.marker.write_bytes(b"old\n")
        self.assertTrue(s.first_start_state(self.root)["first_start"])
        self.marker.write_bytes(b"\xef\xbb\xbfv1+abc cpu\r\n")
        with s.first_start(self.root, options(background=True), self.env):
            self.assertNotIn("BRILLIANCE_FIRST_START", self.env)
            self.assertFalse(json.loads(self.state.read_bytes())["first_start"])
        self.marker.write_bytes(b"\xff")
        self.assertFalse(s.first_start_state(self.root)["first_start"])

    def test_stale_environment_is_removed_on_unrecorded_starts(self):
        for name in ("", str(self.root / "other.json"), str(self.root / "missing/first-start.json")):
            self.env.update(BRILLIANCE_FIRST_START="1", BRILLIANCE_FIRST_START_STATE=name)
            with s.first_start(self.root, options(background=True), self.env):
                self.assertNotIn("BRILLIANCE_FIRST_START", self.env)
        self.assertFalse((self.root / "other.json").exists())
        self.assertFalse((self.root / "missing").exists())
        for args in (options(), options(check=True), options(whatif=True), options(install=True), options(advise=True)):
            with s.first_start(self.root, args, self.env, "launch"):
                self.assertNotIn("BRILLIANCE_FIRST_START", self.env)

    def test_quiet_interval_restarts_on_activity_and_note_is_said_once(self):
        watch = s.FirstStartWatch("launch")
        screen = "server: listening on http://old  launch"
        self.assertIsNone(watch.step(screen, 0))
        screen += " loading"
        self.assertIsNone(watch.step(screen, 3))
        self.assertIsNone(watch.step(screen, 22.9))
        self.assertEqual(watch.step(screen, 23), "say")
        self.assertIsNone(watch.step(screen, 80))
        self.assertIsNone(watch.step(screen + " more", 90))
        self.assertIsNone(watch.step(screen + " more", 130))
        self.assertEqual(watch.step("server: listening on http://new", 131), "ready")
        self.assertIsNone(watch.step(screen, 200))
        unanchored = s.FirstStartWatch("missing")
        self.assertIsNone(unanchored.step(screen, 0))
        self.assertEqual(unanchored.step(screen, 20), "say")
        self.assertIsNone(unanchored.step(screen, 40))

    def test_console_worker_writes_marker_only_when_listening(self):
        state = s.first_start_state(self.root)
        screens = iter(["launch", "launch", "launch", "launch server: listening on http://ready"])
        stop = Mock()
        stop.wait.return_value = False
        with patch.object(s.time, "monotonic", side_effect=[0, 19, 20, 21]):
            s._watch_console(stop, state, "launch", lambda: next(screens))
        self.assertEqual(self.output.getvalue().count(s.FIRST_NOTE), 1)
        self.assertEqual(self.marker.read_bytes(), b"v1+abc cpu\n")

    def test_first_start_console_context_only_with_readable_output(self):
        with patch.object(sys.stdout, "isatty", return_value=True), patch.object(sys.stderr, "isatty", return_value=True):
            with patch.object(s, "_console_reader", side_effect=OSError):
                with s.first_start(self.root, options(), self.env, "launch"):
                    self.assertNotIn("BRILLIANCE_FIRST_START", self.env)
            with patch.object(s, "_console_reader", return_value=lambda: "launch"):
                with s.first_start(self.root, options(), self.env, "launch"):
                    self.assertEqual(self.env["BRILLIANCE_FIRST_START"], "1")
        self.assertFalse(self.marker.exists())

    @unittest.skipUnless(os.name == "nt" and sys.__stdout__ and sys.__stdout__.isatty()
                         and sys.stderr.isatty(), "no interactive Windows console")
    def test_watch_in_existing_windows_console(self):
        # Like the original fixture, never allocate a console. Only exercise one the test already has.
        launch = f"serve: first-start-test {self.root.name} {os.getpid()}"
        with patch.object(sys, "stdout", sys.__stdout__):
            print(launch, flush=True)
            try:
                screen = s._console_reader()()
            except OSError:
                self.skipTest("cannot read the existing console")
            self.assertIn(launch, screen)
            with s.first_start(self.root, options(), self.env, launch):
                self.assertEqual(self.env["BRILLIANCE_FIRST_START"], "1")
                self.assertFalse(self.marker.exists())
                print("I server: listening on http://127.0.0.1:65530 (first-start test)", flush=True)
                deadline = time.monotonic() + 8
                while not self.marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
        self.assertEqual(self.marker.read_bytes(), b"v1+abc cpu\n")

    def test_engine_wording_and_startup_only(self):
        source = WIN.parent / "core/util/stallwatch.cpp"
        if not source.is_file():
            self.skipTest("engine source not present")
        text = re.sub(r'"\s*\n\s*"', "", source.read_text(encoding="utf-8"))
        first = text.index('getenv("BRILLIANCE_FIRST_START")')
        soft = text.index("since the line above. Windows Security is still checking the new files: "
                          "this is the first start after unpacking, and it can take a few more minutes."
                          r"\n  The thread doing the %s is %s%s", first)
        self.assertIn('phase == "startup"', text[first:soft])
        self.assertNotIn("should include", text[first:soft])
        self.assertIn(r"since the line above. The thread doing the %s is %s%s\n  A report of a %s "
                      "that stops here should include these lines.", text[soft:])


if __name__ == "__main__":
    unittest.main()
