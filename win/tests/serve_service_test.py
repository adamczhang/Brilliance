"""Service security, planning and drain tests. Never modify the SCM, registry or ACLs."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path, PureWindowsPath as W
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import service as svc  # noqa: E402


ME = "S-1-5-21-1-2-3-1001"
AUTH = "S-1-5-11"
RX = 0x1200A9
FULL = 0x1F01FF
MODIFY = 0x1301BF
PKG = W(r"C:\PF\B")
EXE = PKG / "bin/radiance.exe"


def acl(*extra, owner=svc.ADMINS, protected=True):
    grants = ((svc.SYSTEM, FULL, False), (svc.ADMINS, FULL, False))
    return svc._Security(owner, protected, grants + extra)


def scratch(test):
    base = WIN.parent / "artifacts"
    base.mkdir(exist_ok=True)
    directory = TemporaryDirectory(prefix="service-tests-", dir=base)
    test.addCleanup(directory.cleanup)
    return Path(directory.name)


class SecurityTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "requires Windows ACLs")
    def test_real_reader(self):
        for path in (svc._system("sc.exe"), Path(os.environ["ProgramFiles"])):
            self.assertIsNone(svc._unsafe(svc._security(path), True), path)
        loose = scratch(self) / "bin/radiance.exe"
        loose.parent.mkdir()
        loose.write_bytes(b"never run")
        self.assertTrue(svc._code_issues(loose, [], []))

    def test_program_data_requires_trusted_owner_and_no_extra_access(self):
        with patch.object(svc, "_attributes", return_value=svc.DIRECTORY) as attrs, \
                patch.object(svc, "_security") as security:
            security.return_value = acl((svc.USERS, RX, False))
            svc._safe_dir(PKG, True)
            with self.assertRaisesRegex(RuntimeError, "also grants"):
                svc._safe_dir(PKG, False)
            for bad in (acl(owner=ME), acl(protected=False), acl((svc.USERS, MODIFY, False)),
                        acl((ME, RX, False)), acl((ME, FULL, True))):
                security.return_value = bad
                with self.assertRaises(RuntimeError):
                    svc._safe_dir(PKG, True)
            security.return_value = acl()
            for value in (None, 0, svc.DIRECTORY | svc.REPARSE):
                attrs.return_value = value
                with self.assertRaises(RuntimeError):
                    svc._safe_dir(PKG, True)

    def test_name_cannot_alias_private_directory_or_escape_parent(self):
        for name in ("keys", "KEYS.", ".", "..", r"x\y", "bad/name", "NUL.txt", "x" * 201):
            with self.assertRaises(RuntimeError, msg=name):
                svc._name("profile", name)
        self.assertEqual(svc._name("ltx-2.5-1card", "")[0], "Brilliance-ltx-2.5-1card")
        self.assertEqual(svc._name("dir/svc test.YAML", "")[0], "Brilliance-svc-test")


class TreeTests(unittest.TestCase):
    def setUp(self):
        ti, = svc.TRUSTED - {svc.SYSTEM, svc.ADMINS}
        self.disk = {W("C:/"): acl((AUTH, 4, False), (AUTH, 0x10000, True), owner=ti),
                     PKG.parent: acl(("S-1-3-0", FULL, True), owner=ti)}
        self.files = {EXE, EXE.with_name("engine.dll"), PKG / "share/radiance/k.dll"}
        for path in (PKG, EXE.parent, PKG / "share", PKG / "share/radiance", *self.files):
            self.disk[path] = acl((svc.USERS, RX, False))
        self.links = {}
        self.kernel = self.enterContext(patch.object(svc, "kernel", create=True))
        self.kernel.GetDriveTypeW.return_value = 3
        self.enterContext(patch.object(svc, "_attributes", side_effect=self.attributes))
        self.enterContext(patch.object(svc, "_security", side_effect=self.security))
        self.enterContext(patch.object(svc, "machine_home", return_value=""))
        self.enterContext(patch.object(svc.os, "readlink", side_effect=self.links.__getitem__))
        self.enterContext(patch.object(svc.os, "listdir",
                                       side_effect=lambda p: [k.name for k in self.disk if k.parent == p and k != p]))

    def attributes(self, path):
        if path not in self.disk:
            return None
        return (0 if path in self.files else svc.DIRECTORY) | (svc.REPARSE if path in self.links else 0)

    def security(self, path):
        value = self.disk[path]
        if isinstance(value, Exception):
            raise value
        return value

    def test_tree_and_ancestor_permissions(self):
        self.disk[EXE.parent] = acl(("S-1-3-0", FULL, False), ("S-1-3-4", FULL, False))
        self.assertEqual(svc._code_issues(EXE, [], []), [])
        for path, bad in (
                (EXE, acl((svc.USERS, MODIFY, False))),
                (EXE.with_name("engine.dll"), acl((ME, 2, False))),
                (PKG / "share/radiance/k.dll", acl((AUTH, 0x40000, False))),
                (EXE.parent, acl((svc.USERS, 2, False))),
                (PKG, acl((svc.USERS, 4, False))),
                (EXE.parent, acl((svc.USERS, 0x40000000, False))),
                (EXE.parent, acl((svc.USERS, 0x10000000, False))),
                (EXE.with_name("engine.dll"), acl(owner=ME)),
                (PKG.parent, acl((AUTH, 0x10000, False))),
                (PKG.parent, acl((AUTH, 0x40, False))),
                (PKG.parent, acl(owner=ME)),
                (EXE.with_name("engine.dll"), PermissionError("Access is denied"))):
            with self.subTest(path=path, bad=bad), patch.dict(self.disk, {path: bad}):
                self.assertIn(str(path), "\n".join(svc._code_issues(EXE, [], [])))
        self.links[EXE] = str(EXE.with_name("engine.dll"))
        self.assertIn("link inside", "\n".join(svc._code_issues(EXE, [], [])))

    def test_reject_uncheckable_trees(self):
        for path, why in ((r"\\server\share\bin", "local drive"), (PKG / "missing", "cannot be checked"),
                          (W("C:/"), "whole drive"), ("relative", "local drive")):
            self.assertIn(why, "\n".join(svc._path_issues([path], [])))
        self.kernel.GetDriveTypeW.return_value = 4
        self.assertIn("fixed local drive", "\n".join(svc._path_issues([PKG], [])))

    def test_service_checks_private_manager_and_runtime_before_install_and_on_audit(self):
        # A layout without a fetch hook remains valid. When present, every
        # imported file is code, including modules below the Python library.
        self.assertEqual(svc._code_issues(EXE, [], []), [])
        directory = W(r"C:\PD\X")
        self.disk.update({directory.parent: acl(), directory: acl()})
        registry = self.enterContext(patch.object(svc, "winreg", MagicMock(), create=True))
        values = {"ImagePath": f'"{EXE}" --service X', "Environment": []}
        registry.QueryValueEx.side_effect = lambda key, name: (values[name], 1)
        supervisor = PKG / "runtime/brt/radiance.exe"
        files = (PKG / "engine/manage.py", PKG / "engine/hfget.py", supervisor,
                 PKG / "runtime/python/python.exe", PKG / "runtime/python/Lib/http/client.py")
        for file in files:
            self.files.add(file)
            for path in (file, *file.parents):
                self.disk.setdefault(path, acl())
        self.assertEqual(svc._installed_issues("X", directory), [])
        for file in files:
            with self.subTest(file=file), patch.dict(self.disk, {file: acl((svc.USERS, 2, False))}):
                with self.assertRaisesRegex(RuntimeError, "refusing to register") as refused:
                    svc._check_code(EXE, {}, [], [])
                self.assertIn(str(file), str(refused.exception))
                self.assertIn(str(file), "\n".join(svc._installed_issues("X", directory)))
        with patch.dict(self.disk, {PKG / "engine/manage.py": PermissionError("Access is denied")}):
            self.assertIn("cannot be checked", "\n".join(svc._code_issues(supervisor, [], [])))

    def test_service_does_not_trust_a_checkout_fetch_hook(self):
        cmake = PKG / "CMakeFiles"
        locator = cmake / "brilliance-source.txt"
        self.disk.update({PKG / "CMakeCache.txt": acl(), cmake: acl(), locator: acl()})
        self.assertIn(str(locator), "\n".join(svc._code_issues(EXE, [], [])))
        self.disk[PKG / "engine"] = acl()
        self.assertEqual(svc._code_issues(EXE, [], []), [])

    def test_managed_junction_and_target_are_both_checked(self):
        current = PKG.parent / "current"
        self.disk[current] = acl()
        def issues():
            return "\n".join(svc._path_issues([current / "bin"], [current]))
        for target in (str(PKG), "B", "\\\\?\\" + str(PKG), "\\??\\" + str(PKG)):
            self.links[current] = target
            self.assertEqual(issues(), "")
        for path in (current, PKG):
            with patch.dict(self.disk, {path: acl((svc.USERS, 0x100, False))}):
                self.assertIn(f"{path} can be changed", issues())
        for target, why in (("", "target cannot be read"), (str(current), "too many links"),
                            (r"\\?\Volume{0}\x", "local drive")):
            self.links[current] = target
            self.assertIn(why, issues())

    def test_existing_service_checks_registry_program_plugin_and_config(self):
        directory = W(r"C:\PD\X")
        self.disk.update({directory.parent: acl(), directory: acl(), W(r"C:\Loose"): acl(owner=ME)})
        registry = self.enterContext(patch.object(svc, "winreg", MagicMock(), create=True))
        values = {"ImagePath": f'"{EXE}" --service X --config C:\\PD\\X\\X.yaml',
                  "Environment": [r"RADIANCE_HOME=C:\PF\B\share\radiance;C:\Loose"]}
        registry.QueryValueEx.side_effect = lambda key, name: (values[name], 1)
        def issues():
            return "\n".join(svc._installed_issues("X", directory))
        self.assertIn(r"C:\Loose is owned by", issues())
        values.update(ImagePath=f"{EXE} --service X", Environment=[])
        self.assertEqual(issues(), "")
        self.disk[directory] = acl((svc.USERS, 2, False))
        self.assertIn(f"{directory} can be changed", issues())
        values["ImagePath"] = ""
        self.assertIn("cannot be read", issues())


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.root = scratch(self)
        self.data = self.root / "Brilliance"
        self.yaml = self.root / "svc test.yaml"
        self.yaml.write_bytes(b"models:\r\n  a:\r\n    model: C:/nonexistent/a.rad\r\n")
        self.args = Namespace(name="X", profile=str(self.yaml), whatif=True, bound={"name"},
                              manual=False, norestart=False, stoptimeouts=180, waits=0, log="")
        self.plan = dict(profile=str(self.yaml), yaml=self.yaml, exe=self.root / "program files/bin/radiance.exe",
                         mask="2", env={}, homes=[], apikey="", secret_env={})
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {"ProgramData": str(self.root), "SystemRoot": str(self.root),
                                                 "BRILLIANCE_HF_CACHE": "", "RADIANCE_HOME": "user-home"}))
        self.enterContext(patch.object(svc, "machine_home", return_value=""))
        self.enterContext(patch.object(svc, "_attributes", return_value=None))
        self.enterContext(patch.object(svc, "_safe_dir"))
        self.admin = self.enterContext(patch.object(svc, "_admin"))
        self.status = self.enterContext(patch.object(svc, "_status", return_value=None))
        self.acls = self.enterContext(patch.object(svc, "_code_issues", return_value=[]))
        self.registry = self.enterContext(patch.object(svc, "_write_environment"))
        self.native = self.enterContext(patch.object(svc, "_native"))
        self.reader = self.enterContext(patch.object(svc, "_run", return_value=subprocess.CompletedProcess(
            [], 0, "server host 127.0.0.1 (default), port 8000 (default), api key none")))

    def test_masking_and_precedence(self):
        os.environ["BRILLIANCE_HF_CACHE"] = "cache"
        self.plan["env"] = {"brilliance_ppc": "0", "hip_visible_devices": "4", "BRILLIANCE_PPC": "1",
                            "radiance_home": "old", "RADIANCE_HOME": "active"}
        entries, child = svc._environment(self.plan)
        self.assertEqual(entries, ["HIP_VISIBLE_DEVICES=2", "BRILLIANCE_HF_CACHE=cache",
                                   "BRILLIANCE_PPC=1", "RADIANCE_HOME=active"])
        self.assertEqual(child["RADIANCE_HOME"], "active")
        self.plan.update(mask="", env=dict(BRILLIANCE_PPC=None, BRILLIANCE_HF_CACHE=None))
        entries, child = svc._environment(self.plan)
        self.assertEqual(entries, [])
        for name in ("RADIANCE_HOME", "BRILLIANCE_PPC", "HIP_VISIBLE_DEVICES", "BRILLIANCE_HF_CACHE"):
            self.assertNotIn(name, child)
        self.plan.update(mask="-1")
        self.assertEqual(svc._environment(self.plan)[0], ["HIP_VISIBLE_DEVICES=-1"])

    def test_dry_run_shows_recovery_and_key_reference_only(self):
        self.plan.update(apikey="env:TEST_KEY", env={"BRILLIANCE_SERVER_API_KEY": "env:TEST_KEY"},
                         secret_env={"TEST_KEY": "never-print-this"})
        self.acls.return_value = ["unsafe folder"]
        self.assertEqual(svc.install(self.root, self.args, self.plan), 0)
        text = self.out.getvalue()
        for fragment in ("-Install would refuse this", "Nothing was changed", "--env-from-file",
                         "key from TEST_KEY (value hidden)", "--failure-actions 86400 restart/120000,none/0",
                         "--preshutdown-ms 180000", "--failure-actions-flag 1", "start= delayed-auto"):
            self.assertIn(fragment, text)
        self.assertNotIn("never-print-this", text)
        self.assertNotRegex(text, r"serve\.ps1|Assert-ServiceCode|Set-ItemProperty|WriteAllText|New-Item|Remove-Item|\$env:")
        self.assertNotIn("user-home", text)
        self.assertFalse(self.data.exists())
        self.admin.assert_not_called()
        self.native.assert_not_called()
        self.registry.assert_not_called()

    def test_invalid_and_inline_keys_never_reach_copy(self):
        for value in ("", "one\ntwo"):
            self.plan.update(apikey="env:TEST_KEY", secret_env={"TEST_KEY": value})
            with self.assertRaisesRegex(RuntimeError, "not set|more than one line"):
                svc.install(self.root, self.args, self.plan)
        self.plan.update(apikey="off", secret_env={})
        self.reader.return_value.stdout = self.reader.return_value.stdout.replace("none", "in the file (server.api-key)")
        with self.assertRaisesRegex(RuntimeError, "holds an API key itself"):
            svc.install(self.root, self.args, self.plan)
        self.assertFalse(self.data.exists())

    def test_service_refuses_an_incomplete_native_listener_report(self):
        self.reader.return_value.stdout = self.reader.return_value.stdout.replace("port 8000", "port ")
        with self.assertRaisesRegex(RuntimeError, "did not report a server listener"):
            svc.install(self.root, self.args, self.plan)
        self.native.assert_not_called()
        self.registry.assert_not_called()

    def test_refuse_changed_profile_before_printing_or_writing(self):
        def edit(*args):
            self.yaml.write_bytes(b"server:\n  api-key: private-value\n")
            return self.reader.return_value

        self.reader.side_effect = edit
        with self.assertRaisesRegex(RuntimeError, "changed during validation"):
            svc.install(self.root, self.args, self.plan)
        self.assertNotIn("private-value", self.out.getvalue())
        self.assertFalse(self.data.exists())

    def test_exclusive_write_never_truncates_a_late_file(self):
        steps = svc._Steps()
        path = self.root / "X.key"
        svc._replace(steps, path, "new", "TEST_KEY")
        path.write_bytes(b"appeared after planning")
        with self.assertRaises(FileExistsError):
            steps.perform("-Install", False)
        self.assertEqual(path.read_bytes(), b"appeared after planning")
        with patch.object(svc, "_attributes", return_value=svc.REPARSE):
            with self.assertRaisesRegex(RuntimeError, "link or a folder"):
                svc._replace(svc._Steps(), path, "new", "TEST_KEY")

    def test_final_acl_check_prevents_registration(self):
        self.args.whatif = False
        self.acls.side_effect = [[], ["changed during install"]]
        with self.assertRaisesRegex(RuntimeError, "refusing to register the service"):
            svc.install(self.root, self.args, self.plan)
        self.assertEqual(self.acls.call_count, 2)
        self.assertEqual(self.native.call_args.args[0][-1], "--check")
        self.assertFalse(any("create" in call.args[0] for call in self.native.call_args_list))
        self.registry.assert_not_called()

    def test_register_configure_and_write_private_key(self):
        self.args.whatif = False
        self.args.manual = self.args.norestart = True
        self.args.stoptimeouts = 600
        self.plan.update(apikey="env:TEST_KEY", env={"BRILLIANCE_SERVER_API_KEY": "env:TEST_KEY"},
                         secret_env={"TEST_KEY": "private-value"})
        recording = self.root / "a.json"
        recording.write_bytes(b"{}")
        self.yaml.write_bytes(self.yaml.read_bytes() + b'    expert-profile: "a.json" # routing\r\n')
        self.assertEqual(svc.install(self.root, self.args, self.plan), 0)
        commands = [call.args[0] for call in self.native.call_args_list]
        create = next(cmd for cmd in commands if cmd[1] == "create")
        self.assertIn(f'"{self.plan["exe"]}" --service X --config ', create[4])
        self.assertIn("--stop-timeout 600", create[4])
        self.assertEqual(create[6], "demand")
        self.assertEqual(commands[-4][-1], "none/0")
        self.assertEqual(commands[-2][-1], "600000")
        self.assertEqual(commands[-1][1:], ["qfailure", "X"])
        self.registry.assert_called_once_with("X", ["HIP_VISIBLE_DEVICES=2", "BRILLIANCE_SERVER_API_KEY=env:TEST_KEY"])
        self.assertNotIn("private-value", str(commands) + self.out.getvalue())
        self.assertEqual((self.data / "keys/X.key").read_bytes(), b"private-value")
        self.assertIn(f'    expert-profile: "{recording.as_posix()}"\r\n'.encode(),
                      (self.data / "X/X.yaml").read_bytes())
        self.assertEqual(self.acls.call_args.args[-1], [recording])

    def test_install_and_existing_service_give_the_same_quoted_removal_command(self):
        root = self.root / "Adam's $Server"
        self.args.name = "Brl-Test_2.5"
        self.args.whatif = False
        self.args.profile = self.plan["profile"] = r"C:\My profiles\Adam's $test & copy.yaml"
        launcher = str(root / "Brilliance Server.cmd").replace("'", "''")
        command = (f"& '{launcher}' "
                   r"'C:\My profiles\Adam''s $test & copy.yaml' -Uninstall -Name 'Brl-Test_2.5'")
        self.assertEqual(svc.install(root, self.args, self.plan), 0)
        self.assertIn("  remove:  " + command, self.out.getvalue().splitlines())

        self.status.return_value = ("Stopped", 0)
        self.args.whatif = True
        self.native.reset_mock()
        with patch.object(svc, "_installed_issues", return_value=["unsafe folder"]), \
                self.assertRaisesRegex(RuntimeError, "installed already") as refused:
            svc.install(root, self.args, self.plan)
        self.assertIn("    " + command, self.out.getvalue().splitlines())
        self.assertEqual(str(refused.exception).splitlines()[-1].strip(), command)
        self.native.assert_not_called()

    def test_removal_command_uses_install_root_and_preserves_default_name(self):
        version = self.root / "versions/1.2.3"
        version.mkdir(parents=True)
        (self.root / "update-state.json").write_bytes(b"{}")
        launcher = self.root / "Brilliance Server.cmd"
        expected = f"& '{launcher}' 'ltx-2.5-1card' -Uninstall"
        for root in (self.root, self.root / "current", self.root / "current.old", version):
            with self.subTest(root=root):
                self.assertEqual(svc._remove_command(root, "ltx-2.5-1card", ""), expected)

    def test_removal_command_uses_source_launcher_and_disambiguates_switches(self):
        root = self.root / "win"
        (root / "cmake").mkdir(parents=True)
        (root / "cmake/RadWindows.cmake").touch()
        self.assertEqual(svc._remove_command(root, "-test.yaml", "Custom"),
                         f"& '{root / 'serve.cmd'}' " + r"'.\-test.yaml' -Uninstall -Name 'Custom'")

    def test_removal_command_keeps_batch_metacharacters_literal(self):
        launcher = f"& '{self.root / 'Brilliance Server.cmd'}'"
        self.assertEqual(svc._remove_command(self.root, "R&D.yaml", "Brl-Test"),
                         launcher + ' --% "R&D.yaml" -Uninstall -Name "Brl-Test"')
        self.assertEqual(svc._remove_command(self.root, "%TEMP%.yaml", ""),
                         launcher + " 'Brilliance--TEMP-.yaml' -Uninstall -Name 'Brilliance--TEMP-'")

    def test_removal_timeout_keeps_service_and_key(self):
        self.args.whatif = False
        self.status.return_value = ("Running", 42)
        key = self.data / "keys/X.key"
        key.parent.mkdir(parents=True)
        key.write_bytes(b"private-value")
        with self.assertRaisesRegex(RuntimeError, "NOT deleted and NOT killed.*brl-stacks 42") as timeout:
            svc.uninstall(self.root, self.args)
        self.assertEqual(str(timeout.exception).splitlines()[-1].strip(),
                         f"& '{self.root / 'Brilliance Server.cmd'}' '{self.yaml}' -Uninstall -Name 'X'")
        self.assertEqual(self.native.call_count, 1)
        self.assertEqual(self.native.call_args.args[0][1:], ["stop", "X"])
        self.assertTrue(key.exists())

    def test_removal_dry_run_then_drain_before_delete(self):
        self.status.return_value = ("Running", 42)
        self.assertEqual(svc.uninstall(self.root, self.args), 0)
        self.native.assert_not_called()
        self.args.whatif = False
        self.status.side_effect = [("Running", 42), ("Stopped", 0), ("Stopped", 0)]
        self.assertEqual(svc.uninstall(self.root, self.args), 0)
        self.assertEqual([call.args[0][1] for call in self.native.call_args_list], ["stop", "delete"])

    def test_removal_rechecks_stopped_service(self):
        self.args.whatif = False
        self.status.side_effect = [("Stopped", 0), ("Running", 42)]
        with self.assertRaisesRegex(RuntimeError, "NOT deleted"):
            svc.uninstall(self.root, self.args)
        self.native.assert_not_called()

    def test_pending_stop_removes_only_key_after_delete(self):
        self.args.whatif = False
        self.status.side_effect = [("StopPending", 42), ("Stopped", 0), ("Stopped", 0)]
        key = self.data / "keys/X.key"
        key.parent.mkdir(parents=True)
        key.write_bytes(b"private-value")
        config = self.data / "X/X.yaml"
        config.parent.mkdir()
        config.write_bytes(b"kept")
        self.native.side_effect = lambda *args: self.assertTrue(key.exists())
        self.assertEqual(svc.uninstall(self.root, self.args), 0)
        self.assertEqual(self.native.call_count, 1)
        self.assertEqual(self.native.call_args.args[0][1:], ["delete", "X"])
        self.assertFalse(key.exists())
        self.assertTrue(config.exists())


if __name__ == "__main__":
    unittest.main()
