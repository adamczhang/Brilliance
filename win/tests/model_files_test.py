"""Offline Server and Desktop resolver contracts. No engine binary or Desktop installation."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from engine import hfget, manage, model_files as files  # noqa: E402


def put(path, data="fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


def identity(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime": str(stat.st_mtime_ns // 100 + 116444736000000000)}


class ModelFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="shared resolver ", dir=os.getenv("RAD_TEST_TMPDIR") or None)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.user = self.root / "private user"
        self.store = self.root / "store A"
        self.model = put(self.root / "model files/base.rad")
        self.config = self.root / "libexec/brilliance"
        self.base = f"models:\n  alpha:\n    model: '{self.model}' # comment\n"
        self.text = ("# brilliance-fetch: new/model main base.rad\n"
                     "# brilliance-fetch-draft: org/draft main d.rad\n" + self.base +
                     f"    draft-model: {self.root}/absent/d.rad\n"
                     f"    weight-sidecar: {self.root}/absent/s.rad\n"
                     "    # brilliance-fetch-sidecar: org/side main s.rad\n"
                     f"    override-chat-template: {self.root}/absent/t.jinja\n"
                     "    # brilliance-fetch-template: org/chat main t.jinja\n"
                     "    plugin-options:\n      looper:\n"
                     f"        looper-adapter: {self.root}/absent/a.safetensors\n"
                     "        # brilliance-fetch-adapter: org/adapt main a.safetensors\n")
        self.downloads = files.profile_downloads(self.text, "Built-in")
        env = patch.dict(os.environ, BRILLIANCE_REPO_ALIASES_TEST="", BRILLIANCE_DESKTOP_FETCH_PLAN="",
                         BRILLIANCE_HF_CACHE=str(self.store))
        env.start()
        self.addCleanup(env.stop)
        offline = patch.object(hfget, "main", side_effect=AssertionError("unexpected transfer"))
        self.transfer = offline.start()
        self.addCleanup(offline.stop)

    def launch(self, text, settings_hf_cache="", **overrides):
        options = dict(profile="example", model="", modeldir="", modelname="", draft="", sidecar="",
                       noprompt=True, cpu=False, check=False, whatif=False, install=False, advise=False,
                       fetch=False, keepparts=False, estimatedir="", bound=set())
        options.update(overrides)
        with redirect_stdout(io.StringIO()):
            return files.resolve_model_files(self.root, self.user, argparse.Namespace(**options), text.splitlines(),
                                             settings_hf_cache=settings_hf_cache)

    def aliases(self):
        put(self.config / "repo-aliases.json", json.dumps({"renamed": [
            {"from": "old/model", "to": "new/model", "verified": [
                {"file": "base.rad", "bytes": 7, "sha256": "a" * 64}]}]}))

    def catalog(self, rows):
        return put(self.config / "model-catalog.json", json.dumps(
            {"schema": 1, "version": "1.0.0", "downloads": rows, "variants": {}}))

    def test_portable_local_only_and_precedence(self):
        text = "models:\n  a:\n    model: brl://hf/org/model/m.rad\n"
        put(self.store / "org/model/m.rad")
        other = self.root / "nondefault store"
        selected = put(other / "org/model/m.rad")
        self.assertEqual(self.launch(text, modeldir=str(other)).env["BRILLIANCE_MODEL_PATH"], str(selected))
        self.assertEqual(self.launch(text, model=str(self.model)).env["BRILLIANCE_MODEL_PATH"], str(self.model))
        custom = text.replace("brl://hf/org/model/m.rad", str(self.model))
        self.assertEqual(self.launch(custom).served[0].model, str(self.model))
        second = put(self.user / "models/org/second/s.rad")
        multi = text + "  b:\n    model: brl://hf/org/second/s.rad\n"
        resolved = self.launch(multi, modelname="a", model=str(self.model), install=True)
        self.assertEqual(resolved.env["BRILLIANCE_MODEL_PATHS"], f"b={second}")
        self.assertEqual(resolved.env["BRILLIANCE_HF_CACHE"], str(self.store))
        with self.assertRaisesRegex(ValueError, "Invalid local"):
            self.launch(text.replace("org/model", "org/.."))
        self.transfer.assert_not_called()

    def test_portable_looper_pair(self):
        text = (WIN / "profiles/qwen4-35b-1card-df2-hc-cascade.yaml").read_text(encoding="utf-8")
        (entry, items), = files.model_entries(text.splitlines())
        base = put(self.store / entry.model.removeprefix(files.PORTABLE))
        adapter = put(self.store / items["adapter"].file.removeprefix(files.PORTABLE))
        with self.assertRaisesRegex(ValueError, "adapter.*missing"):
            self.launch(text)
        put(adapter.with_suffix(".json"))
        os.environ["BRILLIANCE_DESKTOP_FETCH_PLAN"] = "offline"
        paths = self.launch(text).env
        self.assertEqual(paths["BRILLIANCE_MODEL_PATH"], str(base))
        self.assertEqual(paths["BRILLIANCE_MODEL_ADAPTER"], f"{entry.name}={adapter}")
        self.transfer.assert_not_called()

    def test_portable_reference_table_matches_native_reader(self):
        """Read the same cases as tests/fleet_config_test.cpp (tests/portable_model_refs.tsv)."""
        table = Path(__file__).resolve().parents[2] / "tests" / "portable_model_refs.tsv"
        rows = [line.split("\t", 1) for line in table.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]
        valid = sum(1 for expected, _ in rows if expected == "valid")
        invalid = sum(1 for expected, _ in rows if expected == "invalid")
        self.assertGreaterEqual(valid, 4)
        self.assertGreaterEqual(invalid, 20)
        for expected, raw in rows:
            relative = raw.replace("\\t", "\t").replace("\\s", " ")
            target = "brl://hf/" + relative
            with self.subTest(target=target):
                if expected == "valid":
                    self.assertEqual(files._relative(target), relative)
                    if relative.endswith(".rad"):
                        path = put(self.store / relative)
                    else:
                        path = self.store / relative
                        path.mkdir(parents=True, exist_ok=True)
                    self.assertEqual(files.select_local_model(target, [self.store], self.root), path)
                else:
                    with self.assertRaises(ValueError):
                        files._relative(target)

    def test_portable_saved_store_and_service_environment(self):
        from engine import service
        rel = "org/model/rev-1/m.rad"
        saved = put(self.store / rel)
        put(self.root / "models" / rel, "other store")
        text = (f"models:\n  alpha:\n    model: brl://hf/{rel}\n"
                "    draft-model: brl://hf/org/draft/optional.rad\n")
        with patch.dict(os.environ, BRILLIANCE_HF_CACHE=""):
            for install in (False, True):
                result = self.launch(text, settings_hf_cache=str(self.store), install=install)
                self.assertEqual(result.served[0].model, str(saved))
                self.assertEqual(result.sources["BRILLIANCE_MODEL_PATH"], "model folder")
                self.assertEqual(result.env["BRILLIANCE_MODEL_DRAFT"], "alpha=off")
            explicit = self.launch(text, settings_hf_cache=str(self.store), model=str(self.model))
            self.assertEqual(explicit.served[0].model, str(self.model))
            self.assertEqual(explicit.served[0].source, "-Model")
        with patch.object(service, "machine_home", return_value=""), patch.dict(os.environ, BRILLIANCE_HF_CACHE="other"):
            entries, child = service._environment(dict(env=result.env, apikey="off", mask=""))
        self.assertIn(f"BRILLIANCE_HF_CACHE={self.store}", entries)
        self.assertEqual(child["BRILLIANCE_MODEL_PATH"], str(saved))
        missing = self.launch(text.replace(rel, "org/model/rev-1/absent.rad"))
        self.assertEqual(missing.served[0].model, str(self.store / "org/model/rev-1/absent.rad"))
        self.transfer.assert_not_called()

    def test_portable_multi_model_override_and_working_directories(self):
        from contextlib import chdir
        rel = "org/model/rev-1/a.rad"
        fallback = put(self.root / "models" / rel)
        text = (f"models:\n  alpha:\n    model: brl://hf/{rel}\n"
                "  beta:\n    model: brl://hf/org/beta/rev-2/b.rad\n")
        for cwd in (self.root, self.model.parent):
            with chdir(cwd):
                result = self.launch(text, model=str(self.model), modelname="beta")
            self.assertEqual(result.env["BRILLIANCE_MODEL_PATHS"], f"alpha={fallback}")
            self.assertEqual(result.env["BRILLIANCE_MODEL_NAME"], "beta")
            self.assertEqual({m.name: m.model for m in result.served},
                             {"alpha": str(fallback), "beta": str(self.model)})
        self.transfer.assert_not_called()

    def test_optional_stream_profile_resolution_and_help(self):
        base = "sample-2card"
        for prefix in ("", "red/"):
            for suffix in ("", "-stream"):
                name = prefix + base + suffix
                path = put(self.root / "profiles" / (name + ".yaml"))
                self.assertEqual(files.find_profile(self.root, self.user, name), path)
        put(self.config / "recommended.json", json.dumps({
            "first_test": {"profile": "quick"}, "recommended": [{"profile": base}]}))
        with redirect_stdout(io.StringIO()) as output:
            manage.help_text(self.root)
        help_text = output.getvalue()
        self.assertIn(f"  {base}\n    Optional expert streaming", help_text)
        self.assertEqual(help_text.count(base + "-stream"), 1)
        self.assertNotIn("quick-stream", help_text)

    def test_profile_paths_and_aliases(self):
        name = "mistral-medium-35-4card"
        packaged = put(self.root / "profiles" / (name + ".yaml"))
        private = put(self.user / "profiles" / packaged.name)
        red = put(self.root / "profiles/red" / packaged.name)
        self.assertEqual(files.find_profile(self.root, self.user, name + "-b32.yaml"), private)
        self.assertEqual(files.find_profile(self.root, self.user, "custom/" + name), private)
        self.assertEqual(files.find_profile(self.root, self.user, "red/" + name), red)
        self.assertEqual(files.find_profile(self.root, self.user, str(packaged)), packaged)
        self.assertEqual(list(files.profile_paths(self.root, self.user)), [private])
        self.assertEqual(files.canonical_profile("experimental/hy4-2card-m300-batch2048"),
                         "hy4-2card-m300-batch2048-legacy")
        self.assertEqual(files.profile_downloads(self.text, "Custom"), [])

    def test_alias_manifests_and_revision_isolation(self):
        self.aliases()
        first = dict(repo="new/model", revision="1" * 40, file="base.rad", bytes=7)
        second = dict(first, revision="2" * 40, local_dir="v2")
        self.catalog([first, second])
        current = self.store / "new/model"
        old = self.store / "old/model"
        target = lambda row: files.download_target(self.root, self.store, row, strict=True)
        self.assertEqual(target(first).dest, current)
        self.assertFalse(self.store.exists())
        put(old / ".hfget-manifest-base.rad")
        self.assertEqual(target(first).dest, old)
        self.assertEqual(target(second).dest, current / "v2")
        put(old / "v2/.hfget-manifest-base.rad")
        self.assertEqual(target(dict(second, repo="old/model")).dest, old / "v2")
        put(current / "v2/.hfget-manifest-base.rad")
        self.assertEqual(target(second).path, current / "v2/base.rad")
        put(self.store / "base.rad")
        put(current / "base.rad")
        self.assertIsNone(files.select_local_model("base.rad", [self.store], self.root, second))
        portable = "brl://hf/new/model/base.rad"
        self.assertIsNone(files.select_local_model(portable, [self.store], self.root, second))
        self.assertEqual(files.select_local_model(portable, [self.store], self.root, first), current / "base.rad")
        loose = put(self.root / "loose/base.rad")
        self.assertIsNone(files.select_local_model(portable, [loose.parent], self.root, first))
        new = put(current / "v2/base.rad")
        self.assertEqual(files.select_local_model("base.rad", [self.store], self.root, second), new)
        for broken in ([first, dict(second, local_dir="../outside")], [first, first],
                       [second, dict(first, local_dir="V2")], [first, dict(second, local_dir=None)]):
            with self.subTest(broken=broken), self.assertRaisesRegex(ValueError, "model catalog"):
                self.catalog(broken)
                target(first)

    def test_missing_catalog_required_in_new_installation_only(self):
        spec = self.downloads[0]
        files.download_target(self.root, self.store, spec, strict=True)
        put(self.root / "engine/components.py")
        with self.assertRaisesRegex(ValueError, "model catalog"):
            files.download_target(self.root, self.store, spec, strict=True)

    def test_checked_rename_is_shared_by_discovery_and_launch(self):
        self.aliases()
        old = put(self.store / "old/model/base.rad")
        raw = str(self.store / "new/model/base.rad")
        text = self.base.replace(str(self.model), raw)
        self.assertEqual(files.select_local_model(raw, [], self.root), old)
        self.assertEqual(self.launch(text).served[0].model, str(old))
        put(old.parent / ".hfget-manifest-base.rad", "sha256:" + "0" * 64 + "\tbase.rad\n")
        self.assertIsNone(files.select_local_model(raw, [], self.root))
        self.assertNotIn("BRILLIANCE_MODEL_PATH", self.launch(text).env)

    def test_companion_order_and_disabled_drafting(self):
        for item in self.downloads[1:]:
            dest = files.download_target(self.root, self.store, item)
            put(dest.path)
            put(dest.manifest)
        put(self.model.parent / "s.rad")
        template = put(self.model.parent / "t.jinja")
        missing, local = files.companion_plan(self.text, self.downloads, self.model.parent, self.store, self.root, "off")
        self.assertEqual(missing, [])
        self.assertNotIn("draft", local)
        self.assertEqual(local["sidecar"], self.store / "org/side/s.rad")
        self.assertEqual(local["template"], template)
        self.assertEqual(local["adapter_json"], self.store / "org/adapt/a.json")
        result = self.launch(self.text, draft="off", model=str(self.model), fetch=True, modeldir=str(self.store))
        for kind in ("sidecar", "template", "adapter"):
            self.assertEqual(result.env["BRILLIANCE_MODEL_" + kind.upper()], "alpha=" + str(local[kind]))
        self.assertEqual(result.env["BRILLIANCE_MODEL_DRAFT"], "alpha=off")
        self.transfer.assert_not_called()

    def test_two_models_and_cpu(self):
        text = self.base + "    draft-model: missing\n  beta:\n    model: org/model\n    draft-model: missing\n"
        with self.assertRaisesRegex(ValueError, "name the one"):
            self.launch(text, draft="off")
        result = self.launch(text, modelname="beta", draft=str(self.model))
        self.assertEqual(result.env, {"BRILLIANCE_MODEL_DRAFT": f"beta={self.model}|alpha=off"})
        self.assertEqual(self.launch(text, cpu=True).env, {})
        self.assertEqual(self.launch(text, check=True).env, {})

    def test_switch_refuses_incomplete_companions_but_plain_check_stays_advisory(self):
        for key in files.COMPANIONS.values():
            with self.subTest(key=key):
                text = self.base + f"    {key}: {self.root}/missing/companion.bin\n"
                self.assertEqual(self.launch(text, check=True).env, {})
                with self.assertRaises(files.MissingCompanion):
                    self.launch(text, check=True, switchcheck=True)
        adapter = put(self.root / "adapter.safetensors")
        text = self.base + f"    looper-adapter: {adapter}\n"
        self.assertEqual(self.launch(text, check=True).env, {})
        with self.assertRaises(files.MissingCompanion):
            self.launch(text, check=True, switchcheck=True)
        put(adapter.with_suffix(".json"))
        self.assertEqual(self.launch(text, check=True, switchcheck=True).env, {})
        self.transfer.assert_not_called()

    def test_plan_order_and_cancellation(self):
        self.transfer.side_effect = None
        self.transfer.return_value = 0
        result = self.launch(self.text, fetch=True, whatif=True, keepparts=True)
        calls = [hfget.parse(call.args[0]) for call in self.transfer.call_args_list]
        self.assertEqual([o.only for o in calls], ["base.rad", "d.rad", "s.rad", "t.jinja", "a.safetensors", "a.json"])
        self.assertTrue(all(o.plan and o.keepparts for o in calls))
        self.assertFalse(self.store.exists())
        self.assertEqual(result.served[0].model, str(self.store / "new/model/base.rad"))
        self.transfer.return_value = 130
        with self.assertRaises(SystemExit) as stop:
            self.launch(self.text, fetch=True)
        self.assertEqual(stop.exception.code, 130)

    def test_desktop_preflight_catches_stale_last_call_before_first_transfer(self):
        plan = {"destination": str(self.store), "files": self.downloads[1:], "local": {"model": identity(self.model)}}
        for change in ({"revision": "different"}, {"dest": str(self.root / "elsewhere")}, {"file": "other.json"}):
            calls = [*plan["files"][:-1], {**plan["files"][-1], **change}]
            os.environ["BRILLIANCE_DESKTOP_FETCH_PLAN"] = json.dumps(dict(plan, files=calls))
            with self.assertRaisesRegex(ValueError, "details changed"):
                self.launch(self.text, fetch=True, model=str(self.model), modeldir=str(self.store))
        os.environ["BRILLIANCE_DESKTOP_FETCH_PLAN"] = json.dumps(plan)
        put(self.model, "changed file")
        with self.assertRaisesRegex(ValueError, "details changed"):
            self.launch(self.text, fetch=True, model=str(self.model), modeldir=str(self.store))
        self.transfer.assert_not_called()

    def test_desktop_fetches_only_approved_missing_files_and_preserves_order(self):
        put(self.model.parent / "t.jinja")
        missing, local = files.companion_plan(self.text, self.downloads, self.model.parent, self.store, self.root)
        local["model"] = self.model
        calls = [dict(spec, dest=str(files.download_target(self.root, self.store, spec).dest)) for spec in missing]
        plan = {"destination": str(self.store), "files": calls,
                "local": {kind: identity(path) for kind, path in local.items()}}
        os.environ["BRILLIANCE_DESKTOP_FETCH_PLAN"] = json.dumps(plan)
        fetched = []

        def transfer(argv):
            self.assertNotIn("BRILLIANCE_DESKTOP_FETCH_PLAN", os.environ)
            opt = hfget.parse(argv)
            self.assertTrue(opt.revieweddest)
            fetched.append(opt.only)
            put(Path(opt.dest) / opt.only)
            put(Path(opt.dest) / (".hfget-manifest-" + opt.only))
            return 0

        self.transfer.side_effect = transfer
        result = self.launch(self.text, fetch=True, model=str(self.model), modeldir=str(self.store))
        self.assertEqual(fetched, ["d.rad", "s.rad", "a.safetensors", "a.json"])
        self.assertEqual(result.env["BRILLIANCE_MODEL_TEMPLATE"], f"alpha={local['template']}")

    def test_complete_manifest_required_and_whole_repo_must_be_unambiguous(self):
        text = "# brilliance-fetch: org/repo main\n" + self.base
        self.transfer.side_effect = None
        self.transfer.return_value = 0
        with self.assertRaisesRegex(ValueError, "no manifest"):
            self.launch(text, fetch=True)
        self.transfer.return_value = 3
        with self.assertRaisesRegex(ValueError, "did not complete"):
            self.launch(text, fetch=True)
        put(self.store / "org/repo/.hfget-manifest")
        one = put(self.store / "org/repo/one.rad")
        self.assertEqual(self.launch(text, fetch=True).served[0].model, str(one))
        put(self.store / "org/repo/two.rad")
        with self.assertRaisesRegex(ValueError, "holds 2 containers"):
            self.launch(text, fetch=True)

    def test_offline_and_archived_never_call_transfer(self):
        os.environ["BRILLIANCE_DESKTOP_FETCH_PLAN"] = "offline"
        draft = self.text.split("    weight-sidecar:")[0]
        self.assertEqual(self.launch(draft).env["BRILLIANCE_MODEL_DRAFT"], "alpha=off")
        self.assertNotIn("BRILLIANCE_DESKTOP_FETCH_PLAN", os.environ)
        with self.assertRaisesRegex(ValueError, "archived"):
            self.launch("# brilliance-fetch: org/m main file.rad [archived]\n" + self.base, fetch=True)
        self.transfer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
