"""Offline verification of update candidates and existing rollback copies."""

import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

WIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WIN), str(WIN / "tests")]
from engine import components, update, update_verify as verify  # noqa: E402
from components_test import fixture, h, legacy_manifest, prior_ktq, stage_files  # noqa: E402
import runtime_fixtures as runtime  # noqa: E402


class UpdateVerify(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("RAD_TEST_TMPDIR") or WIN.parent / "artifacts" / "tmp")
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, man):
        (self.root / "MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")

    def legacy(self, version="0.4.2"):
        paths = ("bin/radiance.exe", "serve.ps1", "libexec/brilliance/update.ps1",
                 "libexec/brilliance/settings.ps1", "profiles/test.yaml", "share/radiance/data")
        man = {"brilliance": version, "files": {p: h(p) for p in paths}}
        stage_files(self.root, man)
        return man

    def test_windows_paths(self):
        self.assertTrue(verify.relative(r"user\repair-backup/file.txt"))
        for name in ("", ".", "a/../b", "a//b", r"a\.\b", r"\root", "//host/path", "D:local",
                     "file:stream", "bin/AUX.dll", "nul .exe", "com¹.txt", "lpt3", "a?b", "a\x00b",
                     "end.", "end ", "a\nb", "bin/.. /secret"):
            with self.subTest(name=name):
                self.assertFalse(verify.relative(name))
                self.assertFalse(verify.safe_path(self.root, name, allow_missing=True))

    def test_links_and_absence(self):
        man = self.legacy()
        self.assertTrue(verify.safe_path(self.root, "new/leaf", allow_missing=True))
        self.assertFalse(verify.safe_path(self.root, "new/leaf"))
        self.assertFalse(verify.safe_path(self.root, "serve.ps1/leaf", allow_missing=True))
        os.link(self.root / "bin/radiance.exe", self.root / "alias")
        self.assertFalse(verify.safe_path(self.root, "bin/radiance.exe", allow_missing=True))
        self.assertTrue(verify.package(self.root, man["brilliance"], "full", ""))
        os.link(self.root / "MANIFEST.json", self.root / "second")
        self.assertIsNone(verify.read_manifest(self.root))

    def test_linked_ancestor(self):
        link = self.root / "copy"
        target = self.root / "real"
        target.mkdir()
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
        self.assertFalse(verify.safe_path(link, "missing", allow_missing=True))
        self.assertFalse(verify.safe_path(self.root, "copy/missing", allow_missing=True))

    def test_ambiguous_manifest(self):
        path = self.root / "MANIFEST.json"
        for text in ('{"files": {}, "files": {}}', '{"files": {"bin/a": "1", "Bin/A": "2"}}', '[]'):
            path.write_text(text, encoding="utf-8")
            self.assertIsNone(verify.read_manifest(self.root))
        for name in ("Edition", "Components", "Handoff", "Upi"):
            self.assertTrue(verify.components_problems({name: None}, "full", ""))
        self.assertTrue(verify.components_problems({"files": {"components/x": h(1)}}, "full", ""))

    def test_edition_and_legacy_variants(self):
        for edition, suffix in (("full", "-cpu"), ("server", "-server-cpu")):
            man = {"edition": edition, "package": "Brilliance-win64" + suffix}
            self.assertEqual(verify.suffix(man), suffix)
            self.assertFalse(verify.identity(man, edition, "", suffix))
            self.assertIn("CPU target", verify.identity(man, edition, "", "-" + edition))
        for value in (None, "Server", ["full"], "other"):
            self.assertEqual(verify.edition({"edition": value}), "")
        self.assertEqual(verify.edition({}), "full")
        variant = "gfx1200-preview"
        old = {"variant": variant, "package": "Brilliance-win64-" + variant}
        self.assertEqual(verify.components_problems(old, "full", variant), [])
        self.assertTrue(verify.components_problems(old, "full", ""))
        for providers in (True, False):
            old = legacy_manifest(False, providers=providers)
            # This fixture exercises a pre-BRT release with shared provider homes.
            engine = old["components"]["items"]["engine"]
            for path in ("runtime/brt/radiance.exe", "runtime/brt/avcodec-62.dll"):
                del old["files"][path]
                engine["paths"].remove(path)
            engine["content"] = components._content_hash(old["files"], engine["paths"])
            self.assertEqual(verify.components_problems(old, "full", ""), [])

    def test_prior_ktq_verification_upgrade_and_exact_repair(self):
        current = fixture(cpu=True)
        current["files"] = {p: v for p, v in current["files"].items() if not p.startswith("runtime/brt/")}
        stage_files(self.root, current)
        components.write_product_stage(self.root, current)
        current["components"] = components.build_components(current)
        prior = prior_ktq(current)
        self.write(prior)
        info = update.layout(self.root)
        self.assertEqual(info.package_problems(self.root, info.version, hashes=True), [])
        name = prior["package"] + ".zip"
        build = prior["source_commit"][:7]
        for candidate, installed, allowed in ((current, prior, True), (prior, current, False)):
            problems = list(update._check_release(candidate, name, build, info.version, installed,
                                                  repair=False, migration=False))
            self.assertEqual(problems, [] if allowed else ["an update requires current provider versions"])

        # Keep the same release, source and file hashes. Only the tuple differs.
        missing = self.root / "share/radiance-ktq/architectures/qwen4_ktq.dll"
        payload = {p: (self.root / p).read_bytes() for p in prior["files"]}
        missing.unlink()
        for candidate in (current, prior):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                for path, content in payload.items():
                    archive.writestr(path, content)
                archive.writestr("MANIFEST.json", json.dumps(candidate))
            digest = hashlib.sha256(data.getvalue()).hexdigest()
            assets = [{"name": name, "digest": "sha256:" + digest, "browser_download_url": "zip"},
                      {"name": name + ".sha256", "browser_download_url": "sha"}]
            feed = [{"tag_name": "v" + info.version, "assets": assets}]
            blobs = {"zip": data.getvalue(), "sha": digest.encode()}
            with (patch.object(update.feed, "releases", return_value=feed),
                  patch.object(update.feed, "get", side_effect=lambda key, dest, timeout: dest.write_bytes(blobs[key])),
                  patch.object(update, "_no_server"), patch.object(update, "_exclusive")):
                if candidate is current:
                    with self.assertRaisesRegex(RuntimeError, "provider versions disagree"):
                        update._repair(info)
                    self.assertFalse(missing.exists())
                else:
                    update._repair(info)
                    self.assertEqual(verify.sha(missing), prior["files"][missing.relative_to(self.root).as_posix()])

    def test_rollback_allows_profile_edits_and_extras_only(self):
        self.legacy()
        args = self.root, "0.4.2", "full", ""
        self.assertEqual(verify.package(*args, hashes=True), [])
        (self.root / "notes.txt").write_bytes(b"notes")
        self.assertIn("notes.txt is not in MANIFEST.json", verify.package(*args, hashes=True))
        (self.root / "profiles/test.yaml").write_bytes(b"changed")
        self.assertEqual(verify.package(*args), [])
        self.assertIn("profiles/test.yaml does not match MANIFEST.json", verify.package(*args, hashes=True))
        (self.root / "serve.ps1").write_bytes(b"changed")
        self.assertIn("serve.ps1 does not match MANIFEST.json", verify.package(*args))

    def test_legacy_requires_combined_provider_home(self):
        man = self.legacy()
        files = man["files"]
        files["share/radiance/kernels/ktqi.dll"] = h(1)
        self.assertEqual(verify.components_problems(man, "full", ""), [])
        for path in ("share/radiance-ktq/kernels/ktqi.dll", r"SHARE\Radiance-KTQ\extra.txt"):
            files[path] = h(2)
            self.assertEqual(verify.components_problems(man, "full", ""),
                             ["isolated provider homes require a components contract"])
            del files[path]

    def test_bundled_goose_launcher(self):
        man = self.legacy("0.4.3-rc.1")
        args = self.root, man["brilliance"], "full", ""
        self.assertTrue(verify.package(*args))
        for path in (*verify._SCHEDULER, *verify._NATIVE_ACP, "dashboard/goose_native_mcp.py",
                     "dashboard/goose_memory.py", "dashboard/goose_tutorial.py"):
            man["files"][path] = h(path)
        man["goose_scheduler"] = {"delivery": "bundled-acp", "runtime": "native-acp",
                                  "launcher_sha256": h("tools/goose/goose.exe")}
        stage_files(self.root, man)
        self.assertEqual(verify.package(*args, hashes=True), [])
        man["goose_scheduler"]["executable_sha256"] = None
        self.write(man)
        self.assertIn("invalid bundled ACP scheduler identity", verify.package(*args))

    def test_optional_goose_cli(self):
        man = self.legacy("2026.12.13")
        args = self.root, man["brilliance"], "full", ""
        for path in (*verify._SCHEDULER, *verify._NATIVE_ACP, "dashboard/goose_cli.py"):
            man["files"][path] = h(path)
        man["goose_scheduler"] = {"delivery": "optional", "runtime": "native-acp",
                                  "launcher_sha256": h("tools/goose/goose.exe"), "executable_sha256": h(3)}
        stage_files(self.root, man)
        self.assertEqual(verify.package(*args, hashes=True), [])
        man["goose_scheduler"]["executable_sha256"] = h("tools/goose/goose.exe")
        self.write(man)
        self.assertIn("invalid optional Goose CLI identity", verify.package(*args))

    def test_gpu_requires_runtime_even_without_any_runtime_files(self):
        for edition in ("full", "server"):
            man = fixture()
            if edition == "server":
                man.update(edition="server", package="Brilliance-win64-server")
                del man["upi"], man["betterbench"]
                man["files"] = {p: v for p, v in man["files"].items()
                                if not re.search(components.FULL_ONLY_PATH, p, re.I)}
                man["files"].update({p: h(p) for p in components.SERVER_REQUIRED})
            man["files"] = {p: v for p, v in man["files"].items() if not p.startswith("runtime/brt/")}
            components.write_product_stage(self.root, man)
            man["components"] = components.build_components(man)
            self.assertEqual(verify.components_problems(man, edition, ""), ["invalid Brilliance Runtime identity"])

    def test_historical_runtime_rollback(self):
        man = self.legacy()
        args = self.root, man["brilliance"], "full", ""
        host, rank, engine = "runtime/brt/radiance.exe", "bin/radiance.exe", "bin/brl_engine.dll"
        man["source_commit"] = "a" * 40
        man["brilliance_runtime"] = dict(schema=2, mode="integrated", device="brt-hip",
                                         supervisor=host, rank=rank, source_commit=man["source_commit"])
        for path in (host, "libexec/brilliance/native-local.yaml", "dashboard/model_plugins.py"):
            man["files"][path] = h(path)
        stage_files(self.root, man)
        self.assertEqual(verify.package(*args, hashes=True), [])
        self.assertEqual(verify.package(*args), [])
        for marker in ("verified_inputs", "developer_inputs"):
            self.assertEqual(verify._runtime_problems({**man, marker: {}}, man["files"], "full", ""),
                             [runtime.INVALID])
        (self.root / engine).write_bytes(engine.encode())
        self.assertIn(engine + " is not in MANIFEST.json", verify.package(*args))
        man["files"][engine] = h(engine)
        self.write(man)
        self.assertIn("invalid Brilliance Runtime identity", verify.package(*args))
        man["brilliance_runtime"].update(schema=3, engine=engine)
        self.write(man)
        self.assertEqual(verify.package(*args), [])
        for name in ("bin/brl_service.dll", "bin/brl_unknown.dll", "runtime/brt/brl_diagnostics.dll"):
            with self.subTest(unmanaged=name):
                (self.root / name).write_bytes(b"unmanaged")
                self.assertIn(name + " is not in MANIFEST.json", verify.package(*args))
                (self.root / name).unlink()
        (self.root / engine).write_bytes(b"damaged")
        self.assertIn(engine + " does not match MANIFEST.json", verify.package(*args))
        (self.root / engine).unlink()
        self.assertIn(engine + " is missing", verify.package(*args))

    def test_runtime_identity_is_closed(self):
        host, rank, engine = "runtime/brt/radiance.exe", "bin/radiance.exe", "bin/brl_engine.dll"
        modules = list(runtime.MODULES)
        for edition in ("full", "server"):
            man = runtime.manifest_for(edition, "pass")
            rt = man["brilliance_runtime"]
            files = {p.casefold(): d for p, d in man["files"].items()}
            self.assertEqual(verify._runtime_problems(man, files, edition, ""), [])
            for change in (dict(schema=2), dict(schema=3), dict(schema=4.0), dict(schema="4"), dict(schema=5),
                           dict(engine="bin/BRL_ENGINE.dll"), dict(engine=rank),
                           dict(engine=[engine]), dict(extra=True), dict(modules=None), dict(modules=modules[0]),
                           dict(modules=modules[::-1]), dict(modules=modules[:-1]), dict(modules=modules + [engine]),
                           dict(modules=[modules[0].upper(), *modules[1:]]), dict(modules=[modules[1], *modules[1:]])):
                with self.subTest(edition=edition, change=change):
                    altered = dict(man, brilliance_runtime=dict(rt, **change))
                    self.assertEqual(verify._runtime_problems(altered, files, edition, ""),
                                     ["invalid Brilliance Runtime identity"])
            for dest, src in ((rank, host), (engine, host), (engine, rank), (modules[0], host),
                              (modules[0], rank), (modules[0], engine), (modules[-1], modules[0])):
                altered = {**files, dest: files[src].upper()}
                self.assertEqual(verify._runtime_problems(man, altered, edition, ""),
                                 ["invalid Brilliance Runtime identity"])

    def test_private_inventory(self):
        for edition in ("full", "server"):
            for cpu in (True, False):
                man = runtime.manifest_for(edition, "pass")
                if cpu:
                    del man["brilliance_runtime"]
                    man["package"] = "Brilliance-win64-" + ("cpu" if edition == "full" else "server-cpu")
                    man["files"] = {p: d for p, d in man["files"].items() if not p.startswith("runtime/brt/")}

                def check(files):
                    folded = {p.casefold(): d for p, d in files.items()}
                    return verify._runtime_problems(dict(man, files=files), folded, edition, "")

                files = man["files"]
                self.assertEqual(check(files), [])
                man["developer_inputs"] = True
                self.assertEqual(check(files), [])
                self.assertEqual(check({p: d for p, d in files.items() if not components.RANK_FILE.search(p)}),
                                 [runtime.INVALID])
                required = (runtime.ENGINE, *runtime.MODULES)
                if edition == "full":
                    required += runtime.MAPS
                for missing in required:
                    with self.subTest(edition=edition, cpu=cpu, missing=missing):
                        self.assertEqual(check({p: d for p, d in files.items() if p != missing}), [runtime.INVALID])
                extras = ("runtime/brt/brl_engine.dll", "tools/BRL_ENGINE.dll", "runtime/brt/brl_diagnostics.dll",
                          "tools/BRL_SERVICE.DLL", r"bin\brl_service.dll", "bin/brl_extra.dll",
                          "bin/brl_extra.map", "tools/brl_diagnostics.map")
                if edition == "server":
                    extras += runtime.MAPS
                for extra in extras:
                    with self.subTest(edition=edition, cpu=cpu, extra=extra):
                        self.assertEqual(check({**files, extra: h(extra)}), [runtime.INVALID])
                self.assertEqual(check({**files, runtime.MODULES[0]: files[runtime.RANK].upper()}), [runtime.INVALID])
                if cpu:
                    man["brilliance_runtime"] = runtime.manifest_for(edition, "pass")["brilliance_runtime"]
                    self.assertEqual(check(files), [runtime.INVALID])

    def test_full_products_and_runtime(self):
        man = fixture()
        files = man["files"]
        for path in ("libexec/brilliance/native-local.yaml", "dashboard/model_plugins.py",
                     runtime.ENGINE, *runtime.MODULES, *runtime.MAPS):
            files[path] = h(path)
        files["runtime/brt/avcodec-62.dll"] = files["bin/avcodec-62.dll"]
        man["brilliance_runtime"] = dict(schema=4, mode="integrated", device="brt-hip", engine=runtime.ENGINE,
                                         modules=list(runtime.MODULES),
                                         supervisor="runtime/brt/radiance.exe", rank="bin/radiance.exe",
                                         source_commit=man["source_commit"])
        stage_files(self.root, man)
        (self.root / "runtime/brt/avcodec-62.dll").write_bytes(b"bin/avcodec-62.dll")
        components.write_product_stage(self.root, man)
        man["components"] = components.build_components(man)
        self.write(man)
        args = self.root, man["brilliance"], "full", ""
        self.assertEqual(verify.package(*args, hashes=True), [])
        service, diagnostics = runtime.MODULES
        (self.root / service).write_bytes(diagnostics.encode())
        (self.root / diagnostics).write_bytes(service.encode())
        for hashes in (True, False):
            self.assertCountEqual(verify.package(*args, hashes=hashes),
                                  [f"{path} does not match MANIFEST.json" for path in runtime.MODULES])
        for path in runtime.MODULES:
            (self.root / path).write_bytes(path.encode())
        extra = "runtime/brt/extra.dll"
        (self.root / extra).write_bytes(extra.encode())
        self.assertIn(extra + " is not in MANIFEST.json", verify.package(*args))
        files[extra] = h(extra)
        components.write_product_stage(self.root, man)
        man["components"] = components.build_components(man)
        self.write(man)
        self.assertEqual(verify.package(*args, hashes=True), ["unexpected runtime file: " + extra])
        (self.root / extra).unlink()
        del files[extra]
        components.write_product_stage(self.root, man)
        man["components"] = components.build_components(man)
        man["components"]["individual_updates"] = True
        self.assertTrue(verify.components_problems(man, "full", ""))
        man["components"]["individual_updates"] = False
        man["brilliance_runtime"]["source_commit"] = "other"
        self.write(man)
        self.assertIn("invalid Brilliance Runtime identity", verify.package(*args))
        man["brilliance_runtime"]["source_commit"] = man["source_commit"]
        product = man["components"]["products"]["desktop"]
        product["individual_updates"] = 0
        self.assertTrue(verify.components_problems(man, "full", ""))
        product["individual_updates"] = False
        (self.root / product["manifest"]).write_bytes(b"{}")
        self.write(man)
        self.assertIn(product["manifest"] + " does not match MANIFEST.json", verify.package(*args))

    def test_server(self):
        man = fixture(cpu=True)
        man.update(edition="server", package="Brilliance-win64-server-cpu")
        del man["upi"], man["betterbench"]
        man["files"] = {p: v for p, v in man["files"].items()
                        if not p.startswith("runtime/brt/") and not re.search(components.FULL_ONLY_PATH, p, re.I)}
        man["files"].update({p: h(p) for p in components.SERVER_REQUIRED})
        man["components"] = components.build_components(man)
        self.assertEqual(verify.components_problems(man, "server", "", "-server-cpu"), [])
        self.assertTrue(verify.components_problems(man, "full", ""))
        self.assertTrue(verify.components_problems(dict(man, variant=None), "server", ""))
        man["files"]["tools/UPI/upi.exe"] = h(3)
        self.assertIn("server edition forbids", verify.components_problems(man, "server", "")[0])


class SharedRuntimeFixtures(unittest.TestCase):
    def test_runtime_manifest_and_tree(self):
        """Run update_verify's independent runtime checks on the shared fixtures."""
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            index = runtime.install_all(Path(tmp))
            self.assertEqual(len(index), len(runtime.EDITIONS) * len(runtime.CASES))
            for case, row in sorted(index.items()):
                with self.subTest(case=case):
                    stage = Path(tmp) / case
                    man = json.loads((stage / "MANIFEST.json").read_text(encoding="utf-8"))
                    files = {p.replace("\\", "/").casefold(): v for p, v in man["files"].items()}
                    errors = verify._runtime_problems(man, files, man["edition"], "")
                    errors += verify.runtime_tree_problems(stage, man)
                    self.assertEqual(errors, [row["updater"]] if row["updater"] else [])


if __name__ == "__main__":
    unittest.main()
