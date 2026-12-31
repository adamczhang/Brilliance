#!/usr/bin/env python3
"""Exercise the pre-snapshot and ZIP licence checks and the staged package audit."""
import hashlib
import json
from contextlib import ExitStack
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from gate_check_lib import run_checks
sys.path.insert(0, str(TOOLS.parent / "engine"))
import components
from package_audit import (COMGR_LICENCE, GOOSE_ACP_FILES, GOOSE_LICENSE_SHA256, HIP_DLLS, INDEX, MODELS, TEXT_RE,
                           THIRD, UPI_EXE, UPI_LICENSE, VERIFIED_MODELS, ZIP_DEV_FILE, Report, accepted_vendor_paths,
                           check_components, check_desktop, check_docs, check_goose_scheduler,
                           check_internal, check_licences, check_manifest, check_plugins, check_profile_paths,
                           check_server, expected_plugins, main)

SCOPE = "win/tools/profile-scope.json"
PROFILE = "win/profiles/tiny.yaml"
TERMS = "win/TERMS-OF-USE.md"
SUPPORT = "win/SUPPORT.md"
PACKAGED_SUPPORT = "docs/SUPPORT.md"
PACKAGED_TERMS = "docs/TERMS-OF-USE.md"
MODEL_INDEX = "win/model-licenses/index.md"
MODEL_LICENCE = "win/model-licenses/tiny-licence.txt"
RUNTIME_INDEX = "win/licenses/THIRD-PARTY.md"
NOTICE = "win/licenses/tiny-runtime.NOTICE"
INSTALL = "win/cmake/RadWindows.cmake"
PACKAGE = "win/package.ps1"
BENCH_BUNDLE = "win/app/stage-betterbench.ps1"
PACKAGE_TEXTS = ("WebView2.LICENSE.txt", "WebView2.NOTICE.txt", "betterbench.LICENSE", "numpy.LICENSE.txt")


def source_fixture():
    scope = {
        "schema": "brilliance-profile-scope/1",
        "profiles": {"tiny": {"support": "Qualified", "models": {"tiny-route": "tiny-model"}}},
        "models": {"tiny-model": {
            "file": "owner/tiny/tiny.rad", "licence": "tiny-licence", "gated": True,
            "index_row": "Tiny model", "use_restrictions": ["Use with attribution."],
            "terms": {"heading": "Tiny model", "required_text": ["You must attribute the model."],
                      "quoted_licence_sections": [["1. Attribution", "2. Other terms"]]},
        }},
    }
    files = {
        PROFILE: "# The repository is gated: accept its terms.\nmodels:\n"
                 "  tiny-route: # comment\n    model: brl://hf/owner/tiny/tiny.rad\n",
        SUPPORT: "## Models and card counts\n| Tiny model | **Qualified**. Profile: `tiny` |\n",
        TERMS: "## The models and their licences\n| Tiny model | Tiny Licence | Yes, below |\n"
               "## Tiny model\nYou must attribute the model. `/terms/licenses/tiny-licence`\n\n"
               "1. Attribution\nRetain the attribution notice.\n",
        MODEL_INDEX: "| Tiny model | Tiny Licence | `/terms/licenses/tiny-licence` |\n",
        MODEL_LICENCE: "1. Attribution\nRetain the attribution notice.\n\n2. Other terms\n",
        RUNTIME_INDEX: "## The DLLs\n"
                       "| `tiny-runtime.dll` | `tiny-runtime.NOTICE` |\n"
                       "| `amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr.dll` | `amd_comgr.LICENSE.txt` |\n"
                       "| `avcodec-62.dll` | `ffmpeg.LICENSE.txt`, `ffmpeg.SOURCE` |\n"
                       "| `WebView2Loader.dll` | `WebView2.LICENSE.txt`, `WebView2.NOTICE.txt` |\n"
                       "`betterbench.LICENSE` and `numpy.LICENSE.txt`\n",
        NOTICE: "Tiny Runtime licence notice\n",
        "win/licenses/ffmpeg.SOURCE": "Corresponding source\n",
        INSTALL: 'install(FILES "sdk/COMGR" DESTINATION share/doc/radiance/third_party\n'
                 '        RENAME amd_comgr.LICENSE.txt)\n'
                 'install(FILES "sdk/FFmpeg" DESTINATION share/doc/radiance/third_party\n'
                 '        RENAME ffmpeg.LICENSE.txt)\n',
        PACKAGE: "Copy-Item -LiteralPath 'sdk/LICENSE.txt' -Destination (Join-Path $thirdParty 'WebView2.LICENSE.txt')\n"
                 "Copy-Item -LiteralPath 'sdk/NOTICE.txt' -Destination (Join-Path $thirdParty 'WebView2.NOTICE.txt')\n",
        BENCH_BUNDLE: "Copy-Item -LiteralPath 'bench/LICENSE' -Destination (Join-Path $Notices 'betterbench.LICENSE')\n"
                      "Copy-Item -LiteralPath 'numpy/LICENSE.txt' -Destination (Join-Path $Notices 'numpy.LICENSE.txt')\n",
        SCOPE: json.dumps(scope),
    }
    return {path: text.encode("utf-8") for path, text in files.items()}


def package_fixture(source, hip, *, server=False):
    files = {"bin/tiny-runtime.dll": b"dll", "bin/avcodec-62.dll": b"dll", "bin/WebView2Loader.dll": b"dll",
             THIRD + "/ffmpeg.LICENSE.txt": b"GNU LESSER GENERAL PUBLIC LICENSE\nVersion 2.1\n"}
    files.update({f"{THIRD}/{name}": b"Runtime licence or notice\n" for name in PACKAGE_TEXTS})
    for path, content in source.items():
        if path.startswith("win/model-licenses/"):
            files[MODELS + "/" + Path(path).name] = content
        elif path.startswith("win/licenses/"):
            files[THIRD + "/" + Path(path).name] = content
        elif path.startswith("win/profiles/"):
            files[path.removeprefix("win/")] = content
        elif path == SUPPORT:
            files[PACKAGED_SUPPORT] = content
        elif path == TERMS:
            files[PACKAGED_TERMS] = content
    if hip:
        files.update({"bin/" + dll: b"hip dll" for dll in HIP_DLLS})
        files[THIRD + "/" + COMGR_LICENCE] = b"COMGR notice\n"
    if server:
        del files["bin/WebView2Loader.dll"]
        for name in PACKAGE_TEXTS:
            del files[THIRD + "/" + name]
        files["MANIFEST.json"] = json.dumps({
            "edition": "server", "package": "Brilliance-1.0.0-abcdef1-win64-server" + ("" if hip else "-cpu"),
        }).encode()
    return files


class LicenceChecksTest(unittest.TestCase):
    def setUp(self):
        self.source = source_fixture()

    def checks(self, package=None):
        ctx = SimpleNamespace(zip="" if package is None else "fixture.zip", source="fixture-source",
                              source_read=self.source.__getitem__, source_names=self.source.keys)
        if package is not None:
            ctx.zip_names = package.keys
            ctx.zip_read = package.__getitem__
            ctx.manifest = json.loads(package.get("MANIFEST.json", b"{}"))
        return {name: result for name, _, result in
                run_checks(TOOLS / "gate_checks", ctx, pre_snapshot=package is None)}

    def assert_failure(self, results, check, expected):
        result = results[check]
        self.assertEqual(result["verdict"], "fail", result)
        self.assertIn(expected, "\n".join(result.get("details", [])))

    def test_complete_source_and_package(self):
        for package in (None, package_fixture(self.source, hip=False), package_fixture(self.source, hip=True)):
            with self.subTest(package=package is not None):
                results = self.checks(package)
                self.assertEqual({k: v["verdict"] for k, v in results.items()},
                                 {"profile-scope": "pass", "runtime-licences": "pass"}, results)

    def test_old_root_rejected_before_route_normalization(self):
        for old in (b"D:/models/hf/", br"D:\u002fmodels/hf/", br"\\builder\share\hf/"):
            self.source[PROFILE] = source_fixture()[PROFILE].replace(b"brl://hf/", old)
            for package in (None, package_fixture(self.source, hip=True)):
                self.assert_failure(self.checks(package), "profile-scope", "machine-specific path")

    def test_repository_profile_terms_and_notices(self):
        # Exercise the release gates on real inputs too, before staging a ZIP.
        root = TOOLS.parents[1]
        paths = {SCOPE, TERMS, SUPPORT, "win/cmake/RadWindows.cmake",
                 "win/package.ps1", "win/app/stage-betterbench.ps1"}
        for folder in ("win/licenses", "win/model-licenses", "win/profiles"):
            paths.update(p.relative_to(root).as_posix() for p in (root / folder).iterdir() if p.is_file())
        ctx = SimpleNamespace(zip="", source=str(root), source_names=lambda: paths,
                              source_read=lambda path: (root / path).read_bytes())
        results = {name: result for name, _, result in run_checks(TOOLS / "gate_checks", ctx, pre_snapshot=True)}
        for name in ("profile-scope", "runtime-licences"):
            self.assertEqual(results[name]["verdict"], "pass", results[name])

    def test_quant_subfolder_keeps_the_repo_owner(self):
        for path in (SCOPE, PROFILE):
            self.source[path] = self.source[path].replace(b"owner/tiny/tiny.rad", b"owner/tiny/v1-next/tiny.rad")
        self.assertEqual(self.checks()["profile-scope"]["verdict"], "pass")
        self.source[PROFILE] = self.source[PROFILE].replace(b"owner/tiny/", b"other/tiny/")
        self.assert_failure(self.checks(), "profile-scope", "expected model routes")

    def test_repeated_scope_section_cannot_hide_routes(self):
        self.source[SCOPE] = b'{"profiles": {},' + self.source[SCOPE].lstrip()[1:]
        result = self.checks()["profile-scope"]
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("duplicate JSON key 'profiles'", result["reason"])

    def test_profile_in_retired_subfolder_fails(self):
        self.source["win/profiles/experimental/other.yaml"] = self.source[PROFILE]
        package = package_fixture(self.source, hip=False)
        for result in (self.checks(), self.checks(package)):
            self.assert_failure(result, "profile-scope", "move the profile into")

    def test_flat_preview_profile_is_checked(self):
        scope = json.loads(self.source[SCOPE])
        scope["profiles"]["second"] = {"support": "Preview", "models": {"tiny-route": "tiny-model"}}
        self.source[SCOPE] = json.dumps(scope).encode()
        self.source[SUPPORT] += b"| Second model | **Preview**. Profile: `second` |\n"
        path = "win/profiles/second.yaml"
        self.source[path] = self.source[PROFILE]
        package = package_fixture(self.source, hip=False)
        self.assertEqual(self.checks()["profile-scope"]["verdict"], "pass")
        self.assertEqual(self.checks(package)["profile-scope"]["verdict"], "pass")
        self.source[path] = self.source[path].replace(b"tiny.rad", b"wrong.rad")
        self.assert_failure(self.checks(), "profile-scope", "expected model routes")
        del package["profiles/second.yaml"]
        self.assert_failure(self.checks(package), "profile-scope", "missing from shipped profiles")

    def test_missing_model_licence(self):
        del self.source[MODEL_LICENCE]
        self.assert_failure(self.checks(), "profile-scope", MODEL_LICENCE + " is missing")

    def test_package_licence_copy_rule_and_zip_content_are_both_required(self):
        self.source[BENCH_BUNDLE] = self.source[BENCH_BUNDLE].replace(b"$Notices 'numpy.LICENSE.txt'",
                                                                     b"$Other 'numpy.LICENSE.txt'")
        self.assert_failure(self.checks(), "runtime-licences", "has no package copy rule for numpy.LICENSE.txt")
        package = package_fixture(self.source, hip=False)
        del package[f"{THIRD}/WebView2.NOTICE.txt"]
        self.assert_failure(self.checks(package), "runtime-licences", "WebView2.NOTICE.txt is required")

    def test_missing_licence_index_link(self):
        self.source[MODEL_INDEX] = self.source[MODEL_INDEX].replace(b"/terms/licenses/tiny-licence", b"no link")
        self.assert_failure(self.checks(), "profile-scope", "must link /terms/licenses/tiny-licence")

    def test_missing_terms_section(self):
        self.source[TERMS] = self.source[TERMS].replace(b"## Tiny model", b"## Different model")
        self.assert_failure(self.checks(), "profile-scope", "missing pass-through section")

    def test_incomplete_quoted_terms(self):
        self.source[TERMS] = self.source[TERMS].replace(b"Retain the attribution notice.", b"")
        self.assert_failure(self.checks(), "profile-scope", "must carry the full licence passage")

    def test_missing_runtime_notice(self):
        for content in (None, b""):
            with self.subTest(content=content):
                self.source[NOTICE] = content or b""
                if content is None:
                    del self.source[NOTICE]
                results = self.checks()
                self.assert_failure(results, "runtime-licences", NOTICE + ", which is missing or empty")

    def test_every_shipped_licence_text_is_indexed(self):
        # The package audit refuses a text the index does not name in backticks.
        folder = TOOLS.parent / "licenses"
        named = set(TEXT_RE.findall((folder / "THIRD-PARTY.md").read_text(encoding="utf-8")))
        shipped = {path.name for path in folder.iterdir()} - {"THIRD-PARTY.md"}
        self.assertEqual(sorted(shipped - named), [])

    def test_missing_sdk_install_rule(self):
        self.source[INSTALL] = self.source[INSTALL].replace(COMGR_LICENCE.encode(), b"other.LICENSE.txt")
        self.assert_failure(self.checks(), "runtime-licences", "has no install rule for " + COMGR_LICENCE)

    def test_unlisted_profile(self):
        self.source["win/profiles/other.yaml"] = self.source[PROFILE]
        self.assert_failure(self.checks(), "profile-scope", "other: in shipped profiles")

    def test_duplicate_profile_name(self):
        self.source["win/profiles/tiny.yml"] = self.source[PROFILE]
        self.assert_failure(self.checks(), "profile-scope", "duplicate shipped profile name tiny")

    def test_stale_profile(self):
        del self.source[PROFILE]
        self.assert_failure(self.checks(), "profile-scope", "tiny: in " + SCOPE + ", missing from shipped profiles")

    def test_changed_model_route_or_file(self):
        for original, replacement in ((b"tiny-route", b"new-route"), (b"tiny.rad", b"new.rad")):
            with self.subTest(original=original):
                self.source[PROFILE] = source_fixture()[PROFILE].replace(original, replacement)
                self.assert_failure(self.checks(), "profile-scope", "expected model routes")

    def test_changed_gate_status(self):
        self.source[PROFILE] = self.source[PROFILE].replace(b"The repository is gated:", b"Open access.")
        self.assert_failure(self.checks(), "profile-scope", "repository gating disagrees")

    def test_changed_support_label(self):
        self.source[SUPPORT] = self.source[SUPPORT].replace(b"Qualified", b"Preview")
        self.assert_failure(self.checks(), "profile-scope", "differs from SUPPORT.md ('Preview')")

    def test_zip_reads_the_packaged_profile_and_notices(self):
        package = package_fixture(self.source, hip=False)
        package["profiles/tiny.yaml"] = package["profiles/tiny.yaml"].replace(b"tiny.rad", b"new.rad")
        del package[THIRD + "/tiny-runtime.NOTICE"]
        results = self.checks(package)
        self.assert_failure(results, "profile-scope", "expected model routes")
        self.assert_failure(results, "runtime-licences", "tiny-runtime.NOTICE is required")

    def test_zip_requires_support_and_terms_at_the_shipped_paths(self):
        for packaged_path in (PACKAGED_SUPPORT, PACKAGED_TERMS):
            with self.subTest(path=packaged_path):
                package = package_fixture(self.source, hip=False)
                package[Path(packaged_path).name] = package.pop(packaged_path)
                self.assert_failure(self.checks(package), "profile-scope", f"{packaged_path} is missing")

    def audit(self, files):
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            root = Path(tmp)
            stage = root / "stage"
            for base, tree in ((root, {INSTALL: self.source[INSTALL], "CMakeLists.txt": b""}), (stage, files)):
                for rel, content in tree.items():
                    path = base / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
            report = Report()
            check_licences(stage, root, report)
            return report

    def test_indexed_plugin_attribution_is_required(self):
        name = "plugin.THIRD_PARTY.md"
        self.source[RUNTIME_INDEX] += f"`{name}`\n".encode()
        self.assert_failure(self.checks(), "runtime-licences", name)
        files = package_fixture(self.source, hip=False)
        self.assertIn(name + " is required", "\n".join(self.audit(files).errors))
        files[THIRD + "/" + name] = b"Third-party credits"
        self.assertEqual(self.audit(files).errors, [])

    def test_only_known_rank_dlls_are_first_party(self):
        files = package_fixture(self.source, hip=False)
        files.update({p: p.encode() for p in components.RANK_DLLS})
        self.assertEqual(self.audit(files).errors, [])
        self.assertEqual(self.checks(files)["runtime-licences"]["verdict"], "pass")
        files["bin/brl_unknown.dll"] = b"extra"
        self.assert_failure(self.checks(files), "runtime-licences", "brl_unknown.dll has no row")

    def test_cpu_only_package_audit(self):
        report = self.audit(package_fixture(self.source, hip=False))
        self.assertEqual(report.errors + report.warnings, [])

    def test_server_shares_index_but_only_omits_full_notices(self):
        for hip in (False, True):
            files = package_fixture(self.source, hip, server=True)
            self.assertEqual(files[INDEX], self.source[RUNTIME_INDEX])
            report = self.audit(files)
            self.assertEqual(report.errors + report.warnings, [])
            result = self.checks(files)["runtime-licences"]
            self.assertEqual(result["verdict"], "pass", result)
            required = ["ffmpeg.LICENSE.txt", "tiny-runtime.NOTICE"]
            if hip:
                required.append(COMGR_LICENCE)
            for name in required:
                missing = files.copy()
                del missing[f"{THIRD}/{name}"]
                self.assertIn(name + " is required", "\n".join(self.audit(missing).errors))
                self.assert_failure(self.checks(missing), "runtime-licences", name + " is required")
            for name in PACKAGE_TEXTS:
                extra = {**files, f"{THIRD}/{name}": b"unexpected"}
                self.assertIn(name, "\n".join(self.audit(extra).errors))
            for manifest in (b"{}", b'{"edition":"full"}', b'{"edition":"Server"}'):
                errors = "\n".join(self.audit({**files, "MANIFEST.json": manifest}).errors)
                for name in PACKAGE_TEXTS:
                    self.assertIn(name + " is required", errors)

    def test_hip_package_audit_requires_comgr_text(self):
        files = package_fixture(self.source, hip=True)
        report = self.audit(files)
        self.assertEqual(report.errors + report.warnings, [])
        del files[THIRD + "/" + COMGR_LICENCE]
        report = self.audit(files)
        self.assertIn(COMGR_LICENCE + " is required", "\n".join(report.errors))
        self.assert_failure(self.checks(files), "runtime-licences", COMGR_LICENCE + " is required")

    def test_hip_kernel_prevents_cpu_only_exemption(self):
        for rel in ("share/radiance/kernels/libr4d.dll", "share/radiance-ktq/kernels/ktqi.dll",
                    "share/radiance-gguf/kernels/q4g_kernels.dll", "share/radiance/kernels/ktqi.dll",
                    "share/radiance-q4g/kernels/q4g_kernels.dll"):
            with self.subTest(rel=rel):
                files = package_fixture(self.source, hip=False)
                files[rel] = b"hip kernel library"
                report = self.audit(files)
                self.assertIn(COMGR_LICENCE + " is required", "\n".join(report.errors))
                self.assert_failure(self.checks(files), "runtime-licences", COMGR_LICENCE + " is required")

    def test_cpu_only_still_requires_ffmpeg_licence(self):
        files = package_fixture(self.source, hip=False)
        del files[THIRD + "/ffmpeg.LICENSE.txt"]
        report = self.audit(files)
        self.assertIn("ffmpeg.LICENSE.txt is required", "\n".join(report.errors))


class EditionAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"])
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name)
        self.manifest = {"edition": "server", "brilliance": "1.0.0", "source_commit": "abcdef1" + "0" * 33,
                         "package": "Brilliance-1.0.0-abcdef1-win64-server-cpu", "files": {}}
        self.add(VERIFIED_MODELS, b"{}")

    def add(self, rel, data=b"fixture"):
        path = self.stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.manifest["files"][rel] = hashlib.sha256(data).hexdigest()

    def audit(self, **fields):
        (self.stage / "MANIFEST.json").write_text(json.dumps({**self.manifest, **fields}), encoding="utf-8")
        report = Report()
        # These small fixtures exercise the outer manifest checks independently
        # of component regeneration and its complete engine and plugin inventory.
        with patch("package_audit.check_components"):
            check_manifest(self.stage, report)
        return "\n".join(report.errors)

    def test_edition_is_exact_and_must_match_package(self):
        self.assertEqual(self.audit(), "")
        for invalid in ("Server", "FULL", "", None, 1, ["server"]):
            self.assertIn("invalid edition", self.audit(edition=invalid))
        full = "Brilliance-1.0.0-abcdef1-win64-cpu"
        self.assertIn("package name", self.audit(package=full))
        self.assertIn("package name", self.audit(edition="full"))
        self.assertIn("variant", self.audit(variant="server"))
        for key in ("betterbench", "goose_scheduler", "upi"):
            self.assertIn(key, self.audit(**{key: None}))
        # Omitting edition cannot turn the new layout into an old Full package.
        self.assertIn("upi provenance", self.audit(edition="full", package=full))
        del self.manifest["edition"]
        self.assertIn("upi provenance", self.audit(package=full))
        self.assertIn("package name", self.audit())

    def test_verified_models_required_in_both_editions(self):
        del self.manifest["files"][VERIFIED_MODELS]
        (self.stage / VERIFIED_MODELS).unlink()
        self.assertIn("missing " + VERIFIED_MODELS, self.audit())
        self.assertIn("missing " + VERIFIED_MODELS, self.audit(edition="full", upi={}))

    def test_full_gpu_package_name(self):
        base = "Brilliance-1.0.0-abcdef1-win64"
        self.assertIn("handoff", self.audit(edition="full", package=base + "-full", handoff="legacy-to-full"))
        for suffix in ("", "-server", "-full-cpu"):
            self.assertIn("package name", self.audit(edition="full", package=base + suffix))
        errors = self.audit(edition="full", package=base + "-full", toolchain={"gpu_targets": []})
        self.assertNotIn("package name", errors)
        self.assertIn("gpu_targets", errors)
        self.assertIn("missing or mismatched Brilliance Runtime", errors)

    def test_upi_release_pins(self):
        pin = accepted_vendor_paths()["tools/upi/upi.exe"]
        self.assertEqual(pin["sha256"], "29703ea7c6e9cf570139bdeed86a52533e9e6d96de15bf40962782a21c960409")
        self.assertEqual(pin["license_sha256"], "dfa1c5de9de5ea19a0eba4f2464dc27c22cb36715ad9f380d4b7e46a267e34d5")

    def stage_upi(self):
        self.add(UPI_EXE, b"pinned executable")
        self.add(UPI_LICENSE, b"pinned licence")
        for name in ("upi_chat.py", "profile_fit.py", "verified_models.py", "attachments.py", "chat.js", "chat.css"):
            self.add("dashboard/" + name)
        files = self.manifest["files"]
        pins = {UPI_EXE: {"sha256": files[UPI_EXE], "license_sha256": files[UPI_LICENSE], "accounts": []}}
        self.enterContext(patch("package_audit.accepted_vendor_paths", return_value=pins))
        return {"version": "0.5.15", "sha256": files[UPI_EXE]}

    def stage_full(self):
        self.manifest.update(edition="full", package="Brilliance-1.0.0-abcdef1-win64-cpu")
        for tool in ("rad-info.exe", "rad-convert.exe", "rad-sidecar.exe",
                     "rad-tokcheck.exe", "rad-export", "rad-export.cmd"):
            self.add("bin/" + tool)

    def test_zip_developer_exclusions_match_both_powershell_checks(self):
        for script in (TOOLS.parent / "package.ps1", TOOLS / "package-check.ps1"):
            self.assertIn("'" + ZIP_DEV_FILE.pattern + "'", script.read_text(encoding="utf-8"), script)

    def test_full_zip_requires_retained_tools(self):
        self.stage_full()
        self.manifest["upi"] = self.stage_upi()
        self.add("share/radiance/kernels/libref.dll")
        self.add("share/radiance/recipes/sample.recipe")
        self.assertEqual(self.audit(), "")
        for rel in sorted(self.manifest["files"]):
            if rel.startswith("bin/rad-"):
                del self.manifest["files"][rel]
                (self.stage / rel).unlink()
                self.assertIn("missing Full tool " + rel, self.audit())
                self.add(rel)

    def test_full_zip_rejects_hashed_developer_files_but_keeps_historical_ownership(self):
        self.stage_full()
        self.manifest["upi"] = self.stage_upi()
        paths = ("bin/rad-kbench.exe", "bin/RAD-YAML.EXE", "bin/rad-schemas.exe",
                 "bin/RAD-DRAFTER.EXE", "bin/rad-drafter.pdb", "bin/rad-drafter.map",
                 "bin/rad-kbench.pdb", "bin/rad-schemas.map", "share/radiance/kernels.rkb",
                 "share/radiance/kernels_moe.rkb", "share/radiance/fixtures/model.RKB")
        for rel in paths:
            self.add(rel)
        errors = self.audit()
        for rel in paths:
            self.assertIn("developer file in ZIP: " + rel, errors)
            # A previous install must keep its original ownership for repair and rollback.
            self.assertEqual(components.product_for(rel), "diagnostics")
            self.assertEqual(components.classify(rel), "engine")

    def test_pre_edition_full_keeps_its_tools_and_replays(self):
        del self.manifest["edition"]
        self.manifest.update(brilliance="0.4.2", package="Brilliance-0.4.2-abcdef1-win64-cpu")
        del self.manifest["files"][VERIFIED_MODELS]
        (self.stage / VERIFIED_MODELS).unlink()
        self.add("bin/rad-kbench.exe")
        self.add("bin/rad-drafter.exe")
        self.add("share/radiance/kernels.rkb")
        components.validate_manifest(self.manifest)
        self.assertEqual(self.audit(), "")

    def test_full_requires_exact_upi_provenance_and_pinned_files(self):
        self.stage_full()
        source = self.stage_upi()
        self.assertIn("upi provenance", self.audit())
        self.manifest["upi"] = source
        self.assertEqual(self.audit(), "")
        for invalid in (None, [], {}, dict(source, version="0.5.14"), dict(source, sha256="1" * 64),
                        dict(source, extra="unexpected")):
            self.assertIn("upi provenance", self.audit(upi=invalid))
        for key in ("goose", "goose_scheduler"):
            self.assertIn("Goose provenance", self.audit(**{key: None}))
        # Even updating both hashes in the manifest cannot authorize different bytes.
        self.add(UPI_EXE, b"substitute")
        self.add(UPI_LICENSE, b"substitute licence")
        source["sha256"] = self.manifest["files"][UPI_EXE]
        self.add("tools/upi/extra.exe")
        self.add("tools/Goose/goose.exe")
        self.add("dashboard/goose.js")
        errors = self.audit()
        for rel in (UPI_EXE, UPI_LICENSE, "tools/upi/extra.exe", "tools/Goose/goose.exe", "dashboard/goose.js"):
            self.assertIn(rel, errors)

    def test_standalone_hashes_upi_directly_without_install_manifest(self):
        (self.stage / VERIFIED_MODELS).unlink()
        del self.manifest["files"][VERIFIED_MODELS]
        self.stage_upi()
        for module in components.SHARED_MODULES:
            self.add("engine/" + module)
        for rel in ("Brilliance Desktop.exe", "bin/BrillianceDashboard.exe", "bin/WebView2Loader.dll",
                    "dashboard/desktop_engine.py", "dashboard/desktop_engine.js", "dashboard/index.html",
                    "tools/dashboard.ps1", "runtime/python/python.exe", "bin/msvcp140.dll",
                    "bin/vcruntime140.dll", "bin/vcruntime140_1.dll",
                    THIRD + "/WebView2.LICENSE.txt", THIRD + "/WebView2.NOTICE.txt"):
            self.add(rel)
        (self.stage / "user").mkdir()

        def errors():
            report = Report()
            with patch("package_audit.DESKTOP_ONLY", True):
                check_desktop(self.stage, report)
            return "\n".join(report.errors)

        self.assertEqual(errors(), "")
        for rel in (UPI_EXE, UPI_LICENSE, "dashboard/upi_chat.py", "dashboard/profile_fit.py",
                    "dashboard/verified_models.py", "dashboard/attachments.py", "dashboard/chat.js", "dashboard/chat.css"):
            with self.subTest(rel=rel):
                original = (self.stage / rel).read_bytes()
                (self.stage / rel).unlink()
                self.assertIn(rel, errors())
                self.add(rel, original)
        for path in (*components.RANK_DLLS, *components.RANK_MAPS, "tools/BRL_DIAGNOSTICS.DLL"):
            self.add(path)
        leaked = errors()
        for path in (*components.RANK_DLLS, *components.RANK_MAPS, "tools/BRL_DIAGNOSTICS.DLL"):
            self.assertIn(path, leaked)
        self.add(UPI_EXE, b"substitute")
        self.add(UPI_LICENSE, b"substitute licence")
        self.add("Updater.exe")
        self.add("engine/manage.py")
        self.add(VERIFIED_MODELS)
        result = errors()
        for rel in (UPI_EXE, UPI_LICENSE, "Updater.exe", "engine/manage.py", VERIFIED_MODELS):
            self.assertIn(rel, result)
        self.add("MANIFEST.json", b"{}")
        self.assertIn("MANIFEST.json", errors())

    def test_server_requires_current_component_contract(self):
        for extra in ({}, {"components": {"schema": 1}}):
            path = self.stage / "MANIFEST.json"
            path.write_text(json.dumps({**self.manifest, **extra}), encoding="utf-8")
            report = Report()
            check_manifest(self.stage, report)
            self.assertIn("Server requires components schema 2", "\n".join(report.errors))

    def test_receipt_validation_only_for_product_manifests(self):
        components = {"schema": 2}
        self.manifest["components"] = components
        with patch("package_audit._load_source_helper") as load:
            helper = load.return_value
            helper.build_components.return_value = components
            report = Report()
            check_components(str(self.stage), self.manifest, report)
            self.assertEqual(report.errors, [])
            helper.check_product_stage.assert_not_called()

            components["products"] = {}
            for error in (ValueError("invalid receipt"), OSError("unreadable receipt")):
                helper.check_product_stage.reset_mock()
                helper.check_product_stage.side_effect = error
                report = Report()
                check_components(str(self.stage), self.manifest, report)
                helper.check_product_stage.assert_called_once_with(self.stage, self.manifest)
                self.assertEqual(report.errors, ["components: " + str(error)])

    def test_product_receipts_are_hashed_like_payload_files(self):
        for name in ("server", "updater"):
            self.add(f"components/{name}/MANIFEST.json", b"{}")
        self.assertEqual(self.audit(), "")
        (self.stage / "components/server/MANIFEST.json").write_bytes(b"changed")
        del self.manifest["files"]["components/updater/MANIFEST.json"]
        errors = self.audit()
        self.assertIn("components/server/MANIFEST.json does not match its SHA-256", errors)
        self.assertIn("components/updater/MANIFEST.json is not listed", errors)

    def test_server_rejects_full_payload_even_with_correct_hashes(self):
        paths = ("Brilliance Desktop.exe", "dashboard/model_plugins.py", "tools/goose/goose.exe",
                 "tools/upi/upi.exe", "tools/upi/LICENSE.txt", "dashboard/upi_chat.py",
                 "bin/WebView2Loader.dll", "runtime/python/Lib/site-packages/betterbench/cli.py",
                 "runtime/python/Lib/site-packages/numpy/__init__.py", "bin/RAD-CONVERT.EXE",
                 "bin/rad-sidecar.exe", "bin/rad-export", "bin/rad-export.cmd", "bin/rad-drafter.exe",
                 "bin/rad-info.exe", *components.RANK_MAPS,
                 "libexec/brilliance/resolve-stacks.py", "tools/STACKS.md",
                 "bin/tekken-to-hf.cmd", "libexec/brilliance/tekken_to_hf.py",
                 "share/radiance/quantizers/libquant.dll", "share/radiance/recipes/test.recipe",
                 "bin/rad-tokcheck.exe", "bin/rad-schemas.exe", "bin/rad-yaml.exe", "bin/rad-kbench.exe",
                 "bin/device_test.exe", "bin/r4d_selftest.exe", "share/radiance/kernels.rkb",
                 "share/radiance/fixtures/extra.txt", "tools/validate-rdna4.ps1",
                 *(f"{THIRD}/{name}" for name in PACKAGE_TEXTS))
        for path in paths:
            self.add(path)
        errors = self.audit()
        for path in paths:
            self.assertIn("Full-only file in Server: " + path, errors)

    def test_cpu_rank_files_and_full_maps(self):
        for path in ("bin/radiance.exe", *components.RANK_DLLS):
            self.add(path, path.encode())
        for inputs in ({"verified_inputs": {}}, {"developer_inputs": True}):
            self.assertEqual(self.audit(**inputs), "")
            self.assertIn("CPU package includes", self.audit(brilliance_runtime={}, **inputs))
            self.assertIn("missing or unexpected rank files", self.audit(files={}, **inputs))
        self.stage_full()
        self.manifest["upi"] = self.stage_upi()
        self.assertIn("bin/brl_diagnostics.map", self.audit())
        for path in components.RANK_MAPS:
            self.add(path, path.encode())
        self.assertEqual(self.audit(), "")
        self.add("bin/brl_diagnostics.dll", b"bin/brl_service.dll")
        self.assertIn("duplicate image hash", self.audit())
        self.add("bin/brl_diagnostics.dll", b"bin/brl_diagnostics.dll")
        for extra in ("runtime/brt/brl_diagnostics.dll", "tools/BRL_SERVICE.DLL", "bin/brl_extra.dll",
                      "bin/brl_extra.map", "tools/brl_service.map"):
            with self.subTest(extra=extra):
                self.add(extra)
                self.assertIn("missing or unexpected rank files", self.audit())
                del self.manifest["files"][extra]
                (self.stage / extra).unlink()

    def test_server_runtime_and_hashes(self):
        host, rank = "runtime/brt/radiance.exe", "bin/radiance.exe"
        self.manifest.update(package="Brilliance-1.0.0-abcdef1-win64-server",
                             toolchain={"gpu_targets": ["gfx1201", "gfx1200"]},
                             brilliance_runtime=dict(schema=2, mode="integrated", device="brt-hip",
                                                     supervisor=host, rank=rank,
                                                     source_commit=self.manifest["source_commit"]))
        self.add(host, b"supervisor")
        self.add(rank, b"worker")
        for path in ("bin/avcodec-62.dll", "runtime/brt/avcodec-62.dll", "libexec/brilliance/native-local.yaml"):
            self.add(path)
        self.assertIn("missing launch component engine/model_plugins.py", self.audit())
        self.add("engine/model_plugins.py")
        self.assertEqual(self.audit(), "")
        rt = self.manifest["brilliance_runtime"]
        rt.update(schema=3, engine=components.RANK_ENGINE)
        self.add(components.RANK_ENGINE, b"engine")
        self.assertEqual(self.audit(), "")  # Historical schema 3.
        self.assertIn("missing or unexpected rank files", self.audit(verified_inputs={}))
        rt.update(schema=4, modules=list(components.RANK_MODULES))
        for path in components.RANK_MODULES:
            self.add(path, path.encode())
        self.assertEqual(self.audit(verified_inputs={}), "")
        for modules in (rt["modules"][::-1], rt["modules"][:-1], rt["modules"] * 2, "bin/brl_service.dll"):
            self.assertIn("module order", self.audit(brilliance_runtime=dict(rt, modules=modules)))
        for path in (host, rank, components.RANK_ENGINE, components.RANK_MODULES[0]):
            original = (self.stage / path).read_bytes()
            self.add(path, components.RANK_MODULES[-1].encode())
            self.assertIn("duplicate image hash", self.audit())
            self.add(path, original)
        self.assertIn("gpu_targets", self.audit(toolchain={"gpu_targets": ["gfx1200"]}))
        self.add("runtime/brt/avcodec-62.dll", b"wrong copy")
        self.assertIn("dependency mismatch", self.audit())
        (self.stage / rank).write_bytes(b"changed")
        self.assertIn("does not match its SHA-256", self.audit())

    def test_server_launchers(self):
        for module in components.SERVER_MODULES:
            self.add("engine/" + module)
        for path in ("Brilliance Server.cmd", "serve.ps1", "Updater.exe", "bin/radiance.exe",
                     "tools/support-report.ps1",
                     "libexec/brilliance/support-v1.json", "libexec/brilliance/native-local.yaml",
                     "runtime/python/python.exe", "bin/brl-stacks.exe"):
            self.add(path)
        (self.stage / "user").mkdir()
        report = Report()
        check_server(self.stage, report)
        self.assertEqual(report.errors, [])
        for path in ("engine/manage.py", "engine/hfget.py", "bin/brl-stacks.exe"):
            (self.stage / path).unlink()
        (self.stage / "tools/support-report.ps1").unlink()
        (self.stage / "libexec/brilliance/support-v1.json").unlink()
        check_server(self.stage, report)
        for path in ("engine/manage.py", "engine/hfget.py", "bin/brl-stacks.exe"):
            self.assertIn(path + " is missing", "\n".join(report.errors))
        self.assertIn("tools/support-report.ps1 is missing", "\n".join(report.errors))
        self.assertIn("libexec/brilliance/support-v1.json is missing", "\n".join(report.errors))

    def test_server_guides(self):
        docs = [("win/app/README.txt", "README.txt"), ("win/SERVER.md", "docs/SERVER.md"),
                ("win/tools/stacks/README.md", "tools/STACKS.md"),
                ("win/DASHBOARD.md", "docs/DASHBOARD.md"),
                ("win/rdna4/VALIDATE-RDNA4.md", "docs/VALIDATE-RDNA4.md"),
                ("win/rdna4/VALIDATE-GFX1200.md", "docs/VALIDATE-GFX1200.md")]
        (self.stage / "MANIFEST.json").write_bytes(b'{"edition":"server"}')
        self.add("README.txt", (TOOLS.parent / "app/README-server.txt").read_bytes())
        self.add("docs/SERVER.md", (TOOLS.parent / "SERVER.md").read_bytes())
        with patch("package_audit.docs_check.RELEASE_DOCS", docs):
            report = Report()
            check_docs(self.stage, TOOLS.parents[1], report)
            self.assertEqual(report.errors, [])
            self.add("README.txt", (TOOLS.parent / "app/README.txt").read_bytes())
            self.add("docs/DASHBOARD.md")
            check_docs(self.stage, TOOLS.parents[1], report)
            self.assertIn("README.txt differs", "\n".join(report.errors))
            self.assertIn("docs/DASHBOARD.md ships", "\n".join(report.errors))

    def test_shared_runtime_fixtures(self):
        """Run package_audit.check_manifest over the shared runtime fixture set."""
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import runtime_fixtures
        pins = {UPI_EXE: {"sha256": runtime_fixtures.h(UPI_EXE),
                          "license_sha256": runtime_fixtures.h(UPI_LICENSE), "accounts": []}}
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            index = runtime_fixtures.install_all(Path(tmp))
            self.assertEqual(len(index), len(runtime_fixtures.EDITIONS) * len(runtime_fixtures.CASES))
            for case, row in sorted(index.items()):
                with self.subTest(case=case):
                    stage = Path(tmp) / case
                    with ExitStack() as stack:
                        stack.enter_context(patch("package_audit.check_components"))
                        stack.enter_context(patch("package_audit.check_provider_catalog"))
                        stack.enter_context(patch("package_audit.accepted_vendor_paths", return_value=pins))
                        report = Report()
                        check_manifest(stage, report)
                    errors = "\n".join(report.errors)
                    if row["audit"]:
                        self.assertIn(row["audit"], errors)
                    else:
                        self.assertEqual(report.errors, [], errors)


class NativePathAuditTest(unittest.TestCase):
    def audit(self, files):
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            for rel, content in files.items():
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            report = Report()
            check_internal(tmp, report)
            return report

    def test_builder_paths_fail_in_engine_launchers_plugins_and_map(self):
        files = {
            "bin/radiance.exe": b"RSDS\0C:\\Users\\Different Builder\\src\\radiance.pdb\0",
            "Brilliance.exe": b"\xff" + "G:/scratch/uni\u0107ode/launcher.cpp\0".encode("utf-16-le"),
            "share/radiance/kernels/libgpu.dll": b"\0D:/SDK/include/hip_runtime.h\0",
            "bin/radiance.map": b"row \\\\builder\\share\\objects\\kernel.obj\n",
        }
        report = self.audit(files)
        self.assertEqual(len(report.errors), len(files))
        for rel in files:
            self.assertIn(rel, "\n".join(report.errors))

    def test_neutral_paths_and_vendor_runtimes_pass(self):
        vendor = b"C:\\Users\\<vendor>\\runtime.pdb\0"
        report = self.audit({
            "bin/radiance.exe": (b"/brilliance/src/core/main.cpp\0radiance.pdb\0"
                                 b"C:\\Windows\\System32\0https://example.org/source\0"
                                 b"base64,Aa11//abc/def/ghi\0"
                                 rb"[\\x7F\x00-\x1F]" b"\0"),
            "bin/amdhip64_7.dll": vendor,
            "bin/avcodec-62.dll": vendor,
            "bin/msvcp140_2.dll": vendor,
            "bin/libomp.dll": vendor,
            "bin/WebView2Loader.dll": vendor,
            "runtime/python/DLLs/_socket.pyd": vendor,
            "tools/goose/goose-acp.exe": vendor,
        })
        self.assertEqual(report.errors, [])
        self.assertIn("appears in 7 files", "\n".join(report.warnings))

    def test_accepted_vendor_path_requires_the_account_location_and_bytes(self):
        approved = b"C:\\Users\\" + b"FixtureVendor\\runtime.pdb\0"
        unexpected = b"C:\\Users\\" + b"UnexpectedVendor\\other.pdb\0"
        pinned = approved + unexpected
        path = "runtime/python/DLLs/_socket.pyd"
        unrelated = "runtime/python/DLLs/_ctypes.pyd"
        records = {path: {"sha256": hashlib.sha256(pinned).hexdigest(), "accounts": ["fixturevendor"]}}
        with patch("package_audit.accepted_vendor_paths", return_value=records):
            report = self.audit({path: pinned, unrelated: pinned})
            changed = self.audit({path: pinned + b"changed binary"})
        self.assertEqual(report.errors, [])
        self.assertIn(f"appears in 1 hash-pinned files ({path})", "\n".join(report.notes))
        self.assertIn(f"FixtureVendor appears in 1 files ({unrelated})", "\n".join(report.warnings))
        self.assertIn("UnexpectedVendor appears in 2 files", "\n".join(report.warnings))
        self.assertNotIn("accepted vendor path", "\n".join(changed.notes))
        self.assertIn(f"FixtureVendor appears in 1 files ({path})", "\n".join(changed.warnings))

    def test_only_exact_upi_bytes_and_location_get_vendor_path_rules(self):
        data = b"RSDS\0G:/vendor/build/upi.pdb\0"
        pin = {UPI_EXE: {"sha256": hashlib.sha256(data).hexdigest(), "accounts": []}}
        with patch("package_audit.accepted_vendor_paths", return_value=pin):
            self.assertEqual(self.audit({UPI_EXE: data}).errors, [])
            self.assertTrue(self.audit({UPI_EXE: data + b"changed"}).errors)
            self.assertTrue(self.audit({"bin/upi.exe": data}).errors)

    def test_optional_goose_requires_launcher_and_installer_without_full_cli(self):
        path = "tools/goose/goose.exe"
        pin = accepted_vendor_paths()[path]
        source = {key: pin[key] for key in ("source", "archive", "archive_sha256")}
        manifest = {"goose_scheduler": source}
        files = {path: pin["sha256"], "tools/goose/LICENSE.txt": pin["license_sha256"]}
        for dll in pin["dlls"]:
            files["tools/goose/" + dll] = files["bin/" + dll] = "a" * 64

        def errors():
            report = Report()
            check_goose_scheduler(manifest, files, report)
            return report.errors

        self.assertFalse(errors())  # Older bundled package.
        source.update(delivery="optional", executable_sha256=pin["sha256"], launcher_sha256="b" * 64)
        files[path] = source["launcher_sha256"]
        self.assertTrue(errors())
        files["dashboard/goose_cli.py"] = "c" * 64
        self.assertFalse(errors())
        files["tools/duplicate.exe"] = pin["sha256"]
        self.assertTrue(errors())
        del files["tools/duplicate.exe"]
        files[path] = "d" * 64
        self.assertTrue(errors())

    def test_bundled_acp_requires_native_modules_and_launcher_without_cli(self):
        path = "tools/goose/goose.exe"
        pins = accepted_vendor_paths()
        pin = pins.get(path, {})
        acp_sha = pins.get("tools/goose/goose-acp.exe", {}).get("sha256", "e" * 64)
        launcher_sha = "b" * 64
        manifest = {"brilliance": "0.4.5",
                    "goose_scheduler": {"delivery": "bundled-acp", "runtime": "native-acp",
                                        "launcher_sha256": launcher_sha}}
        files = {path: launcher_sha, "tools/goose/LICENSE.txt": pin.get("license_sha256", GOOSE_LICENSE_SHA256),
                 "tools/goose/goose-acp.exe": acp_sha}
        for name in GOOSE_ACP_FILES:
            if name != "tools/goose/goose-acp.exe":
                files[name] = "c" * 64
        for dll in pin.get("dlls", ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]):
            files["tools/goose/" + dll] = files["bin/" + dll] = "a" * 64

        def errors():
            report = Report()
            check_goose_scheduler(manifest, files, report)
            return report.errors

        self.assertEqual(errors(), [])
        for extra in ({"executable_sha256": pin.get("sha256", "f" * 64)},
                      {"archive": "goose.zip"}, {"source": "https://example.invalid"}):
            saved = dict(manifest["goose_scheduler"])
            manifest["goose_scheduler"].update(extra)
            self.assertTrue(errors(), extra)
            manifest["goose_scheduler"] = saved

        files["dashboard/goose_cli.py"] = "c" * 64
        self.assertTrue(errors())
        del files["dashboard/goose_cli.py"]

        if pin.get("sha256"):
            files["tools/full-cli.exe"] = pin["sha256"]
            self.assertTrue(errors())
            del files["tools/full-cli.exe"]

        for name in ("dashboard/goose_native_mcp.py", "dashboard/goose_memory.py",
                     "dashboard/goose_tutorial.py", "tools/goose/goose-acp.exe"):
            saved = files.pop(name)
            self.assertTrue(errors(), name)
            files[name] = saved

        manifest["goose_scheduler"]["runtime"] = "acp"
        self.assertTrue(errors())
        manifest["goose_scheduler"]["runtime"] = "native-acp"
        manifest["goose_scheduler"]["launcher_sha256"] = "0" * 64
        self.assertTrue(errors())
        manifest["goose_scheduler"]["launcher_sha256"] = launcher_sha
        files["tools/goose/msvcp140.dll"] = "9" * 64
        self.assertTrue(errors())

    def test_vendor_path_regex_requires_exact_literal_location_and_bytes(self):
        path = "tools/goose/goose-acp.exe"
        other = "tools/goose/msvcp140.dll"
        pattern = r"C:\\Users\\[^\\\s]+"
        expression = pattern.encode("ascii") + b"\0"
        partial = expression[:-1] + b"unexpected\0"
        pinned = expression + partial
        records = {path: {"sha256": hashlib.sha256(pinned).hexdigest(), "accounts": [],
                          "path_regex_literals": [pattern]}}
        with patch("package_audit.accepted_vendor_paths", return_value=records):
            approved = self.audit({path: pinned})
            other_path = self.audit({other: pinned})
            changed = self.audit({path: pinned + b"changed binary"})
        self.assertIn("accepted vendor pattern", "\n".join(approved.notes))
        self.assertEqual(len(approved.warnings), 1)  # The similar expression still warns.
        self.assertNotIn("accepted vendor pattern", "\n".join(other_path.notes + changed.notes))
        self.assertTrue(other_path.warnings and changed.warnings)



class PluginAuditTest(unittest.TestCase):
    """check_plugins (plugload-2612): every plugin a shipped profile needs is in a GPU package."""

    def package(self, drop=(), extra=(), cpu=False, copy_stock=False, server=False):
        root = Path(tempfile.mkdtemp(dir=os.environ["RAD_TEST_TMPDIR"]))
        variant = "win64-server" if server else "win64-full"
        if cpu:
            variant = "win64-server-cpu" if server else "win64-cpu"
        manifest = {"package": variant}
        if server:
            manifest["edition"] = "server"
        (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
        helpers = root / "libexec/brilliance"
        helpers.mkdir(parents=True)
        (helpers / "package.tsv").write_bytes((TOOLS.parent / "cmake/package.tsv").read_bytes())
        (root / "engine").mkdir(exist_ok=True)
        (root / "engine/activation.py").write_bytes((TOOLS.parent / "engine/activation.py").read_bytes())
        for rel in expected_plugins(cpu, server=server).union(extra):
            if rel not in drop:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"MZ" + rel.encode())
        if copy_stock:
            stock = root / "share/radiance/architectures/qwen4exp_fp8.dll"
            (root / "share/radiance-looper/architectures/qwen4exp_fp8.dll").write_bytes(stock.read_bytes())
        (root / "profiles").mkdir(parents=True, exist_ok=True)
        (root / "profiles/ds-v4-pro-qwen35-9b-heretic-1card.yaml").write_text(
            "server:\n  kernels: libr3d,libavx\n", encoding="utf-8")
        (root / "profiles/ling.yaml").write_text("server:\n  kernels: libr4d,libavx,ktqi  # ranked\nmodels:\n  a:\n"
                                                 "    model: x.rad\n", encoding="utf-8")
        (root / "profiles/ernie.yaml").write_text("server:\n  kernels: libr4d_ernie55,libr4d\nmodels:\n  a:\n"
                                                  "    model: x.rad\n", encoding="utf-8")
        (root / "profiles/loop.yaml").write_text(
            "models:\n  a:\n    model: x.rad\n    plugin-options:\n      qwen4exp_fp8:\n        looper-mode: hc-cascade\n",
            encoding="utf-8")
        rep = Report()
        check_plugins(str(root), rep)
        return rep

    def test_complete_package(self):
        rep = self.package()
        self.assertEqual(rep.errors, [])
        self.assertIn("ktqi", "\n".join(rep.notes))

    def test_server_omits_only_the_quantizer(self):
        quantizer = "share/radiance/quantizers/libquant.dll"
        for cpu in (False, True):
            self.assertIn(quantizer, expected_plugins(cpu))
            self.assertEqual(expected_plugins(cpu, server=True), expected_plugins(cpu) - {quantizer})
            self.assertEqual(self.package(cpu=cpu, server=True).errors, [])
            errors = self.package(cpu=cpu, server=True, extra={quantizer}).errors
            self.assertIn("unexpected plugin file: " + quantizer, "\n".join(errors))
            self.assertIn(quantizer + " is missing", "\n".join(self.package(cpu=cpu, drop={quantizer}).errors))

    def test_missing_kernel_plugin_names_the_profile(self):
        rep = self.package(drop={"share/radiance-ktq/kernels/ktqi.dll"})
        self.assertIn("profiles/ling.yaml names the kernel plugin ktqi", "\n".join(rep.errors))

    def test_wrong_home_does_not_supply_a_private_kernel(self):
        private = "share/radiance-qwen4/kernels/libr4d_qwen4.dll"
        wrong = "share/radiance/kernels/libr4d_qwen4.dll"
        errors = "\n".join(self.package(drop={private}, extra={wrong}).errors)
        self.assertIn(private + " is missing", errors)
        self.assertIn("unexpected plugin file: " + wrong, errors)

    def test_missing_stock_dll_is_not_a_cpu_package(self):
        rep = self.package(drop={"share/radiance/kernels/libr4d.dll"})
        self.assertIn("libr4d.dll is missing", "\n".join(rep.errors))

    def test_opencast_home_is_complete(self):
        for path in ("kernels/opencast.dll", "python/ocast_cli.py"):
            rep = self.package(drop={"share/radiance-opencast/" + path})
            self.assertIn(path + " is missing", "\n".join(rep.errors))

    def test_looper_requires_both_homes(self):
        stock = "share/radiance/architectures/qwen4exp_fp8.dll"
        shadow = "share/radiance-looper/architectures/qwen4exp_fp8.dll"
        kernel = "share/radiance-looper/kernels/loopk.dll"
        wrong = "share/radiance/kernels/loopk.dll"
        for cpu in (False, True):
            with self.subTest(cpu=cpu):
                errors = "\n".join(self.package(cpu=cpu, drop={stock, shadow, kernel}, extra={wrong}).errors)
                for path in (stock, shadow, kernel):
                    self.assertIn(path + " is missing", errors)
                self.assertIn("unexpected plugin file: " + wrong, errors)

    def test_looper_rejects_copy_of_stock_architecture(self):
        errors = "\n".join(self.package(copy_stock=True).errors)
        self.assertIn("share/radiance-looper/architectures/qwen4exp_fp8.dll is identical to "
                      "share/radiance/architectures/qwen4exp_fp8.dll", errors)

    def test_missing_plugin_home_and_architectures(self):
        rep = self.package(drop={"share/radiance-ernie55/kernels/libr4d_ernie55.dll",
                                 "share/radiance-ktq/architectures/bailing_ktq.dll"})
        text = "\n".join(rep.errors)
        self.assertIn("libr4d_ernie55", text)
        self.assertIn("bailing_ktq.dll is missing", text)

    def test_retired_coder_files_are_rejected(self):
        stale = {"share/radiance-gguf/architectures/qwen4exp_gguf.dll",
                 "share/radiance-gguf/quantizers/ggufimport.dll", "share/radiance-gguf/kernels/q4g_kernels.dll",
                 "share/doc/radiance/third_party/gguf-on-radiance.NOTICE", "tools/gguf-coder/pack_windows.py",
                 "docs/GGUF-CODER.md", "profiles/flashnext-coder-gguf-1card.yaml",
                 "bin/Q4G_STUB.DLL", "bin/q4g_ref.dll", "bin/qwen4exp_gguf.dll", "bin/ggufimport.dll",
                 "bin/q4g_kernels.dll"}
        for cpu in (True, False):
            with self.subTest(cpu=cpu):
                self.assertTrue(expected_plugins(cpu).isdisjoint(stale))
                errors = "\n".join(self.package(cpu=cpu, extra=stale).errors)
                for path in stale:
                    self.assertIn("unexpected plugin file: " + path, errors)

    def test_provider_copies_outside_their_homes_are_rejected(self):
        stale = {"share/radiance/architectures/hyv4flash_ktq.dll", "share/radiance/quantizers/ggufimport.dll",
                 "share/radiance/architectures/qwen4exp_gguf.dll", "share/radiance/kernels/ktqi.dll",
                 "share/radiance-q4g/kernels/q4g_kernels.dll", "share/radiance-ktq/kernels/q4g_kernels.dll",
                 "share/radiance-gguf/kernels/ktqi.dll", "share/radiance-ktq/ktqi.dll", "bin/KTQI.DLL"}
        for cpu in (False, True):
            errors = "\n".join(self.package(extra=stale, cpu=cpu).errors)
            for path in stale:
                self.assertIn("unexpected plugin file: " + path, errors)

    def test_nemochonk_stock_and_ktq_architectures_and_gpu_kernels(self):
        for cpu in (False, True):
            expected = expected_plugins(cpu)
            for path in ("share/radiance/architectures/mistrallarge5.dll",
                         "share/radiance-ktq/architectures/nemochonk_ktq.dll"):
                self.assertIn(path, expected)
                self.assertIn(path + " is missing", "\n".join(self.package(drop={path}, cpu=cpu).errors))
            for path in ("share/radiance/kernels/nano_r4d.dll", "share/radiance-ktq/kernels/ktqi.dll",
                         "share/radiance-ktq/kernels/libr4d_nemochonk.dll"):
                self.assertEqual(path in expected, not cpu)

    def test_cpu_package_requires_only_its_catalog(self):
        self.assertEqual(self.package(cpu=True).errors, [])
        rep = self.package(cpu=True, drop={"share/radiance/kernels/libavx.dll"})
        self.assertIn("libavx.dll is missing", "\n".join(rep.errors))


class ProfilePathAuditTest(unittest.TestCase):
    B = chr(92)

    def audit(self, files):
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            for rel, content in files.items():
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
            report = Report()
            check_profile_paths(tmp, report)
            return report

    def test_yaml_drive_unc_and_root_paths_fail(self):
        bad = ("D:/models/hf/owner/repo/file.rad",
               "C:" + self.B + "Users" + self.B + "Example" + self.B + "file.rad",
               self.B * 2 + "builder" + self.B + "share" + self.B + "file.rad",
               "//builder/share/file.rad",
               "/models/file.rad",
               self.B * 2 + "?" + self.B + "D:" + self.B + "file.rad",
               "file:///example/models/file.rad")
        for value in bad:
            with self.subTest(value=value):
                report = self.audit({"profiles/bad.yaml": "models:\n  a:\n    model: %s\n" % value})
                self.assertEqual(len(report.errors), 1)
                self.assertIn("profile paths: profiles/bad.yaml", report.errors[0])
                self.assertIn("brl://hf/owner/repo/file", report.errors[0])

    def test_multi_model_yaml_and_sidecar_keys_are_checked(self):
        profile = ("models:\n"
                   "  a:\n"
                   "    model: brl://hf/owner/repo/a.rad\n"
                   "    expert-profile: ./a-heat.json\n"
                   "  b:\n"
                   "    model: brl://hf/owner/repo/b.rad\n"
                   "  c:\n"
                   "    model: D:/models/hf/owner/repo/c.rad\n"
                   "  d:\n"
                   "    model: brl://hf/owner/repo/d.rad\n"
                   "    override-chat-template: " + self.B * 2 + "share" + self.B + "jinja" + self.B + "chat.jinja\n")
        report = self.audit({"profiles/multi.yaml": profile})
        self.assertEqual(len(report.errors), 1)
        error = report.errors[0]
        self.assertIn("profiles/multi.yaml", error)
        self.assertIn("line 8: D:/", error)
        self.assertIn("line 11: " + self.B * 2, error)

    def test_json_expert_metadata_absolute_paths_fail(self):
        for value in ("D:/models/hf/owner/repo/heat.rad",
                      self.B * 2 + "builder" + self.B + "share" + self.B + "heat.rad",
                      "/models/heat.rad"):
            with self.subTest(value=value):
                data = json.dumps({"format": "radiance-expert-stats/1", "container": value, "tp": 4})
                report = self.audit({"profiles/heat.json": data})
                self.assertEqual(len(report.errors), 1)
                self.assertIn("profile paths: profiles/heat.json", report.errors[0])
                self.assertIn("/container", report.errors[0])

    def test_brl_uris_relative_paths_and_comments_pass(self):
        yaml = ("# Example: .\\serve.ps1 -Model D:" + self.B + "models" + self.B + "old.rad\n"
                "# brilliance-note: https://example.org/docs\n"
                "models:\n"
                "  a:\n"
                "    model: brl://hf/owner/repo/a.rad\n"
                "    expert-profile: ./a-heat.json\n"
                "  b:\n"
                "    model: brl://hf/other/repo/quant/b.rad\n")
        expert = json.dumps({"format": "radiance-expert-stats/1", "model": "owner/repo/a.rad",
                             "container": "brl://hf/owner/repo/a.rad"})
        report = self.audit({"profiles/good.yaml": yaml, "profiles/good.json": expert,
                             "profiles/notice.txt": "D:/models/old.rad\n"})
        self.assertEqual(report.errors, [])

    def test_both_editions_block_in_main(self):
        with tempfile.TemporaryDirectory(dir=os.environ["RAD_TEST_TMPDIR"]) as tmp:
            stage = Path(tmp) / "stage"
            (stage / "profiles").mkdir(parents=True)
            manifest = stage / "MANIFEST.json"
            profile = stage / "profiles" / "tiny.yaml"
            with ExitStack() as stack:
                for name in ("check_licences", "check_model_licences", "check_encoders", "check_docs",
                             "check_internal", "check_server", "check_desktop", "check_manifest",
                             "check_gpu_code", "check_plugins"):
                    stack.enter_context(patch("package_audit." + name))
                for edition in ("full", "server"):
                    with self.subTest(edition=edition):
                        manifest.write_text(json.dumps({"edition": edition}), encoding="utf-8")
                        profile.write_text("models:\n  a:\n    model: D:/models/hf/owner/repo/a.rad\n",
                                           encoding="utf-8")
                        with patch("sys.argv", ["package_audit.py", str(stage), "--root", tmp]), \
                             patch("builtins.print") as printed:
                            rc = main()
                        self.assertEqual(rc, 1)
                        self.assertIn("ERROR profile paths: profiles/tiny.yaml",
                                      "\n".join(str(c.args[0]) for c in printed.call_args_list))
                        profile.write_text("models:\n  a:\n    model: brl://hf/owner/repo/a.rad\n",
                                           encoding="utf-8")
                        with patch("sys.argv", ["package_audit.py", str(stage), "--root", tmp]), \
                             patch("builtins.print") as printed:
                            self.assertEqual(main(), 0)


if __name__ == "__main__":
    Path(os.environ["RAD_TEST_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
