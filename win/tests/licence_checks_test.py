#!/usr/bin/env python3
"""Exercise the pre-snapshot and ZIP licence checks and the staged package audit."""
import hashlib
import json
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
from package_audit import COMGR_LICENCE, HIP_DLLS, INDEX, MODELS, THIRD, Report, check_internal, check_licences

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
                 "  tiny-route: # comment\n    model: D:/models/hf/owner/tiny/tiny.rad\n",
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


def package_fixture(source, hip):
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

    def test_cpu_only_package_audit(self):
        report = self.audit(package_fixture(self.source, hip=False))
        self.assertEqual(report.errors + report.warnings, [])

    def test_hip_package_audit_requires_comgr_text(self):
        files = package_fixture(self.source, hip=True)
        report = self.audit(files)
        self.assertEqual(report.errors + report.warnings, [])
        del files[THIRD + "/" + COMGR_LICENCE]
        report = self.audit(files)
        self.assertIn(COMGR_LICENCE + " is required", "\n".join(report.errors))
        self.assert_failure(self.checks(files), "runtime-licences", COMGR_LICENCE + " is required")

    def test_hip_kernel_prevents_cpu_only_exemption(self):
        files = package_fixture(self.source, hip=False)
        files["share/radiance/kernels/libr4d.dll"] = b"hip kernel library"
        report = self.audit(files)
        self.assertIn(COMGR_LICENCE + " is required", "\n".join(report.errors))

    def test_cpu_only_still_requires_ffmpeg_licence(self):
        files = package_fixture(self.source, hip=False)
        del files[THIRD + "/ffmpeg.LICENSE.txt"]
        report = self.audit(files)
        self.assertIn("ffmpeg.LICENSE.txt is required", "\n".join(report.errors))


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

    def test_vendor_path_regex_requires_exact_literal_location_and_bytes(self):
        path = "tools/goose/goose.exe"
        other = "tools/goose/goose-acp.exe"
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


if __name__ == "__main__":
    Path(os.environ["RAD_TEST_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
