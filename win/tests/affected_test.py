"""Offline selector tests, run by the host-tests job. No compiler, Ninja or CTest calls.

Real-tree exercise for the manager, in a leased scheduler job after a complete
build. Capture the JSON of python -B win/build.py affected --path PATH for each
case, using --flavor hip on the HIP tree.

* host win/tests/host_budget_test.cpp -> host_budget_test plus host_budget_messages_test
* host core/text/chatparse.h -> rad_suite_legacy and rad_suite_text, chatparse_test and chat_test
* hip plugin/ktq/plugins/ktqi/ktqi_moe_mad_int.hip -> ktqi and brl-ktq, gpu_kernel_audit
* README.md, win/profiles/sandbox.yaml, win/dashboard/dashboard.py -> checks only
* CMakeLists.txt or --release -> full. Without --path on a clean checkout -> no jobs.

For real edits compare the plan before rebuilding with the changed link outputs
in .ninja_log after a scheduled default build. Restore the input and rerun the
default build between cases. Keep all ordinary release checks independent.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
from tools import affected


class Selection(unittest.TestCase):
    def test_non_native_union(self):
        plan = affected.select(WIN.parent, "host", paths=[
            "README.md", r"win\profiles\sandbox.yaml", "win/tools/docs_check.py",
            "win/dashboard/catalog.py", "win/engine/serve.py", "win/app/host.cpp",
            "win/tests/dashboard_test.py", "win/tools/pipe_proxy.py", "win/tests/hfget_test.py",
        ])
        self.assertFalse(plan["full"], plan)
        self.assertEqual(plan["targets"], [])
        self.assertEqual(plan["checks"], sorted(set(plan["checks"])))
        self.assertTrue({"docs_check_reference_test", "docs_check_known_issues_test", "install_tools_test",
                         "ppc_choose_test", "profile_index_test", "dashboard_profile_fit_test",
                         "desktop_dashboard_test", "serve_decisions_test", "pipe_proxy_test",
                         "hfget_management_test"}
                        <= set(plan["checks"]))
        self.assertNotIn("dashboard_test", plan["checks"])
        self.assertIn("desktop-package", plan["runbooks"])

    def test_profile_and_engine_contracts_in_isolation(self):
        for path, expected in (
                ("win/profiles/sandbox.yaml", {"serve_sandbox_test", "deprecated_models_test"}),
                ("win/engine/serve.py", {"dashboard_package_files_test"})):
            with self.subTest(path=path):
                plan = affected.select(WIN.parent, "host", paths=[path])
                self.assertFalse(plan["full"], plan)
                self.assertTrue(expected <= set(plan["checks"]), plan)

    def test_fallback_keeps_separate_jobs_in_either_order(self):
        paths = ["CMakeLists.txt", r"win\app\host.cpp", "libr4d/kernel.hip",
                 "plugin/ktq/codec.cpp", "core/ppc/plan.h"]
        for order in (paths, paths[::-1]):
            with self.subTest(order=order):
                plan = affected.select(WIN.parent, "host", paths=order)
                self.assertTrue(plan["full"], plan)
                self.assertFalse(plan["targets"] or plan["checks"])
                self.assertEqual(set(plan["runbooks"]), {"host-suite", "desktop-package", "hip-build",
                                                         "device-test", "oot-plugins", "host-build"})

    def test_added_and_deleted_paths_still_require_separate_jobs(self):
        with patch.object(affected, "_output", side_effect=[
                "sha", "D\0arch/old.cpp\0D\0win/app/old.rc\0", "kernelcommon/new.h\0"]):
            plan = affected.select(WIN.parent, "host")
        self.assertTrue(plan["full"], plan)
        self.assertEqual(set(plan["runbooks"]), {"host-suite", "desktop-package", "hip-build",
                                                 "device-test", "oot-plugins"})

    def test_no_change_or_release(self):
        with patch.object(affected, "_output", side_effect=["a" * 40, "", ""]) as calls:
            plan = affected.select(WIN.parent, "host")
            self.assertFalse(plan["full"])
            self.assertFalse(plan["targets"] or plan["checks"] or plan["runbooks"])
            self.assertEqual(calls.call_count, 3)
            self.assertTrue(affected.select(WIN.parent, "host", paths=[], release=True)["full"])
            release = affected.select(WIN.parent, "hip", paths=["README.md"], release=True)
            self.assertTrue(release["full"])
            self.assertIn("release-kit", release["runbooks"])

    def test_base_combines_tracked_and_untracked(self):
        commit = "a" * 40
        with patch.object(affected, "_output", side_effect=[
                commit, "M\0win/engine/serve.py\0M\0docs/a file.md\0", "win/profiles/new.yaml\0"]) as calls:
            plan = affected.select(WIN.parent, "host", base="HEAD~1")
        self.assertIn("HEAD~1^{commit}", calls.call_args_list[0].args)
        self.assertIn(commit, calls.call_args_list[1].args)
        self.assertIn("--no-renames", calls.call_args_list[1].args)
        self.assertIn("--exclude-standard", calls.call_args_list[2].args)
        self.assertFalse(plan["full"], plan)
        self.assertEqual(plan["paths"], ["docs/a file.md", "win/engine/serve.py", "win/profiles/new.yaml"])
        self.assertIn("host-suite", plan["runbooks"])

    def test_uncertain_input_never_yields_partial_work(self):
        for name in ("unknown.xyz", "CMakeLists.txt", "win/engine/CMakeLists.txt",
                     "win/tools/new_tool.py", "../README.md", "/other/a.md", "win/build.ps1"):
            with self.subTest(path=name):
                plan = affected.select(WIN.parent, "host", paths=["README.md", name])
                self.assertTrue(plan["full"], plan)
                self.assertFalse(plan["targets"] or plan["checks"])
        for response in (["sha", "D\0old.md\0A\0new.md\0", ""], ["sha", "M\0README.md", ""],
                         ["sha", "A\0core/new.h\0", ""], subprocess.CalledProcessError(1, "git")):
            with patch.object(affected, "_output", side_effect=response):
                self.assertTrue(affected.select(WIN.parent, "host")["full"])


class Native(unittest.TestCase):
    def setUp(self):
        scratch = WIN.parent / "artifacts"
        scratch.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="affected fixture ", dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        self.build = self.repo / "build-win/host"
        self.build.mkdir(parents=True)
        (self.build / "CMakeCache.txt").write_text(
            f"CMAKE_HOME_DIRECTORY:INTERNAL={self.repo}\nCMAKE_CACHEFILE_DIR:INTERNAL={self.build}\n"
            "CMAKE_GENERATOR:INTERNAL=Ninja\nCMAKE_BUILD_TYPE:STRING=RelWithDebInfo\nRAD_WITH_HIP:STRING=OFF\n",
            encoding="utf-8")
        root = self.repo.as_posix().replace(":", "$:").replace(" ", "$ ")
        self.manifest = self.build / "build.ninja"
        self.manifest.write_text(f"""\
build common.pch: CXX_COMPILER__suite_RelWithDebInfo generated.cpp
build obj/first.obj: CXX_COMPILER__suite_RelWithDebInfo {root}/tests/first.cpp | common.pch
build obj/second.obj: CXX_COMPILER__lib_RelWithDebInfo {root}/core/second.cpp
build obj/provider.obj: CXX_COMPILER__codec_RelWithDebInfo {root}/plugin/ktq/codec.cpp
build obj/extra.obj: CXX_COMPILER__optional_RelWithDebInfo {root}/extra.cpp
build lib/core.lib: CXX_STATIC_LIBRARY_LINKER__lib_RelWithDebInfo obj/second.obj
build tests/suite.exe: CXX_EXECUTABLE_LINKER__suite_RelWithDebInfo obj/first.obj | lib/core.lib
build kernels/codec.dll: CXX_MODULE_LIBRARY_LINKER__codec_RelWithDebInfo obj/provider.obj
build tests/other.exe: CXX_EXECUTABLE_LINKER__other_RelWithDebInfo obj/second.obj
build suite: phony tests/suite.exe
build other: phony tests/other.exe
build codec: phony kernels/codec.dll
build lib: phony lib/core.lib
build brl-ktq: phony kernels/codec.dll
build tests/all: phony tests/suite.exe tests/other.exe
build all: phony tests/all kernels/codec.dll
""", encoding="utf-8")
        self.deps = (
            "common.pch: #deps 1, deps mtime 1 (VALID)\n    ../../core/common.h\n\n"
            "obj\\first.obj: #deps 1, deps mtime 2 (VALID)\n    ../../tests/first.cpp\n\n"
            f"obj/second.obj: #deps 2, deps mtime 3 (VALID)\n    {self.repo}/core/second.cpp\n"
            f"    {self.repo}/core/shared.h\n\n"
            "obj/provider.obj: #deps 2, deps mtime 4 (VALID)\n    ../../plugin/ktq/codec.cpp\n"
            "    ..\\..\\CORE\\shared.h\n\n")
        suite = str(self.build / "tests/suite.exe")
        self.catalog = json.dumps({"tests": [
            {"name": "first_test", "command": [suite, "--suite", "first"]},
            {"name": "second_test", "command": [suite, "--suite", "second"]},
            {"name": "wrapper", "command": ["cmake", "-DEXE=" + suite]},
            {"name": "other_test", "command": [str(self.build / "tests/other.exe")]},
            {"name": "on_card", "command": [suite], "properties": [{"name": "LABELS", "value": ["gpu"]}]},
        ]})

    def plan(self, *paths):
        with patch.object(affected, "_output", side_effect=[self.deps, self.catalog]):
            return affected.select(self.repo, "host", paths=list(paths))

    def test_pch_and_source_select_all_tests_of_grouped_executable(self):
        for path in ("core/common.h", "tests/first.cpp"):
            with self.subTest(path=path):
                plan = self.plan(path)
                self.assertFalse(plan["full"], plan)
                self.assertEqual(plan["targets"], ["suite"])
                self.assertTrue({"first_test", "second_test", "wrapper"} <= set(plan["checks"]))
                self.assertNotIn("other_test", plan["checks"])
                self.assertNotIn("on_card", plan["checks"])
                self.assertIn("device-test", plan["runbooks"])

    def test_shared_header_crosses_static_library_and_provider_boundary(self):
        plan = self.plan("core/shared.h", "win/dashboard/dashboard.js")
        self.assertFalse(plan["full"], plan)
        self.assertEqual(plan["targets"], ["brl-ktq", "codec", "lib", "other", "suite"])
        self.assertTrue({"other_test", "first_test", "ktq_bundle_test", "dashboard_qol_test"}
                        <= set(plan["checks"]))

    def test_provider_source_and_unrelated_source(self):
        plan = self.plan("plugin/ktq/codec.cpp")
        self.assertEqual(plan["targets"], ["brl-ktq", "codec"], plan)
        self.assertIn("ktq_bundle_test", plan["checks"])
        self.assertIn("oot-plugins", plan["runbooks"])
        self.assertEqual(self.plan("core/second.cpp")["targets"], ["lib", "other", "suite"])

    def test_dll_outputs_match_ctest_so_arguments_in_the_same_directory(self):
        kernels = self.build / "radiance_home/kernels"
        graph = self.manifest.read_text(encoding="utf-8")
        graph = graph.replace("build all: phony", "build all: phony libref libavx")
        for lib in ("libref", "libavx"):
            dll = f"radiance_home/kernels/{lib}.dll"
            graph += (f"build obj/{lib}.obj: CXX_COMPILER__{lib}_RelWithDebInfo ../../{lib}/ops.cpp\n"
                      f"build {dll}: CXX_MODULE_LIBRARY_LINKER__{lib}_RelWithDebInfo obj/{lib}.obj\n"
                      f"build {lib}: phony {dll}\n")
            self.deps += f"obj/{lib}.obj: #deps 1, deps mtime 5 (VALID)\n    ../../{lib}/ops.cpp\n\n"
        self.manifest.write_text(graph, encoding="utf-8")
        ref, avx = str(kernels / "libref.so"), str(kernels / "libavx.so")
        comparisons = ["avx_check_scalar", "avx_check_avx", "avx_check_avx2", "avx_check_avx512"]
        tests = [{"name": name, "command": ["rad-avx-check", "--ref", ref, "--avx", avx,
                                            "--level", str(level)]}
                 for level, name in enumerate(comparisons)]
        tests.extend([
            {"name": "avx_check_general", "command": ["sh", "avx_check_general.sh", "rad-avx-check", ref]},
            {"name": "kernel_schema_sync", "command": ["sh", str(kernels / "libref.dll"),
                                                       str(kernels / "libavx.dll")]},
            {"name": "unrelated", "command": ["tool", str(self.build / "elsewhere/libref.so")]},
        ])
        self.catalog = json.dumps({"tests": tests})
        for lib in ("libref", "libavx"):
            with self.subTest(lib=lib):
                plan = self.plan(f"{lib}/ops.cpp")
                self.assertFalse(plan["full"], plan)
                self.assertEqual(plan["targets"], [lib])
                self.assertTrue(set(comparisons) <= set(plan["checks"]), plan)
                self.assertEqual("avx_check_general" in plan["checks"], lib == "libref")
                self.assertIn("kernel_schema_sync", plan["checks"])
                self.assertNotIn("unrelated", plan["checks"])

    def test_unknown_native_or_missing_dependencies(self):
        self.assertTrue(self.plan("core/missing.h", "core/common.h")["full"])
        self.assertTrue(self.plan("extra.cpp")["full"])
        original = self.deps
        for record in ("", original.replace("VALID", "STALE", 1), original.split("\n\n", 1)[1],
                       original[:-24], "unexpected data\n"):
            self.deps = record
            self.assertTrue(self.plan("tests/first.cpp")["full"])
        self.deps = original
        self.catalog = '{"tests":[]}'
        self.assertTrue(self.plan("tests/first.cpp")["full"])

    def test_reject_wrong_tree_and_unrecognized_graph(self):
        original = self.manifest.read_text(encoding="utf-8")
        with patch.object(affected, "_output") as command:
            for suffix in ("subninja more.ninja\n", "build x: FOREIGN_RULE a\n"):
                self.manifest.write_text(original + suffix, encoding="utf-8")
                self.assertTrue(affected.select(self.repo, "host", paths=["core/common.h"])["full"])
            self.manifest.write_text(original, encoding="utf-8")
            with (self.build / "CMakeCache.txt").open("a", encoding="utf-8") as cache:
                cache.write(f"CMAKE_HOME_DIRECTORY:INTERNAL={self.repo.parent}\n")
            self.assertTrue(affected.select(self.repo, "host", paths=["core/common.h"])["full"])
            self.assertTrue(affected.select(self.repo, "hip", paths=["tests/first.cpp"])["full"])
            command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
