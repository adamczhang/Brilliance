#!/usr/bin/env python3
"""Offline synthetic fixtures for the plugin-family isolation validator (desk-only)."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
TOOL = WIN / "tools/plugin_families.py"
sys.path.insert(0, str(WIN / "tools"))
sys.path.insert(0, str(WIN / "tests"))
import plugin_families as pf  # noqa: E402
import components_test  # noqa: E402

STOCK = pf.STOCK
LOOPER_ARCH = "share/radiance-looper/architectures/qwen4exp_fp8.dll"
LOOPER_BASE = STOCK + "architectures/qwen4exp_fp8.dll"
ERNIE_ARCH = STOCK + "architectures/ernie55.dll"
MISTRAL_BASE = STOCK + "architectures/mistrallarge5.dll"
CORE = STOCK + "kernels/libr4d.dll"
KTQ_KERNEL = "share/radiance-ktq/kernels/ktqi.dll"
QUANTIZER = STOCK + "quantizers/libquant.dll"


def h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fixture(cpu=False):
    return components_test.with_components(components_test.fixture(cpu))


def server_fixture(extra_files=()):
    m = components_test.fixture()
    m["edition"] = "server"
    m["package"] = m["package"].removesuffix("-full") + "-server"
    del m["betterbench"], m["upi"]
    m["files"] = {path: digest for path, digest in m["files"].items()
                  if path != QUANTIZER and pf.contract.classify(path) not in pf.contract.FULL_ONLY_IDS}
    for path in ("Brilliance Server.cmd", "tools/support-report.ps1",
                 "libexec/brilliance/support-v1.json", *extra_files):
        m["files"][path] = h(path)
    return components_test.with_components(m)


def write_stage(stage, manifest, contents=None, previous=None):
    """Write the synthetic stage; contents overrides a file's bytes on disk."""
    contents = contents or {}
    previous = previous or {}
    for stale in previous.keys() - manifest["files"].keys():
        (stage / stale).unlink()
    current = {}
    for path in manifest["files"]:
        current[path] = contents.get(path, path.encode("utf-8"))
        if previous.get(path) == current[path]:
            continue
        full = stage / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(current[path])
    (stage / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    return current


def owner(manifest, cid):
    return manifest["components"]["items"][cid]["paths"]


def move_owner(manifest, path, old, new):
    owner(manifest, old).remove(path)
    owner(manifest, new).append(path)
    owner(manifest, new).sort()


def drop_file(manifest, path, cid):
    manifest["files"].pop(path)
    owner(manifest, cid).remove(path)


class PluginFamiliesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.stage = Path(self.tmp.name)
        self.manifest = fixture()
        self.payload = write_stage(self.stage, self.manifest)

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, manifest=None, contents=None):
        m = copy.deepcopy(self.manifest if manifest is None else manifest)
        self.payload = write_stage(self.stage, m, contents, self.payload)
        with self.assertRaises(ValueError) as raised:
            pf.validate_families(self.stage, m)
        return str(raised.exception)

    def test_gpu_and_cpu_variants_pass(self):
        pf.validate_families(self.stage, self.manifest)
        cpu = fixture(cpu=True)
        write_stage(self.stage, cpu, previous=self.payload)
        pf.validate_families(self.stage, cpu)
        self.assertNotIn("qwen4", cpu["components"]["items"])

    def test_server_excludes_conversion_dll_and_keeps_runtime_checks(self):
        server = server_fixture()
        self.payload = write_stage(self.stage, server, previous=self.payload)
        pf.validate_families(self.stage, server)
        loose = self.stage / QUANTIZER
        loose.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "unexpected stock DLL"):
            pf.validate_families(self.stage, server)
        loose.unlink()
        bad = copy.deepcopy(server)
        bad["files"][QUANTIZER] = h(QUANTIZER)
        owner(bad, "engine").append(QUANTIZER)
        self.assertIn("unexpected stock DLL", self.check(bad))
        drop_file(server, CORE, "engine")
        self.assertIn("prerequisite", self.check(server))

    def test_cli_ok_and_error(self):
        good = subprocess.run([sys.executable, "-I", "-B", str(TOOL), str(self.stage)],
                              capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("plugin families", good.stdout)
        m = copy.deepcopy(self.manifest)
        m["components"]["items"]["looper"]["paths"].remove(LOOPER_ARCH)
        write_stage(self.stage, m)
        bad = subprocess.run([sys.executable, "-I", "-B", str(TOOL), str(self.stage)],
                             capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("looper", bad.stderr)

    def test_ktq_missing_and_wrong_owner(self):
        m = copy.deepcopy(self.manifest)
        drop_file(m, KTQ_KERNEL, "ktq")
        self.assertIn("ktq", self.check(m))
        m = copy.deepcopy(self.manifest)
        move_owner(m, KTQ_KERNEL, "ktq", "engine")
        self.assertIn("ktq", self.check(m))

    def test_retired_payload_cannot_move_to_engine(self):
        for cpu in (False, True):
            for path in ("share/radiance-gguf/architectures/qwen4exp_gguf.dll",
                         "share/radiance-gguf/quantizers/ggufimport.dll",
                         "share/radiance-q4g/kernels/q4g_kernels.dll",
                         "tools/gguf-coder/pack_windows.py", "tools/gguf-coder/q4g_stub.dll"):
                with self.subTest(cpu=cpu, path=path):
                    bad = fixture(cpu)
                    bad["files"][path] = h(path)
                    owner(bad, "engine").append(path)
                    self.assertIn(path, self.check(bad))

    def test_isolation_requires_current_schema(self):
        m = copy.deepcopy(self.manifest)
        m["components"]["schema"] = 1
        self.assertIn("schema 2", self.check(m))

    def test_stale_stock_copies_with_and_without_manifest_entries(self):
        for cpu in (False, True):
            m = fixture(cpu)
            self.payload = write_stage(self.stage, m, previous=self.payload)
            for stale in ("architectures/qwen4_ktq.dll", "quantizers/ggufimport.dll",
                          "architectures/qwen4exp_gguf.dll", "kernels/KTQI.DLL", "kernels/q4g_kernels.dll"):
                with self.subTest(cpu=cpu, stale=stale):
                    path = STOCK + stale
                    loose = self.stage / path
                    loose.write_bytes(b"stale")
                    with self.assertRaisesRegex(ValueError, "unexpected stock DLL"):
                        pf.validate_families(self.stage, m)
                    loose.unlink()
                    bad = copy.deepcopy(m)
                    bad["files"][path] = h(path)
                    owner(bad, "engine").append(path)
                    self.assertIn("unexpected stock DLL", self.check(bad))
                    self.payload = write_stage(self.stage, m, previous=self.payload)

    def test_provider_versions_and_dependencies(self):
        for cid in ("ktq", "nemochonk", "nemosand", "mesh", "tp4lab"):
            m = copy.deepcopy(self.manifest)
            m["components"]["items"][cid]["version"] = "unknown"
            with self.assertRaisesRegex(ValueError, "version"):
                pf.validate_families(self.stage, m)
            m = copy.deepcopy(self.manifest)
            m["components"]["items"][cid]["requires"]["upi"] = "==0.5.15"
            with self.assertRaisesRegex(ValueError, "dependencies"):
                pf.validate_families(self.stage, m)

    def test_loose_and_extra_private_home_files(self):
        for prefix in ("share/radiance-looper/kernels", "share/radiance-ktq/kernels",
                       "share/radiance-gguf/kernels", "share/radiance-q4g/kernels", "tools/gguf-coder"):
            loose = self.stage / prefix / "stray.dll"
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_bytes(b"stray")
            with self.assertRaisesRegex(ValueError, "loose"):
                pf.validate_families(self.stage, self.manifest)
            loose.unlink()
        m = copy.deepcopy(self.manifest)
        extra = "share/radiance-looper/kernels/stray.dll"
        m["files"][extra] = h(extra)
        owner(m, "looper").append(extra)
        self.assertIn("extra", self.check(m))
        m = copy.deepcopy(self.manifest)
        drop_file(m, "share/radiance-opencast/python/ocast_cli.py", "opencast")
        self.assertIn("missing", self.check(m))

    def test_shadow_base_matching(self):
        m = copy.deepcopy(self.manifest)
        m["files"][LOOPER_ARCH] = m["files"][LOOPER_BASE]
        self.assertIn("identical", self.check(m, {LOOPER_ARCH: LOOPER_BASE.encode("utf-8")}))
        m = copy.deepcopy(self.manifest)
        drop_file(m, LOOPER_BASE, "engine")
        self.assertIn("prerequisite", self.check(m))
        for base, cid in ((LOOPER_BASE, "engine"), (MISTRAL_BASE, "nemochonk")):
            m = copy.deepcopy(self.manifest)
            move_owner(m, base, cid, "catalog")
            self.assertIn("shadow base", self.check(m))

    def test_private_overlay_core_prerequisites(self):
        for missing in (LOOPER_BASE, ERNIE_ARCH, CORE, QUANTIZER):
            m = copy.deepcopy(self.manifest)
            drop_file(m, missing, "engine")
            self.assertIn("prerequisite", self.check(m))
            m = copy.deepcopy(self.manifest)
            move_owner(m, missing, "engine", "catalog")
            self.assertIn("expected engine", self.check(m))

    def test_component_contract_malformed(self):
        m = copy.deepcopy(self.manifest)
        owner(m, "qwen4").append("share/radiance-qwen4/kernels/ghost.dll")
        self.assertIn("ownership mismatch", self.check(m))
        m = copy.deepcopy(self.manifest)
        owner(m, "ernie55").append(123)
        self.assertIn("invalid path", self.check(m))
        m = copy.deepcopy(self.manifest)
        m["components"]["items"]["looper"].pop("requires")
        self.assertIn("requires", self.check(m))
        m = copy.deepcopy(self.manifest)
        m["components"]["items"]["looper"]["requires"] = {}
        self.assertIn("invalid requires", self.check(m))
        m = copy.deepcopy(self.manifest)
        m["components"]["items"]["engine"]["version"] = "2.0.0"
        self.assertIn("engine version", self.check(m))
        m = copy.deepcopy(self.manifest)
        self.assertIn("invalid manifest.files", self.check({
            **m, "files": {**m["files"], "bad/path.dll": "not-a-hash"}}))

    def test_cpu_variant_rejects_gfx12_overlay(self):
        m = fixture(cpu=True)
        overlay = "share/radiance-qwen4/kernels/libr4d_qwen4.dll"
        m["files"][overlay] = h(overlay)
        owner(m, "engine").append(overlay)
        self.assertIn("extra", self.check(m))


if __name__ == "__main__":
    unittest.main()
