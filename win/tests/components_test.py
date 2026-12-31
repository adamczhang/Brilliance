"""Component contract ownership, compatibility and regeneration checks (desk-only)."""
import copy
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "engine"))
sys.path.insert(0, str(WIN / "tools"))
import components as c  # noqa: E402


def h(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _selected(when, targets):
    if when in ("always", "x86_64"):
        return True
    return bool(targets) and any(chip.startswith(tuple(when.split("|"))) for chip in targets)


def fixture(cpu=False):
    targets = () if cpu else ("gfx1201", "gfx1200")
    paths = {
        "bin/radiance.exe", "bin/amdhip64_7.dll", "bin/avcodec-62.dll", "bin/WebView2Loader.dll",
        "serve.ps1", "engine/components.py", "engine/model_plugins.py",
        "runtime/brt/radiance.exe", "runtime/brt/avcodec-62.dll", "runtime/python/python.exe",
        "runtime/python/Lib/os.py",
        "runtime/python/Lib/site-packages/betterbench/__init__.py",
        "runtime/python/Lib/site-packages/numpy/__init__.py",
        "share/radiance/architectures/d1set.dll",
        "share/doc/radiance/third_party/ffmpeg.LICENSE.txt",
        "share/doc/radiance/third_party/betterbench.LICENSE",
        "share/doc/radiance/third_party/WebView2.LICENSE.txt",
        "tools/upi/upi.exe", "tools/upi/LICENSE.txt", "tools/dashboard.ps1", "dashboard/dashboard.py",
        "Brilliance Desktop.exe", "Updater.exe", "libexec/brilliance/update.ps1",
        "libexec/brilliance/settings.ps1", "profiles/sandbox.yaml", "profiles/catalog.json",
        "libexec/brilliance/recommended.json", "libexec/brilliance/model-catalog.json",
        "libexec/brilliance/repo-aliases.json", "libexec/brilliance/verified-models.json",
    }
    with (WIN / "cmake/package.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["type"] in ("static-extension", "external") or not _selected(row["when"], targets):
                continue
            for name in row["files"].split():
                path = f"share/{row['install_home']}/{row['kind']}/{name}"
                paths.add(path)
                if row["type"] == "shadow-architecture":
                    paths.add("share/radiance/architectures/" + name)
    third_party = "share/doc/radiance/third_party/"
    for pattern in ("radiance-ktq*", "NemoSand.LICENSE"):
        paths.update(third_party + p.name for p in (WIN / "licenses").glob(pattern))
    return {
        "edition": "full",
        "package": "Brilliance-2026.12.27-564905e-win64" + ("-cpu" if cpu else "-full"),
        "brilliance": "2026.12.27",
        "upstream": "radiance v2.14.0 9de96b5faed138c869a36611e8f269d229454c4c",
        "source_commit": "564905e259044d4009b7d58349d75fb139813692",
        "toolchain": {"gpu_targets": list(targets),
                      "archives": {"cpython-3.13.18+20261026-x86_64-pc-windows-msvc-install_only.tar.gz": h(40)}},
        "ffmpeg": {"archive": "brilliance-ffmpeg-8.1.3-win64-lgpl-20261118.zip"},
        "betterbench": {"version": "26.12.2.2"},
        "upi": {"version": "0.5.15", "sha256": h("tools/upi/upi.exe")},
        "files": {path: h(path) for path in sorted(paths)},
    }


def with_components(manifest=None):
    m = copy.deepcopy(manifest if manifest is not None else fixture())
    m["components"] = c.build_components(m)
    return m


def prior_ktq(manifest):
    """The previous release had the same inventory and ABI, with older KTQ pins."""
    m = copy.deepcopy(manifest)
    block = m["components"]
    block["provider_versions"] = {"radiance": "2.14.0", "ktq": "2.14.0-r0.7.15"}
    block["items"]["ktq"]["version"] = "2.14.0-r0.7.15"
    block["items"]["nemosand"]["requires"]["ktq"] = "==2.14.0-r0.7.15"
    return m


def goose_manifest(cpu):
    """Recreate the old Full inventory independently of the current writer."""
    m = prior_ktq(with_components(fixture(cpu)))
    m["package"] = m["package"].removesuffix("-full")
    del m["edition"]
    del m["upi"]
    items = m["components"]["items"]
    agent = items.pop("upi")
    for path in agent["paths"]:
        del m["files"][path]
    del m["files"]["libexec/brilliance/verified-models.json"]
    items["engine"]["paths"].remove("libexec/brilliance/verified-models.json")
    items["engine"]["content"] = c._content_hash(m["files"], items["engine"]["paths"])
    agent.update(version="1.62.0", paths=["tools/goose/goose-acp.exe"])
    m["files"]["tools/goose/goose-acp.exe"] = h("tools/goose/goose-acp.exe")
    agent["content"] = c._content_hash(m["files"], agent["paths"])
    items["goose"] = agent
    return m


def legacy_manifest(cpu, *, providers=False):
    """Original schema 1 stored non-private Nano payloads in engine."""
    m = goose_manifest(cpu)
    block = m["components"]
    def old(path):
        return path.replace("share/radiance-ktq/", "share/radiance/")
    block["schema"] = 1
    del block["provider_versions"]
    m["files"] = {old(k): v for k, v in m["files"].items()}
    for item in block["items"].values():
        item["paths"] = sorted(map(old, item["paths"]))
        item["content"] = c._content_hash(m["files"], item["paths"])
    if providers:
        return m
    del block["providers"]
    items = block["items"]
    for cid in ("nemochonk", "nemosand", "nemotronnano", "pearcenator"):
        if cid not in items:
            continue
        item = items.pop(cid)
        items["engine"]["paths"].extend(item["paths"])
    for cid in ("mesh", "tp4lab"):
        del items[cid]["requires"]["nemochonk"]
    items["ktq"]["version"] = "2.13.0-r0.7.7"
    for item in items.values():
        item["paths"].sort()
        item["content"] = c._content_hash(m["files"], item["paths"])
    return m


def stage_files(stage, manifest):
    for path, digest in manifest["files"].items():
        full = stage / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(path.encode("utf-8") if digest == h(path) else b"data")
    (stage / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


class Components(unittest.TestCase):
    def test_server_staging_keeps_older_installations_valid(self):
        for path in ("Lib/idlelib/main.py", "Lib/tkinter/__init__.py", "Lib/turtle.py",
                     "Lib/turtledemo/paint.py", "Lib/ensurepip/__init__.py", "Lib/venv/__init__.py",
                     "tcl/tk8.6/tk.tcl", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "DLLs/_tkinter.pyd",
                     "DLLs/_ctypes_test.pyd"):
            path = "runtime/python/" + path
            self.assertRegex(path, c.SERVER_EXCLUDE)
            self.assertNotRegex(path, c.FULL_ONLY_PATH)
        for path in ("runtime/python/Lib/ctypes/__init__.py", "runtime/python/DLLs/_ctypes.pyd",
                     "runtime/python/Lib/ssl.py", "docs/SERVER.md"):
            self.assertNotRegex(path, c.SERVER_EXCLUDE)

    def test_managed_products_keep_server_entry_points(self):
        m = fixture()
        c.product_manifests(m)  # Pre-manager products remain readable.
        m["files"].update({path: h(path) for path in c.MANAGED_ENTRIES})
        c.product_manifests(m)
        for path in c.MANAGED_ENTRIES:
            if path != c.MANAGER:
                bad = copy.deepcopy(m)
                del bad["files"][path]
                with self.assertRaisesRegex(ValueError, "entry point: " + path):
                    c.product_manifests(bad)

    def test_product_receipts_exclude_live_installation_state(self):
        for path in ("User/settings.json", "user./private", "versions/old/file", "current/bin/radiance.exe",
                     "MANIFEST.json", "update-state.json", ".update-tmp/work", ".update.lock"):
            m = fixture()
            m["files"][path] = h(path)
            with self.assertRaisesRegex(ValueError, "reserved product"):
                c.product_manifests(m)

    def test_rank_contract_matches_cmake_and_documented_files(self):
        import docs_check
        stems = (WIN / "cmake/rank-modules.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(stems, ["service", "diagnostics"])
        self.assertEqual(c.RANK_MODULES, tuple(f"bin/brl_{stem}.dll" for stem in stems))
        for path in (*c.RANK_MAPS, *c.RANK_DLLS):
            self.assertIn(path[4:], docs_check.BIN_NAMES)
            self.assertEqual(c.classify(path), "engine")
            self.assertEqual(bool(re.search(c.SERVER_EXCLUDE, path)), path.endswith(".map"), path)

    def test_product_ownership_and_offline_staging(self):
        import stage_components
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "full"
            m = fixture()
            m["hip_runtime"] = "7.1.0"
            for path in ("bin/rad-info.exe", *c.RANK_MAPS, *c.RANK_DLLS,
                         "libexec/brilliance/resolve-stacks.py",
                         "bin/rad-convert.exe", "tools/STACKS.md", "tools/support-report.ps1",
                         "tools/validate-rdna4.ps1", "tools/validate-gfx1200.ps1", "tools/stop-server.ps1",
                         "docs/VALIDATE-RDNA4.md", "docs/DASHBOARD.md"):
                m["files"][path] = h(path)
            m["files"]["bin/brl-stacks.exe"] = h("bin/brl-stacks.exe")
            stage_files(stage, m)
            # Exercise the real isolated manager without a packaged Python or engine binary.
            launcher = "Brilliance Server.cmd"
            sources = {f"engine/{name}": WIN / "engine" / name for name in c.SERVER_MODULES}
            sources[launcher] = WIN / "app" / launcher
            for path, source in sources.items():
                data = source.read_bytes()
                (stage / path).write_bytes(data)
                m["files"][path] = hashlib.sha256(data).hexdigest()
            payload = set(m["files"])
            c.write_product_stage(stage, m)
            m["components"] = c.build_components(m)
            (stage / "MANIFEST.json").write_text(json.dumps(m), encoding="utf8")
            c.validate_manifest(m)
            products = m["components"]["products"]
            self.assertEqual(set(products), {"server", "desktop", "updater", "diagnostics"})
            owners = {}
            for key, product in products.items():
                self.assertIs(product["individual_updates"], False)
                data = json.loads((stage / product["manifest"]).read_bytes())
                self.assertEqual(data["id"], key)
                for path in data["paths"]:
                    self.assertNotIn(path, owners)
                    owners[path] = key
            self.assertEqual(set(owners), payload)
            self.assertEqual(owners["bin/brl-stacks.exe"], "server")
            for path in c.RANK_MAPS:
                self.assertEqual(owners[path], "diagnostics", path)
            for path in c.RANK_DLLS:
                self.assertEqual(owners[path], "server", path)
            self.assertEqual({p for p in owners if owners[p] == "updater"}, c.UPDATER_FILES)
            self.assertEqual(owners["bin/rad-info.exe"], "diagnostics")
            self.assertEqual(owners["tools/validate-rdna4.ps1"], "diagnostics")
            self.assertEqual(owners["tools/validate-gfx1200.ps1"], "diagnostics")
            self.assertEqual(owners[launcher], "server")
            self.assertEqual(owners["tools/support-report.ps1"], "server")
            self.assertEqual(owners["tools/upi/upi.exe"], "desktop")
            self.assertEqual(owners["tools/upi/LICENSE.txt"], "desktop")
            self.assertEqual(owners["libexec/brilliance/verified-models.json"], "server")
            stage_components.stage_products(stage, root / "layers")
            self.assertFalse(list((root / "layers").glob("*/components/validation.json")))
            for path, owner in owners.items():
                self.assertTrue((root / "layers" / owner / path).is_file())
            (stage / "user").mkdir()
            (stage / "user/settings.json").write_bytes(b"{}")
            tools = root / "headless"
            stage_components.stage_products(stage, tools, with_tools=True)
            for path, owner in owners.items():
                self.assertEqual((tools / path).exists(), owner in ("server", "diagnostics"))
            self.assertFalse((tools / "MANIFEST.json").exists())
            self.assertEqual(list((tools / "user").iterdir()), [])
            metadata = {p.relative_to(tools).as_posix() for p in (tools / "components").rglob("*") if p.is_file()}
            self.assertEqual(metadata, {"components/server/MANIFEST.json", "components/diagnostics/MANIFEST.json",
                                        "components/validation.json"})
            self.assertEqual(json.loads((tools / "components/validation.json").read_text(encoding="utf-8")), {
                "schema": "brilliance.validation.v1", "package": m["package"], "brilliance": m["brilliance"],
                "source_commit": m["source_commit"], "hip_runtime": "7.1.0",
                "toolchain": {"gpu_targets": ["gfx1201", "gfx1200"]},
            })
            manager = [sys.executable, "-I", "-B", str(tools / c.MANAGER)]
            listed = subprocess.run([*manager, "serve", "-ListProfiles", "sandbox"], capture_output=True)
            self.assertEqual(listed.returncode, 0, listed.stderr)
            self.assertIn(b"sandbox", listed.stdout)
            verified = subprocess.run([*manager, "update", "-Verify"], capture_output=True)
            self.assertEqual(verified.returncode, 1, verified.stderr)
            self.assertEqual(json.loads(verified.stdout)["managed"], 0)
            with self.assertRaises(ValueError):
                stage_components.stage_products(stage, tools, with_tools=True)
            for key in products:
                invalid = copy.deepcopy(m)
                invalid["components"]["products"][key]["individual_updates"] = 0
                self.assert_bad(invalid, "product")
            (stage / "bin/rad-info.exe").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                stage_components.stage_products(stage, root / "bad", with_tools=True)
            self.assertFalse((root / "bad").exists())
            receipt = products["desktop"]["manifest"]
            (stage / receipt).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                c.check_product_stage(stage, m)
            del m["files"][receipt]
            self.assert_bad(m, "product")

    def test_workspace_requires_explicit_validation_facts(self):
        import stage_components
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "full"
            m = fixture(cpu=True)
            m["files"]["tools/validate-rdna4.ps1"] = h("tools/validate-rdna4.ps1")
            stage_files(stage, m)
            c.write_product_stage(stage, m)
            m["components"] = c.build_components(m)
            manifest = stage / "MANIFEST.json"
            tools = root / "tools"
            for field, value in (("source_commit", "x" * 40), ("source_commit", "0" * 40),
                                 ("package", "wrong-win64-cpu"), ("hip_runtime", {"version": "7"}),
                                 ("hip_runtime", "7\nextra"), ("toolchain", {"archives": m["toolchain"]["archives"]})):
                with self.subTest(field=field, value=value):
                    manifest.write_text(json.dumps({**m, field: value}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "validation"):
                        stage_components.stage_products(stage, tools, with_tools=True)
                    self.assertFalse(tools.exists())
            manifest.write_text(json.dumps(m), encoding="utf-8")
            stage_components.stage_products(stage, tools, with_tools=True)
            data = json.loads((tools / "components/validation.json").read_bytes())
            self.assertEqual(data["toolchain"]["gpu_targets"], [])
            self.assertIsNone(data["hip_runtime"])

    def test_full_package_names(self):
        c.validate_manifest({"files": {}})  # Before named packages and component contracts.
        self.assert_bad({"handoff": "legacy-to-full", "files": {}}, "handoff")
        full = with_components()
        plain = full["package"].removesuffix("-full")
        old = dict(full, package=plain)
        self.assert_bad(old, "package name")
        del old["edition"]
        c.validate_manifest(old)
        with self.assertRaisesRegex(ValueError, "package name"):
            c.build_components(old)
        self.assert_bad(dict(old, handoff="legacy-to-full"), "handoff")
        for suffix in ("-server", "-full-cpu", "-server-cpu", "-other"):
            self.assert_bad(dict(full, package=plain + suffix), "package name")

    def test_server_contract(self):
        import re
        for cpu in (True, False):
            m = fixture(cpu)
            stem = m["package"].removesuffix("-full").removesuffix("-cpu")
            m.update(edition="server", package=stem + ("-server-cpu" if cpu else "-server"))
            del m["betterbench"]
            del m["upi"]
            m["files"] = {p: v for p, v in m["files"].items() if not re.search(c.FULL_ONLY_PATH, p, re.I)}
            m["files"].update({p: h(p) for p in c.SERVER_REQUIRED})
            server = with_components(m)
            c.validate_manifest(server)
            old = copy.deepcopy(server)
            path = "libexec/brilliance/verified-models.json"
            del old["files"][path]
            engine = old["components"]["items"]["engine"]
            engine["paths"].remove(path)
            engine["content"] = c._content_hash(old["files"], engine["paths"])
            c.validate_manifest(old)
            with self.assertRaisesRegex(ValueError, "verified-models"):
                c.build_components(old)
            self.assertFalse(server["components"]["individual_updates"])
            self.assertTrue(set(c.FULL_ONLY_IDS).isdisjoint(server["components"]["items"]))
            for bad in [m, dict(server, edition="full"), dict(server, edition="unknown"),
                        dict(server, betterbench={}), dict(server, variant="server"), dict(server, upi=None),
                        dict(server, components=dict(server["components"], schema=1))]:
                with self.assertRaises(ValueError):
                    c.validate_manifest(bad)
            for extra in ("dashboard/new.py", "tools/goose/goose.exe", "tools/UPI/upi.exe", "bin/rad-convert.exe",
                          "share/radiance/quantizers/libquant.dll", "tools/validate-rdna4.ps1",
                          "runtime/python/Lib/site-packages/numpy.libs/test.dll", "bin/RAD-kbench.exe"):
                with self.assertRaisesRegex(ValueError, "Full-only"):
                    with_components(dict(m, files={**m["files"], extra: h(extra)}))

    def assert_bad(self, manifest, needle=""):
        with self.assertRaises(ValueError) as caught:
            c.validate_manifest(manifest)
        if needle:
            self.assertIn(needle, str(caught.exception))

    def test_standalone_updater_policy_matches_source(self):
        import update_policy
        script = WIN / "libexec/update.ps1"
        update_policy.check(script)
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / "update.ps1"
            copy.write_bytes(script.read_bytes().replace(c.KTQ_VERSION.encode(), b"unreviewed"))
            with self.assertRaisesRegex(ValueError, "stale updater policy"):
                update_policy.check(copy)

    def test_deterministic_generation_and_legacy(self):
        m = fixture()
        a = c.build_components(m)
        b = c.build_components(copy.deepcopy(m))
        self.assertEqual(a, b)
        self.assertEqual(a["schema"], 2)
        self.assertIs(a["individual_updates"], False)
        self.assertEqual(a["providers"], {"radiance": "engine", "ktq": "ktq"})
        self.assertEqual(a["engine_api"], 1)
        self.assertEqual(a["catalog_schema"], 1)
        self.assertEqual(a["abi"], {"rad_abi": 54, "brl_plugin_abi": 2})
        self.assert_bad(m, "schema 2")
        for cpu in (True, False):
            goose = goose_manifest(cpu)
            c.validate_manifest(goose)
            with self.assertRaisesRegex(ValueError, "missing|upi"):
                c.build_components(dict(goose, package=fixture(cpu)["package"]))
            del goose["components"]
            c.validate_manifest(goose)  # legacy: no components key
            c.validate_manifest(legacy_manifest(cpu, providers=True))
            old = legacy_manifest(cpu)
            c.validate_manifest(old)
            old["components"]["providers"] = a["providers"]
            self.assert_bad(old)
        c.validate_manifest(with_components(m))
        self.assertEqual(set(m["files"]),
                         {p for item in a["items"].values() for p in item["paths"]})

    def test_exclusive_ownership_of_real_layout(self):
        m = with_components()
        items = m["components"]["items"]
        self.assertEqual(items["engine"]["version"], "2026.12.27")
        self.assertEqual(items["updater"]["version"], "2026.12.27-updater")
        self.assertEqual(items["catalog"]["version"], "1.0.0")
        self.assertEqual(items["ktq"]["version"], "2.14.0-r0.7.17")
        self.assertEqual(items["upi"]["version"], "0.5.15")
        self.assertNotIn("goose", items)
        self.assertNotIn("gguf", items)
        self.assertNotIn("q4g", items)
        self.assertEqual(items["betterbench"]["version"], "26.12.2.2")
        self.assertEqual(items["ffmpeg"]["version"], "8.1.3")
        self.assertEqual(items["python"]["version"], "3.13.18")
        expected = {
            "engine": ("bin/radiance.exe", "bin/amdhip64_7.dll", "runtime/brt/radiance.exe",
                       "runtime/brt/avcodec-62.dll", "engine/components.py", "engine/model_plugins.py",
                       "serve.ps1", "libexec/brilliance/settings.ps1",
                       "share/radiance/architectures/d1set.dll", "share/radiance/architectures/relicy2k.dll",
                       "share/radiance/kernels/glm.dll", "share/radiance/kernels/spechub.dll"),
            "desktop": ("Brilliance Desktop.exe", "dashboard/dashboard.py", "tools/dashboard.ps1",
                        "bin/WebView2Loader.dll", "share/doc/radiance/third_party/WebView2.LICENSE.txt"),
            "updater": ("Updater.exe", "libexec/brilliance/update.ps1"),
            "catalog": ("profiles/catalog.json", "profiles/sandbox.yaml",
                        "libexec/brilliance/recommended.json", "libexec/brilliance/model-catalog.json",
                        "libexec/brilliance/repo-aliases.json"),
            "python": ("runtime/python/python.exe", "runtime/python/Lib/os.py"),
            "betterbench": ("runtime/python/Lib/site-packages/betterbench/__init__.py",
                            "runtime/python/Lib/site-packages/numpy/__init__.py",
                            "share/doc/radiance/third_party/betterbench.LICENSE"),
            "ktq": ("share/radiance-ktq/architectures/qwen4_ktq.dll", "share/radiance-ktq/kernels/ktqi.dll"),
            "nemochonk": ("share/radiance/architectures/mistrallarge5.dll", "share/radiance/kernels/nano_r4d.dll"),
            "nemosand": ("share/radiance/architectures/nemosand.dll", "share/radiance/kernels/sand_mem.dll",
                         "share/doc/radiance/third_party/NemoSand.LICENSE"),
            "nemotronnano": ("share/radiance/architectures/nemotronnano.dll",),
            "pearcenator": ("share/radiance/kernels/pearce_r4d.dll",),
            "ffmpeg": ("bin/avcodec-62.dll", "share/doc/radiance/third_party/ffmpeg.LICENSE.txt"),
            "upi": ("tools/upi/upi.exe", "tools/upi/LICENSE.txt"),
            "opencast": ("share/radiance-opencast/kernels/opencast.dll",),
            "looper": ("share/radiance-looper/kernels/loopk.dll",),
            "qwen4": ("share/radiance-qwen4/kernels/libr4d_qwen4.dll",),
            "ernie55": ("share/radiance-ernie55/kernels/libr4d_ernie55.dll",),
        }
        for cid, paths in expected.items():
            for path in paths:
                self.assertIn(path, items[cid]["paths"], (cid, path))
                self.assertEqual(c.classify(path), cid)

    def test_upi_provenance_and_legacy_separation(self):
        base = with_components()
        for value in (None, [], {}, dict(base["upi"], version="0.5.16"),
                      dict(base["upi"], sha256=h("wrong")), dict(base["upi"], extra=True)):
            self.assert_bad(dict(base, upi=value), "upi provenance")
        missing = copy.deepcopy(base)
        del missing["upi"]
        self.assert_bad(missing, "missing upi provenance")
        for key in ("goose", "goose_scheduler"):
            self.assert_bad(dict(base, **{key: None}), "Goose")
        for path in ("tools/Goose/goose-acp.exe", "dashboard/goose_scheduler_runtime.py", "dashboard/goose.js",
                     "docs/DEEPSEEK-COMPUTER-USE.md"):
            bad = dict(base, files={**base["files"], path: h(path)})
            self.assert_bad(bad, "Goose")
            with self.assertRaisesRegex(ValueError, "Goose"):
                c.build_components(bad)
        for path in ("tools/upi/upi.exe", "tools/upi/LICENSE.txt"):
            m = copy.deepcopy(base)
            del m["files"][path]
            item = m["components"]["items"]["upi"]
            item["paths"].remove(path)
            item["content"] = c._content_hash(m["files"], item["paths"])
            self.assert_bad(m, "upi")
            with self.assertRaisesRegex(ValueError, "upi"):
                c.build_components(m)

    def test_cpu_and_gpu_layouts(self):
        for cpu in (False, True):
            m = with_components(fixture(cpu))
            c.validate_manifest(m)
            items = m["components"]["items"]
            kernel = "share/radiance-ktq/kernels/libr4d_hy4flash.dll"
            self.assertEqual(kernel in items["ktq"]["paths"], not cpu)
            self.assertEqual("qwen4" in items, not cpu)
            self.assertEqual("ernie55" in items, not cpu)
            self.assertEqual("pearcenator" in items, not cpu)
            self.assertNotIn("gguf", items)

    def test_reviewed_provider_versions(self):
        for cpu in (True, False):
            for day in ("2026.12.26", "2026.12.28"):
                m = with_components(dict(fixture(cpu), brilliance=day))
                c.validate_manifest(m)
                self.assertEqual(m["components"]["provider_versions"], {
                    "radiance": "2.14.0", "ktq": "2.14.0-r0.7.17"})
                prior = prior_ktq(m)
                c.validate_manifest(prior)
                self.assertEqual(c.build_components(prior), m["components"])
                for field in ("provider_versions", "items"):
                    mixed = copy.deepcopy(prior)
                    mixed["components"][field] = m["components"][field]
                    self.assert_bad(mixed, "version disagrees")
                prior["components"]["items"]["nemosand"]["requires"]["ktq"] = "==2.14.0-r0.7.17"
                self.assert_bad(prior, "invalid required dependencies")
            for key, previous, following in (("radiance", "2.13.0", "2.15.0"),
                                             ("ktq", "2.14.0-r0.7.16", "2.14.0-r0.7.18")):
                for version in (previous, following):
                    m = with_components(fixture(cpu))
                    comp = m["components"]
                    comp["provider_versions"][key] = version
                    if key != "radiance":
                        comp["items"][key]["version"] = version
                        for item in comp["items"].values():
                            if key in item["requires"]:
                                item["requires"][key] = "==" + version
                    self.assert_bad(m, "provider versions")
            m = with_components(fixture(cpu))
            m["upstream"] = m["upstream"][:-1] + "0"
            self.assert_bad(m, "Radiance upstream")
            with self.assertRaisesRegex(ValueError, "Radiance upstream"):
                c.build_components(m)
            m = with_components(fixture(cpu))
            del m["components"]["provider_versions"]
            self.assert_bad(m, "provider versions")

    def test_exact_providers_and_pins(self):
        base = with_components()
        providers = base["components"]["providers"]
        for bad in (None, {}, [], dict(providers, gguf="gguf"), dict(providers, extra="engine")):
            m = copy.deepcopy(base)
            m["components"]["providers"] = bad
            self.assert_bad(m, "providers")
        m = copy.deepcopy(base)
        del m["components"]["providers"]
        self.assert_bad(m, "providers")
        for cid in base["components"]["items"]:
            with self.subTest(cid=cid):
                m = copy.deepcopy(base)
                items = m["components"]["items"]
                items[cid]["version"] = "9.0.0"
                for item in items.values():
                    if cid in item["requires"]:
                        item["requires"][cid] = "==9.0.0"
                self.assert_bad(m)
        for cid in ("mesh", "tp4lab", "nemosand"):
            expected = {"engine": "==2026.12.27", "nemochonk": "==2026.12.27-nemochonk"}
            if cid == "nemosand":
                expected["ktq"] = "==2.14.0-r0.7.17"
            self.assertEqual(base["components"]["items"][cid]["requires"], expected)
            for dep in expected:
                m = copy.deepcopy(base)
                del m["components"]["items"][cid]["requires"][dep]
                self.assert_bad(m, "invalid required dependencies")

    def test_split_homes_reject_rehashed_duplicates(self):
        for misplaced in ("profiles/ktqi.dll", "tools/upi/KTQI.dll", "runtime/python/ktqi.dll",
                          "dashboard/architectures/gemma4_ktq.dll",
                          "share/radiance/kernels/ktqi.dll", "share/radiance-q4g/kernels/q4g_kernels.dll",
                          "share/radiance-ktq/architectures/qwen4exp_gguf.dll",
                          "share/radiance-gguf/kernels/extra.dll", "share/radiance/quantizers/GGUFIMPORT.dll",
                          "tools/gguf-coder/pack_windows.py", "profiles/flashnext-coder-gguf-1card.yaml"):
            m = with_components()
            owner = next((cid for prefix, cid in c.PREFIX_OWNERS.items() if misplaced.startswith(prefix)), "engine")
            item = m["components"]["items"][owner]
            m["files"][misplaced] = h(misplaced)
            item["paths"] = sorted(item["paths"] + [misplaced])
            item["content"] = c._content_hash(m["files"], item["paths"])
            self.assert_bad(m, "unexpected provider")

    def test_offline_component_replacement_and_rollback(self):
        # Test-only. No install path, live commands, download or update switch.
        # Exercise every owner, including shared-home extensions. Change only
        # bytes under its existing contract and preserve all other components.
        base = with_components()
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage_files(root, base)
            user = root / "user/settings.json"
            user.parent.mkdir()
            user.write_bytes(b"private")
            manifest = root / "MANIFEST.json"

            def verify(expected):
                loaded = json.loads(manifest.read_bytes())
                self.assertEqual(loaded, expected)
                c.validate_manifest(loaded)
                self.assertIs(loaded["components"]["individual_updates"], False)
                for path, digest in loaded["files"].items():
                    self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), digest, path)
                self.assertEqual(user.read_bytes(), b"private")

            def rehearse(cid, fault=None):
                candidate = copy.deepcopy(base)
                item = candidate["components"]["items"][cid]
                paths = item["paths"]
                payload = {path: ("new:" + path).encode() for path in paths}
                for path, data in payload.items():
                    candidate["files"][path] = hashlib.sha256(data).hexdigest()
                if cid == "upi":
                    candidate["upi"]["sha256"] = candidate["files"]["tools/upi/upi.exe"]
                item["content"] = c._content_hash(candidate["files"], paths)
                if fault == "abi":
                    candidate["components"]["abi"]["rad_abi"] += 1
                if fault == "version":
                    item["version"] += "-unreviewed"
                if fault == "corrupt":
                    payload[paths[-1]] += b"!"
                c.validate_manifest(candidate)
                if any(hashlib.sha256(data).hexdigest() != candidate["files"][path]
                       for path, data in payload.items()):
                    raise ValueError("candidate checksum")
                backup = {}
                try:
                    for path, data in payload.items():
                        dest = root / path
                        backup[dest] = dest.read_bytes()
                        dest.write_bytes(data)
                        if fault == "interrupt":
                            raise InterruptedError("partial component")
                    backup[manifest] = manifest.read_bytes()
                    manifest.write_text(json.dumps(candidate), encoding="utf-8")
                    verify(candidate)
                finally:
                    for dest, original in backup.items():
                        dest.write_bytes(original)

            for cid in base["components"]["items"]:
                with self.subTest(component=cid):
                    rehearse(cid)
                    verify(base)
                    with self.assertRaises(InterruptedError):
                        rehearse(cid, "interrupt")
                    verify(base)
            for cid in c.PROVIDERS.values():
                for fault in ("corrupt", "abi", "version"):
                    with self.subTest(component=cid, fault=fault):
                        with self.assertRaises(ValueError):
                            rehearse(cid, fault)
                        verify(base)

    def test_partial_payload_rejected_even_after_rehash(self):
        for cpu in (True, False):
            base = with_components(fixture(cpu))
            for cid, item in base["components"]["items"].items():
                if cid not in ("engine", "ktq") + c.FAMILY_IDS:
                    continue
                for path in item["paths"]:
                    if cid == "engine" and path not in c.PLUGIN_OWNERS:
                        continue
                    with self.subTest(cpu=cpu, path=path):
                        m = copy.deepcopy(base)
                        del m["files"][path]
                        items = m["components"]["items"]
                        paths = items[cid]["paths"]
                        paths.remove(path)
                        if paths:
                            items[cid]["content"] = c._content_hash(m["files"], paths)
                        else:
                            del items[cid]
                        self.assert_bad(m)
                        with self.assertRaises(ValueError):
                            c.build_components(m)
        cpu = fixture(cpu=True)
        cpu["files"]["share/radiance-ktq/kernels/ktqi.dll"] = h("gpu")
        with self.assertRaisesRegex(ValueError, "ktqi.dll"):
            c.build_components(cpu)

    def test_ownership_tamper(self):
        base = with_components()
        # Missing path from owned list (content hash disagrees).
        m = copy.deepcopy(base)
        m["components"]["items"]["desktop"]["paths"].pop()
        self.assert_bad(m, "content hash")
        # Unowned file (removed from ownership but still in manifest.files).
        m = copy.deepcopy(base)
        m["components"]["items"]["desktop"]["paths"].remove("dashboard/dashboard.py")
        m["components"]["items"]["desktop"]["content"] = c._content_hash(
            m["files"], m["components"]["items"]["desktop"]["paths"])
        self.assert_bad(m, "unowned manifest files")
        # Duplicate ownership across two components.
        m = copy.deepcopy(base)
        m["components"]["items"]["engine"]["paths"].append("profiles/catalog.json")
        m["components"]["items"]["engine"]["paths"].sort()
        m["components"]["items"]["engine"]["content"] = c._content_hash(
            m["files"], m["components"]["items"]["engine"]["paths"])
        self.assert_bad(m, "owns path owned by catalog")
        # Ownership moved to wrong component.
        m = copy.deepcopy(base)
        m["components"]["items"]["python"]["paths"].remove("runtime/python/python.exe")
        m["components"]["items"]["engine"]["paths"].append("runtime/python/python.exe")
        m["components"]["items"]["engine"]["paths"].sort()
        for cid in ("python", "engine"):
            item = m["components"]["items"][cid]
            item["content"] = c._content_hash(m["files"], item["paths"])
        self.assert_bad(m, "owns path owned by")
        # Content hash tamper and extra hash duplication.
        m = copy.deepcopy(base)
        m["components"]["items"]["ffmpeg"]["content"] = "0" * 64
        self.assert_bad(m, "content hash")
        m = copy.deepcopy(base)
        m["components"]["items"]["ffmpeg"]["files"] = {"bin/avcodec-62.dll": h("bin/avcodec-62.dll")}
        self.assert_bad(m, "must not duplicate file hashes")
        # Missing essential shared files and missing core component.
        m = copy.deepcopy(base)
        del m["files"]["libexec/brilliance/update.ps1"]
        self.assert_bad(m, "missing file")
        m = copy.deepcopy(base)
        del m["components"]["items"]["updater"]
        self.assert_bad(m, "unowned manifest files")
        m = copy.deepcopy(base)
        del m["components"]["items"]["updater"]
        for path in ("Updater.exe", "libexec/brilliance/update.ps1"):
            del m["files"][path]
        self.assert_bad(m, "missing required component")
        m = copy.deepcopy(base)
        for cid in ("desktop", "engine"):
            item = m["components"]["items"][cid]
            if cid == "desktop":
                item["paths"].remove("dashboard/dashboard.py")
            else:
                item["paths"].append("dashboard/dashboard.py")
                item["paths"].sort()
            item["content"] = c._content_hash(m["files"], item["paths"])
        self.assert_bad(m, "owns path owned by desktop")

    def test_path_hygiene_and_types(self):
        for bad in ("../escape", "C:/abs", "a\\b", "/abs", "a/./b", "a//b", "a:", "dir/"):
            m = with_components()
            m["files"][bad] = h(bad)
            self.assert_bad(m, "invalid manifest path")
        m = with_components()
        m["files"]["Serve.ps1"] = h("Serve.ps1")
        self.assert_bad(m, "duplicate path")
        for field, value in (("schema", "1"), ("individual_updates", 0),
                             ("engine_api", True), ("abi", {"rad_abi": 54}),
                             ("items", [])):
            m = with_components()
            m["components"][field] = value
            self.assert_bad(m)
        m = with_components()
        m["files"]["bin/radiance.exe"] = 123
        self.assert_bad(m, "invalid SHA256")
        m = with_components()
        m["components"]["items"]["desktop"]["paths"] = "dashboard/dashboard.py"
        self.assert_bad(m, "sorted unique list")
        m = with_components()
        m["components"]["items"]["desktop"]["version"] = 7
        self.assert_bad(m, "no version")

    def test_incompatible_contracts_and_gates(self):
        m = with_components()
        m["components"]["individual_updates"] = True
        self.assert_bad(m, "individual_updates")
        m = with_components()
        m["components"]["schema"] = 3
        self.assert_bad(m, "schema")
        m = with_components()
        m["components"]["engine_api"] = 2
        self.assert_bad(m, "engine_api")
        m = with_components()
        m["components"]["catalog_schema"] = 2
        self.assert_bad(m, "catalog_schema")
        m = with_components()
        m["components"]["abi"]["rad_abi"] = 52
        self.assert_bad(m, "abi")
        m = with_components()
        m["components"]["items"]["ktq"]["compatibility"]["abi"]["rad_abi"] = 52
        self.assert_bad(m, "incompatible contract")
        m = with_components()
        m["components"]["items"]["desktop"]["requires"]["engine"] = "==2026.01.01"
        self.assert_bad(m, "invalid required dependencies")
        m = with_components()
        m["components"]["items"]["desktop"]["requires"] = {}
        self.assert_bad(m, "invalid requires")
        m = with_components()
        m["components"]["items"]["betterbench"]["requires"]["python"] = ">=3.12"
        self.assert_bad(m, "invalid required dependencies")
        m = with_components()
        m["components"]["items"]["engine"]["requires"]["python"] = "==3.13.18"
        self.assert_bad(m, "invalid requires")
        m = with_components()
        m["components"]["items"]["desktop"]["compatibility"].pop("engine_api")
        self.assert_bad(m, "missing contract")

    def test_engine_identity_and_exact_dependencies(self):
        m = with_components()
        m["components"]["items"]["engine"]["version"] = "2026.01.01"
        self.assert_bad(m, "engine version disagrees with manifest.brilliance")
        # Substituting an irrelevant dependency for the required engine link.
        m = with_components()
        m["components"]["items"]["desktop"]["requires"] = {
            "upi": "==" + m["components"]["items"]["upi"]["version"]}
        self.assert_bad(m, "invalid required dependencies")
        # Extra irrelevant dependency alongside the engine link.
        m = with_components()
        m["components"]["items"]["desktop"]["requires"]["python"] = "==3.13.18"
        self.assert_bad(m, "invalid required dependencies")
        # Redirected engine version pointing at another real component's version.
        m = with_components()
        m["components"]["items"]["ktq"]["requires"] = {
            "ffmpeg": "==" + m["components"]["items"]["ffmpeg"]["version"]}
        self.assert_bad(m, "invalid required dependencies")
        # A compatible engine version change across installs stays self-consistent.
        m = fixture()
        m["brilliance"] = "2027.02.03"
        m["components"] = c.build_components(m)
        c.validate_manifest(m)
        self.assertEqual(m["components"]["items"]["engine"]["version"], "2027.02.03")
        self.assertEqual(m["components"]["items"]["ktq"]["requires"],
                         {"engine": "==2027.02.03"})

    def test_catalog_requires_installed_provider_and_extensions(self):
        from unittest.mock import patch
        import package_audit as audit
        import model_catalog as catalog

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "profiles").mkdir()
            data = {"profiles": {"test": {"provider": "ktq", "required_extensions": ["nemochonk"],
                                          "optional_extensions": []}}}
            (stage / "profiles/catalog.json").write_text(json.dumps(data), encoding="utf-8")
            m = fixture()
            m["components"] = c.build_components(m)
            with patch.object(audit, "_load_source_helper", return_value=catalog), patch.object(catalog, "check_stage"):
                for component in (None, "ktq", "nemochonk"):
                    trial = copy.deepcopy(m)
                    if component:
                        del trial["components"]["items"][component]
                    errors = []
                    rep = type("Reporter", (), {"err": lambda _, tag, msg: errors.append(msg)})()
                    audit.check_provider_catalog(stage, trial, rep)
                    self.assertEqual(errors, [f"test: missing components ['{component}']"] if component else [])

    def test_cli_and_audit_regeneration(self):
        spec = importlib.util.spec_from_file_location("brilliance_package_audit", WIN / "tools/package_audit.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)

        class Rep:
            def __init__(self):
                self.errors = []

            def err(self, tag, msg):
                self.errors.append((tag, msg))

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            stage_files(stage, fixture())
            script = str(WIN / "engine/components.py")
            subprocess.run([sys.executable, "-I", "-B", script, "--stage", str(stage)],
                           check=True, capture_output=True)
            written = json.loads((stage / "MANIFEST.json").read_text(encoding="utf-8"))
            c.validate_manifest(written)
            rep = Rep()
            audit.check_components(str(stage), written, rep)
            self.assertEqual(rep.errors, [])  # includes real plugin_families.validate_families
            subprocess.run([sys.executable, "-I", "-B", script, "--stage", str(stage), "--check"],
                           check=True, capture_output=True)
            # Exact regeneration check catches drift from manifest.files.
            written["files"]["serve.ps1"] = h("drift")
            rep = Rep()
            audit.check_components(str(stage), written, rep)
            self.assertTrue(any(tag == "components" for tag, _ in rep.errors))
            # Legacy passes the audit hook.
            rep = Rep()
            legacy = goose_manifest(False)
            del legacy["components"]
            audit.check_components(str(stage), legacy, rep)
            self.assertEqual(rep.errors, [])


if __name__ == "__main__":
    unittest.main()
