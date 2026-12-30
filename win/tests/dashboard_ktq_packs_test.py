"""Unit tests for the dormant local KTQ pack machinery (win/dashboard/ktq_packs.py).

Desk-only, stdlib-only and host-independent: all fixtures live in fresh temporary
directories. No GPU, ports, builds, downloads or network access.
"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
import ktq_packs
import model_plugins


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write_manifest(pack_dir, core):
    """Write a canonical pack.json with the version derived from the core manifest."""
    vid = ktq_packs._FAMILY + "-" + _sha(_canon(core))[:12]
    raw = _canon({**core, "version": vid})
    _write(Path(pack_dir) / "pack.json", raw)
    return vid, _sha(raw)


def _make_pack(pack_dir, base_home, overrides, extra=None):
    """Write a canonical pack; overrides maps relative DLL path -> bytes."""
    entries = [{"path": rel, "size": len(data), "sha256": _sha(data)}
               for rel, data in sorted(overrides.items())]
    core = {
        "schema": ktq_packs._SCHEMA_PACK,
        "family": ktq_packs._FAMILY,
        "compatibility": {
            "family": ktq_packs._FAMILY,
            "base_home_inventory_sha256": ktq_packs._inventory_digest(ktq_packs._iter_tree(base_home)),
        },
        "files": entries,
    }
    if extra:
        core.update(extra)
    vid, hexdigest = _write_manifest(pack_dir, core)
    for rel, data in overrides.items():
        _write(Path(pack_dir).joinpath(*rel.split("/")), data)
    return vid, hexdigest


def _full_overrides(tag):
    return {rel: ("%s:%s" % (tag, rel)).encode("ascii") for rel in sorted(ktq_packs.KTQ_DLLS)}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ktq_packs_test_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        _write(self.root / "bin/radiance.exe", b"stub")
        self.base = self.root / "share/radiance"
        for rel in sorted(ktq_packs.KTQ_DLLS):
            _write(self.base.joinpath(*rel.split("/")), b"shipped:" + rel.encode("ascii"))
        _write(self.base / "kernels/libr4d.dll", b"shipped-r4d")
        self.store = self.root / "user/ktq-packs"
        self.pack_dir = self.root / "pack"
        self.vid1, self.hex1 = _make_pack(self.pack_dir, self.base, _full_overrides("pack1"))
        self.model = _write(self.root / "model.rad", b"not-a-rad-header")
        self.source = "  kernels: libr4d_heph, ktqi\n"

    def _pack2(self):
        pack = self.root / "pack2"
        return pack, *_make_pack(pack, self.base, _full_overrides("pack2"))

    def _open_gate(self, procs=()):
        return (
            mock.patch.object(ktq_packs, "_FEATURE_GATE", True),
            mock.patch.object(ktq_packs, "_PROCESS_SCAN_OVERRIDE", lambda: list(procs)),
        )


class DisabledBehaviorTests(Fixture):
    def test_provider_inventory_matches_component_ownership_and_resolver(self):
        from engine import components

        self.assertEqual(model_plugins.PROVIDERS, set(components.PROVIDERS))
        owned = {path.removeprefix("share/radiance-ktq/") for path in components.PROVIDER_DLLS.values()}
        self.assertEqual(ktq_packs.KTQ_DLLS, owned)
        self.assertEqual(set(model_plugins.KTQ_ARCH.values()) - {"nemosand"},
                         {Path(name).stem for name in ktq_packs.KTQ_ARCHITECTURES})
        self.assertEqual({"ktqi", "libr4d_heph", *model_plugins.KTQ_DELTAS.values()},
                         model_plugins.KTQ_KERNELS)

    def test_shipped_home_never_reverts_to_combined_after_a_partial_extraction(self):
        self.assertEqual(ktq_packs.shipped_home(self.root), self.base)
        separate = self.root / "share/radiance-ktq"
        separate.mkdir()
        self.assertEqual(ktq_packs.shipped_home(self.root), separate)
        separate.rmdir()
        _write(self.root / "libexec/brilliance/package.tsv", (WIN / "cmake/package.tsv").read_bytes())
        self.assertEqual(ktq_packs.shipped_home(self.root), separate)
        for rel in ktq_packs.KTQ_DLLS:
            _write(separate / rel, b"isolated")
        self.assertEqual(ktq_packs.shipped_home(self.root), separate)
        with mock.patch.object(ktq_packs, "_check_active", side_effect=AssertionError("read store")):
            homes = [separate, self.base]
            self.assertEqual(ktq_packs.effective_homes(self.root, homes, ktq=True), homes)
        self.assertEqual(ktq_packs.shipped_home(self.root / "win"),
                         self.root / "build-win/hip/radiance_home")

    def test_gate_is_hard_off_with_no_public_enabler(self):
        self.assertIs(ktq_packs._FEATURE_GATE, False)
        self.assertFalse(ktq_packs._gate_open())
        for name in ("enable", "set_enabled", "disable", "main", "cli"):
            self.assertFalse(hasattr(ktq_packs, name), "unexpected public entry point: " + name)

    def test_launch_and_resolution_ignore_env_and_stale_private_state(self):
        _write(self.store / "state.json", b"{corrupt")
        _write(self.store / "versions" / "ktq-deadbeef1234" / "home" / "kernels" / "libr4d.dll", b"stale")
        _write(self.store / "staging/ktq-deadbeef1234-1/junk", b"stale")
        env = {"BRILLIANCE_KTQ_PACKS": "1", "KTQ_PACKS_ENABLED": "1",
               "BRILLIANCE_KTQ_STORE": str(self.store)}
        with mock.patch.dict(os.environ, env, clear=False):
            with (mock.patch.object(ktq_packs, "_check_active", side_effect=AssertionError("read store")),
                  mock.patch.object(ktq_packs, "_install", side_effect=AssertionError("installed")),
                  mock.patch.object(ktq_packs, "_switch", side_effect=AssertionError("switched"))):
                self.assertIsNone(ktq_packs.effective_homes(self.root))
                self.assertIsNone(ktq_packs.effective_homes(self.root, ktq=True))
                homes = [str(self.base), str(self.root / "extra")]
                self.assertEqual(ktq_packs.effective_homes(self.root, homes, ktq=True), homes)
                decision, kernels, home = model_plugins.resolve(
                    self.model, self.source, self.root, homes=homes)
                self.assertEqual(decision["selected"], "off")
                self.assertIsNone(kernels)  # preserve the profile's kernel list unchanged
                self.assertEqual(home, "")
                self.assertEqual((self.store / "state.json").read_bytes(), b"{corrupt")

    def test_public_mutators_always_refuse_without_touching_store(self):
        with (mock.patch.object(ktq_packs, "_install", side_effect=AssertionError("installed")),
              mock.patch.object(ktq_packs, "_switch", side_effect=AssertionError("switched")),
              mock.patch.object(ktq_packs, "_check_active", side_effect=AssertionError("read store"))):
            for call in (lambda: ktq_packs.install(self.root, self.pack_dir, self.hex1),
                         lambda: ktq_packs.rollback(self.root),
                         lambda: ktq_packs.reset(self.root)):
                with self.assertRaises(ktq_packs.PackError):
                    call()
        self.assertFalse(self.store.exists())


class ValidatorTests(Fixture):
    def test_valid_pack_passes_and_expected_manifest_hash_is_enforced(self):
        base_entries = ktq_packs._iter_tree(self.base)
        man = ktq_packs._validate_pack_dir(self.pack_dir, self.hex1, base_entries)
        self.assertEqual(man["version"], self.vid1)
        self.assertEqual({e["path"] for e in man["files"]}, ktq_packs.KTQ_DLLS)
        with self.assertRaisesRegex(ktq_packs.PackError, "manifest SHA256"):
            ktq_packs._validate_pack_dir(self.pack_dir, "0" * 64, base_entries)
        with self.assertRaisesRegex(ktq_packs.PackError, "compatibility mismatch"):
            _write(self.base / "kernels/libr4d.dll", b"changed-base")
            ktq_packs._validate_pack_dir(self.pack_dir, self.hex1, ktq_packs._iter_tree(self.base))
        (self.base / "kernels/ktqi.dll").unlink()
        incomplete = self.root / "pack-incomplete-base"
        _, incomplete_hex = _make_pack(incomplete, self.base, _full_overrides("pack1"))
        with self.assertRaisesRegex(ktq_packs.PackError, "missing KTQ DLLs"):
            ktq_packs._validate_pack_dir(incomplete, incomplete_hex, ktq_packs._iter_tree(self.base))

    def test_partial_mixed_and_non_ktq_packs_are_rejected(self):
        base_entries = ktq_packs._iter_tree(self.base)
        full = _full_overrides("pack1")
        partial = dict(full)
        del partial["kernels/libr4d_heph.dll"]
        pack = self.root / "partial"
        _make_pack(pack, self.base, partial)
        with self.assertRaisesRegex(ktq_packs.PackError, "partial or mixed"):
            ktq_packs._validate_pack_dir(pack, None, base_entries)

        mixed = dict(full)
        mixed["kernels/libr4d.dll"] = b"non-ktq-kernel"
        pack = self.root / "mixed"
        _make_pack(pack, self.base, mixed)
        with self.assertRaisesRegex(ktq_packs.PackError, "non-KTQ or unsupported"):
            ktq_packs._validate_pack_dir(pack, None, base_entries)

        extra = dict(full)
        extra["architectures/qwen4exp.dll"] = b"non-ktq-arch"
        pack = self.root / "extra-dll"
        _make_pack(pack, self.base, extra)
        with self.assertRaisesRegex(ktq_packs.PackError, "non-KTQ or unsupported"):
            ktq_packs._validate_pack_dir(pack, None, base_entries)

    def test_tampered_extra_missing_and_unsafe_packs_fail_closed(self):
        base_entries = ktq_packs._iter_tree(self.base)
        _write(self.pack_dir / "kernels/ktqi.dll", b"tampered")
        with self.assertRaisesRegex(ktq_packs.PackError, "tampered"):
            ktq_packs._validate_pack_dir(self.pack_dir, None, base_entries)
        _write(self.pack_dir / "kernels/ktqi.dll", _full_overrides("pack1")["kernels/ktqi.dll"])
        _write(self.pack_dir / "run.py", b"print('no')")
        with self.assertRaisesRegex(ktq_packs.PackError, "extra files"):
            ktq_packs._validate_pack_dir(self.pack_dir, None, base_entries)
        (self.pack_dir / "run.py").unlink()
        (self.pack_dir / "kernels/libr4d_heph.dll").unlink()
        with self.assertRaisesRegex(ktq_packs.PackError, "missing"):
            ktq_packs._validate_pack_dir(self.pack_dir, None, base_entries)
        _write(self.pack_dir / "kernels/libr4d_heph.dll", _full_overrides("pack1")["kernels/libr4d_heph.dll"])

        man = json.loads((self.pack_dir / "pack.json").read_bytes())
        core = {k: v for k, v in man.items() if k != "version"}
        first = core["files"][0]
        for bad_path in ("../kernels/ktqi.dll", "/abs/kernels/ktqi.dll", "kernels\\ktqi.dll",
                         "scripts/install.py", "kernels/libr4d.exe"):
            bad_core = {**core, "files": [{**first, "path": bad_path}, *core["files"][1:]]}
            _write_manifest(self.pack_dir, bad_core)
            with self.assertRaisesRegex(ktq_packs.PackError, "unsafe|non-KTQ"):
                ktq_packs._validate_pack_dir(self.pack_dir, None, base_entries)
        bad_core = {**core, "files": core["files"] + core["files"][:1]}
        _write_manifest(self.pack_dir, bad_core)
        with self.assertRaisesRegex(ktq_packs.PackError, "duplicate"):
            ktq_packs._validate_pack_dir(self.pack_dir, None, base_entries)
        _write_manifest(self.pack_dir, core)

    def test_path_helpers_reject_unsafe_and_linked_paths(self):
        for rel in ("", "../a", "/abs", "a\\b", "a/./b", "a/../b", "C:/a"):
            with self.assertRaises(ktq_packs.PackError):
                ktq_packs._check_rel(rel)
        with self.assertRaises(ktq_packs.PackError):
            ktq_packs._abs_path("relative/path", "pack")
        self.assertEqual(ktq_packs._abs_path(str(self.base), "pack"), self.base)
        with self.assertRaisesRegex(ktq_packs.PackError, "disjoint"):
            ktq_packs._ensure_outside(self.base, self.base / "user/ktq-packs", "store")
        try:
            link = self.root / "link"
            os.symlink(self.base, link)
        except OSError:
            self.skipTest("symlink creation requires elevated privileges")
        with self.assertRaises(ktq_packs.PackError):
            ktq_packs._check_path_chain(link / "kernels/ktqi.dll")


class ActivationTests(Fixture):
    def test_public_install_requires_exact_expected_hash(self):
        gate, idle = self._open_gate()
        with gate, idle, mock.patch.object(ktq_packs, "_install", side_effect=AssertionError("installed")):
            for bad in (None, "", "abc", "0" * 63, "A" * 64):
                with self.assertRaisesRegex(ktq_packs.PackError, "expected_manifest_sha256"):
                    ktq_packs.install(self.root, self.pack_dir, bad)
        self.assertFalse(self.store.exists())

    def test_install_resolve_rollback_and_reset(self):
        gate, idle = self._open_gate()
        with gate, idle:
            self.assertEqual(ktq_packs.install(self.root, self.pack_dir, self.hex1), self.vid1)
            state = ktq_packs._load_state(self.store)
            self.assertEqual(state["families"][ktq_packs._FAMILY],
                             {"active": self.vid1, "previous": "bundled"})
            home1 = ktq_packs._version_home(self.store, self.vid1)
            self.assertEqual(ktq_packs._check_active(self.base, self.store), home1)
            self.assertEqual(ktq_packs.effective_homes(self.root, ktq=True), [home1])
            # Unrelated model resolution stays on shipped homes without reading the store.
            with mock.patch.object(ktq_packs, "_check_active", side_effect=AssertionError("read store")):
                self.assertIsNone(ktq_packs.effective_homes(self.root))
                self.assertEqual(ktq_packs.effective_homes(self.root, [str(self.base)], ktq=False),
                                 [str(self.base)])
            # One complete plugin home: shipped files plus the full exact KTQ set.
            expect = ktq_packs._expected_home_entries(
                ktq_packs._iter_tree(self.base),
                ktq_packs._validate_pack_dir(self.pack_dir, self.hex1, ktq_packs._iter_tree(self.base)))
            self.assertEqual(ktq_packs._map_entries(ktq_packs._iter_tree(home1)), expect)
            for rel, data in _full_overrides("pack1").items():
                self.assertEqual(home1.joinpath(*rel.split("/")).read_bytes(), data)

            pack2, vid2, hex2 = self._pack2()
            self.assertEqual(ktq_packs.install(self.root, pack2, hex2), vid2)
            self.assertEqual(ktq_packs._family_state(ktq_packs._load_state(self.store),
                                                    ktq_packs._FAMILY)["previous"], self.vid1)
            self.assertEqual(ktq_packs.rollback(self.root), home1)
            self.assertEqual(ktq_packs.effective_homes(self.root, ktq=True), [home1])
            self.assertEqual(ktq_packs.reset(self.root), self.base)
            self.assertIsNone(ktq_packs.effective_homes(self.root, ktq=True))

    def test_refuse_busy_process_without_changing_state(self):
        gate, idle = self._open_gate()
        with gate, idle:
            ktq_packs.install(self.root, self.pack_dir, self.hex1)
            before = (self.store / "state.json").read_bytes()
        with gate, mock.patch.object(ktq_packs, "_PROCESS_SCAN_OVERRIDE",
                                     lambda: [{"pid": 42, "name": "radiance.exe"}]):
            for call in (lambda: ktq_packs.install(self.root, self.pack_dir, self.hex1),
                         lambda: ktq_packs.rollback(self.root),
                         lambda: ktq_packs.reset(self.root),
                         lambda: ktq_packs._check_active(self.base, self.store)):
                with self.assertRaisesRegex(ktq_packs.PackError, "running system-wide"):
                    call()
        self.assertEqual((self.store / "state.json").read_bytes(), before)

    def test_corrupt_state_tampered_home_and_backup_recovery_fail_closed(self):
        gate, idle = self._open_gate()
        with gate, idle:
            ktq_packs.install(self.root, self.pack_dir, self.hex1)
            home1 = ktq_packs._version_home(self.store, self.vid1)
            _write(home1 / "kernels/ktqi.dll", b"tampered")
            with self.assertRaisesRegex(ktq_packs.PackError, "tampered"):
                ktq_packs.effective_homes(self.root, ktq=True)
            _write(home1 / "kernels/ktqi.dll", _full_overrides("pack1")["kernels/ktqi.dll"])
            _write(self.store / "state.json", b"{broken")
            # The backup written during activation recovers the committed state.
            self.assertEqual(ktq_packs._check_active(self.base, self.store), home1)
            _write(self.store / "state.json.bak", b"{also broken")
            with self.assertRaisesRegex(ktq_packs.PackError, "corrupt store state"):
                ktq_packs._check_active(self.base, self.store)
            with self.assertRaisesRegex(ktq_packs.PackError, "corrupt store state"):
                ktq_packs.effective_homes(self.root, ktq=True)


if __name__ == "__main__":
    unittest.main()
