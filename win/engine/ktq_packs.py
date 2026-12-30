"""Dormant local KTQ pack verification, activation and rollback for Brilliance on Windows.

Standard library only, local files only: no network, no fetch, no external CLI,
no environment-based gating and no execution of code from a pack. The single
hard-off gate ``_FEATURE_GATE`` is a literal in this file; normal launches
always use the shipped plugin home(s), never read a private store or touch stale
private state, and every public mutating operation refuses while the gate is
closed. Enabling individual KTQ updates in the future requires an explicit
source change here (and launcher wiring), not an environment variable, a
pack file, or a public call.

Pack layout (all paths relative, no symlinks, junctions or hardlinks):
  pack.json            canonical JSON with schema, family, version,
                       compatibility.base_home_inventory_sha256 and files[]
  architectures/*.dll  the exact KTQ architecture DLL set
  kernels/*.dll        the exact KTQ kernel DLL set

A pack must replace the full exact KTQ DLL set from win/cmake/package.tsv; no
partial, mixed or non-KTQ pack is accepted. An installed version under
<store>/versions/<vid>/ adds home.manifest.json and home/, one complete copy of
the shipped plugin home with those exact KTQ DLLs applied. The store is derived
from the launch root, never an absolute host path.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

_SCHEMA_PACK = "brilliance-ktq-pack/1"
_SCHEMA_STATE = "brilliance-ktq-state/1"
_SCHEMA_HOME = "brilliance-ktq-home/1"
_FAMILY = "ktq"
_VERSION_RE = re.compile(r"^ktq-[0-9a-f]{12}$")
_STAGING_RE = re.compile(r"^ktq-[0-9a-f]{12}-[0-9]+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
# Full exact KTQ replacement set per win/cmake/package.tsv (radiance-ktq).
KTQ_ARCHITECTURES = ("qwen4_ktq.dll", "bailing_ktq.dll", "nemochonk_ktq.dll",
                     "museglimmer_ktq.dll", "hyv4flash_ktq.dll",
                     "gemma4_ktq.dll", "nemotron35_embed_ktq.dll")
KTQ_KERNELS = ("ktqi.dll", "libr4d_heph.dll", "libr4d_nemochonk.dll",
               "libr4d_museglimmer.dll", "libr4d_bailing.dll", "libr4d_hy4flash.dll")
KTQ_DLLS = frozenset("architectures/" + name for name in KTQ_ARCHITECTURES) | \
    frozenset("kernels/" + name for name in KTQ_KERNELS)
_BUSY_EXE_NAMES = frozenset(("radiance.exe", "brt_threaded.exe", "brilliance_host.exe"))
_REPARSE_POINT = 0x400
_CHUNK = 1024 * 1024

# The single hard-off feature gate. Not read from the environment, packs,
# store state or any public setter; tests patch this private literal directly.
_FEATURE_GATE = False

# Test-only in-memory hook; never installed by any public operation.
_PROCESS_SCAN_OVERRIDE = None


class PackError(ValueError):
    """Any refusal of local pack verification, activation or rollback."""


def _gate_open():
    return _FEATURE_GATE is True


def _require_gate():
    if not _gate_open():
        raise PackError("independent KTQ updates are disabled")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_rel(rel):
    if not isinstance(rel, str) or not rel or "\\" in rel or rel.startswith("/"):
        raise PackError("unsafe relative path: %r" % (rel,))
    if re.match(r"^[A-Za-z]:", rel) or any(ord(c) < 32 or ord(c) == 127 for c in rel):
        raise PackError("unsafe relative path: %r" % (rel,))
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PackError("unsafe relative path component: %r" % (rel,))
    return rel


def _abs_path(value, label):
    text = value if isinstance(value, str) else os.fspath(value)
    if not isinstance(text, str) or not text or not os.path.isabs(text) or "\x00" in text:
        raise PackError("%s must be an absolute path without NUL" % label)
    return Path(os.path.normpath(text))


def _is_reparse(path):
    path = Path(path)
    if path.is_symlink():
        return True
    if os.name == "nt":
        try:
            attrs = __import__("ctypes").windll.kernel32.GetFileAttributesW(str(path))
        except (AttributeError, OSError):
            return False
        return attrs != -1 and bool(attrs & _REPARSE_POINT)
    return False


def _check_path_chain(path):
    """Reject symlinks, junctions and reparse points anywhere in a path."""
    drive, tail = os.path.splitdrive(os.fspath(path))
    cur = drive + os.sep if drive else os.sep
    for part in tail.split(os.sep):
        if not part:
            continue
        cur = os.path.join(cur, part)
        if _is_reparse(cur):
            raise PackError("reparse point or symlink in path: %s" % cur)


def _assert_safe_abs(path, label):
    result = _abs_path(path, label)
    _check_path_chain(result)
    return result


def _ensure_outside(base, target, label):
    b = os.path.normcase(os.path.abspath(os.fspath(base)))
    t = os.path.normcase(os.path.abspath(os.fspath(target)))
    if t == b or t.startswith(b + os.sep) or b.startswith(t + os.sep):
        raise PackError("%s must be disjoint from the shipped home" % label)


def _check_no_link_file(path):
    if _is_reparse(path):
        raise PackError("symlink or reparse point not allowed: %s" % path)
    if os.stat(path, follow_symlinks=False).st_nlink != 1:
        raise PackError("hardlink not allowed: %s" % path)


def _iter_tree(root):
    """Deterministic inventory of all real files under root; rejects any link."""
    root = Path(root)
    if not root.is_dir() or _is_reparse(root):
        raise PackError("missing or linked directory: %s" % root)
    entries = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for d in list(dirnames):
            full = os.path.join(dirpath, d)
            if _is_reparse(full):
                raise PackError("symlink or junction not allowed: %s" % full)
        for name in filenames:
            full = os.path.join(dirpath, name)
            _check_no_link_file(full)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            entries.append({"path": _check_rel(rel), "size": os.stat(full, follow_symlinks=False).st_size,
                            "sha256": _sha_file(full)})
    entries.sort(key=lambda entry: entry["path"])
    return entries


def _inventory_digest(entries):
    return _sha_bytes(_canon(entries))


def _map_entries(entries):
    return {entry["path"]: entry for entry in entries}


def _sha256_file(path):
    return _sha_file(path)


# --------------------------------------------------------------------------- idle check

def _running_engine_processes():
    """System-wide check for radiance.exe and worker processes; fail closed on error."""
    if _PROCESS_SCAN_OVERRIDE is not None:
        override = _PROCESS_SCAN_OVERRIDE
        return override() if callable(override) else list(override)
    if os.name != "nt":
        raise PackError("Windows required for the system-wide running-process check")
    import ctypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
            ("th32ProcessID", ctypes.c_uint32), ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
            ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_int32),
            ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    kernel32.Process32FirstW.restype = ctypes.c_int
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessEntry)]
    kernel32.Process32NextW.restype = ctypes.c_int
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessEntry)]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    snap = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    invalid = ctypes.c_void_p(-1).value
    if not snap or snap == invalid:
        raise PackError("cannot snapshot system processes (GetLastError=%d); fail closed"
                        % ctypes.get_last_error())
    found = []
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        if not kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            raise PackError("cannot start system process enumeration; fail closed")
        while True:
            name = entry.szExeFile
            if name.lower() in _BUSY_EXE_NAMES:
                found.append({"pid": int(entry.th32ProcessID), "name": name})
            if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise PackError("system process enumeration failed; fail closed")
                break
    finally:
        kernel32.CloseHandle(snap)
    return found


def _assert_idle():
    procs = _running_engine_processes()
    if procs:
        raise PackError("radiance.exe or worker running system-wide: %s. Stop it first; nothing was changed."
                        % ", ".join("%s (pid %s)" % (p["name"], p["pid"]) for p in procs))


# --------------------------------------------------------------------------- store state

@contextmanager
def _store_lock(store, create=False):
    store = Path(store)
    if create:
        store.mkdir(parents=True, exist_ok=True)
    _check_path_chain(store)
    if os.name != "nt":
        raise PackError("Windows required for the exclusive store lock")
    import msvcrt
    lock_path = store / "state.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        deadline = time.monotonic() + 10.0
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise PackError("store lock held by another operation: %s" % lock_path)
                time.sleep(0.05)
        try:
            yield
        finally:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def _read_json(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise PackError("UTF-8 BOM not allowed: %s" % path)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackError("invalid JSON in %s: %s" % (path, exc))
    if not isinstance(obj, dict):
        raise PackError("JSON root must be an object: %s" % path)
    return obj


def _write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as stream:
        stream.write(_canon(obj))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _state_paths(store):
    return Path(store) / "state.json", Path(store) / "state.json.bak"


def _valid_state(obj):
    return (isinstance(obj, dict) and obj.get("schema") == _SCHEMA_STATE
            and isinstance(obj.get("families"), dict)
            and isinstance(obj.get("versions"), dict))


def _load_state(store):
    """Recover from an interrupted write using state.json.bak; never invent active state."""
    main, bak = _state_paths(store)
    for path in (main, bak):
        if path.is_file():
            try:
                obj = _read_json(path)
                if _valid_state(obj):
                    return obj
            except (PackError, OSError):
                pass
    if main.exists() or bak.exists():
        raise PackError("corrupt store state: neither state.json nor state.json.bak is readable")
    return None


def _save_state(store, state):
    """Keep one readable backup of the previous committed state for recovery."""
    main, bak = _state_paths(store)
    main_is_valid = False
    if main.is_file():
        try:
            main_is_valid = _valid_state(_read_json(main))
        except (PackError, OSError):
            pass
    if main_is_valid:
        import shutil
        shutil.copyfile(main, bak)
    else:
        _write_json_atomic(bak, state)
    _write_json_atomic(main, state)


def _empty_state():
    return {"schema": _SCHEMA_STATE, "families": {}, "versions": {}}


def _family_state(state, family):
    if state is None:
        return {"active": None, "previous": None}
    fs = state["families"].get(family, {"active": None, "previous": None})
    if not isinstance(fs, dict):
        raise PackError("corrupt family state for %s" % family)
    for key in ("active", "previous"):
        val = fs.get(key)
        if val is not None and val != "bundled" and not _VERSION_RE.fullmatch(str(val)):
            raise PackError("corrupt family state for %s (%s=%r)" % (family, key, val))
    return {"active": fs.get("active"), "previous": fs.get("previous")}


def _remove_private_tree(path):
    """Remove a private staging directory without ever following a reparse point."""
    path = Path(path)
    if _is_reparse(path) or not path.is_dir():
        raise PackError("private staging item is not a plain directory: %s" % path)
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in list(dirnames) + list(filenames):
            if _is_reparse(os.path.join(dirpath, name)):
                raise PackError("reparse point in private staging; refusing cleanup: %s" % path)
    for dirpath, dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
        for name in sorted(filenames):
            os.unlink(os.path.join(dirpath, name))
        for name in sorted(dirnames):
            os.rmdir(os.path.join(dirpath, name))
    path.rmdir()


def _clean_staging(store):
    store = Path(store)
    staging = store / "staging"
    if not staging.exists():
        return
    if _is_reparse(staging) or not staging.is_dir():
        raise PackError("store staging is not a plain directory: %s" % staging)
    for name in sorted(os.listdir(staging)):
        if _STAGING_RE.fullmatch(name):
            _remove_private_tree(staging / name)
    tmp = store / "state.json.tmp"
    if tmp.is_file() and not _is_reparse(tmp):
        tmp.unlink()


def _version_dir(store, vid):
    return Path(store) / "versions" / _check_rel(vid)


def _version_home(store, vid):
    return _version_dir(store, vid) / "home"


# --------------------------------------------------------------------------- pack validation

def _pack_paths(pack_dir, allow_home):
    """Enumerate plain pack files; exclude installed home when allowed."""
    pack_dir = Path(pack_dir)
    found = []
    for dirpath, dirnames, filenames in os.walk(pack_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for d in list(dirnames):
            full = os.path.join(dirpath, d)
            if _is_reparse(full):
                raise PackError("symlink or junction in pack: %s" % full)
            rel_d = os.path.relpath(full, pack_dir).replace(os.sep, "/")
            if allow_home and rel_d == "home":
                dirnames.remove(d)
                for sub in os.listdir(full):
                    if _is_reparse(os.path.join(full, sub)):
                        raise PackError("reparse point inside installed home")
        for name in filenames:
            full = os.path.join(dirpath, name)
            _check_no_link_file(full)
            found.append(_check_rel(os.path.relpath(full, pack_dir).replace(os.sep, "/")))
    return sorted(found)


def _check_pack_entry(entry):
    if not isinstance(entry, dict):
        raise PackError("invalid pack file entry")
    rel = _check_rel(entry.get("path"))
    if rel not in KTQ_DLLS:
        raise PackError("pack contains a non-KTQ or unsupported path: %s" % rel)
    if not isinstance(entry.get("sha256"), str) or not _SHA_RE.fullmatch(entry["sha256"]):
        raise PackError("invalid sha256 for %s" % rel)
    if isinstance(entry.get("size"), bool) or not isinstance(entry.get("size"), int) or entry["size"] < 1:
        raise PackError("invalid size for %s" % rel)
    return rel


def _check_compat(man, base_entries):
    compat = man.get("compatibility")
    if not isinstance(compat, dict):
        raise PackError("pack compatibility missing")
    want = {"family": _FAMILY, "base_home_inventory_sha256": _inventory_digest(base_entries)}
    for key, value in want.items():
        if compat.get(key) != value:
            raise PackError("pack compatibility mismatch on %s: stale host or wrong pack" % key)
    missing = KTQ_DLLS - _map_entries(base_entries).keys()
    if missing:
        raise PackError("shipped home is missing KTQ DLLs: %s" % ", ".join(sorted(missing)))


def _validate_pack_dir(pack_dir, expected_hex=None, base_entries=None, allow_home=False):
    """Validate a pure pack or an installed version directory; never executes pack content."""
    pack_dir = _assert_safe_abs(pack_dir, "pack")
    if not pack_dir.is_dir():
        raise PackError("pack directory missing: %s" % pack_dir)
    pack_json = pack_dir / "pack.json"
    if not pack_json.is_file():
        raise PackError("pack.json missing")
    _check_no_link_file(pack_json)
    raw = pack_json.read_bytes()
    got_hash = _sha_bytes(raw)
    if expected_hex is not None:
        if not isinstance(expected_hex, str) or not _SHA_RE.fullmatch(expected_hex):
            raise PackError("expected_manifest_sha256 must be a 64-character lowercase hex SHA256")
        if got_hash != expected_hex:
            raise PackError("expected manifest SHA256 mismatch: got %s, expected %s" % (got_hash, expected_hex))
    try:
        man = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackError("invalid pack.json: %s" % exc)
    if not isinstance(man, dict) or man.get("schema") != _SCHEMA_PACK or man.get("family") != _FAMILY:
        raise PackError("invalid pack schema or family")
    if "version" not in man or "manifest_sha256" in man or "compatibility" not in man:
        raise PackError("pack.json must declare version and compatibility, and no self-hash")
    core = {k: v for k, v in man.items() if k != "version"}
    vid = _FAMILY + "-" + _sha_bytes(_canon(core))[:12]
    if man["version"] != vid or not _VERSION_RE.fullmatch(vid):
        raise PackError("pack version does not match its manifest")
    if base_entries is not None:
        _check_compat(man, base_entries)
    entries = man.get("files")
    if not isinstance(entries, list) or not entries:
        raise PackError("pack files list is missing or empty")
    expected = {"pack.json"}
    for entry in entries:
        rel = _check_pack_entry(entry)
        if rel in expected:
            raise PackError("duplicate pack file path: %s" % rel)
        expected.add(rel)
        path = pack_dir.joinpath(*rel.split("/"))
        if not path.is_file():
            raise PackError("pack file missing: %s" % rel)
        _check_no_link_file(path)
        if os.stat(path, follow_symlinks=False).st_size != entry["size"] or _sha_file(path) != entry["sha256"]:
            raise PackError("pack file tampered: %s" % rel)
    if expected - {"pack.json"} != KTQ_DLLS:
        raise PackError("partial or mixed pack: the full exact KTQ DLL set is required")
    actual = _pack_paths(pack_dir, allow_home)
    if allow_home:
        home_dir, home_manifest = pack_dir / "home", pack_dir / "home.manifest.json"
        if not home_dir.is_dir() or _is_reparse(home_dir) or not home_manifest.is_file():
            raise PackError("installed version home or home.manifest.json is missing or linked")
        _check_no_link_file(home_manifest)
        actual.remove("home.manifest.json")
    if actual != sorted(expected):
        raise PackError("pack has missing or extra files")
    return man


def _expected_home_entries(base_entries, man):
    """Shipped home files with the pack's DLLs replacing any matching relative path."""
    expect = _map_entries(base_entries)
    for entry in man["files"]:
        expect[entry["path"]] = {"path": entry["path"], "size": entry["size"], "sha256": entry["sha256"]}
    return expect


def _write_home_manifest(path, man, expect):
    _write_json_atomic(path, {
        "schema": _SCHEMA_HOME, "family": _FAMILY, "version": man["version"],
        "base_home_inventory_sha256": man["compatibility"]["base_home_inventory_sha256"],
        "files": [expect[key] for key in sorted(expect)],
    })


def _check_home_manifest(man, path, base_entries):
    obj = _read_json(path)
    want = _expected_home_entries(base_entries, man)
    if (obj.get("schema") != _SCHEMA_HOME or obj.get("family") != _FAMILY
            or obj.get("version") != man["version"]
            or obj.get("base_home_inventory_sha256") != man["compatibility"]["base_home_inventory_sha256"]):
        raise PackError("home manifest mismatch")
    got = obj.get("files")
    if not isinstance(got, list) or _map_entries(got) != want:
        raise PackError("home manifest does not match shipped base + pack")
    return want


def _verify_home(home, expect):
    actual = _map_entries(_iter_tree(home))
    if actual != expect:
        raise PackError("active home incomplete, extra or tampered")


def _validate_version_dir(base_entries, store, vid, expected_hex):
    vdir = _version_dir(store, vid)
    if not vdir.is_dir() or _is_reparse(vdir):
        raise PackError("installed version missing: %s" % vid)
    man = _validate_pack_dir(vdir, expected_hex, base_entries, allow_home=True)
    if man["version"] != vid:
        raise PackError("version id mismatch in %s" % vid)
    expect = _check_home_manifest(man, vdir / "home.manifest.json", base_entries)
    _verify_home(_version_home(store, vid), expect)
    return man


def _copy_file(src, dst):
    import shutil
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _check_no_link_file(src)
    shutil.copyfile(src, dst)
    _check_no_link_file(dst)


def _materialize_home(base_home, pack_dir, dest_home, man, base_entries):
    """Copy plain files only: no symlinks, hardlinks, junctions or overlays."""
    expect = _expected_home_entries(base_entries, man)
    dest_home = Path(dest_home)
    dest_home.mkdir(exist_ok=False)
    try:
        pack_map = {entry["path"]: entry for entry in man["files"]}
        for rel in sorted(expect):
            src = Path(pack_dir) / rel if rel in pack_map else Path(base_home) / rel
            _copy_file(src, dest_home / rel)
        _verify_home(dest_home, expect)
    except Exception:
        _remove_private_tree(dest_home)
        raise
    return expect


# --------------------------------------------------------------------------- activation and rollback

def _check_active_unlocked(base_home, store, base_entries):
    """Caller holds the exclusive store lock and has already checked idleness."""
    base_home = Path(base_home).resolve()
    store = Path(store)
    if not store.is_dir():
        return base_home
    state = _load_state(store)
    fs = _family_state(state, _FAMILY)
    active = fs["active"]
    if active in (None, "bundled"):
        return base_home
    vinfo = (state or {}).get("versions", {}).get(active)
    if not isinstance(vinfo, dict) or vinfo.get("family") != _FAMILY:
        raise PackError("unknown or mismatched active version %r" % active)
    _validate_version_dir(base_entries, store, active, vinfo.get("expected_manifest_sha256"))
    return _version_home(store, active).resolve()


def _check_active(base_home, store):
    """Return the verified active home (private or shipped), failing closed on any doubt."""
    base_home = _assert_safe_abs(base_home, "shipped home")
    store = _abs_path(store, "store")
    base_entries = _iter_tree(base_home)
    if not store.is_dir():
        return base_home
    with _store_lock(store, create=False):
        _assert_idle()
        _clean_staging(store)
        return _check_active_unlocked(base_home, store, base_entries)


def _install(base_home, store, pack_dir, expected_hex):
    base_home = _assert_safe_abs(base_home, "shipped home")
    store = _assert_safe_abs(store, "store")
    pack_dir = _assert_safe_abs(pack_dir, "pack")
    _ensure_outside(base_home, store, "store")
    _ensure_outside(base_home, pack_dir, "pack")
    base_entries = _iter_tree(base_home)
    man = _validate_pack_dir(pack_dir, expected_hex, base_entries)
    vid = man["version"]
    with _store_lock(store, create=True):
        _assert_idle()
        _clean_staging(store)
        state = _load_state(store) or _empty_state()
        fs = _family_state(state, _FAMILY)
        versions_root, staging_root = store / "versions", store / "staging"
        versions_root.mkdir(exist_ok=True)
        staging_root.mkdir(exist_ok=True)
        target = _version_dir(store, vid)
        if vid in state["versions"] or target.exists():
            if vid in state["versions"]:
                if state["versions"][vid]["expected_manifest_sha256"] != expected_hex:
                    raise PackError("version id collision with a different expected manifest")
            _validate_version_dir(base_entries, store, vid, expected_hex)
            if vid not in state["versions"]:
                # Interrupted install after atomic rename but before pointer commit.
                state["versions"][vid] = {"family": _FAMILY, "expected_manifest_sha256": expected_hex}
        else:
            stage = staging_root / ("%s-%d" % (vid, os.getpid()))
            if stage.parent != staging_root or stage.exists():
                raise PackError("invalid or occupied private staging path")
            stage.mkdir()
            try:
                for entry in man["files"]:
                    _copy_file(pack_dir.joinpath(*entry["path"].split("/")),
                               stage.joinpath(*entry["path"].split("/")))
                _copy_file(pack_dir / "pack.json", stage / "pack.json")
                expect = _materialize_home(base_home, stage, stage / "home", man, base_entries)
                _write_home_manifest(stage / "home.manifest.json", man, expect)
                _validate_pack_dir(stage, expected_hex, base_entries, allow_home=True)
                _check_home_manifest(man, stage / "home.manifest.json", base_entries)
                _verify_home(stage / "home", expect)
                os.rename(stage, target)
            except Exception:
                _remove_private_tree(stage)
                raise
            state["versions"][vid] = {"family": _FAMILY, "expected_manifest_sha256": expected_hex}
        old = fs["active"]
        if old != vid:
            fs["previous"] = old if old is not None else "bundled"
        fs["active"] = vid
        state["families"][_FAMILY] = fs
        _assert_idle()
        _save_state(store, state)
        _check_active_unlocked(base_home, store, base_entries)
        return vid


def _switch(base_home, store, target=None, use_previous=False):
    base_home = _assert_safe_abs(base_home, "shipped home")
    store = _assert_safe_abs(store, "store")
    _ensure_outside(base_home, store, "store")
    if not store.is_dir():
        raise PackError("store does not exist: %s" % store)
    base_entries = _iter_tree(base_home)
    with _store_lock(store, create=False):
        _assert_idle()
        _clean_staging(store)
        state = _load_state(store)
        fs = _family_state(state, _FAMILY)
        if use_previous:
            target = fs["previous"]
            if target is None:
                raise PackError("no previous version to roll back to")
        if target != "bundled":
            vinfo = (state or {}).get("versions", {}).get(target)
            if not isinstance(vinfo, dict) or vinfo.get("family") != _FAMILY:
                raise PackError("target version not installed: %s" % target)
            _validate_version_dir(base_entries, store, target, vinfo["expected_manifest_sha256"])
        state = state or _empty_state()
        old = fs["active"]
        fs["previous"] = old if old is not None else "bundled"
        fs["active"] = target
        state["families"][_FAMILY] = fs
        _assert_idle()
        _save_state(store, state)
        return _check_active_unlocked(base_home, store, base_entries)


# --------------------------------------------------------------------------- dormant public surface

def split_provider_homes(root):
    """Detect the layout once per package, never per missing DLL or provider."""
    root = Path(root)
    if (root / "share/radiance-ktq").exists():
        return True
    # The KTQ directory may be missing from a damaged extraction. Only trust
    # the catalog beside this executable, never a source checkout's catalog.
    catalog = root / "libexec/brilliance/package.tsv"
    if catalog.is_file():
        with catalog.open(encoding="utf-8-sig") as rows:
            return any(row.get("install_home") == "radiance-ktq"
                       for row in csv.DictReader(rows, delimiter="\t"))
    return False


def shipped_home(root):
    """The shipped KTQ home, including combined legacy packages and build trees."""
    root = Path(root)
    if not (root / "bin/radiance.exe").is_file():
        return root.parent / "build-win/hip/radiance_home"
    return root / ("share/radiance-ktq" if split_provider_homes(root) else "share/radiance")


def default_store(root):
    """The root-relative private store used only when the hard gate is open."""
    return Path(root) / "user" / "ktq-packs"


def effective_homes(root, homes=None, *, ktq=False):
    """Resolve the plugin homes for a launch, called from model_plugins.resolve.

    Gate closed, or unrelated (non-KTQ) model resolution: returns the shipped
    homes unchanged and never reads a store, the environment or stale private
    state. Gate open and KTQ: returns the single verified complete private home
    (or the shipped home when bundled), failing closed on any store or home defect.
    """
    shipped = list(homes) if homes is not None else None
    if not _gate_open() or not ktq:
        return shipped
    base_home = shipped_home(root)
    active = _check_active(base_home, default_store(root))
    return [active] if active.resolve() != base_home.resolve() else shipped


def install(root, pack_dir, expected_manifest_sha256):
    """Dormant pack install; refuses unconditionally while the gate is closed."""
    _require_gate()
    if not isinstance(expected_manifest_sha256, str) or not _SHA_RE.fullmatch(expected_manifest_sha256):
        raise PackError("expected_manifest_sha256 must be a 64-character lowercase hex SHA256")
    return _install(shipped_home(root), default_store(root), pack_dir, expected_manifest_sha256)


def rollback(root):
    """Dormant pack rollback; refuses unconditionally while the gate is closed."""
    _require_gate()
    return _switch(shipped_home(root), default_store(root), use_previous=True)


def reset(root):
    """Dormant reset to bundled plugins; refuses unconditionally while the gate is closed."""
    _require_gate()
    return _switch(shipped_home(root), default_store(root), target="bundled")
