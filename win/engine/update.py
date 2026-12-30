"""Whole-install updates for the bundled management CLI.

The switch and update-state.json are shared with the independent recovery
updater. Only verified whole packages can enter versions/ or be repaired.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import processes, update_feed as feed, update_verify as verify
from .components import INSTALL_STATE as RESERVED, MANAGER, PROVIDER_VERSIONS

ROOT_LINKS = ("bin", "tools", "libexec", "share", "docs")
LAUNCHERS = ("Brilliance Desktop.exe", "Brilliance Server.cmd", "Updater.exe")
DESKTOP = {"brilliancedashboard.exe", "brilliance desktop.exe"}


def _link(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _target(link: Path) -> Path | None:
    if not _link(link):
        return None
    target = os.readlink(link).removeprefix("\\\\?\\").removeprefix("\\??\\")
    return Path(os.path.abspath(link.parent / target))


def _remove_link(path: Path):
    if _link(path):
        if getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_DIRECTORY:
            path.rmdir()
        else:
            path.unlink()


def _junction(path: Path, target: Path):
    import _winapi
    _winapi.CreateJunction(str(target), str(path))


def _remove_tree(path: Path):
    """Remove a private staging tree or a retired version, never following links."""
    if _link(path):
        _remove_link(path)
    elif path.is_dir():
        for child in path.iterdir():
            _remove_tree(child)
        path.rmdir()
    elif path.exists():
        info = path.stat()
        if info.st_nlink == 1 and not info.st_mode & stat.S_IWRITE:
            path.chmod(stat.S_IWRITE)
        path.unlink()


def _files(base: Path, skip=(), links=False):
    stack = [base]
    while stack:
        directory = stack.pop()
        for item in directory.iterdir():
            if directory == base and item.name.lower() in skip:
                continue
            rel = item.relative_to(base).as_posix()
            if _link(item):
                if links:
                    yield rel + "/"
            elif item.is_dir():
                stack.append(item)
            else:
                yield rel


def _require_safe(base: Path, name: str):
    if not verify.safe_path(base, name, allow_missing=True):
        raise RuntimeError(f"refuses an unsafe, linked or hard-linked path: {base / name}")


def _publish(dest: Path, data: bytes, *, replace=False):
    _require_safe(dest.parent, dest.name)
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        if replace:
            path.replace(dest)
        else:
            path.rename(dest)
    finally:
        path.unlink(missing_ok=True)


def _valid_version(name: str) -> bool:
    return (isinstance(name, str) and name == name.strip() and not name.endswith(".")
            and bool(feed.version(name)))


@dataclass(frozen=True)
class Layout:
    kind: str
    package: Path
    root: Path
    manifest: dict | None

    @property
    def user_dir(self):
        return self.root / "user"

    @property
    def version(self):
        return str((self.manifest or {}).get("brilliance") or "")

    @property
    def edition(self):
        return verify.edition(self.manifest or {})

    @property
    def variant(self):
        return str((self.manifest or {}).get("variant") or "")

    @property
    def suffix(self):
        return verify.suffix(self.manifest or {})

    def version_dir(self, version: str):
        if not _valid_version(version):
            raise RuntimeError("invalid version in update-state.json")
        _require_safe(self.root, f"versions/{version}")
        return self.root / "versions" / version

    def problems(self, manifest):
        if manifest is None:
            return ["MANIFEST.json cannot be read"]
        return verify.components_problems(manifest, self.edition, self.variant,
                                          expected_suffix=self.suffix)

    def package_problems(self, directory: Path, version: str, *, hashes=False):
        return verify.package(directory, version, self.edition, self.variant,
                              hashes=hashes, expected_suffix=self.suffix)


def _current(root: Path, name="current"):
    target = _target(root / name)
    if (target and target.parent == root / "versions" and _valid_version(target.name)
            and verify.safe_path(target, "MANIFEST.json", allow_missing=True)):
        man = verify.read_manifest(target)
        if man and target.name == man.get("brilliance"):
            return target
    return None


def layout(root: Path) -> Layout:
    package = root = Path(os.path.abspath(root))
    parent = package.parent
    if package.name.lower() in ("current", "current.old") and (parent / "versions").is_dir():
        root = parent
        package = _current(root, package.name) or package
    elif parent.name.lower() == "versions" and (parent.parent / "update-state.json").exists():
        root = parent.parent
    man = verify.read_manifest(package)
    if package != root:
        kind = "versioned"
    elif man is None:
        kind = "source"
    elif (parent / "install.json").exists() and (parent / "manifest.json").exists():
        kind = "scoop"
    else:
        kind = "flat"
    return Layout(kind, package, root, man)


@dataclass(frozen=True)
class State:
    active: str = ""
    previous: str = ""
    cleanup: str = ""

    def save(self, root: Path):
        data = json.dumps(vars(self), indent=2) + "\n"
        _publish(root / "update-state.json", data.encode(), replace=True)


def _state(root: Path) -> State:
    _require_safe(root, "update-state.json")
    try:
        obj = json.loads((root / "update-state.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return State()
    if not isinstance(obj, dict):
        raise RuntimeError("invalid update-state.json")
    state = State(*(obj.get(key, "") for key in ("active", "previous", "cleanup")))
    for key, value in vars(state).items():
        if value != "" and not _valid_version(value):
            raise RuntimeError(f"invalid {key} version in update-state.json")
    return state


def _installed(info: Layout):
    problems = info.problems(info.manifest)
    if info.kind == "versioned":
        if info.package.parent != info.root / "versions" or info.package.name != info.version:
            problems.append("the package path does not match its installed version")
        active = _state(info.root).active
        target = (info.version_dir(active) if active else
                  _current(info.root) or _current(info.root, "current.old"))
        if target != info.package:
            other = verify.read_manifest(target) if target else None
            if not other or other.get("brilliance") != target.name:
                problems.append("cannot read the active package MANIFEST.json")
            else:
                problems.extend(info.problems(other))
    return problems


def _check_installed(info: Layout):
    problems = _installed(info)
    if problems:
        raise RuntimeError("incompatible component contract in the installed package: "
                           + "; ".join(problems) + "; refused, nothing was changed")


@contextmanager
def _exclusive(root: Path):
    """Deny sharing, including with the standalone recovery updater."""
    import _winapi
    lock = root / ".update.lock"
    _require_safe(root, lock.name)
    try:
        access = _winapi.GENERIC_READ | _winapi.GENERIC_WRITE
        # OPEN_ALWAYS | FILE_FLAG_OPEN_REPARSE_POINT, share mode zero.
        handle = _winapi.CreateFile(str(lock), access, 0, _winapi.NULL, 4, 0x00200000, _winapi.NULL)
    except OSError as exc:
        raise RuntimeError(f"another update or repair of {root} is running; nothing was changed") from exc
    try:
        yield
    finally:
        _winapi.CloseHandle(handle)
        with suppress(OSError):
            lock.unlink()


@contextmanager
def _workspace(root: Path, prefix: str):
    base = root / ".update-tmp"
    _require_safe(root, base.name)
    created = not base.exists()
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=base, prefix=prefix))
    try:
        yield work
    finally:
        _remove_tree(work)
        if created:
            with suppress(OSError):
                base.rmdir()


def _active_services():
    """Include starting/stopping services, even while they have no readable PID."""
    import winreg
    from ctypes import wintypes as w

    class Service(ctypes.Structure):
        _fields_ = [("name", w.LPWSTR), ("display_name", w.LPWSTR),
                    ("status", w.DWORD * 9)]  # SERVICE_STATUS_PROCESS, PID at index 7

    scm = ctypes.WinDLL("advapi32", use_last_error=True)
    scm.OpenSCManagerW.argtypes = [w.LPCWSTR, w.LPCWSTR, w.DWORD]
    scm.OpenSCManagerW.restype = w.HANDLE
    scm.CloseServiceHandle.argtypes = [w.HANDLE]
    scm.EnumServicesStatusExW.argtypes = [
        w.HANDLE, w.DWORD, w.DWORD, w.DWORD, w.LPVOID, w.DWORD,
        w.LPDWORD, w.LPDWORD, w.LPDWORD, w.LPCWSTR]
    handle = scm.OpenSCManagerW(None, None, 4)  # SC_MANAGER_ENUMERATE_SERVICE
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        buf = ctypes.create_string_buffer(256 * 1024)
        resume, needed, count = w.DWORD(), w.DWORD(), w.DWORD()
        while True:
            ok = scm.EnumServicesStatusExW(
                handle, 0, 0x30, 1, buf, len(buf), ctypes.byref(needed),
                ctypes.byref(count), ctypes.byref(resume), None)  # WIN32, ACTIVE
            if not ok and (ctypes.get_last_error() != 234 or not count.value):
                raise ctypes.WinError(ctypes.get_last_error())
            for svc in (Service * count.value).from_buffer(buf):
                key = "SYSTEM\\CurrentControlSet\\Services\\" + svc.name
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as reg:
                        raw, _ = winreg.QueryValueEx(reg, "ImagePath")
                except (FileNotFoundError, PermissionError):
                    # Protected services still appear in the process snapshot.
                    continue
                image = re.match(r'^\s*"?([^"]*?radiance\.exe)(?="|\s|$)', raw, re.I)
                if image:
                    yield svc.status[7], "the service " + svc.name, Path(os.path.expandvars(image[1]))
            if ok:
                break
    finally:
        scm.CloseServiceHandle(handle)


def _running():
    fixture = os.getenv("BRILLIANCE_UPDATE_TEST_PROCS")
    if fixture and not feed.elevated():
        for item in fixture.split(";"):
            if item and item.lower() != "none":
                pid, _, path = item.partition("|")
                yield pid, "radiance.exe", Path(path) if path and path != "?" else None
        return
    services = {}
    for pid, name, path in _active_services():
        services[pid] = path
        yield pid, name, path
    for pid, _, name in processes.snapshot():
        if name.lower() == "radiance.exe" or name.lower() in DESKTOP:
            yield pid, name, processes.image_path(pid) or services.get(pid)


def _servers(root: Path):
    busy, unknown = [], []
    roots = (root, root.resolve())
    for pid, name, path in _running():
        if not path or not path.is_absolute():
            unknown.append(f"pid {pid}")
        elif any(p.is_relative_to(r) for p in (path, path.resolve()) for r in roots):
            busy.append((name, pid, path))
    return busy, unknown


def _no_server(root: Path, action="-Update"):
    busy, unknown = _servers(root)
    if busy:
        desktop = any(name.lower() in DESKTOP for name, _, _ in busy)
        what = "Brilliance Desktop" if desktop else "a Brilliance server"
        details = "; ".join(f"{name} (pid {pid}, {path})" for name, pid, path in busy)
        how = "Quit it" if desktop else "Stop it"
        raise RuntimeError(f"{what} from this install is running: {details}. {how} first, "
                           f"then run {action} again. Nothing was changed, and nothing is ever ended for you.")
    if unknown:
        raise RuntimeError(f"A server or Desktop is running ({', '.join(unknown)}) and its path cannot be read, "
                           f"so it may be from this install. Stop it, or run {action} elevated. Nothing was changed.")


def _expand(archive: Path, dest: Path):
    dest.mkdir()
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            raw = entry.orig_filename.replace("\\", "/")
            name = raw.removesuffix("/")
            if (not verify.relative(name) or stat.S_ISLNK(entry.external_attr >> 16)
                    or entry.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise RuntimeError(f"the ZIP has an entry outside its folder or unsafe ({raw}); refused")
            _require_safe(dest, name)
            path = dest / name
            if raw.endswith("/"):
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)


def _check_release(man: dict, asset: str, build: str, version: str, installed: dict,
                   *, repair: bool, migration: bool):
    """Apply the checks specific to this transaction after validating the ZIP."""
    before, after = installed.get("components"), man.get("components")
    # Verification also serves rollback. A new release must use the current
    # tuple, while an exact repair must keep the installed one even when the
    # two reviewed layouts have identical file lists.
    old_split = isinstance(before, dict) and before.get("schema") == 2
    new_split = isinstance(after, dict) and after.get("schema") == 2
    if repair and (old_split or new_split):
        if not (old_split and new_split and before.get("provider_versions") == after.get("provider_versions")):
            yield "the release provider versions disagree with the installed build"
    elif new_split and after.get("provider_versions") != PROVIDER_VERSIONS:
        yield "an update requires current provider versions"
    if migration:
        if man.get("edition") != "full" or "upi" not in man or not verify.product_field(man):
            yield "stable Full migration requires Full with upi and all four products"
        commit = man.get("source_commit")
        if (man.get("brilliance") != version or man.get("package") != asset[:-4]
                or man.get("source_dirty") is not False or not isinstance(commit, str)
                or not re.fullmatch("[0-9a-f]{40}", commit) or not commit.startswith(build)):
            yield "stable Full migration requires a clean source snapshot matching the release asset"
    if not repair:
        for field in ("upi", "components"):
            if field in installed and field not in man:
                yield f"missing {field} contract"
        # Legacy readers also serve rollback. A forward update must retain
        # the active installation's provider and product ownership checks.
        if isinstance(before, dict) and isinstance(after, dict):
            if before.get("schema") == 2 and after.get("schema") == 1:
                yield "cannot downgrade components schema"
            for key in ("providers", "products"):
                if key in before and key not in after:
                    yield f"missing components.{key} contract"
        files = man.get("files")
        if (verify.product_field(installed) and MANAGER in installed.get("files", {})
                and MANAGER not in (files or {})):
            yield "missing Server product manager"
        if ("components" not in man and isinstance(files, dict)
                and any(verify.RETIRED_PATH.search(p.replace("\\", "/")) for p in files)):
            yield "retired provider files"
        return
    if not installed["source_commit"].lower().startswith(build.lower()):
        yield "the release asset is not the installed source commit"
    for key in ("brilliance", "source_commit", "source_dirty", "files"):
        if key == "source_dirty":
            same = (man.get(key) is True) == (installed.get(key) is True)
        else:
            same = man.get(key) == installed.get(key)
        if not same:
            label = {"brilliance": "version", "files": "file manifest"}.get(key, key)
            yield f"the release {label} disagrees with the installed one"


def _fetch(info: Layout, selected, work: Path, installed: dict, *, repair=False, migration=False):
    asset = selected.zip
    name = asset["name"]
    version = selected.version.text
    match = feed.asset_pattern(version, info.suffix).fullmatch(name)
    if not match or not verify.relative(name) or not _valid_version(version):
        raise RuntimeError("the release asset does not identify its source build")
    archive = work / name
    checksum = work / (name + ".sha256")
    feed.get(selected.sha["browser_download_url"], checksum, 30)
    line = checksum.read_text(encoding="utf-8-sig").strip()
    sha = re.fullmatch(r"([0-9a-fA-F]{64})(?:\s+\*?(\S+))?", line)
    if not sha:
        raise RuntimeError(f"{checksum.name} holds no SHA-256; refused")
    want = sha[1].lower()
    if sha[2] and sha[2] != name:
        raise RuntimeError(f"{checksum.name} names another file ({sha[2]}); refused")
    digest = asset.get("digest")
    if migration and digest != "sha256:" + want:
        raise RuntimeError("stable Full migration requires a matching GitHub SHA-256 asset digest")
    print(f"update: downloading {name}")
    feed.get(asset["browser_download_url"], archive, 60)
    got = verify.sha(archive)
    if got != want:
        raise RuntimeError(f"the download's SHA-256 is {got}, and the release's .sha256 says {want}; "
                           "refused, nothing was changed")
    if isinstance(digest, str) and re.fullmatch("sha256:[0-9a-f]{64}", digest, re.I):
        if digest.lower() != "sha256:" + got:
            raise RuntimeError(f"the download's SHA-256 is {got}, and GitHub's digest for the asset "
                               f"is {digest}; refused, nothing was changed")
    elif feed.elevated():
        raise RuntimeError("elevated updates require GitHub's SHA-256 asset digest; refused, nothing was changed")
    print(f"update: SHA-256 checked ({got})")
    dest = work / ("pkg-" + version)
    _expand(archive, dest)
    archive.unlink()
    bad = info.package_problems(dest, version, hashes=True)
    man = verify.read_manifest(dest)
    if man is None:
        bad.append("MANIFEST.json cannot be read")
    else:
        if not info.variant and "edition" not in man:
            bad.append("the downloaded package must declare its edition")
        bad.extend(_check_release(man, name, match[1], version, installed, repair=repair, migration=migration))
    if bad:
        raise RuntimeError("the package does not hold together (" + "; ".join(bad)
                           + "); refused, nothing was changed")
    print("update: unpacked and checked against its MANIFEST.json")
    return dest


def _switch(info: Layout, version: str):
    target = info.version_dir(version)
    if not verify.safe_path(target, "serve.ps1") or not (target / "serve.ps1").is_file():
        raise RuntimeError(f"{target} holds no package")
    current, new, old = (info.root / p for p in ("current", "current.new", "current.old"))
    for path in (current, old, new):
        if not _link(path) and path.exists():
            raise RuntimeError(f"{path} is a real file or folder; move it away and run again")
    _remove_link(new)
    _junction(new, target)
    if _link(current):
        _remove_link(old)
        current.rename(old)
    new.rename(current)
    _remove_link(old)


def _root_links(info: Layout):
    root = info.root
    current = root / "current"
    package = _current(root)
    if not package:
        raise RuntimeError(r"the current link points outside versions\<version>")
    for name in LAUNCHERS:
        if info.edition == "server" and name == "Brilliance Desktop.exe":
            continue
        # Existing front doors can be in use. All follow the active version.
        dest = root / name
        if not os.path.lexists(dest) and verify.safe_path(package, name) and (package / name).is_file():
            _publish(dest, (package / name).read_bytes())
    for name in ROOT_LINKS:
        path = root / name
        target = current / name
        if not (package / name).is_dir():
            if name == "docs" and _target(path) == target:
                _remove_link(path)
            continue
        _require_safe(package, name)
        if _link(path) and name != "docs" and _target(path) != target:
            _remove_link(path)
        if not os.path.lexists(path):
            _junction(path, target)
    readme = root / "README.txt"
    if (package / readme.name).is_file() and not os.path.lexists(readme):
        lines = ["Brilliance runs local AI models on Windows 11 x64 with the AMD Radeon driver."]
        if info.edition == "full":
            lines.append("Double-click Brilliance Desktop.exe for the desktop sandbox.")
        lines.extend([
            'For the production API, run "Brilliance Server.cmd" <profile> in Command Prompt.',
            r"Open current\README.txt and current\docs\ for the active quick start and guides. "
            r"Older versions keep PREVIEW.md directly in current\.",
            r"Keep the full active folder path within 146 characters, including \versions\<version>.",
        ])
        _publish(readme, ("\r\n".join(lines) + "\r\n").encode())


# Preserve the public legacy entry point on first conversion. The Python
# transaction never launches this script, including on interrupted switches.
_FORWARDER = rb"""#Requires -Version 5.1
$t = Join-Path $PSScriptRoot 'current\serve.ps1'
if (-not (Test-Path -LiteralPath $t)) { $t = Join-Path $PSScriptRoot 'current.old\serve.ps1' }
if (-not (Test-Path -LiteralPath $t)) {
  throw "no current\serve.ps1 in $PSScriptRoot; run versions\<version>\serve.ps1 -Update to repair the switch"
}
& $t @args
exit $LASTEXITCODE
"""


def _prune(info: Layout, keep):
    _require_safe(info.root, "versions")
    python = Path(sys.executable).resolve()
    for path in (info.root / "versions").iterdir():
        if path.name in keep or not _valid_version(path.name):
            continue
        if python.is_relative_to(path):
            # A direct invocation from an inactive version can keep it mapped.
            print(f"update: deferred removal of {path} while its Python is running")
        elif _link(path) or path.is_dir():
            _remove_tree(path)
            print(f"update: removed versions\\{path.name} (only the active and the previous version are kept)")


def _remove_empty(directory: Path):
    for child in directory.iterdir():
        if not _link(child) and child.is_dir():
            _remove_empty(child)
    if not any(directory.iterdir()):
        directory.rmdir()


def _unused(path: Path):
    number = 2
    candidate = path
    while os.path.lexists(candidate):
        candidate = path.with_name(f"{path.name}-{number}")
        number += 1
    return candidate


def _cleanup(info: Layout, state: State):
    """Finish a flat migration. Only remove unmodified copies in the old root."""
    root = info.root
    previous = info.version_dir(state.cleanup)
    man = verify.read_manifest(previous)
    bad = info.problems(man)
    if bad or man.get("brilliance") != state.cleanup or not isinstance(man.get("files"), dict):
        raise RuntimeError(f"cannot clean up {previous} ({'; '.join(bad) or 'wrong version'})")
    # If interrupted between persisting state and writing the legacy entry
    # point, only replace the exact copy saved before the switch.
    launcher = root / "serve.ps1"
    if (verify.safe_path(root, launcher.name) and verify.safe_path(previous, launcher.name)
            and verify.sha(launcher) == verify.sha(previous / launcher.name)):
        _publish(launcher, _FORWARDER, replace=True)
    # The first transaction can be running from the flat interpreter. Keep its
    # standard library intact until a subsequent invocation from versions/.
    deferred = Path(sys.executable).resolve().is_relative_to(root / "runtime/python")
    skip = RESERVED | {"serve.ps1", *(s.lower() for s in LAUNCHERS)}
    for rel, want in man["files"].items():
        name = rel.replace("\\", "/").lower()
        if name.partition("/")[0] in skip or (deferred and name.startswith("runtime/python/")):
            continue
        if verify.safe_path(root, rel) and (root / rel).is_file() and verify.sha(root / rel) == want:
            (root / rel).unlink()
    old_manifest = root / "MANIFEST.json"
    if (verify.safe_path(root, old_manifest.name) and old_manifest.is_file()
            and verify.sha(old_manifest) == verify.sha(previous / old_manifest.name)):
        old_manifest.unlink()
    profiles = root / "profiles"
    if verify.safe_path(root, "profiles") and profiles.is_dir():
        for profile in profiles.iterdir():
            dest = info.user_dir / "profiles" / profile.name
            if (verify.safe_path(profiles, profile.name) and profile.is_file()
                    and verify.safe_path(dest.parent, dest.name) and dest.is_file()
                    and verify.sha(profile) == verify.sha(dest)):
                profile.unlink()
    for name in (*ROOT_LINKS, "profiles"):
        if name == "docs" and not any(p.lower().startswith("docs/") for p in man["files"]):
            continue
        path = root / name
        if not _link(path) and path.is_dir():
            _remove_empty(path)
            if path.exists():
                kept = _unused(root / (name + ".yours"))
                path.rename(kept)
                print(f"update: kept {kept.name}\\: {name}\\ held files of yours (not the package's)")
    _root_links(info)
    if deferred:
        print("update: the next update will finish cleaning up the original Python runtime")
    else:
        State(state.active, state.previous).save(root)


def _recover(info: Layout, state: State):
    root = info.root
    current = root / "current"
    if state.active and _target(current) != info.version_dir(state.active):
        print(f"update: an earlier -Update stopped part way; current is put back to {state.active}")
        _switch(info, state.active)
    elif not _link(current) and _current(root, "current.old"):
        (root / "current.old").rename(current)
    if not _current(root):
        raise RuntimeError("cannot recover the active version")
    for name in ("current.new", "current.old"):
        _remove_link(root / name)
    if state.cleanup:
        print(f"update: finishing the first update's clean-up of {root}")
        _cleanup(info, state)
    else:
        _root_links(info)


def _profile(info: Layout, source: Path, edited: bool):
    dest = info.user_dir / "profiles" / source.name
    _require_safe(dest.parent, dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and verify.sha(dest) != verify.sha(source):
        dest = _unused(dest.with_name(f"{dest.stem}.from-{info.version}{dest.suffix}"))
    if not dest.exists():
        _publish(dest, source.read_bytes())
    note = " (edited; it is used instead of the packaged one of that name)" if edited else ""
    print(f"update: your profile profiles\\{source.name} -> user\\profiles\\{dest.name}{note}")


def _migrate(info: Layout, staged: Path, version: str):
    root, old = info.root, info.version
    if not info.manifest.get("files"):
        raise RuntimeError("cannot copy this installation for rollback without a file manifest")
    for name in ("current", "current.new", "current.old"):
        if not _link(root / name) and (root / name).exists():
            raise RuntimeError(f"{root / name} is a real file or folder; move it away and run again")
    _require_safe(root, "versions")
    _require_safe(root, "update-state.json")
    print("update: first update of this folder: it becomes the install root (versions\\, current, user\\)")
    files = {rel.replace("\\", "/").lower(): (rel, expected)
             for rel, expected in info.manifest["files"].items()}
    changed, added = set(), []
    for rel in _files(root, RESERVED | {"manifest.json"}, links=True):
        key = rel.lower()
        if key not in files:
            added.append(rel)
        elif not verify.safe_path(root, rel) or verify.sha(root / rel) != files[key][1]:
            changed.add(key)
    old_copy = staged.parent / ("pkg-" + old)
    old_copy.mkdir()
    print(f"update: copying this version ({old}) to versions\\{old}, for -Rollback")
    for key, (rel, expected) in files.items():
        if key.partition("/")[0] in RESERVED or key == "manifest.json":
            raise RuntimeError(f"unsafe managed path: {rel}")
        _require_safe(root, rel)
        source = root / rel
        if source.is_file():
            dest = old_copy / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            if key not in changed and verify.sha(dest) != expected:
                raise RuntimeError(f"the copy of {rel} does not match MANIFEST.json; nothing was switched")
    shutil.copyfile(root / "MANIFEST.json", old_copy / "MANIFEST.json")
    for rel in added + [files[key][0] for key in sorted(changed)]:
        if re.fullmatch(r"profiles[/\\][^/\\]+\.ya?ml", rel, re.I):
            _require_safe(root, rel)
            _profile(info, root / rel, rel.replace("\\", "/").lower() in changed)
    if "serve.ps1" in changed:
        saved = _unused(root / "serve.ps1.yours")
        _publish(saved, (root / "serve.ps1").read_bytes())
        print(f"update: your edited serve.ps1 is kept as {saved.name}")
    _no_server(root)
    (root / "versions").mkdir(exist_ok=True)
    for name, package in ((old, old_copy), (version, staged)):
        dest = info.version_dir(name)
        _remove_tree(dest)
        package.rename(dest)
    _switch(info, version)
    state = State(version, old, old)
    state.save(root)
    _publish(root / "serve.ps1", _FORWARDER, replace=True)
    print(f"update: switched to {version}")
    _cleanup(info, state)
    others = [rel for rel in added if not re.fullmatch(r"profiles/[^/]+\.ya?ml", rel, re.I)]
    if others:
        print("update: left where they are (yours): " + ", ".join(others[:10]) + (", ..." if len(others) > 10 else ""))


def _rollback_summary(info: Layout):
    result = dict(available=False, valid=False, version="", package="", reason="")
    if info.kind != "versioned":
        result["reason"] = "no whole-install rollback in this layout"
        return result
    prev = _state(info.root).previous
    result["version"] = prev
    if not prev:
        result["reason"] = "no previous version in update-state.json"
        return result
    directory = info.root / "versions" / prev
    result["package"] = str(directory)
    if not verify.safe_path(directory, "MANIFEST.json"):
        result["reason"] = "the previous version folder is missing or linked"
        return result
    bad = [msg for msg in info.package_problems(directory, prev)
           if not msg.startswith("no libexec\\brilliance\\")]
    if bad:
        result["reason"] = "the previous version does not hold together: " + "; ".join(bad)
    else:
        result.update(available=True, valid=True)
    return result


def _rollback(info: Layout, active: str, preview: bool):
    if info.kind != "versioned":
        raise RuntimeError("nothing to roll back to: this folder has not been updated yet")
    summary = _rollback_summary(info)
    prev = summary["version"]
    if not summary["valid"]:
        if not prev:
            raise RuntimeError("there is no previous version in versions\\ to switch back to")
        raise RuntimeError(f"versions\\{prev} does not hold together ({summary['reason']}); not switched")
    if preview:
        print(f"update: -WhatIf: would switch back to {prev}; nothing was changed")
        return
    _no_server(info.root)
    _switch(info, prev)
    State(prev, active).save(info.root)
    _root_links(info)
    print(f"update: switched back to {prev}; -Update -Rollback again returns to {active}")


def _candidate(info: Layout, current, pre: bool, migration: bool):
    releases = feed.releases(15)
    selected = feed.select(releases, pre, info.suffix, migration)
    if selected and feed.compare(selected.version, current) > 0:
        return selected
    if migration:
        raise RuntimeError("no newer stable Full package is available for migration")
    other_suffix = {"-server": "-full", "-full": "-server", "-server-cpu": "-cpu", "-cpu": "-server-cpu"}
    if info.suffix in other_suffix:
        other = feed.select(releases, pre, other_suffix[info.suffix])
        if other and feed.compare(other.version, current) > 0:
            edition = info.edition.title()
            raise RuntimeError(f"release {other.version.text} has no matching {edition} package "
                               f"(-win64{info.suffix}.zip). This install stays on {edition}.")
    what = "stable and pre-release" if pre else "stable"
    newest = f"; the newest is {selected.version.text}" if selected else ""
    print(f"update: Brilliance {current.text} is up to date ({what} releases{newest})")
    return None


def _update(info: Layout, flags: set[str], channel: str):
    if info.kind == "source":
        raise RuntimeError(r"this is a source checkout, not a package: update it with git and win\build.ps1")
    if info.kind == "scoop":
        raise RuntimeError('Scoop installed this copy: update it with "scoop update brilliance"')
    if not _valid_version(info.version):
        raise RuntimeError(f"this package's MANIFEST.json gives no release version ('{info.version}')")
    _check_installed(info)
    root = info.root
    preview = "-whatif" in flags
    migration = "-stablefullmigration" in flags
    if (os.getenv("BRILLIANCE_UPDATE_API") or os.getenv("BRILLIANCE_UPDATE_TEST_PROCS")) and feed.elevated():
        print("update: elevated: BRILLIANCE_UPDATE_API and BRILLIANCE_UPDATE_TEST_PROCS "
              f"are for tests and ignored here; releases come from {feed.API}")
    if preview:
        if any(_servers(root)):
            print("update: -WhatIf: a Brilliance server or Desktop that may be from this install is running; "
                  "a real -Update would refuse until it stops")
    else:
        _no_server(root)
    with nullcontext() if preview else _exclusive(root):
        if channel and not preview:
            _require_safe(root, "user/settings.json")
            feed.set_channel(info, channel)
            print(f"update: channel {channel} saved in {info.user_dir / 'settings.json'}")
        active = info.version
        if info.kind == "versioned":
            state = _state(root)
            if not preview:
                _recover(info, state)
            active = state.active or (_current(root) or info.package).name
        if "-rollback" in flags:
            _rollback(info, active, preview)
            return
        current = feed.installed_version(active)
        pre = not migration and ("-prerelease" in flags or (channel or feed.channel(info)) == "prerelease")
        selected = _candidate(info, current, pre, migration)
        if not selected:
            return
        version = selected.version.text
        asset = selected.zip["name"]
        size = int(selected.zip.get("size") or 0)
        label = " (pre-release)" if selected.pre else ""
        print(f"update: Brilliance {current.text} -> {version}{label}, {selected.release.get('html_url', '')}")
        print(f"update: package {asset}, {size / 2**20:.1f} MiB")
        if preview:
            print("update: -WhatIf: nothing was downloaded or changed. -Update would:")
            print(f"     download it and {asset}.sha256, and refuse on a mismatch")
            print(f"     unpack it to {root}\\versions\\{version} and check every file against its MANIFEST.json")
            if info.kind == "flat":
                print(f"     (first update) copy this version to versions\\{active}, your profiles to user\\profiles, "
                      "then update the launchers and remove unchanged files from the old layout")
            print(f"     switch current to versions\\{version}; keep versions\\{active} for -Rollback")
            return
        if not selected.sha:
            raise RuntimeError(f"the release {version} publishes no {asset}.sha256, "
                               "so the package cannot be checked; refused")
        free = shutil.disk_usage(root).free
        need = size * 4 + 256 * 2**20
        if size < 0 or free < need:
            raise RuntimeError(f"the drive of {root} has {free / 2**30:.1f} GiB free; "
                               f"the update needs about {need / 2**30:.1f} GiB")
        installed = info.manifest if active == info.version else verify.read_manifest(info.version_dir(active))
        if not installed:
            raise RuntimeError("cannot read the active package MANIFEST.json")
        with _workspace(root, "update-") as work:
            staged = _fetch(info, selected, work, installed, migration=migration)
            _no_server(root)
            if info.kind == "flat":
                _migrate(info, staged, version)
            else:
                destination = info.version_dir(version)
                if destination == info.version_dir(active):
                    raise RuntimeError(f"{version} is already active")
                _remove_tree(destination)
                staged.rename(destination)
                _switch(info, version)
                State(version, active).save(root)
                _root_links(info)
                print(f"update: switched to {version}")
            _prune(info, {version, active})
        print(f"update: Brilliance {version} is active. -Update -Rollback returns to {active}.")


def _summary(info: Layout):
    problems = _installed(info)
    man = info.manifest or {}
    block = man.get("components")
    fields = ("schema", "individual_updates", "engine_api", "catalog_schema", "abi",
              "providers", "provider_versions")
    component = dict.fromkeys(fields)
    component.update(status="legacy" if man else "missing", compatible=not problems,
                     items={}, problems=problems.copy())
    if block is not None:
        component["status"] = "contract"
    if isinstance(block, dict):
        component.update({key: block.get(key) for key in fields})
        if isinstance(block.get("items"), dict):
            for key, item in block["items"].items():
                item = item if isinstance(item, dict) else {}
                entry = {k: item.get(k) for k in ("version", "requires", "compatibility", "content")}
                entry["paths"] = len(item["paths"]) if isinstance(item.get("paths"), list) else 0
                component["items"][key] = entry
    result = dict(root=str(info.root), package=str(info.package), layout=info.kind, version=info.version,
                  edition=info.edition, variant=info.variant, components=component, problems=problems,
                  managed=len(man["files"]) if isinstance(man.get("files"), dict) else 0)
    if verify.product_field(man):
        result["products"] = block[verify.product_field(man)]
    if not verify.safe_path(info.package, "MANIFEST.json", allow_missing=True):
        problems.append("the active package path or an ancestor is linked or unsafe")
    return result


def _inspect(info: Layout):
    result = _summary(info)
    busy, unknown = _servers(info.root)
    current = _target(info.root / "current")
    result.update(source_commit=(info.manifest or {}).get("source_commit", ""),
                  channel=feed.channel(info), rollback=_rollback_summary(info),
                  servers=dict(busy=[f"{name} (pid {pid})" for name, pid, _ in busy], unknown=unknown),
                  current_link=str(current or ""))
    if info.kind == "versioned" and current and not _current(info.root):
        result["problems"].append(r"the current link points outside versions\<version>")
    result["ok"] = not result["problems"]
    return result


def _verify(info: Layout):
    result = _summary(info)
    result.update(status="failed", ok=False, verified=0, missing=[], corrupt=[], unsafe=[], links=[], unmanaged=0)
    if info.manifest is None:
        result["components"] = None
        return result
    files = info.manifest.get("files")
    problems = result["problems"]
    if not isinstance(files, dict):
        problems.append("MANIFEST.json has no files object")
        return result
    problems.extend(verify.runtime_tree_problems(info.package, info.manifest))
    listed = {"manifest.json", "update-state.json"}
    for rel, want in files.items():
        listed.add(rel.replace("\\", "/").lower())
        if not verify.relative(rel):
            result["unsafe"].append(rel)
            problems.append(f"unsafe manifest path: {rel}")
        elif not verify.safe_path(info.package, rel, allow_missing=True):
            result["links"].append(rel)
            problems.append(f"unsafe or linked managed path: {rel}")
        elif not (info.package / rel).is_file():
            result["missing"].append(rel)
            problems.append(f"missing: {rel}")
        elif (got := verify.sha(info.package / rel)) != want:
            result["corrupt"].append(dict(path=rel, expected=want, actual=got))
            problems.append(f"corrupt: {rel}")
        else:
            result["verified"] += 1
    result["unmanaged"] = sum(p.lower() not in listed for p in _files(info.package, {"user"}))
    if not problems:
        result.update(ok=True, status="ok")
    return result


def _replace(source: Path, dest: Path, backup: Path | None):
    """ReplaceFileW preserves the destination's security descriptor and saves its old contents."""
    from ctypes import wintypes as w

    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace.argtypes = [w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, w.DWORD, w.LPVOID, w.LPVOID]
    replace.restype = w.BOOL
    if not replace(str(dest), str(source), str(backup) if backup else None, 0, None, None):
        raise ctypes.WinError(ctypes.get_last_error())


def _restore(info: Layout, staged: Path, asset: str):
    files = info.manifest["files"]
    need = []
    for name, expected in files.items():
        source = staged / name
        if not verify.safe_path(staged, name) or verify.sha(source) != expected:
            raise RuntimeError(f"-Repair refused: the release package does not match the installed file {name}")
        _require_safe(info.package, name)
        dest = info.package / name
        existed = dest.exists()
        if existed and verify.sha(dest) == expected:
            continue
        need.append((name, existed))
    if not need:
        print(f"update: repair checked {len(files)} managed files; all intact")
        return
    _no_server(info.root, "-Repair")
    _require_safe(info.root, "user/repair-backup")
    parent = info.user_dir / "repair-backup"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    backup = _unused(parent / f"{info.version}-{stamp}")
    backup.mkdir()
    undo = []
    try:
        for name, existed in need:
            _require_safe(info.package, name)
            dest = info.package / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if existed:
                original = backup / name
                original.parent.mkdir(parents=True, exist_ok=True)
                _replace(staged / name, dest, original)
            else:
                (staged / name).rename(dest)
            undo.append((name, existed))
        for name, _ in need:
            if verify.sha(info.package / name) != files[name]:
                raise RuntimeError(f"-Repair check failed for {name} after replacement")
    except BaseException as exc:
        failed = False
        for name, existed in reversed(undo):
            dest = info.package / name
            try:
                _require_safe(info.package, name)
                if existed:
                    _require_safe(backup, name)
                    _replace(backup / name, dest, None)
                else:
                    dest.unlink(missing_ok=True)
            except (OSError, RuntimeError):
                failed = True
        # Some ReplaceFileW failure modes leave the original in the backup
        # even though the call reported failure. Never discard the sole copy.
        if failed or any(_files(backup, links=True)):
            raise RuntimeError(f"{exc}; undo incomplete, backups were kept in {backup}") from exc
        _remove_tree(backup)
        raise
    print(f"update: repair restored {len(need)} of {len(files)} managed files from {asset}")
    changed = sum(existed for _, existed in need)
    if changed:
        print(f"update: repair backed up {changed} changed file(s) to {backup}")
    else:
        backup.rmdir()


def _repair(info: Layout):
    if info.kind not in ("flat", "versioned") or info.manifest is None:
        raise RuntimeError(f"-Repair needs an installed flat or versioned package (this is {info.kind})")
    _check_installed(info)
    files = info.manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("-Repair needs an installed MANIFEST.json with a file manifest; refused, nothing was changed")
    commit = info.manifest.get("source_commit")
    if not _valid_version(info.version) or not isinstance(commit, str) or not re.fullmatch("[0-9a-fA-F]{40}", commit):
        raise RuntimeError("-Repair needs a release version and 40-hex source_commit in MANIFEST.json; "
                           "refused, nothing was changed")
    for name, digest in files.items():
        key = name.replace("\\", "/").lower()
        if (not verify.relative(name) or not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest)
                or key.partition("/")[0] in RESERVED or key == "manifest.json"):
            raise RuntimeError(f"-Repair refuses an invalid manifest entry: {name}; nothing was changed")
        if not verify.safe_path(info.package, name, allow_missing=True):
            raise RuntimeError(f"-Repair refuses an unsafe, linked or hard-linked managed path: {name}; nothing was changed")
    _no_server(info.root, "-Repair")
    with _exclusive(info.root):
        exact = [r for r in feed.releases(15)
                 if (v := feed.version(r.get("tag_name"))) and v.text == info.version]
        selected = feed.select(exact, feed.channel(info) == "prerelease", info.suffix)
        if not selected or not selected.sha:
            raise RuntimeError(f"-Repair could not find the exact installed release {info.version} ({commit}) "
                               "with its .sha256 on the official feed; refused, nothing was changed")
        with _workspace(info.root, "repair-") as work:
            staged = _fetch(info, selected, work, info.manifest, repair=True)
            _restore(info, staged, selected.zip["name"])


_EXCLUSIVE = {"-inspect", "-verify", "-repair"}
_NOTICE = {"-notice", "-startrefresh", "-waitrefresh", "-refresh"}
_OPTIONS = _EXCLUSIVE | _NOTICE | {"-rollback", "-prerelease", "-channel", "-whatif", "-stablefullmigration"}


def _options(argv: list[str]):
    flags = set()
    channel = ""
    args = iter(argv)
    for arg in args:
        key = arg.lower()
        if key not in _OPTIONS or key in flags:
            raise ValueError("unknown or duplicate update option")
        flags.add(key)
        if key == "-channel":
            channel = next(args, "").lower()
            if channel not in ("stable", "prerelease"):
                raise ValueError("-Channel takes stable or prerelease")
    if flags & _EXCLUSIVE and len(flags) > 1:
        raise ValueError("-Inspect, -Verify and -Repair are mutually exclusive and take no other switches")
    if "-stablefullmigration" in flags and len(flags) > 1:
        raise ValueError("-StableFullMigration takes no other switches")
    if flags & _NOTICE and (flags - _NOTICE or flags == {"-waitrefresh"}):
        raise ValueError("notice and refresh options cannot request an update")
    return flags, channel


def _json(result):
    print(json.dumps(result, separators=(",", ":")))
    return 0 if result["ok"] else 1


def main(root: Path, argv: list[str]) -> int:
    """Run the native Updater argument list. An empty list means a whole-package update."""
    flags = set()
    try:
        flags, channel = _options(argv)
        info = layout(root)
        if flags & _NOTICE:
            if info.manifest and not verify.identity(info.manifest, info.edition, info.variant, info.suffix):
                if "-refresh" in flags:
                    feed.refresh(info.suffix)
                else:
                    feed.notice(info, info.suffix, "-notice" in flags, "-startrefresh" in flags,
                                "-waitrefresh" in flags)
            return 0
        if "-stablefullmigration" in flags and (
                info.edition != "full" or info.variant or info.suffix != "-full"):
            raise ValueError("-StableFullMigration requires a Full installation without a variant")
        if "-inspect" in flags:
            return _json(_inspect(info))
        if "-verify" in flags:
            return _json(_verify(info))
        if "-repair" in flags:
            _repair(info)
        else:
            _update(info, flags, channel)
        return 0
    except Exception as exc:
        if flags & _NOTICE:
            return 0  # Optional notices must not interrupt startup.
        if flags & _EXCLUSIVE:
            return _json(dict(ok=False, status="failed", error=str(exc), problems=[str(exc)]))
        print(f"update: {exc}")
        return 1
