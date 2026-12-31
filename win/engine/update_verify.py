"""Read-only package validation for whole-install updates and rollback.

Use the running updater's component policy. Never import code from the package
being checked. Callers supply the physical package directory, outside current.
"""

import hashlib
import json
import os
import re
import stat
from pathlib import Path

from . import components
from .update_feed import version as parse_version


RETIRED_PATH = re.compile(components.RETIRED_PATH, re.I)
_INVALID = re.compile(r'[\x00-\x1f<>:"|?*\ud800-\udfff]')
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)


def relative(rel: str) -> bool:
    """Check Windows names before pathlib can discard separators or dot segments."""
    if not isinstance(rel, str) or not rel or _INVALID.search(rel):
        return False
    for part in rel.replace("\\", "/").split("/"):
        if not part or part.endswith((" ", ".")) or _DEVICE.fullmatch(part.partition(".")[0].rstrip(" ")):
            return False
    return True


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0)
                                             & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def safe_path(base: Path, rel: str, allow_missing: bool = False) -> bool:
    """Reject linked ancestors, reparse points, special files and hard links.

    A missing suffix is safe for repair only after every existing parent has
    been checked. lstat failures other than absence must never allow a write.
    """
    if not relative(rel):
        return False
    try:
        path = Path(base).absolute() / rel.replace("\\", "/")
        for parent in reversed(path.parents):
            info = parent.lstat()
            if _linked(info) or not stat.S_ISDIR(info.st_mode):
                return False
        info = path.lstat()
        return not _linked(info) and (stat.S_ISDIR(info.st_mode) or
                                      (stat.S_ISREG(info.st_mode) and info.st_nlink == 1))
    except FileNotFoundError:
        return allow_missing
    except (OSError, ValueError):
        return False


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    seen = set()
    for key, value in pairs:
        folded = key.casefold()
        if folded in seen:
            raise ValueError(f"duplicate MANIFEST.json key {key!r}")
        seen.add(folded)
        result[key] = value
    return result


def read_manifest(directory: Path) -> dict | None:
    if not safe_path(directory, "MANIFEST.json"):
        return None
    try:
        with (directory / "MANIFEST.json").open(encoding="utf-8-sig") as source:
            man = json.load(source, object_pairs_hook=_unique_object)
        return man if isinstance(man, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def _wrong_case(obj, keys):
    return any(k not in keys and k.casefold() in keys for k in obj)


def edition(man: dict) -> str:
    if not isinstance(man, dict) or _wrong_case(man, {"edition"}):
        return ""
    value = man.get("edition", "full")
    return value if value in ("full", "server") else ""


def suffix(man: dict) -> str:
    variant = man.get("variant")
    if isinstance(variant, str) and variant:
        return "-" + variant
    server = edition(man) == "server"
    name = man.get("package")
    if isinstance(name, str) and name.endswith(("-win64-cpu", "-win64-server-cpu")):
        return "-server-cpu" if server else "-cpu"
    return "-server" if server else "-full"


def identity(man: dict, expected_edition: str, variant: str, expected_suffix=None) -> str:
    if not isinstance(man, dict):
        return "MANIFEST.json is not an object"
    if any(k.casefold() == "handoff" for k in man):
        return "a handoff bootstrap is not a Brilliance installation"
    actual = edition(man)
    if not actual:
        return "invalid MANIFEST.json edition (expected full or server)"
    if actual != expected_edition:
        return f"wrong edition: package is {actual}, this install is {expected_edition}"
    if _wrong_case(man, {"package", "variant"}):
        return "invalid package or variant key"
    if actual == "server" and "variant" in man:
        return "server edition forbids variant"
    value = man.get("variant", "")
    if value is None:
        value = ""
    if (not isinstance(value, str) or value in ("full", "server", "server-cpu")
            or (value and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value))):
        return "invalid or reserved package variant"
    if value != variant:
        return f"it is the {value or 'normal'} package and this install is the {variant or 'normal'} one"
    name = man.get("package")
    target = suffix(man)
    legacy = "edition" not in man and not value
    if not (isinstance(name, str) and name.endswith("-win64" + target)):
        if not (legacy and ("package" not in man or isinstance(name, str) and name.endswith("-win64"))):
            return "package name disagrees with edition"
    if expected_suffix is not None and target != expected_suffix:
        return "package CPU target disagrees with this install"
    return ""


def product_field(man: dict) -> str:
    block = man.get("components") if isinstance(man, dict) else None
    if not isinstance(block, dict):
        return ""
    return next((k for k in block if k.casefold() == "products"), "")


def components_problems(man: dict, edition: str, variant: str, expected_suffix=None) -> list[str]:
    problem = identity(man, edition, variant, expected_suffix)
    if problem:
        return [problem]
    if _wrong_case(man, {"components", "files", "goose_scheduler", "brilliance_runtime",
                         *components.FULL_ONLY_IDS}):
        return ["invalid MANIFEST.json field case"]
    files = man.get("files", {})
    if not isinstance(files, dict):
        return ["manifest.files must be an object"]
    block = man.get("components")
    if isinstance(block, dict):
        if _wrong_case(block, {"products", "providers"}):
            return ["invalid components.products or providers key"]
        items = block.get("items")
        if isinstance(items, dict):
            for cid, item in items.items():
                if isinstance(item, dict) and _wrong_case(item, {"files", "hashes"}):
                    return [f"component {cid} must not duplicate file hashes"]
    if edition == "server":
        if not isinstance(block, dict) or block.get("schema") != 2:
            return ["server edition requires components schema 2"]
        for key in (*components.FULL_ONLY_IDS, "goose_scheduler"):
            if key in man:
                return [f"server edition forbids {key} provenance"]
        for path in components.SERVER_REQUIRED:
            if path not in files:
                return [f"server edition lacks {path}"]
    normalized = {}
    for path, digest in files.items():
        if not relative(path) or ("components" in man and "\\" in path):
            return [f"unsafe manifest path '{path}'"]
        folded = path.replace("\\", "/").casefold()
        if folded in normalized:
            return [f"duplicate path (case-insensitive): {path}"]
        normalized[folded] = digest
        if "components" not in man and folded.startswith("share/radiance-ktq/"):
            return ["isolated provider homes require a components contract"]
        if folded.startswith("components/") and not product_field(man):
            return ["product receipt paths require components.products"]
        if edition == "server" and re.search(components.FULL_ONLY_PATH, path, re.I):
            return [f"server edition forbids {path}"]
    # Older Full variants (e.g. gfx1200-preview) used a custom asset suffix.
    # Identity already checked it exactly. Present the corresponding standard
    # target to the shared validator without changing the candidate manifest.
    if variant and variant != "cpu":
        man = dict(man, package="Brilliance-win64-" + ("cpu" if variant.endswith("-cpu") else "full"))
    try:
        components.validate_manifest(man)
    except ValueError as exc:
        return [str(exc)]
    return _runtime_problems(man, normalized, edition, variant)


def _distinct_binaries(files, binaries):
    digests = [files.get(p) for p in binaries]
    return (all(isinstance(d, str) and components.SHA256.fullmatch(d.lower()) for d in digests)
            and len({d.lower() for d in digests}) == len(binaries))


def _runtime_problems(man, files, edition, variant):
    # Check original spellings before using the case-folded dependency inventory.
    private = {p for p in man.get("files", {}) if components.RANK_FILE.search(p)}
    cpu = suffix(man).endswith("-cpu")
    # Current packages always declare their inputs, including CPU packages
    # without a runtime descriptor. Older schemas 2 and 3 remain rollback targets.
    engine = components.RANK_ENGINE
    split = ("verified_inputs" in man or "developer_inputs" in man or (cpu and engine in private)
             or bool(private - {"bin/radiance.map", engine, "bin/brl_engine.map"}))
    dlls = components.RANK_DLLS if split else (engine,) if engine in private else ()
    allowed = set(dlls)
    if edition == "full":
        allowed.update(components.RANK_MAPS[:1 + len(dlls)])
    if private - allowed or (split and private != allowed):
        return ["invalid Brilliance Runtime identity"]
    runtime = {p for p in files if p.startswith("runtime/brt/")}
    if cpu:
        if (runtime or "brilliance_runtime" in man
                or (split and not _distinct_binaries(files, ("bin/radiance.exe", *dlls)))):
            return ["invalid Brilliance Runtime identity"]
        return []
    gpu = "edition" in man and not variant and suffix(man) in ("-full", "-server")
    if not gpu and "brilliance_runtime" not in man and not runtime and not dlls:
        return []
    rt = man.get("brilliance_runtime")
    supervisor, rank = "runtime/brt/radiance.exe", "bin/radiance.exe"
    commit = man.get("source_commit")
    expected = dict(schema=2, mode="integrated", device="brt-hip", supervisor=supervisor,
                    rank=rank, source_commit=commit)
    binaries = [supervisor, rank, *dlls]
    if dlls:
        expected.update(schema=3, engine=engine)
    if split:
        expected.update(schema=4, modules=list(components.RANK_MODULES))
    if rt != expected or type(rt["schema"]) is not int or not isinstance(commit, str) or not commit:
        return ["invalid Brilliance Runtime identity"]
    required = [*binaries, "libexec/brilliance/native-local.yaml"]
    if "edition" in man:
        required.append("engine/model_plugins.py")
    if edition == "full":
        required.append("dashboard/model_plugins.py")
    for path in required:
        if path not in files:
            return [f"{path} is not in MANIFEST.json"]
    if not _distinct_binaries(files, binaries):
        return ["invalid Brilliance Runtime identity"]
    runtime.discard(supervisor)
    for path, digest in files.items():
        if path.startswith("bin/") and path.endswith(".dll") and path not in dlls:
            dll = path[4:]
            if dll in ("webview2loader.dll", "amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll"):
                continue
            peer = "runtime/brt/" + dll
            if files.get(peer) != digest:
                return [f"runtime dependency mismatch for {dll}"]
            runtime.discard(peer)
    if runtime:
        return [f"unexpected runtime file: {min(runtime)}"]
    return []


def runtime_tree_problems(directory, man):
    """Allow user files elsewhere on rollback, never inside the private runtime."""
    # Rollback tolerates user files, but never unmanaged private DLLs beside the rank.
    if not safe_path(directory, "bin", allow_missing=True):
        return ["unsafe or linked managed path: bin"]
    if (directory / "bin").is_dir():
        for path in (directory / "bin").iterdir():
            if components.RANK_FILE.search(path.name):
                rel = "bin/" + path.name
                if not safe_path(directory, rel):
                    return [f"unsafe or linked managed path: {rel}"]
                if rel not in man.get("files", {}):
                    return [f"{rel} is not in MANIFEST.json"]
    if not safe_path(directory, "runtime/brt", allow_missing=True):
        return ["unsafe or linked runtime/brt"]
    private = directory / "runtime/brt"
    if not private.exists():
        return []  # The managed-file pass reports missing files for repair.
    if "brilliance_runtime" not in man or not private.is_dir():
        return ["invalid Brilliance Runtime identity"]
    listed = {p.replace("\\", "/").casefold() for p in man["files"]}
    problem = next(_unlisted(directory, listed, start=private), None)
    return [problem] if problem else []


_LAUNCHER = "tools/goose/goose.exe"
_SCHEDULER = (
    "dashboard/goose_runtime_contract.py", "dashboard/goose_scheduler_runtime.py",
    "dashboard/goose_scheduler_relay.py", _LAUNCHER, "tools/goose/LICENSE.txt",
    "tools/goose/msvcp140.dll", "tools/goose/vcruntime140.dll", "tools/goose/vcruntime140_1.dll",
)
_NATIVE_ACP = (
    "dashboard/goose_cron.py", "dashboard/goose_schedule_store.py",
    "dashboard/goose_scheduled_run.py", "tools/goose/goose-acp.exe",
)


def _scheduler_problems(directory, man, files, version):
    # 0.4.3-0 was the first required scheduler, including all 0.4.3 prereleases.
    parsed = parse_version(version)
    if not parsed or parsed.numbers < (0, 4, 3):
        return []
    scheduler = man.get("goose_scheduler", {})
    if not isinstance(scheduler, dict) or _wrong_case(
            scheduler, {"delivery", "runtime", "launcher_sha256", "executable_sha256"}):
        return ["invalid Goose scheduler identity"]
    delivery = str(scheduler.get("delivery")).lower()
    native = str(scheduler.get("runtime")).lower() == "native-acp"
    launcher = scheduler.get("launcher_sha256")
    if isinstance(launcher, str):
        launcher = launcher.lower()
    required = list(_SCHEDULER)
    if delivery == "optional":
        required.append("dashboard/goose_cli.py")
        if native:
            required.extend(_NATIVE_ACP)
        exe = scheduler.get("executable_sha256")
        if (not launcher or launcher != files.get(_LAUNCHER) or not isinstance(exe, str)
                or not components.SHA256.fullmatch(exe.lower()) or exe.lower() == launcher):
            return ["invalid optional Goose CLI identity"]
    elif delivery == "bundled-acp":
        required.extend(_NATIVE_ACP)
        required.extend(("dashboard/goose_native_mcp.py", "dashboard/goose_memory.py",
                         "dashboard/goose_tutorial.py"))
        if (not native or not launcher or launcher != files.get(_LAUNCHER)
                or "dashboard/goose_cli.py" in files or "executable_sha256" in scheduler):
            return ["invalid bundled ACP scheduler identity"]
    for path in required:
        if not safe_path(directory, path) or not (directory / path).is_file():
            return [f"no {path}"]
        if path.casefold() not in files:
            return [f"{path} is not in MANIFEST.json"]
    if delivery == "bundled-acp" and not 0 < (directory / _LAUNCHER).stat().st_size < 1024 * 1024:
        return [f"{_LAUNCHER} is not the tiny compatibility launcher"]
    return []


def _unlisted(directory, files, *, start=None):
    """Scan the downloaded tree, including hidden files, without following links."""
    pending = [start or directory]
    seen = set()
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                path = Path(entry.path)
                rel = path.relative_to(directory).as_posix()
                key = rel.casefold()
                info = entry.stat(follow_symlinks=False)
                if key in seen:
                    yield f"duplicate package path (case-insensitive): {rel}"
                elif _linked(info) or not relative(rel):
                    yield f"unsafe or linked package path: {rel}"
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif key != "manifest.json" and key not in files:
                    yield f"{rel} is not in MANIFEST.json"
                seen.add(key)


def package(directory: Path, version: str, edition: str, variant: str,
            hashes: bool = False, expected_suffix=None) -> list[str]:
    """Check every managed file. Only rollback tolerates changed profiles and extra files."""
    man = read_manifest(directory)
    if man is None:
        return ["MANIFEST.json cannot be read"]
    bad = components_problems(man, edition, variant, expected_suffix)
    if bad:
        return bad
    if man.get("brilliance") != version:
        return [f"MANIFEST.json says version '{man.get('brilliance')}', the release is {version}"]
    if "files" not in man:
        return ["MANIFEST.json has no files object"]
    files = {}
    for path, digest in man["files"].items():
        if not isinstance(digest, str) or not components.SHA256.fullmatch(digest.lower()):
            return [f"invalid SHA256 for {path}"]
        files[path.replace("\\", "/").casefold()] = digest.lower()
    try:
        for name in ("bin/radiance.exe", "serve.ps1", "libexec/brilliance/update.ps1",
                     "libexec/brilliance/settings.ps1"):
            if not safe_path(directory, name, allow_missing=True):
                return [f"unsafe or linked managed path: {name}"]
            if not (directory / name).is_file():
                # The rollback caller tolerates absent, never-shipped libexec scripts.
                bad.append("no " + name.replace("/", "\\"))
            elif name not in files:
                bad.append(f"{name} is not in MANIFEST.json")
        for name in ("profiles", "share/radiance"):
            if not safe_path(directory, name) or not (directory / name).is_dir():
                bad.append("no " + name.replace("/", "\\") + "\\")
        bad.extend(runtime_tree_problems(directory, man))
        if edition == "full" and "upi" not in man:
            bad.extend(_scheduler_problems(directory, man, files, version))
        for path in man["files"]:
            rel = path.replace("\\", "/")
            key = rel.casefold()
            if not safe_path(directory, rel, allow_missing=True):
                bad.append(f"unsafe or linked managed path: {rel}")
            elif not hashes and key.startswith("profiles/"):
                continue
            elif not (directory / rel).is_file():
                bad.append(f"{rel} is missing")
            elif sha(directory / rel) != files[key]:
                bad.append(f"{rel} does not match MANIFEST.json")
            if len(bad) >= 8:
                return bad + ["..."]
        if hashes:
            for problem in _unlisted(directory, files):
                bad.append(problem)
                if len(bad) >= 8:
                    return bad + ["..."]
    except (OSError, ValueError) as exc:
        bad.append(f"cannot verify package: {exc}")
    return bad
