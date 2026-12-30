#!/usr/bin/env python3
"""Read-only proof of Windows plugin-family isolation for a staged Brilliance package.

    python -I -B win/tools/plugin_families.py <stage>

Reads MANIFEST.json's components.items[family].paths, the source win/cmake/package.tsv
catalog and the physical files in <stage>. Verifies exact plugin families, provider
contracts, shadow architectures and overlay prerequisites. Standard library only.
The component helper comes from this source tree, never from the staged package.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
CATALOG = WIN / "cmake/package.tsv"
SHA256 = re.compile(r"[0-9a-f]{64}")
STOCK = "share/radiance/"
QUANTIZER = STOCK + "quantizers/libquant.dll"

_spec = importlib.util.spec_from_file_location("brilliance_components", WIN / "engine/components.py")
contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract)
FAMILIES = ("ktq",) + contract.FAMILY_IDS
CORE_PROJECTS = ("radiance", "spechub", "glm", "relicy2k")
PROVIDER_HOMES = {"ktq": "radiance-ktq"}


def _lower_priority():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
        except Exception:
            pass


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected(when, targets):
    """Mirror win/cmake/BrilliancePackage.cmake's when column."""
    if when in ("always", "x86_64"):
        return True
    prefixes = tuple(when.split("|"))
    return bool(targets) and any(chip.startswith(prefixes) for chip in targets)


def _catalog(targets):
    """Authoritative installed package paths, private homes and shadow rows."""
    with CATALOG.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    by_project = {}
    homes, shadows = set(), []
    for row in rows:
        if row["type"] in ("static-extension", "external"):
            continue
        if not _selected(row["when"], targets):
            continue
        paths = [f"share/{row['install_home']}/{row['kind']}/{name}"
                 for name in row["files"].split()]
        project = row["project"]
        cid = "engine" if project in CORE_PROJECTS else project
        if cid != "engine" and cid not in FAMILIES:
            raise ValueError(f"unclassified package project {project}")
        if cid in PROVIDER_HOMES or row["install_home"] in PROVIDER_HOMES.values():
            if row["install_home"] != PROVIDER_HOMES.get(cid):
                raise ValueError(f"wrong provider home in package.tsv for {project}: {row['install_home']}")
        by_project.setdefault(cid, set()).update(paths)
        if row["install_home"].startswith("radiance-"):
            homes.add(row["install_home"][len("radiance-"):])
        if row["type"] == "shadow-architecture":
            shadows.append((row["project"], row["install_home"], paths))
    return by_project, homes, shadows


def _owners(items):
    """Validate every component entry before any indexing, then map path -> owner."""
    if not isinstance(items, dict):
        raise ValueError("components.items must be an object")
    owners = {}
    for cid, item in items.items():
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"invalid component id {cid!r}")
        if not isinstance(item, dict):
            raise ValueError(f"component {cid} must be an object")
        if not isinstance(item.get("version"), str) or not item["version"]:
            raise ValueError(f"component {cid} has no version")
        if not isinstance(item.get("requires"), dict):
            raise ValueError(f"component {cid} has no requires object")
        if not isinstance(item.get("compatibility"), dict):
            raise ValueError(f"component {cid} has no compatibility object")
        paths = item.get("paths")
        if not isinstance(paths, list):
            raise ValueError(f"component {cid} has no paths list")
        for path in paths:
            if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
                raise ValueError(f"component {cid} owns an invalid path {path!r}")
            if path in owners:
                raise ValueError(f"duplicate ownership of {path}: {owners[path]} and {cid}")
            owners[path] = cid
    return owners


def _digest(files, path, owner):
    if path not in files:
        raise ValueError(f"{owner} prerequisite {path} is missing from manifest.files")
    digest = files[path]
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError(f"invalid SHA256 for {path}")


def _physical(stage, files, path):
    full = stage / path
    if not full.is_file():
        raise ValueError(f"{path} is listed in MANIFEST.json but missing on disk")
    actual = _sha256(full)
    if actual != files[path]:
        raise ValueError(f"{path} on disk disagrees with MANIFEST.json")


def validate_families(stage, manifest):
    """Validate plugin-family isolation; raise ValueError on any violation.

    ``stage`` is a staged package folder and ``manifest`` its parsed MANIFEST.json dict.
    Safe to call from win/tools/package_audit.py on the same stage.
    """
    if not isinstance(manifest, dict):
        raise ValueError("MANIFEST.json must be an object")
    files = manifest.get("files")
    components = manifest.get("components")
    if not isinstance(files, dict) or not isinstance(components, dict):
        raise ValueError("MANIFEST.json needs files and components objects")
    if components.get("schema") != 2:
        raise ValueError("isolated plugin families require components schema 2")
    stage = Path(stage)
    targets = contract.package_targets(manifest)
    by_project, catalog_homes, shadows = _catalog(targets)
    items = components.get("items")
    owners = _owners(items)
    for path, digest in files.items():
        if not isinstance(path, str) or not path or not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError(f"invalid manifest.files entry {path!r}")

    # The stage must contain every selected row, including shared-home DLLs.
    # The base for mesh and tp4lab belongs to NemoChonk.
    for project, home, paths in shadows:
        for path in paths:
            base = STOCK + Path(path).relative_to(f"share/{home}/").as_posix()
            base_owner = "nemochonk" if project in ("mesh", "tp4lab") else "engine"
            _digest(files, base, base_owner)
            if owners.get(base) != base_owner:
                raise ValueError(f"shadow base {base} is owned by {owners.get(base)}, expected {base_owner}")
            if files.get(path) == files[base]:
                raise ValueError(f"{path} is identical to its stock base {base}")

    # Verify the core prerequisites for overlays from trusted source. The full
    # package audit already checks the remaining stock DLLs.
    core = contract.COMMON_PLUGINS["engine"].copy()
    if targets:
        core.update(contract.GPU_PLUGINS["engine"])
    if manifest.get("edition") == "server":
        # Both editions ship the same catalog. Exclude the conversion DLL
        # from both prerequisites and allowed stock files, even loose on disk.
        core.discard(QUANTIZER)
        by_project["engine"].discard(QUANTIZER)
    for path in sorted(core):
        if path not in by_project["engine"]:
            raise ValueError(f"engine prerequisite {path} is missing from package.tsv")
        _digest(files, path, "engine")
        if owners.get(path) != "engine":
            raise ValueError(f"prerequisite {path} is owned by {owners.get(path)}, expected engine")
        _physical(stage, files, path)

    for family in FAMILIES:
        want = set(by_project.get(family, ()))
        want.update(contract.FAMILY_EXTRAS.get(family, ()))
        item = items.get(family)
        if not want:
            if item is not None:
                raise ValueError(f"component {family} owns files outside this variant")
            continue
        if item is None:
            raise ValueError(f"missing component {family}")
        got = set(item["paths"])
        if got != want:
            missing, extra = sorted(want - got), sorted(got - want)
            raise ValueError(f"component {family} ownership mismatch"
                             + (f" (missing {missing})" if missing else "")
                             + (f" (extra {extra})" if extra else ""))
        for path in sorted(want):
            _digest(files, path, family)
            if owners[path] != family:
                raise ValueError(f"{path} is owned by {owners[path]}, expected {family}")
            _physical(stage, files, path)

    # Exact private inventories alone would miss a second copy in the stock
    # search path, including GPU-only DLLs left behind in a CPU package.
    all_expected = {path for paths in by_project.values() for path in paths}
    stock_dlls = {path for path in files if path.lower().startswith(STOCK) and path.lower().endswith(".dll")}
    stock_dlls.update(path.relative_to(stage).as_posix() for path in (stage / STOCK).rglob("*")
                      if path.suffix.lower() == ".dll" and path.is_file())
    extra = stock_dlls - all_expected
    if extra:
        raise ValueError(f"unexpected stock DLLs: {sorted(extra)}")

    # Match private homes to their catalog rows independently of component ID.
    share = stage / "share"
    disk_homes = {entry.name[len("radiance-"):] for entry in share.glob("radiance-*")
                  if entry.is_dir()} if share.is_dir() else set()
    manifest_homes = {path.split("/")[1][len("radiance-"):] for path in files
                      if path.startswith("share/radiance-")}
    prefixes = {"share/radiance-" + home + "/" for home in catalog_homes | manifest_homes | disk_homes}
    # The retired packer lived outside share and must stay empty, even on disk.
    for prefix in sorted(prefixes | {"tools/gguf-coder/"}):
        want = {path for path in all_expected if path.startswith(prefix)}
        have = {path for path in files if path.startswith(prefix)}
        disk = set()
        base = stage / prefix
        if base.is_dir():
            for folder, _, names in os.walk(base):
                for name in names:
                    disk.add((Path(folder) / name).relative_to(stage).as_posix())
        if want != have:
            raise ValueError(f"private home {prefix} disagrees with package inventory"
                             + (f" (missing {sorted(want - have)})" if want - have else "")
                             + (f" (extra {sorted(have - want)})" if have - want else ""))
        if have != disk:
            raise ValueError(f"private home {prefix} disagrees with disk"
                             + (f" (missing {sorted(have - disk)})" if have - disk else "")
                             + (f" (loose {sorted(disk - have)})" if disk - have else ""))

    contract.validate_manifest(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prove Windows plugin-family isolation")
    parser.add_argument("stage", help="staged package directory")
    args = parser.parse_args(argv)
    _lower_priority()
    stage = Path(args.stage)
    manifest = json.loads((stage / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    try:
        validate_families(stage, manifest)
    except ValueError as error:
        print(f"plugin families: {error}", file=sys.stderr)
        return 1
    print(f"plugin families: {len(manifest['files'])} files verified for "
          f"{','.join(contract.package_targets(manifest)) or 'cpu'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
