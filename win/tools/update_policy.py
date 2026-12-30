"""Freeze the checkout's component policy into the standalone PowerShell updater.

Run python -I -B win/tools/update_policy.py --write after reviewing a pin or
ownership change. The updater must also work without a usable Python runtime.
"""
import argparse
import sys
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "engine"))
import components as c  # noqa: E402

BEGIN = "# BEGIN generated component policy\n"
END = "# END generated component policy\n"


def literal(value):
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, dict):
        fields = [f"  {literal(k)} = {literal(v)}" for k, v in value.items()]
        return "@{\n" + "\n".join(fields) + "\n}"
    if isinstance(value, (set, frozenset)):
        value = sorted(value)
    if isinstance(value, (tuple, list)):
        return "@(" + ", ".join(map(literal, value)) + ")"
    raise TypeError(type(value))


def render():
    common = {k: paths | c.FAMILY_EXTRAS.get(k, set()) for k, paths in c.COMMON_PLUGINS.items()}
    assert c.FAMILY_EXTRAS.keys() <= common.keys()
    fields = dict(CompContracts=c.CONTRACTS, CompCore=c.CORE_IDS, GooseCore=c.GOOSE_CORE_IDS,
                  UpiExe=c.UPI_EXE, GoosePath=c.GOOSE_PATH, VerifiedModels=c.VERIFIED_MODELS,
                  CompFamilies=c.PRIVATE_HOMES,
                  Providers=c.PROVIDERS, RadiancePin=c.UPSTREAM_PIN, ProviderVersions=c.PROVIDER_VERSIONS,
                  PriorProviderVersions=c.PRIOR_PROVIDER_VERSIONS,
                  Versions=c.FIXED_VERSIONS, LegacyIds=c.LEGACY_IDS, FamilyIds=c.FAMILY_IDS,
                  CompCompat={k: list(v) for k, v in c.COMPATIBILITY.items()},
                  CompEssential=c.ESSENTIAL_FILES, Shared=c.SHARED_DEPENDENCIES, Targets=c.GPU_TARGETS,
                  Exact=dict(sorted(c.EXACT_OWNERS.items())), Prefixes=c.PREFIX_OWNERS, FfmpegDll="^" + c.FFMPEG_DLL + r"\z",
                  RetiredPath=c.RETIRED_PATH, FullOnlyIds=c.FULL_ONLY_IDS,
                  InstallState=c.INSTALL_STATE, Manager=c.MANAGER, ManagedEntries=c.MANAGED_ENTRIES,
                  ProductDesktop=c.PRODUCT_DESKTOP, ProductDiagnostics=c.PRODUCT_DIAGNOSTICS,
                  FullOnlyPath=c.FULL_ONLY_PATH, ProviderFiles=common, GpuFiles=c.GPU_PLUGINS)
    lines = ["# From win/engine/components.py via win/tools/update_policy.py --write. Do not edit."]
    for key, val in fields.items():
        kind = "[ordered]" if key == "Prefixes" else ""
        lines.append(f"$Upd{key} = {kind}{literal(val)}")
    lines.append("$UpdCompAbi = $UpdCompContracts.abi")
    return BEGIN + "\n".join(lines) + "\n" + END


def check(path, *, write=False):
    original = path.read_text(encoding="utf-8")
    if original.count(BEGIN) != 1 or original.count(END) != 1:
        raise ValueError("missing or duplicate component policy markers")
    start = original.index(BEGIN)
    stop = original.index(END, start) + len(END)
    expected = original[:start] + render() + original[stop:]
    if original != expected:
        if not write:
            raise ValueError("stale updater policy, run python -I -B win/tools/update_policy.py --write")
        path.write_text(expected, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-stage", type=Path)
    parser.add_argument("--full-only-path", action="store_true", help="print the packaging exclusion regex")
    args = parser.parse_args()
    check(WIN / "libexec/update.ps1", write=args.write)
    if args.full_only_path:
        print(c.SERVER_EXCLUDE)
    if args.check_stage:
        check(args.check_stage / "libexec/brilliance/update.ps1")
