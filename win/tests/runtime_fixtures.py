"""Shared runtime-manifest fixtures for the three independent Brilliance Runtime validators.

One set of example manifests and staged trees drives:
  * win\\tools\\package_audit.py check_manifest (outer manifest/runtime checks)
  * win\\engine\\update_verify.py _runtime_problems / runtime_tree_problems
  * win\\libexec\\update.ps1 Test-UpdRuntime / Test-UpdRuntimeTree

The fixtures are deliberately small and runtime-focused: component-regeneration,
provider-catalog and vendor-binary-pin checks belong to the full release inventory
and are isolated by the calling tests, as in licence_checks_test.EditionAuditTest.

Each fixture uses path strings as content, including byte-identical copies where
specified, so the staged bytes match MANIFEST.json without vendor binaries.
Usage: python -I -B runtime_fixtures.py <root>   (writes <root>/index.json)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HOST = "runtime/brt/radiance.exe"
RANK = "bin/radiance.exe"
ENGINE = "bin/brl_engine.dll"
MODULES = ("bin/brl_service.dll", "bin/brl_diagnostics.dll")
MAPS = tuple(p.rsplit(".", 1)[0] + ".map" for p in (RANK, ENGINE, *MODULES))
LAUNCH = "libexec/brilliance/native-local.yaml"
ENGINE_PLUGINS = "engine/model_plugins.py"
DASHBOARD_PLUGINS = "dashboard/model_plugins.py"
PEER_BIN = "bin/avcodec-62.dll"
PEER_RT = "runtime/brt/avcodec-62.dll"
EXTRA = "runtime/brt/extra.dll"
VERIFIED_MODELS = "libexec/brilliance/verified-models.json"
UPI_EXE = "tools/upi/upi.exe"
UPI_LICENSE = "tools/upi/LICENSE.txt"
UPI_DASHBOARD = ("dashboard/upi_chat.py", "dashboard/profile_fit.py",
                 "dashboard/verified_models.py", "dashboard/attachments.py",
                 "dashboard/chat.js", "dashboard/chat.css")
FULL_TOOLS = ("bin/rad-info.exe", "bin/rad-convert.exe", "bin/rad-sidecar.exe",
              "bin/rad-tokcheck.exe", "bin/rad-export",
              "bin/rad-export.cmd")
SERVER_REQUIRED = ("Brilliance Server.cmd", "tools/support-report.ps1",
                   "libexec/brilliance/support-v1.json")

VERSION = "2026.12.27"
COMMIT = "a" * 40
WRONG_COMMIT = "0" * 40
UPI_VERSION = "0.5.15"
GPU_TARGETS = ("gfx1201", "gfx1200")

EDITIONS = ("full", "server")
# Expected package-audit fragment and exact updater diagnostic respectively.
INVALID = "invalid Brilliance Runtime identity"
IDENTITY = "missing or mismatched Brilliance Runtime"
CASES = {
    "pass": ("", ""),
    "missing_required": (IDENTITY, HOST + " is not in MANIFEST.json"),
    "dependency_mismatch": ("dependency mismatch in " + PEER_RT,
                            "runtime dependency mismatch for avcodec-62.dll"),
    "unexpected_file": ("unexpected or missing files", "unexpected runtime file: " + EXTRA),
    "wrong_identity": (IDENTITY, INVALID),
    "blank_commit": (IDENTITY, INVALID),
    "float_schema": (IDENTITY, INVALID),
    "module_order": (IDENTITY, INVALID),
    "module_hash_collision": (IDENTITY, INVALID),
    "missing_module": (IDENTITY, INVALID),
    "supervisor_copy": (IDENTITY, INVALID),
    "extra_module": (IDENTITY, INVALID),
    "wrong_maps": (IDENTITY, INVALID),
}


def h(rel: str) -> str:
    """Deterministic SHA-256 for a staged file whose bytes are its path string."""
    return hashlib.sha256(rel.encode("utf-8")).hexdigest()


def _manifest(edition: str) -> dict:
    short = COMMIT[:7]
    suffix = "-full" if edition == "full" else "-server"
    files = {
        HOST: h(HOST),
        RANK: h(RANK),
        ENGINE: h(ENGINE),
        **{p: h(p) for p in MODULES},
        PEER_BIN: h(PEER_BIN),
        PEER_RT: h(PEER_BIN),  # matching runtime dependency
        "bin/amdhip64_7.dll": h("bin/amdhip64_7.dll"),  # vendor-exempt, no peer
        LAUNCH: h(LAUNCH),
        ENGINE_PLUGINS: h(ENGINE_PLUGINS),
        VERIFIED_MODELS: h(VERIFIED_MODELS),
        "serve.ps1": h("serve.ps1"),
        "libexec/brilliance/update.ps1": h("libexec/brilliance/update.ps1"),
        "libexec/brilliance/settings.ps1": h("libexec/brilliance/settings.ps1"),
    }
    man = {
        "edition": edition,
        "brilliance": VERSION,
        "source_commit": COMMIT,
        "source_dirty": False,
        "package": f"Brilliance-{VERSION}-{short}-win64{suffix}",
        "toolchain": {"gpu_targets": list(GPU_TARGETS)},
        "brilliance_runtime": {
            "schema": 4,
            "engine": ENGINE,
            "modules": list(MODULES),
            "mode": "integrated",
            "device": "brt-hip",
            "supervisor": HOST,
            "rank": RANK,
            "source_commit": COMMIT,
        },
        "files": files,
    }
    if edition == "full":
        for rel in (*MAPS, DASHBOARD_PLUGINS, "bin/WebView2Loader.dll", *FULL_TOOLS,
                    *UPI_DASHBOARD, UPI_EXE, UPI_LICENSE):
            files[rel] = h(rel)
        man["upi"] = {"version": UPI_VERSION, "sha256": files[UPI_EXE]}
    else:
        for rel in SERVER_REQUIRED:
            files[rel] = h(rel)
    return man


def manifest_for(edition, mutation):
    man = _manifest(edition)
    if mutation == "missing_required":
        del man["files"][HOST]
    elif mutation == "dependency_mismatch":
        man["files"][PEER_RT] = h(PEER_RT)
    elif mutation == "unexpected_file":
        man["files"][EXTRA] = h(EXTRA)
    elif mutation == "wrong_identity":
        man["brilliance_runtime"]["source_commit"] = WRONG_COMMIT
    elif mutation == "blank_commit":
        man["source_commit"] = man["brilliance_runtime"]["source_commit"] = ""
    elif mutation == "float_schema":
        man["brilliance_runtime"]["schema"] = 4.0
    elif mutation == "module_order":
        man["brilliance_runtime"]["modules"].reverse()
    elif mutation == "module_hash_collision":
        man["files"][MODULES[-1]] = h(MODULES[0])
    elif mutation == "missing_module":
        del man["files"][MODULES[-1]]
    elif mutation == "supervisor_copy":
        man["files"]["runtime/brt/brl_service.dll"] = h(MODULES[0])
    elif mutation == "extra_module":
        man["files"]["bin/brl_other.dll"] = h("bin/brl_other.dll")
    elif mutation == "wrong_maps":
        if edition == "full":
            del man["files"][MAPS[-1]]
        else:
            man["files"][MAPS[-1]] = h(MAPS[-1])
    return man


def materialize(stage: Path, man: dict):
    """Reproduce copies without introducing unrelated file-hash failures."""
    sources = {h(rel): rel for rel in man["files"]}
    for rel, digest in man["files"].items():
        path = stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sources[digest].encode("utf-8"))
    (stage / "MANIFEST.json").write_text(
        json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def install_all(root: Path) -> dict[str, dict]:
    """Materialize every shared case under root and write its index.json."""
    root.mkdir(parents=True, exist_ok=True)
    index = {}
    for edition in EDITIONS:
        for mutation, (audit, updater) in CASES.items():
            case = f"{edition}-{mutation}"
            index[case] = {"edition": edition, "audit": audit, "updater": updater}
            materialize(root / case, manifest_for(edition, mutation))
    (root / "index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return index


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: runtime_fixtures.py <root>", file=sys.stderr)
        return 2
    install_all(Path(argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
