"""Deterministic component contract for Brilliance MANIFEST.json.

Stdlib only, no imports from any selected installation. Installed beside dashboard/ as
``engine/components.py`` so Desktop can validate a managed installation through its own
trusted copy; ``package.ps1`` runs this file directly from the source tree to generate
the ``components`` block of MANIFEST.json before the package audit.

The block records exclusive path ownership and one SHA256 per component over its owned
(path, manifest.files SHA256) pairs: no hash duplication, manifest.files intact.
"""

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

# Fresh stage contents. Standalone Desktop runs the selected Server's CLI
# and updater, but imports a local copy of the shared management helpers.
SHARED_MODULES = (
    "__init__.py", "activation.py", "cards.py", "components.py", "hfget.py", "ktq_packs.py",
    "model_files.py", "model_header.py", "model_plugins.py", "model_store.py", "pipeline.py",
    "processes.py", "profile_index.py", "profile_cli.py", "settings.py",
)
SERVER_MODULES = SHARED_MODULES + (
    "deprecation.py", "manage.py", "serve.py", "service.py", "support.py",
    "update.py", "update_feed.py", "update_verify.py", "forward.ps1",
)
# These are integration entry points. Earlier product receipts predate
# Python management, so use its launcher as the compatibility boundary.
MANAGER = "engine/manage.py"
MANAGED_ENTRIES = (MANAGER, "engine/hfget.py", "engine/serve.py", "engine/update.py",
                   "engine/forward.ps1", "bin/brl-stacks.exe")
INSTALL_STATE = frozenset({"versions", "user", "current", "current.old", "current.new",
                           "update-state.json", ".update-tmp", ".update.lock"})

ENGINE_API = 1
CATALOG_SCHEMA = 1
ENGINE_ABI = {"rad_abi": 54, "brl_plugin_abi": 2}
KTQ_VERSION = "2.14.0-r0.7.17"
# The app date identifies a complete installation. A separate, reviewed tuple
# identifies the native providers. Never derive allowed pairs from a candidate.
RADIANCE_VERSION = "2.14.0"
UPSTREAM_PIN = f"radiance v{RADIANCE_VERSION} 9de96b5faed138c869a36611e8f269d229454c4c"
PROVIDER_VERSIONS = {"radiance": RADIANCE_VERSION, "ktq": KTQ_VERSION}
# Read-only compatibility for the same upstream commit, ABI 54 / SDK 2 and
# payload. Schema 1 with providers predates provider_versions and used this pin.
PRIOR_PROVIDER_VERSIONS = {"radiance": "2.14.0", "ktq": "2.14.0-r0.7.15"}
UPI_VERSION = "0.5.15"
UPI_EXE = "tools/upi/upi.exe"
GOOSE_PATH = r"^(?:tools/goose/|dashboard/goose|docs/DEEPSEEK-COMPUTER-USE\.md$)"
VERIFIED_MODELS = "libexec/brilliance/verified-models.json"
FIXED_VERSIONS = {"upi": UPI_VERSION, "goose": "1.62.0", "catalog": "1.0.0"}
GPU_TARGETS = ("gfx1201", "gfx1200")
# Installed helpers have no source tree. Keep the order in sync with cmake/rank-modules.txt.
RANK_STEMS = ("service", "diagnostics")
RANK_MODULES = tuple(f"bin/brl_{name}.dll" for name in RANK_STEMS)
RANK_ENGINE = "bin/brl_engine.dll"
RANK_DLLS = (RANK_ENGINE, *RANK_MODULES)
RANK_MAPS = ("bin/radiance.map", *(path[:-4] + ".map" for path in RANK_DLLS))
RANK_FILE = re.compile(r"(?:^|[\\/])(?:brl_[^\\/]*\.(?:dll|map)|radiance\.map)\Z", re.I)
SHA256 = re.compile(r"[0-9a-f]{64}")

COMMON_IDS = ("engine", "desktop", "updater", "catalog", "python", "ktq", "betterbench", "ffmpeg")
CORE_IDS = COMMON_IDS + ("upi",)
GOOSE_CORE_IDS = COMMON_IDS + ("goose",)
FULL_ONLY_IDS = ("desktop", "upi", "goose", "betterbench")
SERVER_IDS = tuple(cid for cid in CORE_IDS if cid not in FULL_ONLY_IDS)
SERVER_REQUIRED = ("Brilliance Server.cmd", "tools/support-report.ps1", "libexec/brilliance/support-v1.json")
# Shared with the generated PowerShell policy. Match package-relative paths in both runtimes.
FULL_ONLY_PATH = (
    r"^(?:dashboard/|tools/(?:upi/|goose/|dashboard\.ps1$|validate)|Brilliance Desktop\.exe$"
    r"|bin/(?:BrillianceDashboard\.exe|WebView2Loader\.dll|tekken-to-hf\.cmd|device_test\.exe|r4d_selftest\.exe"
    r"|rad-(?:convert|export|sidecar|drafter|kbench|schemas|tokcheck|yaml)(?:\.[^/]*)?)$"
    r"|libexec/brilliance/tekken_to_hf\.py$|share/radiance/(?:quantizers|recipes|fixtures)/"
    r"|runtime/python/Lib/site-packages/(?:betterbench|numpy)(?:[./-]|$)"
    r"|share/doc/radiance/third_party/(?:WebView2|betterbench|numpy)\."
    r"|docs/(?:DASHBOARD|DEEPSEEK-COMPUTER-USE)\.md$)|\.rkb$|(?:^|/)libquant\.dll$"
)
# Staging is stricter than installation validation. Older Server ZIPs included
# these files and must still pass verification, repair and rollback.
# Product manifests sit above the existing internal DLL and dependency inventory.
# Retain the old Desktop ownership rules for Goose installations.
PRODUCT_DESKTOP = (
    r"^(?:dashboard/|tools/(?:upi/|goose/|dashboard\.ps1$)|Brilliance Desktop\.exe$"
    r"|bin/(?:BrillianceDashboard\.exe|WebView2Loader\.dll)$"
    r"|share/doc/radiance/third_party/WebView2\.|docs/(?:DASHBOARD|DEEPSEEK-COMPUTER-USE)\.md$)"
)
# The engine invokes brl-stacks.exe during rank recovery. Only symbol resolution is optional.
PRODUCT_DIAGNOSTICS = (
    r"^(?:tools/(?:validate|STACKS\.md$)"
    rf"|bin/(?:(?:radiance|brl_(?:engine|{'|'.join(RANK_STEMS)}))\.map|tekken-to-hf\.cmd|device_test\.exe|r4d_selftest\.exe"
    r"|rad-(?:info|convert|export|sidecar|drafter|kbench|schemas|tokcheck|yaml)(?:\.[^/]*)?)$"
    r"|libexec/brilliance/(?:resolve-stacks|tekken_to_hf)\.py$|share/radiance/(?:quantizers|recipes|fixtures)/"
    r"|runtime/python/Lib/site-packages/(?:betterbench|numpy)(?:[./-]|$)"
    r"|share/doc/radiance/third_party/(?:betterbench|numpy)\."
    r"|docs/VALIDATE-(?:RDNA4|GFX1200)\.md$)|\.rkb$|(?:^|/)libquant\.dll$"
)
SERVER_EXCLUDE = PRODUCT_DESKTOP + "|" + PRODUCT_DIAGNOSTICS + (
    r"|^runtime/python/(?:tcl/|Lib/(?:(?:idlelib|tkinter|turtledemo|ensurepip|venv)/|turtle\.py$)"
    r"|DLLs/(?:_tkinter\.pyd|tcl86t\.dll|tk86t\.dll|_ctypes_test\.pyd)$)"
)
PROVIDERS = {"radiance": "engine", "ktq": "ktq"}
PRIVATE_HOMES = ("opencast", "looper", "qwen4", "ernie55", "mesh", "tp4lab")
LEGACY_IDS = GOOSE_CORE_IDS + PRIVATE_HOMES
FAMILY_IDS = PRIVATE_HOMES + ("nemochonk", "nemosand", "nemotronnano", "pearcenator")
ALL_IDS = CORE_IDS + FAMILY_IDS
SHARED_DEPENDENCIES = {
    "nemosand": ("ktq", "nemochonk"),
    "mesh": ("nemochonk",),
    "tp4lab": ("nemochonk",),
}

FFMPEG_FILES = frozenset((
    "share/doc/radiance/third_party/ffmpeg.LICENSE.txt",
    "share/doc/radiance/third_party/ffmpeg.SOURCE",
))
BETTERBENCH_NOTICES = frozenset((
    "share/doc/radiance/third_party/betterbench.LICENSE",
    "share/doc/radiance/third_party/numpy.LICENSE.txt",
))
DESKTOP_NOTICES = frozenset((
    "share/doc/radiance/third_party/WebView2.LICENSE.txt",
    "share/doc/radiance/third_party/WebView2.NOTICE.txt",
))
KTQ_NOTICES = frozenset((
    "share/doc/radiance/third_party/radiance-ktq.LICENSE",
    "share/doc/radiance/third_party/radiance-ktq.NOTICE",
    "share/doc/radiance/third_party/radiance-ktq-exllamav3.LICENSE",
    "share/doc/radiance/third_party/radiance-ktq-ggml.LICENSE",
))
# Never reclassify retired files as engine or Desktop payload in a new manifest.
RETIRED_PATH = (r"^(?:share/radiance-(?:gguf|q4g)/|tools/gguf-coder/|share/doc/radiance/third_party/gguf-on-radiance\."
                r"|docs/gguf-coder\.md$|profiles/flashnext-coder-gguf-1card\.yaml$)"
                r"|(?:^|/)(?:qwen4exp_gguf|ggufimport|q4g_(?:kernels|ref|stub))\.dll$")

FAMILY_EXTRAS = {
    "ktq": KTQ_NOTICES,
    "nemosand": frozenset(("share/doc/radiance/third_party/NemoSand.LICENSE",)),
}

# The trusted Desktop helper cannot use an installation's own package.tsv to
# decide what may be missing. plugin_families.py checks against the source TSV.
ARCH = "share/radiance/architectures/"
KERNELS = "share/radiance/kernels/"
COMMON_PLUGINS = {
    "engine": {ARCH + "qwen4exp_fp8.dll", ARCH + "ernie55.dll", ARCH + "relicy2k.dll",
               "share/radiance/quantizers/libquant.dll", KERNELS + "libref.dll",
               KERNELS + "libavx.dll", KERNELS + "glm.dll", KERNELS + "spechub.dll"},
    "ktq": {"share/radiance-ktq/architectures/" + name + "_ktq.dll" for name in
            ("qwen4", "bailing", "nemochonk", "museglimmer", "hyv4flash", "gemma4", "nemotron35_embed")},
    "nemochonk": {ARCH + "mistrallarge5.dll"},
    "nemosand": {ARCH + "nemosand.dll"},
    "nemotronnano": {ARCH + "nemotronnano.dll"},
    "mesh": {"share/radiance-mesh/architectures/mistrallarge5.dll"},
    "tp4lab": {"share/radiance-tp4lab/architectures/mistrallarge5.dll"},
    "opencast": {"share/radiance-opencast/kernels/opencast.dll",
                 "share/radiance-opencast/python/ocast_cli.py"},
    "looper": {"share/radiance-looper/kernels/loopk.dll",
               "share/radiance-looper/architectures/qwen4exp_fp8.dll"},
}
GPU_PLUGINS = {
    "engine": {KERNELS + "libgeneric.dll", KERNELS + "libr4d.dll"},
    "ktq": {"share/radiance-ktq/kernels/" + name + ".dll" for name in (
        "ktqi", "libr4d_heph", "libr4d_nemochonk", "libr4d_museglimmer",
        "libr4d_bailing", "libr4d_hy4flash")},
    "nemochonk": {KERNELS + "nano_r4d.dll"},
    "nemosand": {KERNELS + "sand_mem.dll"},
    "pearcenator": {KERNELS + "pearce_r4d.dll"},
    "mesh": {"share/radiance-mesh/kernels/libr4d_mesh.dll"},
    "qwen4": {"share/radiance-qwen4/kernels/libr4d_qwen4.dll"},
    "ernie55": {"share/radiance-ernie55/kernels/libr4d_ernie55.dll"},
}
PLUGIN_OWNERS = {path: cid for table in (COMMON_PLUGINS, GPU_PLUGINS, FAMILY_EXTRAS)
                 for cid, paths in table.items() for path in paths}
# Older packages kept provider readers in the stock home. Match each
# reserved DLL name to one canonical location, including on Windows.
def _old_path(path):
    return path.replace("share/radiance-ktq/", "share/radiance/")


PROVIDER_DLLS = {p.rsplit("/", 1)[1].lower(): p for p, owner in PLUGIN_OWNERS.items()
                 if owner == "ktq" and p.startswith("share/radiance-")}
OLD_OWNERS = {_old_path(path): cid for path, cid in PLUGIN_OWNERS.items()}
CATALOG_LIBEXEC = frozenset((
    "libexec/brilliance/recommended.json",
    "libexec/brilliance/model-catalog.json",
    "libexec/brilliance/repo-aliases.json",
))
UPDATER_FILES = frozenset(("Updater.exe", "libexec/brilliance/update.ps1"))
EXACT_OWNERS = {path: owner for owner, paths in {
    "updater": UPDATER_FILES, "catalog": CATALOG_LIBEXEC,
    "desktop": DESKTOP_NOTICES | {"Brilliance Desktop.exe", "bin/BrillianceDashboard.exe",
                                  "bin/WebView2Loader.dll", "tools/dashboard.ps1"},
    "betterbench": BETTERBENCH_NOTICES, "ffmpeg": FFMPEG_FILES,
}.items() for path in paths}
# Order matters: BetterBench's bundled packages precede the general Python runtime.
PREFIX_OWNERS = {
    "dashboard/": "desktop", "profiles/": "catalog",
    **{"runtime/python/Lib/site-packages/" + name: "betterbench"
       for name in ("betterbench/", "numpy/", "numpy.libs/", "numpy-")},
    "runtime/python/": "python", "tools/upi/": "upi", "tools/goose/": "goose",
}
FFMPEG_DLL = r"bin/(avcodec|avformat|avutil|swresample|swscale)-[0-9]+\.dll"

# Essential files each shared component must actually own (CPU and GPU layouts).
ESSENTIAL_FILES = {
    "engine": ("bin/radiance.exe", "serve.ps1"),
    "desktop": ("Brilliance Desktop.exe", "dashboard/dashboard.py"),
    "updater": ("Updater.exe", "libexec/brilliance/update.ps1"),
    "catalog": ("profiles/catalog.json",),
    "python": ("runtime/python/python.exe",),
    "ktq": ("share/radiance-ktq/architectures/qwen4_ktq.dll",),
    "betterbench": ("runtime/python/Lib/site-packages/betterbench/__init__.py",),
    "ffmpeg": ("bin/avcodec-62.dll",),
    "upi": (UPI_EXE, "tools/upi/LICENSE.txt"),
    "goose": ("tools/goose/goose-acp.exe",),
}

ABI_CONTRACT = {"abi": dict(ENGINE_ABI)}
COMPATIBILITY = {
    "engine": {"engine_api": ENGINE_API, "catalog_schema": CATALOG_SCHEMA, **ABI_CONTRACT},
    "desktop": {"engine_api": ENGINE_API},
    "updater": {"engine_api": ENGINE_API},
    "catalog": {"catalog_schema": CATALOG_SCHEMA, "engine_api": ENGINE_API},
    "python": {"engine_api": ENGINE_API},
    "ktq": {"engine_api": ENGINE_API, **ABI_CONTRACT},
    "betterbench": {"engine_api": ENGINE_API},
    "ffmpeg": {"engine_api": ENGINE_API},
    "upi": {"engine_api": ENGINE_API},
    "goose": {"engine_api": ENGINE_API},
}
for _family in FAMILY_IDS:
    COMPATIBILITY[_family] = {"engine_api": ENGINE_API, **ABI_CONTRACT}

CONTRACTS = {"engine_api": ENGINE_API, "catalog_schema": CATALOG_SCHEMA, "abi": dict(ENGINE_ABI)}


def _check_path(path):
    if not isinstance(path, str) or not path:
        raise ValueError("manifest path must be a non-empty string")
    if (path.startswith("/") or path.endswith("/") or "\\" in path or ":" in path
            or any(part in ("", ".", "..") for part in path.split("/"))):
        raise ValueError(f"invalid manifest path {path!r}")


def _content_hash(files, paths):
    """SHA256 over the sorted owned path + manifest.files digest pairs."""
    sha = hashlib.sha256()
    for path in sorted(paths):
        if path not in files:
            raise ValueError(f"component content hash references missing file {path}")
        sha.update(path.encode("utf-8"))
        sha.update(b"\0")
        sha.update(files[path].encode("ascii"))
        sha.update(b"\0")
    return sha.hexdigest()


def package_targets(manifest):
    """Windows ships a CPU package or one GPU package covering both RDNA4 chips."""
    package = manifest.get("package", "")
    toolchain = manifest.get("toolchain", {})
    if not isinstance(package, str) or not isinstance(toolchain, dict):
        raise ValueError("invalid package or toolchain")
    cpu = package.endswith("-cpu")
    targets = toolchain.get("gpu_targets")
    expected = [] if cpu else sorted(GPU_TARGETS)
    if targets is not None and targets not in (expected, expected[::-1]):
        raise ValueError("toolchain.gpu_targets disagrees with package variant")
    return tuple(targets if targets is not None else expected[::-1])


def _core_ids(manifest, *, building=False):
    if "handoff" in manifest:
        raise ValueError("a legacy handoff is not an installed edition")
    edition = manifest.get("edition", "full")
    if edition not in ("full", "server"):
        raise ValueError("unknown package edition")
    package = manifest.get("package", "")
    if edition == "server":
        suffixes = ("-win64-server", "-win64-server-cpu")
    else:
        suffixes = ("-win64-full", "-win64-cpu")
        # The original Full name is valid only for pre-edition installs.
        if not building and "edition" not in manifest:
            suffixes += ("-win64",)
    unnamed_legacy = not building and "edition" not in manifest and "package" not in manifest
    if not unnamed_legacy and (not isinstance(package, str) or not package.endswith(suffixes)):
        raise ValueError("package name disagrees with edition")
    files = manifest.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("manifest.files must be an object")
    if (building or "upi" in manifest) and VERIFIED_MODELS not in files:
        raise ValueError(f"missing {VERIFIED_MODELS}")
    if edition == "full":
        # Only the reader supports the older Full layouts, including schema 2
        # with Goose. Never infer an old layout from invalid upi provenance.
        if "upi" not in manifest and not building:
            if any(isinstance(p, str) and p.replace("\\", "/").lower().startswith("tools/upi/") for p in files):
                raise ValueError("missing upi provenance")
            return GOOSE_CORE_IDS
        if not files.get(UPI_EXE) or manifest.get("upi") != {
                "version": UPI_VERSION, "sha256": files[UPI_EXE]}:
            raise ValueError("invalid upi provenance")
        if "goose" in manifest or "goose_scheduler" in manifest or any(
                isinstance(p, str) and re.match(GOOSE_PATH, p, re.I) for p in files):
            raise ValueError("unexpected Goose payload or provenance in upi package")
        return CORE_IDS
    if "variant" in manifest or any(key in manifest for key in (*FULL_ONLY_IDS, "goose_scheduler")):
        raise ValueError("unexpected Server variant or Full provenance")
    if not all(p in files for p in SERVER_REQUIRED):
        raise ValueError("Server requires the launcher and support files")
    for path in files:
        _check_path(path)
        if re.search(FULL_ONLY_PATH, path, re.I):
            raise ValueError(f"Full-only file in Server: {path}")
    return SERVER_IDS


def _check_payload(manifest, groups, *, split=True):
    """Require complete provider packages even if the manifest was rehashed."""
    targets = package_targets(manifest)
    for cid in ("engine", "ktq") + FAMILY_IDS:
        want = COMMON_PLUGINS.get(cid, set()) | FAMILY_EXTRAS.get(cid, set())
        gpu = GPU_PLUGINS.get(cid, set())
        if targets:
            want |= gpu
        if manifest.get("edition") == "server":
            want.discard("share/radiance/quantizers/libquant.dll")
        if not split:
            want = {_old_path(p) for p in want}
        got = set(groups.get(cid, ()))
        if cid == "engine":
            # All other stock rows are checked by the source package audit.
            got &= want | gpu
        if want != got:
            raise ValueError(f"component {cid} payload mismatch: missing {sorted(want - got)}, "
                             f"extra {sorted(got - want)}")


def _check_pins(root):
    """Verify source pins agree with the release baked into this helper."""
    if root is None:
        return
    root = Path(root)
    modules = root / "win/cmake/rank-modules.txt"
    if modules.is_file() and tuple(modules.read_text(encoding="utf-8").splitlines()) != RANK_STEMS:
        raise ValueError("CMake rank module order disagrees with components.py")
    upstream = root / "plugin/ktq/UPSTREAM.md"
    if upstream.is_file():
        match = re.search(r"(?m)^##\s+ktq-([0-9][^\s,]*),", upstream.read_text(encoding="utf-8"))
        if not match:
            raise ValueError("plugin/ktq/UPSTREAM.md has no ktq version pin")
        if match.group(1) != KTQ_VERSION:
            raise ValueError(f"KTQ pin {match.group(1)} disagrees with components.py {KTQ_VERSION}")
    abi_h = root / "abi/rad_abi.h"
    if abi_h.is_file():
        match = re.search(r"(?m)^#define\s+RAD_ABI_VERSION\s+(\d+)u", abi_h.read_text(encoding="utf-8"))
        if not match or int(match.group(1)) != ENGINE_ABI["rad_abi"]:
            raise ValueError("RAD_ABI_VERSION disagrees with components.py")
    sdk_h = root / "abi/brl_plugin_sdk.h"
    if sdk_h.is_file():
        match = re.search(r"(?m)^#define\s+BRL_PLUGIN_ABI_VERSION\s+(\d+)u", sdk_h.read_text(encoding="utf-8"))
        if not match or int(match.group(1)) != ENGINE_ABI["brl_plugin_abi"]:
            raise ValueError("BRL_PLUGIN_ABI_VERSION disagrees with components.py")


def classify(path, *, legacy=False, split=True):
    """Return the single owning component id of a packaged path."""
    _check_path(path)
    if re.search(RETIRED_PATH, path, re.I):
        raise ValueError(f"unexpected provider payload: {path}")
    split = split and not legacy
    canonical = PROVIDER_DLLS.get(path.rsplit("/", 1)[-1].lower())
    if canonical and path != (canonical if split else _old_path(canonical)):
        raise ValueError(f"unexpected provider DLL location: {path}")
    lower = path.lower()
    if lower.startswith("share/radiance-ktq/") and not canonical:
        raise ValueError(f"unexpected provider payload: {path}")
    if path in EXACT_OWNERS:
        return EXACT_OWNERS[path]
    for prefix, owner in PREFIX_OWNERS.items():
        if path.startswith(prefix):
            return owner
    if re.fullmatch(FFMPEG_DLL, path):
        return "ffmpeg"
    owner = (PLUGIN_OWNERS if split else OLD_OWNERS).get(path)
    if owner and (not legacy or owner == "ktq"):
        return owner
    for family in PRIVATE_HOMES:
        if path.startswith("share/radiance-" + family + "/"):
            return family
    # engine/ shared modules, HIP runtime, brt supervisor, stock radiance payload,
    # libexec scripts, tools, docs and licenses stay with engine.
    return "engine"


def _version(manifest, cid, providers=PROVIDER_VERSIONS):
    release = manifest.get("brilliance", "")
    if cid == "engine":
        return release
    if cid == "ktq":
        return providers["ktq"]
    if cid in FIXED_VERSIONS:
        return FIXED_VERSIONS[cid]
    if cid == "betterbench":
        info = manifest.get("betterbench", {})
        return info.get("version", "") if isinstance(info, dict) else ""
    if cid == "ffmpeg":
        info = manifest.get("ffmpeg")
        archive = info.get("archive") if isinstance(info, dict) else None
        match = re.search(r"ffmpeg-(\d+\.\d+\.\d+)", archive) if isinstance(archive, str) else None
        return match.group(1) if match else ""
    if cid == "python":
        toolchain = manifest.get("toolchain")
        archives = toolchain.get("archives") if isinstance(toolchain, dict) else None
        if isinstance(archives, dict):
            for name in archives:
                match = re.match(r"cpython-(\d+\.\d+\.\d+)\+", name)
                if match:
                    return match.group(1)
        return ""
    return release + "-" + cid


def _requires(manifest, cid, *, providers=PROVIDER_VERSIONS, legacy_items=None):
    if cid == "engine":
        return {}
    deps = {"engine": "==" + _version(manifest, "engine")}
    if cid == "betterbench":
        version = _version(manifest, "python")
        if legacy_items is not None and not version:
            version = legacy_items["python"]["version"]
        deps["python"] = "==" + version
    if legacy_items is None:
        for dep in SHARED_DEPENDENCIES.get(cid, ()):
            deps[dep] = "==" + _version(manifest, dep, providers)
    return {key: deps[key] for key in sorted(deps)}


def rank_images(manifest, *, current=False, gpu=False):
    """Validate the private rank inventory and return the images a selector must find on disk."""
    files = manifest["files"]
    runtime = manifest.get("brilliance_runtime")
    cpu = str(manifest.get("package", "")).endswith("-cpu")
    private = {p for p in files if RANK_FILE.search(p)}
    schema = runtime.get("schema") if isinstance(runtime, dict) else None
    legacy = {RANK_ENGINE, "bin/radiance.map", "bin/brl_engine.map"}
    split = current or schema == 4 or bool(private - legacy) or (cpu and RANK_ENGINE in private)
    dlls = (RANK_ENGINE,) if RANK_ENGINE in private or schema == 3 else ()
    if split:
        dlls = RANK_DLLS
    allowed = set(dlls)
    if manifest.get("edition", "full") == "full":
        allowed.update(RANK_MAPS[:1 + len(dlls)])
    # A rollback can predate the map requirement.
    if private - allowed or (split and private != allowed):
        raise ValueError("missing or unexpected rank files: " + ", ".join(sorted(private ^ allowed)))
    images = ["bin/radiance.exe", *dlls]
    if cpu:
        if "brilliance_runtime" in manifest or any(p.lower().startswith("runtime/brt/") for p in files):
            raise ValueError("CPU package includes a supervisor runtime")
    elif gpu or "brilliance_runtime" in manifest or dlls:
        expected = dict(schema=2, mode="integrated", device="brt-hip", supervisor="runtime/brt/radiance.exe",
                        rank=images[0], source_commit=manifest.get("source_commit"))
        if dlls:
            expected.update(schema=3, engine=RANK_ENGINE)
        if split:
            expected.update(schema=4, modules=list(RANK_MODULES))
        if (type(schema) is not int or runtime != expected
                or not isinstance(expected["source_commit"], str) or not expected["source_commit"]):
            raise ValueError("invalid runtime schema, module order or identity")
        images.append(expected["supervisor"])
    hashes = set()
    for path in images:
        digest = files.get(path)
        if not isinstance(digest, str) or not SHA256.fullmatch(digest) or digest in hashes:
            raise ValueError(f"missing, invalid or duplicate image hash for {path}")
        hashes.add(digest)
    return images


def product_for(path):
    """Owner in the assembled installation, independent of the internal ABI inventory."""
    _check_path(path)
    first = path.partition("/")[0].rstrip(" .").casefold()
    if first in INSTALL_STATE or first in ("manifest.json", "components"):
        raise ValueError(f"reserved product manifest path: {path}")
    if path in UPDATER_FILES:
        return "updater"
    if re.search(PRODUCT_DESKTOP, path, re.I):
        return "desktop"
    if re.search(PRODUCT_DIAGNOSTICS, path, re.I):
        return "diagnostics"
    return "server"


def product_manifests(manifest):
    """Return the root index and canonical bytes for each independently owned file set."""
    version = manifest["brilliance"]
    files = manifest["files"]
    ids = ("server", "updater") if manifest.get("edition") == "server" else (
        "server", "diagnostics", "desktop", "updater")
    if MANAGER in files:
        for path in MANAGED_ENTRIES:
            if path not in files:
                raise ValueError(f"missing Server product entry point: {path}")
    groups = {key: [] for key in ids}
    for path in files:
        if path.lower().startswith("components/"):
            continue
        owner = product_for(path)
        if owner not in groups:
            raise ValueError(f"unexpected {owner} file in Server: {path}")
        groups[owner].append(path)
    index, receipts = {}, {}
    for key, paths in groups.items():
        if not paths:
            raise ValueError(f"empty product: {key}")
        name = f"components/{key}/MANIFEST.json"
        info = {"version": version, "manifest": name, "individual_updates": False,
                "requires": {"server": "==" + version} if key == "diagnostics" else {},
                "content": _content_hash(files, paths)}
        index[key] = info
        receipt = dict(info, schema=1, id=key, paths=sorted(paths))
        if key != "updater":
            receipt["engine_api"] = ENGINE_API
        receipts[name] = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    return index, receipts


def _receipt_files(files):
    if not isinstance(files, dict):
        raise ValueError("manifest.files must be an object")
    return {p: h for p, h in files.items() if p.lower().startswith("components/")}


def _products(manifest):
    index, receipts = product_manifests(manifest)
    if _receipt_files(manifest["files"]) != {
            p: hashlib.sha256(data).hexdigest() for p, data in receipts.items()}:
        raise ValueError("missing, unexpected or stale product manifests")
    return index


def check_product_stage(stage, manifest):
    """Check disk receipts even when the caller has only validated the root inventory."""
    index, receipts = product_manifests(manifest)
    if index != manifest["components"].get("products"):
        raise ValueError("product inventory mismatch")
    for path, data in receipts.items():
        if (stage / path).read_bytes() != data:
            raise ValueError(f"product manifest differs: {path}")


def write_product_stage(stage, manifest):
    _, receipts = product_manifests(manifest)
    files = manifest["files"]
    if _receipt_files(files).keys() - receipts.keys():
        raise ValueError("unexpected product manifest path")
    for path, data in receipts.items():
        target = stage / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files[path] = hashlib.sha256(data).hexdigest()


def build_components(manifest, root=None):
    """Generate the deterministic ``components`` entry for a MANIFEST.json dict."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("manifest.files must be an object")
    files = manifest["files"]
    for path, digest in files.items():
        _check_path(path)
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError(f"invalid SHA256 for {path}")
    _check_pins(root)
    if "verified_inputs" in manifest or "developer_inputs" in manifest:
        rank_images(manifest, current=True)
    if manifest.get("upstream") != UPSTREAM_PIN:
        raise ValueError("unsupported Radiance upstream pin")
    core = _core_ids(manifest, building=True)
    groups = {cid: [] for cid in ALL_IDS}
    for path in files:
        groups[classify(path)].append(path)
    _check_payload(manifest, groups)
    for cid in core:
        missing = [p for p in ESSENTIAL_FILES[cid] if p not in groups[cid]]
        if missing:
            raise ValueError(f"component {cid} is missing essential files: {', '.join(missing)}")
    items = {}
    for cid in ALL_IDS:
        paths = sorted(groups[cid])
        if not paths:
            continue
        version = _version(manifest, cid)
        if not isinstance(version, str) or not version:
            raise ValueError(f"missing version pin for component {cid}")
        items[cid] = {
            "version": version,
            "requires": _requires(manifest, cid),
            "compatibility": copy.deepcopy(COMPATIBILITY[cid]),
            "paths": paths,
            "content": _content_hash(files, paths),
        }
    return {
        "schema": 2,
        **({"products": _products(manifest)} if _receipt_files(files) else {}),
        "individual_updates": False,
        "providers": dict(PROVIDERS),
        "provider_versions": dict(PROVIDER_VERSIONS),
        "engine_api": ENGINE_API,
        "catalog_schema": CATALOG_SCHEMA,
        "abi": dict(ENGINE_ABI),
        "items": items,
    }


def _check_constraint(version, constraint):
    if not isinstance(constraint, str) or not constraint.startswith("=="):
        raise ValueError(f"unsupported version constraint {constraint!r}")
    if version != constraint[2:]:
        raise ValueError(f"required version {constraint[2:]}, found {version}")


def validate_manifest(manifest):
    """Validate the component contract; raise ValueError on any violation.

    A manifest without ``components`` is a legacy installation and is accepted.
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    core = _core_ids(manifest)
    if "components" not in manifest:
        if _receipt_files(manifest.get("files", {})):
            raise ValueError("orphan product manifests")
        if manifest.get("edition") == "server":
            raise ValueError("Server requires a schema 2 component contract")
        if "upi" in manifest:
            raise ValueError("upi requires a schema 2 component contract")
        return
    release = manifest.get("brilliance")
    if not isinstance(release, str) or not release:
        raise ValueError("manifest.brilliance must be a non-empty string")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest.files must be an object")
    seen_case = {}
    for path, digest in files.items():
        _check_path(path)
        folded = path.casefold()
        if folded in seen_case:
            raise ValueError(f"duplicate path (case-insensitive): {seen_case[folded]} and {path}")
        seen_case[folded] = path
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError(f"invalid SHA256 for {path}")
    comp = manifest["components"]
    if not isinstance(comp, dict):
        raise ValueError("components must be an object")
    if type(comp.get("schema")) is not int or comp["schema"] not in (1, 2):
        raise ValueError("unsupported components schema")
    if comp.get("individual_updates") is not False:
        raise ValueError("individual_updates must be disabled (false)")
    # A missing providers field selects the original schema 1 ownership rules.
    # Its ID allowlist excludes every newly separated component.
    split = comp["schema"] == 2
    if manifest.get("edition") == "server" and not split:
        raise ValueError("Server requires a schema 2 component contract")
    if "upi" in manifest and not split:
        raise ValueError("upi requires a schema 2 component contract")
    if "products" in comp or _receipt_files(files):
        products = comp.get("products")
        if not split or products != _products(manifest) or any(
                p["individual_updates"] is not False for p in products.values()):
            raise ValueError("invalid product inventory")
    legacy = not split and "providers" not in comp
    if not legacy and comp.get("providers") != PROVIDERS:
        raise ValueError("invalid components.providers mapping")
    versions = PRIOR_PROVIDER_VERSIONS
    if split:
        if manifest.get("upstream") != UPSTREAM_PIN:
            raise ValueError("unsupported Radiance upstream pin")
        if comp.get("provider_versions") == PROVIDER_VERSIONS:
            versions = PROVIDER_VERSIONS
        elif comp.get("provider_versions") != PRIOR_PROVIDER_VERSIONS:
            raise ValueError("unsupported provider versions")
    allowed = LEGACY_IDS if legacy else core + FAMILY_IDS
    for key in ("engine_api", "catalog_schema"):
        if type(comp.get(key)) is not int or comp[key] != CONTRACTS[key]:
            raise ValueError(f"unsupported {key}: {comp.get(key)!r}")
    if (not isinstance(comp.get("abi"), dict) or any(
            type(comp["abi"].get(k)) is not int or comp["abi"].get(k) != v
            for k, v in ENGINE_ABI.items()) or set(comp["abi"]) != set(ENGINE_ABI)):
        raise ValueError("unsupported abi contract")
    items = comp.get("items")
    if not isinstance(items, dict) or not items:
        raise ValueError("components.items must be a non-empty object")
    for cid, item in items.items():
        if cid not in allowed:
            raise ValueError(f"unknown component {cid!r}")
        if not isinstance(item, dict):
            raise ValueError(f"component {cid} must be an object")
        if "files" in item or "hashes" in item:
            raise ValueError(f"component {cid} must not duplicate file hashes")
        version = item.get("version")
        if not isinstance(version, str) or not version:
            raise ValueError(f"component {cid} has no version")
        requires = item.get("requires")
        if not isinstance(requires, dict) or bool(requires) == (cid == "engine"):
            raise ValueError(f"component {cid} has invalid requires")
        compatibility = item.get("compatibility")
        if not isinstance(compatibility, dict):
            raise ValueError(f"component {cid} compatibility must be an object")
        for key, value in compatibility.items():
            if (key not in CONTRACTS or comp.get(key) != value
                    or type(value) is not type(comp[key])
                    or (key == "abi" and any(type(n) is not int for n in value.values()))):
                raise ValueError(f"component {cid} incompatible contract {key}: {value!r}")
        for key, expected in COMPATIBILITY[cid].items():
            if compatibility.get(key) != expected:
                raise ValueError(f"component {cid} missing contract {key}")
        if not legacy and compatibility != COMPATIBILITY[cid]:
            raise ValueError(f"component {cid} has unexpected compatibility fields")
        paths = item.get("paths")
        if (not isinstance(paths, list) or not paths
                or any(not isinstance(p, str) for p in paths)
                or paths != sorted(set(paths))):
            raise ValueError(f"component {cid} paths must be a sorted unique list")
        if any(p not in files for p in paths):
            continue  # reported below with the exact missing path
        if item.get("content") != _content_hash(files, paths):
            raise ValueError(f"component {cid} content hash disagrees with manifest.files")
    seen = {}
    for cid, item in items.items():
        for path in item["paths"]:
            _check_path(path)
            if path not in files:
                raise ValueError(f"component {cid} owns missing file {path}")
            if path in seen:
                raise ValueError(f"duplicate ownership of {path}: {seen[path]} and {cid}")
            owner = classify(path, legacy=legacy, split=split)
            if owner != cid:
                raise ValueError(f"component {cid} owns path owned by {owner}: {path}")
            seen[path] = cid
    unowned = sorted(set(files) - set(seen))
    if unowned:
        raise ValueError(f"unowned manifest files: {unowned[0]} (+{len(unowned) - 1})")
    for cid in core:
        if cid not in items:
            raise ValueError(f"missing required component {cid}")
        required = ESSENTIAL_FILES[cid]
        missing = [p for p in required if seen.get(p if split else _old_path(p)) != cid]
        if missing:
            raise ValueError(f"component {cid} lacks essential files: {', '.join(missing)}")
    if items["engine"]["version"] != release:
        raise ValueError("engine version disagrees with manifest.brilliance")
    if not legacy:
        _check_payload(manifest, {cid: item["paths"] for cid, item in items.items()}, split=split)
    for cid, item in items.items():
        if not legacy and item["version"] != _version(manifest, cid, versions):
            raise ValueError(f"component {cid} version disagrees with package pin")
        expected = _requires(manifest, cid, providers=versions, legacy_items=items if legacy else None)
        if item["requires"] != expected:
            raise ValueError(f"component {cid} has invalid required dependencies")
        for dep, constraint in item["requires"].items():
            if dep not in items:
                raise ValueError(f"component {cid} requires absent {dep}")
            _check_constraint(items[dep]["version"], constraint)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate or check MANIFEST.json components")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", help="staged package directory")
    action.add_argument("--modules", choices=("desktop", "server"), help="print management files for staging")
    parser.add_argument("--root", help="source checkout root (for pin checks)")
    parser.add_argument("--check", action="store_true", help="verify without rewriting")
    args = parser.parse_args(argv)
    if args.modules:
        names = SHARED_MODULES if args.modules == "desktop" else SERVER_MODULES
        print(*names, sep="\n")
        return 0
    stage = Path(args.stage)
    root = args.root
    if root is None:
        candidate = Path(__file__).resolve().parents[2]
        if (candidate / "plugin/ktq/UPSTREAM.md").is_file():
            root = candidate
    manifest_path = stage / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not args.check:
        write_product_stage(stage, manifest)
    expected = build_components(manifest, root)
    if manifest.get("components") != expected:
        if args.check:
            raise ValueError("components block disagrees with regenerated contract")
        manifest["components"] = expected
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8", newline="\n")
    saved = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    validate_manifest(saved)
    check_product_stage(stage, saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
