"""Build the versioned Brilliance model catalog from the source data and packaged profiles.

Usage (from the repository root, stdlib only, no Desktop imports):

    python -I -B win/tools/model_catalog.py --stage <stage>
    python -I -B win/tools/model_catalog.py --stage <stage> --check

`<stage>` is a staged package directory carrying `profiles/*.yaml` and
`libexec/brilliance/recommended.json`. The source JSON defaults to
`win/libexec/model-catalog.json` (override with --source for tests).

The source JSON owns the known download sizes, checksums, local_dir, KTQ minimum
and provider policy by exact profile stem. Required extensions must be available.
Auto extensions are eligible when requested or detected, never forced by the catalog.
Experimental modes describe opt-ins. Omitted source lists expand to empty arrays.
The packaged YAMLs and `recommended.json` remain the authoritative inputs for profile
content and first-run recommendations. Neither is rewritten.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN))
try:
    from engine import profile_index
finally:
    sys.path.pop(0)

DEFAULT_SOURCE = WIN / "libexec" / "model-catalog.json"
SCHEMA = 1
ENGINE_API = 1
SOURCE_KEYS = {"schema", "version", "downloads", "variants", "provider_aliases", "profile_providers"}
PROVIDERS = {"radiance", "ktq"}
DEPENDENCY_LISTS = ("required_extensions", "optional_extensions", "experimental_modes")
# Check explicit launcher inputs independently of the profile assignments. Stock
# GLM, SpecHub and Relic belong to Radiance. KTQ owns its delta libraries, but
# nano_r4d comes from NemoChonk even for KTQ, NemoSand and shadow architectures.
EXTENSION_KERNELS = {
    "libr4d_ernie55": "ernie55", "libr4d_qwen4": "qwen4", "libr4d_mesh": "mesh",
    "nano_r4d": "nemochonk", "sand_mem": "nemosand", "pearce_r4d": "pearcenator",
}
EXTENSIONS = set(EXTENSION_KERNELS.values()) | {"looper", "nemotronnano", "tp4lab"}
KTQ_KERNELS = {"ktqi", "libr4d_heph", "libr4d_nemochonk", "libr4d_museglimmer",
               "libr4d_bailing", "libr4d_hy4flash"}
DOWNLOAD_REQUIRED = {"repo", "revision", "file", "bytes"}
DOWNLOAD_OPTIONAL = {"local_dir", "sha256", "min_ktq"}
FETCH_KINDS = {"", "draft", "sidecar", "template", "adapter"}

REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
REV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MIN_KTQ_RE = re.compile(r"^r?\d+\.\d+(?:\.\d+)?$")
VARIANT_RE = re.compile(r"^[a-z0-9]+$")
VERSION_RE = re.compile(r"^\d+(?:\.\d+)+$")
FETCH_RE = re.compile(
    r"^\s*#\s*brilliance-fetch(?P<kind>-[a-z]+)?\s*:\s*(?P<spec>.*?)\s*$"
)
TITLE_RE = re.compile(
    r"^\s*#\s*Brilliance(?:\s+\w+)?\s+profile\b(?:\s*\([^)]*\))?\s*(?::|for\s+)?(?P<title>\S.*?)\s*$",
    re.I,
)
PLUGIN_RE = re.compile(r"^\s*#\s*brilliance-plugin:\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*$")
TP_RE = re.compile(r"^    tp:\s*(\d+)\s*$")
KERNELS_RE = re.compile(r"^  kernels:\s*(.+?)\s*$")
MODEL_NAME_RE = re.compile(r"^  ([a-zA-Z0-9_.-]+):\s*(?:#.*)?$")
LOOPER_RE = re.compile(r"""^\s+looper-mode:\s*["']?([\w-]+)""")
PIPELINE_RE = re.compile(r"^\s*#\s*brilliance-env:.*\bRADIANCE_PIPE_REQUIRED=1\b")


class CatalogError(Exception):
    """Bad input or a stage that does not match the catalog."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _require_fields(obj, required, allowed, where):
    if not isinstance(obj, dict):
        raise CatalogError(f"{where}: expected an object")
    missing = sorted(required - obj.keys())
    if missing:
        raise CatalogError(f"{where}: missing {', '.join(missing)}")
    extra = sorted(obj.keys() - allowed)
    if extra:
        raise CatalogError(f"{where}: unexpected keys {', '.join(extra)}")


def _check_relpath(value, where, *, allow_empty=False):
    """A relative, traversal-free file or local_dir path (POSIX or Windows separators)."""
    if not isinstance(value, str):
        raise CatalogError(f"{where}: expected a string")
    if not value:
        if allow_empty:
            return ""
        raise CatalogError(f"{where}: empty path")
    if "\x00" in value or any(c in value for c in "?#") or value.endswith(("/", "\\")):
        raise CatalogError(f"{where}: malformed path {value!r}")
    if re.match(r"^[A-Za-z]:", value) or value.startswith(("/", "\\")):
        raise CatalogError(f"{where}: absolute path {value!r}")
    parts = re.split(r"[\\/]+", value)
    if any(part in ("", ".", "..") for part in parts):
        raise CatalogError(f"{where}: traversal or empty segment in {value!r}")
    return "/".join(parts)


def _check_download(entry, where):
    _require_fields(entry, DOWNLOAD_REQUIRED, DOWNLOAD_REQUIRED | DOWNLOAD_OPTIONAL, where)
    repo, rev, file_, nbytes = entry["repo"], entry["revision"], entry["file"], entry["bytes"]
    if not isinstance(repo, str) or not REPO_RE.match(repo):
        raise CatalogError(f"{where}: malformed repo {repo!r}")
    if not isinstance(rev, str) or not REV_RE.match(rev) or ".." in rev:
        raise CatalogError(f"{where}: malformed revision {rev!r}")
    file_ = _check_relpath(file_, f"{where}.file")
    if not _is_int(nbytes) or nbytes <= 0:
        raise CatalogError(f"{where}: bytes must be a positive integer")
    if "local_dir" in entry:
        entry["local_dir"] = _check_relpath(entry["local_dir"], f"{where}.local_dir")
    if "sha256" in entry and (not isinstance(entry["sha256"], str) or not SHA_RE.match(entry["sha256"])):
        raise CatalogError(f"{where}: sha256 must be 64 lowercase hex digits")
    if "min_ktq" in entry and (not isinstance(entry["min_ktq"], str) or not MIN_KTQ_RE.match(entry["min_ktq"])):
        raise CatalogError(f"{where}: malformed min_ktq {entry['min_ktq']!r}")
    return {"repo": repo, "revision": rev, "file": file_, "bytes": nbytes,
            **{k: entry[k] for k in ("local_dir", "sha256", "min_ktq") if k in entry}}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"source: duplicate key {key!r}")
        result[key] = value
    return result


def _check_providers(raw):
    if raw["provider_aliases"] != {}:
        raise CatalogError("source.provider_aliases: expected an empty object")
    rows = raw["profile_providers"]
    if not isinstance(rows, dict) or not rows:
        raise CatalogError("source.profile_providers: expected a non-empty object")
    for name, row in rows.items():
        where = f"source.profile_providers.{name}"
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
            raise CatalogError(f"{where}: invalid profile stem")
        _require_fields(row, {"provider"}, {"provider", *DEPENDENCY_LISTS}, where)
        if not isinstance(row["provider"], str) or row["provider"] not in PROVIDERS:
            raise CatalogError(f"{where}: unknown provider")
        for key in DEPENDENCY_LISTS:
            values = row.get(key, [])
            if (not isinstance(values, list)
                    or any(not isinstance(v, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", v) for v in values)
                    or len(values) != len(set(values))):
                raise CatalogError(f"{where}.{key}: expected unique identifiers")
        required, optional = set(row.get("required_extensions", [])), set(row.get("optional_extensions", []))
        if required - EXTENSIONS or optional - {"qwen4", "pearcenator"}:
            raise CatalogError(f"{where}: unknown or ineligible extension")
        if optional and (required or row["provider"] != "radiance" or len(optional) != 1):
            raise CatalogError(f"{where}: incompatible optional extension")


def load_source(path):
    """Read and validate the compact source catalog; returns a normalized dict."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise CatalogError(f"cannot read source {path}: {exc}") from exc
    _require_fields(raw, SOURCE_KEYS, SOURCE_KEYS, "source")
    if not _is_int(raw["schema"]) or raw["schema"] != SCHEMA:
        raise CatalogError("source: schema must be 1")
    if not isinstance(raw["version"], str) or not VERSION_RE.match(raw["version"]):
        raise CatalogError(f"source: malformed version {raw['version']!r}")
    if not isinstance(raw["downloads"], list) or not raw["downloads"]:
        raise CatalogError("source: downloads must be a non-empty list")
    if not isinstance(raw["variants"], dict) or not raw["variants"]:
        raise CatalogError("source: variants must be a non-empty object")
    _check_providers(raw)

    downloads = []
    seen = set()
    local_dirs = set()
    for i, entry in enumerate(raw["downloads"]):
        norm = _check_download(entry, f"source.downloads[{i}]")
        # One pinned (repo, revision, file) resolves to exactly one known size/checksum set.
        key = (norm["repo"], norm["revision"], norm["file"])
        if key in seen:
            raise CatalogError(f"source.downloads[{i}]: duplicate download {key}")
        seen.add(key)
        if "local_dir" in norm:
            if norm["local_dir"] in local_dirs:
                raise CatalogError(f"source.downloads[{i}]: duplicate local_dir {norm['local_dir']!r}")
            local_dirs.add(norm["local_dir"])
        downloads.append(norm)

    variants = {}
    for key, value in raw["variants"].items():
        if not isinstance(key, str) or not VARIANT_RE.match(key) or not isinstance(value, str):
            raise CatalogError(f"source.variants: malformed variant {key!r}")
        variants[key] = value
    return {"schema": SCHEMA, "version": raw["version"], "downloads": downloads, "variants": variants,
            "provider_aliases": raw["provider_aliases"], "profile_providers": raw["profile_providers"]}


def render(data):
    """Deterministic JSON text (LF endings, no BOM, predictable key order)."""
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _recommendations(stage):
    path = stage / "libexec" / "brilliance" / "recommended.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise CatalogError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise CatalogError(f"{path}: expected an object")
    first_test = raw.get("first_test")
    if not isinstance(first_test, dict) or not isinstance(first_test.get("profile"), str):
        raise CatalogError(f"{path}: first_test.profile is required")
    recommended = raw.get("recommended")
    if not isinstance(recommended, list) or not recommended:
        raise CatalogError(f"{path}: recommended must be a non-empty list")
    for i, entry in enumerate(recommended):
        if not isinstance(entry, dict) or not isinstance(entry.get("profile"), str):
            raise CatalogError(f"{path}: recommended[{i}].profile is required")
    suggested = raw.get("suggested", {})
    if not isinstance(suggested, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                             for k, v in suggested.items()):
        raise CatalogError(f"{path}: suggested must be an object of string keys and values")
    return {"first_test": first_test, "recommended": recommended, "suggested": suggested}


def _fetch_spec(spec, where):
    """Parse `<owner/repo> <revision> [<file>] [[archived]]`, matching serve.ps1's Get-FetchSpec."""
    fields = spec.split()
    if len(fields) < 2 or len(fields) > 4:
        raise CatalogError(f"{where}: not '# brilliance-fetch[-kind]: <owner/repo> <revision> [<file>]'")
    repo, rev = fields[0], fields[1]
    if not REPO_RE.match(repo) or not REV_RE.match(rev) or ".." in rev:
        raise CatalogError(f"{where}: malformed repo or revision")
    file_ = None
    if len(fields) >= 3 and fields[2] != "[archived]":
        file_ = _check_relpath(fields[2], f"{where}.file")
    archived = False
    if fields[-1] == "[archived]":
        if len(fields) < 4:
            raise CatalogError(f"{where}: [archived] needs a file")
        archived = True
    if len(fields) == 4 and not archived:
        raise CatalogError(f"{where}: unexpected fourth field {fields[3]!r}")
    return {"repo": repo, "revision": rev, "file": file_, "archived": archived}


def parse_profile(path):
    """Extract only the data the catalog needs from a packaged profile YAML."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise CatalogError(f"cannot read profile {path}: {exc}") from exc
    title = None
    plugins = []
    kernels = []
    models = []
    looper_mode = None
    pipeline = False
    tp = None
    in_models = False
    in_first_model = False
    fetches = []
    for lineno, line in enumerate(lines, 1):
        where = f"{path.name}:{lineno}"
        m = TITLE_RE.match(line)
        if m and title is None:
            title = m.group("title")
        m = PLUGIN_RE.match(line)
        if m:
            if plugins:
                raise CatalogError(f"{where}: multiple brilliance-plugin directives")
            plugins.append(m.group("name"))
        elif re.match(r"^\s*#\s*brilliance-plugin:", line, re.I):
            raise CatalogError(f"{where}: malformed brilliance-plugin directive")
        m = LOOPER_RE.match(line)
        if m:
            looper_mode = m.group(1)
        if PIPELINE_RE.match(line):
            pipeline = True
        m = KERNELS_RE.match(line)
        if m:
            if kernels:
                raise CatalogError(f"{where}: multiple kernel lists")
            kernels = [k.strip(" \t\"'") for k in m.group(1).split("#")[0].split(",") if k.strip()]
        if line.startswith("models:"):
            in_models, in_first_model = True, True
            continue
        if in_models:
            if line and not line[0].isspace() and not line.startswith("#"):
                in_models, in_first_model = False, False
            elif m := MODEL_NAME_RE.match(line):
                models.append(m.group(1))
            elif in_first_model:
                m = TP_RE.match(line)
                if m:
                    tp = int(m.group(1))
                    in_first_model = False
        m = FETCH_RE.match(line)
        if m:
            kind = (m.group("kind") or "").lstrip("-")
            if kind not in FETCH_KINDS:
                raise CatalogError(f"{where}: unknown fetch kind {kind!r}")
            fetches.append((kind, _fetch_spec(m.group("spec"), where)))
    return {"title": title, "tp": tp, "plugins": plugins, "kernels": kernels, "fetches": fetches,
            "looper_mode": looper_mode, "pipeline": pipeline, "models": models}


def _profile_dependencies(source, stem, parsed, min_ktq, stems):
    """Emit the reviewed assignment, rejecting contradictions with the staged YAML."""
    row = source["profile_providers"].get(stem)
    if row is None:
        raise CatalogError(f"{stem}: missing profile_providers entry")
    provider = row["provider"]
    result = {"provider": provider, **{key: row.get(key, []) for key in DEPENDENCY_LISTS}}
    kernels = set(parsed["kernels"])
    if "q4g_kernels" in kernels:
        raise CatalogError(f"{stem}: unsupported kernel list")
    # A profile with no explicit kernel list can rely on model header detection.
    if (min_ktq or kernels & KTQ_KERNELS) and provider != "ktq":
        raise CatalogError(f"{stem}: KTQ requirement conflicts with provider")
    if provider == "ktq" and kernels and "ktqi" not in kernels:
        raise CatalogError(f"{stem}: explicit KTQ kernel list needs ktqi")

    required = set(result["required_extensions"])
    modes = set(result["experimental_modes"])
    for kernel, extension in EXTENSION_KERNELS.items():
        if (kernel in kernels) != (extension in required):
            raise CatalogError(f"{stem}: {kernel} and required extension {extension} must agree")
    # Coordinated edits to both YAML and catalog can still accidentally
    # restore a retired default. Only explicit, reviewed presets may force
    # performance overlays. User profiles are outside the shipped catalog.
    for extension, mode, presets in (
        ("qwen4", "qwen4-kernels", {"qwen4-35b-2card-df2-fixed-q4p"}),
        ("pearcenator", "pearcenator-prefill", {
            "deepseek41-2card-pearcenator", "deepseek41-4card-pearcenator",
            "deepseek41-4card-pearcenator-v2-equal", "deepseek41-4card-pearcenator-v2-uneven",
            "deepseek41-4card-pearcenator-stream", "deepseek41-4card-pearcenator-v2-equal-stream",
            "deepseek41-4card-pearcenator-v2-uneven-stream",
        }),
    ):
        if ((extension in required) != (mode in modes)
                or (extension in required and (stem not in presets or provider != "radiance"))):
            raise CatalogError(f"{stem}: unreviewed mandatory performance extension {extension}")
    if "nemotronnano" in required and stem != "nemotron-cascade-3-30b-iq4r-1card":
        raise CatalogError(f"{stem}: nemotronnano is reserved for the legacy IQ4R reader")
    if set(parsed["plugins"]) != required & {"mesh", "tp4lab"}:
        raise CatalogError(f"{stem}: brilliance-plugin conflicts with required extensions")
    looper = parsed["looper_mode"]
    if (bool(looper) != ("looper" in required)
            or modes & {"flash-next", "hc-cascade"} != ({looper} if looper else set())):
        raise CatalogError(f"{stem}: Looper extension or mode mismatch")
    if parsed["pipeline"] != ("pp2xtp2" in modes):
        raise CatalogError(f"{stem}: pipeline directive and pp2xtp2 mode must agree")

    # The generated Sandbox runs Radiance and may load different provider
    # families on demand. Keep each model's requirements on its own row.
    members = parsed["models"]
    if len(members) > 1:
        if len(set(members)) != len(members) or stem in members or set(members) - stems:
            raise CatalogError(f"{stem}: invalid fleet profile references")
        result["member_profiles"] = members
    return result


def _download_fields(known, fetched):
    """Fill known fields from the source download; unknown values stay explicit nulls."""
    return {
        "repo": fetched["repo"],
        "revision": fetched["revision"],
        "file": fetched["file"],
        "bytes": known["bytes"] if known else None,
        "local_dir": known.get("local_dir") if known else None,
        "sha256": known.get("sha256") if known else None,
        "min_ktq": known.get("min_ktq") if known else None,
        "archived": fetched["archived"],
    }


def build_catalog(source, stage):
    """Construct the deterministic stage/profiles/catalog.json data."""
    recs = _recommendations(stage)
    profiles_dir = stage / "profiles"
    if not profiles_dir.is_dir():
        raise CatalogError(f"missing profiles directory: {profiles_dir}")
    yaml_paths = sorted(profiles_dir.glob("*.yaml"), key=lambda p: p.name)
    if not yaml_paths:
        raise CatalogError(f"no profile YAMLs in {profiles_dir}")
    stems = {p.stem for p in yaml_paths}
    if len(stems) != len(yaml_paths):
        raise CatalogError("duplicate profile stems")
    for key, entries in (("first_test", [recs["first_test"]["profile"]]),
                         ("recommended", [e["profile"] for e in recs["recommended"]]),
                         ("suggested", list(recs["suggested"].values()))):
        for name in entries:
            if name not in stems:
                raise CatalogError(f"recommended.json {key} names unknown profile {name!r}")

    by_key = {(d["repo"], d["revision"], d["file"]): d for d in source["downloads"]}
    profiles = {}
    for path in yaml_paths:
        parsed = parse_profile(path)
        primary = [spec for kind, spec in parsed["fetches"] if kind == ""]
        if len(primary) > 1:
            raise CatalogError(f"{path.name}: multiple brilliance-fetch lines")
        fetched = primary[0] if primary else None
        known = by_key.get((fetched["repo"], fetched["revision"], fetched["file"])) if fetched else None
        download = _download_fields(known, fetched) if fetched else None
        companions = []
        for kind, spec in parsed["fetches"]:
            if not kind:
                continue
            ck = by_key.get((spec["repo"], spec["revision"], spec["file"]))
            entry = {"kind": kind, **_download_fields(ck, spec)}
            companions.append(entry)
        min_ktq = download["min_ktq"] if download else None
        requirements = {"radiance-ktq": {"min": min_ktq}} if min_ktq else {}
        tp = parsed["tp"]
        title = parsed["title"] or (f"{path.stem} (TP{tp})" if tp is not None else path.stem)
        try:
            display = profile_index.describe_yaml(path.stem, path.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            raise CatalogError(str(exc)) from exc
        if display is None:
            raise CatalogError(f"{path.stem}: missing preset metadata")
        profiles[path.stem] = {
            "display": display,
            "title": title,
            "yaml_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tp": parsed["tp"],
            "engine_api": ENGINE_API,
            **_profile_dependencies(source, path.stem, parsed, min_ktq, stems),
            "plugins": parsed["plugins"],
            "kernels": parsed["kernels"],
            "min_ktq": min_ktq,
            "plugin_requirements": requirements,
            "download": download,
            "companions": companions,
        }
    return {
        "schema": SCHEMA,
        "version": source["version"],
        "engine_api": ENGINE_API,
        "first_test": recs["first_test"],
        "recommended": recs["recommended"],
        "suggested": recs["suggested"],
        "variants": source["variants"],
        "provider_aliases": source["provider_aliases"],
        "profiles": profiles,
    }


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise CatalogError(f"cannot read {path}: {exc}") from exc


def check_stage(source, stage):
    """Verify the stage catalogs match the source, YAMLs and recommended.json without writing."""
    expected_data = build_catalog(source, stage)
    missing = profile_index.preset_ids() - expected_data["profiles"].keys()
    if missing:
        raise CatalogError(f"missing packaged presets: {', '.join(sorted(missing))}")
    data_path = stage / "libexec" / "brilliance" / "model-catalog.json"
    profile_path = stage / "profiles" / "catalog.json"
    if not data_path.is_file():
        raise CatalogError(f"missing {data_path}")
    if not profile_path.is_file():
        raise CatalogError(f"missing {profile_path}")
    actual_data = _read_json(data_path)
    if actual_data != source:
        raise CatalogError(f"{data_path} does not match the source catalog")
    if data_path.read_text(encoding="utf-8") != render(source):
        raise CatalogError(f"{data_path} is not the canonical serialization of the source")
    actual_profiles = _read_json(profile_path)
    if actual_profiles != expected_data:
        raise CatalogError(f"{profile_path} does not match the source, packaged YAMLs and recommended.json")
    if profile_path.read_text(encoding="utf-8") != render(expected_data):
        raise CatalogError(f"{profile_path} is not the canonical serialization of the expected catalog")
    return len(expected_data["profiles"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, help="staged package directory")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="source model-catalog.json")
    parser.add_argument("--check", action="store_true", help="verify stage output without mutating it")
    args = parser.parse_args(argv)
    try:
        source = load_source(Path(args.source))
        stage = Path(args.stage)
        if not stage.is_dir():
            raise CatalogError(f"stage directory does not exist: {stage}")
        if args.check:
            count = check_stage(source, stage)
            print(f"model catalog check OK: {count} profiles")
            return 0
        catalog = build_catalog(source, stage)
        data_path = stage / "libexec" / "brilliance" / "model-catalog.json"
        profile_path = stage / "profiles" / "catalog.json"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_text(render(source), encoding="utf-8", newline="\n")
        profile_path.write_text(render(catalog), encoding="utf-8", newline="\n")
        print(f"model catalog staged: {len(source['downloads'])} downloads, {len(catalog['profiles'])} profiles")
        return 0
    except CatalogError as exc:
        print(f"model_catalog: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
