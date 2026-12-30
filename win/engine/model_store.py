"""Validated installation metadata and download paths, shared by discovery and transfer."""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

from .settings import default_model_dir

SAFE_INTEGER = 2**53


def safe_size(value):
    """A byte count or other size in [0, 2^53), else None (unknown, never 0)."""
    return value if type(value) is int and 0 <= value < SAFE_INTEGER else None


# Trusted bundled model metadata for legacy installations and test roots without a catalog of their
# own: the local source tree's libexec/model-catalog.json or package's libexec/brilliance/
# model-catalog.json (data only, parsed with json.loads, never executed). No duplicate hardcoded
# tables of downloads, sizes or variant words live here.
MODEL_CATALOG_SCHEMA = 1
MODEL_CATALOG_FILES = ("libexec/brilliance/model-catalog.json", "libexec/model-catalog.json")
MODEL_PROVIDERS = ("radiance", "ktq")
CATALOG_VERSION = re.compile(r"^[0-9]+(?:\.[0-9]+){1,2}(?:[-+][0-9A-Za-z.-]+)?$")
REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
REVISION_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
VARIANT_KEY = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
SAFE_LOCAL_DIR = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9_-])?$")
SHA256_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
RESERVED_DIRS = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                 *(f"LPT{i}" for i in range(1, 10))}


def profile_providers(rows):
    """Display hints only. Never take launch settings or arbitrary profile fields from the catalog."""
    providers = {}
    if isinstance(rows, dict):
        for name, row in rows.items():
            if not isinstance(row, dict) or row.get("provider") not in MODEL_PROVIDERS:
                continue
            groups = {key: row.get(key, []) for key in ("required_extensions", "optional_extensions", "experimental_modes")}
            if all(isinstance(group, list) and all(isinstance(item, str) and re.fullmatch(r"[a-z0-9_-]+", item)
                                                   for item in group) for group in groups.values()):
                providers[name] = {"provider": row["provider"], **groups}
    return providers


def safe_local_dir(value):
    """A safe single-segment local folder name for a versioned release, else None.
    Rejects '.', '..', separators, drives, reserved Windows names and control characters."""
    if not isinstance(value, str) or not SAFE_LOCAL_DIR.fullmatch(value):
        return None
    if ".." in value or value.upper().split(".", 1)[0] in RESERVED_DIRS:
        return None
    return value


def safe_remote_file(value):
    """A relative file path inside a Hugging Face repo, else None (no traversal or absolute paths)."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return None
    if any(ord(c) < 32 or c in '<>"|?*#' for c in value):
        return None
    if any(not part or part.endswith((" ", ".")) or part.upper().split(".", 1)[0] in RESERVED_DIRS
           for part in value.split("/")):
        return None
    return value


@dataclass(frozen=True)
class ModelCatalog:
    """Validated model metadata from one installation (or the trusted bundled copy)."""

    version: str
    bytes: dict
    bytes_by_triple: dict
    versioned: dict
    variants: dict
    downloads: tuple
    profile_providers: dict = field(default_factory=dict)

    def pinned_bytes(self, download):
        """Published container size for one download, exact repo/revision/file first (legacy pair fallback)."""
        if not isinstance(download, dict):
            return None
        triple = (download.get("repo"), download.get("revision"), download.get("file"))
        if triple in self.bytes_by_triple:
            return self.bytes_by_triple[triple]
        return self.bytes.get((download.get("revision"), download.get("file")))

    def versioned_dir(self, download):
        """Local subfolder for an exact (repo, revision, file) download, else None."""
        if not isinstance(download, dict):
            return None
        return self.versioned.get((download.get("repo"), download.get("revision"), download.get("file")))


def parse_model_catalog(data):
    """Validate a model-catalog JSON object into a ModelCatalog, or None if any part is malformed.
    A damaged catalog is rejected wholesale: it must never partially apply a local_dir override or
    silently map v2.3 onto v2.2 through a stale or unsafe entry."""
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != MODEL_CATALOG_SCHEMA:
        return None
    version = data.get("version")
    if not isinstance(version, str) or not CATALOG_VERSION.fullmatch(version):
        return None
    downloads, variants = data.get("downloads"), data.get("variants")
    if not isinstance(downloads, list) or not isinstance(variants, dict):
        return None
    clean_variants = {}
    for key, label in variants.items():
        if not (isinstance(key, str) and VARIANT_KEY.fullmatch(key) and key == key.casefold()
                and isinstance(label, str)):
            return None
        clean_variants[key] = label
    by_triple, by_pair, versioned, rows = {}, {}, {}, []
    destinations = set()
    for row in downloads:
        if not isinstance(row, dict):
            return None
        repo, revision, filename = row.get("repo"), row.get("revision"), row.get("file")
        size = safe_size(row.get("bytes"))
        if not (isinstance(repo, str) and REPO_NAME.fullmatch(repo) and safe_remote_file(repo)
                and isinstance(revision, str) and REVISION_NAME.fullmatch(revision)
                and safe_remote_file(filename) is not None and size):
            return None
        local_dir = row.get("local_dir")
        if local_dir is not None:
            local_dir = safe_local_dir(local_dir)
            if local_dir is None:
                return None
        sha256 = row.get("sha256")
        if sha256 is not None and not (isinstance(sha256, str) and SHA256_HEX.fullmatch(sha256)):
            return None
        min_ktq = row.get("min_ktq")
        if min_ktq is not None and not (isinstance(min_ktq, str) and re.fullmatch(r"r\d+\.\d+\.\d+", min_ktq)):
            return None
        triple = (repo, revision, filename)
        dest = (repo + "/" + (local_dir + "/" if local_dir else "") + filename).casefold()
        if triple in by_triple or dest in destinations:
            return None
        destinations.add(dest)
        by_triple[triple] = size
        by_pair[(revision, filename)] = size
        if local_dir is not None:
            versioned[triple] = local_dir
        clean = {"repo": repo, "revision": revision, "file": filename, "bytes": size}
        clean.update({key: value for key, value in (("local_dir", local_dir), ("sha256", sha256),
                                                   ("min_ktq", min_ktq)) if value is not None})
        rows.append(clean)
    return ModelCatalog(version, by_pair, by_triple, versioned, clean_variants, tuple(rows),
                        profile_providers(data.get("profile_providers")))


def _bundled_catalog_paths():
    here = Path(__file__).resolve()
    return (
        here.parents[1] / "libexec/model-catalog.json",
        here.parents[1] / "libexec/brilliance/model-catalog.json",
    )


def _read_bundled_catalog():
    for path in _bundled_catalog_paths():
        try:
            parsed = parse_model_catalog(json.loads(path.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, RecursionError):
            continue
        if parsed is not None:
            return parsed
    return ModelCatalog("0.0.0", {}, {}, {}, {}, ())


_BUNDLED = _read_bundled_catalog()


def download_info(kind, repo, rev, filename):
    return {"kind": kind, "repo": repo, "revision": rev, "file": filename,
            "url": f"https://huggingface.co/{repo}/tree/{quote(rev, safe='')}"}


# Compatibility views of the bundled copy, for callers that use the old tables directly.
VARIANT_WORDS = dict(_BUNDLED.variants)
BUILTIN_BYTES = dict(_BUNDLED.bytes)
VERSIONED_LOCAL = dict(_BUNDLED.versioned)
_MODEL_CATALOG_CACHE = {}


def load_model_catalog(root=None, *, strict=False):
    """Validated model metadata for an installation root, merged over the trusted bundled copy.
    Reads only JSON (packaged libexec/brilliance/, source-tree libexec/), never code. A damaged
    catalog is rejected as a whole, so it cannot partially rewrite a local_dir mapping."""
    bundled = _BUNDLED
    if root is None:
        return bundled
    base = Path(root)
    path = next((p for name in MODEL_CATALOG_FILES if (p := base / name).is_file()), None)
    invalid = "serve: -Fetch: the model catalog is missing or invalid; refusing to fetch to avoid overwriting versioned files"
    if path is None:
        if strict and (base / "engine/components.py").is_file():
            raise ValueError(invalid)
        return bundled
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        cached = _MODEL_CATALOG_CACHE.get(key)
        if not strict and cached is not None:
            return cached
        selected = parse_model_catalog(json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, RecursionError):
        selected = None
    if selected is None:
        if strict:
            raise ValueError(invalid)
        return bundled
    rows = {(row["repo"], row["revision"], row["file"]): row for row in bundled.downloads}
    rows.update({(row["repo"], row["revision"], row["file"]): row for row in selected.downloads})
    # Re-validate cross-version collisions after combining installation and bundled metadata.
    if strict and parse_model_catalog({"schema": 1, "version": selected.version, "variants": {},
                                        "downloads": list(rows.values())}) is None:
        raise ValueError(invalid)
    merged = ModelCatalog(
        selected.version,
        {**bundled.bytes, **selected.bytes},
        {**bundled.bytes_by_triple, **selected.bytes_by_triple},
        {key: row["local_dir"] for key, row in rows.items() if "local_dir" in row},
        {**bundled.variants, **selected.variants},
        tuple(rows.values()),
        selected.profile_providers,
    )
    if len(_MODEL_CATALOG_CACHE) > 64:
        _MODEL_CATALOG_CACHE.clear()
    _MODEL_CATALOG_CACHE[key] = merged
    return merged


def versioned_local_dir(download, root=None, metadata=None):
    """Match the revision and file under any known spelling of this repository."""
    if not download or not download.get("repo"):
        return None
    catalog = metadata or load_model_catalog(root)
    names = {name.casefold() for name in repo_names(root, download["repo"])}
    return next((sub for (repo, rev, file), sub in catalog.versioned.items()
                 if repo.casefold() in names and (rev, file) == (download.get("revision"), download.get("file"))), None)


def fetch_store(model_dir="", settings_hf_cache=""):
    explicit = model_dir or os.getenv("BRILLIANCE_HF_CACHE") or settings_hf_cache
    if explicit:
        return Path(explicit).absolute()
    default = default_model_dir()
    return Path(default).absolute() if default else None


@lru_cache(maxsize=16)
def _aliases(path, stamp, size):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return [e for e in data["renamed"] if isinstance(e, dict)
            and all(isinstance(e.get(k), str) and REPO_NAME.fullmatch(e[k])
                    and safe_remote_file(e[k]) for k in ("from", "to"))]


def clear_alias_cache():
    _aliases.cache_clear()


def repo_aliases(root):
    override = os.getenv("BRILLIANCE_REPO_ALIASES_TEST")
    if override:
        paths = [Path(override)]
    elif root is not None:
        paths = [Path(root) / folder / "repo-aliases.json" for folder in ("libexec/brilliance", "libexec")]
    else:
        return []
    for path in paths:
        try:
            stat = path.stat()
            return _aliases(path.absolute(), stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            break
    return []


def repo_names(root, repo):
    rows = repo_aliases(root)
    current = next((e["to"] for e in rows if repo.casefold() in
                    (e["from"].casefold(), e["to"].casefold())), repo)
    return [current, *(e["from"] for e in rows if e["to"].casefold() == current.casefold())]


def _manifest(filename):
    return ".hfget-manifest" + ("-" + re.sub(r"[\\/]", "_", filename) if filename else "")


def held_folder(root, store, repo, file, sub=""):
    for name in repo_names(root, repo):
        folder = Path(store) / name / sub
        if (folder / _manifest(file)).is_file():
            return folder
    return None


def _record(folder, file):
    for mark in (_manifest(file), _manifest("")):
        try:
            for line in (folder / mark).read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, _, path = line.partition("\t")
                if path == file:
                    return key
        except OSError:
            continue
    return ""


def _evidence(root, folder, repo, file, report=None):
    path = folder / file
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
    except OSError:
        return None
    record = _record(folder, file)
    for row in repo_aliases(root):
        if repo.casefold() not in (row["from"].casefold(), row["to"].casefold()):
            continue
        verified = row.get("verified", [])
        if not isinstance(verified, list):
            return None
        for item in verified:
            if not isinstance(item, dict) or str(item.get("file")).casefold() != file.casefold():
                continue
            if size != item.get("bytes"):
                if report:
                    report(f"serve: note: {path} is {size} bytes, not the {item.get('bytes')} of {repo}'s {file}; not used")
                return None
            if not record:
                return "its size matches; it has no download record, so -Fetch would check its SHA-256"
            if record.removeprefix("sha256:").casefold() != str(item.get("sha256")).casefold():
                if report:
                    report(f"serve: note: {path}'s download record is not the SHA-256 of {repo}'s {file}; not used")
                return None
            return "its size and download record match"
    return "a complete download recorded it" if record else None


def checked(root, folder, repo, file):
    return bool(_evidence(root, Path(folder), repo, file))


def renamed_copy(root, raw, *, report=None):
    norm = str(raw).replace("\\", "/")
    for row in repo_aliases(root):
        for here, there, kind in (("from", "to", "current"), ("to", "from", "old")):
            segment = "/" + row[here] + "/"
            index = norm.casefold().find(segment.casefold())
            if index < 0:
                continue
            folder = Path(norm[:index] + "/" + row[there])
            file = norm[index + len(segment):]
            if not safe_remote_file(file):
                continue
            evidence = _evidence(root, folder, row[there], file, report)
            if evidence:
                return folder / file, f"the repository's {kind} name {row[there]} ({evidence})"
    return None


def copy_under_other_name(root, raw):
    hit = renamed_copy(root, raw)
    return hit[0] if hit else None


@dataclass(frozen=True)
class FetchDest:
    dest: Path
    path: Path
    manifest: Path
    catalog: dict | None

    def at(self, dest):
        return FetchDest(dest, dest / self.path.relative_to(self.dest), dest / self.manifest.name, self.catalog)


def fetch_dest(root, store, repo, revision, filename="", *, strict=False):
    """Select the release folder before testing manifests, including under old names."""
    if not store:
        raise ValueError("-Fetch: no store to fetch into: give -ModelDir")
    filename = (filename or "").replace("\\", "/")
    if not REPO_NAME.fullmatch(repo) or not safe_remote_file(repo) or (filename and not safe_remote_file(filename)):
        raise ValueError("-Fetch: invalid repository or relative file")
    names = repo_names(root, repo)
    catalog = load_model_catalog(root, strict=strict)
    aliases = {name.casefold() for name in names}
    matches = [row for row in catalog.downloads if row["repo"].casefold() in aliases
               and row["file"].casefold() == filename.casefold()]
    entry = next((row for row in matches if row["revision"] == revision and row["file"] == filename), None)
    sub = entry.get("local_dir", "") if entry else ""
    if strict and any("local_dir" in row for row in matches) and any(
            row is not entry and row.get("local_dir", "").casefold() == sub.casefold() for row in matches):
        raise ValueError("-Fetch: ambiguous revision for a versioned file; refusing to overwrite another release")
    dest = held_folder(root, store, repo, filename, sub) or Path(store) / names[0] / sub
    return FetchDest(dest, dest / filename, dest / _manifest(filename), entry)
