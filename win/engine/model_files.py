"""Profile and model-file decisions shared by Desktop review and the Python launcher.

Discovery never starts a transfer. Only resolve_model_files, called after the launcher's
activation checks, can invoke the transfer module.
"""
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

from . import profile_index
from .model_store import (
    BUILTIN_BYTES, CATALOG_VERSION, MODEL_CATALOG_SCHEMA, MODEL_PROVIDERS, REPO_NAME,
    SAFE_INTEGER, VARIANT_WORDS, VERSIONED_LOCAL, FetchDest, ModelCatalog, checked,
    clear_alias_cache, copy_under_other_name, download_info, fetch_dest, fetch_store,
    held_folder, load_model_catalog, parse_model_catalog, profile_providers, renamed_copy,
    repo_aliases, repo_names, safe_local_dir, safe_remote_file, safe_size, versioned_local_dir,
)

MODEL_ENTRY = re.compile(r"^ {2}([^\s#][^:]*):\s*(?:#.*)?$")
SETTING = re.compile(r"^ {4}([\w-]+):\s*(.*)$")
FETCH = re.compile(
    r"^[ \t]*#[ \t]*brilliance-fetch(?P<kind>-draft|-template|-sidecar|-adapter)?[ \t]*:"
    r"[ \t]*([\w.-]+/[\w.-]+)[ \t]+([\w./-]+)(?:[ \t]+([\w./+-]+))?(?:[ \t]+(\[archived\]))?[ \t]*$", re.M
)
RENAMED = {
    "mistral-medium-35-4card-b32" + suffix: "mistral-medium-35-4card" + suffix
    for suffix in ("", "-eagle", "-q4ks-eagle", "-vision")
}
ARCHIVED = "Not downloadable: the source repository is archived. Use a local copy."
CHANGED = "The download details changed. Review the files before confirming."
SWITCH_MISSING_COMPANION = 4
SWITCH_CHECK_OK = "brilliance-switch-check: v1"


class MissingCompanion(ValueError):
    """A replacement must be complete before Desktop drains the current model."""


def deepseek_tp4_ram(pool_mib, configured):
    """Host RAM guidance in GiB for known DeepSeek 4.1 Flash TP4 profiles."""
    if pool_mib == 32768 and Path(configured).name == "deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad":
        return 78
    return {36864: 98, 45056: 90, 43008: 80, 53248: 90}.get(pool_mib)


def canonical_profile(name):
    """Return the stable catalog/settings key for a public name or earlier alias."""
    if not isinstance(name, str):
        return name
    if re.fullmatch(r"experimental[\\/][a-z0-9][a-z0-9._-]*", name, re.I):
        name = name[13:]
        if name.casefold() == "hy4-2card-m300-batch2048":
            name += "-legacy"
    return profile_index.resolve(RENAMED.get(name.casefold(), name))


def canonical_profile_map(mapping):
    """Keep one value per stable key. Existing storage keys win over aliases."""
    if not isinstance(mapping, dict):
        return {}
    direct = {key for key in mapping if isinstance(key, str) and canonical_profile(key) == key}
    result = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        name = canonical_profile(key)
        if key != name and name in direct:
            continue
        result[name] = value
    return result


def profile_sources(root, user_dir):
    return ((root / "profiles", "", "Built-in"),
            (root / "profiles/red", "red/", "Local test"),
            (user_dir / "profiles", "custom/", "Custom"))


def profile_environment(lines):
    """Yield only active environment directives, in launch order."""
    for line in lines:
        if match := re.match(r"^\s*#\s*brilliance-env\s*:(.*)$", line, re.I):
            yield match[1]


def pipeline_required(text):
    """Match the launcher's last assignment and the engine's nonzero marker."""
    value = ""
    for directive in profile_environment(text.splitlines()):
        for item in directive.split(","):
            key, sep, raw = item.strip().partition("=")
            if sep and key.upper() == "RADIANCE_PIPE_REQUIRED":
                value = raw.strip()
    return value not in ("", "0")


def profile_paths(root, user_dir):
    packaged, red, user = profile_sources(root, user_dir)
    seen = set()
    for folder, _, _ in (user, packaged, red):
        for path in sorted(folder.glob("*.yaml")):
            key = profile_index.resolve(path.stem).casefold()
            if path.is_file() and key not in seen:
                seen.add(key)
                yield path


def find_profile(root, user_dir, name):
    """An explicit file wins, then the user's copy, distributed profile and private variants."""
    name = str(name)
    if Path(name).is_file():
        return Path(name).absolute()
    stem = re.sub(r"\.ya?ml$", "", name.replace("\\", "/"), flags=re.I)
    packaged, red, user = profile_sources(root, user_dir)
    sources = (user, packaged, red)
    if stem.startswith(("custom/", "red/")):
        prefix, stem = stem.split("/", 1)
        sources = (user if prefix == "custom" else red,)
    elif stem.lower().startswith("experimental/"):
        stem = canonical_profile(stem)
    if "/" not in stem and stem and not Path(stem).anchor:
        # Check both spellings within each directory before moving on. A user
        # override under either spelling wins over the distributed YAML.
        # A historic name can still be a real private profile. Rename only
        # after checking for the explicit file in the original search order.
        if stem.casefold() in RENAMED:
            for folder, _, _ in sources:
                original = folder / (stem + ".yaml")
                if original.is_file():
                    return original.absolute()
        storage = canonical_profile(stem)
        display = profile_index.describe(storage)
        names = dict.fromkeys((stem, storage, display["canonical"] if display else storage))
        for folder, _, _ in sources:
            for candidate in names:
                path = folder / (candidate + ".yaml")
                if not path.is_file():
                    continue
                if folder == user[0] and packaged in sources and (packaged[0] / (storage + ".yaml")).is_file():
                    print(f"serve: profile {candidate} is your copy, {path}; the packaged one of that name is not used")
                if candidate != stem and stem.casefold() in RENAMED:
                    print(f"serve: profile '{name}' was renamed to '{candidate}'; using {path}")
                return path.absolute()
        if stem.casefold() in RENAMED:
            raise FileNotFoundError(f"no profile '{name}': it was renamed to '{storage}'")
    raise FileNotFoundError(f"no profile '{name}' (looked for a file, and for profiles\\{name}.yaml). "
                            "Use -ListProfiles to see installed profiles.")


def scalar(value):
    return re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("\"'")


def models_in(lines):
    """Identify model blocks. Leave YAML validation to Radiance."""
    in_models = False
    start = None
    for i, line in enumerate([*lines, "end:"]):
        if re.match(r"^[\w-]+\s*:", line):
            if start is not None:
                yield start, i
                start = None
            in_models = line.split(":", 1)[0].strip() == "models"
        elif in_models and MODEL_ENTRY.fullmatch(line):
            if start is not None:
                yield start, i
            start = i


def local_path(raw, base=None):
    """Accept only local paths. Resolve junctions before accessing files."""
    path = Path(raw)
    if not path.is_absolute():
        if base is None or path.anchor:
            raise ValueError("Enter an absolute local path.")
        path = base / path
    if str(path).startswith("\\\\"):
        raise ValueError("Choose a local drive.")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) == 4:
            raise ValueError("Choose a local drive.")
    path = path.resolve()
    if str(path).startswith("\\\\"):
        raise ValueError("Choose a local drive.")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) == 4:
            raise ValueError("Choose a local drive.")
    return path


COMPANIONS = {"draft": "draft-model", "sidecar": "weight-sidecar", "template": "override-chat-template",
              "adapter": "looper-adapter"}


def _existing(raw, base, *, pair=False, local=True):
    try:
        path = local_path(raw, base) if local else (base / raw).absolute()
        if path.is_file() and (not pair or path.with_suffix(".json").is_file()):
            return path
    except (OSError, ValueError):
        pass
    return None


PORTABLE = "brl://hf/"


def _relative(target):
    """Return the local-only part of a brl://hf/ reference, or None for other targets.

    The component rules match core/fleet/config.cpp's valid_portable_relative (and
    safe_remote_file); see "Portable model references" in win/SERVER.md.
    """
    if not target.startswith(PORTABLE):
        return None
    relative = target[len(PORTABLE):]
    if not safe_remote_file(relative) or "/" not in relative:
        raise ValueError(f"Invalid local model reference: {target}")
    return relative


def select_local_model(target, roots, win, primary=None, metadata=None):
    """Resolve a local container without inventing a release from a loose basename.

    Portable references search roots in order (managed store, user models, installation
    models); direct native configuration expands them against one cache root instead.
    """
    portable = _relative(target)
    if portable and not target.lower().endswith(".rad"):
        for root in roots:
            try:
                folder = local_path(portable, Path(root))
                if folder.is_dir():
                    return folder
            except (ValueError, OSError):
                continue
        return None
    if not target.lower().endswith(".rad"):
        return None
    configured = target.replace("\\", "/")
    leaf = configured.rsplit("/", 1)[-1]
    sub = versioned_local_dir(primary, win, metadata)
    if not portable and (not sub or sub.casefold() in configured.casefold().split("/")[:-1]):
        direct = _existing(target, win)
        if direct:
            return direct
        try:
            alternate = copy_under_other_name(win, local_path(target, win))
            if alternate:
                return local_path(alternate)
        except (ValueError, OSError):
            pass
    relative = re.split("/hf/", configured, maxsplit=1, flags=re.I)
    for root in roots:
        if portable and (not sub or sub.casefold() in portable.casefold().split("/")[:-1]):
            candidate = Path(root) / portable
            found = _existing(candidate, win)
            if found:
                return found
            alternate = copy_under_other_name(win, candidate)
            if alternate:
                return local_path(alternate)
        if primary:
            remote = primary.get("file") or leaf
            if not safe_remote_file(remote):
                return None
            for i, name in enumerate(repo_names(win, primary["repo"])):
                folder = Path(root) / name / (sub or "")
                if i and not checked(win, folder, name, remote):
                    continue
                found = _existing(folder / remote, win)
                if found:
                    return found
        if not sub and not (portable and portable.count("/") > 2):
            if len(relative) == 2 and safe_remote_file(relative[1]):
                found = _existing(Path(root) / relative[1], win)
                if found:
                    return found
            if portable and primary:
                catalog = metadata or load_model_catalog(win)
                names = {n.casefold() for n in repo_names(win, primary["repo"])}
                if any(repo.casefold() in names and file.casefold() == leaf.casefold()
                       for repo, _, file in catalog.versioned):
                    continue
            found = _existing(Path(root) / leaf, win)
            if found:
                return found
    return None


def _download(line):
    match = FETCH.fullmatch(line)
    if match:
        suffix, repo, rev, file, archived = match.groups()
        kind = (suffix or "-model")[1:]
        if (REPO_NAME.fullmatch(repo) and safe_remote_file(repo) and safe_remote_file(rev)
                and (not file or safe_remote_file(file))):
            if kind == "template" and not file:
                raise ValueError("brilliance-fetch-template line names no file")
            if kind == "adapter" and not (file or "").lower().endswith(".safetensors"):
                raise ValueError("brilliance-fetch-adapter line names no .safetensors file")
            spec = download_info(kind, repo, rev, file)
            if archived:
                spec["unavailable"] = ARCHIVED
            return spec
    raise ValueError(f"'{line.strip()}' is not '# brilliance-fetch: <owner/repo> <revision> [<file>]'")


def _pair(spec):
    if spec["kind"] == "adapter":
        filename = str(PurePosixPath(spec["file"]).with_suffix(".json"))
        return [spec, {**spec, "file": filename}]
    return [spec]


def profile_downloads(text, source):
    """Discovery exposes only explicit, well-formed declarations from trusted profiles."""
    if source == "Custom":
        return []
    result = []
    for match in FETCH.finditer(text):
        try:
            result.extend(_pair(_download(match[0])))
        except ValueError:
            continue
    return result


@dataclass
class ModelEntry:
    name: str
    model: str
    source: str = ""


@dataclass
class Companion:
    name: str
    kind: str
    file: str
    downloads: list
    notes: list


def model_entries(lines, *, preview=False):
    """Read the supported block layout, leaving authoritative YAML validation to Radiance."""
    blocks = list(models_in(lines))
    for start, end in blocks:
        name = scalar(MODEL_ENTRY.fullmatch(lines[start])[1])
        options, sources, notes = {}, {}, []
        for line in lines[start + 1:end]:
            option = re.fullmatch(r"\s{3,}([\w-]+)\s*:\s*(.*)", line)
            if option:
                options[option[1]] = scalar(option[2])
            note = re.match(r"\s+#\s*brilliance-draft-note\s*:\s*(.*)", line)
            if note:
                notes.append(note[1].strip())
        # Unindented declarations have one unambiguous target only in a single-model profile.
        declarations = lines if len(blocks) == 1 else lines[start + 1:end]
        for line in declarations:
            if not preview and re.match(r"\s*#\s*brilliance-fetch-(draft|sidecar|template|adapter)\s*:", line):
                spec = _download(line)
                kind = spec["kind"]
                if kind in sources:
                    raise ValueError(f"model {name} has two brilliance-fetch-{kind} lines; it takes one")
                sources[kind] = _pair(spec)
        companions = {}
        for kind, key in COMPANIONS.items():
            value = options.get(key, "")
            if not value or (kind != "template" and value.lower() == "none"):
                continue
            if kind == "adapter" and "off" in (value.lower(), options.get("looper-mode", "").lower()):
                continue
            companions[kind] = Companion(name, kind, value, sources.get(kind, []), notes if kind == "draft" else [])
        yield ModelEntry(name, options.get("model", "")), companions


def download_target(root, store, spec, *, strict=False):
    return fetch_dest(root, store, spec["repo"], spec["revision"], spec.get("file"), strict=strict)


def _adapter_roots(root, folder, store, configured):
    if store:
        yield Path(store)
    yield root / "user/models"
    yield root / "models"
    hf = re.split("/hf/", configured.replace("\\", "/"), maxsplit=1, flags=re.I)
    if len(hf) == 2 and not configured.startswith(PORTABLE):
        yield Path(hf[0] + "/hf")
    if folder and len(folder.parents) >= 2:
        yield folder.parents[1]


def _lookup(c, folder, store, root, *, local=True, refresh=False):
    """Return the effective path and why it won. A normal -Fetch refreshes declared
    drafts and sidecars. With -Model or a Desktop review only missing files transfer."""
    base = root if local else Path.cwd()
    kind = c.kind
    spec = c.downloads[0] if c.downloads else None
    if spec and refresh and kind in ("draft", "sidecar"):
        return None, ""
    relative = _relative(c.file)
    if relative:
        sub = versioned_local_dir(spec, root)
        if not sub or sub.casefold() in relative.casefold().split("/")[:-1]:
            for parent in _adapter_roots(root, folder, store, c.file):
                found = _existing(parent / relative, base, pair=kind == "adapter", local=local)
                if found:
                    return found, "local"
    else:
        direct = _existing(c.file, base, pair=kind == "adapter", local=local)
        if direct:
            return direct, "profile"
    if kind == "adapter" and spec:
        sub = versioned_local_dir(spec, root) or ""
        for parent in _adapter_roots(root, folder, store, c.file):
            for i, name in enumerate(repo_names(root, spec["repo"])):
                repo = parent / name / sub
                found = _existing(repo / spec["file"], base, pair=True, local=local)
                if found and (not i or checked(root, repo, name, spec["file"])):
                    return found, "repository"
        return None, ""
    beside = folder / c.file.replace("\\", "/").split("/")[-1] if folder else None
    if kind == "template" and beside:
        found = _existing(beside, base, local=local)
        if found:
            return found, "beside"
    if not refresh and store and spec and spec["file"]:
        dest = download_target(root, store, spec)
        if dest.manifest.is_file():
            found = _existing(dest.path, base, local=local)
            if found:
                return found, "store"
    if kind == "sidecar" and beside:
        found = _existing(beside, base, local=local)
        if found:
            return found, "beside"
    return None, ""


def companion_plan(text, downloads, folder, store, win, drafting="default"):
    """Preview one Desktop model, in exactly the order used for transfers."""
    (_, items), = model_entries(text.splitlines(), preview=True)
    for kind, c in items.items():
        c.downloads = [d for d in downloads if d["kind"] == kind]
    return _plan(items, Path(folder) if folder else None, store, win, skip_draft=drafting == "off")


def _plan(items, folder, store, root, *, skip_draft=False, skip_sidecar=False):
    missing, resolved = [], {}
    for kind, c in items.items():
        if (kind == "draft" and skip_draft) or (kind == "sidecar" and skip_sidecar):
            continue
        found, _ = _lookup(c, folder, store, root)
        if found:
            resolved[kind] = found
            if kind == "adapter":
                resolved["adapter_json"] = found.with_suffix(".json")
        else:
            missing.extend(c.downloads)
    return missing, resolved


@dataclass
class Resolution:
    models: list
    served: list
    env: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)

    def set(self, key, value, source):
        key = "BRILLIANCE_MODEL_" + key
        self.env[key] = str(value)
        self.sources[key] = source


def _same_call(call, spec, dest):
    return (isinstance(call, dict) and all((call.get(k) or "") == (spec.get(k) or "")
            for k in ("kind", "repo", "revision", "file"))
            and ("dest" not in call or call["dest"] == str(dest)))


class _Review:
    """Consume the Desktop capability once. Recheck all local identities and the
    entire transfer sequence before the first request, then each call as it runs."""

    def __init__(self, args, store, model):
        raw = os.environ.pop("BRILLIANCE_DESKTOP_FETCH_PLAN", "")
        self.offline = raw == "offline"
        self.active = bool(raw and not self.offline)
        self.calls = []
        self.local = {}
        if self.offline and args.fetch:
            raise ValueError(CHANGED)
        if not self.active:
            return
        try:
            plan = json.loads(raw)
            self.calls = plan["files"]
            self.local = plan["local"]
            if (not args.fetch or not args.noprompt or not args.modeldir or args.whatif
                    or not isinstance(self.calls, list) or not isinstance(self.local, dict)
                    or Path(plan["destination"]) != store
                    or self.local.get("model", {}).get("path", "") != (str(model) if model else "")):
                raise ValueError(CHANGED)
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            raise ValueError(CHANGED) from None
        self.check_files()

    def check_files(self):
        try:
            for item in self.local.values():
                file = local_path(item["path"])
                stat = file.stat()
                if (not file.is_file() or stat.st_size != item["size"]
                        or str(stat.st_mtime_ns // 100 + 116444736000000000) != item["mtime"]):
                    raise ValueError(CHANGED)
        except (KeyError, ValueError, OSError, TypeError):
            raise ValueError(CHANGED) from None

    def validate(self, root, store, model, primary, entries, args):
        if not self.active:
            return
        if len(entries) != 1 or (not model and not primary):
            raise ValueError(CHANGED)
        folder = model.parent if model else download_target(root, store, primary, strict=True).path.parent
        expected, local = _plan(entries[0][1], folder, store, root, skip_draft=args.cpu or args.draft,
                                skip_sidecar=args.sidecar)
        if primary:
            expected.insert(0, primary)
        if model:
            local["model"] = model
        if len(expected) != len(self.calls) or local.keys() != self.local.keys():
            raise ValueError(CHANGED)
        for key, path in local.items():
            if path != Path(self.local[key]["path"]):
                raise ValueError(CHANGED)
        for spec, call in zip(expected, self.calls):
            dest = download_target(root, store, spec, strict=True).dest
            if not _same_call(call, spec, dest):
                raise ValueError(CHANGED)

    def consume(self, spec, dest, plan):
        if self.offline:
            raise ValueError(CHANGED)
        if self.active:
            self.check_files()
            if plan or not self.calls or not _same_call(self.calls.pop(0), spec, dest):
                raise ValueError(CHANGED)


def _complete(target, spec, rc, plan, who):
    if plan:
        if rc:
            raise ValueError(f"{who} -WhatIf: the fetcher's plan failed (exit {rc}, above)")
        return target.path
    if rc == 3 and target.manifest.is_file():
        print(f"serve: {who}: the fetcher changed nothing; serving the copy a complete fetch left, "
              f"verified then ({target.manifest})")
    elif rc == 4:
        raise ValueError(f"{who}: {spec['repo']} holds several containers; name one in the profile's line")
    elif rc:
        raise ValueError(f"{who}: the fetch did not complete (hfget exit {rc}, above). Run the same command again: it resumes")
    elif not target.manifest.is_file():
        raise ValueError(f"{who}: the fetcher exited 0 but left no manifest ({target.manifest})")
    if not spec["file"]:
        files = [file for file in target.dest.glob("*.rad") if file.is_file()]
        if len(files) > 1:
            raise ValueError(f"{who}: {target.dest} holds {len(files)} containers; name one in the profile's line")
        return files[0] if files else target.dest
    if not target.path.is_file():
        raise ValueError(f"{who}: {target.path} is not there after the fetch")
    return target.path


def _describe(spec):
    text = f"{spec['repo']} at {spec['revision']}"
    if spec["file"]:
        text += ", the file " + spec["file"]
    if spec["kind"] == "adapter":
        text += " and its .json"
    return text


class _Transfers:
    def __init__(self, root, store, args, review):
        self.root, self.store, self.args, self.review = root, store, args, review

    def invoke(self, spec, *, plan=False):
        from . import hfget

        if spec.get("unavailable"):
            raise ValueError("-Fetch: " + spec["unavailable"])
        target = download_target(self.root, self.store, spec, strict=True)
        self.review.consume(spec, target.dest, plan)
        # Explicit option names prevent a file or revision from becoming a switch.
        argv = ["-Repo", spec["repo"], "-Dest", str(target.dest), "-Rev", spec["revision"]]
        if spec["file"]:
            argv.extend(["-Only", spec["file"]])
        if plan:
            argv.append("-Plan")
        if self.args.keepparts:
            argv.append("-KeepParts")
        if self.review.active:
            argv.append("-ReviewedDest")
        with tempfile.TemporaryDirectory(prefix="brl-hfget-") as tmp:
            record = Path(tmp) / "resolved.txt"
            rc = hfget.main([*argv, "-ResolvedTo", str(record)])
            if rc == 130:
                print("serve: download cancelled before Radiance started")
                raise SystemExit(130)
            if record.is_file():
                dest = Path(record.read_text(encoding="utf-8-sig").strip())
                if self.review.active and dest != target.dest:
                    raise ValueError(CHANGED)
                target = target.at(dest)
        return rc, target

    def plan_size(self, spec):
        # Keep the progress output visible even when the Hub cannot supply a size.
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.invoke(spec, plan=True)
        text = capture.getvalue()
        print(text, end="")
        match = re.search(r"; ([\d,]+) bytes \(([\d.,]+) GiB\) to fetch", text)
        return f"{match[1]} bytes, {match[2]} GiB" if match else "its size unknown: the hub could not be asked (above)"

    def fetch(self, specs, who):
        first = specs[0]
        dest = download_target(self.root, self.store, first, strict=True)
        key = "brilliance-fetch" + ("-" + first["kind"] if first["kind"] != "model" else "")
        print(f"serve: -Fetch: {who}, {_describe(first)} into {dest.dest} (the profile's {key} line)")
        paths = []
        for spec in specs:
            rc, target = self.invoke(spec, plan=self.args.whatif)
            paths.append(_complete(target, spec, rc, self.args.whatif, "-Fetch, " + who))
        if len(paths) == 2 and paths[1] != paths[0].with_suffix(".json"):
            raise ValueError(f"{who}: the adapter and its .json must be in the same folder")
        return paths[0]


def _ask(question):
    for _ in range(3):
        try:
            answer = input(f"serve: {question} [Y/n] ").strip().lower()
        except EOFError:
            return None
        if answer in ("", "y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("serve: please answer y or n")
    return None


_LABELS = {"draft": "drafter", "sidecar": "weight sidecar", "template": "chat template",
           "adapter": "Looper adapter"}


def _missing(c, who, transfers, ask):
    from .settings import CLI

    args = transfers.args
    spec = c.downloads[0] if c.downloads else None
    how = (f'{CLI} "{args.profile}" -Fetch fetches it from {_describe(spec)} '
           f"(the profile's brilliance-fetch-{c.kind} line)" if spec else
           f"the profile names no download for it (no brilliance-fetch-{c.kind} line)")
    print(f"serve: WARNING: {who} is missing: {c.file} is not there. {how}.")
    if getattr(args, "switchcheck", False):
        raise MissingCompanion(who)
    if c.kind == "draft":
        print(f"serve:   Without it '{c.name}' serves at plain decoding speed.")
        for note in c.notes:
            print(f"serve:   {note}")
        if args.check:
            print("serve:   a start asks whether to download it" if spec else
                  "serve:   a start asks whether to serve without it")
            return None
        answer = None
        if spec and not transfers.review.offline and not getattr(args, "estimatedir", ""):
            size = transfers.plan_size(spec)
            if ask:
                answer = _ask(f"Download {who} ({size}) now? No serves '{c.name}' without speculation.")
                if answer:
                    return transfers.fetch(c.downloads, who)
        elif not spec and ask:
            answer = _ask(f"Serve '{c.name}' without speculation?")
            if answer is False:
                raise ValueError(f"stopped: {who} is missing ({c.file}), and serving without it was declined")
        why = ("no answer" if ask and answer is None else "as answered" if ask else
               "-NoPrompt" if args.noprompt else "-WhatIf" if args.whatif else
               "a service has no console to ask in" if args.install else "-Advise" if args.advise else "no console to ask in")
        later = (f'Fetch it later with {CLI} "{args.profile}" -Fetch (it fetches the drafter with the model)'
                 if spec else "Put the file there and start again")
        print(f"serve: serving '{c.name}' without speculation ({why}): BRILLIANCE_MODEL_DRAFT={c.name}=off. {later}.")
        return "off"
    if args.check or args.whatif or args.advise:
        return None
    if ask and spec:
        size = transfers.plan_size(spec) if c.kind == "sidecar" else spec["file"]
        if _ask(f"Download {who} ({size}) from {spec['repo']} now?"):
            return transfers.fetch(c.downloads, who)
    remedy = {"sidecar": "give -Sidecar FILE or -Sidecar off",
              "template": "put the file beside the model, or point override-chat-template: at your copy",
              "adapter": r"set looper-adapter: to your copy (docs\LOOP.md)"}[c.kind]
    raise ValueError(f"stopped: {who} is missing ({c.file}); {how}, or {remedy}")


def _primary(lines, entries, profile, check_fetch):
    marks = [line for line in lines if re.match(r"^\s*#\s*brilliance-fetch\s*:", line)]
    if len(marks) > 1:
        raise ValueError(f"-Fetch: the profile {profile} has {len(marks)} brilliance-fetch lines; it takes one")
    if not marks:
        if any(c.downloads for _, items in entries for c in items.values()):
            print(f"serve: -Fetch: the profile {profile} names no source for its model; its model: is served as written")
            return None
        raise ValueError(f"-Fetch: the profile {profile} has no '# brilliance-fetch: <owner/repo> <revision> [<file>]' line saying what to fetch")
    spec = _download(marks[0])
    if spec.get("unavailable"):
        raise ValueError("-Fetch: " + spec["unavailable"])
    if check_fetch:
        if spec["file"]:
            check_fetch(spec["repo"] + "/" + spec["file"])
        check_fetch(spec["repo"])
    return spec


def model_folder(model):
    if not model:
        return None
    path = Path(model).absolute()
    if REPO_NAME.fullmatch(model) and not path.exists():
        return None
    return path if path.is_dir() else path.parent


def _override(kind, value, names, target, profile):
    option = "-" + kind.title()
    if not target:
        raise ValueError(f"{option}: the profile {profile} has {len(names)} models ({', '.join(names)}); "
                         "name the one with -ModelName")
    if target not in names:
        raise ValueError(f"{option}: '{target}' is not a model of the profile {profile} ({', '.join(names)})")
    if value.lower() == "off":
        label = "drafter (no speculation)" if kind == "draft" else "weight sidecar"
        print(f"serve: {option} off: '{target}' serves without its {label}")
        return "off"
    file = Path(value).absolute()
    if not file.is_file():
        raise ValueError(f"{option} {value}: no such file")
    verb = "drafts with" if kind == "draft" else "reads its weight sidecar from"
    print(f"serve: {option}: '{target}' {verb} {file}")
    return str(file)


def _resolve_companion(c, folder, transfers, ask):
    args, review = transfers.args, transfers.review
    who = f"the {_LABELS[c.kind]} of '{c.name}'"
    refresh = args.fetch and not (args.model or review.active)
    desktop = review.active or review.offline
    if c.kind == "adapter" and not c.file.startswith(PORTABLE) and not ((args.fetch or desktop) and c.downloads):
        # A plain launch leaves validation of a configured, incomplete adapter to Looper.
        want = Path(c.file).absolute()
        if want.is_file() and not want.with_suffix(".json").is_file():
            print(f"serve: WARNING: {who}, {want}, has no {want.with_suffix('.json').name} beside it; the Looper reads both")
            if getattr(args, "switchcheck", False):
                raise MissingCompanion(who)
            return None
    found, reason = _lookup(c, folder, transfers.store, transfers.root, local=desktop, refresh=refresh)
    if found:
        if review.active and (c.kind not in review.local or Path(review.local[c.kind]["path"]) != found):
            raise ValueError(CHANGED)
        if reason == "profile":
            return None
        if reason == "local":
            print(f"serve: using {who} from the model folder: {found}")
            return found
        if reason == "repository":
            message = f"using {found} (found by its repository, {c.downloads[0]['repo']}, in the model folder)"
        elif reason == "beside":
            message = f"using {found}, beside the model"
        else:
            verb = "using" if c.kind == "template" else "serving"
            message = f"{verb} the copy a complete fetch left, {found}"
        print(f"serve: {who}, {c.file}, is not there; {message}")
        return found
    if review.active and c.kind in review.local:
        raise ValueError(CHANGED)
    if args.fetch and c.downloads:
        path = transfers.fetch(c.downloads, who)
        if not c.file.startswith(PORTABLE) and path == Path(c.file).absolute():
            return None
        print(f"serve: {who}, {c.file}, is not there; using {path} (its brilliance-fetch-{c.kind} line)")
        return path
    return _missing(c, who, transfers, ask)


def resolve_model_files(root, user_dir, args, lines, *, settings_hf_cache="", check_fetch=None):
    """Calculate launch overrides without changing the YAML or the server environment.

    The caller supplies the effective settings and validates activation and removed
    profiles. A Desktop review is a single-use capability, never inherited by the server.
    """
    from .settings import can_ask

    lines = lines.splitlines() if isinstance(lines, str) else list(lines)
    entries = list(model_entries(lines))
    models = [entry for entry, _ in entries if entry.model]
    result = Resolution(models, models.copy())
    names = [entry.name for entry in models]
    target = args.modelname or (names[0] if len(names) == 1 else "")
    model = Path(args.model).absolute() if args.model else None
    if model and not model.exists():
        raise ValueError(f"-Model {args.model}: no such file or folder")
    store = fetch_store(args.modeldir, settings_hf_cache)
    review = _Review(args, store, model)
    transfers = _Transfers(root, store, args, review)
    ask = (not (review.active or review.offline or args.whatif or args.check or args.install or args.advise
                or getattr(args, "estimatedir", "")) and can_ask(args.noprompt))
    overrides = {}
    for kind in ("draft", "sidecar"):
        value = getattr(args, kind)
        if value:
            overrides[kind] = _override(kind, value, names, target, args.profile)
    primary = _primary(lines, entries, args.profile, check_fetch) if args.fetch and not model else None
    review.validate(root, store, model, primary, entries, args)
    source = "-Model"
    if primary:
        model = transfers.fetch([primary], "the model")
        source = "-Fetch"
    elif model and args.fetch:
        print(f"serve: -Fetch with -Model: the model is {model}; only the files the profile declares beside it are fetched")
    # Translate local references even for a plain launch. The cache also
    # resolves uninstalled Sandbox entries on a later switch or service start.
    # Provenance: Resolution.sources names the source of each override, and the
    # served entries carry the source of the chosen model for preview and launch.
    roots = [p for p in (store, user_dir / "models", root / "models") if p]
    paths = []
    for entry in models:
        relative = _relative(entry.model)
        if not relative or (model and entry.name == target):
            continue
        if store:
            result.env["BRILLIANCE_HF_CACHE"] = str(store)
            result.sources["BRILLIANCE_HF_CACHE"] = "model folder"
        spec = None
        if len(models) == 1:
            spec = next((d for d in profile_downloads("\n".join(lines), "Built-in") if d["kind"] == "model"), None)
        found = select_local_model(entry.model, roots, root, spec)
        sub = versioned_local_dir(spec, root)
        if sub and sub.casefold() not in relative.casefold().split("/")[:-1]:
            relative = str(Path(spec["repo"]) / sub / (spec["file"] or Path(relative).name))
        expected = roots[0] / relative
        resolved = found or expected
        if len(models) == 1:
            model, source = resolved, "model folder"
        else:
            if resolved != expected or not store:
                if "|" in str(resolved) or any(s in entry.name for s in "|="):
                    raise ValueError("invalid model name or path in the override")
                paths.append(f"{entry.name}={resolved}")
            entry.model = str(resolved)
            entry.source = "model folder"
    if paths:
        result.set("PATHS", "|".join(paths), "model folders")
    if not model:
        for entry in models:
            if REPO_NAME.fullmatch(entry.model) or Path(entry.model).exists():
                continue
            hit = renamed_copy(root, Path(entry.model).absolute(), report=print)
            if not hit:
                continue
            alternate, explanation = hit
            if len(models) == 1:
                model, source = alternate, "the renamed-repository check"
                print(f"serve: the profile's model: {entry.model} is not there; using {model}, "
                      f"the same file under {explanation}")
            else:
                print(f"serve: note: model {entry.name}'s model: {entry.model} is not there; "
                      f'the same file is {alternate}, under {explanation}. Serve it with -Model "{alternate}" -ModelName {entry.name}')
    if model:
        result.set("PATH", model, source)
        if args.modelname:
            result.set("NAME", args.modelname, "-ModelName")
        result.served = [entry for entry in models if entry.name != target]
        result.served.append(ModelEntry(target, str(model), source))
    folders = {entry.name: model_folder(entry.model) for entry in result.served}
    for kind in COMPANIONS:
        if kind == "draft" and args.cpu:
            continue
        values = {target: overrides[kind]} if kind in overrides else {}
        for entry, items in entries:
            if kind not in items or entry.name in values:
                continue
            value = _resolve_companion(items[kind], folders.get(entry.name), transfers, ask)
            if value:
                values[entry.name] = str(value)
        if values:
            if any("|" in value or "|" in key or "=" in key for key, value in values.items()):
                raise ValueError(f"invalid model name or {_LABELS[kind]} path in the override")
            origin = "the " + ("sidecar" if kind == "sidecar" else _LABELS[kind]) + " check"
            if kind in overrides:
                origin = f"-{kind.title()} and " + origin
            result.set(kind.upper(), "|".join(f"{key}={value}" for key, value in values.items()), origin)
    if review.calls:
        raise ValueError(CHANGED)
    review.check_files()
    return result
