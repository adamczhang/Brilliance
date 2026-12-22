"""Renamed Hugging Face repositories: one model under both names (libexec/brilliance/repo-aliases.json).

The Desktop's twin of what hfget.ps1 and serve.ps1 read from the same map. A repository its owner renamed
keeps users' copies in the old name's folder (<store>/<owner>/<repo>); the hub redirects the old name. A copy
under either name is used where it is (nothing is moved or renamed), and a new download goes to the current
name's folder. Checks: win/tests/dashboard_repo_alias_test.py.
"""

import json
import os
import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_cache = {}


def _map_path():
    override = os.environ.get("BRILLIANCE_REPO_ALIASES_TEST")   # win/tests only
    if override:
        return Path(override)
    win = _HERE.parent
    for p in (win / "libexec" / "brilliance" / "repo-aliases.json", win / "libexec" / "repo-aliases.json"):
        if p.is_file():
            return p
    return None


def entries():
    """The map's renamed entries, each with str 'from' and 'to'; [] without a readable map."""
    path = _map_path()
    key = str(path) if path else ""
    try:
        stamp = path.stat().st_mtime_ns if path else 0
    except OSError:
        stamp = 0
    cached = _cache.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    found = []
    if path:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            found = [e for e in data.get("renamed", []) if isinstance(e, dict)
                     and isinstance(e.get("from"), str) and isinstance(e.get("to"), str)]
        except (OSError, ValueError, AttributeError):
            found = []
    _cache[key] = (stamp, found)
    return found


def names(repo):
    """The current name first, then the old names; [repo] for a repository with no entry."""
    current = repo
    for e in entries():
        if repo.casefold() in (e["from"].casefold(), e["to"].casefold()):
            current = e["to"]   # the map's spelling, as the Hub has it
            break
    return [current, *[e["from"] for e in entries() if e["to"].casefold() == current.casefold()]]


def canonical(repo):
    return names(repo)[0]


def _record(folder, file):
    """hfget's recorded key for `file` in a repository folder, or ''."""
    for m in (folder / (".hfget-manifest-" + re.sub(r"[\\/]", "_", file)), folder / ".hfget-manifest"):
        try:
            for line in m.read_text(encoding="ascii", errors="replace").splitlines():
                key, _, path = line.partition("\t")
                if path == file:
                    return key
        except OSError:
            continue
    return ""


def _entry_for(repo):
    for e in entries():
        if repo.casefold() in (e["from"].casefold(), e["to"].casefold()):
            return e
    return None


def checked(folder, repo, file):
    """Whether `folder` (a repository folder of `repo`'s entry) holds `file` as the map vouches for it:
    the verified size, and a download record, when there is one, with that SHA-256; a file the map does
    not list needs hfget's record."""
    path = folder / file
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
    except OSError:
        return False
    entry = _entry_for(repo)
    record = _record(folder, file)
    verified = next((v for v in (entry or {}).get("verified", []) if isinstance(v, dict)
                     and str(v.get("file", "")).casefold() == file.casefold()), None)
    if verified:
        if size != verified.get("bytes"):
            return False
        return not record or record.removeprefix("sha256:").casefold() == str(verified.get("sha256", "")).casefold()
    return bool(record)


def copy_under_other_name(raw):
    """A configured path under one name of a renamed repository whose file is not there: the same file under
    another name, or None. The path must hold the /<owner>/<repo>/ of an entry's name."""
    norm = str(raw).replace("\\", "/")
    for e in entries():
        for here, there in ((e["from"], e["to"]), (e["to"], e["from"])):
            seg = "/" + here + "/"
            i = norm.casefold().find(seg.casefold())
            if i < 0:
                continue
            folder = Path(norm[:i] + "/" + there)
            file = norm[i + len(seg):]
            if checked(folder, there, file):
                return folder / file
    return None


def held_folder(store, repo, file):
    """The folder under `store` of any name of `repo` that hfget recorded `file` complete in, current name first."""
    mark = ".hfget-manifest-" + re.sub(r"[\\/]", "_", file)
    for n in names(repo):
        folder = Path(store) / n
        if (folder / mark).is_file():
            return folder
    return None
