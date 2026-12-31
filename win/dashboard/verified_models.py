"""Read reviewed Windows launch results. The selected engine supplies data only."""
from datetime import date
import hashlib
import json
from pathlib import Path
import re

from catalog import FETCH, MODEL_PROVIDERS, safe_size


TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}")
CHECKS = {"chat", "classification", "automatic tool", "required tool", "picture",
          "two video orders", "embed", "rerank", "asr", "image", "video"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def token(value):
    return isinstance(value, str) and TOKEN.fullmatch(value) and not value.endswith(".")


def _label(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][- A-Za-z0-9_.,()+%']{0,299}", value)


def _strings(items, valid):
    return isinstance(items, list) and all(valid(x) for x in items) and len(items) == len(set(items))


def identity(model):
    return model["repo"], model["file"], model["revision"]


def validate(data):
    """Reject unknown fields too. Receipts contain private paths and request data."""
    require(set(data) == {"schema", "models"} and type(data["schema"]) is int and data["schema"] == 1
            and isinstance(data["models"], list), "Invalid verified model registry")
    seen, cases = set(), set()
    for m in data["models"]:
        require(set(m) == {"name", "repo", "file", "source", "revision", "bytes", "sha256",
                           "limitations", "download_profile", "runs"}, "Invalid model fields")
        repo, filename, revision = identity(m)
        require(_label(m["name"]) and len(repo.split("/")) == 2 and all(map(token, repo.split("/")))
                and m["source"] in ("rad", "conversion", "checkpoint"), "Invalid model identity")
        require((filename == "" if m["source"] == "checkpoint" else
                 filename.endswith(".rad") and all(map(token, filename.split("/")))), "Invalid filename")
        require(revision is None or re.fullmatch("[0-9a-f]{7,40}", revision), "Invalid revision")
        require(m["source"] != "conversion" or revision is None, "Conversion cannot have a Hub pin")
        require(identity(m) not in seen, "Duplicate model")
        seen.add(identity(m))
        require((m["bytes"] is None or safe_size(m["bytes"]))
                and (m["sha256"] is None or re.fullmatch("[0-9a-f]{64}", m["sha256"]))
                and _strings(m["limitations"], _label), "Invalid file metadata")
        runs = m["runs"]
        require(isinstance(runs, list) and runs, "Missing launch results")
        for r in runs:
            require(set(r) == {"case", "date", "build", "edition", "hardware", "profile", "profile_sha256", "mode",
                               "provider", "version", "reader", "extensions", "buses", "ppc",
                               "checks", "limitations", "result"}, "Invalid launch fields")
            require(all(token(r[key]) for key in ("case", "hardware", "version", "reader"))
                    and r["provider"] == runs[0]["provider"] in MODEL_PROVIDERS
                    and r["edition"] in ("server", "full") and r["result"] == "pass"
                    and re.fullmatch("[0-9a-f]{40}", r["build"])
                    and date.fromisoformat(r["date"]).isoformat() == r["date"], "Invalid provenance")
            key = r["date"], r["build"], r["edition"], r["case"]
            require(key not in cases, "Duplicate launch")
            cases.add(key)
            require(r["mode"] in ("profile", "custom", "override", "local")
                    and (r["profile"] == "" if r["mode"] == "local" else token(r["profile"]))
                    and (re.fullmatch("[0-9a-f]{64}", r["profile_sha256"]) if r["mode"] == "profile"
                         else r["profile_sha256"] is None)
                    and _strings(r["extensions"], token) and type(r["ppc"]) is bool, "Invalid route")
            buses = r["buses"]
            require(isinstance(buses, list) and buses and all(type(b) is int and 0 <= b <= 255 for b in buses)
                    and len(buses) == len(set(buses)), "Invalid PCI buses")
            require(r["checks"] and _strings(r["checks"], CHECKS.__contains__)
                    and _strings(r["limitations"], _label), "Invalid checks")
        profile = m["download_profile"]
        if profile is not None:
            require(token(profile) and revision and len(revision) == 40 and m["source"] != "conversion"
                    and any(r["profile"] == profile and r["mode"] == "profile" for r in runs),
                    "No matching launch for download")
    return data


def matches_profile(root, model, *, source=None):
    """Only offer the reviewed profile if this install still fetches that exact input."""
    profile = model["download_profile"]
    try:
        path = Path(root) / "profiles" / (profile + ".yaml")
        if path.stat().st_size > 256 * 1024:
            return False
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except (OSError, ValueError):
        return False
    if source is not None and source != text:
        return False
    primary = [m.groups()[1:] for m in FETCH.finditer(text) if not m["kind"]]
    repo, filename, revision = identity(model)
    if primary != [(repo, revision, filename or None, None)]:
        return False
    tp = re.findall(r"^    tp: +(\d+)[ \t]*(?:#.*)?$", text, re.M)
    digests = {hashlib.sha256(raw).hexdigest()}
    if b"brl://hf/" in raw:
        # Compare the exact pre-migration bytes to the recorded launch.
        # These historical prefixes are hash inputs only, never filesystem paths.
        for prefix in (b"D:/models/hf/", b"C:/models/hf/"):
            digests.add(hashlib.sha256(raw.replace(b"brl://hf/", prefix)).hexdigest())
    return any(r["mode"] == "profile" and r["profile"] == profile and r["profile_sha256"] in digests
               and tp == [str(len(r["buses"]))]
               for r in model["runs"])


def _id(model):
    repo, filename, revision = identity(model)
    return f"{repo}/{filename}@{revision or 'unversioned'}"


def _public(root, model):
    repo, filename, revision = identity(model)
    url = "https://huggingface.co/" + repo
    if revision and len(revision) == 40:
        url += f"/blob/{revision}/{filename}" if filename else f"/tree/{revision}"
    runs = [dict(r, cards=len(r["buses"])) for r in model["runs"]]
    return dict(model, id=_id(model), url=url,
                format="rad" if filename else "checkpoint", provider=runs[0]["provider"], runs=runs,
                cards=sorted({r["cards"] for r in runs}),
                checks=list(dict.fromkeys(c for r in runs for c in r["checks"])),
                download_profile=model["download_profile"] if model["download_profile"]
                and matches_profile(root, model) else None)


def _models(engine_root):
    """Return no results for older or damaged installations. Never fall back to another build."""
    if engine_root is None:
        return []
    try:
        base = Path(engine_root) / "libexec"
        for folder in (base / "brilliance", base):
            path = folder / "verified-models.json"
            if path.is_file():
                if path.stat().st_size > 4 * 1024 * 1024:
                    return []
                return validate(json.loads(path.read_text(encoding="utf-8-sig")))["models"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return []
    return []


def catalog(engine_root):
    return {"schema": 1, "models": [_public(engine_root, m) for m in _models(engine_root)]}


def require_download(root, verified_id, name, source, downloads):
    """Recheck the selected receipt and the exact profile used to plan this request."""
    primary = [(d["repo"], d["file"] or "", d["revision"]) for d in downloads if d["kind"] == "model"]
    require(any(m["download_profile"] == name and _id(m) == verified_id
                and primary == [identity(m)] and matches_profile(root, m, source=source)
                for m in _models(root)),
            "This verified download is no longer available. Refresh Verified models and review it again.")
