"""Whole-package release discovery, downloads and optional daily notices.

The cache is advisory. Update and repair always use fresh release metadata
in memory, and the transaction verifies each download before unpacking it.
"""

import ctypes
from datetime import datetime
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import time
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener, url2pathname

if __name__ == "__main__" and not __package__:
    # Background refresh runs as an isolated script with the bundled interpreter.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine import settings
else:
    from . import settings


API = "https://api.github.com/repos/adamczhang/Brilliance/releases?per_page=30"
_GITHUB = {"api.github.com", "github.com"}
_ASSET_HOSTS = _GITHUB | {"release-assets.githubusercontent.com", "objects.githubusercontent.com",
                          "github-releases.githubusercontent.com"}


class Version(NamedTuple):
    text: str
    numbers: tuple[int, int, int]
    pre: str


def version(s) -> Version | None:
    """Runtime equivalent of tools/brl_version.py for both semver and ship dates."""
    if not isinstance(s, str):
        return None
    text = s.strip().removeprefix("v")
    match = re.fullmatch(r"([0-9]+)\.([0-9]+)\.([0-9]+)(?:-([0-9A-Za-z.-]+))?", text)
    if not match:
        return None
    try:
        return Version(text, tuple(map(int, match.groups()[:3])), match[4] or "")
    except ValueError:  # A tag exceeding Python's integer conversion limit.
        return None


def installed_version(s) -> Version | None:
    v = version(s)
    # Never offer the original same-day build as an upgrade to an installed respin.
    return v._replace(pre="") if v and v.text in {"2026.12.18-r2", "2026.12.30-r2"} else v


def compare(a: Version, b: Version) -> int:
    def key(v):
        # Numeric identifiers precede words. A release follows its candidates.
        parts = tuple((0, int(p)) if p.isdigit() else (1, p) for p in v.pre.split("."))
        return v.numbers, not v.pre, parts

    left, right = key(a), key(b)
    return (left > right) - (left < right)


class Selection(NamedTuple):
    version: Version
    release: dict
    zip: dict
    sha: dict | None
    pre: bool


def asset_pattern(version: str, suffix: str) -> re.Pattern:
    return re.compile(rf"\ABrilliance-{re.escape(version)}-([0-9a-f]{{7,40}})-win64{re.escape(suffix)}\.zip\Z")


def select(rels, pre: bool, suffix: str, stable_full_migration: bool = False) -> Selection | None:
    best = None
    for release in rels:
        if not isinstance(release, dict) or release.get("draft"):
            continue
        preview = release.get("prerelease")
        if stable_full_migration and (release.get("draft") is not False or preview is not False):
            continue
        v = version(release.get("tag_name"))
        if not v or ((not pre or stable_full_migration) and (preview or v.pre)):
            continue
        if best and compare(v, best.version) <= 0:
            continue
        assets = release.get("assets")
        if not isinstance(assets, list):
            continue
        named = [a for a in assets if isinstance(a, dict) and isinstance(a.get("name"), str)]
        pattern = asset_pattern(v.text, suffix)
        package = next((a for a in named if pattern.fullmatch(a["name"])), None)
        if package:
            # Never quietly fall back to an older release if a checksum is missing.
            sha = next((a for a in named if a["name"] == package["name"] + ".sha256"), None)
            best = Selection(v, release, package, sha, bool(preview))
    return best


def elevated() -> bool:
    """Unknown privileges must never enable inherited test overrides."""
    try:
        adv = ctypes.WinDLL("advapi32")
        size = ctypes.c_ulong(68)  # SECURITY_MAX_SID_SIZE
        sid = ctypes.create_string_buffer(size.value)
        member = ctypes.c_int()
        # WinBuiltinAdministratorsSid and the effective token, including UAC filtering.
        if not adv.CreateWellKnownSid(26, None, sid, ctypes.byref(size)):
            return True
        if not adv.CheckTokenMembership(None, sid, ctypes.byref(member)):
            return True
        return bool(member.value)
    except (AttributeError, OSError, ctypes.ArgumentError):
        return True


def feed() -> str:
    override = os.environ.get("BRILLIANCE_UPDATE_API")
    return override if override and not elevated() else API


def _check_source(uri, hosts):
    # Validate the entire authority. In particular, do not accept credentials,
    # alternate ports, encoded hostnames or a suffix match on github.com.
    if isinstance(uri, str) and not re.search(r"[\x00-\x20\\\x7f]", uri):
        try:
            u = urlsplit(uri)
            if u.scheme == "https" and u.netloc.lower().removesuffix(":443") in hosts:
                return
        except ValueError:
            pass
    raise RuntimeError("update source is not an https address on GitHub; refused")


class _GitHubRedirect(HTTPRedirectHandler):
    def __init__(self, asset):
        self.hosts = _ASSET_HOSTS if asset else _GITHUB

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_source(newurl, self.hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _github_opener(asset):
    # The bundled Windows runtime must not accept a replacement CA bundle
    # from an inherited SSL_CERT_FILE or SSL_CERT_DIR in an elevated process.
    if os.name == "nt":
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        for cert, encoding, trust in ssl.enum_certificates("ROOT"):
            if encoding == "x509_asn" and (trust is True or ssl.Purpose.SERVER_AUTH.oid in trust):
                try:
                    context.load_verify_locations(cadata=cert)
                except ssl.SSLError:
                    # As in ssl.load_default_certs, skip unsupported certificates.
                    continue
    else:
        context = ssl.create_default_context()
    return build_opener(_GitHubRedirect(asset), HTTPSHandler(context=context))


def _rate_limit_message(headers):
    when = "within the hour"
    try:
        reset = int(headers.get("X-RateLimit-Reset", 0))
        if reset > 0:
            when = datetime.fromtimestamp(reset).strftime("%I:%M %p").lstrip("0")
    except (ValueError, OverflowError, OSError):
        pass
    return f"GitHub's limit for requests without an account is used up on this network; try again after {when}"


def get(uri: str, out_file: Path | None, timeout: int) -> str | None:
    """Read release metadata directly or stream a package asset into fresh staging."""
    official = feed() == API
    if official:
        _check_source(uri, _GITHUB)
    u = urlsplit(uri)
    if u.scheme == "file" and u.netloc.lower() in ("", "localhost"):
        stream = Path(url2pathname(u.path)).open("rb")
    elif u.scheme in ("https", "http"):
        req = Request(uri, headers={"User-Agent": "Brilliance-updater", "Accept": "application/vnd.github+json"})
        opener = _github_opener(bool(out_file)) if official else build_opener()
        try:
            stream = opener.open(req, timeout=timeout)
        except HTTPError as exc:
            exc.close()
            if exc.code == 403 and exc.headers.get("X-RateLimit-Remaining") == "0":
                raise RuntimeError(_rate_limit_message(exc.headers)) from None
            raise RuntimeError(f"could not reach {u.hostname}: HTTP {exc.code} {exc.reason}") from None
        except (OSError, HTTPException) as exc:
            raise RuntimeError(f"could not reach {u.hostname}: {exc}") from exc
    else:
        raise RuntimeError("unsupported update source; refused")
    try:
        with stream:
            if not out_file:
                return stream.read().decode("utf-8-sig")
            with Path(out_file).open("xb") as dest:
                shutil.copyfileobj(stream, dest, length=1024 * 1024)
    except HTTPException as exc:
        raise RuntimeError(f"download from {u.hostname} failed: {exc}") from exc


def releases(timeout: int) -> list[dict]:
    data = json.loads(get(feed(), None, timeout))
    # Older staged feeds serialized a single PowerShell object without an array.
    if isinstance(data, dict) and "tag_name" in data:
        data = [data]
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise RuntimeError("invalid release list")
    return data


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _preferences(layout):
    # Notices honor opt-outs even if an unrelated setting is invalid.
    return {k.lower(): v for k, v in _read_json(layout.user_dir / "settings.json").items()}


def channel(layout) -> str:
    if layout.kind != "scoop":
        value = _preferences(layout).get("update_channel")
        if isinstance(value, str) and value.lower() == "prerelease":
            return "prerelease"
    return "stable"


def check_on(layout) -> bool:
    return (os.environ.get("BRILLIANCE_NO_UPDATE_CHECK") != "1" and
            _preferences(layout).get("update_check") is not False)


def set_channel(layout, c: str) -> None:
    if c.lower() not in ("stable", "prerelease"):
        raise RuntimeError(f"-Channel takes stable or prerelease, not '{c}'")
    path = layout.user_dir / "settings.json"
    try:
        # Changing channels must not normalize unrelated settings or prevent
        # the user from correcting an invalid old channel.
        current = settings.read_settings(path, validate=False)
        if current.newer:
            raise RuntimeError(f"{path} was written by a newer Brilliance (schema {current.data['schema']}); "
                               "edit update_channel there by hand")
        settings.write_settings(current, {**current.data, "update_channel": c.lower()}, validate=False)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc


def cache_path(suffix: str) -> Path | None:
    folder = os.environ.get("LOCALAPPDATA")
    if not folder or not re.fullmatch(r"(?:-[a-z0-9]+)+", suffix):
        return None
    return Path(folder) / "Brilliance" / f"update-check{suffix}.json"


def refresh(suffix: str) -> None:
    path = cache_path(suffix)
    if not path:
        return
    old = _read_json(path)
    now = int(time.time())
    data = {"checked": now, "attempted": now, "ok": False, "error": "",
            "stable": old.get("stable"), "prerelease": old.get("prerelease")}
    try:
        rels = releases(5)
        offers = {}
        for name in ("stable", "prerelease"):
            best = select(rels, name == "prerelease", suffix)
            offers[name] = ({"version": best.version.text, "prerelease": best.pre,
                             "asset": best.zip["name"]} if best else None)
        data.update(offers, ok=True)
    except Exception as exc:
        # A transient failure keeps the previous offers, but counts as an attempt.
        data["error"] = str(exc)
    path.parent.mkdir(parents=True, exist_ok=True)
    settings.atomic_json(path, data)


def _print_notice(layout, suffix, current, cached):
    name = channel(layout)
    offer = cached.get(name)
    if not isinstance(offer, dict):
        return
    v = version(offer.get("version"))
    asset = offer.get("asset")
    if not v or not isinstance(asset, str) or not asset_pattern(v.text, suffix).fullmatch(asset):
        return
    if name == "stable" and (v.pre or offer.get("prerelease")):
        return
    if compare(v, current) > 0:
        how = "scoop update brilliance" if layout.kind == "scoop" else ".\\Updater.exe -Update"
        label = " (pre-release)" if offer.get("prerelease") else ""
        print(f"Brilliance {v.text}{label} is available: {how}")


def notice(layout, suffix: str, notice: bool, start_refresh: bool, wait_refresh: bool) -> None:
    if layout.kind == "source" or not check_on(layout):
        return
    current = installed_version(layout.version)
    path = cache_path(suffix)
    if not current or not path:
        return
    cached = _read_json(path)
    if notice:
        _print_notice(layout, suffix, current, cached)
    if not start_refresh:
        return

    now = int(time.time())
    last = max((t for t in (cached.get("checked"), cached.get("attempted")) if type(t) is int), default=0)
    if last and -3600 < now - last < 86400:
        return
    # Write before dispatch so even an interrupted refresh is throttled.
    mark = {"checked": cached.get("checked", 0), "attempted": now,
            "ok": cached.get("ok", False), "error": cached.get("error", ""),
            "stable": cached.get("stable"), "prerelease": cached.get("prerelease")}
    path.parent.mkdir(parents=True, exist_ok=True)
    settings.atomic_json(path, mark)
    if wait_refresh:
        refresh(suffix)
    else:
        subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--refresh", suffix],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--refresh":
    refresh(sys.argv[2])
