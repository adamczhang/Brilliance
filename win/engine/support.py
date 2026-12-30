"""Local support report preparation and opt-in submission of reviewed bytes."""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import errno
from hashlib import sha256
import http.client
import ipaddress
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
from urllib.parse import urlsplit
import zipfile

from . import processes


class ReportError(Exception):
    """Safe diagnostic. Never print an underlying exception or server message."""


def _warning(message):
    print("WARNING: " + message, file=sys.stderr)


def _info(message):
    print("INFO: " + message, file=sys.stderr, flush=True)


def _local(value, label):
    # Never resolve a link or probe a descendant before checking its ancestors.
    raw = os.path.expanduser(value)
    refused = f"{label} must be on a local drive."
    if re.match(r"^[\\/]{2}|^[^\\/:]+::", raw):
        raise ReportError(refused)
    path = Path(os.path.abspath(raw))
    if os.name == "nt":
        if not re.fullmatch(r"[A-Za-z]:\\[^:]*", str(path)):
            raise ReportError(refused)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if kernel.GetDriveTypeW(path.anchor) not in (2, 3, 6):  # removable, fixed, RAM
            raise ReportError(refused)
        if any(os.path.isreserved(segment) for segment in path.parts[1:]):
            raise ReportError(refused)
        kernel.GetFileAttributesW.restype = ctypes.c_uint32
    part = Path(path.anchor)
    for segment in path.parts[1:]:
        part /= segment
        if os.name == "nt":
            attrs = kernel.GetFileAttributesW(str(part))
            if attrs == 0xFFFFFFFF:
                if ctypes.get_last_error() in (2, 3):  # file or path not found
                    break
                raise ReportError(f"{label} could not be accessed.")
            linked = attrs & 0x400  # FILE_ATTRIBUTE_REPARSE_POINT, including placeholders
        else:
            linked = part.is_symlink()
        if linked:
            raise ReportError(f"{label} uses a link or placeholder. Use the file's local path.")
    return path


def _inside(path, directory):
    # Also catch an 8.3 alias for an existing directory.
    return directory in path.parents or (
        directory.exists() and path.exists() and any(directory.samefile(p) for p in path.parents)
    )


def _read(path, limit, label):
    try:
        with path.open("rb") as src:
            data = src.read(limit + 1)
    except OSError:
        raise ReportError(f"{label} could not be opened as a readable file.") from None
    if len(data) > limit:
        raise ReportError(f"{label} exceeds the {limit}-byte limit.")
    return data


def _text(data, label, *, allow_bom=False):
    try:
        value = data.decode("utf-8")
    except UnicodeError:
        raise ReportError(f"{label} must be valid UTF-8.") from None
    if "\0" in value:
        raise ReportError(f"{label} contains a NUL byte.")
    if value.startswith("\ufeff") and not allow_bom:
        raise ReportError(f"{label} must be UTF-8 without a BOM.")
    return value.removeprefix("\ufeff")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _object(text, label):
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    raise ReportError(f"{label} must be a valid JSON object.")


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


MARKER = "[redacted]"
# The same setting names apply to JSON properties, YAML, flags and log entries.
# Leave token counts, tokenizer names, model hashes and PCI addresses intact.
_NAMES = {
    "authorization_header": r"(?:proxy[-_ ]?)?authorization",
    "api_key_or_token": (
        r"(?:[a-z][a-z0-9]*[-_])*(?:api[-_ ]?key|(?:access|refresh|auth|bearer)[-_ ]?token)"
        r"|(?:hf|gh|github|huggingface|openai|cloudflare)[-_ ]?token|token|client[-_ ]?secret|secret"
    ),
    "password": r"(?:[a-z][a-z0-9]*[-_])*(?:password|passwd)|pwd",
    "private_setting": (
        r"(?:[a-z][a-z0-9]*[-_])*api[-_ ]?key[-_ ]?(?:env|file)|private[-_][a-z0-9_-]+"
        r"|cookie|set[-_ ]?cookie|host[-_ ]?name|computer[-_ ]?name|user[-_ ]?name"
        r"|tenant[-_ ]?id|proxy[-_ ]?url|endpoint"
    ),
}
_FIELD = "|".join(f"(?P<{kind}>{name})" for kind, name in _NAMES.items())
_KEY = re.compile(_FIELD, re.I)
_YAML = re.compile(
    r"""^(?P<head>(?P<indent>[ \t]*)(?:-[ \t]+)?["']?(?:""" + _FIELD +
    r""")["']?[ \t]*:[ \t]*)(?P<value>[^\r\n]*)""", re.I
)
_SCALAR = r'''"(?:\\.|[^"\\\r\n])*"?|'(?:''|[^'\r\n])*'?|[^\s,;}\]]+'''
_SETTINGS = {}
for _kind, _name in _NAMES.items():
    _prefix = r"(?:[a-z]+[ \t]+)?" if _kind == "authorization_header" else ""
    _SETTINGS[_kind] = re.compile(
        rf"""(?P<head>(?<![\w-])(?:(?:\$env:)?["']?(?:{_name})(?![\w-])["']?[ \t]*[=:][ \t]*"""
        rf"""|--?(?:{_name})(?![\w-])[ \t]+))(?!(?:"|')?\[redacted\]){_prefix}(?:{_SCALAR})""", re.I
    )
_DEBUG = re.compile(
    r"(?P<head>(?<!\S)(?:D(?:\[[^\r\n\]]+\])*[ \t]+(?:\S*server\.cpp:\d+[ \t]+)?"
    r"|\[DEBUG\][ \t]+)req[ \t]+\S+[ \t]+last user:[ \t]*)[^\r\n]+"
)
_HEADER = re.compile(r"(?P<head>(?:^|(?<=[\r\n]))[ \t]*(?:proxy[-_ ]?)?authorization[ \t]*:[ \t]*)[^\r\n]+", re.I)
_RULES = {
    "url_userinfo": re.compile(r"(?P<head>\bhttps?://)[^\s/@]+(?=@[^\s/]+)", re.I),
    "branded_token": re.compile(r"\b(?:hf_[a-zA-Z0-9]{16,}|gh[pousr]_[a-zA-Z0-9]{16,}|github_pat_[a-zA-Z0-9_]{16,}|sk-(?:proj-)?[a-zA-Z0-9_-]{16,})\b"),
    "windows_user": re.compile(r'(?P<head>\b[A-Z]:[\\/]+Users[\\/]+)[^\\/:*"<>|\r\n]+(?=[\\/"\r\n]|$)', re.I),
    "ipv6": re.compile(
        r"(?<![\w:])(?:[0-9a-f]{0,4}:){2,8}(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}|[0-9a-f]{0,4})"
        r"(?:%[A-Za-z0-9_.-]+)?(?![\w:]|\.[0-9])", re.I
    ),
    "ipv4": re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w]|\.[0-9])"),
}


def _yaml_blocks(value, counts):
    # Consume literal/folded blocks and nested private mappings as a unit.
    indent = None
    lines = []
    for line in value.splitlines(keepends=True):
        if indent is not None:
            if not line.strip() or line.startswith((indent + " ", indent + "\t")):
                continue
            indent = None
        match = _YAML.match(line)
        if match:
            counts[next(k for k in _NAMES if match[k] is not None)] += 1
            if not match["value"] or match["value"].startswith(("|", ">", "#")):
                indent = match["indent"]
            line = match["head"] + '"' + MARKER + '"' + line[match.end():]
        lines.append(line)
    return "".join(lines)


def _hide(value, counts, *, profile=False, log=False, keep=False):
    def replace(match):
        if kind in ("ipv4", "ipv6"):
            try:
                ipaddress.ip_address(match[0].partition("%")[0])
            except ValueError:
                return match[0]
        counts[kind] += 1
        return match.groupdict().get("head", "") + replacement

    if profile:
        value = _yaml_blocks(value, counts)
    replacement = MARKER
    if log:
        if not keep:
            kind = "debug_prompt"
            value = _DEBUG.sub(replace, value)
        kind = "authorization_header"
        value = _HEADER.sub(replace, value)
    replacement = '"' + MARKER + '"' if profile else MARKER
    for kind, pattern in _SETTINGS.items():
        value = pattern.sub(replace, value)
    replacement = MARKER
    for kind, pattern in _RULES.items():
        value = pattern.sub(replace, value)
    return value


def _valid_field(name, value, fields, limits):
    if name in fields["booleans"]:
        return type(value) is bool
    if name in fields["strings"]:
        return value is None or isinstance(value, str) and len(value) <= fields["strings"][name]
    whole = name in fields["counts"] or name in fields["count_series"]
    maximum = limits["max_count"] if whole else limits["numeric_max"]

    def measurement(item):
        return (type(item) is int or not whole and type(item) is float) and 0 <= item <= maximum

    if name in fields["counts"] or name in fields["numbers"]:
        return value is None or measurement(value)
    if name in fields["count_series"] or name in fields["number_series"]:
        return isinstance(value, list) and len(value) <= limits["max_series_items"] and all(map(measurement, value))
    return False


def _check_bench(bench, policy):
    if type(bench.get("schema")) is not int or bench["schema"] != policy["artifacts"]["betterbench"]["schema"]:
        raise ReportError("Unsupported BetterBench schema. Expected schema 2.")
    limits = policy["betterbench"]
    for phase, fields in limits["phases"].items():
        if any(key.lower() == phase and key != phase for key in bench):
            raise ReportError(f"BetterBench {phase} has an invalid phase name.")
        if phase not in bench:
            continue
        if phase == "single_stream":
            groups = bench[phase]
            if not isinstance(groups, dict):
                raise ReportError("BetterBench single_stream must be a category object.")
            if len(groups) > limits["max_categories"]:
                raise ReportError("BetterBench exceeds its category limit.")
            if any(len(name) > limits["max_category_chars"] or not isinstance(rows, list)
                   for name, rows in groups.items()):
                raise ReportError("BetterBench single_stream has an invalid category name or record list.")
        else:
            groups = {"": bench[phase]}
            if not isinstance(bench[phase], list):
                raise ReportError(f"BetterBench {phase} must be an array within the row limit.")
        if sum(map(len, groups.values())) > limits["max_phase_rows"]:
            raise ReportError(f"BetterBench {phase} exceeds its row limit.")
        for rows in groups.values():
            for row in rows:
                if not isinstance(row, dict):
                    raise ReportError(f"BetterBench {phase} rows must be objects.")
                if any(not _valid_field(k, v, fields, limits) for k, v in row.items()):
                    raise ReportError(f"BetterBench {phase} has an unknown or out-of-bounds row field.")


def _bench(text, policy, counts, keep):
    def check_string(value):
        if "\0" in value:
            raise ReportError("BetterBench contains a decoded NUL.")
        if len(value) > limits["max_metadata_string_chars"]:
            raise ReportError("BetterBench exceeds its metadata string limit.")
        value.encode("utf-8")  # also reject lone JSON surrogates in redacted fields

    def clean(value, depth=1, key=""):
        if isinstance(value, (dict, list)) and depth > limits["max_depth"]:
            raise ReportError("BetterBench exceeds its JSON depth limit.")
        if isinstance(value, dict):
            for name, item in value.items():
                check_string(name)
                item = clean(item, depth + 1, name.lower())
                match = _KEY.fullmatch(name)
                kind = match.lastgroup if match else None
                if key == "env" and name.lower() == "host":
                    kind = "private_setting"
                if kind and item is not None:
                    counts[kind] += 1
                    item = MARKER
                value[name] = item
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = clean(item, depth + 1)
        elif isinstance(value, str):
            check_string(value)
            if not keep and key == "error" and re.match(r"^HTTP [0-9]{3}:.+", value, re.I | re.S):
                counts["betterbench_response_body"] += 1
                return value[:9] + " " + MARKER
            return _hide(value, counts)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ReportError("BetterBench contains a non-finite JSON number.")
        return value

    limits = policy["betterbench"]
    bench = _object(text, "BetterBench results.json")
    _check_bench(bench, policy)
    return _json(clean(bench))


def _cards():
    # CPython's Windows WMI helper returns NUL-separated key=value pairs.
    import _wmi

    data = _wmi.exec_query("SELECT Name,DriverVersion FROM Win32_VideoController")
    row = {}
    for field in data.split("\0"):
        key, _, value = field.partition("=")
        if key in ("Name", "DriverVersion"):
            row[key] = value
        if len(row) == 2:
            name, driver = row["Name"], row["DriverVersion"]
            yield {"name": name if 0 < len(name) <= 256 else "unknown",
                   "driver": driver if 0 < len(driver) <= 128 else "unknown"}
            row.clear()


def _environment(log):
    # Only extract settings from the redacted copy.
    version = re.search(r"\bBrilliance[-/v ]+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?)\b", log, re.I)
    lines = re.finditer(r"\.ya?ml:[ \t]+((?:server host|model|kernels|device host:)[ \t]+[^\r\n]{1,2020})\r?$",
                        log, re.I | re.M)
    result = {
        "brilliance_version": version[1] if version and len(version[1]) <= 128 else "unknown",
        "resolved_settings": [m[1] for m in islice(lines, 64)] or "unknown",
        "gpu": "unknown", "ram_gib": "unknown", "windows_build": "unknown",
    }
    if os.name == "nt":
        import winreg
        try:
            result["gpu"] = list(islice(_cards(), 64)) or "unknown"
        except (ImportError, OSError, ValueError):
            pass
        # MEMORYSTATUSEX begins with two DWORDs, followed by seven DWORDLONGs.
        memory = (ctypes.c_uint64 * 8)(64)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory[1]:
            result["ram_gib"] = round(memory[1] / (1 << 30), 2)
        result["windows_build"] = str(sys.getwindowsversion().build)
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as key:
                result["windows_build"] += "." + str(winreg.QueryValueEx(key, "UBR")[0])
        except OSError:
            pass
    return result


def _valid_name(name, kind, policy):
    if not isinstance(name, str) or not re.fullmatch(r'[^\\/:*?"<>|\x00-\x1f]+', name):
        return False
    if kind == "betterbench":
        return name.lower() == policy["artifacts"][kind]["name"]
    return kind in ("profile", "server_log") and Path(name).suffix.lower() in policy["artifacts"][kind]["extensions"]


def _previous(dest, policy):
    entries = list(dest.iterdir())
    if not entries:
        return []
    path = _local(dest / "manifest.json", "Existing manifest")
    raw = _read(path, 1 << 20, "Existing manifest")
    manifest = _object(_text(raw, "Existing manifest", allow_bom=True), "Existing manifest")
    files = manifest.get("files")
    if manifest.get("manifest_version") != 1 or not isinstance(files, list):
        raise ReportError("Choose a new output directory for this report.")
    allowed = {"manifest.json", "report.json", "support-report.zip"}
    for item in files:
        if not isinstance(item, dict) or not _valid_name(item.get("name"), item.get("kind"), policy):
            raise ReportError("Choose a new output directory for this report.")
        allowed.add(item["name"])
    for entry in entries:
        if entry.name not in allowed or not _local(entry, "Existing attachment").is_file():
            raise ReportError("The output directory contains other files. Choose a new output directory.")
    return [entry.name for entry in entries]


def _publish(stage, dest, force, policy):
    if not dest.exists():
        stage.rename(dest)
        return
    _warning("The output directory already exists. Replacing it would overwrite a previous report.")
    if not force:
        raise ReportError("Use a new output directory or explicitly pass -Force to replace a prior report.")
    prior = _previous(dest, policy)
    backup = stage.with_name(stage.name + ".previous")
    dest.rename(backup)
    try:
        stage.rename(dest)
    except OSError:
        if dest.exists():
            _warning(f"The previous report was retained at {backup}.")
        else:
            backup.rename(dest)
        raise
    try:
        for name in prior:
            (backup / name).unlink()
        backup.rmdir()
    except OSError:
        _warning(f"The previous report could not be fully cleaned up at {backup}.")


def _prepare(args, policy):
    inputs = {"server_log": args.Log, "profile": args.Profile, "betterbench": args.BetterBench}
    if not any(inputs.values()):
        raise ReportError("Supply at least one of -Log, -Profile or -BetterBench.")
    dest = _local(args.OutputDirectory, "Output directory")
    if dest.parent == dest:
        raise ReportError("Choose an output directory below the root of a local drive.")
    if dest.is_file():
        raise ReportError("The output directory is an existing file.")
    files, artifacts, contents = [], [], {}
    log = ""
    can_upload = True
    for kind, source in inputs.items():
        if not source:
            continue
        path = _local(source, kind)
        if _inside(path, dest):
            raise ReportError("An input is in the output directory. Choose a different output directory.")
        limit = policy["artifacts"][kind]
        if not _valid_name(path.name, kind, policy):
            if kind == "betterbench":
                raise ReportError("BetterBench input must be named results.json.")
            raise ReportError(f"{kind} must have one of these extensions: {', '.join(limit['extensions'])}.")
        raw = _text(_read(path, limit["max_bytes"], kind), kind, allow_bom=True)
        counts = Counter()
        if kind == "betterbench":
            data = _bench(raw, policy, counts, args.KeepPromptText)
            clean = data.decode()
            name = limit["name"]
        else:
            clean = _hide(raw, counts, profile=kind == "profile", log=kind == "server_log", keep=args.KeepPromptText)
            if kind == "server_log":
                log = clean
            data = clean.encode()
            name = _hide(path.stem, counts) + path.suffix
        if len(data) >= policy["max_github_attachment_bytes"]:
            raise ReportError(f"The redacted {kind} exceeds the GitHub attachment limit.")
        can_upload &= len(data) <= limit["max_bytes"]
        contents[name] = data
        artifacts.append({"kind": kind, "content": clean})
        files.append({"kind": kind, "name": name, "size_bytes": len(data),
                      "sha256": sha256(data).hexdigest(), "redactions": counts})

    environment = _environment(log)
    manifest = {"manifest_version": 1, "issue_number": args.Issue, "include_conversation": args.KeepPromptText,
                "environment": environment, "files": files, "upload_sha256": None}
    if can_upload:
        report = {"schema_version": policy["schema_version"], "environment": environment, "artifacts": artifacts,
                  "consent": {"include_conversation": args.KeepPromptText, "policy_version": policy["policy_version"]}}
        if args.Issue is not None:
            report["issue_number"] = args.Issue
        body = _json(report)
        if len(body) <= policy["max_envelope_bytes"]:
            contents["report.json"] = body
            manifest["upload_sha256"] = sha256(body).hexdigest()
    if not manifest["upload_sha256"]:
        _warning("The prepared files fit individual GitHub attachments but exceed the private upload limits.")
    contents["manifest.json"] = _json(manifest)

    # Only create output after every input has been validated and redacted.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".brilliance-support-") as stage_name:
        stage = Path(stage_name)
        for name, data in contents.items():
            (stage / name).write_bytes(data)
        if args.Zip:
            archive = stage / "support-report.zip"
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
                for name in [file["name"] for file in files] + ["manifest.json"]:
                    bundle.writestr(name, contents[name])
            if archive.stat().st_size >= policy["max_github_attachment_bytes"]:
                archive.unlink()
                _warning("The ZIP exceeds the GitHub attachment limit. Attach the reviewed files individually.")
        _publish(stage, dest, args.Force, policy)
    _info(f"Prepared files in {dest}")
    for line in processes.expert_streaming(log):
        _info(line)
    _info("Review the files before sharing. Use the redacted copies and manifest.json for GitHub attachments.")
    print(json.dumps(manifest))


def _expiry(obj, label):
    value = obj.get("expires_at")
    if isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?(?:Z|[+-](?:0\d|1[0-4]):[0-5]\d)", value
    ):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    raise ReportError(f"{label} has an invalid expiry timestamp.")


def _endpoint(base):
    try:
        url = urlsplit(base)
        host = url.hostname
        if (not host or url.username is not None or url.query or url.fragment or "\\" in base
                or "%" in host or re.search(r"[\x00-\x20\x7f]", base) or url.port == 0):
            raise ValueError
        if url.scheme == "https":
            return url
        if url.scheme == "http" and (host == "localhost" or ipaddress.ip_address(host).is_loopback):
            return url
    except ValueError:
        pass
    raise ReportError("BRILLIANCE_SUPPORT_ENDPOINT must be an HTTPS base URL or an HTTP loopback base URL.")


_UNKNOWN = "The upload result is unknown. Retry with the same ticket and unchanged prepared files before the ticket expires."
_STATUS = {
    400: "The service refused the report. Prepare the files again and review them.",
    401: "The ticket is invalid or expired. Get a new ticket from the support site.",
    409: "This ticket was used for different report bytes. Use the original report or get a new ticket.",
    410: "This ticket belongs to a removed report. Get a new ticket to submit another report.",
    413: "The service refused the report size. Prepare a smaller report or attach the files to GitHub.",
}


def _send(url, token, body, policy, verbose):
    # A single direct request. Never follow redirects, retry automatically, or
    # hand a loopback ticket to a proxy. Never reflect a response body in errors.
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    client = connection(url.hostname, url.port or connection.default_port, timeout=60)
    try:
        try:
            client.connect()
        except (socket.gaierror, ConnectionRefusedError):
            return None
        except OSError as exc:
            if exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EADDRNOTAVAIL):
                return None
            raise
        client.request("POST", url.path.rstrip("/") + "/reports", body, {
            "Authorization": "Bearer " + token, "Content-Type": "application/json; charset=utf-8",
        })
        with client.getresponse() as response:
            status = response.status
            if verbose:
                print(f"VERBOSE: Support service returned HTTP {status}.", file=sys.stderr)
            if status in (404, 503) or response.headers.get_content_type() != "application/json":
                return None
            length = response.length
            data = response.read(65537)
            if len(data) > 65536 or (length is not None and len(data) != length):
                raise ReportError(_UNKNOWN)
            retry = response.getheader("Retry-After", "")
    except (http.client.HTTPException, OSError):
        raise ReportError(_UNKNOWN) from None
    finally:
        client.close()

    try:
        obj = _object(_text(data, "Support service response"), "Support service response")
    except ReportError:
        return None
    if status in (200, 201):
        receipt = obj.get("receipt")
        if not isinstance(receipt, str) or not re.fullmatch("[a-f0-9]{32}", receipt):
            raise ReportError("The service returned an invalid receipt. Retry with the same ticket and unchanged report.")
        _expiry(obj, "Support service receipt")
        return {"receipt": receipt, "expires_at": obj["expires_at"]}
    if status == 429:
        when = f" Retry-After: {retry}." if re.fullmatch(r"[0-9]{1,10}", retry) else ""
        raise ReportError(f"HTTP 429. The service is rate-limiting uploads.{when} "
                          "Retry the unchanged report if the ticket is still valid.")
    fallback = ("Upload was not confirmed. Keep the ticket and report. Attach reviewed files to GitHub if needed: "
                + policy["github_bug_form"])
    raise ReportError(f"HTTP {status}. {_STATUS.get(status, fallback)}")


def _review(path, policy):
    source = _local(path.with_name("manifest.json"), "Manifest")
    manifest = _object(_text(_read(source, 1 << 20, "Manifest"), "Manifest"), "Manifest")
    body = _read(path, policy["max_envelope_bytes"], "Prepared report")
    if manifest.get("manifest_version") != 1 or sha256(body).hexdigest() != manifest.get("upload_sha256"):
        raise ReportError("The prepared report differs from its manifest. Prepare and review it again.")
    envelope = _object(_text(body, "Prepared report"), "Prepared report")
    files, artifacts = manifest.get("files"), envelope.get("artifacts")
    keep = manifest.get("include_conversation")
    consent = envelope.get("consent")
    if (envelope.get("schema_version") != policy["schema_version"]
            or set(envelope) - {"schema_version", "consent", "environment", "issue_number", "artifacts"}
            or type(keep) is not bool or not isinstance(consent, dict)
            or consent.get("include_conversation") is not keep
            or consent != {"policy_version": policy["policy_version"], "include_conversation": keep}
            or envelope.get("issue_number") != manifest.get("issue_number")
            or not isinstance(envelope.get("environment"), dict)
            or _json(envelope["environment"]) != _json(manifest.get("environment"))
            or not isinstance(artifacts, list) or not 1 <= len(artifacts) <= 3
            or not isinstance(files, list) or len(files) != len(artifacts)):
        raise ReportError("The manifest and prepared report disagree. Prepare and review the files again.")
    seen = set()
    for file in files:
        if not isinstance(file, dict) or not _valid_name(file.get("name"), file.get("kind"), policy) or file["kind"] in seen:
            raise ReportError("The manifest lists an invalid attachment. Prepare the report again.")
        kind = file["kind"]
        seen.add(kind)
        matches = [a for a in artifacts if isinstance(a, dict) and a.get("kind") == kind]
        source = _local(path.parent / file["name"], "Reviewed attachment")
        data = _read(source, policy["artifacts"][kind]["max_bytes"], "Reviewed attachment")
        if (len(matches) != 1 or set(matches[0]) != {"kind", "content"}
                or not isinstance(matches[0]["content"], str) or data != matches[0]["content"].encode()
                or len(data) != file.get("size_bytes") or sha256(data).hexdigest() != file.get("sha256")):
            raise ReportError("A reviewed attachment differs from the manifest or report. Prepare and review it again.")
    return manifest, body


def _save_receipt(path, receipt):
    data = _json(receipt)
    try:
        if path.exists():
            prior = _object(_text(_read(path, 16384, "Saved receipt"), "Saved receipt"), "Saved receipt")
            if prior != receipt:
                raise ReportError("A different receipt already exists.")
        else:
            temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False)
            try:
                with temp:
                    temp.write(data)
                Path(temp.name).rename(path)
            finally:
                Path(temp.name).unlink(missing_ok=True)
    except (OSError, ReportError):
        print(data.decode().rstrip())
        raise ReportError("The service issued this receipt, but it could not be saved locally. "
                          "The ticket was retained.") from None
    print(data.decode().rstrip())


def _upload(args, policy):
    path = _local(args.PreparedReport, "Prepared report")
    if path.name.lower() != "report.json":
        raise ReportError("Select the prepared report.json.")
    unavailable = (f"Private upload isn't available yet; attach the prepared files to your GitHub issue instead. "
                   f'Prepared folder "{path.parent}".')
    base = os.environ.get("BRILLIANCE_SUPPORT_ENDPOINT")
    if not base:
        raise ReportError(unavailable)
    url = _endpoint(base)
    ticket_path = _local(args.TicketFile, "Ticket file")
    receipt_path = _local(path.with_name("receipt.json"), "Receipt")
    if _inside(ticket_path, path.parent):
        raise ReportError("Keep the private ticket file outside the prepared report directory.")
    manifest, body = _review(path, policy)
    original = _read(ticket_path, 16384, "Ticket file")
    ticket = _object(_text(original, "Ticket file"), "Ticket file")
    token = ticket.get("ticket")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~-]{1,8192}", token):
        raise ReportError("The ticket file has an invalid ticket.")
    expiry = _expiry(ticket, "Ticket file")
    if expiry <= datetime.now(timezone.utc):
        raise ReportError("The ticket has expired. Get a new ticket from the support site.")
    if not args.ConfirmUpload:
        _info(f"Reviewed report destination {base.rstrip('/')}/reports")
        _info(f"Include reviewed prompt and response excerpts: {manifest['include_conversation']}")
        _info(json.dumps(manifest, ensure_ascii=False))
        _info(policy["consent_text"])
        _info("Type YES to confirm and send")
        if sys.stdin.readline().rstrip("\r\n") != "YES":
            raise ReportError("Upload cancelled.")
    if expiry <= datetime.now(timezone.utc):
        raise ReportError("The ticket expired before upload. Get a new ticket.")
    receipt = _send(url, token, body, policy, args.Verbose)
    if not receipt:
        raise ReportError(unavailable)
    _save_receipt(receipt_path, receipt)
    try:
        if _read(_local(ticket_path, "Ticket file"), 16384, "Ticket file") != original:
            raise ReportError("The ticket file changed.")
        ticket_path.unlink()
    except (OSError, ReportError):
        _warning("The receipt is saved, but the ticket file could not be removed.")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse errors can contain arbitrary values copied from the command line.
        raise ReportError("Invalid support arguments. Use -Prepare with local inputs or -Upload with -PreparedReport and -TicketFile.")


def _arguments(argv):
    parser = _Parser(prog="support", allow_abbrev=False)
    for switch in ("Prepare", "KeepPromptText", "Zip", "Force", "Upload", "ConfirmUpload", "Verbose"):
        parser.add_argument("-" + switch, action="store_true")
    for option in ("Log", "Profile", "BetterBench", "OutputDirectory", "PreparedReport", "TicketFile"):
        parser.add_argument("-" + option)
    parser.add_argument("-Issue", type=int)
    args = parser.parse_args(argv)
    if args.Upload:
        if (not args.PreparedReport or not args.TicketFile or args.Prepare or args.KeepPromptText
                or args.Zip or args.Force or args.Log or args.Profile or args.BetterBench
                or args.OutputDirectory is not None or args.Issue is not None):
            parser.error("")
    elif args.ConfirmUpload or args.PreparedReport is not None or args.TicketFile is not None:
        parser.error("")
    if args.Issue is not None and not 1 <= args.Issue <= 9007199254740991:
        raise ReportError("Issue must be between 1 and 9007199254740991.")
    if args.OutputDirectory is None:
        args.OutputDirectory = "support-report"
    elif not args.OutputDirectory:
        raise ReportError("Supply a non-empty output directory.")
    return args


def main(root: Path, argv: list[str]) -> int:
    try:
        args = _arguments(argv)
        policy_path = root / "libexec/brilliance/support-v1.json"
        if not policy_path.is_file():
            policy_path = root / "support/contract/v1/policy.json"
        policy = _object(policy_path.read_text(encoding="utf-8-sig"), "Support policy")
        if args.Upload:
            _upload(args, policy)
        else:
            _prepare(args, policy)
        return 0
    except ReportError as exc:
        print(str(exc), file=sys.stderr)
    except (OSError, UnicodeError, ValueError, RecursionError, KeyError, TypeError):
        print("Could not process the local support files. Check the paths, permissions and file contents.", file=sys.stderr)
    return 1
