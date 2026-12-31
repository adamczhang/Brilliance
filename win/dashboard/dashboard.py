"""Run the Brilliance Dashboard on Windows loopback."""

import argparse
import ctypes
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import Future, TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from attachments import image_urls
from benchmarks import Benchmarks
import desktop_engine
import repo_aliases
from catalog import MODEL_PROVIDERS, canonical_profile, canonical_profile_map
from catalog import (WAIT_FOR_BUDGET, Catalog, Profile, SWA_KV_PLUGINS, browse, companion_plan,
                     download_target, local_path, machine_snapshot, safe_size, utc_stamp, windows_adapters)
from profile_fit import best_profile, family, profile_fit, scale, shipped_plugins
from load_failures import COMMIT_PLAN, ENGINE_ERROR, explain as explain_failure, pool_refusal
import upi_chat
import verified_models
import model_plugins
from model_scan import ModelScan, header_stream
from user_data import UserData, atomic_bytes, disk_lock, load_json, store_json
from engine import processes
from engine.model_files import SWITCH_CHECK_OK, SWITCH_MISSING_COMPANION
from engine.settings import read_settings, user_dir


HERE = Path(__file__).resolve().parent
WIN = HERE.parent
NATIVE_PROFILE = "native-local"
LOOPBACK = "127.0.0.1"
LOG_TAIL_LIMIT = 10_000
VERSION_TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,47}")
KEY_NAME = "BRILLIANCE_DASHBOARD_ENGINE_KEY"
ASSETS = {"/": ("index.html", "text/html"), "/dashboard.css": ("dashboard.css", "text/css"),
          "/dashboard.js": ("dashboard.js", "text/javascript"),
          "/desktop_engine.js": ("desktop_engine.js", "text/javascript"),
          "/chat.js": ("chat.js", "text/javascript"), "/chat.css": ("chat.css", "text/css"),
          "/benchmarks.js": ("benchmarks.js", "text/javascript"), "/markdown.js": ("markdown.js", "text/javascript"),
          "/glossary.js": ("glossary.js", "text/javascript")}
MAX_BODY = 1024 * 1024
MAX_PROMPT_BODY = 7 * MAX_BODY
# After the manager's stop wait (120 s) the engine may still be draining: the app keeps waiting, with no
# second Ctrl-Break. On close, an engine already stopping gets STOP_WAIT_S more before the close gives up.
STILL_STOPPING = "The engine is finishing its work and freeing the cards."
STOP_WAIT_S = 120
STOP_POLL_S = 1
# The engine's plan report (BRT W2): an optional "plan_report" block beside the legacy fields of plan.rank0.json.
# It is advisory: Load still decides at launch. Malformed facts read as unknown (None), never 0.
PLAN_SCHEMA = "brilliance.plan-report"
PLAN_MAJOR = 1
PLAN_TIERS = ("vram", "pool", "ram", "drive", "mapped")
PLAN_STAGES = ("before-the-pools", "from-the-plans")
PLAN_RESOURCES = ("host-ram", "pin-cap", "commit", "job-object", "vram")
PLAN_CHANGED_BY = ("busy-card-fit", "startup-resolution")
PLAN_CODE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
PLAN_SETTING = re.compile(r"--[a-z0-9][a-z0-9-]{0,47}")
# An unknown[] field as the engine names one: dotted segments, each with optional [index] parts, where an index is a
# number, '*' (every row: "settings[*].requested") or a code with an optional ":number" ("cards[pci-bus:3]"). A colon
# appears only inside brackets, so no drive can pass. At most 128 characters, as the engine's field_ok.
PLAN_FIELD_SEGMENT = r"[A-Za-z0-9_-]+(?:\[(?:[0-9]+|\*|[a-z0-9-]+(?::[0-9]+)?)\])*"
PLAN_FIELD = re.compile(rf"{PLAN_FIELD_SEGMENT}(?:\.{PLAN_FIELD_SEGMENT})*")
PLAN_FIELD_MAX = 128
# An unknown[] entry this reader cannot name (malformed, or past PLAN_LIST_MAX) still counts: the panel shows it as
# "other figure". Never engine text.
PLAN_FIELD_OTHER = "other"
# More unknown[] entries than this read as an unknown list (None), never as a shorter one.
PLAN_UNKNOWN_MAX = 1024
PLAN_BDF = re.compile(r"(?:[a-f0-9]{4}:)?([a-f0-9]{2}):[a-f0-9]{2}\.[0-7]", re.I)
PLAN_LIST_MAX = 64
# Plain words and figures only. A dot before a letter (a file or process name), a drive, or a long key-like run
# makes the notice unsafe to show.
FIT_NOTICE = re.compile(r"[A-Za-z0-9 .,:;()%+'-]{1,240}")
FIT_NOTICE_UNSAFE = re.compile(r"\.[A-Za-z]|[A-Za-z]:\S|[A-Za-z0-9-]{24,}")
# A busy-card fit may lower an explicit override only of these, each the legacy device_budgets field it sets.
FIT_KEYS = {"max_model_len": ("--max-model-len", "tokens"), "max_num_seqs": ("--max-num-seqs", "count")}
# No flag sets these GPU budgets: the engine sizes them at startup, so a report's requested copy holds a placeholder
# zero, not a request. They are read as effective budgets only (requested None), never as changes from zero.
PLAN_COMPUTED = frozenset({"--vram-weights-mib", "--vram-kv-mib"})
# The engine resolves these at startup whether or not anyone set them. A requested copy is a request only when the
# row says the profile or command line set it, and it is a positive size; a derived default's copy (dense: 0 from
# default-or-resolved) is not, and reads as no request (requested None).
PLAN_EXPLICIT_ONLY = frozenset({"--host-pool-mib"})
PLAN_EXPLICIT_SOURCES = ("profile", "cli")
# A panel refresh waits at most this long for a machine reading already running (its own run stops at 10 s).
SNAPSHOT_WAIT_S = 15
WELCOME_DOCUMENTS = {
    "/api/readme": ("README.txt", "app/README.txt"),
    "/api/guide/agent": ("docs/AGENT-INSTRUCTIONS.md", "AGENT-INSTRUCTIONS.md"),
    "/api/guide/server": ("docs/SERVER.md", "SERVER.md"),
    "/api/guide/dashboard": ("docs/DASHBOARD.md", "DASHBOARD.md"),
    "/api/guide/support": ("docs/SUPPORT.md", "SUPPORT.md"),
    "/api/guide/performance": ("docs/PERFORMANCE.md", "PERFORMANCE.md"),
    "/api/guide/troubleshooting": ("docs/TROUBLESHOOTING.md", "TROUBLESHOOTING.md"),
    "/api/guide/nemochonk": ("docs/NEMOCHONK.md", "../docs/NEMOCHONK.md"),
    "/api/guide/loop": ("docs/LOOP.md", "../docs/LOOP.md"),
    "/api/guide/hc-cascade": ("docs/HC-CASCADE.md", "../docs/HC-CASCADE.md"),
    "/api/guide/preview": ("docs/PREVIEW.md", "PREVIEW.md"),
    "/api/guide/memory": ("docs/SUPPORT.md", "SUPPORT.md"),
    "/api/guide/reference": ("docs/REFERENCE.md", "../REFERENCE.md"),
    "/api/guide/service": ("docs/SERVICE.md", "SERVICE.md"),
    "/api/guide/support-uploads": ("docs/TROUBLESHOOTING.md", "TROUBLESHOOTING.md"),
    "/api/guide/terms-of-use": ("docs/TERMS-OF-USE.md", "TERMS-OF-USE.md"),
}


def welcome_document(route):
    packaged, source = WELCOME_DOCUMENTS[route]
    file = WIN / packaged
    return file if file.is_file() else WIN / source


def portable_root(win):
    """The folder a user deletes to remove this Brilliance package: the one holding its user/ folder."""
    return user_dir(win).parent


def inside_folder(path, folder):
    """Whether `path` is `folder` or below it (case and separators as Windows compares them)."""
    try:
        child = os.path.normcase(os.path.abspath(path))
        parent = os.path.normcase(os.path.abspath(folder))
        return os.path.commonpath([child, parent]) == parent
    except (OSError, ValueError):
        return False


DOWNLOAD_SPEEDS = ((100_000_000, "100 Mbit/s"), (1_000_000_000, "1 Gbit/s"))


def download_time(size):
    """How long `size` bytes take at common home connection speeds, as review text; None when unknown."""
    if not isinstance(size, int) or size <= 0:
        return None
    parts = []
    for bits_per_second, label in DOWNLOAD_SPEEDS:
        minutes = size * 8 / bits_per_second / 60
        if minutes < 60:
            amount = f"{max(1, round(minutes))} min"
        else:
            hours = minutes / 60
            amount = f"{hours:.1f} h" if hours < 10 else f"{round(hours)} h"
        parts.append(f"about {amount} at {label}")
    return ", ".join(parts)


def integer(value, label, maximum):
    if value is None:
        return None
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{label} must be between 1 and {maximum:,}.")
    return value


def release_version(value):
    """Bounded release identifier safe to display; never a path or free-form text."""
    return value if isinstance(value, str) and VERSION_TEXT.fullmatch(value) else None


def model_file(raw):
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("Enter a local .rad model path.")
    path = local_path(raw.strip())
    if path.suffix.lower() != ".rad" or not path.is_file():
        raise ValueError("Select an existing local .rad file.")
    return path


def rad_architecture(path, *, selected=False):
    """Read only the RAD header and a bounded architecture ID on explicit selection."""
    try:
        with header_stream(path) as (stream, final):
            if final != path:
                return None
            # abi/rad_format.h: arch_id is relative to the string blob.
            header = stream.read(248)
            magic, version = struct.unpack_from("<4sI", header)
            if magic != b"RAD1":
                return None
            if version != 2:
                if selected:
                    raise ValueError(f"This file uses unsupported .rad format version {version}. Choose a version 2 file.")
                return None
            size, arch, offset, length = struct.unpack_from("<QQ32xQQ", header, 8)
            if size != os.fstat(stream.fileno()).st_size:
                return None
            if offset < 248 or offset + length > size or not 0 < arch < length:
                return None
            stream.seek(offset + arch)
            value, end, _ = stream.read(min(128, length - arch)).partition(b"\0")
            return value if end and value else None
    except (OSError, struct.error):
        return None


def check_local_preset(path, detected):
    # A filename can suggest a preset but cannot establish or rule out compatibility.
    if detected and path == Path(detected):
        return
    arch = rad_architecture(path, selected=True)
    expected = rad_architecture(model_file(detected)) if arch and detected else None
    if expected and arch != expected:
        raise ValueError("This file and the preset’s detected model have different architectures. Choose another preset.")


def plugin_choice(body, path, source, win=None, *, effective=False):
    # Provider is a constraint on the resolved model, never a replacement for
    # a preset's kernel order or its required extension. Keep legacy overrides.
    if "provider" in body and body["provider"] not in MODEL_PROVIDERS:
        raise ValueError("Choose radiance or ktq as the model provider.")
    plugin = body.get("plugin", "")
    if "plugin" in body and (not isinstance(plugin, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", plugin)):
        raise ValueError("Choose a valid plugin ID, auto or off.")
    if path is not None:
        decision = model_plugins.validate(path, source, win or WIN, plugin)
        if decision is None and (effective or "provider" in body):
            # Older packaged resolvers validate by raising and return no decision.
            decision = model_plugins.resolve(path, source, win or WIN, plugin)[0]
        if "provider" in body and (not decision or decision.get("provider") != body["provider"]):
            raise ValueError("The model provider does not match this file and preset. Check the selection again.")
        if effective:
            return decision["selected"]
    elif plugin not in ("", "auto", "off") or "provider" in body:
        raise ValueError("Download the model before choosing a specific plugin.")
    return plugin


def check_engine_port(requested_port):
    with socket.socket() as probe:
        try:
            probe.bind((LOOPBACK, requested_port))
        except OSError as error:
            raise ValueError(f"Engine port {requested_port} is unavailable. "
                             "Choose another Engine port in Advanced, then try again.") from error


def _legacy_switch_missing_companion(stdout):
    """Older managers reported missing files only in English warnings on stdout."""
    return re.search(rb"^serve: WARNING: .* (?:is missing:|has no .* beside it; the Looper reads both)",
                     stdout, re.MULTILINE) is not None


def validate_switch_result(returncode, stdout):
    """Honor the manager's exit status and exact success marker before consulting legacy output."""
    if returncode == 0 and SWITCH_CHECK_OK.encode() not in stdout.splitlines():
        if _legacy_switch_missing_companion(stdout):
            returncode = SWITCH_MISSING_COMPANION
    if returncode == SWITCH_MISSING_COMPANION:
        raise ValueError("The replacement profile is missing a drafter, sidecar, template or adapter file. "
                         "Restore the file or turn off drafting for a missing drafter.")
    if returncode:
        raise ValueError("The replacement profile failed validation. Check the selected GPUs and saved PCI "
                         "buses, or run Brilliance Server.cmd with -Check -SwitchCheck and the same options.")


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def plan_file(run):
    try:
        return json.loads((run / "plan.rank0.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def plan_refused(run, plan, returncode):
    """Keep the planner's reason. Missing output alone is not a memory verdict."""
    reason = plan.get("refusal") if isinstance(plan, dict) else None
    if (isinstance(plan, dict) and not reason and plan.get("job_known") is True
            and plan.get("job_ok") is False and isinstance(plan.get("job_why"), str)):
        reason = plan.get("job_why")
    # A refusal before placement, such as malformed YAML, can precede the figures file.
    stderr = tail(run / "plan.stderr.log")
    log_error = re.search(r"(?m)^E(?:\[[^\]\r\n]*\])? +([^\r\n]+)", stderr)
    launcher = tail(run / "launcher.log")
    launcher_error = (re.search(r"(?m)^Brilliance: ([^\r\n]+)", launcher)
                      or re.search(r"(?m)^([^\r\n]+)\r?\nAt .+:\d+ char:\d+", launcher))
    pool = pool_refusal(stderr.splitlines())
    detail = pool or next((m[1] for m in (log_error, launcher_error) if m), reason)
    # An older engine can append generic card advice to a precise host refusal.
    if (not pool and isinstance(reason, str) and ("host memory check [" in reason or COMMIT_PLAN.search(reason))
            and (not detail or "out of VRAM with other processes" in detail or "out of memory" in detail.lower())):
        detail = reason
    if not isinstance(plan, dict):
        return ValueError(f"GPU memory estimate failed. {detail or 'No readable plan.rank0.json was returned.'} "
                          f"Launcher exit code {returncode}. See launcher.log and plan.stderr.log in {run}.")
    if not detail:
        if plan.get("admitted") is True:
            detail = "The plan was admitted but the launcher failed."
        else:
            detail = "No refusal reason was returned."
        detail += f" Launcher exit code {returncode}. See launcher.log and plan.stderr.log in {run}."
    return ValueError(f"Memory estimate refused. {detail}")


def plan_budget(run, returncode, bus, context, parallel):
    """The legacy reader: an admitted one-card plan's device_budgets v1, checked against the request."""
    if returncode == 124:
        raise ValueError("The GPU memory estimate timed out while planning.")
    plan = plan_file(run)
    if returncode or not isinstance(plan, dict) or plan.get("admitted") is not True:
        raise plan_refused(run, plan, returncode)
    return device_budget(plan, bus, context, parallel)


def device_budget(plan, bus, context, parallel, adjusted=None):
    """plan_budget's checks of the legacy fields. `adjusted` holds the only override mismatches accepted:
    {legacy key: effective value} from busy_card_fit."""
    adjusted = adjusted or {}
    budget = plan.get("device_budgets")
    if (plan.get("shape") != "one" or type(plan.get("world")) is not int or plan["world"] != 1
            or not isinstance(budget, dict)
            or type(budget.get("version")) is not int or budget["version"] != 1):
        raise ValueError("The server did not report supported GPU memory budgets.")
    ranks = budget.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != 1 or not isinstance(ranks[0], dict):
        raise ValueError("The server did not report a one-card GPU memory budget.")
    rank = ranks[0]
    bdf = rank.get("bdf")
    address = re.fullmatch(r"(?:[a-f0-9]{4}:)?([a-f0-9]{2}):[a-f0-9]{2}\.[0-7]", bdf or "", re.I) if isinstance(bdf, str) else None
    if (type(rank.get("rank")) is not int or rank["rank"] != 0 or rank.get("integrated") is not False or not address
            or int(address[1], 16) != bus):
        raise ValueError("The server did not plan on the selected discrete PCI bus.")
    for key, expected in (("max_model_len", context), ("max_num_seqs", parallel)):
        value = budget.get(key)
        if (type(value) is not int or value <= 0
                or expected is not None and value != expected and adjusted.get(key) != value):
            raise ValueError("The server reported different context or parallel settings for this plan.")
    for key in ("weights_pool_bytes", "kv_budget_bytes", "arena_and_scratch_bytes",
                "batch_and_tier_staging_bytes", "expert_prefetch_bytes"):
        if type(rank.get(key)) is not int or not 0 <= rank[key] < 2**53:
            raise ValueError("The server returned incomplete GPU memory budgets.")
    return budget


class EstimateRefused(ValueError):
    """A coherent engine refusal: a nonzero exit and a plan report for this request that says refused. The
    message is the estimate's usual refusal error; the reply is still HTTP 400, with the report's facts."""

    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.generation = None

    def reply(self):
        return {"error": str(self), "generation": self.generation, "refused": True, "plan_state": "ok",
                "plan": self.plan}


def plan_block(plan):
    """("ok", block), or ("legacy" | "unsupported-major" | "malformed", None): the plan report's schema rules."""
    block = plan.get("plan_report") if isinstance(plan, dict) else None
    if block is None:
        return "legacy", None
    schema = block.get("schema") if isinstance(block, dict) else None
    if not isinstance(schema, dict):
        return "malformed", None
    major, minor = schema.get("major"), schema.get("minor")
    if schema.get("name") != PLAN_SCHEMA or type(major) is not int or type(minor) is not int or minor < 0:
        return "malformed", None
    if major != PLAN_MAJOR:
        return "unsupported-major", None
    return "ok", block


def child(value, key):
    found = value.get(key) if isinstance(value, dict) else None
    return found if isinstance(found, dict) else {}


def requested_limits(defaults, context, parallel):
    """The settings sent for this load or estimate. Zero context asks for automatic sizing."""
    def requested(key, override):
        value = defaults.get(key) if override is None else override
        if isinstance(value, str) and re.fullmatch(r"[0-9]{1,16}", value):
            value = int(value)
        return safe_size(value) or None

    return {"max_model_len": requested("max-model-len", context),
            "max_num_seqs": requested("max-num-seqs", parallel)}


def serving_limits(card, fleet_model, info, requested):
    """Use only readings for this resident model. Never infer a served value from a profile or log."""
    context = safe_size(card.get("max_model_len"))
    slots = safe_size(child(card, "capabilities").get("max_num_seqs"))
    server = child(info, "server")
    if (server.get("model") != card["id"]
            or context and safe_size(server.get("max_model_len")) not in (None, 0, context)
            or slots and safe_size(server.get("max_num_seqs")) not in (None, 0, slots)):
        server = info = {}
    # Fleet also lists configured limits for cold models.
    slots = slots or safe_size(server.get("max_num_seqs"))
    if (fleet_model.get("state") not in ("resident", "ready")
            or slots and safe_size(fleet_model.get("max_num_seqs")) not in (None, 0, slots)):
        fleet_model = {}
    engine = child(info, "engine")
    staging = safe_size(engine.get("prefill_staging_bytes"))
    return {"requested": requested,
            **({"prefill_staging_bytes": staging} if staging is not None else {}),
            "max_model_len": context or safe_size(server.get("max_model_len")) or None,
            "max_num_seqs": slots or safe_size(fleet_model.get("max_num_seqs")) or None,
            "max_in_flight": safe_size(server.get("max_in_flight"))
                             or safe_size(fleet_model.get("max_in_flight")) or None,
            "max_num_batched_tokens": safe_size(engine.get("max_num_batched_tokens")) or None}


def plan_code(value, empty=False):
    return value if isinstance(value, str) and (empty and value == "" or PLAN_CODE.fullmatch(value)) else None


def setting_value(value):
    return value if type(value) is bool or safe_size(value) is not None else None


def one_card_layout(layout):
    return (isinstance(layout, dict) and layout.get("shape") == "one" and type(layout.get("world")) is int
            and layout["world"] == 1 and type(layout.get("ranks")) is int and layout["ranks"] == 1)


def fit_notice(value):
    """The engine's fit notice for display only, never parsed: plain words and figures, else None."""
    if not isinstance(value, str) or not FIT_NOTICE.fullmatch(value) or FIT_NOTICE_UNSAFE.search(value):
        return None
    return value


def requested_not_captured(block):
    """The engine had no requested copy of the settings (plan_report.h): the requested layout and its `changed` are
    null, each named in unknown[] with requested-not-captured, and every settings row's requested and changed are
    null. True only when all of that holds."""
    layout, unknown, settings = child(block, "layout"), block.get("unknown"), block.get("settings")
    marked = {(row["field"], row["reason"]) for row in unknown if isinstance(row, dict)
              and isinstance(row.get("field"), str) and isinstance(row.get("reason"), str)} \
        if isinstance(unknown, list) else set()
    return (layout.get("requested", False) is None and layout.get("changed", False) is None
            and {("layout.requested", "requested-not-captured"), ("layout.changed", "requested-not-captured")} <= marked
            and (not isinstance(settings, list) or all(
                row.get("requested") is None and row.get("changed") is None
                for row in settings if isinstance(row, dict))))


def host_figures(host, admitted):
    """The host block's (required_available, available, shortfall), or None when an admission contradicts it.
    The engine states shortfall as max(0, required - available) of these two figures, so the three are read
    together: a shortfall that disagrees with them, or stands without them, makes all three unknown; an
    admission with any shortfall, stated or implied, is not a coherent report."""
    required, available = safe_size(host.get("required_available")), safe_size(host.get("available"))
    shortfall = safe_size(host.get("shortfall"))
    computed = max(0, required - available) if required is not None and available is not None else None
    if admitted and (shortfall or computed):
        return None
    if shortfall is not None and shortfall != computed:
        return None, None, None
    return required, available, shortfall


def plan_unknown(unknown):
    """unknown[]'s field names, each entry counted once: a field this reader cannot name, or one past
    PLAN_LIST_MAX, is PLAN_FIELD_OTHER, never dropped and never copied. None when it is no list or too long."""
    if not isinstance(unknown, list) or len(unknown) > PLAN_UNKNOWN_MAX:
        return None
    named = []
    for index, row in enumerate(unknown):
        field = row.get("field") if isinstance(row, dict) else None
        readable = (index < PLAN_LIST_MAX and isinstance(field, str) and len(field) <= PLAN_FIELD_MAX
                    and PLAN_FIELD.fullmatch(field))
        named.append(field if readable else PLAN_FIELD_OTHER)
    return named


def plan_facts(block, plan, bus, model, profile, context=None, parallel=None):
    """Return display facts for this model, profile and card, including tier bytes and the fit notice.
    Require a plan-only run with no grants or reservations and the same verdict as the legacy figures.
    Return None on an identity mismatch or a contradiction: an admission with a host shortfall, a context or
    parallel row whose requested value is not the explicit override (`context`, `parallel`, None: none sent), or
    one whose effective value is not the admitted legacy device_budgets field. Keep unreadable measurements
    unknown. A requested copy the engine did not capture reads as unknown: the requested layout is not checked and
    `changed` is None. A GPU budget no flag sets (PLAN_COMPUTED) is listed with its effective value and no requested
    one; so is a PLAN_EXPLICIT_ONLY setting unless the profile or command line asked for a positive size.
    `pins_lower_bound` is the host block's flag exactly when it is a bool, else None (unknown): True means
    required_available leaves out pins the plan makes (plan_report.h), so it is a minimum."""
    producer, identity, layout = child(block, "producer"), child(block, "identity"), child(block, "layout")
    snapshot, verdict, host = child(block, "snapshot"), child(block, "verdict"), child(block, "host")
    admitted, ranks, cards = plan.get("admitted"), block.get("ranks"), snapshot.get("cards")
    captured = not requested_not_captured(block)
    if (producer.get("plan_only") is not True or producer.get("reserves") is not False
            or producer.get("grants") is not False
            or not isinstance(identity.get("model"), str) or identity["model"] != model
            or not isinstance(identity.get("profile"), str) or identity["profile"] != profile
            or plan.get("shape") != "one" or type(plan.get("world")) is not int or plan["world"] != 1
            or captured and (not one_card_layout(layout.get("requested")) or layout.get("changed") is not False)
            or not one_card_layout(layout.get("effective"))
            or type(admitted) is not bool or verdict.get("ok") is not admitted
            or verdict.get("estimate_only") is not True
            or not isinstance(ranks, list) or len(ranks) != 1 or not isinstance(cards, list) or len(cards) != 1):
        return None
    rank, card, ident = ranks[0], cards[0], f"pci-bus:{bus}"
    if (not isinstance(rank, dict) or type(rank.get("rank")) is not int or rank["rank"] != 0
            or rank.get("card") != ident or type(rank.get("planned")) is not bool
            or not isinstance(card, dict) or type(card.get("rank")) is not int or card["rank"] != 0
            or card.get("id") != ident or card.get("integrated") is not False):
        return None
    bdf = PLAN_BDF.fullmatch(card["bdf"]) if isinstance(card.get("bdf"), str) else None
    if not bdf or int(bdf[1], 16) != bus:
        return None
    budget = {}
    if admitted:
        budget = child(plan, "device_budgets")
        legacy = budget.get("ranks")
        legacy = legacy[0] if isinstance(legacy, list) and len(legacy) == 1 and isinstance(legacy[0], dict) else {}
        if not isinstance(legacy.get("bdf"), str) or legacy["bdf"].casefold() != card["bdf"].casefold():
            return None
    figures = host_figures(host, admitted)
    if figures is None:
        return None
    required, available, shortfall = figures

    experts = child(rank, "experts") if rank["planned"] else {}

    def tiers(value):
        return {tier: safe_size(value.get(tier)) for tier in PLAN_TIERS} if isinstance(value, dict) else None

    settings, changed = block.get("settings"), None
    rows = [row for row in settings if isinstance(row, dict)] if isinstance(settings, list) else []
    # The context and parallel rows must describe this request and the budgets returned with them: each requested
    # value the explicit override sent, each effective value the admitted legacy field. Unknown values are not
    # compared; anything else is a report about something else.
    overrides = {FIT_KEYS[key][0]: (key, expected)
                 for key, expected in (("max_model_len", context), ("max_num_seqs", parallel))}
    for row in rows:
        if not isinstance(row.get("key"), str) or row["key"] not in overrides:
            continue
        key, expected = overrides[row["key"]]
        requested, effective, legacy = safe_size(row.get("requested")), safe_size(row.get("effective")), budget.get(key)
        if (expected is not None and requested is not None and requested != expected
                or admitted and effective is not None and type(legacy) is int and legacy > 0 and effective != legacy):
            return None
    others = safe_size(card.get("other_processes"))
    # Only an admission from the plans, with no shortfall and other programs' use on this card, can carry a busy-card
    # fit; its row must lower a context or parallel value to the legacy field. Otherwise the reason is not shown.
    fit_possible = (admitted is True and verdict.get("code") == "" and verdict.get("stage") == "from-the-plans"
                    and verdict.get("limiting") is None and shortfall == 0 and bool(others))

    def changed_by(row):
        by = row.get("changed_by") if row.get("changed_by") in PLAN_CHANGED_BY else None
        if by != "busy-card-fit":
            return by
        key = next((key for key, (name, unit) in FIT_KEYS.items() if row["key"] == name and row.get("unit") == unit),
                   None)
        requested, effective = safe_size(row.get("requested")), safe_size(row.get("effective"))
        legacy = budget.get(key) if key else None
        attributed = (fit_possible and key is not None and requested is not None and effective is not None
                      and 0 < effective < requested and type(legacy) is int and effective == legacy)
        return by if attributed else None

    def coherent(row):
        # Engine rule: changed is requested != effective. Not comparable when either value is unknown.
        requested, effective = setting_value(row.get("requested")), setting_value(row.get("effective"))
        return (type(row.get("changed")) is bool and
                (requested is None or effective is None or row["changed"] == (requested != effective)))

    def requested_value(row):
        if row["key"] in PLAN_COMPUTED:
            return None
        requested = setting_value(row.get("requested"))
        if row["key"] in PLAN_EXPLICIT_ONLY and (row.get("source") not in PLAN_EXPLICIT_SOURCES
                                                 or type(requested) is not int or requested <= 0):
            return None
        return requested

    keys = [row.get("key") for row in rows]
    if (captured and isinstance(settings, list) and len(settings) <= PLAN_LIST_MAX
            and len(keys) == len(set(map(str, keys))) and all(map(coherent, rows))):
        changed = [{"key": row["key"], "requested": requested_value(row),
                    "effective": setting_value(row.get("effective")), "changed_by": changed_by(row)}
                   for row in rows if row.get("changed") is True
                   and isinstance(row.get("key"), str) and PLAN_SETTING.fullmatch(row["key"])]
    unknown = plan_unknown(block.get("unknown"))
    limiting = verdict.get("limiting")
    limiting = ({"resource": limiting.get("resource") if limiting.get("resource") in PLAN_RESOURCES else None,
                 "code": plan_code(limiting.get("code"))} if isinstance(limiting, dict) else None)
    return {
        "minor": child(block, "schema")["minor"],
        "snapshot_to": utc_stamp(snapshot.get("to_utc")),
        "cards": {ident: {"other_processes": others}},
        "required_available": required,
        "available": available,
        "shortfall": shortfall,
        "pins_lower_bound": host["pins_lower_bound"] if type(host.get("pins_lower_bound")) is bool else None,
        "verdict": {"ok": admitted, "code": plan_code(verdict.get("code"), empty=True),
                    "stage": verdict.get("stage") if verdict.get("stage") in PLAN_STAGES else None},
        "limiting": limiting,
        "changed": changed,
        "ranks": [{"rank": 0, "planned": rank["planned"], "units": tiers(experts.get("units")),
                   "bytes": tiers(experts.get("bytes"))}],
        "unknown": unknown,
        "fit_notice": fit_notice(block.get("fit_notice")),
    }


def busy_card_fit(block, facts, plan, context, parallel):
    """The explicit overrides the engine lowered through an attributed busy-card fit, as
    {legacy key: effective}. Each needs a plan report that describes this request (facts), a clean admitted
    verdict, another program's use on the planned card, and exactly one settings row for the key: requested
    from the profile or command line equal to the override, changed by busy-card-fit, and a strictly lower
    positive effective value equal to the legacy device_budgets field. The fit notice is never read."""
    verdict, budget = child(block, "verdict"), child(plan, "device_budgets")
    settings = block.get("settings") if isinstance(block, dict) else None
    if (facts is None or plan.get("admitted") is not True or verdict.get("ok") is not True
            or verdict.get("code") != "" or verdict.get("stage") != "from-the-plans"
            or verdict.get("limiting") is not None or facts["shortfall"] != 0
            or not isinstance(settings, list) or len(settings) > PLAN_LIST_MAX):
        return {}
    others = next(iter(facts["cards"].values()))["other_processes"]
    if not others:
        return {}
    accepted = {}
    for key, expected in (("max_model_len", context), ("max_num_seqs", parallel)):
        value, (name, unit) = budget.get(key), FIT_KEYS[key]
        rows = [row for row in settings if isinstance(row, dict) and row.get("key") == name]
        if expected is None or type(value) is not int or value == expected or len(rows) != 1:
            continue
        row = rows[0]
        requested, effective = row.get("requested"), row.get("effective")
        if (row.get("unit") == unit and row.get("source") in ("profile", "cli") and row.get("changed") is True
                and row.get("changed_by") == "busy-card-fit"
                and type(requested) is int and requested == expected
                and type(effective) is int and 0 < effective < requested and effective == value):
            accepted[key] = value
    return accepted


def plan_estimate(run, returncode, bus, context, parallel, model, profile):
    """plan_budget's reply plus the plan report: plan_state and plan (None unless "ok"). A refusal raises the
    usual error; EstimateRefused adds the report's facts only for a coherent refusal with a nonzero exit."""
    if returncode == 124:
        raise ValueError("The GPU memory estimate timed out while planning.")
    plan = plan_file(run)
    state, block = plan_block(plan)
    facts = plan_facts(block, plan, bus, model, profile, context, parallel) if state == "ok" else None
    if returncode or not isinstance(plan, dict) or plan.get("admitted") is not True:
        error = plan_refused(run, plan, returncode)
        verdict, text = child(block, "verdict"), plan.get("refusal") if isinstance(plan, dict) else None
        if (facts is not None and type(returncode) is int and returncode != 0 and plan.get("admitted") is False
                and verdict.get("ok") is False and plan_code(verdict.get("code")) is not None
                and verdict.get("stage") in PLAN_STAGES and isinstance(text, str) and text
                and verdict.get("text") == text):
            raise EstimateRefused(str(error), facts)
        raise error
    if state == "ok" and facts is None:
        state = "malformed"
    budget = device_budget(plan, bus, context, parallel, busy_card_fit(block, facts, plan, context, parallel))
    return {**budget, "plan_state": state, "plan": facts}


def estimate_reply(app, body):
    """The memory-estimate route's status and JSON: a coherent refusal is still HTTP 400, with its facts."""
    try:
        return 200, app.estimate(body)
    except EstimateRefused as refusal:
        return 400, refusal.reply()


def working_folder(raw):
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("Enter an absolute path to a local working folder.")
    folder = local_path(raw.strip())
    if not folder.is_dir():
        raise ValueError("Select an existing local working folder.")
    return folder


def get_buses(raw):
    if not isinstance(raw, str):
        raise ValueError("PCI buses must be comma-separated numbers.")
    if not raw.strip():
        return ""
    buses = [s.strip() for s in raw.split(",")]
    if any(not re.fullmatch(r"(?:[0-9]{1,3}|0x[0-9a-fA-F]{1,2})", s) for s in buses):
        raise ValueError("Enter comma-separated PCI bus numbers, such as 3,9.")
    numbers = [int(s, 16 if s.startswith("0x") else 10) for s in buses]
    if any(n > 255 for n in numbers) or len(numbers) != len(set(numbers)):
        raise ValueError("Use distinct PCI buses between 0 and 255.")
    return ",".join(map(str, numbers))


FIRST_START_FILE = "first-start.json"


def first_start_state(path):
    """The launcher's first-start decision for one load, or None until it is there and whole.

    The manager writes it to the file BRILLIANCE_FIRST_START_STATE names, in the load's own new
    folder, just before the engine starts. Whether a start is
    the first of this unpacked copy, the silence before the note and the note's wording are the launcher's;
    the companion only follows them. A file left by an earlier load is never read: each load has a new folder.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    if (not isinstance(data, dict) or data.get("schema") != 1 or type(data.get("first_start")) is not bool
            or type(data.get("quiet_s")) is not int or data["quiet_s"] < 1
            or not all(isinstance(data.get(key), str) for key in ("copy", "marker", "note")) or not data["note"]):
        return None
    return data


def first_start_note(state, stage, said, reading):
    """The launcher's note for "Starting the model": on a first start, once its engine log has been silent
    for the launcher's silence (said), while the load has not begun reading the model's bytes."""
    if not state or not state["first_start"] or not said or reading:
        return None
    return state["note"] if stage in ("launching", "starting", "loading") else None


def record_first_start(state, user):
    """Once a first start's model is ready, the launcher's marker names this copy
    (user/first-start.txt), so later starts say nothing. Returns whether it was written."""
    if not state or not state["first_start"] or not state["copy"]:
        return False
    marker = Path(state["marker"])
    expected = Path(user) / "first-start.txt"
    # The same file however each side reached it (an install's "current" junction, a drive mapping).
    if not marker.is_absolute() or os.path.normcase(os.path.realpath(marker)) != os.path.normcase(os.path.realpath(expected)):
        return False
    try:
        expected.parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(expected, (state["copy"] + "\n").encode("utf-8"))
    except OSError:
        return False
    return True


def client_api_key(user, source, *, settings_base=None):
    """Resolve a user-managed reference without sending its value to the renderer."""
    base = user
    if not source:
        # The selected manager reads relative file references from its working directory.
        base = settings_base or user
        try:
            source = read_settings(user / "settings.json").data.get("api_key")
        except (OSError, ValueError) as error:
            raise ValueError("Could not read user\\settings.json. Enter a key reference for this load.") from error
    if isinstance(source, str) and re.fullmatch(r"env:[A-Za-z_][A-Za-z0-9_]*", source):
        name = source[4:]
        key = "" if name.upper().startswith("BRILLIANCE_DASHBOARD_") else os.environ.get(name, "")
    elif isinstance(source, str) and source.startswith("file:"):
        try:
            path = local_path(source[5:], base)
            with path.open("rb") as stream:
                raw = stream.read(4102)
            key = raw.decode("utf-8-sig").removesuffix("\n").removesuffix("\r")
        except (OSError, ValueError) as error:
            raise ValueError("The local API key file could not be read.") from error
    else:
        raise ValueError("API mode needs a user-managed key. Enter env:VARIABLE or file:PATH, or set api_key in user\\settings.json.")
    if not re.fullmatch(r"[!-~]{1,4096}", key):
        raise ValueError("The API key must be a single nonempty line of printable ASCII without spaces.")
    return key


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                *[(name, ctypes.c_uint64) for name in (
                    "total", "available", "page_total", "page_available",
                    "virtual_total", "virtual_available", "extended")]]


def host_memory():
    if os.name == "nt":
        memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return {"total": memory.total, "available": memory.available}
    return None


LOAD_PHASES = ("preparing", "reading", "starting")


def load_state(value):
    """The engine's load_progress for one model ({phase, read_bytes, total_bytes}), checked."""
    if not isinstance(value, dict) or value.get("phase") not in LOAD_PHASES:
        return None
    state = {"phase": value["phase"]}
    read, total = value.get("read_bytes"), value.get("total_bytes")
    if type(read) is int and type(total) is int and 0 <= read <= total and total > 0:
        state.update(read_bytes=read, total_bytes=total)
    return state


def launch_identity(log, pid, generation):
    """A bad or missing report must never prevent Desktop from owning the live process."""
    try:
        with log.with_name("server.log.identity.json").open("rb") as stream:
            raw = stream.read(16385)
        if len(raw) > 16384:
            return "", "", ""
        report = json.loads(raw.decode("utf-8-sig"))
        if (not isinstance(report, dict) or type(report.get("pid")) is not int or report["pid"] != pid
                or type(report.get("generation")) is not int or report["generation"] != generation):
            return "", "", ""
        path, plugin = report.get("model_path"), report.get("plugin")
        if (not isinstance(path, str) or any(c in path for c in "\0\r\n") or
                not Path(path).is_absolute() or Path(path).suffix.lower() != ".rad"):
            return "", "", ""
        provider = report.get("provider")
        if provider not in MODEL_PROVIDERS:
            provider = ""
        if not isinstance(plugin, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", plugin):
            return path, "", provider
        return path, plugin, provider
    except (OSError, ValueError, RecursionError):
        return "", "", ""


class EngineProcess:
    """Hold the Windows process object so status checks survive PID reuse."""

    def __init__(self, pid):
        self.pid = pid
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.restype = ctypes.c_void_p
        self.kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        self.handle = self.kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not self.handle:
            raise OSError("The server exited during startup. See the server log.")

    def running(self):
        # Only WAIT_OBJECT_0 confirms exit. A failed wait must not release ownership.
        return self.kernel.WaitForSingleObject(self.handle, 0) != 0

    def close(self):
        self.kernel.CloseHandle(self.handle)


class InvalidModelList(ValueError):
    """The server answered, but did not supply a usable model list."""


class DownloadRun:
    def __init__(self, folder, plan):
        self.plan = plan
        self.progress = folder / "download.json"
        self.gate = folder / "download-ready"
        self.cancelled = False
        self._cancel_lock = threading.Lock()

    def can_cancel(self):
        try:
            return not self.gate.exists()
        except OSError:
            # Ask before closing if the gate cannot be read. Only an exclusive
            # create in cancel() can decide which side won.
            return True

    def cancel(self):
        with self._cancel_lock:
            if self.cancelled:
                return True
            try:
                self.gate.touch(exist_ok=False)
            except FileExistsError:
                return False
            self.cancelled = True
            return True

    def snapshot(self):
        state = {"phase": "preparing", "bytes": 0, "total": 0, "rate": 0, "eta": None}
        try:
            saved = json.loads(self.progress.read_bytes())
            if isinstance(saved, dict):
                state.update(saved)
        except (OSError, ValueError):
            pass
        state["can_cancel"] = self.can_cancel()
        state["cancelling"] = self.cancelled
        return state


class Dashboard:
    def _client_api_key(self, source):
        base = self.engine_root if self.engine_info["source"] == "selected" else None
        return client_api_key(self.engine_user, source, settings_base=base)

    def __init__(self, options):
        self.user = getattr(options, "user_dir", None) or user_dir(WIN)
        self.desktop = getattr(options, "desktop", False)
        desktop_manifest = desktop_engine._manifest_data(WIN / desktop_engine.MANIFEST_NAME) or {}
        self.desktop_version = release_version(desktop_manifest.get("brilliance"))
        self.engine_info = desktop_engine.resolve_engine(options, WIN, self.user)
        self.engine_root = Path(self.engine_info["root"]) if self.engine_info["connected"] else None
        self.engine_user = desktop_engine.engine_user_dir(self.engine_info, self.user)
        self.engine_installation = Path(self.engine_info["installation"]) if self.engine_info["installation"] else WIN
        engine = options.exe or (Path(self.engine_info["exe"]) if self.engine_info["exe"] else None)
        self.catalog = Catalog(self.engine_root or WIN, self.engine_user, options.model_dir, desktop=self.desktop,
                               exe=engine, checkout=self.engine_info["source"] == "source", desktop_user=self.user)
        repo_aliases.bind(self.engine_root)
        self.root = options.state_dir
        self.exe = options.exe
        self.engine_port = options.observe or options.engine_port
        self.observe = options.observe is not None
        self.key = os.environ.get(KEY_NAME, "") if self.observe else ""
        self.api_enabled = False
        self.review_key = secrets.token_bytes(32)
        self.lock = threading.Lock()
        self.lifecycle = threading.Lock()
        # Serialize GPU admission across disk/scheduler checks without blocking status or Stop.
        # Never wait for either operation lock while holding the dashboard state lock.
        self._admission = threading.Lock()
        self._chat_control = threading.Lock()
        self.tray_results = {}
        self.process = None
        self.estimating = False
        self.lingering_estimate = None
        # The machine reading in flight for the estimate panel: (generation, Future), shared by concurrent asks.
        self.reading = None
        self.worker = None
        self.download = None
        self.adapters = None
        self._adapter_probe = threading.Lock()
        self._catalog_probed = False
        self._log_cache = None
        self.stage = "observing" if self.observe else "idle"
        self.message = ""
        # The engine generation that has been ready at least once, and when the current launch began.
        self.ready_generation = None
        self.launch_started = None
        # A stop: when it began, the engine the one Ctrl-Break went to, and whether the manager gave up
        # waiting (exit 3) while the engine still drains. A second Ctrl-Break would end the engine at once
        # (the default console handler), so none is ever sent to that engine.
        self.stop_started = None
        self.break_sent = None
        self.stop_uncertain = False
        self.check_ranks = False
        self.stop_waiting = False
        # The first start of this unpacked copy, as the launcher decided it for the current load (Windows
        # Security checks the new files; slow once): the decision file in the load's folder, the decision once
        # read, the engine log's size and when it last changed, whether the silence has reached the launcher's
        # threshold (the note then stays until the load ends), and whether ready has been recorded.
        self.first_start_file = None
        self.first_start = None
        self.engine_log_size = None
        self.engine_log_changed = None
        self.first_start_said = False
        self.first_start_recorded = False
        self.profile_name = ""
        self.loaded_model_path = ""
        self.loaded_plugin = ""
        self.loaded_provider = ""
        self.completed_download = None
        self.profile_model = ""
        self.profile_title = ""
        self.requested_buses = []
        self.launch_settings = None
        self.requested_limits = None
        self.logs = None
        self.closing = False
        self.generation = 0
        self.data = UserData(self.user / "dashboard")
        self.stores_file = self.data.folder / "download-stores.json"
        if self.desktop:
            try:
                saved = load_json(self.stores_file, {}).get("profiles")
                if isinstance(saved, dict):
                    self.catalog.stores = canonical_profile_map(saved)
            except (OSError, ValueError):
                pass
        self.model_scan = ModelScan(self.data, self.catalog.roots)
        self.catalog.model_scan = self.model_scan
        upi = getattr(options, "upi", None) or WIN / "tools/upi/upi.exe"
        self.chat = upi_chat.Chat(exe=Path(upi).resolve(), user=self.user)
        self.chat_revision = 0
        self.benchmarks = Benchmarks(self, WIN)

    def require_engine(self):
        """Guard every managed engine action; a disconnected Desktop never uses a relative engine."""
        if self.engine_root is None:
            raise ValueError(self.engine_info.get("detail") or "No local Brilliance engine is connected.")
        return self.engine_root

    def engine_status(self):
        # Keep the pinned installation even if a file disappears. A later refresh
        # can reconnect it without redirecting stop or logs to a different root.
        info = dict(self.engine_info)
        if info["connected"] and info["source"] in ("selected", "packaged"):
            try:
                desktop_engine.engine_executable(self.engine_root)
            except ValueError:
                path = self.engine_root / "bin/radiance.exe"
                info.update(connected=False, reason="engine-unavailable",
                            detail=f"The installed engine is unavailable at {path}. "
                                   "Check the installation in Settings. Desktop will recheck automatically.")
        return info

    def require_launcher(self, log=None):
        self.require_engine()
        info = self.engine_status()
        if not info["connected"]:
            raise ValueError(info["detail"] + (f" Launcher log: {log}" if log else ""))

    def advance_engine_generation(self):
        self.generation += 1
        self.launch_settings = None
        self.requested_limits = None

    def set_tray(self, enabled):
        return self.tray_request(f"TRAY {int(enabled)}")

    def tray_request(self, command):
        token = secrets.token_hex(8)
        result = Future()
        with self.lock:
            self.tray_results[token] = result
        try:
            desktop_report(f"{command} {token}")
            return result.result(timeout=5)
        finally:
            with self.lock:
                self.tray_results.pop(token, None)

    def report_tray(self, token, enabled):
        with self.lock:
            result = self.tray_results.pop(token, None)
        if result is not None:
            result.set_result(enabled)

    def resolve_profile(self, name, budget=WAIT_FOR_BUDGET):
        """The named profile; its memory figures use `budget`, by default the machine reading (Catalog.budget)."""
        if name != NATIVE_PROFILE:
            return self.catalog.profiles(budget=budget).get(canonical_profile(name))
        for folder in (self.require_engine() / "libexec/brilliance", self.engine_root / "libexec"):
            path = folder / "native-local.yaml"
            if path.is_file():
                return Profile(path, "Local .rad file", "Built-in", None,
                               self.catalog.budget if budget is WAIT_FOR_BUDGET else budget)
        return None

    def profile_details(self, name, budget=WAIT_FOR_BUDGET):
        if not isinstance(name, str) or name == "sandbox":
            raise ValueError("Choose a single-model profile.")
        name = canonical_profile(name)
        profile = self.resolve_profile(name, budget)
        if profile is None:
            raise ValueError("That profile is no longer available.")
        source = profile.path.read_text(encoding="utf-8-sig")
        if name == NATIVE_PROFILE:
            # The launcher's placeholder must never trigger a model lookup, even by scanned basename.
            metadata = re.sub(r"^    model:.*$", "", source, flags=re.M)
            info = self.catalog.profile_info(profile, (), metadata, local_models=())
            info.update(downloads=[], generated_fetch=None, missing_companions=[])
        else:
            info = self.catalog.profile_info(profile, self.catalog.roots(), source, name=name)
        if len(info["entries"]) != 1:
            raise ValueError("Choose a single-model profile.")
        if info.get("pipeline"):
            raise ValueError("This is a pipeline profile. In the active Server folder, run runtime\\python\\python.exe -I -B engine\\manage.py pipeline with the profile.")
        if name == NATIVE_PROFILE and (info["entries"][0]["id"] != "local-model" or info["gpus"] != 1):
            raise ValueError("The local model profile is invalid.")
        return profile, source, info

    def launch_options(self, body):
        self.require_engine()
        name = canonical_profile(body.get("profile"))
        profile, source, info = self.profile_details(name)
        if name == NATIVE_PROFILE and body.get("confirmation") is not None:
            raise ValueError("Choose a local .rad file. This profile cannot download a model.")
        if "verified_id" in body:
            verified_models.require_download(self.engine_root, body["verified_id"], name, source, info["downloads"])
            info["verified_id"] = body["verified_id"]
        info["download_choices"] = {key: body[key] for key in ("plugin", "provider") if key in body}
        buses = get_buses(body.get("buses", ""))
        cards = int(info["entries"][0]["defaults"].get("tp", "1") or 1)
        if buses and len(buses.split(",")) != cards:
            raise ValueError(f"This profile runs on {cards} GPU{'s' if cards != 1 else ''}. "
                             f"Choose {cards}, or clear the GPU selection to let Brilliance pick.")
        context = integer(body.get("context"), "Context tokens", 1_048_576)
        parallel = integer(body.get("parallel"), "Parallel requests", 256)
        requested_port = integer(body.get("engine_port"), "Engine port", 65535) or self.engine_port
        drafting = body.get("drafting", "default")
        if drafting not in ("default", "off"):
            raise ValueError("Choose profile-default drafting or Off.")
        api_enabled = body.get("api", False)
        api_source = body.get("api_auth", "")
        if type(api_enabled) is not bool or not isinstance(api_source, str) or len(api_source) > 1024:
            raise ValueError("Choose whether to enable API mode and supply a key reference.")
        if api_enabled and api_source and not re.match(r"^(?:env|file):", api_source):
            raise ValueError("Enter a reference in the form env:VARIABLE or file:PATH.")
        swa_kv = body.get("swa_kv", False)
        if type(swa_kv) is not bool:
            raise ValueError("Choose whether to enable BF16 sliding-window KV.")
        if swa_kv and info["entries"][0].get("swa_kv_plugin") not in SWA_KV_PLUGINS:
            raise ValueError("BF16 sliding-window KV is available only for eligible Muse Glimmer profiles "
                             "with INT8 KV and no existing plugin options.")
        return (name, profile, source, info, buses, context, parallel, drafting, requested_port,
                api_enabled, api_source, swa_kv)

    def catalog_view(self):
        """Use host estimates until the machine reading is ready. Never wait on that reading here."""
        budget, reading = self.catalog.read_budget()
        data = self.catalog.list(budget, reading)
        adapters = self.cached_adapters(catalog=True)
        host_total = (host_memory() or {}).get("total")
        # Keep the virtual profile out of preset recommendations and filename matching.
        data["profiles"] = [item for item in data["profiles"] if item["profile"] != NATIVE_PROFILE]
        try:
            profile, _, native = self.profile_details(NATIVE_PROFILE, budget)
        except (OSError, ValueError):
            data["native_profile"] = None
        else:
            del native["generated_fetch"]
            native.update(profile=NATIVE_PROFILE, recommended=False, family=profile.title, variant="")
            native["fit"] = profile_fit(native, adapters, host_total)
            data["native_profile"] = native
        for item in data["profiles"]:
            item["fit"] = profile_fit(item, adapters, host_total)
        # A file several profiles use (a -16g layout and the full one) opens the one that suits this PC.
        by_file, by_release = {}, {}
        for item in data["profiles"]:
            entry = item["entries"][0]
            configured = entry["configured"].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if item.get("revision_sensitive"):
                if entry["detected"]:
                    by_release.setdefault(Path(entry["detected"]), []).append(item)
            elif configured.endswith(".rad"):
                by_file.setdefault(configured, []).append(item)
        preferred = {name: best_profile(items, adapters, host_total) for name, items in by_file.items()}
        # Use the same hardware-aware suggestion for directly opened files as for scanned ones.
        data["preferred_profiles"] = {name: item["profile"] for name, item in preferred.items() if item}
        for name, items in by_file.items():
            chosen = preferred[name]
            if not chosen:
                continue
            fit = chosen["fit"]
            unknown_pin = fit["state"] == "unknown" and fit.get("pin_unknown")
            if not chosen["profile"].endswith("-16g") or not (fit["state"] == "fits" or unknown_pin):
                continue
            siblings = [item for item in items if item["source"] == "Built-in" and not item.get("pipeline")
                        and item.get("gpus", 1) == 1]
            if chosen in siblings and any(item["recommended"] for item in siblings):
                for item in siblings:
                    item["recommended"] = item is chosen
        for model in data["local_models"]:
            release = by_release.get(Path(model["path"]))
            chosen = best_profile(release, adapters, host_total) if release else preferred.get(model["name"].casefold())
            model["profile"] = chosen["profile"] if chosen else None
        # Match local filenames without opening model files during a scan.
        unmatched = [model for model in data["local_models"] if not model["profile"]]
        if unmatched:
            plugins = shipped_plugins(self.engine_root) if self.engine_root else None
            for item in data["profiles"]:
                text = (item["profile"] + " " + Path(item["entries"][0]["configured"]).name).lower()
                hint = family(text)
                item["preset_family"] = hint["key"] if hint else None
                item["preset_scale"] = scale(text)
            for model in unmatched:
                hint = family(model["name"].lower())
                if hint:
                    model["preset_family"] = hint["key"]
                    model["preset_scale"] = scale(model["name"])
                    model["plugin_missing"] = plugins is not None and plugins.isdisjoint(hint["plugins"])
        data["load_settings"] = self.data.load_settings()
        return data

    def estimate_running(self):
        # The caller holds self.lock. A timed-out launcher can still own a HIP child.
        if self.lingering_estimate and self.lingering_estimate.poll() is not None:
            self.lingering_estimate = None
        return self.estimating or self.lingering_estimate is not None

    def scanned_file(self, path):
        return any(Path(item["path"]) == path for item in self.model_scan.catalog())

    def estimate(self, body):
        self.require_launcher()
        if not self.desktop or self.observe:
            raise ValueError("GPU memory estimates are available in managed Brilliance Desktop.")
        if body.keys() - {"profile", "model_path", "buses", "context", "parallel", "drafting", "generation",
                          "provider", "plugin", "swa_kv"}:
            raise ValueError("GPU memory estimates take only local model and GPU settings.")
        name, profile, source, info, buses, context, parallel, drafting, _, _, _, swa_kv = self.launch_options(body)
        entry = info["entries"][0]
        if profile.source != "Built-in" or entry["defaults"].get("tp", "1") != "1":
            raise ValueError("Choose a built-in one-GPU profile.")
        raw_path = body.get("model_path", "")
        if not isinstance(raw_path, str) or len(raw_path) > 1024:
            raise ValueError("Enter a local .rad model path.")
        path = model_file(raw_path.strip() or entry["detected"] or "")
        scanned = not entry["detected"] or path != model_file(entry["detected"])
        if scanned:
            if not self.scanned_file(path):
                raise ValueError("Use the detected file or choose a scanned model in Models → Installed to estimate GPU memory.")
            check_local_preset(path, entry["detected"])
        plugin = plugin_choice(body, path, source, self.engine_root)
        if not buses or "," in buses:
            raise ValueError("Select one discrete PCI bus explicitly before estimating GPU memory.")
        bus = int(buses)
        generation = body.get("generation")
        with self._admission:
            self.refresh()
            with self.lock:
                if type(generation) is not int or generation != self.generation:
                    raise ValueError("The engine generation changed. Estimate again for the current selection.")
                if self.process:
                    raise ValueError("Stop the running model to estimate GPU memory.")
                if self.closing or self.stage not in ("idle", "failed") or self.estimate_running():
                    raise ValueError("Wait for the current Desktop operation to finish before estimating.")
            if self.benchmarks.active():
                raise ValueError("Finish or cancel BetterBench before estimating GPU memory.")
            with self.lock:
                if self.closing:
                    raise ValueError("Brilliance is closing.")
                self.estimating = True
        try:
            return self.run_estimate(name, profile, source, path, bus, context, parallel, drafting, generation,
                                     scanned=scanned, plugin=plugin, defaults=entry["defaults"], swa_kv=swa_kv)
        finally:
            with self.lock:
                self.estimating = False

    def model_arguments(self, config, path, buses, plugin, drafting):
        """Apply the same model and device choices to estimate, switch check and launch."""
        args = ["-Profile", str(config)]
        if path:
            args += ["-Model", str(path)]
        if buses:
            args += ["-Bus", buses]
        if plugin:
            args += ["-Plugin", plugin]
        if drafting == "off":
            args += ["-Draft", "off"]
        if self.exe:
            args += ["-Exe", str(self.exe)]
        return args

    def run_estimate(self, name, profile, source, path, bus, context, parallel, drafting, generation, *,
                     scanned=False, plugin="", defaults=None, swa_kv=False):
        self.require_launcher()
        adapters = windows_adapters()
        with self.lock:
            self.adapters = adapters
        match = [device for device in adapters if device["bus"] == bus]
        if len(match) != 1 or match[0]["integrated"]:
            raise ValueError("Select a detected discrete GPU with a unique PCI bus.")
        identity = file_identity(path)
        # The manager reads its own settings, even when Desktop has a different user directory.
        settings = user_dir(self.engine_root) / "settings.json"
        settings_identity = file_identity(settings) if settings.is_file() else None
        run = self.root / secrets.token_hex(8)
        run.mkdir(parents=True)
        config = profile.launch_path(run, source, context, parallel, swa_kv)
        args = self.model_arguments(config, path, str(bus), plugin, drafting)
        args += ["-EstimateDir", str(run)]
        with (run / "launcher.log").open("wb") as log:
            launcher = subprocess.Popen(self.serve_command(args), cwd=self.engine_root,
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        env=self.serve_environment(name), creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                # Allow the estimate its four minutes plus cooperative shutdown.
                returncode = launcher.wait(timeout=295)
            except subprocess.TimeoutExpired:
                with self.lock:
                    self.lingering_estimate = launcher
                raise ValueError("GPU memory estimation is still waiting for the driver to stop. "
                                 "Desktop will allow another GPU operation after it exits.") from None
        if returncode:
            self.require_launcher(run / "launcher.log")
        current_adapters = windows_adapters()
        with self.lock:
            self.adapters = current_adapters
            if self.generation != generation or self.closing:
                raise ValueError("The engine changed while planning. Estimate again for the current selection.")
        # The same memory figures: a machine reading that finished meanwhile is not a profile change.
        current = self.resolve_profile(name, profile.budget)
        if (current != profile or current_adapters != adapters or file_identity(path) != identity
                or profile.path.read_text(encoding="utf-8-sig") != source
                or (file_identity(settings) if settings.is_file() else None) != settings_identity):
            raise ValueError("The model file, profile settings or GPU inventory changed. Estimate again.")
        if scanned:
            if not self.scanned_file(path):
                raise ValueError("The scanned model file changed. Estimate again.")
        else:
            detected = self.catalog.profile_info(current, self.catalog.roots(), source, name=name)["entries"][0]["detected"]
            if not detected or model_file(detected) != path:
                raise ValueError("The detected model file changed. Estimate again.")
        try:
            result = plan_estimate(run, returncode, bus, context, parallel, path.name, profile.path.name)
            result["requested"] = requested_limits(defaults or {}, context, parallel)
            return {"generation": generation, **result}
        except EstimateRefused as refusal:
            refusal.generation = generation
            raise

    def reading_blocked(self):
        """Check admission only at the start. The reading itself holds no operation slot."""
        if not self._admission.acquire(blocking=False):
            return True
        try:
            with self.lock:
                if (self.closing or self.process is not None or self.stage not in ("idle", "failed")
                        or self.estimate_running()):
                    return True
            return self.benchmarks.active()
        finally:
            self._admission.release()

    def memory_snapshot(self, body):
        """A fresh host-only machine reading for the estimate panel: {generation, snapshot},
        snapshot None when unavailable. Concurrent asks share one run; no lock is held over it. A reading
        started under another engine generation is never returned, nor one that finishes after a change.
        No reading starts while Desktop is busy (reading_blocked): that ask is answered unavailable at once."""
        if not self.desktop or self.observe:
            raise ValueError("GPU memory estimates are available in managed Brilliance Desktop.")
        if body.keys() != {"generation"}:
            raise ValueError("A memory reading takes only the engine generation.")
        generation = body["generation"]
        while True:
            with self.lock:
                if type(generation) is not int or generation != self.generation or self.closing:
                    raise ValueError("The engine generation changed. Refresh the estimate for the current selection.")
                flight = self.reading
                owner = flight is None
                if owner:
                    flight = self.reading = (generation, Future())
            if owner:
                snapshot = None
                try:
                    if not self.reading_blocked():
                        snapshot = machine_snapshot(self.catalog.exe)
                finally:
                    with self.lock:
                        if self.reading is flight:
                            self.reading = None
                    flight[1].set_result(snapshot)
            try:
                snapshot = flight[1].result(timeout=SNAPSHOT_WAIT_S)
            except FutureTimeout:
                snapshot = None   # the reading in flight never finished: unavailable
                break
            if flight[0] == generation:
                break
        with self.lock:
            if self.generation != generation or self.closing:
                raise ValueError("The engine changed while reading memory. Refresh the estimate again.")
        return {"generation": generation, "snapshot": snapshot}

    def review_download(self, options, folder=None, *, resolve_sizes=False):
        self.require_engine()
        if self.closing:
            raise ValueError("Brilliance is closing.")
        name, _, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source, swa_kv = options
        if not info["downloads"] or not self.catalog.download_root:
            raise ValueError("This profile has no available automatic download.")
        if folder is not None and (not isinstance(folder, str) or not folder.strip()):
            raise ValueError("Enter an absolute local download folder.")
        path = (local_path(folder.strip()) if folder is not None
                else local_path(self.catalog.store_for(name), self.require_engine()))
        existing = next((parent for parent in (path, *path.parents) if parent.exists()), None)
        if existing is None or not existing.is_dir():
            raise ValueError("Choose a folder on an available local drive.")
        free = shutil.disk_usage(existing).free
        destination = str(path)
        entry = info["entries"][0]
        model = model_file(entry["detected"]) if entry["detected"] else None
        primary = next(d for d in info["downloads"] if d["kind"] == "model")
        # A new model can already have a template or a sidecar beside its eventual path.
        target = None if model else download_target(self.engine_root, path, primary, strict=True)
        model_folder = model.parent if model else target.path.parent
        missing, resolved = companion_plan(source, info["downloads"], model_folder, path, self.engine_root, drafting)
        # Bind each destination to the review, including old repository names and release subfolders.
        files = [] if model else [dict(primary, dest=str(target.dest))]
        for item in missing:
            dest = download_target(self.engine_root, path, item, strict=True).dest
            files.append(dict(item, dest=str(dest)))
        if model:
            resolved["model"] = model
        # Bind file identity even when substitution would leave exactly the same download list.
        local, identities = {}, {}
        for role, file in resolved.items():
            identity = file_identity(file)
            identities[role] = identity
            local[role] = {"path": str(file), "size": identity[2],
                           "mtime": str(identity[3] // 100 + 116444736000000000)}  # Windows FILETIME
        plan = {"destination": destination, "local": local, "files": files}
        for transfer in files:
            if transfer.get("unavailable"):
                raise ValueError(transfer["unavailable"])
        proof = json.dumps([name, source, entry["id"], info["generated_fetch"], info.get("verified_id"),
                            info.get("download_choices"), plan, identities, buses, context,
                            parallel, drafting, requested_port, api_enabled, api_source, swa_kv])
        review = {"destination": destination, "free_bytes": free, "files": files,
                  "companions_only": bool(model and missing),
                  "model_gib": None if model else info["download_gib"],
                  # The desktop default (user/models) is inside the portable folder: deleting it deletes the models.
                  "inside_package": (inside_folder(path, portable_root(WIN))
                                     or inside_folder(path, portable_root(self.engine_installation))),
                  "confirmation": hmac.digest(self.review_key, proof.encode(), "sha256").hex()}
        if not resolve_sizes:
            review["plan"] = plan  # internal, never sent by the review endpoint
        else:
            review.update(self.download_sizes(files, path))
            # The time a whole download takes: the fetcher's sizes, else the catalog's estimate for the model.
            size = review["known_bytes"] if not review["unknown_sources"] else None
            if size is None and review["model_gib"] is not None and review["unknown_sources"] == 1 and any(
                    f["kind"] == "model" and f["bytes"] is None for f in review["files"]):
                size = review["known_bytes"] + int(review["model_gib"] * 1024 ** 3)
            review["download_time"] = download_time(size)
        return review

    def download_sizes(self, sources, destination):
        # Use the fetcher's own file selection, including split containers and their checksums.
        known = {}
        files = []
        deadline = time.monotonic() + 15
        for source in sources:
            sizes = {}
            repo, revision = source["repo"], source["revision"]
            remaining = deadline - time.monotonic()
            if os.name == "nt" and remaining > 0:
                try:
                    dest = source.get("dest") or str(download_target(self.engine_root, destination, source).dest)
                    args = [repo, dest]
                    # A leading dash in a revision or filename must never become a manager switch.
                    if revision.startswith("-"):
                        args.append("-Rev")
                    args.append(revision)
                    if source["file"]:
                        if source["file"].startswith("-"):
                            args.append("-Only")
                        args.append(source["file"])
                    run = subprocess.run(self.manage_command("hfget", [*args, "-PlanJson"]), cwd=self.engine_root,
                                         stdin=subprocess.DEVNULL, capture_output=True,
                                         env=self.management_environment(),
                                         creationflags=subprocess.CREATE_NO_WINDOW,
                                         timeout=min(6, remaining), check=True)
                    line = next(line for line in run.stdout.splitlines() if line.startswith(b"hfget-json: "))
                    entries = json.loads(line.removeprefix(b"hfget-json: "))["files"]
                    sizes = {(repo, revision, item["path"]): item["bytes"] for item in entries}
                    if any(not isinstance(p, str) or type(n) is not int or n < 0
                           for (_, _, p), n in sizes.items()):
                        sizes = {}
                except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError):
                    pass
            files.append({**source, "bytes": sum(sizes.values()) if sizes else None})
            known.update(sizes)
        return {"files": files, "known_bytes": sum(known.values()),
                "unknown_sources": sum(item["bytes"] is None for item in files)}

    def check_switch(self, body):
        self.require_launcher()
        self.refresh()
        with self.lock:
            if (self.closing or not self.process or self.stage == "stopping"
                    or body.get("expected_generation") != self.generation):
                raise ValueError("The running server changed. Review it before switching.")
            current_port = self.engine_port
        name, profile, source, info, buses, context, parallel, drafting, port, api, reference, swa_kv = self.launch_options(body)
        raw = body.get("model_path", "")
        if not isinstance(raw, str) or len(raw) > 1024 or body.get("confirmation") is not None:
            raise ValueError("Choose a local model file before switching.")
        path = model_file(raw.strip() or info["entries"][0]["detected"] or "")
        check_local_preset(path, info["entries"][0]["detected"])
        plugin = plugin_choice(body, path, source, self.engine_root)
        if api:
            self._client_api_key(reference)
        if port != current_port:
            check_engine_port(port)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            config = profile.launch_path(Path(scratch), source, context, parallel, swa_kv)
            args = self.model_arguments(config, path, buses, plugin, drafting)
            args += ["-Check", "-SwitchCheck", "-NoPrompt", "-Listen", LOOPBACK,
                     "-Port", str(port), "-ApiKey", "off"]
            try:
                checked = subprocess.run(self.serve_command(args), cwd=self.engine_root,
                                         stdin=subprocess.DEVNULL, capture_output=True, timeout=25,
                                         env=self.serve_environment(name), creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.TimeoutExpired as error:
                raise ValueError("The replacement profile check timed out.") from error
        self.require_launcher()
        validate_switch_result(checked.returncode, checked.stdout)
        memory = host_memory()
        if not memory:
            raise ValueError("Available host RAM could not be checked.")
        required = profile.switch_host_bytes(source)
        if memory["available"] < required:
            raise ValueError(f"The replacement needs an estimated {required / 2**30:.1f} GiB of host RAM "
                             f"including headroom; {memory['available'] / 2**30:.1f} GiB is available. "
                             "Free memory or stop the current model first.")

    def start(self, body, benchmark_options=None):
        self.require_launcher()
        if self.observe:
            raise ValueError("This dashboard is connected to an independently managed server.")
        options = benchmark_options if benchmark_options is not None else self.launch_options(body)
        name, profile, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source, swa_kv = options
        entry = info["entries"][0]
        path = body.get("model_path", "")
        if not isinstance(path, str) or len(path) > 1024:
            raise ValueError("Enter a local .rad model path.")
        path = path.strip()
        confirmation = body.get("confirmation")
        fetch = confirmation is not None
        generated_fetch = info["generated_fetch"] if fetch else None
        if fetch:
            review = self.review_download(options, body.get("download_dir"))
            if (path or not isinstance(confirmation, str) or not re.fullmatch(r"[a-f0-9]{64}", confirmation)
                    or not hmac.compare_digest(confirmation, review["confirmation"])):
                raise ValueError("The download details changed. Review the files before confirming.")
            destination = review["destination"]
            if "model" in review["plan"]["local"]:
                path = model_file(review["plan"]["local"]["model"]["path"])
        elif path or entry["detected"]:
            path = model_file(path or entry["detected"])
            check_local_preset(path, entry["detected"])
        elif name == NATIVE_PROFILE:
            raise ValueError("Choose a local .rad file.")
        else:
            raise ValueError("Choose a local model file or download the profile’s model.")
        plugin = plugin_choice(body, path or None, source, self.engine_root)
        engine_key = self._client_api_key(api_source) if api_enabled else secrets.token_urlsafe(32)
        with self._admission:
            self.refresh()
            with self.lock:
                if "expected_generation" in body and body["expected_generation"] != self.generation:
                    raise ValueError("The running server changed. Review your model selection and try again.")
                if self.closing or self.process or self.stage in ("launching", "downloading", "stopping"):
                    raise ValueError("Stop the current model before loading another.")
                if self.estimate_running():
                    raise ValueError("Wait for the GPU memory estimate to finish before loading a model.")
            if benchmark_options is None and self.benchmarks.active():
                raise ValueError("Finish or cancel the current BetterBench run before loading a model.")
            check_engine_port(requested_port)
            self.root.mkdir(parents=True, exist_ok=True)
            run = self.root / secrets.token_hex(8)
            run.mkdir()
            config = profile.launch_path(run, source, context, parallel, swa_kv,
                                         snapshot=fetch or benchmark_options is not None,
                                         generated_fetch=generated_fetch)
            launcher_log, engine_log = run / "launcher.log", run / "server.log"
            args = self.model_arguments(config, path, buses, plugin, drafting)
            args += ["-Listen", LOOPBACK, "-Port", str(requested_port), "-ApiKey", f"env:{KEY_NAME}",
                     "-Background", "-NoPrompt", "-Log", str(engine_log)]
            if fetch:
                args += ["-Fetch", "-ModelDir", str(destination)]
            if benchmark_options is None:
                # The detected file needn't be remembered: it is found again. A chosen file is.
                chosen = str(path) if path and not fetch and (not entry["detected"]
                                                              or model_file(entry["detected"]) != path) else ""
                settings = {"buses": buses, "context": context, "parallel": parallel,
                            "drafting": drafting}
                if swa_kv:
                    settings["swa_kv"] = True
                self.data.remember_load({"profile": name, "path": chosen}, settings)
            with self.lock:
                if self.closing:
                    raise ValueError("Brilliance is closing.")
                self.profile_name = name
                self.loaded_model_path = self.loaded_plugin = self.loaded_provider = ""
                self.profile_model = entry["id"]
                self.profile_title = info["title"]
                if info.get("stream_base"):
                    self.profile_title += " · Expert streaming"
                self.requested_buses = list(map(int, buses.split(","))) if buses else []
                self.engine_port = requested_port
                self.logs = (launcher_log, engine_log)
                self.advance_engine_generation()
                self.requested_limits = requested_limits(entry["defaults"], context, parallel)
                # Keep the accepted inputs separate from live, possibly reduced capacity.
                # Key references and credentials never travel in the status response.
                self.launch_settings = {"buses": buses, "context": context, "parallel": parallel,
                                        "drafting": drafting, "engine_port": requested_port,
                                        "api": api_enabled, "custom_key": bool(api_enabled and api_source),
                                        **({"swa_kv": True} if swa_kv else {})}
                args += ["-DesktopGeneration", str(self.generation)]
                self.key = engine_key
                self.api_enabled = api_enabled
                self.stage = "downloading" if fetch else "launching"
                self.launch_started = None if fetch else time.monotonic()
                self.first_start_file = run / FIRST_START_FILE
                self.first_start = None
                self.engine_log_size = None
                self.engine_log_changed = self.launch_started
                self.first_start_said = False
                self.first_start_recorded = False
                self.message = "Downloading the model files, then starting the model." if fetch else "Starting the model."
                self.download = DownloadRun(run, review["plan"]) if fetch else None
                self.worker = threading.Thread(target=self.launch,
                                               args=(args, launcher_log, self.download, self.first_start_file, self.generation))
                self.worker.start()

    def queue_benchmark(self, body):
        with self._admission:
            self.refresh()
            with self.lock:
                if self.observe:
                    raise ValueError("BetterBench runs only when Brilliance manages the model (not in observe mode).")
                if self.closing or self.process or self.stage in ("launching", "downloading", "stopping"):
                    raise ValueError("Stop the running model before running BetterBench.")
                if self.estimate_running():
                    raise ValueError("Wait for the GPU memory estimate to finish before running BetterBench.")
            return self.benchmarks.enqueue(body)

    def manage_command(self, command, args):
        return desktop_engine.management_command(self.require_engine(), command, args,
                                                 source=self.engine_info["source"] == "source")

    def serve_command(self, args):
        self.require_launcher()
        return self.manage_command("serve", args)

    def child_environment(self):
        env = os.environ.copy()
        if self.desktop:
            # The app serves this package's own plugins: a RADIANCE_HOME or RADIANCE_KERNELS left in the
            # user's environment (another Radiance, an older build) would replace them for every model.
            env.pop("RADIANCE_HOME", None)
            env.pop("RADIANCE_KERNELS", None)
            local = self.user / "dashboard/cache"
            temp = local / "temp"
            temp.mkdir(parents=True, exist_ok=True)
            env.update(LOCALAPPDATA=str(local), TEMP=str(temp), TMP=str(temp))
            cache = self.user / "cache"
            cache.mkdir(parents=True, exist_ok=True)
            env["AMD_COMGR_CACHE_DIR"] = str(cache / "comgr")
        return env

    def remember_store(self, name, destination):
        if not self.desktop:
            return
        name = canonical_profile(name)
        base = self.catalog.download_root
        with disk_lock(self.stores_file.parent):
            data = load_json(self.stores_file, {})
            raw = data.get("profiles")
            stores = canonical_profile_map(raw)
            if name not in stores and destination == base and (stores == raw or raw is None):
                self.catalog.stores = stores
                return
            stores.pop(name, None)
            if destination != base:
                stores[name] = {"base": base, "folder": destination}
            data["profiles"] = dict(list(stores.items())[-64:])
            store_json(self.stores_file, data)
            self.catalog.stores = data["profiles"]

    def management_environment(self, *, serve=False):
        # Stop and size queries do not depend on a writable cache or valid model store.
        env = self.child_environment() if serve else os.environ.copy()
        env["BRILLIANCE_NO_UPDATE_CHECK"] = "1"
        for key in (KEY_NAME, "BRILLIANCE_FETCH_STATE", "BRILLIANCE_FETCH_GATE", "BRILLIANCE_FIRST_START_STATE",
                    "BRILLIANCE_DESKTOP_FETCH_PLAN"):
            env.pop(key, None)
        return env

    def serve_environment(self, name=None):
        env = self.management_environment(serve=True)
        if self.desktop:
            env["BRILLIANCE_HF_CACHE"] = str(local_path(self.catalog.store_for(name), self.engine_root))
            env["BRILLIANCE_DESKTOP_FETCH_PLAN"] = "offline"
        return env

    def launch(self, args, log, download=None, first_start=None, generation=None):
        self.require_engine()
        try:
            with self.lock:
                profile_name, key = self.profile_name, self.key
            env = self.serve_environment(profile_name)
            env[KEY_NAME] = key
            if first_start:
                # The manager writes this start's first-start decision here (first_start_state reads it).
                env["BRILLIANCE_FIRST_START_STATE"] = str(first_start)
            if download:
                env.update(BRILLIANCE_FETCH_STATE=str(download.progress), BRILLIANCE_FETCH_GATE=str(download.gate),
                           BRILLIANCE_HF_CACHE=download.plan["destination"],
                           BRILLIANCE_DESKTOP_FETCH_PLAN=json.dumps(download.plan))
            with log.open("wb") as stream:
                # Background serve reserves stdout for the PID. Diagnostics (including
                # download progress) go straight to disk and cannot supply a PID.
                launched = subprocess.run(self.serve_command(args), cwd=self.engine_root,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stream,
                                          env=env,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
            if download and launched.returncode == 130:
                with download._cancel_lock, self.lock:
                    if download.cancelled:
                        self.stage = "idle"
                        self.message = "Download cancelled. Start another download review to resume the partial files."
                        return
            if launched.returncode:
                self.require_launcher(log)
                raise OSError(f"The launcher exited with code {launched.returncode}. See the startup log.")
            pid = launched.stdout.strip()
            if not re.fullmatch(rb"[1-9][0-9]{0,9}", pid) or int(pid) > 0xffffffff:
                raise OSError("The launcher did not report a running server. See the startup log.")
            process = EngineProcess(int(pid))
            warning = ""
            if download:
                try:
                    self.remember_store(profile_name, download.plan["destination"])
                except (OSError, ValueError, RecursionError):
                    warning = " Could not save the download folder for the next launch."
            identity = launch_identity(log, process.pid, generation)
            with self.lock:
                self.process = process
                if self.generation == generation:
                    if download:
                        self.begin_engine_load()
                        self.completed_download = generation
                    self.loaded_model_path, self.loaded_plugin, self.loaded_provider = identity
                self.stage = "starting"
                self.message = "Waiting for the model to finish loading." + warning
        except (OSError, ValueError) as error:
            with self.lock:
                self.stage = "failed"
                self.message = str(error)
        finally:
            with self.lock:
                if self.download is download:
                    self.download = None

    def begin_engine_load(self):
        # Caller holds self.lock. The download gate and worker can finish between polls.
        if self.launch_started is None:
            self.launch_started = self.engine_log_changed = time.monotonic()

    def download_pending(self):
        with self.lock:
            download = self.download
        return bool(download and download.can_cancel())

    def cancel_download(self):
        with self.lock:
            download = self.download
        if not download or not download.cancel():
            raise ValueError("There is no download to cancel. If a model is starting, use Stop once it starts.")
        with self.lock:
            if self.download is download and self.stage == "downloading":
                self.message = "Cancelling the download. Partial files will be kept."

    def retire_chat(self):
        # A stale client still holds this engine's key. Cleanup must never skip the server drain.
        try:
            with self._chat_control:
                self.chat.shutdown()
        except OSError:
            print("Could not finish closing the local chat client.", file=sys.stderr)

    def stop(self, expected_generation=None, *, switching=False):
        if switching:
            self.require_launcher()
        self.refresh()
        with self.lock:
            if self.closing:
                raise ValueError("Brilliance is closing.")
            if expected_generation is not None and expected_generation != self.generation:
                raise ValueError("The running server changed. Review it before stopping.")
            if not self.process or self.stage == "stopping":
                raise ValueError("There is no running dashboard-managed model to stop.")
            self.stage = "stopping"
            self.stop_started = time.monotonic()
            self.stop_waiting = False
            self.advance_engine_generation()
            self.message = "Stopping the model after active requests finish."
            self.worker = threading.Thread(target=self.drain, args=(self.process,))
            self.worker.start()
            return self.generation

    def live_monitor(self, body):
        if body.get("action") not in ("open", "copy-key"):
            raise ValueError("Choose a live monitor action.")
        self.refresh()
        with self.lock:
            if (body.get("generation") != self.generation or self.closing or self.stage == "stopping"
                    or not (self.observe or self.process)):
                raise ValueError("The server changed. Open the server dashboard from the current server.")
            port = self.engine_port
            if body["action"] == "copy-key":
                if self.observe or self.api_enabled or not self.key:
                    raise ValueError("Use the API key you configured for this server.")
                return {"key": self.key}
        # The companion alone selects the destination. Credentials stay out of the command and URL.
        try:
            opened = webbrowser.open(f"http://{LOOPBACK}:{port}/dashboard")
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            raise ValueError("The browser did not open. Use the loopback monitor address shown in Desktop.")
        return {"ok": True}

    def still_draining(self, process):
        if process.running():
            return True
        if not self.check_ranks:
            return False
        return self.ranks_running(process)

    @staticmethod
    def ranks_running(process):
        # The manager can time out on the supervisor OR report that it exited with
        # ranks still alive. Keep the supervisor handle and only observe its children.
        try:
            return any(parent == process.pid and name.lower() == "radiance.exe"
                       for _, parent, name in processes.snapshot())
        except OSError:
            return True  # No proof that the cards have been released. Try again next poll.

    def drain(self, process, closing=False):
        """Stop the engine with one Ctrl-Break and wait for it to exit.

        The manager exits 3 when the engine is still running after its wait: the Ctrl-Break was sent
        and the engine is still draining. The stage then stays "stopping" and this keeps waiting, with no
        second Ctrl-Break (the default handler would end the engine in the middle of its teardown) and no
        force option. Stop can be retried only when no Ctrl-Break reached the engine. On close
        (`closing`), start_drain owns the wait and its deadline.
        """
        self.retire_chat()
        error = ""
        if self.break_sent is not process and process.running():
            try:
                args = ["-ProcessId", str(process.pid)]
                if self.exe:
                    args += ["-Exe", str(self.exe)]
                result = subprocess.run(self.manage_command("stop", args),
                                        cwd=self.engine_root,
                                        env=self.management_environment(),
                                        stdin=subprocess.DEVNULL, capture_output=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                # Older managers also guarantee exit on 0 and continued drain on 3.
                # On any other failure only an explicit rejection permits another try.
                delivery = processes.stop_delivery(result.stdout, process.pid)
                if result.returncode in (0, 3) or delivery != "rejected":
                    with self.lock:
                        self.break_sent = process
                        self.stop_uncertain = result.returncode not in (0, 3) and delivery == "unknown"
                        self.check_ranks = result.returncode != 0
                if result.returncode:
                    if self.break_sent is not process:
                        error = "The server did not stop. See the server log. You can retry Stop."
                    if self.logs:
                        with self.logs[0].open("ab") as log:
                            log.write(b"\n" + result.stdout + result.stderr)
            except (OSError, ValueError) as exc:
                error = f"Could not stop the server: {exc}"
        waiting = ("Could not confirm stop delivery. Watching the server and its workers without sending another stop."
                   if self.stop_uncertain else STILL_STOPPING)
        if self.break_sent is process and not closing and self.still_draining(process):
            with self.lock:
                if self.process is process:
                    self.stop_waiting = True
                    self.message = waiting
            while not self.closing and self.still_draining(process):
                time.sleep(STOP_POLL_S)
        drained = not self.still_draining(process)
        with self.lock:
            if self.process is process:
                if drained:
                    self.finish_stop(process)
                elif self.break_sent is process:
                    self.stage = "stopping"
                    self.stop_waiting = True
                    self.message = waiting
                else:
                    self.stage = "starting"
                    self.message = error or "The server is still stopping."

    def finish_stop(self, process):
        process.close()
        self.process = None
        self.break_sent = None
        self.stop_uncertain = False
        self.check_ranks = False
        self.stop_waiting = False
        self.stop_started = None
        self.stage = "idle"
        self.message = "Model stopped."

    def refresh(self):
        # The process handle must stay pinned through the zero-time poll. A rank snapshot
        # only needs the PID and can run unlocked. Recheck ownership before retiring it.
        with self.lock:
            process = self.process
            if not process or process.running():
                return
            stopping = self.stage == "stopping"
            if stopping:
                if self.break_sent is not process or (self.worker and self.worker.is_alive()):
                    return
                check_ranks = self.check_ranks
            else:
                process.close()
                self.process = None
                self.advance_engine_generation()
                self.stage = "stopping"  # Keep a new launch out until the old chat retires.
        if stopping:
            if check_ranks and self.ranks_running(process):
                return
            with self.lock:
                if self.process is process and not (self.worker and self.worker.is_alive()):
                    self.finish_stop(process)
        else:
            self.retire_chat()
            with self.lock:
                self.stage = "failed"
                self.message = "The server exited. See the server log."

    @staticmethod
    def headers(key):
        # Observe mode can inherit a malformed key. HTTP header errors can echo its value.
        if key and not re.fullmatch(r"[!-~]{1,4096}", key):
            raise PermissionError("Check the local server API key in " + KEY_NAME + ".")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def read_engine(self, path, key, port):
        conn = http.client.HTTPConnection(LOOPBACK, port, timeout=2)
        try:
            conn.request("GET", path, headers=self.headers(key))
            response = conn.getresponse()
            if response.status == 401:
                raise PermissionError("The server requires an API key. Set " + KEY_NAME + " before launching.")
            if response.status == 200:
                try:
                    value = json.loads(response.read(4 * 1024 * 1024))
                except (ValueError, RecursionError):
                    value = None
                if isinstance(value, dict) and (path != "/v1/models" or isinstance(value.get("data"), list)):
                    return value
            if path == "/v1/models":
                raise InvalidModelList(f"The server returned an invalid model list (HTTP {response.status}).")
        except PermissionError:
            raise
        except (OSError, http.client.HTTPException) as error:
            if path == "/v1/models":
                raise ValueError(f"Could not connect to the server at {LOOPBACK}:{port}. "
                                 "Check that the server is running on that port.") from error
        finally:
            conn.close()
        return None

    @staticmethod
    def model_cards(models):
        entries = (models or {}).get("data")
        if not isinstance(entries, list):
            return None
        return {m["id"]: m for m in entries if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]}

    @staticmethod
    def available_ids(cards):
        return [name for name, card in (cards or {}).items() if card.get("state") in ("resident", "ready")]

    def chat_ids(self, cards):
        # Older engines have no capabilities object. Keep their ready models selectable.
        return [name for name in self.available_ids(cards)
                if not isinstance(caps := cards[name].get("capabilities"), dict) or caps.get("chat") is True]

    @staticmethod
    def media_inputs(card):
        caps = card.get("capabilities")
        if not isinstance(caps, dict) or caps.get("chat") is not True:
            return []
        return ["image"] if caps.get("image") is True else []

    def cached_adapters(self, *, catalog=False):
        # Share the first probe with status. Subsequent catalog refreshes
        # must still pick up changed hardware before choosing a preset.
        with self._adapter_probe:
            refresh = catalog and self._catalog_probed
            with self.lock:
                previous = self.adapters
            if catalog:
                self._catalog_probed = True
            if previous is not None and not refresh:
                return previous
            adapters = windows_adapters()
            with self.lock:
                if self.adapters is previous:
                    self.adapters = adapters
                return self.adapters

    def recent_logs(self, logs, key, generation, failed):
        if not logs:
            return "", None
        def stamp(path):
            try:
                info = path.stat()
                return path, info.st_size, info.st_mtime_ns
            except OSError:
                return path, None, None

        # Each Desktop launch has its own directory. Rank zero uses server.log and
        # only followers have separate logs (core/ppc/job.h, kMaxRanks = 8).
        followers = ()
        if failed and logs[-1].name == "server.log":
            followers = tuple(logs[-1].with_name(f"server.rank{rank}.log") for rank in range(1, 8))
        stamp_key = generation, tuple(map(stamp, (*logs, *followers))), failed
        with self.lock:
            cached = self._log_cache
            if cached and cached[0] == stamp_key and key == self.key:
                return cached[1:]
        recent = "\n\n".join(part for log in logs if (part := tail(log)))
        if key:
            recent = recent.replace(key, "[redacted]")
        # Keep only engine errors from follower tails. A noisy sibling must not
        # push the leader's evidence past the launcher's line limit.
        rank_errors = []
        for path in followers:
            if path.is_symlink():
                continue
            for line in tail(path).splitlines():
                if ENGINE_ERROR.match(line):
                    rank_errors.append(f"{path.name}  " + (line.replace(key, "[redacted]") if key else line))
        cause = explain_failure(recent, rank_errors=rank_errors) if failed else None
        if rank_errors:
            recent = (recent + "\n\n" + "\n".join(rank_errors)).strip()
        with self.lock:
            if generation == self.generation and key == self.key:
                self._log_cache = stamp_key, recent, cause
        return recent, cause

    def status(self, *, include_log=True):
        adapters = self.cached_adapters()
        # A failed machine reading is tried again once its wait has passed, never while Desktop is busy.
        if self.catalog.budget_retry_due() and not self.reading_blocked():
            self.catalog.read_budget(retry=True)
        self.refresh()
        with self.lock:
            running = self.process is not None
            stage = self.stage
            generation, key, port = self.generation, self.key, self.engine_port
            profile_model = self.profile_model
        models = None
        engine_version = None
        info = None
        fleet = {}
        failure = ""
        failed_stage = ""
        waiting_for_port = False
        if self.observe or (running and stage != "stopping"):
            try:
                models = self.read_engine("/v1/models", key, port)
            except PermissionError as error:
                failed_stage, failure = "unauthorized", str(error)
            except ValueError as error:
                failed_stage, failure = "unavailable", str(error)
                waiting_for_port = not isinstance(error, InvalidModelList)
            if models is not None:
                try:
                    fleet = self.read_engine("/admin/fleet", key, port) or {}
                except (PermissionError, ValueError):
                    pass
                ready_ids = self.available_ids(self.model_cards(models))
                target = ready_ids[0] if self.observe and ready_ids else profile_model
                if target in ready_ids:
                    try:
                        # A dashboard read does not load a cold model. Keep only the matching limits below.
                        info = self.read_engine("/server_info?model=" + quote(target, safe=""), key, port)
                    except (PermissionError, ValueError):
                        pass
                if self.observe:
                    try:
                        version = self.read_engine("/version", key, port) or {}
                        local = version.get("brilliance")
                        engine_version = local.get("version") if isinstance(local, dict) else version.get("version")
                    except (PermissionError, ValueError):
                        pass
        engine_version = release_version(engine_version) or release_version(self.engine_info.get("version"))
        self.refresh()
        with self.lock:
            running = self.process is not None
            stage, message, profile, logs = self.stage, self.message, self.profile_name, self.logs
            api_enabled = self.api_enabled
            if generation != self.generation:
                key, models, fleet, engine_version, info = self.key, None, {}, None, None
                failed_stage, failure = "", ""
            model_cards = self.model_cards(models)
            ids = self.available_ids(model_cards)
            chat_ids = self.chat_ids(model_cards)
            download = self.download
            completed_download = self.completed_download
            estimating = self.estimate_running()
            generation, port = self.generation, self.engine_port
            profile_model, profile_title, requested_buses = self.profile_model, self.profile_title, self.requested_buses
            requested = None if self.observe else self.requested_limits
            launch_settings = None if self.observe else self.launch_settings
            loaded_model_path = self.loaded_model_path
            loaded_plugin = self.loaded_plugin
            loaded_provider = self.loaded_provider
        if download and not download.can_cancel():
            with self.lock:
                if self.download is download and not download.cancelled:
                    self.begin_engine_load()
        ready = bool(ids)
        profile_ready = ready and (self.observe or not profile_model or profile_model in ids)
        selected = (model_cards or {}).get(profile_model, {})
        first_start, first_start_said = self.first_start_progress(logs, profile_ready, generation)
        with self.lock:
            if profile_ready and generation == self.generation:
                self.ready_generation = generation
            ever_ready = self.ready_generation == generation
            started = self.launch_started
            stop_started, stop_waiting = self.stop_started, self.stop_waiting
        # Managed mode owns its startup log; observe mode streams a server we did not start.
        log_path = str(logs[-1]) if (not self.observe and logs) else None
        log_truncated = False
        if log_path:
            for path in logs:
                try:
                    if path.stat().st_size > LOG_TAIL_LIMIT:
                        log_truncated = True
                        break
                except OSError:
                    continue
        if stage in ("starting", "observing"):
            if profile_ready:
                stage = "ready"
                if message == "Waiting for the model to finish loading.":
                    message = ""
            elif failure and waiting_for_port and running and stage == "starting" and not ever_ready:
                # The process is alive and hasn't opened its port yet: a normal part of a load, not an error.
                stage, message = "loading", "Starting the model. Chat opens when it is ready."
            elif failure:
                stage, message = failed_stage, failure
            elif model_cards and profile_model and not self.observe:
                state = selected.get("state")
                if state == "loading":
                    stage, message = "loading", "Loading the selected model. Chat opens when it is ready."
                elif state == "failed":
                    stage, message = "failed", "The selected model failed to load. See the server log."
                else:
                    stage, message = "not_ready", f"The selected model is {state or 'unavailable'}."
                if ready:
                    message = "Server available. " + message
            elif model_cards and any(card.get("state") == "loading" for card in model_cards.values()):
                stage, message = "loading", "Loading the model. Chat opens when it is ready."
            elif model_cards and all(card.get("state") == "failed" for card in model_cards.values()):
                stage, message = "failed", "The model failed to load. See the server log."
            elif model_cards:
                states = sorted({str(card.get("state") or "unknown") for card in model_cards.values()})
                labels = ", ".join(states)
                stage, message = "not_ready", f"No model is serving yet. Model states are {labels}."
            elif model_cards == {}:
                stage, message = "not_ready", "The server is connected but has no models to serve."
        cards = []
        raw_cards = fleet.get("cards")
        for card in raw_cards if isinstance(raw_cards, list) else []:
            if not isinstance(card, dict):
                continue
            cards.append({key: card[key] for key in (
                "card", "name", "bdf", "integrated", "vram_bytes", "free_bytes", "power_w", "temp_c",
                "busy") if key in card})
        recent, cause = self.recent_logs(logs, key, generation, stage == "failed")
        streaming = []
        if include_log and logs and logs[-1].name == "server.log":
            streaming = expert_log_summary(logs[-1], key)
        client_api = None
        if api_enabled and running and profile_ready:
            client_api = {"base_url": f"http://{LOOPBACK}:{port}/v1", "model": profile_model or ids[0]}
        progress = download.snapshot() if download and stage == "downloading" else None
        if progress and not progress["can_cancel"] and not progress["cancelling"]:
            stage, message, progress = "launching", "Starting the model.", None
        active = None
        load_progress = None
        if running or stage in ("launching", "downloading") or self.observe:
            active_id = profile_model if not self.observe else ids[0] if ids else ""
            fleet_models = fleet.get("models")
            model = next((m for m in fleet_models if isinstance(m, dict) and m.get("id") == active_id),
                         {}) if isinstance(fleet_models, list) else {}
            assigned = model.get("cards")
            footprint = model.get("vram_bytes_by_card")
            footprint = {c: n for c, n in footprint.items() if type(n) is int and n >= 0
                         } if isinstance(footprint, dict) else {}
            devices = [card for card in cards if (card.get("card") in assigned if isinstance(assigned, list)
                                                  else str(card.get("card")) in footprint)]
            load_progress = load_state(model.get("load_progress")) if stage == "loading" else None
            limits = None
            if stage == "ready" and active_id in ids:
                card = model_cards[active_id]
                limits = serving_limits(card, model, info, requested)
                notice = child(card, "capabilities").get("vram_fit_notice")
                if isinstance(notice, str) and notice:
                    message = f"{message} {notice}".strip()
            active = {"profile": profile, "model": active_id, "title": profile_title or active_id,
                      "model_path": loaded_model_path, "plugin": loaded_plugin, "provider": loaded_provider,
                      "requested_buses": requested_buses, "port": port, "limits": limits,
                      "launch_settings": launch_settings,
                      "devices": devices, "model_vram": footprint,
                      "chat_model": active_id if active_id in chat_ids else "",
                      "monitor": f"http://{LOOPBACK}:{port}/dashboard" if ready else "",
                      "monitor_key": ("configured" if self.observe or api_enabled else "temporary") if key else ""}
        engine = self.engine_status()
        return {"stage": stage, "message": message, "profile": profile, "client_api": client_api,
                "selected_ready": profile_ready,
                "observe": self.observe,
                "active": active, "generation": generation,
                "estimating": estimating, "desktop": self.desktop,
                "download": progress, "completed_download": completed_download,
                "load_progress": load_progress,
                "load_elapsed": (int(time.monotonic() - started) if started is not None
                                 and stage in ("downloading", "launching", "loading") else None),
                "first_start_note": first_start_note(first_start, stage, first_start_said,
                                                     bool(load_progress and load_progress.get("total_bytes"))),
                "stop_elapsed": (int(time.monotonic() - stop_started) if stop_started is not None
                                 and stage == "stopping" else None),
                "stop_waiting": stop_waiting and stage == "stopping",
                "cause": cause,
                "adapters": adapters,
                "can_start": (not self.closing and not self.observe and engine["connected"]
                              and not running and not estimating and stage in ("idle", "failed")),
                "engine": engine,
                "can_stop": running and stage != "stopping", "ready": ready, "engine_port": port,
                "models": ids, "chat_models": chat_ids,
                "attachment_models": {name: self.media_inputs(model_cards[name]) for name in ids},
                "memory": host_memory(), "cards": cards, "has_log": bool(recent), "log": recent if include_log else "",
                "expert_streaming": streaming,
                "memory_reading": self.catalog.budget_state(),
                "desktop_version": self.desktop_version,
                "engine_version": engine_version,
                "log_path": log_path,
                "log_truncated": log_truncated}

    def first_start_progress(self, logs, ready, generation):
        """The current load's first-start decision (the launcher's, first_start_state) and whether its engine
        log has been silent for the launcher's threshold since the load began; that stays true until the next
        load. A first start that has reached ready is recorded once (record_first_start)."""
        with self.lock:
            path, state = self.first_start_file, self.first_start
        if path is None:
            return None, False
        if state is None:
            state = first_start_state(path)
        try:
            size = logs[1].stat().st_size if logs else None
        except OSError:
            size = None
        now = time.monotonic()
        record = False
        with self.lock:
            if self.first_start_file != path or generation != self.generation:
                return None, False
            if state is not None:
                self.first_start = state
            if size != self.engine_log_size:
                self.engine_log_size, self.engine_log_changed = size, now
            first = bool(state and state["first_start"])
            if first and self.engine_log_changed is not None and now - self.engine_log_changed >= state["quiet_s"]:
                self.first_start_said = True
            if first and ready and not self.first_start_recorded:
                self.first_start_recorded = record = True
            said = self.first_start_said
        if record:
            # A separately selected Server checks its own marker on the next launch.
            # Derive its location from the validated root, never from the report.
            user = user_dir(self.engine_root) if self.engine_info["source"] == "selected" else self.user
            record_first_start(state, user)
        return state, said

    def send_chat(self, body):
        if body.keys() - {"message", "images", "mode", "workspace"}:
            raise ValueError("Unexpected chat option.")
        images = image_urls(body.get("images", []))
        message = body.get("message", "")
        if (not isinstance(message, str) or not (message.strip() or images)
                or len(message.encode("utf-8")) > MAX_BODY or "\0" in message):
            raise ValueError("Enter a message of up to 1 MiB or attach an image.")
        mode = body.get("mode", "chat")
        if mode not in ("chat", "agent"):
            raise ValueError("Choose Chat or Agent.")
        # Let the worker inspect the original path so a junction cannot disappear in resolve().
        workspace = body.get("workspace", "")
        if not isinstance(workspace, str) or len(workspace) > 1024:
            raise ValueError("Choose a local workspace folder.")
        self.refresh()
        with self.lock:
            if self.closing or self.stage == "stopping" or not (self.process or self.observe):
                raise ValueError("Start a local chat model first.")
            generation, key, port = self.generation, self.key, self.engine_port
            revision = self.chat_revision
            model = self.profile_model

        # Query only the active loopback engine. Never accept connection details from the browser.
        cards = self.model_cards(self.read_engine("/v1/models", key, port))
        chat_ids = self.chat_ids(cards)
        if self.observe and chat_ids:
            model = chat_ids[0]
        if model not in chat_ids:
            raise ValueError("Wait for a local chat model to be ready.")
        if images and "image" not in self.media_inputs(cards[model]):
            raise ValueError("The loaded model does not accept images.")
        self.refresh()
        with self._chat_control:
            with self.lock:
                if self.closing or generation != self.generation or revision != self.chat_revision:
                    raise ValueError("The server or chat changed. Review the conversation before sending.")
                self.chat_revision += 1
            self.chat.start(message=message, base_url=f"http://{LOOPBACK}:{port}/v1", api_key=key,
                            model=model, images=images, mode=mode, workspace=workspace,
                            max_model_len=cards[model].get("max_model_len"),
                            accepts_images="image" in self.media_inputs(cards[model]))

    def stop_chat(self, *, reset=False):
        with self._chat_control:
            with self.lock:
                if self.closing:
                    raise ValueError("Brilliance is closing.")
                self.chat_revision += 1
            if reset:
                self.chat.reset()
            else:
                self.chat.stop()

    def start_drain(self):
        with self.lock:
            # Admission checks closing under this same lock, before publishing any worker.
            if self._admission.locked() and not self.process and self.stage in ("idle", "failed"):
                refusal = "A Desktop operation is starting."
            elif self.benchmarks.local_running():
                refusal = "BetterBench is still running."
            elif self.estimate_running():
                refusal = "GPU memory estimation is still stopping."
            else:
                refusal = ""
                self.closing = True
                self.chat_revision += 1
                worker, download = self.worker, self.download
        if refusal:
            print(f"{refusal} Close again after it finishes.", file=sys.stderr)
            return False
        try:
            cancelling = download and download.cancel()
        except OSError as error:
            print(f"Could not cancel the download. Close again to retry. {error}", file=sys.stderr)
            return False
        # A timeout only ends this close attempt. Never interrupt the launcher or stop manager.
        deadline = time.monotonic() + STOP_WAIT_S
        if worker:
            worker.join(timeout=min(10, STOP_WAIT_S) if cancelling else STOP_WAIT_S)
            if worker.is_alive():
                print("A Desktop worker is still busy. Close again after it finishes.", file=sys.stderr)
                return False
        with self.lock:
            process = self.process
            if process:
                if self.stage != "stopping" or self.stop_started is None:
                    self.stop_started = time.monotonic()
                self.stage = "stopping"
                if self.break_sent is not process:
                    self.message = "Stopping the model after active requests finish."
            waiting = process is not None and self.break_sent is process
            if not waiting:
                worker = self.worker = threading.Thread(
                    target=self.drain if process else self.retire_chat,
                    args=(process, True) if process else (), daemon=True)
        if waiting:
            # A previously delivered break is never repeated, even after an uncertain result.
            while self.process is process and time.monotonic() < deadline:
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
                self.refresh()
        else:
            worker.start()
            worker.join(timeout=max(0, deadline - time.monotonic()))
            if worker.is_alive():
                print("Desktop is still stopping. Close again after it finishes.", file=sys.stderr)
                return False
        with self.lock:
            if not self.process:
                self.advance_engine_generation()
                return True
            detail = f"The model server is still running (PID {self.process.pid}). {self.message}"
        print(detail, file=sys.stderr)
        return False

    def resume_after_failed_close(self):
        """Allow interaction again when shutdown did not finish."""
        with self.lock:
            self.closing = False

    def disconnect(self):
        # Admission can still be preparing a launch when the host pipe disappears.
        # No request may publish a new engine while the listener winds down.
        with self.lock:
            self.closing = True

    def shutdown(self):
        with self.lifecycle:
            return self.start_drain()


def expert_log_summary(server, key):
    # Only while showing the log. Read beyond the normal short tail to include
    # startup, but bound work even when a server has logged for days.
    def read(path):
        if path.is_symlink():
            return ""
        text = tail(path, 256 * 1024)
        return text.replace(key, "[redacted]") if key else text

    return processes.expert_streaming(read(server), lambda rank: read(server.with_name(f"server.rank{rank}.log")))


def tail(path, limit=LOG_TAIL_LIMIT):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read(limit).decode("utf-8", "replace").strip()
    except OSError:
        return ""


class Server(ThreadingHTTPServer):
    # Keep read-only network handlers out of the managed shutdown barrier.
    daemon_threads = True

    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port, dashboard=None):
        self.api_token = secrets.token_hex(32)
        self.drain_failed = False
        super().__init__((LOOPBACK, port), Handler)
        self.dashboard = dashboard


def desktop_report(line):
    if line == "DRAIN_FAILED":
        print(line, file=sys.stderr, flush=True)
    print(line, flush=True)


def desktop_control(server, commands, report):
    try:
        try:
            if desktop_commands(server.dashboard, commands, report):
                return
        except OSError:
            # A disconnected host can break either pipe before stdin returns EOF.
            pass
        # No host remains to retry. Always release the listener and companion.log,
        # even when the cooperative drain fails or the event pipe is already gone.
        server.dashboard.disconnect()
        if not server.dashboard.shutdown():
            server.drain_failed = True
            try:
                report("DRAIN_FAILED")
            except OSError:
                pass
    finally:
        server.shutdown()


def desktop_commands(dashboard, commands, report):
    for line in commands:
        command = line.strip()
        if match := re.fullmatch(r"TRAY_RESULT ([0-9a-f]{16}) ([01])", command):
            dashboard.report_tray(match[1], match[2] == "1")
        elif command == "QUIT" and dashboard.download_pending():
            report("CONFIRM_DOWNLOAD_CANCEL")
        elif command in ("QUIT", "QUIT_CANCEL_DOWNLOAD"):
            if dashboard.shutdown():
                return True
            dashboard.resume_after_failed_close()
            report("BENCHMARK_RUNNING" if dashboard.benchmarks.local_running() else "DRAIN_FAILED")
    return False


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *_args):
        pass

    def respond(self, status, payload, content_type="application/json", attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if status == 403 and getattr(self, "_session_denied", False):
            self.send_header("X-Brilliance-Session", "required")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.send_header("Content-Length", str(os.fstat(payload.fileno()).st_size))
        elif payload is not None:
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if attachment:
            shutil.copyfileobj(payload, self.wfile, 64 * 1024)
        elif payload:
            self.wfile.write(payload)

    def json(self, status, value):
        self.respond(status, json.dumps(value, ensure_ascii=True).encode("utf-8"))

    def allowed(self, api):
        host = f"{LOOPBACK}:{self.server.server_port}"
        origin = self.headers.get("Origin")
        if api:
            fields = self.headers.get_all("Authorization", [])
            if (len(fields) != 1 or not fields[0].isascii() or
                    not hmac.compare_digest(fields[0], "Bearer " + self.server.api_token)):
                return False
        return (self.headers.get_all("Host") == [host] and
                all(len(self.headers.get_all(name, [])) <= 1 for name in
                    ("Origin", "Sec-Fetch-Site", "X-Brilliance-Dashboard")) and
                (origin is None or origin == f"http://{host}") and
                self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none") and
                (not api or self.headers.get("X-Brilliance-Dashboard") == "1"))

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        try:
            self._session_denied = not self.allowed(self.path not in ASSETS)
            if self._session_denied:
                self.json(403, {"error": "Open the dashboard on its local address."})
                return
            self.route()
        except (ValueError, TypeError, RecursionError) as error:
            self.json(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        except OSError:
            self.json(500, {"error": "Local operation failed."})

    def route(self):
        path = urlsplit(self.path)
        app = self.server.dashboard
        if self.command == "GET":
            if self.path in ASSETS:
                name, media = ASSETS[self.path]
                self.respond(200, (HERE / name).read_bytes(), f"{media}; charset=utf-8")
                return
            if path.path == "/api/catalog":
                self.json(200, app.catalog_view())
                return
            if path.path == "/api/scan-roots":
                # Scoped for the Scan folders dialog: known roots only, no adapter or catalog probe.
                self.json(200, {"roots": [str(root) for root in app.catalog.roots()]})
                return
            if path.path == "/api/verified-models":
                self.json(200, verified_models.catalog(app.engine_root))
                return
            if path.path == "/api/model-scan":
                self.json(200, app.model_scan.snapshot())
                return
            if path.path == "/api/browse":
                self.json(200, browse(parse_qs(path.query).get("folder", [""])[0]))
                return
            if path.path == "/api/model-file":
                query = parse_qs(path.query, keep_blank_values=True)
                file = model_file(query.get("path", [""])[0])
                result = {"path": str(file), "bytes": file.stat().st_size}
                if "preset" in query:
                    if not app.scanned_file(file):
                        raise ValueError("This file is no longer in Models → Installed. Scan again.")
                    # Only the file and the profile text are used here: no wait for the machine reading.
                    _, source, info = app.profile_details(query["preset"][0], app.catalog.read_budget()[0])
                    check_local_preset(file, info["entries"][0]["detected"])
                if "plugins_for" in query:
                    name = query["plugins_for"][0]
                    if "preset" not in query or name != query["preset"][0]:
                        _, source, info = app.profile_details(name, app.catalog.read_budget()[0])
                        check_local_preset(file, info["entries"][0]["detected"])
                    result["plugins"] = (model_plugins.describe(file, source, app.engine_root)
                                          if app.engine_root else {})
                self.json(200, result)
                return
            if path.path == "/api/working-folder":
                folder = working_folder(parse_qs(path.query).get("path", [""])[0])
                self.json(200, {"path": str(folder) if folder else ""})
                return
            if path.path == "/api/engine/selection":
                self.json(200, {"engine": app.engine_status(), "restart_required": True})
                return
            if path.path == "/api/status":
                self.json(200, app.status(include_log=self.headers.get("X-Brilliance-Log") != "omit"))
                return
            if path.path == "/api/preferences":
                install = portable_root(WIN)
                instructions = install / WELCOME_DOCUMENTS["/api/guide/agent"][0]
                if not instructions.is_file():
                    instructions = welcome_document("/api/guide/agent")
                saved = app.data.read()
                self.json(200, {**saved, "desktop": app.desktop, "install_path": str(install),
                                "agent_instructions": str(instructions),
                                "keep_running": (app.data.folder / "tray-enabled").is_file()})
                return
            if path.path in WELCOME_DOCUMENTS:
                self.respond(200, welcome_document(path.path).read_bytes(), "text/plain; charset=utf-8")
                return
            if path.path == "/api/benchmarks":
                self.json(200, app.benchmarks.listing())
                return
            if path.path == "/api/benchmarks/result":
                run_id = parse_qs(path.query).get("id", [""])[0]
                self.json(200, app.benchmarks.result(run_id))
                return
            if path.path == "/api/benchmarks/file":
                args = parse_qs(path.query)
                filename = args.get("name", [""])[0]
                if filename not in ("results.json", "results.html"):
                    raise ValueError("Choose a BetterBench report file.")
                folder = app.benchmarks.directory(args.get("id", [""])[0])
                file = folder / filename
                if (not app.benchmarks.snapshot(folder)["has_result"] or
                        file.resolve() != folder.resolve() / filename or not file.is_file()):
                    raise ValueError("The BetterBench report is unavailable.")
                with file.open("rb") as stream:
                    self.respond(200, stream, "application/octet-stream", filename)
                return
            if path.path == "/api/chat":
                self.json(200, app.chat.snapshot())
                return
        elif path.path in ("/api/chat/send", "/api/chat/stop", "/api/chat/reset"):
            if path.path == "/api/chat/send":
                try:
                    app.send_chat(self.read_body(MAX_PROMPT_BODY))
                except PermissionError as error:
                    self.json(403, {"error": str(error)})
                    return
            else:
                self.read_body()
                app.stop_chat(reset=path.path == "/api/chat/reset")
            self.json(200, app.chat.snapshot())
            return
        elif path.path in ("/api/model-scan/start", "/api/model-scan/cancel", "/api/model-scan/settings"):
            body = self.read_body()
            if path.path.endswith("/start"):
                app.model_scan.start(body.get("scope"))
            elif path.path.endswith("/cancel"):
                app.model_scan.cancel()
            else:
                app.model_scan.configure(body.get("folders"), body.get("exclude"), body.get("scope"))
            self.json(202, app.model_scan.snapshot())
            return
        elif path.path in ("/api/benchmarks/start", "/api/benchmarks/cancel"):
            body = self.read_body()
            if path.path.endswith("/start"):
                self.json(202, app.queue_benchmark(body))
            else:
                app.benchmarks.cancel(body.get("id"))
                self.json(202, {"ok": True})
            return
        elif path.path == "/api/model-memory-estimate":
            self.json(*estimate_reply(app, self.read_body()))
            return
        elif path.path == "/api/model-memory-snapshot":
            self.json(200, app.memory_snapshot(self.read_body()))
            return
        elif path.path == "/api/engine/selection":
            body = self.read_body()
            if "root" not in body or set(body) - {"root"}:
                raise ValueError("Provide the engine installation folder, or an empty string to clear it.")
            saved = desktop_engine.write_selection(app.user, body.get("root"))
            self.json(200, {"selection": saved, "engine": app.engine_status(), "restart_required": True})
            return
        elif path.path == "/api/preferences/tray":
            enabled = self.read_body().get("enabled")
            if not app.desktop or type(enabled) is not bool:
                raise ValueError("Choose whether Brilliance Desktop stays in the notification area.")
            try:
                actual = app.set_tray(enabled)
            except TimeoutError:
                self.json(503, {"error": "Brilliance Desktop did not confirm the notification-area setting."})
                return
            self.json(200, {"keep_running": actual})
            return
        elif path.path in ("/api/preferences/view", "/api/preferences/workspace", "/api/preferences/welcome",
                          "/api/preferences/theme"):
            body = self.read_body()
            if path.path.endswith("/welcome"):
                app.data.set_welcome_hidden(body.get("hidden"))
            elif path.path.endswith("/view"):
                app.data.view(body.get("view"), body.get("client"), body.get("sequence"))
            elif path.path.endswith("/theme"):
                app.data.theme(body.get("theme"))
                if app.desktop:
                    desktop_report("THEME " + body["theme"])
            else:
                app.data.remember("workspaces", upi_chat.workspace_preference(body.get("path")))
            self.json(200, app.data.read())
            return
        elif path.path in ("/api/launch", "/api/switch-check", "/api/stop", "/api/live-monitor",
                          "/api/download-review", "/api/download-cancel"):
            body = self.read_body()
            if (path.path == "/api/download-review" or
                    (path.path == "/api/launch" and body.get("confirmation") is not None)):
                if not body.get("verified_id"):
                    raise ValueError("Choose a verified model before reviewing a download.")
            if path.path == "/api/download-review":
                self.json(200, app.review_download(app.launch_options(body), body.get("download_dir"), resolve_sizes=True))
                return
            if path.path == "/api/live-monitor":
                self.json(200, app.live_monitor(body))
                return
            if path.path == "/api/launch":
                app.start(body)
            elif path.path == "/api/switch-check":
                app.check_switch(body)
            elif path.path == "/api/stop":
                generation = app.stop(body.get("expected_generation"), switching=body.get("switching") is True)
                self.json(202, {"ok": True, "generation": generation})
                return
            elif path.path == "/api/download-cancel":
                app.cancel_download()
            self.json(202, {"ok": True})
            return
        self.json(404, {"error": "Page not found."})

    def read_body(self, limit=MAX_BODY):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected a JSON request.")
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > limit:
            raise ValueError(f"Request size must be between 1 and {limit:,} bytes.")
        body = json.loads(self.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        return body

def port(value):
    return integer(int(value), "Port", 65535)


def browser_pairing(show, read_key):
    """Only the launching Windows console can redisplay the private dialog."""
    show()
    while True:
        try:
            key = read_key()
        except (OSError, EOFError):
            return
        if not key:
            return
        if key == "\r":
            show()


def read_session_pipe(stream, timeout=10):
    """Consume exactly one bounded frame. Leave later desktop commands untouched."""
    fd = stream.fileno()
    if not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("Expected startup pipe")
    end = time.monotonic() + timeout
    data = bytearray()
    if os.name == "nt":
        import msvcrt
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
        available = ctypes.c_ulong()
    else:
        import select
    while len(data) < 71 and time.monotonic() < end:
        if os.name == "nt":
            if not ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None):
                break
            if not available.value:
                time.sleep(0.02)
                continue
        elif not select.select([fd], [], [], max(0, end - time.monotonic()))[0]:
            break
        byte = os.read(fd, 1)
        if not byte:
            break
        data.extend(byte)
        if byte == b"\n":
            break
    match = re.fullmatch(rb"AUTH ([0-9a-f]{64})\r?\n", data)
    if not match:
        raise ValueError("Invalid startup frame")
    return match[1].decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="dashboard port (default: 8338, or 0 in desktop mode)")
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--user-dir", type=Path, help=argparse.SUPPRESS)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--engine-port", type=port, default=18338, help="loopback port for the engine the dashboard starts")
    engines.add_argument("--observe", type=port, help="attach to a server already running on this local port")
    parser.add_argument("--exe", type=Path, help="path to the engine (radiance.exe)")
    parser.add_argument("--upi", type=Path, help="path to the local upi.exe")
    parser.add_argument("--open", action="store_true", help="open the dashboard in your default browser")
    parser.add_argument("--model-dir", action="append", default=[], help="add a folder to model detection")
    parser.add_argument("--state-dir", type=Path, help="folder for temporary profiles and logs")
    options = parser.parse_args()
    if options.port is None:
        options.port = 0 if options.desktop else 8338
    if not (0 if options.desktop else 1) <= options.port <= 65535:
        parser.error("Dashboard port must be between 1 and 65535 (desktop mode also accepts 0).")
    options.user_dir = (options.user_dir or user_dir(WIN)).resolve()
    checkout = (WIN.parent / ".git").exists()
    default_state = (WIN.parent / "artifacts" / "brilliance-dashboard" if checkout and not options.desktop
                     else options.user_dir / "dashboard")
    options.state_dir = (options.state_dir or default_state).resolve()
    if options.port == (options.observe or options.engine_port):
        parser.error("Dashboard and engine ports must differ.")
    if options.exe:
        options.exe = options.exe.resolve(strict=True)
    if options.observe is None and os.name != "nt":
        parser.error("Managed model launch requires Windows. Use --observe for an existing server.")
    with Server(options.port) as server:
        options.port = server.server_port
        if options.desktop or not sys.stdin.isatty():
            # Inherited anonymous pipe only. No command-line, URL or file credential.
            try:
                server.api_token = read_session_pipe(sys.stdin)
            except (OSError, ValueError, AttributeError):
                parser.error("Missing private dashboard startup handshake.")
        else:
            # Standalone interactive Windows launch. Never send this through stdout/stderr.
            if os.name != "nt":
                parser.error("Use the private dashboard startup pipe.")
            def show_session():
                ctypes.windll.user32.MessageBoxW(
                    None, "Enter this session key only at http://127.0.0.1:"
                    + str(options.port) + "/\n\n" + server.api_token,
                    "Brilliance Dashboard session", 0x00040000)
            import msvcrt
            print("Press Enter here to show the Dashboard session dialog again.", flush=True)
            threading.Thread(target=browser_pairing, args=(show_session, msvcrt.getwch), daemon=True).start()
        server.dashboard = dashboard = Dashboard(options)
        dashboard.catalog.read_budget()   # the machine reading starts now, outside any request
        try:
            dashboard.data.read()
        except (ValueError, OSError) as error:
            print(f"Dashboard user data: {error}", file=sys.stderr, flush=True)
        url = f"http://{LOOPBACK}:{options.port}/"
        if options.desktop:
            print(f"Brilliance Dashboard listening on {url}", file=sys.stderr, flush=True)
            desktop_report(f"READY {options.port}")
            threading.Thread(target=desktop_control, args=(server, sys.stdin, desktop_report), daemon=True).start()
        else:
            print(f"Brilliance Dashboard is ready at {url}", flush=True)
            if options.open:
                webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0 if dashboard.shutdown() else 1
    return int(server.drain_failed)


if __name__ == "__main__":
    sys.exit(main())
