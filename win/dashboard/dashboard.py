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

from attachments import GooseError, media_urls
from benchmarks import Benchmarks
import repo_aliases
from catalog import canonical_profile, canonical_profile_map
from catalog import (WAIT_FOR_BUDGET, Catalog, Profile, browse, companion_plan, download_info, local_path,
                     machine_snapshot, safe_size, utc_stamp, windows_adapters)
from discover import Discovery, best_profile, family, profile_fit, scale, shipped_plugins
from load_failures import COMMIT_PLAN, ENGINE_ERROR, explain as explain_failure, pool_refusal
from goose_chat import GooseChat, goose_command
from goose_composer import register_composer
from goose_context import register as register_goose_context
from goose_models import LOCAL_PROVIDER, PROVIDER_COMPLETIONS, PROVIDER_ROOT, ModelRoutes, Selection, validate_transition
from goose_tools import register as register_goose_tools
from goose_conversation import register as register_goose_conversation
from goose_extensions import AGENT_MODE, CHAT_MODE
from goose_recipes import register_recipes
from goose_recipe_runs import register_recipe_runs
from goose_schedules import register_schedules
from goose_runtime_contract import EngineReadiness, SchedulerPaths, SchedulerRuntime
from goose_scheduler_relay import SCHEDULER_RADIANCE_PATH, SchedulerRadianceRelay
from goose_scheduler_runtime import GooseSchedulerRuntime
from history import History
from goose_history import register as register_chat_history
import model_plugins
from model_scan import ModelScan, header_stream
from updates import Updates
from user_data import UserData, atomic_bytes, disk_lock, load_json, store_json


HERE = Path(__file__).resolve().parent
WIN = HERE.parent
NATIVE_PROFILE = "native-local"
LOOPBACK = "127.0.0.1"
KEY_NAME = "BRILLIANCE_DASHBOARD_ENGINE_KEY"
ASSETS = {"/": ("index.html", "text/html"), "/dashboard.css": ("dashboard.css", "text/css"),
          "/dashboard.js": ("dashboard.js", "text/javascript"),
          "/goose.js": ("goose.js", "text/javascript"), "/updates.js": ("updates.js", "text/javascript"),
          "/benchmarks.js": ("benchmarks.js", "text/javascript"), "/markdown.js": ("markdown.js", "text/javascript"),
          "/discover.js": ("discover.js", "text/javascript"), "/discover.css": ("discover.css", "text/css"),
          "/glossary.js": ("glossary.js", "text/javascript")}
MAX_BODY = 1024 * 1024
MAX_PROMPT_BODY = 7 * MAX_BODY
# After stop-server.ps1's own wait (120 s) the engine may still be draining: the app keeps waiting, with no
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
    "/api/guide/preview": ("docs/PREVIEW.md", "PREVIEW.md"),
    "/api/guide/memory": ("docs/MEMORY.md", "MEMORY.md"),
    "/api/guide/reference": ("docs/REFERENCE.md", "../REFERENCE.md"),
    "/api/guide/service": ("docs/SERVICE.md", "SERVICE.md"),
    "/api/guide/support-uploads": ("docs/SUPPORT-UPLOADS.md", "SUPPORT-UPLOADS.md"),
    "/api/guide/terms-of-use": ("docs/TERMS-OF-USE.md", "TERMS-OF-USE.md"),
}


def welcome_document(route):
    packaged, source = WELCOME_DOCUMENTS[route]
    file = WIN / packaged
    return file if file.is_file() else WIN / source


def user_dir(win):
    if win.name in ("current", "current.old") and (win.parent / "versions").is_dir():
        return win.parent / "user"
    if win.parent.name == "versions" and (win / "MANIFEST.json").is_file():
        return win.parent.parent / "user"
    return win / "user"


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


def plugin_choice(body, path, source):
    plugin = body.get("plugin", "")
    if "plugin" in body and (not isinstance(plugin, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", plugin)):
        raise ValueError("Choose a valid plugin ID, auto or off.")
    if path is not None:
        model_plugins.validate(path, source, WIN, plugin)
    elif plugin not in ("", "auto", "off"):
        raise ValueError("Download the model before choosing a specific plugin.")
    return plugin


def check_engine_port(requested_port):
    with socket.socket() as probe:
        try:
            probe.bind((LOOPBACK, requested_port))
        except OSError as error:
            raise ValueError(f"Engine port {requested_port} is unavailable. "
                             "Choose another Engine port in Advanced, then try again.") from error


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
    launcher_error = re.search(r"(?m)^([^\r\n]+)\r?\nAt .+:\d+ char:\d+",
                               tail(run / "launcher.log"))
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

    serve.ps1 -Background writes it to the file BRILLIANCE_FIRST_START_STATE names, in the load's own new
    folder, just before the engine starts (win/libexec/settings.ps1, "the first start"). Whether a start is
    the first of this unpacked copy, the silence before the note and the note's wording are the launcher's;
    the companion only follows them. A file left by an earlier load is never read: each load has a new folder.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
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
    """Once a first start's model is ready, the launcher's marker names this copy, as serve.ps1 writes it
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


def client_api_key(user, source):
    """Resolve a user-managed reference without sending its value to the renderer."""
    if not source:
        try:
            settings = json.loads((user / "settings.json").read_text(encoding="utf-8-sig"))
            source = settings.get("api_key") if isinstance(settings, dict) else ""
        except FileNotFoundError:
            source = ""
        except (OSError, ValueError) as error:
            raise ValueError("Could not read user\\settings.json. Enter a key reference for this load.") from error
    if isinstance(source, str) and re.fullmatch(r"env:[A-Za-z_][A-Za-z0-9_]*", source):
        name = source[4:]
        key = "" if name.upper().startswith("BRILLIANCE_DASHBOARD_") else os.environ.get(name, "")
    elif isinstance(source, str) and source.startswith("file:"):
        try:
            path = local_path(source[5:], user)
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
            return "", ""
        report = json.loads(raw.decode("utf-8-sig"))
        if (not isinstance(report, dict) or type(report.get("pid")) is not int or report["pid"] != pid
                or type(report.get("generation")) is not int or report["generation"] != generation):
            return "", ""
        path, plugin = report.get("model_path"), report.get("plugin")
        if (not isinstance(path, str) or any(c in path for c in "\0\r\n") or
                not Path(path).is_absolute() or Path(path).suffix.lower() != ".rad"):
            return "", ""
        if not isinstance(plugin, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", plugin):
            return path, ""
        return path, plugin
    except (OSError, ValueError, RecursionError):
        return "", ""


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
        return self.kernel.WaitForSingleObject(self.handle, 0) == 258  # WAIT_TIMEOUT

    def close(self):
        self.kernel.CloseHandle(self.handle)


class DownloadRun:
    def __init__(self, folder, plan):
        self.plan = plan
        self.progress = folder / "download.json"
        self.gate = folder / "download-ready"
        self.cancelled = False

    def can_cancel(self):
        return not self.gate.exists()

    def cancel(self):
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


class CompletionMetrics:
    """Read only the usage and timings already sent by Radiance."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = bytearray()
        self.discarding = False
        self.latest = None

    def feed(self, chunk):
        if self.discarding and b"\n" in chunk:
            self.discarding = False
            chunk = chunk.split(b"\n", 1)[1]
        if self.discarding:
            return
        self.buffer.extend(chunk)
        if self.stream and b"\n" in self.buffer:
            lines = self.buffer.split(b"\n")
            self.buffer = lines.pop()
            for line in lines:
                if line.startswith(b"data:"):
                    self.read(line[5:])
        if len(self.buffer) > MAX_BODY:
            self.buffer.clear()
            self.discarding = True

    def read(self, body):
        if b'"usage"' not in body:
            return
        try:
            data = json.loads(body)
            usage = data.get("usage")
            if not isinstance(usage, dict):
                return
            timings = data.get("timings") or {}
            metrics = {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens"),
                       "decode": timings.get("predicted_per_second")}
            self.latest = {key: value for key, value in metrics.items()
                           if type(value) in (int, float) and 0 <= value < 1_000_000_000}
        except (UnicodeError, ValueError, AttributeError):
            pass


class Dashboard:
    def __init__(self, options):
        self.user = getattr(options, "user_dir", None) or user_dir(WIN)
        self.desktop = getattr(options, "desktop", False)
        packaged = WIN / "bin/radiance.exe"
        engine = options.exe or (packaged if packaged.is_file() else WIN.parent / "build-win/hip/bin/radiance.exe")
        self.catalog = Catalog(WIN, self.user, options.model_dir, desktop=self.desktop, exe=engine)
        self.root = options.state_dir
        self.exe = options.exe
        self.engine_port = options.observe or options.engine_port
        self.observe = options.observe is not None
        self.key = os.environ.get(KEY_NAME, "") if self.observe else ""
        self.api_enabled = False
        self.review_key = secrets.token_bytes(32)
        self.lock = threading.Lock()
        self.lifecycle = threading.Lock()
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
        # A stop: when it began, the engine the one Ctrl-Break went to, and whether stop-server.ps1 gave up
        # waiting (exit 3) while the engine still drains. A second Ctrl-Break would end the engine at once
        # (the default console handler), so none is ever sent to that engine.
        self.stop_started = None
        self.break_sent = None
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
        self.completed_download = None
        self.profile_model = ""
        self.profile_title = ""
        self.requested_buses = []
        self.launch_settings = None
        self.requested_limits = None
        self.logs = None
        self.closing = False
        self.generation = 0
        chat_data = self.user / "dashboard"
        self.data = UserData(chat_data)
        self.stores_file = chat_data / "download-stores.json"
        if self.desktop:
            try:
                saved = load_json(self.stores_file, {}).get("profiles")
                if isinstance(saved, dict):
                    self.catalog.stores = canonical_profile_map(saved)
            except (OSError, ValueError):
                pass
        self.model_scan = ModelScan(self.data, self.catalog.roots)
        self.discovery = Discovery(chat_data)
        self.catalog.model_scan = self.model_scan
        self.chat = GooseChat(goose_command(options.goose, WIN / "tools/goose"),
                              chat_data / "goose", f"http://{LOOPBACK}:{options.port}", History(chat_data))
        self.scheduler_paths = SchedulerPaths(chat_data / "goose" / "scheduler",
                                              chat_data / "goose" / "scheduler-workspace",
                                              chat_data / "goose" / "scheduler-owner.lock")
        self.scheduler: SchedulerRuntime | None = None
        self.scheduler_relay = None
        self.feature_routes = {}
        self.assets = ASSETS.copy()
        register_composer(self, lambda: working_folder(self.data.read()["workspaces"]["selected"]), MAX_PROMPT_BODY)
        register_goose_context(self)
        register_goose_tools(self)
        register_goose_conversation(self)
        register_recipes(self)
        register_chat_history(self)
        self.register_feature_asset("goose_settings_forms.js")
        self.register_feature_asset("goose_settings_forms.css")
        self.register_feature_route("GET", "/api/goose/extensions", self.chat_extensions)
        self.register_feature_route("POST", "/api/goose/extensions", self.chat_extensions)
        self.register_feature_route("GET", "/api/goose/custom-providers", self.custom_providers)

        self.model_routes = ModelRoutes(self)
        register_recipe_runs(self, working_folder)
        register_schedules(self)
        self.updates = Updates(self, WIN, getattr(options, "desktop", False))
        self.benchmarks = Benchmarks(self, WIN)

    def chat_extensions(self, query, body):
        if self.closing:
            raise ValueError("Brilliance is closing.")
        return self.chat.extension_action(body.get("session") if body else query.get("session", [None])[0],
                                          body or None)

    def custom_providers(self, query, _body):
        provider_id = query.get("id", [None])[0]
        template_id = query.get("template", [None])[0]
        providers = self.chat.settings.custom_providers
        with self.chat.settings.client() as acp:
            if provider_id is not None:
                return providers.public(acp, provider_id)
            if template_id is not None:
                return providers.template(acp, template_id)
            return {"templates": providers.catalog(acp)}

    def goose_workspace(self):
        with self.chat.lock:
            if self.chat.current:
                return self.chat.current.selected_workspace
        return working_folder(self.data.read()["workspaces"]["selected"])

    def update_goose_settings(self, body, workspace):
        action = body.get("action")
        if action == "mode":
            return self.chat.update_approval(body)
        with self.chat.lock:
            active = self.chat.current
            using_provider = (active and isinstance(body.get("id"), str) and active.provider == body["id"])
        if action == "custom-provider-remove" and using_provider:
            raise ValueError("Switch providers or close the current chat before removing this provider.")
        if action == "custom-provider-save" and using_provider:
            def save_and_refresh(session):
                self.chat.settings.update(body, workspace)
                session.refresh_provider_registry(force=True)
            self.chat.idle(save_and_refresh, chat_id=active.id)
        else:
            return self.chat.settings.update(body, workspace)

    def register_goose_runtime(self, runtime, *, on_demand=False):
        # Register during companion startup, before the HTTP loop is accepting work.
        if self.scheduler is not None or self.closing:
            raise ValueError("A recipe scheduler is already registered or Brilliance is closing.")
        self.scheduler = runtime
        if on_demand:
            runtime.prepare()
        else:
            runtime.start()

    def register_feature_route(self, method, path, handler, *, body_limit=MAX_BODY):
        """Register exact paths under the shared loopback request checks."""
        key = (method, path)
        if (method not in ("GET", "POST") or not re.fullmatch(r"/api/goose/[a-z][a-z0-9/-]{0,100}", path)
                or path in ("/api/goose/defaults", "/api/goose/settings") or key in self.feature_routes):
            raise ValueError("Invalid or duplicate Sandbox feature route.")
        self.feature_routes[key] = handler, body_limit

    def register_feature_asset(self, name):
        if not re.fullmatch(r"goose_[a-z][a-z0-9_]*\.(js|css)", name) or "/" + name in self.assets:
            raise ValueError("Invalid or duplicate Sandbox asset.")
        media = "text/javascript" if name.endswith(".js") else "text/css"
        self.assets["/" + name] = name, media

    def scheduler_engine_readiness(self, model):
        # A scheduler can only send inference to a resident model in this generation.
        with self.lock:
            self.refresh()
            generation, key, port = self.generation, self.key, self.engine_port
            running = not self.closing and (self.observe or self.process is not None) and self.stage != "stopping"
        cards = None
        if running:
            try:
                cards = self.model_cards(self.read_engine("/v1/models", key, port))
            except (ValueError, PermissionError):
                pass
        with self.lock:
            ready = generation == self.generation and not self.closing and model in self.chat_ids(cards)
            return EngineReadiness(self.generation, model, ready)

    def start_scheduler(self, port):
        disabled = None if self.desktop and not self.observe else "Schedules require the packaged Brilliance Desktop app."
        command = self.chat.command if disabled is None else None
        lean = Path(command[0]) if command and len(command) == 1 else None
        relay = self.scheduler_relay = SchedulerRadianceRelay(self, port) if lean else None
        runtime = GooseSchedulerRuntime(lean, self.scheduler_paths, relay=relay, disabled=disabled)
        self.register_feature_route("GET", "/api/goose/scheduler-runtime", lambda _query, _body: runtime.snapshot())
        self.register_goose_runtime(runtime, on_demand=True)

    def advance_engine_generation(self):
        self.generation += 1
        self.launch_settings = None
        self.requested_limits = None
        if self.scheduler_relay:
            self.scheduler_relay.invalidate()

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
        for folder in (WIN / "libexec/brilliance", WIN / "libexec"):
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
            raise ValueError("This is a pipeline profile. Start it with tools\\serve-pipe.ps1, not from Desktop.")
        if name == NATIVE_PROFILE and (info["entries"][0]["id"] != "local-model" or info["gpus"] != 1):
            raise ValueError("The local model profile is invalid.")
        return profile, source, info

    def launch_options(self, body):
        name = canonical_profile(body.get("profile"))
        profile, source, info = self.profile_details(name)
        if name == NATIVE_PROFILE and (body.get("discover") is not None or body.get("confirmation") is not None):
            raise ValueError("Choose a local .rad file. This profile cannot download a model.")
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
        if body.get("discover") is not None:
            drafting = self.community_source(body["discover"], name, profile, info)
        return name, profile, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source

    def catalog_view(self):
        """The catalog with each profile's fit hint, the same one Discover shows. It never waits on the
        machine reading: until that finishes, memory figures are host estimates and "memory_reading" says so."""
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
        by_file = {}
        for item in data["profiles"]:
            configured = item["entries"][0]["configured"].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if configured.endswith(".rad"):
                by_file.setdefault(configured, []).append(item)
        preferred = {name: best_profile(items, adapters, host_total) for name, items in by_file.items()}
        # Use the same hardware-aware suggestion for directly opened files as for scanned ones.
        data["preferred_profiles"] = {name: item["profile"] for name, item in preferred.items() if item}
        for name, items in by_file.items():
            chosen = preferred[name]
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
            chosen = preferred.get(model["name"].casefold())
            model["profile"] = chosen["profile"] if chosen else None
        # Reuse Discover's name hints without consulting the Hub or reading files during a scan.
        unmatched = [model for model in data["local_models"] if not model["profile"]]
        if unmatched:
            plugins = shipped_plugins(WIN)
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

    def discover_context(self):
        adapters = windows_adapters()
        with self.lock:
            self.adapters = adapters
        return self.catalog.list()["profiles"], shipped_plugins(WIN), adapters, (host_memory() or {}).get("total")

    def discover(self, force=False):
        """Discover's lists. The Hub is asked only here: when the section opens or Refresh is pressed."""
        if self.closing:
            raise ValueError("Brilliance is closing.")
        if self.data.read()["preferences"].get("discover_hidden") is True:
            return {"hidden": True}
        snapshot = self.discovery.snapshot(force=force)
        return {"hidden": False, **self.discovery.view(snapshot, *self.discover_context())}

    def community_source(self, choice, name, profile, info):
        """Swap a shipped profile's model download for a Discover row's community container.
        Only a row in Discover's cache, with this profile as its pairing, is accepted; drafting is off."""
        if (not isinstance(choice, dict) or choice.keys() != {"repo", "file"}
                or self.data.read()["preferences"].get("discover_hidden") is True):
            raise ValueError("Choose a model from Discover again.")
        row = self.discovery.community_row(choice["repo"], choice["file"], *self.discover_context())
        if row is None or row["action"]["profile"] != name or profile.source != "Built-in" or not info["downloads"]:
            raise ValueError("That Discover choice changed. Refresh Discover and choose the model again.")
        source = download_info("model", row["id"], row["sha"], row["file"])
        info["downloads"] = [source, *(d for d in info["downloads"] if d["kind"] in ("template", "sidecar", "adapter"))]
        info["generated_fetch"] = f"# brilliance-fetch: {row['id']} {row['sha']} {row['file']}"
        info["download_gib"] = None if row["bytes"] is None else round(row["bytes"] / 2**30, 2)
        info["entries"][0]["detected"] = None
        info["entries"][0]["detected_bytes"] = None
        info["community"] = {"repo": row["id"], "file": row["file"], "bytes": row["bytes"], "parts": row["parts"],
                             "profile": name, "title": info["title"]}
        return "off"

    def estimate_running(self):
        # The caller holds self.lock. A timed-out launcher can still own a HIP child.
        if self.lingering_estimate and self.lingering_estimate.poll() is not None:
            self.lingering_estimate = None
        return self.estimating or self.lingering_estimate is not None

    def scanned_file(self, path):
        return any(Path(item["path"]) == path for item in self.model_scan.catalog())

    def estimate(self, body):
        if not self.desktop or self.observe:
            raise ValueError("GPU memory estimates are available in managed Brilliance Desktop.")
        if body.keys() - {"profile", "model_path", "buses", "context", "parallel", "drafting", "generation", "plugin"}:
            raise ValueError("GPU memory estimates take only local model and GPU settings.")
        name, profile, source, info, buses, context, parallel, drafting, *_ = self.launch_options(body)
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
                raise ValueError("Use the detected file or choose a scanned model in My models to estimate GPU memory.")
            check_local_preset(path, entry["detected"])
        plugin = plugin_choice(body, path, source)
        if not buses or "," in buses:
            raise ValueError("Select one discrete PCI bus explicitly before estimating GPU memory.")
        bus = int(buses)
        generation = body.get("generation")
        with self.lock:
            self.refresh()
            if type(generation) is not int or generation != self.generation:
                raise ValueError("The engine generation changed. Estimate again for the current selection.")
            if self.process:
                raise ValueError("Stop the running model to estimate GPU memory.")
            if self.closing or self.stage not in ("idle", "failed") or self.estimate_running():
                raise ValueError("Wait for the current Desktop operation to finish before estimating.")
            if self.benchmarks.active():
                raise ValueError("Finish or cancel BetterBench before estimating GPU memory.")
            self.estimating = True
        try:
            return self.run_estimate(name, profile, source, path, bus, context, parallel, drafting, generation,
                                     scanned=scanned, plugin=plugin, defaults=entry["defaults"])
        finally:
            with self.lock:
                self.estimating = False

    def run_estimate(self, name, profile, source, path, bus, context, parallel, drafting, generation, *,
                     scanned=False, plugin="", defaults=None):
        adapters = windows_adapters()
        with self.lock:
            self.adapters = adapters
        match = [device for device in adapters if device["bus"] == bus]
        if len(match) != 1 or match[0]["integrated"]:
            raise ValueError("Select a detected discrete GPU with a unique PCI bus.")
        identity = file_identity(path)
        settings = self.user / "settings.json"
        settings_identity = file_identity(settings) if settings.is_file() else None
        run = self.root / secrets.token_hex(8)
        run.mkdir(parents=True)
        config = profile.path
        if context is not None or parallel is not None:
            config = run / profile.path.name
            config.write_text(profile.tuned(source, context, parallel), encoding="utf-8")
        args = ["-Profile", str(config), "-Model", str(path), "-Bus", str(bus), "-EstimateDir", str(run)]
        if plugin:
            args += ["-Plugin", plugin]
        if drafting == "off":
            args += ["-Draft", "off"]
        if self.exe:
            args += ["-Exe", str(self.exe)]
        with (run / "launcher.log").open("wb") as log:
            launcher = subprocess.Popen(self.serve_command(args), cwd=WIN,
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        env=self.serve_environment(name), creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                # Allow serve.ps1 its four minutes plus cooperative shutdown.
                returncode = launcher.wait(timeout=295)
            except subprocess.TimeoutExpired:
                with self.lock:
                    self.lingering_estimate = launcher
                raise ValueError("GPU memory estimation is still waiting for the driver to stop. "
                                 "Desktop will allow another GPU operation after it exits.") from None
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
        """Whether a machine reading must not start now (the caller holds self.lock): a model is running or
        loading, a stop or download is under way, an estimate (or its lingering launcher) runs, or BetterBench is
        active. Only the start of a reading is refused; nothing here gates Load or an estimate."""
        return (self.process is not None or self.stage not in ("idle", "failed") or self.estimate_running()
                or self.benchmarks.active())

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
                    if self.reading_blocked():
                        return {"generation": generation, "snapshot": None}
                    flight = self.reading = (generation, Future())
            if owner:
                snapshot = None
                try:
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
        if self.closing:
            raise ValueError("Brilliance is closing.")
        name, _, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source = options
        if not info["downloads"] or not self.catalog.download_root:
            raise ValueError("This profile has no available automatic download.")
        if folder is not None and (not isinstance(folder, str) or not folder.strip()):
            raise ValueError("Enter an absolute local download folder.")
        path = local_path(folder.strip()) if folder is not None else local_path(self.catalog.store_for(name), WIN)
        existing = next((parent for parent in (path, *path.parents) if parent.exists()), None)
        if existing is None or not existing.is_dir():
            raise ValueError("Choose a folder on an available local drive.")
        free = shutil.disk_usage(existing).free
        destination = str(path)
        entry = info["entries"][0]
        model = model_file(entry["detected"]) if entry["detected"] and not info.get("community") else None
        primary = next(d for d in info["downloads"] if d["kind"] == "model")
        # A new model can already have a template or a sidecar beside its eventual path.
        # A new download goes to the current name's folder of a renamed repository (repo_aliases).
        model_folder = model.parent if model else path / repo_aliases.canonical(primary["repo"]) / Path(primary["file"] or "").parent
        missing, resolved = companion_plan(source, info["downloads"], model_folder, path, WIN, drafting)
        files = missing if model else [primary, *missing]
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
        proof = json.dumps([name, source, entry["id"], info["generated_fetch"], plan, identities, buses, context,
                            parallel, drafting, requested_port, api_enabled, api_source])
        review = {"destination": destination, "free_bytes": free, "files": files,
                  "companions_only": bool(model and missing),
                  "model_gib": None if model else info["download_gib"], "community": info.get("community"),
                  # The desktop default (user/models) is inside the portable folder: deleting it deletes the models.
                  "inside_package": inside_folder(path, portable_root(WIN)),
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
        fetcher = next((p for p in (WIN / "libexec/brilliance/hfget.ps1", WIN / "libexec/hfget.ps1")
                        if p.is_file()), None)
        known = {}
        files = []
        deadline = time.monotonic() + 15
        for source in sources:
            sizes = {}
            repo, revision = source["repo"], source["revision"]
            remaining = deadline - time.monotonic()
            if fetcher and os.name == "nt" and remaining > 0:
                args = [repo, str(destination / repo_aliases.canonical(repo)), revision]
                if source["file"]:
                    args.append(source["file"])
                try:
                    run = subprocess.run(self.powershell(fetcher, [*args, "-PlanJson"]), cwd=WIN,
                                         stdin=subprocess.DEVNULL, capture_output=True,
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
        with self.lock:
            self.refresh()
            if (self.closing or not self.process or self.stage == "stopping"
                    or body.get("expected_generation") != self.generation):
                raise ValueError("The running server changed. Review it before switching.")
            current_port = self.engine_port
        name, profile, source, info, buses, context, parallel, drafting, port, api, reference = self.launch_options(body)
        if info.get("community"):
            raise ValueError("Stop the running model to download and load a Discover model.")
        raw = body.get("model_path", "")
        if not isinstance(raw, str) or len(raw) > 1024 or body.get("confirmation") is not None:
            raise ValueError("Choose a local model file before switching.")
        path = model_file(raw.strip() or info["entries"][0]["detected"] or "")
        check_local_preset(path, info["entries"][0]["detected"])
        plugin = plugin_choice(body, path, source)
        if api:
            client_api_key(self.user, reference)
        if port != current_port:
            check_engine_port(port)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            config = profile.path
            if context is not None or parallel is not None:
                config = Path(scratch) / profile.path.name
                config.write_text(profile.tuned(source, context, parallel), encoding="utf-8")
            args = ["-Profile", str(config), "-Model", str(path), "-Check", "-SwitchCheck", "-NoPrompt",
                    "-Listen", LOOPBACK, "-Port", str(port), "-ApiKey", "off"]
            if buses:
                args += ["-Bus", buses]
            if plugin:
                args += ["-Plugin", plugin]
            if drafting == "off":
                args += ["-Draft", "off"]
            if self.exe:
                args += ["-Exe", str(self.exe)]
            try:
                checked = subprocess.run(self.serve_command(args), cwd=WIN,
                                         stdin=subprocess.DEVNULL, capture_output=True, timeout=25,
                                         env=self.serve_environment(name), creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.TimeoutExpired as error:
                raise ValueError("The replacement profile check timed out.") from error
        if re.search(rb"^serve: WARNING: .* is missing:", checked.stdout, re.M):
            raise ValueError("The replacement profile is missing a drafter, sidecar, template or adapter file. "
                             "Restore the file or turn off drafting for a missing drafter.")
        if checked.returncode:
            raise ValueError("The replacement profile failed validation. Check the selected GPUs and saved PCI "
                             "buses, or run serve.ps1 -Check -SwitchCheck with the same options.")
        memory = host_memory()
        if not memory:
            raise ValueError("Available host RAM could not be checked.")
        required = profile.switch_host_bytes(source)
        if memory["available"] < required:
            raise ValueError(f"The replacement needs an estimated {required / 2**30:.1f} GiB of host RAM "
                             f"including headroom; {memory['available'] / 2**30:.1f} GiB is available. "
                             "Free memory or stop the current model first.")

    def start(self, body, benchmark_options=None):
        if self.observe:
            raise ValueError("This dashboard is connected to an independently managed server.")
        options = benchmark_options if benchmark_options is not None else self.launch_options(body)
        name, profile, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source = options
        entry = info["entries"][0]
        path = body.get("model_path", "")
        if not isinstance(path, str) or len(path) > 1024:
            raise ValueError("Enter a local .rad model path.")
        path = path.strip()
        confirmation = body.get("confirmation")
        fetch = confirmation is not None
        if info.get("community") and not fetch:
            raise ValueError("Review the download of this Discover model first.")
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
        plugin = plugin_choice(body, path or None, source)
        engine_key = client_api_key(self.user, api_source) if api_enabled else secrets.token_urlsafe(32)
        with self.lock:
            self.refresh()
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
            config = profile.path
            if context is not None or parallel is not None or fetch or benchmark_options is not None:
                config = run / profile.path.name
                text = profile.tuned(source, context, parallel)
                if generated_fetch:
                    text = re.sub(r"^[ \t]*#[ \t]*brilliance-fetch[ \t]*:.*\n", "", text, flags=re.M)
                    text = generated_fetch + "\n" + text
                config.write_text(text, encoding="utf-8")
            launcher_log, engine_log = run / "launcher.log", run / "server.log"
            args = ["-Profile", str(config), "-Listen", LOOPBACK, "-Port", str(requested_port),
                    "-ApiKey", f"env:{KEY_NAME}", "-Background", "-NoPrompt", "-Log", str(engine_log)]
            if fetch:
                args += ["-Fetch", "-ModelDir", str(destination)]
            if path:
                args += ["-Model", str(path)]
            if plugin:
                args += ["-Plugin", plugin]
            if buses:
                args += ["-Bus", buses]
            if drafting == "off":
                args += ["-Draft", "off"]
            if self.exe:
                args += ["-Exe", str(self.exe)]
            if benchmark_options is None:
                # The detected file needn't be remembered: it is found again. A chosen file is.
                chosen = str(path) if path and not fetch and (not entry["detected"]
                                                              or model_file(entry["detected"]) != path) else ""
                self.data.remember_load({"profile": name, "path": chosen},
                                        {"buses": buses, "context": context, "parallel": parallel,
                                         "drafting": drafting if not info.get("community") else "default"})
            self.profile_name = name
            self.loaded_model_path = self.loaded_plugin = ""
            self.profile_model = entry["id"]
            self.profile_title = info["title"]
            self.requested_buses = list(map(int, buses.split(","))) if buses else []
            self.engine_port = requested_port
            self.logs = (launcher_log, engine_log)
            self.advance_engine_generation()
            self.requested_limits = requested_limits(entry["defaults"], context, parallel)
            # Keep the accepted inputs separate from live, possibly reduced capacity.
            # Key references and credentials never travel in the status response.
            self.launch_settings = {"buses": buses, "context": context, "parallel": parallel,
                                    "drafting": drafting, "engine_port": requested_port,
                                    "api": api_enabled, "custom_key": bool(api_enabled and api_source)}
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
        with self.lock:
            self.refresh()
            if self.observe:
                raise ValueError("BetterBench runs only when Brilliance manages the model (not in observe mode).")
            if self.closing or self.process or self.stage in ("launching", "downloading", "stopping"):
                raise ValueError("Stop the running model before running BetterBench.")
            if self.estimate_running():
                raise ValueError("Wait for the GPU memory estimate to finish before running BetterBench.")
            return self.benchmarks.enqueue(body)

    def powershell(self, script, args):
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        return [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(script), *args]

    def serve_command(self, args):
        return self.powershell(WIN / "serve.ps1", args)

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
            env["PSModuleAnalysisCachePath"] = str(cache / "powershell-module-analysis")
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

    def serve_environment(self, name=None):
        # These belong to one launch. An estimate never needs the local engine
        # key or a previous launch's download gates or first-start destination.
        env = self.child_environment()
        for key in (KEY_NAME, "BRILLIANCE_FETCH_STATE", "BRILLIANCE_FETCH_GATE", "BRILLIANCE_FIRST_START_STATE"):
            env.pop(key, None)
        env.pop("BRILLIANCE_DESKTOP_FETCH_PLAN", None)
        if self.desktop:
            env["BRILLIANCE_HF_CACHE"] = str(local_path(self.catalog.store_for(name), WIN))
            env["BRILLIANCE_DESKTOP_FETCH_PLAN"] = "offline"
        return env

    def launch(self, args, log, download=None, first_start=None, generation=None):
        try:
            with self.lock:
                profile_name, key = self.profile_name, self.key
            env = self.serve_environment(profile_name)
            env[KEY_NAME] = key
            if first_start:
                # serve.ps1 writes this start's first-start decision here (first_start_state reads it).
                env["BRILLIANCE_FIRST_START_STATE"] = str(first_start)
            if download:
                env.update(BRILLIANCE_FETCH_STATE=str(download.progress), BRILLIANCE_FETCH_GATE=str(download.gate),
                           BRILLIANCE_HF_CACHE=download.plan["destination"],
                           BRILLIANCE_DESKTOP_FETCH_PLAN=json.dumps(download.plan))
            with log.open("wb") as stream:
                launched = subprocess.run(self.serve_command(args), cwd=WIN,
                                          stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                          env=env,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
            if download and launched.returncode == 130:
                with self.lock:
                    if download.cancelled:
                        self.stage = "idle"
                        self.message = "Download cancelled. Start another download review to resume the partial files."
                        return
            pid = next((line.strip() for line in reversed(tail(log).splitlines())
                        if re.fullmatch(r"[0-9]+", line.strip())), None)
            if launched.returncode or pid is None:
                raise OSError("The launcher did not report a running server. See the startup log.")
            process = EngineProcess(int(pid))
            warning = ""
            if download:
                try:
                    self.remember_store(profile_name, download.plan["destination"])
                except (OSError, ValueError):
                    warning = " Could not save the download folder for the next launch."
            identity = launch_identity(log, process.pid, generation)
            with self.lock:
                self.process = process
                if self.generation == generation:
                    if download:
                        self.begin_engine_load()
                        self.completed_download = generation
                    self.loaded_model_path, self.loaded_plugin = identity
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
            return bool(self.download and self.download.can_cancel())

    def cancel_download(self):
        with self.lock:
            if not self.download or not self.download.cancel():
                raise ValueError("There is no download to cancel. If a model is starting, use Stop model once it starts.")
            self.message = "Cancelling the download. Partial files will be kept."

    def invalidate_local_chat(self):
        with self.chat.lock:
            if self.chat.current and self.chat.current.local:
                self.chat.current.invalidate_engine()

    def stop(self, expected_generation=None):
        with self.lock:
            if self.closing:
                raise ValueError("Brilliance is closing.")
            self.refresh()
            if expected_generation is not None and expected_generation != self.generation:
                raise ValueError("The running server changed. Review it before stopping.")
            if not self.process or self.stage == "stopping":
                raise ValueError("There is no running dashboard-managed model to stop.")
            self.stage = "stopping"
            self.stop_started = time.monotonic()
            self.stop_waiting = False
            self.advance_engine_generation()
            self.invalidate_local_chat()
            self.message = "Stopping the model after active requests finish."
            self.worker = threading.Thread(target=self.drain, args=(self.process,))
            self.worker.start()
            return self.generation

    def live_monitor(self, body):
        if body.get("action") not in ("open", "copy-key"):
            raise ValueError("Choose a live monitor action.")
        with self.lock:
            self.refresh()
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

    def drain(self, process, closing=False):
        """Stop the engine with one Ctrl-Break (stop-server.ps1) and wait for it to exit.

        stop-server.ps1 exits 3 when the engine is still running after its wait: the Ctrl-Break was sent
        and the engine is still draining. The stage then stays "stopping" and this keeps waiting, with no
        second Ctrl-Break (the default handler would end the engine in the middle of its teardown) and no
        force option. Stop can be retried only when no Ctrl-Break reached the engine. On close
        (`closing`), an engine that already had its Ctrl-Break gets another STOP_WAIT_S to exit, not a
        second Ctrl-Break.
        """
        error = ""
        if self.break_sent is not process:
            try:
                args = ["-ProcessId", str(process.pid)]
                if self.exe:
                    args += ["-Exe", str(self.exe)]
                result = subprocess.run(self.powershell(WIN / "tools/stop-server.ps1", args), cwd=WIN,
                                        stdin=subprocess.DEVNULL, capture_output=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                if result.returncode in (0, 3):
                    with self.lock:
                        self.break_sent = process
                if result.returncode:
                    if result.returncode != 3:
                        error = "The server did not stop. See the server log. You can retry Stop."
                    if self.logs:
                        with self.logs[0].open("ab") as log:
                            log.write(b"\n" + result.stdout + result.stderr)
            except OSError as exc:
                error = f"Could not stop the server: {exc}"
        elif closing:
            deadline = time.monotonic() + STOP_WAIT_S
            while process.running() and time.monotonic() < deadline:
                time.sleep(0.25)
        if self.break_sent is process and process.running() and not closing:
            with self.lock:
                if self.process is process:
                    self.stop_waiting = True
                    self.message = STILL_STOPPING
            while process.running() and not self.closing:
                time.sleep(STOP_POLL_S)
        with self.lock:
            if self.process is process:
                if process.running() and self.break_sent is process:
                    self.stage = "stopping"
                    self.stop_waiting = True
                    self.message = STILL_STOPPING
                elif process.running():
                    self.stage = "starting"
                    self.message = error or "The server is still stopping."
                else:
                    self.finish_stop(process)

    def finish_stop(self, process):
        process.close()
        self.process = None
        self.break_sent = None
        self.stop_waiting = False
        self.stop_started = None
        self.stage = "idle"
        self.message = "Model stopped."

    def refresh(self):
        # A stop whose waiting thread has ended (a close that gave up and was then resumed) finishes here.
        if (self.process and self.stage == "stopping" and self.break_sent is self.process
                and not (self.worker and self.worker.is_alive()) and not self.process.running()):
            self.finish_stop(self.process)
            return
        if self.process and self.stage != "stopping" and not self.process.running():
            self.process.close()
            self.process = None
            self.advance_engine_generation()
            self.invalidate_local_chat()
            self.stage = "failed"
            self.message = "The server exited. See the server log."

    def connection(self, timeout=2):
        return http.client.HTTPConnection(LOOPBACK, self.engine_port, timeout=timeout)

    @staticmethod
    def headers(key):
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
                raise ValueError(f"The server returned an invalid model list (HTTP {response.status}).")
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
        return [kind for kind in ("image", "video", "audio") if caps.get(kind) is True]

    def chat_session(self, model, workspace=None, saved=None, provider_selection=None, *, local_engine=None,
                     mode=CHAT_MODE, source=None):
        record = self.chat.saved(saved) if saved is not None else None
        choosing = bool(record and record.get("needs_provider") is True)
        if local_engine is not None:
            provider = LOCAL_PROVIDER
        elif record and not choosing:
            model, workspace = record["model"], record["workspace"]
            provider = LOCAL_PROVIDER if record.get("local", True) else record["provider"]
        else:
            defaults = self.chat.settings.provider_defaults() if self.chat.command else {
                "local": True, "provider": LOCAL_PROVIDER,
            }
            provider = defaults.get("provider")
            if not isinstance(provider, str) or not provider.strip() or defaults.get("local") is not (provider == LOCAL_PROVIDER):
                raise GooseError("Goose did not confirm the default provider. Review Goose settings.")
            requested = provider_selection if isinstance(provider_selection, dict) else {}
            if choosing:
                model = requested.get("model") if defaults["local"] else defaults["model"]
                if (not model or requested.get("local") is not defaults["local"]
                        or requested.get("provider") != provider or requested.get("model") != model):
                    raise GooseError("Choose and confirm a provider and model before continuing this imported chat.")
                workspace = None
            elif (requested.get("provider") != provider or requested.get("local") is not defaults["local"]
                  or requested.get("model") != model or (not defaults["local"] and defaults.get("model") != model)):
                raise GooseError("The default provider or model changed. Review Goose settings before sending.")
        if not isinstance(model, str) or not model or len(model) > 1024:
            raise ValueError("Choose a loaded model or configure a Goose provider and model.")
        folder = working_folder(workspace)
        selection = Selection(provider, model)
        relay = self.model_routes.relay()
        if local_engine is not None and relay.generation != local_engine:
            raise GooseError("The running model changed. Open the current model.")
        if record and not choosing and selection.local and model not in relay.models:
            media = ()
        else:
            media = self.model_routes.target(selection, relay)
        if choosing and record.get("locator"):
            validate_transition(record["messages"], selection, media, confirmed=True, old=selection)
        context = relay.capabilities(model).get("context") if selection.local else None
        with self.lock:
            self.refresh()
            if self.closing or (selection.local and relay.generation != self.generation):
                raise ValueError("The server or Brilliance Desktop changed. Try again.")
            first_send = not record and isinstance(provider_selection, dict) and provider_selection.get("if_empty") is True
            return self.chat.bind(model, relay.key if selection.local else "", context, folder, record,
                                  local=selection.local, provider=provider, vision="image" in media, media=media,
                                  engine_generation=relay.generation if selection.local else None, relay=relay,
                                  if_empty=local_engine is not None or first_send, mode=mode, source=source)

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
        if self.catalog.budget_retry_due():
            with self.lock:
                blocked = self.closing or self.reading_blocked()
            if not blocked:
                self.catalog.read_budget(retry=True)
        with self.lock:
            self.refresh()
            running = self.process is not None
            stage = self.stage
            generation, key, port = self.generation, self.key, self.engine_port
            profile_model = self.profile_model
            with self.chat.lock:
                bound = self.chat.current
        models = None
        engine_version = None
        info = None
        fleet = {}
        failure = ""
        failed_stage = ""
        if self.observe or (running and stage != "stopping"):
            try:
                models = self.read_engine("/v1/models", key, port)
            except PermissionError as error:
                failed_stage, failure = "unauthorized", str(error)
            except ValueError as error:
                failed_stage, failure = "unavailable", str(error)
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
        with self.lock:
            self.refresh()
            running = self.process is not None
            stage, message, profile, logs = self.stage, self.message, self.profile_name, self.logs
            api_enabled = self.api_enabled
            if generation != self.generation:
                key, models, fleet, engine_version, info = self.key, None, {}, None, None
                failed_stage, failure = "", ""
            model_cards = self.model_cards(models)
            ids = self.available_ids(model_cards)
            chat_ids = self.chat_ids(model_cards)
            if model_cards is not None and bound and bound.local and bound.model not in chat_ids:
                with self.chat.lock:
                    if self.chat.current is bound:
                        bound.invalidate_engine()
            download = self.download
            if download and not download.cancelled and not download.can_cancel():
                self.begin_engine_load()
            completed_download = self.completed_download
            estimating = self.estimate_running()
            generation, port = self.generation, self.engine_port
            profile_model, profile_title, requested_buses = self.profile_model, self.profile_title, self.requested_buses
            requested = None if self.observe else self.requested_limits
            launch_settings = None if self.observe else self.launch_settings
            loaded_model_path = self.loaded_model_path
            loaded_plugin = self.loaded_plugin
        ready = bool(ids)
        first_start, first_start_said = self.first_start_progress(logs, ready, generation)
        with self.lock:
            if ready and generation == self.generation:
                self.ready_generation = generation
            ever_ready = self.ready_generation == generation
            started = self.launch_started
            stop_started, stop_waiting = self.stop_started, self.stop_waiting
        if stage in ("starting", "observing"):
            if ready:
                stage = "ready"
                if message == "Waiting for the model to finish loading.":
                    message = ""
            elif failure and failed_stage == "unavailable" and running and stage == "starting" and not ever_ready:
                # The process is alive and hasn't opened its port yet: a normal part of a load, not an error.
                stage, message = "loading", "Starting the model. Chat opens when it is ready."
            elif failure:
                stage, message = failed_stage, failure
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
        client_api = {"base_url": f"http://{LOOPBACK}:{port}/v1", "model": ids[0]} if api_enabled and running and ready else None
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
                      "model_path": loaded_model_path, "plugin": loaded_plugin,
                      "requested_buses": requested_buses, "port": port, "limits": limits,
                      "launch_settings": launch_settings,
                      "devices": devices, "model_vram": footprint,
                      "chat_model": active_id if active_id in chat_ids else "",
                      "monitor": f"http://{LOOPBACK}:{port}/dashboard" if ready else "",
                      "monitor_key": ("configured" if self.observe or api_enabled else "temporary") if key else ""}
        return {"stage": stage, "message": message, "profile": profile, "client_api": client_api,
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
                "can_start": not self.closing and not self.observe and not running and not estimating and stage in ("idle", "failed"),
                "can_stop": running and stage != "stopping", "ready": ready, "engine_port": port,
                "models": ids, "chat_models": chat_ids,
                "attachment_models": {name: self.media_inputs(model_cards[name]) for name in ids},
                "memory": host_memory(), "cards": cards, "has_log": bool(recent), "log": recent if include_log else "",
                "memory_reading": self.catalog.budget_state(),
                "engine_version": engine_version if isinstance(engine_version, str) else None}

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
            record_first_start(state, self.user)
        return state, said

    def chat_action(self, body, action):
        with self.lock:
            if self.closing:
                raise ValueError("Brilliance is closing.")
            self.refresh()
            with self.chat.lock:
                active = self.chat.current
                if active and active.local and active.engine_generation != self.generation:
                    active.invalidate_engine()
            if action == "delete":
                self.chat.delete(body.get("id"))
                return None
        return self.chat.action(body, action)

    def start_drain(self):
        with self.lock:
            if self.benchmarks.local_running():
                print("BetterBench is still running. Close again after it finishes.", file=sys.stderr)
                return False
            if self.estimate_running():
                print("GPU memory estimation is still stopping. Close again after it finishes.", file=sys.stderr)
                return False
            self.closing = True
            self.advance_engine_generation()
            worker = self.worker
            cancelling = self.download and self.download.cancel()
        if self.scheduler and (not self.scheduler.drain() or not self.scheduler.stop()):
            print("The recipe scheduler is still draining. Close again after it finishes.", file=sys.stderr)
            return False
        self.recipe_runs.shutdown()
        self.chat.shutdown()
        if worker:
            worker.join(timeout=10 if cancelling else None)
            if worker.is_alive():
                print("The download is still stopping. Close again after it finishes.", file=sys.stderr)
                return False
        with self.lock:
            self.refresh()
            process = self.process
            if process:
                if self.stage != "stopping" or self.stop_started is None:
                    self.stop_started = time.monotonic()
                self.stage = "stopping"
                if self.break_sent is not process:
                    self.message = "Stopping the model after active requests finish."
        if process:
            self.drain(process, closing=True)
        with self.lock:
            if self.process:
                print(f"The model server is still running (PID {self.process.pid}). {self.message}", file=sys.stderr)
                return False
        return True

    def resume_after_failed_update(self):
        with self.lock, self.chat.lock:
            self.recipe_runs.closed = False
            self.chat.composer.closed = False
            self.closing = False
        if self.scheduler:
            self.scheduler.resume_after_drain()

    def shutdown(self):
        with self.lifecycle:
            return self.start_drain()


def tail(path):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 10_000))
            return stream.read(10_000).decode("utf-8", "replace").strip()
    except OSError:
        return ""


class Server(ThreadingHTTPServer):
    # Keep read-only network handlers out of the managed shutdown barrier.
    daemon_threads = True

    def __init__(self, port, dashboard=None):
        super().__init__((LOOPBACK, port), Handler)
        self.dashboard = dashboard

    def reopen(self):
        desktop_report("REOPEN")
        self.shutdown()


SANDBOX_SHORT_CONTEXT = 16_384
_logged_max_tokens = []


def log_max_tokens(body):
    """Record the reply cap Goose asks for (the value only) once per distinct value."""
    value = next((body[key] for key in ("max_completion_tokens", "max_tokens") if key in body), None)
    shown = value if isinstance(value, int) and not isinstance(value, bool) else (
        "none" if value is None else "invalid")
    if shown not in _logged_max_tokens:
        _logged_max_tokens.append(shown)
        print(f"Goose request max_tokens: {shown}", file=sys.stderr, flush=True)


def context_overflow(raw):
    """Turn the engine's context_length_exceeded body into plain text for the Sandbox.

    The engine's phrase "maximum context length is N tokens" stays in the message, and the code stays
    beside it, because agents (Goose included) detect an overflow by them to compact their history. No <, >
    or &: Goose HTML-escapes the error text it shows."""
    try:
        error = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        return None
    if not isinstance(error, dict) or error.get("code") != "context_length_exceeded":
        return None
    n_ctx = error.get("n_ctx")
    n_prompt = error.get("n_prompt_tokens")
    if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx <= 0:
        return None
    need = f" This request needs {n_prompt:,} tokens." if isinstance(n_prompt, int) and n_prompt > 0 else ""
    if n_ctx < SANDBOX_SHORT_CONTEXT:
        advice = (" Sandbox uses about 6K tokens in Chat or 9K in Agent mode before your first message. Open Local Models, then Context,"
                  " set Context tokens to 16,384 or more and load the model again.")
    else:
        advice = (" Start a new chat, or open Local Models, then Context, raise Context tokens and load the model"
                  " again.")
    message = (f"This model is loaded with {n_ctx:,} tokens of context (maximum context length is"
               f" {n_ctx} tokens).{need}{advice}")
    result = {"message": message, "type": "invalid_request_error", "code": "context_length_exceeded",
              "n_ctx": n_ctx}
    if isinstance(n_prompt, int):
        result["n_prompt_tokens"] = n_prompt
    return result


def desktop_report(line):
    if line == "DRAIN_FAILED":
        print(line, file=sys.stderr, flush=True)
    print(line, flush=True)


def desktop_control(server, commands, report):
    for line in commands:
        command = line.strip()
        if match := re.fullmatch(r"TRAY_RESULT ([0-9a-f]{16}) ([01])", command):
            server.dashboard.report_tray(match[1], match[2] == "1")
        elif command == "QUIT" and server.dashboard.download_pending():
            report("CONFIRM_DOWNLOAD_CANCEL")
        elif command in ("QUIT", "QUIT_CANCEL_DOWNLOAD"):
            if server.dashboard.shutdown():
                server.shutdown()
                return
            report("BENCHMARK_RUNNING" if server.dashboard.benchmarks.local_running() else "DRAIN_FAILED")
    if server.dashboard.shutdown():
        server.shutdown()
    else:
        report("DRAIN_FAILED")


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *_args):
        pass

    def respond(self, status, payload, content_type="application/json", attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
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
        return (self.headers.get("Host") == host and
                (origin is None or origin == f"http://{host}") and
                self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none") and
                (not api or self.headers.get("X-Brilliance-Dashboard") == "1"))

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        try:
            relay = self.server.dashboard.scheduler_relay
            if relay and self.path == SCHEDULER_RADIANCE_PATH and self.command == "POST":
                relay.forward(self)
                return
            if ((self.path == PROVIDER_COMPLETIONS and self.command == "POST")
                    or (self.path == PROVIDER_ROOT + "/models" and self.command == "GET")):
                self.provider()
                return
            if not self.allowed(self.path not in self.server.dashboard.assets):
                self.json(403, {"error": "Open the dashboard on its local address."})
                return
            self.route()
        except (ValueError, TypeError, RecursionError) as error:
            self.json(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        except OSError as error:
            self.json(500, {"error": str(error)})

    def provider(self):
        """Give Goose inference access; never pass the engine credential to its tools."""
        app = self.server.dashboard
        auth = self.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ")
        session = app.chat.provider_session(token, app.generation) if self.allowed(False) and auth != token else None
        if not session:
            self.json(403, {"error": {"message": "Goose session is no longer active."}})
            return
        if self.command == "GET":
            model = {"id": session.model, "object": "model", "owned_by": "radiance"}
            if session.context:
                model["meta"] = {"n_ctx": session.context}
            self.json(200, {"object": "list", "data": [model]})
            return
        body = self.read_body(64 * MAX_BODY)
        if body.get("model") != session.model:
            self.json(400, {"error": {"message": "Goose requested a different model. Start a new chat."}})
            return
        messages = body.get("messages")
        if not isinstance(messages, list):
            self.json(400, {"error": {"message": "Goose sent an invalid message list."}})
            return
        try:
            with app.chat.lock:
                if app.chat.provider_session(token, app.generation) is not session or not session.inference_active():
                    raise GooseError("The Goose turn has ended.")
                session.forward_attachments(messages)
        except GooseError as error:
            self.json(422, {"error": {"message": str(error)}})
            return
        log_max_tokens(body)
        if body.get("stream") and isinstance(body.get("stream_options", {}), dict):
            body["stream_options"] = {**body.get("stream_options", {}), "include_usage": True}
        payload = json.dumps(body).encode()
        if len(payload) > 64 * MAX_BODY:
            self.json(413, {"error": {"message": "The conversation exceeds the request size limit. Start a new chat."}})
            return
        conn = app.connection(timeout=600)
        started = False
        registered = False
        try:
            conn.connect()
            upstream = conn.sock

            def disconnect():
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            with app.chat.lock:
                if app.chat.provider_session(token, app.generation) is session and session.inference_active():
                    session.connections.add(disconnect)
                    registered = True
            if not registered:
                self.json(409, {"error": {"message": "The Goose turn has ended."}})
                return
            headers = {**app.headers(session.engine_key), "Content-Type": "application/json"}
            conn.request("POST", "/v1/chat/completions", payload, headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    # A server's diagnostics can echo request inputs.
                    if any(next(media_urls(message, kind), None) for message in messages
                           for kind in ("image", "audio", "video")):
                        detail = "The model rejected a request containing media. Check the attachment format and size."
                    else:
                        raw = response.read(8_192).decode("utf-8", "replace")
                        overflow = context_overflow(raw)
                        if overflow:
                            self.json(response.status, {"error": overflow})
                            return
                        detail = session.cleaned(raw, 1_024)
                    self.json(response.status, {"error": {"message": f"Server HTTP {response.status}. {detail}"}})
                    return
                self.respond(200, None, response.getheader("Content-Type") or "application/json")
                started = True
                metrics = CompletionMetrics(bool(body.get("stream")))
                last_metrics = None
                while chunk := response.read1(16_384):
                    metrics.feed(chunk)
                    if metrics.latest is not last_metrics:
                        last_metrics = metrics.latest
                        session.record_metrics(last_metrics)
                    self.wfile.write(chunk)
                if not metrics.stream:
                    metrics.read(metrics.buffer)
                    if metrics.latest:
                        session.record_metrics(metrics.latest)
        except (OSError, http.client.HTTPException):
            if not started:
                self.json(502, {"error": {"message": "The server disconnected during the Goose request."}})
        finally:
            conn.close()
            if registered:
                with app.chat.lock:
                    session.connections.discard(disconnect)

    def route(self):
        path = urlsplit(self.path)
        app = self.server.dashboard
        feature = app.feature_routes.get((self.command, path.path))
        if feature:
            handler, body_limit = feature
            body = self.read_body(body_limit) if self.command == "POST" else {}
            self.json(200, handler(parse_qs(path.query), body))
            return
        if self.command == "GET":
            if self.path in app.assets:
                name, media = app.assets[self.path]
                self.respond(200, (HERE / name).read_bytes(), f"{media}; charset=utf-8")
                return
            if path.path == "/api/catalog":
                self.json(200, app.catalog_view())
                return
            if path.path == "/api/discover":
                self.json(200, app.discover())
                return
            if path.path == "/api/model-scan":
                self.json(200, app.model_scan.snapshot())
                return
            if path.path == "/api/goose/defaults":
                self.json(200, app.chat.settings.provider_defaults())
                return
            if path.path == "/api/goose/settings":
                workspace = app.goose_workspace()
                provider = parse_qs(path.query).get("provider", [""])[0]
                settings = app.chat.settings.snapshot(provider, workspace)
                self.json(200, settings)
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
                        raise ValueError("This file is no longer in My models. Scan again.")
                    # Only the file and the profile text are used here: no wait for the machine reading.
                    _, source, info = app.profile_details(query["preset"][0], app.catalog.read_budget()[0])
                    check_local_preset(file, info["entries"][0]["detected"])
                if "plugins_for" in query:
                    name = query["plugins_for"][0]
                    if "preset" not in query or name != query["preset"][0]:
                        _, source, info = app.profile_details(name, app.catalog.read_budget()[0])
                        check_local_preset(file, info["entries"][0]["detected"])
                    result["plugins"] = model_plugins.describe(file, source, WIN)
                self.json(200, result)
                return
            if path.path == "/api/working-folder":
                folder = working_folder(parse_qs(path.query).get("path", [""])[0])
                self.json(200, {"path": str(folder) if folder else ""})
                return
            if path.path == "/api/status":
                self.json(200, app.status(include_log=self.headers.get("X-Brilliance-Log") != "omit"))
                return
            if path.path == "/api/update":
                self.json(200, app.updates.snapshot())
                return
            if path.path == "/api/preferences":
                install = app.updates.root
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
                since = parse_qs(path.query).get("since", [None])[0]
                snapshot = app.chat.snapshot(since)
                if snapshot is None:
                    self.respond(204, b"")
                else:
                    self.json(200, snapshot)
                return
            if path.path == "/api/chat/history":
                chat_id = parse_qs(path.query).get("id", [None])[0]
                if chat_id is None:
                    self.json(200, {"sessions": app.chat.saved(), "days": History.days, "limit": History.limit})
                else:
                    record = app.chat.saved(chat_id)
                    fields = ("id", "title", "model", "created", "updated", "messages", "events", "working_folder",
                              "provider", "local", "effort", "generation", "needs_provider")
                    self.json(200, {key: record[key] for key in fields if key in record})
                return
        elif path.path == "/api/goose/settings":
            body = self.read_body()
            result = app.update_goose_settings(body, app.goose_workspace())
            self.json(200, {"ok": True, **(result or {})})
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
        elif path.path == "/api/discover/refresh":
            self.read_body()
            self.json(200, app.discover(force=True))
            return
        elif path.path == "/api/model-memory-estimate":
            self.json(*estimate_reply(app, self.read_body()))
            return
        elif path.path == "/api/model-memory-snapshot":
            self.json(200, app.memory_snapshot(self.read_body()))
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
                          "/api/preferences/theme", "/api/preferences/discover"):
            body = self.read_body()
            if path.path.endswith("/welcome"):
                app.data.set_welcome_hidden(body.get("hidden"))
            elif path.path.endswith("/view"):
                app.data.view(body.get("view"), body.get("client"), body.get("sequence"))
            elif path.path.endswith("/theme"):
                app.data.theme(body.get("theme"))
            elif path.path.endswith("/discover"):
                app.data.set_discover_hidden(body.get("hidden"))
            else:
                folder = working_folder(body.get("path"))
                app.data.remember("workspaces", str(folder) if folder else "")
            self.json(200, app.data.read())
            return
        elif path.path == "/api/update/preferences":
            app.updates.preferences(self.read_body())
            self.json(200, app.updates.snapshot())
            return
        elif path.path in ("/api/update/check", "/api/update/install", "/api/update/reopen"):
            body = self.read_body()
            action = path.path.rsplit("/", 1)[-1]
            if action == "reopen":
                app.updates.reopen()
                try:
                    self.json(202, {"ok": True})
                finally:
                    self.server.reopen()
            else:
                app.updates.schedule(action, body)
                self.json(202, {"ok": True})
            return
        elif path.path in ("/api/launch", "/api/switch-check", "/api/stop", "/api/live-monitor", "/api/download-review", "/api/download-cancel", "/api/chat/session",
                          "/api/chat/prompt", "/api/chat/cancel", "/api/chat/permission", "/api/chat/mode",
                          "/api/chat/resume", "/api/chat/delete"):
            body = self.read_body(MAX_PROMPT_BODY if path.path == "/api/chat/prompt" else MAX_BODY)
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
                self.json(202, {"ok": True, "generation": app.stop(body.get("expected_generation"))})
                return
            elif path.path == "/api/download-cancel":
                app.cancel_download()
            elif path.path in ("/api/chat/session", "/api/chat/resume"):
                try:
                    if path.path.endswith("/resume"):
                        saved = body.get("id")
                        History.validate(saved)
                        source = body.get("source")
                        if (not isinstance(source, dict) or "session" not in source
                                or type(source.get("revision")) is not int):
                            raise ValueError("Review the current chat before continuing from History.")
                        app.chat_session(None, saved=saved, provider_selection=body.get("providerSelection"),
                                         source=source)
                    else:
                        engine = body.get("local_engine")
                        if "local_engine" in body and (type(engine) is not int or body.get("provider") != LOCAL_PROVIDER):
                            raise ValueError("Choose the current local model.")
                        mode = body.get("mode", CHAT_MODE)
                        if mode not in (CHAT_MODE, AGENT_MODE):
                            raise ValueError("Choose Chat or Agent.")
                        session = app.chat_session(body.get("model"), body.get("workspace"), local_engine=engine,
                                                   mode=mode, provider_selection=body)
                        self.json(202, {"ok": True, "session": session})
                        return
                except PermissionError as error:
                    self.json(403, {"error": str(error)})
                    return
            else:
                result = app.chat_action(body, path.path.rsplit("/", 1)[-1])
                if result:
                    self.json(202, result)
                    return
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="dashboard port (default: 8338, or 0 in desktop mode)")
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--user-dir", type=Path, help=argparse.SUPPRESS)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--engine-port", type=port, default=18338, help="loopback port for the engine the dashboard starts")
    engines.add_argument("--observe", type=port, help="attach to a server already running on this local port")
    parser.add_argument("--exe", type=Path, help="path to the engine (radiance.exe)")
    parser.add_argument("--goose", type=Path, help="path to the local goose-acp.exe")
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
        server.dashboard = dashboard = Dashboard(options)
        dashboard.catalog.read_budget()   # the machine reading starts now, outside any request
        try:
            dashboard.data.read()
            dashboard.chat.saved()
        except (ValueError, OSError) as error:
            print(f"Dashboard user data: {error}", file=sys.stderr, flush=True)
        dashboard.updates.background()
        dashboard.start_scheduler(server.server_port)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
