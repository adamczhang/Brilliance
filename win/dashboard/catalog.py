"""Find profiles and local model files for the dashboard."""

import importlib.util
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath

import repo_aliases  # Establish Desktop's trusted engine package before importing its resolver.
from engine import profile_index
from engine.model_files import (
    BUILTIN_BYTES, CATALOG_VERSION, COMPANIONS, FETCH, MODEL_CATALOG_SCHEMA, MODEL_ENTRY, MODEL_PROVIDERS, PORTABLE,
    SETTING, VARIANT_WORDS, VERSIONED_LOCAL, ModelCatalog, canonical_profile, canonical_profile_map, companion_plan,
    deepseek_tp4_ram, download_info, download_target, load_model_catalog, local_path, models_in, parse_model_catalog,
    pipeline_required, profile_downloads, profile_providers, profile_sources, repo_names, safe_local_dir,
    safe_remote_file, safe_size, scalar, select_local_model, versioned_local_dir,
)
from engine.settings import Settings, default_model_dir, effective, integrated_adapter, read_settings, windows_adapters


# A fact about the model file that Desktop shows with the profile and in its download review, with a link to
# the model card it comes from: "# brilliance-note: <Hugging Face URL> <text>".
NOTE = re.compile(r"^# brilliance-note: (https://huggingface\.co/[\w./-]+) (\S.{0,299})$", re.M)
DOCUMENTED_MODEL = re.compile(
    r"^# The model file: ([\w.-]+/[\w.-]+) on Hugging Face"
    r"(?: \(revision ([0-9a-f]{7,40})\))?", re.M
)
# memory: gpu-memory-mib caps what a profile asks of each card (the -16g layouts set 14336).
GPU_MEMORY = re.compile(r"^memory:[ \t]*(?:#.*)?\n(?:(?:[ \t]*#.*|[ \t]*|  .*)\n)*?  gpu-memory-mib:[ \t]*(\d+)", re.M)
# Opt-in BF16 sliding-window KV for a Muse Glimmer profile with an INT8 global cache.
SWA_KV_OPTION = "swa-kv-bf16"
SWA_KV_PLUGINS = ("museglimmer", "museglimmer_ktq")
GLIMMER_NAME = re.compile(r"muse[-_. ]?glimmer", re.I)
KTQ_TOKEN = re.compile(r"(?<![a-z0-9])ktq(?![a-z0-9])", re.I)
PLUGIN_OPTIONS_KEY = re.compile(r"(?m)^[ \t]*plugin-options[ \t]*:")
YAML_INDICATOR = re.compile(r"(?<![A-Za-z0-9_/.:-])[&*]|(?<!\S)!(?:[!<]|\w)|<<:")
# The pipeline manager starts two stages (RADIANCE_PIPE_STAGE=0/2 and 1/2), each on the
# profile's own tp cards, so it uses stages x tp GPUs.
PIPE_STAGES = 2
PROCESS_PER_CARD = re.compile(r"^  process-per-card:\s*(true|false)\b", re.M | re.I)
PPC_LIMIT = re.compile(r"^  ppc-pin-limit-gib:[ \t]*(.+)$", re.M)

HOST_RAM_FLOOR_MIB = 6144  # core/place/host_admit.h kHostRamFloor; core/ppc/job.h kDefaultFloor
HOST_MISC_MIB = 8192  # core/place/host_admit.h kHostMiscAllowance; core/ppc/job.h kLeaderMisc
PPC_FOLLOWER_MISC_MIB = 2048  # core/ppc/job.h kFollowerMisc
PPC_ROWS_MIB, PPC_FOLLOWER_ROWS_MIB = 32, 8  # core/ppc/job.h kRowsDownBytes, kRowsUpBytes
PPC_MAX_RANKS = 8  # core/ppc/job.h kMaxRanks
PPC_ROWS_HEADER, PPC_ROWS_REPLY = 4096, 4096  # rows_section_bytes, kRowsReplyBytes


# The engine's machine report schema (core/ppc/supervise.h kReportSchema, kReportMajor). A report without
# "schema" is the legacy 1.0 layout; a newer minor only adds fields, which this reader ignores.
REPORT_SCHEMA = "brilliance.machine-report"
REPORT_MAJOR = 1
UTC_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?Z")
# The session's machine reading (Catalog.read_budget) runs outside any request, one reader at a time. A failed
# reading is tried again after each of these waits in turn (seconds), then not again this session. A caller that
# needs the reading (a launch) waits at most BUDGET_WAIT_S for one in flight, well inside the page's 12 s request
# limit, then uses the host estimates; the engine's own admission still decides at launch.
BUDGET_RETRY_S = (15, 30, 60, 120, 300)
BUDGET_WAIT_S = 5
# Catalog.profiles' default: wait for the machine reading (Catalog.budget) instead of using what is known now.
WAIT_FOR_BUDGET = object()


def utc_stamp(value):
    """A UTC ISO-8601 stamp ("...Z") that names a real instant, else None."""
    if not isinstance(value, str) or not UTC_STAMP.fullmatch(value):
        return None
    try:
        datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    return value


def stamp_order(stamp):
    """A key that orders valid UTC stamps by instant, to the nanosecond (fractions of any length)."""
    whole, _, fraction = stamp[:-1].partition(".")
    return whole, fraction.ljust(9, "0")


def sample_span(value):
    """When one reading in a machine report was taken: {"from", "to"} when both ends are real UTC instants
    in order, "unknown" when the report left an end unread (null), "malformed" for anything else it wrote,
    and None when the report gives no time for the reading at all. Only valid stamps are passed on."""
    if not isinstance(value, dict):
        return None
    ends = [value.get("from"), value.get("to")]
    stamps = [utc_stamp(end) for end in ends]
    if any(end is not None and stamp is None for end, stamp in zip(ends, stamps)):
        return "malformed"
    if None in stamps:
        return "unknown"
    if stamp_order(stamps[0]) > stamp_order(stamps[1]):
        return "malformed"
    return {"from": stamps[0], "to": stamps[1]}


def report_facts(report):
    """The report's version and the facts the Desktop may show, or None when this reader must not use the
    report: an unsupported major or a malformed schema block. Then the Desktop estimates, and the engine's
    live admission decides at launch, as with no report at all. A malformed optional fact reads as unknown
    and does not discard the byte counts, which machine_budget checks on their own."""
    if not isinstance(report, dict):
        return None
    if "schema" not in report:
        return {"major": 1, "minor": 0, "legacy": True, "captured_utc": None,
                "samples": {"machine": None, "budget": None, "other_processes": None}, "cards": []}
    schema = report["schema"]
    if not isinstance(schema, dict) or schema.get("name") != REPORT_SCHEMA:
        return None
    major, minor = schema.get("major"), schema.get("minor")
    if type(major) is not int or type(minor) is not int or minor < 0 or major != REPORT_MAJOR:
        return None

    def stamp(value):
        return value if isinstance(value, str) and UTC_STAMP.fullmatch(value) else None

    def index(value, top):
        return value if type(value) is int and 0 <= value <= top else None

    def size(value):
        return value if type(value) is int and value >= 0 else None

    # 1.2: each sample's own read time. Either end unread leaves that sample's time unknown.
    samples = report.get("samples") if isinstance(report.get("samples"), dict) else {}
    times = {}
    for name in ("machine", "budget", "other_processes"):
        span = samples.get(name) if isinstance(samples.get(name), dict) else {}
        start, end = stamp(span.get("from")), stamp(span.get("to"))
        times[name] = {"from": start, "to": end} if start and end else None
    rows = report.get("card_facts") if isinstance(report.get("card_facts"), list) else []
    pcis = [row.get("pci") if isinstance(row, dict) and isinstance(row.get("pci"), dict) else {} for row in rows]
    buses = [pci.get("bus") for pci in pcis]
    cards = []
    for row, pci, bus in zip(rows, pcis, buses):
        ident = row.get("id") if isinstance(row, dict) else None
        # A bus two rows report identifies neither card.
        if index(bus, 255) is None or ident != f"pci-bus:{bus}" or buses.count(bus) > 1:
            continue
        # Only this report process's DXGI local reading; it is not the card's VRAM, free space or others' use.
        local = row.get("process_local")
        local = ({"budget": size(local.get("budget")), "usage": size(local.get("usage"))}
                 if isinstance(local, dict) and local.get("scope") == "reporting-process" else None)
        others = row.get("other_processes")   # every other process's dedicated memory; 0 is a reading
        cards.append({"id": ident, "bus": bus, "slot": index(pci.get("slot"), 31),
                      "function": index(pci.get("function"), 7), "process_local": local,
                      "other_processes": size(others.get("bytes")) if isinstance(others, dict) else None})
    return {"major": major, "minor": minor, "legacy": False, "captured_utc": stamp(report.get("captured_utc")),
            "samples": times, "cards": cards}


def machine_budget(exe):
    """Read the engine's byte counts without loading HIP (Catalog.read_budget runs it; None on any failure)."""
    try:
        if not exe or not exe.is_file():
            return None
        report = subprocess.run([str(exe.resolve()), "--machine-report", "--json"], check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report = json.loads(report.stdout)
        facts = report_facts(report)
        if facts is None:
            return None
        block = report["budget"]
        for key in ("floor", "ppc_floor", "misc", "leader_misc", "follower_misc", "staging_reserve"):
            if type(block[key]) is not int or block[key] < 0:
                return None
        rooms = {}
        if not isinstance(block["caps"], list):
            return None
        for row in block["caps"]:
            count, cap, room = row["visible"], row["proc_pin_cap"], row["pin_room"]
            if type(count) is not int or count <= 0 or count in rooms:
                return None
            if cap is None and room is not None:
                return None
            if cap is not None and (type(cap) is not int or type(room) is not int or not 0 <= room <= cap):
                return None
            rooms[count] = room
        return {**block, "rooms": rooms, "report": facts}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None


def machine_snapshot(exe):
    """A fresh host-only machine reading for the estimate panel, or None when it is
    unavailable. Each call runs the trusted engine's --machine-report --json once (DXGI and the OS memory
    status, no HIP), with no caller-supplied argument or path and a 10 s limit. It never reads or fills the
    session's cached budget. Only an undamaged 1.x report with a valid capture time is used; a reading the
    report could not make is None, never 0. A card is named only by a PCI bus one row alone reports.
    "samples" gives when Available RAM ("machine") and other programs' GPU memory ("other_processes") were
    each actually read (sample_span). The capture time can come after both, so freshness compares
    these, not captured_utc, with the plan's own reading."""
    try:
        if not exe or not exe.is_file():
            return None
        done = subprocess.run([str(exe.resolve()), "--machine-report", "--json"], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report = json.loads(done.stdout)
        facts = report_facts(report)
        captured = utc_stamp(report.get("captured_utc")) if facts is not None and not facts["legacy"] else None
        if captured is None:
            return None
        ram = report.get("ram") if isinstance(report.get("ram"), dict) else {}
        samples = report.get("samples") if isinstance(report.get("samples"), dict) else {}
        return {"captured_utc": captured, "available": safe_size(ram.get("available")),
                "cards": {card["id"]: {"other_processes": safe_size(card["other_processes"])}
                          for card in facts["cards"]},
                "samples": {name: sample_span(samples.get(name)) for name in ("machine", "other_processes")}}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def profile_gpus(tp, pipeline):
    """The GPUs a profile uses: its tp, times the stages for a pipeline profile (PP2xTP2: 2 x 2 = 4)."""
    try:
        cards = max(1, int(tp))
    except (TypeError, ValueError):
        cards = 1
    return cards * (PIPE_STAGES if pipeline else 1)
NON_CHAT = {"embeddinggemma2": "Embeddings", "nemotron-rerank": "Reranking", "qwen3-asr": "Speech to text",
            "qwen-image": "Images", "flux-3-klein": "Images", "ideogram-4.6-dev": "Images",
            "krea-2": "Images", "sdxl": "Images", "ltx-2.5": "Video"}


# A profile's first comment line names its model: "# Brilliance profile: Ornith 1.5 9B IQ8R on one ...".
TITLE_LINE = re.compile(r"^#\s*(?:Brilliance(?: starter| preview)? profile(?:\s*\([^)]*\))?:\s*)?(.+)$")
TITLE_END = re.compile(r"\s+(?:on|in|with|for|served|from|as)\s|\s*[(,;#]|[.:](?:\s|$)|'s\s")

# Older profiles kept with support docs after leaving the recommendations: their header uses
# "Brilliance profile for ...", which profile_title cannot read, so keep their family here rather
# than depending on a recommendation row for the title.
FALLBACK_FAMILIES = {
    "deepseek41-2card": "DeepSeek-V4.1-Flash-1214",
    "deepseek41-2card-oneproc": "DeepSeek-V4.1-Flash-1214",
}


def profile_title(source, stem):
    """A readable title from the profile's header comment; the file stem when the header has none."""
    if stem in FALLBACK_FAMILIES:
        return FALLBACK_FAMILIES[stem]
    first = next((line for line in source.splitlines() if line.strip()), "")
    match = TITLE_LINE.match(first.strip())
    text = match[1].strip() if match else ""
    if text.casefold().startswith(stem.casefold() + ","):
        text = text[len(stem) + 1:].strip()
    end = TITLE_END.search(text)
    title = (text[:end.start()] if end else text).strip()
    if (not title or not title[0].isupper() or len(title) > 48 or not re.search(r"[A-Za-z]{2}", title)
            or re.search(r"\b(?:profile|variant|EXPERIMENTAL)\b", title, re.I)):
        return stem
    if stem.endswith("-16g") and "16 GB" not in title:
        title += ", 16 GB cards"
    return title


# What a profile name's extra words mean, for telling a family's variants apart in Local Models' All list.
# VARIANT_WORDS (below) is derived from the bundled JSON catalog and can be overridden per installation.
CARD_WORD = re.compile(r"\d+card")
# Words that name a feature: a variant carrying one says so even when its family's recommended profile does.
FEATURES = {"eagle", "mtp", "df2", "dflash2", "dfly", "dspark", "vision", "16g", "b32", "ppc", "decode",
            "looper", "ktq", "pp2tp2", "oneproc"}


def stem_words(name):
    """A profile name's words without its folder (red/, custom/)."""
    return name.rsplit("/", 1)[-1].split("-")


def fallback_title(name, titles):
    """For a profile whose header gives no title (its name is shown instead), the title of the profile its
    name extends: mistral-medium-35-4card-eagle reads as mistral-medium-35-4card's "Mistral Medium 3.5 128B",
    red/flashnext-4card-b32 as flashnext-4card's. `titles` maps names to header titles."""
    words = stem_words(name)
    by_stem = {key.rsplit("/", 1)[-1]: title for key, title in titles.items()
               if title != key.rsplit("/", 1)[-1] and not key.startswith("custom/")}
    for end in range(len(words) - 1, 0, -1):
        title = by_stem.get("-".join(words[:end]))
        if title:
            return title
    return None


def variant_words(word, variants=None):
    lower = word.casefold()
    words = VARIANT_WORDS if variants is None else variants
    if lower in words:
        return words[lower]
    if re.fullmatch(r"\d+k", lower):
        return f"{lower[:-1]}K context"
    if re.fullmatch(r"batch\d+", lower):
        return f"batch {lower[5:]}"
    return word.upper() if re.search(r"\d", word) else word


def family_and_variant(entries, recommendations, variants=None):
    """Each catalog entry's family and a short variant label for Local Models' All list.

    The family follows README by model stem or title prefix (a "…, 16 GB cards" family
    joins its model's family), else the entry's own title. The label says what sets the entry apart from
    the family's recommended profile (or its shortest-named one): the extra words of its name, plus the
    feature words it carries ("EAGLE drafter", "process per card"); else the rest of its title
    ("IQR-V4 u3"); else the features it lacks ("without MTP drafting"). The recommended one has none.
    `variants` overrides the word-to-label table (otherwise the bundled catalog's)."""
    word_labels = VARIANT_WORDS if variants is None else variants
    families = sorted({re.sub(r",\s*16 GB cards$", "", r["family"]) for r in recommendations.values()
                       if r.get("family")}, key=len, reverse=True)
    # Variant headers can use a vendor prefix or a short name. Match the same
    # model and parameter count by profile stem before falling back to its title.
    stems = re.compile(r"^(muse-glimmer-1\.5-30b|nemotron-bolt-(?:74b|e4b)|hy41|hy4|ling-sante|"
                       r"ernie55|qwen4-35b|nemochonk-(?:nano|flash))(?:-|$)")
    by_stem = {m[1]: re.sub(r",\s*16 GB cards$", "", r["family"])
               for name, r in recommendations.items() if r.get("family") and (m := stems.match(name))}
    members = {}
    by_name = {item["profile"]: item for item in entries}
    for item in entries:
        if item.get("stream_base") in by_name:
            continue  # Derive the exact variant after labeling the ordinary presets.
        title = item["title"]
        item["family"] = next((f for f in families if title.casefold().startswith(f.casefold())), title)
        match = stems.match(item["profile"].removeprefix("red/"))
        if match and match[1] in by_stem:
            item["family"] = by_stem[match[1]]
        members.setdefault(item["family"], []).append(item)
    for family, group in members.items():
        bases = sorted((i["profile"] for i in group if i["recommended"]), key=lambda n: "16g" in stem_words(n)) or \
            [min((i["profile"] for i in group), key=lambda n: (len(stem_words(n)), n))]
        for item in group:
            words = stem_words(item["profile"])
            cards = [w for w in words if CARD_WORD.fullmatch(w)]
            base = next((b for b in bases if cards and cards[0] in stem_words(b)), bases[0])
            label = ""
            if item["recommended"]:
                label = word_labels.get("16g", "") if "16g" in words else ""
            elif item["profile"].removeprefix("red/").startswith("nemochonk-flash-pruned-"):
                quant = "IQ3R GPTQ" if "gptq" in words else "IQ3R-S"
                label = f"Pruned {quant}" + (" · " + word_labels.get("b32", "") if "b32" in words else "")
            elif item["profile"] in ("muse-glimmer-1.5-30b-ktq-1card", "muse-glimmer-1.5-30b-ktq-2card"):
                label = "KTQ · M500" if "1card" in words else "KTQ · H650"
            elif re.fullmatch(r"deepseek41-\d+card-pearcenator", item["profile"]):
                label = word_labels.get("pearcenator", "")
            elif item["profile"] != base:
                known = set(stem_words(base))
                extra = [variant_words(w, word_labels) for w in words
                         if not CARD_WORD.fullmatch(w) and (w not in known or w.casefold() in FEATURES or w.startswith("batch"))]
                label = " · ".join(dict.fromkeys(w for w in extra if w))
                if not label and item["title"].casefold().startswith(family.casefold()):
                    label = item["title"][len(family):].strip(" ,+·-")
                if not label:
                    lacks = [variant_words(w, word_labels) for w in stem_words(base)
                             if w.casefold() in FEATURES and w not in words]
                    label = "without " + ", ".join(dict.fromkeys(w for w in lacks if w)) if lacks else ""
            if item["profile"].startswith("red/") and "b32" in words:
                # A trimmed variant can share its quantization with the base
                # while a second trimmed file in the group lacks that word.
                for word in words:
                    if re.fullmatch(r"iq\d*r", word) and variant_words(word, word_labels) not in label:
                        label = f"{variant_words(word, word_labels)} · {label}"
            if item["profile"].startswith("red/") and any(
                    other["profile"] == item["profile"][4:] for other in group):
                label = " · ".join(filter(None, (label, "local test")))
            display = item.get("display")
            if display and (display["offload"] == "disk" or
                            display["cache"] == "fixed" and item["profile"].endswith(("-stream-fixed", "-pinned-fixed"))):
                label = display["label"]
            item["variant"] = label
    for item in entries:
        if base_name := item.get("stream_base"):
            base = by_name.get(base_name, item)
            item["family"] = base["family"]
            item["variant"] = " · ".join(filter(None, (base["variant"], "Optional expert streaming")))


def swa_kv_plugin(lines):
    """The Glimmer plugin name for opt-in BF16 sliding KV, or None when the profile is not eligible.

    Requires a single-model, non-pipeline profile with explicit `kv-cache-dtype: i8`, no existing
    plugin-options, plain unambiguous settings and a recognizable Muse Glimmer model id or configured
    basename. A `ktq` token selects museglimmer_ktq, otherwise museglimmer. Never reads the model file.
    """
    text = "\n".join(lines)
    if pipeline_required(text) or PLUGIN_OPTIONS_KEY.search(text):
        return None
    entries = list(models_in(lines))
    if len(entries) != 1:
        return None
    start, end = entries[0]
    header = MODEL_ENTRY.fullmatch(lines[start])
    if not header:
        return None
    model = header[1].strip().strip("\"'")
    options = {}
    for line in lines[start + 1:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = SETTING.fullmatch(line)
        if not match or match[1] in options or YAML_INDICATOR.search(line):
            return None
        options[match[1]] = scalar(match[2])
    if options.get("kv-cache-dtype") != "i8":
        return None
    configured = options.get("model", "")
    name = f"{model} {PureWindowsPath(configured).name}".lower()
    if not GLIMMER_NAME.search(name):
        return None
    return "museglimmer_ktq" if KTQ_TOKEN.search(name) else "museglimmer"


@dataclass
class Profile:
    path: Path
    title: str
    source: str
    download_gib: float | None
    budget: dict | None = None
    stream_base: str | None = None

    def info(self, roots, win, source=None, metadata=None):
        metadata = metadata if metadata is not None else load_model_catalog(win)
        lines = (self.path.read_text(encoding="utf-8-sig") if source is None else source).splitlines()
        entries = []
        text = "\n".join(lines)
        downloads = profile_downloads(text, self.source)
        generated_fetch = None
        primary = next((x for x in downloads if x["kind"] == "model"), None)
        for start, end in models_in(lines):
            options = {m[1]: scalar(m[2]) for s in lines[start + 1:end]
                       if (m := SETTING.fullmatch(s))}
            target = options.get("model", "")
            selected = None
            if target.startswith(PORTABLE) and not target.lower().endswith(".rad"):
                selected = select_local_model(target, roots, win)
            if target.lower().endswith(".rad"):
                filename = target.replace("\\", "/").rsplit("/", 1)[-1]
                if primary is None and self.source == "Built-in":
                    documented = DOCUMENTED_MODEL.search(text)
                    if documented and not re.search(r"(?im)^#.*\brepository is gated\b", text):
                        repo, rev = documented.groups()
                        rev = rev or "main"
                        primary = download_info("model", repo, rev, filename)
                        generated_fetch = f"# brilliance-fetch: {repo} {rev} {filename}"
                        downloads.insert(0, primary)
                elif primary is not None and primary["file"] is None:
                    primary["file"] = filename
                    generated_fetch = f"# brilliance-fetch: {primary['repo']} {primary['revision']} {filename}"
                selected = select_local_model(target, roots, win, primary, metadata)
            model = MODEL_ENTRY.fullmatch(lines[start])[1].strip("\"'")
            try:
                detected_bytes = selected.stat().st_size if selected is not None and selected.is_file() else None
            except OSError:
                selected, detected_bytes = None, None
            entries.append({
                "id": model,
                "capability": NON_CHAT.get(model) if self.source == "Built-in" else None,
                "configured": target,
                "detected": str(selected) if selected is not None else None,
                "detected_bytes": detected_bytes,
                "defaults": {k: options[k] for k in ("tp", "max-model-len", "max-num-seqs") if k in options},
                "placement": options.get("placement") or None,
            })
        # Optional fit hint in bytes (container, then tables). No extra model reads during discovery.
        pinned_size = (metadata.pinned_bytes(primary)
                       if primary and self.source == "Built-in" else None)
        # The Windows KTQ reader always maps packed Engram from disk. It bypasses
        # the native n-gram placement option and rejects a whole-table RAM lock.
        if len(entries) == 1 and (options.get("ngram-placement") == "disk" or
                                  (model == "hy41-flash-ktq" and not options.get("plugin-options"))):
            hint = re.search(r"^# brilliance-disk-ngram: ([0-9]{1,16}) ([0-9]{1,16})$", text, re.M)
            container_bytes = detected_bytes if detected_bytes is not None else pinned_size
            if hint and int(hint[1]) == container_bytes and 0 < int(hint[2]) < container_bytes:
                entries[0]["disk_ngram_bytes"] = int(hint[2])
                entries[0]["container_bytes"] = container_bytes
        download_gib = round(pinned_size / 2**30, 2) if pinned_size else self.download_gib
        host_bytes = pool = None
        prefix = handoff = 0
        ppc = False
        try:
            if len(entries) == 1:
                host_bytes, ppc, pool, prefix, handoff = self._host_estimate(text, options)
        except (ValueError, TypeError):
            pass
        cap = GPU_MEMORY.search(text + "\n")
        pipeline = pipeline_required(text)
        swa_plugin = swa_kv_plugin(lines) if len(entries) == 1 and not pipeline else None
        if swa_plugin:
            entries[0]["swa_kv_plugin"] = swa_plugin
        ranks = profile_gpus(entries[0]["defaults"].get("tp", 1) if entries else 1, False)
        visible = 1 if ppc else ranks
        room = self.budget["rooms"].get(visible) if self.budget else None
        note = NOTE.search(text)
        return {"title": self.title, "source": self.source, "entries": entries,
                "note": {"url": note[1], "text": note[2]} if note else None, "host_bytes": host_bytes,
                "host_estimated": self.budget is None, "host_pool_mib": pool, "prefix_cache_mib": prefix,
                "handoff_pool_mib": handoff, "pin_room": room, "pin_ranks": ranks if ppc else 1,
                "download_gib": download_gib,
                "gpu_memory_mib": int(cap[1]) if cap else None,
                "mesh": bool(re.search(r"(?m)^# brilliance-plugin: mesh\s*$", text)),
                "pipeline": pipeline,
                # Every card count the dashboard shows or checks (the GPU picker, Discover's fit) reads this.
                "gpus": profile_gpus(ranks, pipeline),
                "downloads": downloads if primary and len(entries) == 1 else [],
                "missing_companions": [],
                "generated_fetch": generated_fetch}

    def _split(self, source, options, ranks, pinned):
        """Estimate only decisions visible before planning. Live RAM and model plans belong to the engine."""
        if not 2 <= ranks <= PPC_MAX_RANKS:
            return False
        said = PROCESS_PER_CARD.search(source)
        if said:
            return said[1].lower() == "true"
        room = self.budget["rooms"].get(ranks) if self.budget else None
        if room is None or pinned <= room or options.get("p2p") == "on":
            return False
        if os.getenv("BRILLIANCE_MAILBOX_SECTIONS") in ("0", "off"):
            return False
        # choose.cpp compares the job limit with the full process cap, before staging.
        caps = {row["visible"]: row["proc_pin_cap"] for row in self.budget.get("caps", ())}
        cap = caps.get(ranks)
        if cap is None or (caps.get(1) is not None and caps[1] * ranks <= cap):
            return False
        limit = PPC_LIMIT.search(source)
        for value in (scalar(limit[1]) if limit else "", os.getenv("BRILLIANCE_PPC_PIN_LIMIT_GIB", "")):
            try:
                gib = float(value)
            except ValueError:
                continue
            if 0 < gib <= 1e6 and int(gib * 2**30) <= cap:
                return False
        return True

    def switch_host_bytes(self, source):
        """Estimate explicit host tiers and engine allowances, without touching a GPU."""
        lines = source.splitlines()
        (start, end), = models_in(lines)
        options = {match[1]: scalar(match[2]) for line in lines[start + 1:end]
                   if (match := SETTING.fullmatch(line))}
        return self._host_estimate(source, options)[0]

    def _host_estimate(self, source, options):
        ranks = max(1, int(options.get("tp", 1)))
        # config.cpp divides the total pool and RAM store into whole MiB per rank.
        pool = int(options.get("host-pool-mib", 0)) // ranks * ranks
        store = int(options.get("expert-ram-mib", 0)) // ranks * ranks
        prefix = (0 if options.get("no-prefix-cache", "").lower() == "true"
                  else int(options.get("prefix-cache-mib", 0)))
        handoff = int(options.get("handoff-pool-mib", 0))
        # auto.cpp chooses the process layout from the one-process request, even
        # if the handoff pool will be inactive without a host prefix tier.
        ppc = self._split(source, options, ranks, (pool + prefix + handoff) << 20)
        followers = ranks - 1 if ppc else 0
        if not prefix:
            handoff = 0
        # engine_kv.cpp opens a whole parcel pool in each process. Count the logical
        # prefix tier once here. profile_fit also checks the cost of replicated KV.
        pinned = (pool + prefix + (1 + followers) * handoff) << 20
        if self.budget is None:
            floor = HOST_RAM_FLOOR_MIB << 20
            misc = (HOST_MISC_MIB + followers * PPC_FOLLOWER_MISC_MIB) << 20
        else:
            floor = self.budget["ppc_floor" if ppc else "floor"]
            misc = self.budget["leader_misc" if ppc else "misc"] + followers * self.budget["follower_misc"]
        if followers:
            misc += (PPC_ROWS_MIB + followers * PPC_FOLLOWER_ROWS_MIB) << 20
            misc += PPC_ROWS_HEADER + followers * PPC_ROWS_REPLY
        required = max(floor, int(options.get("host-headroom-mib", 0)) << 20) + pinned + (store << 20) + misc
        return required, ppc, pool, prefix, handoff

    def launch_path(self, run, source, context, parallel, swa_kv, *, snapshot=False, generated_fetch=None):
        """Use the original profile or write the run's private copy with its requested overrides."""
        if context is None and parallel is None and not (swa_kv or snapshot or generated_fetch):
            return self.path
        text = self.tuned(source, context, parallel, swa_kv=swa_kv)
        if generated_fetch:
            text = re.sub(r"^[ \t]*#[ \t]*brilliance-fetch[ \t]*:.*\n", "", text, flags=re.M)
            text = generated_fetch + "\n" + text
        config = run / self.path.name
        config.write_text(text, encoding="utf-8")
        return config

    def tuned(self, source, context, parallel, swa_kv=False):
        if type(swa_kv) is not bool:
            raise ValueError("Choose whether to enable BF16 sliding-window KV.")
        lines = source.splitlines()
        entries = list(models_in(lines))
        if len(entries) != 1:
            raise ValueError("Model overrides require a single-model profile.")
        start, end = entries[0]
        plugin = swa_kv_plugin(lines) if swa_kv else None
        if swa_kv and plugin not in SWA_KV_PLUGINS:
            raise ValueError("BF16 sliding-window KV is available only for Muse Glimmer profiles with "
                             "INT8 KV and no existing plugin options.")
        settings = {"max-model-len": context, "max-num-seqs": parallel}
        for i in range(start + 1, end):
            match = SETTING.fullmatch(lines[i])
            if match and settings.get(match[1]) is not None:
                lines[i] = f"    {match[1]}: {settings.pop(match[1])}"
        lines[start + 1:start + 1] = [f"    {k}: {v}" for k, v in settings.items() if v is not None]
        # Radiance resolves a relative expert-profile against the YAML directory.
        for i, line in enumerate(lines):
            match = SETTING.fullmatch(line)
            if match and match[1] == "expert-profile":
                p = local_path(scalar(match[2]), self.path.parent)
                lines[i] = f"    expert-profile: {json.dumps(p.as_posix(), ensure_ascii=False)}"
        if plugin:
            lines[start + 1:start + 1] = [f"    plugin-options: {{{plugin}: {{{SWA_KV_OPTION}: true}}}}"]
        return "\n".join(lines) + "\n"


def index_models(models):
    """Preserve duplicate names so only unambiguous files are auto-selected."""
    by_name = {}
    for item in models:
        by_name.setdefault(item["name"].casefold(), []).append(item)
    return by_name


def preset_display(data):
    """Only descriptive fields from the selected installation. Never merge a row into launch data."""
    if not isinstance(data, dict):
        return None
    strings = ("canonical", "label", "model", "quant", "hardware", "family", "credit")
    numbers = ("budget_mib", "context", "slots")
    features = data.get("features", [])
    if (not all(isinstance(data.get(key, ""), str) for key in strings)
            or not data.get("label", "").strip() or not data.get("canonical", "").strip()
            or not isinstance(features, list) or not all(isinstance(feature, str) for feature in features)
            or data.get("offload") not in (None, "pinned", "stream", "disk", "vram")
            or data.get("cache") not in (None, "dynamic", "fixed")
            or any(data.get(key) is not None and safe_size(data[key]) is None for key in numbers)):
        return None
    return {**{key: data.get(key, "") for key in strings}, "features": list(dict.fromkeys(features)),
            **({"opt_in": True} if data.get("opt_in") is True else {}),
            **({"automatic_fallback": True} if data.get("automatic_fallback") is True else {}),
            **{key: data.get(key) for key in (*numbers, "offload", "cache")}}


class Catalog:
    def __init__(self, win, user, configured_dirs=(), desktop=False, exe=None, *, checkout=None, desktop_user=None):
        self.win = win
        self.checkout = not (win / "MANIFEST.json").exists() if checkout is None else checkout
        self.model_metadata = load_model_catalog(win)
        self._checkout_recommendations = None
        self.exe = exe
        self.model_scan = None
        path = user / "settings.json"
        try:
            settings = read_settings(path)
        except (OSError, ValueError):
            # Keep the catalog browsable even if the manager would refuse to launch.
            settings = Settings(path)
        values = effective(settings)
        self.default_profile = values["profile_default"][0]
        store, source = values["model_dir"]
        # Server owns settings and custom profiles. Keep Desktop's portable downloads discoverable
        # when switching engines, including after a store is configured.
        portable_models = str((desktop_user or user) / "models")
        self.download_root = portable_models if desktop and source == "default" else store or ""
        self.configured_dirs = (*configured_dirs, self.download_root, default_model_dir(),
                                str(user / "models"), portable_models, str(win / "models"))
        self.user = user
        self.stores = {}
        # The machine reading: "unread", "reading", "read", "failed" (retry_at says when, None for never) or
        # "none" (no engine to ask). Only the reader thread and the setter change the budget.
        self._budget = None
        self._budget_state = "unread"
        self._budget_lock = threading.Lock()
        self._budget_reader = None
        self._budget_failures = 0
        self._budget_retry_at = None

    def store_for(self, name):
        # A reviewed destination belongs to one profile. Changing the configured
        # base (environment > settings > default) supersedes that choice.
        saved = self.stores.get(canonical_profile(name))
        if isinstance(saved, dict) and saved.get("base") == self.download_root:
            folder = saved.get("folder")
            if isinstance(folder, str) and folder:
                try:
                    return str(local_path(folder))
                except (ValueError, OSError):
                    pass
        return self.download_root

    @property
    def budget(self):
        """The engine's byte counts, or None (host estimates). Waits up to BUDGET_WAIT_S for a reading in flight,
        starting the session's first one; it never starts a retry, so a failed reading costs a launch nothing."""
        return self.read_budget(wait=BUDGET_WAIT_S)[0]

    @budget.setter
    def budget(self, value):
        with self._budget_lock:
            self._budget, self._budget_state = value, "read"

    def read_budget(self, *, wait=0, retry=False):
        """(budget, state) without holding up the caller beyond `wait` seconds. Starts the session's first
        machine reading, and with `retry` a failed one whose wait (BUDGET_RETRY_S) has passed, in a background
        thread; never two at once. state is what the Desktop shows: "reading", "read" or "unavailable"."""
        with self._budget_lock:
            reader = self._budget_reader
            if reader is None and (self._budget_state == "unread" or retry and self._retry_due()):
                if not self.exe or not self.exe.is_file():
                    self._budget_state = "none"
                else:
                    reader = self._budget_reader = threading.Thread(
                        target=self._read_budget, name="machine-budget", daemon=True)
                    self._budget_state = "reading"
                    reader.start()
        if wait and reader is not None:
            reader.join(wait)
        with self._budget_lock:
            return self._budget, self._public_state()

    def budget_state(self):
        """read_budget's state, starting nothing."""
        with self._budget_lock:
            return self._public_state()

    def budget_retry_due(self):
        """Whether read_budget(retry=True) would start a reading now."""
        with self._budget_lock:
            return self._budget_reader is None and self._retry_due()

    def _retry_due(self):
        return (self._budget_state == "failed" and self._budget_retry_at is not None
                and time.monotonic() >= self._budget_retry_at)

    def _public_state(self):
        return {"unread": "reading", "reading": "reading", "read": "read"}.get(self._budget_state, "unavailable")

    def _read_budget(self):
        budget = None
        try:
            budget = machine_budget(self.exe)
        finally:
            with self._budget_lock:
                self._budget_reader = None
                if budget is not None:
                    # A later success replaces the host estimates.
                    self._budget, self._budget_state = budget, "read"
                elif self._budget_state != "read":
                    self._budget_failures += 1
                    waits = BUDGET_RETRY_S
                    self._budget_retry_at = (time.monotonic() + waits[self._budget_failures - 1]
                                             if self._budget_failures <= len(waits) else None)
                    self._budget_state = "failed"

    def roots(self):
        found = []
        for raw in self.configured_dirs:
            if not isinstance(raw, str) or not raw:
                continue
            try:
                path = local_path(raw, self.win)
                if path.is_dir() and path not in found:
                    found.append(path)
            except (OSError, ValueError):
                continue
        return found

    def recommendations(self, *, providers=None, displays=None):
        stamp = None
        # Packaged and source-tree installs with schema 1 profiles/catalog.json supersede recommended.json.
        path = self.win / "profiles/catalog.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, dict) and data.get("schema") == 1 \
                    and isinstance(data.get("version"), str) and CATALOG_VERSION.fullmatch(data["version"]) \
                    and isinstance(data.get("recommended"), list) \
                    and all(isinstance(item, dict) and isinstance(item.get("profile"), str)
                            for item in data["recommended"]) \
                    and (data.get("first_test") is None
                         or (isinstance(data["first_test"], dict)
                             and isinstance(data["first_test"].get("profile"), str))):
                if providers is not None:
                    providers.update(profile_providers(data.get("profiles")))
                if displays is not None and isinstance(data.get("profiles"), dict):
                    for stem, row in data["profiles"].items():
                        if isinstance(row, dict) and (display := preset_display(row.get("display"))):
                            displays[stem] = display
                return self._recommendation_entries(data)
        path = self.win / "libexec/brilliance/recommended.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                return {}
        elif self.checkout and (self.win / "tools/recommended_quants.py").is_file():
            # The checkout uses the same generator that creates the ZIP's recommended.json.
            generator_path = self.win / "tools/recommended_quants.py"
            inputs = [generator_path, self.win.parent / "README.md", self.win / "tools/profile-scope.json",
                      self.win / "libexec/repo-aliases.json", *sorted((self.win / "profiles").glob("*.yaml"))]
            stamps = []
            for source in inputs:
                try:
                    stamps.append((source, source.stat().st_mtime_ns))
                except OSError:
                    # An optional file may be missing or a checkout may be changing.
                    continue
            stamp = tuple(stamps)
            cached = self._checkout_recommendations
            if cached and cached[0] == stamp:
                return cached[1].copy()
            spec = importlib.util.spec_from_file_location("recommended_quants", generator_path)
            generator = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(generator)
            data, _ = generator.setup_list(self.win.parent)
        else:
            return {}
        return self._recommendation_entries(data, stamp)

    def _recommendation_entries(self, data, stamp=None):
        entries = {item["profile"]: item for item in data.get("recommended", [])}
        first = data.get("first_test")
        if isinstance(first, dict) and isinstance(first.get("profile"), str):
            entries.setdefault(first["profile"], {**first, "first_test": True})
        if stamp is not None:
            self._checkout_recommendations = stamp, entries.copy()
        return entries

    def profiles(self, recommendations=None, *, sources_out=None, budget=WAIT_FOR_BUDGET):
        """Every profile, with `budget` for its memory figures: by default the machine reading (Catalog.budget)."""
        if recommendations is None:
            recommendations = self.recommendations()
        if budget is WAIT_FOR_BUDGET:
            budget = self.budget
        items = {}
        for directory, prefix, source in profile_sources(self.win, self.user):
            for path in sorted(directory.glob("*.yaml")):
                name = prefix + path.stem
                recommendation = recommendations.get(name, {})
                title = recommendation.get("family")
                if not title:
                    try:
                        text = path.read_text(encoding="utf-8-sig")
                        if sources_out is not None:
                            sources_out[name] = text
                        title = profile_title(text, path.stem)
                    except (OSError, UnicodeError):
                        title = path.stem
                items[name] = Profile(path, title, source, recommendation.get("download_gib"), budget)
        titles = {name: profile.title for name, profile in items.items()}
        for name, profile in items.items():
            if profile.title == profile.path.stem and name != "sandbox":
                profile.title = fallback_title(name, titles) or profile.title
        # Keep the full source prefix. A local test can share a stem with a built-in.
        for name, profile in items.items():
            if profile.source != "Custom" and name.endswith("-stream"):
                profile.stream_base = name.removesuffix("-stream")
                base = items.get(profile.stream_base)
                if base:
                    profile.title, profile.download_gib = base.title, base.download_gib
        return items

    def profile_info(self, profile, roots, source=None, local_models=None, *, name=None, models_by_name=None):
        store = self.store_for(name)
        if store and store != self.download_root:
            roots = (*roots, Path(store))
        if source is None:
            source = profile.path.read_text(encoding="utf-8-sig")
        info = profile.info(roots, self.win, source, metadata=self.model_metadata)
        pool = info["host_pool_mib"]
        if info["gpus"] == 4 and info["entries"][0]["id"] == "deepseek-v4.1-flash":
            available = deepseek_tp4_ram(pool, info["entries"][0]["configured"])
            if available:
                info["profile_warning"] = f"{pool // 1024} GiB host pool. Allow {available} GiB available RAM."
        if (pool in (53248, 55296) and info["gpus"] == 4
                and info["entries"][0]["id"] == "nemochonk-flash-iq3r"):
            info["profile_warning"] = (f"{pool // 1024} GiB host pool. Allow "
                                       f"{102 if pool == 55296 else 100} GiB available RAM.")
        if profile.stream_base:
            info["stream_base"] = profile.stream_base
            info["profile_warning"] = "Expert streaming uses less pinned memory and can slow down generation."
        if models_by_name is None:
            if local_models is None:
                local_models = self.model_scan.catalog() if self.model_scan else []
            models_by_name = index_models(local_models)
        primary = next((d for d in info["downloads"] if d["kind"] == "model"), None)
        # The base release can share its filename with a newer, versioned release.
        # Neither revision can be inferred from a loose scanned basename.
        if primary and primary["file"] and self.model_metadata.versioned:
            repos = {repo.casefold() for repo in repo_names(self.win, primary["repo"])}
            if any(repo.casefold() in repos and file.casefold() == primary["file"].casefold()
                   for repo, _, file in self.model_metadata.versioned):
                info["revision_sensitive"] = True
        for entry in info["entries"]:
            if entry["detected"] or not entry["configured"].casefold().endswith(".rad"):
                continue
            if info.get("revision_sensitive"):
                continue
            leaf = entry["configured"].replace("\\", "/").split("/")[-1].casefold()
            matches = models_by_name.get(leaf, ())
            if len(matches) == 1:
                entry["detected"] = matches[0]["path"]
                entry["detected_bytes"] = matches[0]["bytes"]
        if primary:
            detected = info["entries"][0]["detected"]
            folder = Path(detected).parent if detected else None
            if not folder and store:
                folder = download_target(self.win, local_path(store, self.win), primary).path.parent
            info["missing_companions"], _ = companion_plan(
                source, info["downloads"], folder, store, self.win)
        return info

    def list(self, budget=None, reading=None):
        """The catalog, never waiting on the machine reading: by default it uses what is known now, and
        "memory_reading" says whether the memory figures come from it ("read"), may still ("reading") or not
        ("unavailable": host estimates)."""
        if reading is None:
            budget, reading = self.read_budget()
        roots = self.roots()
        models = self.model_scan.catalog() if self.model_scan else []
        models_by_name = index_models(models)
        # Provider hints describe the selected installation. An older package may have
        # different presets even when their names match Desktop's bundled catalog.
        providers = {} if self.model_metadata is load_model_catalog() else self.model_metadata.profile_providers.copy()
        displays = {}
        recommendations = self.recommendations(providers=providers, displays=displays)
        texts = {}
        entries = []
        for name, profile in self.profiles(recommendations, sources_out=texts, budget=budget).items():
            if name == "sandbox":
                continue
            try:
                info = self.profile_info(profile, roots, source=texts.get(name), name=name, models_by_name=models_by_name)
            except (OSError, ValueError):
                continue
            if len(info["entries"]) == 1:
                del info["generated_fetch"]
                if profile.source == "Built-in":
                    info.update(providers.get(name, {}))
                    # An older selected Server may reuse a stem with different settings.
                    # Only a source checkout falls back to Desktop's own index.
                    display = displays.get(name)
                    if not display and self.checkout:
                        display = preset_display(profile_index.describe(name))
                    if display:
                        info["display"] = display
                        if display.get("opt_in"):
                            info["opt_in"] = True
                recommended = name in recommendations and not recommendations[name].get("first_test")
                entries.append({"profile": name, "recommended": recommended and not info.get("stream_base") and not info.get("opt_in"), **info})
        drives = []
        if os.name == "nt":
            import ctypes
            drives = [d for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      if ctypes.windll.kernel32.GetDriveTypeW(d := f"{letter}:\\") in (2, 3)]
        family_and_variant(entries, recommendations, self.model_metadata.variants)
        names = {e["profile"] for e in entries}
        default = canonical_profile(self.default_profile)
        description = profile_index.describe(default) if default else None
        for stem in (self.default_profile, default, description["canonical"] if description else default):
            if f"custom/{stem}" in names:
                default = f"custom/{stem}"
                break
        return {"profiles": entries, "local_models": models, "roots": [str(r) for r in roots], "drives": drives,
                "default_profile": default, "download_root": self.download_root, "memory_reading": reading}


def browse(raw):
    folder = local_path(raw)
    if not folder.is_dir():
        raise ValueError("Choose an existing local folder.")
    entries = []
    for p in folder.iterdir():
        try:
            if p.is_dir():
                entries.append({"name": p.name, "path": str(p), "directory": True})
            elif p.suffix.lower() == ".rad" and p.is_file():
                entries.append({"name": p.name, "path": str(p), "directory": False,
                                "bytes": p.stat().st_size})
        except OSError:
            continue
    entries.sort(key=lambda x: (not x["directory"], x["name"].casefold()))
    return {"folder": str(folder), "parent": str(folder.parent), "entries": entries[:500],
            "more": len(entries) > 500}
