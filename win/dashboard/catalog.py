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
from pathlib import Path
from urllib.parse import quote

import repo_aliases


MODEL_ENTRY = re.compile(r"^ {2}([^\s#][^:]*):\s*(?:#.*)?$")
SETTING = re.compile(r"^ {4}([\w-]+):\s*(.*)$")
FETCH = re.compile(
    r"^[ \t]*#[ \t]*brilliance-fetch(?P<kind>-draft|-template|-sidecar|-adapter)?[ \t]*:"
    r"[ \t]*([\w.-]+/[\w.-]+)[ \t]+([\w./-]+)(?:[ \t]+([\w./-]+))?(?:[ \t]+(\[archived\]))?[ \t]*$", re.M
)
# A fact about the model file that Desktop shows with the profile and in its download review, with a link to
# the model card it comes from: "# brilliance-note: <Hugging Face URL> <text>".
NOTE = re.compile(r"^# brilliance-note: (https://huggingface\.co/[\w./-]+) (\S.{0,299})$", re.M)
DOCUMENTED_MODEL = re.compile(
    r"^# The model file: ([\w.-]+/[\w.-]+) on Hugging Face"
    r"(?: \(revision ([0-9a-f]{7,40})\))?", re.M
)
# memory: gpu-memory-mib caps what a profile asks of each card (the -16g layouts set 14336).
GPU_MEMORY = re.compile(r"^memory:[ \t]*(?:#.*)?\n(?:(?:[ \t]*#.*|[ \t]*|  .*)\n)*?  gpu-memory-mib:[ \t]*(\d+)", re.M)
# A pipeline stage profile (PP2xTP2): radiance refuses it as a plain server; tools/serve-pipe.ps1 starts it.
PIPELINE = re.compile(r"^[ \t]*#[ \t]*brilliance-env[ \t]*:.*\bRADIANCE_PIPE_REQUIRED=(?!0\b)\S", re.M)
# tools/serve-pipe.ps1 starts a pipeline profile as two stages (RADIANCE_PIPE_STAGE=0/2 and 1/2), each on the
# profile's own tp cards, so it uses stages x tp GPUs.
PIPE_STAGES = 2
PROCESS_PER_CARD = re.compile(r"^  process-per-card:\s*(true|false)\b", re.M | re.I)

HOST_RAM_FLOOR_MIB = 6144  # core/place/host_admit.h kHostRamFloor; core/ppc/job.h kDefaultFloor
HOST_MISC_MIB = 8192  # core/place/host_admit.h kHostMiscAllowance; core/ppc/job.h kLeaderMisc
PPC_FOLLOWER_MISC_MIB = 2048  # core/ppc/job.h kFollowerMisc
PPC_ROWS_MIB, PPC_FOLLOWER_ROWS_MIB = 32, 8  # core/ppc/job.h kRowsDownBytes, kRowsUpBytes


# The engine's machine report schema (core/ppc/supervise.h kReportSchema, kReportMajor). A report without
# "schema" is the legacy 1.0 layout; a newer minor only adds fields, which this reader ignores.
REPORT_SCHEMA = "brilliance.machine-report"
REPORT_MAJOR = 1
UTC_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?Z")
# Byte counts the Desktop passes on are integers in [0, 2^53): exact in JavaScript. Anything else is unknown.
SAFE_INTEGER = 2**53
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


def safe_size(value):
    """A byte count or other size in [0, 2^53), else None (unknown, never 0)."""
    return value if type(value) is int and 0 <= value < SAFE_INTEGER else None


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


def profile_title(source, stem):
    """A readable title from the profile's header comment; the file stem when the header has none."""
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
VARIANT_WORDS = {
    "eagle": "EAGLE drafter", "mtp": "MTP drafting", "df2": "DFlash2 drafter", "dflash2": "DFlash2 drafter",
    "dfly": "DFly drafter", "dspark": "DSpark drafter", "vision": "pictures", "16g": "16 GB cards",
    "b32": "bus 32 trimmed", "ppc": "process per card", "decode": "decode split", "oneproc": "one process",
    "looper": "Looper", "ktq": "KTQ", "pp2tp2": "PP2xTP2 pipeline", "fixed": "fixed draft", "hc": "",
    "wave4": "Wave 4 DSpark", "pearcenator": "Pearcenator prefill with DSpark",
    "pool36": "42 GiB BF16, no recording", "heat36": "42 GiB BF16, recorded experts",
    "cascade": "HC-Cascade (Looper)", "nodraft": "no drafting", "preview": "preview",
    "m555": "M555", "m595": "M595 v2.2", "iqr": "IQR",
}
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


def variant_words(word):
    lower = word.casefold()
    if lower in VARIANT_WORDS:
        return VARIANT_WORDS[lower]
    if re.fullmatch(r"\d+k", lower):
        return f"{lower[:-1]}K context"
    if re.fullmatch(r"batch\d+", lower):
        return f"batch {lower[5:]}"
    return word.upper() if re.search(r"\d", word) else word


def family_and_variant(entries, recommendations):
    """Each catalog entry's family and a short variant label for Local Models' All list.

    The family follows README by model stem or title prefix (a "…, 16 GB cards" family
    joins its model's family), else the entry's own title. The label says what sets the entry apart from
    the family's recommended profile (or its shortest-named one): the extra words of its name, plus the
    feature words it carries ("EAGLE drafter", "process per card"); else the rest of its title
    ("IQR-V4 u3"); else the features it lacks ("without MTP drafting"). The recommended one has none."""
    families = sorted({re.sub(r",\s*16 GB cards$", "", r["family"]) for r in recommendations.values()
                       if r.get("family")}, key=len, reverse=True)
    # Variant headers can use a vendor prefix or a short name. Match the same
    # model and parameter count by profile stem before falling back to its title.
    stems = re.compile(r"^(muse-glimmer-1\.5-30b|nemotron-bolt-(?:74b|e4b)|hy41|hy4|ling-sante|"
                       r"ernie55|qwen4-35b|nemochonk-(?:nano|flash))(?:-|$)")
    by_stem = {m[1]: re.sub(r",\s*16 GB cards$", "", r["family"])
               for name, r in recommendations.items() if r.get("family") and (m := stems.match(name))}
    members = {}
    for item in entries:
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
                label = VARIANT_WORDS["16g"] if "16g" in words else ""
            elif item["profile"].removeprefix("red/").startswith("nemochonk-flash-pruned-"):
                quant = "IQ3R GPTQ" if "gptq" in words else "IQ3R-S"
                label = f"Pruned {quant}" + (" · " + VARIANT_WORDS["b32"] if "b32" in words else "")
            elif item["profile"] in ("muse-glimmer-1.5-30b-ktq-1card", "muse-glimmer-1.5-30b-ktq-2card"):
                label = "KTQ · M500" if "1card" in words else "KTQ · H650"
            elif item["profile"] == "deepseek41-4card-pearcenator":
                label = VARIANT_WORDS["pearcenator"]
            elif item["profile"] != base:
                known = set(stem_words(base))
                extra = [variant_words(w) for w in words
                         if not CARD_WORD.fullmatch(w) and (w not in known or w.casefold() in FEATURES or w.startswith("batch"))]
                label = " · ".join(dict.fromkeys(w for w in extra if w))
                if not label and item["title"].casefold().startswith(family.casefold()):
                    label = item["title"][len(family):].strip(" ,+·-")
                if not label:
                    lacks = [variant_words(w) for w in stem_words(base)
                             if w.casefold() in FEATURES and w not in words]
                    label = "without " + ", ".join(dict.fromkeys(w for w in lacks if w)) if lacks else ""
            if item["profile"].startswith("red/") and "b32" in words:
                # A trimmed variant can share its quantization with the base
                # while a second trimmed file in the group lacks that word.
                for word in words:
                    if re.fullmatch(r"iq\d*r", word) and variant_words(word) not in label:
                        label = f"{variant_words(word)} · {label}"
            if item["profile"].startswith("red/") and any(
                    other["profile"] == item["profile"][4:] for other in group):
                label = " · ".join(filter(None, (label, "local test")))
            item["variant"] = label


# A profile can be present without a setup recommendation. Only apply the hint to the pinned revision and file.
BUILTIN_BYTES = {
    ("33ce285c5efb83f2dd819afb6ad4d589d76ae9ff", "Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad"): 215406645248,
    ("3a006e789ba65bf03668cd455ec4e477ed02da71", "hy41-flash-iqr-v4-4.66bpw.rad"): 164831170560,
    ("bbfe74f8c95c39353072cc727fd380566df14641", "hy41-flash-ktq-m350.rad"): 161565141384,
    ("40b413d454d254c9ee8747bb3e6ec3e3d74af52f", "ornith-1.5-9b-iq8r.rad"): 11501137920,
    ("56f4a30001c89cef3c8cda023dea960d8818c090", "ornith-1.5-35b-a3b-w4a8.rad"): 21203038208,
    ("e1eca628d2c9b855d82e0e402a0f1e2d1c54f49e", "inkling-2-mini-iq4r-v4.rad"): 15496360448,
    ("472a709314553e215275d34685f6848e42a4b6e3", "nemotron-3.5-bolt-e4b-i8g.rad"): 13797441536,
    ("11bc838b60d36f8c5e60165e7e9f05cba9570017", "nemochonk-nano-iq2r-xl-df2.rad"): 36871710720,
    ("6e0e1ad31e24051eb59482c971890188511fae0e", "nemochonk-flash-422b-pruned-iq3r-gptq.rad"): 177944342528,
    ("16fc920c6f5c94c0a53bae26ee6de13d23841b5d", "muse-glimmer-1.5-30b-ktq-v1-m555-dflash2.rad"): 27466985472,
    ("a2ace7fe31e40f991c7fb1d3c4606fa56e6c86c4", "muse-glimmer-1.5-30b-ktq-v1-m595-dflash2.rad"): 28646588416,
    ("a9a26d7b790a1c94ff9f315a5e392419c22c1d29", "nemochonk-flash-422b-iq3r-s-pruned.rad"): 172288323584,
    ("50f2f4ff3e0e54f6613e276d434c31243bd34371", "deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad"): 253613703168,
    ("65e6540f35e0cd196385f21a917ae71ea6d92256", "nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad"): 54690541568,
    ("9974d467bb246b76f7f2783e1abf1f70a88e7268", "v1-next/nemochonk-nano-95b-a7b-preview-ktq-v1-next-m382.rad"): 54287888384,
    ("68675b76221ad90de109982d763fd0b489ea6e60", "nemochonk-flash-422b-a24b-preview-iq8r.rad"): 246696266440,
}


def download_info(kind, repo, rev, filename):
    return {"kind": kind, "repo": repo, "revision": rev, "file": filename,
            "url": f"https://huggingface.co/{repo}/tree/{quote(rev, safe='')}"}


def scalar(value):
    return re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("\"'")


INTEGRATED_MEMORY = 2 * 1024**3
# AMD's names for integrated graphics: "AMD Radeon(TM) Graphics", "Radeon 890M Graphics", "Radeon Vega 8".
INTEGRATED_NAME = re.compile(r"radeon\s*(?:\(tm\)\s*)?(?:graphics|\d{3,4}m\b|vega\b)", re.I)


def integrated_adapter(name, memory, known=True):
    """Whether an adapter is integrated graphics. Windows records only the dedicated carve-out, and an
    APU's can be exactly 2 GiB, so 2 GiB or less counts as integrated, as does no dedicated memory at all
    (shared system memory only) and an integrated-graphics name. When the driver key couldn't be read
    (known False), a card isn't hidden just because its memory is unknown."""
    if INTEGRATED_NAME.search(name or ""):
        return True
    if memory is None:
        return known
    return memory <= INTEGRATED_MEMORY


def windows_adapters():
    """Read the present PCI display devices from SetupAPI without loading HIP."""
    if os.name != "nt":
        return []
    import ctypes
    import uuid
    import winreg
    from ctypes import wintypes as win

    class Info(ctypes.Structure):
        _fields_ = [("size", win.DWORD), ("guid", ctypes.c_ubyte * 16),
                    ("device", win.DWORD), ("reserved", ctypes.c_void_p)]

    api = ctypes.WinDLL("setupapi")
    guid = (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID("4d36e968-e325-11ce-bfc1-08002be10318").bytes_le)
    api.SetupDiGetClassDevsW.argtypes = (ctypes.c_void_p, win.LPCWSTR, win.HWND, win.DWORD)
    api.SetupDiGetClassDevsW.restype = win.HANDLE
    api.SetupDiEnumDeviceInfo.argtypes = (win.HANDLE, win.DWORD, ctypes.POINTER(Info))
    api.SetupDiGetDeviceRegistryPropertyW.argtypes = (win.HANDLE, ctypes.POINTER(Info), win.DWORD,
        ctypes.POINTER(win.DWORD), ctypes.c_void_p, win.DWORD, ctypes.POINTER(win.DWORD))
    api.SetupDiDestroyDeviceInfoList.argtypes = (win.HANDLE,)
    group = api.SetupDiGetClassDevsW(guid, None, None, 2)  # DIGCF_PRESENT
    if group == ctypes.c_void_p(-1).value:
        return []

    def prop(info, code):
        buffer = ctypes.create_string_buffer(4096)
        size = win.DWORD()
        if api.SetupDiGetDeviceRegistryPropertyW(group, ctypes.byref(info), code, None,
                                                 buffer, len(buffer), ctypes.byref(size)):
            return buffer.raw[:size.value]
        return b""

    def description(info, code):
        return prop(info, code).decode("utf-16-le", "replace").rstrip("\0")

    devices = []
    try:
        for index in range(256):
            info = Info(size=ctypes.sizeof(Info))
            if not api.SetupDiEnumDeviceInfo(group, index, ctypes.byref(info)):
                break
            hardware = description(info, 1)
            bus = prop(info, 0x15)
            if not hardware.upper().startswith("PCI\\VEN_1002&") or len(bus) != 4:
                continue
            name = description(info, 0xC) or description(info, 0) or "AMD display adapter"
            name = name.rsplit(";", 1)[-1]
            memory = None
            known = False
            driver = description(info, 0x9)
            if driver:
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                        r"SYSTEM\CurrentControlSet\Control\Class" + "\\" + driver) as key:
                        known = True
                        memory, _ = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")
                        if isinstance(memory, bytes):
                            memory = int.from_bytes(memory, "little")
                except OSError:
                    pass
            memory = memory if type(memory) is int and memory > 0 else None
            devices.append({"bus": int.from_bytes(bus, "little"), "name": name,
                            "bytes": memory, "integrated": integrated_adapter(name, memory, known)})
    finally:
        api.SetupDiDestroyDeviceInfoList(group)
    return sorted(devices, key=lambda item: item["bus"])


def models_in(lines):
    """The block layout also read by serve.ps1. Leave YAML validation to Radiance."""
    in_models = False
    start = None
    for i, line in enumerate([*lines, "end:"]):
        if re.match(r"^[\w-]+:", line):
            if start is not None:
                yield start, i
                start = None
            in_models = line.split(":", 1)[0] == "models"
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


def companion_plan(text, downloads, folder, store, win, drafting="default"):
    """Mirror serve.ps1's single-entry lookup, including the different sidecar/template priority.
    Return ordered hfget calls and the local files that replace transfers."""
    lines = text.splitlines()
    (start, end), = models_in(lines)
    options = {m[1]: scalar(m[2]) for line in lines[start + 1:end]
               if (m := re.fullmatch(r"\s{3,}([\w-]+)\s*:\s*(.*)", line))}
    missing, resolved = [], {}

    def existing(raw, pair=False):
        try:
            path = local_path(raw, win)
            if path.is_file() and (not pair or path.with_suffix(".json").is_file()):
                return path
        except (OSError, ValueError):
            pass
        return None

    for kind, key in COMPANIONS.items():
        value = options.get(key, "")
        if not value or (kind != "template" and value.lower() == "none"):
            continue
        if kind == "draft" and drafting == "off":
            continue
        adapter = kind == "adapter"
        if adapter and (value.lower() == "off" or options.get("looper-mode", "").lower() == "off"):
            continue
        sources = [d for d in downloads if d["kind"] == kind]
        source = sources[0] if sources else None
        found = existing(value, adapter)
        if not found and adapter and source and source["file"]:
            # These are Get-AdapterRoots, not arbitrary scan folders.
            roots = [store, win / "user/models", win / "models"]
            hf = re.split("/hf/", value.replace("\\", "/"), maxsplit=1, flags=re.I)
            if len(hf) == 2:
                roots.append(Path(hf[0] + "/hf"))
            if folder and len(folder.parents) >= 2:
                roots.append(folder.parents[1])
            names = repo_aliases.names(source["repo"])
            for root in roots:
                if root:
                    found = existing(Path(root) / names[0] / source["file"], True)
                    # A renamed repository (repo_aliases): the same file under an old name's folder.
                    for old in names[1:]:
                        if not found and repo_aliases.checked(Path(root) / old, old, source["file"]):
                            found = existing(Path(root) / old / source["file"], True)
                    if found:
                        break
        if not found and not adapter:
            beside = folder / value.replace("\\", "/").split("/")[-1] if folder and kind != "draft" else None
            if beside and kind == "template":
                found = existing(beside)
            if not found and store and source and source["file"]:
                # A complete fetch under any name of a renamed repository, the current name first.
                dest = repo_aliases.held_folder(store, source["repo"], source["file"])
                if dest:
                    found = existing(dest / source["file"])
            if not found and beside and kind == "sidecar":
                found = existing(beside)
        if found:
            resolved[kind] = found
            if adapter:
                resolved["adapter_json"] = found.with_suffix(".json")
        else:
            missing.extend(sources)
    return missing, resolved


@dataclass
class Profile:
    path: Path
    title: str
    source: str
    download_gib: float | None
    budget: dict | None = None

    def info(self, roots, win, source=None):
        lines = (self.path.read_text(encoding="utf-8-sig") if source is None else source).splitlines()
        entries = []
        text = "\n".join(lines)
        downloads = []
        generated_fetch = None
        if self.source != "Custom":
            for match in FETCH.finditer(text):
                kind, repo, rev, name, archived = match.groups()
                downloads.append(download_info((kind or "-model")[1:], repo, rev, name))
                if archived and not kind:
                    downloads[-1]["unavailable"] = "Not downloadable: the source repository is archived. Use a local copy."
                # A Looper adapter is read with its same-stem .json (serve.ps1 fetches both).
                if kind == "-adapter" and name and name.endswith(".safetensors"):
                    downloads.append(download_info("adapter", repo, rev, name[:-len(".safetensors")] + ".json"))
        primary = next((x for x in downloads if x["kind"] == "model"), None)
        for start, end in models_in(lines):
            options = {m[1]: scalar(m[2]) for s in lines[start + 1:end]
                       if (m := SETTING.fullmatch(s))}
            target = options.get("model", "")
            selected = None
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
                try:
                    selected = local_path(target, win)
                    if not selected.is_file():
                        selected = None
                except (OSError, ValueError):
                    pass
                if selected is None:
                    # A renamed repository (repo_aliases): the configured path's file under its other name.
                    renamed = repo_aliases.copy_under_other_name(target)
                    try:
                        selected = local_path(renamed) if renamed else None
                    except (OSError, ValueError):
                        selected = None
                if selected is None:
                    candidates = []
                    # The repository layout is more specific than a same-named root file.
                    repo_file = target.replace("\\", "/").split("/hf/", 1)
                    for root in roots:
                        if primary:
                            names = repo_aliases.names(primary["repo"])
                            candidates.append(root / names[0] / (primary["file"] or filename))
                            candidates.extend(root / old / (primary["file"] or filename) for old in names[1:]
                                              if repo_aliases.checked(root / old, old, primary["file"] or filename))
                        if len(repo_file) == 2:
                            candidates.append(root / repo_file[1])
                        candidates.append(root / filename)
                    for p in candidates:
                        try:
                            candidate = local_path(p)
                            if candidate.is_file():
                                selected = candidate
                                break
                        except (OSError, ValueError):
                            continue
            model = MODEL_ENTRY.fullmatch(lines[start])[1].strip("\"'")
            try:
                detected_bytes = selected.stat().st_size if selected is not None else None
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
        pinned_size = (BUILTIN_BYTES.get((primary["revision"], primary["file"]))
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
        pool = None
        prefix = 0
        try:
            host_bytes = self.switch_host_bytes(text) if len(entries) == 1 else None
            if len(entries) == 1:
                pool = int(options.get("host-pool-mib", 0))
                prefix = int(options.get("prefix-cache-mib", 0))
        except (ValueError, TypeError):
            host_bytes = None
        cap = GPU_MEMORY.search(text + "\n")
        pipeline = bool(PIPELINE.search(text))
        ranks = profile_gpus(entries[0]["defaults"].get("tp", 1) if entries else 1, False)
        try:
            ppc = len(entries) == 1 and self.split(text, options)
        except (ValueError, TypeError):
            ppc = False
        visible = 1 if ppc else ranks
        room = self.budget["rooms"].get(visible) if self.budget else None
        note = NOTE.search(text)
        return {"title": self.title, "source": self.source, "entries": entries,
                "note": {"url": note[1], "text": note[2]} if note else None, "host_bytes": host_bytes,
                "host_estimated": self.budget is None, "host_pool_mib": pool, "prefix_cache_mib": prefix,
                "pin_room": room, "pin_ranks": ranks if ppc else 1,
                "download_gib": download_gib,
                "gpu_memory_mib": int(cap[1]) if cap else None,
                "mesh": bool(re.search(r"(?m)^# brilliance-plugin: mesh\s*$", text)),
                "pipeline": pipeline,
                # Every card count the dashboard shows or checks (the GPU picker, Discover's fit) reads this.
                "gpus": profile_gpus(ranks, pipeline),
                "downloads": downloads if primary and len(entries) == 1 else [],
                "missing_companions": [],
                "generated_fetch": generated_fetch}

    def split(self, source, options):
        """Whether the engine serves this with one process a card. `process-per-card: auto`, the default,
        does when the pinned pools alone are more than one process may pin (core/ppc/choose.cpp). What it
        settles by a plan of the model reads as one process here."""
        said = PROCESS_PER_CARD.search(source)
        if said:
            return said[1].lower() == "true"
        ranks = int(options.get("tp", 1))
        room = self.budget["rooms"].get(ranks) if self.budget else None
        pinned = sum(int(options.get(key, 0)) for key in ("host-pool-mib", "prefix-cache-mib")) << 20
        return ranks > 1 and room is not None and pinned > room

    def switch_host_bytes(self, source):
        """Estimate explicit host tiers and engine allowances, without touching a GPU."""
        lines = source.splitlines()
        (start, end), = models_in(lines)
        options = {match[1]: scalar(match[2]) for line in lines[start + 1:end]
                   if (match := SETTING.fullmatch(line))}
        tiers = sum(int(options.get(key, 0)) for key in ("host-pool-mib", "expert-ram-mib", "prefix-cache-mib"))
        ppc = self.split(source, options)
        followers = max(0, int(options.get("tp", 1)) - 1) if ppc else 0
        if self.budget is None:
            floor = HOST_RAM_FLOOR_MIB << 20
            misc = (HOST_MISC_MIB + followers * PPC_FOLLOWER_MISC_MIB) << 20
        else:
            floor = self.budget["ppc_floor" if ppc else "floor"]
            misc = self.budget["leader_misc" if ppc else "misc"] + followers * self.budget["follower_misc"]
        if followers:
            misc += (PPC_ROWS_MIB + followers * PPC_FOLLOWER_ROWS_MIB) << 20
        return max(floor, int(options.get("host-headroom-mib", 0)) << 20) + (tiers << 20) + misc

    def tuned(self, source, context, parallel):
        lines = source.splitlines()
        entries = list(models_in(lines))
        if len(entries) != 1:
            raise ValueError("Model overrides require a single-model profile.")
        start, end = entries[0]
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
        return "\n".join(lines) + "\n"


def index_models(models):
    """Preserve duplicate names so only unambiguous files are auto-selected."""
    by_name = {}
    for item in models:
        by_name.setdefault(item["name"].casefold(), []).append(item)
    return by_name


def canonical_profile(name):
    """Accept saved names from before the built-in profiles shared a directory."""
    if isinstance(name, str) and re.fullmatch(r"experimental[\\/][a-zA-Z0-9][a-zA-Z0-9._-]*", name):
        stem = name[13:]
        return stem + "-legacy" if stem == "hy4-2card-m300-batch2048" else stem
    return name


def canonical_profile_map(mapping):
    """Rekey a profile-keyed mapping to canonical names; a canonical (new) key wins over legacy aliases."""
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


class Catalog:
    def __init__(self, win, user, configured_dirs=(), desktop=False, exe=None):
        self.win = win
        self._checkout_recommendations = None
        self.exe = exe
        self.model_scan = None
        settings = {}
        try:
            value = json.loads((user / "settings.json").read_text(encoding="utf-8-sig"))
            if isinstance(value, dict):
                settings = value
        except (OSError, ValueError):
            pass
        profile = settings.get("profile_default")
        self.default_profile = canonical_profile(profile) if isinstance(profile, str) else None
        default = os.environ.get("LOCALAPPDATA")
        default = str(Path(default) / "radiance" / "hf") if default else ""
        xdg = os.environ.get("XDG_CACHE_HOME")
        cache = str(Path(xdg) / "radiance" / "hf") if xdg else default
        self.download_root = (os.environ.get("BRILLIANCE_HF_CACHE") or settings.get("model_dir")
                              or (str(user / "models") if desktop else cache))
        self.configured_dirs = (*configured_dirs, self.download_root, cache,
                                str(user / "models"), str(win / "models"))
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

    def recommendations(self):
        stamp = None
        path = self.win / "libexec/brilliance/recommended.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                return {}
        elif (self.win / "tools/recommended_quants.py").is_file():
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
        sources = (
            (self.win / "profiles", "", "Built-in"),
            (self.win / "profiles" / "red", "red/", "Local test"),
            (self.user / "profiles", "custom/", "Custom"),
        )
        for directory, prefix, source in sources:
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
        return items

    def profile_info(self, profile, roots, source=None, local_models=None, *, name=None, models_by_name=None):
        store = self.store_for(name)
        if store and store != self.download_root:
            roots = (*roots, Path(store))
        if source is None:
            source = profile.path.read_text(encoding="utf-8-sig")
        info = profile.info(roots, self.win, source)
        pool = info["host_pool_mib"]
        u2fast_ram = {36864: 98, 45056: 90, 43008: 80, 53248: 90}
        if (pool in u2fast_ram and info["gpus"] == 4
                and info["entries"][0]["id"] == "deepseek-v4.1-flash"):
            available = u2fast_ram[pool]
            info["profile_warning"] = f"{pool // 1024} GiB host pool. Allow {available} GiB available RAM."
        if (pool == 32768 and info["gpus"] == 4
                and Path(info["entries"][0]["configured"]).name == "deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad"):
            info["profile_warning"] = "32 GiB host pool. Allow 78 GiB available RAM."
        if (pool in (53248, 55296) and info["gpus"] == 4
                and info["entries"][0]["id"] == "nemochonk-flash-iq3r"):
            info["profile_warning"] = (f"{pool // 1024} GiB host pool. Allow "
                                       f"{102 if pool == 55296 else 100} GiB available RAM.")
        if models_by_name is None:
            if local_models is None:
                local_models = self.model_scan.catalog() if self.model_scan else []
            models_by_name = index_models(local_models)
        for entry in info["entries"]:
            if entry["detected"] or not entry["configured"].casefold().endswith(".rad"):
                continue
            leaf = entry["configured"].replace("\\", "/").split("/")[-1].casefold()
            matches = models_by_name.get(leaf, ())
            if len(matches) == 1:
                entry["detected"] = matches[0]["path"]
                entry["detected_bytes"] = matches[0]["bytes"]
        if info["downloads"]:
            detected = info["entries"][0]["detected"]
            info["missing_companions"], _ = companion_plan(
                source, info["downloads"], Path(detected).parent if detected else None, store, self.win)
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
        recommendations = self.recommendations()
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
                entries.append({"profile": name, "recommended": name in recommendations and not recommendations[name].get("first_test"), **info})
        drives = []
        if os.name == "nt":
            import ctypes
            drives = [d for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      if ctypes.windll.kernel32.GetDriveTypeW(d := f"{letter}:\\") in (2, 3)]
        family_and_variant(entries, recommendations)
        names = {e["profile"] for e in entries}
        custom = f"custom/{self.default_profile}"
        default = custom if custom in names else self.default_profile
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
