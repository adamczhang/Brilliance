"""Discover: two short lists of Hugging Face repos that hold Radiance .rad containers.

Where the results come from. The Hub has no complete index of .rad files, so Discover asks a fixed,
small set of model listings (QUERIES below): repos tagged `radiance`, by downloads and by likes;
name searches for `radiance`, `iqr-v4` and `iq8r`; and the repos of three publishers whose files
Brilliance's own profiles fetch. Every listing asks for the repo's file names, and a repo stays only
when one of them is a `.rad` container (or a `.rad.part-NN` set). A repo none of these listings
returns is missing from Discover, even when it holds a container. The two lists are the ten repos
with the most downloads (the Hub's figure for the last 30 days) and the ten with the most likes, in
that order. File sizes come from one more request per listed repo (at most 20). One refresh makes
at most MAX_CALLS (28) requests, all anonymous: no token, no cookie, a generic User-Agent.

When. The Hub is contacted only when the user opens Discover or presses Refresh, never at start or
in the background. Results are cached for an hour in the app's data folder; Refresh within
REFRESH_FLOOR seconds of the last request reuses the cache.

Untrusted input. Everything the Hub returns is validated, capped and reduced to plain fields here.
Model cards are never read. Repo and file names must match what the fetcher accepts.

Hints. The fit badge is a hint, not a promise. The architecture comes from the repo and file names
and the Hub's tags (FAMILIES), matched against the architecture plugins this Brilliance ships; no
match is shown as unknown. The size check is a rough rule (needed_bytes): file size x 1.1 + 2 GiB for
KV cache and runtime, against the VRAM of the detected discrete cards; for a file a shipped profile
fetches, that profile's card count instead. A community container is paired only with a shipped
profile of the same family and, when both names give one, the same parameter count (SCALE).
"""

import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import repo_aliases
from catalog import profile_gpus
from user_data import store_json

HUB = "https://huggingface.co"
USER_AGENT = "Brilliance-Desktop"
TTL = 3600
REFRESH_FLOOR = 30
TIMEOUT = 10
MAX_RESPONSE = 8 << 20
TOP = 10
LIMIT = 100
MAX_DETAILS = 2 * TOP
EXPAND = ("siblings", "downloads", "likes", "lastModified", "sha", "tags", "gated", "private", "disabled")
QUERIES = (
    {"filter": "radiance", "sort": "downloads"},
    {"filter": "radiance", "sort": "likes"},
    {"search": "radiance", "sort": "downloads"},
    {"search": "iqr-v4", "sort": "likes"},
    {"search": "iq8r", "sort": "downloads"},
    {"author": "StillDeadcode", "sort": "likes"},
    {"author": "keptn", "sort": "downloads"},
    {"author": "dad-vibes", "sort": "likes"},
)
MAX_CALLS = len(QUERIES) + MAX_DETAILS

REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
# The file names serve.ps1's brilliance-fetch line and catalog.FETCH both accept: no spaces, no
# '..' segment, no leading slash.
FILE = re.compile(r"(?!.*(?:^|/)\.\.(?:/|$))[\w.-][\w./-]{0,250}\.rad", re.I)
PART = re.compile(r"(.+\.rad)\.part-(\d{1,4})", re.I)
SHA = re.compile(r"[0-9a-f]{40}")
# A drafter or weight sidecar ships as a .rad of its own beside (or without) the model.
# Shipped profiles also name the drafters and sidecars they fetch (profile_facts).
# A parameter count in a name (31b, 35b-a3b's 35b, 1.5-9b's 9b), to pair a container with a
# profile of the same model size.
SCALE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?b)(?![a-z0-9])")
COMPANION = re.compile(r"sidecar|drafter|(?<![a-z])draft(?![a-z])", re.I)
WHEN = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z")
TAG = re.compile(r"[\w.:/+-]{1,100}")
COUNT_CAP = 10**12
SIZE_CAP = 1 << 50
GIB = 1 << 30
MIN_CARD = 4 * GIB  # smaller adapters (integrated GPUs) never count as a card for the hints

# Model families, most specific first: (key, label, pattern, plugins). A family is served when any
# of its plugins is in this build. Pairing a community container with a shipped profile needs the
# same family, not only the same plugin (Qwen4-35B and Flash-Next share one).
FAMILIES = (
    ("ornith-1.5", "Ornith 1.5", r"ornith[-_. ]?1[._-]?5", ("qwen35_fp8", "qwen35_bf16")),
    ("relicy2k", "Relic-Y2K-20B-Chat", r"(?:relic|chat)[-_. ]?y2k", ("relicy2k",)),
    ("flashnext", "Qwen3.8-Flash-Next", r"qwen[-_. ]?3\.?8[-_. ]?(?:next[-_. ]?flash|flash[-_. ]?next)|flash[-_. ]?next",
     ("qwen4exp_fp8",)),
    ("qwen4-35b", "Qwen4-35B-A3B", r"qwen[-_. ]?4[-_. ]?35b|qwen4[-_]moe", ("qwen4exp_fp8", "qwen4_ktq")),
    ("qwen4", "Qwen4", r"qwen[-_. ]?4(?![\d.])|qwen4exp", ("qwen4exp_fp8", "qwen4_ktq")),
    ("qwen3-vl", "Qwen3-VL", r"qwen[-_. ]?3[-_. ]?vl", ("qwen3vl",)),
    ("qwen3-asr", "Qwen3-ASR", r"qwen[-_. ]?3[-_. ]?asr", ("qwen3asr_bf16",)),
    ("qwen3-embed", "Qwen3 Embedding", r"qwen[-_. ]?3[-_. ]?(?:embed|rerank)", ("qwen3_embed",)),
    ("qwen-image", "Qwen-Image", r"qwen[-_. ]?image", ("qwenimage21", "qwenimageeditplus")),
    ("qwen27", "Qwen3.8-27B", r"qwen[-_. ]?3\.?8[-_. ]?27b|qwen27", ("qwen35_bf16", "qwen35_fp8")),
    ("qwen35", "Qwen3.5 / 3.6 / 3.8", r"qwen[-_. ]?3\.?[568](?!\d)|qwen3[568](?!\d)", ("qwen35_bf16", "qwen35_fp8")),
    ("embeddinggemma", "EmbeddingGemma", r"embedding[-_. ]?gemma", ("embgemma2",)),
    ("gemma4", "Gemma 4", r"gemma[-_. ]?4", ("gemma4", "gemma4_bf16")),
    ("gemma3", "Gemma 3", r"gemma[-_. ]?3|translategemma", ("gemma3",)),
    ("glm5", "GLM-5.3-Flash", r"glm[-_. ]?5", ("glm5next",)),
    ("deepseek41", "DeepSeek-V4.1", r"deepseek", ("deepseek41",)),
    ("ernie55", "ERNIE-5.5", r"ernie", ("ernie55",)),
    ("gptoss", "GPT-OSS", r"gpt[-_. ]?oss", ("gptoss",)),
    ("ling", "Ling 3.0", r"(?<![a-z])ling[-_. ]?3|bailing", ("bailing_hybrid", "bailing_ktq")),
    ("nemosand-nano", "NemoSand Nano", r"nemo[-_. ]?sand", ("nemosand",)),
    ("nemochonk-flash", "NemoChonk Flash", r"nemo[-_. ]?chonk[-_. ]?flash", ("mistrallarge5",)),
    ("nemochonk-nano-ktq", "NemoChonk Nano KTQ", r"nemo[-_. ]?chonk[-_. ]?nano\S*[-_. ](?:ktq|exl3)",
     ("nemochonk_ktq",)),
    ("nemochonk-nano", "NemoChonk Nano", r"nemo[-_. ]?chonk[-_. ]?nano|mistral[-_. ]?large[-_. ]?5",
     ("mistrallarge5",)),
    ("nemotron-embed", "Nemotron Embed", r"nemotron[-_. \w]*(?:embed|rerank)", ("nemotron35_embed",)),
    ("nemotron-cascade", "Nemotron Cascade 3", r"(?<!hc[-_. ])cascade[-_. ]?3(?![\d.])|nmcasc", ("nemotronh", "nemotronnano")),
    ("nemotron", "Nemotron 3.5 Bolt", r"nemotron", ("nemotronh",)),
    ("flint", "Flint", r"(?<![a-z])flint", ("flint",)),
    ("inkling2", "Inkling 2", r"inkling", ("inkling2",)),
    ("museglimmer", "Muse Glimmer", r"muse[-_. ]?glimmer", ("museglimmer",)),
    ("minicpm", "MiniCPM", r"minicpm", ("llama_fp8",)),
    ("llama", "LLaMA", r"llama", ("llama_fp8",)),
    ("spark", "Spark X2.6", r"spark[-_. ]?x?2", ("spark25_bf16",)),
    ("lfm", "LFM", r"lfm[-_. ]?[23]", ("lfm2_bf16", "lfm3_bf16")),
    # Same architecture, different weights and drafting support. Never offer Hy4's DFly preset for Hy4.1.
    ("hy41-ktq", "Hy4.1 Flash KTQ", r"^(?=.*ktq).*(?<![a-z])(?:hy[-_. ]?v?|hunyuan[-_. ]?)4[-_. ]?1(?!\d)", ("hyv4flash_ktq",)),
    ("hy41", "Hy4.1 Flash", r"(?<![a-z])(?:hy[-_. ]?v?|hunyuan[-_. ]?)4[-_. ]?1(?!\d)", ("hyv4flash",)),
    ("hy4", "Hy4-flash", r"(?<![a-z])hy[-_. ]?v?4|hunyuan[-_. ]?4", ("hyv4flash",)),
    ("hy-memory", "Hy-Memory", r"hy[-_. ]?memory|hyv3", ("hyv3",)),
    ("hunyuan3d", "Hunyuan3D", r"hunyuan[-_. ]?3d", ("hunyuan3d2",)),
    ("raon", "Raon-1", r"raon", ("raon1mini",)),
    ("mistral", "Mistral", r"mistral|ministral", ("mistral3",)),
    ("flux3", "FLUX.3", r"flux", ("flux3",)),
    ("krea2", "Krea 2", r"krea", ("krea2",)),
    ("sdxl", "Stable Diffusion XL", r"sdxl|illustrious|noobai|pony", ("sdxl",)),
    ("ltx", "LTX", r"(?<![a-z])ltx", ("ltx2",)),
    ("wan", "Wan 2.2", r"(?<![a-z])wan[-_. ]?2", ("wan",)),
    ("ideogram", "Ideogram", r"ideogram", ("ideogram46",)),
    ("ming3tts", "Ming-3.0-TTS", r"ming[-_. ]?3", ("ming3tts",)),
    ("breeze", "Breeze-TTS", r"breeze", ("breeze",)),
)
FAMILY_PATTERNS = tuple((key, label, re.compile(pattern), plugins) for key, label, pattern, plugins in FAMILIES)


class HubError(Exception):
    """The Hub could not be reached or answered something unusable."""


def hub_get(url):
    """Fetch one JSON document anonymously. Proxies come from the environment as for any app."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = response.read(MAX_RESPONSE + 1)
    except (OSError, ValueError, urllib.error.URLError) as error:
        raise HubError(str(getattr(error, "reason", error)) or type(error).__name__) from None
    if len(data) > MAX_RESPONSE:
        raise HubError("The Hub's answer was larger than expected.")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HubError("The Hub's answer was not readable.") from None


def listing_url(query):
    params = [*query.items(), ("direction", "-1"), ("limit", str(LIMIT)),
              *(("expand[]", name) for name in EXPAND)]
    return f"{HUB}/api/models?{urllib.parse.urlencode(params)}"


def detail_url(repo):
    return f"{HUB}/api/models/{urllib.parse.quote(repo, safe='/')}?blobs=true"


def count(value):
    return min(value, COUNT_CAP) if type(value) is int and value >= 0 else 0


def size(value):
    return value if type(value) is int and 0 <= value <= SIZE_CAP else None


def containers(names, sizes=None):
    """The .rad containers among a repo's file names. A .rad.part-NN set counts as one container and
    is fetchable only as the fetcher accepts it: numbered from 0 without a gap, with SHA256SUMS."""
    sizes = sizes or {}
    plain, parts = {}, {}
    for name in names:
        if FILE.fullmatch(name):
            plain[name] = size(sizes.get(name))
        elif (match := PART.fullmatch(name)) and FILE.fullmatch(match[1]):
            parts.setdefault(match[1], {})[int(match[2])] = size(sizes.get(name))
    found = [{"file": name, "bytes": value, "parts": 0, "joinable": True} for name, value in plain.items()]
    sums = "SHA256SUMS" in names
    for name, pieces in parts.items():
        if name in plain:
            continue
        numbers = sorted(pieces)
        total = None if any(pieces[n] is None for n in numbers) else sum(pieces.values())
        found.append({"file": name, "bytes": total, "parts": len(numbers),
                      "joinable": sums and numbers == list(range(len(numbers)))})
    return sorted(found, key=lambda item: item["file"].casefold())[:64]


def normalize(item, sizes=None):
    """One Hub model entry reduced to checked fields, or None when it holds no container."""
    if not isinstance(item, dict):
        return None
    repo = item.get("id")
    if not isinstance(repo, str) or not REPO.fullmatch(repo) or item.get("private") is True or item.get("disabled") is True:
        return None
    siblings = item.get("siblings")
    if not isinstance(siblings, list):
        return None
    names, found_sizes = [], {}
    for sibling in siblings[:5000]:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else None
        if isinstance(name, str) and 0 < len(name) <= 300:
            names.append(name)
            if sizes is None and "size" in sibling:
                found_sizes[name] = sibling["size"]
    found = containers(names, sizes if sizes is not None else found_sizes)
    if not found:
        return None
    sha = item.get("sha")
    when = item.get("lastModified")
    tags = item.get("tags")
    return {
        "id": repo,
        "downloads": count(item.get("downloads")),
        "likes": count(item.get("likes")),
        "modified": when if isinstance(when, str) and WHEN.fullmatch(when) else None,
        "sha": sha if isinstance(sha, str) and SHA.fullmatch(sha) else None,
        "gated": item.get("gated") not in (None, False),
        "tags": [tag for tag in tags[:64] if isinstance(tag, str) and TAG.fullmatch(tag)] if isinstance(tags, list) else [],
        "containers": found,
    }


def valid_cached(repo):
    """Cached data is read back from disk, so it is checked like a Hub answer."""
    try:
        return (REPO.fullmatch(repo["id"]) and all(count(repo[k]) == repo[k] for k in ("downloads", "likes"))
                and (repo["modified"] is None or WHEN.fullmatch(repo["modified"]))
                and (repo["sha"] is None or SHA.fullmatch(repo["sha"])) and type(repo["gated"]) is bool
                and all(isinstance(t, str) and TAG.fullmatch(t) for t in repo["tags"]) and len(repo["tags"]) <= 64
                and 0 < len(repo["containers"]) <= 64
                and all(FILE.fullmatch(c["file"]) and (c["bytes"] is None or size(c["bytes"]) == c["bytes"])
                        and type(c["parts"]) is int and 0 <= c["parts"] <= 9999 and type(c["joinable"]) is bool
                        for c in repo["containers"]))
    except (KeyError, TypeError):
        return False


def rank(repos, key):
    other = "likes" if key == "downloads" else "downloads"
    ordered = sorted(repos, key=lambda r: (-r[key], -r[other], r["id"].casefold()))
    return [r["id"] for r in ordered[:TOP]]


def scale(text):
    found = SCALE.search(text.lower())
    return found[1] if found else None


def family(text):
    for key, label, pattern, plugins in FAMILY_PATTERNS:
        if pattern.search(text):
            return {"key": key, "label": label, "plugins": plugins}
    return None


def repo_family(repo):
    """Names first (the repo and its containers), then the Hub's tags, which include base_model."""
    names = " ".join([repo["id"].split("/", 1)[1], *(c["file"] for c in repo["containers"])]).lower()
    return family(names) or family(" ".join(repo["tags"]).lower())


def needed_bytes(file_bytes):
    return int(file_bytes * 1.1) + 2 * GIB


def model_cards(adapters):
    """VRAM of each card a model could use: not integrated, and at least MIN_CARD."""
    return sorted((a["bytes"] for a in adapters or [] if not a.get("integrated") and type(a.get("bytes")) is int
                   and a["bytes"] >= MIN_CARD), reverse=True)


def fit(file_bytes, adapters):
    cards = model_cards(adapters)
    vram = sum(cards)
    if file_bytes is None or not cards:
        return {"state": "unknown", "need_bytes": None if file_bytes is None else needed_bytes(file_bytes),
                "cards": len(cards), "vram_bytes": vram, "cards_needed": None}
    need = needed_bytes(file_bytes)
    total, used = 0, 0
    for card in cards:
        if total >= need:
            break
        total += card
        used += 1
    enough = total >= need
    return {"state": "fits" if enough else "short", "need_bytes": need, "cards": len(cards), "vram_bytes": vram,
            "cards_needed": used if enough else max(len(cards) + 1, math.ceil(need / cards[0]))}


def item_gpus(item):
    """The GPUs a catalog entry uses (catalog.profile_gpus): its tp, or stages x tp for a pipeline profile."""
    gpus = item.get("gpus")
    if type(gpus) is int and gpus > 0:
        return gpus
    return profile_gpus((item.get("entries") or [{}])[0].get("defaults", {}).get("tp", 1), bool(item.get("pipeline")))


def profile_fit(item, adapters, host_total=None):
    """The fit hint for a profile, shared by Local Models and Discover so they never disagree.

    The profile's card count is measured, so it decides first: its tp, or stages x tp for a pipeline
    profile (PP2xTP2 runs two TP2 stages on four cards). A profile that caps what it asks of
    each card (memory: gpu-memory-mib, as the -16g layouts do) needs cards at least that large. A profile
    that keeps experts in host RAM (placement: expert_tiered) is then checked against host RAM, using the
    same estimate as a model switch. Any other profile is checked against VRAM: its download (or the
    detected file on this PC), split over its cards, should be at most 1.5 times the smallest of those
    cards (KV cache and runtime need the rest of the room only when the weights are that small). Unknown
    when this PC reports no usable card, when the model's size isn't known, or when an explicit
    host pool cannot be checked against the process's post-staging pin room."""
    entry = (item.get("entries") or [{}])[0]
    tp = item_gpus(item)
    cards = model_cards(adapters)
    result = {"state": "unknown", "cards": len(cards), "cards_needed": tp, "vram_bytes": sum(cards),
              "need_bytes": None, "host_need_bytes": None, "reason": "", "source": "profile"}
    if not cards:
        result["reason"] = "No graphics card was detected for models."
        return result
    if tp > len(cards):
        return {**result, "state": "short",
                "reason": f"Needs {tp} GPUs (this PC has {len(cards)})."}
    smallest = cards[tp - 1]
    cap = item.get("gpu_memory_mib")
    cap = cap << 20 if type(cap) is int and cap > 0 else None
    if cap is not None and cap > smallest:
        return {**result, "state": "short",
                "reason": f"Needs more GPU memory: uses up to {round(cap / GIB)} GiB per card on {round(smallest / GIB)} GiB cards."}
    # A layout made for smaller cards still runs on a larger one; say so, since it leaves memory unused.
    smaller = (f"Made for smaller cards: uses up to {round(cap / GIB)} GiB of each {round(smallest / GIB)} GiB card."
               if cap is not None and smallest >= 1.5 * cap else "")
    size = item.get("download_gib")
    pool = item.get("host_pool_mib") or 0
    if type(pool) is int:
        pool += item.get("prefix_cache_mib", 0)
    room = item.get("pin_room")
    note = "Host memory estimated: machine report unavailable." if item.get("host_estimated") else ""
    if type(pool) is int and pool > 0:
        ranks = item.get("pin_ranks", 1)
        per_process = (pool // ranks) << 20
        if type(room) is int and per_process > room:
            unit = " per rank" if ranks > 1 else ""
            return {**result, "state": "short",
                    "reason": f"Needs {per_process >> 20} MiB of pinned memory{unit}; "
                              f"the pin cap leaves {room >> 20} MiB after staging."}
        if type(room) is not int:
            result.update(reason=(note + " Pin cap unknown.").strip(), pin_unknown=True)
    if entry.get("placement") == "expert_tiered":
        need = item.get("host_bytes")
        result["host_need_bytes"] = need
        if type(need) is int and type(host_total) is int and host_total < need:
            return {**result, "state": "short",
                    "reason": f"Needs about {round(need / GIB)} GiB of system RAM (this PC has {round(host_total / GIB)} GiB). {note}".strip()}
        if result.get("pin_unknown"):
            return result
        return {**result, "state": "fits",
                "reason": " ".join(filter(None, ["Keeps part of the model in system RAM.", smaller, note]))}
    if not isinstance(size, (int, float)) or isinstance(size, bool) or size <= 0:
        detected = entry.get("detected_bytes")
        size = detected / GIB if type(detected) is int and detected > 0 else None
    if size is None:
        return {**result, "reason": ("Download size unknown. " + result["reason"]).strip()}
    # Disk-backed Engram tables can be larger than all the GPU weights together.
    # Match the local size, or the pinned revision and filename before download.
    disk = entry.get("disk_ngram_bytes", 0)
    weight_bytes = (entry.get("detected_bytes") or entry["container_bytes"]) - disk if disk else int(size * GIB)
    need = weight_bytes / tp
    result["need_bytes"] = weight_bytes
    if need > (smallest if disk else 1.5 * smallest):
        return {**result, "state": "short",
                "reason": f"Needs more GPU memory: about {round(need / GIB)} GiB of weights per card on {round(smallest / GIB)} GiB cards."}
    if result.get("pin_unknown"):
        return result
    note = f"{disk / GIB:.1f} GiB of lookup tables stay on disk." if disk else ""
    return {**result, "state": "fits", "reason": " ".join(filter(None, (smaller, note)))}


def best_profile(entries, adapters, host_total=None, cards_needed=None):
    """Of several catalog entries for one model file, the one to offer: the same ranking for Discover's
    Download and Local Models' Local files, so a shared file never opens a layout made for other cards."""
    if not entries:
        return None
    sizes = model_cards(adapters)
    cards = len(sizes)
    largest = sizes[0] if sizes else 0

    def key(entry):
        tp = item_gpus(entry)
        fit = profile_fit(entry, adapters, host_total)
        cap = entry.get("gpu_memory_mib")
        room = cap << 20 if type(cap) is int and cap > 0 and (cap << 20) < largest else largest
        sized_for_card = type(cap) is int and 0 < (cap << 20) <= largest < 1.5 * (cap << 20)
        too_many = cards > 0 and tp > cards
        too_few = cards_needed is not None and tp < cards_needed
        return (bool(entry.get("pipeline")), too_many, fit["state"] == "short", too_few,
                entry["source"] != "Built-in", not sized_for_card, not entry.get("recommended"), -room,
                -tp if entry.get("recommended") and 0 < tp <= cards else tp, entry["profile"])
    return min(entries, key=key)


def shipped_plugins(win):
    """Architecture plugin names in this build: the package's share/radiance/architectures, or the
    checkout's arch/ tree. None when neither is there (then support is shown as unknown)."""
    packaged = win / "share/radiance/architectures"
    if packaged.is_dir():
        plugins = {path.stem.lower() for path in packaged.glob("*.dll")}
        # The pruned Flash graph and kernels must come from the same opt-in home.
        mesh = win / "share/radiance-mesh"
        if (mesh / "architectures/mistrallarge5.dll").is_file() and (mesh / "kernels/libr4d_mesh.dll").is_file():
            plugins.add("radiance-mesh")
        return plugins
    tree = win.parent / "arch"
    if tree.is_dir():
        plugins = {path.name.lower() for path in tree.iterdir() if path.is_dir() and path.name != "common"}
        if (win.parent / "plugin/radiance-mesh/arch/mistrallarge5").is_dir():
            plugins.add("radiance-mesh")
        if (win.parent / "plugin/nemosand/sand.cpp").is_file():
            plugins.add("nemosand")
        # Overlay homes are opt-in.
        for folder, arch in (("nemochonk/arch", "mistrallarge5"), ("ktq/plugins", "nemochonk_ktq"),
                             ("ktq/plugins", "hyv4flash_ktq")):
            if (win.parent / "plugin" / folder / arch).is_dir():
                plugins.add(arch)
        return plugins
    return None


def profile_facts(entry):
    """What Discover needs from one catalog entry (catalog.Catalog.list)."""
    model = next((d for d in entry.get("downloads", []) if d["kind"] == "model"), None)
    configured = entry["entries"][0]["configured"].replace("\\", "/")
    text = " ".join([entry["profile"], configured.rsplit("/", 1)[-1],
                     model["repo"].split("/", 1)[-1] if model else ""]).lower()
    found = family(text)
    tp = item_gpus(entry)   # the GPUs it uses: stages x tp for a pipeline profile
    return {"profile": entry["profile"], "title": entry["title"], "source": entry["source"],
            "recommended": bool(entry.get("recommended")), "tp": tp, "capability": entry["entries"][0]["capability"],
            "detected": bool(entry["entries"][0]["detected"]),
            "unavailable": model.get("unavailable") if model else None,
            # A renamed repository's profile matches the Hub's listing under either name (repo_aliases).
            "repo": repo_aliases.canonical(model["repo"]).casefold() if model else None, "file": model["file"] if model else None,
            "mesh": entry.get("mesh", False),
            "family": found["key"] if found else None, "scale": scale(text),
            "companions": {(d["repo"].casefold(), d["file"]) for d in entry.get("downloads", [])
                           if d["kind"] in ("draft", "sidecar")}}


def profile_index(profiles, adapters):
    """Precomputed profile facts for describing a list of Discover repos against one catalog."""
    facts = [profile_facts(p) for p in profiles]
    return {
        "facts": facts,
        "by_name": {entry["profile"]: entry for entry in profiles},
        "companions": set().union(*(p["companions"] for p in facts)),
        "cards": len(model_cards(adapters)),
    }


def choose_profile(candidates, by_name, adapters, host_total, cards_needed):
    """best_profile over Discover's candidate facts (each names its catalog entry by profile)."""
    best = best_profile([by_name[p["profile"]] for p in candidates], adapters, host_total, cards_needed)
    return next(p for p in candidates if p["profile"] == best["profile"]) if best else None


def describe(repo, profiles, plugins, adapters, host_total=None, *, _index=None):
    """One list row: the container shown, its hints and what Download does. Computed per request,
    so a change of cards, profiles or plugins shows at once without asking the Hub again."""
    index = _index if _index is not None else profile_index(profiles, adapters)
    facts = index["facts"]
    by_name = index["by_name"]
    cards = index["cards"]
    exact = [p for p in facts if p["repo"] == repo_aliases.canonical(repo["id"]).casefold()
             and (p["file"] is None or any(c["file"] == p["file"] for c in repo["containers"]))]
    companions = index["companions"]
    models = [c for c in repo["containers"] if not COMPANION.search(c["file"])
              and (repo["id"].casefold(), c["file"]) not in companions]
    usable = [c for c in models if c["joinable"]] or models or repo["containers"]
    shown = None
    if exact:
        candidates = [p for p in exact if p["file"]]
        if repo["gated"]:
            candidates = [p for p in candidates if p["detected"]] or candidates
        best = choose_profile(candidates, by_name, adapters, host_total, None)
        if best:
            shown = next(c for c in repo["containers"] if c["file"] == best["file"])
    if shown is None and len(usable) == 1:
        shown = usable[0]
    if shown is None:
        # The largest container that fits on the fewest of the user's cards, else the smallest.
        sized = [c for c in usable if c["bytes"] is not None]
        fitting = [(fit(c["bytes"], adapters), c) for c in sized]
        fitting = [(f["cards_needed"], -c["bytes"], c["file"], c) for f, c in fitting if f["state"] == "fits"]
        shown = (min(fitting)[3] if fitting else
                 min(sized, key=lambda c: c["bytes"]) if sized else usable[0])
    fam = repo_family(repo)
    nemo_opt_in = fam and fam["key"] in ("nemochonk-nano-ktq", "nemochonk-flash")
    needs_mesh = any(p["mesh"]
                     and p["file"] == shown["file"] for p in exact)
    if needs_mesh and plugins is not None:
        architecture = "supported" if "radiance-mesh" in plugins else "unsupported"
    elif exact and (not nemo_opt_in or plugins is None):
        architecture = "supported"
    elif fam is None or plugins is None:
        architecture = "unknown"
    else:
        architecture = "supported" if plugins.intersection(fam["plugins"]) else "unsupported"
    sizing = {**fit(shown["bytes"], adapters), "source": "rule"}
    action = {"mode": None, "reason": ""}
    exact_for_file = [p for p in exact if p["file"] in (None, shown["file"])]
    if repo["gated"]:
        exact_for_file = [p for p in exact_for_file if p["detected"]]
    if repo["gated"] and not exact_for_file:
        action["reason"] = "This repo is gated on Hugging Face. Brilliance Desktop downloads only open repos."
    elif exact_for_file and architecture != "unsupported":
        chosen = choose_profile(exact_for_file, by_name, adapters, host_total, sizing["cards_needed"])
        action = {"mode": "profile", "profile": chosen["profile"], "title": chosen["title"],
                  "detected": chosen["detected"]}
        if chosen["unavailable"] and not chosen["detected"]:
            action = {"mode": None, "reason": chosen["unavailable"], "unavailable": True}
        # A shipped profile's own hint (its measured card count, host RAM or VRAM) beats the size rule,
        # and is the same one Local Models shows for that profile.
        shared = profile_fit(by_name[chosen["profile"]], adapters, host_total)
        if shared["state"] != "unknown" or shared.get("pin_unknown"):
            sizing = {**sizing, "state": shared["state"], "cards_needed": shared["cards_needed"],
                      "source": "profile", "reason": shared["reason"]}
    elif needs_mesh:
        action["reason"] = "This file needs the radiance-mesh architecture and kernels for this NemoChonk profile."
    elif architecture != "supported":
        action["reason"] = ("This Brilliance has no architecture plugin for this model." if architecture == "unsupported"
                            else "The architecture could not be recognised from the repo, so no profile can load it.")
    elif fam and fam["key"] == "relicy2k":
        action["reason"] = "Use the published Relic-Y2K IQ8R-V4 file in the one-card profile or select a compatible local conversion."
    elif nemo_opt_in:
        action["reason"] = f"Use the pinned file from the {fam['label']} profile."
    elif fam and fam["key"] == "nemochonk-nano":
        # The same repo also offers BF16. Only fetch the profile’s pinned IQ8R file.
        action["reason"] = ("Choose nemochonk-nano-iq8r.rad for native Nano or "
                            "nemochonk-nano-iq2r-xl-df2.rad for Nano DFlash2.")
    elif not models:
        action["reason"] = "This repo holds a drafter or sidecar for another model, not a model to load."
    elif not shown["joinable"]:
        action["reason"] = "The parts of this split container cannot be joined (SHA256SUMS missing or a part is missing)."
    elif not repo["sha"]:
        action["reason"] = "The Hub did not report this repo's commit. Refresh Discover and try again."
    else:
        size = scale(" ".join([repo["id"].split("/", 1)[1], shown["file"]]))
        candidates = [p for p in facts if p["family"] == fam["key"] and p["source"] == "Built-in"
                      and p["repo"] and not p["capability"] and (not size or not p["scale"] or p["scale"] == size)]
        candidates = [p for p in candidates if not cards or p["tp"] <= cards] or ([] if cards else candidates)
        chosen = choose_profile(candidates, by_name, adapters, host_total, sizing["cards_needed"])
        if chosen:
            action = {"mode": "community", "profile": chosen["profile"], "title": chosen["title"]}
        else:
            action["reason"] = (f"No shipped {fam['label']} profile for this model size fits the cards this PC reports."
                                if size else f"No shipped {fam['label']} profile fits the cards this PC reports.")
    if architecture == "unsupported":
        badge = "unsupported"
    elif sizing["state"] == "short":
        badge = "needs-more"
    elif sizing["state"] == "fits" and architecture == "supported":
        badge = "fits"
    else:
        badge = "unknown"
    return {
        "id": repo["id"], "url": f"{HUB}/{repo['id']}",
        "file": shown["file"], "bytes": shown["bytes"], "parts": shown["parts"],
        "containers": len(repo["containers"]),
        "downloads": repo["downloads"], "likes": repo["likes"], "modified": repo["modified"],
        "gated": repo["gated"], "family": fam["label"] if fam else None,
        "architecture": architecture, "fit": sizing, "badge": badge, "action": action,
    }


class Discovery:
    def __init__(self, folder, fetch=hub_get, clock=time.time):
        self.path = Path(folder) / "discover-cache.json"
        self.fetch = fetch
        self.clock = clock
        self.lock = threading.Lock()

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            repos = [repo for repo in data["repos"] if valid_cached(repo)][:MAX_DETAILS]
            ids = {repo["id"] for repo in repos}
            lists = {key: [i for i in data[key] if i in ids][:TOP] for key in ("downloads", "likes")}
            fetched = data["fetched"]
            if not isinstance(fetched, (int, float)) or data.get("schema") != 1:
                return None
            return {"fetched": fetched, "repos": repos, **lists, "partial": bool(data.get("partial"))}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def fetch_wave(self, urls):
        # Read-only requests may outlive a closing window. ThreadPoolExecutor joins
        # even daemon workers on interpreter exit. Only the caller writes the cache.
        results = [None] * len(urls)

        def fetch(index, url):
            results[index] = self.safe_fetch(url)

        threads = [threading.Thread(target=fetch, args=(index, url), daemon=True)
                   for index, url in enumerate(urls)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return results

    def gather(self):
        """Ask the Hub once: QUERIES, then sizes for the listed repos. Returns the cache record."""
        # One wave of listings and two of size requests: at worst about three timeouts in all.
        answers = self.fetch_wave([listing_url(query) for query in QUERIES])
        found = {}
        failures = sum(isinstance(answer, HubError) for answer in answers)
        if failures == len(QUERIES):
            raise answers[0]
        for answer in answers:
            if isinstance(answer, list):
                for item in answer[:LIMIT]:
                    repo = normalize(item)
                    if repo and repo["id"] not in found:
                        found[repo["id"]] = repo
        repos = list(found.values())
        lists = {key: rank(repos, key) for key in ("downloads", "likes")}
        listed = list(dict.fromkeys(lists["downloads"] + lists["likes"]))[:MAX_DETAILS]
        details = []
        for offset in range(0, len(listed), TOP):
            details.extend(self.fetch_wave([detail_url(repo) for repo in listed[offset:offset + TOP]]))
        kept = []
        for repo_id, detail in zip(listed, details):
            repo = found[repo_id]
            if isinstance(detail, dict) and detail.get("id") == repo_id:
                better = normalize(detail)
                if better:
                    # Keep the listing's counts so both lists rank what they show.
                    repo = {**better, "downloads": repo["downloads"], "likes": repo["likes"]}
                else:
                    failures += 1
            else:
                failures += 1
            kept.append(repo)
        ids = {repo["id"] for repo in kept}
        lists = {key: [i for i in value if i in ids] for key, value in lists.items()}
        return {"schema": 1, "fetched": self.clock(), "repos": kept, **lists, "partial": failures > 0}

    def safe_fetch(self, url):
        try:
            return self.fetch(url)
        except HubError as error:
            return error
        except Exception as error:  # an unexpected failure must not break the Models tab
            return HubError(type(error).__name__)

    def snapshot(self, force=False):
        """The cached lists, refreshed from the Hub when stale or when forced (Refresh)."""
        with self.lock:
            cached = self.load()
            age = None if cached is None else self.clock() - cached["fetched"]
            fresh = age is not None and 0 <= age < (REFRESH_FLOOR if force else TTL)
            error = None
            if not fresh:
                try:
                    record = self.gather()
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    store_json(self.path, record)
                    cached = self.load() or {**record, "repos": record["repos"]}
                except HubError as failure:
                    error = ("Couldn't reach Hugging Face. Check your connection and press Refresh. "
                             f"({str(failure)[:160]})")
                except OSError:
                    error = "Discover couldn't save its cache in the app's data folder."
            if cached is None:
                return {"fetched": None, "repos": [], "downloads": [], "likes": [], "partial": False,
                        "stale": False, "error": error}
            return {**cached, "stale": error is not None, "error": error}

    def view(self, snapshot, profiles, plugins, adapters, host_total=None):
        index = profile_index(profiles, adapters) if snapshot["repos"] else None
        rows = {repo["id"]: describe(repo, profiles, plugins, adapters, host_total, _index=index)
                for repo in snapshot["repos"]}
        return {"fetched": snapshot["fetched"], "stale": snapshot["stale"], "error": snapshot["error"],
                "partial": snapshot["partial"], "ttl": TTL,
                "lists": {key: [rows[i] for i in snapshot[key] if i in rows] for key in ("downloads", "likes")}}

    def community_row(self, repo_id, file, profiles, plugins, adapters, host_total=None):
        """The row a community download refers to, from the cache only (never the network)."""
        if not isinstance(repo_id, str) or not isinstance(file, str):
            return None
        with self.lock:
            cached = self.load()
        if cached is None:
            return None
        repo = next((r for r in cached["repos"] if r["id"] == repo_id), None)
        if repo is None:
            return None
        row = describe(repo, profiles, plugins, adapters, host_total)
        return {**row, "sha": repo["sha"]} if row["file"] == file and row["action"]["mode"] == "community" else None
