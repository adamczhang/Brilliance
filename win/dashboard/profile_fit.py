"""Local file family and hardware estimates. Only completed tests establish verification."""

import re
from pathlib import Path

import model_plugins
from catalog import profile_gpus

SCALE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?b)(?![a-z0-9])")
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
    ("gemma4", "Gemma 4", r"gemma[-_. ]?4", ("gemma4", "gemma4_bf16", "gemma4_ktq")),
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
    ("nemotron-embed", "Nemotron Embed", r"nemotron[-_. \w]*(?:embed|rerank)", ("nemotron35_embed", "nemotron35_embed_ktq")),
    ("nemotron-cascade", "Nemotron Cascade 3", r"(?<!hc[-_. ])cascade[-_. ]?3(?![\d.])|nmcasc", ("nemotronh", "nemotronnano")),
    ("nemotron", "Nemotron 3.5 Bolt", r"nemotron", ("nemotronh",)),
    ("flint", "Flint", r"(?<![a-z])flint", ("flint",)),
    ("inkling2", "Inkling 2", r"inkling", ("inkling2",)),
    ("museglimmer", "Muse Glimmer", r"muse[-_. ]?glimmer", ("museglimmer", "museglimmer_ktq")),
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


def scale(text):
    found = SCALE.search(text.lower())
    return found[1] if found else None


def family(text):
    for key, label, pattern, plugins in FAMILY_PATTERNS:
        if pattern.search(text):
            # A stock reader cannot serve a named KTQ variant. Keep these hints
            # separate from launch validation, which uses the actual file header.
            packed = tuple(p for p in plugins if p.endswith("_ktq"))
            if packed and len(packed) < len(plugins):
                if re.search(r"(?<![a-z0-9])(?:ktq|exl3)(?![a-z0-9])", text):
                    key, plugins = key + "-ktq", packed
                else:
                    plugins = tuple(p for p in plugins if p not in packed)
            return {"key": key, "label": label, "plugins": plugins}
    return None


def model_cards(adapters):
    """VRAM of each card a model could use: not integrated, and at least MIN_CARD."""
    return sorted((a["bytes"] for a in adapters or [] if not a.get("integrated") and type(a.get("bytes")) is int
                   and a["bytes"] >= MIN_CARD), reverse=True)


def item_gpus(item):
    """The GPUs a catalog entry uses (catalog.profile_gpus): its tp, or stages x tp for a pipeline profile."""
    gpus = item.get("gpus")
    if type(gpus) is int and gpus > 0:
        return gpus
    return profile_gpus((item.get("entries") or [{}])[0].get("defaults", {}).get("tp", 1), bool(item.get("pipeline")))


def profile_fit(item, adapters, host_total=None):
    """The fit hint for a profile, based on available hardware.

    The profile's card count is measured, so it decides first: its tp, or stages x tp for a pipeline
    profile (PP2xTP2 runs two TP2 stages on four cards). A profile that caps what it asks of
    each card (memory: gpu-memory-mib, as the -16g layouts do) needs cards at least that large. A profile
    that keeps experts in host RAM (placement: expert_tiered) is then checked against host RAM, using the
    same estimate as a model switch. Any other profile is checked against VRAM: its download (or the
    detected file on this PC), split over its cards, should be at most 1.5 times the smallest of those
    cards (KV cache and runtime need the rest of the room only when the weights are that small). Unknown
    when this PC reports no usable card, when the relevant size or RAM is unknown, or when
    the engine's KV layout is needed to settle the memory check."""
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
    ranks = item.get("pin_ranks", 1)
    prefix = item.get("prefix_cache_mib", 0) << 20
    handoff = item.get("handoff_pool_mib", 0)
    room = item.get("pin_room")
    note = "Host memory estimated: machine report unavailable." if item.get("host_estimated") else ""
    # PpcTier::own_bytes includes every replicated group plus the rank's own
    # shard. An even split is the best case for the largest rank, not a promise.
    if type(pool) is int and (pool or prefix or handoff):
        fixed = (pool // ranks + handoff) << 20
        minimum = fixed + (prefix + ranks - 1) // ranks
        if type(room) is int and minimum > room:
            unit = " per rank" if ranks > 1 else ""
            mib = (minimum + (1 << 20) - 1) >> 20
            return {**result, "state": "short",
                    "reason": f"Needs {mib} MiB of pinned memory{unit}; "
                              f"the pin cap leaves {room >> 20} MiB after staging."}
        if type(room) is not int:
            result.update(reason=(note + " Pin cap unknown.").strip(), pin_unknown=True)
        elif fixed + prefix > room:
            result.update(reason="Pinned memory depends on how the engine splits the prefix cache.", pin_unknown=True)
    if entry.get("placement") == "expert_tiered":
        need = item.get("host_bytes")
        result["host_need_bytes"] = need
        if type(need) is int and type(host_total) is int and host_total < need:
            return {**result, "state": "short",
                    "reason": f"Needs about {round(need / GIB)} GiB of system RAM (this PC has {round(host_total / GIB)} GiB). {note}".strip()}
        if type(need) is not int or type(host_total) is not int:
            missing = ("The profile's system RAM requirement is unknown." if type(need) is not int
                       else "Could not read this PC's total system RAM.")
            return {**result, "reason": (missing + " " + (result["reason"] or note)).strip()}
        if result.get("pin_unknown"):
            return result
        if need + (ranks - 1) * prefix > host_total:
            return {**result, "reason": "System RAM use depends on how the engine splits the prefix cache."}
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
    """Of several catalog entries for one model file, the one to offer: rank layouts against the available cards."""
    # Optional placement and layout variants require an explicit choice, even when only they fit.
    entries = [entry for entry in entries if not entry.get("stream_base") and not entry.get("opt_in")]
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
    """Architecture names from the packaged homes or checkout. None means unknown support."""
    packaged = win / "share/radiance/architectures"
    if packaged.is_dir():
        plugins = {path.stem.lower() for path in packaged.glob("*.dll")}
        if model_plugins.ktq_packs.split_provider_homes(win):
            for provider, files in model_plugins.PROVIDER_DLLS.items():
                readers = {Path(name).stem for name in files if name.startswith("architectures/")}
                plugins.difference_update(readers)
                try:
                    model_plugins.check_split_provider(win, provider)
                except (OSError, ValueError):
                    continue
                plugins.update(readers)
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
        if (win.parent / "plugin/nemochonk/arch/mistrallarge5").is_dir():
            plugins.add("mistrallarge5")
        for reader in model_plugins.ktq_packs.KTQ_ARCHITECTURES:
            arch = Path(reader).stem
            if (win.parent / "plugin/ktq/plugins" / arch).is_dir():
                plugins.add(arch)
        return plugins
    return None
