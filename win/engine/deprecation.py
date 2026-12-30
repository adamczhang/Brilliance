"""Migration advice for retired profiles and positively identified old containers."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct

from .model_header import header_stream
from .model_plugins import KV
from .settings import CLI


_SEE = 'See docs/SUPPORT.md (win/SUPPORT.md in a checkout), "Deprecated and unsupported models".'
_SEE_041 = 'See docs/SUPPORT.md (win/SUPPORT.md in a checkout), "Profiles removed in 0.4.1".'
_INKLING = ("StillDeadcode/inkling-2-mini-iq4r-v4 (the file inkling-2-mini-iq4r-v4.rad, 14.43 GiB) "
            f"with the profile inkling2-mini-iqr-v4-1card: & {CLI} inkling2-mini-iqr-v4-1card "
            "-Fetch -Bus <bus> fetches and serves it")
_Q27 = ("StillDeadcode/qwen3.8-27b-iqr-v4: qwen3.8-27b-iq4r-l-v4.rad (17.42 GiB) with the profile "
        f"qwen27-preview ({CLI} qwen27-preview -Fetch -Bus <bus>), or qwen3.8-27b-iq8r-v4.rad "
        "(27.58 GiB) with qwen27-iq8r-1card or qwen27-iq8r-2card")
_FLASH = ("StillDeadcode/qwen3.8-next-flash-iqr-v4 (qwen3.8-next-flash-iqr-v4.rad, 113.32 GiB) "
          "with the profile flashnext-2card or flashnext-4card")
_DS_REPO = "Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD"
_DS_FILE = "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad"
_INK_SINCE = "0.3.2 (Radiance 2.3)"


@dataclass(frozen=True)
class _Retired:
    what: str
    instead: str
    since: str = "0.3.0"  # Empty means a migration warning only.
    files: tuple = ()
    repos: tuple = ()

    def message(self, label, by):
        since = f", which Brilliance has not served since {self.since}" if self.since else ""
        return (f"{label} is {self.what}{since} (recognised by {by}).\n"
                f"  Use instead: {self.instead}.\n  {_SEE}")


_NAMED = (
    _Retired("the deprecated DeepSeek-V4.1-Flash-1017 UD-IQ1_S container",
             f"{_DS_REPO} ({_DS_FILE}) and deepseek41-1214-minja.jinja with deepseek41-2card "
             "or deepseek41-4card-wave4", "",
             ("deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad",),
             ("dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad",)),
    _Retired("Inkling 2 Mini IQ8R (StillDeadcode/inkling-2-mini-iq8r: int8 routed experts)",
             _INKLING, _INK_SINCE, ("inkling-2-mini-iq8r.rad",), ("StillDeadcode/inkling-2-mini-iq8r",)),
    _Retired("Inkling 2 Mini with DSpark (gostar77/inkling2-mini-i8-dspark-radiance: "
             "NVFP4 routed experts and the release's DSpark drafter)", _INKLING, _INK_SINCE,
             ("inkling2-mini-i8-vl-dspark.rad",), ("gostar77/inkling2-mini-i8-dspark-radiance",)),
    _Retired("Brilliance 0.2.2's Qwen3.8-27B EXL3 container", _Q27,
             files=("qwen3.8-27b-exl3-6.00bpw-plain.rad",),
             repos=("Hero422/qwen3.8-27b-exl3-turboderp-ladder",)),
    _Retired("Brilliance 0.2.2's Qwen3.8-27B FP8 container (block FP8 weights)", _Q27,
             files=("qwen3.8-27b-fp8.rad",), repos=("StillDeadcode/qwen3.8-27b-fp8",)),
    _Retired("Qwen's Qwen3.8-27B-FP8 checkpoint (block FP8 weights)", _Q27,
             files=("Qwen3.8-27B-FP8",), repos=("Qwen/Qwen3.8-27B-FP8",)),
    _Retired("Brilliance 0.2.2's Qwen3.8-Flash-Next FP8/IQ4R container", _FLASH,
             files=("qwen3.8-next-flash-fp8-iq4r-moe.rad", "qwen3.8-next-flash-uncensored-fp8-iq4r-moe.rad"),
             repos=("StillDeadcode/qwen3.8-next-flash-fp8-iq4r-moe",
                    "StillDeadcode/qwen3.8-next-flash-uncensored-fp8-iq4r-moe")),
    _Retired("Brilliance 0.2.2's GLM-5.3-Flash MXFP4 container",
             "glm53-flash-iqr-v4.rad from animusnull/glm-5.3-flash-iqr-v4, "
             "with the profile glm53-flash-4card (four cards)",
             files=("glm-5.3-flash-mxfp4.rad",), repos=("eniga/GLM-5.3-Flash-radiance-MXFP4",)),
    _Retired("Brilliance 0.2.2's Gemma 4 26B-A4B FP8 container",
             "no Gemma 4 26B-A4B profile; the profiled Gemma 4 models are keptn/gemma4-31b-a4 "
             "(gemma4-31b-1card) and keptn/gemma4-12b-i8g (gemma4-12b-1card)",
             files=("gemma4-26b-a4b-dflash-fp8.rad",), repos=("StillDeadcode/gemma4-26b-a4b-dflash-fp8",)),
    _Retired("mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container "
             "(mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad: its routed experts use "
             "radiance-exl3's format-14 encoding, which Radiance 2.4 removed)",
             f"{_DS_REPO} ({_DS_FILE}, 251.94 GiB) with deepseek41-2card or deepseek41-4card-wave4",
             "0.3.3 (Radiance 2.4)", ("deepseek-v4.1-flash-1017-exl3-2.25bpw.rad",),
             ("mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad",)),
)
_BY_FILE = {name.casefold(): entry for entry in _NAMED for name in entry.files}
_BY_REPO = {repo.casefold(): entry for entry in _NAMED for repo in entry.repos}
_DSPARK = _Retired("an Inkling 2 Mini container with the release's DSpark drafter "
                   "(the form of Brilliance 0.3.1's two Inkling profiles)", _INKLING, _INK_SINCE)
_VERSION = _Retired("a .rad container of an older format version (this build reads version 2 only)",
                    "the model's current container from its repository, or a fresh conversion "
                    "with bin\\rad-convert.exe in Brilliance Full")
_FP8 = _Retired("a block-FP8 checkpoint (E4M3 weights under a scale a 128 x 128 block)",
                "the model's published IQ8R or IQR-V4 .rad, or a conversion with an IQ8R recipe "
                "in Brilliance Full (bin\\rad-convert.exe, share\\radiance\\recipes)")


_OLD = ("it is a Brilliance 0.2.2 profile; 0.2.2's containers do not load in this version, "
        "and its .psd1 profiles are now YAML files in profiles\\.")
_REMOVED = {
    "flashnext-coder-gguf-1card": (
        "Brilliance 3 removed the GGUF Coder provider. Copying the YAML cannot load the old packed model. "
        "For one card, check the memory requirements for flashnext-1card and its separate "
        "qwen3.8-next-flash-iqr-v4.rad model in the Models guide."),
    "inkling2-mini-1card": ("it was removed in Brilliance 0.3.2: Radiance 2.3 no longer serves its "
                            f"model, Inkling 2 Mini IQ8R (StillDeadcode/inkling-2-mini-iq8r). Use instead {_INKLING}."),
    "inkling2-mini-dspark-1card": ("it was removed in Brilliance 0.3.2: Radiance 2.3 no longer serves its "
                                  "model, Inkling 2 Mini with DSpark (gostar77/inkling2-mini-i8-dspark-radiance). "
                                  f"Use instead {_INKLING}."),
    "glm53-flash-tp4": (f"{_OLD} GLM-5.3-Flash is served from glm53-flash-iqr-v4.rad "
                        "(animusnull/glm-5.3-flash-iqr-v4) with the profile glm53-flash-4card."),
    "gemma4-26b-a4b-fp8": (f"{_OLD} There is no Gemma 4 26B-A4B profile; the profiled Gemma 4 models "
                           "are gemma4-31b-1card and gemma4-12b-1card."),
}
for _name in ("qwen3.8-27b-exl3", "qwen3.8-27b-fp8", "qwen3.8-27b-iq8r"):
    _REMOVED[_name] = f"{_OLD} Use instead {_Q27}."
for _name in ("flashnext", "flashnext-standard", "flashnext-uncensored", "flashnext-tp4", "flashnext-tp2x2"):
    _target = "flashnext-4card (four cards)" if _name.endswith(("-tp4", "-tp2x2")) else "flashnext-2card (two cards)"
    _REMOVED[_name] = (f"{_OLD} Use instead StillDeadcode/qwen3.8-next-flash-iqr-v4 "
                       f"(113.32 GiB) with the profile {_target}.")
for _name in ("deepseek41", "deepseek41-tp4", "deepseek41-tp2x2"):
    _target = "deepseek41-2card" if _name == "deepseek41" else "deepseek41-4card-wave4"
    _REMOVED[_name] = f"{_OLD} Use instead the profile {_target}, with {_DS_REPO} ({_DS_FILE})."
for _name in ("deepseek41-4card", "deepseek41-4card-heat", "deepseek41-4card-b32"):
    _REMOVED[_name] = ("The 16 GiB DeepSeek pool was retired. Choose deepseek41-4card-wave4 "
                       "(52 GiB, DSpark) or deepseek41-4card-heat36 (42 GiB, BF16).")

_REMOVED_041 = {
    "qwen27-8k-plain": ("qwen27-preview with -Draft off", "it was a bring-up baseline, plain decoding at 8K"),
    "qwen4-35b-1card-df2-nodraft": ("qwen4-35b-1card-df2 with -Draft off",
                                    "it was a comparison copy with the drafter off"),
    "qwen4-35b-1card-df2-ngram-ram": (
        "qwen4-35b-1card-df2; for a pinned n-gram table, set ngram-placement: ram in a copy",
        "it was a measurement copy: the same output with about 26 GiB more host memory"),
    "flashnext-2card-fast": ("flashnext-2card; for the lossy wire, set tp-wire: wht6 in a copy",
                             "its lossy wire (wht6) with SDMA was experimental, and its decode gain was within noise"),
    "hy4-4card-dfly": ("hy4-4card-m410, or hy4-4card-dfly-u4 with -Model naming the u3 file",
                       "it was hy4-4card-dfly-u4's settings with the u3 file"),
    "hy4-2card-u4": ("hy4-2card-m300, or hy4-2card (u3, faster than u4 on two cards)",
                     "u4 on two cards was the slowest Hy4 layout"),
    "hy4-2card-dfly": ("hy4-2card-m300 (the EXL3 m300 file with the DFly2 drafter, faster), "
                       "or hy4-2card (u3, drafting off)", "the m300 profile replaced u3 with DFly2 on two cards"),
    "ernie55-4card-iq3rs": ("ernie55-4card-iq3rs-ppc-dspark or ernie55-4card-iq3rs-dspark, "
                            "with -Draft off for no drafting", "it was a drafting-off measurement copy"),
    "ernie55-4card-iq3rs-dspark-b32": ("ernie55-4card-iq3rs-ppc-dspark (faster) or ernie55-4card-iq3rs-dspark",
                                       "it was a one-process measurement copy"),
    "ernie55-4card-b32-dspark": ("ernie55-4card (DSpark was slower on this container)", "it was a measurement copy"),
    "ministral3-3b-1card-vision": ("ministral3-3b-1card, which reads pictures too",
                                   "it was a duplicate of ministral3-3b-1card"),
}
_REMOVED_041["ernie55-4card-iq3rs-b32"] = _REMOVED_041["ernie55-4card-iq3rs"]


def removed_profile(profile):
    """Only consulted once normal lookup, including user copies and aliases, failed."""
    name = re.split(r"[\\/]", str(profile))[-1].casefold()
    key = re.sub(r"\.ya?ml$", "", name).removesuffix(".psd1")
    if key in _REMOVED_041:
        use, why = _REMOVED_041[key]
        return (f"no profile '{profile}': it was removed in Brilliance 0.4.1: {why}; its model still "
                f"loads.\n  Use instead: {use}.\n  {_SEE_041}")
    if key in _REMOVED:
        return f"no profile '{profile}': {_REMOVED[key]}\n  {_SEE}"
    return None


def _header(path):
    # Read only the common header prefix, including historic 232-byte headers.
    # Unlike provider identity, this check must recognise pre-v2 and draft.model_type.
    with header_stream(path) as (stream, final):
        size = os.fstat(stream.fileno()).st_size
        if final != path or size < 232:
            return None
        head = stream.read(88)
        magic, version = struct.unpack_from("<4sI", head)
        if magic != b"RAD1":
            return None
        if version != 2:
            return _VERSION, f"its header, .rad format version {version}"
        arch, = struct.unpack_from("<Q", head, 16)
        strings, length, metadata, count = struct.unpack_from("<4Q", head, 56)
        if (not 0 < length <= 64 * 1024 * 1024 or strings + length > size
                or count > 1_000_000 or metadata + count * KV.size > size):
            return None

        if arch + len(b"inkling2\0") > length:
            return None
        stream.seek(strings + arch)
        if stream.read(len(b"inkling2\0")).lower() != b"inkling2\0":
            return None
        # Stream the metadata in chunks, reading the string table just once.
        stream.seek(strings)
        blob = stream.read(length)
        if len(blob) != length:
            return None

        def matches(offset, expected):
            return offset >= 0 and blob[offset:offset + len(expected)].lower() == expected

        stream.seek(metadata)
        dspark = False
        while count:
            rows = min(count, 4096)
            block = stream.read(rows * KV.size)
            if len(block) != rows * KV.size:
                return None
            for key, kind, _, value in KV.iter_unpack(block):
                if kind == 2 and matches(key, b"draft.model_type\0"):
                    dspark = matches(value, b"inkling2_dspark\0")
            count -= rows
        if dspark:
            return _DSPARK, "its header, architecture inkling2 with draft.model_type inkling2_dspark"
    return None


def _block_fp8(path):
    with (path / "config.json").open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        return False
    config = json.loads(data)
    if isinstance(config, dict):
        for section in (config, config.get("text_config")):
            quant = section.get("quantization_config") if isinstance(section, dict) else None
            if not isinstance(quant, dict) or str(quant.get("quant_method")).lower() != "fp8":
                continue
            block = quant.get("weight_block_size")
            if isinstance(block, list) and [str(n) for n in block] == ["128", "128"]:
                return True
    return False


def _find(model, *, local=True):
    text = str(model).strip().strip("\"'").rstrip("/\\")
    parts = re.split(r"[\\/]+", text)
    leaf = parts[-1]
    repo = "/".join(parts[-2:])
    if entry := _BY_FILE.get(leaf.casefold()):
        return entry, f"its name, {leaf}"
    if entry := _BY_REPO.get(repo.casefold()):
        return entry, f"its Hugging Face repository, {repo}"
    if local and text:
        try:
            path = Path(text).resolve(strict=True)
            if path.is_file():
                return _header(path)
            if path.is_dir() and _block_fp8(path):
                return _FP8, "its config.json, quant_method fp8 with weight_block_size [128, 128]"
        except (OSError, ValueError, RuntimeError, struct.error):
            pass  # A damaged file is for the engine to diagnose.
    return None


def check_fetch(what):
    hit = _find(what, local=False)
    if hit and hit[0].since:
        raise RuntimeError("-Fetch, in the profile's brilliance-fetch line: " + hit[0].message(what, hit[1]))


def check_models(served):
    """Check the effective model list, including the selected -Model or -Fetch override."""
    for item in served:
        hit = _find(item.model)
        if not hit:
            continue
        retired, by = hit
        source = item.source or "the profile"
        target = f" for '{item.name}'" if item.name else ""
        message = retired.message(f"{source}'s model{target}, {item.model},", by)
        if retired.since and (len(served) == 1 or item.source):
            raise RuntimeError(message)
        print("serve: note: " + message)
    return served
