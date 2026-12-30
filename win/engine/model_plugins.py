"""Resolve the inference provider and any model patch without loading plugin code."""
import json
import os
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import ktq_packs
    from .model_header import header_stream
else:
    # Standalone resolver (python -I -B engine/model_plugins.py ...): only root/engine and stdlib.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine import ktq_packs
    from engine.model_header import header_stream

# RadFileHeader v2, RadFileKV and RadEncoding (abi/rad_format.h, abi/rad_encoding.h).
HEADER = struct.Struct("<4sI30Q")
KV = struct.Struct("<QIIq")
ENC_SIZE = 2 * 24 + 8 + 8 * 64
IDENT = re.compile(r"[a-z][a-z0-9_-]{0,47}")
# These names cannot be claimed by a developer manifest. Looper activation
# comes exclusively from the profile's qwen4exp_fp8 options.
RESERVED = {"opencast", "looper", "loopk", "hc-cascade", "hc_cascade", "tp4lab", "mesh"}
LOOPER_OPTIONS = re.compile(r"(?im)^[ \t]*looper-(?:mode|adapter|passes)[ \t]*:")
STANDARD = ("libr4d", "libavx", "libgeneric", "libref", "spechub")
PROVIDERS = {"radiance", "ktq"}
PROVIDER_DLLS = {"ktq": ktq_packs.KTQ_DLLS}
KTQ_KERNELS = frozenset(Path(name).stem for name in ktq_packs.KTQ_KERNELS)
# Keep retired IDs unavailable to developer manifests and stale presets.
RETIRED_IDS = {"gguf", "q4g"}
NATIVE_QUANTS = {"", "compressed-tensors", "fp8", "fp8_e4m3", "w8a8_fwht128",
                 "bf16", "fp16", "int8", "mxfp4", "nvfp4", "gptq", "awq", "quark", "w4a8"}
KTQ_ARCH = {
    "gemma4": "gemma4_ktq", "mistral3": "nemotron35_embed_ktq",
    "qwen4": "qwen4_ktq", "qwen4exp": "qwen4_ktq", "qwen4moe": "qwen4_ktq",
    "hyv4flash": "hyv4flash_ktq", "museglimmer": "museglimmer_ktq",
    "bailinghybrid": "bailing_ktq", "mistrallarge5": "nemochonk_ktq", "nemosand": "nemosand",
}
# KTQ architectures whose kernels ship in a separate delta library beside ktqi (radiance-ktq
# ktq-2.14.0-r0.7.17). The NemoChonk Nano KTQ presets also name libr4d_nemochonk and nano_r4d
# themselves, and Ling's exl3 presets name libr4d_bailing in their own kernel lists. The engine's
# automatic discovery skips libr4d_nemochonk and libr4d_museglimmer (core/plugin/loader.cpp), so
# this list is what loads them.
KTQ_DELTAS = {
    "hyv4flash": "libr4d_hy4flash",
    "museglimmer": "libr4d_museglimmer",
    "bailinghybrid": "libr4d_bailing",
    "mistrallarge5": "libr4d_nemochonk",
}
BUILTINS = (
    dict(id="pearcenator", label="Pearcenator / DeepSeek 1214 prefill", arch="deepseek41",
         quant="", model_type="deepseek_v41", n_layers=40, n_embd=5120, kernel="pearce_r4d"),
    dict(id="qwen4", label="Code000-211 / RadianceQwen4", arch="qwen4exp", quant="",
         model_type="qwen4_moe", n_layers=40, n_embd=2048, kernel="libr4d_qwen4"),
    dict(id="ernie55", label="Code000-211 / RadianceErnie55", arch="ernie55", quant="",
         model_type="ernie5_5_moe", kernel="libr4d_ernie55"),
    dict(id="glm", label="Radiance / GLM", arch="glm5next", quant="", kernel="glm"),
)


class UnknownQuantization(ValueError):
    """A nonstandard quant must be claimed by an installed developer extension."""


class UnsupportedFormat(ValueError):
    """Positive evidence of an incompatible file, even during profile preview."""


def identity(path):
    """Only bounded metadata, never weights. Leave full container validation to the engine."""
    path = Path(path).resolve(strict=True)
    with header_stream(path) as (stream, final):
        if final != path:
            raise ValueError("Model path changed during plugin detection.")
        size = os.fstat(stream.fileno()).st_size

        def block(offset, count):
            if offset < HEADER.size or count < 0 or offset + count > size:
                raise ValueError("Invalid .rad metadata range.")
            stream.seek(offset)
            data = stream.read(count)
            if len(data) != count:
                raise ValueError("Incomplete .rad metadata.")
            return data

        header = stream.read(HEADER.size)
        if header.startswith(b"GGUF"):
            raise UnsupportedFormat("Raw GGUF input is unsupported. Choose a native Radiance .rad conversion.")
        h = HEADER.unpack(header)
        if h[:3] != (b"RAD1", 2, size) or h[11] > 8192 or h[17] > 4096:
            raise ValueError("Unrecognized or oversized .rad metadata.")
        if h[8] < HEADER.size or h[8] + h[9] > size:
            raise ValueError("Invalid .rad string table.")

        def string(pos):
            if not pos:
                return ""
            if not 0 < pos < h[9]:
                raise ValueError("Invalid .rad string offset.")
            text, end, _ = block(h[8] + pos, min(256, h[9] - pos)).partition(b"\0")
            if not end:
                raise ValueError("Unterminated .rad metadata.")
            return text.decode("utf-8")

        result = {"arch": string(h[3]), "quant": string(h[5])}
        if not result["arch"]:
            raise ValueError("Missing .rad architecture.")
        layer_alias = False
        for key, kind, _, value in KV.iter_unpack(block(h[10], h[11] * KV.size) if h[11] else b""):
            name = string(key)
            if name == "draft.architectures" and result["arch"] == "mistrallarge5" and kind == 2:
                result["dflash2"] = "DFlash2" in string(value)
            if name in {"model_type", "n_layers", "n_embd"}:
                if name in result:
                    # The native Mistral params.json repeats the typed layer
                    # count as a string. Only accept its exact decimal spelling.
                    if (not layer_alias and result["arch"] == "mistrallarge5" and name == "n_layers"
                            and isinstance(result[name], int) and kind == 2 and string(value) == str(result[name])):
                        layer_alias = True
                        continue
                    raise ValueError("Duplicate .rad model metadata.")
                result[name] = string(value) if kind == 2 else value
        enc = block(h[16], h[17] * ENC_SIZE) if h[17] else b""
        schemes = {enc[i:i + 24].partition(b"\0")[0] for i in range(0, len(enc), ENC_SIZE)}
        if result["arch"] == "hyv4flash" and not result["quant"] and b"ktq_eblock" in schemes:
            result["quant"] = "ktq"
        result["ktq"] = bool(schemes & {b"ktqi", b"exl3i", b"ktq_eblock"})
        if b"heph.d1/mxfp4/e2s2048" in schemes:
            result["heph"] = True
        return result


def kernel_folders(root, homes=None):
    """The stock kernel folders activation uses, including executable overrides."""
    if homes is None:
        root = Path(root)
        homes = [root / "share/radiance" if (root / "bin/radiance.exe").is_file()
                 else root.parent / "build-win/hip/radiance_home"]
    return [Path(home) / "kernels" for home in homes]


def rdna3_only(root, homes=None):
    """Use the same stock kernel folders as activation, including executable overrides."""
    kernels = kernel_folders(root, homes)
    rdna3 = any((d / "libr3d.dll").is_file() for d in kernels)
    if rdna3 and any((d / "libr4d.dll").is_file() for d in kernels):
        raise ValueError("Choose separate plugin homes for RDNA3 and RDNA4.")
    return rdna3


def installed(root):
    """Developer manifests live only under explicitly installed, separate plugin homes."""
    yield from BUILTINS
    share = Path(root) / "share"
    for manifest in sorted(share.glob("radiance-*/brilliance-plugin.json")):
        name = manifest.parent.name[len("radiance-"):]
        if (not IDENT.fullmatch(name) or name in RESERVED | PROVIDERS | RETIRED_IDS | {"auto", "off", "nemosand"} or
                any(row["id"] == name for row in BUILTINS)):
            continue
        try:
            if manifest.resolve() != share.resolve() / manifest.parent.name / manifest.name:
                continue
            with manifest.open("rb") as stream:
                data = stream.read(8193)
            if len(data) > 8192:
                continue
            row = json.loads(data)
            if not isinstance(row, dict) or row.get("id") != name:
                continue
            if row.keys() - {"id", "arch", "quant", "label", "kernel", "architecture",
                             "model_type", "n_layers", "n_embd"}:
                continue
            if not all(isinstance(row.get(k), str) for k in ("label", "arch", "quant")):
                continue
            if not row["arch"] or not row["label"] or not row["label"].isprintable() or len(row["label"]) > 100:
                continue
            files = [(role, row[role]) for role in ("kernel", "architecture") if role in row]
            if not files:
                continue
            for role, stem in files:
                if (not isinstance(stem, str) or not IDENT.fullmatch(stem)
                        or stem.removeprefix("lib") in RESERVED):
                    raise ValueError("Invalid plugin DLL stem.")
                target = manifest.parent / (role + "s") / (stem + ".dll")
                if target.resolve() != target or not target.is_file():
                    raise ValueError("Missing plugin DLL.")
            yield row
        except (OSError, ValueError, RuntimeError, RecursionError):
            continue


def kernel_stem(name):
    """Match the library aliases used for Windows plugin selection and shadowing."""
    stem = re.sub(r"\.(dll|so)$", "", name.strip().replace("\\", "/").rsplit("/", 1)[-1].lower())
    return stem.removeprefix("lib") if len(stem) > 3 else stem


# Resolve only names with special launch policy. Leave other kernel entries
# as written and keep the profile's hierarchy in its original order.
_KERNEL_NAMES = {kernel_stem(name): name for name in (
    *KTQ_KERNELS, *(row["kernel"] for row in BUILTINS), "nano_r4d", "sand_mem",
    "libr4d_mesh", "opencast", "loopk", "q4g_kernels",
)}


def profile_choice(source):
    declarations = re.findall(r"(?im)^[ \t]*#[ \t]*brilliance-plugin:[ \t]*([^\r\n]*)", source)
    if len(declarations) > 1:
        raise ValueError("Use one brilliance-plugin directive per profile.")
    choice = declarations[0].strip() if declarations else ""
    if declarations and not IDENT.fullmatch(choice):
        raise ValueError("Invalid brilliance-plugin directive.")
    match = re.search(r"(?m)^  kernels[ \t]*:[ \t]*([^#\r\n]+)", source)
    kernels = [k.strip(" \t\"'") for k in match[1].split(",") if k.strip()] if match else []
    return choice, [_KERNEL_NAMES.get(kernel_stem(name), name) for name in kernels]


def uses_ktq(kernels):
    return "sand_mem" in kernels or not KTQ_KERNELS.isdisjoint(kernels)


def inference_provider(model, kernels):
    """A format selects a provider. A profile can constrain, but cannot retag it."""
    quant = model.get("quant", "")
    arch = model.get("arch")
    ktq = quant in ("ktq", "exl3") or model.get("ktq") or model.get("heph")
    # Native conversions use gguf_ftype_N. Never route packed data through a
    # developer manifest, even when it claims this exact quantization.
    if quant == "gguf":
        raise UnsupportedFormat("Packed GGUF .rad files are unsupported. Choose a native Radiance .rad conversion.")
    if "q4g_kernels" in kernels:
        raise ValueError("This profile requires unsupported kernels. Choose a Radiance or KTQ profile.")
    if not model:
        # Profile previews can precede a complete local download.
        return "ktq" if uses_ktq(kernels) else "radiance"
    if ktq:
        if quant not in ("", "ktq", "exl3"):
            raise ValueError(f"Conflicting KTQ encoding and source quantization {quant!r}.")
        if arch not in KTQ_ARCH:
            raise ValueError(f"No KTQ provider for architecture {arch}.")
        return "ktq"
    if (quant not in NATIVE_QUANTS and not re.fullmatch(r"gguf_ftype_[0-9]+", quant)
            and not re.fullmatch(r"iq[1-8]r(?:[-_]v4|[-_]s)?|iqr[-_]v4", quant, re.I)):
        raise UnknownQuantization(f"Unknown .rad quantization {quant!r} for {arch}.")
    return "radiance"


def ktq_kernels(model):
    """Return the required KTQ libraries in dispatch order, before stock rows."""
    arch = model["arch"]
    lead = ["libr4d_heph"] if model.get("heph") else []
    delta = KTQ_DELTAS.get(arch)
    if delta and (arch != "hyv4flash" or model["quant"] == "ktq"):
        lead.append(delta)
    if arch in ("mistrallarge5", "nemosand"):
        if arch == "nemosand":
            lead.extend(["sand_mem", "libr4d_nemochonk"])
        lead.append("nano_r4d")
    return [*lead, "ktqi"]


def check_split_provider(root, provider):
    """Only an intact, isolated GPU provider can be prepended to stock."""
    home = Path(root) / "share" / ("radiance-" + provider)
    expected = PROVIDER_DLLS[provider]
    for name in sorted(expected):
        if not (home / name).is_file():
            raise ValueError(f"The {provider} provider requires share/{home.name}/{name}.")
    for kind in ("architectures", "quantizers", "kernels"):
        for path in (home / kind).glob("*.dll"):
            if kind + "/" + path.name.lower() not in expected:
                raise ValueError(f"Unexpected plugin {path} in the {provider} provider home.")


def check_provider_files(model, provider, root, homes, selected, order, *, explicit_homes=False):
    """Verify stock dependencies without loading DLLs. Activation resolves private homes."""
    arch = model["arch"]
    files = []
    if selected == "pearcenator":
        files.append("kernels/pearce_r4d.dll")
    if provider == "ktq":
        # Older Hy4 EXL3 containers use the stock architecture with KTQ expert kernels.
        if model["quant"] in ("ktq", "exl3"):
            files.append("architectures/" + KTQ_ARCH[arch] + ".dll")
        for name in ktq_kernels(model):
            if name not in order:
                raise ValueError(f"The KTQ profile for {arch} requires {name} in its kernel list.")
            files.append("kernels/" + name + ".dll")
    elif arch == "nemotronnano":
        files.append("architectures/nemotronnano.dll")
    elif arch == "mistrallarge5":
        files.append("kernels/nano_r4d.dll")
        if selected not in ("mesh", "tp4lab"):
            files.append("architectures/mistrallarge5.dll")
    elif arch == "ernie55":
        files.append("architectures/ernie55.dll")

    stock = [folder.parent for folder in kernel_folders(root, homes)]
    package = Path(root) / "bin/radiance.exe"
    if homes is None and not package.is_file() and not any((p / "kernels/libr4d.dll").is_file() for p in stock):
        return  # Offline source catalog, no active executable.
    # The launcher passes the stock path beside -Exe, which can belong to a
    # different installation than the resolver. Never borrow from the latter.
    split = next((p for p in stock if p.name == "radiance" and p.parent.name == "share"
                  and ktq_packs.split_provider_homes(p.parent.parent)), None)
    if split is not None:
        for family in PROVIDER_DLLS.values():
            for name in family:
                if (split / name).is_file():
                    raise ValueError(f"Stale provider DLL in the stock plugin home: {split / name}.")
    if provider in PROVIDER_DLLS:
        # An explicit RADIANCE_HOME is the entire search path. Never validate
        # against a sibling provider that activation won't put on that path.
        if explicit_homes:
            for path in stock:
                if path.name == "radiance-" + provider and path.parent.name == "share":
                    check_split_provider(path.parent.parent, provider)
        elif split is not None:
            check_split_provider(split.parent.parent, provider)
            # NemoSand and nano_r4d remain stock dependencies.
            files = [name for name in files if name not in PROVIDER_DLLS[provider]]
    for name in files:
        if not any((p / name).is_file() for p in stock):
            raise ValueError(f"The {provider} provider for {arch} requires {name} in the active plugin homes.")
    # For a packaged Desktop we also know the private home. Executable overrides
    # and inherited RADIANCE_HOME use the launcher's actual catalog search.
    if homes is None and package.is_file():
        private = {
            "ernie55": ("kernels/libr4d_ernie55.dll",),
            "qwen4": ("kernels/libr4d_qwen4.dll",),
            "mesh": ("architectures/mistrallarge5.dll", "kernels/libr4d_mesh.dll"),
            "tp4lab": ("architectures/mistrallarge5.dll",),
            "looper": ("architectures/qwen4exp_fp8.dll", "kernels/loopk.dll"),
        }
        for relative in private.get(selected, ()):
            name = f"share/radiance-{selected}/{relative}"
            if not (Path(root) / name).is_file():
                raise ValueError(f"The {provider} provider requires {name}.")


def _matches(row, model):
    return all(model.get(k) == row[k] for k in ("arch", "quant", "model_type", "n_layers", "n_embd") if k in row)


def resolve(path, source, root, plugin="", *, homes=None, preview=False, explicit_homes=False):
    directive, kernels = profile_choice(source)
    choice = directive if plugin in ("", "auto") and directive else plugin
    if choice and not IDENT.fullmatch(choice):
        raise ValueError("Invalid plugin choice.")
    if Path(path).is_dir():
        # Native HF checkpoints have no .rad header. The engine owns model_type
        # and tensor validation. Never infer a packed provider from the preset.
        if not (Path(path) / "config.json").is_file():
            raise ValueError("A local checkpoint directory needs config.json.")
        if (choice not in ("", "auto", "off", "radiance") or inference_provider({}, kernels) != "radiance"
                or LOOPER_OPTIONS.search(source)):
            raise ValueError("Use a native Radiance profile for a checkpoint directory.")
        return dict(provider="radiance", choices=[], selected="off", required=False, fixed=True,
                    reason="Radiance checks the native checkpoint at load time."), None, ""
    try:
        model = identity(path)
    except UnsupportedFormat:
        raise
    except (FileNotFoundError, ValueError, struct.error) as exc:
        if choice in PROVIDERS:
            raise ValueError("Provider selection requires a complete .rad header.") from exc
        if isinstance(exc, ValueError) and not preview and homes is not None:
            raise
        model = {}
    try:
        provider = inference_provider(model, kernels)
    except UnknownQuantization:
        # Preserve registered third-party .rad readers. An unknown format
        # cannot silently fall back to stock or override a built-in provider.
        if not any(_matches(row, model) and choice in ("", "auto", row["id"])
                   and (not kernels or choice == row["id"] or row.get("kernel") in kernels)
                   for row in installed(root) if row not in BUILTINS):
            raise
        provider = "radiance"
    if choice in PROVIDERS and choice != provider:
        raise ValueError(f"This model requires the {provider.upper()} provider, incompatible with -Plugin {choice}.")
    # Dormant KTQ pack resolution: with the hard gate off this returns the
    # shipped homes unchanged without reading a store or the environment.
    # Unrelated model resolution stays on the shipped homes even if enabled.
    homes = ktq_packs.effective_homes(root, homes, ktq=provider == "ktq")
    decision, order, home = _select_patch(model, source, root, choice, directive, kernels, homes, provider)
    decision["provider"] = provider
    if model and not preview:
        check_provider_files(model, provider, root, homes, decision["selected"], order or kernels,
                             explicit_homes=explicit_homes)
    return decision, order, home


def _select_patch(model, source, root, choice, directive, kernels, homes, provider):
    rdna3 = rdna3_only(root, homes)
    if "libr4d_mesh" in kernels and "nano_r4d" not in kernels:
        raise ValueError("libr4d_mesh runs only with the mesh plugin and nano_r4d.")
    if model.get("heph"):
        if rdna3 or choice not in ("", "auto", "ktq"):
            raise ValueError("KTQ V1-Next requires RDNA4 and the KTQ plugin.")
        if kernels and "libr4d_heph" not in kernels:
            raise ValueError("Use a KTQ V1-Next preset or add libr4d_heph to kernels.")
    if "sand_mem" in kernels:
        if rdna3 or choice not in ("", "auto", "ktq", "nemosand") or LOOPER_OPTIONS.search(source):
            raise ValueError("NemoSand requires RDNA4 and its own adapter kernels.")
        if not {"ktqi", "nano_r4d", "libr4d_nemochonk"}.issubset(kernels):
            raise ValueError("Use a complete NemoSand preset.")
        if model and (model["arch"] != "nemosand" or model["quant"] != "ktq"
                      or model.get("n_layers", 40) != 40 or model.get("n_embd", 3072) != 3072):
            raise ValueError("Select the joined NemoSand H385 Q8_0 container.")
        return dict(choices=[dict(id="nemosand", label="NemoSand / KTQ H385")], selected="nemosand",
                    required=False, fixed=True, reason="Using the NemoSand Q8_0 adapter."), None, ""
    if model.get("arch") == "nemosand":
        raise ValueError("Use a NemoSand preset for this file.")
    if model and provider == "radiance" and uses_ktq(kernels):
        raise ValueError("This KTQ profile needs a KTQ or EXL3 container.")
    if "nano_r4d" in kernels or (model.get("arch") == "mistrallarge5" and provider == "radiance"):
        if rdna3:
            raise ValueError("NemoChonk GPU profiles require RDNA4 (gfx12).")
        if model and model["arch"] != "mistrallarge5":
            raise ValueError("This preset needs a NemoChonk container.")
        if kernels and "nano_r4d" not in kernels:
            raise ValueError("The NemoChonk profile needs nano_r4d in its kernel list.")
        # Both architecture DLLs claim mistrallarge5. The quantization selects
        # the DLL, and the KTQ preset must keep ktqi immediately after nano_r4d.
        if LOOPER_OPTIONS.search(source):
            raise ValueError("NemoChonk presets cannot use Looper options.")
        if model.get("dflash2") and choice != "mesh":
            raise ValueError("Select the NemoChonk Nano DFlash2 preset with the mesh plugin.")
        if directive == "tp4lab" and choice != "tp4lab":
            raise ValueError("This NemoChonk Flash preset requires the tp4lab plugin.")
        # plugin/radiance-mesh ships another mistrallarge5.dll in its own home, with the kernel
        # library its graph needs. nano_r4d has rows for some of those ops that read other
        # parameters or leave outputs unwritten, so libr4d_mesh always goes first. Only the
        # directive or an explicit -Plugin mesh selects it; it is never detected.
        if directive == "mesh" and choice != "mesh":
            raise ValueError("This NemoChonk preset requires the mesh plugin.")
        if choice in ("mesh", "tp4lab") and not kernels:
            raise ValueError("Select a NemoChonk preset with nano_r4d for this plugin.")
        if choice == "mesh":
            if "ktqi" in kernels or (model and (model["quant"] in ("ktq", "exl3") or model["ktq"])):
                raise ValueError("The mesh plugin does not serve KTQ or EXL3 weights.")
            nano_df2 = bool(re.search(r"(?m)^  nemochonk-nano-iq2r-xl-df2:\s*$", source))
            if nano_df2:
                if model and (model.get("n_layers") != 72 or not model.get("dflash2")):
                    raise ValueError("Select a NemoChonk Nano DFlash2 container (72 layers).")
            elif model and model.get("n_layers", 92) != 92:
                raise ValueError("Select NemoChonk Flash (92 layers) or use the Nano DFlash2 preset.")
            return (dict(choices=[dict(id="mesh", label="radiance-mesh")], selected="mesh",
                         required=False, fixed=True, reason="Using the radiance-mesh NemoChonk plugin."),
                    ["libr4d_mesh"] + [k for k in kernels if k != "libr4d_mesh"], "mesh")
        if "libr4d_mesh" in kernels:
            raise ValueError("libr4d_mesh runs only with the mesh plugin.")
        # plugin/tp4lab ships a second mistrallarge5.dll in its own home (RadianceTP4-Lab's
        # Flash port). It claims what the stock one claims, so only its profile's directive or
        # an explicit -Plugin tp4lab puts that home first; it is never detected.
        if choice == "tp4lab":
            if "ktqi" in kernels or (model and (model["quant"] in ("ktq", "exl3") or model["ktq"])):
                raise ValueError("The tp4lab plugin does not serve KTQ or EXL3 weights.")
            if model and model.get("n_layers", 92) != 92:
                raise ValueError("The tp4lab plugin is proven only on NemoChonk Flash (92 layers).")
            return (dict(choices=[dict(id="tp4lab", label="Pearcenator / RadianceTP4-Lab")], selected="tp4lab",
                         required=False, fixed=True, reason="Using the RadianceTP4-Lab NemoChonk Flash plugin."),
                    list(kernels), "tp4lab")
        if "ktqi" in kernels:
            if model and provider != "ktq":
                raise ValueError("This NemoChonk Nano preset needs KTQ or EXL3 weights.")
            if choice not in ("", "auto", "ktq"):
                raise ValueError("This NemoChonk Nano preset requires the KTQ plugin.")
            return dict(choices=[dict(id="ktq", label="keptn42 / KTQ")], selected="ktq",
                        required=False, fixed=True, reason="Using the profile's NemoChonk KTQ kernels."), None, ""
        if model and provider == "ktq":
            raise ValueError("Use the NemoChonk Nano KTQ preset for KTQ or EXL3 weights.")
        # The native Nano and Flash share their plugin and can both have
        # an empty quant field. Do not start a 422B file with Nano's budget.
        if model:
            flash = bool(re.search(r"(?m)^  nemochonk-flash:\s*$", source))
            nano = bool(re.search(r"(?m)^  nemochonk-nano:\s*$", source))
            if (flash and model.get("n_layers") == 72) or (nano and model.get("n_layers") == 92):
                raise ValueError("Select the NemoChonk preset matching the file's Nano or Flash architecture.")
    if LOOPER_OPTIONS.search(source):
        # This is an architecture shadow, not a kernel patch. Preserve the
        # profile's search path and automatic discovery of loopk and SpecHub.
        if rdna3:
            raise ValueError("Looper GPU profiles require RDNA4 (gfx12). Choose a stock profile.")
        if choice not in ("", "auto", "looper"):
            raise ValueError("This profile requires Looper. Choose a stock profile to change model patches.")
        if model and (model["arch"] != "qwen4exp" or model["quant"] not in ("", "gguf_ftype_15") or model["ktq"]):
            raise ValueError("This Looper profile needs a compatible Flash-Next or Qwen4 container.")
        mode = re.search(r"""(?im)^[ \t]*looper-mode[ \t]*:[ \t]*["']?([\w-]+)""", source)
        geometry = {"flash-next": (48, 2560), "hc-cascade": (40, 2048)}
        if model and mode and mode[1].lower() in geometry:
            layers, width = geometry[mode[1].lower()]
            if model.get("n_layers", layers) != layers or model.get("n_embd", width) != width:
                family = "Qwen3.8-Flash-Next" if layers == 48 else "Qwen4-35B-A3B"
                raise ValueError(f"This Looper preset needs {family} ({layers} layers, width {width}).")
        return dict(choices=[dict(id="looper", label="Radiance Looper")], selected="looper",
                    required=False, fixed=True, reason="Choose a stock profile to turn off Looper."), None, ""
    if model and provider == "ktq":
        if rdna3:
            raise ValueError("The bundled KTQ and EXL3 kernels require RDNA4.")
        if choice not in ("", "auto", "ktq"):
            raise ValueError("KTQ and EXL3 weights require the KTQ plugin.")
        if kernels and "ktqi" not in kernels and choice != "ktq":
            raise ValueError("This model requires ktqi in the profile's kernel list. Select a KTQ profile.")
    ernie = model.get("arch") == "ernie55"
    if ernie:
        if rdna3 or choice not in ("", "auto", "radiance", "ernie55"):
            raise ValueError("ERNIE-5.5 requires the RDNA4 libr4d_ernie55 kernels.")
        if kernels and "libr4d_ernie55" not in kernels and choice in ("", "auto"):
            raise ValueError("Use an ERNIE-5.5 profile with libr4d_ernie55 in its kernel list.")
    # The bundled Qwen4, ERNIE, GLM and KTQ patches have gfx12 device code only.
    # Preserve independently installed developer manifests and explicit profile policy.
    available = [row for row in installed(root) if not rdna3 or row not in BUILTINS]
    standard = ("libr3d", *STANDARD[1:]) if rdna3 else STANDARD
    matches = [row for row in available if _matches(row, model)]
    if ernie:
        matches = [row for row in BUILTINS if row["id"] == "ernie55"]
    if model and provider == "ktq":
        matches = [dict(id="ktq", label="keptn42 / KTQ", kernel="ktqi")]
    by_id = {row["id"]: row for row in matches}
    preserve = bool(kernels and choice in ("", "auto"))
    if preserve:
        named = [r["id"] for r in matches if r.get("kernel") in kernels]
        if len(named) > 1:
            active, reason = "auto", "Choose a model patch for this profile's kernel list."
        else:
            active, reason = named[0] if named else "off", "Using the profile's kernel list."
    elif choice == "radiance":
        active = "ernie55" if ernie else "glm" if "glm" in by_id else "off"
        reason = "Using Radiance with the model's required kernels."
    elif choice in ("", "auto") and len(matches) == 1 and matches[0]["id"] in ("qwen4", "pearcenator"):
        active, reason = "off", "Using native Radiance. The performance patch is optional."
    elif choice in ("", "auto"):
        active = matches[0]["id"] if len(matches) == 1 else "auto"
        reason = ("Detected " + matches[0]["label"] if len(matches) == 1 else
                  "Choose a developer patch or Off." if matches else
                  "No matching patch. The engine will check the architecture and quantization.")
    elif choice == "off":
        active, reason = "off", "Model patches disabled. Some containers require a plugin."
    elif choice in by_id:
        active, reason = choice, "Selected " + by_id[choice]["label"]
    else:
        raise ValueError("No compatible installed model plugin named " + choice + ".")
    required = active == "auto" and len(matches) > 1
    decision = dict(choices=[dict(id=k, label=r["label"]) for k, r in by_id.items()],
                    selected=active, reason=reason, required=required)
    if ernie or (model and provider == "ktq"):
        decision["fixed"] = True
    elif "glm" in by_id:
        decision["off_warning"] = "Without the model patch, loading or the first request can fail."
    # A profile's kernel list controls ordering. A selected developer reader
    # still needs its own home even when the order requires no override.
    home = active if active in by_id and active != "ktq" and by_id[active] not in BUILTINS else ""
    if preserve or required or (choice in ("", "auto") and active in ("auto", "off")
                                and model.get("arch") != "mistrallarge5"):
        return decision, None, home
    # Keep support libraries (including SpecHub) and stock fallback order. An
    # explicitly selected patch takes precedence over the profile's patch.
    removable = {r["kernel"] for r in BUILTINS} | KTQ_KERNELS
    # Dropping a developer home must also drop its private kernel. Keep a
    # shadowed stock library when switching back to the normal homes.
    for match in matches:
        name = match.get("kernel")
        if name in kernels and name not in removable and name not in standard:
            stem = kernel_stem(name)
            if not any((folder / dll).is_file() for folder in kernel_folders(root, homes)
                       for dll in (stem + ".dll", "lib" + stem + ".dll")):
                removable.add(name)
    order = [k for k in (kernels or standard) if k not in removable]
    if model.get("arch") == "mistrallarge5" and provider == "radiance" and not kernels:
        order.insert(0, "nano_r4d")
    if rdna3:
        order = list(dict.fromkeys("libr3d" if k == "libr4d" else k for k in order))
    row = by_id.get(active, {})
    if row.get("kernel"):
        if row["kernel"] in order:
            order.remove(row["kernel"])
        if active == "ktq":
            # select.cpp stops at the first plugin in hierarchy order with a matching row, before
            # any lower plugin's priority is read: KTQ's delta, nano_r4d and ktqi must precede stock
            # libr4d, not follow it. An explicit list loads only what it names, and upstream's TP1
            # and TP2 examples omit server.kernels while unconfigured discovery skips
            # libr4d_nemochonk and libr4d_museglimmer (core/plugin/loader.cpp).
            order = list(dict.fromkeys(ktq_kernels(model) + order))
        else:
            order.insert(0, row["kernel"])
    return decision, order or list(standard), home


def describe(path, source, root):
    return resolve(path, source, root)[0]


def validate(path, source, root, plugin=""):
    result = resolve(path, source, root, plugin)[0]
    if result["required"]:
        raise ValueError(result["reason"] + " Available plugins: " +
                         ", ".join(r["id"] for r in result["choices"]))
    return result


if __name__ == "__main__":
    try:
        model, config, selected, *homes = sys.argv[1:]
        preview = bool(homes and homes[0] == "--preview")
        if preview:
            homes.pop(0)
        source = Path(config).read_text(encoding="utf-8-sig")
        result, kernels, home = resolve(model, source, Path(__file__).resolve().parents[1],
                                        "" if selected == "-" else selected, homes=homes or None, preview=preview)
        if result["required"]:
            raise ValueError("Multiple matching patches. Use -Plugin off or -Plugin " +
                             " / ".join(r["id"] for r in result["choices"]))
        print(json.dumps(dict(provider=result["provider"], selected=result["selected"], kernels=kernels, home=home,
                              warning=result.get("off_warning") if result["selected"] == "off" else None)))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
