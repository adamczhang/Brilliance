"""Resolve installed Windows model patches. Listing files never loads plugin code."""
import json
import os
from pathlib import Path
import re
import struct
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_scan import header_stream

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
# KTQ architectures whose kernels ship in a separate delta library beside ktqi (radiance-ktq
# ktq-2.13.0-r0.7.8). The NemoChonk Nano KTQ presets also name libr4d_nemochonk and nano_r4d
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
    dict(id="qwen4", label="Code000-211 / RadianceQwen4", arch="qwen4exp", quant="",
         model_type="qwen4_moe", n_layers=40, n_embd=2048, kernel="libr4d_qwen4"),
    dict(id="ernie55", label="Code000-211 / RadianceErnie55", arch="ernie55", quant="",
         model_type="ernie5_5_moe", kernel="libr4d_ernie55"),
    dict(id="glm", label="Radiance / GLM", arch="glm5next", quant="", kernel="glm"),
)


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

        h = HEADER.unpack(stream.read(HEADER.size))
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
        if result["arch"] == "hyv4flash" and not result["quant"] and any(
                enc[i:i + 24].partition(b"\0")[0] == b"ktq_eblock" for i in range(0, len(enc), ENC_SIZE)):
            result["quant"] = "ktq"
        result["ktq"] = any(enc[i:i + 24].partition(b"\0")[0] in (b"ktqi", b"exl3i")
                            for i in range(0, len(enc), ENC_SIZE))
        if any(enc[i:i + 24].partition(b"\0")[0] == b"heph.d1/mxfp4/e2s2048"
               for i in range(0, len(enc), ENC_SIZE)):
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
        if (not IDENT.fullmatch(name) or name in RESERVED | {"auto", "off", "ktq"} or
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


def profile_choice(source):
    declarations = re.findall(r"(?im)^[ \t]*#[ \t]*brilliance-plugin:[ \t]*([^\r\n]*)", source)
    if len(declarations) > 1:
        raise ValueError("Use one brilliance-plugin directive per profile.")
    choice = declarations[0].strip() if declarations else ""
    if declarations and not IDENT.fullmatch(choice):
        raise ValueError("Invalid brilliance-plugin directive.")
    match = re.search(r"(?m)^  kernels[ \t]*:[ \t]*([^#\r\n]+)", source)
    kernels = [k.strip(" \t\"'") for k in match[1].split(",") if k.strip()] if match else []
    return choice, kernels


def resolve(path, source, root, plugin="", *, homes=None):
    directive, kernels = profile_choice(source)
    choice = plugin or directive
    if choice and not IDENT.fullmatch(choice):
        raise ValueError("Invalid plugin choice.")
    try:
        model = identity(path)
    except (OSError, ValueError, RuntimeError, struct.error):
        model = {}
    rdna3 = rdna3_only(root, homes)
    if model.get("heph"):
        if rdna3 or choice not in ("", "auto", "ktq"):
            raise ValueError("KTQ V1-Next requires RDNA4 and the KTQ plugin.")
        if kernels and "libr4d_heph" not in kernels:
            raise ValueError("Use a KTQ V1-Next preset or add libr4d_heph to kernels.")
    coder = model.get("arch") == "qwen4exp" and model.get("quant") == "gguf"
    if "q4g_kernels" in kernels:
        if rdna3:
            raise ValueError("Flash-Next Coder requires RDNA4 (gfx12).")
        if LOOPER_OPTIONS.search(source) or choice not in ("", "auto", "q4g"):
            raise ValueError("This Coder preset requires the GGUF plugin and cannot use other patches.")
        if model and (not coder or model.get("ktq") or model.get("n_layers", 48) != 48
                      or model.get("n_embd", 2560) != 2560):
            raise ValueError("Choose the Flash-Next Coder .rad packed from the IQ1_M GGUF.")
        return dict(choices=[dict(id="q4g", label="zzpanic / GGUF Coder")], selected="q4g",
                    required=False, fixed=True, reason="Using the Flash-Next Coder GGUF kernels."), None, ""
    if coder:
        raise ValueError("Use the Flash-Next Coder GGUF profile for this container.")
    if "sand_mem" in kernels:
        if rdna3 or choice not in ("", "auto", "nemosand") or LOOPER_OPTIONS.search(source):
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
    if "nano_r4d" in kernels:
        if rdna3:
            raise ValueError("NemoChonk GPU profiles require RDNA4 (gfx12).")
        if model and model["arch"] != "mistrallarge5":
            raise ValueError("This preset needs a NemoChonk container.")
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
            if model and model["quant"] not in ("ktq", "exl3"):
                raise ValueError("This NemoChonk Nano preset needs KTQ or EXL3 weights.")
            if choice not in ("", "auto", "ktq"):
                raise ValueError("This NemoChonk Nano preset requires the KTQ plugin.")
            return dict(choices=[dict(id="ktq", label="keptn42 / KTQ")], selected="ktq",
                        required=False, fixed=True, reason="Using the profile's NemoChonk KTQ kernels."), None, ""
        if model and (model["quant"] in ("ktq", "exl3") or model["ktq"]):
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
    # The bundled Qwen4, ERNIE, GLM and KTQ patches have gfx12 device code only.
    # Preserve independently installed developer manifests and explicit profile policy.
    available = [row for row in installed(root) if not rdna3 or row not in BUILTINS]
    standard = ("libr3d", *STANDARD[1:]) if rdna3 else STANDARD
    matches = [row for row in available if all(model.get(k) == row[k]
               for k in ("arch", "quant", "model_type", "n_layers", "n_embd") if k in row)]
    ktq = bool(model.get("ktq") or model.get("quant") in {"ktq", "exl3"})
    if ktq and not rdna3:
        matches.append(dict(id="ktq", label="keptn42 / KTQ", kernel="ktqi"))
    by_id = {row["id"]: row for row in matches}
    preserve = bool(kernels and not choice)
    if preserve:
        active = next((r["id"] for r in matches if r.get("kernel") in kernels), "off")
        reason = "Using the profile's kernel list."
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
    if ktq and rdna3:
        decision["off_warning"] = "The bundled KTQ and EXL3 kernels require RDNA4."
    elif ktq:
        decision["off_warning"] = "KTQ and EXL3 weights need the ktqi kernels. Off can prevent loading."
    elif "glm" in by_id or "ernie55" in by_id:
        decision["off_warning"] = "Without the model patch, loading or the first request can fail."
    if preserve or required or (active == "auto" and not kernels):
        return decision, None, ""
    # Keep support libraries (including SpecHub) and stock fallback order. An
    # explicitly selected patch takes precedence over the profile's patch.
    removable = {r["kernel"] for r in BUILTINS} | {"ktqi", "libr4d_heph", *KTQ_DELTAS.values()}
    order = [k for k in (kernels or standard) if k not in removable]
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
            delta = KTQ_DELTAS.get(model.get("arch"))
            if model.get("arch") == "hyv4flash" and model.get("quant") != "ktq":
                delta = None  # native Hy4 with EXL3 experts
            folders = kernel_folders(root, homes)

            def present(stem):
                return any((d / (stem + ".dll")).is_file() for d in folders)

            lead = ["libr4d_heph"] if model.get("heph") else []
            if delta and present(delta):
                lead.append(delta)
            # nemochonk_ktq's KTQ container keeps native layers and NemoChonk attention/router ops
            # that nano_r4d serves; the shipped KTQ presets order delta, nano_r4d, ktqi ahead of stock.
            if model.get("arch") == "mistrallarge5" and present("nano_r4d"):
                lead.append("nano_r4d")
            lead.append(row["kernel"])
            order = list(dict.fromkeys(lead + order))
        else:
            order.insert(0, row["kernel"])
    home = active if active not in ("off", "auto", "glm", "ktq", "qwen4", "ernie55") else ""
    return decision, order or list(standard), home


def describe(path, source, root):
    return resolve(path, source, root)[0]


def validate(path, source, root, plugin=""):
    result = resolve(path, source, root, plugin)[0]
    if result["required"]:
        raise ValueError(result["reason"] + " Available plugins: " +
                         ", ".join(r["id"] for r in result["choices"]))


if __name__ == "__main__":
    try:
        model, config, selected, *homes = sys.argv[1:]
        source = Path(config).read_text(encoding="utf-8-sig")
        result, kernels, home = resolve(model, source, Path(__file__).resolve().parents[1],
                                        "" if selected == "-" else selected, homes=homes or None)
        if result["required"]:
            raise ValueError("Multiple matching patches. Use -Plugin off or -Plugin " +
                             " / ".join(r["id"] for r in result["choices"]))
        print(json.dumps(dict(selected=result["selected"], kernels=kernels, home=home,
                              warning=result.get("off_warning") if result["selected"] == "off" else None)))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
