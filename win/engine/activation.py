"""Resolve the launcher plugin search path without loading a DLL.

The package catalog describes the homes. model_plugins owns model identification,
provider selection and kernel ordering. Use the same profile after fleet pruning
and the same stock homes for the decision and the launch.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
import re

from . import ktq_packs, model_plugins
from .model_plugins import kernel_stem as _stem


@dataclass
class Activation:
    homes: list[str]
    plugin: str = ""
    provider: str = ""


@dataclass
class _State:
    root: Path
    tree: Path
    source: str
    catalog: list[dict]
    stock: list[Path]
    split: bool
    inherited: bool
    kernels: list[str]
    directive: str
    looper: bool
    early: tuple | None = None


def _missing(why, preview):
    if not preview:
        raise RuntimeError(why)
    print(f"serve: WARNING: {why}; a start would stop here")


def _home(path):
    if ";" in str(path):
        raise RuntimeError("The plugin home path cannot contain a semicolon.")
    return path


def _stock_homes(tree, stock, inherited, split):
    if inherited:
        return [Path(home) for home in inherited.split(";") if home]
    base = tree / "share" / stock["install_home"]
    if split:
        if not base.is_dir():
            raise RuntimeError(f"Missing stock plugin home {base}.")
        return [_home(base)]
    for path in (tree / "share/brilliance", tree / stock["build_home"], base):
        if path.is_dir():
            return [_home(path)]
    return []


def _assert_cpu_kernels(tree, stock, inherited):
    candidates = [Path(home) for home in inherited.split(";") if home]
    candidates.extend((tree / "share" / stock["install_home"], tree / stock["build_home"]))
    for home in candidates:
        folder = home / "kernels"
        if folder.is_dir():
            missing = [name for name in ("libavx.dll", "libref.dll") if not (folder / name).is_file()]
            if missing:
                raise RuntimeError(f"-Cpu serves with the CPU kernels, and {folder} has no "
                                   + " or ".join(missing))
            break


def _ktq_home(state, profile, preview):
    path = _home(state.tree / "share/radiance-ktq")
    try:
        model_plugins.check_split_provider(state.tree, "ktq")
    except ValueError as exc:
        # An extra DLL must also block a preview. Missing DLLs are advisory
        # there so users can inspect a profile before installing a GPU build.
        expected = model_plugins.PROVIDER_DLLS["ktq"]
        missing = [name for name in sorted(expected) if not (path / name).is_file()]
        if not missing:
            raise RuntimeError(str(exc)) from exc
        for name in missing:
            relative = name.replace("/", "\\")
            _missing(f"profile {profile} needs share\\radiance-ktq\\{relative}. "
                     "Extract the whole Brilliance ZIP again into a new folder", preview)
        for kind in ("architectures", "quantizers", "kernels"):
            for dll in (path / kind).glob("*.dll"):
                if kind + "/" + dll.name.lower() not in expected:
                    raise RuntimeError(f"Unexpected plugin {dll} in {path}.")
    return path


def _overlays(state, kernels, cpu):
    shadows = [row for row in state.catalog if row["type"] == "shadow-architecture"]
    shadow_projects = {row["project"] for row in shadows}
    private = [row for row in state.catalog if row["type"] == "private-overlay"]
    extensions = [row for row in state.catalog if not cpu and row["type"] == "dll"
                  and row["kind"] == "kernels" and row["install_home"] != "radiance"
                  and row["project"] not in shadow_projects and row["project"] != "ktq"]
    stems = {_stem(k) for k in kernels}
    for row in private + extensions:
        if _stem(row["files"]) in stems:
            yield row
    if state.looper:
        looper = [row for row in shadows if row["project"] == "looper"]
        if len(looper) != 1:
            raise RuntimeError("This Brilliance has no unique Looper shadow architecture in its plugin catalog.")
        yield looper[0]


def _bundled_homes(state, row):
    # Bundled DLLs belong to the selected executable. A split package must
    # never fill a missing home from a leftover build tree beside it.
    yield state.tree / "share" / row["install_home"]
    if not state.split:
        yield state.tree / row["build_home"]


def _overlay_home(state, row, args, preview):
    installed = Path("share") / row["install_home"]
    marker = Path(row["kind"]) / row["files"]
    shadow = row["type"] == "shadow-architecture"
    for home in _bundled_homes(state, row):
        if (home / marker).is_file():
            if shadow and not (home / "kernels/loopk.dll").is_file():
                raise RuntimeError(f"profile {args.profile} needs kernels\\loopk.dll in the same "
                                   f"Looper plugin home as {marker}")
            return _home(home)
    location = f"({installed} beside bin\\, with {marker})"
    if shadow:
        raise RuntimeError(f"profile {args.profile} sets looper options, and this Brilliance has "
                           f"no Looper plugin home {location}; see docs\\LOOP.md")
    if not args.cpu:
        labels = {"ernie55": "ERNIE-5.5", "qwen4": "RadianceQwen4", "opencast": "RadianceOpenCast"}
        label = labels.get(row["project"], row["project"])
        _missing(f"profile {args.profile} names {marker.stem} in kernels:, and this Brilliance "
                 f"has no {label} plugin home {location}", preview)
    return None


def _model_home(state, name, profile, preview):
    installed = Path("share") / ("radiance-" + name)
    if name not in ("mesh", "tp4lab"):
        # Developer descriptors were matched under the launcher's root.
        return _home(state.root / installed)
    bundled = [row for row in state.catalog if row["type"] == "shadow-architecture"
               and row["install_home"] == installed.name]
    if len(bundled) != 1:
        raise RuntimeError(f"No unique {name} shadow architecture in the plugin catalog.")
    row = bundled[0]
    marker = Path(row["kind"]) / row["files"]
    for folder in _bundled_homes(state, row):
        if (folder / marker).is_file():
            break
    else:
        _missing(f"the model plugin {name} needs {installed / marker}. "
                 "Extract the whole Brilliance ZIP again into a new folder", preview)
        return _home(state.tree / installed)
    if name == "mesh" and not (folder / "kernels/libr4d_mesh.dll").is_file():
        _missing(f"profile {profile} needs the kernel plugin libr4d_mesh in the same home "
                 f"as the mesh architecture ({folder})", preview)
    return _home(folder)


def _check_kernels(homes, kernels, profile, preview):
    if not kernels or not homes or not all(p.is_dir() for p in homes):
        return
    stems = {_stem(k) for k in kernels}
    if "nano_r4d" in stems:
        arch = "nemosand" if "sand_mem" in stems else "nemochonk_ktq" if "ktqi" in stems else "mistrallarge5"
        if not any((home / "architectures" / (arch + ".dll")).is_file() for home in homes):
            _missing(f"profile {profile} needs the architecture plugin {arch}.dll in the active "
                     "plugin homes. Extract the whole Brilliance ZIP again into a new folder", preview)
    folders = [home / "kernels" for home in homes if (home / "kernels").is_dir()]
    if not folders:
        return
    have = {_stem(dll.name) for folder in folders for dll in folder.glob("*.dll") if dll.is_file()}
    for name in kernels:
        if _stem(name) in have:
            continue
        if _stem(name) == "r3d" and "r4d" in have:
            why = (f"profile {profile} requires libr3d.dll for RDNA 3. Use a separate source build with "
                   "-GpuTarget gfx1100 (RX 7900), gfx1101 (RX 7800 XT or 7700 XT), or gfx1102 "
                   "(RX 7600, 7600 XT or 7650 GRE). See win/SUPPORT.md.")
        else:
            why = (f"profile {profile} needs the kernel plugin {name} ({name}.dll in its kernels: "
                   f"list), which is not in this Brilliance's plugin homes ({'; '.join(map(str, folders))}). "
                   "Extract the whole Brilliance ZIP again into a new folder; security software "
                   "may have removed the file")
        _missing(why, preview)


def _resolve(state, args, kernels, model_home=""):
    preview = args.whatif or args.check
    homes = list(state.stock)
    reason = ""
    if model_home:
        # A developer kernel may share a stem with a bundled overlay. Only
        # prepend the selected developer home, keeping stock for the other ops.
        homes.insert(0, _model_home(state, model_home, args.profile, preview))
        reason = f"model plugin {model_home}"
    else:
        if state.split and not state.inherited and model_plugins.uses_ktq(kernels):
            homes.insert(0, _ktq_home(state, args.profile, preview))
            reason = "the profile's kernels: list selects ktq"
        # CPU launches still allow a profile's installed private architecture
        # overlay. They never require its GPU kernels or standalone extensions.
        for row in _overlays(state, state.kernels if args.cpu else kernels, args.cpu):
            home = _overlay_home(state, row, args, preview)
            if home is None:
                continue
            homes = [home] + [p for p in homes if p != home]
            if row["type"] == "shadow-architecture":
                reason = "the profile's looper options (docs\\LOOP.md)"
            else:
                reason = (f"the profile's kernels: list names {Path(row['files']).stem} "
                          f"(plugin\\{row['project']})")
    _check_kernels(homes, kernels, args.profile, preview)
    return homes, reason


def prepare(root, args, exe, lines, inherited_home, explicit_home=False):
    """Resolve the actual executable's homes and check fetch prerequisites."""
    root = Path(root).absolute()
    tree = Path(exe).absolute().parent.parent
    catalog_path = root / "libexec/brilliance/package.tsv"
    if not catalog_path.is_file():
        catalog_path = root / "cmake/package.tsv"
    with catalog_path.open(encoding="utf-8-sig", newline="") as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    stock = next((row for row in catalog if row["project"] == "radiance"), None)
    if not stock:
        raise RuntimeError(f"No stock plugin home in {catalog_path}.")
    source = "\n".join(lines)
    directive, kernels = model_plugins.profile_choice(source)
    looper = bool(model_plugins.LOOPER_OPTIONS.search(source))
    if not looper and re.search(r"(?im)^[ \t]*kernels\s*:[^#\r\n]*\b(?:lib)?loopk\b", source):
        raise RuntimeError("loopk requires a Looper profile with looper-mode under qwen4exp_fp8.")
    inherited = inherited_home or ""
    if args.cpu:
        _assert_cpu_kernels(tree, stock, inherited)
    split = ktq_packs.split_provider_homes(tree)
    homes = _stock_homes(tree, stock, inherited, split)
    if split and not inherited:
        for name in sorted(model_plugins.PROVIDER_DLLS["ktq"]):
            if (homes[0] / name).is_file():
                raise RuntimeError(f"Stale provider DLL in the stock plugin home: {homes[0] / name}. "
                                   "Extract the whole Brilliance ZIP into a new folder.")
    if inherited and not explicit_home and not args.install:
        foreign = [str(p) for p in homes if not Path(os.path.abspath(p)).is_relative_to(tree)]
        if foreign:
            print(f"serve: WARNING: RADIANCE_HOME is set ({inherited}), so plugins load from "
                  f"{'; '.join(foreign)} and not from this Brilliance's own share\\radiance. "
                  "Clear it in your shell and under Windows' environment variables unless you meant it.")
    state = _State(root, tree, source, catalog, homes, split, bool(inherited), kernels, directive, looper)
    if looper:
        state.early = _resolve(state, args, [] if args.cpu else kernels)
    elif (args.fetch and not (args.whatif or args.check or args.cpu)
          and (model_plugins.uses_ktq(kernels) or "nano_r4d" in kernels)):
        mesh = args.plugin == "mesh" or (args.plugin in (None, "", "auto") and directive == "mesh")
        _resolve(state, args, kernels, "mesh" if mesh else "")
    return state


def _decision(state, args, entry):
    path = Path(str(entry.model).strip().strip("\"'"))
    if path.suffix.lower() == ".gguf" and path.is_file():
        raise RuntimeError("Raw GGUF input must be packed into a supported .rad container first.")
    checkpoint = (path.is_dir() and (path / "config.json").is_file()
                  and any(p.is_file() for p in path.glob("*.safetensors")))
    if not checkpoint and not (path.suffix.lower() == ".rad" and path.is_file()):
        if args.plugin or state.directive:
            raise RuntimeError("Model patch selection requires a local .rad file and the packaged resolver.")
        return None
    try:
        search = {"homes": state.stock}
        if state.inherited:
            search["explicit_homes"] = True
        decision, order, home = model_plugins.resolve(
            path, state.source, state.root, args.plugin or "", **search, preview=args.whatif or args.check)
        if decision["required"]:
            choices = " / ".join(row["id"] for row in decision["choices"])
            raise ValueError("Multiple matching patches. Use -Plugin off or -Plugin " + choices)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{exc}\nCould not select a model plugin. Check the plugin choice above.") from exc
    return decision, order, home


def activate(state, args, served, server_env, server_from):
    """Apply model-specific choices only after overrides and downloads are known."""
    kernels = [] if args.cpu else state.kernels
    opencast = "opencast" in kernels
    single_gpu_model = not (args.cpu or args.install) and len(served) == 1
    if args.plugin or state.directive:
        if opencast:
            raise RuntimeError("Choose either an OpenCast profile or a model patch.")
        if not single_gpu_model:
            raise RuntimeError("Select a plugin for a single GPU-backed model outside service mode.")
    plugin = "looper" if state.looper else ""
    provider = model_home = ""
    result = _decision(state, args, served[0]) if single_gpu_model else None
    if result:
        decision, order, model_home = result
        if state.looper and (decision["selected"] != "looper" or order or model_home):
            raise RuntimeError("The selected model patch would replace the Looper profile. "
                               "Choose a stock profile to change patches.")
        if opencast and (order or model_home):
            raise RuntimeError("The model needs a different kernel order or plugin home. "
                               "Choose a compatible OpenCast profile.")
        plugin = "opencast" if opencast else decision["selected"]
        provider = decision["provider"]
        print(f"serve: inference provider {provider} for {served[0].name}")
        if decision["selected"] == "off" and decision.get("off_warning"):
            print("serve: WARNING: " + decision["off_warning"])
        if order:
            kernels = order
            server_env["BRILLIANCE_SERVER_KERNELS"] = ",".join(kernels)
            server_from["BRILLIANCE_SERVER_KERNELS"] = f"model plugin {plugin}"
            print(f"serve: model plugin {plugin} for {served[0].name}")

    homes, reason = state.early or _resolve(state, args, kernels, model_home)
    if reason:
        server_env["RADIANCE_HOME"] = ";".join(map(str, homes))
        server_from["RADIANCE_HOME"] = reason
    if state.looper:
        if not (args.check or args.whatif) and (
                args.cpu or not any((p / "kernels/libr4d.dll").is_file() for p in homes)):
            raise RuntimeError("Looper GPU profiles require RDNA4 (gfx12). Choose a stock profile.")
        if kernels and not any(_stem(k) == "loopk" for k in kernels):
            server_env["BRILLIANCE_SERVER_KERNELS"] = ",".join([*kernels, "loopk"])
            server_from["BRILLIANCE_SERVER_KERNELS"] = "the profile's Looper options"
    return Activation(list(map(str, homes)), plugin, provider)
