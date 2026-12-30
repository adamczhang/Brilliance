"""Brilliance launcher settings, setup and first-start state. No engine imports at read time."""

import ipaddress
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


SCHEMA = 1
CLI = r'".\Brilliance Server.cmd"'
# The engine owns listener resolution. Read its --check report in both dry-run paths.
SERVER_VIEW = re.compile(r"server host (\S*) \((.*?)\), port (\d+) \((.*?)\), api key ([^\r\n]*)\r?$", re.M)
LABELS = {
    "model_dir": "model folder", "cards": "cards", "port": "port", "listen": "listen",
    "api_key": "API key", "update_channel": "update channel", "update_check": "update check",
    "profile_default": "default profile", "log_dir": "log folder",
}
SELECTOR = "BRL_BRT_PRIVATE_IMPL"
_selector_checked = False


def selector_refusal(value):
    return f"{SELECTOR} is retired. Unset it and restart. This build runs only Brilliance Runtime" if value else ""


def assert_selector():
    """A previous successful check implies the selector was empty. Never repeat its value."""
    global _selector_checked
    why = selector_refusal(os.environ.get(SELECTOR, ""))
    if why:
        if _selector_checked:
            raise ValueError(f"{SELECTOR} changed in this process after the launcher first read it. "
                             "Nothing more was started. Unset it in the shell, then start again")
        raise ValueError(f"{why}. Nothing was started")
    _selector_checked = True


def user_dir(root):
    """Preserve the path through the updater's current junction."""
    parent = root.parent
    if root.name.lower() in ("current", "current.old") and (parent / "versions").is_dir():
        return parent / "user"
    if parent.name.lower() == "versions" and ((parent.parent / "update-state.json").is_file()
                                              or (root / "MANIFEST.json").is_file()):
        return parent.parent / "user"
    return root / "user"


def _whole(value):
    return type(value) is int or (isinstance(value, float) and value.is_integer())


def _key_reference(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"off|env:[a-z_][a-z0-9_]*|file:[^\r\n\x00]+", value, re.I | re.ASCII):
        raise ValueError("takes off, env:NAME or file:PATH, never the key itself. "
                         "A key is never written to settings.json and a key itself does not belong on a command line")
    kind, separator, reference = value.partition(":")
    return kind.lower() + separator + reference


def read_key_file(path):
    # Never propagate a decoder diagnostic containing key material.
    try:
        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError
        value = file.read_text(encoding="utf-8-sig").rstrip("\r\n")
    except (ValueError, OSError):
        raise ValueError("api_key file: cannot read the key file as UTF-8. Check its path and permissions") from None
    if not value:
        raise ValueError("api_key file: the file is empty")
    if any(c in value for c in "\r\n\x00"):
        raise ValueError("api_key file: the file must hold only the key on one line")
    return value


def _listen(value):
    names = {"local": "127.0.0.1", "lan": "0.0.0.0", "localhost": "localhost"}
    if value.lower() in names:
        return names[value.lower()]
    try:
        ipaddress.ip_address(value)
    except ValueError:
        raise ValueError("give local, lan or an IP address") from None
    return value


def _validate(data, path, *, validate=True):
    schema = data.get("schema")
    if schema is not None and (not _whole(schema) or schema < 1):
        raise ValueError(f"{path}: schema takes a whole number from 1")
    if data.get("api_key") is not None:
        try:
            reference = _key_reference(data["api_key"])
        except ValueError as exc:
            raise ValueError(f"{path}: api_key {exc}") from None
        if validate:
            data["api_key"] = reference
    if not validate:  # The updater changes only the channel, preserving other versions' values.
        return
    for key in ("model_dir", "listen", "update_channel", "profile_default", "log_dir"):
        v = data.get(key)
        if v is not None and (not isinstance(v, str) or not v or "\x00" in v):
            raise ValueError(f"{path}: {key} takes a nonempty string")
    port = data.get("port")
    if port is not None:
        if not _whole(port) or not 1 <= port <= 65535:
            raise ValueError(f"{path}: port takes a port number from 1 to 65535")
        data["port"] = int(port)
    if data.get("listen"):
        try:
            _listen(data["listen"])
        except ValueError as exc:
            raise ValueError(f"{path}: listen: {exc}") from None
    if data.get("update_channel") and data["update_channel"].lower() not in ("stable", "prerelease"):
        raise ValueError(f"{path}: update_channel takes stable or prerelease")
    if data.get("update_check") is not None and type(data["update_check"]) is not bool:
        raise ValueError(f"{path}: update_check takes true or false")
    profile = data.get("profile_default")
    if profile:
        match = re.fullmatch(r"(experimental[\\/])?([a-z0-9][a-z0-9._-]*)", profile, re.I | re.ASCII)
        if not match:
            raise ValueError(f"{path}: profile_default takes a profile's name")
        name = match[2]
        if match[1] and name.lower() == "hy4-2card-m300-batch2048":
            name += "-legacy"
        data["profile_default"] = name
    buses = data.get("cards")
    if buses is not None:
        if not isinstance(buses, dict):
            raise ValueError(f"{path}: cards takes a map of card counts to PCI bus lists")
        normalized = {}
        for key, values in buses.items():
            key = key.lower()
            values = values if isinstance(values, list) else [values]
            if (not re.fullmatch(r"order|[1-9][0-9]?", key) or key in normalized or not values
                    or any(not _whole(n) or not 0 <= n <= 255 for n in values) or len(set(values)) != len(values)):
                raise ValueError(f"{path}: cards takes order or a card count and PCI bus numbers, each once")
            if key != "order" and len(values) != int(key):
                raise ValueError(f"{path}: cards.{key} names {len(values)} bus(es); it takes {key}")
            normalized[key] = list(map(int, values))
        data["cards"] = normalized


@dataclass
class Settings:
    path: Path
    data: dict = field(default_factory=dict, repr=False)
    original: bytes | None = field(default=None, repr=False)
    notes: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)
    summary: list = field(default_factory=list)
    secret_env: dict = field(default_factory=dict, repr=False)
    model_dir: str | None = None
    settings_hf_cache: str = ""

    @property
    def exists(self):
        return self.original is not None

    @property
    def newer(self):
        return (self.data.get("schema") or 1) > SCHEMA

    def cards_for(self, n):
        cards = self.data.get("cards") or {}
        if str(n) in cards:
            return cards[str(n)].copy()
        order = cards.get("order", [])
        return order[:n] if 0 < n <= len(order) else None


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def read_settings(path, *, validate=True):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return Settings(path)
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ValueError(f"{path} is not valid JSON. Fix it, or remove it and run -Setup") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds no settings object ({{...}}). Fix it, or remove it and run -Setup")
    known = {"schema", *LABELS}
    s = Settings(path, original=raw)
    for key, value in data.items():
        key = key.lower() if key.lower() in known else key
        if key in s.data:
            raise ValueError(f"{path}: duplicate setting {key}")
        s.data[key] = value
    _validate(s.data, path, validate=validate)
    if s.newer:
        s.notes.append(f"{path} was written by a newer Brilliance (schema {s.data['schema']}). "
                       "This version uses the settings it knows")
    unknown = [key for key in s.data if key not in known]
    if unknown:
        verb = "is not a setting" if len(unknown) == 1 else "are not settings"
        s.notes.append(f"{path}: {', '.join(unknown)} {verb} this version knows. Kept unchanged")
    return s


def read(root):
    return read_settings(user_dir(root) / "settings.json")


def _atomic_bytes(path, content, *, replace=True):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        if replace:
            tmp.replace(path)
        elif os.name == "nt":
            # On Windows rename refuses a destination created while setup waited for input.
            tmp.rename(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_json(path, data):
    _atomic_bytes(path, _json_bytes(data))


def write_settings(s, data, *, validate=True):
    if s.newer:
        raise ValueError(f"{s.path} was written by a newer Brilliance. This version does not rewrite it")
    updated = dict(data, schema=SCHEMA)
    _validate(updated, s.path, validate=validate)
    content = _json_bytes(updated)
    s.path.parent.mkdir(parents=True, exist_ok=True)
    if s.exists:
        if s.path.read_bytes() != s.original:
            raise ValueError(f"{s.path} changed during setup. Run again to keep the latest settings")
        if "schema" not in s.data:
            try:
                _atomic_bytes(s.path.with_name(s.path.name + ".schema-0.bak"), s.original, replace=False)
            except FileExistsError:
                pass
    _atomic_bytes(s.path, content, replace=s.exists)


def default_model_dir():
    """The platform cache before explicit, environment or saved overrides."""
    cache = os.getenv("XDG_CACHE_HOME") or os.getenv("LOCALAPPDATA")
    return str(Path(cache) / "radiance/hf") if cache else None


def effective(s, args=None):
    """Values with sources. Only these three environment settings are inherited."""
    defaults = {"model_dir": default_model_dir(),
                "cards": "every discrete card", "update_channel": "stable", "update_check": True}
    result = {}
    for key in LABELS:
        value = s.data.get(key)
        if value is not None:
            result[key] = (value, "settings.json")
        elif key in ("port", "listen", "api_key"):
            result[key] = (None, "the profile")
        else:
            result[key] = (defaults.get(key), "default")
    if os.getenv("BRILLIANCE_HF_CACHE"):
        result["model_dir"] = (os.environ["BRILLIANCE_HF_CACHE"], "BRILLIANCE_HF_CACHE")
    if os.getenv("BRILLIANCE_NO_UPDATE_CHECK") == "1":
        result["update_check"] = (False, "BRILLIANCE_NO_UPDATE_CHECK")
    if os.getenv("HIP_VISIBLE_DEVICES"):
        result["cards"] = ("HIP_VISIBLE_DEVICES=" + os.environ["HIP_VISIBLE_DEVICES"], "HIP_VISIBLE_DEVICES")
    if args:
        for key, switch in (("model_dir", "ModelDir"), ("port", "Port"), ("listen", "Listen"),
                            ("api_key", "ApiKey"), ("profile_default", "Profile")):
            value = getattr(args, switch.lower(), None)
            if value:
                result[key] = (value, "-" + switch)
    return result


def _native_profile(root, args):
    if (args.fetch or args.modelname or (args.draft and args.draft.lower() != "off") or args.sidecar
            or args.install or args.uninstall):
        raise ValueError("For companion files, downloads or a service, choose a profile.")
    model = Path(args.model)
    if not ((model.suffix.lower() == ".rad" and model.is_file()) or
            ((model / "config.json").is_file() and any(p.is_file() for p in model.glob("*.safetensors")))):
        raise ValueError("Without a profile, -Model requires a local .rad file or a checkpoint folder "
                         "with config.json and safetensors.")
    directory = root / "libexec"
    packaged = directory / "brilliance/native-local.yaml"
    return str(packaged if packaged.is_file() else directory / "native-local.yaml")


def apply(root, args):
    """Resolve launch arguments. Keep the file key out of printable arguments and diagnostics."""
    if not args.uninstall:
        assert_selector()
    if args.channel or args.updatecheck or args.logdir:
        raise ValueError("-Channel goes with -Update or -Setup. -UpdateCheck and -LogDir go with -Setup")
    s = read(root)
    for note in s.notes:
        print("serve: note:", note)
    values = effective(s, args)
    if not args.profile:
        if args.model:
            args.profile = _native_profile(root, args)
        elif s.data.get("profile_default"):
            args.profile = s.data["profile_default"]
            s.summary.append(f"profile {args.profile} (settings.json)")
        else:
            raise ValueError("give -Model <local.rad> or name a profile from -ListProfiles, "
                             "or run -Setup -Profile <name> to save a default profile")
    for key, env in (("port", "BRILLIANCE_SERVER_PORT"), ("listen", "BRILLIANCE_SERVER_HOST"),
                     ("api_key", "BRILLIANCE_SERVER_API_KEY")):
        value, source = values[key]
        if source == "settings.json":
            s.sources[env] = source
            s.summary.append(f"{LABELS[key]} {value} ({source})")
    args.port = values["port"][0] or 0
    if args.port and not 1 <= args.port <= 65535:
        raise ValueError("-Port takes a port number from 1 to 65535")
    listen = values["listen"][0]
    args.listen = _listen(listen) if listen else ""
    key = values["api_key"][0]
    args.apikey = _key_reference(key) if key else ""
    if args.apikey.startswith("file:"):
        s.secret_env["BRILLIANCE_SETTINGS_API_KEY"] = read_key_file(args.apikey[5:])
        args.apikey = "env:BRILLIANCE_SETTINGS_API_KEY"
    s.model_dir, source = values["model_dir"]
    if source in ("settings.json", "BRILLIANCE_HF_CACHE"):
        s.summary.append(f"model folder {s.model_dir} ({source})")
    if source == "settings.json":
        s.settings_hf_cache = s.model_dir
        s.sources["BRILLIANCE_HF_CACHE"] = "settings.json model_dir"
    return s


def _display(value):
    if isinstance(value, dict):
        return "; ".join(f"{k}: {','.join(map(str, buses))}" for k, buses in value.items())
    if isinstance(value, bool):
        return str(value).lower()
    return str(value) if value is not None else ""


def _show(root, s):
    from . import profile_cli

    print(f"setup: settings file {s.path}" + ("" if s.exists else " (not written yet)"))
    values = effective(s)
    for key, label in LABELS.items():
        value, source = values[key]
        shown = _display(value)
        if key == "update_check":
            shown = "on" if value else "off"
        elif value is None:
            shown = {"profile_default": "none: name one", "log_dir": "the current folder"}.get(key, "the profile's")
        elif key == "listen":
            shown = f"{value} ({_listen(value)})"
        elif key == "profile_default":
            name, title = profile_cli.recommendation(root, value)
            if title:
                shown = f"{name}  {title}" + (f" (saved as {value})" if value != name else "")
        print(f"  {label:<16} {shown}  ({source})")
    if values["cards"][1] == "HIP_VISIBLE_DEVICES":
        print("  (HIP_VISIBLE_DEVICES is set in this shell. It chooses the cards instead of settings.json)")


def can_ask(no_prompt):
    return not no_prompt and (os.getenv("BRILLIANCE_SERVE_TEST_INTERACTIVE") == "1"
                              or bool(sys.stdin and sys.stdin.isatty()))


def _ask(question, default, parse):
    for _ in range(5):
        try:
            reply = input(f"setup: {question} [{default}] ").strip() or default
        except EOFError:
            raise ValueError("the input ended before setup was done") from None
        try:
            return parse(reply)
        except ValueError as exc:
            print(f"setup: {exc}")
    raise ValueError(f"no usable answer to '{question}'")


def _choice(*options):
    def parse(value):
        if value.lower() not in options:
            raise ValueError(" or ".join(options))
        return value.lower()
    return parse


def _yes(question, default):
    return _ask(question, default, _choice("y", "yes", "n", "no")).startswith("y")


def _port(value):
    if not re.fullmatch(r"[0-9]{1,5}", str(value)) or not 1 <= int(value) <= 65535:
        raise ValueError("a port number from 1 to 65535")
    return int(value)


def _folder(value):
    if not value:
        raise ValueError("give a folder")
    return os.path.abspath(os.path.expanduser(value))


def _check_folder(md):
    try:
        Path(md).mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=md, prefix=".brilliance-write-test-") as stream:
            stream.write(b"x")
        free = shutil.disk_usage(md).free / 2**30
    except OSError as exc:
        raise ValueError(f"the model folder {md} cannot be written to ({exc})") from None
    print(f"setup: model folder {md}: writable, {free:,.0f} GiB free")
    if free < 20:
        print("setup: note: under 20 GiB free there. Most models need much more")


def _save_cache(md):
    if os.getenv("BRILLIANCE_SERVE_TEST_INTERACTIVE") == "1":
        print("setup: (a test: BRILLIANCE_HF_CACHE would be set for the account here)")
        return
    import ctypes
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        winreg.SetValueEx(key, "BRILLIANCE_HF_CACHE", 0, winreg.REG_SZ, md)
    # WM_SETTINGCHANGE to notify Explorer and other launchers.
    ctypes.windll.user32.SendMessageTimeoutW(0xffff, 0x1a, 0, "Environment", 2, 5000, None)
    print("setup: set for your account. New terminal windows have it")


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


def _setup_cards(root, args, data, ask):
    from . import cards, processes

    exe = processes.launch_executable(root, args.exe)
    try:
        devices = cards.probe(exe, setup=True)
    except cards.ProbeError as exc:
        # A selector or start refusal propagates. Missing inventory alone allows manual configuration.
        print(f"setup: the cards could not be listed ({exc})")
        devices = []
    if devices:
        print("setup: the cards HIP shows:")
        adapters = {}
        if not os.getenv("BRILLIANCE_SERVE_TEST_DEVICES"):
            try:
                adapters = {d["bus"]: d for d in windows_adapters()}
            except OSError:
                pass  # HIP already gave us the bus, even if Windows cannot supply the label.
        for device in devices:
            line = f"  PCI bus {device.bus}"
            info = adapters.get(device.bus)
            if info:
                line += ": " + info["name"]
                if info["bytes"]:
                    line += f", {info['bytes'] / 2**30:.1f} GiB"
            print(line + (" (integrated)" if device.integrated else ""))
    discrete = [c.bus for c in devices if not c.integrated]

    def order_from(value):
        if isinstance(value, (list, tuple)):
            value = ",".join(map(str, value))
        try:
            order = [cards.parse_bus(bus) for bus in re.split(r"[,\s]+", value) if bus]
        except (RuntimeError, ValueError):
            raise ValueError("give PCI bus numbers, comma-separated (3,9)") from None
        if not order or any(not 0 <= n <= 255 for n in order):
            raise ValueError("give PCI bus numbers, comma-separated (3,9)")
        if len(set(order)) != len(order):
            raise ValueError("each bus once")
        for bus in order:
            if devices and bus not in discrete:
                raise ValueError(f"no discrete card on PCI bus {bus}")
        return order

    order = None
    if args.bus:
        order = order_from(args.bus)
    elif ask and len(discrete) > 1:
        current = (data.get("cards") or {}).get("order") or sorted(discrete)
        print("setup: A profile for one card takes the first, for two the first two, and so on.")
        print("setup: Put a card on an x4 link last. Cards that share a model wait on the slowest link.")
        order = _ask("Card order, by PCI bus", ",".join(map(str, current)), order_from)
    elif len(discrete) == 1 and not data.get("cards"):
        order = discrete
    if order:
        data["cards"] = {"order": order, **{str(n): order[:n] for n in range(1, len(order) + 1)}}
    return len(order or discrete)


def _suggest(root, count):
    from . import model_files, profile_cli

    print(f"setup: Browse with {CLI} -ListProfiles or inspect a name with -ProfileInfo <name>.")
    try:
        rec = json.loads((root / "libexec/brilliance/recommended.json").read_text(encoding="utf-8-sig"))
        first = rec["first_test"]
        use = max(n for n in (1, 2, 4) if n <= max(1, count))
        suggestion = model_files.canonical_profile(rec.get("suggested", {}).get(str(use)))
        choices = {model_files.canonical_profile(row["profile"]): row
                   for row in rec["recommended"] if row["tp"] == use}
        first_name = model_files.canonical_profile(first["profile"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        print(f"setup: next: {CLI} <profile> -Fetch (see Recommended models in README.md)")
        return

    def size(entry):
        gib = entry.get("download_gib")
        return f" ({gib} GiB to download)" if gib is not None else ""

    def command(title, profile, row):
        name, label = profile_cli.recommendation(root, profile)
        print(f"setup: {title}: {CLI} {name} -Fetch{size(row)}")
        if label:
            print("  " + label)

    command("a quick first test", first_name, first)
    choices.pop(first_name, None)
    label = f"{use} card" + ("s" if use != 1 else "")
    if suggestion == first_name:
        print(f"setup: The first test is also recommended for {label}.")
    elif suggestion:
        command(f"recommended for {label}", suggestion, choices.pop(suggestion, {}))
    if choices:
        print(f"setup: also for {label}:")
        for profile, row in choices.items():
            name, title = profile_cli.recommendation(root, profile)
            print("  " + name + size(row) + ("  " + title if title else ""))
    print('setup: See docs/SUPPORT.md in the package for model families and speeds.')


def setup(root, args):
    allowed = {"setup", "show", "profile", "modeldir", "bus", "port", "listen", "apikey",
               "channel", "updatecheck", "logdir", "noprompt", "exe"}
    if args.bound - allowed:
        raise ValueError("-Setup takes only a default profile, -ModelDir, -Bus, -Port, -Listen, -ApiKey, "
                         "-Channel, -UpdateCheck, -LogDir, -NoPrompt, -Exe and -Show")
    if args.show and args.bound - {"setup", "show"}:
        raise ValueError("-Setup -Show prints the settings. It takes nothing else")
    if not args.show:
        assert_selector()
    s = read(root)
    for note in s.notes:
        print("setup: note:", note)
    if args.show:
        _show(root, s)
        return 0
    if s.newer:
        raise ValueError(f"{s.path} was written by a newer Brilliance. -Setup does not rewrite it")
    ask = can_ask(args.noprompt)
    if not ask and not args.noprompt:
        raise ValueError(f"there is no console to ask in. Give the values with {CLI} -Setup -NoPrompt "
                         "-ModelDir <folder> -Bus <buses> -Port <port> -Listen local|lan -ApiKey off|env:NAME|file:PATH")
    data = dict(s.data, schema=SCHEMA)
    values = effective(s)

    def setting(key, switch, question, default, parse):
        if switch in args.bound:
            try:
                data[key] = parse(getattr(args, switch))
            except ValueError as exc:
                raise ValueError(f"-{switch}: {exc}") from None
        elif ask:
            data[key] = _ask(question, default, parse)

    setting("model_dir", "modeldir", "Model folder (where -Fetch downloads models)",
            values["model_dir"][0] or "", _folder)
    if ask or args.modeldir:
        _check_folder(data["model_dir"])
    count = _setup_cards(root, args, data, ask)
    setting("port", "port", "Port", str(data.get("port") or 8000), _port)

    def listen(value):
        _listen(value)
        return value

    setting("listen", "listen", "Listen on this machine only (local) or the local network (lan)",
            data.get("listen") or "local", listen)
    setting("api_key", "apikey", "API key: off, env:NAME or file:PATH, never the key itself",
            data.get("api_key") or "off", _key_reference)
    key = data.get("api_key") or "off"
    if (args.apikey or ask) and key.startswith("file:"):
        read_key_file(key[5:])
    address = _listen(data.get("listen") or "local")
    if address not in ("127.0.0.1", "localhost", "::1") and key == "off":
        print(f"setup: note: listening on {address} with no API key: anything that reaches the port can use the server")
    setting("update_channel", "channel", "Update channel: stable or prerelease", values["update_channel"][0],
            _choice("stable", "prerelease"))
    # A temporary environment opt-out should never become a permanent preference.
    setting("update_check", "updatecheck", "Allow a daily release check (on or off, no automatic downloads)",
            "off" if data.get("update_check") is False else "on", lambda v: _choice("on", "off")(v) == "on")
    if args.profile:
        from . import profile_index
        data["profile_default"] = profile_index.resolve(args.profile)
    if args.logdir:
        data["log_dir"] = _folder(args.logdir)
    _validate(data, s.path)
    print(f"setup: settings for {s.path}")
    for key in LABELS:
        if key in data:
            print(f"  {key:<16} {_display(data[key])}")
    if ask and not _yes("Write these settings? (y/n)", "y"):
        print("setup: nothing was written")
        return 1
    write_settings(s, data)
    print(f"setup: wrote {s.path}")
    if ask and os.getenv("BRILLIANCE_HF_CACHE") != data["model_dir"]:
        if _yes(f"Also set BRILLIANCE_HF_CACHE={data['model_dir']} for your Windows account? (y/n)", "n"):
            _save_cache(data["model_dir"])
    _suggest(root, count)
    return 0


def _non_start(args):
    return any(getattr(args, name, None) for name in ("check", "whatif", "advise", "install", "uninstall",
                                                      "estimatedir", "setup", "show"))


def offer_setup(root, args):
    if (args.background or _non_start(args) or not can_ask(args.noprompt)
            or not (root / "MANIFEST.json").is_file()):
        return
    path = user_dir(root) / "settings.json"
    if path.exists():
        return
    try:
        input(f"serve: Run {CLI} -Setup to save your model folder and cards. Press Enter to continue with defaults ")
        write_settings(Settings(path), {})
        print(f"serve: (not asked again. {path} holds no settings yet)")
    except (EOFError, OSError):
        pass


QUIET_SECONDS = 20
FIRST_NOTE = ("Windows Security is checking the new files. This happens once after unpacking "
              "and can take a few minutes.")


def first_start_state(root):
    """A checkout, an invalid manifest or an unreadable marker must not change the stall report."""
    marker = user_dir(root) / "first-start.txt"
    state = {"schema": 1, "first_start": False, "copy": "", "marker": str(marker.absolute()),
             "quiet_s": QUIET_SECONDS, "note": FIRST_NOTE}
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            return state
        version, commit, variant = (manifest.get(k) for k in ("brilliance", "source_commit", "variant"))
        if not all(isinstance(v, str) and v for v in (version, commit)):
            return state
        state["copy"] = f"{version}+{commit}"
        if isinstance(variant, str) and variant:
            state["copy"] += " " + variant
        try:
            done = marker.read_text(encoding="utf-8-sig").strip()
        except FileNotFoundError:
            done = ""
        state["first_start"] = done != state["copy"]
    except (ValueError, OSError, RecursionError):
        pass
    return state


def _write_state(path, state):
    if path and Path(path).name.lower() == "first-start.json" and Path(path).parent.is_dir():
        atomic_json(Path(path), state)
        return True
    return False


@dataclass
class FirstStartWatch:
    """Observe the console without redirecting engine output or changing Ctrl-C handling."""
    launch: str
    quiet_s: float = QUIET_SECONDS
    anchored: bool = False
    last: str | None = field(default=None, repr=False)
    since: float = 0
    said: bool = False
    done: bool = False

    def step(self, screen, now):
        if self.done:
            return
        if self.last is None:
            self.anchored = bool(self.launch and self.launch in screen)
        # After the launch line scrolls off, the whole tail belongs to this start.
        if self.anchored and "server: listening on http" in screen.rpartition(self.launch)[2]:
            self.done = True
            return "ready"
        if screen != self.last:
            self.last = screen
            self.since = now
        elif not self.said and now - self.since >= self.quiet_s:
            self.said = True
            return "say"


def _console_reader():
    """Read the visible rows through the cursor as one string, including wrapped lines."""
    if os.name != "nt":
        raise OSError("no Windows console")
    import ctypes as ct
    import msvcrt
    from ctypes import wintypes as wt

    class Coord(ct.Structure):
        _fields_ = [("x", ct.c_short), ("y", ct.c_short)]

    class Buffer(ct.Structure):
        _fields_ = [("size", Coord), ("cursor", Coord), ("attributes", wt.WORD),
                    ("window", ct.c_short * 4), ("maximum", Coord)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    handle = wt.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno()))
    kernel.GetConsoleScreenBufferInfo.argtypes = [wt.HANDLE, ct.POINTER(Buffer)]
    kernel.ReadConsoleOutputCharacterW.argtypes = [wt.HANDLE, wt.LPWSTR, wt.DWORD, Coord, ct.POINTER(wt.DWORD)]

    def read_tail():
        info = Buffer()
        if not kernel.GetConsoleScreenBufferInfo(handle, ct.byref(info)):
            raise ct.WinError(ct.get_last_error())
        top = max(0, info.cursor.y - (info.window[3] - info.window[1]))
        size = info.size.x * (info.cursor.y - top + 1)
        chars = ct.create_unicode_buffer(size)
        n = wt.DWORD()
        if not kernel.ReadConsoleOutputCharacterW(handle, chars, size, Coord(0, top), ct.byref(n)):
            raise ct.WinError(ct.get_last_error())
        return f"{info.cursor.x},{info.cursor.y}|" + chars[:n.value]

    return read_tail


def _watch_console(stop, state, launch, read_tail, initial=None):
    watch = FirstStartWatch(launch, state["quiet_s"])
    try:
        if initial is not None:
            watch.step(initial, time.monotonic())
        while not stop.wait(1):
            action = watch.step(read_tail(), time.monotonic())
            if action == "ready":
                marker = Path(state["marker"])
                marker.parent.mkdir(parents=True, exist_ok=True)
                _atomic_bytes(marker, (state["copy"] + "\n").encode("utf-8"))
                return
            if action == "say":
                print(f"\nserve: {state['note']}", flush=True)
    except (OSError, ValueError):
        pass  # The console and marker are optional.


@contextmanager
def first_start(root, args, env, launch_line=""):
    """Only soften the child's stall report when Desktop or the console can record readiness."""
    env.pop("BRILLIANCE_FIRST_START", None)
    worker = None
    stop = threading.Event()
    if not _non_start(args):
        try:
            if args.background:
                path = env.get("BRILLIANCE_FIRST_START_STATE")
                if path:
                    state = first_start_state(root)
                    if _write_state(path, state) and state["first_start"]:
                        env["BRILLIANCE_FIRST_START"] = "1"
            elif launch_line and sys.stdout and sys.stderr and sys.stdout.isatty() and sys.stderr.isatty():
                state = first_start_state(root)
                if state["first_start"]:
                    sys.stdout.flush()
                    reader = _console_reader()
                    # Capture the launch line before fast startup output scrolls it off the console.
                    initial = reader()
                    thread = threading.Thread(target=_watch_console, args=(stop, state, launch_line, reader, initial),
                                              daemon=True)
                    thread.start()
                    worker = thread
                    env["BRILLIANCE_FIRST_START"] = "1"
        except (OSError, ValueError, RuntimeError):
            pass
    try:
        yield
    finally:
        if worker:
            stop.set()
            worker.join()
