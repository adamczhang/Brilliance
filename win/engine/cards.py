"""HIP inventory and the launcher's selection of cards and fleet entries."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from . import settings as launcher_settings
from .model_files import MODEL_ENTRY, models_in


@dataclass(frozen=True)
class Device:
    index: int
    bus: int
    integrated: bool

    def __str__(self):
        return f"PCI bus {self.bus} (0x{self.bus:02x})" + (", integrated" if self.integrated else "")


@dataclass
class Selection:
    yaml: Path
    lines: list[str]
    mask: str | None
    card_lines: list[str]


class ProbeError(RuntimeError):
    """Inventory unavailable. A selector refusal or timeout instead stops a start."""


def _masked(devices, mask, renumber=False):
    """HIP stops at the first unusable ordinal."""
    shown = []
    for token in mask.split(","):
        if not re.fullmatch(r"\+?[0-9]+", token.strip()):
            break
        index = int(token)
        device = next((d for d in devices if d.index == index), None)
        if device is None:
            break
        shown.append(Device(len(shown), device.bus, device.integrated) if renumber else device)
    return shown


def _device(index, bus, flag, strict):
    if strict and flag not in ("0", "1"):
        raise ProbeError("Unknown HIP device type.")
    return Device(int(index), bus, flag == "1")


def _parse_probe(lines, strict):
    devices = []
    count = None
    for line in lines:
        if line.startswith("error "):
            raise ProbeError("the HIP runtime answered " + line[6:])
        if match := re.fullmatch(r"count ([0-9]+)", line):
            count = int(match[1])
        if match := re.fullmatch(r"device ([0-9]+) [\da-fA-F]+:([\da-fA-F]+):\S* (-?\d+)", line):
            devices.append(_device(match[1], int(match[2], 16), match[3], strict))
    if len(devices) != count:
        raise ProbeError("the HIP runtime's devices could not be read (" + " / ".join(lines[:3]) + ")")
    return devices


def _run_probe(program, whole, estimating, setup):
    seconds = os.getenv("BRILLIANCE_SERVE_HIP_TIMEOUT_S") if not setup else None
    limit = 60
    if seconds:
        if not re.fullmatch(r"\+?[0-9]+", seconds.strip()) or not 1 <= int(seconds) <= 3600:
            raise RuntimeError(f"BRILLIANCE_SERVE_HIP_TIMEOUT_S='{seconds}': the seconds the card probe "
                               "may take, a whole number from 1 to 3600")
        limit = int(seconds)

    env = os.environ.copy()
    if whole:
        env.pop("HIP_VISIBLE_DEVICES", None)
    pid = os.getpid()
    answer = Path(tempfile.gettempdir()) / f"brilliance-hip-probe-{pid}-{uuid.uuid4().hex}.txt"
    # Direct CreateProcess avoids the shell's zone dialog. Never inherit a caller's
    # pipe: on timeout the probe must be able to outlive the launcher independently.
    child = subprocess.Popen(
        [program, "--list-cards", "--out", str(answer), "--for-pid", str(pid)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        try:
            rc = child.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            # Ending a process in the graphics driver can leave the cards unusable.
            # --for-pid makes the helper discard an answer after the launcher exits.
            if estimating:
                print(f"serve: GPU inventory is still waiting for the driver (PID {child.pid}).", flush=True)
                child.wait()  # Keep Desktop's operation slot until HIP has closed.
                raise RuntimeError("the HIP runtime did not answer in time while listing the cards") from None
            error = ProbeError if setup else RuntimeError
            raise error(f"the HIP runtime did not answer within {limit} s while listing the cards "
                        f"(helper pid {child.pid}, left running). The graphics driver may be busy: "
                        "another program (a game, another GPU app) may be holding a card. "
                        "Close it or restart Windows, then try again. "
                        "(BRILLIANCE_SERVE_HIP_TIMEOUT_S sets the limit.)") from None
        lines = answer.read_text(encoding="utf-8-sig").splitlines() if answer.is_file() else []
        if rc == 2 and not any(lines):
            raise RuntimeError("radiance refused to start the card probe (exit 2, nothing written; "
                               f'no card was asked). Run "{program}" --list-cards in a console, '
                               "correct what it names, then start again")
        return lines
    finally:
        if child.returncode is not None:
            for path in (answer, answer.with_suffix(".txt.part")):
                with suppress(OSError):
                    path.unlink()


def probe(exe, *, whole=False, strict=False, estimating=False, setup=False):
    """Ask only for HIP's ordinal, PCI address and integrated flag, in a separate process."""
    launcher_settings.assert_selector()
    fake = os.getenv("BRILLIANCE_SERVE_TEST_DEVICES")
    if fake:
        if fake.lower() == "none":
            if setup:
                return []
            raise ProbeError("no HIP runtime (BRILLIANCE_SERVE_TEST_DEVICES=none)")
        devices = [_device(i, int(bus), flag, strict) for i, bus, flag in
                   (row.split(":") for row in fake.split(","))]
        mask = os.getenv("HIP_VISIBLE_DEVICES")
        return devices if whole or setup or not mask else _masked(devices, mask, renumber=True)

    program = os.getenv("BRILLIANCE_SERVE_TEST_HIP_PROBE")
    folder = Path(exe).parent
    if not setup and not program and not (folder / "amdhip64_7.dll").is_file():
        raise ProbeError(f"no HIP runtime beside radiance ({folder})")
    if setup and not program and not Path(exe).is_file():
        raise ProbeError(f"no radiance.exe at {exe} to ask for the cards")
    try:
        return _parse_probe(_run_probe(program or exe, whole, estimating, setup), strict)
    except (OSError, UnicodeError) as exc:
        raise ProbeError(str(exc)) from exc


def parse_bus(token):
    if re.fullmatch(r"[0-9]+", token):
        return int(token)
    if re.fullmatch(r"0x[0-9a-f]+", token, re.I):
        return int(token, 16)
    if match := re.fullmatch(r"(?:[0-9a-f]{4}:)?([0-9a-f]{2}):[0-9a-f]{2}\.[0-7]", token, re.I):
        return int(match[1], 16)
    raise RuntimeError(f"-Bus '{token}': a PCI bus is a decimal number as Windows shows it (3), "
                       "hex with 0x (0x20), or a PCI address as radiance logs it (0000:20:00.0)")


def _tokens(values):
    if isinstance(values, (list, tuple)):
        values = ",".join(map(str, values))
    return [v for v in re.split(r"[,\s]+", str(values)) if v] if values is not None else []


def _mask(cpu, buses, indices, saved, caller, devices, why):
    if cpu:
        return "-1", "-Cpu"
    if buses:
        if devices is None:
            raise RuntimeError(f"-Bus needs the HIP runtime's PCI ids, and there are none: {why}")
        selected = []
        for bus in buses:
            card = next((d for d in devices if d.bus == bus), None)
            if card is None:
                shown = "; ".join(map(str, devices))
                raise RuntimeError(f"no HIP device on PCI bus {bus} (HIP shows {shown})")
            if card.integrated and any(not d.integrated for d in devices):
                print(f"serve: note: PCI bus {bus} is the integrated GPU; beside a discrete card "
                      "the engine does not run on it")
            selected.append(str(card.index))
        origin = "settings.json cards " if saved else "-Bus "
        return ",".join(selected), origin + ",".join(map(str, buses))
    if indices:
        mask = ",".join(map(str, indices))
        return mask, "-Device " + mask
    if caller:
        return caller, "HIP_VISIBLE_DEVICES as this shell set it"
    if devices:
        discrete = [str(d.index) for d in devices if not d.integrated]
        if 0 < len(discrete) < len(devices):
            return ",".join(discrete), "no -Bus: every discrete card, the integrated GPU hidden"
    return None, "no -Bus: every card HIP shows"


def _describe(cpu, how, mask, devices, seen, whole, why):
    lines = [f"cards ({how}): HIP_VISIBLE_DEVICES" + (f"={mask}" if mask else " not set")]
    if cpu:
        lines.append("  no GPU: radiance serves on the CPU with the host backend (BRILLIANCE_DEVICE=host; "
                     "the HIP runtime is not asked for a device), the CPU kernels libavx,libref "
                     "and no speculative decoding")
    elif seen is None:
        lines.append(f"  the PCI buses are unknown here: {why}")
    elif not seen:
        lines.append("  radiance sees no card")
    else:
        scope = "before masking" if whole else "with the caller's mask"
        lines.extend(f"  selected {d}, HIP ordinal {d.index} {scope}" for d in seen)
        hidden = [str(d) for d in devices if whole and d not in seen]
        if hidden:
            lines.append("  hidden from HIP: " + "; ".join(hidden))
        if 0 < sum(d.integrated for d in seen) < len(seen):
            lines.append("  the integrated GPU is visible: the engine does not run on it, but it divides "
                         "the pinned-memory limit and turns elastic memory off. -Bus with the discrete "
                         "cards' buses hides it")
        elif len(seen) == 1:
            lines.append("  one visible card: elastic memory (VMM) can be on")
        else:
            lines.append(f"  {len(seen)} visible cards: elastic memory (VMM) is off by default")
    return lines


def _prune(result, count, args):
    """Remove whole model blocks only in simple fleets, preserving the rest verbatim."""
    if any(re.match(r"^groups\s*:", line, re.I) for line in result.lines):
        return
    entries = []
    for first, end in models_in(result.lines):
        name = MODEL_ENTRY.fullmatch(result.lines[first])[1].strip()
        tp = 1
        for line in result.lines[first + 1:end]:
            if re.match(r"^\s{3,}cards\s*:", line, re.I):
                return
            if match := re.match(r"^\s{3,}tp\s*:\s*(\d+)", line, re.I):
                tp = int(match[1])
        entries.append((name, tp, first, end))
    drop = [entry for entry in entries if entry[1] > count]
    if len(entries) < 2 or not drop:
        return
    if len(drop) == len(entries):
        if args.cpu:
            raise RuntimeError("-Cpu serves on one device (the host backend), and every model in "
                               f"{result.yaml} needs more (tp 2 or above)")
        raise RuntimeError(f"every model in {result.yaml} needs more than the {count} card(s) "
                           "radiance will see; name more with -Bus")

    names = ", ".join(entry[0] for entry in drop)
    out = [f"# {result.yaml} less the models that need more than {count} card(s), written by serve: {names}"]
    start = 0
    for _, _, first, end in drop:
        out.extend(result.lines[start:first])
        start = end
    out.extend(result.lines[start:])
    # Keep the stable reload path. Publish atomically so concurrent readers never
    # see partial YAML, and never write through a pre-existing link at that path.
    derived = Path(tempfile.gettempdir()) / f"brilliance-{result.yaml.stem}-{count}card.yaml"
    temp = tempfile.NamedTemporaryFile(dir=derived.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(("\n".join(out) + "\n").encode("utf-8"))
        temp_path.replace(derived)
    finally:
        temp_path.unlink(missing_ok=True)
    result.lines, result.yaml = out, derived
    reason = "-Cpu serves on one device" if args.cpu else f"radiance will see {count}"
    for name, tp, *_ in drop:
        msg = f"dropped {name}: it needs {tp} cards and {reason}"
        if not args.check:
            result.card_lines.append(msg)
        print("serve: " + msg)
    print(f"serve: radiance reads {derived}, the profile less those")


def select_cards(root, args, exe, yaml, lines, settings, from_settings):
    buses = [parse_bus(t) for t in _tokens(args.bus)]
    indices = [int(t) for t in _tokens(args.device)]
    if args.cpu and (buses or indices):
        raise RuntimeError("-Cpu uses no GPU: it takes neither -Bus nor -Device")
    caller = os.getenv("HIP_VISIBLE_DEVICES")
    inventory = not args.cpu and (not args.check or args.switchcheck)
    estimating = "estimatedir" in args.bound
    need = max([1] + [int(m[1]) for line in lines if (m := re.match(r"^\s+tp\s*:\s*(\d+)", line, re.I))])
    saved = None
    if inventory and not (buses or indices or caller):
        saved = settings.cards_for(need)
        if saved is not None:
            buses = saved
            from_settings.append(f"cards {','.join(map(str, buses))} for {need} "
                                 f"card{'s' if need > 1 else ''} (settings.json)")
    if from_settings:
        print("serve: settings: " + "; ".join(from_settings))

    whole = bool(buses or indices or not caller)
    devices, why = None, "not asked (-Check)"
    if inventory or buses:
        try:
            devices = probe(exe, whole=whole, strict=args.switchcheck or estimating, estimating=estimating)
        except ProbeError as exc:
            why = str(exc)
    mask, how = _mask(args.cpu, buses, indices, saved is not None, caller, devices, why)
    seen = _masked(devices, mask) if devices is not None and whole and mask else devices
    if args.switchcheck:
        if seen is None or len(seen) < need or (buses and len(seen) != need):
            raise RuntimeError(f"Switch needs {need} discrete HIP device(s). "
                               "Check the selected PCI buses and Brilliance settings.")
        used = set()
        for card in seen:
            if card.integrated or card.bus in used or sum(d.bus == card.bus for d in devices) != 1:
                raise RuntimeError(f"Switch needs a unique discrete HIP device on PCI bus {card.bus}.")
            used.add(card.bus)
    if estimating and (not seen or len(seen) != 1 or seen[0].integrated or buses != [seen[0].bus]
                       or sum(d.bus == seen[0].bus for d in devices) != 1):
        raise RuntimeError("GPU memory estimation needs exactly one unambiguous discrete HIP device "
                           "on the selected PCI bus.")
    report = _describe(args.cpu, how, mask, devices, seen, whole, why)
    if not args.check:
        for line in report:
            print("serve: " + line)
        if not args.cpu and seen == []:
            raise RuntimeError(f"radiance would see no card here ({how}), and would serve on the CPU "
                               "at a fraction of a card's speed. That is never done unasked: to serve on "
                               "the CPU, add -Cpu. Otherwise the cards HIP shows are above; check the "
                               "card in Device Manager, or name it with -Bus.")
    result = Selection(Path(yaml), lines, mask, report)
    if args.cpu or seen is not None:
        count = 1 if args.cpu else sum(not d.integrated for d in seen) or len(seen)
        _prune(result, count, args)
    return result
