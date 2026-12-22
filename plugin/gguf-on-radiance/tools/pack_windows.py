"""Offline Windows packer for the two Flash-Next Coder IQ1_M shards. See PACK_WINDOWS.md."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drafter
import gguflib
import skeleton

# gguf-on-radiance v0.1.3's all-zeros check, unchanged beside this script.
CHECK = Path(__file__).resolve().with_name("check_pack.py")
FORMATS = ("IQ1_M", "IQ3_S", "Q2_0", "IQ2_XS", "IQ3_XXS")
FIRST = "IQ1_M-00001-of-00002.gguf"
VISION = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
HEAD = ("mtp.", drafter.LAYER)


def local(value, *, new=False):
    """Reject network/device syntax before doing any filesystem lookup."""
    raw = str(value).replace("/", "\\")
    if not re.fullmatch(r"[A-Za-z]:\\[^:;]*", raw) or not raw.isascii():
        raise ValueError(f"expected a local ASCII drive path: {value}")
    path = Path(raw)
    if any(part.endswith((" ", ".")) or re.match(
            r"(?i)^(con|prn|aux|nul|com[0-9]|lpt[0-9]) *(\.|$)", part)
           or re.search(r'[<>|"?*\x00-\x1f]', part) for part in path.parts[1:]):
        raise ValueError(f"unsafe path: {path}")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    target = ctypes.create_unicode_buffer(1024)
    if (not kernel.QueryDosDeviceW(path.drive, target, len(target))
            or not target.value.startswith("\\Device\\HarddiskVolume")
            or kernel.GetDriveTypeW(path.anchor) != 3):
        raise ValueError(f"expected a fixed local volume: {path}")
    for part in [*reversed(path.parents), path]:
        attrs = kernel.GetFileAttributesW(str(part))
        if attrs == -1:
            if new and part == path and ctypes.get_last_error() == 2:
                return path
            raise ctypes.WinError(ctypes.get_last_error())
        # Reparse points (including junctions), offline files and recall-on-access.
        if attrs & (0x400 | 0x1000 | 0x40000 | 0x400000):
            raise ValueError(f"not a plain local path: {part}")
    if new:
        raise FileExistsError(f"refusing to overwrite {path}")
    return path


def regular(path):
    path = local(path)
    if not path.is_file():
        raise ValueError(f"expected a file: {path}")
    return path


def inputs(directory):
    directory = local(directory)
    # Refuse ambiguous directories rather than picking the first quant found.
    dirs = [directory] + [local(directory / fmt) for fmt in FORMATS
                          if os.path.lexists(directory / fmt)]
    suffixes = tuple(fmt + "-00001-of-00002.gguf" for fmt in FORMATS)
    matches = [p for root in dirs for p in root.iterdir() if p.name.endswith(suffixes)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one supported Flash-Next shard set in {directory}")
    first = matches[0]
    if "," in str(first):
        raise ValueError("commas cannot be represented in converter option lists")
    for shard in gguflib.shard_paths(str(first)):
        regular(shard)
    return first, regular(directory / VISION)


def stage_plugins(home, work, host_kernel, donor):
    # The loader opens DLLs before filtering the hierarchy. Keep device kernels out.
    dest = work / "home"
    kernels = ["libref"]
    files = [("architectures", "qwen4exp_gguf"), ("quantizers", "ggufimport")]
    if donor:
        files.append(("quantizers", "libquant"))
    if any(p.name.lower() == "libavx.dll" for p in local(home / "kernels").iterdir()):
        kernels.insert(0, "libavx")
    files.extend(("kernels", name) for name in kernels)
    for kind, name in files:
        src = regular(home / kind / (name + ".dll"))
        (dest / kind).mkdir(parents=True, exist_ok=True)
        with src.open("rb") as inp, (dest / kind / src.name).open("xb") as out:
            shutil.copyfileobj(inp, out)
    if host_kernel is not None:
        src = regular(host_kernel)
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.dll", src.name, re.I):
            raise ValueError("expected a host kernel DLL")
        with src.open("rb") as inp, (dest / "kernels" / src.name).open("xb") as out:
            shutil.copyfileobj(inp, out)
        kernels.insert(0, src.stem)
    return dest, ",".join(kernels)


def host_env(bindir, work, home, kernels, first):
    system = local(os.environ["SystemRoot"])
    return {
        "SystemRoot": str(system), "WINDIR": str(system),
        "PATH": os.pathsep.join(map(str, (bindir, system / "System32", system))),
        "TEMP": str(work), "TMP": str(work),
        "BRILLIANCE_DEVICE": "host", "HIP_VISIBLE_DEVICES": "-1",
        "ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1",
        "RADIANCE_HOME": str(home), "RADIANCE_KERNELS": kernels,
        "QPACK_SRC": first.as_posix(),
    }


def run(argv, env, log):
    print(f"{log.name} ...", flush=True)
    with log.open("xb") as stream:
        result = subprocess.run(list(map(str, argv)), env=env, cwd=log.parent,
                                stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} exited {result.returncode}, see {log}")


def donor_entries(listing):
    # The original Flash-Next IQR-V4 donor records this relative calibration
    # identifier. Reuse needs the exact option string. Keep other paths out.
    option = r"(?:calib=calib/w4nl-calib|[\w.-]+=[\w.*+-]+)"
    safe_rule = re.compile(rf"[\w.-]+(?: {option}(?:,{option})*)?", re.ASCII)
    entries = drafter.entries(listing)
    for name, (enc, shape, _, rule) in entries.items():
        if not re.fullmatch(r"[\w.]+", name, re.ASCII):
            raise ValueError(f"unsafe donor tensor name: {name}")
        if rule == "checkpoint":
            if enc != "bf16":
                raise ValueError(f"unsupported plain head tensor: {name} {enc}")
        elif (not safe_rule.fullmatch(rule)
              or rule.split()[0] == "ggufimport"):
            raise ValueError(f"unsafe or unsupported donor rule for {name}: {rule}")
        if not all(shape):
            raise ValueError(f"empty donor tensor: {name}")
    return entries


def gguf_donor(listing):
    """A pack made from a GGUF already stores the head's norm gains with the +1 (gguf-on-radiance v0.1.2)."""
    with open(listing, encoding="utf-8", errors="replace") as f:
        return any(re.fullmatch(r"\s*source quant\s+gguf\s*", line) for line in f)


def check_weights(work, rad):
    """Refuse a pack with an all-zero weight, which loads and then writes gibberish (check_pack.py)."""
    log = work / "check_pack.log"
    with log.open("xb") as stream:
        result = subprocess.run([sys.executable, "-I", "-B", str(CHECK), str(work / "pack.list"), str(rad)],
                                cwd=work, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise ValueError(f"empty weights in the pack, see {log}")


def check_plan(work, first, head):
    """Cover every I8 stub and prevent --reuse from substituting unrelated weights."""
    with (work / "skel/model.safetensors").open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    stubs = {n for n, t in header.items() if t["dtype"] == "I8"}
    if not stubs:
        raise ValueError("no GGUF block tensors")
    seen, changed, reused, imported = set(), set(), set(), set()
    expected_reuse = {n for n, t in head.items() if t[3] != "checkpoint"}
    if head and not expected_reuse:
        raise ValueError("donor has no quantized draft weights")
    with (work / "sources.jsonl").open(encoding="utf-8") as plan:
        for line in plan:
            row = json.loads(line)
            name = row["name"]
            src = {s["tensor"] for s in row["pieces"] + row["scales"] if s}
            if not src or name in seen or not src <= header.keys():
                raise ValueError(f"invalid or duplicate source mapping: {name}")
            seen.add(name)
            if src & stubs:
                if row["stored"] != "ggufimport src=" + first.as_posix():
                    raise ValueError(f"block stub without ggufimport: {name}")
                imported.update(src & stubs)
            if name.startswith(HEAD):
                if name not in head:
                    raise ValueError(f"unexpected draft tensor: {name}")
                enc, shape, _, rule = head[name]
                expected_src = {key for key, _ in drafter.sources(name, shape)}
                if src != expected_src:
                    raise ValueError(f"unexpected draft sources: {name}")
                if name in expected_reuse:
                    if (row["stored"].strip() != rule or row["encoding"] != enc
                            or row["shape"] != shape):
                        raise ValueError(f"incompatible donor encoding: {name}")
                    reused.update(src)
                    continue
            changed.update(src)
    missing = (stubs - imported) | (head.keys() - seen)
    if missing or reused & changed:
        raise ValueError(f"unmapped or shared tensors: {sorted(missing | (reused & changed))[:5]}")
    if head:
        with (work / "changed.txt").open("x", encoding="ascii") as f:
            for name in sorted(changed):
                if not re.fullmatch(r"[\w.]+", name, re.ASCII):
                    raise ValueError(f"unexpected checkpoint name: {name}")
                print(name, file=f)


def verify_pack(work, head):
    listing = work / "pack.list"
    text = listing.read_text(encoding="utf-8", errors="replace")
    if "weight directory (" not in text or "ggufimport src=" not in text:
        raise ValueError(f"no imported weight directory in {listing}")
    if head:
        packed = drafter.entries(listing)
        if (head.keys() != packed.keys() or
                any((a, b, rule) != (*packed[n][:2], packed[n][3])
                    for n, (a, b, _, rule) in head.items())):
            raise ValueError(f"draft head differs from donor in {listing}")
        expected = sum(t[3] != "checkpoint" for t in head.values())
        log = (work / "convert.log").read_text(encoding="utf-8", errors="replace")
        if not expected or re.findall(r"--reuse: (\d+) weight\(s\)", log) != [str(expected)]:
            raise ValueError("draft reuse count mismatch, refusing possible zero stubs")
    elif any(drafter._ENTRY.match(line) for line in text.splitlines()):
        raise ValueError("unexpected draft head in --no-mtp pack")


def pack(args):
    if os.name != "nt" or sys.maxsize < 2**32 or sys.version_info < (3, 11):
        raise ValueError("requires 64-bit Windows Python 3.11+")
    out = local(args.output, new=True)
    if out.suffix.lower() != ".rad":
        raise ValueError("output must end in .rad")
    first, mm = inputs(args.model_dir)
    ple = None
    if first.name.endswith("Q2_0-00001-of-00002.gguf"):
        ple = regular(local(args.model_dir) / "ple_key-bf16.bin")
    donor = None if args.no_mtp else regular(args.donor)
    bindir = local(args.bin)
    convert, info = (regular(bindir / exe) for exe in ("rad-convert.exe", "rad-info.exe"))
    work = out.parent / ("qpack-" + secrets.token_hex(8))
    work.mkdir()
    print(f"Retaining work files in {work}", flush=True)
    home, kernels = stage_plugins(local(args.home), work, args.host_kernel, donor)
    env = host_env(bindir, work, home, kernels, first)
    skel, temp = work / "skel", work / "packed.rad"
    # Recipe values expand after tokenization. Even a space or # stays inside src.
    build = [str(first), str(skel), "--mmproj", str(mm), "--src-path", "$QPACK_SRC"]
    if ple:
        build.extend(["--ple-key", str(ple)])
    # rad-convert keeps the final two slash-separated checkpoint components
    # in created_by. Native Windows separators would leak the full path.
    command = [convert, skel.as_posix(), "--recipe", skel / "recipe.txt", "--cpu",
               "--home", home, "--kernels", kernels, "--tokenizer", skel / "tokenizer.json",
               "--chat-template", skel / "chat_template.jinja", "-o", temp]
    head = {}
    if donor:
        listing = work / "donor.list"
        run([info, "-v", donor], env, listing)
        head = donor_entries(listing)
        build.extend(["--mtp-list", str(listing), "--mtp-donor", str(donor)])
        if args.mtp_as_is or gguf_donor(listing):
            print("Donor norm gains: copied as they are", flush=True)
            build.append("--mtp-as-is")
        command.extend(["--reuse", donor])
    skeleton.main(build)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (skel / name).stat().st_size:
            raise ValueError(f"missing tokenizer metadata: {name}")
    run([*command, "--plan-only", "--sources", work / "sources.jsonl"], env, work / "plan.log")
    if os.path.lexists(temp):
        raise FileExistsError(f"unexpected output after plan: {temp}")
    check_plan(work, first, head)
    if args.plan_only:
        print("Plan checked. No pack written.")
        return
    if donor:
        command.extend(["--changed", work / "changed.txt"])
    run(command, env, work / "convert.log")
    run([info, "-v", regular(temp)], env, work / "pack.list")
    verify_pack(work, head)
    check_weights(work, temp)
    with temp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with (work / "pack.sha256").open("x", encoding="ascii") as f:
        print(f"{digest}  {out.name}", file=f)
    # Same volume, Windows rename fails if the destination appeared during conversion.
    temp.rename(out)
    print(f"Packed {out}\nSHA256 {digest}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model_dir")
    parser.add_argument("output")
    parser.add_argument("--bin", required=True, help="directory containing the Windows rad tools")
    parser.add_argument("--home", required=True, help="stock plugin root with ggufimport and qwen4exp_gguf")
    parser.add_argument("--host-kernel", default=Path(__file__).resolve().with_name("q4g_stub.dll"),
                        help="conversion-only declaration DLL beside this script or in a source build")
    parser.add_argument("--plan-only", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--donor", help="local MTP donor .rad")
    mode.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--mtp-as-is", action="store_true",
                        help="donor already has +1 norm gains (automatic for a pack made from a GGUF)")
    args = parser.parse_args(argv)
    if args.mtp_as_is and not args.donor:
        parser.error("--mtp-as-is needs --donor")
    return args


if __name__ == "__main__":
    try:
        pack(parse_args())
    except (OSError, RuntimeError, ValueError, KeyError, gguflib.Truncated, struct.error) as exc:
        sys.exit(f"pack: {type(exc).__name__}: {exc}")
