"""Compare the GPU code of two builds of the same commit, translation unit by translation unit.

    python -I devcode_compare.py A B [--allow gg_mr_kernel]

A and B are two package ZIPs, two folders, or two binaries (.dll / .exe). Every binary in both is
opened as a PE file; its `.hip_fat` section holds one clang offload bundle per HIP translation unit
(`__CLANG_OFFLOAD_BUNDLE__`), each with a code object per GPU target. Code objects are hashed and
paired by (binary, bundle index, target). A pair that differs passes only when its code object
defines a symbol containing an --allow string: by default the decode band's multi-row GGML forms
(libr4d/r4d_ds41_ggml_mr.hip, `gg_mr_kernel`), the one unit compiled with VOPD dual issue
(libr4d/CMakeLists.txt, R4D_MR_VOPD), whose pairing pass is not deterministic on LLVM 24
(cmake/RadAddPlugin.cmake, rad_hip_repeatable). Its arithmetic is checked on a card instead
(r4d_selftest --mrcheck: every form byte for byte against the stock kernel; RELEASE-PROCESS.md).

Host code is not compared: every linked binary differs by its timestamp and build path (PLAN.md, M7).
Exit 0: every other code object identical; 1: a code object outside the allowance differs, or the
two sides do not hold the same bundles; 2: usage. Stdlib only; touches no GPU.
"""
import argparse
import hashlib
import io
import os
import struct
import sys
import zipfile

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def pe_section(data, want):
    """The raw bytes of PE section `want` (e.g. b'.hip_fat'), or None."""
    if data[:2] != b"MZ":
        return None
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        return None
    nsec, = struct.unpack_from("<H", data, pe + 6)
    optsz, = struct.unpack_from("<H", data, pe + 20)
    sec = pe + 24 + optsz
    for i in range(nsec):
        off = sec + 40 * i
        name = data[off:off + 8].rstrip(b"\0")
        vsize, _vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        if name == want:
            return data[rptr:rptr + min(vsize, rsize) if vsize else rsize]
    return None


def bundles(fat):
    """[(bundle index, target triple, code object bytes)] of every bundle in a .hip_fat section."""
    out = []
    pos = fat.find(MAGIC)
    idx = 0
    while pos >= 0:
        n, = struct.unpack_from("<Q", fat, pos + len(MAGIC))
        p = pos + len(MAGIC) + 8
        for _ in range(n):
            off, size, tlen = struct.unpack_from("<QQQ", fat, p)
            triple = fat[p + 24:p + 24 + tlen].decode("ascii", "replace")
            p += 24 + tlen
            if not triple.startswith("host"):
                out.append((idx, triple, fat[pos + off:pos + off + size]))
        idx += 1
        pos = fat.find(MAGIC, pos + len(MAGIC))
    return out


def elf_symbols(co):
    """Defined symbol names of an ELF64 code object (its .symtab or .dynsym)."""
    if co[:4] != b"\x7fELF" or co[4] != 2:
        return set()
    shoff, = struct.unpack_from("<Q", co, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", co, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", co, shoff + i * shentsize) for i in range(shnum)]
    names = set()
    for s in secs:
        if s[1] not in (2, 11):                     # SHT_SYMTAB, SHT_DYNSYM
            continue
        strtab = secs[s[6]]
        so, ss = strtab[4], strtab[5]
        for k in range(s[5] // 24):
            st_name, _info, _other, shndx, _value, _size = struct.unpack_from("<IBBHQQ", co, s[4] + 24 * k)
            if shndx == 0 or st_name == 0:
                continue
            end = co.find(b"\0", so + st_name, so + ss)
            names.add(co[so + st_name:end].decode("ascii", "replace"))
    return names


def binaries(path):
    """{relative name: bytes} of every .dll / .exe under a ZIP, a folder or a single file."""
    out = {}
    if os.path.isfile(path) and path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith((".dll", ".exe")):
                    out[n.split("/", 1)[1] if "/" in n else n] = z.read(n)
    elif os.path.isdir(path):
        for root, _dirs, files in os.walk(path):
            for f in files:
                if f.lower().endswith((".dll", ".exe")):
                    p = os.path.join(root, f)
                    out[os.path.relpath(p, path).replace("\\", "/")] = open(p, "rb").read()
    else:
        out[os.path.basename(path)] = open(path, "rb").read()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--allow", action="append", default=None)
    args = ap.parse_args()
    allow = args.allow or ["gg_mr_kernel"]
    A, B = binaries(args.a), binaries(args.b)
    fail = 0
    total = same = allowed = 0
    for name in sorted(set(A) | set(B)):
        fa = pe_section(A[name], b".hip_fat") if name in A else None
        fb = pe_section(B[name], b".hip_fat") if name in B else None
        if fa is None and fb is None:
            continue
        if fa is None or fb is None:
            print(f"FAIL {name}: GPU code on one side only")
            fail += 1
            continue
        ba = {(i, t): co for i, t, co in bundles(fa)}
        bb = {(i, t): co for i, t, co in bundles(fb)}
        if set(ba) != set(bb):
            print(f"FAIL {name}: {len(ba)} code objects against {len(bb)}; the bundles differ in number or targets")
            fail += 1
            continue
        for key in sorted(ba):
            total += 1
            ha, hb = hashlib.sha256(ba[key]).hexdigest(), hashlib.sha256(bb[key]).hexdigest()
            if ha == hb:
                same += 1
                continue
            syms = elf_symbols(ba[key]) | elf_symbols(bb[key])
            hits = sorted(s for s in syms if any(w in s for w in allow))
            if hits:
                allowed += 1
                print(f"  allowed: {name} bundle {key[0]} {key[1]}: differs; the VOPD unit ({len(hits)} kernels, e.g. {hits[0][:80]})")
            else:
                example = sorted(syms)[:2]
                print(f"FAIL {name} bundle {key[0]} {key[1]}: differs and is not the allowed unit (symbols e.g. {example})")
                fail += 1
    print(f"GPU code objects: {total}; identical {same}; allowed to differ {allowed}; failing {fail}")
    print("DEVCODE " + ("PASS" if fail == 0 else "FAIL"))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
