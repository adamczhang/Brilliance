#!/usr/bin/env python3
"""gpu_kernel_audit.py -- Fast static audit of GPU kernel sources (.hip / GPU .h).

Catches high-severity AMDGPU and cross-plugin bug patterns without needing a GPU or ROCm compiler:
  1. Inline-asm `s_dcache_inv` not followed within 3 code lines by `s_wait_kmcnt` or `s_waitcnt`
     (after stripping C/C++ comments so comments cannot mask a missing wait; #886).
  2. Emulator workarounds beyond the Brilliance CPU harness branch inventory.
  3. Direct `return hipGetLastError()` / `hipStreamSynchronize()` / `hipDeviceSynchronize()` /
     `hipMalloc()` / `hipLaunchKernelGGL()` inside an `int`-returning function (returns positive
     hipError_t instead of negative RAD_E_DEVICE).
  4. 2-arg `std::sort` over float buffers (`float*` / `vector<float>`) without a NaN-safe
     comparator (strict-weak-ordering UB on NaN).
  5. Cross-header ODR collisions between `libr3d` and `libhalo` (which share one `.so` when
     `libr3d` compiles `../libhalo/*.hip`): global structs/classes with methods or constructors
     must not share a name across `libr3d/` and `libhalo/` (such as `HaloChainScope`).
  6. Unchecked `grid.y` / `grid.z` `dim3` dimensions directly placing raw `M` / `rows` /
     `total_q` / `qg_tiles` / `n_tok` without `grid_rows(...)` or a `65535` guard.
"""
import pathlib
import re
import sys

KERNEL_DIRS = (
    "libr4d", "libr3d", "libhalo", "libr2d", "libcdna", "libv20",
    "libgeneric", "kernelcommon", "plugin",
)


# Brilliance keeps CPU emulation after its removal in upstream 2.8. This is the
# retained R4D_EMU_HOST branch inventory, counted after stripping comments.
EMU_GUARDS = {
    "libr4d/r4d_attn_decode_h256_gqa6.hip": 1,
    "libr4d/r4d_attn_paged_h256_gqa1.hip": 1,
    "libr4d/r4d_attn_rel.hip": 4,
    "libr4d/r4d_ds41_ggml.hip": 1,
    "libr4d/r4d_ds41_ggml_mr.hip": 5,
    # 3: one retained `s_dcache_inv` host-emulation skip plus two host-emulator-only Hy4.1
    # prefill form-7 checks (f69f675be / f65ff4768). Shapes verified strictly below.
    "libr4d/r4d_mla_sink.hip": 3,
    "libhalo/halo_chain.h": 1,
    "libhalo/halo_gemm_fp8a8.hip": 1,
    "libgeneric/gen_common.h": 1,
    "plugin/glm/glm_mla.hip": 1,
}


def strip_comments_preserve_lines(text: str) -> str:
    """Replace /* ... */ and // ... comments with spaces while preserving line numbers."""
    out = []
    i = 0
    n = len(text)
    in_str = None
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def collect_files(root: pathlib.Path) -> list[pathlib.Path]:
    files = []
    for dname in KERNEL_DIRS:
        d = root / dname
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in (".hip", ".h", ".inc"):
                files.append(p)
    core_dir = root / "core"
    if core_dir.is_dir():
        for p in sorted(core_dir.rglob("*.hip")):
            if p.is_file():
                files.append(p)
    return files


def enclosing_fn_returns_int(code_lines: list[str], idx1: int) -> bool:
    """Walk backwards from 1-based line `idx1` to the nearest top-level function signature."""
    re_top_fn = re.compile(
        r"^(?:extern\s+\"C\"\s+)?(?:static\s+|inline\s+)*"
        r"(hipError_t|int|void|bool|long|size_t|int64_t|uint32_t|float|double)\b"
    )
    for j in range(idx1 - 1, -1, -1):
        raw = code_lines[j]
        if not raw or raw[0].isspace() or raw[0] in ("#", "}", "{", "/"):
            continue
        m = re_top_fn.match(raw)
        if m and "(" in raw:
            return m.group(1) == "int"
    return False


def audit_r3d_halo_odr(root: pathlib.Path, fails: list[str]) -> None:
    """Rule 5: detect conflicting non-trivial (constructor/destructor/method) structs across
    libr3d/ and libhalo/ headers, which are linked together into libr3d.so."""
    defs: dict[str, list[tuple[str, str, int, str]]] = {}
    re_struct = re.compile(r"^(?:struct|class)\s+([A-Z][A-Za-z0-9_]{3,})\s*(?::[^{;]+)?\{")
    for lib in ("libr3d", "libhalo"):
        d = root / lib
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.h")):
            if not p.is_file():
                continue
            clean = strip_comments_preserve_lines(p.read_text(errors="replace"))
            lines = clean.splitlines()
            rel = str(p.relative_to(root))
            brace_depth = 0
            for idx, line in enumerate(lines, 1):
                if brace_depth == 0:
                    m = re_struct.match(line.strip())
                    if m:
                        name = m.group(1)
                        # Grab body up to matching '}'
                        body_lines = []
                        bd = 0
                        for k in range(idx - 1, min(len(lines), idx + 80)):
                            body_lines.append(lines[k])
                            bd += lines[k].count("{") - lines[k].count("}")
                            if bd <= 0:
                                break
                        body = "\n".join(body_lines)
                        # Only flag structs/classes with methods or ctor/dtor (POD layouts like
                        # HaloGemmCfg are intentionally mirrored; differing ctor/dtor causes ODR UB).
                        if "(" in body and (f"~{name}" in body or f"{name}(" in body):
                            defs.setdefault(name, []).append((lib, rel, idx, body))
                brace_depth += line.count("{") - line.count("}")
                if brace_depth < 0:
                    brace_depth = 0

    for name, locs in sorted(defs.items()):
        libs = {lib for lib, _, _, _ in locs}
        if len(libs) > 1:
            bodies = {re.sub(r"\s+", " ", b) for _, _, _, b in locs}
            if len(bodies) > 1:
                where = ", ".join(f"{rel}:{ln}" for _, rel, ln, _ in locs)
                fails.append(f"ODR collision: non-trivial `{name}` differs across libr3d/libhalo ({where})")


def find_call_args(line: str, pattern: str) -> list[list[str]]:
    out = []
    idx = 0
    while True:
        m = re.search(pattern, line[idx:])
        if not m:
            break
        start = idx + m.end()
        depth = 1
        i = start
        args = []
        cur = []
        while i < len(line) and depth > 0:
            c = line[i]
            if c == "(":
                depth += 1
                cur.append(c)
            elif c == ")":
                depth -= 1
                if depth == 0:
                    args.append("".join(cur).strip())
                else:
                    cur.append(c)
            elif c == "," and depth == 1:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
            i += 1
        if depth == 0:
            out.append(args)
        idx = i
    return out


def audit_mla_sink_emu_guards(root: pathlib.Path, fails: list[str]) -> None:
    """Rule 2 (strict): verify the three R4D_EMU_HOST branches in libr4d/r4d_mla_sink.hip.

    One is the retained `s_dcache_inv` host-emulation skip; the other two are the
    host-emulator-only Hy4.1 prefill form-7 checks added in f69f675be / f65ff4768: the
    `form == 7` prefill_opt pin and the forced-pin fallback refusal. Reject any other
    guard shape or extra branch, not just a wrong count.
    """
    p = root / "libr4d/r4d_mla_sink.hip"
    if not p.is_file():
        return
    lines = strip_comments_preserve_lines(p.read_text(errors="replace")).splitlines()
    re_open = re.compile(r"^\s*#\s*(ifdef|ifndef)\s+R4D_EMU_HOST\s*$")
    re_if = re.compile(r"^\s*#\s*(?:ifdef|ifndef|if)\b")
    re_endif = re.compile(r"^\s*#\s*endif\b")
    guards = []
    for i, line in enumerate(lines, 1):
        m = re_open.match(line)
        if not m:
            continue
        body = [line]
        depth = 1
        for raw in lines[i:]:
            body.append(raw)
            if re_if.match(raw):
                depth += 1
            elif re_endif.match(raw):
                depth -= 1
                if depth == 0:
                    break
        guards.append((i, m.group(1), "\n".join(body)))
    expected = [
        ("ifndef", ('asm volatile("s_dcache_inv', "s_wait_kmcnt 0x0")),
        ("ifdef", ('const bool prefill_opt = form == 7;',
                   'std::getenv("RADIANCE_HY41_MLA_PREFILL")')),
        ("ifdef", ("if (form == 7 && (!tall_prefill || chain)) return RAD_E_UNSUPPORTED;",)),
    ]
    if len(guards) != len(expected):
        fails.append(
            f"libr4d/r4d_mla_sink.hip: R4D_EMU_HOST guards at "
            f"{[ln for ln, _, _ in guards]}; expected {len(expected)} retained/test-only guards"
        )
        return
    for (ln, kind, body), (want_kind, needles) in zip(guards, expected):
        if kind != want_kind:
            fails.append(f"libr4d/r4d_mla_sink.hip:{ln}: expected #{want_kind} R4D_EMU_HOST, got #{kind}")
        for needle in needles:
            if needle not in body:
                fails.append(f"libr4d/r4d_mla_sink.hip:{ln}: R4D_EMU_HOST guard missing `{needle}`")


def find_dim3_args(line: str) -> list[list[str]]:
    return find_call_args(line, r"\bdim3\s*\(")


def sort_container_var(arg0: str) -> str:
    m = re.match(r"^(?:std::)?(?:c?begin)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)", arg0)
    if m:
        return m.group(1)
    m = re.match(r"^&?\s*([A-Za-z_][A-Za-z0-9_]*)", arg0)
    return m.group(1) if m else ""


def main() -> int:
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
    fails: list[str] = []
    files = collect_files(root)

    re_raw_hip_ret = re.compile(
        r"\breturn\s+(hipGetLastError|hipStreamSynchronize|hipDeviceSynchronize|hipMalloc|hipLaunchKernelGGL)\s*\([^;)]*\)\s*;"
    )
    re_raw_row_dim = re.compile(r"^(?:\(\s*(?:unsigned|uint32_t|int)\s*\)\s*)?(M|rows|total_q|qg_tiles|n_tok|n_rows)$")

    observed_emu_guards = {}
    for p in files:
        text = p.read_text(errors="replace")
        clean = strip_comments_preserve_lines(text)
        code_lines = clean.splitlines()
        rel = p.relative_to(root)

        guard_lines = [i for i, code in enumerate(code_lines, 1) if re.search(r"\bR4D_EMU_HOST\b", code)]
        if guard_lines:
            observed_emu_guards[rel.as_posix()] = guard_lines

        for idx, code in enumerate(code_lines, 1):
            # Rule 1: s_dcache_inv must be followed by s_wait_kmcnt / s_waitcnt within 3 code lines.
            if "s_dcache_inv" in code:
                window = "\n".join(code_lines[idx - 1 : min(len(code_lines), idx + 4)])
                if "s_wait_kmcnt" not in window and "s_waitcnt" not in window:
                    fails.append(f"{rel}:{idx}: s_dcache_inv without s_wait_kmcnt/s_waitcnt wait")

            # Rule 2: Reject dead __HIP__ branches in .hip files. Compare the
            # retained emulator branches against their inventory below.
            if p.suffix == ".hip" and re.search(r"#\s*(?:ifdef|ifndef|if\b).*?\b__HIP__\b", code):
                fails.append(f"{rel}:{idx}: dead __HIP__ emulator guard in .hip file")

            # Rule 3: Never return raw hipError_t directly from an int launcher.
            m_ret = re_raw_hip_ret.search(code)
            if m_ret and enclosing_fn_returns_int(code_lines, idx):
                fails.append(f"{rel}:{idx}: raw `return {m_ret.group(1)}(...)` in int function (must map to RAD_OK/RAD_E_DEVICE)")

            # Rule 4: 2-arg std::sort over float arrays/vectors without NaN-safe comparator.
            if "std::sort" in code:
                for sargs in find_call_args(code, r"\bstd::sort\s*\("):
                    if len(sargs) != 2:
                        continue
                    var = sort_container_var(sargs[0])
                    if not var:
                        continue
                    ctx = "\n".join(code_lines[max(0, idx - 80) : idx])
                    ev = re.escape(var)
                    if re.search(
                        rf"\b(?:std::vector<\s*float\s*>|std::array<\s*float\s*,[^>]+>|float\s*\*)\s*{ev}\b"
                        rf"|\bfloat\s+{ev}\s*\[",
                        ctx,
                    ):
                        fails.append(f"{rel}:{idx}: 2-arg std::sort on float container `{var}` without NaN-safe comparator")

            # Rule 6: Unchecked raw row count placed directly in dim3 grid.y / grid.z.
            if p.suffix == ".hip" and "dim3" in code:
                for args in find_dim3_args(code):
                    for dim_idx in (1, 2):
                        if dim_idx >= len(args):
                            continue
                        g = args[dim_idx]
                        if re_raw_row_dim.match(g):
                            ctx = "\n".join(code_lines[max(0, idx - 55) : min(len(code_lines), idx + 5)])
                            # Also accept a file-level shape helper checking <= 65535 or small band cap.
                            if (
                                "65535" not in clean
                                and "0xffff" not in clean.lower()
                                and "UINT16_MAX" not in clean
                                and "kRows4Min" not in ctx
                                and not re.search(r"\bband\s*>\s*\d{1,4}\b", ctx)
                            ):
                                fails.append(f"{rel}:{idx}: unchecked row dimension `{g}` in dim3 grid.{('x','y','z')[dim_idx]} without 65535 guard")

    for path in sorted(EMU_GUARDS.keys() | observed_emu_guards.keys()):
        lines = observed_emu_guards.get(path, [])
        expected = EMU_GUARDS.get(path, 0)
        if len(lines) != expected:
            fails.append(f"{path}: R4D_EMU_HOST guard lines {lines}; expected {expected} retained guard(s)")

    audit_r3d_halo_odr(root, fails)
    audit_mla_sink_emu_guards(root, fails)

    if fails:
        for f in fails:
            print(f"FAIL {f}", file=sys.stderr)
        print(f"gpu_kernel_audit: {len(fails)} issue(s) across {len(files)} file(s)", file=sys.stderr)
        return 1
    print(f"gpu_kernel_audit: {len(files)} kernel source file(s) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
