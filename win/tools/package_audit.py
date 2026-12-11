#!/usr/bin/env python3
"""Brilliance: audit a staged package folder before it is zipped (win/package.ps1 runs it).

    python -I win/tools/package_audit.py <package folder>             from the repository root
    python -I win/tools/package_audit.py <package folder> --root DIR

Reads files only: it runs nothing from the package, uses no GPU and no network. Standard library
only; lowers its own priority to below normal on Windows. Errors exit 1, warnings exit 0.

  1. licences: every DLL in bin/ has a row in THIRD-PARTY.md's "The DLLs" table; every text that
     index names is in share/doc/radiance/third_party; every text there is named by the index or
     installed by an upstream rule (CMakeLists.txt, win/cmake/RadWindows.cmake); FFmpeg's text is
     the LGPL-2.1, and no excluded encoder's licence ships; the models' licence texts in
     share/doc/radiance/model-licenses are exactly win/model-licenses, byte for byte, none missing
     or extra, and each .txt is one index.md links (/terms/licenses/<id>), each link one that ships;
  2. encoders: no shipped .dll or .exe carries OpenH264's or x264's code (their API and version
     strings; the H.264 decoder's "x264 - core" SEI check is FFmpeg's own and is not matched);
  3. documents: the guides in docs/, tools/STACKS.md, NOTICE and THIRD-PARTY.md
     are exactly the shipped release documents win/tools/docs_check.py covers, byte for byte their
     sources in the repository;
  4. nothing internal: no file whose path names the plan, the ledger, an investigation, artifacts,
     the port spec or the upstream-update procedure, and no text file (outside the third-party
     texts and the recipes, which are upstream's) that cites them; no builder paths in native
     Brilliance artifacts, including plugins and link maps. Approved upstream build accounts
     are recorded as notes for matching vendor binaries. Other vendor user-profile paths warn;
  5. MANIFEST.json, when present: every file listed with its SHA-256, and none unlisted; the
     package name agrees with the version and commit; the GPU package's toolchain lists exactly
     docs_check.PACKAGE_GPU_TARGETS (gfx1201 and gfx1200), and no "variant" (the separate gfx1200
     preview ZIP is retired);
  6. GPU code: every offload bundle in Brilliance's own modules holds a code object for each of the
     package's chips (gfx1201 and gfx1200) and for no other chip (generic targets are allowed),
     and the kernel library has them.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import struct
import sys

BS = chr(92)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docs_check  # noqa: E402  (RELEASE_DOCS: the shipped documents and their package paths)

THIRD = "share/doc/radiance/third_party"
INDEX = THIRD + "/THIRD-PARTY.md"
TEXT_RE = re.compile(r"`([A-Za-z0-9_.+-]+\.(?:LICENSE|LICENSES|NOTICE|EULA|PATENTS|SOURCE)"
                     r"(?:\.[A-Za-z0-9-]+)?|[A-Za-z0-9_.+-]+\.LICENSE\.txt)`")
# The models' licence texts the server shows at /terms/licenses, and their source in the repository.
MODELS = "share/doc/radiance/model-licenses"
MODELS_SRC = "win/model-licenses"
LICENCE_LINK_RE = re.compile(r"/terms/licenses/([A-Za-z0-9_.-]+)")
RENAME_RE = re.compile(r"third_party\s+RENAME\s+([A-Za-z0-9_.+-]+)\)?")
HIP_DLLS = {"amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll"}
HIP_KERNELS = {"share/radiance/kernels/" + name + ".dll" for name in ("libr3d", "libr4d", "libhalo", "libgeneric")}
COMGR_LICENCE = "amd_comgr.LICENSE.txt"
FFMPEG_LICENCE = "ffmpeg.LICENSE.txt"
BUILD_LICENCES = {COMGR_LICENCE, FFMPEG_LICENCE}
# OpenH264's and x264's code, by strings only their code carries (lower case; each module is
# lowered before matching): OpenH264's encoder and decoder classes and version line, FFmpeg's
# wrappers' long names, x264's SEI banner, and FFmpeg's configure line enabling either. Plain
# "libopenh264" or "x264" would also match FFmpeg's "--disable-libopenh264", its H.264 decoder's
# "x264 - core %d" check, and radiance's own messages naming encoders it does not use.
ENCODER_MARKS = [b"cwelsh264svcencoder", b"cwelsdecoder", b"openh264 codec version",
                 b"openh264 h.264 / avc", b"--enable-libopenh264",
                 b"libx264 h.264 / avc", b"h.264/mpeg-4 avc codec - copy", b"--enable-libx264"]
FORBIDDEN_TEXTS = {"openh264.LICENSE", "GPL-3.0.txt", "x264.LICENSE"}
# Internal material, by path and by citation.
INTERNAL_PATH = re.compile(r"(^|/)(PLAN\.md|spec\.md|artifacts|investigations|UPSTREAM-UPDATE\.md)(/|$)"
                           r"|LEDGER")
INTERNAL_TEXT = [
    (re.compile(r"\bPLAN\.md\b"), "the plan"),
    (re.compile(r"\bspec\.md\b"), "the port spec"),
    (re.compile(r"(^|[^A-Za-z])artifacts[/\x5c]"), "an artifacts/ path"),
    (re.compile(r"investigations[/\x5c]"), "an investigation"),
    (re.compile(r"LEDGER|\bhang ledger\b"), "the hang ledger"),   # hfget.ps1's "ledger" is its own
    (re.compile(r"UPSTREAM-UPDATE\.md"), "the upstream-update procedure"),
]
TEXT_EXT = {".md", ".ps1", ".py", ".yaml", ".yml", ".cmd", ".txt", ".json"}
USER_PATH = re.compile(rb"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\x00\"]+", re.I)
NATIVE_EXT = {".exe", ".dll", ".pyd", ".map", ".pdb", ".lib", ".obj", ".a", ".o", ".co", ".hsaco"}
VENDOR_BIN = HIP_DLLS | {"libomp.dll", "webview2loader.dll", "concrt140.dll", "vccorlib140.dll"}
VENDOR_DLL = re.compile(r"(?:avcodec-\d+|avformat-\d+|avutil-\d+|swresample-\d+|swscale-\d+"
                        r"|msvcp140\w*|vcruntime140\w*)\.dll")
# A path has a drive or a UNC share, and ends at a string delimiter. Match its start in
# native bytes first, so decoding also works on unaligned UTF-16 PE data. Restricting
# the following text to path components avoids treating arbitrary instruction bytes as paths.
PATH_STARTS = (
    (re.compile(rb"(?<!\w)[A-Za-z]:[\\/]|(?<![^\x00\s\"'(=])(?:\\\\[\w?]|//\w)"),
     "utf-8", 1),
    (re.compile(rb"(?<!\w\x00)[A-Za-z]\x00:\x00[\\/]\x00|"
                rb"(?<![^\x00\s\"'(=]\x00)(?:\\\x00\\\x00[\w?]\x00|/\x00/\x00\w\x00)"),
     "utf-16-le", 2),
)
PATH_COMPONENT = r"[\w.~@$%&+,(!#={\['][\w. ~@$%&+,()!#={}\[\]'-]*"
PATH_SEP = r"[\\/]+"
PATH_END = r"(?=[\x00\r\n\t\"<>:;|]|$)"
BUILDER_PATH = re.compile(
    rf"(?:[a-z]:{PATH_SEP}(?![\\/])(?:{PATH_COMPONENT}{PATH_SEP})+{PATH_COMPONENT}|"
    rf"[a-z]:{PATH_SEP}(?![\\/])\w[\w. -]{{2,}}|"
    rf"(?:\\{{2}}(?:\?\\UNC\\)?\w[\w.-]*\\[\w.$-]+\\|"
    rf"//\w[\w.-]*/[\w.$-]+/){PATH_COMPONENT}(?:{PATH_SEP}{PATH_COMPONENT})*){PATH_END}", re.I)
# The engine uses this literal as a runtime system-directory fallback.
RUNTIME_PATHS = {"c:/windows/system32"}


def lower_priority():
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


class Report:
    def __init__(self):
        self.errors, self.warnings, self.notes = [], [], []

    def err(self, check, msg):
        self.errors.append("%s: %s" % (check, msg))

    def warn(self, check, msg):
        self.warnings.append("%s: %s" % (check, msg))

    def ok(self, check, msg):
        self.notes.append("%s: %s" % (check, msg))


def walk(pkg):
    for d, _, files in os.walk(pkg):
        for f in files:
            full = os.path.join(d, f)
            yield os.path.relpath(full, pkg).replace(BS, "/"), full


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dll_table(index_text):
    """The first column's backticked names (globs allowed) in "## The DLLs"."""
    pats, inside = [], False
    for line in index_text.splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## The DLLs"
            continue
        if inside and line.startswith("|") and not line.startswith("|---"):
            first = line.split("|")[1]
            pats += re.findall(r"`([^`]+\.dll)`", first)
    return pats


def check_runtime_index(index_text, dlls, available, rep, *, hip):
    """Match the licence index to a staged package or ZIP."""
    pats = dll_table(index_text)
    if not pats:
        rep.err("licences", "THIRD-PARTY.md has no DLL rows")
    for d in dlls:
        if not any(fnmatch.fnmatch(d.lower(), p.lower()) for p in pats):
            rep.err("licences", "bin/%s has no row in THIRD-PARTY.md's DLL table" % d)
    for p in pats:
        if not hip and p.lower() in HIP_DLLS:
            continue
        if not any(fnmatch.fnmatch(d.lower(), p.lower()) for d in dlls):
            rep.warn("licences", "THIRD-PARTY.md lists %s, which bin/ does not carry" % p)
    named = set(TEXT_RE.findall(index_text))
    required = named.copy()
    if hip:
        required.add(COMGR_LICENCE)
    else:
        # CPU installs still carry the source-tree notices. Only this SDK-supplied
        # text and the HIP DLLs themselves are absent from their install.
        required.discard(COMGR_LICENCE)
    if any(d.lower().startswith("avcodec-") for d in dlls):
        required.add(FFMPEG_LICENCE)
    for n in sorted(required - available):
        rep.err("licences", "%s is required and missing or empty in %s" % (n, THIRD))
    rep.ok("licences", "%d DLLs in bin/ against %d index rows; %d required texts"
           % (len(dlls), len(pats), len(required)))
    return named


def check_licences(pkg, root, rep):
    index_path = os.path.join(pkg, INDEX)
    if not os.path.isfile(index_path):
        rep.err("licences", "%s is missing" % INDEX)
        return
    with open(index_path, encoding="utf-8") as f:
        index_text = f.read()
    bin_dir = os.path.join(pkg, "bin")
    dlls = sorted(f for f in os.listdir(bin_dir) if f.lower().endswith(".dll")
                  and os.path.isfile(os.path.join(bin_dir, f))) if os.path.isdir(bin_dir) else []
    have = set(os.listdir(os.path.join(pkg, THIRD)))
    available = {name for name in have if os.path.isfile(os.path.join(pkg, THIRD, name))
                 and os.path.getsize(os.path.join(pkg, THIRD, name))}
    hip = bool(HIP_DLLS.intersection(d.lower() for d in dlls)
               or any(os.path.isfile(os.path.join(pkg, path)) for path in HIP_KERNELS))
    named = check_runtime_index(index_text, dlls, available, rep, hip=hip)
    upstream = set()
    for rel in ("CMakeLists.txt", "win/cmake/RadWindows.cmake"):
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            upstream |= set(RENAME_RE.findall(f.read()))
    for n in sorted(have - named - upstream - {"THIRD-PARTY.md"}):
        rep.err("licences", "%s/%s is named by no index and installed by no rule" % (THIRD, n))
    for n in sorted(have & FORBIDDEN_TEXTS):
        rep.err("licences", "%s is an excluded encoder or FFmpeg licence" % n)
    ff = os.path.join(pkg, THIRD, FFMPEG_LICENCE)
    if FFMPEG_LICENCE in available and any(d.lower().startswith("avcodec-") for d in dlls):
        with open(ff, encoding="utf-8", errors="replace") as f:
            t = f.read()
        if "GNU LESSER GENERAL PUBLIC LICENSE" not in t or "Version 2.1" not in t:
            rep.err("licences", "ffmpeg.LICENSE.txt is not the LGPL-2.1 text")


def check_model_licences(pkg, root, rep):
    """The models' licence texts behind /terms/licenses: exactly win/model-licenses, byte for byte,
    and every text one the index names (and every one it names shipped)."""
    errors_before = len(rep.errors)
    shipped_dir = os.path.join(pkg, MODELS)
    source_dir = os.path.join(root, MODELS_SRC)
    if not os.path.isdir(shipped_dir):
        rep.err("model-licences", "%s is missing" % MODELS)
        return
    shipped = set(os.listdir(shipped_dir))
    source = set(os.listdir(source_dir)) if os.path.isdir(source_dir) else set()
    for n in sorted(source - shipped):
        rep.err("model-licences", "%s/%s is not in the package" % (MODELS_SRC, n))
    for n in sorted(shipped - source):
        rep.err("model-licences", "%s/%s ships but is not in %s" % (MODELS, n, MODELS_SRC))
    for n in sorted(shipped & source):
        if sha256(os.path.join(shipped_dir, n)) != sha256(os.path.join(source_dir, n)):
            rep.err("model-licences", "%s/%s differs from %s/%s" % (MODELS, n, MODELS_SRC, n))
    index = os.path.join(shipped_dir, "index.md")
    if not os.path.isfile(index):
        rep.err("model-licences", "%s/index.md is missing" % MODELS)
        return
    named = {i.rstrip(".") for i in LICENCE_LINK_RE.findall(open(index, encoding="utf-8").read())}
    texts = {os.path.splitext(n)[0] for n in shipped if n.endswith(".txt")}
    for i in sorted(texts - named):
        rep.err("model-licences", "%s/%s.txt is named by no link in index.md" % (MODELS, i))
    for i in sorted(named - texts):
        rep.err("model-licences", "index.md links /terms/licenses/%s, which does not ship" % i)
    if len(rep.errors) == errors_before:
        rep.ok("model-licences", "%d texts and the index, each its source's bytes" % len(texts))


def check_encoders(pkg, rep):
    n = 0
    for rel, full in walk(pkg):
        if not rel.lower().endswith((".dll", ".exe")):
            continue
        n += 1
        data = open(full, "rb").read().lower()
        hits = [m.decode() for m in ENCODER_MARKS if m in data]
        if hits:
            rep.err("encoders", "%s carries %s" % (rel, ", ".join(hits)))
    rep.ok("encoders", "%d modules scanned for OpenH264 and x264" % n)


def check_docs(pkg, root, rep):
    shipped = {pk: src for src, pk in docs_check.RELEASE_DOCS if pk}
    for pk, src in sorted(shipped.items()):
        p = os.path.join(pkg, pk)
        if not os.path.isfile(p):
            rep.err("docs", "%s (from %s) is not in the package" % (pk, src))
        elif sha256(p) != sha256(os.path.join(root, src)):
            rep.err("docs", "%s differs from %s" % (pk, src))
    extra = [f for f in os.listdir(pkg) if f.lower().endswith(".md") and f not in shipped]
    for folder in ("docs", "tools"):
        directory = os.path.join(pkg, folder)
        if os.path.isdir(directory):
            extra.extend(folder + "/" + f for f in os.listdir(directory)
                         if f.lower().endswith(".md") and folder + "/" + f not in shipped)
    for f in sorted(extra):
        rep.err("docs", "%s ships but is not a release document docs_check.py covers" % f)
    rep.ok("docs", "%d release documents, as docs_check.py lists them" % len(shipped))


def vendor_native(rel):
    if rel.startswith("runtime/python/") or rel in {
        "tools/goose/goose-acp.exe", "tools/goose/goose.exe", "tools/goose/msvcp140.dll",
        "tools/goose/vcruntime140.dll", "tools/goose/vcruntime140_1.dll",
    }:
        return True
    folder, _, name = rel.rpartition("/")
    return folder == "bin" and (name in VENDOR_BIN or VENDOR_DLL.fullmatch(name))


def accepted_vendor_paths():
    with open(os.path.join(HERE, "accepted-vendor-paths.json"), encoding="utf-8") as f:
        vendors = json.load(f)
    return {path: record for vendor in vendors.values() for path, record in vendor.items()}


def native_builder_paths(data):
    paths = set()
    for prefix, encoding, width in PATH_STARTS:
        for start in prefix.finditer(data):
            # Windows extended-length paths are at most 32,767 UTF-16 code units.
            offset = start.start()
            candidate = data[offset:offset + width * 32768].decode(encoding, "replace")
            if match := BUILDER_PATH.match(candidate):
                path = match.group().rstrip()
                if re.sub(PATH_SEP, "/", path).casefold() not in RUNTIME_PATHS:
                    paths.add(path)
    return sorted(paths)


def check_internal(pkg, rep):
    users = {}
    accepted = {}
    accepted_patterns = set()
    vendor_paths = accepted_vendor_paths()
    for rel, full in walk(pkg):
        if INTERNAL_PATH.search(rel):
            rep.err("internal", "%s ships" % rel)
        ext = os.path.splitext(rel)[1].lower()
        if ext in TEXT_EXT and not rel.startswith(THIRD + "/") and "/recipes/" not in "/" + rel \
                and rel != "MANIFEST.json":
            with open(full, encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    for rx, what in INTERNAL_TEXT:
                        if rx.search(line):
                            rep.err("internal", "%s:%d cites %s" % (rel, n, what))
        if ext not in NATIVE_EXT and ext != ".json":
            continue
        with open(full, "rb") as f:
            data = f.read()
        if ext in NATIVE_EXT and not vendor_native(rel.lower()):
            paths = native_builder_paths(data)
            if paths:
                rep.err("native paths", "%s contains %d absolute builder path(s), including %.200r"
                        % (rel, len(paths), paths[0]))
        else:
            matches = list(USER_PATH.finditer(data))
            if not matches:
                continue
            record = vendor_paths.get(rel)
            if record and hashlib.sha256(data).hexdigest() != record["sha256"]:
                record = None
            accounts = record["accounts"] if record else ()
            # Match the complete embedded regex at this offset in the pinned binary.
            literals = [pattern.encode("ascii") + b"\0"
                        for pattern in record.get("path_regex_literals", ())] if record else ()
            for match in matches:
                if any(data.startswith(literal, match.start()) for literal in literals):
                    accepted_patterns.add(rel)
                    continue
                path = match.group().decode("latin-1")
                parent, _, account = path.replace("\\", "/").casefold().rpartition("/")
                findings = accepted if parent == "c:/users" and account in accounts else users
                findings.setdefault(path, set()).add(rel)
    for rel in sorted(accepted_patterns):
        rep.ok("accepted vendor pattern", "%s contains a hash-pinned path regex" % rel)
    for path, files in sorted(accepted.items()):
        rep.ok("accepted vendor path", "%s appears in %d hash-pinned files (%s)"
               % (path, len(files), ", ".join(sorted(files))))
    for u, files in sorted(users.items()):
        rep.warn("internal", "%s appears in %d files (%s)"
                 % (u, len(files), ", ".join(sorted(files)[:3]) + (", ..." if len(files) > 3 else "")))
    rep.ok("internal", "paths and text files scanned")


def check_manifest(pkg, rep):
    mp = os.path.join(pkg, "MANIFEST.json")
    if not os.path.isfile(mp):
        return
    raw = open(mp, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        rep.warn("manifest", "MANIFEST.json starts with a byte-order mark")
    m = json.loads(raw.decode("utf-8-sig"))
    short_commit = str(m.get("source_commit", ""))[:7]
    prefix = "Brilliance-%s-%s%s-win64" % (
        m.get("brilliance"), short_commit, "-dirty" if m.get("source_dirty") else "")
    if "variant" in m:
        rep.err("manifest", "MANIFEST names a package variant (%r); 0.4.5 on ships one package for "
                "every chip and no variant" % m.get("variant"))
    if m.get("package") not in (prefix, prefix + "-cpu"):
        rep.err("manifest", "package name does not match the version, commit and Windows target")
    elif m.get("package") == prefix and isinstance(m.get("toolchain"), dict):
        want = list(docs_check.PACKAGE_GPU_TARGETS)
        got = m["toolchain"].get("gpu_targets")
        if not isinstance(got, list) or sorted(got) != sorted(want):
            rep.err("manifest", "the GPU package's toolchain.gpu_targets is %r, not %r (one toolchain.gpu_target "
                    "%r is an older one-chip build)" % (got, want, m["toolchain"].get("gpu_target")))
    if os.path.isabs(m.get("build_tree", "")):
        rep.err("manifest", "build_tree exposes an absolute build-machine path")
    files = m.get("files", {})
    check_goose_scheduler(m, files, rep)
    seen = set()
    for rel, full in walk(pkg):
        if rel == "MANIFEST.json":
            continue
        seen.add(rel)
        if len(rel.encode("utf-16-le")) // 2 > 112:
            rep.err("manifest", "%s exceeds the portable folder's MAX_PATH budget" % rel)
        if rel not in files:
            rep.err("manifest", "%s is not listed" % rel)
        elif files[rel] != sha256(full):
            rep.err("manifest", "%s does not match its SHA-256" % rel)
    for rel in sorted(set(files) - seen):
        rep.err("manifest", "%s is listed but not in the package" % rel)
    rep.ok("manifest", "%d files listed" % len(files))


# A device code object's bundle id in a HIP fat binary: hip-amdgcn-amd-amdhsa--<target>, NUL-ended.
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
BUNDLE_TARGET_RE = re.compile(r"^hip(?:v4)?-amdgcn-amd-amdhsa-[a-z]*-(gfx[0-9a-z]+(?:-[0-9a-z]+)*)(?::[a-z+-]+)*$")


def bundle_targets(data):
    """The device target of every entry of every clang offload bundle in data, flattened."""
    for targets in bundles(data):
        for target in targets:
            yield target


def bundles(data):
    """The device targets of each clang offload bundle in data (a fat binary's .hip_fat section),
    one list per bundle: magic, u64 entry count, then per entry u64 offset, u64 size, u64 ID length
    and the ID ("hipv4-amdgcn-amd-amdhsa--gfx1200"). Text that merely names a target (a test's
    string literal) is not a bundle and is not read; a header whose entries do not fit is skipped."""
    pos = data.find(BUNDLE_MAGIC)
    while pos >= 0:
        q, ids = pos + len(BUNDLE_MAGIC) + 8, []
        n = struct.unpack_from("<Q", data, pos + len(BUNDLE_MAGIC))[0] if pos + 32 <= len(data) else 0
        for _ in range(n if 1 <= n <= 64 else 0):
            if q + 24 > len(data):
                ids = []
                break
            offset, size, length = struct.unpack_from("<QQQ", data, q)
            q += 24
            ident = data[q:q + length].decode("latin-1") if length <= 256 else ""
            q += length
            if not ident or pos + offset + size > len(data) or not (ident.startswith("host-") or ident.startswith("hip")):
                ids = []
                break
            ids.append(ident)
        targets = [m.group(1) for m in (BUNDLE_TARGET_RE.match(i) for i in ids) if m]
        if targets:
            yield targets
        pos = data.find(BUNDLE_MAGIC, pos + 1)


def check_gpu_code(pkg, rep):
    """Every offload bundle in Brilliance's own modules holds exactly the package's chips
    (docs_check.PACKAGE_GPU_TARGETS: a code object for gfx1201 and one for gfx1200), so the engine
    finds its card's own code in each (core/device/aql_code.cpp picks by exact chip). A generic
    target (gfx12-generic, ...) may sit beside them; the vendor runtime (amdhip64_7.dll) is not read."""
    name = ""
    mp = os.path.join(pkg, "MANIFEST.json")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8-sig") as f:
            name = str(json.load(f).get("package", ""))
    if name.endswith("-cpu"):
        return
    want = sorted(docs_check.PACKAGE_GPU_TARGETS)
    named = " and ".join(docs_check.PACKAGE_GPU_TARGETS)
    modules, entries, bad = {}, 0, {}
    for rel, full in walk(pkg):
        if os.path.splitext(rel)[1].lower() not in (".dll", ".exe") or vendor_native(rel.lower()):
            continue
        with open(full, "rb") as f:
            data = f.read()
        for targets in bundles(data):
            chips = sorted(t for t in targets if not t.endswith("-generic"))
            if not chips:
                continue   # a generic-only bundle (no chip code at all) runs on either chip
            if chips != want:
                bad.setdefault(rel, set()).add("+".join(chips))
            else:
                modules[rel] = modules.get(rel, 0) + 1
                entries += len(chips)
    for rel, sets in sorted(bad.items()):
        rep.err("GPU code", "%s has an offload bundle with chip code for %s; every bundle must hold exactly %s"
                % (rel, ", ".join(sorted(sets)), named))
    kernel = "share/radiance/kernels/libr4d.dll"
    if os.path.isfile(os.path.join(pkg, kernel)) and not modules.get(kernel):
        rep.err("GPU code", "%s holds no %s code objects" % (kernel, named))
    rep.ok("GPU code", "%d modules, %d offload bundles, each with exactly %s code (%d chip entries)"
           % (len(modules), sum(modules.values()), named, entries))


def check_goose_scheduler(manifest, files, rep):
    version = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(manifest.get("brilliance", "")))
    has_scheduler = "goose_scheduler" in manifest or "tools/goose/goose.exe" in files
    if not has_scheduler and (not version or tuple(map(int, version.groups())) < (0, 4, 3)):
        return
    path = "tools/goose/goose.exe"
    pin = accepted_vendor_paths()[path]
    expected = {key: pin[key] for key in ("source", "archive", "archive_sha256")}
    if manifest.get("goose_scheduler") != expected:
        rep.err("Goose scheduler", "archive provenance does not match the pinned release")
    if files.get(path) != pin["sha256"] or files.get("tools/goose/LICENSE.txt") != pin["license_sha256"]:
        rep.err("Goose scheduler", "executable or license is missing or differs from its pin")
    for dll in pin["dlls"]:
        digest = files.get("tools/goose/" + dll)
        if not digest or digest != files.get("bin/" + dll):
            rep.err("Goose scheduler", "%s must match the app-local redistributable in bin" % dll)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("package", help="the staged package folder")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)),
                    help="the repository root (default: this script's)")
    a = ap.parse_args()
    lower_priority()
    pkg, root = os.path.abspath(a.package), os.path.abspath(a.root)
    rep = Report()
    check_licences(pkg, root, rep)
    check_model_licences(pkg, root, rep)
    check_encoders(pkg, rep)
    check_docs(pkg, root, rep)
    check_internal(pkg, rep)
    check_manifest(pkg, rep)
    check_gpu_code(pkg, rep)
    for n in rep.notes:
        print("ok    " + n)
    for w in rep.warnings:
        print("warn  " + w)
    for e in rep.errors:
        print("ERROR " + e)
    print("package_audit: %d error(s), %d warning(s)" % (len(rep.errors), len(rep.warnings)))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
