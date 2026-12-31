#!/usr/bin/env python3
"""Brilliance: audit a staged package folder before it is zipped (win/package.ps1 runs it).

    python -I win/tools/package_audit.py <package folder>             from the repository root
    python -I win/tools/package_audit.py <package folder> --root DIR

Reads files only: it runs nothing from the package, uses no GPU and no network. Standard library
only; lowers its own priority to below normal on Windows. Errors exit 1, warnings exit 0.

  1. licences: every third-party DLL in bin/ has a row in THIRD-PARTY.md's "The DLLs" table; every text that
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
     package name agrees with the edition, version and commit; the GPU package's toolchain lists exactly
     docs_check.PACKAGE_GPU_TARGETS (gfx1201 and gfx1200), and no "variant" (the separate gfx1200
     preview ZIP is retired);
  6. GPU code: every offload bundle in Brilliance's own modules holds a code object for each of the
     package's chips (gfx1201 and gfx1200) and for no other chip (generic targets are allowed),
     and the kernel library has them.
"""
import argparse
import csv
import fnmatch
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

BS = chr(92)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docs_check  # noqa: E402  (RELEASE_DOCS: the shipped documents and their package paths)

THIRD = "share/doc/radiance/third_party"
INDEX = THIRD + "/THIRD-PARTY.md"
TEXT_RE = re.compile(r"`([A-Za-z0-9_.+-]+\.(?:LICENSE|LICENSES|NOTICE|EULA|PATENTS|SOURCE)"
                     r"(?:\.[A-Za-z0-9-]+)?|[A-Za-z0-9_.+-]+\.(?:LICENSE\.txt|THIRD_PARTY\.md))`")
# The models' licence texts the server shows at /terms/licenses, and their source in the repository.
MODELS = "share/doc/radiance/model-licenses"
MODELS_SRC = "win/model-licenses"
LICENCE_LINK_RE = re.compile(r"/terms/licenses/([A-Za-z0-9_.-]+)")
RENAME_RE = re.compile(r"third_party\s+RENAME\s+([A-Za-z0-9_.+-]+)\)?")
HIP_DLLS = {"amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll"}
WINDOWS = Path(HERE).parent
REPO = WINDOWS.parent
CATALOG = WINDOWS / "cmake/package.tsv"
with CATALOG.open(encoding="utf-8") as source:
    PLUGIN_FILES = {f"share/{row['install_home']}/{row['kind']}/{name}": row
                    for row in csv.DictReader(source, delimiter="\t") if row["install_home"] != "-"
                    for name in row["files"].split()}
HIP_KERNELS = {path for path, row in PLUGIN_FILES.items()
               if row["kind"] == "kernels" and row["when"].startswith("gfx")}
# The licence gate also reads previous ZIPs. Their kernels still require HIP
# notices, even though those locations fail the current plugin inventory.
HIP_KERNELS |= {path.replace("share/radiance-ktq/", "share/radiance/") for path in HIP_KERNELS}
HIP_KERNELS |= {"share/radiance-gguf/kernels/q4g_kernels.dll", "share/radiance-q4g/kernels/q4g_kernels.dll"}
PROVIDER_DLLS = {Path(path).name.lower() for path, row in PLUGIN_FILES.items()
                 if row["project"] == "ktq" and path.endswith(".dll")}
KERNELS_LINE = re.compile(r"^  kernels\s*:\s*([^#\r\n]+)", re.M)
COMGR_LICENCE = "amd_comgr.LICENSE.txt"
FFMPEG_LICENCE = "ffmpeg.LICENSE.txt"
BUILD_LICENCES = {COMGR_LICENCE, FFMPEG_LICENCE}
FULL_ONLY_LICENCES = {"WebView2.LICENSE.txt", "WebView2.NOTICE.txt", "betterbench.LICENSE", "numpy.LICENSE.txt"}
VERIFIED_MODELS = "libexec/brilliance/verified-models.json"
# New ZIPs only. The updater must still recognize these files in older installations.
ZIP_DEV_FILE = re.compile(r"(^|/)rad-(drafter|kbench|yaml|schemas)(\.(exe|pdb|map))?$|\.rkb$", re.I)
FULL_TOOLS = ("bin/rad-info.exe", "bin/rad-convert.exe", "bin/rad-sidecar.exe",
              "bin/rad-tokcheck.exe", "bin/rad-export", "bin/rad-export.cmd")
UPI_VERSION = "0.5.15"
UPI_EXE = "tools/upi/upi.exe"
UPI_LICENSE = "tools/upi/LICENSE.txt"
UPI_DASHBOARD = ("dashboard/upi_chat.py", "dashboard/profile_fit.py", "dashboard/verified_models.py",
                 "dashboard/attachments.py", "dashboard/chat.js", "dashboard/chat.css")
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


def check_runtime_index(index_text, dlls, available, rep, *, hip, server=False):
    """Match the licence index to a staged package or ZIP."""
    pats = dll_table(index_text)
    if server:
        # Both editions carry the same index. Only Full bundles these dependencies.
        pats = [p for p in pats if p.lower() != "webview2loader.dll"]
        for name in sorted(FULL_ONLY_LICENCES & available):
            rep.err("licences", "Full-only licence in Server: " + name)
    if not pats:
        rep.err("licences", "THIRD-PARTY.md has no DLL rows")
    for d in dlls:
        if "bin/" + d in RANK_POLICY.RANK_DLLS and not desktop_only():
            # First-party engine code compiled from this checkout, covered by the rank inventory.
            continue
        if not any(fnmatch.fnmatch(d.lower(), p.lower()) for p in pats):
            rep.err("licences", "bin/%s has no row in THIRD-PARTY.md's DLL table" % d)
    if not desktop_only():
        for p in pats:
            if not hip and p.lower() in HIP_DLLS:
                continue
            if not any(fnmatch.fnmatch(d.lower(), p.lower()) for d in dlls):
                rep.warn("licences", "THIRD-PARTY.md lists %s, which bin/ does not carry" % p)
    named = set(TEXT_RE.findall(index_text))
    required = named.copy()
    if server:
        required -= FULL_ONLY_LICENCES
    if hip:
        required.add(COMGR_LICENCE)
    else:
        # CPU installs still carry the source-tree notices. Only this SDK-supplied
        # text and the HIP DLLs themselves are absent from their install.
        required.discard(COMGR_LICENCE)
    if desktop_only():
        # The engine-free Desktop folder ships no FFmpeg; the full package's check is unchanged.
        required.discard(FFMPEG_LICENCE)
        required -= {"betterbench.LICENSE", "numpy.LICENSE.txt"}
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
    named = check_runtime_index(index_text, dlls, available, rep, hip=hip, server=server_package(pkg))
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
    if desktop_only():
        shipped["README.txt"] = "win/app/README-desktop.txt"
        excluded = _load_source_helper(WINDOWS / "engine/components.py").PRODUCT_DIAGNOSTICS
        shipped = {pk: src for pk, src in shipped.items() if not re.search(excluded, pk, re.I)}
    elif server_package(pkg):
        shipped["README.txt"] = "win/app/README-server.txt"
        excluded = _load_source_helper(WINDOWS / "engine/components.py").SERVER_EXCLUDE
        shipped = {pk: src for pk, src in shipped.items() if not re.search(excluded, pk, re.I)}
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


# Built-in profiles are portable: paths use brl://hf/owner/repo/file URIs or
# paths relative to profiles/. A drive, share or local root is machine-specific.
PROFILE_ABS_PATH = re.compile(
    r"(?<![\w])[A-Za-z]:[\\/]"           # D:/... or C:\...
    r"|\\\\"                            # \\server\share or \\?\...
    r"|(?<![\w:])//(?=[\w.?])"           # //server/share, not brl:// or https://
    r"|(?:^|(?<=[\s\"'(=]))/[^\s\"']"    # /models/..., /home/...
    r"|\bfile://", re.I)
PROFILE_YAML_COMMENT = re.compile(r"(?:^|\s)#.*$")


def builtin_config(path):
    path = path.lower()
    return (path.startswith(("profiles/", "libexec/brilliance/", "libexec/", "components/", "share/"))
            or path == "manifest.json") and path.endswith(
                (".json", ".yaml", ".yml"))


def profile_absolute_paths(text, yaml=False):
    """Return machine-specific path snippets in a built-in YAML or expert JSON profile."""
    found = []
    if yaml:
        for line_no, line in enumerate(text.splitlines(), 1):
            raw = PROFILE_YAML_COMMENT.sub("", line)
            # Look through YAML double-quoted hex escapes without normalizing paths.
            decoded = re.sub(r"\\(?:x([0-9a-f]{2})|u([0-9a-f]{4})|U([0-9a-f]{8}))",
                             lambda m: chr(int(m[1] or m[2] or m[3], 16)), raw, flags=re.I)
            match = PROFILE_ABS_PATH.search(decoded.replace("\\/", "/"))
            if match:
                found.append("line %d: %s" % (line_no, match.group(0)))
    else:
        def walk(obj, field=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    walk(value, field + "/" + str(key))
            elif isinstance(obj, list):
                for value in obj:
                    walk(value, field)
            elif isinstance(obj, str):
                # Architecture metadata describes HTTP routes in prose. A scalar
                # starting with a slash is still a path, including in a model field.
                prose = re.sub(r"(?<=[a-zA-Z] )/v1/[a-zA-Z0-9_/-]+", "endpoint", obj)
                match = PROFILE_ABS_PATH.search(prose)
                if match:
                    found.append("%s: %s" % (field or "value", match.group(0)))
        walk(json.loads(text))
    return found


def check_profile_paths(pkg, rep):
    """Block machine-specific absolute paths in staged built-in YAML and expert JSON profiles."""
    profiles = os.path.join(pkg, "profiles")
    if not os.path.isdir(profiles):
        return
    for folder, dirs, names in os.walk(profiles):
        dirs[:] = [d for d in sorted(dirs) if d.lower() != "red"]  # package.ps1 excludes profiles/red
        for name in sorted(names):
            ext = os.path.splitext(name)[1].lower()
            if ext not in (".yaml", ".yml", ".json"):
                continue
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, pkg).replace("\\", "/")
            try:
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
                found = profile_absolute_paths(text, yaml=ext != ".json")
            except (OSError, UnicodeError, ValueError) as exc:
                rep.err("profile paths", "%s cannot be checked: %s" % (rel, exc))
                continue
            if found:
                rep.err("profile paths", "%s has machine-specific absolute path (%s); "
                        "use brl://hf/owner/repo/file or a relative path" % (rel, "; ".join(found[:3])))


def vendor_native(rel):
    if rel.startswith("runtime/python/") or rel in {
        "tools/goose/goose-acp.exe", "tools/goose/msvcp140.dll",
        "tools/goose/vcruntime140.dll", "tools/goose/vcruntime140_1.dll",
    }:
        return True
    folder, _, name = rel.rpartition("/")
    return folder in ("bin", "runtime/brt") and (
        name in VENDOR_BIN or VENDOR_DLL.fullmatch(name))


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
        # Only the pinned bytes at the exact path get vendor treatment. In
        # particular, older packages can have our launcher at the old CLI path.
        pinned_cli = (rel in (UPI_EXE, "tools/goose/goose.exe") and
                      hashlib.sha256(data).hexdigest() == vendor_paths.get(rel, {}).get("sha256"))
        if ext in NATIVE_EXT and not pinned_cli and not vendor_native(rel.lower()):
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


def _load_source_helper(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "brilliance_source_" + Path(path).stem, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load " + str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RANK_POLICY = _load_source_helper(WINDOWS / "engine/components.py")


def check_components(pkg, m, rep):
    """Validate the components contract and exact regeneration for new manifests."""
    if m.get("edition") == "server" and (
            not isinstance(m.get("components"), dict) or m["components"].get("schema") != 2):
        rep.err("components", "Server requires components schema 2")
        return
    if "components" not in m:
        if "upi" in m:
            rep.err("components", "upi requires a schema 2 component contract")
        if any(p.lower().startswith("components/") for p in m.get("files", {})):
            rep.err("components", "orphan product manifests")
        return
    try:
        helper = _load_source_helper(WINDOWS / "engine/components.py")
    except Exception as exc:
        rep.err("components", "cannot load source engine/components.py: %s" % exc)
        return
    try:
        helper.validate_manifest(m)
        if "products" in m["components"]:
            helper.check_product_stage(Path(pkg), m)
    except (ValueError, OSError) as exc:
        rep.err("components", str(exc))
    try:
        expected = helper.build_components(m, REPO)
    except ValueError as exc:
        rep.err("components", "regeneration failed: %s" % exc)
        return
    if m.get("components") != expected:
        rep.err("components", "components block differs from the exact regenerated contract")
    try:
        families = _load_source_helper(WINDOWS / "tools/plugin_families.py")
        families.validate_families(pkg, m)
    except Exception as exc:
        rep.err("plugin families", str(exc))


def check_provider_catalog(pkg, manifest, rep):
    """Check staged profile assignments against the components actually shipped."""
    components = manifest.get("components")
    if not isinstance(components, dict) or "providers" not in components:
        return
    try:
        catalog = _load_source_helper(WINDOWS / "tools/model_catalog.py")
        source = catalog.load_source(catalog.DEFAULT_SOURCE)
        stage = Path(pkg)
        catalog.check_stage(source, stage)
        # CPU packages ship the shared catalog for discovery, without GPU extensions.
        if manifest.get("package", "").endswith("-cpu"):
            return
        profiles = json.loads((stage / "profiles/catalog.json").read_text(encoding="utf-8"))["profiles"]
        providers, items = components["providers"], components["items"]
        for name, row in profiles.items():
            needed = {providers[row["provider"]], *row["required_extensions"], *row["optional_extensions"]}
            missing = needed.difference(items)
            if missing:
                rep.err("providers", f"{name}: missing components {sorted(missing)}")
    except Exception as exc:
        rep.err("providers", f"invalid provider catalog: {exc}")


def check_upi(files, rep, manifest=None):
    """Check the inventory against trusted pins, including stages without a manifest."""
    pin = accepted_vendor_paths()[UPI_EXE]
    if manifest is not None:
        if (manifest.get("upi") != {"version": UPI_VERSION, "sha256": pin["sha256"]}
                or any(k.lower() == "upi" and k != "upi" for k in manifest)):
            rep.err("microPi", "invalid or missing upi provenance")
        if any(k.lower() in ("goose", "goose_scheduler") for k in manifest):
            rep.err("microPi", "unexpected Goose provenance")
    for rel, digest in ((UPI_EXE, pin["sha256"]), (UPI_LICENSE, pin["license_sha256"])):
        if files.get(rel) != digest:
            rep.err("microPi", rel + " is missing or differs from its pin")
    for rel in UPI_DASHBOARD:
        if rel not in files:
            rep.err("microPi", "missing " + rel)
    for rel in files:
        path = rel.replace(BS, "/").lower()
        if path.startswith(("tools/goose/", "dashboard/goose")) or (
                path.startswith("tools/upi/") and rel not in (UPI_EXE, UPI_LICENSE)):
            rep.err("microPi", "unexpected Desktop file " + rel)


def check_manifest(pkg, rep):
    mp = os.path.join(pkg, "MANIFEST.json")
    if not os.path.isfile(mp):
        return
    with open(mp, "rb") as manifest:
        raw = manifest.read()
    if raw.startswith(b"\xef\xbb\xbf"):
        rep.warn("manifest", "MANIFEST.json starts with a byte-order mark")
    m = json.loads(raw.decode("utf-8-sig"))
    if "handoff" in m:
        rep.err("manifest", "a legacy handoff is not a Full or Server package")
        return
    edition = m.get("edition", "full")  # Earlier Full packages predate the field.
    if edition not in ("full", "server") or any(k.lower() == "edition" and k != "edition" for k in m):
        rep.err("manifest", "invalid edition %r (expected 'full' or 'server')" % (edition,))
        return
    server = edition == "server"
    check_components(pkg, m, rep)
    check_provider_catalog(pkg, m, rep)
    short_commit = str(m.get("source_commit", ""))[:7]
    prefix = "Brilliance-%s-%s%s-win64" % (
        m.get("brilliance"), short_commit, "-dirty" if m.get("source_dirty") else "")
    gpu_name = prefix + ("-server" if server else "-full")
    cpu_name = prefix + ("-server-cpu" if server else "-cpu")
    if "variant" in m:
        rep.err("manifest", "MANIFEST names a package variant (%r); 0.4.5 on ships one package for "
                "every chip and no variant" % m.get("variant"))
    if m.get("package") not in (gpu_name, cpu_name):
        rep.err("manifest", "package name does not match the edition, version, commit and Windows target")
    elif m.get("package") == gpu_name and isinstance(m.get("toolchain"), dict):
        want = list(docs_check.PACKAGE_GPU_TARGETS)
        got = m["toolchain"].get("gpu_targets")
        if not isinstance(got, list) or sorted(got) != sorted(want):
            rep.err("manifest", "the GPU package's toolchain.gpu_targets is %r, not %r (one toolchain.gpu_target "
                    "%r is an older one-chip build)" % (got, want, m["toolchain"].get("gpu_target")))
    if os.path.isabs(m.get("build_tree", "")):
        rep.err("manifest", "build_tree exposes an absolute build-machine path")
    files = m.get("files", {})
    if "components" not in m and any(path.startswith("share/radiance-ktq/") for path in files):
        rep.err("components", "isolated provider homes require a components contract")
    # Old Full installs have no upi field. Missing or malformed provenance
    # on the new layout must never select the legacy scheduler checks.
    legacy_full = (not server and not any(k.lower() == "upi" for k in m) and VERIFIED_MODELS not in files
                   and ("edition" not in m or "goose_scheduler" in m)
                   and not any(p.replace(BS, "/").lower().startswith(("tools/upi/", "dashboard/upi_chat."))
                               for p in files))
    if not legacy_full and not files.get(VERIFIED_MODELS):
        rep.err("manifest", "missing " + VERIFIED_MODELS)
    if server:
        for key in m:
            if key.lower() in ("upi", "goose_scheduler", "betterbench", "desktop", "goose"):
                rep.err("manifest", "Server must not include " + key)
        full_only = re.compile(_load_source_helper(WINDOWS / "engine/components.py").SERVER_EXCLUDE, re.I)
        for rel in sorted(files):
            if full_only.search(rel):
                rep.err("manifest", "Full-only file in Server: " + rel)
    elif legacy_full:
        check_goose_scheduler(m, files, rep, pkg)
    else:
        check_upi(files, rep, m)
        for rel in FULL_TOOLS:
            if not files.get(rel):
                rep.err("manifest", "missing Full tool " + rel)
    runtime = {k for k in files if k.startswith("runtime/brt/")}
    gpu = m.get("package") == gpu_name
    current = "verified_inputs" in m or "developer_inputs" in m
    private = any(RANK_POLICY.RANK_FILE.search(p) for p in files)
    if gpu or runtime or "brilliance_runtime" in m or current or private:
        try:
            RANK_POLICY.rank_images(m, current=current, gpu=gpu or bool(runtime))
        except ValueError as exc:
            rep.err("runtime", f"missing or mismatched Brilliance Runtime: {exc}")
    if gpu or runtime or "brilliance_runtime" in m:
        host = "runtime/brt/radiance.exe"
        launch = ["libexec/brilliance/native-local.yaml"]
        if "edition" in m:
            launch.append("engine/model_plugins.py")
        if not server:
            launch.append("dashboard/model_plugins.py")
        for entry in launch:
            if not files.get(entry):
                rep.err("runtime", "missing launch component " + entry)
        required = {host}
        for path, digest in files.items():
            if not path.startswith("bin/") or not path.lower().endswith(".dll"):
                continue
            name = path[4:]
            if path in RANK_POLICY.RANK_DLLS or name.lower() == "webview2loader.dll" or name.lower() in HIP_DLLS:
                continue
            peer = "runtime/brt/" + name
            required.add(peer)
            if files.get(peer) != digest:
                rep.err("runtime", "dependency mismatch in " + peer)
        if runtime != required:
            rep.err("runtime", "unexpected or missing files " + str(sorted(runtime ^ required)))
    seen = set()
    for rel, full in walk(pkg):
        if rel == "MANIFEST.json":
            continue
        seen.add(rel)
        if not legacy_full and ZIP_DEV_FILE.search(rel):
            rep.err("manifest", "developer file in ZIP: " + rel)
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


def package_manifest(pkg):
    manifest = Path(pkg) / "MANIFEST.json"
    if not manifest.is_file():
        return {}
    return json.loads(manifest.read_text(encoding="utf-8-sig"))


def cpu_package(pkg):
    return str(package_manifest(pkg).get("package", "")).endswith("-cpu")


def server_package(pkg):
    return package_manifest(pkg).get("edition") == "server"


DESKTOP_ONLY = False


def desktop_only():
    """Explicit --desktop-only audit of the stage-only Desktop folder (no engine, no full ZIP)."""
    return DESKTOP_ONLY


def check_management(base, rep, *, standalone=False):
    """Audit fresh stages against the source contract, independently of their receipts."""
    contract = _load_source_helper(WINDOWS / "engine/components.py")
    modules = contract.SHARED_MODULES if standalone else contract.SERVER_MODULES
    expected = {"engine/" + name for name in modules}
    actual = {p.relative_to(base).as_posix() for p in (base / "engine").rglob("*") if p.is_file()}
    for rel in sorted(expected - actual):
        rep.err("management", rel + " is missing")
    for rel in sorted(actual - expected):
        rep.err("management", "unexpected management file " + rel)


def check_server(pkg, rep):
    """The headless package still needs the shared launch, update and support files."""
    before = len(rep.errors)
    base = Path(pkg)
    check_management(base, rep)
    for rel in ("Updater.exe", "Brilliance Server.cmd", "serve.ps1", "bin/radiance.exe",
                "tools/support-report.ps1", "libexec/brilliance/support-v1.json",
                "runtime/python/python.exe", "libexec/brilliance/native-local.yaml",
                "bin/brl-stacks.exe", VERIFIED_MODELS):
        if not (base / rel).is_file():
            rep.err("Server", rel + " is missing")
    if not (base / "user").is_dir():
        rep.err("Server", "user/ is missing")
    if len(rep.errors) == before:
        rep.ok("Server", "Server launchers, updater, runtime and support tools present")


def check_desktop(pkg, rep):
    """The bundled Desktop and the whole-app Updater.exe, shared by the full package and the
    stage-only Desktop folder; no component updater ships."""
    before = len(rep.errors)
    base = Path(pkg)
    bundled = (base / "MANIFEST.json").is_file()
    standalone = desktop_only()
    if bundled and standalone:
        rep.err("Desktop", "--desktop-only cannot audit a full package with MANIFEST.json")
    elif not bundled and not standalone:
        rep.err("Desktop", "Full package is missing MANIFEST.json")
    required = (
        "Brilliance Desktop.exe", "bin/BrillianceDashboard.exe", "bin/WebView2Loader.dll",
        "dashboard/desktop_engine.py", "dashboard/desktop_engine.js", "dashboard/index.html",
        "tools/dashboard.ps1", "runtime/python/python.exe",
        "bin/msvcp140.dll", "bin/vcruntime140.dll", "bin/vcruntime140_1.dll",
        "share/doc/radiance/third_party/WebView2.LICENSE.txt",
        "share/doc/radiance/third_party/WebView2.NOTICE.txt",
    )
    if not standalone:
        required += (VERIFIED_MODELS, UPI_EXE, UPI_LICENSE, *UPI_DASHBOARD)
    for rel in required:
        if not (base / rel).is_file():
            rep.err("Desktop", rel + " is missing")
    if not (base / "user").is_dir():
        rep.err("Desktop", "user/ is missing")
    for old in ("dashboard/updates.py", "dashboard/updates.js"):
        if (base / old).exists():
            rep.err("Desktop", old + " must not ship; whole-app updating is Updater.exe's job")
    if standalone:
        check_management(base, rep, standalone=True)
        # Full uses the inventory whose bytes check_manifest verifies below.
        # The engine-free stage has no receipt. Hash its vendor files directly.
        files = {rel: sha256(full) if rel in (UPI_EXE, UPI_LICENSE) else None for rel, full in walk(pkg)}
        check_upi(files, rep)
        for rel in files:
            if RANK_POLICY.RANK_FILE.search(rel):
                rep.err("Desktop", rel + " belongs to the rank, not a Desktop-only stage")
        for engine_only in ("runtime/brt", "bin/brl-stacks.exe", "Brilliance Server.cmd", VERIFIED_MODELS, "serve.ps1", "bin/radiance.exe", "libexec/brilliance/update.ps1",
                            "runtime/python/Lib/site-packages/betterbench", "runtime/python/Lib/site-packages/numpy",
                            "bin/rad-info.exe", "bin/rad-convert.exe"):
            if (base / engine_only).exists():
                rep.err("Desktop", engine_only + " belongs to the full package, not a Desktop-only stage")
    if bundled:
        if not (base / "Updater.exe").is_file():
            rep.err("Desktop", "Updater.exe is missing from the package root")
    elif standalone and (base / "Updater.exe").exists():
        rep.err("Desktop", "Updater.exe belongs to the full package only")
    if len(rep.errors) == before:
        rep.ok("Desktop", "Desktop host, local engine selector and "
               + ("whole-app Updater.exe verified" if bundled else "engine-free stage verified"))


def expected_plugins(cpu, *, server=False):
    targets = () if cpu else docs_check.PACKAGE_GPU_TARGETS
    return {path for path, row in PLUGIN_FILES.items()
            if not (server and row["kind"] == "quantizers")
            and (row["when"] in ("always", "x86_64")
                 or any(chip.startswith(tuple(row["when"].split("|"))) for chip in targets))}


def check_gpu_code(pkg, rep):
    """Every offload bundle in Brilliance's own modules holds exactly the package's chips
    (docs_check.PACKAGE_GPU_TARGETS: a code object for gfx1201 and one for gfx1200), so the engine
    finds its card's own code in each (core/device/aql_code.cpp picks by exact chip). A generic
    target (gfx12-generic, ...) may sit beside them; the vendor runtime (amdhip64_7.dll) is not read."""
    if cpu_package(pkg) or desktop_only():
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
    for kernel in sorted(expected_plugins(cpu=False)):
        row = PLUGIN_FILES[kernel]
        if row["kind"] != "kernels" or (row["project"] == "radiance" and row["when"] in ("always", "x86_64", "gfx")):
            continue
        if os.path.isfile(os.path.join(pkg, kernel)) and not modules.get(kernel):
            rep.err("GPU code", "%s holds no %s code objects" % (kernel, named))
    rep.ok("GPU code", "%d modules, %d offload bundles, each with exactly %s code (%d chip entries)"
           % (len(modules), sum(modules.values()), named, entries))


def plugin_stem(name):
    """A kernel library's name as the engine compares it (core/plugin/loader.cpp, stem_of): the file's
    stem without .dll and a leading lib."""
    base = os.path.basename(name.strip().strip("'\""))
    base = re.sub(r"(?i)\.(dll|so)$", "", base)
    return base[3:] if base.startswith("lib") and len(base) > 3 else base


def check_plugins(pkg, rep):
    """Check exact product paths, then cross-check shipped profiles against the present kernels."""
    before = len(rep.errors)
    for source in (CATALOG, WINDOWS / "engine/activation.py"):
        shipped = Path(pkg) / ("libexec/brilliance" if source == CATALOG else "engine") / source.name
        if not shipped.is_file() or shipped.read_bytes() != source.read_bytes():
            rep.err("plugins", "%s is missing or differs from %s" % (shipped, source))
    retired = re.compile(_load_source_helper(WINDOWS / "engine/components.py").RETIRED_PATH, re.I)
    # Retired files can survive outside plugin discovery or in a Desktop-only stage.
    actual = set()
    for rel, _ in walk(pkg):
        lower = rel.lower()
        name = lower.rsplit("/", 1)[-1]
        if retired.search(rel):
            rep.err("plugins", "unexpected plugin file: %s" % rel)
        elif name in PROVIDER_DLLS or (
                lower.startswith("share/radiance") and
                (lower.endswith(".dll") or ("/python/" in lower and lower.endswith(".py")))):
            actual.add(rel)
    if desktop_only():
        if len(rep.errors) == before:
            rep.ok("plugins", "Stage-only Desktop: activation and package inventory present; no engine plugins required")
        return
    cpu = cpu_package(pkg)
    expected = expected_plugins(cpu, server=server_package(pkg))
    for rel in sorted(expected - actual):
        rep.err("plugins", "%s is missing (%s)" % (rel, PLUGIN_FILES[rel]["project"]))
    for rel in sorted(actual - expected):
        rep.err("plugins", "unexpected plugin file: %s" % rel)
    # The two builds share a filename. A copy of the stock DLL in the shadow
    # home passes the path inventory but cannot implement the profile options.
    for rel in sorted(expected & actual):
        if PLUGIN_FILES[rel]["type"] != "shadow-architecture":
            continue
        stock = "share/radiance/architectures/" + Path(rel).name
        if stock in actual and sha256(Path(pkg) / rel) == sha256(Path(pkg) / stock):
            rep.err("plugins", "%s is identical to %s" % (rel, stock))
    if cpu:
        if len(rep.errors) == before:
            rep.ok("plugins", "CPU package: %d expected plugin files present" % len(expected))
        return
    have = {plugin_stem(path).lower() for path in expected & actual if PLUGIN_FILES[path]["kind"] == "kernels"}
    profiles, named = 0, set()
    folder = os.path.join(pkg, "profiles")
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            if not f.endswith(".yaml"):
                continue
            with open(os.path.join(folder, f), encoding="utf-8-sig") as fh:
                text = fh.read()
            profiles += 1
            m = KERNELS_LINE.search(text)
            for name in (m.group(1).split(",") if m else []):
                if not name.strip():
                    continue
                # The RX 7900 source-build profile also ships as a configuration example.
                # Only its gfx11 kernel is absent from a gfx12-only package.
                if (f == "ds-v4-pro-qwen35-9b-heretic-1card.yaml" and name.strip() == "libr3d"
                        and not any(chip.startswith("gfx11") for chip in docs_check.PACKAGE_GPU_TARGETS)):
                    continue
                named.add(name.strip())
                if plugin_stem(name).lower() not in have:
                    rep.err("plugins", "%s/%s names the kernel plugin %s in kernels:, and no plugin home in the "
                            "package has it" % ("profiles", f, name.strip()))
    if len(rep.errors) == before:
        rep.ok("plugins", "%d profiles name %d kernel plugins (%s), all present; %d expected plugin files present"
               % (profiles, len(named), ", ".join(sorted(named)), len(expected)))


GOOSE_LICENSE_SHA256 = "44459b86c2e96fdbfd8a6b5c33d30d4b04b5293fcb2ec96fe4dcc4e0f90b8962"
GOOSE_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
GOOSE_ACP_FILES = (
    "dashboard/goose_runtime_contract.py", "dashboard/goose_scheduler_runtime.py",
    "dashboard/goose_scheduler_relay.py", "dashboard/goose_cron.py",
    "dashboard/goose_schedule_store.py", "dashboard/goose_scheduled_run.py",
    "dashboard/goose_native_mcp.py", "dashboard/goose_memory.py", "dashboard/goose_tutorial.py",
    "tools/goose/goose-acp.exe",
)


def check_goose_scheduler(manifest, files, rep, pkg=None):
    version = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(manifest.get("brilliance", "")))
    path = "tools/goose/goose.exe"
    has_scheduler = "goose_scheduler" in manifest or path in files
    if not has_scheduler and (not version or tuple(map(int, version.groups())) < (0, 4, 3)):
        return
    vendor = accepted_vendor_paths()
    pin = vendor.get(path)
    scheduler = manifest.get("goose_scheduler") or {}
    delivery = scheduler.get("delivery")

    if delivery == "bundled-acp":
        expected = {"delivery": "bundled-acp", "runtime": "native-acp",
                    "launcher_sha256": files.get(path)}
        if manifest.get("goose_scheduler") != expected or (
                not isinstance(expected["launcher_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected["launcher_sha256"])):
            rep.err("Native scheduler", "goose_scheduler must name only delivery bundled-acp, "
                    "runtime native-acp and the tiny launcher's launcher_sha256")
        for name in GOOSE_ACP_FILES:
            if not files.get(name):
                rep.err("Native scheduler", "missing " + name)
        acp_sha = vendor.get("tools/goose/goose-acp.exe", {}).get("sha256")
        if acp_sha and files.get("tools/goose/goose-acp.exe") != acp_sha:
            rep.err("Native scheduler", "goose-acp.exe differs from the pinned ACP executable")
        if "dashboard/goose_cli.py" in files or (pkg and os.path.exists(os.path.join(pkg, "dashboard/goose_cli.py"))):
            rep.err("Goose CLI", "dashboard/goose_cli.py must not ship")
        if pin and (pin["sha256"] in files.values() or files.get(path) == pin["sha256"]):
            rep.err("Goose CLI", "the full Goose CLI executable must not ship")
        launcher = os.path.join(pkg, path) if pkg else None
        if launcher and (not os.path.isfile(launcher)
                         or not 0 < os.path.getsize(launcher) < 1024 * 1024):
            rep.err("Native scheduler", "missing or oversized compatibility launcher")
        license_sha = (pin or {}).get("license_sha256", GOOSE_LICENSE_SHA256)
        if files.get("tools/goose/LICENSE.txt") != license_sha:
            rep.err("Goose CLI", "LICENSE.txt is missing or differs from the pinned license")
        for dll in (pin or {}).get("dlls", GOOSE_DLLS):
            digest = files.get("tools/goose/" + dll)
            if not digest or digest != files.get("bin/" + dll):
                rep.err("Goose CLI", "%s must match the app-local redistributable in bin" % dll)
        return

    # Earlier packages (bundled full CLI or the retired on-demand optional CLI) stay
    # verifiable so old installs and rollback targets keep passing validation.
    if not pin:
        rep.err("Goose CLI", "no pinned Goose CLI record to validate this older package")
        return
    expected = {key: pin[key] for key in ("source", "archive", "archive_sha256")}
    optional = delivery == "optional"
    if optional:
        if scheduler.get("runtime") == "native-acp":
            expected["runtime"] = "native-acp"
            for name in ("dashboard/goose_cron.py", "dashboard/goose_schedule_store.py",
                         "dashboard/goose_scheduled_run.py", "tools/goose/goose-acp.exe"):
                if not files.get(name):
                    rep.err("Native scheduler", "missing " + name)
        expected.update(delivery="optional", executable_sha256=pin["sha256"], launcher_sha256=files.get(path))
        if not files.get("dashboard/goose_cli.py") or not files.get(path) or pin["sha256"] in files.values():
            rep.err("Goose CLI", "expected the CLI installer and launcher without the full CLI")
        if pkg:
            launcher = os.path.join(pkg, path)
            if not os.path.isfile(launcher) or not 0 < os.path.getsize(launcher) < 1024 * 1024:
                rep.err("Goose CLI", "missing or oversized CLI launcher")
    if manifest.get("goose_scheduler") != expected:
        rep.err("Goose CLI", "archive provenance does not match the pinned release")
    if (not optional and files.get(path) != pin["sha256"]) or files.get("tools/goose/LICENSE.txt") != pin["license_sha256"]:
        rep.err("Goose CLI", "executable or license is missing or differs from its pin")
    for dll in pin["dlls"]:
        digest = files.get("tools/goose/" + dll)
        if not digest or digest != files.get("bin/" + dll):
            rep.err("Goose CLI", "%s must match the app-local redistributable in bin" % dll)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("package", help="the staged package folder")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)),
                    help="the repository root (default: this script's)")
    ap.add_argument("--desktop-only", action="store_true",
                    help="audit an engine-free stage-only Desktop folder (no full ZIP)")
    a = ap.parse_args()
    global DESKTOP_ONLY
    DESKTOP_ONLY = a.desktop_only
    lower_priority()
    pkg, root = os.path.abspath(a.package), os.path.abspath(a.root)
    rep = Report()
    check_licences(pkg, root, rep)
    check_model_licences(pkg, root, rep)
    check_encoders(pkg, rep)
    check_docs(pkg, root, rep)
    check_profile_paths(pkg, rep)
    check_internal(pkg, rep)
    if not desktop_only():
        check_server(pkg, rep)
    if desktop_only() or not server_package(pkg):
        check_desktop(pkg, rep)
    check_manifest(pkg, rep)
    check_gpu_code(pkg, rep)
    check_plugins(pkg, rep)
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
