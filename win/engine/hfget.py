"""Windows Hugging Face fetcher, shared by the CLI, Desktop and native engine.

Exit 3 allows the engine to serve an earlier manifest. It is only safe before
changing the cache. Exit 4 requests a container choice, 2 is invalid input,
130 is cancellation, and 1 includes incomplete transfers that may be resumed.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import model_store

ROOT = Path(__file__).absolute().parents[1]
HUB = "https://huggingface.co"
GIB = 1 << 30
CHUNK = 1 << 20
TRIES = 6
RETRY_DELAY = 5


class Failure(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


def say(message: str, *, error=False):
    # No response bodies, signed URLs or exception text from the HTTP layer.
    token = os.environ.get("HF_TOKEN")
    if token:
        message = message.replace(token, "[redacted]")
    print(message, file=sys.stderr if error else sys.stdout, flush=True)


@dataclass
class Options:
    repo: str
    dest: str = ""
    rev: str = "main"
    only: str = ""
    plan: bool = False
    planjson: bool = False
    keepparts: bool = False
    revieweddest: bool = False
    resolvedto: str = ""


def parse(argv: list[str]) -> Options:
    # Accept the original case-insensitive PowerShell switches and named or
    # positional arguments. Use -Only for filenames beginning with a hyphen.
    values = {}
    positional = []
    args = iter(argv)
    for arg in args:
        key = arg.removeprefix("-").lower()
        if arg.startswith("-") and key in ("plan", "planjson", "keepparts", "revieweddest"):
            values[key] = True
        elif arg.startswith("-") and key in ("repo", "dest", "rev", "only", "resolvedto"):
            values[key] = next(args, None)
            if values[key] is None:
                raise Failure(f"missing value for {arg}", 2)
        elif arg.startswith("-"):
            raise Failure("unknown option", 2)
        else:
            positional.append(arg)
    keys = [k for k in ("repo", "dest", "rev", "only") if k not in values]
    values.update(zip(keys, positional))
    if not values.get("repo") or len(positional) > len(keys):
        raise Failure("usage: hfget <repo-id> [dest-dir] [revision] [file] [-Plan]", 2)
    opt = Options(**values)
    if not valid_repo(opt.repo):
        raise Failure("invalid repo-id (owner/name is expected)", 2)
    if (".." in opt.rev or not re.fullmatch(r"[A-Za-z0-9._/-]+", opt.rev)
            or any(p in ("", ".") for p in opt.rev.split("/"))):
        raise Failure("invalid revision", 2)
    if opt.only and not safe_name(opt.only):
        raise Failure("invalid file name", 2)
    return opt


def safe_name(path: str) -> bool:
    """Reject traversal, alternate data streams, device names and our records."""
    if not model_store.safe_remote_file(path) or re.search(r'[\x7f\ud800-\udfff]', path):
        return False
    for part in path.split("/"):
        if (part.lower().startswith((".hfget-manifest", ".hfget-joined", ".hfget-partial"))
                or re.fullmatch(r"con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[0-9¹²³]",
                                part.split(".")[0].rstrip(), re.I)):
            return False
    return True


def valid_repo(repo: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo)
                and ".." not in repo and safe_name(repo))


def atomic_text(path: Path, text: str):
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class Progress:
    """One gate and counter shared only by this invocation's workers."""

    def __init__(self, opt: Options):
        self.repo = opt.repo
        self.metadata = opt.planjson
        self.state = None if opt.planjson else os.environ.get("BRILLIANCE_FETCH_STATE")
        self.gate = None if opt.planjson else os.environ.get("BRILLIANCE_FETCH_GATE")
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.total = self.done = 0
        self.last = 0
        self.phase = ""

    def check(self):
        if self.stop.is_set() or (self.gate and os.path.isfile(self.gate)):
            self.stop.set()
            raise Failure("download cancelled; re-run to resume", 130)

    def publish(self, phase: str, count=0):
        if not self.state:
            return
        with self.lock:
            self.done += count
            now = time.monotonic()
            if phase == self.phase and now - self.last < 0.4:
                return
            self.phase, self.last = phase, now
            elapsed = now - self.started
            rate = round(self.done / elapsed) if elapsed >= 1 else 0
            eta = (max(0, self.total - self.done) + rate - 1) // rate if rate else None
            data = dict(repository=self.repo, phase=phase, bytes=self.done,
                        total=self.total, rate=rate, eta=eta)
            # A transient failure to display progress cannot abort a transfer.
            with suppress(OSError):
                atomic_text(Path(self.state), json.dumps(data))


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        src, dst = urlsplit(req.full_url), urlsplit(newurl)
        if (dst.scheme not in ("http", "https") or dst.username is not None
                or (src.scheme == "https" and dst.scheme != "https")):
            raise Failure("refusing an unsafe redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        # Authorization is an unredirected header. Only copy it to the same
        # origin. A CDN receives the signed URL and Range, never the bearer.
        if (redirected is not None and req.has_header("Authorization")
                and (src.scheme, src.netloc) == (dst.scheme, dst.netloc)):
            redirected.add_unredirected_header("Authorization", req.get_header("Authorization"))
        return redirected


class Hub:
    def __init__(self, progress: Progress):
        self.progress = progress
        self.url = (os.environ.get("HF_ENDPOINT") or HUB).rstrip("/")
        self.token = os.environ.get("HF_TOKEN", "")
        if re.search(r'["\\\x00-\x1f\x7f-\U0010ffff]', self.token):
            raise Failure("HF_TOKEN contains invalid characters", 2)
        try:
            endpoint = urlsplit(self.url)
            valid = (endpoint.scheme in ("http", "https") and endpoint.hostname
                     and endpoint.username is None and not endpoint.query and not endpoint.fragment
                     and not re.search(r"[\s\\]", self.url) and endpoint.port != 0)
        except ValueError:
            valid = False
        if not valid:
            raise Failure("invalid HF_ENDPOINT", 2)
        if (self.token and endpoint.scheme == "http"
                and endpoint.hostname not in ("127.0.0.1", "localhost", "::1")):
            raise Failure("HF_TOKEN requires an HTTPS endpoint outside loopback", 2)
        self.opener = urllib.request.build_opener(Redirect())

    def open(self, url, offset=0):
        self.progress.check()
        request = urllib.request.Request(url)
        if self.token:
            request.add_unredirected_header("Authorization", "Bearer " + self.token)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        return self.opener.open(request, timeout=6 if self.progress.gate or self.progress.metadata else 30)

    def listing(self, opt: Options):
        prefix = f"{self.url}/api/models/{opt.repo}"
        commit = ""
        try:
            with self.open(f"{prefix}/revision/{quote(opt.rev, safe='')}") as response:
                revision = json.load(response)
                sha = revision.get("sha") if isinstance(revision, dict) else None
                if isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                    commit = sha
        except (OSError, http.client.HTTPException, ValueError) as exc:
            # Some mirrors serve only the tree and resolve endpoints.
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
        label = f"{opt.repo}@{opt.rev}"
        say(f"hfget: listing {label}" + (f" (commit {commit})" if commit else ""))
        api = f"{prefix}/tree/{commit or opt.rev}?recursive=true&expand=true"
        files = []
        for page in range(1, 201):
            try:
                with self.open(api) as response:
                    body = json.load(response)
                    link = ", ".join(response.headers.get_all("Link", []))
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                self.progress.check()
                reason = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
                raise Failure(f"listing {label} failed ({reason})\n"
                              "hfget: a gated or private repo needs HF_TOKEN in the environment", 3)
            self.progress.check()
            if not isinstance(body, list):
                raise Failure(f"listing {label} returned no file list", 3)
            for item in body:
                if (not isinstance(item, dict) or not isinstance(item.get("path"), str)
                        or not isinstance(item.get("type"), str)):
                    raise Failure(f"listing {label} returned no file list", 3)
                if item["type"] == "file":
                    files.append(Entry.from_listing(item))
            more = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', link, re.I)
            if not more:
                say(f"hfget: {page} page(s) of listing")
                return commit, files
            api = more[1]
            if not api.startswith((self.url + "/", HUB + "/")):
                raise Failure("refusing pagination Link to non-HuggingFace URL")
        raise Failure("listing did not terminate after 200 pages")


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    key: str
    sha: str = ""

    @classmethod
    def from_listing(cls, row):
        path, size, lfs = row["path"], row.get("size"), row.get("lfs")
        if not safe_name(path):
            raise Failure(f"the listing names {path!r}, which does not land inside the destination")
        if type(size) is not int or not 0 <= size < 2**63:
            raise Failure(f"the listing has invalid size for {path!r}")
        if lfs is None:
            return cls(path, size, str(size))
        oid = lfs.get("oid") if isinstance(lfs, dict) else None
        match = isinstance(oid, str) and re.fullmatch(r"(?:sha256:)?([0-9a-f]{64})", oid, re.I)
        if not match:
            raise Failure(f"the listing has invalid LFS sha256 for {path!r}")
        return cls(path, size, oid, match[1].lower())


@dataclass
class Split:
    path: str
    parts: list[Entry]
    sums: Entry

    @property
    def size(self):
        return sum(p.size for p in self.parts)

    @property
    def record(self):
        return ".hfget-joined-" + self.path.replace("/", "_")


def select(opt: Options, files: list[Entry]):
    label = f"{opt.repo}@{opt.rev}"
    names = {f.path.casefold(): f for f in files}
    if len(names) != len(files):
        raise Failure("duplicate Windows filenames in the listing")
    for name in names:
        parent = name.rpartition("/")[0]
        while parent:
            if parent in names:
                raise Failure("a listing path is both a file and a folder")
            parent = parent.rpartition("/")[0]
    have_st = any(name.endswith(".safetensors") for name in names)
    if have_st:
        files = [f for f in files if not re.search(
            r"\.(bin|msgpack|h5|onnx|onnx_data|gguf|rad)$|(^|/)(pytorch_model|consolidated)[^/]*\.pth$",
            f.path, re.I)]
    groups = {}
    for f in files:
        m = re.fullmatch(r"(.+\.rad)\.part-([0-9]+)", f.path, re.I)
        if m and m[1].casefold() not in names:
            groups.setdefault(m[1], []).append((int(m[2]), f))
    splits = []
    for base, group in sorted(groups.items()):
        parts = []
        for i, (index, part) in enumerate(sorted(group, key=lambda pair: pair[0])):
            if index != i:
                raise Failure(f"{label} splits {base} into parts with a gap or a repeat at part {i}; refusing the listing")
            parts.append(part)
        folder, separator, _ = base.rpartition("/")
        sums = folder + separator + "SHA256SUMS"
        if sums.casefold() not in names:
            raise Failure(f"{label} splits {base} into {len(parts)} parts with no {sums} beside them to check the join; refusing the listing")
        splits.append(Split(base, parts, names[sums.casefold()]))
    if len({s.record.casefold() for s in splits}) != len(splits):
        raise Failure("split containers share a join record")
    if opt.only:
        splits = [s for s in splits if s.path.casefold() == opt.only.casefold()]
        files = ([*splits[0].parts, splits[0].sums] if splits else
                 [f for f in files if f.path.casefold() == opt.only.casefold()])
        if not files:
            raise Failure(f"{label} has no file '{opt.only}'", 3)
    else:
        rads = [(f.size, f.path) for f in files if "/" not in f.path and f.path.lower().endswith(".rad")]
        rads += [(s.size, f"{s.path} (in {len(s.parts)} parts)") for s in splits if "/" not in s.path]
        if len(rads) > 1:
            rows = "".join(f"\n  {name:<48} {size:19,} bytes ({size / GIB:.2f} GiB)"
                           for size, name in sorted(rads))
            raise Failure(f"{label} holds {len(rads)} containers; name the one to fetch (nothing was fetched):"
                          f"{rows}\n  hfget {opt.repo} <dest-dir> {opt.rev} <file>", 4)
    if not files:
        raise Failure("the listing has no files", 3)
    return files, splits, have_st


def local(dest: Path, rel: str) -> Path:
    # The cache root itself may be a junction to another volume. Nothing
    # chosen by the listing may redirect writes beneath that trusted root.
    path = dest
    for segment in rel.split("/"):
        path /= segment
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise Failure(f"refusing to write through symlink '{path}'")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise Failure(f"refusing to write through hard link '{path}'")
    return path


def length(path: Path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return -1


def lines(path: Path):
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                yield line.rstrip("\r\n").split("\t")


def digest(path: Path, progress: Progress):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            progress.check()
            h.update(chunk)
    return h.hexdigest()


class Cache:
    """A completed manifest plus a last-write-wins record of interrupted work."""

    def __init__(self, dest: Path, only: str, splits: list[Split]):
        self.dest = dest
        suffix = "-" + only.replace("/", "_") if only else ""
        self.manifest = local(dest, ".hfget-manifest" + suffix)
        self.ledger = local(dest, ".hfget-partial" + suffix)
        self.keys = {row[1]: (row[0], True) for row in lines(self.manifest) if len(row) == 2}
        for row in lines(self.ledger):
            if len(row) == 3:
                self.keys[row[2]] = (row[1], row[0] == "done")
        self.joined = {}
        for split in splits:
            out = local(dest, split.path)
            if not out.is_file() or length(out) != split.size:
                continue
            record = dict((r[1], r[0]) for r in lines(local(dest, split.record))
                          if len(r) == 2 and r[0] != "sha256")
            if record == {p.path: p.key for p in split.parts}:
                self.joined.update({p.path: split.path for p in split.parts})

    def begin(self):
        self.dest.mkdir(parents=True, exist_ok=True)
        carry = "".join(f"{'done' if whole else 'part'}\t{key}\t{path}\n"
                        for path, (key, whole) in self.keys.items())
        atomic_text(self.ledger, carry)
        self.manifest.unlink(missing_ok=True)

    def record(self, state: str, entry: Entry):
        with self.ledger.open("a", encoding="utf-8", newline="\n") as ledger:
            ledger.write(f"{state}\t{entry.key}\t{entry.path}\n")

    def finish(self, files):
        atomic_text(self.manifest, "".join(f"{f.key}\t{f.path}\n" for f in files))
        self.ledger.unlink(missing_ok=True)

    def held(self, weights):
        """Return unverified entries of a possible alias copy, or None."""
        unchecked = []
        for f in weights:
            if f.path in self.joined:
                continue
            key, whole = self.keys.get(f.path, ("", False))
            path = local(self.dest, f.path)
            if (key and key != f.key) or not path.is_file() or length(path) != f.size:
                return None
            if not whole and f.sha:
                unchecked.append(f)
        return unchecked


def resolve_to(opt, dest):
    if opt.resolvedto:
        with suppress(OSError):
            atomic_text(Path(opt.resolvedto), str(dest))


def destinations(opt, names):
    if opt.dest:
        dest = Path(os.path.abspath(opt.dest))
    else:
        store = model_store.fetch_store()
        if not store:
            raise Failure("no destination given, and neither BRILLIANCE_HF_CACHE nor LOCALAPPDATA names a store", 2)
        dest = store / opt.repo
        if opt.only:
            try:
                dest = model_store.fetch_dest(ROOT, store, opt.repo, opt.rev, opt.only, strict=True).dest
            except ValueError as exc:
                raise Failure(str(exc), 2)
    old = {}
    held = dest
    if len(names) > 1 and "/".join(dest.parts[-2:]).casefold() in {n.casefold() for n in names}:
        store = dest.parent.parent
        dest = store / opt.repo
        old = {name: store / name for name in names[1:]}
        held = model_store.held_folder(ROOT, store, opt.repo, opt.only) or dest
    resolve_to(opt, held)  # An unreachable Hub can still use this complete copy.
    return dest, old


def choose_cache(opt, dest, old, files, splits, progress):
    current = Cache(dest, opt.only, splits)
    if not old:
        return current
    what = opt.only or f"the files of {opt.repo}"
    weights = [f for f in files if f.sha] or files
    held = current.held(weights) is not None
    if held or current.ledger.exists() or any((dest / f.path).exists() for f in weights):
        say(f"hfget: {what}: under the current name, {opt.repo}, in {dest}"
            + ("" if held else " (a download started there)"))
    else:
        for name, path in old.items():
            candidate = Cache(path, opt.only, splits)
            unchecked = candidate.held(weights)
            if unchecked is None:
                continue
            for f in ([] if opt.plan else unchecked):
                say(f"hfget: checking {f.path} under the old name {name} against its sha256 (no record of it)")
                if digest(path / f.path, progress) != f.sha:
                    say(f"hfget: {f.path} under the old name does not match its sha256; that copy is left as it is and not used")
                    break
                candidate.keys[f.path] = (f.key, True)
            else:
                say(f"hfget: {what}: found under the old name {name}, in {path}; used there (nothing is moved or renamed)")
                resolve_to(opt, path)
                return candidate
        say(f"hfget: {what}: not under {opt.repo} or its old name ({', '.join(old)}); "
            f"a download goes to the current name's folder, {dest}")
    resolve_to(opt, dest)
    return current


@dataclass
class Work:
    entry: Entry
    path: Path
    action: str
    offset: int = 0
    why: str = ""

    @property
    def description(self):
        if self.action == "joined":
            return f"kept (joined into {self.why} and verified by an earlier run)"
        if self.action == "keep":
            return f"kept ({self.why or 'already whole'})"
        if self.action == "fresh":
            return f"to fetch again whole ({self.why})"
        if self.action == "resume":
            return f"to resume at byte {self.offset}"
        return "to fetch"


def inspect(cache, f, plan, progress):
    progress.check()
    path = local(cache.dest, f.path)
    if f.path in cache.joined:
        return Work(f, path, "joined", why=cache.joined[f.path])
    size = length(path)
    key, whole = cache.keys.get(f.path, ("", False))
    if size < 0:
        return Work(f, path, "new")
    if not path.is_file():
        raise Failure(f"expected a regular file at {path}")
    if size > f.size:
        return Work(f, path, "fresh", why="longer than the listing")
    if key and key != f.key:
        return Work(f, path, "fresh", why="changed upstream")
    if size < f.size:
        return Work(f, path, "resume", size)
    if f.sha and not whole:
        if plan:
            return Work(f, path, "keep", why="whole; its sha256 is checked before it is kept")
        say(f"hfget: checking {f.path} against its sha256 (no record of it)")
        if digest(path, progress) != f.sha:
            return Work(f, path, "fresh", why="sha256 mismatch")
        cache.keys[f.path] = (f.key, True)
    return Work(f, path, "keep")


def ensure_replaceable(path: Path, what: str):
    if os.name != "nt" or not path.is_file():
        return
    # Request DELETE without deleting, sharing read/write/delete. An engine
    # serving an old copy may have opened it without FILE_SHARE_DELETE.
    import _winapi
    try:
        handle = _winapi.CreateFile(str(path), 0x10000, 7, 0, 3, 0, 0)
    except OSError:
        raise Failure(f"{what} but another process has it open; nothing was changed", 3)
    _winapi.CloseHandle(handle)


def plan_fetch(opt, hub, commit, files, splits, have_st, cache):
    work = [inspect(cache, f, opt.plan, hub.progress) for f in files]
    need = sum(f.size for f in files)
    todo = sum(w.entry.size - w.offset for w in work if w.action not in ("keep", "joined"))
    join_bytes = 0
    say(f"hfget: from    {hub.url}/{opt.repo}, revision {opt.rev}"
        + (f", commit {commit}" if commit else " (the hub reported no commit for it)"))
    say(f"hfget: to      {cache.dest}")
    for w in work:
        say(f"hfget:   {w.entry.path}  {w.entry.size:,} bytes, {w.description}")
    for s in splits:
        if s.parts[0].path in cache.joined:
            say(f"hfget: {s.path} is the {len(s.parts)} parts joined and verified ({cache.dest / s.record})")
            continue
        join_bytes += s.size
        say(f"hfget: {s.path}: {len(s.parts)} parts, joined after the fetch into {cache.dest / s.path} "
            f"({s.size:,} bytes) and checked against {s.sums.path}; the parts are then "
            + ("kept (-KeepParts)" if opt.keepparts else "deleted"))
    say(f"hfget: {len(files)} file(s), {need:,} bytes ({need / GIB:,.2f} GiB); "
        f"{todo:,} bytes ({todo / GIB:,.2f} GiB) to fetch")
    if join_bytes:
        say(f"hfget: and {join_bytes:,} bytes ({join_bytes / GIB:,.2f} GiB) for the joined copy beside the parts")
    if have_st:
        say("hfget: safetensors present, pickle weight formats skipped")
    try:
        folder = cache.dest
        while not folder.is_dir() and folder.parent != folder:
            folder = folder.parent
        free = shutil.disk_usage(folder.resolve(strict=True)).free
    except OSError:
        say("hfget: warning: free space on the destination cannot be measured; going ahead", error=True)
    else:
        say(f"hfget: {free / GIB:,.1f} GiB free on the destination volume")
        if todo + join_bytes > free:
            raise Failure("THE DOWNLOAD DOES NOT FIT", 3)
    hub.progress.total = todo
    return work


def receive(hub, url, work):
    """Append only a range that starts exactly at the bytes already on disk."""
    path, f = work.path, work.entry
    start = max(0, length(path))
    with hub.open(url, start) as response:
        expected = f"bytes {start}-{f.size - 1}/{f.size}"
        if start or response.status == 206:
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise Failure(f"{f.path}: server did not honor the requested byte range")
        elif response.status != 200:
            raise Failure(f"{f.path}: unexpected response status")
        remaining = f.size - start
        if response.headers.get("Content-Length") is not None and int(response.headers["Content-Length"]) > remaining:
            raise Failure(f"{f.path}: response exceeds the listed size")
        with path.open("ab") as out:
            if out.tell() != start:
                raise Failure(f"{f.path}: local file changed during the transfer")
            while chunk := response.read1(CHUNK):
                hub.progress.check()
                if len(chunk) > remaining:
                    raise Failure(f"{f.path}: response exceeds the listed size")
                out.write(chunk)
                remaining -= len(chunk)
                hub.progress.publish("transferring", len(chunk))
    if remaining:
        raise http.client.IncompleteRead(b"", remaining)


def download(hub, prefix, work):
    f = work.entry
    url = prefix + quote(f.path)
    progress = hub.progress
    for attempt in range(1, TRIES + 1):
        progress.check()
        try:
            receive(hub, url, work)
            break
        except (OSError, http.client.HTTPException) as exc:
            progress.check()
            got = max(0, length(work.path))
            reason = "short response" if isinstance(exc, http.client.IncompleteRead) else type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                reason = f"HTTP {exc.code}"
                exc.close()
            if got >= f.size or attempt == TRIES:
                raise Failure(f"{f.path} is {got} bytes, listing says {f.size} ({reason}, try {attempt} of {TRIES})")
            say(f"hfget: {f.path}: {reason} at byte {got} of {f.size}; try {attempt + 1} of {TRIES} "
                f"resumes there in {RETRY_DELAY} s", error=True)
            for _ in range(RETRY_DELAY * 5):
                progress.stop.wait(0.2)
                progress.check()
    if length(work.path) != f.size:
        raise Failure(f"{f.path}: wrong size after download")
    if f.sha:
        progress.publish("verifying")
        got = digest(work.path, progress)
        if got != f.sha:
            work.path.unlink()
            raise Failure(f"{f.path} hashes to {got}, the listing claims {f.sha}")


def transfer(hub, prefix, cache, work):
    jobs = os.environ.get("HFGET_JOBS", "")
    count = max(1, min(16, int(jobs))) if re.fullmatch("[0-9]+", jobs) else 4
    with ThreadPoolExecutor(max_workers=count) as pool:
        running = {}
        try:
            for w in work:
                hub.progress.check()
                f = w.entry
                if w.action in ("keep", "joined"):
                    say(f"  = {f.path}" + (f" (joined into {w.why})" if w.action == "joined" else ""))
                    continue
                if w.action == "fresh":
                    say(f"  ~ {f.path} ({w.why}, fetching it whole)")
                elif w.action == "resume":
                    say(f"  + {f.path} (resuming at {w.offset} of {f.size})")
                else:
                    say(f"  > {f.path}")
                w.path.parent.mkdir(parents=True, exist_ok=True)
                local(cache.dest, f.path)
                cache.record("part", f)
                running[pool.submit(download, hub, prefix, w)] = f
            for future in as_completed(running):
                future.result()
                cache.record("done", running[future])
        except BaseException:
            # The executor waits until all owned writers have closed their files.
            hub.progress.stop.set()
            for future in running:
                future.cancel()
            raise


def join_split(cache, s, progress, keep):
    progress.check()
    progress.publish("verifying")
    want = {}
    with (cache.dest / s.sums.path).open(encoding="utf-8-sig") as sums:
        for line in sums:
            match = re.fullmatch(r"\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*", line)
            if match:
                leaf = re.split(r"[\\/]", match[2])[-1]
                want[leaf] = match[1].lower()
    out = local(cache.dest, s.path)
    if out.name not in want:
        raise Failure(f"{s.sums.path} has no line for {out.name}, so the join cannot be checked")
    say(f"hfget: joining the {len(s.parts)} parts of {s.path}, checking against {s.sums.path}")
    joined = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".joining", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            for f in s.parts:
                part = local(cache.dest, f.path)
                h = hashlib.sha256()
                with part.open("rb") as source:
                    while chunk := source.read(CHUNK):
                        progress.check()
                        h.update(chunk)
                        joined.update(chunk)
                        stream.write(chunk)
                if h.hexdigest() != want.get(part.name) or (f.sha and h.hexdigest() != f.sha):
                    raise Failure(f"{f.path} does not match its sha256 in {s.sums.path}; the parts are kept")
            stream.close()
            got = joined.hexdigest()
            if got != want[out.name] or length(tmp) != s.size:
                raise Failure(f"the joined {s.path} is sha256 {got}, and {s.sums.path} says {want[out.name]}; the parts are kept")
            progress.check()
            record = local(cache.dest, s.record)
            record.unlink(missing_ok=True)
            tmp.replace(out)
            atomic_text(record, f"sha256\t{got}\n" + "".join(f"{p.key}\t{p.path}\n" for p in s.parts))
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)
    say(f"hfget: verified the join {out} (sha256 {got}, as {s.sums.path} says)")
    if keep:
        say("hfget: the parts are kept (-KeepParts)")
    else:
        for part in s.parts:
            local(cache.dest, part.path).unlink()
        say(f"hfget: deleted the {len(s.parts)} parts after the verified join")


def fetch(opt, progress):
    names = model_store.repo_names(ROOT, opt.repo)
    if not all(valid_repo(name) for name in names):
        raise Failure("invalid repo-id in the alias map", 2)
    if names[0] != opt.repo:
        say(f"hfget: {opt.repo} was renamed {names[0]} on the hub (repo-aliases.json); fetching it as {names[0]}")
        opt.repo = names[0]
    progress.repo = opt.repo
    progress.check()
    progress.publish("preparing")
    hub = Hub(progress)
    if not opt.planjson:
        dest, old = destinations(opt, names)
    commit, listing = hub.listing(opt)
    files, splits, have_st = select(opt, listing)
    if opt.planjson:
        metadata = {"files": [{"path": f.path, "bytes": f.size} for f in files]}
        say("hfget-json: " + json.dumps(metadata, ensure_ascii=True, separators=(",", ":")))
        return
    cache = choose_cache(opt, dest, old, files, splits, progress)
    if opt.revieweddest and (not opt.dest or cache.dest != Path(os.path.abspath(opt.dest))):
        raise Failure("The download details changed. Review the files before confirming.")
    work = plan_fetch(opt, hub, commit, files, splits, have_st, cache)
    if opt.plan:
        say("hfget: -Plan: nothing was fetched or changed")
        return
    stale = [w for w in work if w.action == "fresh"]
    joins = [s for s in splits if s.parts[0].path not in cache.joined]
    for w in stale:
        ensure_replaceable(w.path, f"{w.entry.path} is to be fetched again ({w.why})")
    for s in joins:
        ensure_replaceable(cache.dest / s.path, f"{s.path} is to be joined again")
    progress.check()
    progress.started = time.monotonic()
    progress.publish("transferring")
    # No exit 3 beyond this point. Preserve a complete manifest until all
    # preflights have passed, and write its replacement only after every join.
    if joins or any(w.action not in ("keep", "joined") for w in work):
        cache.begin()
        for w in stale:
            progress.check()
            w.path.unlink()
        prefix = f"{hub.url}/{opt.repo}/resolve/{commit or opt.rev}/"
        transfer(hub, prefix, cache, work)
        for s in joins:
            join_split(cache, s, progress, opt.keepparts)
    progress.check()
    cache.finish(files)
    total = sum(f.size for f in files)
    say(f"hfget: complete -- {total / GIB:,.1f} GiB in {cache.dest}")
    if opt.only:
        say(f"hfget: verified {cache.dest / opt.only}")
    progress.publish("complete")


def main(argv: list[str]) -> int:
    progress = None
    try:
        opt = parse(argv)
        progress = Progress(opt)
        fetch(opt, progress)
        return 0
    except KeyboardInterrupt:
        code, message = 130, "download cancelled; re-run to resume"
    except Failure as exc:
        code, message = exc.code, str(exc)
    except (OSError, ValueError, http.client.HTTPException, RecursionError) as exc:
        # HTTP exceptions can include signed URLs and arbitrary server text.
        code, message = 1, type(exc).__name__
        if isinstance(exc, OSError) and exc.filename:
            message += f" while accessing {exc.filename}"
    if code == 130 and progress:
        progress.publish("cancelled")
    say(f"hfget: {message}", error=True)
    if code == 1:
        say("hfget: incomplete -- re-run to resume", error=True)
    return code
