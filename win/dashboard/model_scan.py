"""Find local Radiance containers without mapping or reading model weights."""

import ctypes
import os
import re
import stat
import threading
from contextlib import contextmanager
from pathlib import Path
from ctypes import wintypes

from user_data import disk_lock, load_json, store_json


RAD_MAGIC = b"RAD1"  # abi/rad_format.h, little endian
REPARSE = stat.FILE_ATTRIBUTE_REPARSE_POINT
SYSTEM_FOLDERS = {"windows", "programdata", "$recycle.bin", "system volume information",
                  "node_modules", ".git"}
APPDATA_CACHES = {"cache", "caches", "code cache", "gpucache", "inetcache", "temp", "tmp"}


@contextmanager
def background_io():
    if os.name != "nt":
        yield
        return
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetThreadPriority.argtypes = (wintypes.HANDLE, ctypes.c_int)
    thread = kernel.GetCurrentThread()
    # This mode lowers both CPU and I/O priority for the calling thread.
    if not kernel.SetThreadPriority(thread, 0x10000):
        raise OSError("Windows could not lower the model scan's priority.")
    try:
        yield
    finally:
        kernel.SetThreadPriority(thread, 0x20000)


def local_scan_path(raw):
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 1024:
        raise ValueError("Enter an absolute local folder, one per line.")
    path = Path(os.path.normpath(raw.strip()))
    if not path.is_absolute() or (os.name == "nt" and not re.fullmatch(r"[a-zA-Z]:", path.drive)):
        raise ValueError("Enter an absolute local folder, one per line.")
    return path


def ignored(path, exclusions):
    if any(path == root or root in path.parents for root in exclusions):
        return True
    folders = [part.casefold() for part in path.parts[1:]]
    if any(part in SYSTEM_FOLDERS or part.startswith("program files") for part in folders):
        return True
    if "appdata" in folders:
        return any(part in APPDATA_CACHES for part in folders[folders.index("appdata") + 1:])
    return False


def reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & REPARSE)


def fixed_drive(path):
    return os.name != "nt" or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 3


def safe_root(path, exclusions):
    if ignored(path, exclusions) or not fixed_drive(path):
        return False
    try:
        for ancestor in (*reversed(path.parents), path):
            info = ancestor.lstat()
            if reparse(info) or not stat.S_ISDIR(info.st_mode):
                return False
    except OSError:
        return False
    return True


def scan_roots(folders, exclusions):
    if not folders and os.name == "nt":
        drives = ctypes.windll.kernel32.GetLogicalDrives()
        folders = [Path(f"{chr(65 + i)}:\\") for i in range(26) if drives & (1 << i)]
    roots = []
    for folder in sorted(set(folders), key=lambda p: len(p.parts)):
        if any(root in folder.parents for root in roots):
            continue
        if safe_root(folder, exclusions):
            roots.append(folder)
    return roots


@contextmanager
def header_stream(path):
    if os.name != "nt":
        with open(path, "rb", buffering=0, opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as stream:
            yield stream, path.resolve(strict=True)
        return
    import msvcrt

    kernel = ctypes.windll.kernel32
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create("\\\\?\\" + str(path), 0x80000000, 7, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise OSError("Could not open model header.")
    try:
        final_name = kernel.GetFinalPathNameByHandleW
        final_name.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
        buffer = ctypes.create_unicode_buffer(32768)
        count = final_name(handle, buffer, len(buffer), 0)
        if not 0 < count < len(buffer) or not buffer.value.startswith("\\\\?\\"):
            raise OSError("Could not identify model path.")
        final = Path(buffer.value[4:])
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        handle = None  # Ownership moved to the file descriptor.
        with os.fdopen(fd, "rb", buffering=0) as stream:
            yield stream, final
    finally:
        if handle is not None:
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle(handle)


def inspect(path, info):
    if not stat.S_ISREG(info.st_mode) or info.st_size < len(RAD_MAGIC):
        return None
    try:
        with header_stream(path) as (stream, final):
            current = os.fstat(stream.fileno())
            if final != path or reparse(current) or not stat.S_ISREG(current.st_mode):
                return None
            if stream.read(len(RAD_MAGIC)) != RAD_MAGIC:
                return None
        return {"path": str(final), "name": final.name, "bytes": current.st_size}
    except OSError:
        return None


def walk(roots, exclusions, cancelled, progress):
    found = {}
    folders = 0
    pending = list(reversed(roots))
    while pending and not cancelled.is_set():
        folder = pending.pop()
        folders += 1
        progress(folder, folders, len(found))
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if cancelled.is_set():
                        break
                    path = Path(entry.path)
                    if ignored(path, exclusions):
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if reparse(info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif path.suffix.casefold() == ".rad" and (item := inspect(path, info)):
                        found[os.path.normcase(item["path"])] = item
        except OSError:
            continue
    return sorted(found.values(), key=lambda item: (item["name"].casefold(), item["path"].casefold()))


class ModelScan:
    def __init__(self, data):
        self.data = data
        self.file = data.folder / "local-models.json"
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.first_launch_checked = False
        self.status = {"phase": "idle", "folder": "", "folders": 0, "found": 0, "error": ""}

    def snapshot(self):
        with self.lock:
            return dict(self.status)

    def catalog(self):
        try:
            models = load_json(self.file, {"models": []})["models"]
            prefs = self.data.read()["preferences"]["model_scan"]
            exclude = [local_scan_path(path) for path in prefs.get("exclude", [])]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []
        current = []
        for item in models if isinstance(models, list) else ():
            try:
                path = local_scan_path(item["path"])
                if path.suffix.casefold() != ".rad" or not safe_root(path.parent, exclude):
                    continue
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and not reparse(info):
                    current.append({"path": str(path), "name": path.name, "bytes": info.st_size})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return current

    def configure(self, folders, exclusions):
        settings = {}
        for name, value in (("folders", folders), ("exclude", exclusions)):
            if not isinstance(value, list) or len(value) > 100:
                raise ValueError("Choose up to 100 scan folders or exclusions.")
            settings[name] = [str(local_scan_path(path)) for path in value]
        self.data.set_scan(settings)

    def start(self, first_launch=False, already_scanned=False):
        with self.lock:
            if first_launch:
                if already_scanned or self.first_launch_checked or os.name != "nt":
                    return
                self.first_launch_checked = True
            if self.status["phase"] == "scanning":
                return
            self.cancelled.clear()
            self.status = {"phase": "scanning", "folder": "", "folders": 0, "found": 0, "error": ""}
            threading.Thread(target=self.run, args=(first_launch,), name="local-model-scan", daemon=True).start()

    def run(self, first_launch):
        try:
            with background_io():
                if first_launch and not self.data.mark_first_scan():
                    with self.lock:
                        self.status.update(phase="idle")
                    return
                prefs = self.data.read()["preferences"]["model_scan"]
                exclude = [local_scan_path(path) for path in prefs.get("exclude", [])]
                folders = [local_scan_path(path) for path in prefs.get("folders", [])]
                roots = scan_roots(folders, exclude)
                if folders and not roots:
                    raise ValueError("No scan folder is available on a fixed local drive.")
                models = walk(roots, exclude, self.cancelled, self.progress)
                phase = "cancelled" if self.cancelled.is_set() else "complete"
                if phase == "complete":
                    with disk_lock(self.data.folder):
                        store_json(self.file, {"schema": 1, "models": models})
        except (OSError, ValueError, TypeError, AttributeError) as error:
            with self.lock:
                self.status.update(phase="error", folder="", error=str(error))
            return
        with self.lock:
            self.status.update(phase=phase, folder="", found=len(models))

    def progress(self, folder, folders, found):
        with self.lock:
            self.status.update(folder=str(folder), folders=folders, found=found)

    def cancel(self):
        self.cancelled.set()
