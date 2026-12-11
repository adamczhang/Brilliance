"""Versioned local Dashboard data, written by atomic replacement."""

import json
import os
import stat
import sys
import tempfile
import threading
from contextlib import contextmanager


class UnsupportedSchema(ValueError):
    """A newer app owns this data. Leave the file intact."""


def checked_path(root, *parts):
    """Check every existing component, including the configured root."""
    root = root.absolute()
    path = root.joinpath(*parts)
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError("Private Goose data contains a linked path.")
    for item in (path, *path.parents):
        try:
            attrs = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, "st_file_attributes", 0) & 0x400:
            raise ValueError("Private Goose data contains a reparse point.")
    return path


@contextmanager
def disk_lock(folder):
    """Serialize read-modify-write across desktop and browser companions."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield


def atomic_bytes(path, data):
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def store_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))


def load_json(path, default, *, versions=(1,)):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {"schema": 1, **default}
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, dict) or type(data.get("schema", 0)) is not int:
        raise ValueError(f"{path.name} has an invalid data format.")
    schema = data.get("schema", 0)
    if schema == 0:
        backup = path.with_name(f"{path.name}.schema-0.bak")
        if not backup.exists():
            atomic_bytes(backup, raw)
        data = {**default, **data, "schema": 1}
        store_json(path, data)
    elif schema not in versions:
        raise UnsupportedSchema(f"{path.name} uses an unsupported data schema ({schema}).")
    return data


class UserData:
    defaults = {
        "preferences": {"view": "chat", "welcome_hidden": False, "theme": "dark", "model_scan": {}},
        "models": {"selected": None, "recent": []},
        "workspaces": {"selected": "", "recent": []},
    }

    def __init__(self, folder):
        self.folder = folder
        # The newest navigation sequence seen from each open Dashboard page.
        self.view_lock = threading.Lock()
        self.view_sequences = {}

    def load(self, name):
        path = self.folder / f"{name}.json"
        defaults = self.defaults[name]
        try:
            data = load_json(path, defaults)
            if "recent" in defaults and not isinstance(data.get("recent"), list):
                raise ValueError("Invalid recent selections.")
            return {**defaults, **data}
        except UnsupportedSchema:
            raise
        except ValueError:
            # Only reset UI preferences and recent selections. Preserve the exact
            # damaged file, including on a second recovery in the same install.
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                             suffix=".corrupt.bak", delete=False) as backup:
                backup.write(path.read_bytes())
            data = {"schema": 1, **defaults}
            store_json(path, data)
            print(f"Recovered {path.name}. Original saved to {backup.name}", file=sys.stderr)
            return data

    def read(self):
        with disk_lock(self.folder):
            content = {name: self.load(name) for name in self.defaults}
            for name, value in content.items():
                path = self.folder / f"{name}.json"
                if not path.exists():
                    store_json(path, value)
            return content

    def set_welcome_hidden(self, hidden):
        if type(hidden) is not bool:
            raise ValueError("Choose whether to hide the welcome screen.")
        with disk_lock(self.folder):
            prefs = self.load("preferences")
            prefs["welcome_hidden"] = hidden
            store_json(self.folder / "preferences.json", prefs)

    def set_scan(self, settings):
        with disk_lock(self.folder):
            prefs = self.load("preferences")
            prefs["model_scan"] = settings
            store_json(self.folder / "preferences.json", prefs)

    def theme(self, value):
        if value not in ("system", "dark", "light"):
            raise ValueError("Choose System, Dark or Light.")
        with disk_lock(self.folder):
            prefs = self.load("preferences")
            prefs["theme"] = value
            store_json(self.folder / "preferences.json", prefs)

    def view(self, page, client=None, sequence=None):
        """Remember the last page. Returns whether preferences.json was rewritten.

        A page sends its own client token and an increasing sequence. Requests can reach the
        companion's threads out of order, so a lower sequence than one already applied is stale
        and ignored. Choosing the page that is already saved writes nothing.
        """
        if page not in ("chat", "models", "monitor", "running-model", "updates", "benchmarks", "recipes"):
            raise ValueError("Choose a Dashboard page.")
        if (client is None) != (sequence is None) or client is not None and (
                not isinstance(client, str) or not 1 <= len(client) <= 64 or not client.isalnum()
                or type(sequence) is not int or sequence < 0):
            raise ValueError("Choose a Dashboard page.")
        with self.view_lock:
            if client is not None:
                if sequence <= self.view_sequences.get(client, -1):
                    return False
                self.view_sequences.pop(client, None)
                self.view_sequences[client] = sequence
                while len(self.view_sequences) > 64:
                    self.view_sequences.pop(next(iter(self.view_sequences)))
            with disk_lock(self.folder):
                prefs = self.load("preferences")
                if prefs.get("view") == page:
                    return False
                prefs["view"] = page
                store_json(self.folder / "preferences.json", prefs)
                return True

    def remember(self, name, choice):
        with disk_lock(self.folder):
            value = self.load(name)
            recent = [item for item in value["recent"] if item != choice]
            value["selected"] = choice
            value["recent"] = ([choice, *recent] if choice else recent)[:10]
            store_json(self.folder / f"{name}.json", value)
