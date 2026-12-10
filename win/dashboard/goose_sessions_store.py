"""Ownership of per-chat Goose roots and restartable History cleanup."""

import os
import re
import shutil
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from attachments import GooseError
from goose_acp import AcpRemoteError
from user_data import checked_path


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


@dataclass(frozen=True)
class Locator:
    store_id: str
    session_id: str

    def __post_init__(self):
        if (not valid_id(self.store_id) or not isinstance(self.session_id, str)
                or not 0 < len(self.session_id) <= 512 or not self.session_id.isprintable()):
            raise ValueError("Invalid native Goose session locator.")

    @classmethod
    def read(cls, value):
        if isinstance(value, dict):
            try:
                return cls(value.get("store_id"), value.get("session_id"))
            except ValueError:
                pass
        return None

    def json(self):
        return {"store_id": self.store_id, "session_id": self.session_id}


def remove_tree(path):
    if not path.exists():
        return
    # Inspect descendants without following links, including Windows junctions.
    def inspect(directory):
        with os.scandir(directory) as entries:
            for entry in entries:
                attrs = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, "st_file_attributes", 0) & 0x400:
                    raise ValueError("Private Goose data contains a reparse point.")
                if stat.S_ISDIR(attrs.st_mode):
                    inspect(entry.path)

    inspect(path)
    shutil.rmtree(path)


class StoreBusy(GooseError):
    pass


@contextmanager
def owner_lock(path):
    """A process-wide lease released by the OS on exit or crash."""
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise StoreBusy("Another Goose connection owns this private data. Retry after it closes.") from error
        yield


class SessionStores:
    def __init__(self, root):
        self.root = root

    def chat_root(self, identifier, *parts):
        if not valid_id(identifier):
            raise ValueError("Invalid private Goose data owner.")
        return checked_path(self.root, identifier, *parts)

    def store(self, store_id):
        return self.chat_root(store_id, "acp")

    @contextmanager
    def bind(self, *, chat_id=None, store_id=None, workspace_id=None):
        leases = checked_path(self.root, "owners")
        leases.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            for kind, identifier in (("chat", chat_id), ("store", store_id), ("workspace", workspace_id)):
                if identifier is not None:
                    if not valid_id(identifier):
                        raise ValueError("Invalid private Goose data owner.")
                    stack.enter_context(owner_lock(checked_path(leases, f"{kind}-{identifier}.lock")))
            yield

    def collect(self, history, delete_native):
        """Finish queued deletions. A native failure keeps the work durable."""
        with history.locked():
            history.recover()
            keys = history.cleanup_keys()
        for key in keys:
            try:
                with history.locked():
                    work = history.cleanup_work(key)
                    if not work:
                        continue
                locator = Locator.read(work.get("locator"))
                chat_id, workspace_id = work.get("chat_id"), work.get("workspace_id")
                store_id = locator.store_id if locator else chat_id
                legacy_store = chat_id if chat_id != store_id else None
                with self.bind(chat_id=chat_id, store_id=store_id, workspace_id=workspace_id), \
                     self.bind(store_id=legacy_store):
                    with history.locked():
                        work = history.cleanup_work(key)
                        if not work or work.get("intent") != "collect":
                            continue
                        records = history.references()
                        self.collect_owned(chat_id, workspace_id, records)
                        in_use = any(Locator.read(row.get("locator")) == locator for row in records)
                    if locator and not work.get("native_done"):
                        if not in_use and self.store(locator.store_id).is_dir():
                            try:
                                delete_native(locator)
                            except AcpRemoteError as error:
                                if not error.missing_session:
                                    raise
                        with history.locked():
                            history.cleanup_write(key, {**work, "native_done": True})
                    with history.locked():
                        records = history.references()
                        for candidate in (store_id, legacy_store):
                            if candidate:
                                self.collect_store(candidate, records)
                        history.cleanup_finish(key)
            except (OSError, ValueError):
                # An active owner, inaccessible root or failed RPC is retried
                # on reopen or when the current binding releases its lease.
                continue

    def collect_owned(self, chat_id, workspace_id, records):
        if chat_id and all(row["id"] != chat_id for row in records):
            remove_tree(self.chat_root(chat_id, "attachments"))
            remove_tree(self.chat_root(chat_id, "acp", "attachments"))
        if workspace_id and all(row.get("workspace_id") != workspace_id for row in records):
            remove_tree(self.chat_root(workspace_id, "workspace"))

    def collect_store(self, store_id, records):
        for row in records:
            locator = Locator.read(row.get("locator"))
            if locator and locator.store_id == store_id:
                return
        legacy_media = any(row["id"] == store_id for row in records)
        path = self.store(store_id)
        if legacy_media and checked_path(path, "attachments").is_dir():
            # The legacy sidecars belong to the chat, even after a rebind.
            return
        remove_tree(path)
