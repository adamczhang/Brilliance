"""Local chat threads, with one atomically written file per saved conversation."""

import json
import re
import sqlite3
import sys
import time
from contextlib import closing

from user_data import disk_lock, load_json, store_json


class History:
    days = 30
    limit = 50

    def __init__(self, folder):
        self.folder = folder / "threads"
        self.legacy = folder / "history.sqlite3"
        self.legacy_error = None

    def path(self, chat_id):
        self.validate(chat_id)
        return self.folder / f"{chat_id}.json"

    def migrate(self):
        # Earlier Dashboard development builds used SQLite. Keep the database as a backup.
        if not self.legacy.is_file():
            return
        try:
            with closing(sqlite3.connect(self.legacy.as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = [dict(row) for row in db.execute("SELECT * FROM chats")]
        except sqlite3.DatabaseError as error:
            if self.legacy_error != str(error):
                print(f"Could not import {self.legacy.name}: {error}. The original is preserved.", file=sys.stderr)
                self.legacy_error = str(error)
            return
        for record in rows:
            try:
                path = self.path(record["id"])
                if path.exists():
                    continue
                record["messages"] = json.loads(record["messages"])
            except (ValueError, KeyError, TypeError):
                continue
            store_json(path, {"schema": 1, **record})
        self.legacy.replace(self.legacy.with_name("history.sqlite3.schema-0.bak"))

    def prune(self, keep):
        self.migrate()
        cutoff = time.time_ns() // 1_000_000 - self.days * 86_400_000
        sessions = []
        for path in self.folder.glob("*.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            try:
                item = load_json(path, {})
                if type(item.get("updated")) is int:
                    sessions.append({"id": path.stem, **{key: item[key] for key in ("title", "model", "updated")}})
            except (ValueError, OSError, KeyError):
                # Preserve an unreadable or newer thread so a future app can recover it.
                continue
        sessions.sort(key=lambda item: (-item["updated"], item["id"]))
        retained, expired = [], []
        for index, item in enumerate(sessions):
            if item["id"] != keep and (item["updated"] < cutoff or index >= self.limit):
                self.remove(item["id"])
                expired.append(item["id"])
            else:
                retained.append(item)
        return retained, expired

    def list(self, keep=None):
        with disk_lock(self.folder):
            return self.prune(keep)

    def read(self, chat_id, keep=None):
        path = self.path(chat_id)
        with disk_lock(self.folder):
            _, expired = self.prune(keep)
            return (load_json(path, {}) if path.is_file() else None), expired

    def save(self, chat_id, model, workspace, acp_session, messages, **context):
        first = next((message for message in messages if message["role"] == "user"), {})
        title = first.get("text") or ("Attachment" if first.get("attachments") else
                                      "Image attachment" if first.get("images") else "New chat")
        path = self.path(chat_id)
        with disk_lock(self.folder):
            self.migrate()
            previous = load_json(path, {})
            now = time.time_ns() // 1_000_000
            store_json(path, {**previous, **context, "schema": 1, "id": chat_id, "model": model,
                              "workspace": workspace, "acp_session": acp_session, "updated": now,
                              "created": previous.get("created", now),
                              "title": previous.get("title", title.splitlines()[0][:100]), "messages": messages})
            return self.prune(chat_id)[1]

    def remove(self, chat_id):
        path = self.path(chat_id)
        path.unlink(missing_ok=True)
        path.with_name(f"{path.name}.schema-0.bak").unlink(missing_ok=True)

    def delete(self, chat_id):
        with disk_lock(self.folder):
            self.migrate()
            self.remove(chat_id)

    @staticmethod
    def validate(chat_id):
        if not isinstance(chat_id, str) or not re.fullmatch(r"[0-9a-f]{32}", chat_id):
            raise ValueError("Choose a saved chat.")
