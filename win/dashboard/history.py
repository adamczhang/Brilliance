"""Versioned projection records and a durable native cleanup journal."""

import json
import sqlite3
import sys
import time
import uuid
from contextlib import closing

from goose_sessions_store import Locator, SessionStores, valid_id
from user_data import checked_path, disk_lock, load_json, store_json


SCHEMA = 2


class History:
    days = 30
    limit = 50

    def __init__(self, folder):
        self.folder = folder / "threads"
        self.journal = self.folder / "cleanup"
        self.legacy = folder / "history.sqlite3"
        self.legacy_error = None
        self.recipe_sources = frozenset()
        self.stores = SessionStores(folder / "goose")

    def path(self, chat_id):
        self.validate(chat_id)
        return checked_path(self.folder, f"{chat_id}.json")

    def locked(self):
        return disk_lock(checked_path(self.folder))

    def record(self, path):
        if not path.is_file():
            return None
        value = load_json(path, {}, versions=(1, SCHEMA))
        if value.get("id") != path.stem or not isinstance(value.get("messages"), list):
            raise ValueError("Invalid saved chat.")
        if value["schema"] == 1:
            try:
                locator = Locator(value["id"], value.get("acp_session"))
            except ValueError:
                locator = None
            value = {**value, "schema": SCHEMA, "locator": locator.json() if locator else None,
                     "generation": 0, "provider": value.get("provider", "openai"),
                     "workspace_id": None if value.get("workspace") else value["id"], "effort": None}
            value.pop("acp_session", None)
        if type(value.get("generation")) is not int or value["generation"] < 0:
            raise ValueError("Invalid saved conversation generation.")
        if value.get("workspace_id") is not None and not valid_id(value["workspace_id"]):
            raise ValueError("Invalid saved workspace owner.")
        if value.get("locator") is not None and Locator.read(value["locator"]) is None:
            # The display remains readable. Cleanup must treat malformed
            # ownership as ambiguous until the record is repaired or removed.
            value = {**value, "locator": None, "locator_invalid": True}
        return value

    def migrate(self):
        # Keep the database as a backup. Incomplete imports are idempotent.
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
            store_json(path, {**record, "schema": 1})
        self.legacy.replace(self.legacy.with_name("history.sqlite3.schema-0.bak"))

    def files(self):
        return (path for path in self.folder.glob("*.json") if valid_id(path.stem))

    def references(self):
        """Call under locked(). Incomplete ownership information blocks collection."""
        rows = []
        for path in self.files():
            row = self.record(self.path(path.stem))
            if row:
                if row.get("locator_invalid"):
                    raise ValueError("A saved chat has an invalid native locator.")
                rows.append(row)
        return rows

    def cleanup_path(self, key):
        self.validate(key)
        return checked_path(self.journal, f"{key}.json")

    def cleanup_keys(self):
        return tuple(path.stem for path in checked_path(self.journal).glob("*.json") if valid_id(path.stem))

    def cleanup_work(self, key):
        path = self.cleanup_path(key)
        return load_json(path, {}) if path.is_file() else None

    def cleanup_write(self, key, work):
        path = self.cleanup_path(key)
        path.parent.mkdir(exist_ok=True)
        store_json(path, {**work, "schema": 1})

    def cleanup_finish(self, key):
        self.cleanup_path(key).unlink(missing_ok=True)

    def recover(self):
        self.migrate()
        for key in self.cleanup_keys():
            work = self.cleanup_work(key)
            if work.get("intent") == "delete":
                self.remove(work["chat_id"])
                self.cleanup_write(key, {**work, "intent": "collect"})
            elif work.get("intent") == "replace":
                current = self.record(self.path(work["record_id"]))
                if current and current.get("locator") == work["locator"]:
                    # The replacement never committed, so the old locator still owns the session.
                    self.cleanup_finish(key)
                else:
                    self.cleanup_write(key, {**work, "intent": "collect"})

    def prune(self, keep, *, summarize=None):
        # A source chat parked for a recipe still owns its live native session.
        parked = self.recipe_sources
        cutoff = time.time_ns() // 1_000_000 - self.days * 86_400_000
        sessions = []
        for path in self.files():
            try:
                item = self.record(self.path(path.stem))
                if item and type(item.get("updated")) is int:
                    summary = {key: item[key] for key in ("id", "title", "model", "updated")}
                    if summarize is not None:
                        summary.update(summarize(item))
                    sessions.append(summary)
            except (ValueError, OSError, KeyError):
                continue
        sessions.sort(key=lambda item: (-item["updated"], item["id"]))
        retained, expired = [], []
        slots = self.limit - sum(item["id"] in parked for item in sessions)
        for item in sessions:
            if item["id"] in parked:
                retained.append(item)
                continue
            available = slots > 0
            slots -= 1
            if item["id"] != keep and (item["updated"] < cutoff or not available):
                try:
                    self.delete_record(item["id"])
                except (OSError, ValueError):
                    retained.append(item)
                else:
                    expired.append(item["id"])
            else:
                retained.append(item)
        return retained, expired

    def list(self, keep=None, *, summarize=None):
        with self.locked():
            self.recover()
            return self.prune(keep, summarize=summarize)

    def read(self, chat_id, keep=None):
        path = self.path(chat_id)
        with self.locked():
            self.recover()
            _, expired = self.prune(keep)
            return self.record(path), expired

    def save(self, chat_id, model, workspace, locator, messages, *, expected_generation=None, commit=True,
             touch_time=True, title=None, **context):
        """Atomically publish the projection and locator. Later mutations use the CAS."""
        if isinstance(locator, str):
            locator = Locator(chat_id, locator)
        native = locator.json() if locator else None
        path = self.path(chat_id)
        with self.locked():
            self.recover()
            previous = self.record(path) or {}
            generation = previous.get("generation", 0)
            if expected_generation is not None and expected_generation != generation:
                raise ValueError("The conversation changed. Reopen it before trying again.")
            old = previous.get("locator")
            if old and old != native:
                key = uuid.uuid4().hex
                work = {"intent": "replace", "record_id": chat_id, "locator": old}
                self.cleanup_write(key, work)
            now = time.time_ns() // 1_000_000
            record = {
                "provider": "openai", "effort": None, "workspace_id": None if workspace else chat_id,
                **previous, **context, "schema": SCHEMA, "id": chat_id, "model": model,
                "workspace": workspace, "locator": native, "updated": now if touch_time else previous.get("updated", now),
                "generation": generation + int(commit),
                "created": previous.get("created", now),
                "title": title if title is not None else previous.get("title", self.default_title(messages)),
                "messages": messages,
            }
            record.pop("locator_invalid", None)
            store_json(path, record)
            return self.prune(chat_id)[1]

    @staticmethod
    def default_title(messages):
        first = next((message for message in messages if message["role"] == "user"), {})
        title = first.get("text") or ("Attachment" if first.get("attachments") else
                                     "Image attachment" if first.get("images") else "New chat")
        return next(iter(title.splitlines()), "New chat")[:100] or "New chat"

    def rename(self, chat_id, title, expected_generation):
        path = self.path(chat_id)
        with self.locked():
            self.recover()
            record = self.record(path)
            if not record or record["generation"] != expected_generation:
                raise ValueError("The conversation changed. Reopen it before trying again.")
            store_json(path, {**record, "title": title})

    def remove(self, chat_id):
        path = self.path(chat_id)
        path.unlink(missing_ok=True)
        path.with_name(f"{path.name}.schema-0.bak").unlink(missing_ok=True)

    def delete_record(self, chat_id):
        record = self.record(self.path(chat_id))
        if record is None:
            return
        with self.stores.bind(chat_id=chat_id):
            key = uuid.uuid4().hex
            work = {"intent": "delete", "chat_id": chat_id, "locator": record.get("locator"),
                    "workspace_id": record.get("workspace_id")}
            self.cleanup_write(key, work)
            self.remove(chat_id)

    def delete(self, chat_id):
        with self.locked():
            self.recover()
            self.delete_record(chat_id)

    @staticmethod
    def validate(chat_id):
        if not valid_id(chat_id):
            raise ValueError("Choose a saved chat.")
