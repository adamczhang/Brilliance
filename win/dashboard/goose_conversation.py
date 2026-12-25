"""Sandbox fork and edit using Goose's exclusive native timestamp boundaries."""

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from attachments import MEDIA_REF, GooseError, prompt_attachments
from goose_acp import AcpRemoteError, PREFIX
from goose_composer import slash
from goose_history import saved_binding
from goose_media_store import copy_media, media_labels, native_refs, release_media, reuse_inputs, row_refs
from goose_sessions_store import Locator, StoreBusy, valid_id
from user_data import checked_path

TRUNCATE = PREFIX + "session/conversation/truncate"
EXPORT = PREFIX + "session/export"
FRAME_LIMIT = 48 * 1024 * 1024
EDIT_INTENT = "conversation-edit"
COPY_INTENT = "conversation-copy"
BUSY = "This Goose store is still closing or in use. Try again once it is ready."
STALE = "The conversation changed. Open a new preview before continuing."


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def native_rows(acp, locator):
    response = acp.request(EXPORT, {"sessionId": locator.session_id, "format": "json"}, 25)
    try:
        document = json.loads(response["data"])
        rows = document["conversation"] or []
        if (str(document["id"]) != locator.session_id or not isinstance(rows, list)
                or any(type(row["created"]) is not int or row["role"] not in ("user", "assistant")
                       or not isinstance(row["content"], list) for row in rows)
                or any(a["created"] > b["created"] for a, b in zip(rows, rows[1:]))):
            raise ValueError
        return rows
    except (KeyError, TypeError, ValueError) as error:
        raise GooseError("Goose returned a conversation that could not be verified.") from error


def require_rows(acp, locator, expected):
    if native_rows(acp, locator) != expected:
        raise GooseError("Goose did not retain the exact reviewed conversation.")


def inventory(stores, store_id):
    """Identify unacknowledged forks, including empty rows omitted by ACP session/list.

    Only session IDs are read from the pinned Goose store. ACP owns all changes.
    """
    db = checked_path(stores.store(store_id), "data", "sessions", "sessions.db")
    if not db.is_file():
        return set()
    for suffix in ("-wal", "-shm", "-journal"):
        checked_path(db.parent, db.name + suffix)
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
            connection.execute("PRAGMA trusted_schema=OFF")
            return {identifier for identifier, in connection.execute("SELECT id FROM sessions")}
    except sqlite3.Error as error:
        raise GooseError("Could not verify native session ownership. Reopen the chat and try again.") from error


def text_blocks(row):
    return [block["text"] for block in row["content"] if block.get("type") == "text"
            and isinstance(block.get("text"), str)]


def prompt_row(row):
    metadata = row.get("metadata", {})
    return (row["role"] == "user" and metadata.get("userVisible", True) and not metadata.get("steer")
            and not any(block.get("type") == "toolResponse" for block in row["content"]))


def selected_native(message, rows):
    anchor = message.get("anchor") or {}
    identifier = anchor.get("message_id")
    role = "user" if message["role"] == "user" else "assistant"
    if identifier:
        # Streamed chunks and their persisted response can carry the same
        # native ID with different creation seconds. The stored row supplies
        # the timestamp that Goose's exclusive boundary will actually use.
        matches = [i for i, row in enumerate(rows) if row.get("id") == identifier and row["role"] == role]
    elif role == "user":
        refs = set(media_labels([message]))
        text = message.get("text", "")
        # ACP may omit the live local echo's IDs. Only an unambiguous
        # match against persisted native content can make it actionable.
        matches = [i for i, row in enumerate(rows) if prompt_row(row) and row_refs(row) == refs
                   and ((text and text_blocks(row)[:1] == [text]) or
                        (not text and (refs or message.get("images") or message.get("attachments"))
                         and any(block.get("type") == "image" for block in row["content"])))
                   and sum(block.get("type") == "image" for block in row["content"])
                   == len(message.get("images", []))]
    else:
        matches = []
    return matches[0] if len(matches) == 1 else None


def compacted_floor(rows):
    """An older prefix with hidden context must keep Goose's replacement summary."""
    return max((i + 1 for i, row in enumerate(rows) if row.get("metadata", {}).get("compactionSummary")), default=0)


def boundary_at(rows, index):
    return index in (0, len(rows)) or rows[index - 1]["created"] < rows[index]["created"]


def retain_projection(record, rows, end, *, full=False):
    native = rows[:end]
    keys = {row["id"] for row in native if row.get("id")}
    if full:
        messages = deepcopy(record["messages"])
    else:
        messages = []
        following = {row.get("id"): i for i, row in enumerate(rows) if row.get("id")}
        display = record["messages"]
        # Keep transcript-only rows when their next verified anchor is in the
        # prefix. Trailing unbound text cannot prove that it preceded the cut.
        next_index = end
        for message in reversed(display):
            key = (message.get("anchor") or {}).get("message_id")
            if key in following:
                next_index = following[key]
                if next_index < end:
                    messages.append({**message, "anchor": {"message_id": key, "created": rows[next_index]["created"]}})
                continue
            elif not message.get("display_only"):
                located = selected_native(message, rows)
                if located is not None:
                    next_index = located
                    if located < end:
                        messages.append({**message, "anchor": {"message_id": rows[located].get("id"),
                                                               "created": rows[located]["created"]}})
                    continue
            if next_index < end:
                messages.append(message)
        messages = deepcopy(list(reversed(messages)))
    refs = native_refs(native)
    # Media is app-owned. Drop refs to excluded native rows even if a
    # transcript-only display line happened to precede the boundary.
    for message in messages:
        message["attachments"] = [item for item in message.get("attachments", [])
                                  if item.get("kind") not in ("audio", "video") or item.get("ref") in refs]
    display_ids = {message["id"] for message in messages}
    events = [event for event in record.get("events", []) if full or
              (event.get("kind") == "context_notice" and
               event.get("data", {}).get("after") in display_ids and
               set(event["data"].get("native_messages") or ()) <= keys)]
    projection = [row for row in record.get("native_rows", [])
                  if row.get("anchor", {}).get("message_id") in keys]
    return {"messages": messages, "events": events, "native_rows": projection}


@dataclass
class Plan:
    action: str
    rows: list
    index: int
    end: int
    message: dict
    projection: dict
    fingerprint: str
    adjusted: bool

    @property
    def cutoff(self):
        return self.rows[self.end]["created"] if self.end < len(self.rows) else None

    @property
    def kept(self):
        return self.rows[:self.end]


def make_plan(record, rows, body):
    action = body["action"]
    message = next((row for row in record["messages"] if row["id"] == body.get("message")), None)
    if not message or message.get("status") or message.get("partial") or message.get("context_retired"):
        raise GooseError("Choose a message from a completed native turn.")
    index = selected_native(message, rows)
    floor = compacted_floor(rows)
    if action == "edit":
        if (index is None or message["role"] != "user" or not prompt_row(rows[index])
                or not rows[index].get("id") or message.get("display_only")):
            raise GooseError("This prompt has no unambiguous native anchor. It cannot be edited in place.")
        end = index
        next_prompt = next((i for i in range(index + 1, len(rows)) if prompt_row(rows[i])), len(rows))
        if not any(row["role"] == "assistant" for row in rows[index + 1:next_prompt]):
            raise GooseError("Choose a prompt that received a completed reply.")
        if end < floor:
            raise GooseError("This prompt precedes Goose's current compaction summary. Choose a later prompt.")
        if not boundary_at(rows, end):
            raise GooseError("Goose gave this prompt and earlier rows the same timestamp. Choose another prompt.")
        adjusted = False
    else:
        if message["role"] != "goose":
            raise GooseError("Choose the reply from a completed turn to fork.")
        adjusted = index is None
        if index is None:
            position = record["messages"].index(message)
            neighbors = sorted(enumerate(record["messages"]), key=lambda pair: abs(pair[0] - position))
            index = next((i for _, row in neighbors if row["role"] == "goose" and not row.get("partial")
                          and not row.get("context_retired") and (i := selected_native(row, rows)) is not None), None)
            if index is None:
                raise GooseError("This reply has no verifiable native boundary. Choose another reply.")
        target = next((i for i in range(index + 1, len(rows)) if prompt_row(rows[i])), len(rows))
        choices = [i for i in range(1, len(rows) + 1) if i >= floor and boundary_at(rows, i)
                   and (i == len(rows) or prompt_row(rows[i]))
                   and any(row["role"] == "assistant" for row in rows[:i])]
        if not choices:
            raise GooseError("Goose has no supported completed-turn boundary for this reply.")
        end = min(choices, key=lambda i: (abs(i - target), i > target))
        adjusted |= end != target
    projection = retain_projection(record, rows, end)
    fingerprint = digest([action, record["id"], record["generation"], record["locator"], record.get("workspace"),
                          record.get("model"), record.get("provider"), record.get("effort"), body["message"], end, rows])
    return Plan(action, rows, index, end, message, projection, fingerprint, adjusted)


def preview(record, plan):
    def describe(message):
        return {"role": message["role"], "text": message.get("text", "")[:480],
                "attachments": [item.get("name", "Attachment") for item in
                                message.get("images", []) + message.get("attachments", [])][:4]}

    kept = plan.projection["messages"]
    kept_ids = {row["id"] for row in kept}
    suffix = [row for row in record["messages"] if row["id"] not in kept_ids]
    return {"fingerprint": plan.fingerprint, "adjusted": plan.adjusted,
            "retained": len(kept), "retained_native": plan.end,
            "context_notice": bool(compacted_floor(plan.kept)), "removed": len(suffix),
            "prefix": [describe(row) for row in kept[-8:]], "suffix": [describe(row) for row in suffix[:6]],
            "working_folder": record.get("working_folder") or record.get("workspace"),
            "text": plan.message.get("text", ""), "attachments": describe(plan.message)["attachments"]}


def put_record(chat, record, locator, projection, *, title=None, same=False, **extra):
    context = {field: record[field] for field in ("provider", "local", "effort", "mode", "workspace_id",
                                                 "working_folder", "imported", "providerSelection",
                                                 "private_form_tools") if field in record}
    chat.history.save(record["id"], record["model"], record.get("workspace"), locator, projection["messages"],
                      expected_generation=record["generation"] if same else 0, title=title,
                      needs_provider=False, events=projection["events"], native_rows=projection["native_rows"],
                      **context, **extra)
    return chat.history.record(chat.history.path(record["id"]))


class Conversation:
    def __init__(self, chat):
        self.chat = chat
        self.history = chat.history

    def write(self, key, work):
        with self.history.locked():
            self.history.cleanup_write(key, work)

    def finish(self, key):
        with self.history.locked():
            self.history.cleanup_finish(key)

    def jobs(self, intent, **where):
        with self.history.locked():
            return [(key, work) for key in self.history.cleanup_keys()
                    if (work := self.history.cleanup_work(key)) and work.get("intent") == intent
                    and all(work.get(field) == value for field, value in where.items())]

    def collect_copy(self, key, work):
        locator = Locator.read(work.get("locator"))
        store_id = work["store_id"]
        if locator and any(entry.get("checkpoint") == locator.json() for _, entry in self.jobs(EDIT_INTENT)):
            self.finish(key)
            return
        if not locator:
            new = inventory(self.chat.stores, store_id) - set(work["before"])
            with self.history.locked():
                published = {item.session_id for row in self.history.references()
                             if (item := Locator.read(row.get("locator"))) and item.store_id == store_id}
                # Other durable mutations may already own their checkpoint.
                for pending in self.history.cleanup_keys():
                    if pending == key:
                        continue
                    entry = self.history.cleanup_work(pending) or {}
                    for field in ("locator", "checkpoint"):
                        item = Locator.read(entry.get(field))
                        if item and item.store_id == store_id:
                            published.add(item.session_id)
            new -= published
            if len(new) > 1:
                raise GooseError("An interrupted Goose fork has more than one possible native copy.")
            if new:
                locator = Locator(store_id, new.pop())
        # The foundation collector handles published references and deletes
        # known abandoned sessions through ACP under their scoped leases.
        self.write(key, {"intent": "collect", "chat_id": work.get("chat_id"),
                         "workspace_id": work.get("workspace_id"), "locator": locator.json() if locator else None})

    def reconcile_copies(self, store_id):
        for key, work in self.jobs(COPY_INTENT, store_id=store_id):
            self.collect_copy(key, work)

    def copy(self, acp, record, source, expected, *, cutoff=None, target=None, on_verified=None):
        key = uuid.uuid4().hex
        work = {"intent": COPY_INTENT, "store_id": source.store_id,
                "before": sorted(inventory(self.chat.stores, source.store_id)),
                "chat_id": target, "workspace_id": record.get("workspace_id") if target else None}
        self.write(key, work)
        params = {"sessionId": source.session_id, "cwd": record["working_folder"], "mcpServers": []}
        if cutoff is not None:
            params["_meta"] = {"conversationBefore": cutoff}
        try:
            result = acp.request("session/fork", params, 30)
            locator = Locator(source.store_id, result.get("sessionId"))
            if locator.session_id in work["before"] or locator == source:
                raise GooseError("Goose did not create a separate native session.")
            work["locator"] = locator.json()
            self.write(key, work)
            acp.request("session/close", {"sessionId": locator.session_id}, 12)
            require_rows(acp, locator, expected)
            on_verified(locator)
        except (OSError, ValueError):
            # An unacknowledged handler may still be running. Resolve its
            # inventory after the scoped client has exited.
            if work.get("locator"):
                self.collect_copy(key, work)
            raise
        self.finish(key)
        return locator

    def publish_branch(self, record, identifier, locator, projection, rows, label):
        copy_media(self.chat.stores, record["id"], identifier, projection["messages"], native_refs(rows))
        return put_record(self.chat, {**record, "id": identifier}, locator, projection,
                          title=f"{label} · {record['title']}"[:100], fork_source=record["id"])

    def source(self, record, body):
        if record.get("needs_provider"):
            raise GooseError("Choose and confirm a provider and model by resuming this imported chat first.")
        locator = Locator.read(record.get("locator"))
        if not locator:
            raise GooseError("This chat has no native conversation to fork or edit.")
        if record["generation"] != body.get("generation"):
            raise GooseError(STALE)
        workspace_id = record.get("workspace_id")
        workspace = (self.chat.stores.chat_root(workspace_id, "workspace") if workspace_id
                     else Path(record.get("workspace") or ""))
        if not workspace.is_absolute() or not workspace.is_dir():
            raise GooseError("This conversation's working folder is unavailable.")
        return {**record, "working_folder": str(workspace)}, locator

    def request(self, body, *, commit):
        chat_id = body.get("session")
        if (not valid_id(chat_id) or body.get("action") not in ("fork", "edit", "retry")
                or type(body.get("generation")) is not int):
            raise GooseError("Choose a saved conversation and a completed turn.")
        with self.chat.lock:
            active = self.chat.current
        try:
            if active and active.id == chat_id:
                if active.generation != body["generation"]:
                    raise GooseError(STALE)
                return self.chat.idle(lambda session: self.active(session, body, commit),
                                      chat_id=chat_id, expected_generation=body["generation"])
            initial = self.chat.saved(chat_id)
            self.source(initial, body)  # Check imported consent before opening any client.
            if body["action"] != "fork":
                raise GooseError("Open this chat in Sandbox to edit a prompt.")
            with saved_binding(self.chat, chat_id) as (record, _):
                record, locator = self.source(record, body)
                with self.chat.stores.bind(workspace_id=record.get("workspace_id")):
                    # A detached fork opens saved extensions before the new chat
                    # can run its own path migration. The source store is leased.
                    self.chat.settings.extensions.migrate_session(
                        self.chat.stores.store(locator.store_id), locator.session_id)
                    with self.chat.store_client(locator.store_id, max_frame=FRAME_LIMIT,
                                                branch_local=record.get("local", True)) as acp:
                        return self.perform(acp, record, locator, body, commit)
        except StoreBusy as error:
            raise GooseError(BUSY) from error
        finally:
            with self.chat.lock:
                self.chat.expire()

    def active(self, session, body, commit):
        with self.chat.lock:
            record, locator = self.source(self.chat.saved(session.id), body)
            session.conversation_done.clear()
        try:
            with self.chat.store_client(locator.store_id, max_frame=FRAME_LIMIT,
                                        branch_local=record.get("local", True)) as acp:
                return self.perform(acp, record, locator, body, commit, session)
        finally:
            session.conversation_done.set()

    def perform(self, acp, record, locator, body, commit, session=None):
        self.reconcile_copies(locator.store_id)
        if self.jobs(EDIT_INTENT, source=record["id"]):
            raise GooseError("A prior edit needs recovery. Reopen this chat before trying again.")
        rows = native_rows(acp, locator)
        if body["action"] == "retry":
            return self.retry(acp, session, record, locator, rows, body, commit)
        plan = make_plan(record, rows, body)
        if not commit:
            return preview(record, plan)
        if body.get("fingerprint") != plan.fingerprint:
            raise GooseError(STALE)
        if plan.action == "fork":
            identifier = uuid.uuid4().hex
            with self.chat.stores.bind(chat_id=identifier):
                branch = self.copy(acp, record, locator, plan.kept, cutoff=plan.cutoff, target=identifier,
                                   on_verified=lambda new: self.publish_branch(record, identifier, new,
                                                                               plan.projection, plan.kept, "Fork"))
            return {"id": identifier, "source": record["id"]}
        files, draft = self.replacement(session, body, record, plan.rows[plan.index], plan.message)
        recovery = uuid.uuid4().hex
        with self.chat.stores.bind(chat_id=recovery):
            original = retain_projection(record, rows, len(rows), full=True)
            self.copy(acp, record, locator, rows, target=recovery,
                      on_verified=lambda new: self.publish_branch(record, recovery, new, original, rows, "Before edit"))
        draft.update(recovery=recovery, message=plan.message["id"])
        return self.edit(acp, session, record, locator, rows, plan.kept, plan.projection, draft, files,
                         cutoff=plan.cutoff)

    def replacement(self, session, body, record, row, message):
        text = body.get("text")
        keep = body.get("keepAttachments")
        if not isinstance(text, str) or len(text) > 64_000 or type(keep) is not bool:
            raise GooseError("Keep the replacement prompt to 64,000 characters or less.")
        if session.engine_unavailable or session.model_blocked:
            raise GooseError("Choose and apply a ready model before replacing this prompt.")
        if session.tool_permission_error:
            raise GooseError(next(iter(session.tool_permission_error.values())))
        files = reuse_inputs(self.chat.stores, record["id"], row, message) if keep else []
        files = prompt_attachments(files, session.attachment_types())
        text = session.cleaned(text.strip(), 64_000)
        if not text and not files:
            raise GooseError("Enter a replacement prompt or retain its attachments.")
        name, _ = slash(text)
        if name and self.chat.composer.list_commands(session).get(name, {}).get("kind") in ("recipe", "builtin"):
            raise GooseError("Use the Sandbox composer to review a recipe or run a Goose command.")
        return files, {"text": text, "keep_attachments": keep,
                       "attachments": [item.get("name", "Attachment")
                                       for item in message.get("images", []) + message.get("attachments", [])]}

    def retry(self, acp, session, record, locator, rows, body, commit):
        draft = record.get("edit_draft")
        if not draft or draft.get("generation") != record["generation"]:
            raise GooseError("This replacement draft no longer matches the open conversation.")
        if not commit:
            return draft
        recovery = self.chat.saved(draft["recovery"])
        original_locator = Locator.read(recovery.get("locator"))
        if not original_locator or original_locator.store_id != locator.store_id:
            raise GooseError("The original recovery copy is unavailable.")
        original = native_rows(acp, original_locator)
        message = next((row for row in recovery["messages"] if row["id"] == draft["message"]), None)
        index = selected_native(message, original) if message else None
        if index is None:
            raise GooseError("The original prompt is unavailable in the recovery copy.")
        files, replacement = self.replacement(session, body, recovery, original[index], message)
        projection = {field: record.get(field, []) for field in ("messages", "events", "native_rows")}
        return self.edit(acp, session, record, locator, rows, rows, projection, {**draft, **replacement}, files)

    def edit(self, acp, session, record, locator, rows, prefix, projection, draft, files, *, cutoff=None):
        # Keep a native checkpoint of the *confirmed prefix*. A provider may
        # persist the replacement before reporting failure. The checkpoint
        # lets us recover without reissuing a truncate or prompt.
        write_generation = record["generation"] + 1
        draft["generation"] = write_generation
        key = uuid.uuid4().hex
        work = {"intent": EDIT_INTENT, "source": record["id"], "locator": locator.json(),
                "generation": record["generation"], "prefix_generation": write_generation,
                "original_digest": digest(rows), "prefix_digest": digest(prefix),
                "projection": projection, "draft": draft,
                "release": sorted(set(media_labels(record["messages"])) - native_refs(prefix))}
        boundary = rows[len(prefix)]["created"] if prefix and len(prefix) < len(rows) else None

        def save_checkpoint(checkpoint):
            if not prefix and rows:
                # Goose's tagged fork can create an empty copy, but an
                # acknowledged full copy lets us journal its ID first.
                acp.request(TRUNCATE, {"sessionId": checkpoint.session_id, "truncateFrom": rows[0]["created"]}, 20)
                require_rows(acp, checkpoint, prefix)
            self.write(key, {**work, "checkpoint": checkpoint.json()})

        self.copy(acp, record, locator, prefix if boundary is not None else rows, cutoff=boundary,
                  on_verified=save_checkpoint)
        try:
            if cutoff is not None:
                acp.request(TRUNCATE, {"sessionId": locator.session_id, "truncateFrom": cutoff}, 20)
            require_rows(acp, locator, prefix)
            saved = put_record(self.chat, record, locator, projection, same=True, edit_draft=draft)
            release_media(self.chat.stores, record["id"], work["release"])
            self.reload(session, saved)
            with self.chat.lock:
                if self.chat.current is not session or session.state != "ready":
                    raise GooseError("The edit was saved. Reopen the chat to retry the replacement.")
                # The caller owns the idle operation through begin(), while
                # the ordinary prompt worker owns the replacement thereafter.
                session.replacement = key
                self.chat.composer.pause(session, "The conversation was edited. Review the queue before sending.")
                session.prompt(draft["text"], files, conversation_edit=True)
            return {"id": record["id"], "recovery": draft["recovery"], "submitted": True}
        except (OSError, ValueError) as error:
            with self.chat.lock:
                session.replacement = None
                if self.chat.current is session:
                    session.state = "failed"
                    session.failure = "setup"
                    session.error = "Reopen this chat to verify the edit and recover your draft."
                    self.chat.touch()
            raise GooseError("The replacement could not start. Reopen this chat to verify the edit and its recovery copy.") from error

    def discard(self, body):
        if not valid_id(body.get("session")) or type(body.get("generation")) is not int:
            raise GooseError("Choose an open replacement draft.")
        def apply(session):
            record = self.chat.saved(session.id)
            if not session.edit_draft:
                return {"ok": True}
            projection = {field: record.get(field, []) for field in ("messages", "events", "native_rows")}
            saved = put_record(self.chat, record, session.locator, projection, same=True, edit_draft=None)
            with self.chat.lock:
                session.adopt_conversation(saved)
                self.chat.touch()
            return {"ok": True}

        return self.chat.idle(apply, chat_id=body.get("session"), expected_generation=body.get("generation"))

    def cleanup_edit(self, key, work):
        self.write(key, {"intent": "collect", "locator": work["checkpoint"]})

    def recover(self, record, locator):
        """Run before opening a saved native binding, under its existing leases."""
        self.reconcile_copies(locator.store_id)
        for key, work in self.jobs(EDIT_INTENT, source=record["id"]):
            checkpoint = Locator.read(work["checkpoint"])
            if record["generation"] > work["prefix_generation"] and not record.get("edit_draft"):
                self.cleanup_edit(key, work)
                continue
            source = Locator.read(work["locator"])
            with self.chat.store_client(source.store_id, max_frame=FRAME_LIMIT) as acp:
                try:
                    actual = digest(native_rows(acp, source))
                except AcpRemoteError as error:
                    if not error.missing_session:
                        raise
                    actual = None
                if (record["generation"] == work["generation"] and actual == work["original_digest"]
                        and work["original_digest"] != work["prefix_digest"]):
                    self.cleanup_edit(key, work)
                    continue
                selected = source if actual == work["prefix_digest"] else checkpoint
                if selected == checkpoint and digest(native_rows(acp, checkpoint)) != work["prefix_digest"]:
                    raise GooseError("Could not verify the edit checkpoint. Open the recovery copy from History.")
            draft = {**work["draft"], "generation": record["generation"] + 1}
            abandoned = set(media_labels(record["messages"])) - media_labels(work["projection"]["messages"]).keys()
            # Record release work before replacing the only projection that
            # can identify the abandoned sidecars.
            work["release"] = sorted(abandoned | set(work["release"]))
            self.write(key, work)
            record = put_record(self.chat, record, selected, work["projection"], same=True, edit_draft=draft)
            release_media(self.chat.stores, record["id"], work["release"])
            self.cleanup_edit(key, work)
        return record

    def collect_abandoned(self):
        for key, work in self.jobs(COPY_INTENT) + self.jobs(EDIT_INTENT):
            locator = Locator.read(work.get("locator"))
            # Leave incomplete journal entries intact. Never infer ownership
            # from a corrupt locator or a missing pre-fork inventory.
            if work["intent"] == COPY_INTENT:
                store_id = work.get("store_id")
                before = work.get("before")
                if (not valid_id(store_id) or (locator and locator.store_id != store_id)
                        or (work.get("locator") is not None and not locator)
                        or not isinstance(before, list) or not all(isinstance(s, str) for s in before)):
                    continue
            else:
                checkpoint = Locator.read(work.get("checkpoint"))
                if (not locator or not valid_id(work.get("source")) or not checkpoint
                        or checkpoint.store_id != locator.store_id):
                    continue
                store_id = locator.store_id
            try:
                with self.chat.stores.bind(store_id=store_id):
                    if work["intent"] == COPY_INTENT:
                        self.collect_copy(key, work)
                    elif not self.history.path(work["source"]).is_file():
                        self.cleanup_edit(key, work)
            except (OSError, ValueError):
                continue

    def complete(self, key):
        with self.history.locked():
            work = self.history.cleanup_work(key)
        if work:
            self.cleanup_edit(key, work)

    def failed(self, session, error):
        # Called by the prompt worker while the active binding still owns
        # the store. Close the connection before inspecting the native rows.
        acp, session.acp = session.acp, None
        session.opening.clear()
        session.state = "starting"
        self.chat.worker(self.recover_failed, session, acp, error)
        self.chat.touch()

    def recover_failed(self, session, acp, error):
        try:
            acp.close(session.session_id)
            with self.chat.lock:
                if self.chat.current is not session:
                    return
            record = self.recover(self.chat.saved(session.id), session.locator)
            self.reload(session, record, close=False)
            with self.chat.lock:
                if self.chat.current is session and session.state == "ready":
                    session.error = error or "The replacement was interrupted. Your draft and recovery copy are available."
                    self.chat.touch()
        except (OSError, ValueError) as failure:
            with self.chat.lock:
                if self.chat.current is session:
                    session.state = "failed"
                    session.failure = "setup"
                    session.error = session.cleaned(str(failure), 500)
                    self.chat.touch()
        finally:
            session.opening.set()

    def reload(self, session, record, *, close=True):
        with self.chat.lock:
            acp, native_id = session.acp, session.session_id
            session.acp = None
            session.state = "starting"
            session.opening.clear()
            session.adopt_conversation(record)
            self.chat.touch()
        try:
            if close and acp:
                acp.close(native_id)
            session.open()
        finally:
            session.opening.set()


def register(app):
    conversation = app.chat.conversation

    def dispatch(body, *, commit):
        with app.lock:
            if app.closing:
                raise GooseError("Brilliance Desktop is closing.")
        return conversation.request(body, commit=commit)

    for asset in ("goose_conversation.js", "goose_conversation.css"):
        app.register_feature_asset(asset)
    app.register_feature_route("POST", "/api/goose/conversation/preview",
                               lambda _query, body: dispatch(body, commit=False))
    app.register_feature_route("POST", "/api/goose/conversation/commit",
                               lambda _query, body: dispatch(body, commit=True))
    app.register_feature_route("POST", "/api/goose/conversation/discard",
                               lambda _query, body: conversation.discard(body))
