"""Search and rename Brilliance-owned Sandbox conversations."""

import re
from contextlib import contextmanager
from itertools import islice

from goose_acp import PREFIX
from goose_events import obj
from goose_sessions_store import Locator
from history import History

BASE = "/api/goose/history"
PAGE_SIZE = 40
TITLE_LIMIT = 100


def title_value(value):
    if (not isinstance(value, str) or not value.strip() or len(value.strip()) > TITLE_LIMIT
            or any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in value)):
        raise ValueError(f"Enter a title of 1 to {TITLE_LIMIT} characters on one line.")
    return value.strip()


def query_value(value):
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("Keep the search to 200 characters or less.")
    value = value.strip()
    return re.compile(re.escape(value), re.IGNORECASE) if value else None


def page(messages, *, start=None, anchor=None):
    if anchor is not None:
        start = next((max(0, index - PAGE_SIZE // 2) for index, row in enumerate(messages)
                      if row["id"] == anchor), None)
        if start is None:
            raise ValueError("This message is no longer available.")
    if start is None:
        start = max(0, len(messages) - PAGE_SIZE)
    start = min(start, max(0, len(messages) - 1))
    end = min(len(messages), start + PAGE_SIZE)
    return {"messages": messages[start:end], "start": start, "total": len(messages),
            "earlier": max(0, start - PAGE_SIZE) if start else None,
            "later": end if end < len(messages) else None}


def message_matches(messages, pattern):
    if pattern:
        for index, row in enumerate(messages):
            if row.get("role") in ("user", "goose"):
                match = pattern.search(row.get("text", ""))
                if match:
                    yield index, match


def snippet(match):
    start, end = max(0, match.start() - 44), min(len(match.string), match.end() + 72)
    return ("…" if start else "") + " ".join(match.string[start:end].split()) + (
        "…" if end < len(match.string) else "")


@contextmanager
def saved_binding(chat, chat_id):
    """Lease a detached saved record. Active native operations use GooseChat.idle."""
    initial = chat.saved(chat_id)
    locator = Locator.read(initial.get("locator"))
    with chat.stores.bind(chat_id=chat_id, store_id=locator.store_id if locator else None):
        current = chat.saved(chat_id)
        if (current["generation"] != initial["generation"]
                or current.get("locator") != initial.get("locator")):
            raise ValueError("The conversation changed. Reopen it before trying again.")
        yield current, locator


def rename_native(acp, locator, title):
    params = {"sessionId": locator.session_id}
    acp.request(PREFIX + "session/rename", {**params, "title": title}, 12)
    result = acp.request(PREFIX + "session/info", params, 12)
    if obj(result.get("session")).get("title") != title:
        raise ValueError("Goose did not confirm the new title. Reopen the chat and try again.")


class ChatHistory:
    def __init__(self, chat):
        self.chat = chat

    def search(self, query="", *, recent=False):
        pattern = query_value(query)

        def summarize(record):
            count = 0
            anchor, last = None, ""
            for index, match in message_matches(record["messages"], pattern):
                count += 1
                anchor, last = record["messages"][index]["id"], snippet(match)
            return {"matches": count, "anchor": anchor, "snippet": last}

        sessions = self.chat.saved(summarize=summarize if pattern else None)
        if pattern:
            sessions = [row for row in sessions if row["matches"] or
                        any(pattern.search(row.get(key) or "") for key in ("title", "model"))]
        return {"sessions": sessions[:5] if recent else sessions, "days": History.days, "limit": History.limit}

    def detail(self, chat_id, *, start=None, anchor=None):
        record = self.chat.saved(chat_id)
        fields = ("id", "title", "model", "created", "updated", "events", "working_folder",
                  "provider", "local", "effort", "generation", "imported", "needs_provider")
        return {**{key: record[key] for key in fields if key in record},
                "resumable": bool(record.get("locator")),
                **page(record["messages"], start=start, anchor=anchor)}

    def find(self, chat_id, query, selection):
        with self.chat.lock:
            active = self.chat.current
            if active is None or active.id != chat_id:
                raise ValueError("The open chat changed. Find text in the current conversation.")
            pattern = query_value(query)

            def occurrences():
                for index, first in message_matches(active.messages, pattern):
                    for ordinal, match in enumerate(pattern.finditer(first.string, first.start())):
                        yield index, ordinal, match

            count, selected = 0, None
            for hit in occurrences():
                if count == selection:
                    selected = hit
                count += 1
            if not count:
                return {"count": 0}
            current = selection % count
            index, ordinal, match = selected or next(islice(occurrences(), current, None))
            anchor = active.messages[index]["id"]
            result = {"count": count, "selection": current, "anchor": anchor,
                      "ordinal": ordinal, "text": match[0]}
            if index < len(active.messages) - 60:
                result["page"] = page(active.messages, anchor=anchor)
            return result

    def rename(self, chat_id, value):
        History.validate(chat_id)
        title = title_value(value)
        with self.chat.lock:
            active = self.chat.current
            is_active = active is not None and active.id == chat_id
        if is_active:
            def rename_open(session):
                if session.locator:
                    rename_native(session.acp, session.locator, title)
                with self.chat.lock:
                    exists = self.chat.history.path(chat_id).is_file()
                    if exists:
                        self.chat.history.rename(chat_id, title, session.generation)
                    else:
                        self.chat.history.save(chat_id, session.model,
                                               str(session.selected_workspace) if session.selected_workspace else None,
                                               session.locator, session.messages, expected_generation=session.generation,
                                               title=title, provider=session.provider, local=session.local,
                                               mode=session.mode, effort=session.effort,
                                               workspace_id=session.workspace_id, working_folder=str(session.workspace))
                        session.generation += 1
                    session.title = title
                    self.chat.expire()
            self.chat.idle(rename_open, chat_id=chat_id)
        else:
            with saved_binding(self.chat, chat_id) as (record, locator):
                if locator:
                    with self.chat.store_client(locator.store_id) as acp:
                        rename_native(acp, locator, title)
                self.chat.history.rename(chat_id, title, record["generation"])
        return {"id": chat_id, "title": title}


def argument(args, name, default=None):
    values = args.get(name, [default])
    if len(values) != 1:
        raise ValueError("Pass each History search parameter once.")
    return values[0]


def integer_argument(args, name):
    value = argument(args, name)
    if value is not None and not re.fullmatch(r"-?[0-9]{1,8}", value):
        raise ValueError("Invalid transcript position.")
    return int(value) if value is not None else None


def register(app):
    from goose_session_transfer import register as register_transfer

    history = ChatHistory(app.chat)
    app.register_feature_route("GET", BASE, lambda args, _:
                               history.search(argument(args, "query", ""), recent=argument(args, "recent") == "1"))
    app.register_feature_route("GET", BASE + "/detail", lambda args, _:
                               history.detail(argument(args, "id"), start=max(0, integer_argument(args, "start") or 0)
                                              if "start" in args else None, anchor=argument(args, "anchor")))
    app.register_feature_route("GET", BASE + "/find", lambda args, _:
                               history.find(argument(args, "id"), argument(args, "query", ""),
                                            integer_argument(args, "selection") or 0))
    app.register_feature_route("POST", BASE + "/rename", lambda _, body:
                               history.rename(body.get("id"), body.get("title")))
    app.register_feature_asset("goose_history.js")
    app.register_feature_asset("goose_history.css")
    register_transfer(app)
