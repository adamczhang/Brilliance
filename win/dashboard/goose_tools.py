"""Sandbox tool inventory, persisted permissions and transient ACP form requests."""

import math
import re
import secrets
import time
from collections import deque
from datetime import date, datetime
from threading import Event
from urllib.parse import urlsplit

from attachments import GooseError
from goose_acp import PREFIX
from goose_events import goose_meta, message_id, obj
from goose_extensions import extension_key


LEVELS = ("ask_before", "always_allow", "never_allow")
FORM_METHOD = "elicitation/create"
FORM_TIMEOUT = 300
FORM_LIMIT = 32_768
FORM_TEXT_LIMIT = 4096
PRIVATE_FIELD = re.compile(r"password|passwd|secret|token|api[\W_]*key|credential", re.I)
FORM_LABELS = ("title", "description")
STRING_FORMATS = ("email", "uri", "date", "date-time")


def request(acp, method, params):
    return acp.request(PREFIX + method, params, 12)


def tool_rows(session, extension=None):
    params = {"sessionId": session.session_id, "extensionName": extension}
    result = request(session.acp, "tools/list", params).get("tools")
    if not isinstance(result, list) or len(result) > 4096:
        raise GooseError("Goose returned an unreadable tool inventory.")
    rows = {}
    for item in map(obj, result):
        name, level = item.get("name"), item.get("permission")
        if not message_id(name) or session.cleaned(name) != name or any(ord(char) < 32 for char in name):
            continue
        rows[name] = {"name": name, "permission": level if level in LEVELS else None,
                      "description": session.cleaned(str(item.get("description") or ""), 500)}
    return rows


def inventory(session):
    fresh = session.chat.settings.extensions.session_entries(session.acp, session.session_id)
    entries = {**session.live_extensions, **fresh}
    tools = tool_rows(session)
    groups, grouped = [], set()
    failures = session.extension_failures
    for key, entry in sorted(entries.items()):
        extension_tools = []
        if key in fresh and key not in failures:
            extension_tools = [tools[name] for name in tool_rows(session, key).keys() & tools.keys()
                               if name not in grouped]
            extension_tools.sort(key=lambda row: row["name"])
            grouped.update(row["name"] for row in extension_tools)
        groups.append({"key": key, "name": session.cleaned(entry.get("name") or key, 160),
                       "status": "failed" if key in failures else "loaded" if key in fresh else "unavailable",
                       "tools": extension_tools})
    for key in sorted(failures - entries.keys()):
        groups.append({"key": key, "name": session.cleaned(key, 160), "status": "failed", "tools": []})
    remaining = [tools[name] for name in sorted(tools.keys() - grouped)]
    if remaining:
        groups.append({"key": "", "name": "Other Goose tools", "status": "loaded", "tools": remaining})
    return {"groups": groups, "revision": session.extension_revision,
            "sync_error": next(iter(session.tool_permission_error.values()), "")}


def permissions(chat, body, *, write=False):
    chat_id = body.get("session")
    revision = body.get("extension_revision")
    if not isinstance(chat_id, str) or type(revision) is not int:
        raise GooseError("Open the tool permissions for the active Sandbox chat.")

    def operation(session):
        if revision != session.extension_revision:
            raise GooseError("The chat extensions changed. Reload tool permissions.")
        if not write:
            return inventory(session)
        name, level = body.get("tool"), body.get("permission")
        if not isinstance(name, str) or level not in LEVELS or name not in tool_rows(session):
            raise GooseError("Choose a listed tool and a permission level.")
        if level == "always_allow" and body.get("confirmed") is not True:
            raise GooseError("Confirm the persistent permission before allowing automatic use.")
        params = {"toolPermissions": [{"toolName": name, "permission": level}]}
        with chat.settings.client() as settings_acp:
            # Interactive Goose has an independent in-memory permission manager and
            # a private copy of the global configuration.
            saved = False
            try:
                request(settings_acp, "tools/permissions/set", params)
                saved = True
                request(session.acp, "tools/permissions/set", params)
                if tool_rows(session).get(name, {}).get("permission") != level:
                    raise GooseError("Goose did not report the saved permission.")
            except GooseError:
                detail = ("A permission was saved globally, but Goose could not verify it in this chat."
                          if saved else "Goose could not verify the global permission write.")
                with chat.lock:
                    session.tool_permission_error[name] = (detail + " Reapply that rule or reopen the chat "
                                                           "before sending another message.")
                raise GooseError(session.tool_permission_error[name]) from None
            with chat.lock:
                session.tool_permission_error.pop(name, None)
        return {"tool": name, "permission": level, "revision": revision, "scope": "global"}

    return chat.idle(operation, chat_id=chat_id)


def secret_fields(value):
    """Fail closed even if the sensitive field is nested in an unsupported schema."""
    if isinstance(value, list):
        return any(secret_fields(item) for item in value)
    if not isinstance(value, dict):
        return False
    labels = (value.get(key) for key in ("title", "format"))
    if (value.get("writeOnly") is True or any(isinstance(label, str) and PRIVATE_FIELD.search(label)
                                              for label in labels)):
        return True
    props = obj(value.get("properties"))
    return (any(PRIVATE_FIELD.search(name) for name in props)
            or any(secret_fields(item) for item in value.values()))


def bad_schema():
    return GooseError("Goose requested an invalid or unsupported form. The request was declined.")


def no_secret_form():
    return GooseError("This form asks for a password, credential, or other secret. "
                      "The request was declined. Ask the extension for another way to provide it.")


def bounded_int(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def finite(value):
    return (type(value) is int and abs(value) <= 2**53 - 1
            or type(value) is float and math.isfinite(value))


def clean_text(value, limit, clean):
    return clean(value, limit).encode("utf-8", "replace").decode() if isinstance(value, str) else ""


def choices(schema, clean):
    variants = schema.get("oneOf", schema.get("anyOf"))
    if variants is None:
        values = schema.get("enum")
        if values is None:
            return None
        labels = schema.get("enumNames")
        if labels is not None and (not isinstance(labels, list) or not isinstance(values, list)
                                   or len(labels) != len(values)
                                   or not all(isinstance(label, str) for label in labels)):
            raise bad_schema()
        variants = [{"const": value, "title": labels[index] if labels else value}
                    for index, value in enumerate(values)] if isinstance(values, list) and len(values) <= 64 else []
    if not isinstance(variants, list) or not 1 <= len(variants) <= 64:
        raise bad_schema()
    result, used = [], set()
    for variant in variants:
        variant = obj(variant)
        value = variant.get("const")
        if (set(variant) - {"const", "title"} or not isinstance(value, str) or len(value) > 512
                or value in used or clean(value, 512) != value):
            raise bad_schema()
        used.add(value)
        result.append({"value": value, "label": clean_text(variant.get("title"), 140, clean) or value})
    return result


def field_schema(schema, clean):
    common = {*FORM_LABELS, "type", "default", "writeOnly"}
    kind = schema.get("type", "string" if "oneOf" in schema else None)
    field = {"type": kind, **{key: clean_text(schema.get(key), 512, clean) for key in FORM_LABELS}}
    if kind == "string":
        allowed = common | {"enum", "enumNames", "oneOf", "format", "minLength", "maxLength"}
        minimum, maximum = schema.get("minLength", 0), schema.get("maxLength", FORM_TEXT_LIMIT)
        if not bounded_int(minimum, FORM_TEXT_LIMIT) or not bounded_int(maximum, FORM_TEXT_LIMIT) or minimum > maximum:
            raise bad_schema()
        fmt = schema.get("format")
        if fmt is not None and fmt not in STRING_FORMATS:
            raise bad_schema()
        field.update(minLength=minimum, maxLength=maximum, format=fmt, choices=choices(schema, clean))
    elif kind in ("number", "integer"):
        allowed = common | {"minimum", "maximum"}
        minimum, maximum = schema.get("minimum"), schema.get("maximum")
        if (any(bound is not None and not finite(bound) for bound in (minimum, maximum))
                or minimum is not None and maximum is not None and minimum > maximum):
            raise bad_schema()
        field.update(minimum=minimum, maximum=maximum)
    elif kind == "boolean":
        allowed = common
    elif kind == "array":
        allowed = common | {"items", "minItems", "maxItems", "uniqueItems"}
        item = obj(schema.get("items"))
        if item.get("type", "string") != "string" or set(item) - {"type", "enum", "enumNames", "anyOf", "oneOf"}:
            raise bad_schema()
        options = choices(item, clean)
        minimum, maximum = schema.get("minItems", 0), schema.get("maxItems", len(options or []))
        if (not options or not bounded_int(minimum, len(options)) or not bounded_int(maximum, 64)
                or minimum > maximum):
            raise bad_schema()
        field.update(choices=options, minItems=minimum, maxItems=maximum)
    else:
        raise bad_schema()
    if set(schema) - allowed:
        raise bad_schema()
    if "default" in schema:
        default = schema["default"]
        if not valid_value(field, default):
            raise bad_schema()
        if not isinstance(default, str) or clean(default, FORM_TEXT_LIMIT) == default:
            field["default"] = default
    return field


def form_schema(schema, clean):
    try:
        if secret_fields(schema):
            raise no_secret_form()
    except RecursionError:
        raise bad_schema() from None
    schema = obj(schema)
    props, required = schema.get("properties"), schema.get("required", [])
    if (schema.get("type") != "object" or set(schema) - {"type", "properties", "required", "$schema",
                                                       "title", "description", "additionalProperties"}
            or not isinstance(props, dict) or len(props) > 24 or not isinstance(required, list)
            or len(required) > 24 or not all(isinstance(key, str) and key in props for key in required)
            or type(schema.get("additionalProperties", False)) is not bool):
        raise bad_schema()
    fields = {}
    for name, item in props.items():
        if (not name or len(name) > 120 or clean(name, 120) != name
                or any(ord(char) < 32 for char in name) or not isinstance(item, dict)):
            raise bad_schema()
        fields[name] = {**field_schema(item, clean), "required": name in required}
    return fields


def valid_string_format(value, fmt):
    try:
        if fmt == "date":
            return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) and date.fromisoformat(value))
        if fmt == "date-time":
            return bool(re.search(r"[Tt]", value) and datetime.fromisoformat(
                value.replace("Z", "+00:00")).tzinfo is not None)
        if fmt == "email":
            return bool(re.fullmatch(r"[^@\s]+@[^@\s]+", value))
        if fmt == "uri":
            return bool(not re.search(r"\s", value) and urlsplit(value).scheme)
    except ValueError:
        return False
    return True


def valid_value(field, value):
    kind = field["type"]
    if kind == "boolean":
        return type(value) is bool
    if kind in ("integer", "number"):
        return (finite(value) and (kind == "number" or type(value) is int)
                and (field["minimum"] is None or value >= field["minimum"])
                and (field["maximum"] is None or value <= field["maximum"]))
    if kind == "array":
        options = {choice["value"] for choice in field["choices"]}
        return (isinstance(value, list) and field["minItems"] <= len(value) <= field["maxItems"]
                and all(isinstance(item, str) and item in options for item in value)
                and len(set(value)) == len(value))
    return (isinstance(value, str) and field["minLength"] <= len(value) <= field["maxLength"]
            and not re.search(r"[\ud800-\udfff]", value)
            and (not field["choices"] or any(item["value"] == value for item in field["choices"]))
            and valid_string_format(value, field["format"]))


def answers(fields, supplied):
    if not isinstance(supplied, dict) or supplied.keys() - fields.keys():
        raise GooseError("Answer only fields from this form.")
    if any((field["required"] if name not in supplied else not valid_value(field, supplied[name]))
           for name, field in fields.items()):
        raise GooseError("Check the required fields, types and limits, then try again.")
    return supplied


class Elicitation:
    def __init__(self, session):
        self.session = session
        self.pending = {}
        self.notices = deque(maxlen=20)
        self.answered_turn = None

    def snapshot(self):
        return {"forms": [record["card"] for record in self.pending.values()],
                "notices": list(self.notices)}

    def origins(self, params):
        session = self.session
        if not session.user_message:
            return []
        meta = goose_meta(params)
        active = [tool for tool in session.tools.values() if tool.get("turn") == session.user_message["id"]
                  and tool["status"] in ("pending", "in_progress")]
        tool_id = message_id(params.get("toolCallId") or meta.get("toolCallId"))
        if any(tool["id"] == tool_id for tool in active):
            return [tool_id]
        requester = meta.get("elicitationRequester")
        if isinstance(requester, str):
            key = extension_key(requester)
            matching = [tool for tool in active if obj(tool.get("native_tool")).get("extensionName") == key]
            if matching:
                active = matching
        return [tool["id"] for tool in active]

    def notice(self, card, message):
        self.notices.append({"id": card["id"], "tool": card["tool"], "after": card["after"], "message": message})
        self.session.chat.touch()

    def receive(self, acp, wire, params, scoped):
        callback = acp.register_callback(wire, params.get("sessionId"), {"result": {"action": "cancel"}}, FORM_TIMEOUT)
        if not callback:
            return
        session = self.session
        if not scoped or not session.busy or session.cancelling:
            acp.answer(callback, callback.cancel)
            return
        origins = self.origins(params)
        card = {"id": secrets.token_hex(16), "tool": origins[0] if len(origins) == 1 else None,
                "after": session.user_message["id"] if session.user_message else None}
        if params.get("mode") == "url" or "url" in obj(params.get("requestedSchema")):
            acp.answer(callback, callback.cancel)
            self.notice(card, "This extension requested a web page. Brilliance cancelled the request because "
                              "URL-mode tool questions are unavailable.")
            return
        if params.get("mode") != "form" or len(self.pending) >= 4:
            acp.answer(callback, callback.cancel)
            self.notice(card, "Brilliance cancelled this unsupported or excess tool question.")
            return
        try:
            fields = form_schema(params.get("requestedSchema"), session.cleaned)
        except GooseError as error:
            acp.answer(callback, {"result": {"action": "decline"}})
            self.notice(card, str(error))
            return
        # This field is inserted by the managed Goose host after verification.
        requester = clean_text(goose_meta(params).get("elicitationRequester"), 160, session.cleaned).strip()
        card.update(message=clean_text(params.get("message"), 1600, session.cleaned),
                    requester=requester, fields=fields)
        self.pending[card["id"]] = {"card": card, "acp": acp, "callback": callback,
                                   "turn": session.turn, "origins": origins, "done": Event()}
        session.chat.worker(self.expire, card["id"], self.pending[card["id"]])
        session.chat.touch()

    def expire(self, form_id, record):
        if record["done"].wait(max(0, record["callback"].deadline - time.monotonic())):
            return
        with self.session.chat.lock:
            if self.pending.get(form_id) is record:
                self.finish(form_id, "cancel", notice="Tool question expired.")

    def respond(self, body):
        form_id, action = body.get("request"), body.get("action")
        record = self.pending.get(form_id) if isinstance(form_id, str) else None
        session = self.session
        if (record is None or record["turn"] is not session.turn or record["acp"] is not session.acp
                or not session.busy or session.cancelling):
            raise GooseError("This tool question is no longer pending.")
        if time.monotonic() >= record["callback"].deadline:
            self.finish(form_id, "cancel", notice="Tool question expired.")
            raise GooseError("This tool question expired.")
        if action not in ("accept", "decline", "cancel"):
            raise GooseError("Choose Submit, Decline, or Cancel.")
        content = answers(record["card"]["fields"], body.get("content")) if action == "accept" else None
        if content is not None:
            self.protect_results(record["origins"])
            self.answered_turn = session.turn
        if not self.finish(form_id, action, content):
            raise GooseError("Goose closed this tool question before it could be answered.")

    def protect_results(self, origins):
        session = self.session
        # Keep statuses and omit details that might echo the form. Persist the
        # originating IDs, never the form or a value-derived identifier.
        private = session.private_form_tools | set(origins)
        if not origins or len(private) > 4096:
            session.private_form_results = session.projection.private_results = True
            origins = list(session.tools)
        else:
            session.private_form_tools = private
        for tool_id in origins:
            session.projection.protect_tool_result(tool_id)
        session.archive(pending=True, commit=False)
        if session.error:
            raise GooseError("Brilliance could not secure the private tool results. Cancel this question or retry.")

    def finish(self, form_id, action, content=None, *, notice=None):
        record = self.pending.pop(form_id)
        record["done"].set()
        result = {"action": action}
        if content is not None:
            result["content"] = content
        try:
            delivered = record["acp"].answer(record["callback"], {"result": result})
        except GooseError:
            delivered = False
        if notice is None:
            notice = {"accept": "Tool question answered.", "decline": "Tool question declined.",
                      "cancel": "Tool question cancelled."}[action] if delivered else "Tool question closed."
        self.notice(record["card"], notice)
        return delivered

    def cancel(self):
        for form_id in tuple(self.pending):
            self.finish(form_id, "cancel")


def respond(chat, body):
    with chat.lock:
        session = chat.current
        if not session or session.id != body.get("session"):
            raise GooseError("This tool question belongs to a different chat.")
        session.elicitation.respond(body)
    return {"ok": True}


def register(dashboard):
    for asset in ("goose_tools.js", "goose_tools.css"):
        dashboard.register_feature_asset(asset)
    dashboard.register_feature_route("GET", "/api/goose/tool-permissions", lambda query, _body: permissions(
        dashboard.chat, {"session": query.get("session", [""])[0],
                         "extension_revision": int(query.get("extension_revision", ["-1"])[0])}))
    dashboard.register_feature_route("POST", "/api/goose/tool-permissions",
                                     lambda _query, body: permissions(dashboard.chat, body, write=True))
    dashboard.register_feature_route("POST", "/api/goose/elicitation",
                                     lambda _query, body: respond(dashboard.chat, body), body_limit=FORM_LIMIT)
