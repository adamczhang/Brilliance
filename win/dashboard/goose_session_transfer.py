"""Bounded transcript interchange using Goose 1.62's native session JSON."""

import base64
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from attachments import ACCEPTED_TYPES, MAX_ATTACHMENT_BYTES, MAX_ATTACHMENT_DATA, MEDIA_REF, save_media, valid_signature
from goose_acp import AcpDisconnected, AcpRemoteError, AcpTimeout, PREFIX
from goose_events import native_key, obj, reconcile
from goose_history import BASE, saved_binding
from goose_sessions_store import Locator, valid_id
from goose_settings import safe_config
from user_data import atomic_bytes, checked_path

FORMAT = "brilliance-chat"
MARKDOWN = "<!-- Brilliance transcript v1 -->"
FILE_LIMIT = 48 * 1024 * 1024
REQUEST_LIMIT = 2 * FILE_LIMIT + 4096
TEXT_LIMIT = 256_000
MESSAGE_LIMIT = 6_000
MEDIA_LIMIT = 32 * 1024 * 1024
EPOCH = "1970-01-01T00:00:00Z"
OMITTED = "[Media attachment omitted]"
PRIVATE_TOOL_RESULT = "[Tool result hidden: answered a private form]"


def invalid():
    return ValueError("The transcript contains invalid or unsupported data.")


def sequence(value, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise invalid()
    return value


def string(value, maximum=TEXT_LIMIT):
    if not isinstance(value, str) or len(value) > maximum or "\0" in value:
        raise invalid()
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise invalid() from error
    return value


def label(value, maximum=180):
    value = string(value, 1024)
    return " ".join(value.split())[:maximum]


def date(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc).isoformat() if parsed.tzinfo else EPOCH
    except (AttributeError, ValueError, OverflowError):
        return EPOCH


def json_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise invalid()
        result[key] = value
    return result


def parse_json(content):
    def invalid_constant(_):
        raise invalid()

    try:
        result = json.loads(content, object_pairs_hook=json_unique, parse_constant=invalid_constant)
    except (RecursionError, ValueError) as error:
        raise invalid() from error
    if not isinstance(result, dict):
        raise invalid()
    return result


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def file_bytes(content):
    if not isinstance(content, str) or len(content) > FILE_LIMIT:
        raise ValueError("Choose a transcript file of 48 MiB or less.")
    try:
        data = content.encode("utf-8")
    except UnicodeError as error:
        raise invalid() from error
    if not data or len(data) > FILE_LIMIT:
        raise ValueError("Choose a transcript file of 48 MiB or less.")
    return data


@dataclass
class MediaBudget:
    size: int = 0
    images: int = 0
    bytes_included: int = 0

    def validate(self, encoded, mime, kinds, *, include, image=False):
        if (not isinstance(encoded, str) or not 0 < len(encoded) <= MAX_ATTACHMENT_DATA
                or not isinstance(mime, str) or mime not in kinds):
            raise invalid()
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise invalid() from error
        self.size += len(data)
        if (not data or len(data) > MAX_ATTACHMENT_BYTES or self.size > MEDIA_LIMIT
                or not valid_signature(mime, data)):
            raise ValueError("Transcript media failed validation or exceeds the 32 MiB total limit.")
        if include:
            self.bytes_included += len(data)
            self.images += int(image)
        return data


@dataclass
class Portable:
    title: str
    model: str
    messages: list
    native: dict | None
    media: dict
    budget: MediaBudget
    tools: int = 0
    literal: bool = False

    def preview(self):
        samples, hidden = [], 0
        if self.native is None:
            samples = [{"role": row["role"], "text": row["text"][:240]} for row in self.messages[:3]]
        else:
            for row in self.native["conversation"]:
                if not row["metadata"]["userVisible"] and row["metadata"]["agentVisible"]:
                    hidden += 1
                if len(samples) < 3:
                    parts = [block["text"][:240] for block in row["content"] if block["type"] == "text"]
                    text = MEDIA_REF.sub("[Media attachment]", "".join(parts))[:240]
                    if text:
                        samples.append({"role": "user" if row["role"] == "user" else "goose", "text": text})
        return {"title": self.title, "messages": len(self.messages), "resumable": self.native is not None,
                "images": self.budget.images, "media": len(self.media), "mediaBytes": self.budget.bytes_included,
                "tools": self.tools, "hiddenContext": hidden, "samples": samples}


def visible_tool(block):
    # Historical calls are plain conversation text. They cannot become pending
    # requests or import extension state or approval/runtime metadata.
    if block["type"] == "toolRequest":
        call = obj(obj(block.get("toolCall")).get("value"))
        return "[Past tool call: " + (label(call.get("name", ""), 120) or "Goose tool") + "]"
    content = obj(obj(block.get("toolResult")).get("value")).get("content")
    parts = [row["text"][:4000] for row in (content or [])[:24]
             if obj(row).get("type") == "text" and isinstance(row.get("text"), str)] if isinstance(content, list) else []
    return "[Past tool result]" + ("\n" + "\n".join(parts) if parts else "")


def transfer_metadata(value):
    if value is not None and not isinstance(value, dict):
        raise invalid()
    source = obj(value)
    result = {}
    # Brilliance 0.4.3 originally wrote snake_case. Goose 1.62 requires
    # camelCase for the visibility flags whenever metadata is supplied.
    for current, legacy, default in (
        ("userVisible", "user_visible", True),
        ("agentVisible", "agent_visible", True),
        ("compactionSummary", "compaction_summary", False),
    ):
        flag = source.get(current, source.get(legacy, default))
        if type(flag) is not bool or (legacy in source and source[legacy] is not flag):
            raise invalid()
        if flag or default:
            result[current] = flag
    return result


def sanitize_native(source, media, budget, *, include, clean=lambda text: text, private_form_tools=()):
    if (not isinstance(source, dict) or not isinstance(source.get("working_dir"), str)
            or "conversation" not in source):
        raise invalid()
    title = label(source.get("name", source.get("description", "Imported chat")), 100) or "Imported chat"
    date_created = date(source.get("created_at"))
    native = {"id": "portable", "working_dir": ".", "name": clean(title), "user_set_name": True,
              "session_type": "user", "created_at": date_created, "updated_at": date(source.get("updated_at")),
              "extension_data": {}, "goose_mode": "approve", "conversation": []}
    rows = native["conversation"]
    original_ids = set()
    bound_refs = set()
    tools = 0
    source_rows = source.get("conversation")
    for original in sequence([] if source_rows is None else source_rows, MESSAGE_LIMIT):
        role = obj(original).get("role")
        if role not in ("user", "assistant"):
            raise invalid()
        created = original.get("created")
        if type(created) is not int or not 0 <= created <= 253402300799:
            raise invalid()
        key = original.get("id")
        if key is not None:
            if not string(key, 512).isprintable() or key in original_ids:
                raise invalid()
            original_ids.add(key)
        safe_metadata = transfer_metadata(original.get("metadata"))
        content = []
        for block in sequence(original.get("content"), 512):
            kind = obj(block).get("type")
            if kind == "text":
                text = clean(string(block.get("text")))
                refs = set(MEDIA_REF.findall(text)) if role == "user" else set()
                bound_refs.update(refs)
                text = MEDIA_REF.sub(lambda match: match[0] if match[1] in refs and match[1] in media
                                     else OMITTED, text)
                portable = {"type": "text", "text": text}
            elif kind == "image":
                mime, encoded = block.get("mimeType"), block.get("data")
                budget.validate(encoded, mime, ACCEPTED_TYPES["image"], include=include, image=True)
                portable = ({"type": "image", "mimeType": mime, "data": encoded} if include else
                            {"type": "text", "text": "[Image attachment omitted]"})
            elif kind in ("toolRequest", "toolResponse"):
                tools += 1
                tool_id = block.get("id")
                hidden = kind == "toolResponse" and (private_form_tools is True or
                    isinstance(tool_id, str) and tool_id in private_form_tools)
                portable = {"type": "text", "text": PRIVATE_TOOL_RESULT if hidden else
                            clean(string(visible_tool(block)))}
            elif kind == "document":
                portable = {"type": "text", "text": "[Document attachment omitted]"}
            elif kind in ("actionRequired", "toolConfirmationRequest", "thinking", "redactedThinking",
                          "systemNotification", "error"):
                continue
            else:
                raise invalid()
            annotations = obj(block.get("annotations"))
            audience = annotations.get("audience")
            if isinstance(audience, list) and 0 < len(audience) <= 2 and all(
                    item in ("user", "assistant") for item in audience):
                portable["annotations"] = {"audience": audience}
            content.append(portable)
        if content:
            rows.append({"id": key or uuid.uuid4().hex, "role": role, "created": created,
                         "content": content, "metadata": safe_metadata})
    native["message_count"] = len(rows)
    return native, tools, bound_refs


def attachment_label(value):
    name = label(obj(value).get("name", "Attachment"))
    # Attachment names are labels, never paths.
    return {"name": name.replace("\\", "/").rsplit("/", 1)[-1] or "Attachment"}


def projection(source, native, media, *, export=False):
    native_rows = {row["id"]: row for row in native["conversation"]} if native else {}
    messages, used, projected = [], set(), {}
    for original in sequence(source, MESSAGE_LIMIT):
        role = obj(original).get("role")
        if role not in ("user", "goose"):
            raise invalid()
        matched = native_key(original) if export else original.get("nativeId")
        expected = "user" if role == "user" else "assistant"
        match = native_rows.get(matched) if isinstance(matched, str) else None
        if match and (match["role"] != expected or matched in used or not match["metadata"]["userVisible"]):
            match = None
        if match:
            used.add(matched)
        files = sequence(original.get("attachments", []), 64) + sequence(original.get("images", []), 64)
        record = {"role": role, "text": string(original.get("text")), "attachments": list(map(attachment_label, files))}
        if original.get("literal") is True:
            record["literal"] = True
        if export:
            if match:
                record["nativeId"] = matched
        else:
            record["id"] = uuid.uuid4().hex
            if match:
                record["anchor"] = {"message_id": matched, "created": match["created"]}
                record["time"] = match["created"] * 1000
                projected[matched] = record
            else:
                record.update(display_only=True, context_retired=True)
        messages.append(record)
    if export or native is None:
        return messages
    replay = []
    for row in native_rows.values():
        if not row["metadata"]["userVisible"]:
            continue
        blocks = [block for block in row["content"] if "user" in
                  block.get("annotations", {}).get("audience", ["user"])]
        text = "".join(block["text"] for block in blocks if block["type"] == "text")
        refs = dict.fromkeys(MEDIA_REF.findall(text)) if row["role"] == "user" else {}
        images = sum(block["type"] == "image" for block in blocks)
        record = projected.get(row["id"])
        if record is None and (text or images):
            record = {"id": uuid.uuid4().hex, "role": "user" if row["role"] == "user" else "goose",
                      "text": MEDIA_REF.sub("", text), "time": row["created"] * 1000, "attachments": [],
                      "anchor": {"message_id": row["id"], "created": row["created"]}}
        if record is not None:
            replay.append(record)
            names = {item["name"] for item in record["attachments"]}
            if images and not names:
                record["attachments"].extend({"name": "Image"} for _ in range(images))
            for ref in refs:
                if ref in media:
                    meta = {key: value for key, value in media[ref].items() if key != "data"}
                    if meta["name"] in names:
                        record["attachments"] = [item for item in record["attachments"]
                                                 if item.get("ref") or item["name"] != meta["name"]]
                    record["attachments"].append(meta)
    return reconcile(messages, replay)


def decode_manifest(value, budget, include):
    result = {}
    for entry in sequence(value, 1024):
        ref, mime, kind, size, digest = (obj(entry).get(key) for key in
                                         ("ref", "mimeType", "kind", "size", "sha256"))
        if (not valid_id(ref) or ref in result or kind not in ("audio", "video") or type(size) is not int
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise invalid()
        data = budget.validate(entry.get("data"), mime, ACCEPTED_TYPES[kind], include=include)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("An attachment failed its size or SHA-256 check.")
        result[ref] = {**attachment_label(entry), "kind": kind, "ref": ref, "size": size,
                       "sha256": digest, "mimeType": mime, "data": data}
    return result


def encode_manifest(chat, record, refs):
    result = {}
    total = 0
    folder = chat.stores.chat_root(record["id"], "attachments")
    legacy = chat.stores.chat_root(record["id"], "acp", "attachments")
    for row in record["messages"]:
        for entry in row.get("attachments", []):
            ref, mime, kind = (obj(entry).get(key) for key in ("ref", "mimeType", "kind"))
            if not valid_id(ref) or ref not in refs or ref in result or kind not in ("audio", "video"):
                continue
            path = checked_path(folder, ref)
            if not path.is_file():
                path = checked_path(legacy, ref)
            try:
                with path.open("rb") as stream:
                    data = stream.read(MAX_ATTACHMENT_BYTES + 1)
            except OSError as error:
                raise ValueError("A saved media attachment is unavailable.") from error
            digest = hashlib.sha256(data).hexdigest()
            total += len(data)
            if (not data or len(data) > MAX_ATTACHMENT_BYTES or total > MEDIA_LIMIT
                    or mime not in ACCEPTED_TYPES[kind] or not valid_signature(mime, data)
                    or entry.get("size", len(data)) != len(data) or entry.get("sha256", digest) != digest):
                raise ValueError("A saved media attachment failed validation.")
            result[ref] = {**attachment_label(entry), "ref": ref, "mimeType": mime, "kind": kind,
                           "size": len(data), "sha256": digest, "data": base64.b64encode(data).decode("ascii")}
    return result


def export_markdown(title, messages):
    output = [MARKDOWN, "# " + title]
    for row in messages:
        text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
        fence = "\x60" * max(3, 1 + max((len(run) for run in re.findall(r"\x60+", text)), default=0))
        output.extend(["", "## " + ("You" if row["role"] == "user" else "Goose"), fence + "text", text, fence])
        output.extend("- Attachment: " + item["name"] for item in row["attachments"])
    return "\n".join(output) + "\n"


def import_markdown(content):
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    title = "Imported Markdown"
    if not content.startswith("<!-- Brilliance transcript"):
        messages = [{"role": "goose", "text": content[index:index + TEXT_LIMIT], "literal": True}
                    for index in range(0, len(content), TEXT_LIMIT)]
        return Portable(title, "", projection(messages, None, {}), None, {}, MediaBudget(), literal=True)
    lines = iter(content.split("\n"))
    marker, heading = next(lines), next(lines, "")
    if marker != MARKDOWN or not heading.startswith("# "):
        raise ValueError("This Brilliance Markdown transcript version is unsupported.")
    title = label(heading[2:], 100) or title
    messages = []
    line = next(lines, None)
    while line is not None:
        if line == "":
            line = next(lines, None)
            continue
        if line not in ("## You", "## Goose"):
            raise invalid()
        role = "user" if line == "## You" else "goose"
        opener = next(lines, "")
        fence = opener[:-4] if re.fullmatch(r"\x60{3,}text", opener) else ""
        if not fence:
            raise invalid()
        body = []
        for line in lines:
            if line == fence:
                break
            body.append(line)
        else:
            raise invalid()
        attachments = []
        line = next(lines, None)
        while line and line.startswith("- Attachment: "):
            attachments.append({"name": line.removeprefix("- Attachment: ")})
            line = next(lines, None)
        messages.append({"role": role, "text": "\n".join(body), "attachments": attachments})
    return Portable(title, "", projection(messages, None, {}), None, {}, MediaBudget())


def read_transfer(content, format_name, include):
    data = file_bytes(content)
    content = content.removeprefix("\ufeff")
    if format_name == "markdown":
        if not content.strip():
            raise ValueError("The transcript has no messages.")
        return import_markdown(content), data
    if format_name != "json":
        raise ValueError("Choose a JSON or Markdown transcript.")
    source = parse_json(content)
    budget = MediaBudget()
    if source.get("format") == FORMAT:
        if type(source.get("version")) is not int or source["version"] != 1:
            raise ValueError("This Brilliance transcript version is unsupported.")
        title = label(source.get("title"), 100) or "Imported chat"
        model = label(source.get("model", ""), 260)
        transcript = source.get("transcript")
        manifest = decode_manifest(source.get("media", []), budget, include)
        payload = source.get("goose")
        literal = source.get("literal") is True and payload is None
        tool_count = source.get("historicalTools", 0)
        if type(tool_count) is not int or not 0 <= tool_count <= MESSAGE_LIMIT * 512:
            raise invalid()
    else:
        title = ""
        model, transcript, manifest, literal, tool_count = "", [], {}, False, 0
        payload = source
    native, tools = None, 0
    if payload is not None:
        native, tools, refs = sanitize_native(payload, manifest if include else {}, budget, include=include)
        if not manifest.keys() <= refs:
            raise ValueError("An attachment is missing its matching message reference.")
        title = title or native["name"]
        native["name"] = title
    elif manifest:
        raise ValueError("Media bytes require a resumable Goose transcript.")
    media = manifest if include else {}
    messages = projection(transcript, native, media)
    if not messages and native is None:
        raise ValueError("The transcript has no messages.")
    return Portable(title, model, messages, native, media, budget, max(tools, tool_count), literal), data


class Transfers:
    def __init__(self, chat):
        self.chat = chat

    def export(self, chat_id, format_name, include):
        if format_name not in ("goose", "brilliance", "markdown") or type(include) is not bool:
            raise ValueError("Choose a transcript format and media option.")
        self.chat.history.validate(chat_id)
        with self.chat.lock:
            active = self.chat.current
        if active is not None and active.id == chat_id:
            if format_name == "markdown":
                return self.build_export(self.chat.saved(chat_id), None, format_name, include)
            return self.chat.idle(lambda session: self.build_export(
                self.chat.saved(chat_id), session.locator, format_name, include, session.cleaned), chat_id=chat_id)
        with saved_binding(self.chat, chat_id) as (record, locator):
            return self.build_export(record, locator, format_name, include)

    def build_export(self, record, locator, format_name, include, clean=lambda text: text):
        native, tools, media = None, 0, {}
        budget = MediaBudget()
        title = label(record["title"], 100) or "Saved chat"
        model = label(record.get("model") or "", 260)
        private = record.get("private_form_tools")
        if private is not True:
            private = {item for item in private if isinstance(item, str)} if isinstance(private, list) else set()
        if format_name == "markdown":
            messages = projection(record["messages"], None, {}, export=True)
            # Markdown uses app-projected text; native tool output is omitted.
            if private:
                messages.append({"role": "goose", "text": PRIVATE_TOOL_RESULT, "attachments": []})
            content = export_markdown(title, messages)
        else:
            raw = self.native_export(locator)
            if raw is not None:
                file_bytes(raw)
                source = parse_json(raw)
                candidates = {item["ref"] for row in record["messages"] for item in row.get("attachments", [])
                              if valid_id(obj(item).get("ref"))} if format_name == "brilliance" and include else set()
                native, tools, refs = sanitize_native(source, candidates, budget, include=include, clean=clean,
                                                      private_form_tools=private)
                media = encode_manifest(self.chat, record, refs & candidates)
                decode_manifest(list(media.values()), budget, include)
                native["name"] = title
            if format_name == "goose":
                if native is None:
                    raise ValueError("This chat has transcript-only history. Choose Brilliance JSON or Markdown.")
                content = json_text(native)
            else:
                content = json_text({"format": FORMAT, "version": 1, "title": title, "model": model,
                                     "goose": native, "media": list(media.values()), "historicalTools": tools,
                                     "literal": record.get("imported") == "markdown-literal",
                                     "transcript": projection(record["messages"], native, media, export=True)})
        file_bytes(content)
        preview = Portable(title, model, record["messages"], native, media, budget, tools).preview()
        if format_name == "goose":
            preview = read_transfer(content, "json", include)[0].preview() | {"tools": tools}
        return {"content": content, "preview": preview,
                "filename": "brilliance-transcript." + ("md" if format_name == "markdown" else "json")}

    def native_export(self, locator):
        if not locator or not self.chat.stores.store(locator.store_id).is_dir() or not self.chat.command:
            return None
        try:
            with self.chat.store_client(locator.store_id, max_frame=REQUEST_LIMIT) as acp:
                return acp.request(PREFIX + "session/export",
                                   {"sessionId": locator.session_id, "format": "json"}, 25).get("data", "")
        except AcpRemoteError as error:
            if not error.missing_session:
                raise
            return None

    def import_request(self, body, *, preview):
        include = body.get("includeMedia", False)
        if type(include) is not bool:
            raise invalid()
        portable, data = read_transfer(body.get("content"), body.get("format"), include)
        digest = hashlib.sha256(bytes([include]) + body["format"].encode("ascii") + b"\0")
        digest.update(data)
        fingerprint = digest.hexdigest()
        if preview:
            return {**portable.preview(), "fingerprint": fingerprint}
        if body.get("fingerprint") != fingerprint:
            raise ValueError("Review this transcript and media selection before importing.")
        return self.commit(portable)

    def commit(self, portable):
        chat = self.chat
        identifier = uuid.uuid4().hex
        history = chat.history
        work = {"intent": "collect", "chat_id": identifier, "workspace_id": identifier}
        try:
            with chat.stores.bind(chat_id=identifier, store_id=identifier, workspace_id=identifier):
                # The journal owns the new private root until the app record
                # is published. A crash before the native reply is also recoverable.
                with history.locked():
                    chat.stores.root.mkdir(parents=True, exist_ok=True)
                    history.folder.mkdir(parents=True, exist_ok=True)
                    history.cleanup_write(identifier, work)
                workspace = chat.stores.chat_root(identifier, "workspace")
                workspace.mkdir(parents=True)
                locator = None
                if portable.native is not None:
                    native = {**portable.native, "working_dir": str(workspace)}
                    config = safe_config(chat.stores.store(identifier))
                    atomic_bytes(checked_path(config, "config.yaml"), b'{"GOOSE_MODE":"approve","extensions":{}}')
                    try:
                        with chat.store_client(identifier) as acp:
                            result = acp.request(PREFIX + "session/import", {"input": json_text(native)}, 30)
                            locator = Locator(identifier, result.get("sessionId"))
                    except (AcpDisconnected, AcpTimeout) as error:
                        raise ValueError("Goose could not open the transcript. Reopen Brilliance and try again.") from error
                    except AcpRemoteError as error:
                        raise ValueError("Goose could not read this transcript. Export it again from the original chat, "
                                         "or import a Markdown copy to keep the transcript.") from error
                    folder = chat.stores.chat_root(identifier, "attachments")
                    for ref, entry in portable.media.items():
                        save_media(folder, entry, ref)
                status = ("resumable" if locator else "markdown-literal" if portable.literal else "transcript")
                history.save(identifier, portable.model, None, locator, portable.messages, expected_generation=0,
                             title=portable.title, local=None, provider=None, imported=status, needs_provider=True,
                             working_folder=str(workspace))
        except OSError as error:
            raise ValueError("Could not save the imported chat. Check that app data is writable and try again.") from error
        finally:
            # The published record protects the new files when the journal runs.
            with chat.lock:
                chat.expire()
        return {"id": identifier, "title": portable.title, "resumable": locator is not None}


def register(app):
    transfers = Transfers(app.chat)
    app.register_feature_route("POST", BASE + "/export", lambda _, body: transfers.export(
        body.get("id"), body.get("format"), body.get("includeMedia", False)))
    for path, preview in (("import-preview", True), ("import", False)):
        app.register_feature_route("POST", BASE + "/" + path,
                                   lambda _, body, preview=preview: transfers.import_request(body, preview=preview),
                                   body_limit=REQUEST_LIMIT)
