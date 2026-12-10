"""Bounded projections of standard ACP updates and Goose 1.62 notifications."""

import json
import math
import re
import secrets
import time
from collections import Counter, defaultdict, deque

from goose_context import ContextUsage


MEDIA_MARKER = re.compile(r"\[\[brilliance-media:([0-9a-f]{32})\]\]")
RESOURCE_HEADER = re.compile(r"^--- Resource: (attachment:///[^\r\n]{1,1024}) ---\r?\n")
MESSAGE_KINDS = {"user_message_chunk": "user", "agent_message_chunk": "goose"}
TOOL_KINDS = {"tool_call", "tool_call_update"}


def obj(value):
    return value if isinstance(value, dict) else {}


def items(value, limit=256):
    return value[:limit] if isinstance(value, list) else []


def message_id(value):
    return value if isinstance(value, str) and 0 < len(value) <= 512 else None


def goose_meta(update):
    return obj(obj(update.get("_meta")).get("goose"))


def command_fields(command, clean):
    meta = obj(command.get("_meta"))
    command_type = meta.get("commandType")
    kind = {"Builtin": "builtin", "Recipe": "recipe", "Skill": "skill"}.get(
        command_type if isinstance(command_type, str) else "", "command")
    fields = {key: clean(command[key], limit) for key, limit in (("name", 128), ("description", 1024))
              if isinstance(command.get(key), str) and (key != "name" or len(command[key]) <= limit)}
    if isinstance(meta.get("sourcePath"), str) and len(meta["sourcePath"]) <= 1024:
        fields["source_path"] = clean(meta["sourcePath"], 1024)
    hint = obj(command.get("input")).get("hint")
    fields["input"] = {"hint": clean(hint, 1024)} if isinstance(hint, str) else {}
    fields["kind"] = "prompt" if kind == "builtin" and fields.get("name") in ("prompt", "prompts") else kind
    return fields


def anchor(update):
    meta = goose_meta(update)
    top, nested = message_id(update.get("messageId")), message_id(meta.get("messageId"))
    if top and nested and top != nested:
        return {}
    result = {}
    if top or nested:
        result["message_id"] = top or nested
    if type(meta.get("created")) is int:
        result["created"] = meta["created"]
    return result


def native_key(message):
    return obj(message.get("anchor")).get("message_id")


def new_message(role):
    return {"id": secrets.token_hex(8), "role": role, "text": "", "time": time.time_ns() // 1_000_000}


def reconcile(saved, replay):
    """Match IDs first, then unique legacy text matches in chronological order."""
    by_id = {(row["role"], native_key(row)): i for i, row in enumerate(saved)
             if native_key(row) and not row.get("context_retired")}
    pairs = {}
    for j, row in enumerate(replay):
        key = (row["role"], native_key(row))
        if key in by_id:
            pairs[j] = by_id[key]
    used = set(pairs.values())
    old_text, new_text = defaultdict(list), defaultdict(list)

    def legacy_signature(row):
        if row["text"]:
            return row["role"], "text", row["text"]
        refs = row.get("media_refs") or [item.get("ref") for item in row.get("attachments", []) if item.get("ref")]
        if refs:
            return row["role"], "media", tuple(refs)
        images = row.get("images") or [block for block in row.get("blocks", []) if block.get("type") == "image"]
        if images:
            return row["role"], "image", tuple(image.get("mimeType") for image in images)
        return None

    for i, row in enumerate(saved):
        if i not in used and not native_key(row) and not row.get("display_only") and (key := legacy_signature(row)):
            old_text[key].append(i)
    for j, row in enumerate(replay):
        if j not in pairs and (key := legacy_signature(row)):
            new_text[key].append(j)
    for key, targets in new_text.items():
        sources = old_text[key]
        if len(targets) == len(sources) == 1:
            j, i = targets[0], sources[0]
            if all((j - other) * (i - index) > 0 for other, index in pairs.items()):
                pairs[j] = i

    # Preserve compacted and interrupted app text between matching native rows.
    # Only a current replay can make a persisted anchor actionable.
    used = set(pairs.values())
    result = []
    at = 0
    for j, row in enumerate(replay):
        if j not in pairs:
            if not pairs and at == 0:
                result.extend({**old, "display_only": True} for old in saved)
                at = len(saved)
            result.append(row)
            continue
        i = pairs[j]
        if i >= at:
            result.extend({**saved[index], "display_only": True} for index in range(at, i) if index not in used)
            at = i + 1
        old = saved[i]
        merged = {**row, **old}
        if "anchor" in row:
            merged["anchor"] = row["anchor"]
        if "blocks" in row:
            merged["blocks"] = row["blocks"]
        if "thought" in row:
            merged["thought"] = row["thought"]
        if "message_usage" in row:
            merged["message_usage"] = row["message_usage"]
        merged.pop("display_only", None)
        result.append(merged)
    result.extend({**saved[index], "display_only": True} for index in range(at, len(saved)) if index not in used)
    return result


class Projection:
    def __init__(self, clean, secrets_present=lambda _: False, *, private_tools=(), private_results=False):
        self.clean = clean
        self.secrets_present = secrets_present
        self.messages = []
        self.by_message = {}
        self.last_message = None
        self.last_visible = None
        self.rows = {}
        self.thoughts = {}
        self.tools = {}
        self.private_tools = set(private_tools)
        self.private_results = private_results
        self.config_options = []
        self.config_updated = False
        self.mode = {}
        self.models = {}
        self.commands = []
        self.plan = []
        self.info = {}
        self.usage = {}
        self.context_usage = ContextUsage()
        self.message_usage = {}
        self.status = deque(maxlen=60)
        self.voice = {}
        self.unknown = Counter()

    def text_fields(self, payload, fields, limit=1024):
        return {key: self.clean(payload[key], limit) for key in fields if isinstance(payload.get(key), str)}

    def numbers(self, payload, fields):
        return {key: payload[key] for key in fields if type(payload.get(key)) is int
                or (type(payload.get(key)) is float and math.isfinite(payload[key]))}

    def remember(self, index, key, value, limit=512):
        index[key] = value
        if len(index) > limit:
            index.pop(next(iter(index)))

    def block(self, payload):
        block = obj(payload)
        kind = block.get("type")
        if kind not in ("text", "image", "audio", "resource_link", "resource"):
            return {}
        data = {"type": kind}
        if kind == "resource":
            data["resource"] = self.text_fields(obj(block.get("resource")), ("uri", "mimeType"))
        elif kind == "text":
            data.update(self.text_fields(block, ("text",), 64_000))
            data.setdefault("text", "")
        else:
            data.update(self.text_fields(block, ("uri", "name", "title", "mimeType", "description")))
            data.update(self.numbers(block, ("size",)))
        return data

    def remember_row(self, update, role):
        identity = anchor(update)
        key = identity.get("message_id")
        if key:
            row = self.rows.setdefault(key, {"anchor": {}, "role": role})
            row["anchor"].update(identity)
        return key, identity

    def chunk(self, kind, update, local_user):
        role = MESSAGE_KINDS[kind]
        block = self.block(update.get("content"))
        key, identity = self.remember_row(update, role)
        if not block:
            return None
        meta = goose_meta(update)
        existing = self.by_message.get((role, key)) if key else self.last_message
        if existing and existing["role"] != role:
            existing = None
        if existing is None and role == "user" and local_user and not meta.get("steer"):
            text = MEDIA_MARKER.sub("", block.get("text", ""))
            if not native_key(local_user) and (not text or RESOURCE_HEADER.match(text)
                                               or local_user["text"].startswith(text)):
                existing = local_user
        if existing is None:
            existing = new_message(role)
            self.messages.append(existing)
        if identity:
            existing["anchor"] = {**existing.get("anchor", {}), **identity}
        if key:
            self.by_message[role, key] = existing
        for flag in ("steer", "liveTranscript", "outputTokenLimitReached", "fallbackContent"):
            if meta.get(flag) is True:
                existing.setdefault("goose", {})[flag] = True
        existing.setdefault("goose", {}).update(self.text_fields(meta, ("outputTokenLimitKind",), 64))
        inference = self.text_fields(obj(meta.get("inference")), ("provider", "requestedModel", "resolvedModel"))
        if inference:
            existing["goose"]["inference"] = inference
        if block["type"] == "text" and role == "user":
            embedded = RESOURCE_HEADER.match(block["text"])
            if embedded and block["text"].endswith("\n---\n"):
                # Goose converts ACP text resources to this text envelope.
                block = {"type": "resource", "resource": {"uri": embedded.group(1), "mimeType": "text/plain"}}
            else:
                refs = MEDIA_MARKER.findall(block["text"])
                if refs:
                    known = existing.setdefault("media_refs", [])
                    known.extend(refs[:max(0, 32 - len(known))])
                    block["text"] = MEDIA_MARKER.sub("", block["text"])
        if block["type"] == "text":
            if existing is not local_user:
                existing["text"] = self.clean(existing["text"] + block["text"], 256_000)
        else:
            blocks = existing.setdefault("blocks", [])
            if len(blocks) < 32:
                blocks.append(block)
        if key and key in self.context_usage.message_inference:
            existing["message_usage"] = self.context_usage.message_inference[key]
        self.last_message = existing if not key else None
        self.last_visible = existing
        return existing

    def protect_tool_result(self, tool_id):
        self.private_tools.add(tool_id)
        if tool := self.tools.get(tool_id):
            tool.update(content=[], output="", locations=[], form_result_private=True)

    def tool_update(self, update, local_user=None):
        tool_id = message_id(update.get("toolCallId"))
        if not tool_id:
            return None
        if tool_id not in self.tools and len(self.tools) >= 512:
            retired = next((key for key, tool in self.tools.items() if not tool.get("permission")), None)
            if retired is None:
                return None
            del self.tools[retired]
        if tool_id not in self.tools:
            tool = {"id": tool_id, "title": "Goose tool", "status": "pending"}
            preceding = self.last_visible or local_user
            if preceding:
                tool.update(after=preceding["id"], after_native=native_key(preceding))
            if local_user:
                tool["turn"] = local_user["id"]
            self.tools[tool_id] = tool
        tool = self.tools[tool_id]
        private = self.private_results or tool_id in self.private_tools
        fields = ("status", "kind") if private and tool.get("form_result_private") else ("title", "status", "kind")
        tool.update(self.text_fields(update, fields, 280))
        _, identity = self.remember_row(update, "goose")
        if identity:
            # A tool response has its own native row; keep the request association.
            original = tool.get("anchor")
            if update.get("sessionUpdate") == "tool_call_update" and (
                    not original or original.get("message_id") != identity.get("message_id")):
                field = "result_anchor"
            else:
                field = "anchor"
            tool[field] = identity
        meta = goose_meta(update)
        metadata = self.text_fields(obj(meta.get("toolCall")), ("toolName", "extensionName"))
        if metadata:
            tool["native_tool"] = metadata
        if update.get("rawInput") is not None and not (private and tool.get("form_result_private")):
            try:
                raw = json.dumps(update["rawInput"], ensure_ascii=False, indent=2)
            except (ValueError, RecursionError):
                raw = ""
            tool["input"] = self.clean(raw, 32_000)
            tool["input_incomplete"] = not raw or len(raw) > 32_000 or self.secrets_present(raw)
        if private:
            self.protect_tool_result(tool_id)
            return tool
        if isinstance(update.get("locations"), list):
            tool["locations"] = [{**self.text_fields(obj(item), ("path",)), **self.numbers(obj(item), ("line",))}
                                 for item in items(update["locations"], 32)]
        if isinstance(update.get("content"), list):
            projected = []
            for item in map(obj, items(update["content"], 32)):
                kind = item.get("type")
                if kind == "content":
                    block = self.block(item.get("content"))
                    if block.get("type") == "text":
                        block["text"] = self.clean(block["text"], 2000)
                elif kind == "diff":
                    block = {"type": kind, **self.text_fields(item, ("path", "oldText", "newText"), 2000)}
                elif kind == "terminal":
                    block = {"type": kind, **self.text_fields(item, ("terminalId",))}
                else:
                    continue
                if block:
                    projected.append(block)
            tool["content"] = projected
            tool["output"] = self.clean("\n".join(block.get("text", "") for block in projected), 8000)
        return tool

    def options(self, options):
        def choice(item):
            return self.text_fields(obj(item), ("value", "name", "description"))

        self.config_options = []
        for option in map(obj, items(options, 64)):
            entry = self.text_fields(option, ("id", "name", "description", "category", "type", "currentValue"))
            if type(option.get("currentValue")) is bool:
                entry["currentValue"] = option["currentValue"]
            if isinstance(option.get("options"), list):
                entry["options"] = [
                    {**self.text_fields(value, ("group", "name")), "options": list(map(choice, items(value["options"])))}
                    if isinstance(value.get("options"), list) else choice(value)
                    for value in map(obj, items(option["options"]))
                ]
            if entry.get("id"):
                self.config_options.append(entry)

    def setup(self, result):
        if "configOptions" in result and not self.config_updated:
            self.options(result["configOptions"])
        modes = obj(result.get("modes"))
        if modes:
            self.mode = {**self.text_fields(modes, ("currentModeId",)), **self.mode,
                         "availableModes": [self.text_fields(obj(mode), ("id", "name", "description"))
                                            for mode in items(modes.get("availableModes"))]}
        models = obj(result.get("models"))
        if models:
            self.models = {**self.text_fields(models, ("currentModelId",)),
                           "availableModels": [self.text_fields(obj(model), ("modelId", "name", "description"))
                                               for model in items(models.get("availableModels"))]}
        self.session_info(obj(result.get("sessionInfo")), initial=True)

    def session_info(self, update, initial=False):
        info = self.text_fields(update, ("title", "updatedAt", "cwd"))
        meta = goose_meta(update)
        if "activeRunId" in meta:
            info["activeRunId"] = message_id(meta["activeRunId"])
        queued = message_id(obj(meta.get("queuedSteer")).get("messageId"))
        if queued:
            info["queuedMessageId"] = queued
        self.info = {**info, **self.info} if initial else {**self.info, **info}

    def apply(self, method, update, local_user=None):
        kind = update.get("sessionUpdate")
        if isinstance(kind, str) and kind in MESSAGE_KINDS:
            return self.chunk(kind, update, local_user)
        if isinstance(kind, str) and kind in TOOL_KINDS:
            self.tool_update(update, local_user)
        elif kind == "agent_thought_chunk":
            content = obj(update.get("content"))
            text = content.get("text")
            if content.get("type") == "text" and isinstance(text, str) and text:
                row = self.chunk("agent_message_chunk", {**update, "content": {"type": "text", "text": ""}}, None)
                row["thought"] = self.clean(row.get("thought", "") + text, 64_000)
                self.remember(self.thoughts, native_key(row) or row["id"], row["thought"])
                return row
        elif kind == "usage_update":
            fields = ("used", "size", "contextLimit", "accumulatedInputTokens", "accumulatedOutputTokens",
                      "accumulatedCost")
            usage = self.numbers(update, fields)
            usage["cost"] = self.numbers(obj(update.get("cost")), ("amount",))
            usage["cost"].update(self.text_fields(obj(update.get("cost")), ("currency",), 16))
            self.usage["goose" if method.startswith("_goose/") else "standard"] = usage
            self.context_usage.update(usage)
        elif kind == "message_usage":
            usage = obj(update.get("usage"))
            fields = ("inputTokens", "outputTokens", "totalTokens", "cacheReadTokens", "cacheWriteTokens",
                      "cost", "elapsedMs", "timeToFirstTokenMs")
            key = message_id(update.get("messageId"))
            self.context_usage.message(key, {
                **self.numbers(usage, fields), **self.text_fields(usage, ("costSource",), 64),
                "isCompaction": usage.get("isCompaction") is True,
            })
            if key:
                value = self.context_usage.message_inference[key]
                self.remember(self.message_usage, key, value)
                if row := self.by_message.get(("goose", key)):
                    row["message_usage"] = value
        elif kind == "session_info_update":
            self.session_info(update)
        elif kind == "config_option_update":
            self.config_updated = True
            self.options(update.get("configOptions"))
        elif kind == "current_mode_update":
            self.mode.update(self.text_fields(update, ("currentModeId",)))
        elif kind == "available_commands_update":
            self.commands = [command_fields(command, self.clean)
                             for command in map(obj, items(update.get("availableCommands"), 512))]
        elif kind == "plan":
            self.plan = [self.text_fields(obj(entry), ("content", "priority", "status"))
                         for entry in items(update.get("entries"))]
        elif kind == "status_message":
            self.status.append(self.text_fields(obj(update.get("status")), ("type", "message"), 4000))
        elif kind == "live_voice_interaction_ended":
            self.voice = self.text_fields(update, ("interactionId", "outcome"))
        else:
            name = self.clean(kind, 64) if isinstance(kind, str) and len(kind) <= 64 else "<other>"
            if name not in self.unknown and len(self.unknown) >= 31:
                name = "<other>"
            self.unknown[name] = min(self.unknown[name] + 1, 65535)
        return None

    def snapshot(self):
        return {"config_options": self.config_options, "mode": self.mode, "models": self.models,
                "commands": self.commands, "plan": self.plan, "info": self.info, "usage": self.usage,
                "status": list(self.status), "thoughts": self.thoughts, "message_usage": self.message_usage,
                "live_voice": self.voice, "unknown_updates": dict(self.unknown)}
