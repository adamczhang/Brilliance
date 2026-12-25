"""Goose 1.62 extension configuration and scoped session inventory."""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import goose_computer_use as computer_use
from attachments import GooseError
from user_data import checked_path


CATALOG_VERSION = 1
# Goose v1.62.0 desktop built-in catalog and core platform registrations.
CATALOG = {
    "memory": ("Memory", "Save and recall project notes. When enabled, user-wide notes can be sent to the selected model.", "native"),
    "tutorial": ("Tutorial", "Follow offline guides to build a game or an MCP extension.", "native"),
    "todo": ("Todo", "Keep a task list for the current chat.", "platform"),
    "developer": ("Developer", "Read and change files and run commands in the working folder.", "platform"),
}
PREFIX = "_goose/unstable/"
# A Sandbox chat's mode: Chat (the default for new chats) is a plain chat with Goose's four default extensions
# left out (since 2026-12-13); Agent keeps Goose's configured extensions. Recipes and schedules keep their
# own extension settings. On MiniCPM5-2B the first turn is 5,932 prompt tokens without them, 8,360 with them.
CHAT_MODE = "chat"
AGENT_MODE = "agent"
CHAT_MODE_DROPS = ("developer", "summon", "tom", "extensionmanager")
KEY = re.compile(r"[a-z0-9_-]{1,128}")
ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
HEADER = re.compile(r"[!#$%&'*+.^_0-9A-Za-z`|~-]{1,128}")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
SENSITIVE_ARG = re.compile(r"(^|[-_.])(?:token|password|passwd|secret|api[-_]?key|authorization)(?:=|$)", re.I)
REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]{0,127})\}")


def mapping(value):
    return value if isinstance(value, dict) else {}


def sequence(value):
    return value if isinstance(value, list) else []


def field(value, label, limit, *, empty=False, strip=True):
    if isinstance(value, str):
        value = value.strip() if strip else value
        if len(value) <= limit and (empty or value) and not CONTROL.search(value):
            return value
    raise ValueError(f"Enter a valid {label} (up to {limit} characters).")


def checked_url(value, label="HTTP endpoint"):
    value = field(value, label, 2048)
    try:
        url = urlsplit(value)
        if (url.scheme in ("http", "https") and url.hostname and not url.username and not url.password
                and "@" not in url.netloc and "\\" not in value and not url.fragment and not url.query
                and (url.port is None or 1 <= url.port <= 65535)
                and not any(char.isspace() for char in value)):
            return value
    except ValueError:
        pass
    raise ValueError(f"Enter an HTTP or HTTPS {label} without credentials, a query, or a fragment.")


def extension_key(name):
    return "".join(char.lower() if char.isascii() and (char.isalnum() or char in "_-") else "_"
                   for char in name if not char.isspace())


def checked_key(value):
    if not isinstance(value, str) or not KEY.fullmatch(value):
        raise ValueError("Choose a listed extension.")
    return value


def named_values(value, kind, pattern):
    if not isinstance(value, list) or len(value) > 32:
        raise ValueError(f"Enter up to 32 {kind}.")
    values = {}
    used = set()
    for item in value:
        item = mapping(item)
        name, value = item.get("name"), item.get("value", "")
        if not isinstance(name, str) or not pattern.fullmatch(name) or name.lower() in used:
            raise ValueError(f"Use unique, valid names for {kind}.")
        used.add(name.lower())
        values[name] = field(value, "secret value", 4096, empty=True, strip=False)
    return values


def validate_extension(body):
    transport = body.get("transport")
    if transport not in ("stdio", "http"):
        raise ValueError("Choose stdio or Streamable HTTP.")
    name = field(body.get("name"), "extension name", 64)
    key = checked_key(extension_key(name))
    if key == computer_use.KEY:
        raise ValueError("Add DeepSeek Computer Use from an Agent chat’s Extensions instead.")
    timeout = body.get("timeout")
    if type(timeout) is not int or not 1 <= timeout <= 3600:
        raise ValueError("Enter a timeout from 1 to 3600 seconds.")
    saved = {"type": "stdio" if transport == "stdio" else "streamable_http", "name": name,
             "description": field(body.get("description", ""), "description", 240, empty=True),
             "timeout": timeout}
    if transport == "stdio":
        args = body.get("args")
        if not isinstance(args, list) or len(args) > 64:
            raise ValueError("Enter up to 64 command arguments.")
        saved["cmd"] = field(body.get("command"), "executable", 1024)
        if '"' in saved["cmd"] or ("/" in saved["cmd"] and saved["cmd"].endswith("/")):
            raise ValueError("Enter an executable path without quotes or command-line arguments.")
        saved["args"] = [field(arg, "argument", 2048, empty=True, strip=False) for arg in args]
        values = named_values(body.get("env", []), "environment keys", ENV_KEY)
        if any(key.upper().startswith(("GOOSE_", "BRILLIANCE_", "OPENAI_")) and value
               for key, value in values.items()):
            raise ValueError("Use dedicated extension credential names for new values.")
        saved["env_keys"] = list(values)
    else:
        saved["uri"] = checked_url(body.get("endpoint"), "MCP endpoint")
        values = named_values(body.get("headers", []), "HTTP headers", HEADER)
    return key, saved, values


def wire_extension(raw):
    kind = raw["type"]
    common = {key: raw[key] for key in ("description", "timeout", "bundled", "available_tools")
              if raw.get(key) is not None}
    if kind in ("platform", "builtin"):
        return {"type": kind, "name": raw["name"], **common}
    if kind == "stdio":
        # Goose 1.62's ACP stdio server requires an env array. Values are
        # stored separately and resolved by name via envKeys.
        server = {"type": "stdio", "name": raw["name"], "command": raw["cmd"], "args": raw.get("args", []), "env": []}
    else:
        server = {"type": "http", "name": raw["name"], "url": raw["uri"], "headers": [
            {"name": key, "value": value} for key, value in raw["headers"].items()
        ]}
    return {"type": "mcp", "server": server, "envKeys": raw.get("env_keys", []), **common}


def managed_key(key, wire):
    normalized = extension_key(key)
    if wire.get("bundled") is True and normalized in ("memory", "tutorial"):
        return normalized
    return key


def display_extension(entry, *, key_field):
    wire = mapping(entry.get("extension"))
    server = mapping(wire.get("server"))
    kind = server.get("type") if wire.get("type") == "mcp" else wire.get("type")
    # The native ACP peer lists MCP servers without a transport tag. Its
    # supported stdio and Streamable HTTP entries carry distinct fields.
    if kind is None and wire.get("type") == "mcp":
        if isinstance(server.get("command"), str):
            kind = "stdio"
        elif isinstance(server.get("url"), str):
            kind = "http"
    key = entry.get(key_field)
    if kind not in ("stdio", "http", "builtin", "platform") or not isinstance(key, str):
        return None
    key = managed_key(key, wire)
    catalog = CATALOG.get(key) if kind in ("builtin", "platform") or wire.get("bundled") is True else None
    name = catalog[0] if catalog else wire.get("display_name") or server.get("name") or wire.get("name") or key
    description = wire.get("description") or (catalog[1] if catalog else "")
    if catalog and catalog[2] == "native" and wire.get("bundled") is True:
        description = catalog[1]
    row = {"key": key, "name": name, "transport": kind, "description": description,
           "timeout": wire.get("timeout") or 300}
    if kind == "stdio":
        args = sequence(server.get("args"))
        # Legacy command lines sometimes used inline credentials. Preserve such
        # arguments in native settings and accept replacements via the form.
        private_args = any(SENSITIVE_ARG.search(arg) or "://" in arg and "@" in arg
                           for arg in args if isinstance(arg, str))
        row.update(command=server.get("command") or "", args=None if private_args else args,
                   env_keys=[key for key in sequence(wire.get("envKeys")) if isinstance(key, str)])
    if kind == "http":
        try:
            endpoint = checked_url(server.get("url"), "MCP endpoint")
        except ValueError:
            endpoint = ""
        row.update(endpoint=endpoint, header_names=[
            header["name"] for header in sequence(server.get("headers"))
            if isinstance(header, dict) and isinstance(header.get("name"), str)])
    return row


class GooseExtensions:
    def __init__(self):
        self.consent_key = secrets.token_bytes(32)

    @staticmethod
    def request(acp, method, params=None, timeout=12):
        try:
            return mapping(acp.request(PREFIX + method, params or {}, timeout))
        except (OSError, GooseError):
            # ACP data can contain an echoed command, HTTP headers or credentials.
            raise GooseError("Goose could not complete the extension operation. Check the extension configuration.") from None

    def catalog(self, acp):
        version = getattr(acp, "goose_version", None)
        return [{"id": key, "name": name, "description": description, "source": source,
                 "available": version == "1.62.0"}
                for key, (name, description, source) in CATALOG.items()]

    def config_entries(self, acp):
        result = self.request(acp, "config/extensions/list")
        entries = {}
        for entry in sequence(result.get("extensions")):
            if not isinstance(entry, dict) or not isinstance(entry.get("configKey"), str):
                continue
            key = managed_key(entry["configKey"], mapping(entry.get("extension")))
            if key in entries:
                raise GooseError("Goose has more than one saved entry with that extension ID.")
            entries[key] = entry
        return entries, result

    @staticmethod
    def native_command(key):
        script = Path(__file__).resolve().with_name("goose_native_mcp.py")
        args = ["-I", "-B", "-u", str(script), key]
        if key == "memory":
            # Goose 1.62 uses etcetera's Windows strategy, independent of
            # GOOSE_PATH_ROOT. ACP receives a filtered environment.
            roaming = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
            args.append(str(roaming / "Block/goose/config/memory"))
        return {"type": "stdio", "cmd": sys.executable, "args": args}

    def rebind(self, entries):
        changed = False
        for item in entries:
            if not isinstance(item, dict) or item.get("bundled") is not True or item.get("type") != "stdio":
                continue
            name = item.get("name")
            if not isinstance(name, str):
                continue
            key = extension_key(name)
            if key not in ("memory", "tutorial"):
                continue
            target = self.native_command(key)
            args = item.get("args")
            legacy = (isinstance(args, list) and len(args) == 2 and args[0] == "mcp"
                      and isinstance(args[1], str) and extension_key(args[1]) == key
                      and Path(str(item.get("cmd", ""))).name.lower() == "goose.exe")
            ours = (isinstance(args, list) and len(args) == len(target["args"]) and args[:3] == ["-I", "-B", "-u"]
                    and isinstance(args[3], str) and Path(args[3]).name.lower() == "goose_native_mcp.py"
                    and isinstance(args[4], str) and extension_key(args[4]) == key)
            if (legacy or ours) and (item.get("cmd") != target["cmd"] or args != target["args"]):
                item.update(target)
                changed = True
        return changed

    def migrate(self, acp):
        raw = mapping(self.request(acp, "config/read", {"key": "extensions", "isSecret": False}).get("value"))
        if self.rebind(raw.values()):
            self.write_extensions(acp, raw)

    def migrate_session(self, root, session_id):
        # ACP 1.62 session/load ignores enabledExtensions and launches its own
        # saved commands before returning. Rebind only that session while its
        # store is exclusively leased, before starting ACP. Never replay tools.
        path = checked_path(root, "data", "sessions", "sessions.db")
        if not path.is_file():
            return
        for suffix in ("-journal", "-wal", "-shm"):
            checked_path(path.parent, path.name + suffix)
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=2)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                if not any(column[1] == "extension_data" for column in db.execute("PRAGMA table_info(sessions)")):
                    return
                row = db.execute("SELECT extension_data FROM sessions WHERE id=?", (session_id,)).fetchone()
                if not row or not row[0]:
                    return
                data = json.loads(row[0])
                items = mapping(mapping(data).get("enabled_extensions.v0")).get("extensions")
                if self.rebind(sequence(items)):
                    updated = json.dumps(data, ensure_ascii=False, allow_nan=False)
                    change = db.execute("UPDATE sessions SET extension_data=? WHERE id=? AND extension_data=?",
                                        (updated, session_id, row[0]))
                    if change.rowcount != 1:
                        raise GooseError("Saved extensions changed. Reopen this chat.")
        except (sqlite3.Error, ValueError, TypeError, RecursionError):
            raise GooseError("Could not verify the saved extension paths. Reopen this chat.") from None

    def public_config(self, acp):
        entries, result = self.config_entries(acp)
        rows = []
        for entry in entries.values():
            row = display_extension(entry, key_field="configKey")
            if row:
                row.update(enabled=entry.get("enabled") is True)
                row["available"] = True
                if row["key"] in CATALOG and mapping(entry.get("extension")).get("bundled") is True:
                    row["catalog_id"] = row["key"]
                rows.append(row)
        warnings = ["Legacy SSE extensions require migration to Streamable HTTP."
                    ] if result.get("warnings") else []
        return {"extensions": rows, "warnings": warnings, "catalog": self.catalog(acp),
                "catalog_version": CATALOG_VERSION}

    @staticmethod
    def raw_entry(raw, key):
        found = [name for name, value in raw.items() if isinstance(name, str) and
                 extension_key(mapping(value).get("name") or name) == key]
        if len(found) > 1:
            raise ValueError("Goose has more than one saved entry with that extension ID.")
        return found[0] if found else key

    def write_extensions(self, acp, raw):
        self.request(acp, "config/upsert", {"key": "extensions", "value": raw, "isSecret": False})

    def change_config(self, acp, body):
        action, key = body["action"], body.get("key")
        raw = mapping(self.request(acp, "config/read", {"key": "extensions", "isSecret": False}).get("value"))
        if action == "extension-install":
            key = checked_key(key)
            card = next((item for item in self.catalog(acp) if item["id"] == key), None)
            if not card or not card["available"]:
                raise ValueError("This bundled extension is unavailable in the current Goose runtime.")
            if self.raw_entry(raw, key) in raw:
                raise ValueError("This extension is already installed.")
            item = {"type": "platform", "name": key, "description": card["description"], "bundled": True}
            if card["source"] == "native":
                item.update(self.native_command(key), timeout=60)
            self.request(acp, "config/extensions/add", {"extension": wire_extension(item), "enabled": False})
            self.verify_entry(acp, key, enabled=False)
            return
        if action == "extension-save":
            self.save_config(acp, body, raw)
            return
        key = checked_key(key)
        raw_key = self.raw_entry(raw, key)
        old = raw.get(raw_key)
        configured = self.config_entries(acp)[0].get(key)
        if not isinstance(old, dict) or not configured:
            raise ValueError("This extension is no longer installed.")
        if action == "extension-remove":
            if raw_key == key:
                self.request(acp, "config/extensions/remove", {"configKey": key})
            else:
                del raw[raw_key]
                self.write_extensions(acp, raw)
            if key in self.config_entries(acp)[0]:
                raise GooseError("Goose did not remove the saved extension.")
        elif action == "extension":
            enabled = body.get("enabled")
            if type(enabled) is not bool:
                raise ValueError("Choose whether the extension is enabled by default.")
            if enabled and key == computer_use.KEY:
                raise ValueError("Computer Use cannot be a default extension. Add it in an Agent chat.")
            # Goose's specialized toggle reserializes the known schema and
            # drops unknown fields. Commit a surgical update through config/upsert.
            old["enabled"] = enabled
            self.write_extensions(acp, raw)
            self.verify_entry(acp, key, enabled=enabled)

    def verify_entry(self, acp, key, *, enabled):
        entry = self.config_entries(acp)[0].get(key)
        if not entry or entry.get("enabled") is not enabled:
            raise GooseError("Goose did not save the requested extension state.")
        return entry

    def save_config(self, acp, body, raw):
        key, item, values = validate_extension(body)
        previous = body.get("key")
        raw_key = self.raw_entry(raw, key)
        old = raw.get(raw_key)
        if previous is None:
            if key in CATALOG or old is not None:
                raise ValueError("Choose an unused extension name.")
        elif (checked_key(previous) != key or not isinstance(old, dict)
              or old.get("type") != item["type"] or old.get("bundled") is True):
            raise ValueError("Keep the existing extension name and transport, or create a new extension.")
        enabled = mapping(old).get("enabled") is True
        new_header_keys = []
        try:
            if item["type"] == "stdio":
                previous_args = mapping(old).get("args", [])
                if body.get("keep_args") is True and old is not None:
                    item["args"] = previous_args
                for name, value in values.items():
                    if value:
                        self.request(acp, "config/upsert", {"key": name, "value": value, "isSecret": True})
            else:
                self.merge_headers(acp, item, mapping(old), values, new_header_keys)
            if old is None:
                self.request(acp, "config/extensions/add", {"extension": wire_extension(item), "enabled": False})
            else:
                raw[raw_key] = {**old, **item, "enabled": enabled}
                self.write_extensions(acp, raw)
        except (OSError, GooseError):
            for name in new_header_keys:
                try:
                    self.request(acp, "config/remove", {"key": name, "isSecret": True})
                except GooseError:
                    pass
            raise GooseError("Goose could not save the extension. Check the connection settings and retry.") from None
        self.verify_entry(acp, key, enabled=enabled)

    def merge_headers(self, acp, item, old, values, written):
        previous = {name.lower(): value for name, value in mapping(old.get("headers")).items()}
        previous_keys = {match.group(1) for value in previous.values() if isinstance(value, str)
                         for match in REFERENCE.finditer(value)}
        kept = [key for key in sequence(old.get("env_keys")) if key not in previous_keys]
        headers = {}
        for name, value in values.items():
            if value:
                key = "BRL_MCP_HEADER_" + secrets.token_hex(16).upper()
                self.request(acp, "config/upsert", {"key": key, "value": value, "isSecret": True})
                written.append(key)
                headers[name] = "${" + key + "}"
                kept.append(key)
            elif name.lower() in previous:
                headers[name] = previous[name.lower()]
                kept.extend(match.group(1) for match in REFERENCE.finditer(headers[name]))
            else:
                raise ValueError(f"Enter a value for {name}.")
        item.update(headers=headers, env_keys=list(dict.fromkeys(kept)))

    def session_entries(self, acp, session_id, timeout=12):
        response = self.request(acp, "session/extensions/list", {"sessionId": session_id}, timeout)
        entries = response.get("extensions")
        if not isinstance(entries, list):
            raise GooseError("Goose did not return a live extension inventory.")
        live = {}
        for entry in entries:
            row = display_extension(mapping(entry), key_field="extensionKey")
            if not row or not row["key"] or row["key"] in live:
                raise GooseError("Goose returned an incomplete live extension inventory.")
            live[row["key"]] = row
        return live

    def after_failure(self, acp, session_id, message):
        try:
            return self.session_entries(acp, session_id, 5), message
        except GooseError:
            return {}, message + " The live extension list is unknown."

    def drop(self, acp, session_id, keys, live, restore=None):
        """Remove extensions from a session (Chat mode) and return the verified live set.

        `restore`, when given, collects each removed extension's setup so a switch to Agent can add it back."""
        try:
            removing = set(keys).intersection(live)
            if restore is not None and removing:
                listed = self.request(acp, "session/extensions/list", {"sessionId": session_id}, 5)
                setups = {entry["extensionKey"]: entry["extension"] for entry in sequence(listed.get("extensions"))
                          if isinstance(entry, dict) and entry.get("extensionKey") in keys
                          and isinstance(entry.get("extension"), dict)}
                if setups.keys() != removing:
                    raise GooseError("The default extensions changed before removal.")
                restore.update(setups)
            for key in keys:
                if key in live:
                    self.request(acp, "session/extensions/remove", {"sessionId": session_id, "extensionKey": key})
            live = self.session_entries(acp, session_id, 5)
        except GooseError:
            return self.after_failure(acp, session_id, "Goose could not turn off the tools for this Chat-mode chat.")
        if any(key in live for key in keys):
            return live, "Goose kept some tools in this Chat-mode chat. Open Extensions to remove them."
        return live, ""

    def restore(self, acp, session_id, keys, live, saved, installed):
        """Add Goose's default extensions back to a session (a switch to Agent) and return the verified live set.

        Each comes back with the setup Chat mode removed (`saved`). Otherwise Goose's saved entry is used if it
        is enabled, and a default extension with no saved entry is Goose's built-in platform extension."""
        required = {key for key in keys if key in live}
        wanted = []
        for key in keys:
            if key in live:
                continue
            entry = installed.get(key)
            wire = saved.get(key) or (entry["extension"] if entry else {"type": "platform", "name": key})
            if key in saved or not entry or entry.get("enabled") is True:
                required.add(key)
                wanted.append((key, wire))
        try:
            for key, wire in wanted:
                configured_timeout = wire.get("timeout")
                timeout = min(3600, configured_timeout) if type(configured_timeout) is int and configured_timeout > 0 else 300
                self.request(acp, "session/extensions/add", {"sessionId": session_id, "extension": wire}, timeout + 5)
            live = self.session_entries(acp, session_id, 5)
        except GooseError:
            return self.after_failure(acp, session_id, "Goose could not turn the tools back on for this chat.")
        if any(key not in live for key in required):
            return live, "Goose did not turn all the tools back on for this chat. Open Extensions to add them."
        return live, ""

    def initial(self, acp, session_id, result):
        failed = {extension_key(item["name"]) for item in sequence(mapping(result.get("_meta")).get("extensionResults"))
                  if isinstance(item, dict) and isinstance(item.get("name"), str) and item.get("success") is False}
        try:
            live = self.session_entries(acp, session_id, 5)
        except GooseError:
            return {}, failed, "Goose could not verify the extensions loaded for this chat."
        # A saved launch ticket is inert. Remove its stale inventory entry
        # before the first prompt so the user can opt in again.
        if computer_use.KEY in live:
            live, error = self.drop(acp, session_id, (computer_use.KEY,), live)
            if error:
                raise GooseError("Goose could not detach saved Computer Use. Reopen this chat.")
        failed.discard(computer_use.KEY)
        return live, failed, ""

    def consent(self, session_id, key, wire):
        payload = json.dumps([session_id, key, wire], sort_keys=True, separators=(",", ":")).encode()
        return hmac.new(self.consent_key, payload, hashlib.sha256).hexdigest()

    def computer_use_offer(self, session, installed):
        if computer_use.KEY in installed:
            return {"unavailable": "Remove the conflicting dsh_cua entry in Goose settings first."}
        path, reason = computer_use.offer(session)
        if reason:
            return {"unavailable": reason}
        scope = [path, session.acp.generation, session.extension_revision, session.provider, session.model]
        return {"command": path, "consent": self.consent(session.session_id, computer_use.KEY, scope)}

    def inventory(self, session, settings_acp):
        installed, _ = self.config_entries(settings_acp)
        live = self.session_entries(session.acp, session.session_id)
        available, active = [], []
        for key, item in installed.items():
            if key == computer_use.KEY:
                continue
            if key in live and key not in session.extension_failures:
                continue
            row = display_extension(item, key_field="configKey")
            if row:
                row["consent"] = self.consent(session.session_id, key, item["extension"])
                available.append(row)
        for key, row in live.items():
            if key == computer_use.KEY:
                # Do not display the interpreter or the ephemeral launch ticket.
                row = {"key": key, "name": computer_use.NAME, "transport": "stdio",
                       "command": "dsh", "args": computer_use.PROFILE}
            active.append({**row, "loaded": key not in session.extension_failures})
        return {"active": active, "available": available, "failed": sorted(session.extension_failures),
                "computer_use": None if computer_use.KEY in live else self.computer_use_offer(session, installed),
                "revision": session.extension_revision}

    def change_live(self, session, body, installed):
        key = checked_key(body.get("key"))
        params = {"sessionId": session.session_id}
        if body.get("action") == "add" and key == computer_use.KEY:
            offer = self.computer_use_offer(session, installed)
            if offer.get("unavailable"):
                raise ValueError(offer["unavailable"])
            consent = body.get("consent")
            if (body.get("confirmed") is not True or not isinstance(consent, str) or not consent.isascii()
                    or not hmac.compare_digest(offer["consent"], consent)
                    or key in self.session_entries(session.acp, session.session_id)):
                raise ValueError("Review Computer Use in this Agent chat and confirm again.")
            with computer_use.launch_ticket() as ticket:
                wire = computer_use.extension(offer["command"], ticket)
                # A timeout may mean the helper started but the acknowledgement
                # was lost. Block prompts until a verified change or a reopen.
                with session.chat.lock:
                    session.computer_use_error = ("Computer Use is unverified. Remove it in Extensions "
                                                  "or reopen this chat before sending.")
                try:
                    self.request(session.acp, "session/extensions/add", {**params, "extension": wire}, 35)
                except GooseError:
                    raise GooseError("Check the DSH installation and MCP form support. " +
                                     session.computer_use_error) from None
            return
        if body.get("action") == "add":
            entry = installed.get(key)
            if not entry:
                raise ValueError("This extension is no longer installed.")
            wire = entry["extension"]
            consent = body.get("consent")
            if (not isinstance(consent, str) or not consent.isascii()
                    or not hmac.compare_digest(self.consent(session.session_id, key, wire), consent)):
                raise ValueError("The extension setup changed. Review it again before adding.")
            configured_timeout = wire.get("timeout")
            timeout = min(3600, configured_timeout) if type(configured_timeout) is int and configured_timeout > 0 else 300
            self.request(session.acp, "session/extensions/add", {**params, "extension": wire}, timeout + 5)
        elif body.get("action") == "remove":
            self.request(session.acp, "session/extensions/remove", {**params, "extensionKey": key})
        else:
            raise ValueError("Choose Add or Remove.")
