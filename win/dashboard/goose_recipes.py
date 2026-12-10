"""The managed Goose recipe library and its native ACP v1.62.0 contract."""

import hashlib
import json
import math
import os
import re
import secrets
import time
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import TypedDict
from urllib.parse import urlsplit

from goose_acp import Acp, AcpRemoteError, PREFIX, initialize
from user_data import checked_path, disk_lock


MAX_RECIPE = 192 * 1024
MAX_LINK = 512 * 1024
MAX_FILES = 256
RECIPE_ID = re.compile(r"[0-9a-f]{16}")
SHORTCUT = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
LINK_PAYLOAD = re.compile(r"(?:[A-Za-z0-9_+\-/=]|%[0-9a-fA-F]{2})+")
TEMPLATE_INCLUDES = re.compile(r"\{%[-+]?\s*(?:include|extends|import|from)\b")
# The alias is omitted from Goose's discovery response. Reserve the tagged built-ins
# as well, since discovery can be disabled in native configuration.
BUILTINS = {"prompts", "prompt", "compact", "summarize", "clear", "skills", "doctor", "goal", "grind", "status"}
EXTENSION_PRIVATE = {"envs", "headers", "env_keys", "client_id", "client_secret_key", "args", "cwd", "socket"}
EXTENSION_PUBLIC = {"type", "name", "description", "display_name", "timeout", "bundled",
                    "available_tools", "cmd", "uri", "scopes"}
CORE_FIELDS = {"title", "description", "instructions", "prompt", "activities", "parameters", "extensions", "response"}


class RecipeDto(TypedDict, total=False):
    version: str
    title: str
    description: str
    instructions: str
    prompt: str
    activities: list[str]
    extensions: list[dict]
    parameters: list[dict]
    settings: dict
    response: dict
    author: dict
    sub_recipes: list[dict]
    retry: dict


@dataclass(frozen=True)
class RecipeSnapshot:
    id: str
    digest: str
    recipe: RecipeDto = field(repr=False)
    path: Path = field(repr=False)
    shortcut: str = ""


def recipe_root(goose_root):
    """Native save uses the library child's config/recipes directory."""
    path = checked_path(goose_root, "recipe-library", "config", "recipes")
    if os.pathsep in str(path):
        raise ValueError("Choose Brilliance user data without the Goose recipe path separator.")
    return path


def text(value, label, maximum):
    try:
        if isinstance(value, str) and len(value.encode("utf-8")) <= maximum and "\0" not in value:
            return value
    except UnicodeError:
        pass
    raise ValueError(f"Enter {label} of at most {maximum:,} UTF-8 bytes.")


def bounded_json(value):
    remaining = 20_000

    def check(item, depth=0):
        nonlocal remaining
        remaining -= 1
        if depth > 24 or remaining < 0:
            raise ValueError("The recipe definition is too complex.")
        if isinstance(item, dict):
            for key, child in item.items():
                text(key, "a field name", 1024)
                check(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                check(child, depth + 1)
        elif isinstance(item, str):
            text(item, "a recipe field", MAX_RECIPE)
        elif (type(item) is float and not math.isfinite(item)) or (
                type(item) is int and item.bit_length() > 64):
            raise ValueError("The recipe contains an invalid number.")
        elif item is not None and type(item) not in (bool, int, float):
            raise ValueError("The recipe contains an invalid value.")

    check(value)
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_RECIPE:
        raise ValueError("The recipe definition exceeds 192 KiB.")
    return encoded


def sub_recipe_path(value):
    """Check portable relative paths without opening dependencies."""
    if not isinstance(value, str) or not value or ":" in value:
        return False
    path = PureWindowsPath(value)
    return (not path.anchor and ".." not in path.parts and len(path.parts) > 0
            and path.suffix.lower() in (".yaml", ".yml", ".json")
            and all(part.rstrip(" .") == part and not re.search(r'[<>"|?*\x00-\x1f]', part)
                    and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", part.split(".")[0], re.I)
                    for part in path.parts))


def validate_recipe(recipe) -> RecipeDto:
    if not isinstance(recipe, dict):
        raise ValueError("Expected a Goose recipe definition.")
    bounded_json(recipe)
    if not text(recipe.get("title"), "a recipe title", 160).strip():
        raise ValueError("Enter a recipe title.")
    text(recipe.get("description"), "a description", 4096)
    for key in ("instructions", "prompt"):
        if recipe.get(key) is not None:
            text(recipe[key], key, MAX_RECIPE)
    if not any((recipe.get(key) or "").strip() for key in ("instructions", "prompt")):
        raise ValueError("Enter instructions or an initial prompt.")
    for key, maximum in (("parameters", 32), ("activities", 64), ("extensions", 32), ("sub_recipes", 32)):
        items = recipe.get(key)
        if items is not None and (not isinstance(items, list) or len(items) > maximum):
            raise ValueError(f"Enter at most {maximum} {key.replace('_', ' ')}.")
    for item in recipe.get("activities") or []:
        text(item, "an activity", 4096)
    for key in ("parameters", "extensions", "sub_recipes"):
        if any(not isinstance(item, dict) for item in recipe.get(key) or []):
            raise ValueError(f"Enter valid {key.replace('_', ' ')} definitions.")
    for key in ("settings", "response", "author", "retry"):
        if recipe.get(key) is not None and not isinstance(recipe[key], dict):
            raise ValueError(f"Enter a valid {key} object.")
    for child in recipe.get("sub_recipes") or []:
        if not sub_recipe_path(child.get("path")):
            raise ValueError("Use a relative YAML or JSON path inside the recipe library for each sub-recipe.")
    for extension in recipe.get("extensions") or []:
        if extension.get("type") not in ("builtin", "platform", "stdio", "streamable_http"):
            raise ValueError("Choose a supported Goose recipe extension type.")
        if not text(extension.get("name"), "an extension name", 160).strip():
            raise ValueError("Enter an extension name.")
        if extension["type"] == "streamable_http":
            endpoint = urlsplit(text(extension.get("uri"), "an extension URL", 4096))
            if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None:
                raise ValueError("Use an HTTP or HTTPS extension URL without embedded credentials.")
    return recipe


def public_extension(extension):
    result = {key: value for key, value in extension.items() if key in EXTENSION_PUBLIC}
    if "uri" in result:
        endpoint = urlsplit(result["uri"])
        result["uri"] = endpoint._replace(query="", fragment="").geturl()
    return result


def editor_fields(recipe):
    editable = {key: deepcopy(value) for key, value in recipe.items() if key in CORE_FIELDS}
    if recipe.get("extensions") is not None:
        editable["extensions"] = [public_extension(extension) for extension in recipe["extensions"]]
    settings = recipe.get("settings") or {}
    for key in ("goose_provider", "goose_model"):
        if key in settings:
            editable[key] = settings[key]
    return editable


def apply_fields(recipe, fields):
    if not isinstance(fields, dict) or fields.keys() - CORE_FIELDS - {"goose_provider", "goose_model"}:
        raise ValueError("Choose editable recipe fields.")
    bounded_json(fields)
    result = deepcopy(recipe)
    for key, value in fields.items():
        if key in ("goose_provider", "goose_model"):
            settings = result.get("settings") or {}
            if value is None or value == "":
                settings.pop(key, None)
            else:
                settings[key] = text(value, "a Goose provider or model ID", 1024)
            if settings:
                result["settings"] = settings
            else:
                result.pop("settings", None)
        elif value is None:
            result.pop(key, None)
        else:
            result[key] = value
    validate_recipe(result)
    if "extensions" in fields:
        originals = recipe.get("extensions") or []
        names = [(extension["type"], extension["name"]) for extension in result.get("extensions") or []]
        if len(set(names)) != len(names):
            raise ValueError("Use distinct names for extensions of the same type.")
        for extension in result.get("extensions") or []:
            matches = [old for old in originals if old.get("type") == extension["type"]
                       and old.get("name") == extension["name"]]
            if len(matches) != 1:
                continue
            old = matches[0]
            public = public_extension(old)
            # Never carry private settings to a changed launcher or endpoint.
            if any(extension.get(key) != public.get(key) for key in ("cmd", "uri")):
                continue
            if any(key in extension for key in ("args", "cwd", "socket")):
                continue
            for key in EXTENSION_PRIVATE & old.keys():
                extension.setdefault(key, old[key])
            if "uri" in old:
                extension["uri"] = old["uri"]
    return validate_recipe(result)


def share_recipe(recipe):
    """Share definitions without local credentials, bindings or launch environment."""
    result = deepcopy(recipe)
    if "extensions" in result:
        result["extensions"] = [public_extension(extension) for extension in result["extensions"]
                                if extension["type"] != "stdio" and not extension.get("socket")]
    for parameter in result.get("parameters") or []:
        parameter.pop("default", None)
        if parameter.get("requirement") == "optional":
            # Goose requires a default for an optional parameter.
            parameter["requirement"] = "required"
    for child in result.get("sub_recipes") or []:
        child.pop("values", None)
    # Tagged retry checks and the failure hook run local shell commands.
    result.pop("retry", None)
    return result


def payload_from_link(link):
    prefix = "goose://recipe?config="
    link = text(link, "a Goose recipe link", MAX_LINK).strip()
    if not link.startswith(prefix) or not LINK_PAYLOAD.fullmatch(link[len(prefix):]):
        raise ValueError("Paste a Goose recipe link starting with goose://recipe?config=.")
    # Keep percent escapes intact for the native legacy Base64 decoder.
    return link[len(prefix):]


def recipe_id(value):
    if not isinstance(value, str) or not RECIPE_ID.fullmatch(value):
        raise ValueError("Choose a saved recipe.")
    return value


def refresh_recipe_paths(acp):
    """Goose replaces the connection's native ID-to-path cache on this request."""
    return acp.request(PREFIX + "recipes/list", {}, 8)


class RecipeLibrary:
    def __init__(self, chat):
        self.chat = chat
        self.imports = OrderedDict()

    @property
    def root(self):
        return recipe_root(self.chat.root)

    @contextmanager
    def connection(self):
        from goose_settings import private_environment, safe_config

        if not self.chat.command:
            raise ValueError(self.chat.missing)
        root = self.root
        profile = root.parent.parent
        checked_path(profile, ".lock")
        with disk_lock(profile):
            root = self.root
            root.mkdir(parents=True, exist_ok=True)
            safe_config(profile)
            checked_path(profile, "config", "config.yaml")
            self.check_files(root)
            acp = Acp(self.chat.command, profile, private_environment(profile, root), lambda *_: None)
            try:
                initialize(acp, 8)
                yield acp
            finally:
                acp.close()

    @staticmethod
    def check_files(root):
        count = 0
        for entry in root.iterdir():
            if entry.suffix.lower() not in (".yaml", ".yml", ".json"):
                continue
            count += 1
            path = checked_path(root, entry.name)
            if not path.is_file() or path.stat().st_size > MAX_RECIPE:
                raise ValueError("The recipe library contains an invalid or oversized recipe file.")
        if count > MAX_FILES:
            raise ValueError("The recipe library exceeds 256 files.")
        return count

    @staticmethod
    def request(acp, method, params=None):
        try:
            return acp.request(PREFIX + "recipes/" + method, params or {}, 8)
        except AcpRemoteError:
            # Native errors may echo user-supplied YAML or credentials. Keep them off HTTP.
            messages = {
                "parse": "Goose could not parse the recipe. Check its YAML, parameters and output schema.",
                "decode": "Goose could not decode a valid recipe from this link.",
                "save": "Goose could not save the recipe. Check its template, parameters and output schema.",
            }
            raise ValueError(messages.get(method, "Goose could not " + method.replace("-", " ") + " the recipe.")) from None

    def managed(self, value):
        if not isinstance(value, str):
            return None
        # Rust canonicalizes the Windows path when creating and enumerating files.
        if os.name == "nt" and re.match(r"^\\\\\?\\[A-Za-z]:\\", value):
            value = value[4:]
        path = Path(value)
        root = self.root
        if (path.parent != root or path.suffix.lower() not in (".yaml", ".yml", ".json")
                or ":" in path.name):
            return None
        path = checked_path(root, path.name)
        return path if path.is_file() else None

    def entries(self, acp):
        items = self.request(acp, "list").get("recipes")
        if not isinstance(items, list):
            raise ValueError("Goose returned an invalid recipe list.")
        entries = {}
        for entry in items:
            path = self.managed(entry.get("file_path"))
            if path is None:
                continue
            identifier = recipe_id(entry.get("id"))
            if identifier in entries:
                raise ValueError("Goose returned a duplicate recipe ID.")
            entries[identifier] = (entry, path)
        return entries

    def notes(self, recipe):
        warnings = []
        children = recipe.get("sub_recipes") or []
        if children:
            warnings.append("Sub-recipes reference separate files relative to the library. Import and sharing carry the references only.")
            for child in children:
                relative = child["path"]
                try:
                    path = checked_path(self.root, *PureWindowsPath(relative).parts)
                    available = path.is_file()
                except (OSError, ValueError):
                    available = False
                if not available:
                    warnings.append(f"Sub-recipe file unavailable in the library: {relative}")
        if recipe.get("retry"):
            warnings.append("This recipe includes advanced retry or success checks. Review them before running.")
        return warnings

    @staticmethod
    def advanced_preview(recipe):
        fields = {}
        if recipe.get("sub_recipes"):
            fields["sub_recipes"] = [{key: value for key, value in child.items() if key != "values"}
                                     for child in recipe["sub_recipes"]]
        if recipe.get("retry"):
            retry = recipe["retry"]
            fields["retry"] = {key: retry[key] for key in ("max_retries", "timeout_seconds", "on_failure_timeout_seconds")
                               if key in retry}
            fields["retry"].update(shell_checks=len(retry.get("checks") or []),
                                   failure_command=bool(retry.get("on_failure")))
        settings = recipe.get("settings") or {}
        advanced_settings = {key: settings[key] for key in ("temperature", "max_turns") if key in settings}
        if advanced_settings:
            fields["settings"] = advanced_settings
        return fields

    def scan(self, acp, recipe):
        return self.request(acp, "scan", {"recipe": recipe}).get("has_security_warnings") is not False

    def parse(self, acp, content):
        if TEMPLATE_INCLUDES.search(content):
            raise ValueError("This YAML needs template includes or inheritance from its original folder. Paste a standalone recipe with those templates expanded.")
        return validate_recipe(self.request(acp, "parse", {"content": content}).get("recipe"))

    def snapshot(self, acp, identifier, entries=None):
        entry = (self.entries(acp) if entries is None else entries).get(recipe_id(identifier))
        if entry is None:
            raise ValueError("The saved recipe is unavailable.")
        item, path = entry
        with path.open("rb") as stream:
            raw = stream.read(MAX_RECIPE + 1)
        if len(raw) > MAX_RECIPE:
            raise ValueError("The recipe file exceeds 192 KiB.")
        # The manifest resolves sub-recipe paths to absolute paths. Parse the
        # bounded source for editing and consent so the stored references survive.
        recipe = self.parse(acp, raw.decode("utf-8-sig"))
        return RecipeSnapshot(identifier, hashlib.sha256(bounded_json(recipe)).hexdigest(), recipe,
                              path, item.get("slash_command") or "")

    def lookup(self, identifier, *, expected_digest=None):
        """For execution and scheduling. Keep the unredacted snapshot server-side."""
        with self.connection() as acp:
            snapshot = self.snapshot(acp, identifier)
            if expected_digest is not None and snapshot.digest != expected_digest:
                raise ValueError("The recipe changed. Review the updated recipe before continuing.")
            return snapshot

    def resolve_shortcut(self, name):
        """Return a fresh app-owned recipe ID for a composer command name."""
        if not isinstance(name, str) or not SHORTCUT.fullmatch(name.lower()):
            return None
        return next((item["recipe_id"] for item in self.shortcuts()["shortcuts"]
                     if item["name"] == name.lower()), None)

    def list(self, query):
        search = text(query, "a search term", 512).strip().casefold()
        with self.connection() as acp:
            rows = []
            for identifier, (entry, _) in self.entries(acp).items():
                recipe = entry["recipe"]
                title = text(recipe.get("title"), "a recipe title", 160)
                description = text(recipe.get("description"), "a description", 4096)
                shortcut = entry.get("slash_command") or ""
                if search in f"{title}\n{description}\n{shortcut}".casefold():
                    rows.append({"id": identifier, "title": title, "description": description, "shortcut": shortcut})
        return {"recipes": rows}

    def shortcuts(self):
        with self.connection() as acp:
            rows = []
            for identifier, (entry, _) in self.entries(acp).items():
                name = entry.get("slash_command") or ""
                if SHORTCUT.fullmatch(name) and name not in BUILTINS:
                    rows.append({"name": name, "recipe_id": identifier,
                                 "description": text(entry["recipe"].get("description"), "a description", 4096)})
        return {"shortcuts": rows}

    def entry(self, identifier):
        snapshot = self.lookup(identifier)
        return {"id": snapshot.id, "digest": snapshot.digest, "fields": editor_fields(snapshot.recipe),
                "shortcut": snapshot.shortcut, "warnings": self.notes(snapshot.recipe),
                "advanced": self.advanced_preview(snapshot.recipe)}

    def import_preview(self, body):
        with self.connection() as acp:
            if body.get("format") == "yaml":
                recipe = self.parse(acp, text(body.get("content"), "YAML", MAX_RECIPE))
            elif body.get("format") == "link":
                payload = payload_from_link(body.get("content"))
                recipe = validate_recipe(self.request(acp, "decode", {"deeplink": payload}).get("recipe"))
            else:
                raise ValueError("Choose YAML or a Goose recipe link.")
            warnings = self.notes(recipe)
            if self.scan(acp, recipe):
                warnings.append("Goose detected hidden characters. Remove them to save this recipe.")
            token = secrets.token_urlsafe(24)
            self.imports[token] = time.monotonic() + 900, recipe
            if len(self.imports) > 8:
                self.imports.popitem(last=False)
            return {"import_token": token, "fields": editor_fields(recipe), "warnings": warnings,
                    "advanced": self.advanced_preview(recipe)}

    def refresh_chat(self):
        from attachments import GooseError

        with self.chat.lock:
            session = self.chat.current
            acp = getattr(session, "acp", None) or getattr(session, "setup_connection", None)
        if acp is not None:
            try:
                refresh_recipe_paths(acp)
            except GooseError:
                return False
        return True

    def save(self, body):
        identifier, token = body.get("id"), body.get("import_token")
        if identifier is not None and token is not None:
            raise ValueError("Choose a saved recipe or a new import.")
        with self.connection() as acp:
            original = {"version": "1.0.0"}
            if identifier is not None:
                current = self.snapshot(acp, identifier)
                self.check_digest(current, body)
                original = current.recipe
            elif self.check_files(self.root) >= MAX_FILES:
                raise ValueError("Delete a recipe before adding a new one. The library holds 256 files.")
            if token is not None:
                preview = self.imports.get(token) if isinstance(token, str) else None
                if not preview or time.monotonic() > preview[0]:
                    raise ValueError("The import preview expired. Preview the YAML or link again.")
                original = preview[1]
            recipe = apply_fields(original, body.get("fields"))
            if self.scan(acp, recipe):
                raise ValueError("Goose detected hidden characters. Remove them before saving.")
            content = self.request(acp, "to-yaml", {"recipe": recipe}).get("yaml")
            self.parse(acp, text(content, "recipe YAML", MAX_RECIPE))
            params = {"recipe": recipe}
            if identifier is not None:
                params["id"] = identifier
            saved = self.request(acp, "save", params)
            path = self.managed(saved.get("file_path"))
            saved_id = recipe_id(saved.get("id"))
            if path is None or (identifier is not None and (path != current.path or saved_id != identifier)):
                raise ValueError("Goose did not confirm a save in the managed recipe library.")
            if token is not None:
                self.imports.pop(token, None)
        return {"id": saved_id, "discovery_refreshed": self.refresh_chat()}

    @staticmethod
    def check_digest(snapshot, body):
        if body.get("digest") != snapshot.digest:
            raise ValueError("The recipe changed. Reopen it and review the current version.")

    def delete(self, body):
        with self.connection() as acp:
            snapshot = self.snapshot(acp, body.get("id"))
            self.check_digest(snapshot, body)
            if (body.get("shortcut") or "") != snapshot.shortcut:
                raise ValueError("The shortcut changed. Reopen the recipe and review deletion again.")
            if snapshot.shortcut:
                self.request(acp, "slash-command", {"id": snapshot.id})
            try:
                self.request(acp, "delete", {"id": snapshot.id})
            except ValueError:
                if snapshot.shortcut and self.managed(str(snapshot.path)):
                    self.request(acp, "slash-command", {"id": snapshot.id, "slash_command": snapshot.shortcut})
                raise
        return {"discovery_refreshed": self.refresh_chat()}

    def shortcut(self, body):
        name = text(body.get("shortcut"), "a shortcut", 80).strip().removeprefix("/").lower()
        if name and not SHORTCUT.fullmatch(name):
            raise ValueError("Use up to 40 letters, digits, hyphens or underscores for the shortcut.")
        with self.connection() as acp:
            entries = self.entries(acp)
            snapshot = self.snapshot(acp, body.get("id"), entries)
            self.check_digest(snapshot, body)
            if (body.get("previous") or "") != snapshot.shortcut:
                raise ValueError("The shortcut changed. Reopen the recipe and try again.")
            if name:
                if name in BUILTINS or any(identifier != snapshot.id and entry.get("slash_command") == name
                                          for identifier, (entry, _) in entries.items()):
                    raise ValueError("That shortcut is already in use.")
            params = {"id": snapshot.id}
            if name:
                params["slash_command"] = name
            self.request(acp, "slash-command", params)
        return {"shortcut": name, "discovery_refreshed": self.refresh_chat()}

    def share(self, body, *, link=False):
        with self.connection() as acp:
            snapshot = self.snapshot(acp, body.get("id"))
            self.check_digest(snapshot, body)
            recipe = share_recipe(snapshot.recipe)
            if link:
                payload = self.request(acp, "encode", {"recipe": recipe}).get("deeplink")
                result = "goose://recipe?config=" + text(payload, "a recipe link", MAX_LINK - 22)
                payload_from_link(result)
                return {"link": result}
            yaml = self.request(acp, "to-yaml", {"recipe": recipe}).get("yaml")
            self.parse(acp, text(yaml, "recipe YAML", MAX_RECIPE))
            return {"yaml": yaml, "digest": snapshot.digest, "warnings": self.notes(recipe)}


def register_recipes(app):
    library = RecipeLibrary(app.chat)
    app.recipes = library
    prefix = "/api/goose/recipes"
    for name in ("goose_recipes.js", "goose_recipes.css"):
        app.register_feature_asset(name)
    app.register_feature_route("GET", prefix, lambda query, _: library.list(query.get("q", [""])[0]))
    app.register_feature_route("GET", prefix + "/entry", lambda query, _: library.entry(query.get("id", [None])[0]))
    app.register_feature_route("GET", prefix + "/shortcuts", lambda *_: library.shortcuts())
    for suffix, handler in (("import", library.import_preview), ("save", library.save), ("delete", library.delete),
                            ("shortcut", library.shortcut), ("share", library.share),
                            ("share-link", lambda body: library.share(body, link=True))):
        app.register_feature_route("POST", prefix + "/" + suffix, lambda _, body, run=handler: run(body))
