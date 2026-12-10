"""Pipe fixture for the Goose 1.62 Recipes JSON-RPC shapes."""

import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(os.environ["GOOSE_PATH_ROOT"])
RECIPES = ROOT / "config" / "recipes"
SHORTCUTS = ROOT / "config" / "fixture-shortcuts.json"
PREFIX = "_goose/unstable/"
YAML_FIXTURE = "title: Imported YAML\ndescription: Fixture document\ninstructions: Sort the list.\n"


def file_id(path):
    return hashlib.sha256(str(path).encode()).hexdigest()[:16]


def parse(content):
    if content == YAML_FIXTURE:
        return {"version": "1.0.0", "title": "Imported YAML",
                "description": "Fixture document", "instructions": "Sort the list."}
    recipe = json.loads(content)
    if not isinstance(recipe, dict) or not recipe["title"] or not (recipe.get("instructions") or recipe.get("prompt")):
        raise ValueError("bad recipe")
    return recipe


def file_entries(shortcuts):
    entries = []
    for path in RECIPES.glob("*.yaml"):
        recipe = parse(path.read_text(encoding="utf-8"))
        for child in recipe.get("sub_recipes") or []:
            if (RECIPES / child["path"]).exists():
                child["path"] = str((RECIPES / child["path"]).resolve())
        # On Windows, Rust Path::canonicalize returns a verbatim drive path.
        wire_path = "\\\\?\\" + str(path) if os.name == "nt" else str(path)
        entries.append({"id": file_id(path), "recipe": recipe, "file_path": wire_path,
                        "last_modified": "2026-12-09T00:00:00Z", "slash_command": shortcuts.get(file_id(path))})
    return entries


def reply(method, params):
    if method == "initialize":
        return {"protocolVersion": 1, "agentCapabilities": {}}
    if method == PREFIX + "config/read":
        return {"value": None}
    if method == PREFIX + "defaults/read":
        return {"providerId": "fixture", "modelId": "fixture-model"}
    if method == PREFIX + "config/extensions/list":
        return []
    if method == PREFIX + "providers/list":
        return {"entries": []}
    if method == PREFIX + "providers/config/read":
        return {"fields": []}
    if not method.startswith(PREFIX + "recipes/"):
        raise ValueError("unexpected fixture method")
    if Path(os.environ["GOOSE_RECIPE_PATH"]) != RECIPES or Path.cwd() != ROOT:
        raise ValueError("unmanaged fixture environment")
    operation = method.removeprefix(PREFIX + "recipes/")
    recipe = params.get("recipe")
    shortcuts = json.loads(SHORTCUTS.read_text(encoding="utf-8")) if SHORTCUTS.exists() else {}
    if operation == "list":
        # An unrelated native manifest may be visible to Goose. Brilliance filters it.
        other = {"id": "0000000000000000", "file_path": str(ROOT / "other.yaml"),
                 "recipe": {"title": "Unmanaged", "description": "Outside the library"}}
        return {"recipes": file_entries(shortcuts) + [other]}
    if operation == "parse":
        return {"recipe": parse(params["content"])}
    if operation == "scan":
        return {"has_security_warnings": "\U000e0020" in (recipe.get("instructions") or "")}
    if operation == "to-yaml":
        return {"yaml": json.dumps(recipe, ensure_ascii=False, indent=2) + "\n"}
    if operation == "encode":
        data = json.dumps(recipe, ensure_ascii=False).encode()
        return {"deeplink": base64.urlsafe_b64encode(data).decode().rstrip("=")}
    if operation == "decode":
        payload = unquote(params["deeplink"])
        raw = base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
        return {"recipe": parse(raw)}
    identifier = params.get("id")
    path = next((path for path in RECIPES.glob("*.yaml") if file_id(path) == identifier), None)
    if identifier is not None and path is None:
        raise ValueError("unknown fixture recipe ID")
    if operation == "save":
        if path is None:
            stem = re.sub(r"[^a-z0-9]+", "-", recipe["title"].lower()).strip("-") or "recipe"
            path = RECIPES / (stem + ".yaml")
            suffix = 0
            while path.exists():
                suffix += 1
                path = RECIPES / (stem + f"-{suffix}.yaml")
        path.write_text(json.dumps(recipe, ensure_ascii=False), encoding="utf-8")
        return {"id": file_id(path), "file_name": path.name, "file_path": str(path)}
    if operation == "delete":
        path.unlink()
        return {}
    if operation == "slash-command":
        if "slash_command" in params:
            shortcuts[identifier] = params["slash_command"]
        else:
            shortcuts.pop(identifier, None)
        SHORTCUTS.write_text(json.dumps(shortcuts), encoding="utf-8")
        return {}
    raise ValueError("unexpected recipe operation")


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        result = {"jsonrpc": "2.0", "id": request["id"]}
        try:
            result["result"] = reply(request["method"], request.get("params", {}))
        except (ValueError, KeyError, OSError, TypeError):
            result["error"] = {"code": -32602, "message": "Fixture rejects request",
                               "data": "sensitive-fixture-error"}
        print(json.dumps(result), flush=True)
