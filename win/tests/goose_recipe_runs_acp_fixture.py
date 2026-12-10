"""Exercise recipe review with an early Goose 1.62 parameter callback."""

import base64
import json
import os
import re
import sys
from pathlib import Path

import goose_recipes_acp_fixture as library

PREFIX = library.PREFIX
LOCAL = "brilliance-radiance"
NATIVE_ID = "recipe-fixture-native"
root = Path(os.environ["GOOSE_PATH_ROOT"])
pending = None
extension_names = []
wire = 0


def emit(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


def config(provider, model):
    return [{"id": "provider", "currentValue": provider, "type": "select", "options": []},
            {"id": "model", "currentValue": model, "type": "select", "options": []}]


def created(request_id, params, recipe):
    global extension_names
    expected = recipe.get("settings", {"goose_provider": LOCAL, "goose_model": "fixture-model"})
    extensions = params.get("_meta", {}).get("enabledExtensions", [])
    extension_names = [extension.get("name") or extension["server"]["name"] for extension in extensions]
    failed = recipe["title"] == "Extension failure"
    emit(id=request_id, result={"sessionId": NATIVE_ID,
        "configOptions": config(expected["goose_provider"], expected["goose_model"]),
        "_meta": {"workingDir": params["cwd"], "recipe": recipe,
                  "extensionResults": [{"name": key, "success": not failed} for key in extension_names]}})


def process(method, params, wire_id):
    global pending, extension_names
    if method == "initialize":
        return {"protocolVersion": 1, "agentCapabilities": {"_meta": {"goose": {"recipeParameterScopes": {}}}}}
    if method == PREFIX + "slash-commands/list":
        return {"availableCommands": []}
    if method == PREFIX + "providers/list":
        return {"entries": [{"providerId": "fixture-external", "providerName": "Fixture external",
                             "configured": True, "available": True,
                             "defaultModel": "remote", "models": [{"id": "remote"}]}]}
    if method == PREFIX + "defaults/read":
        return {"providerId": LOCAL, "modelId": "fixture-model"}
    if method == PREFIX + "session/extensions/list":
        return {"extensions": [{"extensionKey": key,
                                "extension": {"type": "platform", "name": key}} for key in extension_names]}
    if method == PREFIX + "recipes/encode":
        data = json.dumps(params["recipe"], ensure_ascii=False).encode()
        return {"deeplink": base64.urlsafe_b64encode(data).decode().rstrip("=")}
    if method == "session/new":
        meta = params.get("_meta", {})
        if "recipeDeeplink" not in meta:
            return {"sessionId": NATIVE_ID, "configOptions": config(LOCAL, "fixture-model")}
        assert "extensions" not in json.loads(base64.urlsafe_b64decode(
            meta["recipeDeeplink"] + "=" * (-len(meta["recipeDeeplink"]) % 4)))
        encoded = meta["recipeDeeplink"]
        recipe = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        if recipe.get("parameters"):
            pending = (wire_id, params, recipe)
            if recipe["title"] == "Cancel setup":
                (root / "fixture-setup").touch()
            else:
                emit(id="early-recipe-params", method=PREFIX + "session/recipe/request-params",
                     params={"sessionId": NATIVE_ID, "parameterScopeId": meta["recipeParameterScopeId"],
                             "parameters": recipe["parameters"]})
            return None
        created(wire_id, params, recipe)
        return None
    if method == "session/prompt":
        with (root / "fixture-prompt-count").open("a", encoding="utf-8") as handle:
            handle.write("prompt\n")
        emit(method="session/update", params={"sessionId": NATIVE_ID, "update": {
             "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Fixture answer"}}})
        return {"stopReason": "end_turn"}
    if method in ("session/close", "session/delete"):
        return {}
    return library.reply(method, params)


for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    wire_id = request.get("id")
    if method is None and wire_id == "early-recipe-params":
        request_id, params, recipe = pending
        answer = request["result"]
        if answer["action"] == "submit":
            recipe["description"] = re.sub(r"\{\{.+?\}\}", "", recipe["description"])
            created(request_id, params, recipe)
        else:
            emit(id=request_id, error={"code": -32602, "message": "cancelled"})
    elif wire_id is not None:
        try:
            result = process(method, request.get("params", {}), wire_id)
            if result is not None:
                emit(id=wire_id, result=result)
        except (ValueError, KeyError, OSError, TypeError):
            emit(id=wire_id, error={"code": -32602, "message": "Fixture refuses the request"})
