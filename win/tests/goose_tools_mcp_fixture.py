"""Deterministic stdio MCP extension for the Sandbox tool walkthrough."""

import json
import sys

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "title": "City", "minLength": 1, "maxLength": 80},
        "count": {"type": "integer", "title": "Count", "minimum": 1, "maximum": 5},
        "confirm": {"type": "boolean", "title": "Confirm choice"},
        "color": {"type": "string", "title": "Color", "enum": ["green", "blue"]},
        "extras": {"type": "array", "title": "Extras", "maxItems": 2,
                   "items": {"type": "string", "enum": ["notes", "map", "route"]}},
    },
    "required": ["city", "count", "confirm", "color"],
}


def send(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


def main():
    waiting = {}
    for line in sys.stdin:
        message = json.loads(line)
        method, wire = message.get("method"), message.get("id")
        if wire is None:
            continue
        params = message.get("params", {})
        if method == "initialize":
            send(id=wire, result={"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "stage6-fixture", "version": "1.0"}})
        elif method == "tools/list":
            send(id=wire, result={"tools": [
                {"name": "inspect", "description": "Return a harmless fixture result.",
                 "inputSchema": {"type": "object", "properties": {}}},
                {"name": "question", "description": "Ask the user a structured question about a city.",
                 "inputSchema": {"type": "object", "properties": {
                     "secret_case": {"type": "boolean", "description": "Request a secret field for the refusal test."}}}},
            ]})
        elif method == "tools/call" and params["name"] == "inspect":
            send(id=wire, result={"content": [{"type": "text", "text": "Fixture inspection complete."}]})
        elif method == "tools/call" and params["name"] == "question":
            schema = ({"type": "object", "properties": {"access_token": {"type": "string", "title": "API key"}}}
                      if params.get("arguments", {}).get("secret_case") else SCHEMA)
            callback = f"fixture-question-{wire}"
            waiting[callback] = wire
            send(id=callback, method="elicitation/create", params={
                "mode": "form", "message": "Choose fixture preferences.", "requestedSchema": schema,
            })
        elif method is None and wire in waiting:
            result = message.get("result") or {"action": "cancel"}
            # A real MCP tool can echo values in its output. Use synthetic values in the harness.
            text = json.dumps(result, ensure_ascii=False)
            send(id=waiting.pop(wire), result={"content": [{"type": "text", "text": text}]})
        elif method == "ping":
            send(id=wire, result={})
        elif method:
            send(id=wire, error={"code": -32601, "message": "Unknown fixture method"})


if __name__ == "__main__":
    main()
