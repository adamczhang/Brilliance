"""Sanitized mock ACP peer for tool and form lifecycle regressions."""

import json
import os
import sys
from pathlib import Path

from goose_acp_fixture import chunk, reply, send, update
from goose_extensions_fixture import ExtensionFixture
from goose_tools_mcp_fixture import SCHEMA


def main():
    root = Path(os.environ["GOOSE_PATH_ROOT"])
    db = root / "fixture-native.json"
    native = json.loads(db.read_bytes()) if db.exists() else {}
    config = root / "config" / "permission.yaml"
    rules = json.loads(config.read_bytes()) if config.exists() else {}
    extensions = ExtensionFixture(root)
    pending = {}
    selected = {"provider": "fixture-provider", "model": "fixture"}

    def config_options():
        return [{"id": key, "type": "select", "currentValue": value} for key, value in selected.items()]

    for line in sys.stdin:
        request = json.loads(line)
        method, wire = request.get("method"), request.get("id")
        params = request.get("params", {})
        session = params.get("sessionId")
        if method == "initialize":
            assert params["clientCapabilities"].get("elicitation") in (None, {"form": {}})
            reply(wire, protocolVersion=1, agentCapabilities={"sessionCapabilities": {"close": {}, "delete": {}}})
        elif method == "session/new":
            session = "fixture-session"
            native[session] = []
            reply(wire, sessionId=session, configOptions=config_options())
        elif method == "session/load":
            for user, tool, result in native[session]:
                chunk(session, "user", user, tool + "-user", 1)
                update(session, "tool_call", **tool_call(tool))
                tool_result(session, tool, result)
                chunk(session, "agent", "Tool completed", tool + "-reply", 3)
            reply(wire, sessionId=session, configOptions=config_options())
        elif method == "session/set_config_option":
            selected[params["configId"]] = params["value"]
            reply(wire, configOptions=config_options())
        elif method == "session/delete":
            native.pop(session)
            db.write_text(json.dumps(native), encoding="utf-8")
            reply(wire)
        elif method == "session/close":
            reply(wire)
        elif method == "session/prompt":
            tool = f"tool-{len(native[session])}"
            user = params["prompt"][0]["text"]
            chunk(session, "user", user, tool + "-user", 1)
            call = tool_call(tool)
            update(session, "tool_call", **call)
            if user == "permission":
                send(id=tool, method="session/request_permission", params={
                    "sessionId": session, "toolCall": call, "options": [
                        {"optionId": "yes", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"},
                    ]})
            else:
                update(session, "tool_call_update", toolCallId=tool, status="in_progress")
                params = {"sessionId": session, "mode": "form", "message": "<b>Choose</b> a fixture city.",
                          "toolCallId": tool, "requestedSchema": SCHEMA,
                          "_meta": {"goose": {"elicitationRequester": "Fixture MCP"}}}
                if user == "malformed":
                    params["requestedSchema"] = {"type": "object", "properties": {"count": {"type": "object"}}}
                if user == "secret":
                    params["requestedSchema"] = {"type": "object", "properties": {
                        "city": {"type": "string", "format": "password"}}}
                if user == "url":
                    params.update(mode="url", url="https://example.invalid/")
                    del params["requestedSchema"]
                if user == "mismatch":
                    params["sessionId"] = "other"
                send(id=tool, method="elicitation/create", params=params)
                if user == "duplicate":
                    send(id=tool, method="elicitation/create", params=params)
                if user == "disconnect":
                    return
            pending[tool] = (wire, session, user)
        elif method is None and wire in pending:
            target, session, user = pending.pop(wire)
            result = request.get("result", {})
            native[session].append((user, wire, result))
            db.write_text(json.dumps(native), encoding="utf-8")
            if user == "error-after-form":
                send(id=target, error={"code": -32603, "message": "Fixture tool failed.",
                                       "data": json.dumps(result)})
                continue
            tool_result(session, wire, result)
            chunk(session, "agent", "Tool completed", wire + "-reply", 3)
            reply(target, stopReason="end_turn")
        elif method == "session/cancel":
            continue
        elif method == "_goose/unstable/session/extensions/list":
            reply(wire, extensions=[{"extensionKey": "fixture", "extension": {
                "type": "builtin", "name": "Fixture MCP"}}])
        elif method == "_goose/unstable/tools/list":
            reply(wire, tools=[{"name": "fixture__question", "description": "Ask a question.",
                                "permission": rules.get("fixture__question", "ask_before")}])
        elif method == "_goose/unstable/tools/permissions/set":
            for entry in params["toolPermissions"]:
                rules[entry["toolName"]] = entry["permission"]
            config.write_text(json.dumps(rules), encoding="utf-8")
            reply(wire)
        elif method == "_goose/unstable/defaults/read":
            reply(wire, providerId="fixture-provider", modelId="fixture")
        elif extensions.handle(method, wire, params, reply, send):
            continue
        else:
            send(id=wire, error={"code": -32601, "message": "Unknown mock method"})


def tool_call(tool):
    return {"toolCallId": tool, "title": "Fixture question", "rawInput": {"fixture": True},
            "_meta": {"goose": {"messageId": tool + "-request", "created": 1,
                                "toolCall": {"toolName": "fixture__question", "extensionName": "fixture"}}}}


def tool_result(session, tool, result):
    update(session, "tool_call_update", toolCallId=tool, status="completed",
           _meta={"goose": {"messageId": tool + "-result", "created": 2}},
           content=[{"type": "content", "content": {"type": "text", "text": json.dumps(result)}}])


if __name__ == "__main__":
    main()
