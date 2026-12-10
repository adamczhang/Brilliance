"""Sanitized Goose 1.62 ACP transcript server for host-only tests."""

import json
import os
import secrets
import sys
from pathlib import Path
from goose_extensions_fixture import ExtensionFixture


def send(**message):
    line = json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n"
    for part in (line[:3], line[3:13], line[13:]):
        sys.stdout.buffer.write(part)
        sys.stdout.buffer.flush()


def reply(wire, **result):
    send(id=wire, result=result)


def update(session, kind, custom=False, **fields):
    prefix = "_goose/unstable/" if custom else ""
    send(method=prefix + "session/update", params={"sessionId": session, "update": {
        "sessionUpdate": kind, **fields,
    }})


def chunk(session, role, text, key, created):
    update(session, f"{role}_message_chunk", messageId=key, content={"type": "text", "text": text},
           _meta={"goose": {"messageId": key, "created": created}})


def main():
    root = Path(os.environ["GOOSE_PATH_ROOT"])
    db = root / "fake-native.json"
    sessions = json.loads(db.read_bytes()) if db.exists() else {}
    titles_path = root / "fake-titles.json"
    titles = json.loads(titles_path.read_bytes()) if titles_path.exists() else {}
    imports = root / "fake-imports.json"
    imported = json.loads(imports.read_bytes()) if imports.exists() else {}
    extension_fixture = ExtensionFixture(root)
    selected = {"model": "fixture", "provider": "brilliance-radiance", "thinking_effort": "off"}
    delayed, prompt = None, None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        method, wire, params = request.get("method"), request.get("id"), request.get("params", {})
        session = params.get("sessionId")
        if method == "initialize":
            reply(wire, protocolVersion=1, agentCapabilities={
                "promptCapabilities": {"image": True, "embeddedContext": True},
                "sessionCapabilities": {"close": {}, "delete": {}},
            }, agentInfo={"name": "goose", "version": "1.62.0"})
        elif method == "session/new":
            session = "native-" + secrets.token_hex(4)
            sessions[session] = []
            db.write_text(json.dumps(sessions), encoding="utf-8")
            update(session, "available_commands_update", availableCommands=[{"name": "compact"}])
            results = extension_fixture.new_session(session)
            reply(wire, sessionId=session, configOptions=[{"id": "model", "type": "select", "currentValue": "fixture"}],
                  _meta={"extensionResults": results})
            update(session, "config_option_update", configOptions=[
                {"id": "model", "type": "select", "currentValue": "updated-idle"}])
        elif method == "session/load":
            if session not in sessions:
                send(id=wire, error={"code": -32002, "message": "Resource not found",
                                     "data": "Session not found: " + session})
                continue
            chunk("mismatched", "agent", "discard this", "alien", 1)
            for role, text, key, created in sessions[session]:
                chunk(session, role, text, key, created)
            update(session, "message_usage", True, messageId="a1", usage={"outputTokens": 2})
            reply(wire, configOptions=[{"id": "model", "type": "select", "currentValue": "fixture"}],
                  _meta={"extensionResults": extension_fixture.results(session)})
            update(session, "session_info_update", title=titles.get(session, "Native title"),
                   _meta={"goose": {"activeRunId": None}})
        elif method in ("_goose/unstable/session/info", "_goose/unstable/session/rename",
                        "_goose/unstable/session/export"):
            if session not in sessions:
                send(id=wire, error={"code": -32002, "message": "Session not found"})
                continue
            if method.endswith("/rename"):
                titles[session] = params["title"]
                titles_path.write_text(json.dumps(titles), encoding="utf-8")
                reply(wire)
            elif method.endswith("/info"):
                reply(wire, session={"sessionId": session, "title": titles.get(session, "Native title")})
            else:
                payload = imported.get(session) or {
                    "working_dir": str(root), "conversation": [
                        {"id": key, "role": "user" if role == "user" else "assistant", "created": created,
                         "content": [{"type": "text", "text": text}]} for role, text, key, created in sessions[session]
                    ]}
                reply(wire, data=json.dumps({**payload, "id": session, "name": titles.get(session, "Native title")}))
        elif method == "_goose/unstable/session/import":
            source = json.loads(params["input"])
            config = json.loads((root / "config" / "config.yaml").read_text(encoding="utf-8"))
            assert config == {"GOOSE_MODE": "approve", "extensions": {}}
            assert source["extension_data"] == {} and source["goose_mode"] == "approve"
            assert "provider_name" not in source and "schedule_id" not in source and "recipe" not in source
            for row in source["conversation"]:
                metadata = row["metadata"]
                assert type(metadata["userVisible"]) is bool and type(metadata["agentVisible"]) is bool
                assert metadata.keys() <= {"userVisible", "agentVisible", "compactionSummary"}
            session = "native-" + secrets.token_hex(4)
            sessions[session] = [
                ("user" if row["role"] == "user" else "agent",
                 "".join(block["text"] for block in row["content"] if block["type"] == "text"),
                 row["id"], row["created"]) for row in source["conversation"]
            ]
            imported[session] = source
            imports.write_text(json.dumps(imported), encoding="utf-8")
            db.write_text(json.dumps(sessions), encoding="utf-8")
            reply(wire, sessionId=session)
        elif method == "_goose/unstable/context/report":
            scenario = sessions[session][0][1] if sessions[session] else ""
            if scenario == "context unsupported":
                send(id=wire, error={"code": -32601, "message": "Fixture report unavailable"})
                continue
            managed = scenario == "context managed"
            reply(wire, model={"provider": "fixture", "modelName": "Fixture", "contextLimit": 4096},
                  totalTokens=0 if managed else 23, providerManagesContext=managed,
                  autoCompactionPending=False, segments=[] if managed else [
                      {"category": "messages", "label": "Messages", "tokenCount": 23,
                       "contentPreview": "opaque fixture content", "parts": [
                           {"label": "User prompt", "tokenCount": 23, "source": "fixture"}]}])
        elif method == "session/prompt":
            text = params["prompt"][0]["text"]
            if text == "/compact" and sessions[session] and sessions[session][0][1].startswith("context "):
                scenario = sessions[session][0][1]
                if scenario == "context failure":
                    send(id=wire, error={"code": -32603, "message": "Fixture summarizer unavailable"})
                else:
                    original = sessions[session]
                    chunk(session, "user", "/compact", "compact-command", 1700000100)
                    update(session, "status_message", True, status={"type": "notice",
                           "message": "Context compacted — earlier messages archived"})
                    chunk(session, "agent", "Compaction complete", "compact-done", 1700000101)
                    sessions[session] = original[-1:] + [("agent", "Compaction complete", "compact-done", 1700000101)]
                    db.write_text(json.dumps(sessions), encoding="utf-8")
                    update(session, "usage_update", used=11, size=4096)
                    reply(wire, stopReason="end_turn")
                continue
            if text == "disconnect":
                return
            update(session, "session_info_update", _meta={"goose": {"activeRunId": "run-fixture"}})
            count = len(sessions[session])
            user = (text, f"u{count}", 1700000000 + count)
            chunk(session, "user", *user)
            if text == "permission":
                prompt = (wire, session, user)
                call = {"toolCallId": "native-tool", "title": "Fixture tool", "rawInput": {"fixture": True}}
                update(session, "tool_call", **call)
                send(id="permission-1", method="session/request_permission", params={
                    "sessionId": session, "toolCall": call, "options": [
                        {"optionId": "once", "kind": "allow_once"},
                        {"optionId": "deny", "kind": "reject_once"},
                    ],
                })
                continue
            finish(db, sessions, wire, session, user)
        elif method == "session/set_config_option":
            selected[params["configId"]] = params["value"]
            reply(wire, configOptions=[{"id": key, "type": "select", "currentValue": value}
                                       for key, value in selected.items()])
        elif method is None and wire == "permission-1" and prompt:
            wire, session, user = prompt
            prompt = None
            outcome = request["result"]["outcome"]
            update(session, "tool_call_update", toolCallId="native-tool", status="completed",
                   content=[{"type": "content", "content": {"type": "text", "text": outcome["outcome"]}}])
            if outcome["outcome"] == "selected":
                finish(db, sessions, wire, session, user)
            else:
                reply(wire, stopReason="cancelled")
        elif method in ("session/cancel", "session/set_mode"):
            if method == "session/set_mode":
                update(session, "current_mode_update", currentModeId=params["modeId"])
                reply(wire)
        elif method == "session/close":
            reply(wire)
        elif method == "session/delete":
            if sessions.pop(session, None) is None:
                send(id=wire, error={"code": -32603, "message": "Internal error", "data": "Session not found"})
                continue
            db.write_text(json.dumps(sessions), encoding="utf-8")
            reply(wire)
        elif method == "test/interleave":
            if delayed is None:
                delayed = wire
            else:
                reply(wire, value="second")
                reply(delayed, value="first")
                delayed = None
        elif method == "test/timeout":
            delayed = wire
        elif method == "test/late":
            reply(delayed, value="late")
            reply(wire, value="current")
        elif method == "test/exit":
            return
        elif extension_fixture.handle(method, wire, params, reply, send):
            continue
        elif method == "_goose/unstable/config/read":
            reply(wire, value=None)
        elif method == "_goose/unstable/defaults/read":
            reply(wire, providerId="fixture-provider", modelId="fixture-model")
        else:
            send(id=wire, error={"code": -32601, "message": "Fixture method unavailable"})


def finish(db, sessions, wire, session, user):
    count = len(sessions[session])
    assistant = ("Fixture answer", f"a{count}", user[2] + 1)
    if user[0].startswith("context "):
        for text in ("", "A", " ", "thought"):
            update(session, "agent_thought_chunk", messageId=assistant[1],
                   content={"type": "text", "text": text, "signature": "opaque signature"})
        update(session, "message_usage", True, messageId=assistant[1], usage={
            "inputTokens": 22, "outputTokens": 2, "cost": 0.0004, "costSource": "estimated"})
        update(session, "usage_update", True, used=24, contextLimit=4096,
               accumulatedInputTokens=22, accumulatedOutputTokens=2, accumulatedCost=0.0004)
        update(session, "usage_update", used=24, size=4096, cost={"amount": 0.0004, "currency": "USD"})
    chunk(session, "agent", "Fixture ", assistant[1], assistant[2])
    chunk(session, "agent", "answer", assistant[1], assistant[2])
    if not user[0].startswith("context "):
        update(session, "message_usage", True, messageId=assistant[1], usage={"outputTokens": 2})
    update(session, "session_info_update", _meta={"goose": {"activeRunId": None}})
    sessions[session].extend((("user", *user), ("agent", *assistant)))
    db.write_text(json.dumps(sessions), encoding="utf-8")
    reply(wire, stopReason="end_turn")


if __name__ == "__main__":
    main()
