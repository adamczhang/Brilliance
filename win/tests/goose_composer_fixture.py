"""Controllable Goose 1.62 ACP peer for the Sandbox composer host tests."""

import json
import os
import runpy
import secrets
import sys
from pathlib import Path

from goose_acp_fixture import chunk, reply, send, update


COMMANDS = [
    {"name": "status", "description": "Show the session status", "_meta": {"commandType": "Builtin"}},
    {"name": "prompts", "_meta": {"commandType": "Builtin"}},
    {"name": "prompt", "_meta": {"commandType": "Builtin"}},
    {"name": "explain", "description": "Explain code", "_meta": {"commandType": "Skill"},
     "input": {"hint": "Source file"}},
    {"name": "daily", "_meta": {"commandType": "Recipe", "sourcePath": "C:/fixture/daily.yaml"}},
]


def main():
    held = last = steer = None
    count = 0
    config = Path(os.environ["GOOSE_PATH_ROOT"]) / "config" / "config.yaml"

    def finish(reason="end_turn"):
        nonlocal held
        if held:
            wire, session, text = held
            held = None
            update(session, "session_info_update", _meta={"goose": {"activeRunId": None}})
            if reason == "error":
                send(id=wire, error={"code": -32603, "message": "Fixture provider failure"})
            else:
                chunk(session, "agent", "Fixture response", f"a{count}", count)
                if text == "hold diagnostics":
                    update(session, "usage_update", used=18, size=4096)
                    update(session, "message_usage", True, messageId=f"a{count}", usage={
                        "inputTokens": 15, "outputTokens": 3, "totalTokens": 18,
                        "cacheReadTokens": 4, "cacheWriteTokens": 0,
                    })
                reply(wire, stopReason=reason)

    def applied(session):
        key, text = steer
        update(session, "user_message_chunk", messageId=key, content={"type": "text", "text": text},
               _meta={"goose": {"messageId": key, "created": count + 1, "steer": True}})

    for line in sys.stdin.buffer:
        request = json.loads(line)
        method, wire, params = request.get("method"), request.get("id"), request.get("params", {})
        session = params.get("sessionId")
        if method == "initialize":
            reply(wire, protocolVersion=1, agentCapabilities={
                "promptCapabilities": {"image": True, "embeddedContext": True},
                "sessionCapabilities": {"close": {}, "delete": {}},
            })
        elif method in ("session/new", "session/load"):
            session = session or "composer-" + secrets.token_hex(8)
            update(session, "available_commands_update", availableCommands=COMMANDS)
            reply(wire, sessionId=session, configOptions=[
                {"id": key, "type": "select", "currentValue": value}
                for key, value in (("provider", "fixture"), ("model", "fixture"), ("thinking_effort", "off"))
            ])
        elif method == "_goose/unstable/slash-commands/list":
            reply(wire, availableCommands=COMMANDS)
        elif method == "_goose/unstable/recipes/list":
            # The interactive profile has no native mappings for managed recipes.
            reply(wire, recipes=[])
        elif method == "session/prompt":
            last = params["prompt"]
            text = last[0].get("text", "")
            count += 2
            update(session, "session_info_update", _meta={"goose": {"activeRunId": f"run-{count}"}})
            chunk(session, "user", text, f"u{count}", count)
            held = (wire, session, text)
            if not text.startswith("hold"):
                finish()
        elif method == "_goose/unstable/session/steer":
            expected = params["expectedRunId"]
            if not held or expected != f"run-{count}" or held[2] == "hold-race":
                finish()
                send(id=wire, error={"code": -32602, "message": "Invalid params", "data": "no active run to steer"})
                continue
            steer = ("steer-" + secrets.token_hex(8), params["prompt"][0].get("text", ""))
            if held[2] == "hold-early":
                applied(session)
            reply(wire, runId=expected, messageId=steer[0])
        elif method == "test/apply":
            applied(session)
            reply(wire)
        elif method == "test/release":
            finish(params.get("reason", "end_turn"))
            reply(wire)
        elif method == "test/last":
            reply(wire, prompt=last)
        elif method == "session/cancel":
            finish("cancelled")
        elif method in ("session/close", "session/delete"):
            reply(wire)
        elif method == "session/set_mode":
            assert params["sessionId"] == session
            assert params["modeId"] == "smart_approve"
            reply(wire)
        elif method == "_goose/unstable/defaults/read":
            reply(wire, providerId="fixture", modelId="fixture")
        elif method == "_goose/unstable/providers/list":
            reply(wire, entries=[{"providerId": "fixture", "providerName": "Fixture",
                                  "configured": True, "available": True}])
        elif method == "_goose/unstable/providers/config/read":
            reply(wire, fields=[])
        elif method == "_goose/unstable/config/extensions/list":
            reply(wire, extensions=[])
        elif method == "_goose/unstable/config/read":
            settings = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
            reply(wire, value=settings.get(params["key"]))
        elif method == "_goose/unstable/config/upsert":
            settings = json.loads(config.read_text(encoding="utf-8"))
            settings[params["key"]] = params["value"]
            config.write_text(json.dumps(settings), encoding="utf-8")
            reply(wire)
        else:
            send(id=wire, error={"code": -32601, "message": "Fixture method unavailable"})


if __name__ == "__main__":
    if Path(os.environ["GOOSE_PATH_ROOT"]).name == "recipe-library":
        runpy.run_path(str(Path(__file__).with_name("goose_recipes_acp_fixture.py")), run_name="__main__")
    else:
        main()
