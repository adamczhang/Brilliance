"""Persisted Goose ACP fixture for verified conversation operations."""

import json
import os
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path

from goose_acp_fixture import chunk, reply, send, update

PREFIX = "_goose/unstable/"


def store(root):
    path = root / "data" / "sessions" / "sessions.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def write(db, session, rows):
    with db:
        db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", (session, json.dumps(rows)))


def row(role, text, created, **meta):
    return {"id": uuid.uuid4().hex, "role": role, "created": created,
            "content": [{"type": "text", "text": text}], "metadata": meta}


def replay(session, message):
    role = "user" if message["role"] == "user" else "agent"
    if message["metadata"].get("userVisible", True):
        for block in message["content"]:
            if block["type"] == "text":
                chunk(session, role, block["text"], message["id"], message["created"])
            elif block["type"] == "image":
                update(session, f"{role}_message_chunk", messageId=message["id"], content=block,
                       _meta={"goose": {"messageId": message["id"], "created": message["created"]}})


def log(root, method, session, **fields):
    with (root / "conversation-calls.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps([method, session, fields]) + "\n")


def options(selected):
    return [{"id": key, "type": "select", "currentValue": value} for key, value in selected.items()]


def serve(root, db):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, conversation TEXT)")
    relay = os.environ.get("BRILLIANCE_SANDBOX_RELAY_TOKEN")
    local = relay and relay != "radiance-unbound"
    selected = {"provider": "brilliance-radiance" if local else "fixture", "model": "fixture"}
    for request in map(json.loads, sys.stdin.buffer):
        method, wire, params = request.get("method"), request.get("id"), request.get("params", {})
        session = params.get("sessionId")
        current = db.execute("SELECT conversation FROM sessions WHERE id = ?", (session,)).fetchone()
        if method == "initialize":
            reply(wire, protocolVersion=1,
                  agentCapabilities={"promptCapabilities": {"image": True, "embeddedContext": True},
                                     "sessionCapabilities": {"close": {}, "delete": {}, "fork": {}}},
                  agentInfo={"name": "goose", "version": "1.62.0"})
        elif method == "session/new":
            session = uuid.uuid4().hex
            write(db, session, [])
            reply(wire, sessionId=session, configOptions=options(selected))
        elif method in ("session/load", "session/fork", "session/delete", PREFIX + "session/export",
                        PREFIX + "session/conversation/truncate", "session/prompt"):
            if current is None:
                send(id=wire, error={"code": -32002, "message": "Session not found",
                                     "data": "Session not found: " + str(session)})
                continue
            rows = json.loads(current[0])
            if method == "session/load":
                for message in rows:
                    replay(session, message)
                log(root, method, session, ids=[item["id"] for item in rows])
                reply(wire, sessionId=session, configOptions=options(selected))
            elif method == PREFIX + "session/export":
                reply(wire, data=json.dumps({"id": session, "conversation": rows, "working_dir": str(root)}))
            elif method == "session/fork":
                cutoff = params.get("_meta", {}).get("conversationBefore")
                child = uuid.uuid4().hex
                log(root, method, session, child=child, cutoff=cutoff, cwd=params["cwd"])
                if (root / "fail-fork").exists():
                    (root / "fail-fork").unlink()
                    write(db, child, [])
                    send(id=wire, error={"code": -32603, "message": "Fork failed after native allocation"})
                    continue
                kept = rows if cutoff is None else [item for item in rows if item["created"] < cutoff]
                if (root / "wrong-fork").exists():
                    (root / "wrong-fork").unlink()
                    kept = kept[:-1]
                write(db, child, kept)
                reply(wire, sessionId=child, configOptions=[])
            elif method == PREFIX + "session/conversation/truncate":
                cutoff = params["truncateFrom"]
                log(root, method, session, cutoff=cutoff)
                write(db, session, [item for item in rows if item["created"] < cutoff])
                if (root / "drop-truncate").exists():
                    (root / "drop-truncate").unlink()
                    return
                reply(wire)
            elif method == "session/prompt":
                prompt = params["prompt"]
                text = prompt[0].get("text", "")
                created = rows[-1]["created"] + 10 if rows else 100
                user = row("user", text, created)
                user["content"] = prompt
                log(root, method, session, ids=[item["id"] for item in rows], text=text)
                write(db, session, rows + [user])
                replay(session, user)
                if text == "fail replacement":
                    send(id=wire, error={"code": -32603, "message": "Fixture provider refused the replacement"})
                    continue
                answer = row("assistant", "Fixture answer", created + 1)
                write(db, session, rows + [user, answer])
                replay(session, answer)
                reply(wire, stopReason="end_turn")
            else:
                log(root, method, session)
                with db:
                    db.execute("DELETE FROM sessions WHERE id = ?", (session,))
                reply(wire)
        elif method in ("session/close", "session/set_mode"):
            reply(wire)
        elif method == "session/set_config_option":
            selected[params["configId"]] = params["value"]
            reply(wire, configOptions=options(selected))
        elif method == PREFIX + "config/read":
            reply(wire, value=None)
        elif method == PREFIX + "defaults/read":
            reply(wire, providerId="fixture", modelId="fixture")
        else:
            send(id=wire, error={"code": -32601, "message": "Fixture method unavailable"})


if __name__ == "__main__":
    root = Path(os.environ["GOOSE_PATH_ROOT"])
    with closing(store(root)) as connection:
        serve(root, connection)
