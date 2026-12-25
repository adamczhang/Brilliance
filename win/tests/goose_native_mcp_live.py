"""Real ACP, a scripted loopback model, and a private legacy profile. No CLI."""

import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from goose_scheduler_live import FakeProvider
from goose_acp import Acp, initialize
from goose_recipe_runs import reviewed_extensions
from goose_settings import GooseSettings, private_environment
from user_data import store_json


class Model(FakeProvider):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        calls = [
            ("remember_memory", {"category": "work", "data": "native result", "is_global": False}),
            ("retrieve_memories", {"category": "legacy", "is_global": True}),
            ("load_tutorial", {"name": "first-game"}),
            ("load_tutorial", {"name": "build-mcp-extension"}),
        ]
        index = len(self.server.requests) - 1
        message = {"role": "assistant", "content": "Finished"}
        if index < len(calls):
            tool, args = calls[index]
            names = [e["function"]["name"] for e in body.get("tools", [])]
            found = [name for name in names if name.endswith(tool)]
            if found:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call_{index}", "type": "function",
                    "function": {"name": found[0], "arguments": json.dumps(args)}}]}
        self.send_json({"id": "fixture", "object": "chat.completion", "created": 1,
                        "model": "fake-model", "choices": [{"index": 0, "message": message,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}})


def check(root, lean, server):
    command = [str(lean)]
    settings = GooseSettings(root / "settings", command)
    settings.prepare()
    workspace = root / "workspace"
    workspace.mkdir()
    legacy = root / "Block/goose/config/memory/legacy.txt"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("# tag\nold note\n\n", encoding="utf-8")
    cfg = json.loads(settings.config.read_bytes())
    provider = "custom_native_fixture"
    cfg.update(GOOSE_MODE="auto", active_provider=provider,
               providers={provider: {"enabled": True, "configured": True, "model": "fake-model"}},
               extensions={"developer": {"name": "developer", "enabled": False, "type": "builtin"},
                           "memory": {"name": "memory", "type": "stdio", "bundled": True, "enabled": True,
                                      "cmd": str(root / "removed/goose.exe"), "args": ["mcp", "memory"]}})
    store_json(settings.config, cfg)
    settings.custom_providers.file(provider).parent.mkdir(exist_ok=True)
    store_json(settings.custom_providers.file(provider), {
        "name": provider, "engine": "openai", "display_name": "Extension fixture",
        "base_url": f"http://127.0.0.1:{server.server_port}", "requires_auth": False,
        "supports_streaming": False, "dynamic_models": False,
        "models": [{"name": "fake-model", "context_limit": 65536}]})
    settings.prepare_for_chat()
    with settings.client() as acp:
        extension = settings.extensions
        saved = extension.public_config(acp)["extensions"]
        memory = next(row for row in saved if row["key"] == "memory")
        assert memory["enabled"] and memory["command"] == sys.executable, memory
        extension.change_config(acp, {"action": "extension-install", "key": "tutorial"})
        extension.change_config(acp, {"action": "extension", "key": "tutorial", "enabled": True})
        # Model a portable move after saving a chat with an older package.
        raw = extension.request(acp, "config/read", {"key": "extensions", "isSecret": False})["value"]
        old = root / "old"
        old.mkdir()
        for module in ("goose_native_mcp.py", "goose_tutorial.py"):
            shutil.copyfile(Path(__file__).resolve().parents[1] / "dashboard" / module, old / module)
        raw["tutorial"]["args"][3] = str(old / "goose_native_mcp.py")
        extension.write_extensions(acp, raw)
    env = private_environment(settings.root)
    env.update(GOOSE_TELEMETRY_OFF="1", GOOSE_DISABLE_KEYRING="1")
    acp = Acp(command, workspace, env, lambda *_: None)
    try:
        initialize(acp)
        # Interactive recipes can carry mixed-case names into session data.
        wires, _ = reviewed_extensions({"extensions": [
            {"type": "builtin", "name": "Memory"}, {"type": "builtin", "name": "Tutorial"}]}, settings)
        wires[1]["server"]["args"][3] = str(old / "goose_native_mcp.py")
        result = acp.request("session/new", {"cwd": str(workspace), "mcpServers": [],
                                             "_meta": {"enabledExtensions": wires}}, 20)
        sid = result["sessionId"]
        live, failed, error = extension.initial(acp, sid, result)
        assert not error and not failed and {"memory", "tutorial"} <= live.keys(), (live, failed, error)
        reply = acp.request("session/prompt", {"sessionId": sid,
                            "prompt": [{"type": "text", "text": "Exercise both offline extensions."}]}, 45)
        assert reply["stopReason"] == "end_turn", reply
        assert len(server.requests) == 5, [t["function"]["name"] for t in server.requests[0].get("tools", [])]
        outputs = [str([m["content"] for m in b["messages"] if m["role"] == "tool"][-1:])
                   for b in server.requests[1:]]
        for actual, expected in zip(outputs, ("work", "old note", "Guess the Number", "local_echo")):
            assert expected in actual, (expected, actual[:300])
        assert "native result" in (workspace / ".goose/memory/work.txt").read_text(encoding="utf-8")
        assert legacy.read_bytes().startswith(b"# tag")
    finally:
        acp.close()
    (old / "goose_native_mcp.py").unlink()
    settings.prepare_for_chat()
    extension.migrate_session(settings.root, sid)
    acp = Acp(command, workspace, env, lambda *_: None)
    try:
        initialize(acp)
        restored = acp.request("session/load", {"cwd": str(workspace), "mcpServers": [], "sessionId": sid}, 20)
        live, failed, error = extension.initial(acp, sid, restored)
        assert not failed and not error and "tutorial" in live, (failed, error)
        assert live["tutorial"]["args"] == extension.native_command("tutorial")["args"]
        fork = acp.request("session/fork", {"cwd": str(workspace), "mcpServers": [], "sessionId": sid}, 30)
        assert fork["sessionId"] != sid
        _, failed, error = extension.initial(acp, fork["sessionId"], fork)
        assert not failed and not error, (failed, error)
    finally:
        acp.close()
    print("RESULT restored session after package move pass")
    print("RESULT ACP-only migration, project write, global recall and both offline tutorials pass")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="Native extensions ") as tmp:
        folder = Path(tmp)
        exe = folder / "goose-acp.exe"
        binary = Path(sys.argv[1]).resolve(strict=True)
        shutil.copyfile(binary, exe)
        for dll in binary.parent.glob("*.dll"):
            shutil.copyfile(dll, folder / dll.name)
        with patch.dict(os.environ, APPDATA=tmp), ThreadingHTTPServer(
                ("127.0.0.1", int(os.environ["RED_SCHED_PORT"])), Model) as server:
            server.requests = []
            server.model_state = "resident"
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                check(folder, exe, server)
            finally:
                server.shutdown()
                worker.join()
