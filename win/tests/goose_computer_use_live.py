"""Run the packaged Goose ACP with a local, inert DSH stand-in. No model or app access."""

import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


def serve():
    assert os.environ["DSH_CUA_CONSENT"] == "elicit"
    assert sys.argv[2:] == ["--profile", "cua-mcp"]
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        result = {}
        if request["method"] == "initialize":
            params = request["params"]
            assert isinstance(params["capabilities"]["elicitation"]["form"], dict)
            Path("initialized").touch()
            result = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "dsh-fixture", "version": "1"}}
        elif request["method"] == "tools/list":
            result = {"tools": [{"name": "fixture_noop", "description": "Inactive fixture",
                                 "inputSchema": {"type": "object", "properties": {}}}]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


def run(binary, root):
    from goose_foundation_test import GooseChat, History, wait_for
    import goose_computer_use as cua

    shim = root / "dsh.cmd"
    shim.write_text(f'@echo off\n"{sys.executable}" -I -B -u "{Path(__file__).resolve()}" --fixture %*\n',
                    encoding="utf-8")
    chat = GooseChat([str(binary)], root / "goose", "http://127.0.0.1:1", History(root))
    environment = chat.settings.environment

    def isolated(folder):
        return {**environment(folder), "GOOSE_DISABLE_KEYRING": "1", "GOOSE_TELEMETRY_OFF": "1"}

    # Read the empty extension inventory on this private ACP connection. The
    # interactive settings client requires the user's Windows credential store.
    with patch.object(chat.settings, "environment", side_effect=isolated), \
            patch.object(chat.settings, "client", side_effect=lambda: nullcontext(chat.current.acp)), \
            patch.object(cua, "find_dsh", return_value=str(shim)):
        try:
            chat.bind("fixture-model", "", 4096, mode="agent")
            sid = wait_for(chat.snapshot, lambda view: view["state"] == "ready")["session"]
            offer = chat.extension_action(sid)["computer_use"]
            chat.extension_action(sid, {"action": "add", "key": cua.KEY, "confirmed": True,
                                        "consent": offer["consent"]})
            assert chat.snapshot()["computer_use"] and (root / "initialized").exists()
            chat.extension_action(sid, {"action": "remove", "key": cua.KEY})
            assert not chat.snapshot()["computer_use"]
        finally:
            chat.shutdown()


if __name__ == "__main__":
    if sys.argv[1] == "--fixture":
        serve()
    else:
        binary = Path(sys.argv[1]).resolve(strict=True)
        with tempfile.TemporaryDirectory() as scratch:
            run(binary, Path(scratch))
        print("RESULT goose-computer-use-live pass")
