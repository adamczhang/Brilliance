"""Offline stdio MCP transport for Brilliance's two bundled extensions."""

import json
import sys
from pathlib import Path

MAX_LINE = 1024 * 1024
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


def serve(name, extension, source, sink):
    initialized = False
    while line := source.readline(MAX_LINE + 2):
        # MAX_LINE bounds the JSON line itself, not the trailing CRLF.
        ending = 2 if line.endswith(b"\r\n") else int(line.endswith(b"\n"))
        if len(line) - ending > MAX_LINE:
            return 1
        ident = None
        try:
            message = json.loads(line)
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                raise ValueError()
            if "id" not in message:
                continue
            ident = message["id"]
            if type(ident) not in (str, int):
                ident = None
                raise ValueError()
            op = message.get("method")
            params = message.get("params", {})
            if not isinstance(params, dict):
                raise ValueError()
            if op == "initialize" and not initialized:
                version = params.get("protocolVersion")
                result = {"protocolVersion": version if version in VERSIONS else VERSIONS[0],
                          "capabilities": {"tools": {}}, "serverInfo": {"name": "brilliance-" + name, "version": "1"},
                          "instructions": extension.instructions()}
                initialized = True
            elif op == "ping":
                result = {}
            elif not initialized:
                raise ValueError()
            elif op == "tools/list":
                result = {"tools": extension.tools()}
            elif op == "tools/call":
                tool = params.get("name")
                arguments = params.get("arguments", {})
                meta = params.get("_meta", {})
                if not isinstance(arguments, dict) or not isinstance(meta, dict) or not isinstance(tool, str):
                    raise ValueError()
                try:
                    result = extension.call(tool, arguments, meta)
                except (TypeError, ValueError, OSError, KeyError, RuntimeError):
                    hint = ("Choose first-game or build-mcp-extension." if name == "tutorial" else
                            "Check the category, scope and folder permissions. Each category is limited to "
                            "256 KiB. Try one category at a time.")
                    result = {"isError": True, "content": [{"type": "text", "text": hint}]}
            else:
                raise NotImplementedError()
            reply = {"result": result}
        except NotImplementedError:
            reply = {"error": {"code": -32601, "message": "Method not found"}}
        except (ValueError, TypeError, RecursionError, OSError):
            reply = {"error": {"code": -32602, "message": "Invalid request or unavailable extension"}}
        sink.write((json.dumps({"jsonrpc": "2.0", "id": ident, **reply}) + "\n").encode("ascii"))
        sink.flush()
    return 0


def main(argv):
    # -I excludes the workspace, user packages and Python environment overrides.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if argv == ["tutorial"]:
        import goose_tutorial as extension
    elif len(argv) == 2 and argv[0] == "memory" and Path(argv[1]).is_absolute():
        from goose_memory import Memory
        extension = Memory(Path(argv[1]), Path.cwd())
    else:
        return 2
    return serve(argv[0], extension, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
