"""One interactive Goose connection to DeepSeek Harness's stdio MCP profile.

Also runs under isolated Python as the extension launcher. Goose can persist
session extensions, so the command alone must never be enough to start DSH.
"""

import json
import os
import re
import secrets
import subprocess
import sys
import sysconfig
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath


KEY = "dsh_cua"
NAME = "DeepSeek Computer Use"
PROFILE = ["--profile", "cua-mcp"]
CONSENT = "DSH_CUA_CONSENT"
EVENT = "Local\\Brilliance-DSH-"
COMMANDS = ("dsh.exe", "dsh.cmd", "dsh.bat")


def safe_path(path):
    # The desktop installer can provide a cmd shim. Never interpolate an
    # argument from the browser or expand command metacharacters in its path.
    p = PureWindowsPath(path)
    return (p.is_absolute() and re.fullmatch(r"[A-Za-z]:", p.drive) is not None
            and p.name.lower() in COMMANDS and ".." not in p.parts
            and not re.search(r'[\x00-\x1f"%!&|<>^:]', str(path)[2:]))


def find_dsh():
    # Avoid Windows' implicit current-directory search (the chat workspace).
    for raw in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(raw.strip('"'))
        if not folder.is_absolute() or len(folder.drive) != 2:
            continue
        for name in COMMANDS:
            path = folder / name
            if safe_path(path) and path.is_file():
                return str(path)
    return None


def offer(session):
    if session.recipe_origin or session.launch_setup:
        return None, "Computer Use is unavailable in recipes."
    if session.mode != "agent":
        return None, "Switch this Sandbox chat to Agent to use Computer Use."
    if not getattr(session.acp, "computer_use_forms", False):
        return None, "Computer Use requires Desktop’s Goose 1.62.0 client with interactive forms."
    if sys.platform != "win32" or sys.getwindowsversion().build < 22000 or sysconfig.get_platform() != "win-amd64":
        return None, "Computer Use requires Windows 11 x64."
    path = find_dsh()
    if not path:
        return None, ("Install DeepSeek Harness, choose Application → Manage dsh Command → Install, "
                      "then restart Desktop. Use a trusted local installation on PATH.")
    return path, ""


@contextmanager
def launch_ticket():
    import _winapi

    name = EVENT + secrets.token_hex(32)
    # Auto-reset consumes the grant on the first wait. Closing the last
    # handle also invalidates any unused grant, including on Desktop exit.
    handle = _winapi.CreateEventW(0, False, True, name)
    if not handle:
        raise OSError("Windows could not create a Computer Use launch ticket.")
    try:
        yield name
    finally:
        _winapi.CloseHandle(handle)


def consume_ticket(name):
    if sys.platform != "win32" or not re.fullmatch(re.escape(EVENT) + "[a-f0-9]{64}", name):
        return False
    import _winapi

    try:
        handle = _winapi.OpenEventW(_winapi.SYNCHRONIZE, False, name)
        if not handle:  # CPython can return None for an expired named event.
            return False
    except OSError:
        return False
    try:
        return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
    finally:
        _winapi.CloseHandle(handle)


def extension(path, ticket):
    return {"type": "mcp", "timeout": 600, "envKeys": [], "server": {
        "type": "stdio", "name": KEY, "command": sys.executable,
        "args": ["-I", "-B", "-u", str(Path(__file__).resolve()), ticket, path],
        # Goose 1.62 refuses inline environment values. The launcher sets
        # consent itself in the fresh child environment after verification.
        "env": [],
    }}


def supports_forms(line):
    # MCP 2025-06-18 used {} for form support. Newer clients may
    # advertise form and URL capabilities independently.
    try:
        request = json.loads(line)
        caps = request["params"]["capabilities"]["elicitation"]
        return (request["method"] == "initialize" and isinstance(caps, dict)
                and (not caps or isinstance(caps.get("form"), dict)))
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def invocation(path):
    if not safe_path(path):
        raise ValueError("Unsafe DSH command path.")
    if path.lower().endswith(".exe"):
        return [path, *PROFILE], path
    # Supply CreateProcess with the system interpreter and the exact quoted
    # cmd command line. Disable AutoRun and delayed expansion for the shim.
    cmd = os.path.join(os.environ["SystemRoot"], "System32", "cmd.exe")
    return f'cmd.exe /d /v:off /s /c ""{path}" --profile cua-mcp"', cmd


def launch(args, source):
    if len(args) != 2 or not consume_ticket(args[0]):
        return 1
    path = args[1]
    command, executable = invocation(path)
    hello = source.readline(65537)
    # Goose probes modern MCP discovery before trying the initialize
    # handshake. Decline the optional probe locally, before starting DSH.
    try:
        probe = json.loads(hello)
    except (ValueError, RecursionError):
        return 1
    if isinstance(probe, dict) and probe.get("method") == "server/discover":
        if not hello.endswith(b"\n") or type(probe.get("id")) not in (int, str):
            return 1
        print(json.dumps({"jsonrpc": "2.0", "id": probe["id"],
                          "error": {"code": -32601, "message": "Method not found"}}), flush=True)
        hello = source.readline(65537)
    if not hello.endswith(b"\n") or not supports_forms(hello):
        return 1
    # Do not forward Goose's relay credentials, overrides or other secrets.
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT",
               "TEMP", "TMP", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
               "USERPROFILE", "LOCALAPPDATA", "APPDATA", "OS", "LANG"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env[CONSENT] = "elicit"
    # DSH writes straight to Goose. Forward the original initialize request
    # and subsequent stdin bytes unchanged, including form answers and EOF.
    with subprocess.Popen(command, executable=executable, cwd=os.path.dirname(path), env=env,
                          stdin=subprocess.PIPE, stdout=sys.stdout.buffer, stderr=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW) as child:
        with child.stdin:
            child.stdin.write(hello)
            child.stdin.flush()
            while chunk := source.read1(65536):
                child.stdin.write(chunk)
                child.stdin.flush()
        return child.wait()


if __name__ == "__main__":
    sys.exit(launch(sys.argv[1:], sys.stdin.buffer))
