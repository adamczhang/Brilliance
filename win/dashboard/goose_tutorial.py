"""Native offline Tutorial MCP server content for Brilliance Desktop.

Replaces the CLI-launched Goose tutorial extension with local, original guides
served over stdio. No network, no shell, no CLI, no filesystem reads or writes.
The transport layer handles JSON-RPC framing; this module provides the
instructions, tool descriptors and tool dispatch.
"""

TOOL_NAME = "load_tutorial"
TOOL_DESCRIPTION = (
    "Load a specific tutorial by name. The tutorial will be returned as markdown "
    "content that provides step by step instructions."
)
NAME_DESCRIPTION = "Name of the tutorial to load, e.g. 'first-game' or 'build-mcp-extension'"

FIRST_GAME = """# Build your first game - Guess the Number

Help the user build a small game that runs offline in a browser. Work through
one step at a time. Ask for consent before creating or opening any file.

## 1. Design the game

Ask the player to choose an upper limit, for example 20. The computer picks
a whole number from 1 through that limit. The player gets one guess per turn
and a clue after each miss. Ask how many guesses would feel fair.

**Checkpoint** - wait for both choices. Explain how a higher or lower clue
lets the player cut the range in half. Ask them to pick a first guess.

## 2. Make a playable page

Show the code below with their chosen limits. Explain how the random target,
remaining guesses and button work. Have the user save it as a new file named
`guess.html` in an approved folder. In Notepad choose All files and UTF-8.
Use no external libraries or network requests.

```html
<!doctype html>
<meta charset="utf-8">
<title>Guess the Number</title>
<style>body{font:18px system-ui;max-width:32em;margin:10vh auto;padding:1em}
button,input{font:inherit;padding:.4em} output{display:block;margin:1em 0}</style>
<h1>Guess the Number</h1>
<form><label>Guess <input type="number" min="1" required></label>
<button>Check</button></form>
<output aria-live="polite"></output>
<button onclick="location.reload()">Play again</button>
<script>
const limit = 20;
let left = 6;
const target = 1 + Math.floor(Math.random() * limit);
const input = document.querySelector('input');
const out = document.querySelector('output');
input.max = limit;
out.textContent = "Pick 1 to " + limit + ". Guesses left " + left;
document.querySelector('form').onsubmit = event => {
  event.preventDefault();
  const guess = input.valueAsNumber;
  left--;
  const won = guess === target;
  const clue = guess < target ? "Higher!" : "Lower!";
  out.textContent = won ? "You got it!" : left === 0 ?
    "The number was " + target : clue + " Guesses left " + left;
  input.disabled = won || left === 0;
  document.querySelector('form button').disabled = input.disabled;
  input.value = "";
  input.focus();
};
</script>
```

## 3. Test and improve

**Checkpoint** - ask the user to open the file in their browser. Try 0, then
a valid guess. Check that only the valid guess costs a turn. Play until a win
or loss, then use Play again. Ask what happened before proposing a change.

Offer one variation, such as a warmer or colder clue. Ask the player what
state the game would need to remember between guesses. Let them try it first.
"""


BUILD_MCP_EXTENSION = """# Build a Simple Local stdio MCP Extension in Brilliance (Offline)

An original, hands-on guide to making one tiny Model Context Protocol (MCP)
server that runs entirely on this Windows PC and talks to Brilliance Desktop
over standard input and output. Everything stays local: no downloads, no
network requests, no terminal session and no secrets.

The server will expose one tool, `local_echo`, that repeats a short message.
That is small enough to verify in a single turn and complete enough to show the
whole MCP loop.

## Safety rules for this guide

- Ask before creating, editing or deleting any file, and before enabling any
  extension.
- Stay inside one dedicated folder the user approves. Never touch system
  folders, credentials, keyrings or other projects.
- Do not run shell commands, install packages, fetch URLs or start a server
  yourself. Brilliance launches the local server only after the user enables it.
- Do not batch tool calls; explain each step first, then wait for the user.
- If anything is unclear or fails, stop and describe what happened before
  suggesting the next step.

### 1. Consent checkpoint: explain the plan

Tell the user what this guide will do: write one small Python file using only
the standard library, register it as a local stdio extension in Brilliance
Desktop's Goose settings, then call its single tool once in a new chat.

Ask: "May I draft a local extension file and guide you through enabling it?"
Stop until the user agrees. No file is created by this tutorial itself.

### 2. Choose a local folder

Ask the user to pick an empty folder inside their Brilliance user data, for
example `<Brilliance user folder>/mcp/local-echo`. Confirm the exact path with
them, and check that no important file would be overwritten.

- If the folder already contains files, ask whether to choose a different
  folder instead of overwriting anything.
- Only propose a `server.py` file inside the approved folder.
- Never ask the user to paste tokens, passwords or API keys into the config.

### 3. Draft the stdio server

After consent, show the user this complete, self-contained `server.py` and let
them create it with their preferred local text editor (no terminal needed).
It uses only Python's standard library, reads one JSON-RPC request per line
from stdin, writes one JSON-RPC response per line to stdout, and never touches
the network or the filesystem.

```python
import json
import sys

# Windows pipes default to the ANSI code page. The binary streams keep UTF-8
# JSON intact in both directions and avoid CRLF translation on stdout.
TOOL = {
    "name": "local_echo",
    "description": "Repeat a short message from a local offline MCP server.",
    "inputSchema": {
        "type": "object",
        "required": ["message"],
        "properties": {"message": {"type": "string", "maxLength": 500}},
    },
}


def send(payload):
    sys.stdout.buffer.write((json.dumps(payload, ensure_ascii=False) + "\\n").encode("utf-8"))
    sys.stdout.buffer.flush()


for line in sys.stdin.buffer:
    try:
        request = json.loads(line)
    except ValueError:
        continue
    method = request.get("method")
    request_id = request.get("id")
    if request_id is None:
        continue  # notifications, such as notifications/initialized
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "brilliance-local-echo", "version": "1.0.0"},
        }})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": request_id, "result": {"tools": [TOOL]}})
    elif method == "tools/call":
        params = request.get("params") or {}
        arguments = params.get("arguments") or {}
        message = arguments.get("message")
        if params.get("name") != "local_echo":
            send({"jsonrpc": "2.0", "id": request_id, "error": {
                "code": -32601, "message": "Unknown tool"}})
        elif not isinstance(message, str) or len(message) > 500:
            send({"jsonrpc": "2.0", "id": request_id, "result": {
                "content": [{"type": "text", "text": "Enter a message of up to 500 characters."}],
                "isError": True}})
        else:
            send({"jsonrpc": "2.0", "id": request_id, "result": {
                "content": [{"type": "text", "text": "Local echo: " + message}]}})
    else:
        send({"jsonrpc": "2.0", "id": request_id, "error": {
            "code": -32601, "message": "Unsupported method"}})
```

Checkpoint: ask the user to confirm the file exists at the agreed path before
moving on. Explain that stdout carries protocol messages only, so diagnostic
text should go to stderr if they ever add any. The binary streams are deliberate:
Windows pipes default to the ANSI code page, so ordinary text input and output
would garble non-ASCII UTF-8 messages such as accented letters or emoji.

### 4. Register the extension in Desktop

Guide the user through the UI, one action at a time:

1. Open Goose settings from Brilliance Desktop and choose the Extensions view.
2. Add a custom stdio extension named `Local Echo`.
3. For the command, choose the Python interpreter bundled with Brilliance
   Desktop (runtime/python/python.exe in the current installation).
4. For arguments, add the full path to the approved `server.py`.
5. Leave environment variables empty and set no keys or tokens.

Checkpoint: pause and ask the user to confirm the saved command and arguments
before enabling the extension. Do not change any other extension's settings.

### 5. Test with one tool call

1. Ask the user to open a new chat and switch to Agent mode.
2. Ask them to open "Extensions" and enable only `Local Echo` for this
   chat, then review tool approval in Goose settings.
3. Explain what will happen before anything runs: Brilliance starts the local
   server process, lists `local_echo`, and sends one call with a short message.
4. Ask for explicit consent, then call `local_echo` once with a harmless
   message such as "hello from Brilliance".
5. Show the returned text block and confirm it matches the message. Stop here:
   do not chain extra calls.

### 6. If something does not work

Stay calm and offline. Check the usual causes in order, asking before each
change:

- The command points at the bundled Python runtime that exists on this PC.
- The argument is the exact path to `server.py`, including spaces handled by
  the settings dialog.
- Only `Local Echo` is enabled in this chat's extension list.
- The script prints valid JSON lines to stdout and nothing else.

If the server misbehaves, ask the user to disable the extension first. Never
fix it with a terminal command, package install or web search.

### 7. Wrap-up checkpoint

Ask whether the user wants to keep `Local Echo`, disable it, or extend it with
a second safe tool (for example, one that reads a chosen local text file only
after explicit consent). Do not delete or edit the script without a fresh
approval.
"""

TUTORIALS = {
    "build-mcp-extension": BUILD_MCP_EXTENSION,
    "first-game": FIRST_GAME,
}


def _available_tutorials():
    """First-line titles in the same order as the original tutorial probe."""
    return "".join(
        f"- {slug}: {text.splitlines()[0].lstrip('# ').strip()}\n"
        for slug, text in TUTORIALS.items()
    )


def instructions():
    """Server instructions returned to the assistant on initialize."""
    return (
        "Because the Brilliance native tutorial extension is enabled, the user may be new to "
        "Brilliance Desktop or looking for help with a specific feature. Proactively offer a "
        "relevant tutorial when appropriate.\n\n"
        "Available tutorials:\n"
        f"{_available_tutorials()}\n"
        "Load a tutorial's markdown with the load_tutorial tool, then walk through it with the "
        "user step by step. Stay interactive: explain what comes next before each action, do not "
        "batch several tool calls in a row, and pause at every checkpoint for the user's "
        "understanding and participation.\n\n"
        "**Important**: These guides are offline and Desktop-only. Never use a "
        "terminal, a web search or a download, and never create, change, enable or run anything "
        "without the user's explicit consent."
    )


def tools():
    """MCP tools/list descriptors, matching the original tutorial extension."""
    return [{
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "required": ["name"],
            "properties": {
                "name": {
                    "description": NAME_DESCRIPTION,
                    "type": "string",
                }
            },
            "type": "object",
        },
    }]


def call(name, arguments, meta=None):
    """Dispatch an MCP tools/call request and return a CallToolResult dict.

    Invalid tool names, argument shapes or tutorial slugs raise ValueError.
    The MCP adapter returns an isError tool result with a safe hint.
    """
    if not isinstance(name, str) or name != TOOL_NAME:
        raise ValueError(f"Unknown tool '{name}'")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("Tool metadata must be an object.")
    slug = arguments.get("name")
    if not isinstance(slug, str) or not slug:
        raise ValueError("Enter a tutorial name.")
    if slug not in TUTORIALS:
        raise ValueError(f"Could not locate tutorial '{slug}'")
    return {
        "content": [{
            "type": "text",
            "text": TUTORIALS[slug],
            "annotations": {"audience": ["assistant"]},
        }]
    }
