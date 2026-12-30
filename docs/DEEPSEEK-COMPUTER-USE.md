# Archived guide for earlier Brilliance Desktop versions

This guide applies only to older builds that shipped Goose. Current Desktop uses
[µPi](../win/DASHBOARD.md) and has no Computer Use integration.

## DeepSeek Computer Use in earlier Brilliance Desktop builds

In **Sandbox → Agent**, Goose can use DeepSeek Harness (DSH) to see approved
app windows, click, type and scroll. Computer Use starts disconnected. Brilliance
does not install DSH, choose a model, or change your provider.

**Review what is on screen first.** Window contents and tool results can go to
your selected model provider and remain in chat history. Close sensitive windows,
use a disposable document for a first task and stay present. Text in an app can
try to mislead the agent. Decline unexpected access, especially requests for
system mouse or keyboard control.

## Set up once

1. Use Windows 11 x64. Install the latest [DeepSeek Harness desktop app](https://www.deepseek.com/en/harness/).
   In DSH, choose **Application → Manage dsh Command → Install**. Check that
   **Plugins → Computer use** is on. WSL is unsupported.
2. Open a new terminal and verify that `dsh --version` prints a version. Restart
   Brilliance Desktop so it sees the updated Windows PATH.
3. Choose a model and provider that support tool calls and window images.
   DeepSeek recommends **DeepSeek-V4.1-Flash-1214 or later**. On the DeepSeek
   Platform the model ID is `deepseek-flash`. Check the actual version with
   third-party providers. Flash-1017 and V4-Pro lack the specific training.
   Loading a local model alone does not establish Computer Use support.

## Connect and disconnect

1. Open a normal Sandbox chat and select **Agent**. In **Goose settings**, review
   **Tool approval** and any saved tool permissions. For a first try, choose
   **Ask before every tool call**.
2. While the chat is idle, open **Extensions → DeepSeek Computer Use**. Verify
   that the displayed command belongs to the DSH installation you trust.
   Choose **Connect for this chat** and confirm. Close the Extensions dialog.
3. Try a limited task such as “Read the title of my open Notepad window.
   Don't type, save or close anything.” Check any Goose tool request and the
   separate DSH app access question. Review the app name and permission being
   requested before submitting an answer. Decline or cancel if unsure.
4. To stop a task, cancel the turn. When the chat is idle, use **Extensions →
   DeepSeek Computer Use → Remove** to disconnect. Cancelling a turn does not
   undo actions already taken. Disconnect before switching models or providers.
   Switching to **Chat** disconnects the extension.
   Reopening the conversation from history requires a fresh connection.

Computer Use is excluded from extension defaults, recipes and schedules.
Queued drafts pause for manual review while connected. DSH asks for app access
through MCP forms (`DSH_CUA_CONSENT=elicit`). This is separate from Goose's
tool approval settings. Approval can cover multiple actions in the same app.
Never enter credentials in a tool question. Submitted answers can remain in
native Goose history until you delete the chat.

## If it does not connect

- **Missing command** — Check `where.exe dsh` in a new terminal. Desktop looks
  for `dsh.exe`, `dsh.cmd` or `dsh.bat` in absolute local PATH directories.
  Relative entries, UNC paths and paths containing shell metacharacters are
  skipped. Verify the path before confirming.
- **No app question** — Stop the task and check the tool status. The extension
  needs the bundled Goose 1.62.0 client and MCP form support. Unsupported forms,
  URL prompts and expired requests do not grant access. Keep the interactive
  consent setting. Do not work around a failed connection with a global MCP entry.
- **No response from a window** — Some system apps do not support control.
  A locked desktop or a UAC prompt can block it. Handle those prompts yourself.

See the [DeepSeek Computer Use guide](https://api-docs.deepseek.com/guides/computer_use/)
for DSH installation, supported models and OS limitations.
