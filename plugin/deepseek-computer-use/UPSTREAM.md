# DeepSeek Computer Use

Source [DeepSeek Computer Use guide](https://api-docs.deepseek.com/guides/computer_use/),
“Adding Computer Use via MCP in Other Apps”, Windows instructions reviewed
2026-12-17. The guide describes a command interface without a source commit
or pinned MCP server version. The user installs [DeepSeek Harness](https://www.deepseek.com/en/harness/)
separately. This integration contains no DeepSeek binaries, model or copied helper code.

## Contract

Goose connects to `dsh_cua` over stdio. The server command is
`dsh --profile cua-mcp` with `DSH_CUA_CONSENT=elicit`. Brilliance resolves
the installed Windows command before review. It starts an executable directly
or invokes a command shim through the system command interpreter with AutoRun
and delayed expansion disabled. The extension accepts no custom arguments,
environment values or consent modes from the UI.

## Windows file map

- `win/dashboard/goose_computer_use.py` contains the DSH adapter and isolated
  launch entry point. A one-use Windows event ties the launch to the current
  Agent connection. Replaying a saved extension definition cannot start DSH.
  The launcher checks the MCP initialize request for form support and forwards
  the initialize request and later messages unchanged. Goose 1.62 first
  probes server/discover. The launcher declines this optional method locally
  so Goose sends initialize before the helper receives any data.
- `win/dashboard/goose_extensions.py`, `goose_chat.py` and `goose_settings_forms.js`
  handle the live inventory, review and disconnect. `goose_composer.py`
  holds queued drafts. `goose_recipe_runs.py` reserves the interactive extension ID.
  Existing `goose_tools.py` and `goose_tools.js` handle interactive ACP forms.
- Run `win/tests/goose_computer_use_live.py` with the packaged Goose ACP
  executable to test discovery, stdio, forms and disconnect with an inert shim.
- `win/tests/goose_computer_use_test.py` checks the contract with a fake ACP
  peer and mocked process launch. `win/tests/goose_tools_test.py` exercises
  form submission, rejection, cancellation and expiry. These tests do not
  qualify a real DSH installation, its specific question schema or a model.

See [Desktop setup](../../docs/DEEPSEEK-COMPUTER-USE.md).
