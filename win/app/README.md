# Brilliance desktop host

Open `Brilliance Desktop.exe` at the top of the extracted Windows x64 ZIP. It finds the Dashboard in the active package and opens its native window. Closing the window drains Brilliance by default. To keep serving, choose **Keep running in the notification area when closed** in **Settings** or **Keep running when closed** in the window's system menu. The notification-area icon offers **Open Brilliance Desktop** and **Quit Brilliance Desktop**. Double-clicking `Brilliance Desktop.exe` again opens or restores the existing window for that install.

For the production API, run `".\Brilliance Server.cmd" <profile>` in Command Prompt from the install folder or
`& ".\Brilliance Server.cmd" <profile>` in PowerShell. Double-click the server launcher for the recommended profiles.

The welcome screen opens at launch unless **Don't show this again** is selected.
It opens the sandbox, prepares a prompt for a local coding agent, and opens the offline server guide.
The checkbox lives in `user/dashboard/preferences.json`, shared by updated and rolled-back packages.
The sidebar **Welcome** button always opens the screen.

In **Local Models**, **Switch to …** checks the new profile and its files, port, API key reference and
estimated host RAM before asking the current server to stop. A failed check leaves it running.
If an update fails after shutdown preparation, Desktop resumes accepting Sandbox and scheduled work;
it does not restart cancelled requests or reload a stopped model.

The bootstrap is a small C++20 Win32 executable. The versioned host uses Microsoft's WebView2 COM interfaces through `WebView2Loader.dll`. Both executables use the project's pinned clang and Windows toolchain with a static C++ runtime. WebView2 owns rendering. The bundled Python companion owns the loopback HTTP server, Goose, and managed Radiance.

## Portable layout

The desktop app requires Windows 11 x64 with its built-in Evergreen WebView2.
If the runtime is unavailable, the startup dialog directs the user to Microsoft's
Evergreen Standalone Installer (x64) and gives the private runtime location.

```text
Brilliance Desktop.exe
Brilliance Server.cmd
README.txt
serve.ps1
user/
  dashboard/
    companion.log
    webview2/
WebView2Runtime/                 optional private x64 Fixed Version
versions/<version>/             active after side-by-side update
current                         junction to the active version
```

A flat ZIP starts with its package files at the top level. Each package includes the following paths.

| Path | Purpose |
| --- | --- |
| `Brilliance Desktop.exe` | Stable root bootstrap |
| `Brilliance Server.cmd` | Foreground API launcher that forwards to root `serve.ps1` |
| `MANIFEST.json` | Package identity and verified file hashes |
| `README.txt` and `docs/` | Offline quick start and bundled guides |
| `bin/BrillianceDashboard.exe` | Versioned Windows desktop host |
| `bin/WebView2Loader.dll` | x64 Microsoft loader from the pinned SDK |
| `dashboard/dashboard.py` | Versioned companion and its sibling renderer assets |
| `runtime/python/python.exe` | Private x64 Python and its standard library and DLLs |
| `tools/goose/goose-acp.exe` | Private Goose ACP |
| `tools/goose/goose.exe` | Inert notice required by earlier updaters. It launches nothing. |
| `tools/dashboard.ps1` | Optional browser launcher |
| `runtime/webview2/` | Optional x64 Fixed Version runtime shipped with the package |

The bootstrap follows `current` and supports `current.old` during an interrupted switch. It uses the flat package before the first update. It resolves the junction to a physical version before launching its host, which keeps that version pinned for the session. The WebView2 profile, companion state and data use the stable `user` tree. The process has one instance per canonical install root and Windows session. It holds the instance while the companion starts or drains.

The host first probes for Evergreen WebView2. If it is missing, it probes the package's `runtime/webview2` and then the install root's `WebView2Runtime`. Each fixed-runtime directory must contain `msedgewebview2.exe` directly. If both probes fail, the error dialog gives the folder and Microsoft's x64 Fixed Version download page. [Microsoft WebView2 distribution guidance](https://learn.microsoft.com/microsoft-edge/webview2/concepts/distribution)

The host opens the companion with hidden process creation, absolute paths and inherited private stdin/stdout pipes. It accepts the bound port from the child, so nothing needs to reserve a port between selection and use. WebView2 navigation stays on that loopback origin. User-clicked HTTPS links that request a new window open in the default browser. The host keeps a failed drain running and offers a retry. The companion log captures diagnostics.

## Desktop workflows

Sandbox uses the bundled Goose ACP process for chats, History and reviewed recipe runs. The
provider and model determine which attachments, usage details, thinking controls and tool actions
are available. Desktop runs Memory and Tutorial as local stdio MCP extensions with its private Python.
It schedules recipes with bundled ACP. No Goose CLI is installed or downloaded. See the user guide for History transfer, recipe review, and **Recipes → Schedules**.
[Brilliance Desktop guide](../DASHBOARD.md)

The pinned Goose runtime handles structured forms. Goose retains accepted answers with its native
chat history until that chat is deleted. Requests to open a URL from an MCP form are currently
unsupported. A supported keyed provider needs its own **Provider access** opt-in for schedules.
The keyed schedule check uses a credential stand-in. Live keyed execution with Windows Credential
Manager remains unverified. Providers requiring browser sign-in are unavailable for schedules.

**Local Models → Discover on Hugging Face** lists popular Hugging Face repos with a Radiance `.rad`
container. The companion asks Hugging Face anonymously, only when the section opens or **Refresh** is
pressed, and saves the lists for an hour in `user/dashboard/discover-cache.json`. Download opens the
usual download review; a community container is marked untested there. **Settings → Show Discover**
turns it off. [Discover models on Hugging Face](../DASHBOARD.md#discover-models-on-hugging-face)

On a PC with no model yet, the Sandbox suggests a first model that matches the largest graphics card
and opens its download review; after the download, the app loads it and opens the chat. Local Models
shows a fit hint on every profile, the load's progress, and a plain-language cause when a load fails.
**Help** in the sidebar opens the desktop guide's glossary, and ⓘ buttons explain terms in place.
[Start with a first model](../DASHBOARD.md#start-with-a-first-model)

## Build and check

Build using `win/app/build.ps1`. Pass `-Toolchain` the existing `.toolchain/toolchain.json`, `-WebView2Sdk` the unpacked SDK directory, and `-OutDir` a project-local build output directory. The build uses the Windows SDK and MSVC version recorded in the manifest. The build reads local inputs only. Use Microsoft.Web.WebView2 `1.0.2903.40` for this host. [Microsoft SDK package](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.2903.40)

Use `-TestHooks` for the validation build. Run `win/app/tests/run.py --out <output> --d1 <checkout> --python <portable Python directory> --goose <goose-acp.exe>` with Python. The test suite opens a hidden native WebView2 window with GPU acceleration disabled, loads D1 and exits through the companion control pipe. The fixture tests also exercise the native host with a synthetic drain refusal and retry. `-WithoutWebView2` with `-TestHooks` builds only for checks that can run without the SDK. Release packaging uses the default build switches.

## Package the desktop app

Use `win/package.ps1` with the Brilliance build directory. Packaging builds the native host
from the checkout and stages the pinned Python from the toolchain manifest. Point
`-WebView2Sdk` to the extracted NuGet SDK, `-GooseAcp` to the Windows x64 Goose ACP 1.62.0
executable and
`-GooseLicense` to the upstream license shared by both executables.
The build needs no CLI archive. Desktop offers to download it on demand and verifies both hashes.
The defaults are `.toolchain/webview2/`, `.toolchain/goose/goose-acp.exe`,
and `LICENSE.txt` beside Goose.
[Goose release](https://github.com/aaif-goose/goose/releases/tag/v1.62.0) · [Goose license](https://raw.githubusercontent.com/aaif-goose/goose/v1.62.0/LICENSE)

Set `-BetterBenchDir` to the local BetterBench checkout when it is somewhere
other than beside the Brilliance checkout. Packaging uses the pinned source
commit and the checkout's NumPy 2.5.5 Windows x64 CPython 3.13 installation in
`.venv`. Both are installed in the private Python as part of packaging.

The package manifest covers the native launcher, renderer, private runtimes, and notices.
During an update the updater keeps the desktop and server launchers at the root, or copies them
from the verified package if absent. Both follow the active version after rollback.
The new host finishes removing the old flat files
after the old host has exited. The stable `user/` directory holds session history and settings.

### Private companion protocol

The native host runs the package's Python with `-E -s -B -u` and the following arguments.

```text
dashboard/dashboard.py --desktop --port 0 --user-dir <root>/user
  --state-dir <root>/user/dashboard --goose <active>/tools/goose/goose-acp.exe
```

The protocol uses flushed ASCII stdout lines, one message per line. Ordinary Python and PowerShell diagnostics go to stderr, which the launcher directs to `user/dashboard/companion.log`.

- **Startup.** After binding and constructing the desktop companion, write `READY <port>` once. The host opens `http://127.0.0.1:<port>/`.
- **Native quit.** On `QUIT` from stdin or EOF, gate new model starts, download confirmations and Goose requests. Coordinate with any launch or drain already in progress. Close Goose work and use the existing Ctrl-Break and exit-wait logic for any owned Radiance server. Exit zero after the drain and HTTP server cleanup complete. Leave externally managed servers alone.
- **Native scheduler.** The Desktop companion owns the local cron clock and SQLite history.
  It starts one isolated Goose ACP process per occurrence over standard input and output.
  There is no dedicated scheduling server. Local requests use the existing Dashboard listener
  with a separate per-run token and the approved model. The clock continues in the tray with
  Keep running enabled. Quit and update stop new starts, cancel active runs and wait for the
  workers. Reopening restores approved definitions and pauses.
- **Drain failure.** If the engine or its ranks remain, write the reason to stderr and emit `DRAIN_FAILED`. Keep the companion and the engine's tracking alive and accept a later `QUIT`. On parent EOF, attempt a drain and keep ownership information and diagnostics if it fails. The host never terminates the engine or the companion forcibly.
- **D6 reopen.** After an installed update has been verified and the user chooses to reopen, write `REOPEN` and exit zero. The bootstrap passes the old bound port to the new host. The companion sends this from its private process channel.

The new desktop arguments alter only desktop mode. Keep the existing loopback request validation for renderer actions.
