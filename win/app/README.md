# Brilliance desktop host

The default **Full** edition (`-win64-full.zip`) includes Desktop. **Server** (`-win64-server.zip`)
includes the same engine, profiles and [API launcher](../SERVER.md). Keep each edition
in its own fresh folder.

Open `Brilliance Desktop.exe` at the top of the extracted Windows x64 ZIP. It finds the Dashboard in the active package and opens its native window. Closing the window drains Brilliance by default. To keep serving, choose **Keep running in the notification area when closed** in **Settings** or **Keep running when closed** in the window's system menu. The notification-area icon offers **Open Brilliance Desktop** and **Quit Brilliance Desktop**. Double-clicking `Brilliance Desktop.exe` again opens or restores the existing window for that install.

For the production API, run `".\Brilliance Server.cmd" <profile>` in Command Prompt from the install folder or
`& ".\Brilliance Server.cmd" <profile>` in PowerShell. Double-click the server launcher for the recommended profiles.

Desktop opens on **Models**. The model server runs locally. The
[Desktop guide](../DASHBOARD.md) covers choosing a file, starting the server,
using Chat and running BetterBench in Full.

The bootstrap is a small C++20 Win32 executable. The versioned host uses Microsoft's WebView2 COM interfaces through `WebView2Loader.dll`. Both executables use the project's pinned clang and Windows toolchain with a static C++ runtime. WebView2 owns rendering. The bundled Python companion owns the loopback HTTP server, µPi chat process and managed Radiance.

## Portable layout

The desktop app requires Windows 11 x64 with its built-in Evergreen WebView2.
If the runtime is unavailable, the startup dialog directs the user to Microsoft's
Evergreen Standalone Installer (x64) and gives the private runtime location.

```text
Brilliance Desktop.exe
Updater.exe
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

A flat ZIP starts with its package files at the top level. Full includes the following paths.

| Path | Purpose |
| --- | --- |
| `Brilliance Desktop.exe` | Stable root bootstrap |
| `Updater.exe` | External whole-installation updater |
| `Brilliance Server.cmd` | Foreground API launcher that forwards to root `serve.ps1` |
| `MANIFEST.json` | Package identity and verified file hashes |
| `README.txt` and `docs/` | Offline quick start and bundled guides |
| `bin/BrillianceDashboard.exe` | Versioned Windows desktop host |
| `bin/WebView2Loader.dll` | x64 Microsoft loader from the pinned SDK |
| `dashboard/dashboard.py` | Versioned companion and its sibling renderer assets |
| `runtime/python/python.exe` | Package-local x64 Python shared by the launcher and Desktop |
| `engine/` | Model header reader, plugin selection and compatibility checks |
| `tools/upi/upi.exe` and `tools/upi/LICENSE.txt` | Private µPi 0.5.15 and its license |
| `libexec/brilliance/verified-models.json` | Recorded model configurations and checks |
| `tools/dashboard.ps1` | Optional browser launcher |
| `runtime/webview2/` | Optional x64 Fixed Version runtime shipped with the package |

The bootstrap follows `current`, then `current.old` during an interrupted
switch, then the flat package. It pins the host directory for the session.
The WebView2 profile, companion state and data use the stable `user` tree.
The process has one instance per canonical install root and Windows session.
It holds the instance while the companion starts or drains.

### Desktop and engine selection

Desktop has its own staging step and can run without a bundled engine.
It keeps its renderer, private Python and µPi in the app folder. The
companion can use a separate local Full or Server installation for managed
inference. See the [Desktop guide](../DASHBOARD.md#choose-an-installation).

The command-line launcher reads model headers and chooses plugins using
the installation's `engine/` modules. These run with the standard library,
without starting the Dashboard or loading chat or benchmark tools. Standalone
Desktop carries the same helpers for inspecting models. When you select a
different installation, its launcher makes the final choice for the server.

`Updater.exe` runs the active package's `libexec/brilliance/update.ps1`
directly. Its source, build and tests live in `win/updater/`.
It works without launching Desktop, the server or Python. Desktop has no
update controls, feed checks or installer. On releases with both editions, only
the [December 27 portable updater](../DASHBOARD.md#update-brilliance) uses the
plain `-win64.zip` bootstrap. It offers the latest stable Full on reopen.
Choosing another local engine in Desktop leaves the updater pointed at
its own installation. Updates, repair and rollback apply to the whole
installation and keep its edition.

The `components` section of `MANIFEST.json` records which component owns
each packaged file. Desktop checks compatibility before selecting an
engine. Older packages without this section use the original installation
checks. The shared Python runtime stays available to the command line
when Desktop and its optional tools are absent.

The host first probes for Evergreen WebView2. If it is missing, it probes the package's `runtime/webview2` and then the install root's `WebView2Runtime`. Each fixed-runtime directory must contain `msedgewebview2.exe` directly. If both probes fail, the error dialog gives the folder and Microsoft's x64 Fixed Version download page. [Microsoft WebView2 distribution guidance](https://learn.microsoft.com/microsoft-edge/webview2/concepts/distribution)

The host opens the companion with hidden process creation, absolute paths and inherited private stdin/stdout pipes. It accepts the bound port from the child, so nothing needs to reserve a port between selection and use. WebView2 navigation stays on that loopback origin. User-clicked HTTPS links that request a new window open in the default browser. The host keeps a failed drain running and offers a retry. The companion log captures diagnostics.

## Desktop workflows

**Models** uses a packaged registry based on 61 inputs and 131 launches across both editions.
The results apply to the recorded files, profiles, hardware and checks. A local
file can still be selected without a verified entry. Download review uses the
selected installation's catalog. Desktop does no live discovery.

**Chat** uses the bundled µPi with the local Brilliance endpoint on loopback.
Optional **Agent** mode limits workspace tools to read-only access. There is no
external provider selection, remote control, scheduling, recipe runner, memory
extension or computer use. Desktop does not import Goose history automatically.

**BetterBench** in Full defaults to Quick with advanced options
collapsed. Standalone Desktop omits BetterBench, even when it selects Full.

## Build and check

Build using `win/app/build.ps1`. Pass `-Toolchain` the existing `.toolchain/toolchain.json`, `-WebView2Sdk` the unpacked SDK directory, and `-OutDir` a project-local build output directory. The build uses the Windows SDK and MSVC version recorded in the manifest. The build reads local inputs only. Use Microsoft.Web.WebView2 `1.0.2903.40` for this host. [Microsoft SDK package](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.2903.40)

Use `-TestHooks` for the validation build. Run `win/app/tests/run.py --out <output> --d1 <checkout> --python <portable Python directory> --upi <upi.exe>` with Python. The test suite opens a hidden native WebView2 window with GPU acceleration disabled, loads D1 and exits through the companion control pipe. The fixture tests also exercise the native host with a synthetic drain refusal and retry. `-WithoutWebView2` with `-TestHooks` builds only for checks that can run without the SDK. Release packaging uses the default build switches.

## Package the desktop app

Use `win/app/package-desktop.ps1` to create a runnable Desktop folder for
local testing. Use `win/package.ps1 -Edition Full` with the Brilliance build directory
to create the Full ZIP (the default). Both use `win/app/stage-desktop.ps1` to build the native host
from the checkout. Full supplies the shared Python runtime. The standalone build
stages its own Python from the toolchain manifest. Supply the extracted SDK with
`-WebView2Sdk`, the pinned Windows x64 µPi 0.5.15 executable with `-UpiExe`
and its license with `-UpiLicense`. Defaults are `.toolchain/webview2/`,
`.toolchain/upi/upi.exe` and `LICENSE.txt` beside the executable.
The staging script verifies the executable hash before and after copying it.

For Full only, set `-BetterBenchDir` to the local BetterBench checkout when it is somewhere
other than beside the Brilliance checkout. Packaging uses the pinned source
commit and the checkout's NumPy 2.5.5 Windows x64 CPython 3.13 installation in
`.venv`. Both are installed in the private Python as part of packaging.

The package manifest covers the native launcher, renderer, private runtimes, and notices.
During an update the updater keeps the Desktop, server and updater launchers at the root,
or copies missing launchers from the verified package. They follow the active version after rollback.
The stable `user/` directory holds settings and local data.

### Package boundaries

- **Server** owns the API, service, profiles, model management, inference providers and
  private Python. Both editions use the same serving files.
- **Diagnostics & Tools** owns inspection, stack resolution, conversion, hardware validation,
  BetterBench and NumPy. It requires the matching Server version.
- **Desktop** includes the native host, dashboard and µPi. The standalone build includes its
  own Python and `README-desktop.txt`. Select a local installation in Settings to run models.
- **Updater** builds separately with `win/updater/build.ps1 -Toolchain <manifest> -OutDir <output>`
  and updates a whole Full or Server installation.

`win/package.ps1 -Edition Both` creates Full with all four components and Server with
Server and Updater. Both ZIPs keep the existing launcher and runtime paths. The root
manifest indexes the file lists and digests in `components/<id>/MANIFEST.json`.
Use `-ComponentRoot <folder>` for a separate build tree per component under each package
name. These trees contain the files each component contributes to the ZIP. Use
`win/app/package-desktop.ps1` for a self-contained Desktop build.

To test the tools headlessly, run the following from the source checkout with a fresh
Full extraction and a new destination outside it.

```powershell
python -I -B win/tools/stage_components.py <full-folder> <new-folder> --with-tools
```

This creates a local Server and Diagnostics workspace with an empty `user/` folder.
From the new folder, run `& ".\Brilliance Server.cmd" -ListProfiles` in PowerShell
to check the launcher offline. For a GPU build, follow the
[RDNA4 validation guide](../rdna4/VALIDATE-RDNA4.md) using the workspace's
`tools/validate-rdna4.ps1`. The validator reads the source package name, version,
commit, HIP runtime and GPU targets from `components/validation.json`. Older
validators that require a root manifest must run in the Full extraction.

The workspace omits Desktop, Updater and the root `MANIFEST.json`. Keep the two
component receipts in place. To change versions or replace damaged files, recreate
the workspace in a fresh directory from a complete Full extraction. Only complete
Full and Server installations support updates and repair.

Edit `win/libexec/model-catalog.json` for download metadata and display
labels. Match downloads by repository, revision and remote filename.
If two revisions use the same filename, keep one in the base directory
and give the other a distinct `local_dir`. This keeps both copies on disk.
Use the YAML profiles for server settings and the README tables for
recommendations. Packaging generates `profiles/catalog.json` from those
inputs and verifies the generated data before creating the ZIP.

The package audit verifies a single owner for every file in the manifest,
the component digests and the required versions. The updater checks the
contract and file hashes without importing Python from the package it is
about to install. Individual component updates remain disabled.

### Private companion protocol

The native host runs the package's Python with `-E -s -B -u` and the following arguments.

```text
dashboard/dashboard.py --desktop --port 0 --user-dir <root>/user
  --state-dir <root>/user/dashboard --upi <active>/tools/upi/upi.exe
```

The protocol uses flushed ASCII stdout lines, one message per line. Ordinary Python and PowerShell diagnostics go to stderr, which the launcher directs to `user/dashboard/companion.log`.

- **Startup.** After binding and constructing the desktop companion, write `READY <port>` once. The host opens `http://127.0.0.1:<port>/`.
- **Theme.** The host reads `user/dashboard/preferences.json` before creating the window. After `/api/preferences/theme` saves a choice, emit `THEME dark`, `THEME light`, or `THEME system`. The host applies the matching title bar and canvas, resolves `system` from `AppsUseLightTheme`, and follows `WM_SETTINGCHANGE` for OS changes.
- **Native quit.** On `QUIT` or EOF, refuse new work, close chat and coordinate
  with any launch or drain in progress. Use Ctrl-Break and wait for owned
  Radiance processes. Leave externally managed servers alone.
- **Drain failure.** If the engine or its ranks remain, write the reason to stderr and emit `DRAIN_FAILED`. Keep the companion and the engine's tracking alive and accept a later `QUIT`. On parent EOF, attempt a drain and keep ownership information and diagnostics if it fails. The host never terminates the engine or the companion forcibly.

The new desktop arguments alter only desktop mode. Keep the existing loopback request validation for renderer actions.
