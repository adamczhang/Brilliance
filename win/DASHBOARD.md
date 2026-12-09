# Brilliance Desktop

Extract the entire Windows ZIP into a folder you can write to, then double-click
`Brilliance Desktop.exe`. The desktop app requires Windows 11 x64 with its built-in
Microsoft Edge WebView2 Evergreen runtime. Python, Goose ACP and BetterBench
are included. The welcome screen opens when the desktop app starts.

- **Open the desktop app** to load, discover and test models in the Goose agent harness.
- **Agent-driven** provides a prompt with your install path and bundled instructions to copy into a coding agent.
  Copy it into your agent and read the [offline operating guide](AGENT-INSTRUCTIONS.md) for details.
- **Open server guide** shows commands for starting, checking and stopping the production API.
  [Server command sheet](SERVER.md)

Select **Don't show this again** to skip the screen on launch. Select **Welcome** in the sidebar
whenever you want to reopen it or change that setting. **?: README** opens the offline quick start.

Open **Settings** to choose Dark, Light or System appearance. Dark is the default. The choice stays
in `user/dashboard/preferences.json` across updates and rollbacks.

Unzip into a folder path of at most **146 characters**, including its drive and
parent folders. Count a supplementary Unicode character such as an emoji as two.
For side-by-side updates, leave room within those 146 characters for
`\versions\<version>`. If Windows reports that the name is too long, move the
whole folder, including `user/`, to a shorter writable location and reopen it.

If WebView2 is missing, install Microsoft's **Evergreen Standalone Installer (x64)**
and reopen Brilliance. For a private runtime, download the **x64 Fixed Version** and
extract its contents so `WebView2Runtime/msedgewebview2.exe` sits beside the
app's other files under the extracted folder. Then open `Brilliance Desktop.exe` again.
The private option needs no administrator access. [Microsoft WebView2 downloads](https://developer.microsoft.com/microsoft-edge/webview2/#download-section)

Closing the app window stops its managed model and exits. In **Settings**, choose **Keep running
in the notification area when closed** to leave the app and managed model running. This option
is also available from the window's system menu. Use the
notification-area icon or double-click `Brilliance Desktop.exe` to reopen that window.
**Quit Brilliance Desktop** stops the model and closes the app.

For the production API, run `"Brilliance Server.cmd" <profile>` in Command Prompt or
`& ".\Brilliance Server.cmd" <profile>` in PowerShell.

The optional browser launcher is `.\tools\dashboard.ps1` in the package or
`.\win\dashboard.ps1` in a source checkout. It opens <http://127.0.0.1:8338/>.
In a checkout, use Python 3.10 or newer and pass `-Goose` with the path to Goose
ACP 1.62.0. Both launchers accept `-NoBrowser` and `-Engine`.
[Goose v1.62.0](https://github.com/aaif-goose/goose/releases/tag/v1.62.0)

## Load a model

1. Open **Local Models** and use **Recommended** to select a profile that fits your available GPUs. The
   list comes from the same catalog as Brilliance setup. **Official model list** opens the README’s
   recommendations.
2. **Load model** uses a detected copy. You can also paste an absolute `.rad` path or use **Browse**
   to start from a local drive. **Detect local models** scans fixed local drives in the background.
   On the first desktop launch the same scan starts as the window opens. You can cancel it at any
   time and keep the previous catalog. **Scan settings** lets you limit the scan to named folders or
   exclude folders. The scan skips junctions, other reparse points, system folders and common
   application caches. It reads filenames, file sizes and the four-byte Radiance signature.
   **Local files** shows the catalog in `user/dashboard/local-models.json`; files that disappear
   drop out of the list. Scan settings are in `user/dashboard/preferences.json`.
3. If you need the model, **Download & load** shows its source, file, documented size, and
   destination and free space for review. The desktop app downloads into `user/models/` inside
   your portable folder unless you configured a model store. Deleting the portable folder deletes
   models stored there. To save this download elsewhere, enter an absolute local folder, choose
   **Check folder** and review its available space. Confirm to start Brilliance’s fetcher. The
   app shows bytes, rate and time remaining. **Cancel download** keeps partial files so a later
   **Download & load** can resume. Closing the app during a download asks whether to cancel it.
   For a gated repo, accept its terms at the source and configure the fetcher’s
   usual credentials before starting the dashboard.
4. **Load settings** lets you override PCI buses, context tokens, parallel requests, and the engine port,
   or turn drafting off. Blank values keep the defaults. If the engine port is unavailable, enter a
   different port and retry. Changes apply on the next load.
5. Open **Startup log** in **Local Models** to see the engine's launch output. **Stop model** asks
   the managed Radiance process to drain and exit. Closing the browser
   leaves the companion running. Ctrl-C in the companion’s PowerShell cancels a download or drains
   a started model before exiting.

## Connect a local API client

Before loading a model, expand **Load settings** and choose **Enable local API**.
Enter a key reference such as `env:RADIANCE_API_KEY` or `file:C:\Keys\radiance.txt`.
The environment variable must be available to the app. A key file holds the key
on one line. A blank reference uses `api_key` in `user/settings.json`. Keep the
key in your own environment or file and enter the same key in your client.

When the model is ready, **Local OpenAI-compatible API** shows the base URL and
exact model ID. Configure your client with both values and your key as a bearer
credential. The endpoint listens on this PC's loopback address and closes when
you stop the model. Choose API mode again when you load another model.

## Sandbox

Choose a served model in **Sandbox** and send a message. Brilliance Desktop starts a local Goose ACP
subprocess and streams its reply. **New chat** starts a fresh Goose session. Changing the served
model in the chat selector starts a new session with that exact model ID. **Stop reply** cancels the
active turn, including pending tool requests.

Use **Attach files** or drop files on the composer. You can also paste an image into
the message. The file picker lists the inputs the loaded Radiance chat model supports.
Sandbox accepts PNG, JPEG, WebP and GIF images, MP4, WebM, MOV and MKV videos, and WAV,
MP3, FLAC, Ogg and M4A audio. You can also attach UTF-8 text, Markdown, CSV, TSV, and
JSON files, including in chats with external Goose providers. Attach up to four files
totaling 4 MiB per message, with a 64,000-byte limit per text file. Use **Remove** beside
an attachment to take it out of the message. Message text is optional.

After a cancelled or failed turn, the dashboard keeps your prompt and earlier messages visible and
starts a fresh Goose context for the next message in the same working folder. Use **Edit cancelled prompt** or
**Edit failed prompt** to bring the text back into the composer. It sends only when you choose **Send**.

Use **Working folder** in Sandbox to choose an existing local folder for Goose. Changing it in an active
chat opens a fresh chat. A blank path uses a dashboard session folder.

Goose starts in **Approve** mode with the Developer tools. Each tool permission request shows the
operation, its inputs, and the working folder, with **Allow once** and **Deny**. Approved tool calls
run as your Windows account. Tool requests and outcomes appear under **Tool activity**. The model must support
OpenAI-compatible tool calling for Goose to use tools.

Open **Goose settings** in Sandbox to choose the native Goose provider, model, and tool approval
mode, or edit its extensions, tool permissions, and `.goosehints`. Brilliance initializes a fresh
configuration with Approve, Developer tools, session naming disabled, and the local Radiance
endpoint. Provider and extension changes apply when you start a new chat. A mode change can apply
to an idle chat immediately. Auto mode lets Goose approve its own tool calls with your Windows
account's permissions. [Goose v1.62 configuration](https://github.com/aaif-goose/goose/blob/v1.62.0/documentation/docs/guides/config-files.md)

External provider keys are stored in Windows Credential Manager under **Generic Credentials**,
in Goose's `secrets.goose` credential. Standalone Goose on the same Windows account uses the
same keys. They stay with that account when you copy the portable folder. Use **Remove** beside
the key in **Goose settings** to remove that field while keeping the other providers' keys.
The local Radiance token goes only to the Goose process connected to Brilliance's loopback relay.
[Goose credential storage](https://github.com/aaif-goose/goose/blob/v1.62.0/crates/goose/src/config/base.rs#L1068) · [Windows keyring target and encoding](https://github.com/open-source-cooperative/keyring-rs/blob/v3.6.3/src/windows.rs#L224)

**History** opens saved conversations even with the model stopped. Load the
original model to continue a chat. If the last turn was interrupted, the saved
conversation opens with fresh Goose context. Messages, replies, timestamps, tool
activity and approval decisions are kept locally in `user/dashboard` for up to
30 days after the last activity, with a limit
of 50 saved chats. The transcript lists attachment names. Goose keeps pictures and
text files in its private session data, and Brilliance keeps audio and video beside
that data so the chat can continue. Start a new chat or stop the model before deleting
its open chat. Deleting or expiring a chat preserves files in its working folder.

The companion keeps the engine bearer key in memory and gives Goose an inference-only credential
for the selected model through a loopback relay.
[Goose OpenAI-compatible provider](https://github.com/aaif-goose/goose/blob/v1.62.0/crates/goose/src/providers/openai_def.rs) · [ACP prompt turns and cancellation](https://agentclientprotocol.com/protocol/prompt-turn)

## Run BetterBench

Open **BetterBench**, choose a profile and local model file, and select the
phases to run. **Quick** uses BetterBench's smoke preset. You can override the
GPU buses, context size and parallel requests for the benchmark. Stop the app's
managed model first. The run starts and drains its own Radiance instance.

The ZIP includes BetterBench 0.6.1 and its runtime dependencies. For a source
checkout or a custom setup, `BRILLIANCE_BETTERBENCH_PYTHON` can point to a
Python installation that already has BetterBench.
[BetterBench](https://github.com/GGZ14/BetterBench)

Set `BRILLIANCE_DASHBOARD_SCHEDULER` to the absolute path of your local scheduler
script to submit runs through it. Name the PCI buses and review the host RAM
and duration estimates. **Submit for approval** creates a held job. The job runs
alone after the manager approves it. You can cancel a waiting job from the run
detail.

Select a completed run to view decode, prefill or concurrency results. The
original BetterBench HTML report and results JSON are available from the run.
Runs and results stay in `user/dashboard/benchmarks/`.

## Update Brilliance

**Updates** shows the running app version and source commit. **Check for updates**
looks up the selected channel without changing your automatic-check preference.
Review the package before choosing **Install update**. Brilliance asks before
stopping a model it manages. After verification and installation, choose
**Reopen Brilliance** to switch the running app. Your settings and chats stay in
`user/`. For a Scoop install, use `scoop update brilliance`.

## Back up your Dashboard data

Close Brilliance, then copy the install folder's `user/` directory. Updates and
rollbacks use the same directory. Back up external model files and working
folders at their own locations.

| Location in `user/` | Contents |
| --- | --- |
| `settings.json` and `profiles/` | Shared Brilliance settings, update preferences, and custom profiles |
| `dashboard/preferences.json` | Dashboard preferences |
| `dashboard/threads/` and `dashboard/goose/` | Saved chats, Goose session context, and default working folders |
| `dashboard/models.json` and `dashboard/workspaces.json` | Model and working-folder choices and recent selections |
| `dashboard/local-models.json` | Catalog of detected local model files |
| `dashboard/benchmarks/` | BetterBench run settings, state and results |

The JSON files have schema versions. Migration keeps the original beside the
updated file with a `.bak` suffix. Damaged preferences or recent selections reset
to their defaults with the original bytes saved in a `.corrupt.bak` file. Review those backups
separately before sharing them. Deleting `user/` removes local settings,
profiles, history, and any working files or models stored inside it. Brilliance
recreates the settings and folders it needs the next time it opens.

## Observe an existing server

```powershell
.\tools\dashboard.ps1 -Observe 8000
```

Use the existing Radiance server’s local port. For a protected server, supply
`BRILLIANCE_DASHBOARD_ENGINE_KEY` through the launcher’s process environment. **Local Models** shows
server resources in observe mode. The external harness retains control of the engine.

The native dashboard chooses a free loopback port. The browser launcher defaults
to port 8338 and accepts `-Port`. Dashboard-managed Radiance defaults to
loopback port 18338 with a generated private key. Change it under **Load settings**
or use the browser launcher's `-EnginePort` option.
