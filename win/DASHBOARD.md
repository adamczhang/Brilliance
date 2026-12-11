# Brilliance Desktop

Extract the entire Windows ZIP into a folder you can write to, then double-click
`Brilliance Desktop.exe`. The desktop app requires Windows 11 x64 with its built-in
Microsoft Edge WebView2 Evergreen runtime. Python, Goose ACP and BetterBench
are included. The welcome screen opens when the desktop app starts.

- **Start in Sandbox** to open the chat workspace. Choose **Go to Local Models** to load a model.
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

For the production API, open Command Prompt in the install folder and run
`".\Brilliance Server.cmd" <profile>`, or use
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
2. Local Models checks profile paths and known model stores for quick matches. Choose
   **Detect local models…** to review where to scan. You can scan known folders, pick folders,
   or explicitly scan all fixed local drives. **Save scope** saves the choice for later.
   **Save and scan** starts the scan and shows the paths and progress. You can cancel and
   keep quick matches and the last completed catalog. The scan skips junctions, other reparse
   points, system folders and common application caches. It reads filenames, file sizes and
   the four-byte Radiance signature. **Local files** shows the scan catalog. Files that
   disappear drop out of the list.
3. Choose a profile in the displayed results. The load controls show the detected file and
   selected GPU. **Choose a different model file** lets you browse or paste an absolute
   `.rad` path. For a missing model, **Review download…** lists files, revisions, known sizes,
   the destination and available space. The combined size appears when every source reports
   its size. The desktop app downloads into `user/models/` inside
   your portable folder unless you configured a model store. Deleting the portable folder deletes
   models stored there. To save this download elsewhere, enter an absolute local folder, choose
   **Check folder** and review its available space. Confirm to start Brilliance’s fetcher. The
   app shows bytes, rate and time remaining. **Cancel download** keeps partial files so a later
   download can resume. Closing the app during a download asks whether to cancel it.
   For a gated repo, accept its terms at the source and configure the fetcher’s
   usual credentials before starting the dashboard.
4. Choose GPUs by name and PCI bus. **Advanced load settings** lets you override context tokens,
   parallel requests and the engine port, or turn drafting off. Blank values keep the defaults.
   If the engine port is unavailable, enter a different port and retry. Changes apply on the next load.
5. To check memory before loading, select a built-in one-GPU profile with its detected local model
   file and choose one discrete GPU explicitly by PCI bus. With the running model stopped, click
   **Estimate GPU memory**. **Planned GPU memory** shows the weights pool and KV cache budgets
   for that bus, context and parallel request count. Expand it for arena and scratch space, staging,
   and expert prefetch budgets. The planner checks current GPU availability before the model loads
   or an API listener starts. The figures exclude memory already in use and driver overhead.
   Estimate again after changing the load settings.
6. **Running Radiance server** shows the running profile and port alongside the profile you are
   browsing. It reports actual placement and model-held GPU memory when available. The size
   beside the detected path is the file's size on disk. **Held by model** reports what the engine
   accounts for at runtime. The KV figure from **Planned GPU memory** is a capacity budget.
   For a detected profile, **Switch to …** drains the current model and loads the named profile,
   keeping a compatible discrete GPU selection.
   Open **Startup log** to see the engine's launch output. **Stop …** drains the named server.
   Closing the browser
   leaves the companion running. Ctrl-C in the companion’s PowerShell cancels a download or drains
   a started model before exiting.

Choose **Open live monitor** from the running server to view Radiance Fleet in your browser.
Use the configured key at the Fleet prompt, or expand **Loopback monitor access** to copy the
temporary key. The browser opens a loopback address without the key. Fleet's **Engine Sandbox**
tests the server directly. **Chat with … in Desktop Sandbox** opens or continues a Goose chat.

## Connect a local API client

Before loading a model, expand **Advanced load settings** and choose **Enable local API**.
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
subprocess and streams its reply. **New chat** asks before starting a fresh Goose session and keeps
the previous conversation in History. To keep an existing
conversation when you change models, wait for the reply to finish and open the current-model button
in the chat header. Pick a provider, model and, where offered, thinking effort. If you stop the local
model, the transcript stays visible. Load the next model and use **Chat with … in Desktop Sandbox**
to continue an existing local chat. To move an external chat to a local model, use the chat's model picker.
Review the conversation-sharing notice before switching to an external provider. Brilliance keeps the
current selection if the new model cannot accept media already in the conversation. **Stop reply**
cancels the active turn and any pending tool requests. The control shows when stopping starts
the next turn with fresh context.

Use **Attach files** or drop files on the composer. You can also paste an image into
the message. The file picker lists the inputs the loaded Radiance chat model supports.
Sandbox accepts PNG, JPEG, WebP and GIF images, MP4, WebM, MOV and MKV videos, and WAV,
MP3, FLAC, Ogg and M4A audio. You can also attach UTF-8 text, Markdown, CSV, TSV, and
JSON files, including in chats with external Goose providers. External image attachments need
support from both the Goose connection and the selected model. Audio and video use a compatible
local Radiance model. Attach up to four files
totaling 4 MiB per message, with a 64,000-byte limit per text file. Use **Remove** beside
an attachment to take it out of the message. Message text is optional.

After a cancelled or failed turn, the dashboard keeps your prompt and earlier messages visible and
starts a fresh Goose context for the next message in the same working folder. Use **Edit cancelled prompt** or
**Edit failed prompt** to bring the text back into the composer. It sends only when you choose **Send**.

Use **Working folder** in Sandbox to choose an existing local folder for Goose. Changing it in an active
chat opens a fresh chat. A blank path uses a dashboard session folder.

Goose starts with **Ask before using tools** and the Developer tools. Each tool permission request shows the
operation, its inputs, and the working folder, with **Allow once** and **Deny**. Approved tool calls
run as your Windows account. Tool requests and outcomes appear inline and under **Tool activity**.
Use **Goose settings → Tool permissions** for saved rules that apply across chats. The model needs
OpenAI-compatible tool calling for Goose to use tools.

Some extensions ask for structured information during a turn. The form offers **Submit**,
**Decline** and **Cancel**. Goose keeps submitted answers in its native history until you delete
the chat. Brilliance omits the answers from its transcript and exports. Fields marked as passwords
or secrets are declined. Requests that need you to open a URL are currently unsupported.

Open **Goose settings** in Sandbox to choose the native Goose provider, model, and tool approval
mode, or edit its extensions, tool permissions, and `.goosehints`. Brilliance initializes a fresh
configuration with Approve, Developer tools, session naming disabled, and the local Radiance
endpoint. Saved provider and extension defaults apply when you start a new chat. A mode change can
apply to an idle chat immediately. Auto mode lets Goose approve its own tool calls with your Windows
account's permissions. [Goose v1.62 configuration](https://github.com/aaif-goose/goose/blob/v1.62.0/documentation/docs/guides/config-files.md)

Use **Extensions** beside the composer to add or remove a tool server while the current chat is idle.
Review the executable and arguments or endpoint before adding it. Goose reports which extensions
loaded for that chat and restores its selection when you reopen it. In **Goose settings**, expand
**Extensions**. Install a bundled extension such as Memory or Todo, or select **Add an MCP extension**
to configure a stdio or Streamable HTTP server.
Memory, Tutorial, Computer Controller and Auto Visualiser require the verified bundled Goose CLI.
Todo is available through the lean runtime. If a saved installation points to an older package's
CLI, reinstall the extension from the current catalogue. In the stdio form, choose **Add argument**
once for each argument. Use named environment keys for stdio secrets and named headers for HTTP
secrets. Select **Save**, check the command and arguments or endpoint in **Review extension**, then
choose **Confirm save**. New extensions start disabled. The forms leave existing secret values blank
on edit.

Use **Goose settings → Custom providers** to create a named endpoint with its API format and model IDs.
Mark **Accepts images** only for models whose endpoint accepts image inputs. Provider keys are
write-only in the form.

External provider keys are stored in Windows Credential Manager under **Generic Credentials**,
in Goose's `secrets.goose` credential. Standalone Goose on the same Windows account uses the
same keys. They stay with that account when you copy the portable folder. Use **Remove** beside
the key in **Goose settings** to remove that field while keeping the other providers' keys.
The local Radiance token goes only to the Goose process connected to Brilliance's loopback relay.
[Goose credential storage](https://github.com/aaif-goose/goose/blob/v1.62.0/crates/goose/src/config/base.rs#L1068) · [Windows keyring target and encoding](https://github.com/open-source-cooperative/keyring-rs/blob/v3.6.3/src/windows.rs#L224)

**History** searches saved conversations by title, model and message text. Use the search result
to jump to an older message, or open the chat from **Recent chats** in Sandbox. At narrow widths,
use History to reach the same chats. Rename from either view. **Fork** previews the part of a
completed conversation the branch will keep. **Edit** on a completed prompt previews the part to
replace and saves a recovery copy in History. These actions depend on native Goose support and
a verified message boundary. Imported transcripts, interrupted turns and older records can have
fewer available actions.

In **History**, open a chat and choose **Export transcript**. Pick a format and choose
**Review transcript**, then **Save file**. Brilliance JSON can include media and resume a chat in
another install after you choose a suitable provider and model. Choose Goose JSON for native
Goose transfer and Markdown for a readable copy.

To restore a file, choose **Import transcript**, select the file, then choose **Review transcript**
and **Import chat**. If Goose cannot read the file, export it again from the original chat or
import a Markdown copy. A Markdown import continues with fresh context. If Goose cannot open
the transcript, reopen Brilliance and try again. Older records with no usable native session
remain readable.
Brilliance retains up to 50 chats for 30 days after the last activity in `user/dashboard`. Deleting
a chat removes its saved context and attachments while preserving files in a working folder you chose.

When Goose reports usage, the composer shows context usage and **Context X-Ray** shows the breakdown
it provides. Open **Details** on a reply for its available token, cache, timing and cost information.
**Compact** asks Goose to summarize model context while keeping the readable transcript.
Compact may be unavailable when the provider manages its own context. Some providers omit usage,
breakdown, cost or thinking information. Cost is an estimate when displayed. Where a model sends
thinking separately, expand **Model thinking** to read it.

Type `/` for available commands, skills, recipe shortcuts and MCP prompts. Use the arrow keys to move
and Tab or Enter to select. Type `@` to reference a file in the working folder. Use **Attach files**
to send its contents. While a reply runs, choose **Queue draft** to send a draft afterward. If
the backend supports active-run steering, **Steer reply** is available beside the composer and
on queued drafts. Goose applies the redirect when it can start another model response within
the same turn, so text that has already streamed stays visible. If the reply finishes before
Goose applies the redirect, the draft stays in the paused queue for review. Queued drafts are
kept for the current app session.

The companion keeps the engine bearer key in memory and gives Goose an inference-only credential
for the selected model through a loopback relay.
[Goose OpenAI-compatible provider](https://github.com/aaif-goose/goose/blob/v1.62.0/crates/goose/src/providers/openai_def.rs) · [ACP prompt turns and cancellation](https://agentclientprotocol.com/protocol/prompt-turn)

## Recipes and schedules

Use **Recipes** to create, search, import or share recipes as YAML or Goose links. Share leaves out
local parameter defaults and extension credentials. Supply referenced sub-recipe files separately.
Expand YAML templates with includes or inheritance before importing. Assign a Sandbox shortcut
to review the same recipe from the composer.

Choose **Run saved recipe**. Fill in each named parameter in the run form, choose the provider and
model, and select **Review inputs** to check the working folder, tool access, and rendered prompt.
Confirm the setup and choose **Run recipe**. An approved run opens a separate chat. Use **Return to source chat**
to go back. An instructions-only recipe opens a chat without sending a prompt automatically.
Review any file inputs before running. Approved file text can appear in the chat. Edit recipes
that depend on shell retry commands, templated launch settings, dynamic sub-recipe inputs,
inline extension credentials or missing files before running them in Sandbox.

In the packaged desktop, open **Recipes → Schedules** to run a saved recipe on the computer's local
clock. Select **New schedule**, choose the recipe, provider and model, and enter the cron expression.
If the picker is empty, choose **Create a recipe** to save a recipe and return to the picker.
The schedule form and review show the next occurrence in the scheduler's local timezone
for common daily, weekly and interval expressions. Goose validates the cron when you save.
Choose **Review schedule**. Check the fixed working folder and tool access, confirm consent for that
setup, and choose **Approve and schedule**.
Scheduled recipes use Auto mode, so tools run without asking. Standalone recipes with supplied or
saved text values can be scheduled. Todo is the eligible extension. Review Goose's built-in skill
access, including skills and plugins in your Windows profile. An approved schedule uses a saved
snapshot. Review and approve a replacement to change which recipe or setup it runs.

A scheduled local recipe uses the chosen Radiance model only while it is loaded. If that model is
unavailable or changes during the run, History shows a skip when Goose reports the associated
session. Schedules never load a model automatically. Some historical runs have an unknown outcome
when Goose supplies a session without its result.

Use **Provider access** to allow a supported custom keyed provider for schedules. Permission is per
provider. Goose gets the key from Windows Credential Manager when it runs. Removing access pauses
affected definitions. Reopen Brilliance after saving or rotating a key so the scheduler can refresh
it. Providers that require a browser sign-in cannot run unattended. The packaged walkthrough used
a stand-in for keyed schedule execution. Live keyed execution with Windows Credential Manager
remains unverified.

Turn on **Keep running** to let schedules continue after closing the window to the notification
area. **Quit Brilliance Desktop** stops scheduling and asks active jobs to cancel. Reopening restores
approved definitions and preserves pauses. The Schedules pane shows when scheduling is unavailable,
including browser-only mode or a missing verified Goose server.

## Run BetterBench

Open **BetterBench**, choose a **Benchmark model** and local model file, and select the
phases to run. **Quick** uses BetterBench's smoke preset. You can override the
GPU buses, context size and parallel requests for the benchmark. Stop the app's
managed model first. **Go to running model** opens its controls without stopping it.
The run starts and drains its own Radiance instance.

The ZIP includes BetterBench 0.6.1 and its runtime dependencies. For a source
checkout or a custom setup, `BRILLIANCE_BETTERBENCH_PYTHON` can point to a
Python installation that already has BetterBench.
[BetterBench](https://github.com/GGZ14/BetterBench)

Set `BRILLIANCE_DASHBOARD_SCHEDULER` to the absolute path of your local scheduler
script to submit runs through it. Name the PCI buses and review the host RAM
and duration estimates. **Submit for approval** creates a held job. The job runs
alone after the manager approves it. You can cancel a waiting job from the run
detail. Without this variable, the dashboard launches BetterBench directly.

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

Quit Brilliance completely before copying the install folder's `user/` directory. If Brilliance
is running in the notification area, choose **Quit Brilliance Desktop** there. Updates and rollbacks
use the same directory. Back up external model files and working folders at their own locations.

To restore to the original install path, keep Brilliance closed, move the current `user/` directory
aside if it exists, and copy the backup into its place as `user/`. Reopen Brilliance and check
**History** and **Settings**. The backup retains saved paths. Restore working folders and external
models to their expected locations, or choose them again in the app.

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
