# Brilliance Desktop

Use **Full** (`-win64-full.zip`) to run a model and chat on your PC. On Windows 11
x64, extract the entire ZIP to an empty, writable folder with a short path. Open
`Brilliance Desktop.exe` in that folder. Keep using this launcher after updates.
Select **Brilliance! Desktop** at the top left to return to Models.

If you have **standalone Desktop** or see **No local Brilliance engine connected**,
[choose an installation](#choose-an-installation) first. If the window fails to open,
[check the path and WebView2](#open-desktop-and-fix-startup-problems).

[First chat](#start-with-a-first-model) · [Open a local model](#load-a-model) ·
[Check memory](#check-memory-before-loading) · [Connect an app](#connect-a-local-api-client) ·
[Measure speed](#run-betterbench) · [Fix a failed load](#recover-from-a-failed-load)

Upgrading from the 2026.12.27 portable release? Read
[Updates and recovery](TROUBLESHOOTING.md#updates-and-recovery) before you start.

## Start with a first model

Try MiniCPM5-2B, a text model for one GPU. The download is 3.04 GiB.
Check [Models](SUPPORT.md) for supported cards and memory requirements.

1. In **Models → Verified models**, search for `MiniCPM5` and select **MiniCPM5 2B IQ8R**.
2. Check that **Load profile** shows `minicpm5-2b-1card`. Keep the defaults. If you see **Load**, choose it and skip to step 4.
3. Choose **Review download…**. Look for `minicpm5-2b-iq8r.rad` from `StillDeadcode/minicpm5-2b-iq8r`. Check the destination and free space, then choose **Download and load**.
4. When the server bar above the list says **Ready**, open **Chat**, type “What makes the sky blue?” and press Enter.
5. Copy any replies you want to keep. Choose **Stop** in the server bar to free the model's memory.

On first launch, Windows Security can spend two or three minutes checking the extracted
files. Open **Server details → Startup log** in the server bar to follow startup.
[Get help with a failed load](#recover-from-a-failed-load)

## Chat

**Chat** uses the bundled µPi 0.5.15 client and the model running on this PC.
Keep the mode set to **Chat** for ordinary questions. Choose **Send** or press
Enter to send a message. Shift+Enter starts another line. **Stop reply** interrupts
the answer and leaves the model running.

The conversation lives in memory. Copy important replies before switching models,
changing modes or working folders, or quitting. If you change the mode or working
folder, Desktop asks before sending a message that starts a new conversation.
Cancel to keep your draft and switch back to the previous conversation.
To clear the conversation and any
unsent message, choose **New chat** and confirm with **Start new chat**. Desktop
does not import Goose chats.

### Ask about a picture

Load a model that accepts images. Choose **Add images**, paste an image or drop
it into the message box. Send up to four PNG, JPEG, WebP or GIF files per
message, totaling at most 4 MiB. For example, attach a chart and ask which
month had the most sales.

Desktop limits a reply to 4,096 tokens or half the served context, whichever is
smaller. Earlier messages, images and the new request also need room in that
context. If a long conversation fills it, copy what you need and start a new chat.

### Ask Agent to read a folder

1. Prepare a local folder with only files you want to share with the model. Try a copy of a short `README.md`.
2. Change the mode from **Chat** to **Agent**. Under **Working folder**, choose **Browse…** or enter the full local path.
3. Ask “Read README.md and summarize the setup steps.” Check the answer against the file.

Agent can request up to six operations per turn. It can list a folder or read the
first 16 KiB of a supported text file, including Markdown, plain text, CSV and
common source files. Listings examine up to 200 entries. Dot-prefixed paths,
links and network folders are unavailable. A model may answer without using a tool.

File contents enter the local conversation. Agent has read-only access and cannot
edit files, run shell commands or control your computer. Desktop supports local
chat only. External providers, remote sessions, scheduled tasks, recipes and
memory extensions are unavailable.

## Verified models

**Verified models** shows earlier successful runs from the selected engine's
offline catalog. The catalog records **61 inputs and 131 launches** across both editions.
One file can have several results. Browsing the list works offline. Reviewing a
download may contact the source to check file sizes.

Filter by GPU count and capability. Both filters must match the same run.
Expand **File identity** to see the revision and SHA-256 when recorded. Check the
hardware, profile, provider, passing checks and limitations for each run.

Compare **Load profile** with the test you found. A filter can show a two-card test
while the available download uses a different profile. A successful chat establishes
only that check on that setup. It leaves image support, long-run stability and
memory fit on your PC open. See [Models](SUPPORT.md) for details on testing.

A local file with a matching name may have different contents. **Unverified**
marks a local selection without matching evidence. Desktop still checks
compatibility and memory. If the selected engine lacks a usable catalog,
[open a local file](#load-a-model).

### Review a download or get missing files

A download requires a matching built-in profile pinned to the recorded source.
Desktop checks the revision and profile contents before downloading. Local
conversions, overrides and archived sources may require your own copy.

1. Stop any running model. Select a verified entry and choose **Review download…**. If Desktop found the model but needs a template, drafter or sidecar, choose **Review missing files…**.
2. Check each source, revision and filename. The review shows available space, known sizes and, when available, a combined size and estimated transfer times. For gated files, accept the source's terms and configure download credentials before starting Desktop.
3. To change the destination, choose **Browse** or enter an absolute local path and choose **Check folder**. Review the list again. A different folder may already contain some files.
4. Choose **Download and load** or, if everything is present, **Load without downloading**. Watch bytes transferred, speed and time remaining above the model list.

Native Desktop defaults to `user\models\` inside its own folder unless you configured
a model store. Deleting the portable folder also deletes models stored there.
Desktop remembers a successful custom destination for that profile, including
where to find companion files offline.

To use the same file in Server, choose **Model file → Copy path** in Desktop.
[Pass the path to Server](SERVER.md#start-a-profile) with `-Model` and the matching profile.
[Server downloads](SERVER.md#what-the-launcher-saves) use a separate cache by default.

**Cancel download** keeps partial files. Repeat the review with the same destination
to resume. Quitting during a download asks whether to cancel it.

## Load a model

### Find a file on this PC

Open **Models → Installed**. Press Ctrl+F to search or Ctrl+O for **Open .rad…**.
Point at a row to check the full path. On a narrow screen, choose a file to see its
settings and use **Back to models** or Escape to return.

To add a whole library, open **Scan folders…**. Choose **Known model folders**,
**Folders I choose** or **All fixed local drives**. Use **Exclude folders** to
skip specific locations. **Save scope** keeps the settings for later.
**Save and scan** starts the scan. Point at the progress line to see which
folders it covers.

The scan count covers only files found in the selected folders. **Installed**
also shows files that Desktop finds through profiles. A file outside the scan
scope or in an excluded folder can still appear there. Point at the row to
check its path.

The scan reads names, sizes and the four-byte `.rad` signature. It skips junctions,
other reparse points, system folders and common application caches. **Cancel scan**
keeps quick matches and the last completed catalog. Missing files drop out of the list.

### Choose a preset and cards

A profile pairs a model with launch settings. Check the model family, size,
companion files and GPU count before accepting a match based on the filename.
Desktop checks for conflicting architecture IDs when both headers are available.

| To change | Open | What to do |
| --- | --- | --- |
| Profile | **Preset** | Choose a compatible profile or **Automatic provider · 1 GPU · No preset**. The file stays in place. |
| File | **Model file** | Use **Copy path**, **Replace…** or **Override file path**. Check the profile ID under **Details**. |
| Provider options | **Advanced patch** | Check the detected provider, such as Radiance Core or KTQ. Choose a patch if prompted. Some models require one. |
| Cards | **GPUs** | Pick the required number in launch order by PCI bus, or expand **Enter bus IDs**. **Use automatic selection** restores saved card choices or the first discrete GPUs. |
| Conversation length | **Context** | Set the token limit. Longer context can require more GPU memory. |
| Other settings | **Advanced** | Set parallel requests, engine port, drafting or the [local API](#connect-a-local-api-client). |

Blank fields use profile defaults. **Reset to preset** clears overrides and keeps
the file. Each profile remembers the GPU choice, context, parallel requests,
drafting and Glimmer cache setting from its last load. Choose API mode for each load.

For eligible Glimmer INT8 profiles, **Advanced → BF16 sliding-window KV** increases
precision for the main model's sliding layers. Global attention and the drafter stay
at INT8. It uses more GPU memory and pinned RAM. The option starts off and affects
only the launch copy. Clear it and reload to undo it. The two-card KTQ M595 profile
already uses BF16 throughout. For custom profiles with plugin options, edit the YAML directly.

### Expert offloading and dynamic expert caching

Open a local file under **Installed** and choose a **Preset**. For a
verified model, open its local file to try a different setup. Check the
GPU budget, context and parallel requests shown for the preset. **Details**
includes the [profile name](SUPPORT.md#how-to-read-a-profile-name) and ID.

Experts are groups of weights that a model selects as needed.
**Expert offloading** controls where the engine can keep them.

| Choice | What it means |
|---|---|
| **Off · VRAM only** | Keep the experts on the GPU. Other parts of the model can still use system RAM. |
| **Pinned RAM** | The GPU reads off-card experts over PCIe from RAM that Windows keeps locked. Try this first when it fits. |
| **Stream from RAM** | Use a smaller pinned pool. The engine copies experts from ordinary RAM through pinned buffers and can read missing weights from the file. |
| **Model file fallback** | The engine can read overflow experts from the model file. Keep it available. Waiting for reads can slow replies. |

**Dynamic expert caching** controls which experts stay on the GPU.
**On · Dynamic** lets frequently used experts replace colder ones.
**Off · Fixed placement** keeps the initial layout and disables borrowing
of idle GPU memory. It can still stream experts. Fixed placement uses
`deterministic: true`, which can also change scheduling and the answer.
This setting is separate from the conversation's KV cache.

Changing either selector picks a compatible preset for the next load and
keeps the other choice. Desktop locks a selector when only one option
fits and hides it when the preset supplies no setting. Open
**How expert memory works** for help. After loading, check
**Startup log and expert streaming** for [actual placement and transfers](SUPPORT.md#check-which-tiers-ran).

### Check memory before loading

The fit hint compares the profile with detected hardware. A 16 GB profile typically
budgets 14 GiB. [Qwen4's optional 15 GiB presets](SUPPORT.md#qwen4-with-a-15-gib-gpu-budget)
leave less room for the desktop. Other programs may already use some of that memory.
The engine checks availability again at launch.

1. Stop the running model. Select a built-in one-GPU profile with its detected file or a scanned file under **Installed**. If needed, use **Scan this file’s folder…**.
2. Under **GPUs**, select one discrete card explicitly by PCI bus. Open **Memory → Estimate GPU memory**.
3. Expand **Planned GPU memory** to see the weights and KV cache budgets. When available, check scratch space, staging, expert prefetch and any changes to the requested settings.
4. Check **Reduced plan** for lower context or fewer simultaneous requests. Use **Check memory now** to refresh the available memory reading. After changing settings, choose **Estimate again**.

**Stale** means the available memory may have changed. Estimate again for a new plan.
The estimate runs before loading or opening an API listener. Planned allocations
exclude driver overhead and memory already in use. Startup also needs system RAM,
so a load can fail even with free GPU memory.

For multiple cards, compare plans with the same GPU selection from PowerShell in
your Full or Server folder. Replace the example profile with yours.

```powershell
& ".\Brilliance Server.cmd" flashnext-2card -Advise
```

See [Models](SUPPORT.md) for memory budgets and expert streaming. The
`pp2tp2` pipeline profiles run on two pairs of cards. Follow the pipeline
instructions in [Server](SERVER.md) to launch them outside Desktop.

### Start, change or stop a model

Choose **Load** and wait for **Ready**. In a managed session this describes the selected
model. If another model is serving while yours loads, the server can be available while
the selected model still says **Loading model**. In observer mode Desktop shows the first
available model. If the installed engine becomes unavailable, Desktop rechecks it
automatically. Open **Settings** to review the installation before switching models.

The server bar identifies the running model
even while you browse other files. Open **Server details** there for GPU placement and
memory held by the model. The file size is its size on disk. The planned KV
figure is a capacity budget. Missing readings mean the engine has no figure to report.

**Serving less than requested** shows when the actual context per request or
concurrency falls below the launch settings. **Server details** also shows the
batch budget and single-card prefill staging size when available. Editing the next
load leaves the running limits unchanged.

- To change the running model's settings, review **Next load** and choose **Reload with changes** or **Discard changes**. Re-enter a custom API key reference if prompted.
- To load another local model, select it and choose **Switch**. Save any replies you want to keep first.
- To release the cards, choose **Stop** in the server bar and wait for the server to exit.

**Switch** and **Reload with changes** check the profile, files, cards, API key
reference, port and available system RAM before interrupting the current model.
The current port can be reused. If a check fails, the current model stays available.
You may need to stop it yourself to free enough RAM. Once checks pass, Desktop
finishes outstanding work, stops the server and starts the replacement.
GPU allocation and other startup errors can still occur.

### Recover from a failed load

Open **Last unsuccessful load** for the error, even if you have selected another
file. Use **Server details → Startup log** in the server bar for the launcher output.

| What went wrong | What to try |
| --- | --- |
| A file or plugin is missing | Check the path, provider and patch. Look for **Review missing files…** or reconnect a compatible installation. |
| The folder path contains `!` or `%` | Quit and move the whole installation to a short writable path without those characters. |
| Another program uses the port | Set a free **Engine port** under **Advanced** and load again. |
| The key reference was refused | Check the environment variable or file, then correct the reference or clear **Enable local API**. |
| Memory was refused | Check whether the message names GPU memory or system RAM. Free that resource or try a smaller profile. For an estimate failure, check `plan.stderr.log` and `launcher.log` in the estimate folder. |
| The previous model stopped and the replacement failed | Choose **Review previous setup** if offered. Check the restored selection and choose **Load** to restart it. |

## Connect a local API client

For a client on the same PC, use the OpenAI-compatible API in Desktop. Ordinary
µPi chat works with a private key that Desktop generates automatically.

1. Before loading, open **Advanced** and select **Enable local API**.
2. In **API key reference**, enter `env:RADIANCE_API_KEY` for a variable available to Desktop or `file:C:\Keys\radiance.txt` for a local key file. Keep the key itself private. A blank field uses the `api_key` reference from `user\settings.json`.
3. Load the model. In the server bar, open **Server details → Local OpenAI-compatible API**. Copy the base URL ending in `/v1` and the exact model ID into your client. Give the client the actual key as a bearer credential.

Use a key of 1 to 4,096 printable ASCII characters on one line with no spaces.
The endpoint listens on loopback and closes when you stop the model. The default
engine port is 18338. Choose API mode again for the next load.

To open Fleet, choose **Server details → GPU placement and server dashboard → Server dashboard**
and follow the key instructions. **Engine Sandbox** in Fleet lets you try a request
directly against the server.

For a dedicated API, LAN access or a Windows service, use [Server](SERVER.md).
Open PowerShell in the Full or Server folder containing `Brilliance Server.cmd`.
Keep using the launcher in that folder after updates. Double-click it to list
recommended profiles. This command previews the starter download.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -WhatIf
```

Stop the Desktop model to free the card. Remove `-WhatIf` to download and serve
the model. When you finish, press Ctrl+C once in the server window and wait
for the server to exit.

## Run BetterBench

Open Desktop in **Full**, which bundles [BetterBench](https://github.com/GGZ14/BetterBench)
26.12.2.2 and its dependencies. The quick test measures how many
tokens your model generates per second. See [Performance](PERFORMANCE.md) for
guidance on comparing results.

**Standalone Desktop** uses its own Python even when you select a Full engine.
For speed tests, open Full's Desktop. If you already have a Python environment
with BetterBench and NumPy installed, you can also set `BRILLIANCE_BETTERBENCH_PYTHON`
to the full path of its `python.exe`, quit Desktop completely and reopen it.

1. Select an installed chat model in **Models**. Resolve file or patch warnings and check the preset. Pipeline profiles are excluded.
2. Stop the running model. Open **BetterBench** and confirm the file and profile. **Change model** takes you back to Models.
3. For a first run, leave **Quick** and **Decode** selected. Expand **Advanced options** to choose **Standard**, add **Prefill** or **Concurrency**, or change cards, context and parallel requests.
4. Choose **Run speed test**. BetterBench starts a separate engine. Let it finish before quitting Desktop.
5. Open the completed run in **Results history**. Choose **Save HTML report** to read or share the report, or **Save results JSON** to analyze the measurements.

If you see **Queue speed test**, a local scheduler handles the run after approval.
Use **Cancel waiting job** to withdraw it. A pending job can block another
launch until Desktop confirms the job's state.

**Median tok/s** measures typical generation speed. **Median TTFT** measures the
wait for the first token. BetterBench counts messages arriving less than 1 ms
apart as one stream update. For bursts, compare tokens per update and the gaps
between updates. A dash under **P99 gap** means there were too few samples.

If a run fails, open its folder under `user\dashboard\benchmarks\`. Check
`betterbench.log` for measurement errors and the launcher and server logs in
`engine\` for load failures. Completion requires a results summary. A system RAM
refusal means the engine could not reserve enough memory. If the host pool is
full and disk offload is disabled, try a smaller model or a profile allowing disk offload.

## Choose an installation

Full uses its own engine by default. **Server** (`-win64-server.zip`) includes the
same engine, model profiles, API launcher and Fleet web dashboard. It runs
independently of Desktop.

A **standalone Desktop** includes Python and µPi 0.5.15. It needs a local engine
and ships without an updater or [BetterBench](#run-betterbench).

1. Open **Settings → Local Brilliance engine**. If the engine is disconnected, use **Open Settings** in the banner.
2. Choose **Browse…** or paste the full path to a trusted local Full or Server installation. Choose the folder containing `Brilliance Server.cmd`, even if it has a `current` subfolder.
3. Choose **Select installation**. Quit Desktop completely and reopen it. If Desktop stays in the notification area, choose **Quit Brilliance Desktop** from its icon.

Desktop follows that installation's active version and uses its engine and built-in
profiles. Desktop keeps its preferences in its own `user\` folder. If the selected
engine becomes unavailable, choose a compatible installation from this release.
In Full, choose **Clear selection** and restart to return to the bundled engine.
Deleting the text in the folder box leaves the saved installation unchanged.
Once connected, [start your first chat](#start-with-a-first-model).

## Window and setup

### Open Desktop and fix startup problems

Keep the full extracted path within **146 characters**, including the drive and
parent folders. Count an emoji outside the basic Unicode range as two. Allow room
for `\versions\<version>` within the limit. If Windows reports a long filename,
move the entire folder, including `user\`, to a shorter writable location.

Windows normally supplies Microsoft Edge WebView2. If Desktop cannot find a
usable runtime, open [Microsoft WebView2 downloads](https://developer.microsoft.com/microsoft-edge/webview2/#download-section)
and choose one of these options.

- Run the **Evergreen Standalone Installer (x64)**, then reopen `Brilliance Desktop.exe`.
- For a private runtime without administrator access, extract the entire **Windows x64 Fixed Version** package. Keep its subfolders intact. From the folder containing `Brilliance Desktop.exe`, check that the path is exactly `WebView2Runtime\msedgewebview2.exe`. Reopen Desktop.

Desktop checks installed Evergreen first, then the optional `webview2` folder
under `runtime` in the active package, then `WebView2Runtime` at the installation
root. A preview channel or an extra folder between `WebView2Runtime` and
`msedgewebview2.exe` can prevent detection.

### Change the theme or open Help

Under **Settings**, choose **Dark** (the default), **Light** or **System**.
**Help → Desktop** reopens this guide. Select an ⓘ button beside a setting
for a short explanation. See the [glossary](#glossary) for common terms.

### Keep a model running when you close the window

Closing the window normally stops the server Desktop started and exits. To
leave it running, enable **Keep running in the notification area when closed**
in **Settings**. The window's system menu also offers **Keep running when closed**.

Use the notification-area icon or double-click `Brilliance Desktop.exe` to reopen
the window. Choose **Quit Brilliance Desktop** from the icon to stop the model
and exit completely.

## Back up your Dashboard data

Copy any µPi replies you need first. Chat has no saved history. Quit Desktop,
stop servers and copy the whole `user\` folder to a private backup. If you
selected another installation, back up its `user\` folder too. Back up external
models, templates, sidecars, edited profiles and working folders where they live.

| Location under `user\` | What to keep |
| --- | --- |
| `settings.json` and `profiles\` | Brilliance settings, update preferences and custom profiles |
| `models\` | Models downloaded here by Desktop |
| `dashboard\preferences.json` | Desktop preferences |
| `dashboard\desktop-engine.json` | Selected local installation |
| `dashboard\models.json` | Model selection and saved load settings |
| `dashboard\local-models.json` | Catalog of local files |
| `dashboard\benchmarks\` | BetterBench settings, run state and results |

Updates and rollbacks share the same `user\` folder. Deleting it removes all data
stored there. Restore a backup to a separate location first. Check paths and
settings before reusing them. Keep the originals and any `.bak` or `.corrupt.bak`
copies until you have checked the result. Backups may contain private paths,
model files and chat history from older versions.

## Update Brilliance

Desktop has no background update checks or update controls. Each installation's
`Updater.exe` manages that installation, even when Desktop uses a different
engine. Standalone Desktop has no updater.

[Back up your Desktop data](#back-up-your-dashboard-data), then follow
[Updates and recovery](TROUBLESHOOTING.md#updates-and-recovery) to update,
change editions, repair files, roll back or move from the December 27 portable
release. After a side-by-side update, find the active guides in `current\docs\`.

## Observe an existing server

For a local server you already started, open PowerShell in the active Full
folder (`current` after a side-by-side update). Use the port your server printed.
For a protected server, set `BRILLIANCE_DASHBOARD_ENGINE_KEY` in that PowerShell
session to the server's key before opening the dashboard.

```powershell
.\tools\dashboard.ps1 -Observe 8000
```

Open **Server details → Server resources** to see what the server reports. The process
that started the server retains control of it. BetterBench is unavailable in observe mode.

To manage a model from a browser, omit `-Observe 8000`. The browser interface
defaults to [localhost on port 8338](http://127.0.0.1:8338/). Use `-Port` to change
that port or `-EnginePort` to change the separate model port. Native Desktop picks
a free loopback port for its interface.

In browser mode, check the address against the Windows session dialog. Enter its
64-character key in that tab only. Press Enter in the launcher's PowerShell window
to show the dialog again. If you close the prompt, choose **Connect** to retry.
A failed save needs a new click after you reconnect. Desktop connects automatically.

Closing the tab leaves the launcher running. Press Ctrl-C once in its PowerShell
window and wait while it cancels a download or stops any model it started.
Both the packaged launcher and the source checkout's `win\dashboard.ps1` accept
`-NoBrowser` to skip opening a tab and `-Engine` to specify `radiance.exe`.
From source, use Python 3.10 or newer and supply `-Upi` with the path to the
pinned µPi 0.5.15 executable.

## Glossary

| Term | What it means |
| --- | --- |
| Profile | A ready-made set of settings for one model on a set number of GPUs. Look under **Details** for its ID. |
| GPU and PCI bus | The GPU is your graphics card. PCI bus numbers distinguish cards in the same PC. Desktop lists integrated graphics but uses discrete cards for models. |
| Context | How much the model can see at once, measured in tokens. An English token averages about three quarters of a word. |
| Parallel requests | Conversations the model can serve at once. They share context memory, so one long conversation can make others wait. |
| Drafting | A helper predicts several tokens ahead to speed up replies. It may be built into the model. **Off** disables all drafting. |
| KV cache | Memory for the conversation the model has processed. Longer context needs more space. |
| Held by model | GPU memory reserved for weights, context and simultaneous requests. This can exceed the file's size on disk. |

### Coming from LM Studio or llama.cpp

Brilliance uses Radiance `.rad` containers. A GGUF file needs conversion to a
supported layout first. IQ4R and IQ8R describe weight compression, much like
Q4 and Q8. Lower numbers generally use less memory. Higher ones retain more
precision. TP2 and TP4 split a model across two or four GPUs. To reuse an
OpenAI-compatible client, [enable the local API](#connect-a-local-api-client).

[Back to the top](#brilliance-desktop) · [All guides](https://github.com/adamczhang/Brilliance#documentation) · Offline, open `README.txt`.
