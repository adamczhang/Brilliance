# Brilliance Desktop

Extract the entire Windows ZIP into a folder you can write to, then double-click
`Brilliance Desktop.exe`. The desktop app requires Windows 11 x64 with its built-in
Microsoft Edge WebView2 Evergreen runtime. Python, Goose ACP and BetterBench
are included. The welcome screen opens when the desktop app starts.

- **Get started** opens the chat workspace. On a PC with no model yet, it suggests one to start with
  (see [Start with a first model](#start-with-a-first-model)). **Go to Local Models** lists them all.
- **Agent-driven** provides a prompt with your install path and bundled instructions to copy into a coding agent.
  Copy it into your agent and read the [offline operating guide](AGENT-INSTRUCTIONS.md) for details.
- **Open server guide** shows commands for starting, checking and stopping the production API.
  [Server command sheet](SERVER.md)

Select **Don't show this again** to skip the screen on launch. Select **Welcome** in the sidebar
whenever you want to reopen it or change that setting. **?: README** opens the offline quick start.
**Help** in the sidebar opens this guide at its [Glossary](#glossary). The ⓘ buttons beside terms such as
profile, context and drafting explain them in one sentence; select one again to hide it.

The window opens at 1120 × 760 and can be made as small as 390 × 520. At narrow widths the sidebar
becomes a row of icons along the top, with the current page named.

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

Closing the app window stops the model it started and exits. In **Settings**, choose **Keep running
in the notification area when closed** to leave the app and its model running. This option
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

## Start with a first model

When no model is on this PC yet, Sandbox checks your largest graphics card and system RAM.
It skips suggestions with a known hardware shortage. If neither model fits, open Local Models to review alternatives.

- **A 32 GB card** (such as the Radeon AI PRO R9700): the one-card Qwen4-35B-A3B, with **Quick 3 GiB test
  first: MiniCPM5-2B** beside it.
- **A 16 GB card** (RX 9060 XT 16 GB or the RX 9070 series): the one-card Qwen4-35B-A3B profile made for
  16 GB cards when this build includes it, with the same quick test beside it. Otherwise MiniCPM5-2B.
- **A smaller card, or none detected:** MiniCPM5-2B, a 3 GiB download that loads in seconds.

The card shows the download size and, for larger models, the system RAM they need. **Download and start**
selects that profile in Local Models and opens the usual download review. Nothing downloads until you
confirm it there. After the download, Brilliance loads the model and opens its chat. Cancel the review to
choose something else. The suggestion disappears once any model is on this PC.

With a chat model selected, check the filename on the Sandbox card. **Load and chat** uses
the same file, profile, patch and launch settings as Local Models. **Finish setup** takes you
back to the selection if it needs attention. **Choose another model** opens the library.
You can also open a local file directly with **Open .rad…**. The **Developer setup**
section on Welcome contains the optional developer instructions.

## Load a model

1. Open **Local Models**. **My models** combines detected files and scan results. Each path
   appears once. Files with the same name show their paths so you can tell them apart.
   A model whose Hugging Face repository was renamed is detected in either name's folder and loads
   from where it is; a new download goes to the new name's folder.
   **Recommended** lists suggested profiles. **All** groups variants under each model,
   including profiles for smaller cards. **Official model list ↗** opens the README.
   Profile rows show GPU count, size, availability and a hardware estimate such as
   **Likely fits**, **Needs more hardware** (with the reason, such as the GPU count, GPU memory or system
   RAM it needs) or **Fit unknown**. The hint comes from the profile's GPU count, then the GPU memory a
   profile made for smaller cards uses per card (the `-16g` profiles use up to 14 GiB, so they need 16 GB
   cards), then the system RAM a profile that keeps part of the model there needs, else its download size
   (or the size of the file already on this PC) per GPU against your cards' memory. With no size to go on,
   the hint is **Fit unknown**. Discover uses the same hint, and the download review repeats it. Actual memory checks still run at launch.
   Recommended hides models that need more hardware; select **Show models that need more hardware** to
   list them. **Start here: small and quick** marks MiniCPM5-2B.
2. Choose **Open .rad…** (Ctrl+O) to browse or paste a path. Ctrl+F searches the library.
   On narrow screens, select a file to see its settings and use **Back to models** or Escape
   to return. To find more files, open **Scan folders…**. Choose known folders, pick folders
   or explicitly scan all fixed local drives. **Save scope** keeps the choice for later.
   **Save and scan** starts the scan and shows its progress in one line above the list; point at it
   for the folders it covers. You can cancel and keep quick matches and the last completed catalog
   (**Scan cancelled · last catalog shown**). The scan skips junctions, other reparse
   points, system folders and common application caches. It reads filenames, file sizes and
   the four-byte `.rad` signature. **My models** shows the scan catalog, with each file's size and
   its matching profile. Point at a row to see its path. Files that disappear drop out of the list.
   Open **Preset** to change a match, choose a profile for the same family and size, or
   use **Native · 1 GPU · No preset**. Similar names are suggestions. Desktop checks for
   conflicting architecture IDs when both headers are available. Check companion files and
   GPU count before loading. Changing the preset leaves the file in place.
3. Check the filename above the settings. If more than one patch matches and the profile
   has no preference, choose a specific **Patch** or **Off**. Some models require a patch.
   **Model file** has the path, **Copy path**, **Replace…** and a field for overriding the path.
   **Details** shows the profile ID and source link. Where the model card states something about the file's
   calibration data, a line under the title and in the download review says so and links the card. If the profile marks the source
   as archived, Local Models and Discover show a local-copy notice instead of offering a download.
   **Load** still works with a detected file or one you choose. For other missing models, **Review download…** lists files, revisions, known sizes,
   the destination and available space. When the model is here but a file of its own is not (its chat template,
   drafter or weight sidecar), the review lists those files alone. Changing the destination
   refreshes the file list. Check it again before confirming. Desktop remembers a successful
   custom destination for that profile so subsequent launches can find the companions offline. The combined size appears when every source reports
   its size, with the download time at 100 Mbit/s and 1 Gbit/s (a 76 GiB model takes about 1.8 h at
   100 Mbit/s). Built-in model downloads use a fixed commit, including the MiniCPM5 first test. The desktop
   app downloads into `user/models/` inside
   your portable folder unless you configured a model store. Deleting the portable folder deletes
   models stored there, and the review says so under the folder field when the folder is inside it. To save
   this download elsewhere, enter an absolute local folder, choose
   **Check folder** and review its available space. Confirm to start Brilliance’s fetcher. The
   app shows bytes, rate and time remaining. **Cancel download** keeps partial files so a later
   download can resume. Closing the app during a download asks whether to cancel it.
   For a gated repo, accept its terms at the source and configure the fetcher’s
   usual credentials before starting the dashboard.
4. Open **GPUs** to choose cards by name and PCI bus (its summary reads, for example,
   `R9700 · bus 9 · 31.9 GiB`; point at it for the full names), as many as the profile runs on. With none picked
   (**Automatic**), Brilliance uses the cards saved in Brilliance settings, or the first discrete GPUs.
   Pick the cards in launch order or expand **Enter bus IDs**. **Use automatic selection**
   clears the manual order. Open **Context** to change the token limit. **Advanced** holds
   parallel requests, engine port, drafting and the local API. **Reset to preset** clears
   overrides without replacing the file.
   Blank values keep the profile's defaults; the engine port field shows the port the next load uses.
   If the engine port is unavailable, enter a different port and retry. Changes apply on the next load.
   Each profile remembers its GPUs, context, parallel requests and drafting from its last load, and
   restores them when you select it again, also after a restart. API mode is chosen for each load.
   Pipeline profiles (`*-pp2tp2`) run on two GPU pairs and start only with
   `tools\serve-pipe.ps1`, so Desktop doesn't load them. Selecting one shows its command in place of
   the load controls, with this PC's first and last GPU pairs and the model file when it is here
   (placeholders otherwise), and **Copy command**. Run it in PowerShell from the Brilliance folder.
   On multiple cards, use `serve.ps1 <profile> -Advise` to compare the pinned pool,
   ordinary RAM and file reads for each process layout. The estimate does not
   predict speed. See [expert streaming](MEMORY.md#4-one-process-a-card).
5. To check memory before loading, select a built-in one-GPU profile with its detected model
   or a scanned file from **My models**. Choose one discrete GPU explicitly by PCI bus. Stop any running model, open **Memory** and click
   **Estimate GPU memory**. **Planned GPU memory** shows the weights pool and KV cache budgets
   for that bus, context and parallel request count. Expand it for arena and scratch space, staging,
   and expert prefetch budgets. The planner checks current GPU availability before the model loads
   or an API listener starts. The figures exclude memory already in use and driver overhead.
   Estimate again after changing the load settings. A host RAM refusal can occur even with free
   GPU memory. Planning includes a host allowance for startup. Check the reported refusal and
   the estimate folder's `plan.stderr.log` and `launcher.log` for the failing step.
6. **Running now** identifies the loaded model while you browse. Open **Server details**
   for GPU placement and model-held memory when available. The size
   beside the detected path is the file's size on disk. **Held by model** reports what the engine
   accounts for at runtime. The KV figure from **Planned GPU memory** is a capacity budget.
   Check **Reduced plan** before loading and **Serving less than requested** after startup.
   Desktop compares context tokens per request and concurrent slots against the settings used
   for that launch. Editing the next load leaves the running figures unchanged. The live view
   shows any lower concurrency cap. **Server details** includes the batch budget and
   single-card prefill staging size when the engine reports them. An absent reading means the value is unknown.
   When you edit the running model, **Next load** summarizes the changes. Choose
   **Discard changes** to restore its launch settings or **Reload with changes** to apply them.
   Reload interrupts the running model after the same checks used by **Switch**.
   **Switch** checks the replacement profile, local files, GPU selection, API key reference, port and estimated
   host RAM before stopping the current server. The current port can be reused. If a check fails,
   the current model stays available and the app explains why. The estimate uses currently available
   RAM, so you may need to stop the current model yourself to free memory. After the checks pass,
   the app drains the current model and loads the replacement, keeping a compatible GPU selection.
   GPU allocation and other launch errors can still occur after the switch starts.
   **Last unsuccessful load** keeps the error when you select another model. If the old model
   stopped before the new load failed, **Review previous setup** restores the previous selection
   when available. Check the settings and choose **Load** to start it again.
   While a model loads, **Model status** shows what the engine is doing (preparing, reading the
   model file, starting), how much of the file it has read and how long the load has taken. A large model
   takes a few minutes. The first start after unpacking or updating Brilliance can take two to three
   minutes on a busy machine before the engine reports anything, while Windows Security checks the new
   files; it happens once per version, and later starts take seconds. When the engine log has shown
   nothing new for 20 s, **Model status** says "Windows Security is checking the new files. This
   happens once after unpacking and can take a few minutes." A start from `serve.ps1` in a console
   prints the same line. If a load fails, the message names the cause in plain words when the log
   shows a known one (a Brilliance folder whose path contains `!` or `%`, another program on the port, the API key, a missing architecture plugin, a missing file, not
   enough system RAM or GPU memory) and says what to try next. Otherwise it points to the log. A refused
   API key reference clears as soon as you change the key field or the **Enable local API** box.
   Open **Startup log** to see the engine's launch output. **Stop …** drains the named server.
   Closing the browser
   leaves the companion running. Ctrl-C in the companion’s PowerShell cancels a download or drains
   a started model before exiting.

## Discover models on Hugging Face

**Discover on Hugging Face**, below the model pane in **Local Models**, lists popular Hugging
Face repos that hold a `.rad` container (the Radiance engine's model format). It starts collapsed. Brilliance asks Hugging Face
only when you open it or choose **Refresh**, never at startup or in the background. The requests are
anonymous: no Hugging Face token, no account details and a generic app name. The lists are saved for
an hour in `user/dashboard/discover-cache.json` inside your portable folder. **Refresh** asks again,
at most every 30 seconds. **Last updated** shows when the saved lists were fetched.

- **Most downloaded** shows the ten repos with the most downloads in the last 30 days, as Hugging
  Face counts them. **Most liked** shows the ten with the most likes. Both keep Hugging Face's order.
- Hugging Face has no list of every `.rad` file. Discover reads a fixed set of searches: repos tagged
  `radiance`, name searches for `radiance`, `iqr-v4` and `iq8r`, and three publishers whose files
  Brilliance's profiles use. It keeps a repo only when one of its files is a `.rad` container, or a
  `.rad.part-NN` set. A repo none of these searches returns doesn't appear, even when it holds a
  container. One refresh makes at most 28 requests.
- Each row shows the repo, the container Discover picked and its size, downloads, likes, the last
  update, a fit badge, **Open on Hugging Face ↗** (your default browser) and a download button. When
  a repo holds several containers, Discover shows the largest one that fits on the fewest of your
  cards, or the smallest if none fits. A shipped profile's own file comes first. Drafters and sidecars are never shown as the model. A split container is
  sized as the sum of its parts. Brilliance's fetcher joins the parts after download.
- **The fit badge is a hint, not a promise.** **Fits your cards**, **Needs more cards or VRAM**,
  **Architecture not supported in this Brilliance** or **Fit unknown**. The architecture comes from
  the repo and file names and Hugging Face's tags, checked against the architecture plugins in this
  package. Discover shows "unknown" rather than guessing. The size check counts the file size × 1.1
  plus 2 GiB for KV cache and runtime against the VRAM of your detected discrete GPUs (cards with at least 4 GiB). For a file a
  shipped profile downloads, the badge uses that profile's card count instead, since some profiles keep
  experts in host RAM. A community container on such a model can still need fewer cards than its
  badge suggests.

Downloads go through the same review as **Review download…**. Nothing downloads until you confirm.

- **Brilliance profile available**: a shipped profile already downloads this repo's file.
  **Download…** selects that profile and opens its review. If the file is already on this PC, the
  button reads **Select …** and the profile loads as usual.
- **Community container, not tested with Brilliance**: no shipped profile downloads this file, but
  its architecture matches a shipped profile for the same model family and size (for example 31B)
  that fits your cards.
  **Download (untested)…** selects that profile and opens the review with the community file in
  place of the profile's own model, at the revision Discover saw. The review names the profile, the
  download size, that the load may fail, and the folder to delete the file from afterwards. Drafting
  is off for these loads. **Use this profile’s own model** returns to the profile's usual file. A
  later load of the downloaded file uses **Model file → Replace…** or **My models**.
- The button is disabled, with the reason, for an unknown or unsupported architecture, a gated repo,
  a repo that holds only a drafter or sidecar, and a split container without its `SHA256SUMS` or
  with a missing part.

If Hugging Face can't be reached, Discover says so and keeps the last saved lists, if any.
Profiles, local files and running models are unaffected. To hide Discover, open **Settings** and
clear **Show Discover (Hugging Face model lists) in Local Models**. Hiding it also stops its
Hugging Face requests.

In **Running now**, choose **Chat with …** to open or continue a Goose chat in Sandbox.
**Server details → Server dashboard ↗** opens Fleet in your browser at a loopback address.
Enter your configured key at the Fleet prompt or use **Copy this server’s API key** for a
temporary key. The URL never contains the key. Fleet's **Engine Sandbox** tests the server directly.

**Stop …** lets the engine finish its step and drain requests. After 120 seconds, **Model status**
shows the elapsed wait while the engine frees the cards. Desktop sends one stop and offers
another only if the first never reached the engine. Watch the status or server log. From any
page, select the model status at the bottom of the sidebar (top right at narrow widths).

## Glossary

- **Profile:** a ready-made set of settings for one model on a set number of GPUs. Its name, such as
  `minicpm5-2b-1card`, is under **Details** in Local Models.
- **GPU and PCI bus:** GPU is your graphics card. The PCI bus number tells cards apart when a PC has more
  than one. Integrated graphics are listed but not used for models.
- **Context:** how much text the model can see at once, in tokens. A token is about three quarters of a word.
- **Parallel requests:** how many conversations the model serves at the same time. They share one pool of
  context memory, so one long conversation can make the others wait.
- **Drafting:** guessing ahead so replies come faster, by a small helper model or one built into the model
  file. **Off** turns every kind off. Leave it on unless a load fails.
- **KV cache:** GPU memory that holds the conversation the model has read so far. Longer context needs more.
- **IQ4R, IQ8R and other quant names:** how tightly the model's weights are compressed, like Q4 and Q8
  elsewhere. A lower number is smaller and faster; a higher one keeps more quality.
- **Held by model:** GPU memory the model reserved when it loaded: its weights plus room for the
  conversation and several requests at once, set aside up front. It is larger than the file.
- **Context in the Sandbox:** Goose uses about 6K tokens in Chat or 9K in Agent mode before you type. When
  the meter fills up, use **Compact** or start a **New chat**.

### Coming from LM Studio or llama.cpp

- A `.rad` file is a Radiance container, the model format of the engine Brilliance runs on. It isn't a GGUF; Discover and the
  Recommended list find `.rad` builds.
- IQ4R and IQ8R are quant levels, like Q4 and Q8.
- A profile is a model preset plus its launch settings.
- TP2 and TP4 mean a model split across 2 or 4 GPUs.
- The local API is OpenAI-compatible at `/v1` with a bearer key (see the next section).

## Connect a local API client

Before loading a model, open **Advanced** and choose **Enable local API**.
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
subprocess and streams its reply. **New chat** starts a fresh Goose session and keeps the previous
conversation in History. It asks first only when an unsent message or attachment would be cleared. To keep an existing
conversation when you change models, wait for the reply to finish and open the current-model button
in the chat header. Pick a provider, model and, where offered, thinking effort. If you stop the local
model, the transcript stays visible. Load the next model and use **Chat with …** to continue an
existing local chat. To move an external chat to a local model, use the chat's model picker.
Review the conversation-sharing notice before switching to an external provider. Brilliance keeps the
current selection if the new model cannot accept media already in the conversation. **Stop reply**
cancels the active turn and any pending tool requests. The control shows when stopping starts
the next turn with fresh context.

**Chat or Agent.** The choice beside **New chat** shows the open chat's mode. **Chat**, the default, is a
plain chat: Brilliance turns off Goose's default extensions for that chat (Developer, Summon, Top Of Mind and
Extension Manager), and the composer says **Message** and the model's name. Switch to **Agent** for tools,
subagents and extensions: Goose as before, with / commands and @ files in the composer. On MiniCPM5-2B the
first turn is 5,932 prompt tokens in Chat against 8,360 in Agent; the rest is Goose's own instructions.

You can switch an open chat between Chat and Agent while it is idle. The change applies from your next
message, and because Goose's instructions change with the tools, the model re-reads the conversation once.
History remembers each chat's latest mode, and chats saved before modes existed reopen as Agent. **New
chat** always starts in Chat; with no chat open, the choice sets the mode of the next one, as does **Load
and chat** in Sandbox. Recipes and schedules keep their own extension settings, and a recipe chat can't
be switched.

Goose uses about 6K tokens in Chat or 9K in Agent mode before your first message, so the model's
context decides how long a Sandbox chat can run. Below 12,288 context tokens a notice above the composer
warns that replies may fail. Below 20,480 it says the context is enough for short chats only. Its **Open Local
Models** button opens **Context** for the loaded profile. A turn that doesn't fit says how much context
the model has and what to change. Below 16,384 that means setting **Context tokens** to 16,384 or more and
loading again. At 16,384 or more it means starting a new chat or raising **Context tokens**. Local Models
shows the same guidance under **Context tokens** when the value, typed or the profile's, is below 16,384.

Use **Attach files** or drop files on the composer. You can also paste an image into
the message. The file picker lists the inputs the loaded chat model supports.
Sandbox accepts PNG, JPEG, WebP and GIF images, MP4, WebM, MOV and MKV videos, and WAV,
MP3, FLAC, Ogg and M4A audio. You can also attach UTF-8 text, Markdown, CSV, TSV, and
JSON files, including in chats with external Goose providers. External image attachments need
support from both the Goose connection and the selected model. Audio and video use a compatible
local model. Attach up to four files
totaling 4 MiB per message, with a 64,000-byte limit per text file. Use **Remove** beside
an attachment to take it out of the message. Message text is optional.

After a cancelled or failed turn, the dashboard keeps your prompt and earlier messages visible and
starts a fresh Goose context for the next message in the same working folder. Use **Edit cancelled prompt** or
**Edit failed prompt** to bring the text back into the composer. It sends only when you choose **Send**.

Use **Working folder** in Sandbox to choose an existing local folder for Goose. Changing it in an active
chat opens a fresh chat. A blank path uses a dashboard session folder.

An Agent chat starts with **Ask before using tools** and the Developer tools. Each tool permission request shows the
operation, its inputs, and the working folder, with **Allow once** and **Deny**. Approved tool calls
run as your Windows account. Tool requests and outcomes appear inline and under **Tool activity**.
Use **Goose settings → Tool permissions** for saved rules that apply across chats. The model needs
OpenAI-compatible tool calling for Goose to use tools.

Some extensions ask for structured information during a turn. The form offers **Submit**,
**Decline** and **Cancel**. Goose keeps submitted answers in its native history until you delete
the chat. Brilliance omits the answers from its transcript and exports. Fields marked as passwords
or secrets are declined. Requests that need you to open a URL are currently unsupported.

Open **Goose settings** in Sandbox. **Chat behavior** controls tool approval.
Expand **Provider and model** for new-chat defaults. Extensions, tool permissions and
`.goosehints` have their own controls. Brilliance initializes a fresh
configuration with Approve, Developer tools, session naming disabled, and the local Brilliance
endpoint. An external provider needs a default model ID. **Brilliance (local)** has none to choose: its chats
use the model loaded in Local Models. Saved provider and extension defaults apply when you start a new chat. A mode change can
apply to an idle chat immediately. Auto mode lets Goose approve its own tool calls with your Windows
account's permissions. [Goose v1.62 configuration](https://github.com/aaif-goose/goose/blob/v1.62.0/documentation/docs/guides/config-files.md)

Use **Extensions** beside the composer to add or remove a tool server while the current chat is idle.
Review the executable and arguments or endpoint before adding it. Goose reports which extensions
loaded for that chat and restores its selection when you reopen it. In **Goose settings**, expand
**Extensions**. Install a bundled extension such as Memory or Todo, or select **Add an MCP extension**
to configure a stdio or Streamable HTTP server.
Developer, Todo, Memory and Tutorial are included. Select **Install** to register an
extension locally. It starts disabled. Add it to one chat under **Extensions**, or choose
**Default for new chats**. These actions need no download.

- **Memory** saves tagged notes in categories. Try "Remember in this project that we use
  centimetres" or "Show my saved preferences." Confirm the scope before saving or deleting.
  Project notes live under `.goose/memory` in the chat's working folder. User-wide notes live
  under `%APPDATA%/Block/goose/config/memory`. Desktop reads existing Goose text files in
  place. Each category can hold up to 256 KiB. Uninstalling Memory leaves notes intact.
  To remove a specific note, give its full text, including any blank lines. Desktop removes
  one exact match at a time. Tags and partial matches do not count.
  On upgrade, Desktop updates bundled extension paths in settings and when you reopen
  a saved chat. It preserves your enabled extensions and custom commands.
- When Memory is active, user-wide notes can enter the model's context automatically.
  Project notes are retrieved on request. An external provider can receive this information.
  Keep secrets out of notes. Removing a note does not erase past chat messages. A wildcard
  deletion clears all categories in the chosen scope.
- **Tutorial** includes two offline guides. Ask "Help me build my first game" or "Show
  me how to build a local MCP extension." The guides explain each step and pause for input.
  They do not run commands or create files themselves.

In the stdio form, choose **Add argument**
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
The local model's token goes only to the Goose process connected to Brilliance's loopback relay.
[Goose credential storage](https://github.com/aaif-goose/goose/blob/v1.62.0/crates/goose/src/config/base.rs#L1068) · [Windows keyring target and encoding](https://github.com/open-source-cooperative/keyring-rs/blob/v3.6.3/src/windows.rs#L224)

**History** searches saved conversations by title, model and message text. Use the search result
to jump to an older message, or open the chat from **Recent chats** in Sandbox, where each chat starts
with the time of its latest activity. Chats show their model by its catalog name. When a chat's model
is on this PC and nothing is loaded, **Load <model> and continue** loads it and resumes the chat once
it is ready; otherwise **Find model** opens it in Local Models. At narrow widths,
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

Use **Recipes** to create, search, import or share recipes as YAML or Goose links.
Start with a title and instructions. The initial message is separate. Expand **Description
and activities** for optional details. Share leaves out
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

**Schedules** appears below the recipe list once you have saved your first recipe. In the packaged
desktop, use it to run a saved recipe on the computer's local clock. Select **New schedule**, choose the recipe, provider and model, and enter the cron expression.
If the picker is empty, choose **Create a recipe** to save a recipe and return to the picker.
Brilliance uses the same local clock for the preview and the actual start. Enter five fields
(minute, hour, day of month, month, weekday) or add seconds at the beginning. Lists, ranges,
steps, month names and weekday names work. For example, `0 9 * * MON-FRI` runs on weekdays
at 9 AM. When both day fields are restricted, either one can match. A skipped daylight-saving
time is omitted. A repeated time runs only on the first occurrence.

Choose **Review schedule**. Check the fixed working folder and tool access, confirm consent for that
setup, and choose **Approve and schedule**.
Scheduled recipes use Auto mode, so tools run without asking. Standalone recipes with supplied or
saved text values can be scheduled. Todo is the eligible extension. Review Goose's built-in skill
access, including skills and plugins in your Windows profile. An approved schedule uses a saved
snapshot. Review and approve a replacement to change which recipe or setup it runs.

Desktop includes everything needed to schedule recipes. Each run uses a separate Goose ACP
session. A local run requires
the approved model to be loaded. If the model is missing or the engine changes during a run,
Brilliance records a skip. Schedules never load or switch models automatically.

Use **Provider access** to allow a supported custom keyed provider for schedules. Permission is
per provider. Goose looks up the saved key in Windows Credential Manager for each run. Removing
access pauses affected schedules. Browser sign-in is unavailable for unattended runs. Tests
use a stand-in for keyed access. Live keyed execution with Windows Credential Manager remains
unverified.

Use **Run now** for a manual run, **Pause** to stop future starts, and **Cancel run** to stop
only the displayed occurrence. The pane shows the next start and the last 30 runs per schedule,
including outcomes, output previews, elapsed time and token counts when available.
An interrupted run is never replayed. If the computer sleeps or Desktop is closed, missed
starts are grouped into a skip on return. A schedule never overlaps itself. When both
execution slots are busy, additional due runs are skipped and the reason appears in history.

To change the limit, quit Desktop and create
`user/dashboard/goose/scheduler/brilliance-scheduler.json` with `{"max_concurrent": 2}`.
Choose an integer from 1 through 8. Reopen Desktop to apply the setting.

On upgrade, Desktop imports approved snapshots, provider permissions, pause choices and recent
history into the native scheduler. It keeps the previous Goose definitions paused and clears
their automatic restart list. If you roll back, review those older definitions before resuming
anything. Later changes in Desktop apply only to the native scheduler. An unsupported
cron expression is kept paused so you can edit the timing and resume it. An invalid approval
or changed recipe blocks migration. Check the original files before retrying.

Turn on **Keep running** to continue in the notification area after closing the window.
**Quit Brilliance Desktop** stops scheduling and requests cancellation of active runs. Reopening
restores schedules and preserves pauses. Scheduling is unavailable in browser-only mode.

## Run BetterBench

In **BetterBench**, choose **Use Models selection** to copy a verified local file,
profile, patch and GPU order. BetterBench checks the file and patch again. You can also
choose a **Model file** and **Model profile** independently, browse or paste a path.
Use **GPUs** to pick cards in order. Scheduled runs require an explicit card selection.

Choose a **Benchmark preset** and the phases to run. **Quick** uses BetterBench’s smoke
preset. **Options** holds context, parallel requests and any scheduler resource settings.
Stop the running model first. **Go to running model** opens its controls without stopping
it. **Run benchmark** starts and stops a separate engine instance.

Profiles in `user/profiles` appear under **Model profile** with **Custom** and their
filename stem. BetterBench lists single-model profiles and excludes pipelines.
A system RAM refusal means the host cannot reserve enough memory for the load.
A full host pool with disk offload disabled means the remaining weights have
nowhere to go. Choose a smaller model or a profile with disk offload.

BetterBench uses the profile's model patch by default. **Auto** is available when detection
is unambiguous. When several patches match, use the profile’s explicit choice, select
one by name or choose **Off**. Some models require a patch to
load. A pending benchmark blocks another launch until Desktop can confirm its state.

The ZIP includes BetterBench 26.12.2.2 and its runtime dependencies. For a source
checkout or a custom setup, `BRILLIANCE_BETTERBENCH_PYTHON` can point to a
Python installation that already has BetterBench.
[BetterBench](https://github.com/GGZ14/BetterBench)

Set `BRILLIANCE_DASHBOARD_SCHEDULER` to the absolute path of your local scheduler
script to submit runs through it. Name the PCI buses and review the host RAM
and duration estimates under **Options**. **Queue benchmark** creates a held job. The job runs
alone after it is approved in the scheduler. You can cancel a waiting job from the run
detail. Without this variable, the dashboard launches BetterBench directly.

Select a completed run to view decode, prefill or concurrency results and save
the original HTML report or results JSON. BetterBench counts messages that arrive
less than 1 ms apart as one stream update. For bursts, Desktop shows tokens per
update and the gap between updates. The 99th percentile needs enough samples.
New runs omit automatic hardware detection because the client can be on a
different machine from the server.
Runs and results stay in `user/dashboard/benchmarks/`. If a run fails, open its folder.
Check `betterbench.log` for runtime and measurement errors, or the launcher and server logs
under `engine/` for a model that failed to load. A completed run requires a results summary.

## Update Brilliance

**Updates** shows the running app version and source commit. **Check for updates**
looks up the selected channel without changing your automatic-check preference.
Review the package before choosing **Install update**. Brilliance asks before
stopping a model it manages. After verification and installation, choose
**Reopen Brilliance** to switch the running app. Your settings and chats stay in
`user/`. For a Scoop install, use `scoop update brilliance`.

To get a Windows alert, open **Updates → Update settings** in the portable
Desktop app. Enable **Check automatically** and **Notify me in Windows when a
new release is available**, then choose **Save update settings**. Brilliance
checks your channel at most once a day automatically while running. A fresh
check can send one silent alert per version. Windows notification settings
may suppress it. Clicking the alert opens the GitHub release notes. Downloads
and installation still require your confirmation.

To keep checking after closing the window, enable **Settings → Keep running
in the notification area when closed**. To hear about releases even when
Brilliance has quit, choose **Watch → Custom → Releases** on the
[GitHub repository](https://github.com/adamczhang/Brilliance).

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
| `dashboard/update-notifications.json` | Windows notification preference and versions already announced |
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

Use the existing server’s local port. For a protected server, supply
`BRILLIANCE_DASHBOARD_ENGINE_KEY` through the launcher’s process environment. **Local Models** shows
server resources in observe mode. The external harness retains control of the engine.

The native dashboard chooses a free loopback port. The browser launcher defaults
to port 8338 and accepts `-Port`. A model the dashboard starts defaults to
loopback port 18338 with a generated private key. Change it under **Advanced**
or use the browser launcher's `-EnginePort` option.
