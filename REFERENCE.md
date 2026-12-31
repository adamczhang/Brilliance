# Settings reference

Use this guide to start Brilliance 3 on Windows, see which settings apply,
or look up a default in Radiance 2.14.0. In the extracted package, open
`docs\SUPPORT.md` for model requirements ([Models online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md))
and `docs\TROUBLESHOOTING.md` for known limits. [Read Known issues online](https://github.com/adamczhang/Brilliance/blob/main/win/TROUBLESHOOTING.md#known-issues).

## Contents

| I want to… | Go to |
|---|---|
| Check a profile or use my own file | [First commands](#most-people-only-need-these) · [Launcher switches](#start-a-profile) · [Profile comments](#profile-comment-lines) |
| Explain an unexpected value | [Configuration precedence](#which-setting-wins) · [Saved settings](#usersettingsjson-saved-settings) · [Environment variables](#environment-variables) |
| Change the listener or require a key | [Local and network access](#local-and-network-access) · [HTTP settings](#listening-keys-and-http-limits-under-server) · [Windows service](#install-a-windows-service) |
| Manage a running installation | [Management commands](#management-commands) · [Update or repair](#managepy-update) · [Diagnostic reports](#managepy-support-for-diagnostic-reports) |
| Fit a model in memory | [Expert placement](#expert-placement-on-windows) · [Windows memory checks](#windows-memory-checks) · [Process count](#how-process-per-card-works) · [Memory settings](#memory-and-where-weights-live) |
| Edit a profile | [YAML sections](#the-yaml-profile) · [Context and batching](#context-batching-and-scheduling) · [Sampling](#sampling-defaults-a-request-that-names-the-field-wins) · [Drafting](#speculative-decoding-drafting) |
| Run the engine directly, convert weights or build | [Tools](#tools) · [Building from source](#building-from-source) · [Maintaining the tables](#keeping-this-page-right) |

## Most people only need these

Open PowerShell in the installation folder. Both Full and Server include
`Brilliance Server.cmd`. These commands show the settings in effect, validate
the starter profile and preview a launch on a different port. None starts a server.

```powershell
& ".\Brilliance Server.cmd" -Show
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Check
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Listen local -Port 8080 -WhatIf
```

To serve the starter model, choose **one** of the following commands. The first
downloads or verifies the profile's files. The second uses your local file.
Replace the example path with the path to your copy.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Listen local -Fetch
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Listen local -Model "C:\Models\minicpm5-2b-iq8r.rad"
```

Wait for the listening address in the log. Press Ctrl+C in the foreground
console to drain the server. For a hidden console, add `-Background` and save
the printed process ID for [stop](#managepy-stop-stop-a-server-with-ctrl-break).

| Task | What to change |
|---|---|
| Pick a GPU | Give `-Bus` the PCI bus from Device Manager. Use a comma-separated list in the order you want for multiple GPUs. |
| Run on the CPU | Use `-Cpu` with a one-device profile. This hides the GPUs and disables drafting. |
| Use a local model without a preset | Supply `-Model` alone. The built-in local profile uses one device, one sequence, 8,192 tokens and no speculation. |
| Save choices for future starts | Run `-Setup -Profile <name>` to save a default profile. Use `-ModelDir` with `-Fetch` for a single download location or with `-Setup` to save it. |
| Limit memory use | Start with `max-model-len` (tokens per sequence), `max-num-seqs` (concurrent sequences) and `gpu-headroom-mib` (free VRAM per card). |
| Handle media | Set `mm-max-patches` for image and video input. Zero disables vision. Check `vision-tower-placement` before moving the encoder to pinned RAM. |
| Change generation | Set `temp`, `top-p` and `top-k` in YAML for clients that omit them. Use `-Draft off` to disable speculation for one model. |

## Reading this page

**Default** gives the fallback for that setting. A shipped profile can set
another value. **Level** tells you where a YAML key belongs. **Read at** points
to the parser or reader in the source tree for this release.

| Who | When to change it |
|---|---|
| user | Normal serving and client preferences |
| operator | Profile tuning, resource planning or a shared server |
| developer | Isolated diagnostics, builds and tests. Some options slow the server, write large files or inject failures. |
| launcher, Desktop, build | Let the named component set the value unless the entry gives explicit instructions. |
| system, internal | Leave these to Windows and the bundled scripts. |

### Which setting wins?

Read each row from left to right. Brilliance uses the first applicable value.

| Choice | Highest priority first |
|---|---|
| Profile | Explicit file or profile name → built-in local profile when only `-Model` selects the model → `profile_default`. With a named profile, `-Model` replaces its model path. |
| Profile name lookup | Existing file path → `user\profiles\` → packaged `profiles\`. The launcher reports when your copy hides a packaged profile. |
| Cards on a GPU start | `-Bus` → `-Device` → shell `HIP_VISIBLE_DEVICES` → saved `cards` for the largest `tp` → visible discrete cards |
| Launcher download store | `-ModelDir` → `BRILLIANCE_HF_CACHE` → saved `model_dir` → `%XDG_CACHE_HOME%\radiance\hf` → `%LOCALAPPDATA%\radiance\hf` |
| Address, port and key, each separately | `-Listen`, `-Port` or `-ApiKey` → saved `listen`, `port` or `api_key` → YAML `server:` → engine defaults of loopback, port 8000 and no key |
| Background log | `-Log` → saved `log_dir` → working folder. The default name is `radiance-<profile>.log`. |
| Release notices | `BRILLIANCE_NO_UPDATE_CHECK=1` disables notices even with `update_check: true`. Explicit updates still work. |
| Extra server variables | `-Env` → last matching `# brilliance-env:` line → inherited environment, subject to the [launcher restrictions](#environment-variables) |
| Model options | Entry under `models:` → shared `defaults:` → applicable `memory:` values → engine defaults. The [GPU memory pair](#the-yaml-profile) has a special rule. |
| Sampling | Request field → profile value → generation configuration where supported → engine fallback |

For example, if YAML sets port 8000 and setup saved 8080, a launch with
`-Port 8090` uses 8090. The next launch without that switch uses 8080.
An old `BRILLIANCE_SERVER_PORT` in the shell has no effect through the launcher.

**Find the source of a value.** Use `-Show` to inspect saved preferences and
inherited choices. Use `-WhatIf` with the actual profile and switches to see
the resolved command, environment and listener. Check the startup log for the
file that the engine actually read. The launcher passes overrides to the child
process and leaves your profile unchanged.

### Local and network access

Use `-Listen local` to bind to `127.0.0.1`. Both `-Listen lan` and
`-Listen 0.0.0.0` expose every IPv4 interface. Restrict inbound access with
the firewall and require a key before opening a shared listener.

Give `-ApiKey` a reference such as `env:MY_API_KEY` or `file:C:\Keys\api.txt`.
The file must contain only the key on one UTF-8 line. Keep the key itself out of
commands, profiles and saved settings. With `-ApiKey off`, anyone who can reach
the listener can use inference. Check [operator access](#listening-keys-and-http-limits-under-server)
before relying on a management endpoint.

## The launcher and the server scripts

### Start a profile

In Command Prompt, use `"Brilliance Server.cmd" <profile> [switches]`. In
PowerShell, follow the [first commands](#most-people-only-need-these). A source
checkout uses `.\win\serve.cmd` with the same arguments. Use `-Help` in a package
to list recommended profiles. Running the packaged launcher with no arguments displays
help and pauses, even if you saved a profile. To use the saved default, supply
a switch such as `-Listen local`.

| Before you start | What the command checks |
|---|---|
| `-ListProfiles [search text]` | Browse installed profiles offline. Quote multiple search terms together, for example `-ListProfiles "qwen4 16g"`. |
| `-ProfileInfo <name-or-path>` | Find the selected YAML offline. Built-in profiles show the configured settings before overrides. Read a custom file directly for its settings. |
| `-Show` or `-Setup -Show` | Print the settings file path and each preference's source. Supply no other options. |
| `-Check` | Validate the YAML, report the listener and exit. A normal check skips automatic GPU selection from saved buses. An explicit `-Bus` still requires a device lookup. |
| `-WhatIf` | Preview startup, service changes or an update. A launch preview can probe devices and run the engine's configuration check. |
| `-Fetch -WhatIf` | Ask the Hub for the transfer plan without downloading weights. **`-Fetch -Check` can download files.** |
| `-Advise` | Compare memory and expert placement for both process layouts on the chosen GPUs. Use local files to avoid a fetch. |

Use only one of `-WhatIf`, `-Check` and `-Advise` at a time. For local files
without a profile, `-Model` accepts a `.rad` or a folder with `config.json`
and `.safetensors` weights. Choose a profile for downloads, companion files
or a Windows service.

The following switches also apply to `manage.py serve`. The **Read at** column
cites the matching PowerShell compatibility parameters. The shared launcher
parses them in `win/engine/serve.py`.

<!-- settings: ps:serve.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Profile` | Select a YAML file or profile by name, either positionally or with this switch. With `-Setup`, save the default profile name. | Saved `profile_default` for a start without a profile or `-Model` | name or path | user | `win/serve.ps1:248` |
| `-ListProfiles` | List installed profiles offline. Each search term must match. Use alone or with a quoted search string. | off | switch with optional search text | user | `win/serve.ps1:249` |
| `-ProfileInfo` | Show the resolved YAML path offline. For a built-in profile, show its name, earlier alias where applicable and configured policies. Supply no launch options. | off | switch followed by a profile name or YAML path | user | `win/serve.ps1:250` |
| `-Bus` | Select cards in order by PCI bus. Accepts decimal (`3`), hexadecimal (`0x20`) or a PCI address (`0000:20:00.0`). The launcher asks HIP for matching indices. | `HIP_VISIBLE_DEVICES`, then saved `cards`, then all discrete GPUs | comma-separated buses | user | `win/serve.ps1:255` |
| `-Device` | Select HIP indices directly. Indices can change across boots. Prefer `-Bus`. | as `-Bus` | comma-separated indices | operator | `win/serve.ps1:256` |
| `-Listen` | Set the bind address through `BRILLIANCE_SERVER_HOST`. See [network access](#local-and-network-access). | Saved `listen`, then profile, then `127.0.0.1` | IP address, `localhost`, `local` (127.0.0.1) or `lan` (0.0.0.0) | user | `win/serve.ps1:257` |
| `-Port` | Set the listening port through `BRILLIANCE_SERVER_PORT`. | Saved `port`, then profile, then 8000 | 1-65535 | user | `win/serve.ps1:258` |
| `-ApiKey` | Set the key policy through `BRILLIANCE_SERVER_API_KEY`. Use a variable name or a one-line key file. The launcher keeps the key out of its report. | `settings.json`'s `api_key`, else the profile's | `off` \| `env:NAME` \| `file:PATH` | user | `win/serve.ps1:259` |
| `-SwitchCheck` | Desktop uses this with `-Check` to verify the replacement profile and GPU selection before stopping the current server. | off | switch | internal | `win/serve.ps1:299` |
| `-DesktopGeneration` | Records the resolved file, patch and process ID for this Desktop launch in its private log folder. | -1 | integer | internal | `win/serve.ps1:300` |
| `-Check` | Run `radiance --check`, show the resolved listener and its sources, then exit. | off | switch | user | `win/serve.ps1:260` |
| `-Advise` | Compare one process with one process per card. Report memory limits, expert tiers and suggested pools without loading weights. Incompatible with `-Check`, `-WhatIf`, `-Background`, `-Install`, `-Uninstall`, `-Cpu` and `-Ppc`. [Read the results](#verify-the-plan-and-the-running-model). | off | switch | user | `win/serve.ps1:294` |
| `-AdviseDir` | Write plan logs, `plan-one.rank<r>.json`, `plan-ppc.rank<r>.json` and `advice.json` here. Use a dedicated directory. A new run replaces previous plan files. | `%LOCALAPPDATA%\Brilliance\advise\<profile>` | folder | user | `win/serve.ps1:295` |
| `-Ppc` | Request one process per GPU for this launch (`BRILLIANCE_PPC=1`). Each rank logs to `<log without .log>.rank<r>.log`. CPU serving stays in one process. | off (the profile's) | switch | operator | `win/serve.ps1:263` |
| `-WhatIf` | Preview a launch, download, service change or update. A preview may contact the Hub or release feed. See [which setting wins](#which-setting-wins). | off | switch | user | `win/serve.ps1:272` |
| `-Background` | Start in a hidden console. Save the process ID for `manage.py stop`. | off (this console) | switch | user | `win/serve.ps1:261` |
| `-Log` | Choose a log file for `-Background` or `-Install`. | `radiance-<profile>.log` in `log_dir` or the working folder for background launches, `<Name>.log` beside the service YAML for installs | path | user | `win/serve.ps1:264` |
| `-Exe` | Choose a specific `radiance.exe`. Only a checkout looks for a local build. | the package's `bin\`, else `build-win\hip\bin` | path | developer | `win/serve.ps1:265` |
| `-Env` | Set child variables as `NAME=VALUE[,NAME=VALUE]`. See [allowed variables](#environment-variables). | none | NAME=VALUE list | operator | `win/serve.ps1:268` |
| `-Cpu` | Use `BRILLIANCE_DEVICE=host` and `libavx,libref` with speculation off. Omit `-Bus`, `-Device` and `-Draft`. | off | switch | user | `win/serve.ps1:279` |
| `-Model` | Supply a local container or checkpoint folder. With a profile this overrides `model:` through `BRILLIANCE_MODEL_PATH`. | the profile's | path | user | `win/serve.ps1:280` |
| `-Plugin` | Choose a compatible installed model patch. Auto reads the container metadata. Off keeps standard libraries. Multiple matches require a choice. | profile directive or kernel list, otherwise auto | auto, off or patch ID | user | `win/serve.ps1:251` |
| `-ModelName` | Choose the entry under `models:` for `-Model`, `-Fetch`, `-Draft` or `-Sidecar`. | the profile's only model | a name under `models:` | user | `win/serve.ps1:281` |
| `-Fetch` | Fetch and verify the model and declared companions, resuming interrupted transfers. With `-Model`, fetch only missing companions. See [profile comments](#profile-comment-lines). | off | switch | user | `win/serve.ps1:282` |
| `-ModelDir` | Choose the root for `-Fetch` downloads or save the folder with `-Setup`. Normal downloads use `<dir>\<owner>\<repo>`. | `BRILLIANCE_HF_CACHE`, then saved `model_dir`, then [platform cache](#which-setting-wins) | folder | user | `win/serve.ps1:283` |
| `-KeepParts` | Keep split `.part-NN` files after `-Fetch` joins and verifies the container. | off | switch | user | `win/serve.ps1:284` |
| `-NoPrompt` | Skip prompts. A missing drafter produces a warning and disables speculation for that entry. Redirected input, service installation and previews also skip download prompts. | off (ask in a console) | switch | user | `win/serve.ps1:286` |
| `-Draft` | Disable speculation with `off` or replace `draft-model:` for this start. Mistral Medium 3.5 uses its EAGLE drafter by default. Requires GPU serving. | Profile's `draft-model:` | `off` or a path | user | `win/serve.ps1:289` |
| `-Sidecar` | Replace `weight-sidecar:` for this start or use `off` to omit the sidecar, such as a vision tower from `rad-sidecar`. | Profile's `weight-sidecar:` | `off` or a path | user | `win/serve.ps1:292` |
| `-EstimateDir` | Desktop GPU memory estimate. Plans one local model with `-Profile`, `-Model` and one decimal PCI `-Bus`. Writes the estimate and logs to this existing folder and exits before opening a listener. | unset | folder | internal | `win/serve.ps1:297` |
| `-Install` | Register a Windows service and copy its YAML into `%ProgramData%\Brilliance\<Name>\`. See [service installation](#install-a-windows-service). | off | switch | operator | `win/serve.ps1:270` |
| `-Uninstall` | Drain and remove the service from an elevated shell. Keep the YAML and logs. | off | switch | operator | `win/serve.ps1:271` |
| `-Name` | Choose a service name. | `Brilliance-<profile>` | name without `/` or `\` | operator | `win/serve.ps1:273` |
| `-Manual` | Set the service to start on demand. The default is delayed automatic start at boot. | off | switch | operator | `win/serve.ps1:274` |
| `-NoRestart` | Disable service recovery after failure. | off (one restart after 2 minutes per day) | switch | operator | `win/serve.ps1:275` |
| `-StopTimeoutS` | Report a service that still needs time to drain after this many seconds. The service continues to drain. | 180 | 1–86400 | operator | `win/serve.ps1:276` |
| `-WaitS` | Wait this many seconds for the service to drain before `-Uninstall` removes it. | 300 | whole seconds | operator | `win/serve.ps1:277` |
| `-Update` | Install the newest eligible release. Accepts only `-WhatIf`, `-Rollback`, `-Prerelease` and `-Channel`. See [update and repair](#managepy-update). | off | switch | user | `win/serve.ps1:302` |
| `-Rollback` | With `-Update`, switch to the previous installation. Repeat to switch back. Omit `-Prerelease` and `-Channel`. | off | switch | user | `win/serve.ps1:303` |
| `-Prerelease` | With `-Update`, include prereleases this once. | off (`settings.json`'s `update_channel`) | switch | user | `win/serve.ps1:304` |
| `-Channel` | With `-Setup` or `-Update`, save the channel used for updates and notices. An update preview leaves the preference unchanged. | `stable` | `stable` \| `prerelease` | user | `win/serve.ps1:305` |
| `-Setup` | Save preferences interactively or use `-NoPrompt` with a profile, `-ModelDir`, `-Bus`, `-Port`, `-Listen`, `-ApiKey`, `-Channel`, `-UpdateCheck` or `-LogDir`. [Saved settings](#usersettingsjson-saved-settings) | off | switch | user | `win/serve.ps1:307` |
| `-Show` | Show preference values and sources without writing. Use alone or with `-Setup`. | off | switch | user | `win/serve.ps1:308` |
| `-UpdateCheck` | With `-Setup`, enable or disable daily release notices. | on | `on` \| `off` | user | `win/serve.ps1:309` |
| `-LogDir` | With `-Setup`, save the default folder for background logs. | this folder | folder | user | `win/serve.ps1:310` |

### `user\settings.json` saved settings

Run `& ".\Brilliance Server.cmd" -Setup` to review and save your choices.
Setup lists the cards, checks that the model folder is writable, reports
free space and asks before saving. It can also set `BRILLIANCE_HF_CACHE` for
your Windows account. That optional change affects new terminal windows and
takes precedence over the saved folder. Setup then suggests a first test and
profiles for your card count, with download sizes when available.

Use `-Setup -NoPrompt` to save supplied values without a dialogue. For example,
this command saves the local listener and port. The second command shows which
settings a subsequent launch inherits.

```powershell
& ".\Brilliance Server.cmd" -Setup -NoPrompt -Listen local -Port 8080
& ".\Brilliance Server.cmd" -Setup -Show
```

For manual edits, open `user\settings.json` in the installation folder.
In a versioned installation, `user\` sits beside `versions\`. Scoop preserves
it across updates. Every key is optional. Use a UTF-8 JSON object with unique
keys. The launcher accepts a byte-order mark and writes without one.

| Key | What it controls | Default | Values |
|---|---|---|---|
| `schema` | File format version | 1 | Whole number from 1 |
| `model_dir` | Root for `-Fetch` and repository IDs passed to the engine | [Platform cache](#which-setting-wins) | Folder |
| `cards` | PCI buses by card count. Setup writes the order and a list for each count. | Every discrete card | `{"order": [3, 9], "1": [3], "2": [3, 9]}` |
| `port` | Listening port | Profile | 1–65535 |
| `listen` | Listening address | Profile | `local`, `lan`, `localhost` or an IP address |
| `api_key` | Authentication policy or reference. Literal keys are refused. | Profile | `off`, `env:NAME` or `file:PATH` |
| `update_channel` | Releases considered for notices and updates | `stable` | `stable` or `prerelease` |
| `update_check` | Allow a daily release check | `true` | `true` or `false` |
| `profile_default` | Profile used when a start supplies neither a profile nor a model | None | Profile name |
| `log_dir` | Default folder for `-Background` logs | Working folder | Folder |

For a profile needing N GPUs, the launcher first looks for the count `"N"`
in `cards`. Otherwise it takes the first N buses from `"order"` if enough
are listed. Use each bus only once per list, with numbers from 0 through 255.
A count-specific list must contain exactly that many entries.

Setup preserves unknown keys and warns about them. With a newer schema it
reads the keys it knows and refuses to rewrite the file. The first rewrite
of a file without `schema` saves the original as `settings.json.schema-0.bak`.
If another program edits the file while setup is open, run setup again.

### Profile comment lines

Keep these lines when copying a shipped profile. The launcher and Desktop
read them before Radiance reads the YAML. For downloads, use
`<owner/repo> <revision> [<file>]`. Templates and adapters require a file.
Put each companion directive inside its model entry at the same indentation
as `model:` so the Sandbox can carry it with the entry.

<!-- settings: profile-comment -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `# brilliance-env:` | Set `NAME=VALUE` pairs separated by commas. Repeat as needed, without trailing comments. `-Env` overrides these values. | none | NAME=VALUE list | operator | `win/engine/model_files.py:87` |
| `# brilliance-fetch:` | Declare one model source per profile. A trailing `[archived]` hides Download in Desktop and blocks `-Fetch`. Use the profile with `-Model` and omit `-Fetch`. | none | repo, revision, optional file and marker | operator | `win/engine/model_files.py:27` |
| `# brilliance-fetch-draft:` | Declare one source for the entry's `draft-model:`. The launcher offers a missing drafter with its download size. | none (plain decoding if missing) | repo, revision, optional file | operator | `win/engine/model_files.py:27` |
| `# brilliance-draft-note:` | Explain the drafter's speed or how to build it. Repeat inside the model entry. The launcher prints these notes when the drafter is missing. | none | text | operator | `win/engine/model_files.py:362` |
| `# brilliance-fetch-template:` | Supply `override-chat-template:`, such as ERNIE-5.5's `ernie55-chat-template.jinja`. The launcher tries the configured file and a namesake beside the model before fetching or using a complete cached copy. It reports replacements through `BRILLIANCE_MODEL_TEMPLATE`. | none | repo, revision, file | operator | `win/engine/model_files.py:27` |
| `# brilliance-fetch-sidecar:` | Declare one source for `weight-sidecar:`, such as the Mistral Medium 3.5 vision tower. A missing file prompts for download when possible. | none | repo, revision, optional file | operator | `win/engine/model_files.py:27` |
| `# brilliance-fetch-adapter:` | Declare the Looper `looper-adapter:` file and its matching `.json`. The launcher checks the configured pair, then the repository under the fetch store, package `user\models` and `models` folders and relevant `hf` roots. `-Fetch` verifies both files. Desktop includes them in download review. See `docs/LOOP.md` and `BRILLIANCE_MODEL_ADAPTER`. | none | repo, revision, file | operator | `win/engine/model_files.py:27` |
| `# brilliance-plugin:` | Select the model patch for a single GPU-backed model outside service mode. `-Plugin` overrides the profile choice. | automatic | plugin name, e.g. `mesh` or `tp4lab` | operator | `win/engine/model_plugins.py:209` |
| `# brilliance-note:` | Show a model card link and note in Desktop. | none | Hugging Face URL and text | operator | `win/dashboard/catalog.py:28` |
| `# brilliance-disk-ngram:` | Desktop accounts for the disk-backed table when the container size matches. | none | container bytes and table bytes | operator | `win/dashboard/catalog.py:478` |

A normal `-Fetch` refreshes declared drafters and sidecars. With a local
`-Model` it fetches only missing companions. Substitutions appear in the
launch report. If a companion is absent, an interactive start can offer a
download. Without a prompt, a missing drafter produces a warning and plain
decoding. A missing required sidecar, template or adapter stops the launch.
For a custom template, set `override-chat-template` in YAML.

### Install a Windows service

Preview the registration with `-Install -WhatIf`. Install from a folder
only administrators can change. Use an elevated shell for `-Install` and
`-Uninstall`. The service runs as LocalSystem. Installation registers the
service and prints the start command.

The service reads its own copy of the profile in `%ProgramData%\Brilliance\<Name>\`
and keeps the launch settings in its own environment. To change model settings,
edit that copy and reload. A literal `api-key:` in YAML blocks installation.
An explicit `-ApiKey` reference supplies a key file readable only by SYSTEM
and Administrators. With just `api-key-env:` in the profile, LocalSystem
reads the system environment. See `docs\SERVER.md` for the full procedure.

### Management commands

Both editions include Python. Run the direct commands below from the active
package folder, either the extracted folder or `current` after an update.
Use `.\runtime\python\python.exe -I -B engine\manage.py <command> [options]`.
Use lowercase command names and the switch spellings shown here. The existing
PowerShell launchers forward their arguments for compatibility.

| Command | Use it to |
|---|---|
| `help` | List recommended profiles and launcher syntax |
| [serve](#start-a-profile) | Apply the same options as `Brilliance Server.cmd` |
| [hfget](#managepy-hfget-fetch-a-hugging-face-repo) | Plan or download a model without serving |
| [background](#managepy-background-start-radiance-in-a-console-of-its-own) | Start an executable with an explicit configuration and log |
| [reload](#managepy-reload-reread-the-yaml) | Ask a running server to reread its YAML |
| [stop](#managepy-stop-stop-a-server-with-ctrl-break) | Drain a server using its process ID |
| [pipeline](#managepy-pipeline-run-a-two-stage-pipeline) | Start or stop a two-stage proxy and its servers |
| [support](#managepy-support-for-diagnostic-reports) | Prepare a local diagnostic report |
| [update](#managepy-update) | Preview, install, inspect, verify, repair or roll back an installation |

### `manage.py hfget` fetch a Hugging Face repo

Use `hfget <repo-id> [dest-dir] [revision] [file] [-Plan]`. This example
asks for the same revision and file as the starter profile. Remove `-Plan`
to download. The plan contacts the Hub for metadata.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py hfget -Repo StillDeadcode/minicpm5-2b-iq8r -Rev 5fdbcc99560829da68659bf4fa6cbf1f356ccfc1 -Only minicpm5-2b-iq8r.rad -Plan
```

Direct `hfget` uses `-Dest`, then `BRILLIANCE_HF_CACHE` or the platform
cache. It skips the launcher's saved `model_dir`. To use that preference,
run `-Fetch` through the launcher. The fetcher also reads `HF_TOKEN`,
`HF_ENDPOINT` and `HFGET_JOBS`. Desktop uses `-ReviewedDest` internally to
require the exact destination you reviewed.

<!-- settings: ps:hfget.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Repo` | The repo id, `owner/name` (first positional) | required | owner/name | user | `win/engine/hfget.py:75` |
| `-Dest` | The destination folder (second positional) | `<store>\<owner>\<repo>` (see `BRILLIANCE_HF_CACHE`) | folder | user | `win/engine/hfget.py:75` |
| `-Rev` | The revision (third positional) | main | branch, tag or commit | user | `win/engine/hfget.py:75` |
| `-Only` | Select one file, required when several `.rad` containers are available. This is the fourth positional argument. | the whole repo | file name | user | `win/engine/hfget.py:75` |
| `-Plan` | Print the plan (commit, files, sizes) and transfer nothing | off | switch | user | `win/engine/hfget.py:73` |
| `-PlanJson` | Lists file paths and sizes in bytes as JSON for the Desktop download review, then exits before transferring files. | off | switch | internal | `win/engine/hfget.py:73` |
| `-ResolvedTo` | Record the resolved folder, including a verified copy under an earlier repository name from `win/libexec/repo-aliases.json`. | unset (not written) | file path | internal | `win/engine/hfget.py:75` |
| `-KeepParts` | Keep split files (`.rad.part-NN` with `SHA256SUMS`) after checking and joining them. | off (the parts are deleted once the joined file checks) | switch | user | `win/engine/hfget.py:73` |

### `manage.py background` start radiance in a console of its own

For a profile, add `-Background` to the regular launch command. Standard
output contains the server or supervisor process ID. Diagnostics go to
standard error. Wait for the listening address in the log before sending
requests. For a direct launch, `background` passes your environment and
the specified YAML straight to the executable.

Both launch paths reject `!` or `%` in the executable, YAML or log path
with exit code 2. Choose a path without these characters.

<!-- settings: ps:serve-bg.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Bin` | The folder holding `radiance.exe` | required | folder | developer | `win/engine/processes.py:276` |
| `-Config` | The YAML file | required | path | developer | `win/engine/processes.py:170` |
| `-Log` | Write the log here. Its final line records `radiance exit status N`. | required | path | developer | `win/engine/processes.py:177` |
| `-Devices` | Sets `HIP_VISIBLE_DEVICES` (HIP indices) | the caller's | indices | developer | `win/engine/processes.py:401` |
| `-RadianceHome` | Sets `RADIANCE_HOME` | beside the executable | folder | developer | `win/engine/processes.py:402` |
| `-Append` | Append to an existing log. | off | switch | developer | `win/engine/processes.py:210` |
| `-Ppc` | Set `BRILLIANCE_PPC=1`. The printed ID identifies the supervisor. | off | switch | developer | `win/engine/processes.py:403` |

### `manage.py reload` reread the YAML

Replace `1234` with the process ID printed at launch. For one process per
card, use the supervisor ID. The supervisor passes the signal to rank 0.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py reload -ProcessId 1234
```

Exit 0 means the signal was sent. Check the server log for the result.
Exit 2 means there was no receiver. You can also use an authenticated
`POST /admin/reload`. Both request the same reread as SIGHUP on Linux.

Edit the file named after `--config` in the start report. For a simple
multi-model profile, the launcher can omit entries that need more cards
than are visible and pass a temporary YAML copy to the engine. Restart
from your edited original in that case. Restart for changes to `server:`,
card selection, launch switches, profile comments or saved preferences.
Overrides from the original launch still apply on reload.

<!-- settings: ps:reload-server.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-ProcessId` | The server's process id | required | process id | operator | `win/engine/processes.py:420` |

### `manage.py stop` stop a server with Ctrl-Break

Use the same process ID you would give to `reload`. This sends Ctrl-Break
to the server console and waits for the engine to drain and free its pools.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py stop -ProcessId 1234
```

Exit 0 means the process exited or was already gone. Exit 1 indicates a
sender problem. Exit 3 means the server or a rank is still running. Inspect
the log and allow the drain to finish. **Never force a GPU process to exit.**
The card and host memory can stay occupied until a reboot.

<!-- settings: ps:stop-server.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-ProcessId` | The server's process id | required | process id | operator | `win/engine/processes.py:420` |
| `-WaitS` | Wait this many seconds for the server to exit. On timeout, report exit 3 and leave it running. | 120 | whole seconds | operator | `win/engine/processes.py:425` |
| `-Exe` | The radiance.exe that sends the Ctrl-Break (`radiance --send-ctrl-break`) | the package's `bin\radiance.exe`, else the server's own, else the source tree's build | path | operator | `win/engine/processes.py:288` |

### `manage.py pipeline` run a two-stage pipeline

Use a pipeline profile marked `# brilliance-env: RADIANCE_PIPE_REQUIRED=1`. Supply `-Profile`,
`-First` and `-Last` with the two groups of PCI buses. Reserve three
consecutive free ports. The manager starts the two hidden servers in order,
then starts the Python proxy on `-Port`. See the Flash-Next example in
`SUPPORT.md`.

To stop the proxy and both stages, run `pipeline -Stop` with the same
`-Port` and any custom `-LogDir` or `-State` used at startup. Keep the
state file until shutdown succeeds.

<!-- settings: ps:serve-pipe.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Profile` | Pipeline profile for both stages | required on start | name or path | operator | `win/engine/pipeline.py:197` |
| `-First` | PCI buses for stage 0 | required on start | comma-separated buses | operator | `win/engine/pipeline.py:197` |
| `-Last` | PCI buses for stage 1 | required on start | comma-separated buses | operator | `win/engine/pipeline.py:197` |
| `-Port` | Proxy port, with the stages on the next two ports | 8000 | 1–65533 | operator | `win/engine/pipeline.py:208` |
| `-Cut` | Layer where stage 1 begins | the profile's cut, otherwise half the layers | layer index | developer | `win/engine/pipeline.py:200` |
| `-Exe` | Radiance executable used by both stages | resolved by the launcher | path | developer | `win/engine/pipeline.py:197` |
| `-LogDir` | Folder for the proxy and stage logs | `logs\pipe-<Port>` | folder | operator | `win/engine/pipeline.py:197` |
| `-State` | File that records the pipeline's process IDs for stopping it | `pipe-<Port>.json` beside the log folder | path | operator | `win/engine/pipeline.py:197` |
| `-Listen` | Proxy bind address | 127.0.0.1 | IP address | operator | `win/engine/pipeline.py:201` |
| `-Python` | Python 3 executable for the proxy | bundled Python (`sys.executable`) | executable name or path | operator | `win/engine/pipeline.py:202` |
| `-StaggerS` | Seconds after stage 0 listens before stage 1 starts | 90 | whole seconds | developer | `win/engine/pipeline.py:203` |
| `-WaitS` | Seconds to wait for each stage to listen | 900 | whole seconds | operator | `win/engine/pipeline.py:204` |
| `-Env` | Extra environment settings for both stages | empty | `NAME=value` entries | developer | `win/engine/pipeline.py:205` |
| `-Stop` | Stop the proxy and the stages recorded in the state file | off | switch | operator | `win/engine/pipeline.py:212` |
| `-Model` | Use a local model container in both stages | from the profile | path | operator | `win/engine/pipeline.py:197` |

### `manage.py update`

Preview an update from the installation folder with
`& ".\Brilliance Server.cmd" -Update -WhatIf`. The direct equivalent from the
active package folder is shown below. **Direct `update` with no options
installs the update.** Close Desktop and stop servers before changing files.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py update -WhatIf
```

| Goal | Options for `manage.py update` |
|---|---|
| Check the current feed without installing | `-WhatIf`. Add `-Prerelease` for one check or `-Channel prerelease` to preview that channel without saving it. |
| Change the saved channel and update | `-Channel stable` or `-Channel prerelease`. The setting persists even if no newer version is available. |
| Return to the previous version | `-Rollback`. Repeat to switch forward. Keep channel switches separate. |
| See a cached release notice | `-Notice`. The daily check can refresh the cache in the background with `-StartRefresh`. Add `-WaitRefresh` to wait for a due refresh. |
| Inspect the installation and rollback target | `-Inspect` returns JSON with the version, channel, active path and running processes. |
| Check files against the local manifest | `-Verify` returns JSON listing missing, corrupt or unsafe files. |
| Restore damaged files | `-Repair` retrieves the matching package and restores managed files. |

Run `-Inspect`, `-Verify` and `-Repair` separately, each without other
switches. If bundled Python cannot start, run `.\Updater.exe -Recovery -Repair`
from the installation folder. Scoop users update with `scoop update brilliance`.

Updates keep your edition. The updater checks the ZIP against its SHA-256,
verifies the unpacked files against `MANIFEST.json`, then switches `current`
to `versions\<version>`. The first update creates this layout and preserves
your files. See “Updates and recovery” in `docs\TROUBLESHOOTING.md` or the
[online update overview](https://github.com/adamczhang/Brilliance/blob/main/README.md#updating).

### `manage.py support` for diagnostic reports

Prepare a local report and review it before sharing. The default output
folder is `support-report` under the working folder. Review prompt excerpts
carefully if you choose `-KeepPromptText`.

```powershell
.\runtime\python\python.exe -I -B engine\manage.py support -Prepare
```

A separate `-Upload` operation requires both `-PreparedReport` and
`-TicketFile`. Keep preparation switches separate from uploads. With a
configured upload, `-Verbose` reports the HTTP status. See `TROUBLESHOOTING.md`.

<!-- settings: ps:support-report.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Prepare` | Prepare a report for local review | default mode | switch | operator | `win/engine/support.py:689` |
| `-Issue` | Associate a GitHub issue number | unset | positive integer | operator | `win/engine/support.py:698` |
| `-Log` | Select the log to include | unset | path | operator | `win/engine/support.py:696` |
| `-Profile` | Select a profile for the report | unset | profile | operator | `win/engine/support.py:696` |
| `-BetterBench` | Include BetterBench results | unset | path | operator | `win/engine/support.py:696` |
| `-OutputDirectory` | Write the report here | `./support-report` | folder | operator | `win/engine/support.py:696` |
| `-KeepPromptText` | Keep prompt excerpts. Check for private content before sharing. | off | switch | operator | `win/engine/support.py:694` |
| `-Zip` | Also create an archive | off | switch | operator | `win/engine/support.py:694` |
| `-Force` | Allow replacement of existing output | off | switch | operator | `win/engine/support.py:694` |
| `-Upload` | Use the separate ticketed upload mode when available | off | switch | operator | `win/engine/support.py:689` |
| `-PreparedReport` | Select a prepared report for upload | required for upload | path | operator | `win/engine/support.py:689` |
| `-TicketFile` | Read the upload ticket from this file | required for upload | path | operator | `win/engine/support.py:689` |
| `-ConfirmUpload` | Confirm upload without an interactive prompt | off | switch | operator | `win/engine/support.py:694` |

### `tools\dashboard.ps1` for the browser dashboard

Full includes the browser dashboard. Use `-Observe` with the port of an
existing local server to inspect it, or let the dashboard start an engine.
For Desktop setup in Full, see `docs\DASHBOARD.md`.

<!-- settings: ps:dashboard.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Port` | Dashboard loopback port | 8338 | port | operator | `win/dashboard.ps1:4` |
| `-EnginePort` | Port for the engine launched by the dashboard | 18338 | port | operator | `win/dashboard.ps1:5` |
| `-Observe` | Attach to an existing local server and skip engine startup. | unset | port | operator | `win/dashboard.ps1:6` |
| `-Engine` | Override the engine executable | automatic | path | operator | `win/dashboard.ps1:7` |
| `-Upi` | Override the µPi executable | automatic | path | operator | `win/dashboard.ps1:8` |
| `-ModelDir` | Add folders to model discovery | none | folder list | operator | `win/dashboard.ps1:9` |
| `-NoBrowser` | Leave the browser closed | off | switch | operator | `win/dashboard.ps1:10` |

### `tools\validate-rdna4.ps1` check the package on an RX 9060 or RX 9070 card

Full includes the checks in `docs\VALIDATE-RDNA4.md`. The script records the
card name, VRAM, current use and architecture. An unsupported architecture
stops the run with exit 2. It runs `device_test` and named `r4d_selftest`
cases on one card, one process at a time.

With `-Model` it loads MiniCPM5-2B, sends a chat request and stops with
Ctrl-Break. On a 16 GB card with 32 GB of system RAM, `-Qwen4Model` adds the
same steps for `qwen4-35b-1card-16g`. It writes a redacted `report.md` and
offers an issue link for RX 9060 (gfx1200) or RX 9070 (gfx1201) cards.
Radeon AI PRO cards get a general check. The script downloads and posts
nothing and never forces a process to exit. The 0.4.5 entry point
`tools\validate-gfx1200.ps1` accepts the same arguments.

<!-- settings: ps:validate-rdna4.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Bus` | The PCI bus of the card to check, as Device Manager shows it | only discrete card, required with several | decimal bus | user | `win/rdna4/validate-rdna4.ps1:81` |
| `-Model` | `minicpm5-2b-iq8r.rad` for the model, chat and stop steps | none (skip these steps) | path | user | `win/rdna4/validate-rdna4.ps1:82` |
| `-Qwen4Model` | `qwen4-35b-a3b-iq4r-v4-df2.rad` for the qwen4 steps (`qwen4-35b-1card-16g`) | none (skip these steps) | path | user | `win/rdna4/validate-rdna4.ps1:83` |
| `-Port` | The loopback port the model steps serve on. It must be free | 8000 | TCP port | user | `win/rdna4/validate-rdna4.ps1:84` |
| `-Out` | The folder for `report.md` and every step's log | `user\validation\<date-time>` in the package | folder | user | `win/rdna4/validate-rdna4.ps1:85` |
| `-StepTimeoutMin` | Stop waiting after this many minutes and return exit 4. Leave the process running. | 20 | whole minutes | user | `win/rdna4/validate-rdna4.ps1:86` |
| `-IgnoreOtherProcesses` | Proceed while another `radiance`, `r4d_selftest` or `device_test` process runs. Use only when those processes use other cards. | off | switch | user | `win/rdna4/validate-rdna4.ps1:87` |

## Expert placement on Windows

A mixture-of-experts model selects experts for each token. Brilliance decides
where to keep their weights. A GPU can read an expert from pinned system RAM
over PCIe, then keep it in VRAM for later tokens. Dynamic promotion works even
when the profile forbids streaming from ordinary RAM and disk.

### Which setting should I change?

| Question | Setting | Effect |
|---|---|---|
| How many Windows processes serve the model? | `process-per-card` under `server:` | `auto` checks whether one process can pin the requested memory. One process per card (PPC) can raise that limit. |
| Can experts live outside VRAM? | `placement` under the model | `expert_tiered` allows it. With `all_vram` the routed experts stay on the cards. |
| How much pinned RAM can the model use for weights? | `host-pool-mib` | Sets a total across ranks. A rank is the part of the model running on one GPU. PPC does not enlarge this pool automatically. |
| Where does overflow go? | `weights-disk-tier` and `expert-ram-mib` | Allow or forbid staging from ordinary RAM and reads from the model file. |
| Which experts start in VRAM? | `expert-history`, `expert-profile` and `expert-pin-top` | Supply a ranking or opt in to the expert history preview to learn from previous sessions. History is off by default. Optionally protect hot residents against eviction. |
| Can the resident set change? | `deterministic` | `false` by default. The engine can promote frequently used experts and demote colder ones. `true` keeps the initial placement. |
| Can long prompts use temporary GPU copies? | `prefill-stage` | `auto` allows staging on dynamic plans. `on` also permits it on fixed plans when buffers fit. |

All keys below `process-per-card` in this table belong under the model or
`defaults:`. A model's own value overrides an inherited default.

### Choose an overflow policy

For `placement: expert_tiered`, size `host-pool-mib` first. Both process
layouts support all three policies. The two pool sizes are totals in MiB,
divided among the tensor-parallel ranks.

| Goal | `weights-disk-tier` | `expert-ram-mib` | When the pinned pool fills |
|---|---|---|---|
| Require VRAM or pinned RAM | `false` | `0` | Loading stops if the routed experts do not fit. |
| Stream from ordinary RAM first | `true` | A positive budget | Brilliance loads overflow into ordinary RAM up to the budget and copies selected weights through pinned buffers. Remaining overflow comes from the file. |
| Allow direct file fallback | `true` | `0` | Brilliance reads overflow from the model file as needed. A read can stall generation. |

A positive RAM budget requires the file tier. Even if all initial overflow fits in
RAM, later evictions from the pinned pool can trigger file reads. To rule out
file reads for routed experts, use the first policy. The vision tower, token
embeddings and n-gram tables have their own settings.

### Example from a four-card profile

These lines come from `deepseek41-4card-pearcenator-v2`. The full profile
uses four 32 GiB cards and asks for 78 GiB of available system RAM. Keep the
model, its V2 chat template and the other options when making your own copy.
Copy the referenced `expert-profile` file alongside the YAML or update its path.

```yaml
server:
  process-per-card: true
models:
  deepseek-v4.1-flash:
    tp: 4
    placement: expert_tiered
    host-pool-mib: 32768
    weights-disk-tier: false
    expert-ram-mib: 0
    deterministic: false
    ngram-placement: disk
```

The 32 GiB pool gives each rank 8 GiB. The GPU can read pinned experts over
PCIe and promote eligible ones into VRAM. Disk access for the n-gram table
is independent of expert placement. To compare fixed placement, change only
`deterministic` to `true` in a copy and restart with that copy.

### Verify the plan and the running model

1. From the Brilliance folder, run `& ".\Brilliance Server.cmd" deepseek41-4card-pearcenator-v2 -Advise`
   with the same `-Bus` selection you use to serve. Substitute your profile name
   as needed. The advisor compares layouts without loading weights. It prefers
   feasible plans with fewer file-backed expert bytes, then fewer total unpinned
   expert bytes. It does not change your YAML or measure speed.
2. Start the server normally. Check each rank's `routed experts` line for actual
   VRAM, pinned pool, RAM store and drive usage. A configured pool can be partly
   empty. `drive 0 B` describes the starting placement.
3. Look for `heat engine: ... movable units` or `placement is static`.
   During use, compare `experts.per_rank` in `/stats` before and after several
   requests. Rising `promotions` and `demotions` show moves. A flat count can
   mean the busy experts already fit. Check the shutdown log for `demand reads`.
4. Compare time to first token, decode tokens per second and total request
   time on the same prompts. A faster decode can still lose on short replies.
   See [Memory and where weights live](#memory-and-where-weights-live) for the
   individual settings.

### One-card VRAM fit

When other programs occupy VRAM on a discrete card, an eligible tiered model
first tries fewer parallel requests at the requested context, then one request at a shorter context
down to 16,384 tokens (or the requested length if smaller). Eligible `qwen4exp` and `inkling2` models
can then read a bounded amount of routed expert data from the model file, with a warning that this
can be much slower. Set `weights-disk-tier: false` explicitly to prevent that fallback. If no plan
fits, the load stops. Check the log or `/v1/models` for `max_model_len`. When the plan changes,
the capabilities also report `max_num_seqs` and `vram_fit_notice`. The profile on disk is unchanged.

### Windows memory checks

Look for the bracketed reason in the refusal. Planning and live allocations
share one Windows budget. Zero means the budget has no room left.

| Reason | What to check |
|---|---|
| `proc-cap` or `pin-override` | Reduce pinned pools or hide unused cards. This limit applies to one process. |
| `job-limit` | Reduce total pinned memory across the workers. |
| `host-floor` or `physical-now` | Free RAM. Planning leaves at least 6 GiB available, or 8 GiB for Fleet. A live allocation checks available RAM again. |
| `commit` or `job-object` | Check system commit or the launcher's Windows job limit. If private commit is unavailable, the server cannot verify the limit. |
| `unknown-ram`, `unknown-budget` or `no-devices` | Check Windows memory reporting and GPU visibility. |

Use `.\bin\radiance.exe --machine-report --json` to see RAM floors, staging
space and other reserves in bytes under `budget`. Each `budget.caps` entry
reports visible cards (`visible`), pin capacity (`proc_pin_cap`), remaining
space (`pin_room`) and the limiting check (`limiting`). A `null` reading
means unknown. Desktop uses these estimates for fit hints and model switches.

The planner accounts for pinned staging and media models' host copies before
sizing pools, checkpoints and the KV cache. When a process sees multiple
GPUs, it counts the largest card's staging share once. **Keep memory guards
in place.** Never raise `BRILLIANCE_PIN_LIMIT_GIB` or probe safety limits
without the machine owner's explicit approval. Excessive pinning can cause
paging and hang Windows.

## The YAML profile

Start from a shipped YAML file and save your copy under `user\profiles\`.
Keep any relative paths valid from the copy. Check it with `-Check`, then
use `-WhatIf` to review the launch. Radiance reads one file through `--config`.
Run `.\bin\radiance.exe --help` for the current key list. Supplying model
options as command-line flags prompts Radiance to show the YAML spelling.

| Scope | What belongs there |
|---|---|
| [`server:`](#listening-keys-and-http-limits-under-server) | Listener, keys, HTTP limits, kernels and process layout. Use `log: debug` or `log: trace` for verbose output. |
| [`memory:`](#memory-and-where-weights-live) | Fleet memory policy and shared limits. A model that specifies either `gpu-memory-mib` or `gpu-headroom-mib` replaces the pair inherited from `memory:`. Choose one. |
| [`scheduler:`](#the-files-levels-and-fleet-keys) | Loading, eviction and admission |
| [`cards:`](#cards-tensor-parallel-and-the-link-between-cards) | Eligible card ordinals after the launcher selects physical GPUs |
| `defaults:` | Shared model options. A model overrides a default by naming the same key. |
| [`models:`](#model-files-and-chat-template) | Each entry's name is the model ID clients send. Put the file, context and generation options inside that entry. |

Keep `aliases`, `capabilities`, `pool`, `balance`, `pool-spill`, `cards`,
`metadata`, `request-defaults` and `plugin-options` outside `defaults:`.
For shared plugin options, use the top-level `plugin-options:` mapping.
A model can override individual options. Use `true` for a YAML switch.

Jump to [prefix caching](#prefix-cache-and-state-checkpoints),
[LoRA and control vectors](#lora-adapters-and-control-vectors),
[request limits](#request-limits), [media](#images-video-and-generation)
or [diagnostics](#measurement-calibration-and-debugging-developer).
Longer examples are available online only in the [key reference](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE.md#key-reference),
[multi-model guide](https://github.com/adamczhang/Brilliance/blob/main/docs/MULTIMODEL.md)
and [Brilliance guide](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE-BRILLIANCE.md).

### Mixed KV precision on Muse Glimmer

`swa-kv-bf16` defaults to `false`. In Desktop, select **Advanced → BF16
sliding-window KV** for a Glimmer profile with INT8 KV. Desktop selects
the plugin from the profile and leaves the base cache type unchanged.
For a custom profile with existing plugin options, edit the YAML directly.
For example, a KTQ model can use these settings inside its model entry.

```yaml
    kv-cache-dtype: i8
    plugin-options:
      museglimmer_ktq:
        swa-kv-bf16: true
```

For a native Glimmer model, replace `museglimmer_ktq` with `museglimmer`.
Merge the option into any existing `plugin-options` mapping. Global attention
and the drafter keep INT8 KV. The option requires an INT8 cache. Leave it off
for an all-BF16 profile. Reload the model after changing the setting.

The window covers the same number of tokens. Each token uses more memory,
leaving fewer tokens for global attention at a fixed GPU cache budget.
Checkpoint snapshots also use more pinned host memory.
For memory use, see “Muse Glimmer 1.5 30B KTQuant v2.2 M595” in
`docs\SUPPORT.md` ([Glimmer online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md#muse-glimmer-15-30b-ktquant-v22-m595)).

### The file's levels and fleet keys

`core/fleet/config.cpp` reads these sections. Durations take units such as
`250ms`, `30s`, `30m` or `2h`. Use a top-level name beginning with `x-`
for a YAML anchor. The parser ignores those top-level entries.

<!-- settings: yaml -->

| Key | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `server` | Group listener, authentication, HTTP, log and other process-wide settings. |  | map | user | `core/fleet/config.cpp:128` |
| `log` | Under `server:`, the log level | info | `info` \| `debug` \| `trace` | operator | `core/fleet/config.cpp:483` |
| `cards` | Limit eligible cards globally or for one model. Use the ordinals visible to Radiance after `-Bus` selection. | all | `all` \| `[N, ...]`, 0-63 | operator | `core/fleet/config.cpp:117` |
| `capabilities` | A model's declared capabilities for discovery before loading. | none | mapping | operator | `core/fleet/config.cpp:116` |
| `capabilities-cache` | Optional server file that remembers a loaded model's capabilities for later discovery. | none | path | operator | `core/fleet/config.cpp:493` |
| `metadata` | Operator metadata included in discovery for this model. | none | mapping | operator | `core/fleet/config.cpp:118` |
| `plugin-options` | Set options by plugin name at the top level or inside a model. Individual model values take precedence. | none | `{plugin: {key: value}}` | operator | `core/fleet/config.cpp:118` |
| `request-defaults` | Supply default image and video request fields on a model or virtual ID (`num_inference_steps`, `guidance_scale`, `negative_prompt`, `size`, `loras`, `sampler`, `scheduler`, `shift_terminal`, `rebalance`, `latent_upscale`, `upscale_refine_steps`). Use `recommended_steps` and `recommended_guidance` for the model card. See docs/MULTIMODEL.md. | none | map | operator | `core/fleet/config.cpp:118` |
| `size` | Under `request-defaults:`, the picture or video size | the model's own | `WIDTHxHEIGHT`, as `1024x1024` | operator | `core/fleet/config.cpp:1052` |
| `rebalance` | Under `request-defaults:`, the image rebalance mode | the model's own | true \| false \| `legacy` \| `balanced` \| `detail` \| `subtle` | operator | `core/fleet/config.cpp:1065` |
| `sampler`, `scheduler` | Under `request-defaults:`, select the image sampler and noise schedule by their ComfyUI names. The model must support them. | the model's own | strings | operator | `core/fleet/config.cpp:1061` |
| `loras` | Under `request-defaults:`, choose the adapters to use when a request omits them. Use `[]` for none. | none | list of `{name, weight}` | operator | `core/fleet/config.cpp:1097` |
| `memory` | Apply host and disk budgets, per-card reserves and GPU memory settings across models. |  | map | operator | `core/fleet/config.cpp:128` |
| `host-mib` | Under `memory:`, Fleet's soft host budget for loads and parking. The process pin limit and Fleet's 8 GiB Available floor still apply. | 75% of host RAM, capped by the pin limit | MiB | operator | `core/fleet/config.cpp:762` |
| `disk-tier` | Under `memory:`, the folder for the prefix cache's disk tier and park files | none | folder | operator | `core/fleet/config.cpp:766` |
| `card-headroom-mib` | Under `memory:`, override `gpu-headroom-mib` by card ordinal, for example on a display GPU. For one TP model, the smallest remaining space sets the common KV pool. Under `expert_tiered` other cards can use extra room for resident experts. | none | map, as `{0: 4096}` | operator | `core/fleet/config.cpp:792` |
| `pinned-numa-node` | Under `memory:`, the NUMA node pinned host memory prefers, in place of the node nearest each card. On Windows, no effect. Only the Linux AQL backend places pinned memory by node. | unset (each card's own) | node number, 0-1023 | operator | `core/fleet/config.cpp:770` |
| `pinned-numa-policy` | Under `memory:`, choose how Linux AQL places pinned memory by NUMA node. `prefer` allows spill to other nodes. `bind` reclaims clean page cache locally. Introduced in Radiance 2.12. No effect on Windows. | prefer | `prefer` \| `bind` | operator | `core/fleet/config.cpp:778` |
| `queue-reserve` | Under `memory:`, the hardware queues each card keeps ready for a model coming back. On Windows, no effect. The native HIP backend opens no queues of its own. | 8 | 1-24 | operator | `core/fleet/config.cpp:788` |
| `scheduler` | The fleet scheduler's level |  | map | operator | `core/fleet/config.cpp:128` |
| `load-timeout` | Under `scheduler:`, how long a request waits for its model to load | 120s | duration | operator | `core/fleet/config.cpp:818` |
| `swap-hold` | Under `scheduler:`, while another model waits to load, a busy model that would be evicted is held until it has no active or queued requests, up to this long into the waiter's wait. Then eviction proceeds. Must be below `load-timeout`. A pinned or held model is never a candidate anyway | 0 (off) | duration | operator | `core/fleet/config.cpp:820` |
| `drain-timeout` | Under `scheduler:`, how long a model being evicted may finish its requests | 30s | duration | operator | `core/fleet/config.cpp:819` |
| `keepalive` | Under `scheduler:`, the SSE comment interval while a request waits | 10s | duration | operator | `core/fleet/config.cpp:821` |
| `stuck-exit` | Linux queue watchdog timeout under `scheduler:`. On Windows this setting does not terminate a stalled process. | 60s | duration, 0 disables | operator | `core/fleet/config.cpp:822` |
| `warm-up` | Under `scheduler:`, fill free VRAM, then host RAM, with models at start | true | true \| false | operator | `core/fleet/config.cpp:823` |
| `max-in-flight` | Under `scheduler:` or a model, limit concurrent requests. New arrivals wait and active requests continue. Adjust live with `POST /admin/max-in-flight`. | `max-num-seqs` | 1 to 4096 | operator | `core/fleet/config.cpp:824` |
| `defaults` | Share model options. See [YAML inheritance](#the-yaml-profile) for keys that must stay outside this block. |  | map | operator | `core/fleet/config.cpp:128` |
| `models` | Define models by the IDs clients use in requests. | required | map of name to model keys | user | `core/fleet/config.cpp:128` |
| `aliases` | On a model, more ids for it | none | list of names | user | `core/fleet/config.cpp:116` |
| `pool` | On a model with no model source, a virtual id, its members tried in order, the first resident one answering (`via` names the id asked) | none | list of model names | operator | `core/fleet/config.cpp:116` |
| `balance` | With pool, route to the resident member with the fewest requests in flight. Ties use list order. | false | true \| false | operator | `core/fleet/config.cpp:116` |
| `pool-spill` | On a virtual pool, start routing to another available member when a resident member is holding this many requests. Zero disables spill. | 0 | whole number | operator | `core/fleet/config.cpp:911` |
| `preload` | On a model or defaults, control whether it loads before the listener opens. Auto loads a pinned or sole model. | auto | auto \| true \| false | operator | `core/fleet/config.cpp:117` |
| `priority` | On a model, higher keeps VRAM and takes flex from lower | 0 | whole number | operator | `core/fleet/config.cpp:116` |
| `pin` | Keep the model resident in Fleet. Separate from pinning host RAM or protecting individual experts in VRAM. | false | true \| false | operator | `core/fleet/config.cpp:117` |
| `ttl` | On a model, park after this long without requests | never | duration | operator | `core/fleet/config.cpp:117` |
| `flex` | On a model, set how far its cache and expert allocations may shrink or grow to share space. Use `{kv: {...}, experts: {...}}`. | none | map | operator | `core/fleet/config.cpp:117` |
| `kv` | Under `flex:`, set `min-tokens`, `max-tokens` and `weight` for the KV cache. |  | map | operator | `core/fleet/config.cpp:1210` |
| `min-tokens` | Under `flex: kv:`, the fewest KV tokens |  | whole number | operator | `core/fleet/config.cpp:1216` |
| `max-tokens` | Under `flex: kv:`, the most KV tokens |  | whole number | operator | `core/fleet/config.cpp:1217` |
| `weight` | Under `flex: kv:`, its share when KV is divided |  | number | operator | `core/fleet/config.cpp:1218` |
| `experts` | Under `flex:`, set `min-mib` and `max-mib` for expert weights. |  | map | operator | `core/fleet/config.cpp:1210` |
| `min-mib` | Under `flex: experts:`, the least expert VRAM |  | MiB | operator | `core/fleet/config.cpp:1222` |
| `max-mib` | Under `flex: experts:`, the most expert VRAM |  | MiB | operator | `core/fleet/config.cpp:1223` |
| `park` | Set a model's parking policy with `{vram: ..., ram: ..., restore: ..., weights: ...}`. |  | map | operator | `core/fleet/config.cpp:117` |
| `vram` | Under `park:`, what stays on the card | none | `none` \| `statics` \| MiB | operator | `core/fleet/config.cpp:1256` |
| `ram` | Under `park:`, whether a parked model's weights go to host RAM | allowed | `required` \| `allowed` \| `never` | operator | `core/fleet/config.cpp:1256` |
| `restore` | Under `park:`, how it comes back | auto | `auto` \| `full` \| `live` | operator | `core/fleet/config.cpp:1256` |
| `weights` | Under `park:`, where a parked model's weights wait. `container` leaves those its container can rebuild with no copy, and the restore reads them again at the drive's speed. `ram` copies them to host memory while the host budget has room, and the restore copies them back over the link. New in Radiance 2.12 | container | `container` \| `ram` | operator | `core/fleet/config.cpp:1256` |
| `groups` | Group models by whether they load and park together (`together:`) or must never be resident at once (`exclusive:`). | none | map | operator | `core/fleet/config.cpp:129` |
| `together` | Under a group, models loaded and parked together |  | list of names | operator | `core/fleet/config.cpp:888` |
| `exclusive` | Under a group, models never resident at the same time |  | list of names | operator | `core/fleet/config.cpp:889` |

### Model, files and chat template

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `model` | a model (or `defaults:`) | The .rad container, a checkpoint served as it stands, or a Hugging Face repo id (owner/name), fetched before startup | none (required) | path | user | `core/config.cpp:691` |
| `model-revision` | a model (or `defaults:`) | Select the Hub branch, tag, full commit SHA or `refs/pr/N` used for a repository ID. | main | branch, tag, commit or refs/pr/N | user | `core/config.cpp:698` |
| `weight-sidecar` | a model (or `defaults:`) | A replacing sidecar supplies entries of the same name and logical shape in another encoding (`rad-sidecar` writes one). An extension sidecar (`sidecar.kind` extension) adds entries and metadata and can serve beside a separate drafter. `rad-sidecar MODEL.rad --mmproj GGUF -o FILE` writes a Pixtral extension sidecar for Mistral Medium 3.5. The engine refuses overlapping entry names and conflicting metadata for an extension. Sidecar weights load into pools | none | path | developer | `core/config.cpp:2137` |
| `download-dir` | `server:` | Download cache for repository IDs. Windows checks `BRILLIANCE_HF_CACHE`, then `%XDG_CACHE_HOME%\radiance\hf`, then `%LOCALAPPDATA%\radiance\hf`. | first available location | folder | user | `core/config.cpp:694` |
| `radiance-home` | `server:` | Search plugin homes in order for kernels, architectures and quantizers. The first matching plugin wins. | `RADIANCE_HOME` when it is set, else beside the executable (`share\radiance` in a package, `radiance_home` in a build tree) | folders separated by `;` on Windows (`:` elsewhere) | developer | `core/config.cpp:702` |
| `kernels` | `server:` | Load only the listed libraries. Separate names with commas or `:`. The first matching kernel wins. | `RADIANCE_KERNELS` if set, otherwise every library found | comma-separated list | developer | `core/config.cpp:706` |
| `terms-file` | `server:` | Serve this UTF-8 file at `GET /terms`. Files ending in `.html` or `.htm` use HTML. Others use plain text. Empty or unreadable files stop startup. The built-in template comes from `TERMS-OF-USE.md`. | the built-in template | path | operator | `core/config.cpp:1604` |
| `generation-config` | a model (or `defaults:`) | A generation_config.json whose sampler settings become the default for requests that send none. Without it a <model>.generation.json beside the container is used, then the container's own generation.* metadata, then the built-in defaults | the container's | path | operator | `core/config.cpp:1677` |
| `override-chat-template` | a model (or `defaults:`) | A Jinja chat template file, used in place of the one the container carries | the container's template | path | operator | `core/config.cpp:1683` |
| `override-add-bos` | a model (or `defaults:`) | Choose whether to prepend BOS for `/completion`, `/v1/completions`, infill and `/tokenize`. An existing BOS is preserved without duplication. DeepSeek-V4.1 profiles set this because the tokenizer omits BOS. | the container's rule | true or false | operator | `core/config.cpp:1686` |
| `voice-dir` | a model (or `defaults:`) | Directory with named WAV clips and a `prompt_text` transcript file for speech generation. Windows speech synthesis is unavailable. | none | path | operator | `core/config.cpp:1701` |
| `chat-template-kwargs` | a model (or `defaults:`) | Supply a JSON object or `@FILE` for chat template variables. Later entries override earlier keys. Request `chat_template_kwargs` take priority. A request that sets thinking replaces both `enable_thinking` and `reasoning_effort` here. | none | JSON | operator | `core/config.cpp:1834` |
| `reasoning-format` | a model (or `defaults:`) | Use `auto` for a separate `reasoning_content` block or `none` for inline reasoning in `content`. | auto | a mode | operator | `core/config.cpp:1859` |
| `rope-scaling` | a model (or `defaults:`) | Apply static YaRN with `yarn:FACTOR[:ORIG]` to the container's rotary keys without reconverting. Use `none` to disable it. See `docs/YARN.md`. | none | spec | operator | `core/config.cpp:856` |

### Listening, keys and HTTP limits (under `server:`)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `host` | `server:` | Bind to this address. `0.0.0.0` opens every IPv4 interface. A keyless listener outside loopback logs a warning. | 127.0.0.1 | IP address or host name | user | `core/config.cpp:1573` |
| `port` | `server:` | Listen port | 8000 | whole number | user | `core/config.cpp:1574` |
| `api-key` | `server:` | Require `Authorization: Bearer KEY` or `X-Api-Key: KEY` except for `/health`, `/v1/health`, `/ping` (status only), the dashboard page and `/terms`. Prefer `api-key-env`. Service installation refuses a literal key. | none | text | operator | `core/config.cpp:1575` |
| `api-key-env` | `server:` | Read the key from this variable. Missing or empty values stop startup. The key stays off the command line. | none | name | user | `core/config.cpp:1583` |
| `allow-host` | `server:` | Adds a Host name to the local host check. It never authorizes a socket client to administer the server. | no additional names | host name, repeatable | operator | `core/config.cpp:1587` |
| `operator-key-env` | `server:` | Read an operator key from the named variable for guarded reads and changes such as model loading, parking, unloading, pinning, reloads, cache resets, LoRA, control vectors and sessions. Supply `Authorization: Bearer KEY` or `X-Api-Key: KEY`. Inference remains keyless. An empty or unset variable or a simultaneous API key stops startup. Without either key, management changes are refused even on loopback. | none | name | operator | `core/config.cpp:1596` |
| `trusted-proxy` | `server:` | Trust `X-Forwarded-For` from this network for log attribution only. Repeat for each trusted network. Access rules stay unchanged. | none | network (CIDR) | operator | `core/config.cpp:1626` |
| `http-threads` | `server:` | HTTP workers kept while idle (default one per core, at least 4) | one per core, at least 4 | whole number | operator | `core/config.cpp:1864` |
| `read-timeout` | `server:` | Seconds a client may go silent while sending a request (default 30) | 30 | seconds | operator | `core/config.cpp:1866` |
| `write-timeout` | `server:` | Seconds one write to a client may block (default 600) | 600 | seconds | operator | `core/config.cpp:1868` |
| `keep-alive-timeout` | `server:` | Seconds an idle connection is held open between requests (default 5) | 5 | seconds | operator | `core/config.cpp:1870` |
| `max-body-mib` | `server:` | The largest request body. Images and video arrive base64 inside it (default 512) | 512 | whole number | operator | `core/config.cpp:1872` |
| `retry-after` | `server:` | The Retry-After a 429 carries, in seconds (default 1) | 1 | seconds | operator | `core/config.cpp:1875` |
| `cors-origin` | `server:` | Allow a browser origin such as `http://127.0.0.1:3000`. Supply scheme, host and port without a path or wildcard. Repeat for each origin. A keyless server returns 403 for other origins. API key holders can use any origin. Non-browser clients need no entry. WebSockets at `/v1/realtime` and `/v1/audio/speech/stream` require an API key even for listed origins (Radiance 2.12.1). | none (the server's own pages only) | origin | user | `core/config.cpp:1882` |
| `no-cors` | `server:` | Allow no page on another origin, which is the default. Refused together with `cors-origin` | false | true \| false (a switch) | operator | `core/config.cpp:1877` |
| `strict-api` | `server:` | Refuse a request field the server does not know with a 400 naming it. Off, unknown fields are ignored and named in the `X-Radiance-Ignored-Fields` response header | false (ignored) | true \| false (a switch) | operator | `core/config.cpp:1926` |
| `process-per-card` | `server:` | Let `auto` select one process if it can pin enough memory. Use `true` for one worker per GPU or `false` for one process. A single GPU uses one process. [Limits and overrides](#how-process-per-card-works) | auto | auto \| true \| false | operator | `core/config.cpp:1888` |
| `ppc-pin-limit-gib` | `server:` | Cap the total pinned across PPC workers. Each worker registering a mailbox section counts its own registration. The lowest of this setting, `BRILLIANCE_PPC_PIN_LIMIT_GIB` and the computed job budget wins. Each rank must also fit its own limit. | the job's default | GiB above 0 | operator | `core/config.cpp:1909` |
| `live` | `server:` | Show cards, throughput, draft acceptance and expert placement. Redirected output uses one searchable `key=value` line. | false | true \| false (a switch) | user | `core/config.cpp:2113` |

**If the port is busy**, stop the other listener or change `port`. Radiance
binds the host and port exclusively and exits 1 before serving if the port is
already in use. A normal restart can reuse the port immediately. If Windows
denies access, check `netsh int ipv4 show excludedportrange protocol=tcp`
for reserved ports. The Linux build uses `SO_REUSEADDR` without `SO_REUSEPORT`
and also prevents a second listener. The Windows checks cover Windows only.

### How process per card works

A Windows process gets a smaller pin budget when it can access several
GPUs. In process-per-card mode (PPC), each worker sees one GPU. Rank 0
serves HTTP and the supervisor stays outside HIP. Each worker must fit its
own pin budget. All workers together must fit the job's pin, RAM and commit
limits. Both layouts support expert streaming.

- Leave `process-per-card: auto` under `server:` for automatic selection.
  A close decision may require a planning pass without loading weights.
  If exact pin requirements exceed the single-process limit, an eligible
  launch can switch to PPC before pinning. `BRILLIANCE_PPC_PLANS` controls
  reuse of saved estimates.
- Use `-Ppc` to request PPC for one launch. To require one process, set
  `process-per-card: false` in a copy of the profile. The launcher clears
  inherited `BRILLIANCE_PPC`. When starting Radiance directly, `BRILLIANCE_PPC=1`
  requests PPC and `BRILLIANCE_PPC=0` selects one process.
- Check `engine.process_per_card` in `/server_info` or the startup log to
  confirm the layout. PPC supports up to eight GPUs. With multiple models,
  give each a card list matching its tensor-parallel size or split it across
  all cards. The models must share a card. Forced PPC rejects `p2p: on` and
  LoRA adapters on image, video or audio generators. See “One process a card (process-per-card)”
  in `docs\SUPPORT.md` ([limits online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md#one-process-a-card-process-per-card)).

### Cards, tensor parallel and the link between cards

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `tp` | a model (or `defaults:`) | tensor-parallel ranks | 1 | whole number | user | `core/config.cpp:711` |
| `expert-split` | a model (or `defaults:`) | For `deepseek41` and `glm5next`, assign a count of routed experts per layer to each rank. Supply even counts in rank order that add up to the layer total. This sets the split across GPUs. Promotion changes residency within each rank. Replaces `RADIANCE_EXPERT_SPLIT`. | the even split | comma-separated counts | developer | `core/config.cpp:2124` |
| `per-card-budget` | a model (or `defaults:`) | For an uneven `expert-split` across GPUs of different sizes, `on` lets larger GPUs keep more weights resident. `off` uses the smallest GPU budget for all ranks. This works in either process layout and has no effect on equal cards. | off | `on` \| `off` | developer | `core/config.cpp:2130` |
| `tp-wire` | a model (or `defaults:`) | Choose the cross-rank all-reduce format. `exact` preserves precision. Lossy `wht6` uses rotated 6-bit data at two ranks and tiered INT8 at three or four. It is unavailable at eight ranks and can change results. | exact | a mode | operator | `core/config.cpp:712` |
| `tp-wire-min-kb` | a model (or `defaults:`) | Smallest all-reduce, in KiB, the lossy wire is used for | 128 | whole number | operator | `core/config.cpp:716` |
| `tp-attn-split` | a model (or `defaults:`) | Split prefill attention by heads or rows. With `rows`, each rank computes all heads for its rows. Full-width projections can run faster and results may differ from `heads`. | heads | heads \| rows | operator | `core/config.cpp:740` |
| `weight-prefetch` | a model (or `defaults:`) | Read a matrix multiplication's weights into cache while the preceding collective runs. This does not set expert residency. Shipped multi-GPU profiles commonly disable it because Windows also uses pinned host memory for transfers between GPUs. | on | on \| off | operator | `core/config.cpp:751` |
| `p2p` | a model (or `defaults:`) | Choose the transfer path between cards. `auto` asks the driver, `on` requires peer access and `off` uses pinned system RAM. | auto | a mode | operator | `core/config.cpp:755` |
| `link-probe` | a model (or `defaults:`) | At startup the engine measures a 32 MiB copy each way between pinned RAM and each GPU, one card at a time (about 20–40 ms per card). The `link: rank` lines give measured bandwidth. The slower direction determines the rate. A rate below half the fastest warns about possible bottlenecks. With one process per card the workers take turns and share the results. TP4 can reuse them for large reductions. Turning this off skips the engine measurement and its report. The reduction library can still measure links independently under `auto`. | on | on \| off | operator | `core/config.cpp:832` |
| `shard-trunk` | a model (or `defaults:`) | Split a replicated shared expert across ranks. `auto` weighs memory savings against extra collectives. Force splitting with `on` or replication with `off`. Disabled while drafting. Introduced in Radiance 2.6. | auto | auto \| on \| off | operator | `core/config.cpp:718` |
| `shard-attn` | a model (or `defaults:`) | Split attention heads across ranks. `auto` weighs memory savings against extra collectives. Force splitting with `on` or replication with `off`. Disabled while drafting. Introduced in Radiance 2.6. | auto | auto \| on \| off | operator | `core/config.cpp:729` |

### Memory and where weights live

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `adaptive-vram-mib` | a model (or `defaults:`) | Reserve up to this many MiB for movable experts. Windows can reclaim the space under desktop memory pressure. Requires one discrete GPU, one model, `expert_tiered`, HIP virtual memory and host copies of the experts. The initial KV budget may shrink. | 0 (off) | integer 0 to 4096 | operator | `core/config.cpp:870` |
| `gpu-memory-mib` | `memory:` or a model | Set the VRAM to claim per GPU. Leave `gpu-headroom-mib` unset when using this limit. | 0 (use `gpu-headroom-mib`) | whole number | user | `core/config.cpp:874` |
| `gpu-headroom-mib` | `memory:` or a model | Reserve free VRAM per GPU. Omit `gpu-memory-mib`. Other programs can consume the reserve after startup reads it. If a card runs short, Windows startup reports which programs hold VRAM. | 96 | whole number | user | `core/config.cpp:878` |
| `host-headroom-mib` | `memory:` or a model | Leave this much system RAM available. Windows also enforces a minimum of 6 GiB at admission. A smaller value cannot lower that floor. | 4096 | whole number | operator | `core/config.cpp:934` |
| `host-pool-mib` | a model (or `defaults:`) | Total pinned weight pool in MiB across the model's ranks. Each rank gets an equal share. The GPU can read pooled experts directly over PCIe. Staging buffers and other pinned allocations also consume the Windows pin budget. | 0 (no host pool) | whole number | operator | `core/config.cpp:926` |
| `kv-cache-dtype` | a model (or `defaults:`) | `i8` stores K and V as int8 with one scale each per token and head. `i6r` and `i4r` use rotated 6- and 4-bit codes where the architecture plugin supports them, using about three quarters and half the bytes of `i8`, respectively. `fp8` (E4M3) serves GLM-5.3's latent cache and DeepSeek-V4.1's compressed latent and index keys | bf16 | bf16 \| i8 \| i6r \| i4r \| fp8 | user | `core/config.cpp:881` |
| `state-cache-dtype` | a model (or `defaults:`) | Set recurrent state cache precision for qwen35 delta nets. The lossy `f16` format halves the state pool, checkpoint size and traffic. | f32 | f32 \| f16 | operator | `core/config.cpp:889` |
| `kv-streaming` | a model (or `defaults:`) | Stream sparse attention keys and values through a GPU buffer. Independent of routed expert streaming. `kv-resident` is the older name. | off | on, off or a token count | operator | `core/config.cpp:894` |
| `lora-merge` | a model (or `defaults:`) | Combine LoRA weights before image and video generation. Auto only merges when slots would truncate | off | on, off or auto | operator | `core/config.cpp:1123` |
| `aligner` | a model (or `defaults:`) | Speech alignment model for timestamp requests | none | model name | operator | `core/config.cpp:1706` |
| `keep-token` | a model (or `defaults:`) | Preserve a control token in chat responses | none | token | operator | `core/config.cpp:1851` |
| `kv-host-tokens` | a model (or `defaults:`) | With `kv-resident`, the tokens every sequence together keeps in the streamed group's host copy. At least `max-model-len` plus one step. A full copy evicts the prefix cache, then preempts | 0 (`max-num-seqs` x `max-model-len`) | whole number | operator | `core/config.cpp:919` |
| `placement` | a model (or `defaults:`) | `auto` chooses `all_vram` if the weights fit, otherwise `expert_tiered` for routed experts or `layer_offload` for whole layers. Embeddings, n-gram tables and media encoders have separate controls. [Choose an overflow policy](#choose-an-overflow-policy) | auto | all_vram \| layer_offload \| expert_tiered \| auto | operator | `core/config.cpp:1162` |
| `embedding-placement` | a model (or `defaults:`) | Store token embeddings on the GPU or in pinned RAM outside `host-pool-mib`. With `ram`, the GPU reads embeddings over the link. The default keeps them on the GPU when the output head reads this table or host memory is insufficient. | ram | ram \| vram | operator | `core/config.cpp:938` |
| `vision-tower-placement` | a model (or `defaults:`) | Keep encoder weights on the GPU with `vram` or pin them in host memory outside `host-pool-mib` with `ram`. Matching towers share one host copy per process. On Windows, `disk` reads and temporarily pins the BF16 vision tower for each encoder pass. It requires one Qwen4 MoE model on one discrete GPU, `expert_tiered`, media enabled and a local fixed-drive `.rad` file. | vram | vram \| ram \| disk | operator | `core/config.cpp:945` |
| `ngram-placement` | a model (or `defaults:`) | Place lookup tables separately from routed experts. `vram` replicates the table on every GPU, `ram` loads a host copy, and `disk` reads rows from the container. `auto` tries them in that order, allowing RAM only with enough headroom. On Windows, where the host can read the file directly, auto skips RAM for tables larger than one quarter of physical memory. Cold reads can delay the first prompt. On systems with tmpfs, `ram=DIR` shares the host copy through a file. | auto | auto \| vram \| ram \| disk | operator | `core/config.cpp:964` |
| `ngram-warm` | a model (or `defaults:`) | Read an n-gram table on the disk tier once at load into the OS file cache (Windows, where the gather reads the container's mapping). The cache remains reclaimable. Startup skips warming and logs why unless available memory covers the table plus the larger of 6 GiB and the configured host headroom. | false | true \| false (a switch) | operator | `core/config.cpp:984` |
| `weights-disk-tier` | a model (or `defaults:`) | Permit weights outside VRAM and the pinned pool to use the file tier. `expert-ram-mib` can keep overflow experts in ordinary RAM. Explicit `false` also prevents automatic expert file fallback on eligible single-GPU loads. | false | true \| false (a switch) | operator | `core/config.cpp:991` |
| `weights-file-relayout` | a model (or `defaults:`) | Allow the file tier to serve whole, unsharded experts whose stored layout must be converted for the kernel. Each file read repeats that conversion. A positive `expert-ram-mib` enables this option automatically. | false | true \| false (a switch) | operator | `core/config.cpp:997` |
| `expert-ram-mib` | a model (or `defaults:`) | Total ordinary RAM in MiB for overflow experts, divided among ranks. Positive values require `weights-disk-tier: true`. Selected weights pass through pinned buffers. Explicit `0` skips the store. If omitted during automatic single-GPU fallback, Brilliance tries to hold all initial overflow in RAM while preserving host headroom. | 0 | whole number | operator | `core/config.cpp:1002` |
| `expert-history` | a model (or `defaults:`) | **Preview.** Set to `on` to use local decode counts to place experts in VRAM on the next load. Applies to dynamic GPU expert offload. Fixed placement, explicit expert profiles, protected rankings and manual statistics bypass it. With `off`, the engine leaves saved history untouched and live promotion remains available. See “What the engine remembers” in `docs\SUPPORT.md` ([expert history online](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md#what-the-engine-remembers)). | off | on \| off | operator | `core/config.cpp:2110` |
| `expert-profile` | a model (or `defaults:`) | Seed placement from decode routing counts in a `radiance-expert-stats` JSON file. The busiest experts get priority for VRAM. Relative paths start in the YAML file's directory. The profile influences initial placement even with promotion disabled. | none | file | operator | `core/config.cpp:2141` |
| `expert-pin-top` | a model (or `defaults:`) | Protect hot experts already in VRAM against demotion. The fraction sets a cutoff by profile share. `0.1` targets the hottest 10%. Experts without a VRAM slot stay where placed. This option allocates no pinned system RAM. | 0 (off) | number | operator | `core/config.cpp:2147` |
| `draft-expert-placement` | a model (or `defaults:`) | `auto` lets the placement strategy handle draft experts. `host` sets aside pinned pool space for them and the GPU reads them in place. `vram` reserves GPU space for them before placing the main model's profiled experts. | auto | auto \| vram \| host | operator | `core/config.cpp:2153` |
| `deterministic` | a model (or `defaults:`) | `false` lets the engine move eligible experts as demand changes. `true` fixes their placement and disables borrowing of idle GPU memory for experts. Temporary prefill copies can still run. Scheduling and numerical results can also change. Fixed placement does not guarantee identical replies across batches. | false | true \| false (a switch) | operator | `core/config.cpp:1207` |
| `prefill-stage` | a model (or `defaults:`) | When staging is enabled, `auto` stages pooled experts for large prompt chunks on eligible dynamic plans. `on` also allows it with fixed placement if the buffers fit. Staging can reduce room for resident experts. The temporary copies do not count as promotions. | auto | auto \| on | operator | `core/config.cpp:1213` |
| `prefill-staging` | a model (or `defaults:`) | Allow `prefill-stage` to copy pooled experts into VRAM before prefill matrix multiplies. `off` reads them in place over the link. | on | on \| off | operator | `core/config.cpp:746` |
| `place-shadow-slots` | a model (or `defaults:`) | Maximum spare GPU slots per class of compatible experts. Zero selects the default of 32. A smaller reserve can leave more experts resident but delay swaps. | 0 (32) | 0 to 32 | operator | `core/config.cpp:1227` |
| `place-turnover-floor` | a model (or `defaults:`) | Keep free slots per class for swaps when lending idle memory. Available capacity caps the reserve. `-1` selects the default of 32. | -1 (32) | -1 to 1048576 | operator | `core/config.cpp:1231` |
| `copyless-residents` | a model (or `defaults:`) | Keep a pinned host copy of every movable expert so the engine can discard its GPU copy on demotion. The host pool must hold the full expert set. Check the pin budget before enabling. | false (the overflow pool) | true \| false (a switch) | operator | `core/config.cpp:1237` |
| `host-pool-noncoherent` | a model (or `defaults:`) | On Windows with native HIP, allow faster direct reads from an eligible fixed expert pool. Requires `deterministic: true`, no expert RAM store or file-backed weights, and `copyless-residents: false`. Dynamic pools and buffers the GPU writes stay coherent. Check `host pool:` in the log. `off` keeps the entire pool coherent. | on | on \| off | operator | `core/config.cpp:1242` |

### Context, batching and scheduling

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `max-model-len` | a model (or `defaults:`) | Context bound. 0 takes the model's training context | 0 (the model's training context) | whole number | user | `core/config.cpp:854` |
| `max-num-seqs` | a model (or `defaults:`) | The largest number of sequences one step may carry | 256 | whole number | user | `core/config.cpp:852` |
| `max-num-batched-tokens` | a model (or `defaults:`) | The largest token count one step may carry | 2048 | whole number | operator | `core/config.cpp:767` |
| `long-prefill-token-threshold` | a model (or `defaults:`) | Cap a long prefill's chunk at N tokens while other requests exist (an adaptive floor — the budget over the eligible requests). 0 is off | 0 | whole number | operator | `core/config.cpp:828` |
| `busy-prefill-chunk` | a model (or `defaults:`) | A prefill chunk's share of a step that has other work — auto (default) leaves decode rows and new requests their room, off takes the whole step, N holds the chunk to N tokens | auto | a mode | operator | `core/config.cpp:769` |
| `prefill-interleave` | a model (or `defaults:`) | decode-only steps after each prefill chunk while other sequences decode, at most 64. Auto fits them in a quarter of the chunk step's time, auto:SHARE in SHARE of it (0-4]. 0 lets every step carry a chunk. Served default auto:0.25 (0 under deterministic, KL mode, generators) | auto:0.25 | whole number | operator | `core/config.cpp:782` |
| `mixed-step-target-ms` | a model (or `defaults:`) | Soft duration target in milliseconds for a mixed prefill/decode step. The scheduler learns an aggregate prefill cap from completed mixed steps. 0 (default) is off | 0 | whole number | operator | `core/config.cpp:794` |
| `chunk-slices` | a model (or `defaults:`) | Slice one prefill chunk into m layer-sliced sub-steps with the decode rows between them — off (default), auto, or m (1-8). Only a model whose plugin can run a layer range is sliced | off | off \| auto \| 1-8 | operator | `core/config.cpp:799` |
| `chunk-slice-target-ms` | a model (or `defaults:`) | With chunk-slices auto, the duration a sub-step targets, in milliseconds | 150 | whole number | operator | `core/config.cpp:820` |
| `chunk-slice-cost-pct` | a model (or `defaults:`) | With chunk-slices auto, the share of a chunk step's time the decode wait between two slices may pay, in percent. 0 turns slicing off | 10 | whole number | operator | `core/config.cpp:824` |
| `prefill-room-gate` | a model (or `defaults:`) | On — a fresh prefill starts only when its whole prompt plus one decode position fits beside every runner. Off (the default) admits a prompt when its first chunk fits | off | a mode | operator | `core/config.cpp:838` |
| `preempt-wait-ms` | a model (or `defaults:`) | How long a preempted prefill may wait for the whole- recompute gate before reclaiming cache blocks and preempting the lowest-priority running request. 0 (default 5000) falls back on the next step | 5000 | whole number | operator | `core/config.cpp:843` |
| `prefill-span` | a model (or `defaults:`) | Checkpoint intervals one step may carry of a prefill alone in its step, from the prompt's second interval on (default 1). Needs max-num-batched-tokens of N intervals. Prompts prefilling side by side with nothing decoding take such steps one at a time, the fewest tokens left first. Every other step is planned at the budget less the extra intervals, and the checkpoints inside a span are not written | 1 | whole number | operator | `core/config.cpp:1252` |
| `prefill-span-pass` | a model (or `defaults:`) | Choose how a routed MoE block processes a span longer than one interval. `piece` makes a pass per interval. `step` uses one serial pass where supported (Flash-Next on one or two ranks). Each expert is read once for all rows. Extra expert rows enlarge the arena and can change ties. | step | piece \| step | operator | `core/config.cpp:1261` |
| `prefill-span-first` | a model (or `defaults:`) | Allow a lone prefill to span from its first token. The first interval uses QSA selection with the same keys as the dense pass below the exactness bound, summed in a different order. | on | off \| on | operator | `core/config.cpp:1285` |
| `prefill-span-min` | a model (or `defaults:`) | The shortest prompt, in tokens, a prefill spans for — auto (default) is 8 intervals where routed experts are read from host memory and 0 elsewhere. 0 spans every lone prefill | auto | whole number | operator | `core/config.cpp:1291` |
| `prefill-tail-snapshot` | a model (or `defaults:`) | On (default), a prompt's last chunk ends where the next turn's linear-state snapshot goes (prefix resume nearest), leaving its last tokens a step of their own (a lone spanned prefill on a model that snapshots inside a step takes it inside the chunk, no step more). Off — the last chunk runs to the prompt's end, one step fewer, and a next turn resumes up to an interval earlier | on | a mode | operator | `core/config.cpp:1270` |
| `prefill-tail-64` | a model (or `defaults:`) | Leave 64 to 79 trailing tokens after a linear checkpoint on 16-token nearest-resume grids, so an edited short suffix resumes from the checkpoint. May add one prefill step. New in Radiance 2.12 | off | true or false | operator | `core/config.cpp:1279` |
| `sched-max-wait-ms` | a model (or `defaults:`) | Admission puts throughput first. A request waiting this long goes ahead of every request of its priority | 120000 | milliseconds | operator | `core/config.cpp:848` |

### Prefix cache and state checkpoints

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `prefix-cache-mib` | a model (or `defaults:`) | Cache up to N MiB of completed conversations' KV in pinned RAM. This frees VRAM for experts and avoids repeat prefill when a conversation returns. Evict the least recently used entries first. Zero disables caching. Also disabled while a KV group streams (`kv-resident`). Shares the pin budget with `host-pool-mib`. | 0 (off) | whole number | operator | `core/config.cpp:1021` |
| `tier-restore` | a model (or `defaults:`) | With `sync`, the step using a conversation restored from `prefix-cache-mib` waits for the copy. With `async` (upstream #863), resident requests keep decoding. The returning request joins the first step after all GPUs finish copying. This excludes prefill handoffs (`handoff-pool-mib` and `handoff-p2p-mib`). Windows performance is unmeasured. | sync | sync \| async | operator | `core/config.cpp:1028` |
| `prefix-cache-ttl` | a model (or `defaults:`) | Seconds a cached conversation no request uses is kept, in VRAM or host memory (default 3600). 0 keeps it until the memory is wanted | 3600 | seconds | operator | `core/config.cpp:1035` |
| `prefix-cache-ttl-stop` | a model (or `defaults:`) | When the final cached conversation expires, drain the idle model, save its cache and unload it. Earlier expirations discard individual conversations as usual. The next request reloads the model. Requires `prefix-cache-save` and a positive `prefix-cache-ttl`. | false | true or false | operator | `core/config.cpp:1040` |
| `no-prefix-cache` | a model (or `defaults:`) | Disable prefix caching | false (prefix caching on) | true \| false (a switch) | operator | `core/config.cpp:1343` |
| `prefix-resume` | a model (or `defaults:`) | Resume at a cold prefill chunk boundary with `exact` for bit-identical results on an idle server. With `nearest`, use the deepest snapshot to save up to one chunk of prefill. | exact | a mode | operator | `core/config.cpp:1352` |
| `reply-snapshot` | a model (or `defaults:`) | Save the sliding window at the last block boundary of a reply so the next turn can reuse it. Requires one GPU, `prefix-resume: nearest`, prefix caching and snapshot slots. Unsupported models log a warning and skip it. | off | off \| on | operator | `core/config.cpp:1359` |
| `checkpoint-interval` | a model (or `defaults:`) | linear-attention state checkpoint interval, in tokens | 2048 | whole number | operator | `core/config.cpp:1250` |
| `checkpoint-slots` | a model (or `defaults:`) | Limit linear-state or sliding-window snapshots in pinned host memory. `auto` allows the snapshots retained by `checkpoint-policy` for a full-length session plus one, per sequence, within one eighth of host RAM. A number fixes the total. Zero disables snapshots. | auto | whole number | operator | `core/config.cpp:1298` |
| `checkpoint-staging-slots` | a model (or `defaults:`) | Pinned staging ring depth for disk checkpoints. A larger ring holds more pending snapshots and uses more pinned memory. | 2 | 2 to 32 | operator | `core/config.cpp:1338` |
| `checkpoint-policy` | a model (or `defaults:`) | Which snapshots a session retains — geometric-backoff (default), tip-only, keep-all | geometric-backoff | name | operator | `core/config.cpp:1365` |
| `prefix-cache-save` | a model (or `defaults:`) | On a clean stop or unload, write the host cache and checkpoint slots to FILE. Startup restores and removes the file if model, build and KV layout match. No writes during serving. Requires `prefix-cache-mib`. With PPC, additional ranks write FILE.rank1 and so on. The file is owner-only. Restore rejects a file others can write. Introduced in Radiance 2.6. | off | file | operator | `core/config.cpp:1048` |
| `checkpoint-dtype` | a model (or `defaults:`) | Choose snapshot precision for f32 recurrent state. `bf16` and `f16` roughly halve slot size and double capacity. Resume rounds the state once. Live state remains f32. Introduced in Radiance 2.6. | f32 | f32 \| bf16 \| f16 | operator | `core/config.cpp:1312` |
| `checkpoint-dir` | a model (or `defaults:`) | Store checkpoints in a sparse `radiance-ckpt-<pid>-<n>.bin` file in this folder. Only the staging ring (two slots by default) stays pinned. Startup removes stale files without racing other engines, including when paths have different spellings. Windows uses an owner-only file and `FILE_FLAG_NO_BUFFERING`. Introduced in Radiance 2.6. | unset (pinned host memory) | folder | operator | `core/config.cpp:1327` |
| `checkpoint-io` | a model (or `defaults:`) | With `checkpoint-dir`, direct (default) reads and writes the file unbuffered. Buffered goes through the operating system's file cache | direct | direct \| buffered | operator | `core/config.cpp:1334` |
| `prefill-model` | a model (or `defaults:`) | For disaggregated prefill, this model's prompts are computed by the model NAME (the same container on other cards) and generated from here, so a long prompt never holds up the sequences decoding. Needs `prefix-cache-mib` on both and `handoff-pool-mib` on the prefill model. New in Radiance 2.6 | unset | a model name in the fleet | operator | `core/config.cpp:1055` |
| `handoff-pool-mib` | a model (or `defaults:`) | For disaggregated prefill, on the prefill model, MiB of pinned host memory for computed prompts on their way to the model that generates from them. 0 is off pinned host memory, from the same budget as `host-pool-mib`. | 0 (off) | MiB | operator | `core/config.cpp:1062` |
| `handoff-p2p-mib` | a model (or `defaults:`) | For disaggregated prefill, on the decode model, MiB a decode card of VRAM staging for a direct card-to-card handoff of the computed KV. 0 is off. On Windows, the cards here have no peer access, so the arena does not open and the handoff uses the pinned host parcels (`handoff-pool-mib`). | 0 (off) | MiB | operator | `core/config.cpp:1067` |
| `handoff-min-tokens` | a model (or `defaults:`) | For disaggregated prefill, the shortest prefix handed over. A shorter prompt is computed where it is generated | 1024 | tokens | operator | `core/config.cpp:1072` |
| `handoff-mixed-quant` | a model (or `defaults:`) | For disaggregated prefill, let `prefill-model` be a different container of the same architecture, vocabulary and KV/state layout (another quantization) | false | true \| false (a switch) | operator | `core/config.cpp:1077` |

### Speculative decoding (drafting)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `num-speculative-tokens` | a model (or `defaults:`) | Choose the speculation window. Zero disables speculation. With `auto`, the plugin chooses the drafter's operating point. A container without a draft head gets zero. | auto (the drafter's own operating point) | whole number | user | `core/config.cpp:1370` |
| `spec-ngram` | a model (or `defaults:`) | Propose up to K tokens by looking up the last n tokens earlier in the sequence. Sets the window to K and skips loading any draft head. The verifier uses a proposal only when its record predicts a saving at the measured or fixed step cost (`spec-ngram-cost`). Zero disables lookup. | 0 | 0 to 64 | operator | `core/config.cpp:1375` |
| `spec-ngram-min` | a model (or `defaults:`) | Shortest pattern prompt lookup matches (default 2) | 2 | whole number | operator | `core/config.cpp:1383` |
| `spec-ngram-max` | a model (or `defaults:`) | Longest pattern prompt lookup matches, tried first (default 4, at most 15) | 4, at most 15 | whole number | operator | `core/config.cpp:1385` |
| `spec-ngram-cost` | a model (or `defaults:`) | Cost of each prompt-lookup draft row as a percentage of a plain step. The scheduler uses it to decide when to verify a proposal. `0` measures online or uses 6% in deterministic mode. | 0 | 0 to 400 | operator | `core/config.cpp:1387` |
| `draft-window` | a model (or `defaults:`) | Choose how many drafts each sequence carries. `fixed` uses `num-speculative-tokens` every step. `adaptive` uses that number as a ceiling and adjusts to acceptance and measured step cost. | fixed | fixed \| adaptive | operator | `core/config.cpp:1395` |
| `draft-short-from` | a model (or `defaults:`) | A block drafter that also serves a shorter block runs it from N decoding sequences on (0 never) — the long block pays at one sequence, the short one at many. Auto (the default) — never for a chain, from 2 for a tree drafter | auto | whole number | operator | `core/config.cpp:1403` |
| `draft-coupling` | a model (or `defaults:`) | Couple the target sample to the proposal from a linear MTP or DFlash2 shortlist. This can increase acceptance on sampled requests. The output distribution stays the same, though a fixed seed can produce different tokens. | off | off \| on | operator | `core/config.cpp:1465` |
| `draft-verify` | a model (or `defaults:`) | Choose how to verify a coupled chain. `token` (alias `rowwise`) uses maximal coupling per row. `block` decides the entire chain (Block Verification, arXiv 2403.10444). `traversal` decides a root-to-leaf path bottom up (Traversal Verification, arXiv 2505.12398). Both alternatives enable draft coupling and can accept more drafts per step. All three preserve the output distribution. | token | token \| block \| traversal | operator | `core/config.cpp:1472` |
| `draft-depth` | a model (or `defaults:`) | With `adaptive`, a serial chain stops when the product of its head probabilities falls below `draft-depth-stop`. Verification uses the resulting 1 to `draft-depth-max` proposals. Only draft probabilities affect the rule, preserving the output law. Requires `draft-window: fixed` and enables coupling and traversal. Explicit coupling off is refused. An explicit token or block verification mode wins. | fixed | fixed \| adaptive | operator | `core/config.cpp:1482` |
| `draft-depth-lawless` | a model (or `defaults:`) | Cap drafts verified per row of a coupled block drafter when the row has no draft law. | 0 (off) | 0 to 16 | operator | `core/config.cpp:1505` |
| `draft-depth0` | a model (or `defaults:`) | Under `draft-window: adaptive` the window may also choose depth 0 (no query pass and no verify row) where the measured plain step emits more tokens a millisecond. Same output | off | off \| on | operator | `core/config.cpp:1416` |
| `draft-probe` | a model (or `defaults:`) | With `draft-depth0: on`, a step at the drafting depth every N cycles at depth 0 keeps its estimate measured | 16 | 2-4096 | operator | `core/config.cpp:1423` |
| `draft-probe-backoff` | a model (or `defaults:`) | With `draft-depth0: on`, each probe that leaves depth 0 in place doubles the probe interval, up to N doublings. A move starts it over | 0 | 0-8 | operator | `core/config.cpp:1427` |
| `draft-hybrid` | a model (or `defaults:`) | Alongside a chain draft head, verify a prompt lookup proposal when it matches at least `draft-hybrid-match` previous tokens. Output stays the same. | on | off \| on | operator | `core/config.cpp:1431` |
| `draft-hybrid-match` | a model (or `defaults:`) | The lookup match `draft-hybrid` needs, in tokens | 8 | 1-256 | operator | `core/config.cpp:1438` |
| `draft-hybrid-max` | a model (or `defaults:`) | With `draft-hybrid: on`, a prompt-lookup copy proposes up to N drafts and the verify window widens to N rows past the head's depth. The head (a DFlash2 block drafter) keeps its own block. Needs `draft-window: fixed` and a chain (no tree, no `draft-depth: adaptive`, no `draft-suffix`). The start refuses otherwise, and refuses a plugin that sizes its drafter from the window. A window past 8 rows also turns off the fused GDN conv fold on every step | 0 (the head's depth) | 0-15 | developer | `core/config.cpp:1441` |
| `draft-max-lanes` | a model (or `defaults:`) | A block drafter drafts only while at most K sequences decode. Above K the plain target step runs for all of them (counted in `radiance:draft_gated_steps_total`). 0 never gates | 0 | whole number | operator | `core/config.cpp:1409` |
| `draft-min-accept` | a model (or `defaults:`) | A block drafter stops drafting for a sequence whose smoothed tokens per verify step falls below X, and resumes above X + 0.4. Measure X for the model and load | off | a number above 1 | operator | `core/config.cpp:1453` |
| `dspark-walk` | a model (or `defaults:`) | Let DeepSeek-V4.1's DSpark drafter search its Markov tables over the whole vocabulary. The default reranks the head's top candidates. Both produce the same output. See the DeepSeek 1214 V2 profile. | off | off \| on | developer | `core/config.cpp:1447` |
| `checkpoint-draft-window` | a model (or `defaults:`) | Keep a block drafter's own sliding-window KV in the checkpoint slots of a model with linear state, so a prefix hit restores it. One drafter window more pinned host memory per slot and needs the prefix cache | off | flag | operator | `core/config.cpp:1345` |
| `draft-depth-max` | a model (or `defaults:`) | For draft-depth adaptive, the deepest chain (default 0 = num-speculative-tokens) | 0 (= num-speculative-tokens) | whole number | operator | `core/config.cpp:1492` |
| `draft-depth-min` | a model (or `defaults:`) | For draft-depth adaptive, rounds that always run (default 1) | 1 | whole number | operator | `core/config.cpp:1494` |
| `draft-depth-stop` | a model (or `defaults:`) | For draft-depth adaptive, the chain goes on while its confidence is at least P (default 0.85) | 0.85 | probability (0, 1] | operator | `core/config.cpp:1496` |
| `draft-depth-lag` | a model (or `defaults:`) | For draft-depth adaptive, rounds the decision trails the chain, 0 or 1 (default 1 — the host decides while the next round runs) | 1 | whole number | operator | `core/config.cpp:1499` |
| `draft-depth-stat` | a model (or `defaults:`) | For draft-depth adaptive, top (default, each round's largest probability) \| path (the probability of the token it drew) | top | `top` or `path` | operator | `core/config.cpp:1502` |
| `draft-depth-load` | a model (or `defaults:`) | Use adaptive depth across multiple sequences. At each round, draft only rows whose expected acceptance covers verification, kernel tiles and draft cost at measured throughput. Below `draft-depth-load-from` the normal stopping rule applies. The output distribution stays the same. | off | off \| on | operator | `core/config.cpp:1509` |
| `draft-depth-load-from` | a model (or `defaults:`) | For draft-depth-load, the fewest drafting sequences of a step the load-aware rule decides (default 5) | 5 | whole number | operator | `core/config.cpp:1517` |
| `draft-depth-load-min` | a model (or `defaults:`) | For draft-depth-load, rounds a load-aware step always runs (default 2) | 2 | whole number | operator | `core/config.cpp:1526` |
| `draft-depth-explore` | a model (or `defaults:`) | For draft-depth-load, every Nth load-aware step of fewer than five drafting sequences verifies the whole chain, so the acceptance bins the rule never reaches are learnt (0 = never). Same output law | 20 | whole number | operator | `core/config.cpp:1521` |
| `draft-depth-load-late` | a model (or `defaults:`) | Reconsider the number of verified drafts per row when issuing the next verification, using the probabilities available then. | on | on \| off | operator | `core/config.cpp:1529` |
| `draft-depth-load-calib` | a model (or `defaults:`) | With `draft-depth-load`, `online` updates acceptance by confidence, throughput and row, round and tile costs as the server runs. `static` uses only built-in or supplied tables. | online | `online` or `static` | developer | `core/config.cpp:1533` |
| `draft-depth-load-tok-ms` | a model (or `defaults:`) | For draft-depth-load, tokens a millisecond by drafting sequences 1..8, comma-separated (a short list repeats its last. Default built in) | built in | comma-separated list | developer | `core/config.cpp:1538` |
| `draft-depth-load-row-ms` | a model (or `defaults:`) | For draft-depth-load, a verify row's milliseconds, by drafting sequences 1..8 | built in | comma-separated list | developer | `core/config.cpp:1541` |
| `draft-depth-load-round-ms` | a model (or `defaults:`) | For draft-depth-load, a draft round's milliseconds, by drafting sequences 1..8 | built in | comma-separated list | developer | `core/config.cpp:1543` |
| `draft-depth-load-jump-ms` | a model (or `defaults:`) | For draft-depth-load, what a verify of more than 16, 32, 48, 64 rows costs on top, in milliseconds (four numbers) | built in | comma-separated list | developer | `core/config.cpp:1545` |
| `draft-suffix` | a model (or `defaults:`) | Use lossless SuffixDecoding for a serial head. When the last `draft-suffix-min-match` tokens recur in the prompt or output, verify the earlier continuation in a host-built chain of up to `draft-suffix-max` rows. Supports fixed chains, traversal verification and adaptive depth. Block verification is incompatible. | off | off \| on | operator | `core/config.cpp:1548` |
| `draft-suffix-min-match` | a model (or `defaults:`) | Shortest suffix match that selects a suffix step (default 6) | 6 | whole number | operator | `core/config.cpp:1556` |
| `draft-suffix-max` | a model (or `defaults:`) | Most rows of a suffix step (default 7. The verify window becomes max(num-speculative-tokens, N), the head still drafts its own) | 7 | whole number | operator | `core/config.cpp:1558` |
| `draft-suffix-min-score` | a model (or `defaults:`) | Cut the suffix chain where its path score (the product of the follower frequencies along it, SuffixDecoding's D) falls under D (default 0.3) | 0.3 | number | operator | `core/config.cpp:1562` |
| `draft-model` | a model (or `defaults:`) | A separate drafter container from `rad-drafter`, such as Mistral Medium 3.5's EAGLE head. It serves beside the model and can coexist with an extension `weight-sidecar`. A replacing `weight-sidecar` and a drafter share a slot, so pick one. `rad-convert --draft-model` embeds the drafter at conversion. The launcher offers to fetch a missing separate drafter | none | path | operator | `core/config.cpp:1566` |

### LoRA adapters and control vectors

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `lora` | a model (or `defaults:`) | NAME=PATH — serve a LoRA adapter beside the base model (repeatable). A text model takes a PEFT directory and serves it as model NAME. An image or video generator takes a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that a request names in loras. The base stays as it is | none | NAME=PATH | operator | `core/config.cpp:1083` |
| `lora-dir` | a model (or `defaults:`) | Image and video generators — a request may name any NAME.safetensors under DIR in loras, opened when first asked for | none | folder | operator | `core/config.cpp:1099` |
| `edit-lora` | a model | Set a model-level adapter from `lora` or `lora-dir` for every `/v1/images/edits` request. Use `NAME` or `NAME:SCALE`. Explicit adapter choices in edit requests are refused. Generations remain unchanged. Keep this setting outside `defaults:`. Introduced in Radiance 2.12. | none | NAME or NAME:SCALE | operator | `core/config.cpp:1141` |
| `max-loras` | a model (or `defaults:`) | Adapter slots resident at once (default the number of lora, 2 with lora-dir alone). A text model's slot holds one adapter, a generator's one request's combination | the number of `lora` entries, 2 with `lora-dir` alone | whole number | operator | `core/config.cpp:1105` |
| `max-lora-rank` | a model (or `defaults:`) | The rank each slot is sized for (default 16 for a text model, 64 for a generator). A text model's larger adapter is refused, a generator's larger combination truncated | 16 (text), 64 (generator) | whole number | operator | `core/config.cpp:1113` |
| `lora-target-modules` | a model (or `defaults:`) | comma-separated HF module leaf names adapters may target (q_proj,k_proj,...). The default is what the lora adapters target. Needed with max-loras and no lora | what the adapters target | comma-separated list | operator | `core/config.cpp:1155` |
| `control-vector` | a model (or `defaults:`) | Off \| on \| disabled — load the control-vector file found for this model and start requests off (off) or on (on). Disabled -- the default, also with no flag at all -- loads nothing — no projection op is declared, and a request that asks for the vector is refused | disabled | off \| on \| disabled | operator | `core/config.cpp:1172` |
| `control-vector-file` | a model (or `defaults:`) | Path to the model's control-vector GGUF. An invalid file refuses startup. | discovery | path | operator | `core/config.cpp:1180` |
| `control-vector-slots` | a model (or `defaults:`) | Hold N control vectors, uploaded, re-tuned and deleted while serving (`/admin/control-vectors`). A request's `control_vector` names one, and up to two stack. Implies `control-vector: off`. Uploads are not kept across a restart or an unload | 0 (one, found at startup) | 0-64 | operator | `core/config.cpp:1186` |
| `control-vector-variant` | a model (or `defaults:`) | List MODEL:NAME, a name of this model whose requests run with the control vector on. The model's own name keeps control-vector's default. Needs control-vector off or on | the file's first | name | operator | `core/config.cpp:1194` |

### Sampling defaults (a request that names the field wins)

**GC** means generation configuration. Radiance checks `generation-config`,
then `<model>.generation.json` beside the container, then the container's
`generation.*` metadata. A request can supply its own sampling fields.

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `temp` | a model (or `defaults:`) | Default temperature for requests that do not set one | GC, else 1.0 | number | user | `core/config.cpp:1711` |
| `thinking-temperature` | a model (or `defaults:`) | Temperature inside recognized reasoning spans. A request can override it with `thinking_temperature`. Answers and tool calls use the ordinary temperature. This setting does not enable reasoning. | ordinary temperature | 0 (greedy) or 0.000001 to 2 | user | `core/config.cpp:1713` |
| `top-k` | a model (or `defaults:`) | Default top_k for requests that do not set one. 0 is the 1024 most likely tokens, the sampler's candidate width | GC, else 0 (the 1024 most likely) | whole number | user | `core/config.cpp:1716` |
| `top-p` | a model (or `defaults:`) | Default top_p for requests that do not set one | GC, else 1.0 | number | user | `core/config.cpp:1721` |
| `min-p` | a model (or `defaults:`) | Default min_p (0 = off) for requests that do not set one. These four override whatever the container or its generation config asked for. Unset, they are resolved from it | GC, else 0 | number | user | `core/config.cpp:1723` |
| `typical-p` | a model (or `defaults:`) | Default typical_p for requests that do not set one, (0, 1] | GC, else 1 (off) | number | operator | `core/config.cpp:1772` |
| `presence-penalty` | a model (or `defaults:`) | Default presence_penalty, [-2, 2] | GC, else 0 | number | operator | `core/config.cpp:1776` |
| `frequency-penalty` | a model (or `defaults:`) | Default frequency_penalty, [-2, 2] | GC, else 0 | number | operator | `core/config.cpp:1778` |
| `repetition-penalty` | a model (or `defaults:`) | Default repetition_penalty, > 0 | GC, else 1 (off) | number | operator | `core/config.cpp:1780` |
| `repeat-last-n` | a model (or `defaults:`) | Default repeat_last_n, the tokens those penalties look back over. -1 is all | GC, else 64 | whole number | operator | `core/config.cpp:1782` |
| `dry-multiplier` | a model (or `defaults:`) | Default dry_multiplier. 0 is DRY off | GC, else 0 (off) | number | operator | `core/config.cpp:1785` |
| `dry-base` | a model (or `defaults:`) | Default dry_base, >= 1 | GC, else 1.75 | number | operator | `core/config.cpp:1787` |
| `dry-allowed-length` | a model (or `defaults:`) | Default dry_allowed_length, >= 1 | GC, else 2 | whole number | operator | `core/config.cpp:1788` |
| `dry-penalty-last-n` | a model (or `defaults:`) | Default dry_penalty_last_n. -1 is the whole context | GC, else -1 (all) | whole number | operator | `core/config.cpp:1790` |
| `dry-sequence-breakers` | a model (or `defaults:`) | Default dry_sequence_breakers, a JSON array of at most 16 strings | GC, else the sampler's built-in list | JSON | operator | `core/config.cpp:1792` |
| `xtc-probability` | a model (or `defaults:`) | Default xtc_probability, [0, 1] | GC, else 0 (off) | number | operator | `core/config.cpp:1800` |
| `xtc-threshold` | a model (or `defaults:`) | Default xtc_threshold, [0, 1] | GC, else 0.1 | number | operator | `core/config.cpp:1802` |
| `reasoning-effort` | a model (or `defaults:`) | Default reasoning_effort for chat requests that do not set one. The value goes to the model's chat template verbatim, so the legal set is the template's — Qwen3.8 takes xhigh\|medium\|low and defaults to xhigh, which on a short task can spend the whole token budget inside <think> and answer nothing. "none" turns thinking off, is passed as the template's own level, or, where the template always reasons (it never reads enable_thinking and has no such level. The startup log says so), gets its lowest level and, without tools, a thinking budget of 0 | none (the template's own) | template-specific level | user | `core/config.cpp:1728` |
| `reasoning-effort-map` | a model (or `defaults:`) | FROM=TO[,FROM=TO...] — a reasoning_effort a request sends, replaced before the chat template sees it -- high=xhigh lets a client that always sends OpenAI's top level reach Qwen3.8's. TO is checked against the template at startup. None and minimal turn thinking off, are passed where the template has levels by those names, or, where it always reasons, get its lowest level and, without tools, a thinking budget of 0. Repeatable | none | FROM=TO list | operator | `core/config.cpp:1737` |
| `reasoning-effort-budgets` | a model (or `defaults:`) | Per effective effort (after `reasoning-effort-map`), the least and the most reasoning tokens — a map of efforts, each `{min-tokens: N, max-tokens: M}`. Before the minimum the reasoning block's close is masked. At the maximum the block is closed. A request's `reasoning.min_tokens` / `reasoning.max_tokens` override it. Needs reasoning tags of up to eight tokens each (`</think>` is one). A request that sets a bound on another model gets a 400 | none | map of `{min-tokens, max-tokens}` (max -1 — none) | operator | `core/config.cpp:1745` |
| `thinking-token-budget` | a model (or `defaults:`) | Default thinking_token_budget for chat requests that do not set one — at N reasoning tokens the reasoning block is closed and the answer follows, so a client's max_tokens is not spent on reasoning alone. Unset is no limit. Applies when the reasoning tags are up to eight tokens each (`</think>` is one) | none | whole number | operator | `core/config.cpp:1750` |
| `defer-think-grammar` | a model (or `defaults:`) | Keep a JSON-schema or required-tool grammar dormant while the model reasons, and arm it at the token after `</think>` (no grammar mask inside the reasoning block. upstream's tests check the same masks and tokens as the eager grammar). Not applied to a tool call on a format whose reasoning can end at the call's opener (Qwen XML, Hermes, DeepSeek, Gemma 4). Brilliance's default is off (upstream's on). Turn it on with no drafting (`num-speculative-tokens: 0` — replies identical, checked 12-07), or with the caveat stated that drafted replies may then differ at near-ties inside the reasoning, as drafting's own (SUPPORT.md, known issues 5 and 8) | off | on \| off | operator | `core/config.cpp:1757` |
| `grammar-mask-limit` | a model (or `defaults:`) | MiB allowed for one compiled grammar's precomputed token masks. A tool grammar over the limit returns HTTP 400 naming this setting. The process uses the largest value across models for vocabularies with `grammar-mask-mib` at 64. On `/v1/messages`, tools marked `defer_loading: true` count only when selected by a `tool_reference` in the submitted history or forced by name with `tool_choice` | 64 | 64 to 256 | operator | `core/config.cpp:1766` |
| `grammar-mask-mib` | a model (or `defaults:`) | Host memory in MiB for one grammar's precomputed token masks, per vocabulary. `64` inherits `grammar-mask-limit`. Other values override it. Larger limits also allow more compile work and cache memory. | 64 | 1 to 65536 | operator | `core/config.cpp:1844` |

### Request limits

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `default-max-tokens` | a model (or `defaults:`) | max_tokens for requests that do not set one — N, or auto (default), whatever the context leaves after the prompt | auto | whole number | user | `core/config.cpp:1804` |
| `max-tokens-cap` | a model (or `defaults:`) | Cap generated tokens per request. Larger `max_tokens` values are clipped to the cap and the response ends with `finish_reason` set to `length`. Zero removes the cap. | none | whole number | operator | `core/config.cpp:1818` |
| `max-n` | a model (or `defaults:`) | The largest n a request may ask for (default the larger of 8 and max-num-seqs) | the larger of 8 and max-num-seqs | whole number | operator | `core/config.cpp:1822` |
| `max-queued-requests` | a model (or `defaults:`) | Requests admitted and unfinished at once, past which the answer is 429 (default 8 x max-num-seqs) | 8 x max-num-seqs | whole number | operator | `core/config.cpp:1826` |
| `max-stop-strings` | a model (or `defaults:`) | Stop strings one request may send (default 64) | 64 | whole number | operator | `core/config.cpp:1830` |
| `max-stop-bytes` | a model (or `defaults:`) | Bytes in one stop string (default 4096) | 4096 | whole number | operator | `core/config.cpp:1832` |

### Images, video and generation

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `mm-max-patches` | a model (or `defaults:`) | Patches one encoder pass carries, and so the largest image (a patch is 16x16 pixels). Auto uses 16384 when the container carries a vision tower (0 in a build without a media decoder, which would refuse every media part). 0 serves text only and keeps the tower off the card | auto (16384 with a vision tower) | whole number | operator | `core/config.cpp:1646` |
| `image-min-pixels` | a model (or `defaults:`) | An image is resized to at least N pixels before encoding | the container's | whole number | operator | `core/config.cpp:1936` |
| `image-max-pixels` | a model (or `defaults:`) | An image is resized to at most N pixels. One encoder pass (mm-max-patches) still bounds it | the container's | whole number | operator | `core/config.cpp:1938` |
| `image-tokens` | a model (or `defaults:`) | A token-budget processor's image budget (Gemma 4 — 70, 140, 280, 560, 1120, which a request's image_tokens overrides. GLM-5.3 — the most tokens an image becomes, at most mm-max-patches / 4. Default the container's) | the container's | whole number | operator | `core/config.cpp:1959` |
| `video-min-pixels` | a model (or `defaults:`) | A video frame is resized to at least N pixels | the container's | whole number | operator | `core/config.cpp:1940` |
| `video-max-pixels` | a model (or `defaults:`) | A video frame is resized to at most N pixels | the container's | whole number | operator | `core/config.cpp:1942` |
| `video-fps` | a model (or `defaults:`) | Frames sampled per second of video | the container's | number | operator | `core/config.cpp:1944` |
| `video-min-frames` | a model (or `defaults:`) | The fewest frames sampled from a video | the container's | whole number | operator | `core/config.cpp:1951` |
| `video-max-frames` | a model (or `defaults:`) | The most frames sampled from a video | the container's | whole number | operator | `core/config.cpp:1953` |
| `video-max-frame-tokens` | a model (or `defaults:`) | The most tokens one video frame becomes | the container's | whole number | operator | `core/config.cpp:1955` |
| `max-source-pixels` | a model (or `defaults:`) | The largest image or video frame the decoder accepts, before any resize (default 67108864). The media flags above default to what the container states, and do nothing for a model that takes no media | 67108864 | whole number | operator | `core/config.cpp:1964` |
| `image-gen-max-pixels` | a model (or `defaults:`) | An image generator's largest image, in pixels (1048576 — 1024 x 1024). The default is the model's. Its per-image buffers, and the activation arena with them, are sized for it. Larger requests are refused | the model's | whole number | operator | `core/config.cpp:1651` |
| `image-gen-max-refs` | a model (or `defaults:`) | The reference pictures an image generator takes a request. The default is the model's. Its conditioning buffers are sized for them | the model's | whole number | operator | `core/config.cpp:1656` |
| `video-gen-max-frames` | a model (or `defaults:`) | Size the video generator's activation buffers for this many frames. Longer requests are refused. | the model's limit | positive integer | operator | `core/config.cpp:1664` |
| `video-gen-max-steps` | a model (or `defaults:`) | Size the video generator's buffers for this many denoising steps. Longer schedules are refused. | trained schedule or plugin maximum | positive integer | operator | `core/config.cpp:1670` |

### Measurement, calibration and debugging (developer)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `plan-only` | a model (or `defaults:`) | Plan placement and check host memory and pins, print both, and stop before allocating any pool or reading a weight. The start exits 0 when admitted, 1 when refused | false | true \| false (a switch) | developer | `core/config.cpp:1016` |
| `kld-record` | a model (or `defaults:`) | In a dedicated run, run kld-corpus through prefill and write this model's log-probabilities at every scored position to DIR — the reference a quantised model is measured against | none | folder | developer | `core/config.cpp:1997` |
| `kld-ref` | a model (or `defaults:`) | In a dedicated run, score this model against the reference in DIR — mean, median, 99/99.9/99.99th percentile KL divergence and top-1 agreement, over the positions and tokens DIR was recorded at | none | folder | developer | `core/config.cpp:2002` |
| `kld-corpus` | a model (or `defaults:`) | JSONL, one {"prompt", "score_from"?, "source"?} a line. kld-record only | none | file | developer | `core/config.cpp:2009` |
| `calib-corpus` | a model (or `defaults:`) | In a dedicated run, run a JSONL corpus ({"prompt"} a line) through prefill once, every token, and record the calibration statistics the model keeps (each linear's input Gram, GPTQ's Hessian) | none | file | developer | `core/config.cpp:2011` |
| `calib-dir` | a model (or `defaults:`) | Where calib-corpus writes the statistics. Beside kld-record, the reference's run records them over the KL corpus too | none | folder | developer | `core/config.cpp:2016` |
| `calib-layers` | a model (or `defaults:`) | LO:HI, record layers LO..HI-1 only (default every layer), for a model whose statistics do not fit in memory in one run | every layer | LO:HI | developer | `core/config.cpp:2020` |
| `kld-top` | a model (or `defaults:`) | For `kld-record`, keep the N most likely tokens exactly at each position and combine the remaining mass. This saves space for large corpora. Zero keeps the entire vocabulary. | 0 | whole number | developer | `core/config.cpp:2033` |
| `kld-out` | a model (or `defaults:`) | The kld-ref report as JSON, and every position's numbers in FILE.rows | none | file | developer | `core/config.cpp:2038` |
| `kld-progress` | a model (or `defaults:`) | A kld-ref run starts FILE anew and writes one JSON line to it as each document's last position is scored (its KL sum, rows, top-1), and the document's per-position KL to FILE.kl, so a watcher can stop a run early. The report is unchanged | none | file | developer | `core/config.cpp:2040` |
| `kld-lora` | a model (or `defaults:`) | Run kld-record / kld-ref through the lora adapter NAME | none | name | developer | `core/config.cpp:2046` |
| `documents` | a model (or `defaults:`) | Accept UTF-8 text file parts in chat. PDF parts require a helper unavailable in the Windows build. | false | true \| false (a switch) | operator | `core/config.cpp:1970` |
| `document-layers` | a model (or `defaults:`) | PDF page content sent as text, image, or both. Requires the PDF helper. | both | both \| image \| text | operator | `core/config.cpp:1974` |
| `document-text-order` | a model (or `defaults:`) | PDF text extraction in page layout or drawing order. Requires the PDF helper. | layout | layout \| stream | operator | `core/config.cpp:1978` |
| `document-max-pages` | a model (or `defaults:`) | Total pages accepted in one request. Requires the PDF helper. | 100 | 1 to 100000 | operator | `core/config.cpp:1983` |
| `document-max-mib` | a model (or `defaults:`) | Maximum decoded file size per attachment. | 50 | 1 to 1048576 MiB | operator | `core/config.cpp:1985` |
| `document-page-tokens` | a model (or `defaults:`) | Target image-token budget for one PDF page at auto detail. Requires the PDF helper. | 1568 | 64 to 65536 | operator | `core/config.cpp:1987` |
| `document-timeout` | a model (or `defaults:`) | Time allowed to read one PDF. Requires the PDF helper. | 60 | 1 to 3600 seconds | operator | `core/config.cpp:1991` |
| `document-cache-mib` | a model (or `defaults:`) | Cache budget for already-extracted PDF pages. Requires the PDF helper. | 512 | 0 to 1048576 MiB | operator | `core/config.cpp:1993` |
| `kld-lora-sources` | a model (or `defaults:`) | kld-lora only for documents whose source starts with PREFIX. The rest run as the base, in the same steps (a mixed batch) | none | text | developer | `core/config.cpp:2048` |
| `diagnose` | a model (or `defaults:`) | In a dedicated run, run a fixed workload on this engine and write diagnose.json and diagnose.md to DIR — decode by prompt category, a concurrency sweep, a prefill sweep with decode at each depth and a prompt arriving into running streams -- step times, tokens a step, draft acceptance, TTFT, emission intervals, jitter. Prompts are salted so the prefix cache serves none of them | none | folder | developer | `core/config.cpp:2053` |
| `diagnose-tokens` | a model (or `defaults:`) | Tokens a diagnose decode stream generates (default 256) | 256 | whole number | developer | `core/config.cpp:2061` |
| `diagnose-runs` | a model (or `defaults:`) | Measured runs of every diagnose point, after one unmeasured (default 3) | 3 | whole number | developer | `core/config.cpp:2063` |
| `diagnose-concurrency` | a model (or `defaults:`) | Stream counts of the concurrency sweep, comma-separated (default 1,2,4,8. Counts above max-num-seqs are skipped and reported) | 1,2,4,8, counts above --max-num-seqs are skipped and reported | comma-separated list | developer | `core/config.cpp:2065` |
| `diagnose-prefill` | a model (or `defaults:`) | Prompt lengths of the prefill sweep in tokens, comma-separated (default 1024,4096,16384,65536. Lengths the context cannot hold are skipped and reported) | 1024,4096,16384,65536, lengths the context cannot hold are skipped and reported | comma-separated list | developer | `core/config.cpp:2069` |
| `diagnose-corpus` | a model (or `defaults:`) | JSONL of category prompts, one {"category", "messages" or "prompt", "max_tokens"?} a line. Default a built-in set of code, reasoning, prose, json, file_edit and summarization prompts | a built-in set of code, reasoning, prose, json, file_edit and summarization prompts | file | developer | `core/config.cpp:2074` |
| `diagnose-baseline` | a model (or `defaults:`) | An earlier diagnose.json of the same workload — compare every request's tokens with it and fail the run on any difference (parity) | none | file | developer | `core/config.cpp:2079` |
| `debug-graph` | a model (or `defaults:`) | Print the entire declared graph and exit-quality detail | false | true \| false (a switch) | developer | `core/config.cpp:2088` |
| `debug-selection` | a model (or `defaults:`) | Print the selection table | false | true \| false (a switch) | developer | `core/config.cpp:2091` |
| `debug-placement` | a model (or `defaults:`) | Print the placement plan | false | true \| false (a switch) | developer | `core/config.cpp:2092` |
| `debug-draft-oracle` | a model (or `defaults:`) | Test the verification path. With `spec-ngram`, prompt lookup proposes from the token ids in FILE (a plain greedy run's continuation of the one prompt the test sends), 30% of the drafts corrupted (`RADIANCE_DEBUG_ORACLE_MODE` changes that). The text must stay the plain run's. On a container with a DFlash2 drafter (Qwen4, Qwen3.5) the drafter is left out, so the harness measures the target's verify by rows. Both Qwen plugins also leave the drafter out during ordinary prompt lookup | none | file | developer | `core/config.cpp:2093` |
| `debug-accept-reference-kernels` | `server:` | Allow operations to fall back to reference kernels for diagnostics. This can silently slow the server by orders of magnitude. Never enable in production. | false | true \| false (a switch) | developer | `core/config.cpp:2100` |
| `proceed-with-incompatible-configuration` | `server:` | Allow an unsupported machine configuration such as disabled amdgpu CWSR on serving cards. This removes all guarantees and triggers warnings in the log and startup report. Use only for isolated diagnostics. | false | true \| false (a switch) | developer | `core/config.cpp:2105` |
| `profile-ops` | a model (or `defaults:`) | per-op device timing (see the caveat it prints) | false | true \| false (a switch) | developer | `core/config.cpp:2109` |
| `expert-stats` | a model (or `defaults:`) | Count the routed experts every layer selects, apart for prefill, decode, mixed steps and draft-head passes, and write the counts to FILE as JSON every 30 s and at shutdown. From the routing histograms the core already copies back — no device work, no synchronisation | none | file | developer | `core/config.cpp:2118` |
| `autodiagnose` | a model (or `defaults:`) | Run the automated correctness checks (greedy determinism, op repeat, each op against libref, prefix-cache consistency) and exit. Cannot be combined with the other measurement modes. New in Radiance 2.6 | false | true \| false (a switch) | developer | `core/config.cpp:2083` |

## Environment variables

For one launch, use `-Env NAME=VALUE`. For a profile, add a
`# brilliance-env: NAME=VALUE` line. Both accept comma-separated assignments
with nonempty, single-line values. A comma cannot be part of a value.
The launch report prints these assignments. **Keep secrets out of them.**

- Use only names beginning with `GPU_`, `HIP_`, `AMD_`, `BRILLIANCE_` or
  `RADIANCE_`. Names containing `KEY`, `TOKEN`, `SECRET` or `PASSWORD` are refused.
- Use dedicated switches for devices, listener settings, model files and
  companions. The launcher reserves `HIP_VISIBLE_DEVICES`, `BRILLIANCE_SERVER_*`
  and the model overrides it supplies. Enter credentials through `-ApiKey`
  references or the relevant tool's own environment.
- Where a row mentions `env_on`, unset, empty, `0`, `off`, `false` and `no`
  disable the option. Other values enable it. Follow the row for other parsers.

| Look up | Tables |
|---|---|
| Running a server | [Overrides](#launcher-overrides) · [Downloads](#models-and-downloads) · [Operator switches](#behaviour-switches-for-users-and-operators) · [HIP](#hip-runtime-read-by-amds-runtime) |
| Investigating a problem | [Collectives](#two--and-four-card-collectives-workarounds-and-diagnostics) · [Memory and loading](#memory-and-loading-diagnostics) · [Engine debugging](#engine-debugging-developer-only) · [Kernel tests](#kernel-libraries-and-their-selftests-developer-only) |
| Engine and plugins | [Radiance](#radiance-engine-from-upstream) · [Looper](#radiance-looper-the-shareradiance-looper-plugin-home-only) · [OpenCast](#radianceopencast) · [ERNIE-5.5](#ernie-55-switches-from-radianceernie55) |
| Development | [Calibration](#calibration-for-converting-models) · [Build](#building-winenvps1-sets-these) · [Export](#rad-export) · [Tests](#tests-developer-only) · [Windows internals](#windows-and-internal) |

### Launcher overrides

The launcher supplies the engine's overrides in the child environment.
Radiance reapplies YAML overrides at startup and on reload. The startup
report identifies their source. Leave launcher-owned values alone unless
you run `radiance.exe` directly.

For the drafter, sidecar, template and adapter overrides, join several
`NAME=VALUE` assignments with a vertical bar. With one model you can omit
the `NAME=` prefix. These overrides leave the profile unchanged.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_SERVER_HOST` | The listen address, over `server.host` (`-Listen`) | unset, the profile's | IP address | launcher | `core/fleet/config.cpp:568` |
| `BRILLIANCE_SERVER_PORT` | The listen port, over `server.port` (`-Port`) | unset, the profile's | 1-65535 | launcher | `core/fleet/config.cpp:570` |
| `BRILLIANCE_SERVER_API_KEY` | Select `off` for keyless access or `env:NAME` to read a key from the named variable. Overrides `server.api-key` and `api-key-env`. The engine rejects literal keys here. | unset, the profile's | `off` \| `env:NAME` | launcher | `core/fleet/config.cpp:574` |
| `BRILLIANCE_SERVER_KERNELS` | The kernel libraries, over `server.kernels` (`-Cpu` sets `libavx,libref`) | unset, the profile's | comma-separated library names | launcher | `core/fleet/config.cpp:572` |
| `BRILLIANCE_MODEL_PATH` | A model file or folder served in place of one model's `model:` (`-Model`, `-Fetch`). The profile is not edited | unset | path | launcher | `core/fleet/config.cpp:605` |
| `BRILLIANCE_MODEL_PATHS` | Local files discovered outside the primary model folder in a multi-model profile. An explicit `-Model` wins for its named entry. | unset | NAME=FILE pairs separated by a vertical bar | launcher | `core/fleet/config.cpp:638` |
| `BRILLIANCE_MODEL_NAME` | Which model `BRILLIANCE_MODEL_PATH` replaces when the profile has several (`-ModelName`). Set without `BRILLIANCE_MODEL_PATH` it is refused | unset (the profile's only model) | a name under `models:` | launcher | `core/fleet/config.cpp:606` |
| `BRILLIANCE_MODEL_PLAN_ONLY` | Apply `plan-only: true` to all models for the advisor without editing YAML. | unset | `1` | launcher | `core/fleet/config.cpp:743` |
| `BRILLIANCE_MODEL_LINK_PROBE` | Override `link-probe` for all models without editing YAML. | unset (the profile's) | `on` \| `off` | operator | `core/fleet/config.cpp:741` |
| `BRILLIANCE_MODEL_SPECULATION` | `off` sets every model's `num-speculative-tokens` to 0 and drops `spec-ngram` and `draft-model` (`-Cpu`) | unset | `off` | launcher | `core/fleet/config.cpp:599` |
| `BRILLIANCE_MODEL_DRAFT` | Override a drafter with `NAME=FILE`. `NAME=off` removes `draft-model` and sets `num-speculative-tokens` to zero. The launcher also uses this for a declined download or a different file path. Unknown models and empty values are refused. | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:640` |
| `BRILLIANCE_MODEL_SIDECAR` | Replace `weight-sidecar` with `NAME=FILE` or drop it with `NAME=off`. The launcher uses this for `-Sidecar` or a downloaded sidecar at a different path. | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:642` |
| `BRILLIANCE_MODEL_TEMPLATE` | Use `NAME=FILE` to replace `override-chat-template` or `NAME=off` for the container template. The launcher also uses this for a substitute beside the model or a fetched copy. | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:644` |
| `BRILLIANCE_AR_DIAGNOSTICS` | Count TP2 and TP4 checked host exchanges and rewrites by operation on Windows | off | `1` | developer | `libr4d/r4d_ar_entry.hip:1711` |
| `BRILLIANCE_GPU_PACKETS` | Sample Windows queue and DMA completions during stall monitoring, about once per second | off | `1` | developer | `win/brt/hip_device.cpp:1692` |
| `BRILLIANCE_RANK_TIMING` | At shutdown, log per-rank timing for the last 64 model steps in each phase | off | `1` | developer | `core/runtime/ctx.cpp:88` |
| `BRILLIANCE_MODEL_ADAPTER` | Use `NAME=FILE` to replace a Looper adapter found or fetched outside the configured path. The model must already declare `looper-adapter:` in its plugin options. | unset | `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:646` |
| `BRILLIANCE_EXPERT_HISTORY_DIR` | Choose where the expert history preview stores counts when enabled. Setting the directory alone leaves the preview off. A relative path disables history. | `%LOCALAPPDATA%\Brilliance\expert-history` | absolute directory | operator | `core/place/expert_history.cpp:149` |
| `BRILLIANCE_DEVICE` | `host` serves on the CPU — every card is hidden from HIP and no GPU is touched (`-Cpu`). Anything else stops startup. | unset (the GPUs) | `host` | launcher | `core/entry/preflight.cpp:28` |

### Models and downloads

Use [download precedence](#which-setting-wins) for the launcher and
[direct fetch options](#managepy-hfget-fetch-a-hugging-face-repo) for `hfget`.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_DESKTOP_FETCH_PLAN` | Restricts a Desktop fetch to the reviewed files and destination. The value `offline` prohibits transfers when reusing a local store. | unset | JSON or offline | internal | `win/engine/model_files.py:495` |
| `BRILLIANCE_HF_CACHE` | Store Hub downloads under `<store>\<owner>\<repo>`. The engine's `server.download-dir` takes priority for repository IDs. Use `-ModelDir` for `-Fetch` or `-Dest` for direct `hfget`. | unset, `XDG_CACHE_HOME\radiance\hf`, else `%LOCALAPPDATA%\radiance\hf` | folder | user | `core/hf_model.cpp:217` |
| `BRILLIANCE_REPO_ALIASES_TEST` | For tests, the renamed-repository map read in place of the shipped `repo-aliases.json` by `manage.py hfget`, the launcher and the Desktop. Never set in service | unset (`libexec\brilliance\repo-aliases.json`) | path to a JSON map | developer | `win/engine/model_store.py:271` |
| `BRILLIANCE_FETCH_STATE` | Private progress JSON for the Desktop download that set it | unset | path in the run directory | Desktop | `win/engine/hfget.py:131` |
| `BRILLIANCE_FETCH_GATE` | Private signal file used to decide whether a Desktop download is cancelled or may start Radiance | unset | path in the run directory | Desktop | `win/engine/hfget.py:132` |
| `BRILLIANCE_FIRST_START_STATE` | Private file where a background start writes its first-start decision (whether this unpacked copy is on its first start, the marker to write once ready, the silence before the note and its wording) for the Desktop load that set it. A file already there is replaced, never read | unset | `first-start.json` in the run directory | Desktop | `win/engine/settings.py:871` |
| `BRILLIANCE_FIRST_START` | On the first recorded console or Desktop launch of an unpacked copy, `1` tells Radiance to explain the Windows Security scan after 120 seconds of startup silence. The launcher sets or clears it on every start. | unset | `1` | launcher | `core/util/stallwatch.cpp:569` |
| `XDG_CACHE_HOME` | The cache root used when `BRILLIANCE_HF_CACHE` is unset (`<it>\radiance\hf`) | unset | folder | user | `core/hf_model.cpp:218` |
| `LOCALAPPDATA` | Windows' per-user data folder. The last fallback for the model store (`%LOCALAPPDATA%\radiance\hf`), and where the standalone notice caches its check (`%LOCALAPPDATA%\Brilliance\update-check.json`) | set by Windows | folder | system | `win/engine/settings.py:267` |
| `HOME` | The cache root's last fallback on Linux (`~/.cache/radiance/hf`). Not reached on Windows | set by the OS | folder | system | `core/hf_model.cpp:224` |
| `HF_TOKEN` | Authenticate with the Hub for a gated or private repository. Set this secret in the environment. `hfget` keeps it off the command line and `-Env` refuses names that look like credentials. | unset (public repos only) | token | user | `win/engine/hfget.py:183` |
| `HF_ENDPOINT` | The hub to fetch from, for a mirror | `https://huggingface.co` | URL | operator | `win/engine/hfget.py:182` |
| `HFGET_JOBS` | Parallel file transfers in `manage.py hfget` | 4 | 1-16 | operator | `win/engine/hfget.py:666` |

### Behaviour switches for users and operators

Check the **Who** column before changing a value. Restart to apply changes
to the server environment.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_HY41_MLA_PREFILL` | Share FP32 softmax probabilities and use one key buffer for large, unsplit MLA prefill batches. Leaves decode and stable verification unchanged. | off (enabled by `hy41-iqr-4card` and `hy41-ktq-2card`) | 0 \| 1 | operator | `libr4d/r4d_mla_sink.hip:1056` |
| `BRILLIANCE_TP2_PIPELINE` | `1` turns on the faster prefill for long prompts on two cards (Flash-Next) — a long prompt prefilled alone sends each layer's exchange in pieces beside the next piece's compute. Needs a confirmed host link and an isolated wide span. Otherwise it says why and stays off. | unset (off) | `1` | user | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1325` |
| `RADIANCE_PIPE_STAGE` | Experimental (0.4.2). This server is one stage of the 2xTP2 pipeline prototype (hugypufy's pp2xtp2) — `0/2` holds the first layers and plans every step, `1/2` the rest, the head and the drafter. `manage.py pipeline` sets it. Refused with one process a card, `--chunk-slices`, or any other value | unset (one whole model) | `0/2` \| `1/2` | operator | `core/engine.cpp:2751` |
| `RADIANCE_PIPE_CUT` | Experimental. The first layer of the pipeline's stage 1 (the rest of the model). Refused above the DFlash2 drafter's first tap + 1 (20 on Qwen4-35B) | half the layers | 1 up to that bound | operator | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1210` |
| `RADIANCE_PIPE_REQUIRED` | Set by a pipeline profile (`win\profiles\`) — a start without `RADIANCE_PIPE_STAGE` is refused before anything loads, so the profile is never served as a plain server | unset | `1` \| `0` | operator | `core/engine.cpp:2766` |
| `RADIANCE_PIPE_WAIT_S` | Experimental. How long any wait of one pipeline stage for the other may last before the pipeline is aborted, naming the wait | 60 | 5-3600 | operator | `arch/common/rad_pipe_link.h:120` |
| `BRILLIANCE_PIPE_JOB` | Experimental. The pipeline's name in its shared sections and doorbells (`Local\Brilliance-pipe-<job>-*`). `manage.py pipeline` makes a new one for each start, and both stages must share it | `default` | letters, digits, `-`, `_`, `.` | operator | `arch/common/rad_pipe_link.h:101` |
| `BRILLIANCE_PIPE_LOG` | Experimental. Where a pipeline stage writes its stacks if it is still running 45 s after it stopped serving (`<value>.stage<N>.stacks.txt`) | `radiance-pipe-<job>` in the working folder | a path without its extension | operator | `core/engine.cpp:2865` |
| `BRILLIANCE_PIPE_EXIT_GRACE_MS` | Experimental. How long a pipeline stage that stopped serving may stay before its stacks are saved and the operator told | 45000 | whole number, at least 1000 | operator | `core/engine.cpp:2836` |
| `BRILLIANCE_PIPE_LAST_RESORT` | Experimental. `on` lets a pipeline stage still running past the grace end itself (exit code 3) after its stacks are saved. Off by default. A process holding cards that ends itself can leave a card in a bad state, so keep it off unless that risk is accepted | off | `on`/`1` | operator | `core/engine.cpp:2841` |
| `RADIANCE_PIPE_RING` | Experimental. The slots in the pipeline's row ring | 4 | 2-16 | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1223` |
| `RADIANCE_PIPE_SPIN_US` | Experimental. How long a pipeline wait spins before it sleeps on its doorbell | 500 | 0-20000 | developer | `arch/common/rad_pipe_link.h:129` |
| `RADIANCE_PIPE_SHM` | EXPERIMENTAL, off Windows only — the path base of the pipeline's shared files (on Windows the sections are named, `BRILLIANCE_PIPE_JOB`) | `/dev/shm/radiance-pipe` | a path | developer | `arch/common/rad_pipe_link.h:114` |
| `RADIANCE_PIPE_DEBUG` | Experimental. `1` logs the pipeline's hand-offs and the step loop's points in time (`PP` and `PPM` lines) | off | `1` | developer | `core/engine.cpp:2905` |
| `BRILLIANCE_EXACT_VERIFY` | `1` makes speculative decoding verify the 5-bit row-scaled IQR layers exactly, so a drafted run matches plain decoding there. Costs DFlash2 decode speed (SUPPORT known issue 5). | unset (off) | `1`/`on`/`true`/`yes`, `0`/`off`/`false`/`no`, anything else is off with a warning | operator | `libr4d/r4d_rows.cpp:6958` |
| `BRILLIANCE_D09` | Enable experimental D-09 from RadianceHy4Flash with `1` (introduced in 0.4.2). Adaptive-depth block drafting streams accepted tokens before the drafter's walk probabilities determine depth. Unmeasured on Windows. No shipped profile enables it. | unset (off) | `1`, anything else is off | developer | `core/engine.cpp:3796` |
| `GPU_DEVICE_ORDINAL` | Device visibility override checked when validating a bound rank environment. Leave unset for process-per-card. | unset | device ordinals | developer | `win/brt/ppc_rank_win32.h:89` |
| `RED_SCHED_PORT` | Port assigned to the private threaded validation driver by its scheduler | unset | TCP port | internal | `win/brt/threaded_main.cpp:272` |
| `RED_W5_PIPE` | Named pipe supplied by the private launch broker to the threaded validation driver | unset | broker pipe path | internal | `win/brt/threaded_broker_win32.h:60` |
| `BRILLIANCE_PPC_TRACE_PROGRAM` | Log each process-per-card operation and its bands during program setup | unset | any value enables | developer | `core/engine_ppc.cpp:822` |
| `BRL_BRT_PRIVATE_IMPL` | Retired runtime selector. The launcher refuses a nonempty value. Clear it in the launching shell before starting Brilliance. | unset | unset | internal | `win/engine/settings.py:26` |
| `BRL_BRT_PPC_BOUND` | Internal marker for a supervisor-bound rank launch. No launcher sets it. Leave unset when launching Brilliance. | unset | `1` | internal | `core/ppc/supervise.cpp:1433` |
| `BRILLIANCE_SDMA` | `1` keeps the HIP runtime's SDMA copy engines (radiance otherwise sets `PAL_DISABLE_SDMA=1`). With them on, small copies run as kernels (`BRILLIANCE_COPY_KERNELS`). No shipped profile sets it (`flashnext-2card-fast` did until 0.4.1). | off | `1`/`on` (the `env_on` rule — empty, `0`, `off`, `false`, `no` are off) | operator | `win/brt/hip_device.cpp:230` |
| `BRILLIANCE_COPY_KERNELS` | How the engine's small copies and the step batch's uploads run — `auto` follows the copy engines (kernels when SDMA is on), `on` always as kernels, `off` never (the runtime's copies only, for an A/B) | auto | `auto` \| `on`/`1` \| `off`/`0` | developer | `win/brt/hip_device.cpp:2675` |
| `BRILLIANCE_VMM` | HIP virtual memory for the pools (elastic memory, parking) — on with one visible card, off with more. `0` turns it off. `1` forces it on, which is not qualified with several cards. | auto | `auto` \| `1` \| `0` (the `env_on` rule) | operator | `win/brt/hip_device.cpp:3297` |
| `BRILLIANCE_PRIORITY` | The server process's Windows priority class. Never realtime. | above (Above Normal) | `high` \| `above` \| `normal`, anything else is `above` with a warning | operator | `win/os/os_win32.cpp:1967` |
| `BRILLIANCE_CPUS` | The logical processors the process runs on — `l3:1` (the Nth L3 domain), `vcache` (the domain with the largest L3), or a list such as `0-7,16-23` | unset (every processor) | `l3:1` \| `vcache` \| a CPU list | operator | `win/os/os_win32.cpp:1903` |
| `BRILLIANCE_H264_ENCODER` | The H.264 encoders video generation may use, in order. Only AMD's and Microsoft's are allowed. | `h264_amf,h264_mf` | comma-separated subset of `h264_amf`, `h264_mf` | operator | `core/mm/mp4.cpp:43` |
| `BRILLIANCE_SERVE_HIP_TIMEOUT_S` | Read by the launcher itself, in the shell that runs it (not a profile's `# brilliance-env:` or `-Env`) — the seconds its card probe (the HIP runtime asked for each card's PCI bus) may take. Past it the start stops with an error naming the probe's process, which is left running, never ended by force. A busy graphics driver (a game holding a card) can stall the probe. | 60 | 1-3600 | operator | `win/engine/cards.py:76` |
| `BRILLIANCE_NO_UPDATE_CHECK` | Disable the standalone notice and its daily GitHub release check with `1`. Overrides `update_check`. An offline check is silent. Explicit `-Update` still works. | unset (the check is on) | `1` | user | `win/engine/update_feed.py:248` |
| `BRILLIANCE_PIN_LIMIT_GIB` | Lowers the per-process limit on pinned host memory, in GiB. The limit is computed from the Windows shared-memory budget (budget / visible cards - 2 GiB). A value above it is capped with a warning, an invalid one ignored. Never raise it, or test where the limit is, without the explicit approval of the machine's owner. Pinned memory past the budget pages and can hang the machine. | the computed limit | whole GiB above 0 | operator | `win/brt/hip_device.cpp:653` |
| `BRILLIANCE_PINNED_COHERENT` | For diagnostics, `0` makes all pinned host allocations non-coherent, including words the host polls during kernels. See `BRILLIANCE_MAILBOX_MEM` for mailboxes and `host-pool-noncoherent` for expert pools. | on (coherent) | the `env_on` rule | developer | `win/brt/hip_device.cpp:789` |
| `BRILLIANCE_EVENT_SPIN` | Set `1` for spinning host waits on events (`hipEventBlockingSync` off). | off | the `env_on` rule | developer | `win/brt/hip_device.cpp:2496` |
| `OMP_NUM_THREADS` | Override the OpenMP worker count used by libavx. A single rank normally uses the physical cores in the process affinity. Multi-rank GPU serving divides the available CPUs by rank count in either process layout. | unset (one rank — the physical cores, several ranks — CPUs / ranks) | whole number | operator | `libavx/avx_common.h:60` |
| `OMP_WAIT_POLICY` | Idle CPU workers sleep with `PASSIVE` and spin with `ACTIVE`. GPU serving defaults to `PASSIVE` for all models if this variable, `KMP_BLOCKTIME` and `KMP_LIBRARY` are all unset, saving CPU power between GPU steps. CPU-only serving leaves the runtime default intact. | `PASSIVE` on a GPU server | `PASSIVE`, `ACTIVE` | operator | `win/compat/include/brl_gpu_cpu_defaults.h:68` |
| `KMP_BLOCKTIME` | libomp's own control of how long an idle OpenMP worker spins before it sleeps, in milliseconds. Brilliance does not set it. When it is set, a server on GPUs leaves the wait as the caller has it and does not set `OMP_WAIT_POLICY`. | unset | libomp's values | developer | `win/compat/include/brl_gpu_cpu_defaults.h:68` |
| `KMP_LIBRARY` | libomp's execution mode (`throughput`, `turnaround`, `serial`). Brilliance does not set it. When it is set, a server on GPUs leaves the wait as the caller has it and does not set `OMP_WAIT_POLICY`. | unset | libomp's values | developer | `win/compat/include/brl_gpu_cpu_defaults.h:69` |

### Two- and four-card collectives workarounds and diagnostics

These options affect tensor-parallel host-memory exchanges. Keep the tested
defaults unless diagnosing a problem. See known issue 1 in `SUPPORT.md`.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_MAILBOX_MEM` | The memory type of the two- and four-rank host mailboxes. Unset, every one takes `noncoherent-slots` (data slots non-coherent, flags coherent). At four ranks any value but `noncoherent-slots` keeps coherent slots. | unset (`noncoherent-slots`) | `default` \| `coherent` \| `wc` \| `noncoherent` \| `uncached` \| `noncoherent-slots`, a bad value is warned and ignored | developer | `libr4d/r4d_ar_entry.hip:526` |
| `BRILLIANCE_MAILBOX_SECTIONS` | `1` puts every host mailbox (all ranks' slots and flags) in a named section each rank registers for its own card, at fixed offsets (process-per-card groundwork, PPC-1). Slots keep the memory type `BRILLIANCE_MAILBOX_MEM` gives them (non-coherent by default, checked on the card at start). `wc` and `uncached` are refused. Off, the mailboxes are `hipHostMalloc` buffers as before. | off | `1` \| `on` \| `0` \| `off`, another value is warned and ignored | developer | `libr4d/r4d_ar_entry.hip:677` |
| `BRILLIANCE_PPC_JOB` | The job id in the section mailboxes' names (`Local\Brilliance-<job>-g<group>-w<world>-ar-<k>`), the same for every rank of a process-per-card job. Unset, the process id. | unset (`p<pid>`) | 1-64 of `A-Z a-z 0-9 _ . -`, another value is warned and the process id used | developer | `libr4d/r4d_ar_entry.hip:916` |
| `BRILLIANCE_PPC` | Override `process-per-card` when running Radiance directly. Use `1` for one worker per card or `0` for one process. The launcher clears inherited values. Use `-Ppc` or set the policy in YAML. | unset (the profile's `process-per-card`, `auto` settles it here for the processes it starts) | `1` \| `on` \| `true` \| `0` \| `off` \| `false`, another value is warned and ignored | operator | `core/ppc/job.cpp:74` |
| `BRILLIANCE_PPC_PIN_LIMIT_GIB` | The process-per-card job pin limit. With `ppc-pin-limit-gib` the lower wins, and it only lowers | unset | GiB above 0 | operator | `core/ppc/job.h:78` |
| `BRILLIANCE_PPC_RAM_FLOOR_GIB` | Raises the process-per-card job's host-RAM floor — the ranks' combined host peak must leave this much Available. A lower value is warned and ignored | 6 | GiB, 6 or more | operator | `core/ppc/job.h:80` |
| `BRILLIANCE_PPC_RING_MIB` | The size of each follower's step-command ring in the job's control section | 4 | 1-256 | developer | `core/ppc/job.h:82` |
| `BRILLIANCE_PPC_LOG` | Where followers' logs go — `<value>.rank<r>.log` | beside the supervisor's log, else `radiance-ppc-<job>` in the working directory | path prefix | operator | `core/ppc/job.h:85` |
| `BRILLIANCE_PLAN_FIGURES` | A `--plan-only` start (one process or each process-per-card rank) writes what it planned (each rank's routed experts by tier, its pool, the admission and the job's verdict) as JSON to `<value>.rank<r>.json`, r the first rank the process holds. `radiance --ppc-advise` reads them (`-Advise` sets it) | unset (nothing written) | path prefix | launcher | `core/ppc/advise.h:29` |
| `BRILLIANCE_PPC_HOSTCOLL_MIB` | The host backend's cross-process collective slots in a process-per-card job (the CPU test loop) — MiB a rank of `Local\Brilliance-<job>-hostcoll`. A larger operand is refused by name | 32 | MiB | developer | `libref/ref_collective.cpp:121` |
| `BRILLIANCE_PPC_RANK`, `BRILLIANCE_PPC_WORLD`, `BRILLIANCE_PPC_SUPERVISOR` | Set by the process-per-card supervisor for each rank process — its rank, the world, and the supervisor's process id the rank watches (it leaves on its own when the supervisor is gone). Not for operators | unset | numbers | developer | `core/ppc/job.h:52` |
| `BRILLIANCE_PPC_RANK_CARD` | Set by the process-per-card supervisor for each rank process — the number the configuration has for its card, which the process itself sees as card 0. `card-headroom-mib` and `cards` are read by it. Not for operators | unset | a card number | developer | `core/ppc/job.h:57` |
| `BRILLIANCE_PPC_CARDS`, `BRILLIANCE_PPC_USABLE` | Set by the process-per-card supervisor for each rank process — the card each process of the job holds, and the cards the job could use, as the configuration numbers them. Not for operators | unset | card numbers, comma separated | developer | `core/ppc/job.h:61` |
| `BRILLIANCE_PPC_SHAPE` | Set by the first process for the one that serves — why the server has one process or one a card, in words, for `/server_info`. Not for operators | unset | text | developer | `core/ppc/job.h:72` |
| `BRILLIANCE_PPC_STAYED` | Set by a first process that began as the one-process server and went on as the supervisor — what it still holds of each card and what else its free reading accounted for, for each rank's plan. Not for operators | unset | `PCI-address=held/other;...`, bytes | developer | `core/ppc/job.h:75` |
| `BRILLIANCE_PPC_PLANS` | `0` neither reads nor writes the plan figures that `process-per-card: auto` keeps in `%LOCALAPPDATA%\Brilliance\plans`. Deleting the folder forgets them | unset (kept) | `0`, anything else keeps them | operator | `core/ppc/job.h:77` |
| `BRILLIANCE_PPC_MODELS` | Set by the process-per-card supervisor for each rank process — where each model that the configuration names by Hugging Face repository is on this disk. The supervisor checks for a download once, before the ranks start. Not for operators | unset | lines of model, repository and path | developer | `core/ppc/job.h:66` |
| `BRILLIANCE_PPC_STOP_GRACE_MS`, `BRILLIANCE_PPC_ABORT_GRACE_MS` | How long the supervisor waits for the other ranks after rank 0 leaves (stop) or after the job's abort. A stop not obeyed within its grace becomes the abort, with the abort's grace. A rank still running after that is ended by the last resort (`BRILLIANCE_PPC_LAST_RESORT`). The abort grace is above libr4d's 30 s bounded collective wait and below a rank's own 45 s exit bound | 40000, 40000 | 100-3600000 | developer | `core/ppc/supervise.cpp:413` |
| `BRILLIANCE_PPC_LAST_RESORT` | What the process-per-card supervisor does with a rank still running after its graces — on, it saves the rank's stacks (`brl-stacks`, to `<log base>.rank<r>.stacks.txt`), ends the rank's job object (exit code 3) and prints the post-checks (the cards' power and voltage settings, `device_test` on that card). Off, it reports the rank and leaves it running. A rank still running 45 s after its job's abort ends itself only when on. No launcher or model changes it | on | `on` \| `off` (`0`, `false`, `no`) | operator | `core/ppc/life.cpp:248` |
| `BRILLIANCE_PPC_EXIT_GRACE_MS` | How long a process-per-card rank may stay after its job's abort or its supervisor's death before it ends itself (exit code 3, longer than the supervisor's abort grace, so a living supervisor's last resort comes first) | 45000 | 0-3600000 | developer | `core/ppc/life.cpp:254` |
| `BRILLIANCE_PPC_TEST_FAIL` | A test hook — `<rank>:<step>` (a bare `<step>` — rank 1) makes that follower fail its step cooperatively, as a step error would, so the job's abort is seen end to end. `<rank>:follow` makes it give up between its start and its first step instead. Rank 0 is refused. Not for serving | unset | `<rank>:<step>` or `<rank>:follow`, rank 1-7 | developer | `core/ppc/life.cpp:394` |
| `BRILLIANCE_PROBE_TIMEOUT_MS` | How long the supervisor waits for its device probe. A probe that does not answer is reported and left running | 60000 | 100-3600000 | developer | `core/ppc/supervise.cpp:1490` |
| `BRILLIANCE_TEST_PPC_FAIL_LAUNCH` | Test hook — the supervisor fails to start this rank, to exercise the abandoned launch | unset | a rank | developer | `core/ppc/supervise.cpp:1793` |
| `BRILLIANCE_AR_RESEND` | Disable retry of lost host-collective writes with `0`. A lost write then stops the server with status 70. | on | `0`/`off` (off), anything else on | developer | `libr4d/r4d_ar_entry.hip:4602` |
| `BRILLIANCE_AR_RESEND_MAX` | re-send requests for one block of one launch before the collective gives up | 8 (the kernel's) | 1-64 | developer | `libr4d/r4d_ar_entry.hip:1858` |
| `BRILLIANCE_AR4_SHARD_WEIGHTS` | Divides the reduction work for large TP4 two-shot exchanges. `auto` reuses the engine's serial measurements when available and otherwise uses the library probe. If two or three ranks reach at least 80% of the fastest measured rate, they share the reduction equally. For example, 13/26/26/13 GB/s gives `0,1,1,0`. One qualifying rank, four qualifying ranks or an unknown rate keeps the split even. The `four-rank two-shot` log explains the choice. Explicit weights override automatic selection. Messages below `BRILLIANCE_AR4_MIN_ELEMS` or too large for the weighted slot use equal shares. The coded path with `BRILLIANCE_AR_RESEND=0` bypasses weighting. Reduction order, expert ownership and the small fused decode exchange stay unchanged. | `auto` | `auto` \| `off`/`even` \| four weights in rank order (`1,1,1,0`) \| `bus:weight` for every card (`3:1,9:1,6:1,32:0`). Invalid values stop the load. | operator | `libr4d/r4d_ar_entry.hip:1369` |
| `BRILLIANCE_AR4_MIN_ELEMS` | four-card messages under this many elements keep even shares whatever `BRILLIANCE_AR4_SHARD_WEIGHTS` says | 262144 (above every decode and verify message) | whole number, anything else stops the load by name | developer | `libr4d/r4d_ar_entry.hip:1373` |
| `BRILLIANCE_AR4_LEAN` | `1` runs the four-card host one-shot all-reduce without the re-send's acknowledgement — a damaged push is recovered from the redundant copies every push writes, and the collective still stops (status 70) when all copies are bad. Measured no faster on Mistral Medium 3.5 | off | 1, on | developer | `libr4d/r4d_ar_entry.hip:4637` |
| `BRILLIANCE_AR4_LEAN_SPIN` | With the lean four-card kernels (`BRILLIANCE_AR4_LEAN` or mistral3's junction), `1` polls the handshake without the short sleep. Measured no faster | off | 1, on | developer | `libr4d/r4d_ar_wide_host.hip:561` |
| `BRILLIANCE_FILE_WHOLE_ROWS` | Set the rows per expert at which prefill reads whole routed file-tier experts ahead of the router counts. Requires fixed placement and all file-tier experts in the RAM store (`expert-ram-mib`). Output stays the same. On 2026-12-01, setting 8 (from 410 rows on ERNIE-5.5) slowed four-card prefill by 13% against the default. | 64 | 1-1024, anything else is 64 with a warning | developer | `core/place/stager.cpp:477` |
| `BRILLIANCE_STAGE_MIN_TOKENS` | Stage pooled experts on the GPU for prompt steps of at least N tokens. This avoids direct reads over the link (TP2 hang workaround, SUPPORT known issue 1). | unset (nothing changes) | 1 up to the arming size | developer | `core/engine_bringup.cpp:7468` |
| `BRILLIANCE_LOAN_LOG` | What each rank logs when the experts give lent card memory back to the KV cache or the activation arena. `1` — the loan, the slots, where each expert went. `2` also compares the bytes, which slows each take-back. `3` also fills the emptied slots with NaN bytes, so that a read of memory nobody wrote shows. Output does not change | unset (nothing logged) | 1-3 | developer | `core/place/mover.cpp:4055` |
| `BRILLIANCE_PPC_SEAM` | `1` runs a multi-card model through the process-per-card seam (PPC-1's in-process seam) in one process — rank 0 stages each step and its sampler once, and each follower applies the step's commands (`core/ppc/wire.h`) on its own thread. Output is the threaded engine's. With one card nothing crosses and the start log says so. Refused at startup, by name, with `p2p: on` | unset (off) | `1` \| `0` | developer | `core/engine.cpp:6562` |
| `BRILLIANCE_PUSH_PACE` | Submits around the two-rank host push on steps under 1,024 tokens — N device launches after it each submitted on their own. A trailing `g` (`64g`) treats the gather push the same (a TP2 hang stopgap under test) | unset (off) | 1-4096, optional `g` | developer | `core/runtime/issue.cpp:378` |
| `BRILLIANCE_LANE1_PRIORITY` | Set `high` for the second stream on each card, used by ERNIE-5.5 pipelined prefill and other overlapping collectives. RadianceErnie55 PR #15 and Radiance PR #1221 make this the default to let small reductions run ahead of lane 0 compute. Only queue priority changes. Join ordering stays intact. Windows HIP accepted priorities but ignored them in measurements, with no speed gain. | `normal` | `high` \| `1` \| `on` \| `normal` \| `0` \| `off`, another value is warned and ignored | developer | `core/runtime/ctx.cpp:1149` |
| `BRILLIANCE_PUSH_SHADOW` | With the stall diagnostics on, a shadow of every pushed word (`full`) or a 32-bit hash per word (`hash`) | off | `full` \| `hash` | developer | `libr4d/r4d_ar_entry.hip:109` |
| `BRILLIANCE_AR_INJECT` | Fault injection into the host collectives — `<op>:<mode>:<every>[:<rank>]` (op hc, ghc, exact, gather, wht6, hc6, ghc6, mode lose, dup, stuck, noflag, ctl-flag, pair, late, ctl-ack, ctl-rq, op arnorm (the fused norm's all-reduce) or arnorm8 (the int8 sandwich-norm junction's), which have the loud stop only, with lose, dup, stuck, noflag or ctl-flag). Logged as a W line. An S (stress) run only, never on a server people use. A `stuck` mode can stop the server. | unset (off) | the spec above, `0`/`off` off | developer | `libr4d/r4d_ar_entry.hip:4492` |
| `BRILLIANCE_AR_INIT_INJECT` | Simulate out of memory in each new libr4d collective build on one rank. Use `1:seq` after the mailbox, before the sequence counters, `1:ready` after all allocations, or `1:published` between the two barriers (one process without mailbox sections only). Read once at plugin open. Invalid values warn and leave it off. Use a fresh process for each setting. No extra memory pressure. | unset (off) | `<rank>:<point>`, rank 0-7, point `seq`, `ready` or `published`. Empty, `0` and `off` disable it | developer | `libr4d/r4d_ar_entry.hip:1547` |
| `BRILLIANCE_TEST_COLL_FAULT` | The fault poll's test stand-in — `N` or `N:late` raises a collective fault at step N. Host backend only. Ignored with a warning on a card. | unset | `N` \| `N:late` | developer | `core/engine.cpp:3240` |
| `BRILLIANCE_TEST_COLL_INIT_NOMEM` | The test stand-in for a collective whose init cannot allocate its scratch — that rank's host collective inits (libref) report out of memory, as libr4d's and libhalo's do on a card. In one process the other ranks' report a state error, as libr4d's peers do. Read only with `BRILLIANCE_DEVICE=host`. Ignored with a warning otherwise. Not for serving | unset | a rank, 0-7 | developer | `libref/ref_collective.cpp:351` |
| `BRILLIANCE_SLOG_LAUNCHES` | `1` logs every launch by name with a completion mark behind it (the stall diagnostics). It also changes submission (every launch submitted on its own), which suppresses the TP2 hang. Slower. | off | not `0` | developer | `libr4d/r4d_ar_entry.hip:2197` |
| `BRILLIANCE_SLOG_MARK` | With `BRILLIANCE_SLOG_LAUNCHES`, how a launch's completion is marked — `event`, `write` (a stream write of a serial into pinned memory), or `off` (names only) | event | `event`/`1` \| `write` \| anything else is off | developer | `win/brt/hip_device.cpp:2106` |
| `BRILLIANCE_STOP_LOG` | The stop journal — a file, or an existing folder (then `radiance-stop-<pid>.log` in it). Each stop step is written through to disk before the stop goes on, so after a hard lock the file shows the last finished step. Nothing is written while the server serves. Check a journal with `win/tools/stop_log_check.py`. See SUPPORT.md, "Stopping a multi-card server". | unset (off) | a file or folder path | operator | `core/util/stoplog.cpp:237` |
| `BRILLIANCE_STALL_CAPTURE` | `1` records each launch so that the stall watch can capture the device state when a stall is seen | off | the `env_on` rule | developer | `libr4d/r4d_ar_entry.hip:2210` |
| `BRILLIANCE_STALL_BEACONS` | The stall watch's progress beacons — one behind every Nth op on a stream. `0` turns them off, and then a step that keeps a card busy past 5 s reads as a stall. | 64 | 0-1000000 | developer | `win/brt/hip_device.cpp:1548` |
| `R4D_AR_MAX_BLOCKS` | Caps the blocks one all-reduce launch uses in libr4d (two engines on shared cards) | unset (the library's own) | whole number below the design count | developer | `libr4d/r4d_ar_entry.hip:1661` |
| `HALO_AR_MAX_BLOCKS` | Lower the block cap for libhalo all-reduce launches. Has no effect on the RDNA 4 package. | library default | positive integer below the design count | developer | `kernelcommon/rad_ar_entry.h:637` |
| `R4D_AR4_SHARD_WEIGHTS` | stock's diagnostic override of the four-rank shard table (`w0,w1,w2,w3`), which its selftest sets to force the weighted two-shot. On Windows, libr4d reads `BRILLIANCE_AR4_SHARD_WEIGHTS` instead, and the selftest cases that set this one need a peer path, so they skip | unset | four comma-separated weights | developer | `kernelcommon/rad_ar_entry.h:439` |

### Memory and loading diagnostics

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_NGRAM_WARM_IO` | How `ngram-warm` reads the table, for a measurement — `io=pread\|handle\|prefetch,readers=N,piece=SIZE` (any subset) | the built-in reader | readers 1-64, piece 1 MiB-1 GiB (K, M, G suffixes), a bad value is warned and ignored | developer | `core/engine_load.cpp:3027` |
| `BRILLIANCE_NGRAM_PREFETCH` | `off` turns off the Windows prefetch of the disk-tier n-gram table's rows (each gather's rows read in together with `PrefetchVirtualMemory`, the next chunks' by a read-ahead thread. DeepSeek's Engram lookups likewise) — the gather as before, a page fault per cold row. For a measurement | on | `off`, `0`, `no`, `false` turn it off | developer | `libavx/avx_ngram.cpp:1624` |
| `BRILLIANCE_DEBUG_WEIGHTS_MIB` | Lowers every rank's VRAM weights pool to N MiB, so experts spill to the host pool and file tier (a test knob, warned) | unset | MiB above 0 | developer | `core/engine_bringup.cpp:5680` |
| `BRILLIANCE_XTRACE_EVENTS` | Each rank's mover traces expert evictions, drops, rollbacks and subsequent file reads or RAM copies. It keeps the first N records and counts later events. The 64 MiB limit per mover includes the per-expert table, so the actual capacity can be smaller. The startup log reports that capacity. An invalid count or a table that cannot fit triggers a warning and leaves tracing off. Loading and placement continue unchanged. The trace excludes load-time RAM-store reads and memory-mapped access. Set `BRILLIANCE_XTRACE_FILE` to save it | unset (off) | 1-16777216, decimal digits only (no sign, space or suffix) | developer | `core/place/mover.cpp:1095` |
| `BRILLIANCE_XTRACE_FILE` | With `BRILLIANCE_XTRACE_EVENTS` enabled, each mover writes `PATH.p<pid>.s<start ms>.m<instance>.r<rank>.d<device>.tsv` at teardown. The file lists totals, read causes, gaps, comparisons with mover counters and one row per retained event. The directory must exist. A name collision triggers a warning and leaves the existing file intact. A process that exits without teardown leaves no trace file | unset (kept in memory only) | path prefix | developer | `core/place/mover.cpp:5157` |
| `RADIANCE_DEBUG_SKIP_OPS` | A timing ablation — ops with these names are skipped on decode-height steps. **The output is wrong while it is set**. For measuring only | unset | op names separated by `,` `+` or `;` | developer | `core/runtime/issue.cpp:399` |
| `RADIANCE_DEBUG_LOAD_EVERY_MIB` | A load progress note every N MiB read | 8192 (8 GiB) | MiB above 0 | developer | `core/engine_load.cpp:1625` |
| `RADIANCE_TRACE_ALLOC` | Logs every device allocation of at least N bytes | unset (off) | bytes, 0 and up | developer | `core/device/dispatch.cpp:291` |
| `RADIANCE_DEBUG_POISON_ALLOC` | Fills every new device allocation with this byte, to find reads of unwritten memory | unset (off) | 0-255 | developer | `core/device/dispatch.cpp:302` |
| `RADIANCE_DEBUG_POISON_RANGE` | With `RADIANCE_DEBUG_POISON_ALLOC`, only the allocations with ordinals in [lo, hi) | the whole run | `lo:hi`, 0 <= lo < hi (else the process aborts) | developer | `core/device/dispatch.cpp:318` |

### HIP runtime (read by AMD's runtime)

Radiance supplies the first five values only if unset, before the runtime
starts. It logs the remaining values under `device: HIP runtime settings in this process`.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` | The share of a card one allocation may take. radiance's pools are single large allocations | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:221` |
| `GPU_SINGLE_ALLOC_PERCENT` | As above, for a single allocation | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:222` |
| `GPU_MAX_HEAP_SIZE` | The heap share of a card | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:223` |
| `PAL_DISABLE_SDMA` | `1` turns off the SDMA copy engines (a gfx1201 copy-ordering bug, rocm-systems#12571). `BRILLIANCE_SDMA=1` keeps them. | 1 (set by radiance unless `BRILLIANCE_SDMA` is on) | `0` \| `1` | developer | `win/brt/hip_device.cpp:230` |
| `GPU_RESOURCE_CACHE_SIZE` | PAL's cache of freed allocations. Radiance turns it off so freed VRAM is free at once (reload, park) | 0 (set by radiance) | bytes | developer | `win/brt/hip_device.cpp:264` |
| `GPU_MAX_HW_QUEUES` | Hardware queues per card. The selftests raise it to 16 for eight ranks on one card. | the runtime's | whole number | developer | `libr4d/r4d_selftest.cpp:52569` |
| `GPU_FLUSH_ON_EXECUTION` | The runtime submits after every launch. Logged only | the runtime's | `0` \| `1` | developer | `win/brt/hip_device.cpp:262` |
| `AMD_OPT_FLUSH` | A runtime flush mode. Logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:262` |
| `AMD_SERIALIZE_KERNEL` | The runtime serialises kernels. Logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:262` |
| `AMD_SERIALIZE_COPY` | The runtime serialises copies. Logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:263` |
| `AMD_DIRECT_DISPATCH` | The runtime's direct dispatch. Logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:263` |
| `HIP_VISIBLE_DEVICES` | The cards HIP shows the process, by HIP index. Choose cards with `-Bus` (by PCI bus) instead. HIP's numbering changes across boots, and `-Env` refuses this name. Radiance sets `-1` itself for `BRILLIANCE_DEVICE=host`. | unset, the launcher sets every discrete card | HIP indices, comma-separated, `-1` none | operator | `core/entry/preflight.cpp:35` |
| `ROCR_VISIBLE_DEVICES` | ROCm's device mask on Linux. Named in the diagnostics report only | unset | the runtime's | developer | `core/diag/diagnose.cpp:1079` |
| `CUDA_VISIBLE_DEVICES` | The selftest's fallback when `HIP_VISIBLE_DEVICES` is unset | unset | indices | developer | `libr4d/r4d_selftest.cpp:52142` |

### Radiance engine (from upstream)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_HOME` | The plugin home (kernels, architectures, quantizers) when `radiance-home:` is not set | the home beside the executable — `share\radiance` in a package, `radiance_home` in a build tree | folder | developer | `core/config.cpp:2299` |
| `RADIANCE_KERNELS` | The kernel libraries to load when `kernels:` is not set, first wins | every library found | names separated by `,` or `:` | developer | `core/config.cpp:2292` |
| `RADIANCE_LOG` | The starting log level. The YAML's `server.log` takes over once the file is read | info | `error` \| `warn` \| `info` \| `debug` \| `trace` | operator | `core/util/rad_util.cpp:32` |
| `RADIANCE_LOG_STEPS` | One log line per step — its phase and each sequence's slot, query length and context | off | set (any value) | developer | `core/engine.cpp:3594` |
| `RADIANCE_PROFILE_EVERY` | With `profile-ops`, profile one step in N | 32 | whole number above 0 | developer | `core/engine.cpp:2696` |
| `RADIANCE_MOE_IQR_YFAST` | Set the dispatch order for routed IQR GEMM (upstream PR #1225). Placing the expert on the fast grid axis groups weight tiles from one run. Arithmetic stays unchanged. | 1 | `0` off \| `1` the prefill map \| `2` prefill and every decode launch \| `3` prefill and the decode band's run map | developer | `libr4d/r4d_moe_iqr.hip:1385` |
| `RADIANCE_REL_COMPACT_MIN` | For Inkling 2's relative attention, the fewest workgroups of the compact long-verify form | the card's WGP count (32) | whole number above 0 | developer | `libr4d/r4d_attn_rel.hip:2162` |
| `RADIANCE_REL_VARIANT` | For Inkling 2's relative attention, force a split variant | 0 (the measured choice) | 0 to 3 | developer | `libr4d/r4d_attn_rel.hip:2179` |
| `RADIANCE_TUNE` | Pins kernel tuning axes without a rebuild — `op:key=value[,key=value][;op:...]`. An axis a kernel does not offer stops startup. | unset | the spec above | developer | `core/plugin/select.cpp:396` |
| `RADIANCE_HOST_DEVICES` | Fakes N devices on the host backend, to test tensor parallel without cards | 1 | 1 up to the fake-device limit | developer | `core/device/host.cpp:340` |
| `RADIANCE_HOST_VRAM_MIB` | The host backend's fake per-device VRAM | half of RAM, split over the fake devices | MiB | developer | `core/device/host.cpp:376` |
| `RADIANCE_PINNED_NUMA_NODE` | `memory.pinned-numa-node` for a tool that reads no YAML. On Windows, no effect (Linux AQL backend only). | unset | node number | developer | `core/device/aql.cpp:5749` |
| `RADIANCE_PINNED_NUMA_POLICY` | `memory.pinned-numa-policy` for a tool that reads no YAML. On Windows, no effect (Linux AQL backend only). | prefer | `prefer` \| `bind` | developer | `core/device/aql.cpp:5779` |
| `RADIANCE_DF2_LAWLESS` | With DFlash2 and `draft-depth: adaptive`, verify this many drafts on greedy rows. When the draft law ends mid-block, keep at least this many and all drafts selected by the depth rule. Greedy output remains the target argmax. Other drafters warn and ignore this option. From upstream #898 (vick2djax), opt-in. Qwen4-35B-A3B with DFlash2 on one card at greedy n = 4 measured −9.5% for one stream and +8–12% for four to eight. | unset (the whole block) | 1 to 15 | developer | `core/engine_draft.cpp:258` |
| `RADIANCE_CPU_TAIL` | Compute eligible pooled experts on the CPU alongside the GPU (`docs\CPU-TAIL.md`). Requires a CPU kernel for the expert format. Ignored in deterministic mode. Experimental and unmeasured on Windows. | off | `1` | developer | `core/engine_bringup.cpp:7595` |
| `RADIANCE_CPU_TAIL_THREADS` | CPU-tail workers per rank | 7 | 1 to 32 | developer | `core/runtime/cputail.cpp:1139` |
| `RADIANCE_CPU_TAIL_CPU0` | First logical CPU for worker affinity. Rank r starts at `CPU0 + r * threads`. | automatic by topology | CPU number (0 to 63 on Windows) | developer | `core/runtime/cputail.cpp:772` |
| `RADIANCE_CPU_TAIL_CORES` | Select efficiency or performance cores using Linux sysfs topology. Linux only. | `e` | `e` or `p` | developer | `core/runtime/cputail.cpp:640` |
| `RADIANCE_CPU_TAIL_ISA` | Select a CPU-tail kernel. `avx2` uses AVX-VNNI and `avx2-plain` needs no VNNI. Only some formats have a scalar kernel. | auto | `avx512`, `avx2`, `avx2-plain` or `scalar` | developer | `core/runtime/cputail.cpp:496` |
| `RADIANCE_CPU_TAIL_MAX` | Maximum CPU jobs per layer. The GPU handles the rest. | 128 | 0 to 128 | developer | `core/runtime/cputail.cpp:1140` |
| `RADIANCE_CPU_TAIL_CHECK` | With the CPU tail, the card computes the tail experts too and the merge compares them by value | off | `1` | developer | `core/runtime/cputail.cpp:1141` |
| `RADIANCE_CPU_TAIL_IDLE_MS` | With the CPU tail, idle time before the workers sleep | 50 | milliseconds | developer | `core/runtime/cputail.cpp:1142` |
| `RADIANCE_CPU_TAIL_WATCHDOG_MS` | How long to wait for int8 CPU jobs before the GPU recomputes them. | 2000 | 1 to 5000 ms | developer | `core/runtime/cputail.cpp:1145` |
| `RADIANCE_CPU_TAIL_RESCUE` | Allow CPU-tail execution for IQR-V4 trellis and MXFP4 experts without GPU recomputation. A timeout fails all running requests and clears the prefix cache. | off | `1` | developer | `core/runtime/cputail.cpp:1147` |
| `RADIANCE_CPU_TAIL_RESCUE_MS` | Wait limit for CPU-tail formats without GPU recomputation. Values are clamped to the range shown. | 5000 | 1 to 5000 ms | developer | `core/runtime/cputail.cpp:1157` |
| `RADIANCE_CPU_TAIL_MAX_TIMEOUTS` | With the CPU tail, watchdog events before the tail switches itself off | 3 | whole number above 0 | developer | `core/runtime/cputail.cpp:1146` |
| `RADIANCE_CPU_TAIL_TEST_STALL` | Stall rank 0's workers once at this layer to exercise timeout handling (tests only). | off | layer number | developer | `core/runtime/cputail.cpp:1143` |
| `RADIANCE_CPU_TAIL_TEST_STALL_AFTER` | Minimum layers processed before the one-time test stall. | 20000 | nonnegative integer | developer | `core/runtime/cputail.cpp:1144` |

### Radiance Looper (the `share\radiance-looper` plugin home only)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_LOOP_ADAPTER` | The Looper build only (`share\radiance-looper`, `docs/LOOP.md` in the source) — a Flash-Next looped adapter for a model whose YAML sets no `looper-mode`. `off` or `none` keeps the stock program | unset | `.safetensors` file \| `off` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:36` |
| `RADIANCE_HC_CASCADE_ADAPTER` | The Looper build only — an HC-Cascade adapter for a model whose YAML sets no `looper-mode` (`docs/HC-CASCADE.md` in the source). `off` or `none` keeps the stock program | unset | `.safetensors` file \| `off` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:37` |
| `RADIANCE_LOOP_PASSES` | With `RADIANCE_LOOP_ADAPTER`, passes through the looped block (`looper-passes` in YAML). 1 is the stock graph | 2 | 1 to 8 | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:44` |
| `RADIANCE_LOOP_ONEPASS` | Load a one-pass adapter and run its LoRAs on the single pass. With the option off, one pass uses the stock graph. | 0 | `1` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:114` |
| `RADIANCE_LOOP_BLOCK_PASSES` | Set pass counts separately for each looped block of the adapter. | unset | comma-separated, 1 to 8 each | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:82` |
| `RADIANCE_LOOP_V4` | Forces the v4 adapter math on or off, whatever the sidecar says (testing both on one file) | the sidecar's `delta_rms_match` | `0` \| `1` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_adapter.cpp:209` |
| `RADIANCE_LOOP_TMAX` | Overrides the adapter's slot cap (`t_max`) | the adapter's | whole number | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_adapter.cpp:501` |
| `RADIANCE_LOOP_FUSED_ROWS` | Steps of at most this many rows use the loop's one-launch fused forms. `0` turns them off | 64 | 0 up to the batch | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:237` |
| `RADIANCE_LOOP_CVEC` | `pass0` applies control vectors on the first pass only | every pass | `pass0` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:240` |
| `RADIANCE_LOOP_TAPS` | Use `pass0` to read activation taps from the first pass. | the last pass | `pass0` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:242` |
| `RADIANCE_LOOP_PREFILL` | How prompt prefill runs the loop — `off`/`0` one row at a time, `sites` or `mixer` one wide form only | both wide forms | `off` \| `sites` \| `mixer` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:244` |
| `RADIANCE_LOOP_ABLATE` | Leaves parts of the loop out (`lora`, `fuse`, `mix`, `route`). The output is wrong. Timing runs only | unset | names, any separator | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:60` |
| `RADIANCE_LOOP_DUMP` | Writes the loop's intermediate tensors for the first steps to this folder | unset (off) | folder | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:1090` |
| `RADIANCE_LOOP_DUMP_STEPS` | With `RADIANCE_LOOP_DUMP`, the steps written | 4 | whole number | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:1136` |

### RadianceOpenCast

For a GPU model with CAST support, put `opencast` first in the profile's `server.kernels` list.
Generate the shim in the active package folder using bundled Python.

```powershell
.\runtime\python\python.exe -I -B share\radiance-opencast\python\ocast_cli.py emit-shim model.ocast -o model.shim.gguf
```

Set `control-vector: on` and `control-vector-file:` to the full path of
`model.shim.gguf` under the model. Keep `model.shim.json` beside it. Set the environment before
starting the launcher. Use one matching model per process and restart to change bundles or profiles.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `OPENCAST_BUNDLE` | The trusted bundle from which the GGUF/JSON shim was made. An unreadable or incompatible bundle stops plugin loading | unset (no bundle) | `.ocast` path | operator | `plugin/opencast/src/opencast_plugin.cpp:457` |
| `OPENCAST_PROFILE` | Select a profile inside that bundle when the plugin opens. An unknown name is refused | unset (bundle default) | profile name | operator | `plugin/opencast/src/opencast_plugin.cpp:459` |

### ERNIE-5.5 switches (from RadianceErnie55)

Brilliance carries these startup switches and their defaults from Code000-211's
RadianceErnie55 fork. `RADIANCE_MLA_PROJECT_WMMA` is a Brilliance opt-in.
Two upstream switches have no effect here. `RADIANCE_ERNIE_XP` controls
next-layer expert prefetch and `RADIANCE_ERNIE_AR2_MHC_POST` controls
two-rank push-first all-reduce. Neither feature was ported.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_ERNIE_PIPE` | For ERNIE-5.5, the two-piece pipelined prefill (each prompt step of 128 tokens or more split in two, one piece's all_reduce on lane 1 beside the other's compute, through the same exact collectives). Off unless set (Brilliance — RadianceErnie55 turns it on at two and four cards. On the test machine its greedy output left the unpiped path's at a 9,240-token prompt, so it stays an opt-in) | off | `0` \| `1` | operator | `arch/ernie55/ernie55.cpp:65` |
| `RADIANCE_ERNIE_PIPE_MIN` | For ERNIE-5.5 pipe, the fewest rows either piece may have | 1024 | rows | developer | `arch/ernie55/ernie55.cpp:69` |
| `RADIANCE_ERNIE_PIPE_ROWS` | For ERNIE-5.5 pipe, the first piece's rows (rounded up to 64) | half the step | rows | developer | `arch/ernie55/ernie55.cpp:74` |
| `RADIANCE_ERNIE_PIPE_LANE` | For ERNIE-5.5 pipe, `0` issues both pieces on lane 0 | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:85` |
| `RADIANCE_ERNIE_PIPE_MIN_TOK` | For ERNIE-5.5 pipe, the shortest prompt step that is pipelined | 128 | 128-65536 | developer | `arch/ernie55/ernie55.cpp:1457` |
| `RADIANCE_ERNIE_DEEP_PIPE` | For ERNIE-5.5 pipe, carry the two pieces through every layer's attention-to-FFN hand-off. `0` joins them at each layer | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1535` |
| `RADIANCE_ERNIE_MOE_HALF_PASS` | For ERNIE-5.5 pipe, size the MoE pass for half the step's rows | off | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1248` |
| `RADIANCE_ERNIE_SPLIT_PROJ` | For ERNIE-5.5, split the attention down-projections by rows beside the other piece (always on with an experts-only rank) | off | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1384` |
| `RADIANCE_ERNIE_PERSIST_SHRINK` | For ERNIE-5.5, keep the final hidden state and the drafter's taps in the transient arena, which shrinks with the step. `0` keeps them persistent | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:263` |
| `RADIANCE_ERNIE_ARENA_PACK` | For ERNIE-5.5, pack the layer wires into the shared arena. `0` gives each its own buffer | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:284` |
| `RADIANCE_ERNIE_FFN_SKIP_BF16` | For ERNIE-5.5, leave out the FFN input's bf16 copy where only its quantized form is read. `0` keeps it | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:290` |
| `RADIANCE_ERNIE_INPLACE_Q` | For ERNIE-5.5, the HCA query's norm and rope in place (`hca_q_norm_rope`). `0` keeps a separate raw query | on | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_hca.h:246` |
| `RADIANCE_ERNIE_MULTI_GEMM` | For ERNIE-5.5, fuse the DSA and HCA down-projections into one group-256 multi-GEMM launch for decode. `0` launches them apart (the same sums) | on | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_dsa.h:441` |
| `RADIANCE_ERNIE_MULTI_MAX_M` | For ERNIE-5.5, the most rows the multi-GEMM serves | 32 | 1-64 | developer | `arch/ernie55/rad_block_ernie_dsa.h:122` |
| `RADIANCE_ERNIE_ROUTER_SCATTER_MAX` | For ERNIE-5.5, the most rows the fused router + scatter serves (bit-identical to the two launches) | 1 | 0-64 | developer | `arch/ernie55/rad_block_ernie_moe.h:925` |
| `RADIANCE_ERNIE_DSA_ONLY_I8` | For ERNIE-5.5, opt-in (RadianceErnie55 PR #10), with `kv-cache-dtype: i8`, keep the HCA window and the DSpark drafter's window in bf16 and only the DSA latent cache at int8 | off | `0` \| `1` | operator | `arch/ernie55/rad_block_ernie_dspark.h:353` |
| `RADIANCE_ERNIE_PART_BF16` | For ERNIE-5.5, opt-in (RadianceErnie55 PR #11), exchange the attention partials in bf16 on the exact wire (they are bf16 on a lossy wire anyway). Changes the bits | off | `0` \| `1` | operator | `arch/ernie55/rad_block_ernie_dsa.h:189` |
| `RADIANCE_ERNIE_DSPARK_QTEMP` | For ERNIE-5.5, the DSpark drafter's proposal temperature. A start with a value that is not a positive number is refused | the drafter's own | positive number | developer | `arch/ernie55/ernie55.cpp:830` |
| `RADIANCE_DSPARK_WALK_FORM` | For ERNIE-5.5's DSpark walk, `0` the plain form, else the staged form (the same bits) | 1 | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_dspark.h:648` |
| `RADIANCE_DSA_SCORE_MIB` | For ERNIE-5.5, the DSA score plane's size cap | 64 | 16-512 (MiB) | developer | `arch/ernie55/rad_block_ernie_dsa.h:155` |
| `RADIANCE_MHC_STRIP` | For ERNIE-5.5 pipe, the row strip that keeps each mHC post/pre pair in the Infinity Cache. Below 64 turns strips off | 1024 | rows | developer | `arch/ernie55/ernie55.cpp:1541` |
| `RADIANCE_HCA_SPLITK_WMMA` | For libr4d_ernie55, the HCA attention's multi-row WMMA split-K for 8-64 rows. `0` uses the per-row form | on | `0` \| `1` | developer | `plugin/ernie55/libr4d/r4d_hca.hip:2145` |
| `RADIANCE_HCA_SPLITK_MIN_M` | For libr4d_ernie55, the fewest rows that take the HCA WMMA split-K | 8 | 4-64 | developer | `plugin/ernie55/libr4d/r4d_hca.hip:2149` |
| `RADIANCE_HCA_SPLITS_NUM` | For libr4d_ernie55, the HCA decode's split budget across heads | 512 | 64-2048 | developer | `plugin/ernie55/libr4d/r4d_hca.hip:462` |
| `RADIANCE_MLA_PROJECT_WMMA` | For libr4d_ernie55, opt-in (Brilliance), RadianceErnie55's WMMA prefill form of `mla_project` (16 rows and up). It sums in another order than the row kernels, so it changes bits and is not batch-invariant. Off, ERNIE's DSA keeps the row kernels. Other models use libr4d's `mla_project`, which has no WMMA form | off | `0` \| `1` | developer | `plugin/ernie55/libr4d/r4d_mla.hip:263` |

### Calibration (for converting models)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_CALIB_DIR` | Turns on the calibration tap — activation statistics are written to this folder | unset (off) | folder | developer | `arch/common/rad_arch.h:155` |
| `RADIANCE_CALIB_ROWS` | With the tap on, each tap also keeps a uniform sample of up to this many of its input's rows over the run, written beside its Gram as `rows.r<rank>.<stem>.bin` | unset (off) | whole number, 0 is off | developer | `arch/common/rad_row_reservoir.h:65` |
| `RADIANCE_CALIB_ROWS_EXPERT` | Rows kept per routed expert, from the rows routed to it (`rows.r<rank>.<stem>.<expert>.bin`) | the smaller of `RADIANCE_CALIB_ROWS` and 128 | whole number, 0 turns the per-expert samples off | developer | `arch/common/rad_row_reservoir.h:78` |
| `RADIANCE_CALIB_ROWS_DOWN` | Set `0` to skip sampling each expert's down-projection inputs. For supported experts, `rad-convert --calib-rows` reconstructs them from the gate/up rows. | on | `0` to disable | developer | `arch/common/rad_row_reservoir.h:90` |
| `RADIANCE_CALIB_ROWS_SEED` | Fixes which rows the calibration row sample keeps | 0 | whole number | developer | `arch/common/rad_row_reservoir.h:98` |
| `RADIANCE_CALIB_LAYERS` | The layers the tap records — comma-separated layers and `lo-hi` ranges, for a model calibrated in several runs | every layer | list of layers and ranges | developer | `arch/common/rad_arch.h:168` |
| `RADIANCE_CALIB_TOKENS` | The token count at which the tap writes and switches itself off | 65536 | whole number | developer | `arch/common/rad_arch.h:195` |
| `RADIANCE_CALIB_EXPERTS` | With the tap on, `1` records each routed expert's down-projection Gram even when its scratch is over 4 GiB a rank. `0` never records it | on where the per-expert scratch is 4 GiB a rank or less | `0` \| `1` | developer | `arch/common/rad_block_moe_q.h:2581` |
| `RADIANCE_G3_CALIB_LAYERS` | Gemma 3's calibration slice | every layer | `lo:hi` | developer | `arch/gemma3/gemma3.cpp:708` |
| `RADIANCE_G4_CALIB_LAYERS` | Gemma 4's calibration slice | every layer | `lo:hi` | developer | `arch/gemma4/gemma4.cpp:1848` |
| `RADIANCE_SPARK_CALIB_LAYERS` | Spark 2.5's calibration slice | every layer | `lo:hi` | developer | `arch/spark25_bf16/spark25_bf16.cpp:153` |
| `RAD_LQ_LAPACK` | Set `0` to use GPTQ's own reference loops and bypass LAPACK. | on where OpenBLAS was found | `0` | developer | `libquant/lq_gptq.cpp:339` |
| `RADIANCE_LQ_TCQ_ISA` | The highest instruction set the trellis quantiser uses — the host's best that does not exceed it. Read at each run, another value is logged and means auto | auto | `auto` \| `avx512` \| `avx2` \| `scalar` | developer | `libquant/lq_grid.cpp:1266` |

### Engine debugging (developer only)

Use these only in isolated test processes. Diagnostics can slow the engine
or write large files. `BRILLIANCE_AR_INJECT` can stop a running server and
`BRILLIANCE_AR_INIT_INJECT` can prevent a model from starting.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_HC_GW_FUSE` | Control fused Qwen4 hyper-connection writes | kernel default | 0 or 1 | developer | `plugin/qwen4/libr4d/r4d_hc_bf16.hip:7637` |
| `RADIANCE_Q4_F32_ROUTER` | Select the Qwen4 KTQ float router | plugin default | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:1060` |
| `RADIANCE_Q4_PREFILL_PIPE` | Enable two-stream KTQ prefill on TP2 | off | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:750` |
| `RADIANCE_Q4_PREFILL_WREAD` | Enable fused KTQ prefill writes and reads | on | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:763` |
| `RADIANCE_Q4_SP_HC` | Enable sequence-parallel KTQ hyper-connections | on | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:757` |
| `RADIANCE_DEBUG_CKPT_HASH` | `1` hashes each rank's checkpoint snapshots, to compare builds and drains the streams | off | `1` | developer | `core/engine.cpp:4725` |
| `RADIANCE_DEBUG_CONC_LOG` | Writes the adaptive draft depth's online log to this file | unset | file | developer | `core/engine_draft.cpp:306` |
| `RADIANCE_DEBUG_DRAFT` | Counts why draft rounds were or were not scheduled | off | not `0` | developer | `core/sched/scheduler.cpp:6842` |
| `RADIANCE_DEBUG_ISSUE` | Times weight-table refreshes in the issue path | off | set | developer | `core/runtime/issue.cpp:394` |
| `RADIANCE_DEBUG_JINJA` | Traces every statement of every chat-template render (very verbose) | off | not `0` | developer | `core/text/chat.cpp:141` |
| `RADIANCE_DEBUG_MM_DUMP` | Writes each image's patches and encoder rows as raw bf16 into this folder | unset | folder | developer | `core/engine_mm.cpp:103` |
| `RADIANCE_DEBUG_MM_BUFFERS` | With `RADIANCE_DEBUG_MM_DUMP`, also these named encoder buffers | unset | comma-separated names | developer | `core/engine_mm.cpp:119` |
| `RADIANCE_DEBUG_NEMOTRONH_DUMP` | Writes Nemotron-H's per-layer hidden states into this folder | unset | folder | developer | `arch/nemotronh/nemotronh.cpp:1355` |
| `RADIANCE_LING_DUMP` | Writes the Ling (bailing hybrid) model's per-layer states into this folder | unset | folder | developer | `arch/bailing_hybrid/bailing_hybrid.cpp:1277` |
| `BRILLIANCE_COMPOSER_TEST_CHROME` | Headless Chromium executable for the Windows Dashboard browser tests (chat, click races, model selection) | unset | path | developer | `win/tests/dashboard_qol_test.py:23` |
| `RADIANCE_DEBUG_QSA` | Prints the first few sparse-attention selections and synchronises the stream | off | set | developer | `arch/qwen4exp_fp8/rad_qsa.h:567` |
| `RADIANCE_DEBUG_QSA_EAGER` | The eager sparse-attention sequence, to compare with the fused forms | off | set | developer | `arch/common/rad_arch.h:2099` |
| `RADIANCE_DEBUG_RESID` | Prints the residual stream's statistics (rms, median, max) at each layer and site, once | off | set | developer | `arch/common/rad_arch.h:87` |
| `RADIANCE_DEBUG_ROUTING` | Dumps MoE routing for this layer on the first steps | unset | layer number | developer | `core/runtime/ctx.cpp:879` |
| `RADIANCE_DEBUG_STAGE` | Running means of a draft pass's host time | off | set | developer | `core/engine_draft.cpp:1101` |
| `RADIANCE_DEBUG_TIER_VERIFY` | Verifies the tier executor's replicated copies (a debugging check) | off | set | developer | `core/runtime/tierexec.cpp:106` |
| `RADIANCE_DFLASH_TRACE` | Logs each DFlash drafter pass's kind, positions and token ids | off | set | developer | `core/sched/batch.cpp:1584` |
| `RADIANCE_DUMP_BUF` | At trace log level, these named buffers after each step | unset | comma-separated names | developer | `core/engine_probe.cpp:173` |
| `RADIANCE_DUMP_BYTES` | Bytes of a row the dump reads back | 8192 | whole number | developer | `core/engine_probe.cpp:44` |
| `RADIANCE_DUMP_DIR` | Also writes each dumped buffer to this folder | unset | folder | developer | `core/engine_probe.cpp:78` |
| `RADIANCE_DUMP_HEAD` | The dump prints the first N logits | 0 | 0-4096 | developer | `core/engine_probe.cpp:100` |
| `RADIANCE_DUMP_TOPK` | The dump prints the top K logits | 0 | 0-64 | developer | `core/engine_probe.cpp:125` |
| `RADIANCE_OP_ORACLE` | Runs the named ops' reference kernels beside the device kernels and compares (the op oracle) | unset (off) | comma-separated op names | developer | `core/runtime/oracle.cpp:186` |
| `RADIANCE_OP_ORACLE_FROM` | The first issue the oracle checks | 0 | whole number | developer | `core/runtime/oracle.cpp:199` |
| `RADIANCE_OP_ORACLE_TO` | The issue the oracle stops before | no end | whole number | developer | `core/runtime/oracle.cpp:200` |
| `RADIANCE_OP_ORACLE_MAX` | The most checks the oracle makes | 32 | whole number | developer | `core/runtime/oracle.cpp:196` |
| `RADIANCE_OP_ORACLE_MAXBYTES` | The largest operand the oracle copies | 4 GiB | bytes | developer | `core/runtime/oracle.cpp:198` |
| `RADIANCE_OP_ORACLE_TOL` | The oracle's tolerance | the oracle's own | number | developer | `core/runtime/oracle.cpp:201` |
| `RADIANCE_OP_REPEAT` | Runs each named op's device kernel twice on the same bytes and compares — a determinism check. Overrides `RADIANCE_OP_ORACLE`. | unset (off) | comma-separated op names | developer | `core/runtime/oracle.cpp:184` |
| `RADIANCE_OP_REPEAT_FROM` | The first issue the repeat check runs | 0 | whole number | developer | `core/runtime/oracle.cpp:199` |
| `RADIANCE_OP_REPEAT_TO` | The issue the repeat check stops before | no end | whole number | developer | `core/runtime/oracle.cpp:200` |
| `RADIANCE_OP_REPEAT_MAX` | The most repeat checks | 1000000 | whole number | developer | `core/runtime/oracle.cpp:196` |
| `RADIANCE_OP_REPEAT_MAXBYTES` | The largest operand the repeat check copies | 8 MiB | bytes | developer | `core/runtime/oracle.cpp:197` |
| `RADIANCE_KV_STAGE_TRACE` | One line per pass that staged KV from host memory | off | set | developer | `core/kvstream/stage.cpp:128` |
| `RADIANCE_KV_I4R_ROTATE` | Choose which parts of the i4r or i6r KV cache to rotate across the process. `k` rotates keys only and `none` or `0` disables rotation. | `kv` | `kv`, `k`, `none` or `0` | developer | `abi/rad_kv_i4r.h:135` |
| `RADIANCE_MLA_CONFLICT_STATS` | Collects the MLA attention kernels' conflict statistics | off | not `0` | developer | `plugin/ernie55/libr4d/r4d_mla.hip:1877` |
| `RADIANCE_GDN_ANCHOR` | `1` — anchor state in the gated delta net's recurrent update, for the raw C entry vLLM calls. Radiance itself declares the form as an op parameter, so it has no effect on radiance | off | `1` | developer | `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:1255` |
| `RAD_E2E_STOP_RANK_GATE` | For tests, with the stop journal on, the last rank waits after its first step release until this file exists (15 s at most), so a stop can begin between a release and that rank's wake-up. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | file | developer | `core/engine.cpp:2294` |
| `RAD_E2E_ARENA_BIND_FAIL` | For tests, this rank's first activation-arena level refuses to bind, so every rank must warn and lend nothing. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | a rank | developer | `core/engine_bringup.cpp:3762` |
| `RAD_E2E_HOST_NO_VMEM` | For tests, `1` gives the host backend no virtual memory management, as several cards run by default. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | `1` | developer | `core/device/host.cpp:953` |
| `RAD_E2E_HOST_CARDS_MIB` | For tests, the memory each card of the host backend reports, in MiB by card number, so cards of different capacity can be planned without cards. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset (the backend's own figure) | MiB, comma separated | developer | `core/device/host.cpp:367` |
| `RADIANCE_AQL_STAMP` | Times every dispatch of one pass in N on card 0. No effect in the Windows build — the AQL backend that reads it is Linux's. | 0 (off) | whole number | developer | `core/device/aql.cpp:3145` |
| `RADIANCE_AQL_STAMP_OUT` | Where `RADIANCE_AQL_STAMP` writes. No effect in the Windows build — the AQL backend that reads it is Linux's. | `/tmp/radiance-stamps-<pid>.csv` | file | developer | `core/device/aql.cpp:3147` |
| `RADIANCE_AQL_CHAIN_FENCE` | `1` keeps the fence on chained dispatches. No effect in the Windows build — the AQL backend that reads it is Linux's. | off | `1` | developer | `core/device/aql.cpp:1614` |
| `RADIANCE_AQL_HOST_CHAIN` | `1` lets launches chain on a queue whose argument ring is in pinned host memory (off there by default every chained add and spin would cross the link). No effect in the Windows build — the AQL backend that reads it is Linux's. | off | `1` | developer | `core/device/aql.cpp:2464` |
| `RADIANCE_AQL_CHAIN` | Disable chaining at the AQL stream layer while retaining kernel arguments in VRAM. Linux AQL only. | on | `0` to disable | developer | `core/device/aql.cpp:6339` |
| `RADIANCE_NO_STAGER_STREAM` | Disable the dedicated staging stream on a backend that supports it. The Windows native HIP backend uses its existing transfer stream. | off | `1` | developer | `core/place/mover.cpp:1130` |
| `RADIANCE_AQL_HOST_KARGS` | Keeps the kernel-argument ring in pinned host memory. No effect in the Windows build — the AQL backend that reads it is Linux's. | the backend's choice | `0` \| `1` | developer | `core/device/aql.cpp:512` |
| `RADIANCE_DEBUG_ORACLE_MODE` | A drafting test — the scheduler feeds the drafter an oracle of the plain run's tokens, corrupted as the mode says. The text must stay the plain run's | unset | miss \| right \| wrong \| random \| close \| close2 \| after | developer | `core/sched/scheduler.cpp:425` |
| `RADIANCE_HEAT_DECAY` | For expert heat (placement), the per-step decay of an expert's routing heat | built in | number >= 0 | developer | `core/engine_load.cpp:2358` |
| `RADIANCE_HEAT_HYSTERESIS` | For expert heat, how much hotter a candidate must be than the expert it would replace | built in | number >= 0 | developer | `core/engine_load.cpp:2359` |
| `RADIANCE_HEAT_MIN_GAIN` | For expert heat, the smallest expected gain a promotion must show | built in | number >= 0 | developer | `core/engine_load.cpp:2360` |
| `RADIANCE_HEAT_CREDIT_CAP` | For expert heat, the cap on an expert's accumulated credit | built in | number >= 0 | developer | `core/engine_load.cpp:2361` |
| `RADIANCE_HEAT_MOVES` | For expert heat, promotions a step may start | built in | whole number | developer | `core/engine_load.cpp:2363` |
| `BRILLIANCE_HEAT_PREFILL_FREEZE` | For expert heat, `1` freezes the hot set on pure prefill passes, as Radiance does where the plan has file-tier units (2.12.0). Brilliance credits prefill heat by default (Radiance issue #1491) | 0 (prefill credits heat) | 0 or 1, another value is warned and ignored | developer | `core/engine_load.cpp:2369` |
| `RADIANCE_ROUTE_TRACE` | Writes every routed step's expert choices to this file, for rad-heat-replay (needs expert heat on) | unset | file | developer | `core/engine.cpp:7413` |
| `RADIANCE_XS_PACE` | For expert streaming, promotion copies started a routed layer. -1 spreads them over the pass | 0 with a drafter, -1 without | whole number | developer | `core/engine_load.cpp:2288` |
| `RADIANCE_XS_EARLY_PUBLISH` | Set `0` to publish completed expert promotions after the pass. The default publishes before the pass. | on | 0 \| 1 | developer | `core/engine_bringup.cpp:7589` |
| `RADIANCE_HY4_CVEC_TAPS` | Hy4.1 KTQ. Record only the control vector taps | off | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_common.h:731` |
| `RADIANCE_HY4_FOLD_QROPE` | Hy4.1 KTQ. Fold rotary query processing when both row counts match | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_attn.h:683` |
| `RADIANCE_HY4_FUSE_ENGRAM_GATE_IHC` | Hy4.1 KTQ. Combine the Engram gate and attention entry when the junction is active | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_engram.h:235` |
| `RADIANCE_HY4_FUSE_ENGRAM_MULTI` | Hy4.1 KTQ. Compute indices together for compatible Engram tables | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_engram.h:172` |
| `RADIANCE_HY4_FUSE_HC_ENTER` | Hy4.1 KTQ. Stream the hyperconnection input where the kernel supports it | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1468` |
| `RADIANCE_HY4_FUSE_QA_GATE` | Hy4.1 KTQ. Pair the first query projection with the gate | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_common.h:431` |
| `RADIANCE_HY4_SHARED_SIDE` | Hy4.1 KTQ. Issue the shared expert alongside the routed experts | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_moe.h:302` |
| `RADIANCE_KTQ_PREFETCH_KB` | For KTQ plugins on multiple cards, the bounded leading-weight prefetch budget in KiB for temporal-load weights. `0` disables prefetch (A/Bs) | 8192 (8 MiB) | 0 to 65536 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1574` |
| `RADIANCE_KTQ_PREFETCH_CUB` | For KTQ plugins on multiple cards, `1`, `on` or `true` forces bounded weight prefetch for `cub` codebooks (A/Bs). Otherwise follows `KTQI_PLAIN_DEC` | on in hyv4flash_ktq (`KTQI_PLAIN_DEC=1`), off elsewhere unless forced | 1, on or true | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1582` |
| `RADIANCE_KTQ_PREFETCH_KTQ` | For KTQ plugins on multiple cards, `1` or `on` forces the same bounded `cub` codebook prefetch as `RADIANCE_KTQ_PREFETCH_CUB` (also forces `mad` in qwen4_ktq and museglimmer_ktq) | off unless forced | 1 or on | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1583` |
| `RADIANCE_KTQ_PREFETCH_MAD` | For KTQ plugins on multiple cards, `1`, `on` or `true` forces bounded weight prefetch for `mad` codebooks (A/Bs). Otherwise follows `KTQI_PLAIN_DEC >= 2` | off unless forced | 1, on or true | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1584` |
| `RADIANCE_DSA_ROW_SHARD` | For Hy4.1 KTQ at four ranks, `0` turns off the row-sharded DSA score-and-select prefill helper | on where it applies | 0 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_indexer.h:51` |
| `RADIANCE_KTQ_EBLOCK_PLACEMENT` | Packed KTQ tables when the plugin option is auto. Windows supports disk only. | disk | disk on Windows | developer | `plugin/ktq/plugins/ktqi/embed_eblock.cpp:508` |
| `RADIANCE_EBLOCK_VERIFY_ONCE` | For ktqi Engram packed tables, `1` caches verified block indices per content fingerprint so immutable mapped containers skip repeat CRC walks (A/Bs) | off | 1 | developer | `plugin/ktq/plugins/ktqi/embed_eblock.cpp:335` |
| `RADIANCE_HY4_JUNCTION` | For Hy4-flash, the iHC junction in one launch (rmsnorm_ihc_junction). **Off by default on Windows for native Hy4** (the unfused chain), on for Hy4.1 KTQ. `1` turns the plain row on there. `hy4-4card-dfly-u4` sets it, with the pipelined prefill. The fused all-reduce twin is not built on Windows | Windows — off (on in the Hy4 four-card profiles), Linux — on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:737` |
| `RADIANCE_HY4_JUNCTION_TP4` | For Hy4-flash at four ranks, `1` fuses the all-reduce into the junction at every verify height, `0` never. Unset, up to 8 rows. No effect on Windows (the twin is not built) | unset | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:770` |
| `RADIANCE_HY4_PIPE` | For Hy4-flash, the pipelined prefill (two row pieces, one junction on the second lane). On in `hy4-4card-dfly-u4` since 0.3.3 (about a third faster prefill from 16K tokens on four cards. Greedy text can differ at near-ties). Checked on four cards only, so leave it off on two | off (on in the Hy4 four-card profiles) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:90` |
| `RADIANCE_HY4_PIPE_MIN` | With `RADIANCE_HY4_PIPE`, the smallest piece in rows | 1024 | whole number | developer | `arch/hyv4flash/hyv4flash.cpp:95` |
| `RADIANCE_HY4_PIPE_ROWS` | With `RADIANCE_HY4_PIPE`, where the chunk is cut, in rows (rounded up to 64) | half the chunk | whole number | developer | `arch/hyv4flash/hyv4flash.cpp:101` |
| `RADIANCE_HY4_PIPE_LANE` | With `RADIANCE_HY4_PIPE`, `0` issues the pieces on lane 0 only | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:126` |
| `RADIANCE_HY4_PIPE_ATTN` | With `RADIANCE_HY4_PIPE`, `1` runs each piped layer's attention core as the two pieces too, so piece 0's attention junction rides the second lane beside piece 1's attention. On in the Hy4 four-card profiles | off (on in the Hy4 four-card profiles) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:144` |
| `RADIANCE_HY4_PREFILL` | Use `absorbed` for Hy4-flash prefill with absorbed attention. The default expands keys and values. | unset | absorbed | developer | `arch/hyv4flash/hyv4flash.cpp:1115` |
| `RADIANCE_HY4_INDEXER` | For Hy4-flash, the sparse indexer's numerics — HF's (exact, the default), or the FWHT with FP8 or int8 packed keys (an indexer head of 128). Any other value refuses the model | exact | exact \| fp8 \| int8 | developer | `arch/hyv4flash/hyv4flash.cpp:1118` |
| `RADIANCE_HY4_EXPERTS_WHOLE` | Use `1` for whole KTQ / EXL3-V3 routed experts per Hy4-flash rank (keptn's EXL3 files). The default shards every expert evenly across its width. | off (width-sharded) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:1180` |
| `RADIANCE_EXPERTS_WHOLE` | For KTQ / EXL3-V3 routed experts, `1` serves them whole a rank (any architecture over the ktq bank. RADIANCE_HY4_EXPERTS_WHOLE for Hy4-flash alone) | off | 0 \| 1 | developer | `plugin/ktq/common/ktq_arch/ktqi_moe_bank.h:42` |
| `RADIANCE_KTQ_DOWN_GATHER` | For KTQ / EXL3-V3 routed experts, `0` turns off the fused down-projection and gather step (one op for down, the fixed-point gather and the shared-expert write), so the separate ops run instead. The fused step is used only with a single expert cohort | on where it applies | 0 | developer | `plugin/ktq/common/ktq_arch/ktqi_moe_bank.h:608` |
| `KTQI_MOE_SHARED_SUH` | Detect shared expert input transforms in KTQI | on | 0 or 1 | developer | `plugin/ktq/plugins/ktqi/moe.c:101` |
| `KTQI_NARROW_MIN_BLOCKS` | For ktqi dense rows, the narrow-N K-split block threshold (benches) | auto | integer | developer | `plugin/ktq/plugins/ktqi/nt.c:222` |
| `KTQI_DEC_MIN_BLOCKS` | For ktqi dense rows, the decode K-split block threshold (benches) | auto | 1 to 16 | developer | `plugin/ktq/plugins/ktqi/nt.c:214` |
| `KTQI_KS_OVERRIDE` | For ktqi dense rows, force the K-split slice count (benches). 0 keeps the heuristic | 0 | 1 to 32 | developer | `plugin/ktq/plugins/ktqi/nt.c:229` |
| `KTQI_TP4_KS_OPT` | Tune K splitting for TP4 shapes at one or two rows. Use one slice for wide outputs and allow smaller slices for narrow projections. | 0 | 0 or 1 | developer | `plugin/ktq/plugins/ktqi/nt.c:249` |
| `KTQI_T2_CHUNK_MB` | For ktqi dense rows, the scratch for decoded weights in long f16 prefill passes, in MiB. Less saves VRAM and costs prefill speed | 192 | 16 to 192 | developer | `plugin/ktq/plugins/ktqi/nt.c:211` |
| `KTQI_T2_GROUP` | For ktqi dense rows, how many row blocks the long f16 prefill form groups in its launch order (benches). 0 picks 8 | 0 | 0 to 128 | developer | `plugin/ktq/plugins/ktqi/nt.c:233` |
| `KTQI_T2_BM` | For ktqi dense rows, override the T2 M-tile height (`auto` picks 128 at 512 rows or more, benches) | auto | auto \| 64 \| 128 | developer | `plugin/ktq/plugins/ktqi/nt.c:181` |
| `KTQI_F16_BM128` | For ktqi dense rows, `1` uses one 128-row pass for f16 prefills of 65 to 128 rows (A/Bs) | off | 0 \| 1 | developer | `plugin/ktq/plugins/ktqi/nt.c:237` |
| `KTQI_ALDS_MIN_ROWS` | For ktqi dense rows, the fewest rows for coalesced ALDS staging on `MT=1` PREP (`17` disables, benches) | 9 | 2 to 17 | developer | `plugin/ktq/plugins/ktqi/nt.c:240` |
| `KTQI_WCACHE` | For ktqi dense rows, `1` enables the experimental single-plugin scratch weight-plane cache, off by default because Radiance shares transient scratch across plugins (A/Bs) | off | 0 or 1 | developer | `plugin/ktq/plugins/ktqi/nt.c:243` |
| `KTQI_PLAIN_DEC` | For KTQ plugins, the decode weight mode, `0` uses non-temporal reads, `1` caches temporal `cub` loads, `2` also caches `mad` loads (A/Bs). hyv4flash_ktq defaults to `1`, other plugins to `0` | 0 (`1` in hyv4flash_ktq) | 0, 1 or 2 | developer | `plugin/ktq/plugins/ktqi/nt.c:246` |
| `KTQI_PREP_CHAIN_BLOCKS` | For ktqi, block count of the chained `ktqi_nt_prep` launch | 32 | 0 to 1024 | developer | `plugin/ktq/plugins/ktqi/ktqi_nt.hip.h:1189` |
| `KTQI_RERANK_LEGACY` | For ktqi, `1` forces the legacy `ktqi_rerank` path (A/Bs) | off | 0 or 1 | developer | `plugin/ktq/plugins/ktqi/rerank.c:91` |
| `KTQI_MOE_UP_RW` | For ktqi's routed-expert rows, the int8 wide form's `up` rows per unit in prefill | auto (96 on long passes with shared input transforms, else 64) | 64 \| 96 \| 128 | developer | `plugin/ktq/plugins/ktqi/moe.c:84` |
| `KTQ_DFLASH_SHARD_FC_I8` | For DFlash-2 drafter, row-shard the int8 `dflash.fc.weight` across TP ranks. `0` replicates it (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:139` |
| `KTQ_DFLASH_SLICE_IQR64` | For DFlash-2 drafter, `0` turns off the 64-row sliced int8 context GEMMs used at 65 to 128 tokens (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:1773` |
| `RADIANCE_DFLASH2_QTEMP` | For DFlash-2 drafter, the sampling temperature of the coupled draft path when the option is unset (override, benches) | 0.6 | positive number | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:2533` |
| `KTQ_FUSE_NT_PREP` | For KTQ dense rows, chained single-read `ktqi_nt_prep` attention input preparation. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:1331` |
| `KTQ_FUSE_NT_PREP_MIN_T` | For KTQ dense rows, the fewest tokens for which KTQ_FUSE_NT_PREP applies | 1 | integer | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:1335` |
| `KTQ_FUSE_AQ_F16` | For KTQ dense rows, the fused norm and input preparation for f16 weights in decode and verify. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:808` |
| `RADIANCE_KTQ_PREFILL` | For KTQ dense rows, upgrade `f16`-tagged non-head body weights (`mad` and `cub`) to two-pass RDNA 4 signed INT8 (`i8`) or FP8 (`fp8`) WMMA prefill at 129 rows or more without repacking (`mad` + `i8g128` uses the zero-requant path. `off`, `0` or `f16` keeps exact `f16`) | i8g128 | i8t \| i8g128 \| i8g256 \| i8g512 \| i8g1024 \| fp8t \| fp8g128 \| fp8g256 \| fp8g512 \| fp8g1024 \| off \| 0 \| f16 | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:152` |
| `RADIANCE_KTQ_FP8_PREFILL` | For KTQ dense rows, compatibility alias for `RADIANCE_KTQ_PREFILL`, read when that is unset | unset | fp8t \| fp8g128 \| fp8g256 \| fp8g512 \| fp8g1024 \| i8t \| i8g128 \| off | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:155` |
| `KTQI_I8_MIN_ROWS` | For KTQ rows, the minimum row count at which signed per-group INT8 two-pass / WMMA prefill activates, in lockstep across host declarations and ktqi scratch (benches) | 129 | 17 to 512 | developer | `plugin/ktq/common/ktqimport/include/ktq_act.h:114` |
| `R4D_MUSE_ATTN_BUDGET` | For libr4d_museglimmer, the split-KV attention workgroup budget (benches) | auto | integer | developer | `plugin/ktq/plugins/libr4d_museglimmer/r4d_muse_attn_gate.hip:1615` |
| `R4D_MUSE_ATTN_WMMA` | For libr4d_museglimmer comparisons, `0` selects scalar split-KV attention. The default uses the RDNA 4 WMMA GQA-16 path. | on | 0 \| 1 | developer | `plugin/ktq/plugins/libr4d_museglimmer/r4d_muse_attn_gate.hip:1628` |
| `RADIANCE_MUSE_ROPE_TABLE` | For museglimmer_ktq, precompute a RoPE sine and cosine table. Use `0` to compute trigonometric values per layer for comparisons. | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:799` |
| `RADIANCE_MUSE_FUSE_ATTN_GATE` | For museglimmer_ktq, fuse the attention output gate into libr4d_museglimmer's attention. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:838` |
| `RADIANCE_MUSE_ATTN_GATE_ROT` | For museglimmer_ktq, the fused attention gate writes the output projection's rotated input in the same launch. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:842` |
| `RADIANCE_G4_AR_SANDWICH_ROT` | Gemma 4 KTQ on two or four cards can fuse the next projection's input rotation with all-reduce and sandwich RMSNorm. | on | `0` to disable | developer | `plugin/ktq/plugins/gemma4_ktq/gemma4_ktq.cpp:2247` |
| `RADIANCE_G4_WHT6_EXACT_KB` | Gemma 4 KTQ on two cards keeps fused all-reduces below this threshold exact on a lossy wire. The wire minimum always applies. `0` uses that minimum alone. | 160 KiB, 768 KiB during decode | 0 to 65536 KiB | developer | `plugin/ktq/plugins/gemma4_ktq/gemma4_ktq.cpp:2211` |
| `RADIANCE_G4_WHT6_OVERLAP` | Allow dense Gemma 4 KTQ to overlap prefill computation and all-reduce on a lossy wire. Routed MoE overlap still requires an exact wire. | off | `1`, `on` or `true` | developer | `plugin/ktq/plugins/gemma4_ktq/gemma4_ktq.cpp:5737` |
| `RADIANCE_MUSE_AR_SANDWICH_ROT` | For museglimmer_ktq, the sandwich norm, on one card or fused with the all-reduce, writes the next projection's rotated input in the same launch. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:830` |
| `RADIANCE_MUSE_AR_HOP1_PF` | Muse Glimmer KTQ can prefetch up to 256 KiB of the next weight during the first hop of the fused all-reduce. | on | `0` or `off` to disable | developer | `plugin/ktq/plugins/libr4d_museglimmer/r4d_muse_ar_sandwich.hip:1960` |
| `RADIANCE_MUSE_FVA3` | For museglimmer_ktq, KV-only first-verify path that skips non-output rows on an untapped last layer. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1533` |
| `RADIANCE_MUSE_PREFILL_PIPE` | For museglimmer_ktq, two-lane TP prefill overlap on the exact wire. `0` turns it off (A/Bs) | on on the exact wire, off on a lossy wire | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1620` |
| `RADIANCE_MUSE_SLICE_ATTN` | For museglimmer_ktq, `0`, `off` or `false` turns off per-slice attention on one-sequence steps so Lane-1 all-reduce overlaps a whole Attention or MLP block (A/Bs) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1659` |
| `RADIANCE_MUSE_FUSE_LOGITS_CAP` | For museglimmer_ktq, chained fused logits plus tanh softcap kernel. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1755` |
| `RADIANCE_MUSE_DFLASH_PREFETCH` | For museglimmer_ktq, the DFlash-2 weight prefetch budget in bytes | 12 MiB | bytes | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1843` |
| `RADIANCE_MUSE_DF2_REPL` | Replicate Muse Glimmer KTQ DFlash2 layers and their KV on every rank. This uses more VRAM and removes drafter layer collectives. Embeddings and the output head stay sharded. | off | `1` to enable | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1863` |
| `RADIANCE_MUSE_DRAFT_TREE` | For museglimmer_ktq, `1` opts into lossless 16-node DFlash-2 tree verification | off | 1 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:2870` |
| `RADIANCE_NEMO_I8KPAR2` | For libr4d_nemochonk, offer the `kpar2` int8 GEMM rows (M up to 32). `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3805` |
| `RADIANCE_NEMO_RELU2_I8G` | For libr4d_nemochonk, offer the fused int8 GEMM plus ReLU^2 row. `0` withdraws it (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3809` |
| `RADIANCE_NEMO_MQA_PAIR_OQ` | For libr4d_nemochonk, offer its `mqa_attn_sparse` rows. `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3810` |
| `RADIANCE_NEMO_DSA_SCORE_FAST` | For libr4d_nemochonk, offer the fast DSA token-score prefill row. `0` falls back to stock (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3811` |
| `RADIANCE_NEMO_I8PREFILL` | For libr4d_nemochonk, offer the int8 prefill kernel rows. `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3808` |
| `RADIANCE_NEMO_KPAR2_BLOCKS` | For libr4d_nemochonk, the `kpar2` GEMM block count (benches). Unset, a heuristic | unset | 64 \| 128 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1294` |
| `RADIANCE_NEMO_I8KPAR2_EXT` | For libr4d_nemochonk, offer the `kpar2_ext` rows (M up to 8). `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1368` |
| `RADIANCE_NEMO_I8KPAR2_CHAIN` | For libr4d_nemochonk, chain the `kpar2` launches. `0` turns chaining off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1403` |
| `RADIANCE_NEMO_GDP_DEC_WGS` | For libr4d_nemochonk, the GDP decode update's workgroup count (benches) | 64 | 64 \| 96 \| 128 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:172` |
| `RADIANCE_NEMO_GDP_VS_COOP` | For libr4d_nemochonk, `0` turns off the cooperative value-split GDP update (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:167` |
| `RADIANCE_NEMO_MXFP4_WGS` | For libr4d_nemochonk, the MXFP4 decode workgroup count (benches) | auto | integer | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:76` |
| `RADIANCE_NEMO_MXFP4_ZSKIP` | For libr4d_nemochonk, MXFP4 decode skips zero ReLU^2 rows. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:1180` |
| `RADIANCE_NEMO_MX_MAX_SLOTS` | For nemochonk_ktq, the MXFP4 routed-expert slot cap | 1024 | 32 to 4096 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:2537` |
| `RADIANCE_NEMO_FUSE_UP_RELU2` | For nemochonk_ktq latent MoE, fuse `up` with ReLU^2. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:104` |
| `RADIANCE_NEMO_FUSE_FC1_QFP8` | For nemochonk_ktq latent MoE, fuse fc1 with its FP8 quantiser. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:476` |
| `RADIANCE_NEMO_PACK_AR3840` | For nemochonk_ktq latent MoE, pack the 3840-wide all-reduce. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:480` |
| `RADIANCE_NEMO_PREFILL_OVERLAP` | For nemochonk_ktq, overlap prefill's wide-residual and latent all-reduces with the shared FFN on a second lane, on two or more cards and prompts over 64 tokens. `0` turns it off (on by default since radiance-ktq r0.7.3) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:492` |
| `RADIANCE_NEMO_TBO` | For nemochonk_ktq, `1` opts into the asymmetric ping-pong `2x2048` TBO prefill on four and eight ranks, at the cost of extra VRAM (A/Bs) | off | 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/nemochonk_ktq.cpp:392` |
| `RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS` | For nemochonk_ktq, the fewest sequences for the fused 22-operand GDP update | auto | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_gdp.h:394` |
| `RADIANCE_NEMO_SDSA_L3_MB` | For nemochonk_ktq SDSA, the score buffer's L3 budget in MiB | 64 | 0 to 256 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:132` |
| `RADIANCE_NEMO_SDSA_ROW_SHARD` | For nemochonk_ktq SDSA, the fewest prefill tokens for the TP row-sharded path. `0` turns it off | 512 | 0 \| 2 or more | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:175` |
| `RADIANCE_NEMO_SDSA_DECODE_SHARD` | For nemochonk_ktq SDSA, `0` turns off row-sharded decode slot and length gathering across tensor ranks (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:171` |
| `RADIANCE_NEMO_WHT6_WRES_FUSE` | For nemochonk_ktq wide residual, fused WHT6 all-reduce plus write and read on the TP2 `wht6` wire. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:384` |
| `RADIANCE_MTP_RERANK` | Rescore eligible Nano KTQ draft candidates against the target head | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:708` |
| `RADIANCE_NEMO_SHARD_SHARED` | Shard eligible Nano KTQ shared expert projections across tensor ranks | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:115` |
| `RADIANCE_NEMO_SHARD_FC2` | Shard the Nano KTQ latent MoE's output projection across two tensor ranks (int8 group 128, rotated latent codes) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:496` |
| `RADIANCE_NEMO_SIDE_SHARED` | Issue the Nano KTQ shared expert's stages beside the routed experts' launches | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:488` |
| `RADIANCE_NEMO_WIDTH_SPLIT` | Split each Nano KTQ routed expert's width across tensor ranks where the shape allows | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:500` |
| `RADIANCE_NEMO_MTP_WIDTH_SPLIT` | The same for the Nano KTQ MTP head's MoE | as RADIANCE_NEMO_WIDTH_SPLIT | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:504` |
| `RADIANCE_NEMO_FUSE_LAT_GATHER_AR` | Fuse the Nano KTQ two-rank latent all-reduce into the routed gather and latent norm (a peer-access row. Skipped where none resolves) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:484` |
| `RADIANCE_NEMO_FUSE_AR_READ` | Fuse the Nano KTQ two-rank wide-residual write with the next read and its norm (peer-access rows. Skipped where none resolves) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:379` |
| `RADIANCE_NEMO_MOE_PASS_ROWS` | Cap on the rows of one Nano KTQ MoE pass during prefill | 4096 | 128 to 16384 | developer | `plugin/ktq/plugins/nemochonk_ktq/nemochonk_ktq.cpp:1813` |
| `RADIANCE_NEMO_GDP_FUSED22` | For Nano KTQ, the one-launch fused gated DeltaProduct update on decode and verify steps, where the stock op resolves | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_gdp.h:398` |
| `RADIANCE_NEMO_GDP_FUSE_REPLAY` | For libr4d_nemochonk, in the row-split gated DeltaProduct update with anchor state, replay the accepted tokens in the same launch (workgroups synchronised through a counter) | on | 0 or 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:137` |
| `RADIANCE_NEMO_ROUTER_W128` | For libr4d_nemochonk, the fused sigmoid router's gate grid at four experts a workgroup (two with `0`), at up to five rows | on | 0 or 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_router_sigmoid_fused.hip:977` |
| `RADIANCE_NEMO_SDSA_FUSED` | For Nano KTQ sparse attention, the fused indexer query and key-store ops of libr4d_nemochonk | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:144` |
| `RADIANCE_NEMO_SDSA_DENSE_BYPASS` | For Nano KTQ sparse attention, while the context fits the 2048-token selection, select every causal key and skip the indexer's scoring | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:140` |
| `RADIANCE_NEMO_FUSE_SDSA_PREP` | With the dense bypass on FP8 KV — one launch for the key stores and the slot list at up to 64 rows | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:148` |
| `RADIANCE_NEMO_SDSA_FUSED_OQ` | For Nano KTQ sparse attention, write the attention output's rotated int8 codes in the attention launch at up to 64 rows. **Off by default on Windows** (with it on, Nano KTQ answered every prompt as if it were empty). `1` turns it on there for A/B runs | Windows — off, Linux — on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:152` |
| `RADIANCE_NEMO_SDSA_STOCK_PF` | For Nano KTQ sparse attention with at least 65 prefill rows, run the stock attention operation with an INT8 epilogue. Disabling this selects the libr4d_nemochonk paired-row kernel. | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:163` |
| `RADIANCE_NEMO_MTP_FUSE` | For Nano KTQ MTP head, the fused embedding, hidden-norm and join ops | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:100` |
| `RADIANCE_NEMO_MTP_AR_FUSE` | For Nano KTQ MTP head, the fused two-rank all-reduce forms of those ops (peer-access rows) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:104` |
| `RADIANCE_NEMO_MTP_SHARD_EH` | For Nano KTQ MTP head, each card computes its own output rows of `eh_proj` and the cards gather them (the same result). `0` gives every card the whole matrix (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:111` |
| `RADIANCE_CHAIN_UNBOUNDED` | For KTQ kernel libraries (ktqi, libr4d_nemochonk, libr4d_museglimmer, libr4d_bailing), `0` restores the Radiance 2.11 caps on chained grids (ktqi's 32-block `ktqi_nt_prep`, for one). Windows never chains launches (only the Linux AQL backend does), so there it sizes plain launches only | on | 0 | developer | `plugin/ktq/plugins/ktqi/ktqi_moe.hip.h:60` |
| `RADIANCE_NEMO_AR_OVERLAP_BLOCKS` | For libr4d_nemochonk, the block count of the lane-1 prefill-overlap all-reduce forms (benches) | 8 | 1 to 32 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_write.hip:375` |
| `RADIANCE_NEMO_AR_SLOT_MIB` | For libr4d_nemochonk four- and eight-rank all-reduces, the size of one mailbox slot in MiB | 10 | 1 to 64 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:111` |
| `RAD_P2P_OFF` | For libr4d_nemochonk four- and eight-rank all-reduces, any value but `0` keeps them off peer access (as does `RADIANCE_P2P=off` or `0`). Windows has no peer access, so they always use host mailboxes there | unset | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:174` |
| `RADIANCE_P2P` | For libr4d_nemochonk four- and eight-rank all-reduces, `off` or `0` keeps them off peer access, as RAD_P2P_OFF does | unset | off \| 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:176` |
| `RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS` | For libr4d_nemochonk, the block count of the WHT6 lane-1 overlap all-reduces (benches) | 32 | 1 to 32 (two ranks), 4 to 16 (more) | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_wht6.hip:94` |
| `RADIANCE_NEMO_WHT6_MAX_BLKS` | For libr4d_nemochonk, the most blocks of a four- or eight-rank WHT6 all-reduce (benches) | 64 | 1 to 64 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_wht6_nrank.hip:92` |
| `RADIANCE_NEMO_TP8_ONESHOT_MAX_ELEMS` | For nemochonk_ktq wide residual, on eight ranks, the largest all-reduce in elements that takes the one-shot form | 36864 | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:77` |
| `RADIANCE_NEMO_GDP_VS` | For libr4d_nemochonk, the GDP update's value split (benches). Unset, a heuristic | auto | 1 \| 4 \| 8 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:147` |
| `RADIANCE_NEMO_GDP_FUSED22_VSPLIT` | For libr4d_nemochonk, the value split of the fused 22-operand GDP update. `0` turns it off (benches) | on | 0 \| 1 \| 4 \| 8 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:156` |
| `RADIANCE_NEMO_GDP_CHUNK_GVS` | For libr4d_nemochonk, the chunked GDP prefill scan's value grouping (benches). Unset, 16 | 16 | 8 \| 16 \| auto | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_chunk_nemo.hip:1974` |
| `RADIANCE_NEMO_I8KPAR2_IQ8R` | For libr4d_nemochonk, `1` offers the IQ8R `kpar2` int8 GEMM rows | off | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1371` |
| `RADIANCE_NEMO_I8KPAR2_PRELOAD` | For libr4d_nemochonk, the `kpar2` GEMM preloads its next weights. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1308` |
| `RADIANCE_NEMO_KPAR2_KW` | For libr4d_nemochonk, the `kpar2` GEMM's K ways (benches). Unset, a heuristic | auto | 2 \| 3 \| 4 \| 6 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1301` |
| `RADIANCE_NEMO_MQA_H32_BQ1` | For libr4d_nemochonk, the 32-head sparse MQA rows take one query a block. `0` uses the split-D two-query form (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_mqa_sparse_pair_h256.hip:1518` |
| `RADIANCE_NEMO_MQA_H16_BQ2` | For libr4d_nemochonk, `1` makes the 16-head sparse MQA rows take two queries a block (A/Bs) | off | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_mqa_sparse_pair_h256.hip:1525` |
| `RADIANCE_NEMO_MX_CH_WGS` | For libr4d_nemochonk, the chained MXFP4 decode's workgroup count (benches) | auto | 64 \| 96 \| 256 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:69` |
| `RADIANCE_NEMO_ROUTER_CHAIN64` | For libr4d_nemochonk, the fused sigmoid router's 64-workgroup form at up to eight rows. `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_router_sigmoid_fused.hip:939` |
| `RADIANCE_NEMO_SHARD_DSA` | For nemochonk_ktq SDSA, in the row-sharded prefill, each rank scores and selects only its own rows. `0` turns it off. The row-sharded path needs the fused o_q epilogue, off by default on Windows (RADIANCE_NEMO_SDSA_FUSED_OQ), so there this has no effect unless that is turned on | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:167` |
| `RADIANCE_NEMO_LAT_TAP_DIR` | For nemochonk_ktq, a folder. Rank 0 writes each layer's prefill latent activations and routed expert ids and weights there (`blk_N.lat.bin`, `.ids.bin`, `.ew.bin`) for calibration | unset | folder | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:897` |
| `RADIANCE_NEMO_LAT_TAP_TOKENS` | For nemochonk_ktq, how many prefill tokens RADIANCE_NEMO_LAT_TAP_DIR captures | 131072 | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:901` |
| `KTQI_MOE_MODE` | For ktqi's routed-expert rows (plugin/ktq, keptn42's radiance-ktq), the arithmetic form, by the pass's height unless set (benches, A/Bs) | auto | auto \| f16 \| dot \| i8 | developer | `plugin/ktq/plugins/ktqi/moe.c:48` |
| `EXL3I_MOE_MODE` | ktqi's legacy name for KTQI_MOE_MODE, read when that is unset | unset | as KTQI_MOE_MODE | developer | `plugin/ktq/plugins/ktqi/moe.c:49` |
| `KTQI_MOE_I8_WIDE` | For ktqi's routed-expert rows, `0` keeps the int8 prefill form's tiles at the f16 form's unit (tests, benches) | on | 0 | developer | `plugin/ktq/plugins/ktqi/moe.c:69` |
| `KTQI_MOE_H_A8` | For ktqi's routed-expert rows, `1` quantises gate_up's output to int8 in its epilogue under the int8 form, so down skips its own preparation | off | 1 | developer | `plugin/ktq/plugins/ktqi/moe.c:96` |
| `KTQI_MOE_KSN` | For ktqi's routed-expert rows, the decode form's K split (benches). Unset, a heuristic | unset | 0 \| 1 \| 2 \| 4 | developer | `plugin/ktq/plugins/ktqi/moe.c:105` |
| `BRILLIANCE_KTQI_FAST_ONE_ROW` | For EXL3 / KTQ routed experts with one row in an f16 decode pass, `1` uses the faster `v_dot2_f32_f16` from upstream r0.7.5 for the down projection. The default uses an f16 matrix instruction. Rounding can then depend on other rows sharing the expert and affect greedy text under drafting or batching. The server logs the sum on first use. | unset (off) | `1`/`on`, `0`/`off`, anything else is off with a warning | developer | `plugin/ktq/plugins/ktqi/moe.c:119` |
| `KTQI_MOE_FORM` | For ktqi's routed-expert rows, force the decode or prefill tile form whatever the pass's tokens (tests, benches) | unset (by the pass) | decode \| prefill | developer | `plugin/ktq/plugins/ktqi/moe.c:62` |
| `EXL3I_MOE_FORM` | ktqi's legacy name for KTQI_MOE_FORM, read when that is unset | unset | as KTQI_MOE_FORM | developer | `plugin/ktq/plugins/ktqi/moe.c:63` |
| `KTQ_FUSE_HC_JUNCTION` | Qwen4 KTQ (`qwen4_ktq`, keptn42's radiance-ktq) — `0` turns off the fused HyperConn junction (the unfused chain. A/B tests) | on | 0 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:740` |
| `KTQ_FUSE_QSA_WPT` | Qwen4 KTQ — `0` turns off the plugin's QSA key-tail fusion. This tree's stock QSA indexer declares the same fusion itself, so it serves whatever this says | on | 0 | developer | `plugin/ktq/plugins/qwen4_ktq/rad_qsa_ktq.h:25` |
| `KTQ_FUSE_DFLASH_CONV` | For KTQ architectures' DFlash2 drafter, `0` turns off the fused conv-delta ops (the unfused chain. A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:1431` |
| `KTQI_MOE_BM128_MULT` | For ktqi's routed-expert rows, use the 128-row int8 prefill tiles for down when K >= 1024 and the pass has at least N tokens per expert. `0` turns them off (benches) | 64 with the wide int8 tiles, else 0 | 0 to 1024 | developer | `plugin/ktq/plugins/ktqi/moe.c:74` |
| `RADIANCE_MUSE_FUSE_QK_KV` | Muse Glimmer KTQ (`museglimmer_ktq`, keptn42's radiance-ktq) — `0` turns off the fused QK norm, RoPE and KV write (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:787` |
| `RADIANCE_MUSE_FUSE_ELEM` | Muse Glimmer KTQ — `0` turns off the fused sigmoid-multiply, post-norm add and sandwich norm (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:822` |
| `RADIANCE_MUSE_FUSE_AR_SW` | Muse Glimmer KTQ on two cards — `0` turns off the all-reduce fused with the post-norm add and sandwich norm (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:826` |
| `RADIANCE_NEMO_MXFP4_DECODE` | For KTQ MoE block on NemoChonk MXFP4 experts, `0` turns off the direct-dot decode kernels when the kernel library declares them (A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:586` |
| `RADIANCE_NEMO_MXFP4_PF_FUSED_UP` | For KTQ MoE block on NemoChonk MXFP4 experts, `0` turns off the fused prefill up projection (A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:590` |
| `RADIANCE_NEMO_MX_MAX_ACT` | For KTQ MoE block on NemoChonk MXFP4 experts, the most routed rows (tokens x top-k) that use the direct-dot decode kernels | 128 | 1 to 320 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:594` |
| `KTQ_FUSE_MULTI_GEMM` | For KTQ architectures, `0` turns off the multi-row rotated int8 GEMM (M up to 16. A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_fuse.h:49` |
| `RADIANCE_HC_WRITE_READ` | Qwen4-35B-A3B — `0` keeps each hyper-connection write apart from the next connection's read. On, a decode step folds the write into the read (hc_write_read, upstream PR #844) | on | 0 \| 1 | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:378` |
| `RADIANCE_HY4_SHARE_CODES` | With `0`, each Hy4-flash linear quantizes its own input. The default shares codes from a leader. | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:326` |
| `RADIANCE_HY4_FUSED_QUANT` | For Hy4-flash, `0` keeps the producers and their rotated int8 quantisers apart | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:334` |
| `RADIANCE_HY4_CHAIN_Q8` | With `0`, Hy4-flash runs 128-group INT8 quantizers independently. The default chains them. | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:340` |
| `RADIANCE_HY4_FUSE_GATHER_Q8` | For Hy4-flash, `0` keeps the MoE gather from writing latent_out's int8 codes | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:350` |
| `RADIANCE_HY4_FUSE_QPROJ` | With `0`, Hy4-flash launches q_nope and q_rope separately. The default combines them in a dual launch. | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:370` |
| `RADIANCE_HY4_ROUTER_FUSE` | For Hy4-flash, `0` keeps the router's selection and sort as two launches | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:379` |
| `RADIANCE_HY4_TAPS` | For Hy4-flash, declares debug taps (`dbg.<key>.<layer>`) read back through `RADIANCE_DUMP_BUF` | off | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:622` |
| `RADIANCE_HY4_SHAPE_PROBE` | For Hy4-flash, `0` declares no sizing pass for the arena's levels (an A/B switch) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:1781` |
| `RADIANCE_HY4_FUSE_JUNCTION_Q` | For Hy4-flash, `0` keeps the junction from writing the attention input linears' int8 codes (G-3b) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:906` |
| `RADIANCE_HY4_CACHE_ROW` | For Hy4-flash, `0` keeps the latent cache row's norm, rotary and store as three launches | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:753` |
| `RADIANCE_HY4_EXPAND_GATE` | For Hy4-flash, `0` keeps the attention expansion and its gate apart | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_attn.h:513` |
| `RADIANCE_HY4_ENGRAM_AHEAD` | For Hy4-flash, the Engram read-ahead hashing of the first prefill pass — `0` none, other values at every placement. Unset, only where a gather reads it | unset | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_engram.h:29` |
| `RADIANCE_HY4_TEST_RING` | For Hy4-flash, a test only, the indexer ring larger or smaller by this many rows, to show the rollback gate's probes can fail. Never set in service | unset | whole number | developer | `arch/hyv4flash/hyv4flash_indexer.h:67` |
| `RADIANCE_HY4_DFLY_SABOTAGE` | For Hy4-flash, a test only, corrupts DFly2's drafts (the output must not change) | off | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_dfly.h:389` |
| `RADIANCE_HY4_DFLY_TEST_BREAK` | For Hy4-flash, a test only, breaks DFly2's store order (`store_late`, `nsel_keep`) to show the checks catch it | unset | comma-separated names | developer | `arch/hyv4flash/hyv4flash_dfly.h:391` |
| `RADIANCE_CAST_TRACE` | Trace CAST control-vector steering. | off | 0 \| 1 | developer | `core/cvec.cpp:2088` |
| `RADIANCE_QWEN35_MOE_CHAIN` | Opt in to the Qwen3.5 MoE AQL chain on a backend that supports it. | off | 1 | developer | `arch/qwen35_fp8/qwen35_fp8.cpp:2250` |
| `RADIANCE_HY4_FUSE_EXPAND_QUANT` | For Hy4-flash, `0` keeps the expansion and o_proj's quantiser apart (G-3c) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_attn.h:583` |
| `RADIANCE_HY4_FUSE_SWIGLU` | For Hy4-flash, `0` keeps the clamped SwiGLU and its int8 quantiser apart (G-3a) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_moe.h:212` |
| `RADIANCE_HY4_ENGRAM_EPS` | For Hy4-flash, the Engram norm's epsilon | f32 | f32 \| bf16 \| number | developer | `arch/hyv4flash/hyv4flash_engram.h:40` |
| `RADIANCE_MISTRAL3_ROPE_TEST` | For mistral3, a test only, read a config.json source's rotary settings as Medium 3.5's (`medium`) or with its prefix (`medium_prefix`), to check the YaRN path on the 3B. Never set in service | unset | medium, medium_prefix | developer | `arch/mistral3/mistral3.cpp:647` |
| `RADIANCE_MISTRAL3_FOLD` | For mistral3, `0` keeps each residual add apart from the RMSNorm after it (by default they are one launch, byte-identical) | on | 0, off | developer | `arch/mistral3/mistral3.cpp:614` |
| `RADIANCE_MISTRAL3_JUNCTION` | With `0`, four-card mistral3 on Windows issues separate launches for all-reduce and folded norm. The default junction fuses both, uses redundant copies to recover a damaged push without an acknowledged resend and stops if all copies are bad. | on | 0, off | developer | `arch/mistral3/mistral3.cpp:631` |
| `RADIANCE_MISTRAL3_JUNCTION_ROWS` | For mistral3, the largest step (rows) the junction takes. Larger steps use the standalone all-reduce | 4 | 1-64 | developer | `arch/mistral3/mistral3.cpp:636` |
| `RADIANCE_MISTRAL3_PREFETCH_MIB` | For mistral3 at more than one card, read this many MiB of the next weight into cache beside each all-reduce. Off by default on four R9700s it cost about 9 ms a token | 0 (off) | MiB | developer | `arch/mistral3/mistral3.cpp:828` |
| `RADIANCE_MISTRAL3_FMA` | Mistral 3 uses fused multiply-adds for its GGUF linears and head by default. The multi-row kernel saved about 6 ms per EAGLE step on Mistral Medium 3.5 at four cards in 0.4.1. `0` uses separate multiply and add | on | 0, off | developer | `arch/mistral3/mistral3.cpp:622` |
| `RADIANCE_MISTRAL3_EAGLE_FC_SHARD` | For mistral3 with its EAGLE drafter at more than one card, `0` keeps the head's fc halves replicated on every card. By default each card computes its share of the outputs and one all-gather joins them (the same bits. About 1.2 ms off a 3-draft step) | on | 0, off | developer | `arch/mistral3/mistral3.cpp:444` |
| `RADIANCE_MISTRAL3_EAGLE_MM` | The Mistral EAGLE drafter reads Pixtral picture embeddings when the model runs with an encoder pass. `0` or `off` uses the `[IMG]` token embedding in the drafter at those positions | on | 0, off | developer | `arch/mistral3/mistral3.cpp:431` |
| `RADIANCE_HY4_DFLY` | For Hy4-flash, `0` turns the file's DFly2 drafter off | on | 0 | developer | `arch/hyv4flash/hyv4flash_dfly.h:388` |
| `RADIANCE_HY4_DFLY_QTEMP` | For Hy4-flash, the temperature of DFly2's draft distribution. Outside the range the drafter is refused | built in | 0.05-20 | developer | `arch/hyv4flash/hyv4flash_dfly.h:395` |
| `RADIANCE_AQL_PROFILE` | Turns on the AQL backend's command-processor profiler, as `--profile` does. No effect in the Windows build — the AQL backend that reads it is Linux's. | off | set (anything but `0`) | developer | `core/device/aql.cpp:1674` |
| `RADIANCE_DF2_REPL` | `0` turns off Qwen4's DFlash2 drafter replicating its layers at a world above one (small drafters only) | on | `0` | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:470` |
| `RADIANCE_DS41_CHAIN` | `1` chains DeepSeek V4.1's decode rows (the GGML-coded linears, the lm_head and the embedding) | off | `1` | developer | `libr4d/r4d_rows.cpp:7431` |
| `BRILLIANCE_PCN_HOST_LDS` | Cache checked words in GPU shared memory for the four-card PCN reduction. Oversized blocks use the VRAM buffer. Both paths still exchange data through host memory. | off | `1` | developer | `libr4d/r4d_ar_mhc_pcn.hip:740` |
| `RADIANCE_DS41_MULTI64` | Let eligible DeepSeek attention projections share a single launch for up to 64 token rows. The default limit is 16. | off | `1` | developer | `arch/deepseek41/deepseek41.cpp:1144` |
| `RADIANCE_IQR_COMPACT_RUNS` | Group expert runs within each 16-row tile in one decode launch. Use `1` for eligible DeepSeek and top-10 shapes through 64 routed rows, or `2` for the wider eligible decode range. | off | `0`, `1`, `2` | developer | `libr4d/r4d_moe_iqr.hip:1057` |
| `RADIANCE_IQR_DEC_MAP_MIN` | Minimum routed rows for a separate IQR decode map when compact dispatch is inactive. Defaults to 64 for at least 512 experts and top-k of at least 16, otherwise 240. | automatic | positive integer | developer | `libr4d/r4d_moe_iqr.hip:1039` |
| `BRILLIANCE_DS41_DEPTH_NOSYNC` | For coupled DSpark with adaptive depth, estimate the next verification length from recent decisions while the GPU finishes the current one. Token acceptance still uses the verifier. Choose this or the trained head. | off | `1` | developer | `core/engine_draft.cpp:470` |
| `BRILLIANCE_DS41_CONF` | Load the matching DeepSeek 1214 V2 DSpark confidence head on every rank. A persistent BF16 buffer supplies the hidden rows for choosing how many proposed tokens to verify. In a profile's `brilliance-env` comment, `adjacent` tells the Windows launcher to verify the file beside the selected model and pass its path. Missing or mismatched files fall back to built-in confidence. An explicit `-Env` path overrides this lookup. Incompatible with `BRILLIANCE_DS41_DEPTH_NOSYNC`. | unset | path to `dspark-conf.bin` | developer | `arch/deepseek41/deepseek41.cpp:2718` |
| `RADIANCE_DS41_EXPERT_RATES` | How DeepSeek V4.1's experts are numbered when a file stores them at several bit widths. Unset — chosen from the file. `1` — always deal each width evenly over the cards. A dealing that cannot be made is refused. `0` — keep the file's numbering, which a mixed file may then be refused for | unset | `0` \| `1` | developer | `arch/deepseek41/deepseek41.cpp:1265` |
| `RADIANCE_DS41_EXPERT_ORDER` | A file that states DeepSeek V4.1's expert order itself — 40 rows of 384 little-endian 32-bit numbers, one permutation a layer. Refused if it is anything else, or with `expert-split`. No effect with `RADIANCE_DS41_EXPERT_RATES=0` | none | a path | developer | `arch/deepseek41/deepseek41.cpp:1266` |
| `RADIANCE_DS41_DSPARK_CAND` | How many candidate tokens DeepSeek V4.1's DSpark drafter weighs at each position. Even on several cards | the file's, 32 where the 1214 fast program runs | 1-32 | developer | `arch/deepseek41/deepseek41.cpp:2433` |
| `RADIANCE_DS41_COUPLE_QTEMP` | The temperature DeepSeek V4.1's DSpark drafts at with `draft-coupling: on`. It changes how many drafts are kept and which tokens a fixed seed gives, never the odds of the model's own answer. Upstream's default is 0.6 | 0.95 | 1e-6 to 1e6 | developer | `arch/deepseek41/deepseek41.cpp:2448` |
| `RADIANCE_DS41_ATTN_WIDE` | Set `1` for 1024-thread tiled DeepSeek V4.1 decode attention over an E4M3 latent (`kv-cache-dtype: fp8`). An LDS refusal falls back to the matching 512-thread form. Results are byte-identical (upstream PR #899). | off | `1` | developer | `libr4d/r4d_ds41_sparse.hip:2382` |
| `RADIANCE_DS41_PF_SMALL` | DeepSeek V4.1 prefill runs `mhc_mix`, the f32 `gemm_nt` and `rope_rows_roundtrip` as tiled kernels at 64 or more rows (byte-identical). `0` keeps the old kernels. Read on every launch | on | `0` | developer | `libr4d/r4d_ds41_elem.hip:50` |
| `RADIANCE_DS41_VISION_MIB` | Host RAM for image reuse per engine. Glimmer uses Windows CNG or OpenSSL Crypto. DeepSeek V4.1 requires OpenSSL Crypto. Set 0 to disable | 256 on Windows or with OpenSSL Crypto | 0-1024 (MiB) | developer | `core/transport_scope.h:13` |
| `RADIANCE_ML5_MOE_ROWS` | The mesh plugin (NemoChonk Flash) — the most token rows an expert step takes at a time. A value at or above the batch size changes nothing | the batch size | a positive integer | developer | `plugin/radiance-mesh/arch/mistrallarge5/mistrallarge5.cpp:684` |
| `RADIANCE_ML5_WRN_FUSE` | With `0`, the mesh plugin for NemoChonk Flash runs wide residual writes, reads and norms separately. The default fuses them. | on | `0` | developer | `plugin/radiance-mesh/arch/mistrallarge5/mistrallarge5.cpp:1366` |
| `RADIANCE_R4D_CHAIN_SKIP` | Rows kept plain (not chained) for one run, to measure a row's chained form against its plain one without a rebuild | unset | row names separated by `,` | developer | `libr4d/r4d_rows.cpp:7184` |
| `RADIANCE_HC_G` | `0` turns off the mHC fused kernel's eight-group form (n = 8 x the block) | on | `0` | developer | `libr4d/r4d_hc_bf16.hip:4383` |
| `RADIANCE_HC_BF16_G` | For libr4d_qwen4 only (plugin/qwen4, RadianceQwen4), `0` turns off the fused hyper-connection read (Forms G/S/B3) on bf16 mixers, so bf16-mixer models take the unfused read as stock libr4d does. E4M3 mixers are not affected | on | `0` | developer | `plugin/qwen4/libr4d/r4d_hc_bf16.hip:7325` |
| `RADIANCE_HC_QUANT_E4M3` | `1` quantizes bf16 mHC mixing matrices to E4M3 at load, where the kernel declares E4M3 | off | `1` | developer | `core/build/rad_builder.cpp:217` |

### Kernel libraries and their selftests (developer only)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `R4D_GEMMCFG` | libr4d prints each distinct GEMM tuning resolution once | off | not `0` | developer | `libr4d/r4d_gemm_args.h:174` |
| `R4D_F8_MWLOG` | libr4d prints each distinct FP8 GEMM shape once | off | not `0` | developer | `libr4d/r4d_gemm_i8a8.hip:2222` |
| `RADIANCE_GLM_MLA_WAVE` | plugin/glm (GLM-5.3-Flash) — the wave form of `mla_attn` over an int8 latent cache even at sixteen heads, where the matrix form is the default | off | set (any value) | developer | `plugin/glm/glm_mla.hip:508` |
| `RAD_R4D_TRACE` | libr4d says where it refuses an op (file:line) | off | not `0` | developer | `libr4d/r4d_args.h:194` |
| `R4D_SELFTEST_ONE_CARD` | `r4d_selftest` runs every rank on one card | off | not `0` | developer | `libr4d/r4d_selftest.cpp:639` |
| `R4D_PERF_POINTS` | `r4d_selftest` — points an interactive tuning sweep walks | 64 | whole number | developer | `libr4d/r4d_selftest.cpp:920` |
| `R4D_PERF_ONLY` | `r4d_selftest` — time this row alone | unset | row name | developer | `libr4d/r4d_selftest.cpp:20849` |
| `R4D_PERF_ARM` | `r4d_selftest` — pin the row's tile arm | unset | whole number | developer | `libr4d/r4d_selftest.cpp:8417` |
| `R4D_PERF_RAND_SCRATCH` | `r4d_selftest` — fill scratch with random bytes | off | set | developer | `libr4d/r4d_selftest.cpp:20866` |
| `R4D_PERF_ROUTE_FILE` | `r4d_selftest` — draw experts by a measured routing histogram (one weight a line) | uniform | file | developer | `libr4d/r4d_selftest.cpp:10138` |
| `R4D_PERF_IQR_B` | `r4d_selftest` — time only this IQR batch | 0 (all) | whole number | developer | `libr4d/r4d_selftest.cpp:10207` |
| `R4D_PERF_IQR_PROJ` | `r4d_selftest` — time only this IQR projection | -1 (all) | whole number | developer | `libr4d/r4d_selftest.cpp:10208` |
| `R4D_PERF_IQR_PINS` | `r4d_selftest` — the IQR prefill maps timed in turn | `4,0` | comma-separated values | developer | `libr4d/r4d_selftest.cpp:10219` |
| `R4D_PERF_IQR_TPW` | In `r4d_selftest`, time each decode weight tile count per narrow-K wave (r4d_moe_iqr_pin_tpw). Compare each result byte for byte with the first. The default times prefill maps. | unset (the maps) | comma-separated 0 (the rule), 1, 2, 4 | developer | `libr4d/r4d_selftest.cpp:10216` |
| `R4D_PERF_IQR_SHAPE` | In `r4d_selftest`, `qwen4` times the Qwen4-35B-A3B expert shapes (gate_up 1024 × 2048 in two parts, down 2048 × 512). The default uses Flash-Next. | Flash-Next's | `qwen4` | developer | `libr4d/r4d_selftest.cpp:10236` |
| `R4D_PERF_IQR_COLD` | `r4d_selftest` — flush the cache between IQR launches, so each reads its weights from VRAM as a decode step does | off | set | developer | `libr4d/r4d_selftest.cpp:10405` |
| `R4D_PERF_HC_ITERS` | `r4d_selftest` — time hc_read's rows too, over 16 copies of the mixers in turn (read cold), this many iterations, and print the times | 0 (not timed) | whole number | developer | `libr4d/r4d_selftest.cpp:25844` |
| `R4D_PERF_IQR_ALIAS` | `r4d_selftest` — every IQR expert the same bytes (launch cost without weight traffic) | off | set | developer | `libr4d/r4d_selftest.cpp:10297` |
| `R4D_PERF_IQR_GAP_MS` | `r4d_selftest` — a pause between IQR launches, in ms | unset (back to back) | whole number | developer | `libr4d/r4d_selftest.cpp:10386` |
| `R4D_PERF_MOE_ONLY` | `r4d_selftest` — only the MoE rows of this name | unset | row name | developer | `libr4d/r4d_selftest.cpp:21873` |
| `R4D_PERF_MOE_MT` | `r4d_selftest` — the MoE down tile's M tiles a block | `2` | comma-separated 2, 4 | developer | `libr4d/r4d_selftest.cpp:21880` |
| `R4D_PERF_MOE_ALIAS` | `r4d_selftest` — `1` every expert the first one's bytes, `0` each its own | unset | `0` \| `1` | developer | `libr4d/r4d_selftest.cpp:21967` |
| `R4D_USEL_KIND` | `r4d_selftest --perfusel` — `2` rows of unrelated sequences | unset | `2` | developer | `libr4d/r4d_selftest.cpp:5793` |
| `R4D_USEL_SEL` | `r4d_selftest --perfusel` — a selection table file (with `R4D_USEL_SEQU`) | unset | file | developer | `libr4d/r4d_selftest.cpp:5769` |
| `R4D_USEL_SEQU` | `r4d_selftest --perfusel` — the sequence file that goes with `R4D_USEL_SEL` | unset | file | developer | `libr4d/r4d_selftest.cpp:5770` |
| `R4D_WFAULT_KEEP` | `r4d_selftest` — `1` keeps the four-rank fault record between launches | off | `1` | developer | `libr4d/r4d_selftest.cpp:41371` |
| `R4D_ATTN_GQ_CHAIN` | `1` runs the gated split-KV merge in its chained form (r4d_attn_paged_gqa8.hip). No effect in the Windows build, whose backend never chains launches. | off | `1` | developer | `libr4d/r4d_rows.cpp:7165` |
| `BRL_SELFTEST_CRASH_PROBE` | `r4d_selftest` on Windows, `--case` children only — `1` prints how far the main thread got and, on the first access violation in any thread, runs `brl-stacks` on the process so the log holds every thread's stack | off | `1` | developer | `libr4d/r4d_selftest.cpp:53319` |
| `HALO_GEMMCFG` | Print each distinct GEMM tuning resolution once. No effect on Windows. The libhalo library targets gfx11 only. The R9700 uses gfx12. | off | not `0` | developer | `libhalo/halo_gemm_args.h:211` |
| `RAD_HALO_TRACE` | Says where the library refuses an op. Applies to builds with libhalo (gfx115). The RDNA 4 package uses gfx12. | off | not `0` | developer | `libhalo/halo_args.h:194` |
| `RAD_R3D_TRACE` | Says where libr3d refuses an op. Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | off | not `0` | developer | `libr3d/r3d_args.h:203` |
| `RAD_R3D_DEV` | With `RAD_R3D_TRACE`, device prints, N of them. Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | the library's | whole number, 0 none | developer | `libr3d/r3d_attn_paged_h128.hip:1316` |
| `R3D_SELFTEST_ONE_CARD` | `r3d_selftest` — both ranks of the two-rank all-reduce on card 0. Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | off | `1` | developer | `libr3d/r3d_selftest.cpp:16704` |
| `R3DH_GEMMCFG` | Prints each distinct GEMM tuning resolution once. Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | off | `1` | developer | `libr3d/r3dh_gemm_args.h:186` |
| `R3DH_VOCAB_GEMV` | `0` turns the vocabulary GEMV off (A/B). Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | on | `0` | developer | `libr3d/r3dh_logits_vocab.hip:583` |
| `R3D_MOE_GEMV_P2` | `0` sends the stacked gate and up back to the WMMA arm (A/B). Applies to gfx11 builds with libr3d. The RDNA 4 package uses gfx12. | on | `0` | developer | `libr3d/r3dh_moe_gemv.hip:277` |
| `TMPDIR` | `avx_check` (libavx's checker) writes its gather case here | `/tmp` | folder | developer | `libavx/avx_check.cpp:950` |
| `RADIANCE_R3D_MXFP4_M16_LEGACY` | Use `1` to compare libr3d's one-row-per-lane MXFP4 × A8 GEMM with the default weight-stationary row. | off | `1` | developer | `libr3d/r3d_gemm_mxfp4a8.hip:613` |

### Building (`win\env.ps1` sets these)

`win\setup.ps1` writes `.toolchain\toolchain.json`. Let `win\env.ps1` read
that manifest and set the build variables.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_GPU_TARGETS` | The GPU targets a HIP build compiles for (`RAD_GPU_TARGETS`), a semicolon list | the manifest's (`gfx1201;gfx1200`), or `win\build.ps1 -GpuTargets` | gfx names | build | `win/build.ps1:106` |
| `BRILLIANCE_FFMPEG_ROOT` | The FFmpeg build the configure links | the manifest's (`.toolchain\ffmpeg`) | folder | build | `win/cmake/RadWindows.cmake:247` |
| `BRILLIANCE_LIBOMP_DIR` | The folder holding `lib\libomp.lib` and `bin\libomp.dll` | the manifest's | folder | build | `win/cmake/RadWindowsPlugin.cmake:78` |
| `BRILLIANCE_VCVARS_DONE` | Marks a shell where the pinned MSVC toolset's vcvars already ran | unset | the toolset version | build | `win/env.ps1:30` |
| `HIP_PATH` | The HIP SDK. `env.ps1` sets it per shell, and `setup.ps1` warns about a machine-wide one | set by `env.ps1` | folder | build | `win/setup.ps1:215` |
| `VCToolsInstallDir` | The MSVC toolset (from vcvars) | set by vcvars | folder | build | `win/env.ps1:37` |
| `VCToolsVersion` | The MSVC toolset version (from vcvars) | set by vcvars | version | build | `win/env.ps1:37` |
| `VCToolsRedistDir` | Where `package.ps1 -DeveloperInputs` discovers local VC++ runtime DLLs. Release packaging uses the pinned toolset and DLL hashes. | set by vcvars | folder | build | `win/package.ps1:296` |
| `VCINSTALLDIR` | Visual Studio's VC folder, where the plugin build looks for libomp (from vcvars) | set by vcvars | folder | build | `win/cmake/RadWindowsPlugin.cmake:80` |
| `VSINSTALLDIR` | Visual Studio's folder (from vcvars) | set by vcvars | folder | build | `win/cmake/RadWindowsPlugin.cmake:80` |
| `WindowsSDKVersion` | The Windows SDK version (from vcvars) | set by vcvars | version | build | `win/env.ps1:65` |
| `ProgramW6432` | The 64-bit Program Files folder — the default install prefix (`Program Files\Brilliance`) | set by Windows | folder | system | `win/cmake/RadWindows.cmake:79` |
| `ProgramFiles` | Program Files. `-Install` names it when it refuses a program folder others can change, and `build.ps1` finds tools there | set by Windows | folder | system | `win/build.ps1:158` |
| `PATH` | The search path. `env.ps1` and `build.ps1` put the toolchain first, the launcher the HIP runtime | set by Windows | folders | system | `win/env.ps1:61` |
| `COMPUTERNAME` | Recorded in the toolchain manifest by `setup.ps1` | set by Windows | name | system | `win/setup.ps1:400` |
| `USERPROFILE` | The user's home folder. `validate-rdna4.ps1` replaces it with `<home>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:133` |
| `APPDATA` | The roaming data folder. `validate-rdna4.ps1` replaces it with `<appdata>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:132` |
| `OneDrive` | The OneDrive folder, when set. `validate-rdna4.ps1` replaces it with `<onedrive>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:133` |
| `USERNAME` | The signed-in user. `validate-rdna4.ps1` replaces it with `<user>` in its report | set by Windows | name | system | `win/rdna4/validate-rdna4.ps1:149` |
| `USERDOMAIN` | The user's domain or computer. `validate-rdna4.ps1` replaces it with `<domain>` in its report | set by Windows | name | system | `win/rdna4/validate-rdna4.ps1:151` |

### rad-export

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRL_RAD_EXPORT_BUNDLED` | Set by the Windows wrapper for one invocation so an adapter fold can select an external interpreter once | unset | `1` | internal | `tools/rad-export:692` |
| `BRILLIANCE_EXPORT_PYTHON` | Python interpreter for optional LoRA folding in Full | unset | absolute path to `python.exe` | user | `tools/rad-export:760` |
| `VIRTUAL_ENV` | Activated environment for LoRA folding if no interpreter was specified | unset | virtual environment directory | user | `tools/rad-export:761` |
| `RADIANCE_IMAGE` | The Radiance container image `rad-export` runs `rad-convert` in under Docker, when `--image` is not given | the config file's, else the built-in image | image name | developer | `tools/rad-export:78` |
| `UNSLOTH_POST_EXPORT` | Set by Unsloth's export hook — `rad-export` then prints `UNSLOTH_HOOK_OUTPUT=<out>` | unset | set | internal | `tools/rad-export:744` |

### Tests (developer only)

These switches control Brilliance tests. Upstream test harness options such
as `RAD_TEST_*` are documented alongside the tests.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_DS41_HIP_ROWS` | `deepseek41_hip_test` — set when the single-card DeepSeek fixture is leased to the run. Unset, the case is skipped | unset (skipped) | set | developer | `tests/deepseek41_hip_test.cpp:147` |

### Windows and internal

Leave these values to Windows and the scripts that own them.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `SystemRoot` | The Windows folder. The service installer locates system tools here | set by Windows | folder | system | `win/engine/service.py:364` |
| `ProgramData` | `-Install` keeps a service's YAML, logs and key files under `%ProgramData%\Brilliance` | set by Windows | folder | system | `win/engine/service.py:534` |
| `TEMP` | `manage.py reload` recognises an older launcher's temporary profile copy here | set by Windows | folder | system | `win/engine/processes.py:373` |
| `BRILLIANCE_SERVE_TEST_DEVICES` | For tests, replaces the launcher's card probe with a fixed table, so the tests touch no card | unset | `INDEX:BUS:INTEGRATED,...` \| `none` | developer | `win/engine/cards.py:127` |
| `BRILLIANCE_SERVE_TEST_INTERACTIVE` | For tests, `1` makes the launcher's drafter check, `-Setup` and the first-run line ask even without a console, reading the answers from the redirected input (and `-Setup` never sets the account's variables) | unset | `1` | developer | `win/engine/settings.py:389` |
| `BRILLIANCE_SERVE_TEST_NO_START` | For tests, `1` makes a start decide everything (the cards, the drafter answers, the variables), print it as `-WhatIf` does and start nothing | unset | `1` | developer | `win/engine/serve.py:60` |
| `BRILLIANCE_SUPPORT_ENDPOINT` | Test and maintainer override for the private support service base URL. The reserved production URL is `https://brilliance.azhang.me/api/support/v1/`. | unset (private upload unavailable by default) | HTTPS base URL or HTTP loopback URL | developer | `win/engine/support.py:647` |
| `BRILLIANCE_UPDATE_API` | For tests, the release list `-Update` and the notice read in place of GitHub's API (a `file:` URI works). Ignored in an elevated process | unset (`api.github.com`) | URL | developer | `win/engine/update_feed.py:130` |
| `BRILLIANCE_UPDATE_TEST_PROCS` | For tests, stands in for the running processes `-Update` checks (`none`, or `pid\|path;...`, `?` for a path that cannot be read). Ignored in an elevated process | unset | list | developer | `win/engine/update.py:322` |
| `BRILLIANCE_SERVE_TEST_HIP_PROBE` | For tests, a program the launcher runs in place of `radiance --list-cards` (its card probe), with the same arguments, so a test can stand in a probe that answers or stalls without loading the HIP runtime | unset | path | developer | `win/engine/cards.py:138` |

## Tools

Both editions include [Radiance](#radianceexe) and [stack capture](#brl-stacksexe).
Use Full for [conversion](#rad-convertexe-checkpoint-in-rad-out),
[fine-tune export](#rad-export-a-fine-tunes-output-to-a-rad) and
[tokenizer conversion](#tekken-to-hfcmd-a-mistral-tekkenjson-to-tokenizerjson).

### `radiance.exe`

Use `.\bin\radiance.exe --config FILE --check` to validate the YAML directly.
Omit `--check` to serve. A direct start bypasses the launcher, including
saved preferences, profile comments and companion downloads. Configure
model options in YAML. The flags below select engine operations.

<!-- settings: radiance -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `--config` | The YAML file naming every model the process serves | required | path | user | `core/entry/arguments.cpp:78` |
| `--check` | Read and validate the file, print what it configures, serve nothing | off | flag | user | `core/entry/arguments.cpp:74` |
| `--help`, `-h` | Print the YAML key reference and exit |  | flag | user | `core/entry/arguments.cpp:60` |
| `--plan-only` | With `--config`, exits 2 and explains how to put `plan-only: true` in a model entry instead. See the profile planning examples in SUPPORT.md. | off | flag | user | `core/entry/arguments.cpp:75` |
| `--machine-report` | Report RAM, DXGI cards and shared memory budgets, process pin limits by card count, job capacity and the suggested layout. Exits without running a GPU workload. | off | flag | user | `core/entry/arguments.cpp:57` |
| `--ppc-advise` | Read the plan files from `BRILLIANCE_PLAN_FIGURES` in DIR (`plan-one.rank*.json` and `plan-ppc.rank*.json`), DXGI inventory and YAML. Run `--ppc-advise DIR --config FILE` to compare layouts. The launcher does this for `-Advise`. |  | folder | user | `core/entry/arguments.cpp:58` |
| `--ppc-probe` | The process-per-card supervisor's device probe child — print the usable cards as one `ppc-probe ...` line and exit. Not for operators |  | flag | developer | `core/entry/arguments.cpp:56` |
| `--ppc-plan` | `--ppc-plan --config FILE` — the child in which `process-per-card: auto` plans the file's models in one process, with no weight loaded. Not for operators |  | flag | developer | `core/entry/arguments.cpp:76` |
| `--ppc-rank` | A process-per-card job's rank process — the supervisor starts each rank with `--ppc-rank r`. Rank 0 serves, a follower runs the leader's steps. Not for operators |  | rank number | developer | `core/entry/arguments.cpp:64` |
| `--json` | With `--machine-report` or `--ppc-advise`, the report as one JSON object | off | flag | user | `core/entry/arguments.cpp:59` |
| `--service` | Run as the Windows service of this name (written by `-Install`) |  | service name, no `/` or `\` | operator | `win/os/service_win32.cpp:50` |
| `--log` | With `--service`, the log file | beside the YAML | path | operator | `win/os/service_win32.cpp:82` |
| `--env-from-file` | With `--service`, set variable VAR to the one line in FILE before the YAML is read (a key kept out of the registry). Repeatable. | none | `VAR=FILE` | operator | `win/os/service_win32.cpp:84` |
| `--stop-timeout` | With `--service`, seconds a stop's drain may take before it is reported | 180 | 1-86400 | operator | `win/os/service_win32.cpp:93` |
| `--send-ctrl-break` | Use `radiance --send-ctrl-break PID` as `manage.py stop` does. The server treats the console signal as SIGTERM and drains. Exit 0 means sent, 1 invalid PID arguments, 2 attach failure, 4 send failure and 5 failure to shield the sender. Put this switch first. |  | process id | operator | `core/entry/windows_host.cpp:79` |
| `--list-cards` | Run `radiance --list-cards [--out FILE [--for-pid PID]]` with this switch first. Prints `count N` and one `device D <PCI address> <0/1>` line per HIP device. The last field marks integrated graphics. `-Bus` reads this inventory. No queue, allocation or kernel runs on the card. |  | flag | operator | `core/entry/windows_host.cpp:80` |
| `--out` | With `--list-cards`, direct output to FILE through FILE.part. |  | path | internal | `win/device/list_cards.cpp:65` |
| `--for-pid` | With `--list-cards --out`, discard an answer if process PID has already exited. |  | process id | internal | `win/device/list_cards.cpp:67` |
| `--service-config` | `radiance --service-config NAME SETTING VALUE...` — one of the service settings sc.exe cannot make, on an installed service (what `-Install` runs. An elevated shell). Exit 0 made, 1 the SCM refused it (the error printed), 2 a command line it does not take. The command line's first word |  | service name | operator | `core/entry/windows_host.cpp:81` |
| `--failure-actions` | With `--service-config`, `RESET_SECONDS ACTIONS`, the recovery actions in failure order, ACTIONS a comma-separated list of `restart/MS` and `none/MS` (end with `none/0` — the SCM repeats the last action) |  | seconds, actions | operator | `win/os/service_win32.cpp:147` |
| `--failure-actions-flag` | With `--service-config`, `1` counts a non-zero exit nobody asked for as a failure (FAILURE_ACTIONS_ON_NONCRASH_FAILURES), `0` only a crash |  | 0, 1 | operator | `win/os/service_win32.cpp:173` |
| `--preshutdown-ms` | With `--service-config`, how long the SCM waits at shutdown (PRESHUTDOWN) for the drain |  | milliseconds | operator | `win/os/service_win32.cpp:180` |

### `rad-convert.exe` checkpoint in, `.rad` out

Use `.\bin\rad-convert.exe [options] <input> -o <model.rad>` in Full.
Windows conversion runs entirely on the CPU and refuses `--gpus`.

<!-- settings: rad-convert -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-o`, `--out` | The container to write | required | path | user | `tools/rad_convert.cpp:610` |
| `--recipe` | The quantisation recipe file — one rule a line, `PATTERN QUANTISER key=value ...`. `$NAME` in a value is the environment's | none (the checkpoint's encodings) | file | user | `tools/rad_convert.cpp:611` |
| `--quant` | A rule `PATTERN=QUANTISER:key=value,...`, ahead of the recipe's. Repeatable. | none | rule | user | `tools/rad_convert.cpp:612` |
| `--list-quantizers` | List every quantiser and its options, then exit |  | flag | user | `tools/rad_convert.cpp:616` |
| `--arch` | Override the architecture id from the checkpoint | the checkpoint's | id | developer | `tools/rad_convert.cpp:617` |
| `--home` | The plugin home (as `RADIANCE_HOME`) | `RADIANCE_HOME`, else beside the executable | folder | developer | `tools/rad_convert.cpp:618` |
| `--kernels` | The kernel libraries to load, first wins | `RADIANCE_KERNELS`, else every library found | `A:B` list | developer | `tools/rad_convert.cpp:619` |
| `--tokenizer` | A tokenizer.json whose declared chain is baked in | the checkpoint's | file | user | `tools/rad_convert.cpp:620` |
| `--tokenizer2` | A second tokenizer.json, the container's second vocabulary (a generator with two) | none | file | user | `tools/rad_convert.cpp:621` |
| `--allow-unset-special-ids` | Write the container even when `--tokenizer`'s tokenizer_config.json is missing or its eos_token does not resolve (by default rad-convert refuses) | off | flag | developer | `tools/rad_convert.cpp:622` |
| `--add` | One more .safetensors file merged in, names kept. Repeatable. | none | file | user | `tools/rad_convert.cpp:623` |
| `--config` | Read config.json, generation_config.json and tokenizer.json from this folder | the checkpoint's own | folder | user | `tools/rad_convert.cpp:624` |
| `--imatrix` | A llama.cpp imatrix — expert popularity, column importances, error weighting | none | file | user | `tools/rad_convert.cpp:625` |
| `--chat-template` | A Jinja chat template baked in, over the checkpoint's | the checkpoint's | file | user | `tools/rad_convert.cpp:626` |
| `--set` | A metadata key `K=V`, seen by declare and written into the container. Repeatable. | none | `K=V` | user | `tools/rad_convert.cpp:627` |
| `--max-tok` | The max_tok declare runs at | 8192, or a generator's largest pass | whole number | developer | `tools/rad_convert.cpp:636` |
| `--max-ctx` | The context bound declare runs at | the checkpoint's training context | whole number | developer | `tools/rad_convert.cpp:640` |
| `--draft-model` | A drafter that ships as its own repository (DFlash2), merged under `draft.` | none | folder | user | `tools/rad_convert.cpp:644` |
| `--both-drafters` | With `--draft-model`, keep the checkpoint's built-in MTP drafter alongside the bundled drafter on architectures that can choose at serve time. | off | flag | user | `tools/rad_convert.cpp:645` |
| `--kv-cache-dtype` | The cache width declare runs at (picks the kernels it checks. The container is the same) | the first of bf16, i8 that resolves | `bf16` \| `i8` | developer | `tools/rad_convert.cpp:720` |
| `--max-spec` | The max_spec declare runs at. 0 leaves a draft head out. Pass 2 for NemoChonk Nano's MTP head | 4, or the drafter's block, 0 for `mistrallarge5`, with a warning | whole number | developer | `tools/rad_convert.cpp:642` |
| `--reuse` | A container converted earlier from the same checkpoint. Matching weights are copied. Repeatable. | none | file | user | `tools/rad_convert.cpp:683` |
| `--reuse-only` | With `--reuse` (not `--in-place`), refuse any selected weight that has no matching source, so the run only assembles | off | flag | user | `tools/rad_convert.cpp:688` |
| `--cpu` | Force every quantiser's host path, even with `--gpus` (on Windows the conversion is host-only anyway) | off | flag | user | `tools/rad_convert.cpp:705` |
| `--large-f32-bytes` | A weight of N f32 bytes or more is quantised across every thread, a smaller one on one thread | 33554432 (32 MiB) | bytes | developer | `tools/rad_convert.cpp:706` |
| `--sources` | Write one JSON line a planned weight — its logical shape, the encoding planned, how it is stored, and the checkpoint tensors its pieces and scales read | none | path | developer | `tools/rad_convert.cpp:669` |
| `--dump-f32` | SPEC:OUT -- the f32 rows a quantiser is handed for each `NAME ROW0 NROWS` line of SPEC, appended to OUT as raw little-endian | none | SPEC:OUT | developer | `tools/rad_convert.cpp:670` |
| `--no-error` | Skip the error report — no quantised weight is decoded back to measure it (the container's bytes are unchanged) | off | flag | user | `tools/rad_convert.cpp:682` |
| `--resume` | Continue a killed write from its journal (`<out>.journal`) — finished large weights are kept, unfinished ones re-quantised | on when the journal is there | flag | user | `tools/rad_convert.cpp:666` |
| `--no-resume` | Ignore a journal and truncate the output, a fresh write | off | flag | user | `tools/rad_convert.cpp:667` |
| `--checkpoint-at` | Keep the files after N large weights (a test of `--resume`) | off | whole number | developer | `tools/rad_convert.cpp:668` |
| `--replace-draft` | Replace the draft weights when creating a new container | none | base container | user | `tools/rad_convert.cpp:654` |
| `--max-seqs` | Maximum number of sequences for conversion planning | model default | integer | user | `tools/rad_convert.cpp:641` |
| `--add-vision` | Add a Gemma 4 MoE vision tower to a text-only container (input — the vision safetensors) | none | base `.rad` | user | `tools/rad_convert.cpp:646` |
| `--changed` | With `--reuse`, checkpoint tensors (one a line) that differ. Weights reading them are converted | none | file | user | `tools/rad_convert.cpp:689` |
| `--lora` | A PEFT adapter merged into the weights before conversion. Repeatable. | none | file or folder | user | `tools/rad_convert.cpp:690` |
| `--lora-strength` | The strength of every `--lora` | 1 | number | user | `tools/rad_convert.cpp:691` |
| `--lora-map` | With `--lora`, a JSON map of the adapter's module names onto this checkpoint's | none | file | user | `tools/rad_convert.cpp:701` |
| `--in-place` | With `--reuse`, extend the original container. `<file>.pre-append` keeps the old header. | off | flag | user | `tools/rad_convert.cpp:702` |
| `--replace` | With `--in-place`, write a weight the glob matches again. Repeatable. | none | glob | user | `tools/rad_convert.cpp:704` |
| `--defer` | Leave weights the glob matches out, for a later `--in-place` run. Repeatable. | none | glob | user | `tools/rad_convert.cpp:703` |
| `--gpus` | **Refused on Windows.** rad-convert uses no GPU here. |  |  | user | `tools/rad_convert.cpp:708` |
| `--gpu-workers` | With `--gpus`, OpenMP workers kept for small trellis GPTQ jobs. **Refused on Windows,** as `--gpus` is. |  | whole number | user | `tools/rad_convert.cpp:719` |
| `--plan-only` | Plan every weight's encoding, print it, write nothing | off | flag | user | `tools/rad_convert.cpp:662` |
| `--skeleton` | Write the container's structure with every weight's planes left as holes (no checkpoint data read). On Linux a sparse file, on Windows a full-length one | off | flag | user | `tools/rad_convert.cpp:663` |
| `--gen-max-pixels` | Set the generator container's pixel limit for sizing its activation arena. | model default | nonnegative integer | user | `tools/rad_convert.cpp:664` |
| `--gen-max-frames` | Set the video container's frame limit for sizing its activation arena. | model default | nonnegative integer | user | `tools/rad_convert.cpp:665` |
| `--expert-stats` | Read the recorded per-expert decode counts for `rank:` rules in a conversion recipe. | none | JSON file | operator | `tools/rad_convert.cpp:613` |
| `--expert-widths` | Narrow listed experts by dropping hidden units with zero down-projection columns. Each line gives `layer-prefix expert-index width`. The recipe must quantise both matrices. | none | file | operator | `tools/rad_convert.cpp:614` |
| `--calib-rows` | Calibrate each expert from its sampled `rows.r*.bin` inputs (`RADIANCE_CALIB_ROWS_EXPERT`). Reconstructing down-projection inputs requires ungated, tanh-clamped squared ReLU experts. | none | folder | operator | `tools/rad_convert.cpp:615` |
| `--report` | The worst N quantisation errors to print | 20 | whole number | user | `tools/rad_convert.cpp:681` |
| `-v`, `--verbose` | Debug logging | off | flag | user | `tools/rad_convert.cpp:730` |
| `-h`, `--help` | The usage text |  | flag | user | `tools/rad_convert.cpp:609` |

### `rad-export` a fine-tune's output to a `.rad`

Full's `bin\rad-export.cmd` uses bundled Python for recipes, dry runs and
merged checkpoints. Run these from Full's active package directory.

```powershell
.\bin\rad-export.cmd --list-recipes --json
.\bin\rad-export.cmd "C:\Models\Merged checkpoint" --recipe minicpm5-2b-bf16-dspark -o .\model.rad --dry-run
```

Choose a recipe matching the base model and supply any required drafter.
Remove `--dry-run` to convert. Only an actual LoRA fold needs a separate
Python 3 environment with torch and safetensors. Set `BRILLIANCE_EXPORT_PYTHON`
to its full `python.exe` path or activate its virtual environment. Otherwise
the launcher tries `py -3` and then `python.exe` on PATH. Keep optional packages
outside Full's private runtime. In a source checkout use `win\libexec\rad-export.cmd`
with `--rad-convert` pointing to the built executable and `--recipes-dir data\recipes`.

<!-- settings: rad-export -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-o`, `--out` | The .rad to write | required | path | user | `tools/rad-export:659` |
| `--recipe` | The recipe — a name, a file, or auto | auto | name \| file \| `auto` | user | `tools/rad-export:660` |
| `--base` | The base checkpoint for a LoRA adapter | the adapter's `base_model_name_or_path` | folder | user | `tools/rad-export:661` |
| `--draft` | The drafter folder or Hub id, when the recipe merges one | the config's, else the recipe's | folder or id | user | `tools/rad-export:662` |
| `--set` | An extra rad-convert `--set K=V`, after the recipe's. Repeatable. | none | `K=V` | user | `tools/rad-export:663` |
| `--image` | The Radiance image for Docker | `RADIANCE_IMAGE`, the config's, the built-in | image | developer | `tools/rad-export:664` |
| `--rad-convert` | Choose a local rad-convert binary to bypass Docker. | the installed one | path | user | `tools/rad-export:665` |
| `--recipes-dir` | The recipes folder | the installed (`share\radiance\recipes`) or the image's | folder | developer | `tools/rad-export:666` |
| `--memory` | Docker's memory limit for the convert | Docker's | e.g. `24g` | developer | `tools/rad-export:667` |
| `--config` | rad-export's config file | `~/.config/rad-export/config.json` | file | user | `tools/rad-export:668` |
| `--list-recipes` | List the recipes and exit | off | flag | user | `tools/rad-export:669` |
| `--json` | With `--list-recipes`, as JSON | off | flag | user | `tools/rad-export:670` |
| `--keep-merged` | Keep the merged checkpoint of a LoRA adapter beside the output | off | flag | user | `tools/rad-export:671` |
| `--dry-run` | Resolve everything, print the rad-convert command, convert nothing | off | flag | user | `tools/rad-export:672` |

### `tekken-to-hf.cmd` a Mistral `tekken.json` to `tokenizer.json`

Run `bin\tekken-to-hf.cmd TEKKEN_JSON OUT_DIR [--chat-template FILE]` in Full
for Mistral releases such as NemoChonk Nano that supply only `tekken.json`.
It writes `tokenizer.json` and `tokenizer_config.json` for `rad-convert --tokenizer`.
The optional switch embeds a Jinja template in `tokenizer_config.json`.

The wrapper runs `libexec\brilliance\tekken_to_hf.py` with bundled Python,
falling back to the Python launcher or `python` on PATH. See the conversion
steps in `docs\NEMOCHONK.md`.

### `brl-stacks.exe`

If the server stops making progress, `bin\brl-stacks.exe <pid>` prints every
thread's stack. The process ID is its only argument. For symbol resolution,
see `tools\STACKS.md` in Full or the [online source guide](https://github.com/adamczhang/Brilliance/blob/main/win/tools/stacks/README.md).

## Building from source

Use these scripts from a checkout. Run CPU-intensive steps one at a time.
`setup.ps1 -CheckOnly` is a lightweight prerequisite check.

### `win\setup.ps1` install the pinned build toolchain (source checkout)

Setup checks the machine, verifies each archive by SHA-256 and installs the
toolchain under `.toolchain\`. You can rerun it.

<!-- settings: ps:setup.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-CheckOnly` | Report only — download, install and change nothing | off | switch | developer | `win/setup.ps1:50` |
| `-Force` | re-extract and recreate everything under `.toolchain\` (matching downloads are kept) | off | switch | developer | `win/setup.ps1:51` |
| `-GpuTarget` | Install one pinned ROCm device wheel per selected target. Choose RDNA4 (`gfx1201` for R9700 or RX 9070, `gfx1200` for RX 9060) or use a separate checkout for experimental RDNA3 source builds (`gfx1100` for RX 7900, `gfx1101` for RX 7800 XT or 7700 XT, `gfx1102` for RX 7600 or 7600 XT). Setup remembers the selection. The ZIP requires both RDNA4 targets. | the previous targets or `gfx1201,gfx1200` on a fresh setup | one or more concrete targets from one family | developer | `win/setup.ps1:52` |

### `win\build.ps1` configure and build (source checkout)

The script loads `win\env.ps1`, configures `build-win\<flavor>` and builds
the chosen targets.

<!-- settings: ps:build.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Flavor` | `host` (no GPU — the host backend, tools and host tests) or `hip` (the GPU build) | host | `host` \| `hip` | developer | `win/build.ps1:55` |
| `-Test` | Run ctest afterwards | off | switch | developer | `win/build.ps1:56` |
| `-Jobs` | Parallel jobs for the build and the tests | the logical processor count | whole number | developer | `win/build.ps1:57` |
| `-Reconfigure` | Delete the CMake cache first | off | switch | developer | `win/build.ps1:58` |
| `-Target` | Build only these targets | all | target names | developer | `win/build.ps1:59` |
| `-KeepGoing` | Keep building past failures (`ninja -k 0`) | off | switch | developer | `win/build.ps1:60` |
| `-GpuTargets` | Override the toolchain's HIP targets. Examples include `gfx1201` for a single RDNA4 chip, `gfx1100` for RX 7900, `gfx1101` for RX 7800 XT or 7700 XT, and `gfx1102` for RX 7600 or 7600 XT. Use `gfx11-generic` for the experimental discrete RDNA3 baseline after setup with a concrete RDNA3 wheel. Keep RDNA3 and RDNA4 builds separate. `win\package.ps1` rejects single-chip trees. | the toolchain's targets | gfx names, comma or semicolon separated | developer | `win/build.ps1:61` |
| `-Provider` | Build just one native component and its prerequisites | unset | `engine` \| `ktq` | developer | `win/build.ps1:62` |
| `-StageDir` | Install the selected provider under a new or empty prefix for inspection | unset | directory with `-Provider` | developer | `win/build.ps1:63` |
| `-CompilerCache` | Select the C/C++ cache policy. See `win/BUILD.md` in the source checkout for setup and fallback. | `default` | `default` \| `off` \| `ccache` | developer | `win/build.ps1:64` |
| `-CacheRoot` | Project-local directory containing the pinned ccache executable and its bounded store | the project's compiler cache directory | directory | developer | `win/build.ps1:65` |

### `win\package.ps1` zip a built tree (source checkout)

Package the engine from the specified build tree. Full includes the desktop
host built from the checkout. Packaging rejects mismatched commits, missing
DLLs, unpinned FFmpeg and audit failures. The GPU build must target exactly
`gfx1201` and `gfx1200`. See `toolchain.gpu_targets` in `MANIFEST.json`.

Full GPU packages include `bin\device_test.exe` and the [RDNA4 validation kit](#toolsvalidate-rdna4ps1-check-the-package-on-an-rx-9060-or-rx-9070-card).
The 0.4.5 names `docs\VALIDATE-GFX1200.md` and `tools\validate-gfx1200.ps1`
still work.

<!-- settings: ps:package.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Edition` | Windows package selection. Both builds Full and Server from the same engine and checks shared files. | `Full` | `Full`, `Server`, `Both` | developer | `win/package.ps1:102` |
| `-RuntimeBuildDir` | Build directory for the required CPU-only Brilliance Runtime supervisor | `build-win\brt-package-host` | folder | developer | `win/package.ps1:104` |
| `-BuildDir` | The built tree | `build-win\hip` | folder | developer | `win/package.ps1:103` |
| `-Out` | Where the zip goes | `dist\` | folder | developer | `win/package.ps1:105` |
| `-ComponentRoot` | Also write separate file trees for each component under a new folder per edition | disabled | folder | developer | `win/package.ps1:106` |
| `-DeveloperInputs` | Use local CRT discovery and an unverified Desktop SDK for development. Release gates refuse these packages. | disabled | switch | developer | `win/package.ps1:107` |
| `-WebView2Sdk` | Extracted WebView2 SDK used for the desktop host and loader | `.toolchain/webview2` | folder | developer | `win/package.ps1:108` |
| `-UpiExe` | Pinned Windows x64 µPi executable | `.toolchain/upi/upi.exe` | path | developer | `win/package.ps1:109` |
| `-UpiLicense` | The pinned µPi license text | `LICENSE.txt` beside µPi | path | developer | `win/package.ps1:110` |
| `-BetterBenchDir` | Local checkout with the pinned BetterBench source and its NumPy install | `BetterBench` beside the Brilliance checkout | folder | developer | `win/package.ps1:111` |
| `-ZipCompression` | ZIP compression for local package checks. Fast uses deflate level 1. Store leaves files uncompressed. | `Default` (Windows tar default) | `Default`, `Fast`, `Store` | developer | `win/package.ps1:112` |

## Keeping this page right

Run `python -I win/tools/docs_check.py` from a checkout. The checker reports
missing and stale settings and source files that fail to name a cited option.
A moved line produces a warning. Use `python -I win/tools/docs_check.py --fix-reference-lines`
to refresh those line numbers.

Keep each machine-checked table directly below its `<!-- settings: KIND -->`
marker. Valid kinds include `env`, `yaml`, `radiance`, `rad-convert`,
`rad-export`, `profile-comment` and `ps:<script>`. Put each option name in
backticks in the first cell and keep its source citation in **Read at**.
The checker also compares Python launcher options with the PowerShell
compatibility parameters. Add the matching row whenever you add an option.
