# Settings reference

Every setting Brilliance reads, in one place: the YAML profile's keys, the command lines of the
launcher and tools, the scripts' parameters, and every environment variable. Each entry gives its
meaning, default, values, who should touch it, and the source line that reads it (in the source
repository at the same release). This reference covers the Windows build of Radiance 2.13.0. Support limits and known issues are in `SUPPORT.md`
([known issues](https://github.com/adamczhang/Brilliance/blob/main/win/SUPPORT.md#known-issues)).

## Most people only need these

Start a server with `serve.ps1` and one of the shipped profiles. These are the settings a first user
changes; everything else has a tested default.

| Setting | Where | What it does |
|---|---|---|
| `<profile>` | `serve.ps1` | which model and settings: a name in `profiles\` (`SUPPORT.md`, "At a glance", lists them with the recommended one for each model) |
| `-Bus` | `serve.ps1` | the cards, by PCI bus (Device Manager, Location); one card needs none |
| `-Fetch` | `serve.ps1` | download the profile's model first (resumable, checked), and its drafter when the profile declares one |
| `-NoPrompt` | `serve.ps1` | never ask: a model whose drafter file is missing is served without speculation, with a warning |
| `-Draft off`, `-Draft <file>` | `serve.ps1` | serve a model without its drafter, or with this drafter file (Mistral Medium 3.5's EAGLE is on by default) |
| `-Listen 0.0.0.0`, `-Port`, `-ApiKey` | `serve.ps1` | serve the local network; `-ApiKey off` or `env:NAME` |
| `-Background`, `-Log` | `serve.ps1` | run in a console of its own; stop it with `tools\stop-server.ps1 -ProcessId N` |
| `-Cpu` | `serve.ps1` | serve on the CPU, no GPU touched |
| `-Check`, `-WhatIf` | `serve.ps1` | validate, or show what a start would do, without serving |
| `-Advise` | `serve.ps1` | compare host memory and expert placement for both process layouts on the selected cards without loading weights or starting a server |
| `process-per-card: auto` | `server:` | the default. Let Windows memory limits determine whether to use one process for each card. [How the choice works](#listening-keys-and-http-limits-under-server) |
| `vision-tower-placement` | model | use `ram` to keep encoder weights in pinned system memory or `vram` to keep them on the GPU. [Placement requirements](#memory-and-where-weights-live) |
| `mm-max-patches` | model | keep the profile's patch budget for pictures and video. A value of zero disables vision. [Media settings](#images-video-and-generation) |
| `-Setup` | `serve.ps1` | save your model folder, cards, port, network and key choices in `user\settings.json` ([below](#usersettingsjson-saved-settings)) |
| `-Update` | `serve.ps1` | update to the newest release; `-Update -Rollback` returns to the previous one |
| `BRILLIANCE_HF_CACHE` | environment | where models are downloaded to |
| `max-model-len` | profile | the context length (0: the model's own) |
| `max-num-seqs` | profile | how many requests run at once |
| `gpu-headroom-mib` | profile | VRAM left free on each card |
| `temp`, `top-p`, `top-k` | profile | sampling defaults for requests that send none |

## Reading this page

**Who** says who should change a setting:

- **user**: anyone serving a model; safe to change.
- **operator**: someone tuning a profile or running a server for others; read the meaning first.
- **developer**: diagnostics, tests, builds and measurements. It slows the server, writes large
  files, injects faults or changes tested behaviour. Never on a server people use.
- **launcher**, **build**: set by `serve.ps1`, or by `win\env.ps1` from the toolchain manifest. Set them
  yourself only where the entry says so.
- **system**, **internal**: set by Windows or by the scripts themselves. Never set them.

**Read at** is the source line that reads the setting (for a YAML key, where the option is parsed).

**How the layers combine.** radiance reads one YAML file (`--config`). `serve.ps1` never rewrites it:
its `-Listen`, `-Port`, `-ApiKey` (or `user\settings.json`'s, [below](#usersettingsjson-saved-settings)), `-Cpu`, `-Model` and `-ModelName` reach radiance as the
`BRILLIANCE_SERVER_*` variables and `BRILLIANCE_MODEL_PATH` and `BRILLIANCE_MODEL_NAME`, which radiance applies over the file at the
start and at every reload, and its startup report names each value's source. A profile's
`# brilliance-env:` lines and `serve.ps1 -Env` set other variables for the server process only. Under
`memory:` a key applies to every model; a model that sets `gpu-memory-mib` or `gpu-headroom-mib` itself
replaces the pair. `defaults:` is merged under every model. A request's own sampling fields win over the
profile's defaults.

**Safety, in short:**

- Never raise `BRILLIANCE_PIN_LIMIT_GIB` or any other memory or safety guard above what the server
  computes, and never set it to test where the limit is. That needs the explicit approval of the
  machine's owner. Pinned memory past the Windows budget pages, and can stall or hang the machine.
- Stop a server with Ctrl-Break (`tools\stop-server.ps1`), never by killing it: a killed GPU process can
  hold the card and host memory until a reboot.
- `0.0.0.0` opens the server to the network: pair it with a firewall rule for the local network and a
  key unless the network is trusted.
- The **developer** settings are for diagnosis. Fault injection (`BRILLIANCE_AR_INJECT`) can stop a server.
  `BRILLIANCE_AR_INIT_INJECT` can prevent a model from starting. Use it only in a test process.

**Windows host memory checks** use one budget for planning and live pins. Zero means no room.
The bracketed reason names the check that refused the request:

- `proc-cap`, `pin-override` or `job-limit`: reduce pinned pools, hide unused cards, or reduce the
  total across ranks. The first two apply per process, the last to the whole process-per-card job.
- `host-floor` or `physical-now`: free RAM. Planning keeps at least 6 GiB Available (Fleet: 8 GiB);
  a live pin checks Available again.
- `commit` or `job-object`: check system commit or the launcher's Windows job limit, respectively.
  If the process's private commit was unavailable, the server could not verify the limit.
- `unknown-ram`, `unknown-budget` or `no-devices`: check Windows memory reporting and GPU visibility.

On Windows, `--machine-report --json` includes `budget` with RAM floors, staging and other reserves
in bytes. Each entry in `budget.caps` gives the number of cards a process sees (`visible`), its pin
cap (`proc_pin_cap`), the room left (`pin_room`) and the limiting check (`limiting`). A `null`
reading is unknown, not zero. Desktop uses these estimates for fit hints and before switching models.
The plan counts the pinned staging a step needs, and a media model's host copies, before it sizes
the pools, checkpoints and KV cache. With several cards in one process it counts the largest card's
share once, not once per card.

**Expert placement on Windows**

One process per card (PPC) can raise the Windows pin budget. Both process layouts
can stream experts. The model's pools control placement. `server.process-per-card: auto`
chooses a layout using the pin budget and leaves pool sizes unchanged.

For `placement: expert_tiered`, set `host-pool-mib` under the model to the total
pinned pool across all ranks. Choose how to handle routed experts outside VRAM and that pool.

| Overflow policy | Model settings | What to check |
|---|---|---|
| Require pinned memory | `weights-disk-tier: false`, `expert-ram-mib: 0` | A shortfall stops the load. |
| Stage from ordinary RAM | `weights-disk-tier: true`, positive `expert-ram-mib` | Size the store for the overflow. Any remainder can still come from the drive. |
| Read from the model file | `weights-disk-tier: true`, `expert-ram-mib: 0` | The drive serves overflow directly. |

Run `serve.ps1 <profile> -Advise` after any change. It compares plans that fit,
preferring fewer file-backed expert bytes, then fewer total unpinned expert bytes.
It loads no weights and measures no speed. After startup, check the actual bytes in
each rank's `routed experts` line. A configured limit can exceed actual use.
`expert-pin-top` protects hot experts in VRAM. `deterministic: true` fixes expert
placement. Lookup tables and vision towers have separate budgets.

**One-card VRAM fit.** When other programs occupy VRAM on a discrete card, an eligible tiered model
first tries fewer parallel requests at the requested context, then one request at a shorter context
down to 16,384 tokens (or the requested length if smaller). Eligible `qwen4exp` and `inkling2` models
can then read a bounded amount of routed expert data from the model file, with a warning that this
can be much slower. Set `weights-disk-tier: false` explicitly to prevent that fallback. If no plan
fits, the load stops. Check the log or `/v1/models` for `max_model_len`. When the plan changes,
the capabilities also report `max_num_seqs` and `vram_fit_notice`. The profile on disk is unchanged.

## Contents

- [The launcher and the server scripts](#the-launcher-and-the-server-scripts)
- [The YAML profile](#the-yaml-profile)
- [Environment variables](#environment-variables)
- [Tools](#tools)
- [Building from source](#building-from-source)

## The launcher and the server scripts

### `serve.ps1`: start a profile

`.\serve.ps1 <profile> [options]`, from the package's root (`win\serve.ps1` in the source). Its `-Listen`, `-Port`, `-ApiKey`, `-Cpu` and `-Model` reach radiance as the `BRILLIANCE_SERVER_*` and `BRILLIANCE_MODEL_PATH` variables below; everything else is the profile's.

<!-- settings: ps:serve.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Profile` | the profile: a name in `user\profiles\` (yours, searched first) or `profiles\` (`qwen27-preview`), or a path to a YAML file. The first, positional argument. With `-Setup`, the default profile it saves. | `settings.json`'s `profile_default`; required without one (except with `-Update` or `-Setup`) | name or path | user | `win/serve.ps1:242` |
| `-Bus` | the cards, by PCI bus as Windows shows it (`3`, `0x20`, or `0000:20:00.0`). Translated to HIP indices by asking the HIP runtime. | `HIP_VISIBLE_DEVICES` as the shell set it, else `settings.json`'s `cards` for the profile's card count, else every discrete card (the integrated GPU hidden) | comma-separated buses | user | `win/serve.ps1:247` |
| `-Device` | the cards by HIP index, as they are. **Safety:** HIP's numbering changes across boots; prefer `-Bus`. | as `-Bus` | comma-separated indices | operator | `win/serve.ps1:248` |
| `-Listen` | the listen address (`BRILLIANCE_SERVER_HOST`). **Safety:** `0.0.0.0` opens the server to the network; pair it with a firewall rule and a key unless the network is trusted. | `settings.json`'s `listen`, else the profile's address or the engine default (`127.0.0.1`) | IP address, `local` (127.0.0.1) or `lan` (0.0.0.0) | user | `win/serve.ps1:249` |
| `-Port` | the listen port (`BRILLIANCE_SERVER_PORT`) | `settings.json`'s `port`, else the profile's (8000) | 1-65535 | user | `win/serve.ps1:250` |
| `-ApiKey` | the key policy (`BRILLIANCE_SERVER_API_KEY`): `off`, `env:NAME` to read the key from variable NAME, or `file:PATH` for a file holding only the key (it reaches radiance in a variable of its own environment, never printed; `-Install` copies it to the service's key file) | `settings.json`'s `api_key`, else the profile's | `off` \| `env:NAME` \| `file:PATH` | user | `win/serve.ps1:251` |
| `-SwitchCheck` | Desktop uses this with `-Check` to verify the replacement profile and GPU selection before stopping the current server. | off | switch | internal | `win/serve.ps1:291` |
| `-DesktopGeneration` | Records the resolved file, patch and process ID for this Desktop launch in its private log folder. | -1 | integer | internal | `win/serve.ps1:292` |
| `-Check` | validate the profile (`radiance --check`), print the resolved listener and its sources, and exit | off | switch | user | `win/serve.ps1:252` |
| `-Advise` | plan the profile on the chosen cards twice, in one process and as a process-per-card job (`--plan-only` starts: the model is declared on the cards and no weight is loaded), and print each rank's experts by tier, the pools against the one-process cap, the job's pins against its limit, its host peak against the floor, and a placement recommendation. Compare admitted plans by file bytes, then total unpinned expert bytes. Recheck any suggested pool size (`radiance --ppc-advise`). Starts no server. Not with `-Check`, `-WhatIf`, `-Background`, `-Install`, `-Cpu` or `-Ppc` | off | switch | user | `win/serve.ps1:286` |
| `-AdviseDir` | where `-Advise` writes the two plans' logs, their figures (`plan-one.rank<r>.json`, `plan-ppc.rank<r>.json`) and `advice.json` | `%LOCALAPPDATA%\Brilliance\advise\<profile>` | folder | user | `win/serve.ps1:287` |
| `-Ppc` | serve with one process a card (`BRILLIANCE_PPC=1` for this start, over the profile's `process-per-card`): a supervisor and one rank process for each card `-Bus` chose; rank r logs to `<log without .log>.rank<r>.log`. With `-Cpu` there are no cards to split: one process serves. | off (the profile's) | switch | operator | `win/serve.ps1:255` |
| `-WhatIf` | print what a start (or `-Install`, `-Uninstall`, `-Fetch`) would do, and do nothing | off | switch | user | `win/serve.ps1:264` |
| `-Background` | start in a hidden console of its own; stop it with `tools\stop-server.ps1` | off (this console) | switch | user | `win/serve.ps1:253` |
| `-Log` | with `-Background` or `-Install`: the log file | `radiance-<profile>.log` in `settings.json`'s `log_dir`, else in this folder (`-Background`); `<Name>.log` beside the service's YAML (`-Install`) | path | user | `win/serve.ps1:256` |
| `-Exe` | the `radiance.exe` to run | `bin\` beside the script, else `build-win\hip\bin` | path | developer | `win/serve.ps1:257` |
| `-Env` | variables for the server, `NAME=VALUE[,NAME=VALUE]`, over the profile's `# brilliance-env:` lines. Only `GPU_*`, `HIP_*`, `AMD_*`, `BRILLIANCE_*`, `RADIANCE_*`; not `HIP_VISIBLE_DEVICES`, not a name that looks like a secret, no comma in a value. | none | NAME=VALUE list | operator | `win/serve.ps1:260` |
| `-Cpu` | serve on the CPU: `BRILLIANCE_DEVICE=host`, the host kernels, no drafting. Not with `-Bus` or `-Device`. | off | switch | user | `win/serve.ps1:271` |
| `-Model` | load a local `.rad` without a profile, or substitute this file or checkpoint folder for the profile's `model:` (`BRILLIANCE_MODEL_PATH`) | the profile's | path | user | `win/serve.ps1:272` |
| `-Plugin` | Choose a compatible installed model patch. Auto reads the container metadata. Off keeps standard libraries. Multiple matches require a choice. | profile directive or kernel list, otherwise auto | auto, off or patch ID | user | `win/serve.ps1:243` |
| `-ModelName` | with several models in the profile: the one `-Model` or `-Fetch` replaces | the profile's only model | a name under `models:` | user | `win/serve.ps1:273` |
| `-Fetch` | fetch the file the profile's `# brilliance-fetch:` line names (resumable, SHA-256 checked), then serve it; also each model's drafter, weight sidecar, chat template and Looper adapter its `# brilliance-fetch-draft:`, `-sidecar:`, `-template:` and `-adapter:` lines name. With `-Model`, the model is that file and only those companion files are fetched | off | switch | user | `win/serve.ps1:274` |
| `-ModelDir` | with `-Fetch`: the store to fetch into, `<dir>\<owner>\<repo>`; with `-Setup`: the model folder it saves | `BRILLIANCE_HF_CACHE`, else `settings.json`'s `model_dir`, else `%LOCALAPPDATA%\radiance\hf` | folder | user | `win/serve.ps1:275` |
| `-KeepParts` | with `-Fetch` of a split container: keep the `.part-NN` files after the join | off | switch | user | `win/serve.ps1:276` |
| `-NoPrompt` | never ask. A model whose `draft-model:` file is missing is warned about (what is missing, the entry's notes, the download and its size) and served without speculation (`BRILLIANCE_MODEL_DRAFT=<model>=off`). Without it a console asks: download the drafter now, or serve without it. A redirected input, `powershell -NonInteractive`, `-Install` and `-WhatIf` never ask either. | off (ask in a console) | switch | user | `win/serve.ps1:278` |
| `-Draft` | `off` serves a model without its drafter (no speculation); a file serves that drafter in place of its `draft-model:`; for this start only, past the drafter check (`BRILLIANCE_MODEL_DRAFT`). In a profile of several models, `-ModelName` says which. Not with `-Cpu` | none: the profile's `draft-model:` | `off` or a path | user | `win/serve.ps1:281` |
| `-Sidecar` | a file serves that weight sidecar (a picture tower `rad-sidecar` wrote) in place of a model's `weight-sidecar:`; `off` serves the model without it; for this start only, past the sidecar check (`BRILLIANCE_MODEL_SIDECAR`). In a profile of several models, `-ModelName` says which | none: the profile's `weight-sidecar:` | `off` or a path | user | `win/serve.ps1:284` |
| `-EstimateDir` | Desktop GPU memory estimate. Plans one local model with `-Profile`, `-Model` and one decimal PCI `-Bus`. Writes the estimate and logs to this existing folder and exits before opening a listener. | unset | folder | internal | `win/serve.ps1:289` |
| `-Install` | register the profile as a Windows service (elevated): copies it to `%ProgramData%\Brilliance\<Name>\`. **Safety:** a profile holding `api-key:` is refused; the key goes in a file only SYSTEM and Administrators read. | off | switch | operator | `win/serve.ps1:262` |
| `-Uninstall` | stop the service (its drain) and remove it (elevated); the YAML and logs stay | off | switch | operator | `win/serve.ps1:263` |
| `-Name` | the service's name | `Brilliance-<profile>` | name without `/` or `\` | operator | `win/serve.ps1:265` |
| `-Manual` | the service starts on demand, not delayed-automatic at boot | off | switch | operator | `win/serve.ps1:266` |
| `-NoRestart` | no recovery action on a service failure | off (restart once after 2 minutes, not again within a day) | switch | operator | `win/serve.ps1:267` |
| `-StopTimeoutS` | seconds a service stop (the drain) may take before it is reported; never ended by force | 180 | 1-86400 | operator | `win/serve.ps1:268` |
| `-WaitS` | with `-Uninstall`: seconds to wait for the drain before deleting | 300 | whole seconds | operator | `win/serve.ps1:269` |
| `-Update` | update this install to the newest release on its channel: the release's ZIP and its `.sha256` from GitHub, checked before anything is unpacked, unpacked into `versions\<version>` beside the running one, then `current` switched to it. The first update of an unzipped folder turns it into that layout and keeps your files ([README, "Updating"](https://github.com/adamczhang/Brilliance/blob/main/README.md#updating)). Refused while a server from this install runs; never downloads unasked. Takes only `-Rollback`, `-Prerelease`, `-Channel` and `-WhatIf` | off | switch | user | `win/serve.ps1:294` |
| `-Rollback` | with `-Update`: switch back to the previous version (again: forward) | off | switch | user | `win/serve.ps1:295` |
| `-ExpectedUpdate` | Dashboard's confirmation fingerprint for the selected update artifact | empty | SHA-256 | developer | `win/serve.ps1:298` |
| `-Prerelease` | with `-Update`: pre-releases too, this once | off (`settings.json`'s `update_channel`) | switch | user | `win/serve.ps1:296` |
| `-Channel` | with `-Update` or `-Setup`: save `update_channel` in `settings.json`; pre-releases are offered, and named in the launch notice, only on `prerelease` | `stable` | `stable` \| `prerelease` | user | `win/serve.ps1:297` |
| `-Setup` | write `user\settings.json`: in a console it lists the cards and asks for the model folder (checked writable, its free space shown), the card order, port, local or network, the key policy, the update channel and check, shows them and writes them, then names a first test and the recommended profile for the card count with its download size. A re-run offers the current values. `-NoPrompt` takes the values from `-ModelDir`, `-Bus`, `-Port`, `-Listen`, `-ApiKey`, `-Channel`, `-UpdateCheck`, `-LogDir` and the profile (the default profile). A file a newer Brilliance wrote is not rewritten | off | switch | user | `win/serve.ps1:300` |
| `-Show` | with `-Setup`: print each setting's value and where it came from (a switch, the environment, `settings.json`, the default); writes nothing | off | switch | user | `win/serve.ps1:301` |
| `-UpdateCheck` | with `-Setup`: `update_check`, the launch notice's once-a-day check | on | `on` \| `off` | user | `win/serve.ps1:302` |
| `-LogDir` | with `-Setup`: `log_dir`, the folder of `-Background`'s default log | this folder | folder | user | `win/serve.ps1:303` |

### Profile comment lines

radiance skips these as comments; `serve.ps1` reads them from the profile.

<!-- settings: profile-comment -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `# brilliance-env:` | variables `serve.ps1` sets for the server: `NAME=VALUE`, several separated by commas, as many lines as needed, no trailing comment. The same names `-Env` takes; `-Env` overrides. | none | NAME=VALUE list | operator | `win/serve.ps1:1556` |
| `# brilliance-fetch:` | what `serve.ps1 -Fetch` fetches: `<owner/repo> <revision> [<file>]`; one line a profile. A trailing `[archived]` marks a local-only source: Desktop hides Download and `-Fetch` refuses it. Use `-Model` without `-Fetch` | none | repo, revision, optional file and marker | operator | `win/serve.ps1:1754` |
| `# brilliance-fetch-draft:` | where a model's drafter of its own (its `draft-model:` file) comes from: `<owner/repo> <revision> [<file>]`, inside the model's entry, indented like its keys (so the Sandbox's entry carries it). When the file is missing, a start offers to download it with its size; `-Fetch` fetches it with the model. One line an entry | none: a missing drafter can only be served without | repo, revision, optional file | operator | `win/serve.ps1:1809` |
| `# brilliance-draft-note:` | a line `serve.ps1` prints when the entry's drafter is missing: the speed it gives, how to make it. Inside the model's entry; as many lines as needed | none | text | operator | `win/serve.ps1:1812` |
| `# brilliance-fetch-template:` | where a model's chat template file (its `override-chat-template:`, such as ERNIE-5.5's `ernie55-chat-template.jinja`) comes from: `<owner/repo> <revision> <file>`, inside the model's entry. When the profile's path is not there, a file of that name beside the model is used, else `-Fetch` fetches this one (checked like the model), else a copy a complete fetch left in the store; each substitution prints which file it used (`BRILLIANCE_MODEL_TEMPLATE`). A missing one is offered for download in a console; otherwise the start stops, naming this line. To use a template file of your own, point `override-chat-template:` at it (there is no switch for this). One line an entry | none | repo, revision, file | operator | `win/serve.ps1:2041` |
| `# brilliance-fetch-sidecar:` | where a model's weight sidecar (its `weight-sidecar:` file, such as Mistral Medium 3.5's picture tower) comes from: `<owner/repo> <revision> [<file>]`, inside the model's entry. `-Fetch` fetches it with the model; a missing one is offered for download in a console, and otherwise the start stops naming the repository. One line an entry | none | repo, revision, optional file | operator | `win/serve.ps1:1955` |
| `# brilliance-fetch-adapter:` | where a Looper model's adapter (its plugin-options `looper-adapter:`, a `.safetensors` with its same-stem `.json`, docs/LOOP.md) comes from: `<owner/repo> <revision> <file.safetensors>`, inside the model's entry. When the profile's path is not there, a copy found by that repository in the model folders (`<folder>\<owner>\<repo>\<file>`: the `-Fetch` store, the package's `user\models` and `models`, the `hf` folder the profile's path names, the one the model sits in) is used, else `-Fetch` fetches the file and its `.json` (checked like the model); each substitution prints which file it used (`BRILLIANCE_MODEL_ADAPTER`). A missing one is offered for download in a console, and the Desktop app offers it in its download review; otherwise the start stops, naming the file and this line. One line an entry | none | repo, revision, file | operator | `win/serve.ps1:2130` |

### `user\settings.json`: saved settings

`serve.ps1 -Setup` writes it; every start reads it. It lives in `user\` beside `versions\` in an install
`-Update` manages, else beside `serve.ps1` (Scoop keeps it across updates). UTF-8 without a byte-order mark;
every key is optional. Unknown keys are kept and left alone (each start notes them); a file with a higher
`schema` (a newer Brilliance) is read for the keys this version knows and is not rewritten by `-Setup`.
Your own profiles go in `user\profiles\`, which `serve.ps1` searches before the packaged `profiles\`.

**Precedence, the same everywhere** (a start, `-Fetch`, `-Install`, `-Update`): a switch, then the
environment, then `settings.json`, then the built-in default; below `settings.json` comes the profile's own
`server:` block. The environment layer is `BRILLIANCE_HF_CACHE` for the model folder, `HIP_VISIBLE_DEVICES`
for the cards and `BRILLIANCE_NO_UPDATE_CHECK` for the check. **The listener and the key have none:**
`serve.ps1` ignores `BRILLIANCE_SERVER_*` left in a shell, so a stray value never opens a server to the
network. A start prints one line naming each value `settings.json` or the environment chose
(`serve: settings: cards 3,9 for 2 cards (settings.json); ...`); `-Install` puts them in the service's own
environment and says so; `serve.ps1 -Setup -Show` lists them all with their sources.

| Key | Meaning | Default | Values |
|---|---|---|---|
| `schema` | the file's format | 1 | whole number |
| `model_dir` | where `-Fetch` stores models (`<dir>\<owner>\<repo>`), and radiance a repo-id model (`BRILLIANCE_HF_CACHE` for it) | `%LOCALAPPDATA%\radiance\hf` | folder |
| `cards` | PCI buses by card count: a profile that needs N cards (its largest `tp`) takes `"N"`, else the first N of `"order"`. `-Setup` writes the order you give and each count from it | every discrete card | `{"order": [3, 9], "1": [3], "2": [3, 9]}` |
| `port` | the listening port | the profile's | 1-65535 |
| `listen` | the listen address | the profile's | `local` (127.0.0.1), `lan` (0.0.0.0), an IP address |
| `api_key` | the key policy. **Safety:** never the key itself, which is refused; `file:PATH` names a file holding only the key | the profile's | `off` \| `env:NAME` \| `file:PATH` |
| `update_channel` | the channel `-Update` and the launch notice follow | `stable` | `stable` \| `prerelease` |
| `update_check` | the launch notice's once-a-day check (`BRILLIANCE_NO_UPDATE_CHECK=1` turns it off whatever this says) | `true` | `true` \| `false` |
| `profile_default` | the profile `serve.ps1` starts when none is named | none | a profile's name |
| `log_dir` | the folder of `-Background`'s default log | the current folder | folder |

### `tools\serve-bg.ps1`: start radiance in a console of its own

For tests and measurements: a hidden console, so `stop-server.ps1` can stop it with Ctrl-Break. Prints the server's process id. `serve.ps1 -Background` starts the server through it. To prevent `cmd /v:on` from changing a path, the script exits with status 2 before launch if `-Bin`, `-Config` or `-Log` contains `!` or `%`. Move or rename the folder.

<!-- settings: ps:serve-bg.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Bin` | the folder holding `radiance.exe` | required | folder | developer | `win/tools/serve-bg.ps1:22` |
| `-Config` | the YAML file | required | path | developer | `win/tools/serve-bg.ps1:23` |
| `-Log` | the log file; it ends with `radiance exit status N` | required | path | developer | `win/tools/serve-bg.ps1:24` |
| `-Devices` | sets `HIP_VISIBLE_DEVICES` (HIP indices) | the caller's | indices | developer | `win/tools/serve-bg.ps1:25` |
| `-RadianceHome` | sets `RADIANCE_HOME` | beside the executable | folder | developer | `win/tools/serve-bg.ps1:26` |
| `-Append` | add to the log rather than start it afresh | off | switch | developer | `win/tools/serve-bg.ps1:28` |
| `-Ppc` | sets `BRILLIANCE_PPC=1`: a process-per-card job; the id printed is its supervisor's | off | switch | developer | `win/tools/serve-bg.ps1:29` |

### `tools\stop-server.ps1`: stop a server with Ctrl-Break

The engine drains, frees its pools and exits. Nothing is force-killed.

<!-- settings: ps:stop-server.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-ProcessId` | the server's process id | required | process id | operator | `win/tools/stop-server.ps1:33` |
| `-WaitS` | seconds to wait for the exit; a server still running then is reported (exit 3) and left alone. **Safety:** never follow it with a forced kill of a GPU process. | 120 | whole seconds | operator | `win/tools/stop-server.ps1:33` |
| `-Exe` | the radiance.exe that sends the Ctrl-Break (`radiance --send-ctrl-break`) | the package's `bin\radiance.exe`, else the server's own, else the source tree's build | path | operator | `win/tools/stop-server.ps1:33` |

### `tools\serve-pipe.ps1`: run a two-stage pipeline

Starts two hidden radiance servers and a Python 3 proxy. See the Flash-Next pipeline example in
`SUPPORT.md`.

<!-- settings: ps:serve-pipe.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Profile` | pipeline profile for both stages | required on start | name or path | operator | `win/tools/serve-pipe.ps1:33` |
| `-First` | PCI buses for stage 0 | required on start | comma-separated buses | operator | `win/tools/serve-pipe.ps1:34` |
| `-Last` | PCI buses for stage 1 | required on start | comma-separated buses | operator | `win/tools/serve-pipe.ps1:35` |
| `-Port` | proxy port, with the stages on the next two ports | 8000 | TCP port | operator | `win/tools/serve-pipe.ps1:36` |
| `-Cut` | layer where stage 1 begins | the profile's cut, otherwise half the layers | layer index | developer | `win/tools/serve-pipe.ps1:37` |
| `-Exe` | radiance executable used by both stages | resolved by `serve.ps1` | path | developer | `win/tools/serve-pipe.ps1:38` |
| `-LogDir` | folder for the proxy and stage logs | `logs\pipe-<Port>` | folder | operator | `win/tools/serve-pipe.ps1:39` |
| `-State` | file that records the pipeline's process IDs for stopping it | `pipe-<Port>.json` beside the log folder | path | operator | `win/tools/serve-pipe.ps1:40` |
| `-Listen` | proxy bind address | 127.0.0.1 | IP address | operator | `win/tools/serve-pipe.ps1:41` |
| `-Python` | Python 3 executable for the proxy | `python` on PATH | executable name or path | operator | `win/tools/serve-pipe.ps1:42` |
| `-StaggerS` | seconds after stage 0 listens before stage 1 starts | 90 | whole seconds | developer | `win/tools/serve-pipe.ps1:43` |
| `-WaitS` | seconds to wait for each stage to listen | 900 | whole seconds | operator | `win/tools/serve-pipe.ps1:44` |
| `-Env` | extra environment settings for both stages | empty | `NAME=value` entries | developer | `win/tools/serve-pipe.ps1:45` |
| `-Stop` | stop the proxy and the stages recorded in the state file | off | switch | operator | `win/tools/serve-pipe.ps1:46` |
| `-Model` | use a local model container in both stages | from the profile | path | operator | `win/tools/serve-pipe.ps1:47` |

### `tools\reload-server.ps1`: reread the YAML

What `kill -HUP` does on Linux: the running server rereads its `--config` (as `POST /admin/reload` does).
With one process per card, give the id of the process that was started: it passes the reload to rank 0. Where
nothing takes the reload the script exits 2 and names `POST /admin/reload`.

<!-- settings: ps:reload-server.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-ProcessId` | the server's process id | required | process id | operator | `win/tools/reload-server.ps1:27` |

### `libexec\brilliance\hfget.ps1`: fetch a Hugging Face repo

`hfget.ps1 <repo-id> [dest-dir] [revision] [file] [-Plan]`. radiance runs it for a repo-id `model:`, and `serve.ps1 -Fetch` runs it. Reads `HF_TOKEN`, `HF_ENDPOINT` and `HFGET_JOBS`.

<!-- settings: ps:hfget.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Repo` | the repo id, `owner/name` (first positional) | required | owner/name | user | `win/libexec/hfget.ps1:97` |
| `-Dest` | the destination folder (second positional) | `<store>\<owner>\<repo>` (see `BRILLIANCE_HF_CACHE`) | folder | user | `win/libexec/hfget.ps1:98` |
| `-Rev` | the revision (third positional) | main | branch, tag or commit | user | `win/libexec/hfget.ps1:99` |
| `-Only` | one file of the repo (fourth positional); needed when the repo holds several `.rad` containers | the whole repo | file name | user | `win/libexec/hfget.ps1:100` |
| `-Plan` | print the plan (commit, files, sizes) and transfer nothing | off | switch | user | `win/libexec/hfget.ps1:101` |
| `-PlanJson` | Lists file paths and sizes in bytes as JSON for the Desktop download review, then exits before transferring files. | off | switch | internal | `win/libexec/hfget.ps1:102` |
| `-ResolvedTo` | a file where hfget writes the folder it used for the repo (the current name's folder, or a folder under a renamed repository's old name that holds the file; `win/libexec/repo-aliases.json`), so `serve.ps1` and radiance serve from it | unset (not written) | file path | internal | `win/libexec/hfget.ps1:104` |
| `-KeepParts` | a split container (`.rad.part-NN` with `SHA256SUMS`): keep the parts after they are checked and joined | off (the parts are deleted once the joined file checks) | switch | user | `win/libexec/hfget.ps1:103` |

### `tools\validate-rdna4.ps1`: check the package on an RX 9060 or RX 9070 card

Runs the checks `docs\VALIDATE-RDNA4.md` describes on one card, in order, one process at a time: the
card (its name, VRAM and the VRAM already in use) and its architecture, `device_test`, named
`r4d_selftest` cases, (with `-Model`) a MiniCPM5-2B load, one chat request and a Ctrl-Break stop, and
(with `-Qwen4Model`, on a 16 GB card with 32 GB of RAM) the same for `qwen4-35b-1card-16g`. It stops
before running anything on a card the package is not built for (exit 2). It sorts the card: an RX 9060
series card (gfx1200) and an RX 9070 series card (gfx1201) get a prefilled issue link for their form; a
Radeon AI PRO card, the maintainers' own, gets a general check and no issue. It writes `report.md` with
personal details removed. It downloads nothing, posts nothing and never ends a process by force.
`tools\validate-gfx1200.ps1`, the kit's 0.4.5 name, runs it with the same arguments.

<!-- settings: ps:validate-rdna4.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Bus` | the PCI bus of the card to check, as Device Manager shows it | the only discrete card; required with several | decimal bus | user | `win/rdna4/validate-rdna4.ps1:81` |
| `-Model` | `minicpm5-2b-iq8r.rad` for the model, chat and stop steps | none: those steps are skipped | path | user | `win/rdna4/validate-rdna4.ps1:82` |
| `-Qwen4Model` | `qwen4-35b-a3b-iq4r-v4-df2.rad` for the qwen4 steps (`qwen4-35b-1card-16g`) | none: those steps are skipped | path | user | `win/rdna4/validate-rdna4.ps1:83` |
| `-Port` | the loopback port the model steps serve on; it must be free | 8000 | TCP port | user | `win/rdna4/validate-rdna4.ps1:84` |
| `-Out` | the folder for `report.md` and every step's log | `user\validation\<date-time>` in the package | folder | user | `win/rdna4/validate-rdna4.ps1:85` |
| `-StepTimeoutMin` | how long one test process may run before the kit stops waiting (exit 4). **Safety:** the process is left running, never ended by force | 20 | whole minutes | user | `win/rdna4/validate-rdna4.ps1:86` |
| `-IgnoreOtherProcesses` | start although a `radiance`, `r4d_selftest` or `device_test` process is running; only when they use other cards | off | switch | user | `win/rdna4/validate-rdna4.ps1:87` |

## The YAML profile

A profile (`profiles\<name>.yaml`) is radiance's whole configuration. `radiance --help` prints these keys
by level, and [docs/GUIDE.md](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE.md#key-reference),
[docs/MULTIMODEL.md](https://github.com/adamczhang/Brilliance/blob/main/docs/MULTIMODEL.md) and
[docs/GUIDE-BRILLIANCE.md](https://github.com/adamczhang/Brilliance/blob/main/docs/GUIDE-BRILLIANCE.md) explain them. A key belongs under its **Level**:
`server:` for the process, `memory:` for every model, and every other option to a model's entry under
`models:` (or to `defaults:`, merged under every model). A switch is set with `true`. Each option has a
command-line spelling, `--KEY`, which radiance refuses on its command line, printing the YAML it means.
The YAML spells four flags differently: the entry's name under `models:` is the served model name, and
`server.log: debug` or `trace` replaces `-v` and `-vv`.

### The file's levels and fleet keys

Read by `core/fleet/config.cpp`; durations are `250ms`, `30s`, `30m` or `2h`. A top-level key starting `x-` is ignored (a place for YAML anchors).

<!-- settings: yaml -->

| Key | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `server` | the process's level: listening, keys, HTTP limits, `log:`, and the keys marked `server:` below |  | map | user | `core/fleet/config.cpp:89` |
| `log` | under `server:`: the log level | info | `info` \| `debug` \| `trace` | operator | `core/fleet/config.cpp:414` |
| `cards` | top level: the cards any model may use; on a model: the cards it may be placed on (ordinals as radiance sees them, after `serve.ps1 -Bus`) | all | `all` \| `[N, ...]`, 0-63 | operator | `core/fleet/config.cpp:79` |
| `capabilities` | A model's declared capabilities for discovery before loading. | none | mapping | operator | `core/fleet/config.cpp:78` |
| `capabilities-cache` | Optional server file that remembers a loaded model's capabilities for later discovery. | none | path | operator | `core/fleet/config.cpp:424` |
| `metadata` | Operator metadata included in discovery for this model. | none | mapping | operator | `core/fleet/config.cpp:80` |
| `plugin-options` | Plugin settings by plugin name and option. A model can override each server-wide value. | none | {plugin: {key: value}} | operator | `core/fleet/config.cpp:80` |
| `request-defaults` | on a model or virtual id: image and video request fields a request gets when it leaves them out (`num_inference_steps`, `guidance_scale`, `size`, `loras`, `rebalance`, `latent_upscale`, `upscale_refine_steps`), and `recommended_steps` / `recommended_guidance` for its card; see docs/MULTIMODEL.md | none | map | operator | `core/fleet/config.cpp:80` |
| `size` | under `request-defaults:`: the picture or video size | the model's own | `WIDTHxHEIGHT`, as `1024x1024` | operator | `core/fleet/config.cpp:968` |
| `rebalance` | under `request-defaults:`: the image rebalance mode | the model's own | true \| false \| `legacy` \| `balanced` \| `detail` \| `subtle` | operator | `core/fleet/config.cpp:977` |
| `loras` | under `request-defaults:`: the adapters a request gets; `[]` asks for none | none | list of `{name, weight}` | operator | `core/fleet/config.cpp:1009` |
| `memory` | the memory level: `host-mib`, `disk-tier`, `card-headroom-mib` and the per-card pair, for every model |  | map | operator | `core/fleet/config.cpp:89` |
| `host-mib` | under `memory:`: Fleet's soft host budget for loads and parking. **Safety:** the process pin limit and Fleet's 8 GiB Available floor still apply. | 75% of host RAM, capped by the pin limit | MiB | operator | `core/fleet/config.cpp:688` |
| `disk-tier` | under `memory:`: the folder for the prefix cache's disk tier and park files | none | folder | operator | `core/fleet/config.cpp:692` |
| `card-headroom-mib` | under `memory:`: VRAM left free on a card, by card ordinal, in place of `gpu-headroom-mib` there (the card that drives a display). With one TP model it also sizes the split: the card with least room after its own reserve sets the common KV pool, and under `expert_tiered` the other cards put their extra room into resident experts | none | map, as `{0: 4096}` | operator | `core/fleet/config.cpp:718` |
| `pinned-numa-node` | under `memory:`: the NUMA node pinned host memory prefers, in place of the node nearest each card. **Windows:** no effect; only the Linux AQL backend places pinned memory by node. | unset (each card's own) | node number, 0-1023 | operator | `core/fleet/config.cpp:696` |
| `pinned-numa-policy` | under `memory:`: how pinned host memory keeps to its node: `prefer` lets the kernel spill it to another node; `bind` makes the kernel reclaim clean page cache on the node instead. New in Radiance 2.12. **Windows:** no effect; only the Linux AQL backend places pinned memory by node. | prefer | `prefer` \| `bind` | operator | `core/fleet/config.cpp:704` |
| `queue-reserve` | under `memory:`: the hardware queues each card keeps ready for a model coming back. **Windows:** no effect; the native HIP backend opens no queues of its own. | 8 | 1-24 | operator | `core/fleet/config.cpp:714` |
| `expert-split` | a model (or `defaults:`) | the routed experts a layer each rank holds, comma-separated in rank order, even counts summing to the model's (deepseek41, glm5next). Replaces `RADIANCE_EXPERT_SPLIT` | the even split | comma-separated counts | developer | `core/config.cpp:2066` |
| `per-card-budget` | a model (or `defaults:`) | under an uneven `expert-split` on cards of different capacity, `on` sizes each card by its own memory: a larger card's surplus goes to its weights pool, so it keeps more experts resident. `off` keeps the smallest card's budget for every rank. Equal cards are unaffected. The same under process-per-card. Limits: `docs/GUIDE.md`, "Per-card budget known limits" | off | `on` \| `off` | developer | `core/config.cpp:2072` |
| `weight-sidecar` | a model (or `defaults:`) | A replacing sidecar supplies entries of the same name and logical shape in another encoding (`rad-sidecar` writes one). An extension sidecar (`sidecar.kind` extension) adds entries and metadata and can serve beside a separate drafter. `rad-sidecar MODEL.rad --mmproj GGUF -o FILE` writes a Pixtral extension sidecar for Mistral Medium 3.5. The engine refuses overlapping entry names and conflicting metadata for an extension. Sidecar weights load into pools | none | path | developer | `core/config.cpp:2079` |
| `control-vector-file` | Path to the model's control-vector GGUF. An invalid file refuses startup. | discovery | path | operator | `core/config.cpp:1172` |
| `draft-depth-lawless` | Cap drafts verified per row of a coupled block drafter when the row has no draft law. | 0 (off) | 0 to 16 | operator | `core/config.cpp:1481` |
| `scheduler` | the fleet scheduler's level |  | map | operator | `core/fleet/config.cpp:89` |
| `load-timeout` | under `scheduler:`: how long a request waits for its model to load | 120s | duration | operator | `core/fleet/config.cpp:744` |
| `swap-hold` | under `scheduler:`: while another model waits to load, a busy model that would be evicted is held until it has no active or queued requests, up to this long into the waiter's wait; then eviction proceeds. Must be below `load-timeout`. A pinned or held model is never a candidate anyway | 0 (off) | duration | operator | `core/fleet/config.cpp:746` |
| `drain-timeout` | under `scheduler:`: how long a model being evicted may finish its requests | 30s | duration | operator | `core/fleet/config.cpp:745` |
| `keepalive` | under `scheduler:`: the SSE comment interval while a request waits | 10s | duration | operator | `core/fleet/config.cpp:747` |
| `stuck-exit` | under `scheduler:`: a device stuck this long ends the process; 0 never | 60s | duration | operator | `core/fleet/config.cpp:748` |
| `warm-up` | under `scheduler:`: fill free VRAM, then host RAM, with models at start | true | true \| false | operator | `core/fleet/config.cpp:749` |
| `max-in-flight` | under `scheduler:` or on a model: cap the requests admitted at once (new admissions wait; running ones are never evicted); live with `POST /admin/max-in-flight` | `max-num-seqs` | 1 to 4096 | operator | `core/fleet/config.cpp:750` |
| `defaults` | any model key, merged under every model (not `aliases` or `cards`) |  | map | operator | `core/fleet/config.cpp:89` |
| `models` | the models, by name: the name is the model id requests use | required | map of name to model keys | user | `core/fleet/config.cpp:89` |
| `aliases` | on a model: more ids for it | none | list of names | user | `core/fleet/config.cpp:78` |
| `pool` | on a model with no model source: a virtual id, its members tried in order, the first resident one answering (`via` names the id asked) | none | list of model names | operator | `core/fleet/config.cpp:78` |
| `balance` | With pool, route to the resident member with the fewest requests in flight. Ties use list order. | false | true \| false | operator | `core/fleet/config.cpp:78` |
| `pool-spill` | On a virtual pool, start routing to another available member when a resident member is holding this many requests. Zero disables spill. | 0 | whole number | operator | `core/fleet/config.cpp:838` |
| `preload` | On a model or defaults, control whether it loads before the listener opens. Auto loads a pinned or sole model. | auto | auto \| true \| false | operator | `core/fleet/config.cpp:79` |
| `priority` | on a model: higher keeps VRAM and takes flex from lower | 0 | whole number | operator | `core/fleet/config.cpp:78` |
| `pin` | on a model: never leaves VRAM | false | true \| false | operator | `core/fleet/config.cpp:79` |
| `ttl` | on a model: park after this long without requests | never | duration | operator | `core/fleet/config.cpp:79` |
| `flex` | on a model: how far its KV and experts may shrink and grow for others: `{kv: {...}, experts: {...}}` | none | map | operator | `core/fleet/config.cpp:79` |
| `kv` | under `flex:`: the KV range: `min-tokens`, `max-tokens`, `weight` |  | map | operator | `core/fleet/config.cpp:1138` |
| `min-tokens` | under `flex: kv:`: the fewest KV tokens |  | whole number | operator | `core/fleet/config.cpp:1144` |
| `max-tokens` | under `flex: kv:`: the most KV tokens |  | whole number | operator | `core/fleet/config.cpp:1145` |
| `weight` | under `flex: kv:`: its share when KV is divided |  | number | operator | `core/fleet/config.cpp:1146` |
| `experts` | under `flex:`: the expert range: `min-mib`, `max-mib` |  | map | operator | `core/fleet/config.cpp:1138` |
| `min-mib` | under `flex: experts:`: the least expert VRAM |  | MiB | operator | `core/fleet/config.cpp:1150` |
| `max-mib` | under `flex: experts:`: the most expert VRAM |  | MiB | operator | `core/fleet/config.cpp:1151` |
| `park` | on a model: how it parks: `{vram: ..., ram: ..., restore: ..., weights: ...}` |  | map | operator | `core/fleet/config.cpp:79` |
| `vram` | under `park:`: what stays on the card | none | `none` \| `statics` \| MiB | operator | `core/fleet/config.cpp:1186` |
| `ram` | under `park:`: whether a parked model's weights go to host RAM | allowed | `required` \| `allowed` \| `never` | operator | `core/fleet/config.cpp:1186` |
| `restore` | under `park:`: how it comes back | auto | `auto` \| `full` \| `live` | operator | `core/fleet/config.cpp:1186` |
| `weights` | under `park:`: where a parked model's weights wait. `container` leaves those its container can rebuild with no copy, and the restore reads them again at the drive's speed; `ram` copies them to host memory while the host budget has room, and the restore copies them back over the link. New in Radiance 2.12 | container | `container` \| `ram` | operator | `core/fleet/config.cpp:1186` |
| `groups` | named groups of models: `together:` (loaded and parked together) or `exclusive:` (never resident at once) | none | map | operator | `core/fleet/config.cpp:90` |
| `together` | under a group: models loaded and parked together |  | list of names | operator | `core/fleet/config.cpp:815` |
| `exclusive` | under a group: models never resident at the same time |  | list of names | operator | `core/fleet/config.cpp:814` |

### Model, files and chat template

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `model` | a model (or `defaults:`) | the .rad container, a checkpoint served as it stands, or a Hugging Face repo id (owner/name), fetched before startup | none (required) | path | user | `core/config.cpp:689` |
| `model-revision` | a model (or `defaults:`) | the hub revision -- a branch, tag, full commit sha or refs/pr/N -- a repo id is fetched at; default the repo's moving main branch | main | branch, tag, commit or refs/pr/N | user | `core/config.cpp:696` |
| `download-dir` | `server:` | where a repo id is fetched to; default $XDG_CACHE_HOME/radiance/hf, else ~/.cache/radiance/hf | $XDG_CACHE_HOME/radiance/hf, else ~/ | folder | user | `core/config.cpp:692` |
| `radiance-home` | `server:` | where kernels/, architectures/ and quantizers/ live; several homes are searched in order, the first winning (a plugin an earlier home has shadows a later one's) | `RADIANCE_HOME` when it is set; else beside the executable (`share\radiance` in a package, `radiance_home` in a build tree) | folders separated by `;` on Windows (`:` elsewhere) | developer | `core/config.cpp:700` |
| `kernels` | `server:` | the kernel libraries to use, separated by ',' or ':', first wins; unnamed ones are not loaded. Default: every library found | every library found; else `RADIANCE_KERNELS` | comma-separated list | developer | `core/config.cpp:704` |
| `terms-file` | `server:` | the terms of use GET /terms serves, a UTF-8 file (.html or .htm as HTML, else plain text); an unreadable or empty file stops startup. Default: the built-in template (TERMS-OF-USE.md) | the built-in template | path | operator | `core/config.cpp:1580` |
| `generation-config` | a model (or `defaults:`) | a generation_config.json whose sampler settings become the default for requests that send none. Without it a <model>.generation.json beside the container is used, then the container's own generation.* metadata, then the built-in defaults | the container's | path | operator | `core/config.cpp:1636` |
| `override-chat-template` | a model (or `defaults:`) | a Jinja chat template file, used in place of the one the container carries | the container's template | path | operator | `core/config.cpp:1642` |
| `override-add-bos` | a model (or `defaults:`) | true or false: whether a raw prompt (`/completion`, `/v1/completions`, infill, `/tokenize`) gets a BOS token in front, in place of the container's tokenizer rule; a prompt that already opens with BOS gets no second one. `deepseek41-*` set it true (DeepSeek-V4.1's tokenizer adds none) | the container's rule | true or false | operator | `core/config.cpp:1645` |
| `voice-dir` | Directory with named WAV clips and a `prompt_text` transcript file for speech generation. Windows speech synthesis is unavailable. | none | path | operator | `core/config.cpp:1660` |
| `chat-template-kwargs` | a model (or `defaults:`) | variables handed to the chat template on every chat request: a JSON object, or @FILE to read one. Repeatable, a later key replacing an earlier one. A key the request's own chat_template_kwargs names is the request's, and a request that says anything about thinking replaces enable_thinking and reasoning_effort here | none | JSON | operator | `core/config.cpp:1793` |
| `reasoning-format` | a model (or `defaults:`) | auto (default): a reasoning block comes back as reasoning_content. none: it stays inline in content | auto | a mode | operator | `core/config.cpp:1811` |
| `rope-scaling` | a model (or `defaults:`) | yarn:FACTOR[:ORIG]: static YaRN over the container's own rotary keys, no reconvert (docs/YARN.md); none: off | none | spec | operator | `core/config.cpp:849` |

### Listening, keys and HTTP limits (under `server:`)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `host` | `server:` | listen address. Serving beyond loopback requires an explicit address here or `serve.ps1 -Listen`. **Safety:** `0.0.0.0` listens on every IPv4 interface. A keyless listener beyond loopback logs a startup warning. | 127.0.0.1 | IP address or host name | user | `core/config.cpp:1549` |
| `port` | `server:` | listen port | 8000 | whole number | user | `core/config.cpp:1550` |
| `api-key` | `server:` | require Authorization: Bearer KEY or X-Api-Key: KEY on every request but /health, /v1/health, /ping (the status alone), the dashboard page and /terms **Safety:** a key written into a file. Prefer `api-key-env`; `serve.ps1 -Install` refuses a profile that holds one. | none | text | operator | `core/config.cpp:1551` |
| `api-key-env` | `server:` | read the API key from the named environment variable; keeps it off the command line, where every process on the machine can read it An unset or empty variable stops startup rather than serving without a key. | none | name | user | `core/config.cpp:1559` |
| `allow-host` | `server:` | a Host name the keyless loopback-only routes (/diagnostics, /admin/control-vector, the LoRA and session admin) accept besides localhost; repeatable Widens the reads those routes answer to another Host name; a change still takes the operator key. | none (localhost only) | name | operator | `core/config.cpp:1563` |
| `operator-key-env` | `server:` | with no API key, read the operator key from the named environment variable. Requests that change the server (load, park, unload, pin, reload, cache reset, LoRA, control vectors, sessions) must carry it as Authorization: Bearer KEY or X-Api-Key: KEY; inference stays keyless. Without it or an API key those requests are refused, from this machine too. Guarded reads also require credentials by default, including on loopback. An unset or empty variable stops startup, and so does an API key beside it. | none | name | operator | `core/config.cpp:1572` |
| `trusted-proxy` | `server:` | a network whose sockets may name the client behind them via X-Forwarded-For, for the log; vouching changes attribution, never access; repeatable Changes log attribution only, never access. | none | network (CIDR) | operator | `core/config.cpp:1602` |
| `http-threads` | `server:` | HTTP workers kept while idle (default: one per core, at least 4) | one per core, at least 4 | whole number | operator | `core/config.cpp:1816` |
| `read-timeout` | `server:` | seconds a client may go silent while sending a request (default 30) | 30 | seconds | operator | `core/config.cpp:1818` |
| `write-timeout` | `server:` | seconds one write to a client may block (default 600) | 600 | seconds | operator | `core/config.cpp:1820` |
| `keep-alive-timeout` | `server:` | seconds an idle connection is held open between requests (default 5) | 5 | seconds | operator | `core/config.cpp:1822` |
| `max-body-mib` | `server:` | the largest request body; images and video arrive base64 inside it (default 512) | 512 | whole number | operator | `core/config.cpp:1824` |
| `retry-after` | `server:` | the Retry-After a 429 carries, in seconds (default 1) | 1 | seconds | operator | `core/config.cpp:1827` |
| `cors-origin` | `server:` | an origin whose pages may use this server from a browser, like `http://127.0.0.1:3000` (scheme, host and port; no path, no `*`); repeatable. A keyless server refuses requests from pages on any other origin with a 403. Clients that are no browser need none, and an API key holder is served whatever its origin. A WebSocket (`/v1/realtime`, `/v1/audio/speech/stream`) from a listed page also needs an API key (Radiance 2.12.1) | none (the server's own pages only) | origin | user | `core/config.cpp:1834` |
| `no-cors` | `server:` | allow no page on another origin, which is the default; refused together with `cors-origin` | false | true \| false (a switch) | operator | `core/config.cpp:1829` |
| `strict-api` | `server:` | refuse a request field the server does not know with a 400 naming it. Off, unknown fields are ignored and named in the `X-Radiance-Ignored-Fields` response header | false (ignored) | true \| false (a switch) | operator | `core/config.cpp:1878` |
| `process-per-card` | `server:` | one process for all cards (`false`), or one a card under a supervisor that never loads HIP (`true`), so each may pin up to its one card's shared-memory budget less 2 GiB (`win\MEMORY-MANAGEMENT.md`). `auto` serves in one process when it can pin the host memory the model asks for, else with one a card. Where the settings come close, it plans the model once first, with no weight loaded, and keeps the figures (`BRILLIANCE_PPC_PLANS`). The start checks the exact figure before it pins anything and changes shape in the same launch when it does not fit. It never splits a file one process per card would refuse. Any kind of model, on up to 8 cards (one card is served in one process); several models when each names as many `cards` as its `tp` and all share one card; every way to draft is carried (the model's own drafter, a tree, `--draft-coupling` with each `--draft-verify`, `--draft-suffix`, prompt lookup beside a drafter or alone), and so are the settings keyed by card number (`cards`, `card-headroom-mib`), which each process applies to its own card; `p2p: on` and LoRA adapters on a generating model are refused by name. `BRILLIANCE_PPC` overrides it either way | auto | auto \| true \| false | operator | `core/config.cpp:1840` |
| `ppc-pin-limit-gib` | `server:` | the most a process-per-card job pins over all its processes (each mailbox section counted once per process registering it). With `BRILLIANCE_PPC_PIN_LIMIT_GIB` the lower wins; it only lowers: above the default (the ranks' own caps, and Available RAM less the floor and the processes' allowances) it is clamped with a warning. A plan past it is refused before any pin, naming the largest equal pool per rank that fits | the job's default | GiB above 0 | operator | `core/config.cpp:1861` |
| `live` | `server:` | the live view: cards, throughput, draft acceptance, the expert plane. Redirected it prints one greppable key=value line instead | false | true \| false (a switch) | user | `core/config.cpp:2105` |

**A taken port is refused.** The server binds its `host` and `port` exclusively. If another server, or any
other program, already listens on them, the start stops before serving, with
`E server: cannot bind 127.0.0.1:8000: the port is already in use; ...`, and radiance exits 1. Stop the
other server or choose another `port`. A port Windows reserves (see
`netsh int ipv4 show excludedportrange protocol=tcp`) is refused with "access to the port was denied".
A restart on the same port right after a stop binds normally. A Linux build of the same source binds the same
way (`SO_REUSEADDR` without `SO_REUSEPORT`, so a second process cannot share the port); that build is not tested
on Windows.

### Cards, tensor parallel and the link between cards

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `tp` | a model (or `defaults:`) | tensor-parallel ranks | 1 | whole number | user | `core/config.cpp:709` |
| `tp-wire` | a model (or `defaults:`) | cross-rank all-reduce payload: exact (default) or wht6, a lossy wire: rotated 6-bit at 2 ranks, tiered int8 at 3 and 4, none at 8 wht6 is lossy: output is no longer bit-identical to the exact wire. | exact | a mode | operator | `core/config.cpp:710` |
| `tp-wire-min-kb` | a model (or `defaults:`) | smallest all-reduce, in KiB, the lossy wire is used for | 128 | whole number | operator | `core/config.cpp:714` |
| `tp-attn-split` | a model (or `defaults:`) | heads (default) \| rows -- how a prefill-sized step's attention splits over the ranks: rows gives each rank all heads of its rows, a faster prefill for the projections at full width on every card; not bit-identical to heads | heads | heads \| rows | operator | `core/config.cpp:738` |
| `weight-prefetch` | a model (or `defaults:`) | on (default) \| off -- read a GEMM's weight into the cache beside the collective before it; off for an engine that shares its cards with another server. On Windows, where the cards exchange through pinned host memory, off is faster: Qwen3.8-Flash-Next at TP2 updated in 13.1 ms against 18.2 ms, +37% single-stream decode, greedy text identical, prefill unchanged, so every shipped two- and four-card profile sets off. The default stays on for cards that exchange directly (docs/GUIDE.md section 4.11) | on | on \| off | operator | `core/config.cpp:744` |
| `p2p` | a model (or `defaults:`) | how the collectives reach the other cards: auto (default) asks the driver, on requires peer access and stops without it, off exchanges through pinned host memory | auto | a mode | operator | `core/config.cpp:748` |
| `link-probe` | a model (or `defaults:`) | on: at startup, before anything is placed on a card, time a 32 MiB copy each way between pinned host memory and each serving card, one card at a time (about 20 to 40 ms a card), and print `link: rank R (bus B) host->card X GB/s, card->host Y GB/s`; with two or more cards, warn when a card carries under half the fastest card's figure (the slower direction), since prefill and every multi-card step run at its pace. The width and generation Windows reports say what a link was trained to, not what it carries (GitHub #5). Under process-per-card each rank times its own card and rank 0's log carries the comparison. off: nothing is measured or printed. Nothing is kept | on | on \| off | operator | `core/config.cpp:825` |
| `shard-trunk` | a model (or `defaults:`) | shard a replicated shared expert across the ranks: auto (default) weighs the bytes saved against the extra collectives, on forces it, off keeps it replicated. Off while drafting. New in Radiance 2.6 | auto | auto \| on \| off | operator | `core/config.cpp:716` |
| `shard-attn` | a model (or `defaults:`) | shard the attention heads across the attention world: auto (default) weighs the bytes saved against the extra collectives, on forces it, off keeps them replicated. Off while drafting. New in Radiance 2.6 | auto | auto \| on \| off | operator | `core/config.cpp:727` |

### Memory and where weights live

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `adaptive-vram-mib` | a model (or `defaults:`) | Reserve up to this many MiB for movable experts. Windows can reclaim the space under desktop memory pressure. Requires one discrete GPU, one model, `expert_tiered`, HIP virtual memory and host copies of the experts. The initial KV budget may shrink. | 0 (off) | integer 0 to 4096 | operator | `core/config.cpp:863` |
| `gpu-memory-mib` | `memory:` or a model | VRAM claimed on every card; the rest is left unclaimed. Not with gpu-headroom-mib | 0 (unset: `gpu-headroom-mib` applies) | whole number | user | `core/config.cpp:867` |
| `gpu-headroom-mib` | `memory:` or a model | VRAM left unclaimed on every card (default 96). Not with gpu-memory-mib. What other programs on a card take after the start reads it comes out of this; if that leaves a card short, startup stops naming them (Windows; the startup log lists what they hold) | 96 | whole number | user | `core/config.cpp:871` |
| `host-headroom-mib` | `memory:` or a model | host RAM to leave free for the system when radiance pins its host memory at startup (default 4096) **Safety:** lowering it leaves Windows less free RAM while radiance pins its host memory. | 4096 | whole number | operator | `core/config.cpp:927` |
| `host-pool-mib` | a model (or `defaults:`) | pinned host tier for weights, in all: the ranks of a model pin equal shares of it (N / tp each) **Safety:** pinned host memory comes out of the Windows pin budget (see `BRILLIANCE_PIN_LIMIT_GIB`); leave the machine room (`host-headroom-mib`). | 0 (no host pool) | whole number | operator | `core/config.cpp:919` |
| `kv-cache-dtype` | a model (or `defaults:`) | `i8` stores K and V as int8 with one scale each per token and head. `i6r` and `i4r` use rotated 6- and 4-bit codes where the architecture plugin supports them, using about three quarters and half the bytes of `i8`, respectively. `fp8` (E4M3) serves GLM-5.3's latent cache and DeepSeek-V4.1's compressed latent and index keys | bf16 | bf16 \| i8 \| i6r \| i4r \| fp8 | user | `core/config.cpp:874` |
| `state-cache-dtype` | a model (or `defaults:`) | f32 (default) \| f16 -- the recurrent state cache (delta net): f16 halves the state pool, its checkpoints and its traffic, and is lossy; the qwen35 plugins serve it | f32 | f32 \| f16 | operator | `core/config.cpp:882` |
| `kv-streaming` | a model (or `defaults:`) | stream sparse attention KV through a VRAM ring. The older kv-resident spelling is an alias | off | on, off or a token count | operator | `core/config.cpp:887` |
| `lora-merge` | a model (or `defaults:`) | combine LoRA weights before image and video generation. Auto only merges when slots would truncate | off | on, off or auto | operator | `core/config.cpp:1115` |
| `aligner` | a model (or `defaults:`) | speech alignment model for timestamp requests | none | model name | operator | `core/config.cpp:1665` |
| `keep-token` | a model (or `defaults:`) | preserve a control token in chat responses | none | token | operator | `core/config.cpp:1803` |
| `kv-host-tokens` | a model (or `defaults:`) | with `kv-resident`: the tokens every sequence together keeps in the streamed group's host copy. At least `max-model-len` plus one step; a full copy evicts the prefix cache, then preempts | 0 (`max-num-seqs` x `max-model-len`) | whole number | operator | `core/config.cpp:912` |
| `placement` | a model (or `defaults:`) | the placement strategy: all_vram keeps every weight on the cards; layer_offload and expert_tiered put some in the host pool or on the disk tier; auto picks the first that fits | auto | all_vram \| layer_offload \| expert_tiered \| auto | operator | `core/config.cpp:1154` |
| `embedding-placement` | a model (or `defaults:`) | ram (default) \| vram: where the token embedding lives. ram pins it in host memory beside host-pool-mib, read over the link in place; by default a model whose output head reads the table, or a host without the memory, keeps it on the card | ram | ram \| vram | operator | `core/config.cpp:931` |
| `vision-tower-placement` | a model (or `defaults:`) | Keep encoder weights on the GPU with `vram` or pin them in host memory outside `host-pool-mib` with `ram`. Matching towers share one host copy per process. On Windows, `disk` reads and temporarily pins the BF16 vision tower for each encoder pass. It requires one Qwen4 MoE model on one discrete GPU, `expert_tiered`, media enabled and a local fixed-drive `.rad` file. | vram | vram \| ram \| disk | operator | `core/config.cpp:938` |
| `ngram-placement` | a model (or `defaults:`) | auto (default) \| vram \| ram \| disk: where an n-gram embedding table lives (Qwen3.8-Flash-Next: 47.7 GiB). vram puts all of it on every card; ram copies it into host memory at load, pinned for the cards to read (locked, where only a host kernel reads it); disk reads its rows from the container on the host. auto takes the first of the three that holds it: a RAM copy only with the larger of 6 GiB and the host headroom left free beside it, and on Windows never for a table larger than a quarter of RAM where the host gather can read the file (its rows are prefetched, so a cold prefill runs at the warm speed). An explicit ram keeps only the host headroom, as before. ram=DIR makes the pinned copy a file in DIR (a tmpfs) mapped shared, so two engines on separate cards hold one table: the first fills it, the last to exit deletes it | auto | auto \| vram \| ram \| disk | operator | `core/config.cpp:956` |
| `ngram-warm` | a model (or `defaults:`) | read an n-gram table on the disk tier once at load into the OS file cache (Windows, where the gather reads the container's mapping). The cache remains reclaimable. Startup skips warming and logs why unless available memory covers the table plus the larger of 6 GiB and the configured host headroom. | false | true \| false (a switch) | operator | `core/config.cpp:976` |
| `weights-disk-tier` | a model (or `defaults:`) | read weights that fit neither VRAM nor the host pool from the container on disk (O_DIRECT) -- the file tier, units on Tier::SSD; a routed expert is read a layer at a time, so a step is paced by the drive. On Windows, explicitly setting false also prevents the automatic disk fallback on eligible one-card loads | false | true \| false (a switch) | operator | `core/config.cpp:983` |
| `weights-file-relayout` | a model (or `defaults:`) | with weights-disk-tier, let the file tier take a routed expert whose kernel relays its container planes: read and relaid on every read (one whole, unsharded expert at a time) | false | true \| false (a switch) | operator | `core/config.cpp:989` |
| `expert-ram-mib` | a model (or `defaults:`) | Keep up to N MiB of overflow experts in ordinary RAM across all ranks when the file tier is enabled. The engine loads these experts once and copies them through pinned windows. At least 6 GiB of host RAM must stay free. On Windows, if you omit this setting and the one-card memory adjustment enables the file tier, the engine tries to hold the entire initial overflow in RAM. If it cannot, it reads those experts from the file. Set 0 to disable the automatic store. | 0 | whole number | operator | `core/config.cpp:994` |
| `expert-profile` | a model (or `defaults:`) | rank the expert plane by this radiance-expert-stats JSON's decode counts instead of the container's activation profile, which is prefill-heavy: decode-hot experts differ. The planner keeps the hottest resident; expert-pin-top makes a chosen slice unmovable. Brilliance: a relative path is taken from the YAML file's folder (a profile's expert profile ships beside it in `profiles\`) | none | file | operator | `core/config.cpp:2083` |
| `expert-pin-top` | a model (or `defaults:`) | pin the hottest fraction F of the routed experts (0 < F <= 1) by expert-profile's share: heat never demotes them, so the decode-hot set stays resident while the rest streams. 0 is off | 0 (off) | number | operator | `core/config.cpp:2089` |
| `draft-expert-placement` | a model (or `defaults:`) | where a draft head's (MTP/DSpark) routed experts live. host pins them in the host pool before any strategy runs, read in place like a pooled expert: the drafter's experts fit beside a trunk that already fills the card, instead of the strategy having to make room on the card. vram (RadianceErnie55) reserves card room for them at bring-up and pins them resident there ahead of the profiled trunk experts (multi-layer DSpark drafters; the start logs how many it pinned). auto (the default) leaves them to the strategy | auto | auto \| vram \| host | operator | `core/config.cpp:2095` |
| `deterministic` | a model (or `defaults:`) | pin placement to the plan the loader made, so the resident set cannot change under the heat engine. The sampler is already order-independent and needs no pinning; note that this does NOT make the engine bit-reproducible across batch positions Not bit-reproducible across batch positions. | false | true \| false (a switch) | operator | `core/config.cpp:1199` |
| `prefill-stage` | a model (or `defaults:`) | auto (default) \| on -- on also runs the prefill stager on a static plan (`deterministic: true`): a ring of two layers' pooled experts, kept out of the experts' VRAM, into which a prompt step of more than the largest arena level (1,024 tokens at 2,048 batched tokens) copies each routed layer ahead of it instead of the GEMMs reading the pinned pool in place. Output is bit-identical either way; the ring is refused, with an I line, when the experts it displaces would not fit the host pool. auto runs the stager only on a dynamic plan, as before; on changes nothing on a dynamic plan. Any tiered profile may opt in, process-per-card or one process. With `weights-disk-tier` and the dense weights on the card, on also charges the file tier's staging at the routed experts' width, so the pool holds the experts the ring displaces (placement differs from auto; output does not). | auto | auto \| on | operator | `core/config.cpp:1205` |
| `place-shadow-slots` | a model (or `defaults:`) | Maximum spare slots per slab class for moving experts. A smaller reserve can keep more experts resident but delay swaps. | 0 (32) | 0 to 32 | operator | `core/config.cpp:1219` |
| `place-turnover-floor` | a model (or `defaults:`) | Minimum free slots per class for swaps during quiet periods of cache lending, capped by available turnover capacity. | -1 (32) | -1 to 1048576 | operator | `core/config.cpp:1223` |
| `copyless-residents` | a model (or `defaults:`) | keep a host copy of every movable expert for life (seeded at load), so demoting one is a drop with no card-to-host copy. The host pool must hold the whole expert plane. New in Radiance 2.6 **Safety:** pinned host memory for the whole expert plane, from the same budget as `host-pool-mib`. | false (the overflow pool) | true \| false (a switch) | operator | `core/config.cpp:1229` |
| `host-pool-noncoherent` | a model (or `defaults:`) | on: on a static plan (`deterministic: true`) with nothing on the file tier (no `weights-disk-tier` units, no `expert-ram-mib`) and no `copyless-residents`, the routed experts' pinned pool is allocated non-coherent, which a card reads in place faster; the rest of the host pool (staging, read windows) and every buffer a card writes or the host reads stay coherent. The budget is unchanged: the startup log's `host pool:` line gives each part's size and kind. off keeps the whole host pool coherent. **Windows:** the native HIP backend only; elsewhere the pool is coherent either way. Brilliance 0.4.0 | on | on \| off | operator | `core/config.cpp:1234` |

### Context, batching and scheduling

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `max-model-len` | a model (or `defaults:`) | context bound; 0 takes the model's training context | 0 (the model's training context) | whole number | user | `core/config.cpp:847` |
| `max-num-seqs` | a model (or `defaults:`) | the largest number of sequences one step may carry | 256 | whole number | user | `core/config.cpp:845` |
| `max-num-batched-tokens` | a model (or `defaults:`) | the largest token count one step may carry | 2048 | whole number | operator | `core/config.cpp:760` |
| `long-prefill-token-threshold` | a model (or `defaults:`) | cap a long prefill's chunk at N tokens while other requests exist (an adaptive floor: the budget over the eligible requests); 0 is off | 0 | whole number | operator | `core/config.cpp:821` |
| `busy-prefill-chunk` | a model (or `defaults:`) | a prefill chunk's share of a step that has other work: auto (default) leaves decode rows and new requests their room, off takes the whole step, N holds the chunk to N tokens | auto | a mode | operator | `core/config.cpp:762` |
| `prefill-interleave` | a model (or `defaults:`) | decode-only steps after each prefill chunk while other sequences decode, at most 64; auto fits them in a quarter of the chunk step's time, auto:SHARE in SHARE of it (0-4]; 0 lets every step carry a chunk; served default auto:0.25 (0 under deterministic, KL mode, generators) | auto:0.25 | whole number | operator | `core/config.cpp:775` |
| `mixed-step-target-ms` | a model (or `defaults:`) | soft duration target in milliseconds for a mixed prefill/decode step. The scheduler learns an aggregate prefill cap from completed mixed steps; 0 (default) is off | 0 | whole number | operator | `core/config.cpp:787` |
| `chunk-slices` | a model (or `defaults:`) | slice one prefill chunk into m layer-sliced sub-steps with the decode rows between them: off (default), auto, or m (1-8). Only a model whose plugin can run a layer range is sliced | off | off \| auto \| 1-8 | operator | `core/config.cpp:792` |
| `chunk-slice-target-ms` | a model (or `defaults:`) | with chunk-slices auto: the duration a sub-step targets, in milliseconds | 150 | whole number | operator | `core/config.cpp:813` |
| `chunk-slice-cost-pct` | a model (or `defaults:`) | with chunk-slices auto: the share of a chunk step's time the decode wait between two slices may pay, in percent; 0 turns slicing off | 10 | whole number | operator | `core/config.cpp:817` |
| `prefill-room-gate` | a model (or `defaults:`) | on: a fresh prefill starts only when its whole prompt plus one decode position fits beside every runner; off (the default) admits a prompt when its first chunk fits | off | a mode | operator | `core/config.cpp:831` |
| `preempt-wait-ms` | a model (or `defaults:`) | how long a preempted prefill may wait for the whole- recompute gate before reclaiming cache blocks and preempting the lowest-priority running request; 0 (default 5000) falls back on the next step | 5000 | whole number | operator | `core/config.cpp:836` |
| `prefill-span` | a model (or `defaults:`) | checkpoint intervals one step may carry of a prefill alone in its step, from the prompt's second interval on (default 1); needs max-num-batched-tokens of N intervals. Prompts prefilling side by side with nothing decoding take such steps one at a time, the fewest tokens left first. Every other step is planned at the budget less the extra intervals, and the checkpoints inside a span are not written | 1 | whole number | operator | `core/config.cpp:1244` |
| `prefill-span-pass` | a model (or `defaults:`) | step (default) \| piece -- the routed (MoE) block's pass of a spanned step: a pass an interval, or one pass over the whole step where the model runs such a step serially (Flash-Next at one or two ranks). Each expert's weight is then read once for all the step's rows; the arena grows by the expert planes' extra rows and the output differs from piece passes at tie level. Needs prefill-span above 1 | step | piece \| step | operator | `core/config.cpp:1253` |
| `prefill-span-first` | a model (or `defaults:`) | on (default) \| off -- whether a lone prefill may span from its first token; on: the first interval rides the span (its rows read QSA's selection, the same keys as the dense pass below the exactness bound, summed in another order) | on | off \| on | operator | `core/config.cpp:1275` |
| `prefill-span-min` | a model (or `defaults:`) | the shortest prompt, in tokens, a prefill spans for: auto (default) is 8 intervals where routed experts are read from host memory and 0 elsewhere; 0 spans every lone prefill | auto | whole number | operator | `core/config.cpp:1281` |
| `prefill-tail-snapshot` | a model (or `defaults:`) | on (default): a prompt's last chunk ends where the next turn's linear-state snapshot goes (prefix resume nearest), leaving its last tokens a step of their own (a lone spanned prefill on a model that snapshots inside a step takes it inside the chunk, no step more); off: the last chunk runs to the prompt's end, one step fewer, and a next turn resumes up to an interval earlier | on | a mode | operator | `core/config.cpp:1262` |
| `prefill-tail-64` | a model (or `defaults:`) | leave 64 to 79 trailing tokens after a linear checkpoint on 16-token nearest-resume grids, so an edited short suffix resumes from the checkpoint. May add one prefill step. New in Radiance 2.12 | off | true or false | operator | `core/config.cpp:1271` |
| `sched-max-wait-ms` | a model (or `defaults:`) | admission puts throughput first; a request waiting this long goes ahead of every request of its priority | 120000 | milliseconds | operator | `core/config.cpp:841` |

### Prefix cache and state checkpoints

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `prefix-cache-mib` | a model (or `defaults:`) | copy finished conversations' KV to host memory, up to N MiB, so their VRAM can go to experts and a return restores instead of re-prefilling. A full tier drops its least recently used entries. 0 is off. Off while a KV group streams (kv-resident) **Safety:** pinned host memory, from the same budget as `host-pool-mib`. | 0 (off) | whole number | operator | `core/config.cpp:1013` |
| `tier-restore` | a model (or `defaults:`) | how a restore from the host tier (`prefix-cache-mib`) meets the step. `sync`: the step that reads the restored conversation waits for its copy. `async` (upstream #863): the returning request waits while the copy lands and requests already in VRAM keep decoding; it is admitted on the first step after every card's copy has landed. Not used on a handoff prefill end (`handoff-pool-mib`, `handoff-p2p-mib`). Not measured on Windows yet | sync | sync \| async | operator | `core/config.cpp:1020` |
| `prefix-cache-ttl` | a model (or `defaults:`) | seconds a cached conversation no request uses is kept, in VRAM or host memory (default 3600). 0 keeps it until the memory is wanted | 3600 | seconds | operator | `core/config.cpp:1027` |
| `prefix-cache-ttl-stop` | a model (or `defaults:`) | true: when the last cached conversation would expire under `prefix-cache-ttl`, unload the idle model gracefully (drain and write `prefix-cache-save`); older expired conversations still discard as usual. The next request loads it again. Needs `prefix-cache-save` and a `prefix-cache-ttl` above 0 | false | true or false | operator | `core/config.cpp:1032` |
| `no-prefix-cache` | a model (or `defaults:`) | disable prefix caching | false (prefix caching on) | true \| false (a switch) | operator | `core/config.cpp:1333` |
| `prefix-resume` | a model (or `defaults:`) | where a prefix hit resumes: exact (default) only where an idle server's cold prefill of the prompt starts a chunk, so the hit answers bit-identically to a cold run; nearest at the deepest snapshot, up to a chunk less to re-prefill | exact | a mode | operator | `core/config.cpp:1342` |
| `checkpoint-interval` | a model (or `defaults:`) | linear-attention state checkpoint interval, in tokens | 2048 | whole number | operator | `core/config.cpp:1242` |
| `checkpoint-slots` | a model (or `defaults:`) | linear-state or sliding-window snapshots the server holds in total, in pinned host memory. Default auto: what checkpoint-policy keeps for a max-model-len session, plus one, for each of max-num-seqs, within an eighth of host memory. N fixes the total; 0 keeps none Pinned host memory. | auto | whole number | operator | `core/config.cpp:1288` |
| `checkpoint-staging-slots` | Pinned staging ring depth for disk checkpoints. A larger ring holds more pending snapshots and uses more pinned memory. | 2 | 2 to 32 | operator | `core/config.cpp:1328` |
| `checkpoint-policy` | a model (or `defaults:`) | which snapshots a session retains: geometric-backoff (default), tip-only, keep-all | geometric-backoff | name | operator | `core/config.cpp:1349` |
| `prefix-cache-save` | a model (or `defaults:`) | keep the prefix cache across a graceful restart: when the server stops cleanly (Ctrl-Break through `tools\stop-server.ps1`) or the model unloads, write the host tier and the checkpoint slots to FILE; at start, load it if the model, build and KV layout match, then delete it. Nothing is written while serving. Needs `prefix-cache-mib`. With `process-per-card` every other rank writes its share beside it, as FILE.rank1 and so on. The file is owner-only and is not read if anyone else can write it. New in Radiance 2.6 | off | file | operator | `core/config.cpp:1040` |
| `checkpoint-dtype` | a model (or `defaults:`) | the precision a snapshot stores an f32 recurrent state in: bf16 and f16 about halve a slot, so the same memory holds about twice the snapshots, and a resume then rounds the state once. The live state is not narrowed. New in Radiance 2.6 | f32 | f32 \| bf16 \| f16 | operator | `core/config.cpp:1302` |
| `checkpoint-dir` | a model (or `defaults:`) | keep the checkpoint slots in a sparse file `radiance-ckpt-<pid>-<n>.bin` in this folder instead of pinned host memory; only a two-slot pinned staging ring stays in RAM. A stopped server's leftover files are removed at the next start; that cleanup no longer races another engine in the same server creating its file, also when the folder is spelled another way. New in Radiance 2.6 **Windows:** the file is opened unbuffered (`FILE_FLAG_NO_BUFFERING`) and owner-only. | unset (pinned host memory) | folder | operator | `core/config.cpp:1317` |
| `checkpoint-io` | a model (or `defaults:`) | with `checkpoint-dir`: direct (default) reads and writes the file unbuffered; buffered goes through the operating system's file cache | direct | direct \| buffered | operator | `core/config.cpp:1324` |
| `prefill-model` | a model (or `defaults:`) | disaggregated prefill: this model's prompts are computed by the model NAME (the same container on other cards) and generated from here, so a long prompt never holds up the sequences decoding. Needs `prefix-cache-mib` on both and `handoff-pool-mib` on the prefill model. New in Radiance 2.6 | unset | a model name in the fleet | operator | `core/config.cpp:1047` |
| `handoff-pool-mib` | a model (or `defaults:`) | disaggregated prefill, on the prefill model: MiB of pinned host memory for computed prompts on their way to the model that generates from them. 0 is off **Safety:** pinned host memory, from the same budget as `host-pool-mib`. | 0 (off) | MiB | operator | `core/config.cpp:1054` |
| `handoff-p2p-mib` | a model (or `defaults:`) | disaggregated prefill, on the decode model: MiB a decode card of VRAM staging for a direct card-to-card handoff of the computed KV. 0 is off. **Windows:** the cards here have no peer access, so the arena does not open and the handoff uses the pinned host parcels (`handoff-pool-mib`). | 0 (off) | MiB | operator | `core/config.cpp:1059` |
| `handoff-min-tokens` | a model (or `defaults:`) | disaggregated prefill: the shortest prefix handed over; a shorter prompt is computed where it is generated | 1024 | tokens | operator | `core/config.cpp:1064` |
| `handoff-mixed-quant` | a model (or `defaults:`) | disaggregated prefill: let `prefill-model` be a different container of the same architecture, vocabulary and KV/state layout (another quantization) | false | true \| false (a switch) | operator | `core/config.cpp:1069` |

### Speculative decoding (drafting)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `num-speculative-tokens` | a model (or `defaults:`) | speculative window; 0 disables. Default auto: the drafter's own operating point, which the plugin states. A container with no draft head is unaffected -- auto resolves to 0. | auto (the drafter's own operating point) | whole number | user | `core/config.cpp:1354` |
| `spec-ngram` | a model (or `defaults:`) | speculate by prompt lookup alone: up to K drafts a step copied from what followed the latest earlier occurrence of the sequence's last n tokens (no weights, no draft pass). Sets the window to K; a draft head the container carries is not loaded. A proposal is verified only when its record says it pays at the measured step cost. 0 (default) off | 0 | whole number | operator | `core/config.cpp:1359` |
| `spec-ngram-min` | a model (or `defaults:`) | shortest pattern prompt lookup matches (default 2) | 2 | whole number | operator | `core/config.cpp:1367` |
| `spec-ngram-max` | a model (or `defaults:`) | longest pattern prompt lookup matches, tried first (default 4, at most 15) | 4, at most 15 | whole number | operator | `core/config.cpp:1369` |
| `draft-window` | a model (or `defaults:`) | fixed \| adaptive: how many drafts each sequence carries. fixed drafts num-speculative-tokens every step; adaptive makes that the ceiling and follows each sequence's acceptance and the measured step cost | fixed | fixed \| adaptive | operator | `core/config.cpp:1371` |
| `draft-short-from` | a model (or `defaults:`) | a block drafter that also serves a shorter block runs it from N decoding sequences on (0 never): the long block pays at one sequence, the short one at many. auto (the default): never for a chain, from 2 for a tree drafter | auto | whole number | operator | `core/config.cpp:1379` |
| `draft-coupling` | a model (or `defaults:`) | off (default) \| on -- a linear MTP drafter or DFlash2's walk samples each proposal from its own shortlist and the sampler couples the target's draw to it: more accepted drafts on sampled requests, the same output law, other tokens than off for a fixed seed | off | off \| on | operator | `core/config.cpp:1441` |
| `draft-verify` | a model (or `defaults:`) | token (default, alias rowwise) \| block \| traversal -- how a coupled draft chain is verified: token decides each row on its own (maximal coupling); block decides the whole chain at once (Block Verification, arXiv 2403.10444; switches draft-coupling on); traversal decides a root-to-leaf path bottom-up (Traversal Verification, arXiv 2505.12398; switches draft-coupling on). The same output law in every mode, more drafts accepted per step in block and traversal | token | token \| block \| traversal | operator | `core/config.cpp:1448` |
| `draft-depth` | a model (or `defaults:`) | fixed (default) \| adaptive -- a coupled serial chain stops within the step once the product of the head's probabilities along it falls below draft-depth-stop, and the next verify carries only the drafts made (1 .. draft-depth-max). Same output law (the rule reads the draft's own laws only); switches draft-coupling and traversal verification on (an explicit coupling off is refused; an explicit draft-verify token or block wins) and needs draft-window fixed (both choose the depth, so they are not served together) | fixed | fixed \| adaptive | operator | `core/config.cpp:1458` |
| `draft-depth0` | a model (or `defaults:`) | off \| on: under `draft-window: adaptive` the window may also choose depth 0 (no query pass and no verify row) where the measured plain step emits more tokens a millisecond. Same output | off | off \| on | operator | `core/config.cpp:1392` |
| `draft-probe` | a model (or `defaults:`) | with `draft-depth0: on`, a step at the drafting depth every N cycles at depth 0 keeps its estimate measured | 16 | 2-4096 | operator | `core/config.cpp:1399` |
| `draft-probe-backoff` | a model (or `defaults:`) | with `draft-depth0: on`, each probe that leaves depth 0 in place doubles the probe interval, up to N doublings; a move starts it over | 0 | 0-8 | operator | `core/config.cpp:1403` |
| `draft-hybrid` | a model (or `defaults:`) | on (default) \| off: beside a chain draft head, a sequence whose prompt lookup matches at least `draft-hybrid-match` tokens back verifies the lookup's proposal instead of the head's. Same output | on | off \| on | operator | `core/config.cpp:1407` |
| `draft-hybrid-match` | a model (or `defaults:`) | the lookup match `draft-hybrid` needs, in tokens | 8 | 1-256 | operator | `core/config.cpp:1414` |
| `draft-hybrid-max` | a model (or `defaults:`) | with `draft-hybrid: on`, a prompt-lookup copy proposes up to N drafts and the verify window widens to N rows past the head's depth; the head (a DFlash2 block drafter) keeps its own block. Needs `draft-window: fixed` and a chain (no tree, no `draft-depth: adaptive`, no `draft-suffix`); the start refuses otherwise, and refuses a plugin that sizes its drafter from the window. A window past 8 rows also turns off the fused GDN conv fold on every step | 0 (the head's depth) | 0-15 | developer | `core/config.cpp:1417` |
| `draft-max-lanes` | a model (or `defaults:`) | a block drafter drafts only while at most K sequences decode; above K the plain target step runs for all of them (counted in `radiance:draft_gated_steps_total`). 0 never gates | 0 | whole number | operator | `core/config.cpp:1385` |
| `draft-min-accept` | a model (or `defaults:`) | a block drafter stops drafting for a sequence whose smoothed tokens per verify step falls below X, and resumes above X + 0.4. Measure X for the model and load | off | a number above 1 | operator | `core/config.cpp:1429` |
| `dspark-walk` | a model (or `defaults:`) | off \| on: DeepSeek-V4.1's DSpark drafter walks its Markov tables over the whole vocabulary, as the reference does, instead of re-ranking the head's top candidates. Same output. No shipped profile drafts with DSpark | off | off \| on | developer | `core/config.cpp:1423` |
| `checkpoint-draft-window` | a model (or `defaults:`) | keep a block drafter's own sliding-window KV in the checkpoint slots of a model with linear state, so a prefix hit restores it. One drafter window more pinned host memory per slot; needs the prefix cache | off | flag | operator | `core/config.cpp:1335` |
| `draft-depth-max` | a model (or `defaults:`) | draft-depth adaptive: the deepest chain (default 0 = num-speculative-tokens) | 0 (= num-speculative-tokens) | whole number | operator | `core/config.cpp:1468` |
| `draft-depth-min` | a model (or `defaults:`) | draft-depth adaptive: rounds that always run (default 1) | 1 | whole number | operator | `core/config.cpp:1470` |
| `draft-depth-stop` | a model (or `defaults:`) | draft-depth adaptive: the chain goes on while its confidence is at least P (default 0.85) | 0.85 | probability (0, 1] | operator | `core/config.cpp:1472` |
| `draft-depth-lag` | a model (or `defaults:`) | draft-depth adaptive: rounds the decision trails the chain, 0 or 1 (default 1: the host decides while the next round runs) | 1 | whole number | operator | `core/config.cpp:1475` |
| `draft-depth-stat` | a model (or `defaults:`) | draft-depth adaptive: top (default, each round's largest probability) \| path (the probability of the token it drew) | top | seconds | operator | `core/config.cpp:1478` |
| `draft-depth-load` | a model (or `defaults:`) | off (default) \| on -- draft-depth adaptive with several sequences in a step: draft round j only for the rows whose expected accepted drafts pay their verify rows, the kernel tile they open and the round, at the measured throughput; fewer sequences than draft-depth-load-from keep the stop rule. Same output law | off | off \| on | operator | `core/config.cpp:1485` |
| `draft-depth-load-from` | a model (or `defaults:`) | draft-depth-load: the fewest drafting sequences of a step the load-aware rule decides (default 5) | 5 | whole number | operator | `core/config.cpp:1493` |
| `draft-depth-load-min` | a model (or `defaults:`) | draft-depth-load: rounds a load-aware step always runs (default 2) | 2 | whole number | operator | `core/config.cpp:1502` |
| `draft-depth-explore` | a model (or `defaults:`) | draft-depth-load: every Nth load-aware step of fewer than five drafting sequences verifies the whole chain, so the acceptance bins the rule never reaches are learnt (0 = never). Same output law | 20 | whole number | operator | `core/config.cpp:1497` |
| `draft-depth-load-late` | a model (or `defaults:`) | on (default) \| off -- draft-depth-load: choose each row's verified drafts again when the next verify is issued, from the laws read by then | on | on \| off | operator | `core/config.cpp:1505` |
| `draft-depth-load-calib` | a model (or `defaults:`) | draft-depth-load: online (default; acceptance by confidence, throughput and row/round/tile prices follow the running server) \| static (the built-in or given tables only) | on | a mode | developer | `core/config.cpp:1509` |
| `draft-depth-load-tok-ms` | a model (or `defaults:`) | draft-depth-load: tokens a millisecond by drafting sequences 1..8, comma-separated (a short list repeats its last; default built in) | built in | comma-separated list | developer | `core/config.cpp:1514` |
| `draft-depth-load-row-ms` | a model (or `defaults:`) | draft-depth-load: a verify row's milliseconds, by drafting sequences 1..8 | built in | comma-separated list | developer | `core/config.cpp:1517` |
| `draft-depth-load-round-ms` | a model (or `defaults:`) | draft-depth-load: a draft round's milliseconds, by drafting sequences 1..8 | built in | comma-separated list | developer | `core/config.cpp:1519` |
| `draft-depth-load-jump-ms` | a model (or `defaults:`) | draft-depth-load: what a verify of more than 16, 32, 48, 64 rows costs on top, in milliseconds (four numbers) | built in | comma-separated list | developer | `core/config.cpp:1521` |
| `draft-suffix` | a model (or `defaults:`) | off (default) \| on -- SuffixDecoding as a step selector on a serial head's chain: when the sequence's last draft-suffix-min-match tokens occurred earlier in its own prompt ++ output, a host-built step verifies the earlier continuation (a chain, up to draft-suffix-max rows) instead of the head's draft. Lossless; works beside the fixed chain, draft-verify traversal and draft-depth adaptive, not draft-verify block | off | off \| on | operator | `core/config.cpp:1524` |
| `draft-suffix-min-match` | a model (or `defaults:`) | shortest suffix match that selects a suffix step (default 6) | 6 | whole number | operator | `core/config.cpp:1532` |
| `draft-suffix-max` | a model (or `defaults:`) | most rows of a suffix step (default 7; the verify window becomes max(num-speculative-tokens, N), the head still drafts its own) | 7 | whole number | operator | `core/config.cpp:1534` |
| `draft-suffix-min-score` | a model (or `defaults:`) | cut the suffix chain where its path score (the product of the follower frequencies along it, SuffixDecoding's D) falls under D (default 0.3) | 0.3 | number | operator | `core/config.cpp:1538` |
| `draft-model` | a model (or `defaults:`) | A separate drafter container from `rad-drafter`, such as Mistral Medium 3.5's EAGLE head. It serves beside the model and can coexist with an extension `weight-sidecar`. A replacing `weight-sidecar` and a drafter share a slot, so pick one. `rad-convert --draft-model` embeds the drafter at conversion. `serve.ps1` offers to fetch a missing separate drafter | none | path | operator | `core/config.cpp:1542` |

### LoRA adapters and control vectors

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `lora` | a model (or `defaults:`) | NAME=PATH: serve a LoRA adapter beside the base model (repeatable). A text model takes a PEFT directory and serves it as model NAME; an image or video generator takes a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that a request names in loras. The base stays as it is | none | NAME=PATH | operator | `core/config.cpp:1075` |
| `lora-dir` | a model (or `defaults:`) | image and video generators: a request may name any NAME.safetensors under DIR in loras, opened when first asked for | none | folder | operator | `core/config.cpp:1091` |
| `edit-lora` | a model | image generators: `NAME` or `NAME:SCALE`, an adapter from `lora` or `lora-dir` that every `/v1/images/edits` request runs with; an edit that names adapters of its own is refused. Generations are unchanged. Set it on the model, not under `defaults:`. New in Radiance 2.12 | none | NAME or NAME:SCALE | operator | `core/config.cpp:1133` |
| `max-loras` | a model (or `defaults:`) | adapter slots resident at once (default: the number of lora, 2 with lora-dir alone). A text model's slot holds one adapter, a generator's one request's combination | the number of `lora` entries; 2 with `lora-dir` alone | whole number | operator | `core/config.cpp:1097` |
| `max-lora-rank` | a model (or `defaults:`) | the rank each slot is sized for (default 16 for a text model, 64 for a generator); a text model's larger adapter is refused, a generator's larger combination truncated | 16 (text), 64 (generator) | whole number | operator | `core/config.cpp:1105` |
| `lora-target-modules` | a model (or `defaults:`) | comma-separated HF module leaf names adapters may target (q_proj,k_proj,...). Default: what the lora adapters target. Needed with max-loras and no lora | what the adapters target | comma-separated list | operator | `core/config.cpp:1147` |
| `control-vector` | a model (or `defaults:`) | off \| on \| disabled: load the control-vector file found for this model and start requests off (off) or on (on). disabled -- the default, also with no flag at all -- loads nothing: no projection op is declared, and a request that asks for the vector is refused | disabled | off \| on \| disabled | operator | `core/config.cpp:1164` |
| `control-vector-slots` | a model (or `defaults:`) | hold N control vectors, uploaded, re-tuned and deleted while serving (`/admin/control-vectors`); a request's `control_vector` names one, and up to two stack. Implies `control-vector: off`; uploads are not kept across a restart or an unload | 0 (one, found at startup) | 0-64 | operator | `core/config.cpp:1178` |
| `control-vector-variant` | a model (or `defaults:`) | list MODEL:NAME, a name of this model whose requests run with the control vector on; the model's own name keeps control-vector's default. Needs control-vector off or on | the file's first | name | operator | `core/config.cpp:1186` |

### Sampling defaults (a request that names the field wins)

GC: the model's generation config: `generation-config:`, else `<model>.generation.json` beside the container, else the container's `generation.*` metadata.

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `temp` | a model (or `defaults:`) | default temperature for requests that do not set one | GC, else 1.0 | number | user | `core/config.cpp:1670` |
| `thinking-temperature` | a model (or `defaults:`) | Temperature inside recognized reasoning spans. A request can override it with `thinking_temperature`. Answers and tool calls use the ordinary temperature. This setting does not enable reasoning. | ordinary temperature | 0 (greedy) or 0.000001 to 2 | user | `core/config.cpp:1672` |
| `top-k` | a model (or `defaults:`) | default top_k for requests that do not set one; 0 is the 1024 most likely tokens, the sampler's candidate width | GC, else 0 (the 1024 most likely) | whole number | user | `core/config.cpp:1675` |
| `top-p` | a model (or `defaults:`) | default top_p for requests that do not set one | GC, else 1.0 | number | user | `core/config.cpp:1680` |
| `min-p` | a model (or `defaults:`) | default min_p (0 = off) for requests that do not set one. These four override whatever the container or its generation config asked for; unset, they are resolved from it | GC, else 0 | number | user | `core/config.cpp:1682` |
| `typical-p` | a model (or `defaults:`) | default typical_p for requests that do not set one, (0, 1] | GC, else 1 (off) | number | operator | `core/config.cpp:1731` |
| `presence-penalty` | a model (or `defaults:`) | default presence_penalty, [-2, 2] | GC, else 0 | number | operator | `core/config.cpp:1735` |
| `frequency-penalty` | a model (or `defaults:`) | default frequency_penalty, [-2, 2] | GC, else 0 | number | operator | `core/config.cpp:1737` |
| `repetition-penalty` | a model (or `defaults:`) | default repetition_penalty, > 0 | GC, else 1 (off) | number | operator | `core/config.cpp:1739` |
| `repeat-last-n` | a model (or `defaults:`) | default repeat_last_n, the tokens those penalties look back over; -1 is all | GC, else 64 | whole number | operator | `core/config.cpp:1741` |
| `dry-multiplier` | a model (or `defaults:`) | default dry_multiplier; 0 is DRY off | GC, else 0 (off) | number | operator | `core/config.cpp:1744` |
| `dry-base` | a model (or `defaults:`) | default dry_base, >= 1 | GC, else 1.75 | number | operator | `core/config.cpp:1746` |
| `dry-allowed-length` | a model (or `defaults:`) | default dry_allowed_length, >= 1 | GC, else 2 | whole number | operator | `core/config.cpp:1747` |
| `dry-penalty-last-n` | a model (or `defaults:`) | default dry_penalty_last_n; -1 is the whole context | GC, else -1 (all) | whole number | operator | `core/config.cpp:1749` |
| `dry-sequence-breakers` | a model (or `defaults:`) | default dry_sequence_breakers, a JSON array of at most 16 strings | GC, else the sampler's built-in list | JSON | operator | `core/config.cpp:1751` |
| `xtc-probability` | a model (or `defaults:`) | default xtc_probability, [0, 1] | GC, else 0 (off) | number | operator | `core/config.cpp:1759` |
| `xtc-threshold` | a model (or `defaults:`) | default xtc_threshold, [0, 1] | GC, else 0.1 | number | operator | `core/config.cpp:1761` |
| `reasoning-effort` | a model (or `defaults:`) | default reasoning_effort for chat requests that do not set one. The value goes to the model's chat template verbatim, so the legal set is the template's: Qwen3.8 takes xhigh\|medium\|low and defaults to xhigh, which on a short task can spend the whole token budget inside <think> and answer nothing. "none" turns thinking off, is passed as the template's own level, or, where the template always reasons (it never reads enable_thinking and has no such level; the startup log says so), gets its lowest level and, without tools, a thinking budget of 0 | none (the template's own) | seconds | user | `core/config.cpp:1687` |
| `reasoning-effort-map` | a model (or `defaults:`) | FROM=TO[,FROM=TO...]: a reasoning_effort a request sends, replaced before the chat template sees it -- high=xhigh lets a client that always sends OpenAI's top level reach Qwen3.8's. TO is checked against the template at startup; none and minimal turn thinking off, are passed where the template has levels by those names, or, where it always reasons, get its lowest level and, without tools, a thinking budget of 0. Repeatable | none | FROM=TO list | operator | `core/config.cpp:1696` |
| `reasoning-effort-budgets` | a model (or `defaults:`) | per effective effort (after `reasoning-effort-map`), the least and the most reasoning tokens: a map of efforts, each `{min-tokens: N, max-tokens: M}`. Before the minimum the reasoning block's close is masked; at the maximum the block is closed. A request's `reasoning.min_tokens` / `reasoning.max_tokens` override it. Needs reasoning tags of up to eight tokens each (`</think>` is one); a request that sets a bound on another model gets a 400 | none | map of `{min-tokens, max-tokens}` (max -1: none) | operator | `core/config.cpp:1704` |
| `thinking-token-budget` | a model (or `defaults:`) | default thinking_token_budget for chat requests that do not set one: at N reasoning tokens the reasoning block is closed and the answer follows, so a client's max_tokens is not spent on reasoning alone. Unset is no limit. Applies when the reasoning tags are up to eight tokens each (`</think>` is one) | none | whole number | operator | `core/config.cpp:1709` |
| `defer-think-grammar` | a model (or `defaults:`) | keep a JSON-schema or required-tool grammar dormant while the model reasons, and arm it at the token after `</think>` (no grammar mask inside the reasoning block; upstream's tests check the same masks and tokens as the eager grammar). Not applied to a tool call on a format whose reasoning can end at the call's opener (Qwen XML, Hermes, DeepSeek, Gemma 4). Brilliance's default is off (upstream's on). Turn it on with no drafting (`num-speculative-tokens: 0`: replies identical, checked 12-07), or with the caveat stated that drafted replies may then differ at near-ties inside the reasoning, as drafting's own (SUPPORT.md, known issues 5 and 8) | off | on \| off | operator | `core/config.cpp:1716` |
| `grammar-mask-limit` | a model (or `defaults:`) | MiB allowed for one compiled grammar's precomputed token masks. A tool grammar over the limit returns HTTP 400 naming this setting. Process-wide: the largest value among the models applies. On `/v1/messages`, tools marked `defer_loading: true` count only when selected by a `tool_reference` in the submitted history or forced by name with `tool_choice` | 64 | 64 to 256 | operator | `core/config.cpp:1725` |

### Request limits

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `default-max-tokens` | a model (or `defaults:`) | max_tokens for requests that do not set one: N, or auto (default), whatever the context leaves after the prompt | auto | whole number | user | `core/config.cpp:1763` |
| `max-tokens-cap` | a model (or `defaults:`) | the most any request may generate. A larger max_tokens is cut to it rather than refused, and the reply ends with finish_reason "length". 0 is none (default) | none | whole number | operator | `core/config.cpp:1777` |
| `max-n` | a model (or `defaults:`) | the largest n a request may ask for (default: the larger of 8 and max-num-seqs) | the larger of 8 and max-num-seqs | whole number | operator | `core/config.cpp:1781` |
| `max-queued-requests` | a model (or `defaults:`) | requests admitted and unfinished at once, past which the answer is 429 (default 8 x max-num-seqs) | 8 x max-num-seqs | whole number | operator | `core/config.cpp:1785` |
| `max-stop-strings` | a model (or `defaults:`) | stop strings one request may send (default 64) | 64 | whole number | operator | `core/config.cpp:1789` |
| `max-stop-bytes` | a model (or `defaults:`) | bytes in one stop string (default 4096) | 4096 | whole number | operator | `core/config.cpp:1791` |

### Images, video and generation

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `mm-max-patches` | a model (or `defaults:`) | patches one encoder pass carries, and so the largest image (a patch is 16x16 pixels). Default auto: 16384 when the container carries a vision tower (0 in a build without a media decoder, which would refuse every media part). 0 serves text only and keeps the tower off the card | auto (16384 with a vision tower) | whole number | operator | `core/config.cpp:1622` |
| `image-min-pixels` | a model (or `defaults:`) | an image is resized to at least N pixels before encoding | the container's | whole number | operator | `core/config.cpp:1888` |
| `image-max-pixels` | a model (or `defaults:`) | an image is resized to at most N pixels; one encoder pass (mm-max-patches) still bounds it | the container's | whole number | operator | `core/config.cpp:1890` |
| `image-tokens` | a model (or `defaults:`) | a token-budget processor's image budget (Gemma 4: 70, 140, 280, 560, 1120, which a request's image_tokens overrides; GLM-5.3: the most tokens an image becomes, at most mm-max-patches / 4; default the container's) | the container's | whole number | operator | `core/config.cpp:1911` |
| `video-min-pixels` | a model (or `defaults:`) | a video frame is resized to at least N pixels | the container's | whole number | operator | `core/config.cpp:1892` |
| `video-max-pixels` | a model (or `defaults:`) | a video frame is resized to at most N pixels | the container's | whole number | operator | `core/config.cpp:1894` |
| `video-fps` | a model (or `defaults:`) | frames sampled per second of video | the container's | number | operator | `core/config.cpp:1896` |
| `video-min-frames` | a model (or `defaults:`) | the fewest frames sampled from a video | the container's | whole number | operator | `core/config.cpp:1903` |
| `video-max-frames` | a model (or `defaults:`) | the most frames sampled from a video | the container's | whole number | operator | `core/config.cpp:1905` |
| `video-max-frame-tokens` | a model (or `defaults:`) | the most tokens one video frame becomes | the container's | whole number | operator | `core/config.cpp:1907` |
| `max-source-pixels` | a model (or `defaults:`) | the largest image or video frame the decoder accepts, before any resize (default 67108864). The media flags above default to what the container states, and do nothing for a model that takes no media | 67108864 | whole number | operator | `core/config.cpp:1916` |
| `image-gen-max-pixels` | a model (or `defaults:`) | an image generator's largest image, in pixels (1048576: 1024 x 1024). Default: the model's. Its per-image buffers, and the activation arena with them, are sized for it; larger requests are refused | the model's | whole number | operator | `core/config.cpp:1627` |
| `image-gen-max-refs` | a model (or `defaults:`) | the reference pictures an image generator takes a request. Default: the model's; its conditioning buffers are sized for them | the model's | whole number | operator | `core/config.cpp:1632` |

### Measurement, calibration and debugging (developer)

<!-- settings: yaml -->

| Key | Level | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|---|
| `plan-only` | a model (or `defaults:`) | plan placement and check host memory and pins, print both, and stop before allocating any pool or reading a weight; the start exits 0 when admitted, 1 when refused | false | true \| false (a switch) | developer | `core/config.cpp:1008` |
| `kld-record` | a model (or `defaults:`) | instead of serving, run kld-corpus through prefill and write this model's log-probabilities at every scored position to DIR: the reference a quantised model is measured against | none | folder | developer | `core/config.cpp:1949` |
| `kld-ref` | a model (or `defaults:`) | instead of serving, score this model against the reference in DIR: mean, median, 99/99.9/99.99th percentile KL divergence and top-1 agreement, over the positions and tokens DIR was recorded at | none | folder | developer | `core/config.cpp:1954` |
| `kld-corpus` | a model (or `defaults:`) | JSONL, one {"prompt", "score_from"?, "source"?} a line; kld-record only | none | file | developer | `core/config.cpp:1959` |
| `calib-corpus` | a model (or `defaults:`) | instead of serving, run a JSONL corpus ({"prompt"} a line) through prefill once, every token, and record the calibration statistics the model keeps (each linear's input Gram, GPTQ's Hessian) | none | file | developer | `core/config.cpp:1961` |
| `calib-dir` | a model (or `defaults:`) | where calib-corpus writes the statistics; beside kld-record, the reference's run records them over the KL corpus too | none | folder | developer | `core/config.cpp:1966` |
| `calib-layers` | a model (or `defaults:`) | LO:HI, record layers LO..HI-1 only (default every layer), for a model whose statistics do not fit in memory in one run | every layer | LO:HI | developer | `core/config.cpp:1970` |
| `kld-top` | a model (or `defaults:`) | kld-record keeps each position's N most likely tokens exactly and the mass of the rest, not the whole vocabulary (a corpus too large for full rows); 0 (default) keeps the whole vocabulary | 0 | whole number | developer | `core/config.cpp:1983` |
| `kld-out` | a model (or `defaults:`) | the kld-ref report as JSON, and every position's numbers in FILE.rows | none | file | developer | `core/config.cpp:1988` |
| `kld-progress` | a model (or `defaults:`) | a kld-ref run starts FILE anew and writes one JSON line to it as each document's last position is scored (its KL sum, rows, top-1), and the document's per-position KL to FILE.kl, so a watcher can stop a run early. The report is unchanged | none | file | developer | `core/config.cpp:1990` |
| `kld-lora` | a model (or `defaults:`) | run kld-record / kld-ref through the lora adapter NAME | none | name | developer | `core/config.cpp:1996` |
| `documents` | a model (or `defaults:`) | Accept UTF-8 text file parts in chat. PDF parts require a helper unavailable in the Windows build. | false | true \| false (a switch) | operator | `core/config.cpp:1922` |
| `document-layers` | a model (or `defaults:`) | PDF page content sent as text, image, or both. Requires the PDF helper. | both | both \| image \| text | operator | `core/config.cpp:1926` |
| `document-text-order` | a model (or `defaults:`) | PDF text extraction in page layout or drawing order. Requires the PDF helper. | layout | layout \| stream | operator | `core/config.cpp:1930` |
| `document-max-pages` | a model (or `defaults:`) | Total pages accepted in one request. Requires the PDF helper. | 100 | 1 to 100000 | operator | `core/config.cpp:1935` |
| `document-max-mib` | a model (or `defaults:`) | Maximum decoded file size per attachment. | 50 | 1 to 1048576 MiB | operator | `core/config.cpp:1937` |
| `document-page-tokens` | a model (or `defaults:`) | Target image-token budget for one PDF page at auto detail. Requires the PDF helper. | 1568 | 64 to 65536 | operator | `core/config.cpp:1939` |
| `document-timeout` | a model (or `defaults:`) | Time allowed to read one PDF. Requires the PDF helper. | 60 | 1 to 3600 seconds | operator | `core/config.cpp:1943` |
| `document-cache-mib` | a model (or `defaults:`) | Cache budget for already-extracted PDF pages. Requires the PDF helper. | 512 | 0 to 1048576 MiB | operator | `core/config.cpp:1945` |
| `kld-lora-sources` | a model (or `defaults:`) | kld-lora only for documents whose source starts with PREFIX; the rest run as the base, in the same steps (a mixed batch) | none | text | developer | `core/config.cpp:1998` |
| `diagnose` | a model (or `defaults:`) | instead of serving, run a fixed workload on this engine and write diagnose.json and diagnose.md to DIR: decode by prompt category, a concurrency sweep, a prefill sweep with decode at each depth and a prompt arriving into running streams -- step times, tokens a step, draft acceptance, TTFT, emission intervals, jitter. Prompts are salted so the prefix cache serves none of them | none | folder | developer | `core/config.cpp:2003` |
| `diagnose-tokens` | a model (or `defaults:`) | tokens a diagnose decode stream generates (default 256) | 256 | whole number | developer | `core/config.cpp:2011` |
| `diagnose-runs` | a model (or `defaults:`) | measured runs of every diagnose point, after one unmeasured (default 3) | 3 | whole number | developer | `core/config.cpp:2013` |
| `diagnose-concurrency` | a model (or `defaults:`) | stream counts of the concurrency sweep, comma-separated (default 1,2,4,8; counts above max-num-seqs are skipped and reported) | 1,2,4,8; counts above --max-num-seqs are skipped and reported | comma-separated list | developer | `core/config.cpp:2015` |
| `diagnose-prefill` | a model (or `defaults:`) | prompt lengths of the prefill sweep in tokens, comma-separated (default 1024,4096,16384,65536; lengths the context cannot hold are skipped and reported) | 1024,4096,16384,65536; lengths the context cannot hold are skipped and reported | comma-separated list | developer | `core/config.cpp:2019` |
| `diagnose-corpus` | a model (or `defaults:`) | JSONL of category prompts, one {"category", "messages" or "prompt", "max_tokens"?} a line; default: a built-in set of code, reasoning, prose, json, file_edit and summarization prompts | a built-in set of code, reasoning, prose, json, file_edit and summarization prompts | file | developer | `core/config.cpp:2024` |
| `diagnose-baseline` | a model (or `defaults:`) | an earlier diagnose.json of the same workload: compare every request's tokens with it and fail the run on any difference (parity) | none | file | developer | `core/config.cpp:2029` |
| `debug-graph` | a model (or `defaults:`) | print the entire declared graph and exit-quality detail | false | true \| false (a switch) | developer | `core/config.cpp:2038` |
| `debug-selection` | a model (or `defaults:`) | print the selection table | false | true \| false (a switch) | developer | `core/config.cpp:2041` |
| `debug-placement` | a model (or `defaults:`) | print the placement plan | false | true \| false (a switch) | developer | `core/config.cpp:2042` |
| `debug-draft-oracle` | a model (or `defaults:`) | a verify-path test, not a drafter: with spec-ngram, prompt lookup proposes from the token ids in FILE (a plain greedy run's continuation of the one prompt the test sends), 30% of the drafts corrupted (`RADIANCE_DEBUG_ORACLE_MODE` changes that); the text must stay the plain run's. On a container with a DFlash2 drafter (Qwen4, Qwen3.5) the drafter is left out, so the harness measures the target's verify by rows; without this key `spec-ngram` on such a container is still refused | none | file | developer | `core/config.cpp:2043` |
| `debug-accept-reference-kernels` | `server:` | serve even when ops resolve only to a reference library. NOT a production configuration: the reference implementation is an oracle and a last resort, and falling back to it is orders of magnitude of speed with nothing to say so. **Safety:** serves on slow reference kernels. Diagnostics only. | false | true \| false (a switch) | developer | `core/config.cpp:2050` |
| `proceed-with-incompatible-configuration` | `server:` | start on a machine configuration radiance refuses (amdgpu CWSR off where cards serve). UNSUPPORTED: all guarantees are off, and the log and the startup report say so. **Safety:** starts a configuration the engine refuses as incompatible. Never for serving; diagnostics only. | false | true \| false (a switch) | developer | `core/config.cpp:2055` |
| `profile-ops` | a model (or `defaults:`) | per-op device timing (see the caveat it prints) | false | true \| false (a switch) | developer | `core/config.cpp:2059` |
| `expert-stats` | a model (or `defaults:`) | count the routed experts every layer selects, apart for prefill, decode, mixed steps and draft-head passes, and write the counts to FILE as JSON every 30 s and at shutdown. From the routing histograms the core already copies back: no device work, no synchronisation | none | file | developer | `core/config.cpp:2060` |
| `autodiagnose` | a model (or `defaults:`) | run the automated correctness checks (greedy determinism, op repeat, each op against libref, prefix-cache consistency) and exit. Cannot be combined with the other measurement modes. New in Radiance 2.6 | false | true \| false (a switch) | developer | `core/config.cpp:2033` |

## Environment variables

Every variable the code reads: radiance and its plugins, the kernel libraries and their selftests, the
tools, the Windows scripts, the build files, and Brilliance's own test switches. Set one for a single start with
`serve.ps1 -Env NAME=VALUE`, or in a profile with a `# brilliance-env: NAME=VALUE` line. Either takes only
`GPU_*`, `HIP_*`, `AMD_*`, `BRILLIANCE_*` and `RADIANCE_*` names. A switch read by "the `env_on` rule" is
off when unset, empty, `0`, `off`, `false` or `no`, and on for anything else.

### Set by `serve.ps1` (the launcher's overrides)

`serve.ps1` sets these for radiance from its parameters; radiance's YAML reader applies them over the profile at the start and at every reload, and the startup report names them as the source. Set them yourself only when you start `radiance.exe` without `serve.ps1`.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_SERVER_HOST` | the listen address, over `server.host` (`serve.ps1 -Listen`) | unset: the profile's | IP address | launcher | `core/fleet/config.cpp:500` |
| `BRILLIANCE_SERVER_PORT` | the listen port, over `server.port` (`serve.ps1 -Port`) | unset: the profile's | 1-65535 | launcher | `core/fleet/config.cpp:502` |
| `BRILLIANCE_SERVER_API_KEY` | the key policy, over `server.api-key`/`api-key-env` (`serve.ps1 -ApiKey`): `off` serves without a key; `env:NAME` reads the key from variable NAME. **Safety:** a key itself is refused, so it never sits in the environment block of a service. | unset: the profile's | `off` \| `env:NAME` | launcher | `core/fleet/config.cpp:505` |
| `BRILLIANCE_SERVER_KERNELS` | the kernel libraries, over `server.kernels` (`serve.ps1 -Cpu` sets `libavx,libref`) | unset: the profile's | comma-separated library names | launcher | `core/fleet/config.cpp:504` |
| `BRILLIANCE_MODEL_PATH` | a model file or folder served in place of one model's `model:` (`serve.ps1 -Model`, `-Fetch`); the profile is not edited | unset | path | launcher | `core/fleet/config.cpp:536` |
| `BRILLIANCE_MODEL_NAME` | which model `BRILLIANCE_MODEL_PATH` replaces when the profile has several (`serve.ps1 -ModelName`); set without `BRILLIANCE_MODEL_PATH` it is refused | unset (the profile's only model) | a name under `models:` | launcher | `core/fleet/config.cpp:537` |
| `BRILLIANCE_MODEL_PLAN_ONLY` | `1`: every model of the profile starts with `plan-only: true` (`serve.ps1 -Advise`); the profile is not edited | unset | `1` | launcher | `core/fleet/config.cpp:672` |
| `BRILLIANCE_MODEL_LINK_PROBE` | `on` or `off`: every model of the profile starts with `link-probe` set to it; the profile is not edited | unset (the profile's) | `on` \| `off` | operator | `core/fleet/config.cpp:671` |
| `BRILLIANCE_MODEL_SPECULATION` | `off` sets every model's `num-speculative-tokens` to 0 and drops `spec-ngram` and `draft-model` (`serve.ps1 -Cpu`) | unset | `off` | launcher | `core/fleet/config.cpp:532` |
| `BRILLIANCE_MODEL_DRAFT` | a model's drafter of its own, per model: `NAME=off` serves it with no `draft-model` and `num-speculative-tokens` 0, `NAME=FILE` replaces its `draft-model`; several joined by `\|`, and with one model `NAME=` may be left out (`serve.ps1`'s drafter check: a missing drafter declined, or fetched outside the profile's path). A name that is not a model, or an empty value, is refused. The profile is not edited | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:569` |
| `BRILLIANCE_MODEL_SIDECAR` | a model's weight sidecar, per model: `NAME=off` serves it without its `weight-sidecar`, `NAME=FILE` replaces it; several joined by `\|`, and with one model `NAME=` may be left out (`serve.ps1 -Sidecar`, or a sidecar fetched outside the profile's path). The profile is not edited | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:571` |
| `BRILLIANCE_MODEL_TEMPLATE` | a model's chat template file, per model: `NAME=off` serves it with its container's own template, `NAME=FILE` replaces its `override-chat-template`; several joined by `\|`, and with one model `NAME=` may be left out (`serve.ps1`'s template check: the profile's path not there, a copy beside the model or fetched used). The profile is not edited | unset | `NAME=off` \| `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:573` |
| `BRILLIANCE_AR_DIAGNOSTICS` | count TP2 and TP4 checked host exchanges and rewrites by operation on Windows | off | `1` | developer | `libr4d/r4d_ar_entry.hip:1631` |
| `BRILLIANCE_GPU_PACKETS` | sample Windows queue and DMA completions during stall monitoring, about once per second | off | `1` | developer | `win/brt/hip_device.cpp:1652` |
| `BRILLIANCE_RANK_TIMING` | at shutdown, log per-rank timing for the last 64 model steps in each phase | off | `1` | developer | `core/runtime/ctx.cpp:52` |
| `BRILLIANCE_MODEL_ADAPTER` | a Looper model's adapter file, per model: `NAME=FILE` replaces the `looper-adapter:` the model's plugin-options already set; several joined by `\|`, and with one model `NAME=` may be left out (`serve.ps1`'s adapter check: the profile's path not there, a copy found in the model folder or fetched used). A model that sets no `looper-adapter:` is refused. The profile is not edited | unset | `NAME=FILE`, joined by `\|` | launcher | `core/fleet/config.cpp:575` |
| `BRILLIANCE_DEVICE` | `host` serves on the CPU: every card is hidden from HIP and no GPU is touched (`serve.ps1 -Cpu`). Anything else stops startup. | unset (the GPUs) | `host` | launcher | `core/main.cpp:118` |

### Models and downloads

Where models are fetched to and how.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_DESKTOP_FETCH_PLAN` | Restricts a Desktop fetch to the reviewed files and destination. The value `offline` prohibits transfers when reusing a local store. | unset | JSON or offline | internal | `win/serve.ps1:1667` |
| `BRILLIANCE_HF_CACHE` | the model store: where a Hugging Face repo id (`model: owner/name`, `serve.ps1 -Fetch`, `hfget.ps1`) is fetched to, as `<store>\<owner>\<repo>`. `download-dir:` under `server:` and `serve.ps1 -ModelDir` take precedence. | unset: `XDG_CACHE_HOME\radiance\hf`, else `%LOCALAPPDATA%\radiance\hf` | folder | user | `core/hf_model.cpp:173` |
| `BRILLIANCE_REPO_ALIASES_TEST` | a test only: the renamed-repository map read in place of the shipped `repo-aliases.json` by `hfget.ps1`, `serve.ps1` and the Desktop. Never set in service | unset (the shipped map beside `hfget.ps1`) | path to a JSON map | developer | `win/libexec/hfget.ps1:179` |
| `BRILLIANCE_FETCH_STATE` | private progress JSON for the Desktop download that set it | unset | path in the run directory | Desktop | `win/libexec/hfget.ps1:119` |
| `BRILLIANCE_FETCH_GATE` | private signal file used to decide whether a Desktop download is cancelled or may start Radiance | unset | path in the run directory | Desktop | `win/serve.ps1:2717` |
| `BRILLIANCE_FIRST_START_STATE` | private file where a `serve.ps1 -Background` start writes its first-start decision (whether this unpacked copy is on its first start, the marker to write once ready, the silence before the note and its wording) for the Desktop load that set it; a file already there is replaced, never read | unset | `first-start.json` in the run directory | Desktop | `win/serve.ps1:2741` |
| `BRILLIANCE_FIRST_START` | `1` on the first start of an unpacked copy whose ready is recorded (`serve.ps1` in a console, or a Desktop load): radiance's report after 120 s of startup silence then says that Windows Security is still checking the new files instead of asking for a report. `serve.ps1` sets it, or removes it, for every start it runs | unset | `1` | launcher | `core/util/stallwatch.cpp:499` |
| `XDG_CACHE_HOME` | the cache root used when `BRILLIANCE_HF_CACHE` is unset (`<it>\radiance\hf`) | unset | folder | user | `core/hf_model.cpp:174` |
| `LOCALAPPDATA` | Windows' per-user data folder; the last fallback for the model store (`%LOCALAPPDATA%\radiance\hf`), and where the launch notice caches its check (`%LOCALAPPDATA%\Brilliance\update-check.json`) | set by Windows | folder | system | `win/serve.ps1:1578` |
| `HOME` | the cache root's last fallback on Linux (`~/.cache/radiance/hf`); not reached on Windows | set by the OS | folder | system | `core/hf_model.cpp:180` |
| `HF_TOKEN` | a Hugging Face token for a gated or private repo. **Safety:** a secret: `hfget.ps1` hands it to curl on stdin, never on a command line; `serve.ps1 -Env` refuses names that look like secrets. | unset (public repos only) | token | user | `win/libexec/hfget.ps1:249` |
| `HF_ENDPOINT` | the hub to fetch from, for a mirror | `https://huggingface.co` | URL | operator | `win/libexec/hfget.ps1:245` |
| `HFGET_JOBS` | parallel file transfers in `hfget.ps1` | 4 | 1-16 | operator | `win/libexec/hfget.ps1:240` |

### Behaviour switches for users and operators

Each one is read once at startup. Put one in a profile with a `# brilliance-env:` line, or give it for one start with `serve.ps1 -Env NAME=VALUE`.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_TP2_PIPELINE` | `1` turns on the faster prefill for long prompts on two cards (Flash-Next): a long prompt prefilled alone sends each layer's exchange in pieces beside the next piece's compute. Needs a confirmed host link and an isolated wide span; otherwise it says why and stays off. | unset (off) | `1` | user | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1223` |
| `RADIANCE_PIPE_STAGE` | EXPERIMENTAL (0.4.2): this server is one stage of the 2xTP2 pipeline prototype (hugypufy's pp2xtp2): `0/2` holds the first layers and plans every step, `1/2` the rest, the head and the drafter. `win\tools\serve-pipe.ps1` sets it; refused with one process a card, `--chunk-slices`, or any other value | unset (one whole model) | `0/2` \| `1/2` | operator | `core/engine.cpp:2351` |
| `RADIANCE_PIPE_CUT` | EXPERIMENTAL: the first layer of the pipeline's stage 1 (the rest of the model). Refused above the DFlash2 drafter's first tap + 1 (20 on Qwen4-35B) | half the layers | 1 up to that bound | operator | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1108` |
| `RADIANCE_PIPE_REQUIRED` | set by a pipeline profile (`win\profiles\`): a start without `RADIANCE_PIPE_STAGE` is refused before anything loads, so the profile is never served as a plain server | unset | `1` \| `0` | operator | `core/engine.cpp:2366` |
| `RADIANCE_PIPE_WAIT_S` | EXPERIMENTAL: how long any wait of one pipeline stage for the other may last before the pipeline is aborted, naming the wait | 60 | 5-3600 | operator | `arch/common/rad_pipe_link.h:120` |
| `BRILLIANCE_PIPE_JOB` | EXPERIMENTAL: the pipeline's name in its shared sections and doorbells (`Local\Brilliance-pipe-<job>-*`); `serve-pipe.ps1` makes a new one for each start, and both stages must share it | `default` | letters, digits, `-`, `_`, `.` | operator | `arch/common/rad_pipe_link.h:101` |
| `BRILLIANCE_PIPE_LOG` | EXPERIMENTAL: where a pipeline stage writes its stacks if it is still running 45 s after it stopped serving (`<value>.stage<N>.stacks.txt`) | `radiance-pipe-<job>` in the working folder | a path without its extension | operator | `core/engine.cpp:2465` |
| `BRILLIANCE_PIPE_EXIT_GRACE_MS` | EXPERIMENTAL: how long a pipeline stage that stopped serving may stay before its stacks are saved and the operator told | 45000 | whole number, at least 1000 | operator | `core/engine.cpp:2436` |
| `BRILLIANCE_PIPE_LAST_RESORT` | EXPERIMENTAL: `on` lets a pipeline stage still running past the grace end itself (exit code 3) after its stacks are saved. **Safety:** off by default; a process holding cards that ends itself can leave a card in a bad state, so keep it off unless that risk is accepted | off | `on`/`1` | operator | `core/engine.cpp:2441` |
| `RADIANCE_PIPE_RING` | EXPERIMENTAL: the slots in the pipeline's row ring | 4 | 2-16 | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1121` |
| `RADIANCE_PIPE_SPIN_US` | EXPERIMENTAL: how long a pipeline wait spins before it sleeps on its doorbell | 500 | 0-20000 | developer | `arch/common/rad_pipe_link.h:129` |
| `RADIANCE_PIPE_SHM` | EXPERIMENTAL, off Windows only: the path base of the pipeline's shared files (on Windows the sections are named, `BRILLIANCE_PIPE_JOB`) | `/dev/shm/radiance-pipe` | a path | developer | `arch/common/rad_pipe_link.h:114` |
| `RADIANCE_PIPE_DEBUG` | EXPERIMENTAL: `1` logs the pipeline's hand-offs and the step loop's points in time (`PP` and `PPM` lines) | off | `1` | developer | `core/engine.cpp:2505` |
| `BRILLIANCE_EXACT_VERIFY` | `1` makes speculative decoding verify the 5-bit row-scaled IQR layers exactly, so a drafted run matches plain decoding there; costs DFlash2 decode speed (SUPPORT known issue 5). | unset (off) | `1`/`on`/`true`/`yes`; `0`/`off`/`false`/`no`; anything else is off with a warning | operator | `libr4d/r4d_rows.cpp:6891` |
| `BRILLIANCE_D09` | `1` turns on D-09 (ported from RadianceHy4Flash, new in 0.4.2, experimental): with adaptive-depth block drafting, the step streams its accepted tokens before the depth decision instead of waiting for the drafter's walk laws. Not measured on Windows; no shipped profile sets it | unset (off) | `1`; anything else is off | developer | `core/engine.cpp:3348` |
| `GPU_DEVICE_ORDINAL` | Device visibility override checked when validating a bound rank environment. Leave unset for process-per-card. | unset | device ordinals | developer | `win/brt/ppc_rank_win32.h:89` |
| `RED_SCHED_PORT` | Port assigned to the private threaded validation driver by its scheduler | unset | TCP port | internal | `win/brt/threaded_main.cpp:272` |
| `RED_W5_PIPE` | Named pipe supplied by the private launch broker to the threaded validation driver | unset | broker pipe path | internal | `win/brt/threaded_broker_win32.h:60` |
| `BRILLIANCE_PPC_TRACE_PROGRAM` | Log each process-per-card operation and its bands during program setup | unset | any value enables | developer | `core/engine_ppc.cpp:822` |
| `BRL_BRT_PPC_BOUND` | Internal marker for a supervisor-bound rank launch. No launcher sets it. Leave unset when launching Brilliance. | unset | `1` | internal | `core/ppc/supervise.cpp:1416` |
| `BRILLIANCE_SDMA` | `1` keeps the HIP runtime's SDMA copy engines (radiance otherwise sets `PAL_DISABLE_SDMA=1`). With them on, small copies run as kernels (`BRILLIANCE_COPY_KERNELS`). No shipped profile sets it (`flashnext-2card-fast` did until 0.4.1). | off | `1`/`on` (the `env_on` rule: empty, `0`, `off`, `false`, `no` are off) | operator | `win/brt/hip_device.cpp:229` |
| `BRILLIANCE_COPY_KERNELS` | how the engine's small copies and the step batch's uploads run: `auto` follows the copy engines (kernels when SDMA is on), `on` always as kernels, `off` never (the runtime's copies only, for an A/B) | auto | `auto` \| `on`/`1` \| `off`/`0` | developer | `win/brt/hip_device.cpp:2635` |
| `BRILLIANCE_VMM` | HIP virtual memory for the pools (elastic memory, parking): on with one visible card, off with more. `0` turns it off; `1` forces it on, which is not qualified with several cards. | auto | `auto` \| `1` \| `0` (the `env_on` rule) | operator | `win/brt/hip_device.cpp:3257` |
| `BRILLIANCE_PRIORITY` | the server process's Windows priority class. Never realtime. | above (Above Normal) | `high` \| `above` \| `normal`; anything else is `above` with a warning | operator | `win/os/os_win32.cpp:1950` |
| `BRILLIANCE_CPUS` | the logical processors the process runs on: `l3:1` (the Nth L3 domain), `vcache` (the domain with the largest L3), or a list such as `0-7,16-23` | unset (every processor) | `l3:1` \| `vcache` \| a CPU list | operator | `win/os/os_win32.cpp:1886` |
| `BRILLIANCE_H264_ENCODER` | the H.264 encoders video generation may use, in order. Only AMD's and Microsoft's are allowed. | `h264_amf,h264_mf` | comma-separated subset of `h264_amf`, `h264_mf` | operator | `core/mm/mp4.cpp:42` |
| `BRILLIANCE_SERVE_HIP_TIMEOUT_S` | read by `serve.ps1` itself, in the shell that runs it (not a profile's `# brilliance-env:` or `-Env`): the seconds its card probe (the HIP runtime asked for each card's PCI bus) may take. Past it the start stops with an error naming the probe's process, which is left running, never ended by force; a busy graphics driver (a game holding a card) can stall the probe. | 60 | 1-3600 | operator | `win/serve.ps1:1197` |
| `BRILLIANCE_NO_UPDATE_CHECK` | read by `serve.ps1` in the shell that runs it: `1` turns off the launch notice and its once-a-day check of GitHub's release list, over `settings.json`'s `update_check`. The check never downloads anything and is silent offline; `serve.ps1 -Update` is unaffected | unset (the check is on) | `1` | user | `win/libexec/update.ps1:258` |
| `BRILLIANCE_PIN_LIMIT_GIB` | lowers the per-process limit on pinned host memory, in GiB. The limit is computed from the Windows shared-memory budget (budget / visible cards - 2 GiB); a value above it is capped with a warning, an invalid one ignored. **Safety:** never raise it, or test where the limit is, without the explicit approval of the machine's owner; pinned memory past the budget pages and can hang the machine. | the computed limit | whole GiB above 0 | operator | `win/brt/hip_device.cpp:617` |
| `BRILLIANCE_PINNED_COHERENT` | `0` allocates every pinned host allocation non-coherent instead of coherent, process-wide, including words the host polls while kernels run; a diagnostic switch (the mailbox's own choice is `BRILLIANCE_MAILBOX_MEM`; the expert pools' is `host-pool-noncoherent`) | on (coherent) | the `env_on` rule | developer | `win/brt/hip_device.cpp:749` |
| `BRILLIANCE_EVENT_SPIN` | `1` makes host waits on events spin instead of blocking (`hipEventBlockingSync` off) | off | the `env_on` rule | developer | `win/brt/hip_device.cpp:2456` |
| `OMP_NUM_THREADS` | OpenMP's thread count. When set, the CPU kernels (libavx) take it instead of the physical cores in the process's affinity. A server on GPUs with several ranks (`tp` above 1, in one process or one process per card) sets it itself when it is unset: the CPUs in the process's affinity divided by the ranks, so the ranks share the CPU. | unset (one rank: the physical cores; several ranks: CPUs / ranks) | whole number | operator | `libavx/avx_common.h:95` |
| `OMP_WAIT_POLICY` | How idle OpenMP workers of the CPU kernels wait. A server on GPUs sets `PASSIVE` when it is unset and neither `KMP_BLOCKTIME` nor `KMP_LIBRARY` is set, for every model: idle workers sleep instead of spinning between GPU steps, which keeps CPU power down while the cards draw their peak. `ACTIVE` keeps them spinning. A CPU-only server (`serve.ps1 -Cpu`) is left as the runtime has it. | `PASSIVE` on a GPU server | `PASSIVE`, `ACTIVE` | operator | `win/compat/include/brl_gpu_cpu_defaults.h:68` |
| `KMP_BLOCKTIME` | libomp's own control of how long an idle OpenMP worker spins before it sleeps, in milliseconds. Brilliance does not set it; when it is set, a server on GPUs leaves the wait as the caller has it and does not set `OMP_WAIT_POLICY`. | unset | libomp's values | developer | `win/compat/include/brl_gpu_cpu_defaults.h:68` |
| `KMP_LIBRARY` | libomp's execution mode (`throughput`, `turnaround`, `serial`). Brilliance does not set it; when it is set, a server on GPUs leaves the wait as the caller has it and does not set `OMP_WAIT_POLICY`. | unset | libomp's values | developer | `win/compat/include/brl_gpu_cpu_defaults.h:69` |

### Two- and four-card collectives: workarounds and diagnostics

For the host-memory collectives of tensor-parallel runs (SUPPORT known issue 1). The defaults are the tested ones; change them only to diagnose.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_MAILBOX_MEM` | the memory type of the two- and four-rank host mailboxes. Unset, every one takes `noncoherent-slots` (data slots non-coherent, flags coherent); at four ranks any value but `noncoherent-slots` keeps coherent slots. | unset (`noncoherent-slots`) | `default` \| `coherent` \| `wc` \| `noncoherent` \| `uncached` \| `noncoherent-slots`; a bad value is warned and ignored | developer | `libr4d/r4d_ar_entry.hip:525` |
| `BRILLIANCE_MAILBOX_SECTIONS` | `1` puts every host mailbox (all ranks' slots and flags) in a named section each rank registers for its own card, at fixed offsets (process-per-card groundwork, PPC-1). Slots keep the memory type `BRILLIANCE_MAILBOX_MEM` gives them (non-coherent by default, checked on the card at start); `wc` and `uncached` are refused. Off, the mailboxes are `hipHostMalloc` buffers as before. | off | `1` \| `on` \| `0` \| `off`; another value is warned and ignored | developer | `libr4d/r4d_ar_entry.hip:676` |
| `BRILLIANCE_PPC_JOB` | the job id in the section mailboxes' names (`Local\Brilliance-<job>-g<group>-w<world>-ar-<k>`), the same for every rank of a process-per-card job. Unset, the process id. | unset (`p<pid>`) | 1-64 of `A-Z a-z 0-9 _ . -`; another value is warned and the process id used | developer | `libr4d/r4d_ar_entry.hip:915` |
| `BRILLIANCE_PPC` | `1` makes this start a process-per-card job whatever the profile says, `0` keeps one process | unset (the profile's `process-per-card`; `auto` settles it here for the processes it starts) | `1` \| `on` \| `true` \| `0` \| `off` \| `false`; another value is warned and ignored | operator | `core/ppc/job.cpp:74` |
| `BRILLIANCE_PPC_PIN_LIMIT_GIB` | the process-per-card job pin limit; with `ppc-pin-limit-gib` the lower wins, and it only lowers | unset | GiB above 0 | operator | `core/ppc/job.h:78` |
| `BRILLIANCE_PPC_RAM_FLOOR_GIB` | raises the process-per-card job's host-RAM floor: the ranks' combined host peak must leave this much Available. A lower value is warned and ignored | 6 | GiB, 6 or more | operator | `core/ppc/job.h:80` |
| `BRILLIANCE_PPC_RING_MIB` | the size of each follower's step-command ring in the job's control section | 4 | 1-256 | developer | `core/ppc/job.h:82` |
| `BRILLIANCE_PPC_LOG` | where followers' logs go: `<value>.rank<r>.log` | beside the supervisor's log, else `radiance-ppc-<job>` in the working directory | path prefix | operator | `core/ppc/job.h:85` |
| `BRILLIANCE_PLAN_FIGURES` | a `--plan-only` start (one process or each process-per-card rank) writes what it planned (each rank's routed experts by tier, its pool, the admission and the job's verdict) as JSON to `<value>.rank<r>.json`, r the first rank the process holds; `radiance --ppc-advise` reads them (`serve.ps1 -Advise` sets it) | unset (nothing written) | path prefix | launcher | `core/ppc/advise.h:29` |
| `BRILLIANCE_PPC_HOSTCOLL_MIB` | the host backend's cross-process collective slots in a process-per-card job (the CPU test loop): MiB a rank of `Local\Brilliance-<job>-hostcoll`; a larger operand is refused by name | 32 | MiB | developer | `libref/ref_collective.cpp:121` |
| `BRILLIANCE_PPC_RANK`, `BRILLIANCE_PPC_WORLD`, `BRILLIANCE_PPC_SUPERVISOR` | set by the process-per-card supervisor for each rank process: its rank, the world, and the supervisor's process id the rank watches (it leaves on its own when the supervisor is gone). Not for operators | unset | numbers | developer | `core/ppc/job.h:52` |
| `BRILLIANCE_PPC_RANK_CARD` | set by the process-per-card supervisor for each rank process: the number the configuration has for its card, which the process itself sees as card 0. `card-headroom-mib` and `cards` are read by it. Not for operators | unset | a card number | developer | `core/ppc/job.h:57` |
| `BRILLIANCE_PPC_CARDS`, `BRILLIANCE_PPC_USABLE` | set by the process-per-card supervisor for each rank process: the card each process of the job holds, and the cards the job could use, as the configuration numbers them. Not for operators | unset | card numbers, comma separated | developer | `core/ppc/job.h:61` |
| `BRILLIANCE_PPC_SHAPE` | set by the first process for the one that serves: why the server has one process or one a card, in words, for `/server_info`. Not for operators | unset | text | developer | `core/ppc/job.h:72` |
| `BRILLIANCE_PPC_STAYED` | set by a first process that began as the one-process server and went on as the supervisor: what it still holds of each card and what else its free reading accounted for, for each rank's plan. Not for operators | unset | `PCI-address=held/other;...`, bytes | developer | `core/ppc/job.h:75` |
| `BRILLIANCE_PPC_PLANS` | `0` neither reads nor writes the plan figures that `process-per-card: auto` keeps in `%LOCALAPPDATA%\Brilliance\plans`. Deleting the folder forgets them | unset (kept) | `0`; anything else keeps them | operator | `core/ppc/job.h:77` |
| `BRILLIANCE_PPC_MODELS` | set by the process-per-card supervisor for each rank process: where each model that the configuration names by Hugging Face repository is on this disk. The supervisor checks for a download once, before the ranks start. Not for operators | unset | lines of model, repository and path | developer | `core/ppc/job.h:66` |
| `BRILLIANCE_PPC_STOP_GRACE_MS`, `BRILLIANCE_PPC_ABORT_GRACE_MS` | how long the supervisor waits for the other ranks after rank 0 leaves (stop) or after the job's abort. A stop not obeyed within its grace becomes the abort, with the abort's grace; a rank still running after that is ended by the last resort (`BRILLIANCE_PPC_LAST_RESORT`). The abort grace is above libr4d's 30 s bounded collective wait and below a rank's own 45 s exit bound | 40000, 40000 | 100-3600000 | developer | `core/ppc/supervise.cpp:413` |
| `BRILLIANCE_PPC_LAST_RESORT` | what the process-per-card supervisor does with a rank still running after its graces: on, it saves the rank's stacks (`brl-stacks`, to `<log base>.rank<r>.stacks.txt`), ends the rank's job object (exit code 3) and prints the post-checks (the cards' power and voltage settings, `device_test` on that card); off, it reports the rank and leaves it running. A rank still running 45 s after its job's abort ends itself only when on. No launcher or model changes it | on | `on` \| `off` (`0`, `false`, `no`) | operator | `core/ppc/life.cpp:248` |
| `BRILLIANCE_PPC_EXIT_GRACE_MS` | how long a process-per-card rank may stay after its job's abort or its supervisor's death before it ends itself (exit code 3; longer than the supervisor's abort grace, so a living supervisor's last resort comes first) | 45000 | 0-3600000 | developer | `core/ppc/life.cpp:254` |
| `BRILLIANCE_PPC_TEST_FAIL` | a test hook: `<rank>:<step>` (a bare `<step>`: rank 1) makes that follower fail its step cooperatively, as a step error would, so the job's abort is seen end to end. `<rank>:follow` makes it give up between its start and its first step instead. Rank 0 is refused. Not for serving | unset | `<rank>:<step>` or `<rank>:follow`, rank 1-7 | developer | `core/ppc/life.cpp:394` |
| `BRILLIANCE_PROBE_TIMEOUT_MS` | how long the supervisor waits for its device probe; a probe that does not answer is reported and left running | 60000 | 100-3600000 | developer | `core/ppc/supervise.cpp:1473` |
| `BRILLIANCE_TEST_PPC_FAIL_LAUNCH` | test hook: the supervisor fails to start this rank, to exercise the abandoned launch | unset | a rank | developer | `core/ppc/supervise.cpp:1776` |
| `BRILLIANCE_AR_RESEND` | `0` turns off the re-send of a lost host-collective write; only the stop (status 70) is left. **Safety:** with it off a lost write stops the server instead of recovering. | on | `0`/`off` (off); anything else on | developer | `libr4d/r4d_ar_entry.hip:4522` |
| `BRILLIANCE_AR_RESEND_MAX` | re-send requests for one block of one launch before the collective gives up | 8 (the kernel's) | 1-64 | developer | `libr4d/r4d_ar_entry.hip:1778` |
| `BRILLIANCE_AR4_SHARD_WEIGHTS` | how four cards share the reduce work of each large exchange (the two-shot, plain and coded) when their PCIe links differ. `auto` times a 32 MiB copy each way over each card's link at load (under 0.1 s a card) and gives the reduce work to the cards on the fastest links, in equal shares; the others reduce nothing and carry each message once each way instead of 1.5 times. With two cards at Gen5 x8 and two on x4 risers, the x8 pair reduces everything (`0,1,1,0` with the risers as ranks 0 and 3): on the test machine both risers cost a prefill step about the same, one at Gen5 x4 and one at Gen4 x4, so neither gets a share. Links within 25% of the fastest count as fast; four fast links, or only one, keep even shares. `off` keeps even shares, the behaviour before this setting. The output is the same bits under every table. The startup log's `four-rank two-shot` line gives the table, each rank's bus and, under `auto`, the measured rates. A table that does not fit a message's slot runs that message even. Not reached: the coded form under `BRILLIANCE_AR_RESEND=0`, and decode-sized messages (`BRILLIANCE_AR4_MIN_ELEMS`). | `auto` | `auto` \| `off`/`even` \| four weights in rank order (`1,1,1,0`) \| `bus:weight` for every card (`3:1,9:1,6:1,32:0`); anything else stops the load by name | operator | `libr4d/r4d_ar_entry.hip:1332` |
| `BRILLIANCE_AR4_MIN_ELEMS` | four-card messages under this many elements keep even shares whatever `BRILLIANCE_AR4_SHARD_WEIGHTS` says | 262144 (above every decode and verify message) | whole number; anything else stops the load by name | developer | `libr4d/r4d_ar_entry.hip:1336` |
| `BRILLIANCE_AR4_LEAN` | `1` runs the four-card host one-shot all-reduce without the re-send's acknowledgement: a damaged push is recovered from the redundant copies every push writes, and the collective still stops (status 70) when all copies are bad. Measured no faster on Mistral Medium 3.5 | off | 1, on | developer | `libr4d/r4d_ar_entry.hip:4557` |
| `BRILLIANCE_AR4_LEAN_SPIN` | with the lean four-card kernels (`BRILLIANCE_AR4_LEAN` or mistral3's junction): `1` polls the handshake without the short sleep. Measured no faster | off | 1, on | developer | `libr4d/r4d_ar_wide_host.hip:561` |
| `BRILLIANCE_FILE_WHOLE_ROWS` | rows an expert at which a prefill pass reads a routed layer's file-tier experts whole and ahead, instead of exactly after the router's counts; applies only when every file-tier expert is held in the RAM store (`expert-ram-mib`) and placement is fixed. An A/B knob: output is the same either way. 8 (from 410 rows on ERNIE-5.5) measured 13% slower prefill at four cards than the default (2026-12-01) | 64 | 1-1024; anything else is 64 with a warning | developer | `core/place/stager.cpp:444` |
| `BRILLIANCE_STAGE_MIN_TOKENS` | arms the expert stager for prompt steps of N tokens and up, so pooled experts are copied onto the card instead of read across the link (a TP2 hang workaround, SUPPORT known issue 1) | unset (nothing changes) | 1 up to the arming size | developer | `core/engine_bringup.cpp:7299` |
| `BRILLIANCE_LOAN_LOG` | what each rank logs when the experts give lent card memory back to the KV cache or the activation arena. `1`: the loan, the slots, where each expert went. `2` also compares the bytes, which slows each take-back. `3` also fills the emptied slots with NaN bytes, so that a read of memory nobody wrote shows. Output does not change | unset (nothing logged) | 1-3 | developer | `core/place/mover.cpp:3921` |
| `BRILLIANCE_PPC_SEAM` | `1` runs a multi-card model through the process-per-card seam (PPC-1's in-process seam) in one process: rank 0 stages each step and its sampler once, and each follower applies the step's commands (`core/ppc/wire.h`) on its own thread. Output is the threaded engine's. With one card nothing crosses and the start log says so. Refused at startup, by name, with `p2p: on` | unset (off) | `1` \| `0` | developer | `core/engine.cpp:5987` |
| `BRILLIANCE_PUSH_PACE` | submits around the two-rank host push on steps under 1,024 tokens: N device launches after it each submitted on their own; a trailing `g` (`64g`) treats the gather push the same (a TP2 hang stopgap under test) | unset (off) | 1-4096, optional `g` | developer | `core/runtime/issue.cpp:378` |
| `BRILLIANCE_LANE1_PRIORITY` | `high` creates the second lane's stream (each card's collective overlap lane, used by ERNIE-5.5's pipelined prefill and other models' overlap) at high priority, as RadianceErnie55 PR #15 and Radiance PR #1221 do by default, so a small all-reduce there need not wait behind the compute on lane 0. An A/B knob with no measured gain on Windows, where HIP has so far accepted stream priorities and ignored them. It changes only which queue a card serves first, not what the lanes' joins order | `normal` | `high` \| `1` \| `on` \| `normal` \| `0` \| `off`; another value is warned and ignored | developer | `core/runtime/ctx.cpp:1105` |
| `BRILLIANCE_PUSH_SHADOW` | with the stall diagnostics on: a shadow of every pushed word (`full`) or a 32-bit hash per word (`hash`) | off | `full` \| `hash` | developer | `libr4d/r4d_ar_entry.hip:109` |
| `BRILLIANCE_AR_INJECT` | fault injection into the host collectives: `<op>:<mode>:<every>[:<rank>]` (op hc, ghc, exact, gather, wht6, hc6, ghc6; mode lose, dup, stuck, noflag, ctl-flag, pair, late, ctl-ack, ctl-rq; op arnorm (the fused norm's all-reduce) or arnorm8 (the int8 sandwich-norm junction's), which have the loud stop only, with lose, dup, stuck, noflag or ctl-flag). Logged as a W line. **Safety:** an S (stress) run only, never on a server people use; a `stuck` mode can stop the server. | unset (off) | the spec above; `0`/`off` off | developer | `libr4d/r4d_ar_entry.hip:4412` |
| `BRILLIANCE_AR_INIT_INJECT` | Simulate out of memory in each new libr4d collective build on one rank. Use `1:seq` after the mailbox, before the sequence counters, `1:ready` after all allocations, or `1:published` between the two barriers (one process without mailbox sections only). Read once at plugin open. Invalid values warn and leave it off. Use a fresh process for each setting. No extra memory pressure. | unset (off) | `<rank>:<point>`, rank 0-7, point `seq`, `ready` or `published`. Empty, `0` and `off` disable it | developer | `libr4d/r4d_ar_entry.hip:1475` |
| `BRILLIANCE_TEST_COLL_FAULT` | the fault poll's test stand-in: `N` or `N:late` raises a collective fault at step N. Host backend only; ignored with a warning on a card. | unset | `N` \| `N:late` | developer | `core/engine.cpp:2840` |
| `BRILLIANCE_TEST_COLL_INIT_NOMEM` | the test stand-in for a collective whose init cannot allocate its scratch: that rank's host collective inits (libref) report out of memory, as libr4d's and libhalo's do on a card; in one process the other ranks' report a state error, as libr4d's peers do. Read only with `BRILLIANCE_DEVICE=host`; ignored with a warning otherwise. Not for serving | unset | a rank, 0-7 | developer | `libref/ref_collective.cpp:352` |
| `BRILLIANCE_SLOG_LAUNCHES` | `1` logs every launch by name with a completion mark behind it (the stall diagnostics). It also changes submission (every launch submitted on its own), which suppresses the TP2 hang; slower. | off | not `0` | developer | `libr4d/r4d_ar_entry.hip:2117` |
| `BRILLIANCE_SLOG_MARK` | with `BRILLIANCE_SLOG_LAUNCHES`: how a launch's completion is marked: `event`, `write` (a stream write of a serial into pinned memory), or `off` (names only) | event | `event`/`1` \| `write` \| anything else is off | developer | `win/brt/hip_device.cpp:2066` |
| `BRILLIANCE_STOP_LOG` | the stop journal: a file, or an existing folder (then `radiance-stop-<pid>.log` in it). Each stop step is written through to disk before the stop goes on, so after a hard lock the file shows the last finished step; nothing is written while the server serves. Check a journal with `win/tools/stop_log_check.py`. See SUPPORT.md, "Stopping a multi-card server". | unset (off) | a file or folder path | operator | `core/util/stoplog.cpp:237` |
| `BRILLIANCE_STALL_CAPTURE` | `1` records each launch so that the stall watch can capture the device state when a stall is seen | off | the `env_on` rule | developer | `libr4d/r4d_ar_entry.hip:2130` |
| `BRILLIANCE_STALL_BEACONS` | the stall watch's progress beacons: one behind every Nth op on a stream. `0` turns them off, and then a step that keeps a card busy past 5 s reads as a stall. | 64 | 0-1000000 | developer | `win/brt/hip_device.cpp:1508` |
| `R4D_AR_MAX_BLOCKS` | caps the blocks one all-reduce launch uses in libr4d (two engines on shared cards) | unset (the library's own) | whole number below the design count | developer | `libr4d/r4d_ar_entry.hip:1581` |
| `R4D_AR4_SHARD_WEIGHTS` | stock's diagnostic override of the four-rank shard table (`w0,w1,w2,w3`), which its selftest sets to force the weighted two-shot. **Windows:** libr4d reads `BRILLIANCE_AR4_SHARD_WEIGHTS` instead, and the selftest cases that set this one need a peer path, so they skip | unset | four comma-separated weights | developer | `kernelcommon/rad_ar_entry.h:442` |

### Memory and loading diagnostics

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_NGRAM_WARM_IO` | how `ngram-warm` reads the table, for a measurement: `io=pread\|handle\|prefetch,readers=N,piece=SIZE` (any subset) | the built-in reader | readers 1-64; piece 1 MiB-1 GiB (K, M, G suffixes); a bad value is warned and ignored | developer | `core/engine_load.cpp:2986` |
| `BRILLIANCE_NGRAM_PREFETCH` | `off` turns off the Windows prefetch of the disk-tier n-gram table's rows (each gather's rows read in together with `PrefetchVirtualMemory`, the next chunks' by a read-ahead thread; DeepSeek's Engram lookups likewise): the gather as before, a page fault per cold row. For a measurement | on | `off`, `0`, `no`, `false` turn it off | developer | `libavx/avx_ngram.cpp:1534` |
| `BRILLIANCE_DEBUG_WEIGHTS_MIB` | lowers every rank's VRAM weights pool to N MiB, so experts spill to the host pool and file tier (a test knob, warned) | unset | MiB above 0 | developer | `core/engine_bringup.cpp:5537` |
| `BRILLIANCE_XTRACE_EVENTS` | Each rank's mover traces expert evictions, drops, rollbacks and subsequent file reads or RAM copies. It keeps the first N records and counts later events. The 64 MiB limit per mover includes the per-expert table, so the actual capacity can be smaller. The startup log reports that capacity. An invalid count or a table that cannot fit triggers a warning and leaves tracing off. Loading and placement continue unchanged. The trace excludes load-time RAM-store reads and memory-mapped access. Set `BRILLIANCE_XTRACE_FILE` to save it | unset (off) | 1-16777216, decimal digits only (no sign, space or suffix) | developer | `core/place/mover.cpp:1027` |
| `BRILLIANCE_XTRACE_FILE` | With `BRILLIANCE_XTRACE_EVENTS` enabled, each mover writes `PATH.p<pid>.s<start ms>.m<instance>.r<rank>.d<device>.tsv` at teardown. The file lists totals, read causes, gaps, comparisons with mover counters and one row per retained event. The directory must exist. A name collision triggers a warning and leaves the existing file intact. A process that exits without teardown leaves no trace file | unset (kept in memory only) | path prefix | developer | `core/place/mover.cpp:4982` |
| `RADIANCE_DEBUG_SKIP_OPS` | a timing ablation: ops with these names are skipped on decode-height steps. **The output is wrong while it is set**; for measuring only | unset | op names separated by `,` `+` or `;` | developer | `core/runtime/issue.cpp:399` |
| `RADIANCE_DEBUG_LOAD_EVERY_MIB` | a load progress note every N MiB read | 8192 (8 GiB) | MiB above 0 | developer | `core/engine_load.cpp:1604` |
| `RADIANCE_TRACE_ALLOC` | logs every device allocation of at least N bytes | unset (off) | bytes, 0 and up | developer | `core/device/dispatch.cpp:291` |
| `RADIANCE_DEBUG_POISON_ALLOC` | fills every new device allocation with this byte, to find reads of unwritten memory | unset (off) | 0-255 | developer | `core/device/dispatch.cpp:302` |
| `RADIANCE_DEBUG_POISON_RANGE` | with `RADIANCE_DEBUG_POISON_ALLOC`: only the allocations with ordinals in [lo, hi) | the whole run | `lo:hi`, 0 <= lo < hi (else the process aborts) | developer | `core/device/dispatch.cpp:318` |

### HIP runtime (read by AMD's runtime)

radiance sets the first five before the runtime starts, only where they are unset, so a value you set wins. It logs the others as it finds them (`device: HIP runtime settings in this process`).

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` | the share of a card one allocation may take; radiance's pools are single large allocations | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:220` |
| `GPU_SINGLE_ALLOC_PERCENT` | as above, for a single allocation | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:221` |
| `GPU_MAX_HEAP_SIZE` | the heap share of a card | 100 (set by radiance) | percent | developer | `win/brt/hip_device.cpp:222` |
| `PAL_DISABLE_SDMA` | `1` turns off the SDMA copy engines (a gfx1201 copy-ordering bug, rocm-systems#12571). `BRILLIANCE_SDMA=1` keeps them. | 1 (set by radiance unless `BRILLIANCE_SDMA` is on) | `0` \| `1` | developer | `win/brt/hip_device.cpp:229` |
| `GPU_RESOURCE_CACHE_SIZE` | PAL's cache of freed allocations; radiance turns it off so freed VRAM is free at once (reload, park) | 0 (set by radiance) | bytes | developer | `win/brt/hip_device.cpp:263` |
| `GPU_MAX_HW_QUEUES` | hardware queues per card. The selftests raise it to 16 for eight ranks on one card. | the runtime's | whole number | developer | `libr4d/r4d_selftest.cpp:51621` |
| `GPU_FLUSH_ON_EXECUTION` | the runtime submits after every launch; logged only | the runtime's | `0` \| `1` | developer | `win/brt/hip_device.cpp:261` |
| `AMD_OPT_FLUSH` | a runtime flush mode; logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:261` |
| `AMD_SERIALIZE_KERNEL` | the runtime serialises kernels; logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:261` |
| `AMD_SERIALIZE_COPY` | the runtime serialises copies; logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:262` |
| `AMD_DIRECT_DISPATCH` | the runtime's direct dispatch; logged only | the runtime's | the runtime's | developer | `win/brt/hip_device.cpp:262` |
| `HIP_VISIBLE_DEVICES` | the cards HIP shows the process, by HIP index. **Safety:** choose cards with `serve.ps1 -Bus` (by PCI bus) instead; HIP's numbering changes across boots, and `serve.ps1 -Env` refuses this name. radiance sets `-1` itself for `BRILLIANCE_DEVICE=host`. | unset: `serve.ps1` sets every discrete card | HIP indices, comma-separated; `-1` none | operator | `core/main.cpp:116` |
| `ROCR_VISIBLE_DEVICES` | ROCm's device mask on Linux; named in the diagnostics report only | unset | the runtime's | developer | `core/diag/diagnose.cpp:1044` |
| `CUDA_VISIBLE_DEVICES` | the selftest's fallback when `HIP_VISIBLE_DEVICES` is unset | unset | indices | developer | `libr4d/r4d_selftest.cpp:51235` |

### Radiance engine (from upstream)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_HOME` | the plugin home (kernels, architectures, quantizers) when `radiance-home:` is not set | the home beside the executable: `share\radiance` in a package, `radiance_home` in a build tree | folder | developer | `core/config.cpp:2228` |
| `RADIANCE_KERNELS` | the kernel libraries to load when `kernels:` is not set, first wins | every library found | names separated by `,` or `:` | developer | `core/config.cpp:2241` |
| `RADIANCE_LOG` | the starting log level; the YAML's `server.log` takes over once the file is read | info | `error` \| `warn` \| `info` \| `debug` \| `trace` | operator | `core/util/rad_util.cpp:36` |
| `RADIANCE_LOG_STEPS` | one log line per step: its phase and each sequence's slot, query length and context | off | set (any value) | developer | `core/engine.cpp:3160` |
| `RADIANCE_PROFILE_EVERY` | with `profile-ops`: profile one step in N | 32 | whole number above 0 | developer | `core/engine.cpp:2296` |
| `RADIANCE_MOE_IQR_YFAST` | the routed IQR GEMM's dispatch order (upstream PR #1225): the expert runs on the grid's fast axis, so one run's weight tiles run together. Only the order of the blocks changes, not their arithmetic | 1 | `0` off \| `1` the prefill map \| `2` prefill and every decode launch \| `3` prefill and the decode band's run map | developer | `libr4d/r4d_moe_iqr.hip:1234` |
| `RADIANCE_REL_COMPACT_MIN` | Inkling 2's relative attention: the fewest workgroups of the compact long-verify form | the card's WGP count (32) | whole number above 0 | developer | `libr4d/r4d_attn_rel.hip:2162` |
| `RADIANCE_REL_VARIANT` | Inkling 2's relative attention: force a split variant | 0 (the measured choice) | 0 to 3 | developer | `libr4d/r4d_attn_rel.hip:2179` |
| `RADIANCE_TUNE` | pins kernel tuning axes without a rebuild: `op:key=value[,key=value][;op:...]`. An axis a kernel does not offer stops startup. | unset | the spec above | developer | `core/plugin/select.cpp:371` |
| `RADIANCE_HOST_DEVICES` | fakes N devices on the host backend, to test tensor parallel without cards | 1 | 1 up to the fake-device limit | developer | `core/device/host.cpp:331` |
| `RADIANCE_HOST_VRAM_MIB` | the host backend's fake per-device VRAM | half of RAM, split over the fake devices | MiB | developer | `core/device/host.cpp:367` |
| `RADIANCE_PINNED_NUMA_NODE` | `memory.pinned-numa-node` for a tool that reads no YAML. **Windows:** no effect (Linux AQL backend only). | unset | node number | developer | `core/device/aql.cpp:5547` |
| `RADIANCE_PINNED_NUMA_POLICY` | `memory.pinned-numa-policy` for a tool that reads no YAML. **Windows:** no effect (Linux AQL backend only). | prefer | `prefer` \| `bind` | developer | `core/device/aql.cpp:5577` |
| `RADIANCE_DF2_LAWLESS` | a block drafter (DFlash2) with `draft-depth: adaptive`: a greedy row verifies this many drafts instead of the whole block, and a row whose draft law ends mid-block keeps what the depth rule kept and at least this many. Exact (greedy text is the target's argmax whatever the count). From upstream #898 (vick2djax), opt-in; ignored with a warning on other drafters. Measured (Qwen4-35B-A3B + DFlash2, one card, greedy, n = 4): -9.5% at one stream, +8-12% at four to eight | unset (the whole block) | 1 to 15 | developer | `core/engine_draft.cpp:244` |
| `RADIANCE_CPU_TAIL` | `1` computes the routed-expert tail of a layer on the host CPU beside the card (`docs\CPU-TAIL.md`). Needs AVX-512 F, BW and VNNI; ignored under `--deterministic`. New in Radiance 2.6, experimental. **Windows:** builds and is wired (WaitOnAddress for the futex, `SetThreadAffinityMask` for the pin) but has not been measured here. | off | `1` | developer | `core/engine_bringup.cpp:6088` |
| `RADIANCE_CPU_TAIL_THREADS` | with the CPU tail: workers a rank | 7 | 1 to 32 | developer | `core/runtime/cputail.cpp:958` |
| `RADIANCE_CPU_TAIL_CPU0` | with the CPU tail: the first logical CPU to pin a worker to; rank r takes `CPU0 + r * threads` on | the top cores of CCD `rank` | CPU number (0 to 63 on Windows) | developer | `core/runtime/cputail.cpp:601` |
| `RADIANCE_CPU_TAIL_CORES` | Select efficiency or performance cores using Linux sysfs topology. Linux only. | `e` | `e` or `p` | developer | `core/runtime/cputail.cpp:523` |
| `RADIANCE_CPU_TAIL_ISA` | Limit the CPU-tail ISA to one supported VNNI implementation. | auto | `avx2` or `avx512` | developer | `core/runtime/cputail.cpp:380` |
| `RADIANCE_CPU_TAIL_MAX` | with the CPU tail: CPU jobs a layer at most; the rest stay on the card | all | whole number | developer | `core/runtime/cputail.cpp:959` |
| `RADIANCE_CPU_TAIL_CHECK` | with the CPU tail: the card computes the tail experts too and the merge compares them by value | off | `1` | developer | `core/runtime/cputail.cpp:960` |
| `RADIANCE_CPU_TAIL_IDLE_MS` | with the CPU tail: idle time before the workers sleep | 50 | milliseconds | developer | `core/runtime/cputail.cpp:961` |
| `RADIANCE_CPU_TAIL_WATCHDOG_MS` | with the CPU tail: how long the merge waits for the CPU before the card recomputes the layer | 2000 | 1 to 5000 ms | developer | `core/runtime/cputail.cpp:964` |
| `RADIANCE_CPU_TAIL_MAX_TIMEOUTS` | with the CPU tail: watchdog events before the tail switches itself off | 3 | whole number above 0 | developer | `core/runtime/cputail.cpp:965` |
| `RADIANCE_CPU_TAIL_TEST_STALL` | with the CPU tail: stalls rank 0's workers 2.5 s once at this layer, to prove the watchdog path (tests only) | off | layer number | developer | `core/runtime/cputail.cpp:962` |
| `RADIANCE_CPU_TAIL_TEST_STALL_AFTER` | with `RADIANCE_CPU_TAIL_TEST_STALL`: the jobs before the stall | 20000 | whole number | developer | `core/runtime/cputail.cpp:963` |

### Radiance Looper (the `share\radiance-looper` plugin home only)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_LOOP_ADAPTER` | the Looper build only (`share\radiance-looper`, `docs/LOOP.md` in the source): a Flash-Next looped adapter for a model whose YAML sets no `looper-mode`. `off` or `none` keeps the stock program | unset | `.safetensors` file \| `off` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:36` |
| `RADIANCE_HC_CASCADE_ADAPTER` | the Looper build only: an HC-Cascade adapter for a model whose YAML sets no `looper-mode` (`docs/HC-CASCADE.md` in the source). `off` or `none` keeps the stock program | unset | `.safetensors` file \| `off` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:37` |
| `RADIANCE_LOOP_PASSES` | with `RADIANCE_LOOP_ADAPTER`: passes through the looped block (`looper-passes` in YAML). 1 is the stock graph | 2 | 1 to 8 | developer | `plugin/looper/arch/qwen4exp_fp8/loop/looper_impl.inc.h:44` |
| `RADIANCE_LOOP_ONEPASS` | with one pass: load the adapter anyway and run its LoRAs on the single pass (one-pass adapters), instead of the stock graph | 0 | `1` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:114` |
| `RADIANCE_LOOP_BLOCK_PASSES` | a pass count for each of the adapter's looped blocks, instead of one for all | unset | comma-separated, 1 to 8 each | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:82` |
| `RADIANCE_LOOP_V4` | forces the v4 adapter math on or off, whatever the sidecar says (testing both on one file) | the sidecar's `delta_rms_match` | `0` \| `1` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_adapter.cpp:209` |
| `RADIANCE_LOOP_TMAX` | overrides the adapter's slot cap (`t_max`) | the adapter's | whole number | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_adapter.cpp:501` |
| `RADIANCE_LOOP_FUSED_ROWS` | steps of at most this many rows use the loop's one-launch fused forms; `0` turns them off | 64 | 0 up to the batch | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:237` |
| `RADIANCE_LOOP_CVEC` | `pass0` applies control vectors on the first pass only | every pass | `pass0` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:240` |
| `RADIANCE_LOOP_TAPS` | `pass0` reads activation taps from the first pass instead of the last | the last pass | `pass0` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:242` |
| `RADIANCE_LOOP_PREFILL` | how prompt prefill runs the loop: `off`/`0` one row at a time, `sites` or `mixer` one wide form only | both wide forms | `off` \| `sites` \| `mixer` | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:244` |
| `RADIANCE_LOOP_ABLATE` | leaves parts of the loop out (`lora`, `fuse`, `mix`, `route`); the output is wrong. Timing runs only | unset | names, any separator | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:60` |
| `RADIANCE_LOOP_DUMP` | writes the loop's intermediate tensors for the first steps to this folder | unset (off) | folder | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:1090` |
| `RADIANCE_LOOP_DUMP_STEPS` | with `RADIANCE_LOOP_DUMP`: the steps written | 4 | whole number | developer | `plugin/looper/arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h:1136` |

### RadianceOpenCast

For a GPU model with CAST support, put `opencast` first in the profile's `server.kernels` list.
Run `python share\radiance-opencast\python\ocast_cli.py emit-shim model.ocast -o model.shim.gguf`
from the package root. Set `control-vector: on` and `control-vector-file:` to the full path of
`model.shim.gguf` under the model. Keep `model.shim.json` beside it. Set the environment before
starting `serve.ps1`. Use one matching model per process and restart to change bundles or profiles.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `OPENCAST_BUNDLE` | the trusted bundle from which the GGUF/JSON shim was made. An unreadable or incompatible bundle stops plugin loading | unset (no bundle) | `.ocast` path | operator | `plugin/opencast/src/opencast_plugin.cpp:445` |
| `OPENCAST_PROFILE` | select a profile inside that bundle when the plugin opens. An unknown name is refused | unset (bundle default) | profile name | operator | `plugin/opencast/src/opencast_plugin.cpp:447` |

### ERNIE-5.5 switches (from RadianceErnie55)

Read once at startup. Brilliance ports them from Code000-211's RadianceErnie55 fork with its defaults, except
`RADIANCE_MLA_PROJECT_WMMA`, Brilliance's own opt-in. Two of the fork's switches have no effect here:
`RADIANCE_ERNIE_XP` (next-layer expert prefetch, not ported) and `RADIANCE_ERNIE_AR2_MHC_POST` (the two-rank
push-first all-reduce, not ported).

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_ERNIE_PIPE` | ERNIE-5.5: the two-piece pipelined prefill (each prompt step of 128 tokens or more split in two, one piece's all_reduce on lane 1 beside the other's compute, through the same exact collectives). Off unless set (Brilliance: RadianceErnie55 turns it on at two and four cards; on the test machine its greedy output left the unpiped path's at a 9,240-token prompt, so it stays an opt-in) | off | `0` \| `1` | operator | `arch/ernie55/ernie55.cpp:64` |
| `RADIANCE_ERNIE_PIPE_MIN` | ERNIE-5.5 pipe: the fewest rows either piece may have | 1024 | rows | developer | `arch/ernie55/ernie55.cpp:68` |
| `RADIANCE_ERNIE_PIPE_ROWS` | ERNIE-5.5 pipe: the first piece's rows (rounded up to 64) | half the step | rows | developer | `arch/ernie55/ernie55.cpp:73` |
| `RADIANCE_ERNIE_PIPE_LANE` | ERNIE-5.5 pipe: `0` issues both pieces on lane 0 | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:84` |
| `RADIANCE_ERNIE_PIPE_MIN_TOK` | ERNIE-5.5 pipe: the shortest prompt step that is pipelined | 128 | 128-65536 | developer | `arch/ernie55/ernie55.cpp:1455` |
| `RADIANCE_ERNIE_DEEP_PIPE` | ERNIE-5.5 pipe: carry the two pieces through every layer's attention-to-FFN hand-off; `0` joins them at each layer | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1533` |
| `RADIANCE_ERNIE_MOE_HALF_PASS` | ERNIE-5.5 pipe: size the MoE pass for half the step's rows | off | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1246` |
| `RADIANCE_ERNIE_SPLIT_PROJ` | ERNIE-5.5: split the attention down-projections by rows beside the other piece (always on with an experts-only rank) | off | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:1382` |
| `RADIANCE_ERNIE_PERSIST_SHRINK` | ERNIE-5.5: keep the final hidden state and the drafter's taps in the transient arena, which shrinks with the step; `0` keeps them persistent | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:262` |
| `RADIANCE_ERNIE_ARENA_PACK` | ERNIE-5.5: pack the layer wires into the shared arena; `0` gives each its own buffer | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:283` |
| `RADIANCE_ERNIE_FFN_SKIP_BF16` | ERNIE-5.5: leave out the FFN input's bf16 copy where only its quantized form is read; `0` keeps it | on | `0` \| `1` | developer | `arch/ernie55/ernie55.cpp:289` |
| `RADIANCE_ERNIE_INPLACE_Q` | ERNIE-5.5: the HCA query's norm and rope in place (`hca_q_norm_rope`); `0` keeps a separate raw query | on | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_hca.h:248` |
| `RADIANCE_ERNIE_MULTI_GEMM` | ERNIE-5.5: fuse the DSA and HCA down-projections into one group-256 multi-GEMM launch for decode; `0` launches them apart (the same sums) | on | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_dsa.h:441` |
| `RADIANCE_ERNIE_MULTI_MAX_M` | ERNIE-5.5: the most rows the multi-GEMM serves | 32 | 1-64 | developer | `arch/ernie55/rad_block_ernie_dsa.h:122` |
| `RADIANCE_ERNIE_ROUTER_SCATTER_MAX` | ERNIE-5.5: the most rows the fused router + scatter serves (bit-identical to the two launches) | 1 | 0-64 | developer | `arch/ernie55/rad_block_ernie_moe.h:925` |
| `RADIANCE_ERNIE_DSA_ONLY_I8` | ERNIE-5.5, opt-in (RadianceErnie55 PR #10): with `kv-cache-dtype: i8`, keep the HCA window and the DSpark drafter's window in bf16 and only the DSA latent cache at int8 | off | `0` \| `1` | operator | `arch/ernie55/rad_block_ernie_dspark.h:353` |
| `RADIANCE_ERNIE_PART_BF16` | ERNIE-5.5, opt-in (RadianceErnie55 PR #11): exchange the attention partials in bf16 on the exact wire (they are bf16 on a lossy wire anyway). Changes the bits | off | `0` \| `1` | operator | `arch/ernie55/rad_block_ernie_dsa.h:189` |
| `RADIANCE_ERNIE_DSPARK_QTEMP` | ERNIE-5.5: the DSpark drafter's proposal temperature; a start with a value that is not a positive number is refused | the drafter's own | positive number | developer | `arch/ernie55/ernie55.cpp:829` |
| `RADIANCE_DSPARK_WALK_FORM` | ERNIE-5.5's DSpark walk: `0` the plain form, else the staged form (the same bits) | 1 | `0` \| `1` | developer | `arch/ernie55/rad_block_ernie_dspark.h:648` |
| `RADIANCE_DSA_SCORE_MIB` | ERNIE-5.5: the DSA score plane's size cap | 64 | 16-512 (MiB) | developer | `arch/ernie55/rad_block_ernie_dsa.h:155` |
| `RADIANCE_MHC_STRIP` | ERNIE-5.5 pipe: the row strip that keeps each mHC post/pre pair in the Infinity Cache; below 64 turns strips off | 1024 | rows | developer | `arch/ernie55/ernie55.cpp:1539` |
| `RADIANCE_HCA_SPLITK_WMMA` | libr4d_ernie55: the HCA attention's multi-row WMMA split-K for 8-64 rows; `0` uses the per-row form | on | `0` \| `1` | developer | `plugin/ernie55/libr4d/r4d_hca.hip:2145` |
| `RADIANCE_HCA_SPLITK_MIN_M` | libr4d_ernie55: the fewest rows that take the HCA WMMA split-K | 8 | 4-64 | developer | `plugin/ernie55/libr4d/r4d_hca.hip:2149` |
| `RADIANCE_HCA_SPLITS_NUM` | libr4d_ernie55: the HCA decode's split budget across heads | 512 | 64-2048 | developer | `plugin/ernie55/libr4d/r4d_hca.hip:462` |
| `RADIANCE_MLA_PROJECT_WMMA` | libr4d_ernie55, opt-in (Brilliance): RadianceErnie55's WMMA prefill form of `mla_project` (16 rows and up). It sums in another order than the row kernels, so it changes bits and is not batch-invariant; off, ERNIE's DSA keeps the row kernels. Other models use libr4d's `mla_project`, which has no WMMA form | off | `0` \| `1` | developer | `plugin/ernie55/libr4d/r4d_mla.hip:263` |

### Calibration (for converting models)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_CALIB_DIR` | turns on the calibration tap: activation statistics are written to this folder | unset (off) | folder | developer | `arch/common/rad_arch.h:155` |
| `RADIANCE_CALIB_ROWS` | with the tap on, each tap also keeps a uniform sample of up to this many of its input's rows over the run, written beside its Gram as `rows.r<rank>.<stem>.bin` | unset (off) | whole number; 0 is off | developer | `arch/common/rad_row_reservoir.h:65` |
| `RADIANCE_CALIB_ROWS_EXPERT` | rows kept per routed expert, from the rows routed to it (`rows.r<rank>.<stem>.<expert>.bin`) | the smaller of `RADIANCE_CALIB_ROWS` and 128 | whole number; 0 turns the per-expert samples off | developer | `arch/common/rad_row_reservoir.h:78` |
| `RADIANCE_CALIB_ROWS_SEED` | fixes which rows the calibration row sample keeps | 0 | whole number | developer | `arch/common/rad_row_reservoir.h:87` |
| `RADIANCE_CALIB_LAYERS` | the layers the tap records: comma-separated layers and `lo-hi` ranges, for a model calibrated in several runs | every layer | list of layers and ranges | developer | `arch/common/rad_arch.h:168` |
| `RADIANCE_CALIB_TOKENS` | the token count at which the tap writes and switches itself off | 65536 | whole number | developer | `arch/common/rad_arch.h:195` |
| `RADIANCE_CALIB_EXPERTS` | with the tap on, `1` records each routed expert's down-projection Gram even when its scratch is over 4 GiB a rank; `0` never records it | on where the per-expert scratch is 4 GiB a rank or less | `0` \| `1` | developer | `arch/common/rad_block_moe_q.h:2480` |
| `RADIANCE_G3_CALIB_LAYERS` | Gemma 3's calibration slice | every layer | `lo:hi` | developer | `arch/gemma3/gemma3.cpp:699` |
| `RADIANCE_G4_CALIB_LAYERS` | Gemma 4's calibration slice | every layer | `lo:hi` | developer | `arch/gemma4/gemma4.cpp:1823` |
| `RADIANCE_SPARK_CALIB_LAYERS` | Spark 2.5's calibration slice | every layer | `lo:hi` | developer | `arch/spark25_bf16/spark25_bf16.cpp:153` |
| `RAD_LQ_LAPACK` | `0` makes the GPTQ quantiser use its loops instead of LAPACK (the reference path) | on where OpenBLAS was found | `0` | developer | `libquant/lq_gptq.cpp:265` |
| `RADIANCE_LQ_TCQ_ISA` | the highest instruction set the trellis quantiser uses: the host's best that does not exceed it; read at each run, another value is logged and means auto | auto | `auto` \| `avx512` \| `avx2` \| `scalar` | developer | `libquant/lq_grid.cpp:1190` |

### Engine debugging (developer only)

Each slows the engine or writes large files. Never on a server people use.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_HC_GW_FUSE` | control fused Qwen4 hyper-connection writes | kernel default | 0 or 1 | developer | `plugin/qwen4/libr4d/r4d_hc_bf16.hip:7637` |
| `RADIANCE_Q4_F32_ROUTER` | select the Qwen4 KTQ float router | plugin default | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:985` |
| `RADIANCE_Q4_PREFILL_PIPE` | enable two-stream KTQ prefill on TP2 | off | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:672` |
| `RADIANCE_Q4_PREFILL_WREAD` | enable fused KTQ prefill writes and reads | on | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:685` |
| `RADIANCE_Q4_SP_HC` | enable sequence-parallel KTQ hyper-connections | on | 0 or 1 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:679` |
| `RADIANCE_DEBUG_CKPT_HASH` | `1` hashes each rank's checkpoint snapshots, to compare builds; drains the streams | off | `1` | developer | `core/engine.cpp:4154` |
| `RADIANCE_DEBUG_CONC_LOG` | writes the adaptive draft depth's online log to this file | unset | file | developer | `core/engine_draft.cpp:292` |
| `RADIANCE_DEBUG_DRAFT` | counts why draft rounds were or were not scheduled | off | not `0` | developer | `core/sched/scheduler.cpp:6702` |
| `RADIANCE_DEBUG_ISSUE` | times weight-table refreshes in the issue path | off | set | developer | `core/runtime/issue.cpp:394` |
| `RADIANCE_DEBUG_JINJA` | traces every statement of every chat-template render (very verbose) | off | not `0` | developer | `core/text/chat.cpp:63` |
| `RADIANCE_DEBUG_MM_DUMP` | writes each image's patches and encoder rows as raw bf16 into this folder | unset | folder | developer | `core/engine_mm.cpp:97` |
| `RADIANCE_DEBUG_MM_BUFFERS` | with `RADIANCE_DEBUG_MM_DUMP`: also these named encoder buffers | unset | comma-separated names | developer | `core/engine_mm.cpp:119` |
| `RADIANCE_DEBUG_NEMOTRONH_DUMP` | writes Nemotron-H's per-layer hidden states into this folder | unset | folder | developer | `arch/nemotronh/nemotronh.cpp:1208` |
| `RADIANCE_LING_DUMP` | writes the Ling (bailing hybrid) model's per-layer states into this folder | unset | folder | developer | `arch/bailing_hybrid/bailing_hybrid.cpp:1278` |
| `BRILLIANCE_COMPOSER_TEST_CHROME` | headless Chromium executable for the Windows Dashboard browser tests (Composer, click races, Discover) | unset | path | developer | `win/tests/goose_composer_test.py:444` |
| `BRILLIANCE_DISCOVER_LIVE` | `1` runs the opt-in live check of the Dashboard's Discover lists against the real Hugging Face Hub (anonymous, downloads nothing) | unset | `1` | developer | `win/tests/discover_live_smoke.py:24` |
| `BRILLIANCE_RECIPES_RUN_BROWSER` | headless Chromium executable for the Windows Recipes browser test | unset | path | developer | `win/tests/goose_recipe_runs_test.py:380` |
| `BRILLIANCE_SANDBOX_RELAY_TOKEN` | credential supplied locally to the Sandbox test fixture for its test relay | unset | text | developer | `win/tests/goose_conversation_acp_fixture.py:55` |
| `RADIANCE_DEBUG_QSA` | prints the first few sparse-attention selections; synchronises the stream | off | set | developer | `arch/qwen4exp_fp8/rad_qsa.h:567` |
| `RADIANCE_DEBUG_QSA_EAGER` | the eager sparse-attention sequence, to compare with the fused forms | off | set | developer | `arch/common/rad_arch.h:2064` |
| `RADIANCE_DEBUG_RESID` | prints the residual stream's statistics (rms, median, max) at each layer and site, once | off | set | developer | `arch/common/rad_arch.h:87` |
| `RADIANCE_DEBUG_ROUTING` | dumps MoE routing for this layer on the first steps | unset | layer number | developer | `core/runtime/ctx.cpp:835` |
| `RADIANCE_DEBUG_STAGE` | running means of a draft pass's host time | off | set | developer | `core/engine_draft.cpp:860` |
| `RADIANCE_DEBUG_TIER_VERIFY` | verifies the tier executor's replicated copies (a debugging check) | off | set | developer | `core/runtime/tierexec.cpp:106` |
| `RADIANCE_DFLASH_TRACE` | logs each DFlash drafter pass's kind, positions and token ids | off | set | developer | `core/sched/batch.cpp:1570` |
| `RADIANCE_DUMP_BUF` | at trace log level: these named buffers after each step | unset | comma-separated names | developer | `core/engine_probe.cpp:172` |
| `RADIANCE_DUMP_BYTES` | bytes of a row the dump reads back | 8192 | whole number | developer | `core/engine_probe.cpp:44` |
| `RADIANCE_DUMP_DIR` | also writes each dumped buffer to this folder | unset | folder | developer | `core/engine_probe.cpp:78` |
| `RADIANCE_DUMP_HEAD` | the dump prints the first N logits | 0 | 0-4096 | developer | `core/engine_probe.cpp:100` |
| `RADIANCE_DUMP_TOPK` | the dump prints the top K logits | 0 | 0-64 | developer | `core/engine_probe.cpp:125` |
| `RADIANCE_OP_ORACLE` | runs the named ops' reference kernels beside the device kernels and compares (the op oracle) | unset (off) | comma-separated op names | developer | `core/runtime/oracle.cpp:170` |
| `RADIANCE_OP_ORACLE_FROM` | the first issue the oracle checks | 0 | whole number | developer | `core/runtime/oracle.cpp:188` |
| `RADIANCE_OP_ORACLE_TO` | the issue the oracle stops before | no end | whole number | developer | `core/runtime/oracle.cpp:189` |
| `RADIANCE_OP_ORACLE_MAX` | the most checks the oracle makes | 32 | whole number | developer | `core/runtime/oracle.cpp:185` |
| `RADIANCE_OP_ORACLE_MAXBYTES` | the largest operand the oracle copies | 4 GiB | bytes | developer | `core/runtime/oracle.cpp:187` |
| `RADIANCE_OP_ORACLE_TOL` | the oracle's tolerance | the oracle's own | number | developer | `core/runtime/oracle.cpp:190` |
| `RADIANCE_OP_REPEAT` | runs each named op's device kernel twice on the same bytes and compares: a determinism check. Overrides `RADIANCE_OP_ORACLE`. | unset (off) | comma-separated op names | developer | `core/runtime/oracle.cpp:168` |
| `RADIANCE_OP_REPEAT_FROM` | the first issue the repeat check runs | 0 | whole number | developer | `core/runtime/oracle.cpp:188` |
| `RADIANCE_OP_REPEAT_TO` | the issue the repeat check stops before | no end | whole number | developer | `core/runtime/oracle.cpp:189` |
| `RADIANCE_OP_REPEAT_MAX` | the most repeat checks | 1000000 | whole number | developer | `core/runtime/oracle.cpp:185` |
| `RADIANCE_OP_REPEAT_MAXBYTES` | the largest operand the repeat check copies | 8 MiB | bytes | developer | `core/runtime/oracle.cpp:186` |
| `RADIANCE_KV_STAGE_TRACE` | one line per pass that staged KV from host memory | off | set | developer | `core/kvstream/stage.cpp:95` |
| `RADIANCE_MLA_CONFLICT_STATS` | collects the MLA attention kernels' conflict statistics | off | not `0` | developer | `plugin/ernie55/libr4d/r4d_mla.hip:1877` |
| `RADIANCE_GDN_ANCHOR` | `1`: anchor state in the gated delta net's recurrent update, for the raw C entry vLLM calls; radiance itself declares the form as an op parameter, so it has no effect on radiance | off | `1` | developer | `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip:1255` |
| `RAD_E2E_STOP_RANK_GATE` | a test: with the stop journal on, the last rank waits after its first step release until this file exists (15 s at most), so a stop can begin between a release and that rank's wake-up. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | file | developer | `core/engine.cpp:1925` |
| `RAD_E2E_ARENA_BIND_FAIL` | a test: this rank's first activation-arena level refuses to bind, so every rank must warn and lend nothing. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | a rank | developer | `core/engine_bringup.cpp:3699` |
| `RAD_E2E_HOST_NO_VMEM` | a test: `1` gives the host backend no virtual memory management, as several cards run by default. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset | `1` | developer | `core/device/host.cpp:949` |
| `RAD_E2E_HOST_CARDS_MIB` | a test: the memory each card of the host backend reports, in MiB by card number, so cards of different capacity can be planned without cards. Read only in a host build with tests (`RAD_ENABLE_RANK_STOP_TEST_HOOK`), never a shipped one | unset (the backend's own figure) | MiB, comma separated | developer | `core/device/host.cpp:358` |
| `RADIANCE_AQL_STAMP` | times every dispatch of one pass in N on card 0. No effect in the Windows build: the AQL backend that reads it is Linux's. | 0 (off) | whole number | developer | `core/device/aql.cpp:3010` |
| `RADIANCE_AQL_STAMP_OUT` | where `RADIANCE_AQL_STAMP` writes. No effect in the Windows build: the AQL backend that reads it is Linux's. | `/tmp/radiance-stamps-<pid>.csv` | file | developer | `core/device/aql.cpp:3012` |
| `RADIANCE_AQL_CHAIN_FENCE` | `1` keeps the fence on chained dispatches. No effect in the Windows build: the AQL backend that reads it is Linux's. | off | `1` | developer | `core/device/aql.cpp:1533` |
| `RADIANCE_AQL_HOST_CHAIN` | `1` lets launches chain on a queue whose argument ring is in pinned host memory (off there by default: every chained add and spin would cross the link). No effect in the Windows build: the AQL backend that reads it is Linux's. | off | `1` | developer | `core/device/aql.cpp:2369` |
| `RADIANCE_AQL_CHAIN` | Disable chaining at the AQL stream layer while retaining kernel arguments in VRAM. Linux AQL only. | on | `0` to disable | developer | `core/device/aql.cpp:6031` |
| `RADIANCE_NO_STAGER_STREAM` | Disable the dedicated staging stream on a backend that supports it. The Windows native HIP backend uses its existing transfer stream. | off | `1` | developer | `core/place/mover.cpp:1062` |
| `RADIANCE_AQL_HOST_KARGS` | keeps the kernel-argument ring in pinned host memory. No effect in the Windows build: the AQL backend that reads it is Linux's. | the backend's choice | `0` \| `1` | developer | `core/device/aql.cpp:488` |
| `RADIANCE_DEBUG_ORACLE_MODE` | a drafting test: the scheduler feeds the drafter an oracle of the plain run's tokens, corrupted as the mode says; the text must stay the plain run's | unset | miss \| right \| wrong \| random \| close \| close2 \| after | developer | `core/sched/scheduler.cpp:416` |
| `RADIANCE_HEAT_DECAY` | expert heat (placement): the per-step decay of an expert's routing heat | built in | number >= 0 | developer | `core/engine_load.cpp:2316` |
| `RADIANCE_HEAT_HYSTERESIS` | expert heat: how much hotter a candidate must be than the expert it would replace | built in | number >= 0 | developer | `core/engine_load.cpp:2317` |
| `RADIANCE_HEAT_MIN_GAIN` | expert heat: the smallest expected gain a promotion must show | built in | number >= 0 | developer | `core/engine_load.cpp:2318` |
| `RADIANCE_HEAT_CREDIT_CAP` | expert heat: the cap on an expert's accumulated credit | built in | number >= 0 | developer | `core/engine_load.cpp:2319` |
| `RADIANCE_HEAT_MOVES` | expert heat: promotions a step may start | built in | whole number | developer | `core/engine_load.cpp:2321` |
| `BRILLIANCE_HEAT_PREFILL_FREEZE` | expert heat: `1` freezes the hot set on pure prefill passes, as Radiance does where the plan has file-tier units (2.12.0); Brilliance credits prefill heat by default (Radiance issue #1491) | 0 (prefill credits heat) | 0 or 1; another value is warned and ignored | developer | `core/engine_load.cpp:2327` |
| `RADIANCE_ROUTE_TRACE` | writes every routed step's expert choices to this file, for rad-heat-replay (needs expert heat on) | unset | file | developer | `core/engine.cpp:6837` |
| `RADIANCE_XS_PACE` | expert streaming: promotion copies started a routed layer; -1 spreads them over the pass | 0 with a drafter, -1 without | whole number | developer | `core/engine_load.cpp:2246` |
| `RADIANCE_XS_EARLY_PUBLISH` | expert streaming: `0` publishes landed promotions behind the pass instead of before it | on | 0 \| 1 | developer | `core/engine_bringup.cpp:7420` |
| `RADIANCE_HY4_CVEC_TAPS` | Hy4.1 KTQ. Record only the control vector taps | off | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_common.h:615` |
| `RADIANCE_HY4_FOLD_QROPE` | Hy4.1 KTQ. Fold rotary query processing when both row counts match | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_attn.h:600` |
| `RADIANCE_HY4_FUSE_ENGRAM_GATE_IHC` | Hy4.1 KTQ. Combine the Engram gate and attention entry when the junction is active | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_engram.h:220` |
| `RADIANCE_HY4_FUSE_ENGRAM_MULTI` | Hy4.1 KTQ. Compute indices together for compatible Engram tables | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_engram.h:156` |
| `RADIANCE_HY4_FUSE_HC_ENTER` | Hy4.1 KTQ. Stream the hyperconnection input where the kernel supports it | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash.cpp:1267` |
| `RADIANCE_HY4_FUSE_QA_GATE` | Hy4.1 KTQ. Pair the first query projection with the gate | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_common.h:391` |
| `RADIANCE_HY4_SHARED_SIDE` | Hy4.1 KTQ. Issue the shared expert alongside the routed experts | on where supported | 0 or 1 | developer | `plugin/ktq/plugins/hyv4flash_ktq/hyv4flash_moe.h:197` |
| `RADIANCE_KTQ_EBLOCK_PLACEMENT` | Packed KTQ tables when the plugin option is auto. Windows supports disk only. | disk | disk on Windows | developer | `plugin/ktq/plugins/ktqi/embed_eblock.cpp:365` |
| `RADIANCE_HY4_JUNCTION` | Hy4-flash: the iHC junction in one launch (rmsnorm_ihc_junction). **Off by default on Windows for native Hy4** (the unfused chain), on for Hy4.1 KTQ; `1` turns the plain row on there; `hy4-4card-dfly-u4` sets it, with the pipelined prefill. The fused all-reduce twin is not built on Windows | Windows: off (on in the Hy4 four-card profiles); Linux: on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:718` |
| `RADIANCE_HY4_JUNCTION_TP4` | Hy4-flash at four ranks: `1` fuses the all-reduce into the junction at every verify height, `0` never; unset, up to 8 rows. No effect on Windows (the twin is not built) | unset | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:751` |
| `RADIANCE_HY4_PIPE` | Hy4-flash: the pipelined prefill (two row pieces, one junction on the second lane). On in `hy4-4card-dfly-u4` since 0.3.3 (about a third faster prefill from 16K tokens on four cards; greedy text can differ at near-ties); checked on four cards only, so leave it off on two | off (on in the Hy4 four-card profiles) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:90` |
| `RADIANCE_HY4_PIPE_MIN` | with `RADIANCE_HY4_PIPE`: the smallest piece in rows | 1024 | whole number | developer | `arch/hyv4flash/hyv4flash.cpp:95` |
| `RADIANCE_HY4_PIPE_ROWS` | with `RADIANCE_HY4_PIPE`: where the chunk is cut, in rows (rounded up to 64) | half the chunk | whole number | developer | `arch/hyv4flash/hyv4flash.cpp:101` |
| `RADIANCE_HY4_PIPE_LANE` | with `RADIANCE_HY4_PIPE`: `0` issues the pieces on lane 0 only | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:126` |
| `RADIANCE_HY4_PIPE_ATTN` | with `RADIANCE_HY4_PIPE`: `1` runs each piped layer's attention core as the two pieces too, so piece 0's attention junction rides the second lane beside piece 1's attention. On in the Hy4 four-card profiles | off (on in the Hy4 four-card profiles) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:144` |
| `RADIANCE_HY4_PREFILL` | Hy4-flash: `absorbed` runs the prefill through the absorbed attention instead of the expanded keys and values | unset | absorbed | developer | `arch/hyv4flash/hyv4flash.cpp:1107` |
| `RADIANCE_HY4_INDEXER` | Hy4-flash: the sparse indexer's numerics: HF's (exact, the default), or the FWHT with FP8 or int8 packed keys (an indexer head of 128); any other value refuses the model | exact | exact \| fp8 \| int8 | developer | `arch/hyv4flash/hyv4flash.cpp:1110` |
| `RADIANCE_HY4_EXPERTS_WHOLE` | Hy4-flash: `1` serves KTQ / EXL3-V3 routed experts (keptn's EXL3 files) whole a rank instead of an even width shard of every expert | off (width-sharded) | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:1172` |
| `RADIANCE_EXPERTS_WHOLE` | KTQ / EXL3-V3 routed experts: `1` serves them whole a rank (any architecture over the ktq bank; RADIANCE_HY4_EXPERTS_WHOLE for Hy4-flash alone) | off | 0 \| 1 | developer | `plugin/ktq/common/ktq_arch/ktqi_moe_bank.h:42` |
| `RADIANCE_KTQ_DOWN_GATHER` | KTQ / EXL3-V3 routed experts: `0` turns off the fused down-projection and gather step (one op for down, the fixed-point gather and the shared-expert write), so the separate ops run instead. The fused step is used only with a single expert cohort | on where it applies | 0 | developer | `plugin/ktq/common/ktq_arch/ktqi_moe_bank.h:591` |
| `KTQI_MOE_SHARED_SUH` | Detect shared expert input transforms in KTQI | on | 0 or 1 | developer | `plugin/ktq/plugins/ktqi/moe.c:101` |
| `KTQI_NARROW_MIN_BLOCKS` | ktqi dense rows: the narrow-N K-split block threshold (benches) | auto | integer | developer | `plugin/ktq/plugins/ktqi/nt.c:165` |
| `KTQI_DEC_MIN_BLOCKS` | ktqi dense rows: the decode K-split block threshold (benches) | auto | 1 to 16 | developer | `plugin/ktq/plugins/ktqi/nt.c:168` |
| `KTQI_KS_OVERRIDE` | ktqi dense rows: force the K-split slice count (benches); 0 keeps the heuristic | 0 | 1 to 32 | developer | `plugin/ktq/plugins/ktqi/nt.c:171` |
| `KTQI_T2_CHUNK_MB` | ktqi dense rows: the scratch for decoded weights in long f16 prefill passes, in MiB; less saves VRAM and costs prefill speed | 192 | 16 to 192 | developer | `plugin/ktq/plugins/ktqi/nt.c:163` |
| `KTQI_T2_GROUP` | ktqi dense rows: how many row blocks the long f16 prefill form groups in its launch order (benches); 0 picks 8 | 0 | 0 to 128 | developer | `plugin/ktq/plugins/ktqi/nt.c:175` |
| `KTQI_F16_BM128` | ktqi dense rows: `1` uses one 128-row pass for f16 prefills of 65 to 128 rows (A/Bs) | off | 0 \| 1 | developer | `plugin/ktq/plugins/ktqi/nt.c:178` |
| `KTQI_PREP_CHAIN_BLOCKS` | ktqi: block count of the chained `ktqi_nt_prep` launch | 32 | 0 to 1024 | developer | `plugin/ktq/plugins/ktqi/ktqi_nt.hip.h:1181` |
| `KTQI_MOE_UP_RW` | ktqi's routed-expert rows: the int8 wide form's `up` rows per unit in prefill | auto (96 on long passes with shared input transforms, else 64) | 64 \| 96 \| 128 | developer | `plugin/ktq/plugins/ktqi/moe.c:84` |
| `KTQ_DFLASH_SHARD_FC_I8` | DFlash-2 drafter: row-shard the int8 `dflash.fc.weight` across TP ranks; `0` replicates it (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:143` |
| `KTQ_FUSE_NT_PREP` | KTQ dense rows: chained single-read `ktqi_nt_prep` attention input preparation; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:1068` |
| `KTQ_FUSE_NT_PREP_MIN_T` | KTQ dense rows: the fewest tokens for which KTQ_FUSE_NT_PREP applies | 1 | integer | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:1072` |
| `KTQ_FUSE_AQ_F16` | KTQ dense rows: the fused norm and input preparation for f16 weights in decode and verify; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_dense_op.h:589` |
| `R4D_MUSE_ATTN_BUDGET` | libr4d_museglimmer: the split-KV attention workgroup budget (benches) | auto | integer | developer | `plugin/ktq/plugins/libr4d_museglimmer/r4d_muse_attn_gate.hip:1145` |
| `R4D_MUSE_ATTN_WMMA` | libr4d_museglimmer: `0` forces the scalar split-KV attention instead of the RDNA 4 WMMA GQA-16 path (A/Bs) | on | 0 \| 1 | developer | `plugin/ktq/plugins/libr4d_museglimmer/r4d_muse_attn_gate.hip:1158` |
| `RADIANCE_MUSE_ROPE_TABLE` | museglimmer_ktq: precomputed RoPE sin/cos table instead of per-layer trigonometry; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:754` |
| `RADIANCE_MUSE_FUSE_ATTN_GATE` | museglimmer_ktq: fuse the attention output gate into libr4d_museglimmer's attention; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:793` |
| `RADIANCE_MUSE_ATTN_GATE_ROT` | museglimmer_ktq: the fused attention gate writes the output projection's rotated input in the same launch; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:797` |
| `RADIANCE_MUSE_AR_SANDWICH_ROT` | museglimmer_ktq: the sandwich norm, on one card or fused with the all-reduce, writes the next projection's rotated input in the same launch; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:785` |
| `RADIANCE_MUSE_FVA3` | museglimmer_ktq: KV-only first-verify path that skips non-output rows on an untapped last layer; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1424` |
| `RADIANCE_MUSE_PREFILL_PIPE` | museglimmer_ktq: two-lane TP prefill overlap on the exact wire; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1456` |
| `RADIANCE_MUSE_FUSE_LOGITS_CAP` | museglimmer_ktq: chained fused logits plus tanh softcap kernel; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1530` |
| `RADIANCE_MUSE_DFLASH_PREFETCH` | museglimmer_ktq: the DFlash-2 weight prefetch budget in bytes | 12 MiB | bytes | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:1617` |
| `RADIANCE_MUSE_DRAFT_TREE` | museglimmer_ktq: `1` opts into lossless 16-node DFlash-2 tree verification | off | 1 | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:2461` |
| `RADIANCE_NEMO_I8KPAR2` | libr4d_nemochonk: offer the `kpar2` int8 GEMM rows (M up to 32); `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3753` |
| `RADIANCE_NEMO_RELU2_I8G` | libr4d_nemochonk: offer the fused int8 GEMM plus ReLU^2 row; `0` withdraws it (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3756` |
| `RADIANCE_NEMO_MQA_PAIR_OQ` | libr4d_nemochonk: offer its `mqa_attn_sparse` rows; `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3757` |
| `RADIANCE_NEMO_DSA_SCORE_FAST` | libr4d_nemochonk: offer the fast DSA token-score prefill row; `0` falls back to stock (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_rows.cpp:3758` |
| `RADIANCE_NEMO_KPAR2_BLOCKS` | libr4d_nemochonk: the `kpar2` GEMM block count (benches); unset, a heuristic | unset | 64 \| 128 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1333` |
| `RADIANCE_NEMO_I8KPAR2_EXT` | libr4d_nemochonk: offer the `kpar2_ext` rows (M up to 8); `0` withdraws them (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1407` |
| `RADIANCE_NEMO_I8KPAR2_CHAIN` | libr4d_nemochonk: chain the `kpar2` launches; `0` turns chaining off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1442` |
| `RADIANCE_NEMO_GDP_DEC_WGS` | libr4d_nemochonk: the GDP decode update's workgroup count (benches) | 64 | 64 \| 96 \| 128 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:163` |
| `RADIANCE_NEMO_MXFP4_WGS` | libr4d_nemochonk: the MXFP4 decode workgroup count (benches) | auto | integer | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:76` |
| `RADIANCE_NEMO_MXFP4_ZSKIP` | libr4d_nemochonk: MXFP4 decode skips zero ReLU^2 rows; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:876` |
| `RADIANCE_NEMO_MX_MAX_SLOTS` | nemochonk_ktq: the MXFP4 routed-expert slot cap | 1024 | 32 to 4096 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:2429` |
| `RADIANCE_NEMO_FUSE_UP_RELU2` | nemochonk_ktq latent MoE: fuse `up` with ReLU^2; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:99` |
| `RADIANCE_NEMO_FUSE_FC1_QFP8` | nemochonk_ktq latent MoE: fuse fc1 with its FP8 quantiser; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:425` |
| `RADIANCE_NEMO_PACK_AR3840` | nemochonk_ktq latent MoE: pack the 3840-wide all-reduce; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:429` |
| `RADIANCE_NEMO_PREFILL_OVERLAP` | nemochonk_ktq: overlap prefill's wide-residual and latent all-reduces with the shared FFN on a second lane, on two or more cards and prompts over 64 tokens; `0` turns it off (on by default since radiance-ktq r0.7.3) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:441` |
| `RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS` | nemochonk_ktq: the fewest sequences for the fused 22-operand GDP update | auto | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_gdp.h:382` |
| `RADIANCE_NEMO_SDSA_L3_MB` | nemochonk_ktq SDSA: the score buffer's L3 budget in MiB | 64 | 0 to 256 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:120` |
| `RADIANCE_NEMO_SDSA_ROW_SHARD` | nemochonk_ktq SDSA: the fewest prefill tokens for the TP row-sharded path; `0` turns it off | 512 | 0 \| 2 or more | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:159` |
| `RADIANCE_NEMO_WHT6_WRES_FUSE` | nemochonk_ktq wide residual: fused WHT6 all-reduce plus write and read on the TP2 `wht6` wire; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:364` |
| `RADIANCE_MTP_RERANK` | Rescore eligible Nano KTQ draft candidates against the target head | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:555` |
| `RADIANCE_NEMO_SHARD_SHARED` | Shard eligible Nano KTQ shared expert projections across tensor ranks | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:110` |
| `RADIANCE_NEMO_SHARD_FC2` | Shard the Nano KTQ latent MoE's output projection across two tensor ranks (int8 group 128, rotated latent codes) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:445` |
| `RADIANCE_NEMO_SIDE_SHARED` | Issue the Nano KTQ shared expert's stages beside the routed experts' launches | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:437` |
| `RADIANCE_NEMO_WIDTH_SPLIT` | Split each Nano KTQ routed expert's width across tensor ranks where the shape allows | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:449` |
| `RADIANCE_NEMO_MTP_WIDTH_SPLIT` | The same for the Nano KTQ MTP head's MoE | as RADIANCE_NEMO_WIDTH_SPLIT | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:453` |
| `RADIANCE_NEMO_FUSE_LAT_GATHER_AR` | Fuse the Nano KTQ two-rank latent all-reduce into the routed gather and latent norm (a peer-access row; skipped where none resolves) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:433` |
| `RADIANCE_NEMO_FUSE_AR_READ` | Fuse the Nano KTQ two-rank wide-residual write with the next read and its norm (peer-access rows; skipped where none resolves) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:359` |
| `RADIANCE_NEMO_MOE_PASS_ROWS` | Cap on the rows of one Nano KTQ MoE pass during prefill | 4096 | 128 to 16384 | developer | `plugin/ktq/plugins/nemochonk_ktq/nemochonk_ktq.cpp:987` |
| `RADIANCE_NEMO_GDP_FUSED22` | Nano KTQ: the one-launch fused gated DeltaProduct update on decode and verify steps, where the stock op resolves | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_gdp.h:386` |
| `RADIANCE_NEMO_GDP_FUSE_REPLAY` | libr4d_nemochonk: in the row-split gated DeltaProduct update with anchor state, replay the accepted tokens in the same launch (workgroups synchronised through a counter) | on | 0 or 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:133` |
| `RADIANCE_NEMO_ROUTER_W128` | libr4d_nemochonk: the fused sigmoid router's gate grid at four experts a workgroup (two with `0`), at up to five rows | on | 0 or 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_router_sigmoid_fused.hip:983` |
| `RADIANCE_NEMO_SDSA_FUSED` | Nano KTQ sparse attention: the fused indexer query and key-store ops of libr4d_nemochonk | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:132` |
| `RADIANCE_NEMO_SDSA_DENSE_BYPASS` | Nano KTQ sparse attention: while the context fits the 2048-token selection, select every causal key and skip the indexer's scoring | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:128` |
| `RADIANCE_NEMO_FUSE_SDSA_PREP` | With the dense bypass on FP8 KV: one launch for the key stores and the slot list at up to 64 rows | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:136` |
| `RADIANCE_NEMO_SDSA_FUSED_OQ` | Nano KTQ sparse attention: write the attention output's rotated int8 codes in the attention launch at up to 64 rows. **Off by default on Windows** (with it on, Nano KTQ answered every prompt as if it were empty); `1` turns it on there for A/B runs | Windows: off; Linux: on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:140` |
| `RADIANCE_NEMO_SDSA_STOCK_PF` | Nano KTQ sparse attention: the stock attention op with the int8 epilogue for prefill launches of 65 rows and up, instead of libr4d_nemochonk's paired-row kernel | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:151` |
| `RADIANCE_NEMO_MTP_FUSE` | Nano KTQ MTP head: the fused embedding, hidden-norm and join ops | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:81` |
| `RADIANCE_NEMO_MTP_AR_FUSE` | Nano KTQ MTP head: the fused two-rank all-reduce forms of those ops (peer-access rows) | on | 0 or 1 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:85` |
| `RADIANCE_NEMO_MTP_SHARD_EH` | Nano KTQ MTP head: each card computes its own output rows of `eh_proj` and the cards gather them (the same result); `0` gives every card the whole matrix (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_ml5_mtp.h:92` |
| `RADIANCE_CHAIN_UNBOUNDED` | KTQ kernel libraries (ktqi, libr4d_nemochonk, libr4d_museglimmer, libr4d_bailing): `0` restores the Radiance 2.11 caps on chained grids (ktqi's 32-block `ktqi_nt_prep`, for one). Windows never chains launches (only the Linux AQL backend does), so there it sizes plain launches only | on | 0 | developer | `plugin/ktq/plugins/ktqi/ktqi_moe.hip.h:60` |
| `RADIANCE_NEMO_AR_OVERLAP_BLOCKS` | libr4d_nemochonk: the block count of the lane-1 prefill-overlap all-reduce forms (benches) | 8 | 1 to 32 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_write.hip:356` |
| `RADIANCE_NEMO_AR_SLOT_MIB` | libr4d_nemochonk four- and eight-rank all-reduces: the size of one mailbox slot in MiB | 10 | 1 to 64 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:111` |
| `RAD_P2P_OFF` | libr4d_nemochonk four- and eight-rank all-reduces: any value but `0` keeps them off peer access (as does `RADIANCE_P2P=off` or `0`). Windows has no peer access, so they always use host mailboxes there | unset | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:174` |
| `RADIANCE_P2P` | libr4d_nemochonk four- and eight-rank all-reduces: `off` or `0` keeps them off peer access, as RAD_P2P_OFF does | unset | off \| 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_nrank.hip:176` |
| `RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS` | libr4d_nemochonk: the block count of the WHT6 lane-1 overlap all-reduces (benches) | 8 (32 for the two-rank latent form) | 1 to 32 (two ranks), 4 to 16 (more) | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_wht6.hip:75` |
| `RADIANCE_NEMO_WHT6_MAX_BLKS` | libr4d_nemochonk: the most blocks of a four- or eight-rank WHT6 all-reduce (benches) | 64 | 1 to 64 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_ar_wres_wht6_nrank.hip:89` |
| `RADIANCE_NEMO_TP8_ONESHOT_MAX_ELEMS` | nemochonk_ktq wide residual: on eight ranks, the largest all-reduce in elements that takes the one-shot form | 36864 | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_wide_resid.h:77` |
| `RADIANCE_NEMO_GDP_VS` | libr4d_nemochonk: the GDP update's value split (benches); unset, a heuristic | auto | 1 \| 4 \| 8 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:143` |
| `RADIANCE_NEMO_GDP_FUSED22_VSPLIT` | libr4d_nemochonk: the value split of the fused 22-operand GDP update; `0` turns it off (benches) | on | 0 \| 1 \| 4 \| 8 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_update_rsplit.hip:152` |
| `RADIANCE_NEMO_GDP_CHUNK_GVS` | libr4d_nemochonk: the chunked GDP prefill scan's value grouping (benches); unset, 16 | 16 | 8 \| 16 \| auto | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gdp_chunk_nemo.hip:1925` |
| `RADIANCE_NEMO_I8KPAR2_IQ8R` | libr4d_nemochonk: `1` offers the IQ8R `kpar2` int8 GEMM rows | off | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1410` |
| `RADIANCE_NEMO_I8KPAR2_PRELOAD` | libr4d_nemochonk: the `kpar2` GEMM preloads its next weights; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1347` |
| `RADIANCE_NEMO_KPAR2_KW` | libr4d_nemochonk: the `kpar2` GEMM's K ways (benches); unset, a heuristic | auto | 2 \| 3 \| 4 \| 6 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_gemm_i8a8_nemo.hip:1340` |
| `RADIANCE_NEMO_MQA_H32_BQ1` | libr4d_nemochonk: the 32-head sparse MQA rows take one query a block; `0` uses the split-D two-query form (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_mqa_sparse_pair_h256.hip:1398` |
| `RADIANCE_NEMO_MQA_H16_BQ2` | libr4d_nemochonk: `1` makes the 16-head sparse MQA rows take two queries a block (A/Bs) | off | 1 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_mqa_sparse_pair_h256.hip:1405` |
| `RADIANCE_NEMO_MX_CH_WGS` | libr4d_nemochonk: the chained MXFP4 decode's workgroup count (benches) | auto | 64 \| 96 \| 256 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip:69` |
| `RADIANCE_NEMO_ROUTER_CHAIN64` | libr4d_nemochonk: the fused sigmoid router's 64-workgroup form at up to eight rows; `0` turns it off (A/Bs) | on | 0 | developer | `plugin/ktq/plugins/libr4d_nemochonk/r4d_router_sigmoid_fused.hip:945` |
| `RADIANCE_NEMO_SHARD_DSA` | nemochonk_ktq SDSA: in the row-sharded prefill, each rank scores and selects only its own rows; `0` turns it off. The row-sharded path needs the fused o_q epilogue, off by default on Windows (RADIANCE_NEMO_SDSA_FUSED_OQ), so there this has no effect unless that is turned on | on | 0 | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_sdsa.h:155` |
| `RADIANCE_NEMO_LAT_TAP_DIR` | nemochonk_ktq: a folder; rank 0 writes each layer's prefill latent activations and routed expert ids and weights there (`blk_N.lat.bin`, `.ids.bin`, `.ew.bin`) for calibration | unset | folder | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:838` |
| `RADIANCE_NEMO_LAT_TAP_TOKENS` | nemochonk_ktq: how many prefill tokens RADIANCE_NEMO_LAT_TAP_DIR captures | 131072 | integer | developer | `plugin/ktq/plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h:842` |
| `Q4G_DRAFT_RERANK` | Rescore draft candidates against the Q6_K or Q8_0 head for coupling | off (profile enables) | 0 or 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/qwen4exp_gguf.cpp:1870` |
| `Q4G_DRAFT_TOPK` | Reduce the draft router's expert count | model | positive integer below model top-k | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/qwen4exp_gguf.cpp:673` |
| `Q4G_FOLD_REGROUP` | Fuse state regrouping into the output projection | off | 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/rad_block_gdn_q.h:586` |
| `Q4G_FOLD_SHACT` | Fuse shared expert activation into the down projection | off | 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/rad_block_moe_q.h:2375` |
| `Q4G_FOLD_SHGU` | Combine shared expert gate and up projections | off | 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/rad_block_moe_q.h:2403` |
| `Q4G_FOLD_SILU` | Fuse routed SiLU into the down projection | off | 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/rad_block_moe_q.h:1806` |
| `Q4G_FOLD_TYPES` | Limit the fused paths by block type | all | type list | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/q4g_fold_types.h:19` |
| `Q4G_GV_EARLY` | Issue dense weight loads early | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1418` |
| `Q4G_GV_K56` | Let the private kernels handle Q5_K and Q6_K decode | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_plugin.cpp:312` |
| `Q4G_GV_NEXT` | Overlap dense weight loads and decode | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1419` |
| `Q4G_GV_ROWS` | Rows per wave for short IQ4_NL projections | 1 | 1, 2 or 3 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1427` |
| `Q4G_GV_RPW` | Force one weight row per wave | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1440` |
| `Q4G_GV_RPW_M2` | Weight rows per wave for two input rows | 1 | 1 or 2 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1459` |
| `Q4G_GV_RPW_M3` | Weight rows per wave for larger batches | 2 | 1, 2 or 4 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1460` |
| `Q4G_GV_TYPES` | Restrict early and overlapping loads by weight format | all | type list | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1476` |
| `Q4G_GV_W4` | Use four-wave blocks for short output widths | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1467` |
| `Q4G_HC` | Select a hyperconnection kernel variant | 0 | 0 to 3 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_hc.hip:1286` |
| `Q4G_HC_FMAX` | Limit fused hyperconnection row count | 7 | 0 to build maximum | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_hc.hip:1291` |
| `Q4G_HC_ROWS` | Maximum rows declared by hyperconnection kernels | 8 | up to build maximum | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_rows.h:34` |
| `Q4G_IQ2S_SB2` | Use the paired IQ2_S block layout | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_sb2.h:32` |
| `Q4G_MOE_MIXED_SPLIT` | Process decode rows separately in mixed batches | off | 1 | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/arch/rad_block_moe_q.h:3081` |
| `Q4G_NGRAM` | Warm n-gram reads on Windows. Linux page locking is unavailable | off | ahead or off | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/q4g_ngram_warm.h:89` |
| `Q4G_NGRAM_LOCK_MARGIN_MIB` | Linux-only page lock reserve, ignored on Windows | 3072 | MiB | developer | `plugin/gguf-on-radiance/plugins/qwen4exp_gguf/q4g_ngram_warm.h:248` |
| `Q4G_NO_WMMA` | Disable matrix-core kernels globally or for selected formats | off | 1 or type list | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_wmma.hip:761` |
| `Q4G_NT_DENSE` | Use non-temporal weight reads in dense decode | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1295` |
| `Q4G_NT_MOE` | Use non-temporal weight reads in expert decode | off | 1 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_kernels.hip:1296` |
| `Q4G_WMMA_SGB` | Select a matrix-core prefill schedule | 0 | 0, 1 or 2 | developer | `plugin/gguf-on-radiance/plugins/q4g_kernels/q4g_wmma.hip:728` |
| `KTQI_MOE_MODE` | ktqi's routed-expert rows (plugin/ktq, keptn42's radiance-ktq): the arithmetic form, by the pass's height unless set (benches, A/Bs) | auto | auto \| f16 \| dot \| i8 | developer | `plugin/ktq/plugins/ktqi/moe.c:48` |
| `EXL3I_MOE_MODE` | ktqi's legacy name for KTQI_MOE_MODE, read when that is unset | unset | as KTQI_MOE_MODE | developer | `plugin/ktq/plugins/ktqi/moe.c:49` |
| `KTQI_MOE_I8_WIDE` | ktqi's routed-expert rows: `0` keeps the int8 prefill form's tiles at the f16 form's unit (tests, benches) | on | 0 | developer | `plugin/ktq/plugins/ktqi/moe.c:69` |
| `KTQI_MOE_H_A8` | ktqi's routed-expert rows: `1` quantises gate_up's output to int8 in its epilogue under the int8 form, so down skips its own preparation | off | 1 | developer | `plugin/ktq/plugins/ktqi/moe.c:96` |
| `KTQI_MOE_KSN` | ktqi's routed-expert rows: the decode form's K split (benches); unset, a heuristic | unset | 0 \| 1 \| 2 \| 4 | developer | `plugin/ktq/plugins/ktqi/moe.c:105` |
| `BRILLIANCE_KTQI_FAST_ONE_ROW` | ktqi's routed-expert rows (EXL3 / KTQ experts), down's f16 decode form: `1` sums an expert that has one row in the pass with upstream r0.7.5's faster `v_dot2_f32_f16` instead of the f16 matrix instruction. The last bits then depend on which other rows share the expert, so greedy text can change with drafting or batching. The server log names the sum at the first such launch | unset (off) | `1`/`on`; `0`/`off`; anything else is off with a warning | developer | `plugin/ktq/plugins/ktqi/moe.c:119` |
| `KTQI_MOE_FORM` | ktqi's routed-expert rows: force the decode or prefill tile form whatever the pass's tokens (tests, benches) | unset (by the pass) | decode \| prefill | developer | `plugin/ktq/plugins/ktqi/moe.c:62` |
| `EXL3I_MOE_FORM` | ktqi's legacy name for KTQI_MOE_FORM, read when that is unset | unset | as KTQI_MOE_FORM | developer | `plugin/ktq/plugins/ktqi/moe.c:63` |
| `KTQ_FUSE_HC_JUNCTION` | Qwen4 KTQ (`qwen4_ktq`, keptn42's radiance-ktq): `0` turns off the fused HyperConn junction (the unfused chain; A/B tests) | on | 0 | developer | `plugin/ktq/plugins/qwen4_ktq/qwen4_ktq.cpp:662` |
| `KTQ_FUSE_QSA_WPT` | Qwen4 KTQ: `0` turns off the plugin's QSA key-tail fusion. This tree's stock QSA indexer declares the same fusion itself, so it serves whatever this says | on | 0 | developer | `plugin/ktq/plugins/qwen4_ktq/rad_qsa_ktq.h:25` |
| `KTQ_FUSE_DFLASH_CONV` | KTQ architectures' DFlash2 drafter: `0` turns off the fused conv-delta ops (the unfused chain; A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_dflash2_ktq.h:1240` |
| `KTQI_MOE_BM128_MULT` | ktqi's routed-expert rows: use the 128-row int8 prefill tiles for down when K >= 1024 and the pass has at least N tokens per expert; `0` turns them off (benches) | 64 with the wide int8 tiles, else 0 | 0 to 1024 | developer | `plugin/ktq/plugins/ktqi/moe.c:74` |
| `RADIANCE_MUSE_FUSE_QK_KV` | Muse Glimmer KTQ (`museglimmer_ktq`, keptn42's radiance-ktq): `0` turns off the fused QK norm, RoPE and KV write (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:742` |
| `RADIANCE_MUSE_FUSE_ELEM` | Muse Glimmer KTQ: `0` turns off the fused sigmoid-multiply, post-norm add and sandwich norm (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:777` |
| `RADIANCE_MUSE_FUSE_AR_SW` | Muse Glimmer KTQ on two cards: `0` turns off the all-reduce fused with the post-norm add and sandwich norm (A/B tests) | on | 0, off or false | developer | `plugin/ktq/plugins/museglimmer_ktq/museglimmer_ktq.cpp:781` |
| `RADIANCE_NEMO_MXFP4_DECODE` | KTQ MoE block on NemoChonk MXFP4 experts: `0` turns off the direct-dot decode kernels when the kernel library declares them (A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:579` |
| `RADIANCE_NEMO_MXFP4_PF_FUSED_UP` | KTQ MoE block on NemoChonk MXFP4 experts: `0` turns off the fused prefill up projection (A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:583` |
| `RADIANCE_NEMO_MX_MAX_ACT` | KTQ MoE block on NemoChonk MXFP4 experts: the most routed rows (tokens x top-k) that use the direct-dot decode kernels | 128 | 1 to 320 | developer | `plugin/ktq/common/ktq_arch/rad_block_moe_q_ktq.h:587` |
| `KTQ_FUSE_MULTI_GEMM` | KTQ architectures: `0` turns off the multi-row rotated int8 GEMM (M up to 16; A/B tests) | on | 0 | developer | `plugin/ktq/common/ktq_arch/ktq_fuse.h:49` |
| `RADIANCE_HC_WRITE_READ` | Qwen4-35B-A3B: `0` keeps each hyper-connection write apart from the next connection's read; on, a decode step folds the write into the read (hc_write_read, upstream PR #844) | on | 0 \| 1 | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:374` |
| `RADIANCE_HY4_SHARE_CODES` | Hy4-flash: `0` quantises each linear's input itself instead of sharing a leader's codes | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:326` |
| `RADIANCE_HY4_FUSED_QUANT` | Hy4-flash: `0` keeps the producers and their rotated int8 quantisers apart | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:334` |
| `RADIANCE_HY4_CHAIN_Q8` | Hy4-flash: `0` keeps the 128-group int8 quantisers plain instead of chained | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:340` |
| `RADIANCE_HY4_FUSE_GATHER_Q8` | Hy4-flash: `0` keeps the MoE gather from writing latent_out's int8 codes | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:350` |
| `RADIANCE_HY4_FUSE_QPROJ` | Hy4-flash: `0` keeps q_nope and q_rope as two launches instead of one dual launch | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:370` |
| `RADIANCE_HY4_ROUTER_FUSE` | Hy4-flash: `0` keeps the router's selection and sort as two launches | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:379` |
| `RADIANCE_HY4_TAPS` | Hy4-flash: declares debug taps (`dbg.<key>.<layer>`) read back through `RADIANCE_DUMP_BUF` | off | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:603` |
| `RADIANCE_HY4_SHAPE_PROBE` | Hy4-flash: `0` declares no sizing pass for the arena's levels (an A/B switch) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:1771` |
| `RADIANCE_HY4_FUSE_JUNCTION_Q` | Hy4-flash: `0` keeps the junction from writing the attention input linears' int8 codes (G-3b) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash.cpp:898` |
| `RADIANCE_HY4_CACHE_ROW` | Hy4-flash: `0` keeps the latent cache row's norm, rotary and store as three launches | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_common.h:734` |
| `RADIANCE_HY4_EXPAND_GATE` | Hy4-flash: `0` keeps the attention expansion and its gate apart | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_attn.h:505` |
| `RADIANCE_HY4_ENGRAM_AHEAD` | Hy4-flash: the Engram read-ahead hashing of the first prefill pass: `0` none, other values at every placement; unset, only where a gather reads it | unset | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_engram.h:29` |
| `RADIANCE_HY4_TEST_RING` | Hy4-flash, a test only: the indexer ring larger or smaller by this many rows, to show the rollback gate's probes can fail. Never set in service | unset | whole number | developer | `arch/hyv4flash/hyv4flash_indexer.h:67` |
| `RADIANCE_HY4_DFLY_SABOTAGE` | Hy4-flash, a test only: corrupts DFly2's drafts (the output must not change) | off | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_dfly.h:385` |
| `RADIANCE_HY4_DFLY_TEST_BREAK` | Hy4-flash, a test only: breaks DFly2's store order (`store_late`, `nsel_keep`) to show the checks catch it | unset | comma-separated names | developer | `arch/hyv4flash/hyv4flash_dfly.h:387` |
| `RADIANCE_CAST_TRACE` | Trace CAST control-vector steering. | off | 0 \| 1 | developer | `core/cvec.cpp:2115` |
| `RADIANCE_QWEN35_MOE_CHAIN` | Opt in to the Qwen3.5 MoE AQL chain on a backend that supports it. | off | 1 | developer | `arch/qwen35_fp8/qwen35_fp8.cpp:2133` |
| `RADIANCE_HY4_FUSE_EXPAND_QUANT` | Hy4-flash: `0` keeps the expansion and o_proj's quantiser apart (G-3c) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_attn.h:575` |
| `RADIANCE_HY4_FUSE_SWIGLU` | Hy4-flash: `0` keeps the clamped SwiGLU and its int8 quantiser apart (G-3a) | on | 0 \| 1 | developer | `arch/hyv4flash/hyv4flash_moe.h:202` |
| `RADIANCE_HY4_ENGRAM_EPS` | Hy4-flash: the Engram norm's epsilon | f32 | f32 \| bf16 \| number | developer | `arch/hyv4flash/hyv4flash_engram.h:40` |
| `RADIANCE_MISTRAL3_ROPE_TEST` | mistral3, a test only: read a config.json source's rotary settings as Medium 3.5's (`medium`) or with its prefix (`medium_prefix`), to check the YaRN path on the 3B. Never set in service | unset | medium, medium_prefix | developer | `arch/mistral3/mistral3.cpp:647` |
| `RADIANCE_MISTRAL3_FOLD` | mistral3: `0` keeps each residual add apart from the RMSNorm after it (by default they are one launch, byte-identical) | on | 0, off | developer | `arch/mistral3/mistral3.cpp:614` |
| `RADIANCE_MISTRAL3_JUNCTION` | mistral3 at four cards on Windows: `0` keeps the all-reduce and the folded norm after it as two launches. By default they are one (the junction), which recovers a damaged push from the redundant copies rather than the acknowledged re-send and stops when all copies are bad | on | 0, off | developer | `arch/mistral3/mistral3.cpp:631` |
| `RADIANCE_MISTRAL3_JUNCTION_ROWS` | mistral3: the largest step (rows) the junction takes; larger steps use the standalone all-reduce | 4 | 1-64 | developer | `arch/mistral3/mistral3.cpp:636` |
| `RADIANCE_MISTRAL3_PREFETCH_MIB` | mistral3 at more than one card: read this many MiB of the next weight into cache beside each all-reduce. Off by default: on four R9700s it cost about 9 ms a token | 0 (off) | MiB | developer | `arch/mistral3/mistral3.cpp:828` |
| `RADIANCE_MISTRAL3_FMA` | Mistral 3 uses fused multiply-adds for its GGUF linears and head by default. The multi-row kernel saved about 6 ms per EAGLE step on Mistral Medium 3.5 at four cards in 0.4.1. `0` uses separate multiply and add | on | 0, off | developer | `arch/mistral3/mistral3.cpp:622` |
| `RADIANCE_MISTRAL3_EAGLE_FC_SHARD` | mistral3 with its EAGLE drafter at more than one card: `0` keeps the head's fc halves replicated on every card. By default each card computes its share of the outputs and one all-gather joins them (the same bits; about 1.2 ms off a 3-draft step) | on | 0, off | developer | `arch/mistral3/mistral3.cpp:444` |
| `RADIANCE_MISTRAL3_EAGLE_MM` | The Mistral EAGLE drafter reads Pixtral picture embeddings when the model runs with an encoder pass. `0` or `off` uses the `[IMG]` token embedding in the drafter at those positions | on | 0, off | developer | `arch/mistral3/mistral3.cpp:431` |
| `RADIANCE_HY4_DFLY` | Hy4-flash: `0` turns the file's DFly2 drafter off | on | 0 | developer | `arch/hyv4flash/hyv4flash_dfly.h:384` |
| `RADIANCE_HY4_DFLY_QTEMP` | Hy4-flash: the temperature of DFly2's draft distribution; outside the range the drafter is refused | built in | 0.05-20 | developer | `arch/hyv4flash/hyv4flash_dfly.h:391` |
| `RADIANCE_AQL_PROFILE` | turns on the AQL backend's command-processor profiler, as `--profile` does. No effect in the Windows build: the AQL backend that reads it is Linux's. | off | set (anything but `0`) | developer | `core/device/aql.cpp:1591` |
| `RADIANCE_DF2_REPL` | `0` turns off Qwen4's DFlash2 drafter replicating its layers at a world above one (small drafters only) | on | `0` | developer | `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:463` |
| `RADIANCE_DS41_CHAIN` | `1` chains DeepSeek V4.1's decode rows (the GGML-coded linears, the lm_head and the embedding) | off | `1` | developer | `libr4d/r4d_rows.cpp:7358` |
| `RADIANCE_DS41_EXPERT_RATES` | How DeepSeek V4.1's experts are numbered when a file stores them at several bit widths. Unset: chosen from the file. `1`: always deal each width evenly over the cards; a dealing that cannot be made is refused. `0`: keep the file's numbering, which a mixed file may then be refused for | unset | `0` \| `1` | developer | `arch/deepseek41/deepseek41.cpp:1165` |
| `RADIANCE_DS41_EXPERT_ORDER` | a file that states DeepSeek V4.1's expert order itself: 40 rows of 384 little-endian 32-bit numbers, one permutation a layer. Refused if it is anything else, or with `expert-split`. No effect with `RADIANCE_DS41_EXPERT_RATES=0` | none | a path | developer | `arch/deepseek41/deepseek41.cpp:1166` |
| `RADIANCE_DS41_DSPARK_CAND` | how many candidate tokens DeepSeek V4.1's DSpark drafter weighs at each position; even on several cards | the file's; 32 where the 1214 fast program runs | 1-32 | developer | `arch/deepseek41/deepseek41.cpp:2282` |
| `RADIANCE_DS41_COUPLE_QTEMP` | the temperature DeepSeek V4.1's DSpark drafts at with `draft-coupling: on`. It changes how many drafts are kept and which tokens a fixed seed gives, never the odds of the model's own answer. Upstream's default is 0.6 | 0.95 | 1e-6 to 1e6 | developer | `arch/deepseek41/deepseek41.cpp:2297` |
| `RADIANCE_DS41_ATTN_WIDE` | `1` runs DeepSeek V4.1's decode attention over an E4M3 latent (`kv-cache-dtype: fp8`) in 1024-thread tiled forms instead of the 512-thread ones, each falling back to its 512-thread twin on an LDS refusal; byte-identical (upstream PR #899) | off | `1` | developer | `libr4d/r4d_ds41_sparse.hip:2304` |
| `RADIANCE_DS41_PF_SMALL` | DeepSeek V4.1 prefill runs `mhc_mix`, the f32 `gemm_nt` and `rope_rows_roundtrip` as tiled kernels at 64 or more rows (byte-identical); `0` keeps the old kernels. Read on every launch | on | `0` | developer | `libr4d/r4d_ds41_elem.hip:50` |
| `RADIANCE_DS41_VISION_MIB` | host RAM for image reuse per engine. Glimmer uses Windows CNG or OpenSSL Crypto. DeepSeek V4.1 requires OpenSSL Crypto. Set 0 to disable | 256 on Windows or with OpenSSL Crypto | 0-1024 (MiB) | developer | `core/transport_scope.h:13` |
| `RADIANCE_ML5_MOE_ROWS` | the mesh plugin (NemoChonk Flash): the most token rows an expert step takes at a time; a value at or above the batch size changes nothing | the batch size | a positive integer | developer | `plugin/radiance-mesh/arch/mistrallarge5/mistrallarge5.cpp:684` |
| `RADIANCE_ML5_WRN_FUSE` | the mesh plugin (NemoChonk Flash): `0` runs the wide residual's write, reads and norms as separate operations instead of one | on | `0` | developer | `plugin/radiance-mesh/arch/mistrallarge5/mistrallarge5.cpp:1366` |
| `RADIANCE_R4D_CHAIN_SKIP` | rows kept plain (not chained) for one run, to measure a row's chained form against its plain one without a rebuild | unset | row names separated by `,` | developer | `libr4d/r4d_rows.cpp:7117` |
| `RADIANCE_HC_G` | `0` turns off the mHC fused kernel's eight-group form (n = 8 x the block) | on | `0` | developer | `libr4d/r4d_hc_bf16.hip:7865` |
| `RADIANCE_HC_BF16_G` | libr4d_qwen4 only (plugin/qwen4, RadianceQwen4): `0` turns off the fused hyper-connection read (Forms G/S/B3) on bf16 mixers, so bf16-mixer models take the unfused read as stock libr4d does. E4M3 mixers are not affected | on | `0` | developer | `plugin/qwen4/libr4d/r4d_hc_bf16.hip:7325` |
| `RADIANCE_HC_QUANT_E4M3` | `1` quantizes bf16 mHC mixing matrices to E4M3 at load, where the kernel declares E4M3 | off | `1` | developer | `core/build/rad_builder.cpp:217` |

### Kernel libraries and their selftests (developer only)

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `R4D_GEMMCFG` | libr4d prints each distinct GEMM tuning resolution once | off | not `0` | developer | `libr4d/r4d_gemm_args.h:174` |
| `R4D_F8_MWLOG` | libr4d prints each distinct FP8 GEMM shape once | off | not `0` | developer | `libr4d/r4d_gemm_i8a8.hip:2222` |
| `RADIANCE_GLM_MLA_WAVE` | plugin/glm (GLM-5.3-Flash): the wave form of `mla_attn` over an int8 latent cache even at sixteen heads, where the matrix form is the default | off | set (any value) | developer | `plugin/glm/glm_mla.hip:467` |
| `RAD_R4D_TRACE` | libr4d says where it refuses an op (file:line) | off | not `0` | developer | `libr4d/r4d_args.h:194` |
| `R4D_SELFTEST_ONE_CARD` | `r4d_selftest` runs every rank on one card | off | not `0` | developer | `libr4d/r4d_selftest.cpp:632` |
| `R4D_PERF_POINTS` | `r4d_selftest`: points an interactive tuning sweep walks | 64 | whole number | developer | `libr4d/r4d_selftest.cpp:913` |
| `R4D_PERF_ONLY` | `r4d_selftest`: time this row alone | unset | row name | developer | `libr4d/r4d_selftest.cpp:20585` |
| `R4D_PERF_ARM` | `r4d_selftest`: pin the row's tile arm | unset | whole number | developer | `libr4d/r4d_selftest.cpp:8265` |
| `R4D_PERF_RAND_SCRATCH` | `r4d_selftest`: fill scratch with random bytes | off | set | developer | `libr4d/r4d_selftest.cpp:20602` |
| `R4D_PERF_ROUTE_FILE` | `r4d_selftest`: draw experts by a measured routing histogram (one weight a line) | uniform | file | developer | `libr4d/r4d_selftest.cpp:9986` |
| `R4D_PERF_IQR_B` | `r4d_selftest`: time only this IQR batch | 0 (all) | whole number | developer | `libr4d/r4d_selftest.cpp:10055` |
| `R4D_PERF_IQR_PROJ` | `r4d_selftest`: time only this IQR projection | -1 (all) | whole number | developer | `libr4d/r4d_selftest.cpp:10056` |
| `R4D_PERF_IQR_PINS` | `r4d_selftest`: the IQR prefill maps timed in turn | `4,0` | comma-separated values | developer | `libr4d/r4d_selftest.cpp:10067` |
| `R4D_PERF_IQR_TPW` | `r4d_selftest`: the decode grid's weight tiles a narrow-K wave takes (r4d_moe_iqr_pin_tpw), timed in turn instead of the prefill maps, each output compared byte for byte with the first | unset (the maps) | comma-separated 0 (the rule), 1, 2, 4 | developer | `libr4d/r4d_selftest.cpp:10064` |
| `R4D_PERF_IQR_SHAPE` | `r4d_selftest`: `qwen4` times Qwen4-35B-A3B's expert shapes (gate_up 1024 x 2048 in two parts, down 2048 x 512) instead of Flash-Next's | Flash-Next's | `qwen4` | developer | `libr4d/r4d_selftest.cpp:10084` |
| `R4D_PERF_IQR_COLD` | `r4d_selftest`: flush the cache between IQR launches, so each reads its weights from VRAM as a decode step does | off | set | developer | `libr4d/r4d_selftest.cpp:10253` |
| `R4D_PERF_HC_ITERS` | `r4d_selftest`: time hc_read's rows too, over 16 copies of the mixers in turn (read cold), this many iterations, and print the times | 0 (not timed) | whole number | developer | `libr4d/r4d_selftest.cpp:25105` |
| `R4D_PERF_IQR_ALIAS` | `r4d_selftest`: every IQR expert the same bytes (launch cost without weight traffic) | off | set | developer | `libr4d/r4d_selftest.cpp:10145` |
| `R4D_PERF_IQR_GAP_MS` | `r4d_selftest`: a pause between IQR launches, in ms | unset (back to back) | whole number | developer | `libr4d/r4d_selftest.cpp:10234` |
| `R4D_PERF_MOE_ONLY` | `r4d_selftest`: only the MoE rows of this name | unset | row name | developer | `libr4d/r4d_selftest.cpp:21609` |
| `R4D_PERF_MOE_MT` | `r4d_selftest`: the MoE down tile's M tiles a block | `2` | comma-separated 2, 4 | developer | `libr4d/r4d_selftest.cpp:21616` |
| `R4D_PERF_MOE_ALIAS` | `r4d_selftest`: `1` every expert the first one's bytes, `0` each its own | unset | `0` \| `1` | developer | `libr4d/r4d_selftest.cpp:21703` |
| `R4D_USEL_KIND` | `r4d_selftest --perfusel`: `2` rows of unrelated sequences | unset | `2` | developer | `libr4d/r4d_selftest.cpp:5713` |
| `R4D_USEL_SEL` | `r4d_selftest --perfusel`: a selection table file (with `R4D_USEL_SEQU`) | unset | file | developer | `libr4d/r4d_selftest.cpp:5689` |
| `R4D_USEL_SEQU` | `r4d_selftest --perfusel`: the sequence file that goes with `R4D_USEL_SEL` | unset | file | developer | `libr4d/r4d_selftest.cpp:5690` |
| `R4D_WFAULT_KEEP` | `r4d_selftest`: `1` keeps the four-rank fault record between launches | off | `1` | developer | `libr4d/r4d_selftest.cpp:40546` |
| `R4D_ATTN_GQ_CHAIN` | `1` runs the gated split-KV merge in its chained form (r4d_attn_paged_gqa8.hip). No effect in the Windows build, whose backend never chains launches. | off | `1` | developer | `libr4d/r4d_rows.cpp:7098` |
| `BRL_SELFTEST_CRASH_PROBE` | `r4d_selftest` on Windows, `--case` children only: `1` prints how far the main thread got and, on the first access violation in any thread, runs `brl-stacks` on the process so the log holds every thread's stack | off | `1` | developer | `libr4d/r4d_selftest.cpp:52338` |
| `HALO_GEMMCFG` | prints each distinct GEMM tuning resolution once. No effect in the Windows build: the libhalo library is built for other GPUs only (gfx11), not the R9700's gfx12. | off | not `0` | developer | `libhalo/halo_gemm_args.h:192` |
| `RAD_HALO_TRACE` | says where the library refuses an op. No effect in the Windows build: the libhalo/libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | off | not `0` | developer | `libhalo/halo_args.h:194` |
| `RAD_R3D_TRACE` | says where libr3d refuses an op. No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | off | not `0` | developer | `libr3d/r3d_args.h:203` |
| `RAD_R3D_DEV` | with `RAD_R3D_TRACE`: device prints, N of them. No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | the library's | whole number; 0 none | developer | `libr3d/r3d_attn_paged_h128.hip:1316` |
| `R3D_SELFTEST_ONE_CARD` | `r3d_selftest`: both ranks of the two-rank all-reduce on card 0. No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | off | `1` | developer | `libr3d/r3d_selftest.cpp:16693` |
| `R3DH_GEMMCFG` | prints each distinct GEMM tuning resolution once. No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | off | `1` | developer | `libr3d/r3dh_gemm_args.h:186` |
| `R3DH_VOCAB_GEMV` | `0` turns the vocabulary GEMV off (A/B). No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | on | `0` | developer | `libr3d/r3dh_logits_vocab.hip:583` |
| `R3D_MOE_GEMV_P2` | `0` sends the stacked gate and up back to the WMMA arm (A/B). No effect in the Windows build: the libr3d library is built for other GPUs only (gfx11), not the R9700's gfx12. | on | `0` | developer | `libr3d/r3dh_moe_gemv.hip:277` |
| `TMPDIR` | `avx_check` (libavx's checker) writes its gather case here | `/tmp` | folder | developer | `libavx/avx_check.cpp:827` |
| `RADIANCE_R3D_MXFP4_M16_LEGACY` | `1` keeps libr3d's MXFP4 x A8 GEMM in its one-row-a-lane form instead of the weight-stationary row, for A/B | off | `1` | developer | `libr3d/r3d_gemm_mxfp4a8.hip:613` |

### Building (`win\env.ps1` sets these)

`win\env.ps1` sets them from `.toolchain\toolchain.json`, which `win\setup.ps1` writes. Don't set them by hand.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_GPU_TARGETS` | the GPU targets a HIP build compiles for (`RAD_GPU_TARGETS`), a semicolon list | the manifest's (`gfx1201;gfx1200`), or `win\build.ps1 -GpuTargets` | gfx names | build | `win/build.ps1:57` |
| `BRILLIANCE_FFMPEG_ROOT` | the FFmpeg build the configure links | the manifest's (`.toolchain\ffmpeg`) | folder | build | `win/cmake/RadWindows.cmake:247` |
| `BRILLIANCE_LIBOMP_DIR` | the folder holding `lib\libomp.lib` and `bin\libomp.dll` | the manifest's | folder | build | `win/cmake/RadWindowsPlugin.cmake:78` |
| `BRILLIANCE_VCVARS_DONE` | marks a shell where the pinned MSVC toolset's vcvars already ran | unset | the toolset version | build | `win/env.ps1:30` |
| `HIP_PATH` | the HIP SDK; `env.ps1` sets it per shell, and `setup.ps1` warns about a machine-wide one | set by `env.ps1` | folder | build | `win/setup.ps1:205` |
| `VCToolsInstallDir` | the MSVC toolset (from vcvars) | set by vcvars | folder | build | `win/env.ps1:37` |
| `VCToolsVersion` | the MSVC toolset version (from vcvars) | set by vcvars | version | build | `win/env.ps1:37` |
| `VCToolsRedistDir` | where `package.ps1` takes the VC++ runtime DLLs (from vcvars) | set by vcvars | folder | build | `win/package.ps1:221` |
| `VCINSTALLDIR` | Visual Studio's VC folder, where the plugin build looks for libomp (from vcvars) | set by vcvars | folder | build | `win/cmake/RadWindowsPlugin.cmake:80` |
| `VSINSTALLDIR` | Visual Studio's folder (from vcvars) | set by vcvars | folder | build | `win/cmake/RadWindowsPlugin.cmake:80` |
| `WindowsSDKVersion` | the Windows SDK version (from vcvars) | set by vcvars | version | build | `win/env.ps1:65` |
| `ProgramW6432` | the 64-bit Program Files folder: the default install prefix (`Program Files\Brilliance`) | set by Windows | folder | system | `win/cmake/RadWindows.cmake:79` |
| `ProgramFiles` | Program Files; `serve.ps1 -Install` names it when it refuses a program folder others can change, and `build.ps1` finds tools there | set by Windows | folder | system | `win/serve.ps1:2459` |
| `SEE_MASK_NOZONECHECKS` | set to 1 by `serve.ps1`, `stop-server.ps1` and `-Setup` only around their shell start of `radiance.exe`, so a package unzipped from a downloaded ZIP raises no hidden "Open File - Security Warning" (issue #22); the caller's value is put back | unset | 1 | internal | `win/serve.ps1:1224` |
| `PATH` | the search path; `env.ps1` and `build.ps1` put the toolchain first, `serve.ps1` the HIP runtime | set by Windows | folders | system | `win/serve.ps1:803` |
| `COMPUTERNAME` | recorded in the toolchain manifest by `setup.ps1` | set by Windows | name | system | `win/setup.ps1:390` |
| `USERPROFILE` | the user's home folder; `validate-rdna4.ps1` replaces it with `<home>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:133` |
| `APPDATA` | the roaming data folder; `validate-rdna4.ps1` replaces it with `<appdata>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:132` |
| `OneDrive` | the OneDrive folder, when set; `validate-rdna4.ps1` replaces it with `<onedrive>` in its report | set by Windows | folder | system | `win/rdna4/validate-rdna4.ps1:133` |
| `USERNAME` | the signed-in user; `validate-rdna4.ps1` replaces it with `<user>` in its report | set by Windows | name | system | `win/rdna4/validate-rdna4.ps1:149` |
| `USERDOMAIN` | the user's domain or computer; `validate-rdna4.ps1` replaces it with `<domain>` in its report | set by Windows | name | system | `win/rdna4/validate-rdna4.ps1:151` |

### rad-export

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `RADIANCE_IMAGE` | the Radiance container image `rad-export` runs `rad-convert` in under Docker, when `--image` is not given | the config file's, else the built-in image | image name | developer | `tools/rad-export:78` |
| `UNSLOTH_POST_EXPORT` | set by Unsloth's export hook: `rad-export` then prints `UNSLOTH_HOOK_OUTPUT=<out>` | unset | set | internal | `tools/rad-export:721` |

### Tests (developer only)

Brilliance's own test switches. Upstream's unit-test harness reads dozens more (`RAD_TEST_*` and the like); they configure its tests, not the product, and are documented beside the tests.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `BRILLIANCE_DS41_HIP_ROWS` | `deepseek41_hip_test`: set when the single-card DeepSeek fixture is leased to the run; unset, the case is skipped | unset (skipped) | set | developer | `tests/deepseek41_hip_test.cpp:147` |

### Windows and internal

Set by Windows or by the scripts themselves. Never set these.

<!-- settings: env -->

| Variable | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `SystemRoot` | the Windows folder; the scripts run `System32` tools from it (sc.exe, icacls, curl, cmd) | set by Windows | folder | system | `win/serve.ps1:474` |
| `ProgramData` | `serve.ps1 -Install` keeps a service's YAML, logs and key files under `%ProgramData%\Brilliance` | set by Windows | folder | system | `win/serve.ps1:477` |
| `TEMP` | `reload-server.ps1` recognises an older `serve.ps1`'s temporary profile copy here | set by Windows | folder | system | `win/tools/reload-server.ps1:36` |
| `BRILLIANCE_SERVE_TEST_DEVICES` | tests only: replaces `serve.ps1`'s card probe with a fixed table, so the tests touch no card | unset | `INDEX:BUS:INTEGRATED,...` \| `none` | developer | `win/serve.ps1:1170` |
| `BRILLIANCE_SERVE_TEST_INTERACTIVE` | tests only: `1` makes `serve.ps1`'s drafter check, `-Setup` and the first-run line ask even without a console, reading the answers from the redirected input (and `-Setup` never sets the account's variables) | unset | `1` | developer | `win/serve.ps1:1826` |
| `BRILLIANCE_SERVE_TEST_NO_START` | tests only: `1` makes a start decide everything (the cards, the drafter answers, the variables), print it as `-WhatIf` does and start nothing | unset | `1` | developer | `win/serve.ps1:2307` |
| `BRILLIANCE_SUPPORT_ENDPOINT` | test and maintainer override for the private support service base URL. The reserved production URL is `https://brilliance.azhang.me/api/support/v1/`. | unset (private upload dormant in 0.4.2) | HTTPS base URL or HTTP loopback URL | developer | `win/tools/support-report.ps1:520` |
| `BRILLIANCE_UPDATE_API` | tests only: the release list `serve.ps1 -Update` and the notice read in place of GitHub's API (a `file:` URI works); ignored in an elevated process | unset (`api.github.com`) | URL | developer | `win/libexec/update.ps1:292` |
| `BRILLIANCE_UPDATE_TEST_PROCS` | tests only: stands in for the running processes `-Update` checks (`none`, or `pid\|path;...`, `?` for a path that cannot be read); ignored in an elevated process | unset | list | developer | `win/libexec/update.ps1:597` |
| `BRILLIANCE_SERVE_TEST_HIP_PROBE` | tests only: a program `serve.ps1` runs in place of `radiance --list-cards` (its card probe), with the same arguments, so a test can stand in a probe that answers or stalls without loading the HIP runtime | unset | path | developer | `win/serve.ps1:1191` |

## Tools

### `radiance.exe`

radiance takes its settings from a YAML file. Any other flag is refused, and the refusal prints the same settings written as YAML. As a Windows service it is started by `serve.ps1 -Install`.

<!-- settings: radiance -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `--config` | the YAML file naming every model the process serves | required | path | user | `core/main.cpp:159` |
| `--check` | read and validate the file, print what it configures, serve nothing | off | flag | user | `core/main.cpp:155` |
| `--help`, `-h` | print the YAML key reference and exit |  | flag | user | `core/main.cpp:141` |
| `--plan-only` | accepted only to explain itself: with `--config`, radiance exits 2 and says to set `plan-only: true` in a copy of the model's YAML instead (see PREVIEW.md, DeepSeek two-card) | off | flag | user | `core/main.cpp:156` |
| `--machine-report` | print the process-per-card advisor's machine report and exit: RAM, the cards (DXGI, no GPU touched), each card's shared-memory budget, what one process may pin by card count, the job's room, and one process or one a card | off | flag | user | `core/main.cpp:138` |
| `--ppc-advise` | `--ppc-advise DIR --config FILE`: the process-per-card advisor's profile half. Reads the `--plan-only` figures in DIR (`plan-one.rank*.json`, `plan-ppc.rank*.json`, from `BRILLIANCE_PLAN_FIGURES`), the machine (DXGI, no GPU) and the profile, and prints one process against one process a card and a recommendation (`serve.ps1 -Advise` runs it) |  | folder | user | `core/main.cpp:139` |
| `--ppc-probe` | the process-per-card supervisor's device probe child: print the usable cards as one `ppc-probe ...` line and exit. Not for operators |  | flag | developer | `core/main.cpp:137` |
| `--ppc-plan` | `--ppc-plan --config FILE`: the child in which `process-per-card: auto` plans the file's models in one process, with no weight loaded. Not for operators |  | flag | developer | `core/main.cpp:157` |
| `--ppc-rank` | a process-per-card job's rank process: the supervisor starts each rank with `--ppc-rank r`; rank 0 serves, a follower runs the leader's steps. Not for operators |  | rank number | developer | `core/main.cpp:145` |
| `--json` | with `--machine-report` or `--ppc-advise`: the report as one JSON object | off | flag | user | `core/main.cpp:140` |
| `--service` | run as the Windows service of this name (written by `serve.ps1 -Install`) |  | service name, no `/` or `\` | operator | `win/os/service_win32.cpp:48` |
| `--log` | with `--service`: the log file | beside the YAML | path | operator | `win/os/service_win32.cpp:80` |
| `--env-from-file` | with `--service`: set variable VAR to the one line in FILE before the YAML is read (a key kept out of the registry). Repeatable. | none | `VAR=FILE` | operator | `win/os/service_win32.cpp:82` |
| `--stop-timeout` | with `--service`: seconds a stop's drain may take before it is reported | 180 | 1-86400 | operator | `win/os/service_win32.cpp:91` |
| `--send-ctrl-break` | `radiance --send-ctrl-break PID`: send Ctrl-Break (only that; never a kill) to the console of process PID, which a server takes as SIGTERM and drains; what `tools\stop-server.ps1` runs. Exit 0 sent, 2 that console could not be attached, 4 not sent, 5 this process could not shield itself, 1 not one process id. The command line's first word |  | process id | operator | `core/main.cpp:799` |
| `--list-cards` | `radiance --list-cards [--out FILE [--for-pid PID]]`: the HIP runtime's devices with their PCI addresses and integrated flag (`count N`, then `device D <PCI address> <0/1>` a line; no queue, memory or kernel on any card), what `serve.ps1 -Bus` reads. The command line's first word |  | flag | operator | `core/main.cpp:800` |
| `--out` | with `--list-cards`: write the answer to FILE (through FILE.part) instead of stdout |  | path | internal | `win/device/list_cards.cpp:65` |
| `--for-pid` | with `--list-cards --out`: an answer that comes after process PID has gone is deleted, not written |  | process id | internal | `win/device/list_cards.cpp:67` |
| `--service-config` | `radiance --service-config NAME SETTING VALUE...`: one of the service settings sc.exe cannot make, on an installed service (what `serve.ps1 -Install` runs; an elevated shell). Exit 0 made, 1 the SCM refused it (the error printed), 2 a command line it does not take. The command line's first word |  | service name | operator | `core/main.cpp:801` |
| `--failure-actions` | with `--service-config`: `RESET_SECONDS ACTIONS`, the recovery actions in failure order, ACTIONS a comma-separated list of `restart/MS` and `none/MS` (end with `none/0`: the SCM repeats the last action) |  | seconds, actions | operator | `win/os/service_win32.cpp:145` |
| `--failure-actions-flag` | with `--service-config`: `1` counts a non-zero exit nobody asked for as a failure (FAILURE_ACTIONS_ON_NONCRASH_FAILURES), `0` only a crash |  | 0, 1 | operator | `win/os/service_win32.cpp:177` |
| `--preshutdown-ms` | with `--service-config`: how long the SCM waits at shutdown (PRESHUTDOWN) for the drain |  | milliseconds | operator | `win/os/service_win32.cpp:184` |

### `rad-convert.exe`: checkpoint in, `.rad` out

`rad-convert [options] <input> -o <model.rad>`. On Windows it runs on the host only: it uses no GPU.

<!-- settings: rad-convert -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-o`, `--out` | the container to write | required | path | user | `tools/rad_convert.cpp:540` |
| `--recipe` | the quantisation recipe file: one rule a line, `PATTERN QUANTISER key=value ...`; `$NAME` in a value is the environment's | none (the checkpoint's encodings) | file | user | `tools/rad_convert.cpp:541` |
| `--quant` | a rule `PATTERN=QUANTISER:key=value,...`, ahead of the recipe's. Repeatable. | none | rule | user | `tools/rad_convert.cpp:542` |
| `--list-quantizers` | list every quantiser and its options, then exit |  | flag | user | `tools/rad_convert.cpp:544` |
| `--arch` | override the architecture id from the checkpoint | the checkpoint's | id | developer | `tools/rad_convert.cpp:545` |
| `--home` | the plugin home (as `RADIANCE_HOME`) | `RADIANCE_HOME`, else beside the executable | folder | developer | `tools/rad_convert.cpp:546` |
| `--kernels` | the kernel libraries to load, first wins | `RADIANCE_KERNELS`, else every library found | `A:B` list | developer | `tools/rad_convert.cpp:547` |
| `--tokenizer` | a tokenizer.json whose declared chain is baked in | the checkpoint's | file | user | `tools/rad_convert.cpp:548` |
| `--tokenizer2` | a second tokenizer.json, the container's second vocabulary (a generator with two) | none | file | user | `tools/rad_convert.cpp:549` |
| `--allow-unset-special-ids` | write the container even when `--tokenizer`'s tokenizer_config.json is missing or its eos_token does not resolve (by default rad-convert refuses) | off | flag | developer | `tools/rad_convert.cpp:550` |
| `--add` | one more .safetensors file merged in, names kept. Repeatable. | none | file | user | `tools/rad_convert.cpp:551` |
| `--config` | read config.json, generation_config.json and tokenizer.json from this folder | the checkpoint's own | folder | user | `tools/rad_convert.cpp:552` |
| `--imatrix` | a llama.cpp imatrix: expert popularity, column importances, error weighting | none | file | user | `tools/rad_convert.cpp:553` |
| `--chat-template` | a Jinja chat template baked in, over the checkpoint's | the checkpoint's | file | user | `tools/rad_convert.cpp:554` |
| `--set` | a metadata key `K=V`, seen by declare and written into the container. Repeatable. | none | `K=V` | user | `tools/rad_convert.cpp:555` |
| `--max-tok` | the max_tok declare runs at | 8192, or a generator's largest pass | whole number | developer | `tools/rad_convert.cpp:564` |
| `--max-ctx` | the context bound declare runs at | the checkpoint's training context | whole number | developer | `tools/rad_convert.cpp:568` |
| `--draft-model` | a drafter that ships as its own repository (DFlash2), merged under `draft.` | none | folder | user | `tools/rad_convert.cpp:572` |
| `--kv-cache-dtype` | the cache width declare runs at (picks the kernels it checks; the container is the same) | the first of bf16, i8 that resolves | `bf16` \| `i8` | developer | `tools/rad_convert.cpp:645` |
| `--max-spec` | the max_spec declare runs at; 0 leaves a draft head out. Pass 2 for NemoChonk Nano's MTP head | 4, or the drafter's block; 0 for `mistrallarge5`, with a warning | whole number | developer | `tools/rad_convert.cpp:570` |
| `--reuse` | a container converted earlier from the same checkpoint; matching weights are copied. Repeatable. | none | file | user | `tools/rad_convert.cpp:608` |
| `--reuse-only` | with `--reuse` (not `--in-place`): refuse any selected weight that has no matching source, so the run only assembles | off | flag | user | `tools/rad_convert.cpp:613` |
| `--cpu` | force every quantiser's host path, even with `--gpus` (on Windows the conversion is host-only anyway) | off | flag | user | `tools/rad_convert.cpp:630` |
| `--large-f32-bytes` | a weight of N f32 bytes or more is quantised across every thread, a smaller one on one thread | 33554432 (32 MiB) | bytes | developer | `tools/rad_convert.cpp:631` |
| `--sources` | write one JSON line a planned weight: its logical shape, the encoding planned, how it is stored, and the checkpoint tensors its pieces and scales read | none | path | developer | `tools/rad_convert.cpp:594` |
| `--dump-f32` | SPEC:OUT -- the f32 rows a quantiser is handed for each `NAME ROW0 NROWS` line of SPEC, appended to OUT as raw little-endian | none | SPEC:OUT | developer | `tools/rad_convert.cpp:595` |
| `--no-error` | skip the error report: no quantised weight is decoded back to measure it (the container's bytes are unchanged) | off | flag | user | `tools/rad_convert.cpp:607` |
| `--resume` | continue a killed write from its journal (`<out>.journal`): finished large weights are kept, unfinished ones re-quantised | on when the journal is there | flag | user | `tools/rad_convert.cpp:591` |
| `--no-resume` | ignore a journal and truncate the output, a fresh write | off | flag | user | `tools/rad_convert.cpp:592` |
| `--checkpoint-at` | keep the files after N large weights (a test of `--resume`) | off | whole number | developer | `tools/rad_convert.cpp:593` |
| `--replace-draft` | replace the draft weights when creating a new container | none | base container | user | `tools/rad_convert.cpp:581` |
| `--max-seqs` | maximum number of sequences for conversion planning | model default | integer | user | `tools/rad_convert.cpp:569` |
| `--add-vision` | add a Gemma 4 MoE vision tower to a text-only container (input: the vision safetensors) | none | base `.rad` | user | `tools/rad_convert.cpp:573` |
| `--changed` | with `--reuse`: checkpoint tensors (one a line) that differ; weights reading them are converted | none | file | user | `tools/rad_convert.cpp:614` |
| `--lora` | a PEFT adapter merged into the weights before conversion. Repeatable. | none | file or folder | user | `tools/rad_convert.cpp:615` |
| `--lora-strength` | the strength of every `--lora` | 1 | number | user | `tools/rad_convert.cpp:616` |
| `--lora-map` | with `--lora`: a JSON map of the adapter's module names onto this checkpoint's | none | file | user | `tools/rad_convert.cpp:626` |
| `--in-place` | with `--reuse`: extend that container instead of writing a new one (`<file>.pre-append` keeps the old header) | off | flag | user | `tools/rad_convert.cpp:627` |
| `--replace` | with `--in-place`: write a weight the glob matches again. Repeatable. | none | glob | user | `tools/rad_convert.cpp:629` |
| `--defer` | leave weights the glob matches out, for a later `--in-place` run. Repeatable. | none | glob | user | `tools/rad_convert.cpp:628` |
| `--gpus` | **Refused on Windows:** rad-convert uses no GPU here. |  |  | user | `tools/rad_convert.cpp:633` |
| `--gpu-workers` | with `--gpus`: OpenMP workers kept for small trellis GPTQ jobs. **Refused on Windows,** as `--gpus` is. |  | whole number | user | `tools/rad_convert.cpp:644` |
| `--plan-only` | plan every weight's encoding, print it, write nothing | off | flag | user | `tools/rad_convert.cpp:589` |
| `--skeleton` | write the container's structure with every weight's planes left as holes (no checkpoint data read); on Linux a sparse file, on Windows a full-length one | off | flag | user | `tools/rad_convert.cpp:590` |
| `--expert-stats` | Read the recorded per-expert decode counts for `rank:` rules in a conversion recipe. | none | JSON file | operator | `tools/rad_convert.cpp:543` |
| `--report` | the worst N quantisation errors to print | 20 | whole number | user | `tools/rad_convert.cpp:606` |
| `-v`, `--verbose` | debug logging | off | flag | user | `tools/rad_convert.cpp:655` |
| `-h`, `--help` | the usage text |  | flag | user | `tools/rad_convert.cpp:539` |

### `rad-export`: a fine-tune's output to a `.rad`

`bin\rad-export.cmd` runs it with the machine's Python. Reads `RADIANCE_IMAGE` and `UNSLOTH_POST_EXPORT`.

<!-- settings: rad-export -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-o`, `--out` | the .rad to write | required | path | user | `tools/rad-export:642` |
| `--recipe` | the recipe: a name, a file, or auto | auto | name \| file \| `auto` | user | `tools/rad-export:643` |
| `--base` | the base checkpoint for a LoRA adapter | the adapter's `base_model_name_or_path` | folder | user | `tools/rad-export:644` |
| `--draft` | the drafter folder or Hub id, when the recipe merges one | the config's, else the recipe's | folder or id | user | `tools/rad-export:645` |
| `--set` | an extra rad-convert `--set K=V`, after the recipe's. Repeatable. | none | `K=V` | user | `tools/rad-export:646` |
| `--image` | the Radiance image for Docker | `RADIANCE_IMAGE`, the config's, the built-in | image | developer | `tools/rad-export:647` |
| `--rad-convert` | use this rad-convert binary instead of Docker | the installed one | path | user | `tools/rad-export:648` |
| `--recipes-dir` | the recipes folder | the installed (`share\radiance\recipes`) or the image's | folder | developer | `tools/rad-export:649` |
| `--memory` | Docker's memory limit for the convert | Docker's | e.g. `24g` | developer | `tools/rad-export:650` |
| `--config` | rad-export's config file | `~/.config/rad-export/config.json` | file | user | `tools/rad-export:651` |
| `--list-recipes` | list the recipes and exit | off | flag | user | `tools/rad-export:652` |
| `--json` | with `--list-recipes`: as JSON | off | flag | user | `tools/rad-export:653` |
| `--keep-merged` | keep the merged checkpoint of a LoRA adapter beside the output | off | flag | user | `tools/rad-export:654` |
| `--dry-run` | resolve everything, print the rad-convert command, convert nothing | off | flag | user | `tools/rad-export:655` |

### `tekken-to-hf.cmd`: a Mistral `tekken.json` to `tokenizer.json`

`bin\tekken-to-hf.cmd TEKKEN_JSON OUT_DIR [--chat-template FILE]` writes the `tokenizer.json` and
`tokenizer_config.json` that `rad-convert --tokenizer` reads, for a Mistral release that ships only
`tekken.json` (NemoChonk Nano). It runs `libexec\brilliance\tekken_to_hf.py` with the package's
Python (`runtime\python`), else the py launcher or `python` on PATH. `--chat-template` embeds a Jinja
file in `tokenizer_config.json`. The Nano steps are in `docs\NEMOCHONK.md`, under "Converting a Nano release yourself".

### `brl-stacks.exe`

`bin\brl-stacks.exe <pid>` prints every thread's stack of a running process, for a server that stopped
making progress (`tools\STACKS.md` in the package;
[in the source](https://github.com/adamczhang/Brilliance/blob/main/win/tools/stacks/README.md)). It takes the process id and nothing else.

## Building from source

For a source checkout. Each is CPU-heavy except `setup.ps1 -CheckOnly`; run one at a time.

### `win\setup.ps1`: install the pinned build toolchain (source checkout)

Checks the machine and installs the build toolchain into `.toolchain\`, each archive SHA-256 checked. Safe to re-run.

<!-- settings: ps:setup.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-CheckOnly` | report only: download, install and change nothing | off | switch | developer | `win/setup.ps1:48` |
| `-Force` | re-extract and recreate everything under `.toolchain\` (matching downloads are kept) | off | switch | developer | `win/setup.ps1:49` |
| `-GpuTarget` | Install one pinned ROCm device wheel per selected target. Use `gfx1201` (R9700 or RX 9070), `gfx1200` (RX 9060) or both for RDNA4. Use `gfx1100` alone in a separate checkout for an experimental RX 7900 source build. Setup records `gpu_targets` and keeps the selection on a subsequent run. The ZIP requires both RDNA4 targets. | the previous targets or `gfx1201,gfx1200` on a fresh setup | `gfx1201`, `gfx1200`, `gfx1201,gfx1200` or `gfx1100` | developer | `win/setup.ps1:50` |

### `win\build.ps1`: configure and build (source checkout)

Makes the shell a build shell (`win\env.ps1`), configures `build-win\<flavor>` and builds it. A build is CPU-heavy: run one at a time.

<!-- settings: ps:build.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-Flavor` | `host` (no GPU: the host backend, tools and host tests) or `hip` (the GPU build) | host | `host` \| `hip` | developer | `win/build.ps1:37` |
| `-Test` | run ctest afterwards | off | switch | developer | `win/build.ps1:38` |
| `-Jobs` | parallel jobs for the build and the tests | the logical processor count | whole number | developer | `win/build.ps1:39` |
| `-Reconfigure` | delete the CMake cache first | off | switch | developer | `win/build.ps1:40` |
| `-Target` | build only these targets | all | target names | developer | `win/build.ps1:41` |
| `-KeepGoing` | keep building past failures (`ninja -k 0`) | off | switch | developer | `win/build.ps1:42` |
| `-GpuTargets` | `hip` only: build device code for these targets instead of the toolchain's, for example `gfx1201` for a one-chip RDNA4 build or `gfx1100` for an RX 7900 build. `win\package.ps1` refuses such a tree | the toolchain's targets | gfx names, comma or semicolon separated | developer | `win/build.ps1:43` |

### `win\package.ps1`: zip a built tree (source checkout)

Builds the desktop host from the checkout and packages the engine built in the supplied tree. Refuses a tree whose binaries report another commit, a missing DLL, unpinned FFmpeg, or an audit error. The GPU tree must be built for exactly `gfx1201` and `gfx1200`, as the toolchain is set up (one package for both chips; `MANIFEST.json` lists them as `toolchain.gpu_targets`); a one-chip tree, or one whose targets differ from the toolchain's, is refused. The GPU package carries the RDNA4 validation kit (RX 9060 and RX 9070 series): `docs\VALIDATE-RDNA4.md`, `tools\validate-rdna4.ps1`, their 0.4.5 names `docs\VALIDATE-GFX1200.md` and `tools\validate-gfx1200.ps1`, and `bin\device_test.exe`.

<!-- settings: ps:package.ps1 -->

| Setting | Meaning | Default | Values | Who | Read at |
|---|---|---|---|---|---|
| `-RuntimeBuildDir` | Build directory for the required CPU-only Brilliance Runtime supervisor | `build-win\brt-package-host` | folder | developer | `win/package.ps1:91` |
| `-BuildDir` | the built tree | `build-win\hip` | folder | developer | `win/package.ps1:90` |
| `-Out` | where the zip goes | `dist\` | folder | developer | `win/package.ps1:92` |
| `-WebView2Sdk` | extracted WebView2 SDK used for the desktop host and loader | `.toolchain/webview2` | folder | developer | `win/package.ps1:93` |
| `-GooseAcp` | pinned Windows x64 Goose ACP executable | `.toolchain/goose/goose-acp.exe` | path | developer | `win/package.ps1:94` |
| `-GooseLicense` | the pinned Goose ACP license text | `LICENSE.txt` beside Goose ACP | path | developer | `win/package.ps1:95` |
| `-BetterBenchDir` | local checkout with the pinned BetterBench source and its NumPy install | `BetterBench` beside the Brilliance checkout | folder | developer | `win/package.ps1:96` |
| `-ZipCompression` | ZIP compression for local package checks. Fast uses deflate level 1. Store leaves files uncompressed. | `Default` (Windows tar default) | `Default`, `Fast`, `Store` | developer | `win/package.ps1:97` |

## Keeping this page right

`python -I win/tools/docs_check.py` reads the code for every setting and compares it with the tables
here: a setting read in code and missing here, or listed here and no longer read, is an error, and so is
a **Read at** file that does not name the setting. A **Read at** line that has moved is a warning;
`python -I win/tools/docs_check.py --fix-reference-lines` rewrites those lines. Each table follows a
`<!-- settings: KIND -->` line that tells the check what it lists (`env`, `yaml`, `radiance`,
`rad-convert`, `rad-export`, `profile-comment`, or `ps:<script>` for a script's parameters), and the
first cell names the setting in backticks. When you add a setting, add its row in the right table.
