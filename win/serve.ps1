#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: start radiance on a named profile, choosing the cards by PCI bus and the listening
  address and key policy from the command line -- in this console, in one of its own, or as a
  Windows service.

.DESCRIPTION
    .\serve.ps1 -ListProfiles qwen                      search installed profiles without starting a server
    .\serve.ps1 -ProfileInfo qwen4-35b-1card-16g-brad  show the current name, file and configured policies
    .\serve.ps1 qwen27-preview                          the profile's listener; every discrete card
    .\serve.ps1 qwen27-preview -Bus 3                   the card on PCI bus 3 (decimal, or 0x03)
    .\serve.ps1 qwen27-preview -Listen 0.0.0.0 -ApiKey off     the local network, no key
    .\serve.ps1 qwen27-preview -ApiKey env:RADIANCE_API_KEY    a key read from that variable
    .\serve.ps1 qwen27-preview -Check                   validate the YAML and show the resolved listener
    .\serve.ps1 ernie55-4card-ppc -Advise              one process or one a card: plan it both ways, print
    .\serve.ps1 qwen27-preview -Env GPU_X=1,HIP_Y=2     also set these for the server (ENVIRONMENT below)
    .\serve.ps1 qwen27-preview -WhatIf                  print what a start would set and run; start nothing
    .\serve.ps1 qwen27-preview -Background -Log srv.log start it in a console of its own (Ctrl-Break
                                                        stops it: tools\stop-server.ps1 -ProcessId N)
    .\serve.ps1 minicpm5-2b-1card -Cpu                  on the CPU: no GPU touched, the host kernels
    .\serve.ps1 qwen4-35b-1card-df2 -Plugin radiance    native kernels without optional model overlays
    .\serve.ps1 hy41-ktq-2card -Plugin ktq             require KTQ for the model
    .\serve.ps1 minicpm5-2b-1card -Fetch -Bus 3         fetch the profile's model if it is not whole, serve it
    .\serve.ps1 qwen27-preview -Model D:\m\q.rad -Bus 3 serve this file in place of the profile's model:
    .\serve.ps1 -Model D:\m\Qwen2.5-0.5B-Instruct       serve a local native checkpoint on one card
    .\serve.ps1 mistral-medium-35-4card-eagle -NoPrompt   a missing drafter: warn, serve without it
    .\serve.ps1 mistral-medium-35-4card -Draft off       the model without its drafter (plain decoding)
    .\serve.ps1 mistral-medium-35-4card -Draft D:\d.rad  this drafter file in place of the profile's
    .\serve.ps1 mistral-medium-35-4card-vision -Sidecar D:\s.rad  this picture sidecar in place of the profile's
    .\serve.ps1 qwen27-preview -Bus 3 -Install          register it as a service (elevated)
    .\serve.ps1 qwen27-preview -Install -WhatIf         print what -Install would run; change nothing
    .\serve.ps1 qwen27-preview -Uninstall               stop it (the drain) and remove it (elevated)
    .\serve.ps1 -Setup                                  save the model folder, cards, port, key policy
    .\serve.ps1 -Setup -Show                            what applies now, and where each value came from
    .\serve.ps1 -Update                                 update to the newest release (-Rollback: back)

  Names from -ListProfiles, earlier names and file paths all work. Radiance runs on the YAML
  itself, so a reload (tools\reload-server.ps1, or POST /admin/reload) rereads the file you
  edit. -Listen, -Port and -ApiKey reach radiance as BRILLIANCE_SERVER_HOST, BRILLIANCE_SERVER_PORT
  and BRILLIANCE_SERVER_API_KEY, which radiance's own YAML reader applies over the profile's server:
  block, at the start and at every reload; its startup report names them as the source. Everything
  else is the profile's. Nothing here is a second configuration language. -Check and -WhatIf show
  the host, port and key policy radiance reads with their sources (radiance --check).

  CARDS BY PCI BUS: HIP numbers devices in its own order (on the test machine: the iGPU, then buses
  6, 3, 9, 32), so -Bus is translated to HIP indices by asking the HIP runtime beside radiance for
  each device's PCI bus (in a hidden PowerShell of its own that exits before radiance starts; if it
  has not answered within 60 s, BRILLIANCE_SERVE_HIP_TIMEOUT_S, the start stops and names it, left
  running: a busy graphics driver, such as a game holding a card, can stall it), and -Device
  takes HIP indices as they are. -Bus takes the decimal bus Windows shows (Device Manager, the card's
  Properties > General > Location: "PCI bus 3"), 0x20, or a PCI address as radiance's log prints it
  (0000:20:00.0). Neither given: HIP_VISIBLE_DEVICES as the caller set it, else every discrete card
  HIP shows with the integrated GPU hidden from HIP (visible, it divides the pinned-memory limit and
  turns elastic memory off, though the engine never runs on it). A one-card machine needs no -Bus.
  Every start and -WhatIf prints the visibility selection and the PCI buses it hides. Windows HIP
  determines the visible device order. The engine's startup report prints the actual rank, the
  HIP ordinal inside the server process, the PCI address and the device name for each serving
  card. With -Background, these lines are in -Log, after the launcher's selection.

  Runs in this console by default, so Ctrl-C stops it the way the engine expects: it drains and
  exits. Nothing here kills a server.

  THE FIRST START of an unpacked copy waits while Windows Security checks the new files (about two to
  three minutes on a busy machine, once; later starts take seconds). When that start has shown nothing
  new in this console for 20 s, one line says so; it is recorded in user\first-start.txt once the
  server listens, and later starts never say it. Not in a log (-Background), a redirected output,
  -Check, -WhatIf, -Advise or a service. If that start is still silent at 120 s, radiance's own
  startup report says Windows Security is still checking the new files instead of asking for a
  report. libexec\brilliance\settings.ps1 has the details.

  ON THE CPU (-Cpu): radiance serves with no GPU at all, at host speed, on the profile as it is
  with three settings over it: BRILLIANCE_DEVICE=host (the host backend, the HIP runtime never asked
  for a device, and HIP_VISIBLE_DEVICES=-1 besides), server.kernels libavx,libref (the CPU kernels;
  the GPU package's card kernels cannot run there) and every model's num-speculative-tokens 0 (the
  CPU kernels cannot run every drafter; plain decoding). Like -Listen, these reach radiance's own
  YAML reader as variables, at the start and at every reload, and its startup report names them.
  -Cpu takes neither -Bus nor -Device, and serves in one process whatever -Ppc or the profile says. It works the same from the GPU package and the CPU package.
  NEVER UNASKED: without -Cpu, a start that would leave radiance no card (HIP shows none, or the
  mask hides them all) is refused, so a card that has failed does not quietly become a CPU server.

  PROCESS PER CARD: without a word from the profile (server.process-per-card: auto, the default),
  radiance serves in one process when it can pin the host memory the model asks for, and with one
  process a card when it cannot. Where the settings do not say, it plans the model once first, with
  no weight loaded. -Ppc, or true in the profile, asks for one process a card; false keeps one.
  With one process a card radiance becomes a supervisor that never loads HIP and starts one process a
  card (the cards -Bus chose, in order), each seeing only its own card, so each may pin up to that
  card's shared-memory budget less 2 GiB
  instead of the budget divided by the cards one process sees (win\MEMORY-MANAGEMENT.md). Rank 0
  serves and logs to -Log; rank r logs to <log without .log>.rank<r>.log. server.ppc-pin-limit-gib
  and BRILLIANCE_PPC_PIN_LIMIT_GIB lower the job's pinned total (the lower wins). Stop it as any
  server (tools\stop-server.ps1 with the supervisor's pid): Ctrl-Break drains rank 0, which stops the
  others. -Check also prints the machine report (radiance --machine-report): RAM, the cards, their
  shared-memory budgets, what one process may pin by card count, and one process or per card.
  -Advise answers it for the profile: it plans the profile twice on the cards -Bus chose (each a
  --plan-only start that declares the model on the cards and loads no weight; for a large model a
  minute or two each), once in one process (BRILLIANCE_PPC=0) and once as a process-per-card job
  (BRILLIANCE_PPC=1; a profile that job refuses as written is listed with what to change), then
  prints each rank's experts by tier (the cards, the pinned pool, the RAM store, the drive), what the
  pools pin against the one-process cap, the job's pins against the job pin limit, its host peak
  against the floor, and a recommendation. Among admitted plans it prefers fewer file-backed
  expert bytes, then fewer total unpinned expert bytes. Both layouts allow streaming. Auto does
  not resize host-pool-mib. Recheck suggested sizes. Plans go to -AdviseDir (%LOCALAPPDATA%\Brilliance\advise\<profile>).

  THE MODEL FILE (-Model, -Fetch): -Model PATH serves that file (or checkpoint folder) in place of
  the profile's model: line, which stays as it is (BRILLIANCE_MODEL_PATH, applied by radiance's
  reader like -Listen). -Fetch fetches the file the profile's marked comment names,
      # brilliance-fetch: <owner/repo> <revision> [<file>]
  with libexec\brilliance\hfget.ps1 into <store>\<owner>\<repo>: -ModelDir, else
  BRILLIANCE_HF_CACHE, else radiance's own cache (%LOCALAPPDATA%\radiance\hf). The fetcher prints
  the commit, the destination and every file's size in bytes before a byte moves; a copy already
  whole is kept (no transfer), a partial one is resumed, and each file is checked against its
  SHA-256 before it is kept. Then the verified file is served, as -Model would. With no network a
  copy a complete fetch left is served, and said so. -Fetch -WhatIf prints the fetcher's plan and
  transfers nothing. With several models in the profile, -ModelName says which one these replace.
  -Model with -Fetch serves -Model's file and fetches only what the profile declares beside the model
  (its drafter, weight sidecar, chat template and Looper adapter, below).
  A container the Hub holds as <file>.rad.part-NN pieces with a SHA256SUMS (a file over the Hub's
  50 GB limit) is fetched as its parts, each checked against SHA256SUMS, joined in order into
  <file>.rad, whose SHA-256 is checked too, and served; the parts are then deleted, or kept with
  -KeepParts. The brilliance-fetch line names <file>.rad, or nothing when the repo holds one set.
  A repository its owner renamed (libexec\brilliance\repo-aliases.json) is one model under both
  names: a copy in either name's folder is used where it is (one line says which; nothing is moved),
  a new download goes to the current name's folder, and a profile's model: path under one name that
  is not there is served from the other name's folder when the file checks out.

  THE DRAFTER (-NoPrompt): a model whose profile names a separate drafter (draft-model:, a file of its
  own, such as an EAGLE head rad-drafter wrote) that is not on disk is warned about before radiance
  starts: what is missing, the entry's notes (the speed it gives, how to make it) and, when the
  entry says where it comes from,
      # brilliance-fetch-draft: <owner/repo> <revision> [<file>]
  (inside the model's entry, indented like its keys), the download with its size. In a console the
  launcher asks: download it now (the -Fetch fetcher: resumable, checked), or serve without it. With
  no console to ask (-NoPrompt, a redirected input, -Install, -WhatIf) that model is served without
  speculation (BRILLIANCE_MODEL_DRAFT=<model>=off for radiance's reader) and the warning says how to
  fetch it later. -Fetch fetches a declared drafter with the model; a copy a complete fetch left in
  the store is served when the profile's path has none. A drafter merged into the model's own
  container needs none of this. radiance itself refuses a missing draft-model: file with one line
  saying how to get it, and never serves without it unasked. -Draft FILE serves that file as the
  model's drafter for this start, and -Draft off serves the model without speculation (in a profile
  of several models, -ModelName says which); the profile is not edited.

  THE SIDECAR (-Sidecar): a profile's weight-sidecar: (a file of its own, such as Mistral Medium 3.5's
  picture tower that rad-sidecar wrote) is handled the same way, declared inside the model's entry with
      # brilliance-fetch-sidecar: <owner/repo> <revision> [<file>]
  -Fetch fetches it with the model, a copy a complete fetch left is served, and a missing one is offered
  for download in a console. Without it the profile cannot serve pictures, so a start with no console
  to ask (or a no) stops, naming the repository; -Sidecar FILE serves another copy and -Sidecar off
  serves the model without it (BRILLIANCE_MODEL_SIDECAR). A sidecar that is not at the profile's path
  but has a file of its name beside the model (a fetched repository's folder) is served from there.

  THE CHAT TEMPLATE: a model whose container carries no chat template names one with
  override-chat-template: (ERNIE-5.5's ernie55-chat-template.jinja), declared inside the model's
  entry with
      # brilliance-fetch-template: <owner/repo> <revision> <file>
  The profile's path is used when it is there; else a file of that name beside the model (the folder
  -Fetch fetched the model into, or -Model's); else, with -Fetch, the line's file, fetched and checked
  like the model; else a copy a complete fetch left in the store. Each substitution prints which file
  it used (BRILLIANCE_MODEL_TEMPLATE for radiance's reader). A missing one is offered for download in
  a console; otherwise the start stops, naming the line that fetches it (-Check and -WhatIf warn).
  To use a template file of your own, point override-chat-template: at it; there is no switch.

  MODEL PROVIDER: for one GPU-backed model, -Plugin auto (the default) keeps the profile's
  kernel order and directives. Choose radiance (Radiance Core) or ktq to require a provider.
  Radiance keeps required ERNIE and NemoChonk kernels. Legacy patch IDs are also accepted.

  THE LOOPER ADAPTER: a Looper model's plugin-options looper-adapter: (docs\LOOP.md; a .safetensors
  with its same-stem .json), declared inside the model's entry with
      # brilliance-fetch-adapter: <owner/repo> <revision> <file.safetensors>
  The profile's path is used when it is there; else a copy found by that repository in the model
  folders (<folder>\<owner>\<repo>\<file>, the folders being the -Fetch store, the package's
  user\models and models, the hf folder the profile's path names, and the one the model sits in);
  else, with -Fetch, the line's file and its .json, fetched and checked like the model. A substitution
  reaches radiance as BRILLIANCE_MODEL_ADAPTER and is printed. A missing one is offered for download in
  a console; otherwise the start stops, naming the file and the line that fetches it (-Check and
  -WhatIf warn). To use a copy of your own, point looper-adapter: at it.

  DEPRECATED MODELS: a profile name this release removed (0.3.1's inkling2-mini-1card and
  inkling2-mini-dspark-1card, 0.2.2's .psd1 names) is answered with the profile that replaces it.
  A model file this release does not serve (by its file name, its Hugging Face repository, its .rad
  header, or a checkpoint folder's config.json) is refused before anything loads, naming what was
  found and what to download or run instead; a -Fetch line naming one is refused before any
  transfer. In a profile of several models such an entry is reported and left to radiance.
  SUPPORT.md, "Deprecated and unsupported models".

  ENVIRONMENT: radiance's YAML has no environment key, so a profile names the variables its server
  needs in a marked comment line, which radiance itself skips as a comment:
      # brilliance-env: BRILLIANCE_MAILBOX_MEM=noncoherent-slots
  (NAME=VALUE, several on one line separated by commas, as many lines as needed; the rest of the
  line is the value list, so no trailing comment.) -Env NAME=VALUE[,NAME=VALUE] adds to them or
  overrides them for this start. Only the HIP runtime's and the engine's own names are taken: GPU_*,
  HIP_*, AMD_*, BRILLIANCE_*, RADIANCE_*. Not HIP_VISIBLE_DEVICES (-Bus or -Device choose the
  cards), and no name that looks like a secret (KEY, TOKEN, SECRET, PASSWORD: -ApiKey env:NAME keeps
  a key out of files and the registry). A value has no comma. The startup output names each one set.
  They are set for radiance only (this shell's own values come back when it exits) and, with
  -Install, go into the service's environment beside the cards.

  AS A SERVICE (docs/SERVICE.md in the ZIP has the whole story and the qualification steps). -Install copies the
  profile to %ProgramData%\Brilliance\<Name>\<Name>.yaml (the DeepSeek expert
  profile path becomes absolute in this copy). Edit that YAML before a reload. The original is
  not read again. -Install registers the service <Name>
  (default Brilliance-<profile>) to run, as LocalSystem,
      radiance.exe --service <Name> --config <that YAML> [--env-from-file VAR=<key file>]
  with a delayed automatic start (-Manual: on demand), and its log beside the YAML. -ApiKey env:NAME
  copies this shell's NAME into %ProgramData%\Brilliance\keys\<Name>.key, which only SYSTEM and
  Administrators can read; the YAML says `api-key-env: NAME`, and the service sets NAME from the
  file. The key is never on a command line or in the registry, and a profile holding a key itself
  (api-key:) is refused. The cards (as chosen above), BRILLIANCE_HF_CACHE, the BRILLIANCE_SERVER_*
  values and the profile's and -Env's variables (ENVIRONMENT above) go into the service's own
  environment.
  On a failure nobody asked for, the service is restarted once, after 2 minutes, and not again
  within a day (-NoRestart: never), so a card that is in trouble is not loaded again and again. A stop
  is the engine's drain; one that has not finished in -StopTimeoutS (180) is reported in the log and
  never ended by force. -Uninstall stops the service, waits up to -WaitS (300) for the drain, and
  only then deletes it; the YAML and the logs stay. -WhatIf prints every step either would take, in
  order, exactly as it would run, and changes nothing; it needs no elevation. Without -Install or
  -Uninstall, -WhatIf prints what a start would set (the cards, the ENVIRONMENT) and the command
  line it would run, and starts nothing.

  SETTINGS (-Setup, -Show). user\settings.json holds what a user would otherwise type every time:
  model_dir, cards (PCI buses by card count), port, listen (local, lan or an address), api_key
  (off, env:NAME or file:PATH, never the key itself), update_channel, update_check,
  profile_default and log_dir (libexec\brilliance\settings.ps1 has the format). user\ is beside
  versions\ in an install -Update manages, else beside this script; user\profiles\ is searched
  before profiles\. Every value: a switch first, then the environment (BRILLIANCE_HF_CACHE,
  HIP_VISIBLE_DEVICES, BRILLIANCE_NO_UPDATE_CHECK), then settings.json, then the default; the
  listener and the key take no environment layer (BRILLIANCE_SERVER_* left in a shell never apply).
  A start names in one line what settings.json or the environment decided; -Install puts the same
  values in the service's environment. -Setup asks in a console (the cards listed, the model
  folder checked, the current values offered) and writes the file; -Setup -NoPrompt takes them from
  -ModelDir, -Bus, -Port, -Listen, -ApiKey, -Channel, -UpdateCheck, -LogDir and the profile (the
  default profile); -Setup -Show prints what applies and where it came from. With no settings.json,
  a start in a console offers -Setup in one line (Enter goes on, and it is not asked again).

  UPDATING (-Update). -Update fetches the newest release on the channel (stable, or with
  -Prerelease or a saved -Channel prerelease, pre-releases too) from GitHub's release list, checks
  its ZIP against the .sha256 published beside it, unpacks it into versions\<version> beside the
  running one and switches the current link to it; -Update -Rollback switches back. The first
  update of an unzipped folder makes it the install root and keeps the user's files. Refused while
  a server from the install runs, never ending one; -WhatIf says what it would do.
  Updater.exe -Notice checks for a newer release at most once a day. Server starts skip this check.

  Compatibility entry point for the bundled Python manager.
#>
[CmdletBinding()]
param(
  # Omit the profile with -Model to use the local one-card defaults.
  [Parameter(Position = 0)][string]$Profile = '',
  [switch]$ListProfiles,
  [switch]$ProfileInfo,
  [ValidatePattern('^[a-z][a-z0-9_-]{0,47}$')][string]$Plugin = '',
  # Comma-separated PCI bus numbers (decimal, as Windows shows them) and HIP indices. Typed in a
  # PowerShell window, -Bus 3,9 arrives as an array; through powershell -File, as one string "3,9".
  # Both are taken, and joined below.
  [string[]]$Bus = @(),
  [string[]]$Device = @(),
  [string]$Listen = '',
  [int]$Port = 0,
  [string]$ApiKey = '',
  [switch]$Check,
  [switch]$Background,
  # PROCESS PER CARD (above): BRILLIANCE_PPC=1 for this start, over the profile's process-per-card.
  [switch]$Ppc,
  [string]$Log = '',
  [string]$Exe = '',      # the radiance.exe to run (default: bin\ beside this script, else build-win\hip\bin)
  # NAME=VALUE pairs for the server's environment. An array (-Env A=1,B=2 from PowerShell) or one
  # comma-joined string (the same words through powershell -File) both arrive here: split on commas.
  [string[]]$Env = @(),
  # the Windows service (win\SERVICE.md)
  [switch]$Install,
  [switch]$Uninstall,
  [switch]$WhatIf,
  [string]$Name = '',     # the service's name (default Brilliance-<profile>)
  [switch]$Manual,        # start on demand rather than delayed-automatic at boot
  [switch]$NoRestart,     # no recovery action at all
  [int]$StopTimeoutS = 180,
  [int]$WaitS = 300,
  # ON THE CPU and THE MODEL FILE (above)
  [switch]$Cpu,
  [string]$Model = '',
  [string]$ModelName = '',
  [switch]$Fetch,
  [string]$ModelDir = '',
  [switch]$KeepParts,     # -Fetch of a split container: keep the .part-NN files after the join
  # THE DRAFTER (above): never ask; a missing drafter is warned about and its model served without it.
  [switch]$NoPrompt,
  # THE DRAFTER: this file in place of a model's draft-model: for this start, or 'off' to serve it
  # without its drafter (-ModelName says which model when the profile has several).
  [string]$Draft = '',
  # THE SIDECAR: this file in place of a model's weight-sidecar: for this start, or 'off' to serve it
  # without it (-ModelName says which model when the profile has several).
  [string]$Sidecar = '',
  # PROCESS PER CARD (above): plan the profile both ways and print the advice; start nothing.
  [switch]$Advise,
  [string]$AdviseDir = '',
  # Desktop only: plan one local model on the explicit PCI bus, with no listener.
  [string]$EstimateDir = '',
  # Desktop uses the launcher's actual card selection before stopping a running server.
  [switch]$SwitchCheck,
  [long]$DesktopGeneration = -1,
  # UPDATING (above): the newest release, or with -Rollback the previous version.
  [switch]$Update,
  [switch]$Rollback,
  [switch]$Prerelease,
  [string]$Channel = '',
  # SETTINGS (above): write user\settings.json, asking in a console; -Show prints what applies.
  [switch]$Setup,
  [switch]$Show,
  [string]$UpdateCheck = '',
  [string]$LogDir = ''
)
# Preserve typed arrays and PowerShell parameter binding for existing callers.
$forward = @()
foreach ($pair in $PSBoundParameters.GetEnumerator()) {
    if ($pair.Value -is [switch]) {
        if ($pair.Value.IsPresent) { $forward += '-' + $pair.Key }
    } else {
        $forward += '-' + $pair.Key
        $forward += ($pair.Value -join ',')
    }
}
& "$PSScriptRoot\engine\forward.ps1" serve @forward | ForEach-Object {
    # Preserve the original in-session contract: only the PID enters the pipeline.
    if ($Background -and -not $WhatIf -and $_ -notmatch '^\d+$') { Write-Host $_ }
    else { Write-Output $_ }
}
exit $LASTEXITCODE
