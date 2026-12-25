#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: start radiance on a named profile, choosing the cards by PCI bus and the listening
  address and key policy from the command line -- in this console, in one of its own, or as a
  Windows service.

.DESCRIPTION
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
    .\serve.ps1 minicpm5-2b-1card -Fetch -Bus 3         fetch the profile's model if it is not whole, serve it
    .\serve.ps1 qwen27-preview -Model D:\m\q.rad -Bus 3 serve this file in place of the profile's model:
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

  A thin selector over radiance's own YAML: radiance runs on the profile (profiles\<name>.yaml, or a
  path) itself, so a reload (tools\reload-server.ps1, or POST /admin/reload) rereads the file you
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
  libexec\brilliance\update.ps1 has the whole story. At each start a notice line says when a newer
  release is on the channel, from a cache a once-a-day check writes in the background during a
  foreground start; it never downloads, is silent offline, and BRILLIANCE_NO_UPDATE_CHECK=1 or
  update_check false turns it off.

  Windows PowerShell 5.1 compatible; ASCII only.
#>
[CmdletBinding()]
param(
  # Omit the profile with -Model to use the local one-card defaults.
  [Parameter(Position = 0)][string]$Profile = '',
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
  [string]$ExpectedUpdate = '',
  # SETTINGS (above): write user\settings.json, asking in a console; -Show prints what applies.
  [switch]$Setup,
  [switch]$Show,
  [string]$UpdateCheck = '',
  [string]$LogDir = ''
)
$Bus = $Bus -join ','
$Device = $Device -join ','
$ErrorActionPreference = 'Stop'
if ($SwitchCheck -and (-not $Check -or $Cpu -or $Background -or $Fetch)) {
  throw '-SwitchCheck requires a local GPU profile with -Check.'
}
if ($DesktopGeneration -ge 0 -and (-not $Background -or -not $Log)) {
  throw '-DesktopGeneration requires -Background and a private launch log.'
}
$estimating = $PSBoundParameters.ContainsKey('EstimateDir')
if ($estimating) {
  $other = @($PSBoundParameters.Keys | Where-Object { $_ -notin 'EstimateDir', 'Profile', 'Plugin', 'Model', 'Bus', 'Draft', 'Exe', 'NoPrompt' })
  $estimateBus = $Bus -join ','
  if ($other.Count -or -not $EstimateDir -or -not $Model -or $estimateBus -notmatch '^[0-9]{1,3}$' -or
      [int]$estimateBus -gt 255 -or ($Draft -and $Draft -ne 'off')) {
    throw 'GPU memory estimation takes a profile, a local model and one explicit decimal PCI bus.'
  }
  $estimateBus = [int]$estimateBus
  $NoPrompt = $true
  $ApiKey = 'off'
  $Listen = '127.0.0.1'
  if ($env:BRILLIANCE_SERVE_TEST_NO_START -eq '1') {
    throw 'GPU memory estimation is disabled by BRILLIANCE_SERVE_TEST_NO_START.'
  }
}

# ===================================================================================== -Update
# libexec\brilliance\update.ps1 in a package (win\libexec\update.ps1 in a checkout, which it refuses
# to update). It also prints the launch notice, below.
$updScript = @((Join-Path $PSScriptRoot 'libexec\brilliance\update.ps1'), (Join-Path $PSScriptRoot 'libexec\update.ps1')) |
  Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if ($Update) {
  $other = @($PSBoundParameters.Keys | Where-Object { $_ -notin 'Update', 'Rollback', 'Prerelease', 'Channel', 'WhatIf', 'ExpectedUpdate' })
  if ($other.Count) { throw "-Update takes only -Rollback, -Prerelease, -Channel and -WhatIf, not -$($other -join ', -')" }
  if ($Rollback -and ($Prerelease -or $Channel)) { throw '-Rollback switches back to the previous version: not with -Prerelease or -Channel' }
  if (-not $updScript) { throw "-Update: no libexec\brilliance\update.ps1 beside this script ($PSScriptRoot)" }
  $confirm = @{}
  if ($ExpectedUpdate) {
    if ($ExpectedUpdate -cnotmatch '^[0-9a-f]{64}$' -or $Rollback -or $Prerelease -or $Channel -or $WhatIf) {
      throw 'invalid Dashboard update confirmation'
    }
    $confirm.ExpectedUpdate = $ExpectedUpdate
  }
  & $updScript -PackageDir $PSScriptRoot -Rollback:$Rollback -Prerelease:$Prerelease -Channel $Channel -WhatIf:$WhatIf @confirm
  exit $LASTEXITCODE
}
if ($Rollback -or $Prerelease -or $ExpectedUpdate) { throw '-Rollback, -Prerelease and -ExpectedUpdate go with -Update' }

# ===================================================================================== settings
# user\settings.json (SETTINGS above; libexec\brilliance\settings.ps1 reads and writes it). user\ is
# in the install root when this package is one of the versions -Update keeps (beside versions\),
# else beside this script (an unzipped package, Scoop's persisted folder, a checkout's win\).
$settingsLib = @((Join-Path $PSScriptRoot 'libexec\brilliance\settings.ps1'), (Join-Path $PSScriptRoot 'libexec\settings.ps1')) |
  Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $settingsLib) { throw "no libexec\brilliance\settings.ps1 beside this script ($PSScriptRoot)" }
. $settingsLib
# THE RUNTIME SELECTOR (settings.ps1, Assert-BrlSelector): read here, once, before this command can start
# any radiance process (the card probe, --check, the server, a service's check), and refused here, with
# radiance's own reason, when radiance would refuse it. Each later start reads it again (Get-HipDevices,
# Set-RunEnv). -Uninstall (sc.exe only) and -Show (prints the settings) start none and are not refused.
if (-not ($Uninstall -or $Show)) { Assert-BrlSelector }
function Get-UserDir {
  $leaf = Split-Path -Leaf $PSScriptRoot
  $parent = Split-Path -Parent $PSScriptRoot
  if (($leaf -eq 'current' -or $leaf -eq 'current.old') -and (Test-Path -LiteralPath (Join-Path $parent 'versions') -PathType Container)) { return (Join-Path $parent 'user') }
  if ((Split-Path -Leaf $parent) -eq 'versions' -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $parent) 'update-state.json'))) { return (Join-Path (Split-Path -Parent $parent) 'user') }
  return (Join-Path $PSScriptRoot 'user')
}
$userDir = Get-UserDir
$settingsFile = Join-Path $userDir 'settings.json'
if ($Setup -or $Show) {
  $other = @($PSBoundParameters.Keys | Where-Object { $_ -notin 'Setup', 'Show', 'Profile', 'ModelDir', 'Bus', 'Port', 'Listen', 'ApiKey', 'Channel', 'UpdateCheck', 'LogDir', 'NoPrompt', 'Exe' })
  if ($other.Count) { throw "-Setup takes only a default profile, -ModelDir, -Bus, -Port, -Listen, -ApiKey, -Channel, -UpdateCheck, -LogDir, -NoPrompt and -Show, not -$($other -join ', -')" }
  if ($Show -and $PSBoundParameters.Keys.Count -gt 2) { throw '-Setup -Show prints the settings; it takes nothing else' }
  $setupExe = $(if ($Exe) { $Exe } elseif (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'bin\radiance.exe')) { Join-Path $PSScriptRoot 'bin\radiance.exe' } else { Join-Path $PSScriptRoot '..\build-win\hip\bin\radiance.exe' })
  $rc = Invoke-BrlSetup @{ Profile = $Profile; ModelDir = $ModelDir; Bus = $Bus; Port = $Port; Listen = $Listen; ApiKey = $ApiKey; Channel = $Channel
                           UpdateCheck = $UpdateCheck; LogDir = $LogDir; NoPrompt = [bool]$NoPrompt; Show = [bool]$Show; Exe = $setupExe
                           PackageDir = $PSScriptRoot; UserDir = $userDir }
  exit $rc
}
if ($Channel -or $UpdateCheck -or $LogDir) { throw '-Channel goes with -Update or -Setup; -UpdateCheck and -LogDir with -Setup' }
$settings = Read-BrlSettings $settingsFile
foreach ($n in $settings.Notes) { Write-Host "serve: note: $n" }
# Switch > environment > settings.json > default. What settings.json or the environment decided, not
# a default and not a switch, is listed in one line once the cards are known ($fromSettings).
$eff = Get-BrlEffective $settings @{ ModelDir = $ModelDir; Port = $(if ($Port -gt 0) { $Port } else { $null }); Listen = $Listen; ApiKey = $ApiKey }
$fromSettings = New-Object System.Collections.Generic.List[string]
$settingsFrom = @{}
$secretEnv = @{}
if (-not $Profile -and $Model -and -not $Setup -and -not $Show) {
  if ($Fetch -or $ModelName -or $Draft -and $Draft -ne 'off' -or $Sidecar -or $Install -or $Uninstall) {
    throw 'For companion files, downloads or a service, choose a profile.'
  }
  if ([IO.Path]::GetExtension($Model) -ne '.rad' -or -not (Test-Path -LiteralPath $Model -PathType Leaf)) {
    throw 'Without a profile, -Model requires an existing local .rad file.'
  }
  $Profile = Join-Path (Split-Path -Parent $settingsLib) 'native-local.yaml'
}
if (-not $Profile -and $eff.profile_default.Value) { $Profile = $eff.profile_default.Value; $fromSettings.Add("profile $Profile (settings.json)") }
if ($Port -le 0 -and $eff.port.Source -eq 'settings.json') { $Port = [int]$eff.port.Value; $settingsFrom['BRILLIANCE_SERVER_PORT'] = 'settings.json'; $fromSettings.Add("port $Port (settings.json)") }
if (-not $Listen -and $eff.listen.Source -eq 'settings.json') { $Listen = $eff.listen.Value; $settingsFrom['BRILLIANCE_SERVER_HOST'] = 'settings.json'; $fromSettings.Add("listen $Listen (settings.json)") }
if ($Listen) { $Listen = ConvertTo-BrlListen $Listen }
if (-not $ApiKey -and $eff.api_key.Source -eq 'settings.json') {
  $ApiKey = "$($eff.api_key.Value)"
  $settingsFrom['BRILLIANCE_SERVER_API_KEY'] = 'settings.json'
  $fromSettings.Add("API key $ApiKey (settings.json)")
}
if ($ApiKey -like 'file:*') {
  # A key file (-ApiKey file:PATH or settings.json): the key reaches radiance in a variable of its
  # own environment only (and a service's key file), never printed or written elsewhere.
  $secretEnv['BRILLIANCE_SETTINGS_API_KEY'] = Read-BrlKeyFile $ApiKey.Substring(5)
  $ApiKey = 'env:BRILLIANCE_SETTINGS_API_KEY'
}
# The model folder: -Fetch's store, and radiance's own for a repo-id model (BRILLIANCE_HF_CACHE).
$settingsHfCache = ''
if (-not $ModelDir) {
  if ($eff.model_dir.Source -eq 'settings.json') { $settingsHfCache = $eff.model_dir.Value; $fromSettings.Add("model folder $settingsHfCache (settings.json)") }
  elseif ($eff.model_dir.Source -eq 'BRILLIANCE_HF_CACHE') { $fromSettings.Add("model folder $($eff.model_dir.Value) (BRILLIANCE_HF_CACHE)") }
}
if (-not $Profile) { throw 'give -Model <local.rad> or name a profile: .\serve.ps1 <profile> (the names are in profiles\), or -Update, or -Setup (which can save a default profile)' }

$service = $Install -or $Uninstall
if ($Install -and $Uninstall) { throw '-Install and -Uninstall: one at a time' }
if ($WhatIf -and $Check) { throw '-WhatIf and -Check: one at a time (-Check starts no server either)' }
if ($Uninstall -and $Env.Count) { throw '-Env goes with a start or -Install, not -Uninstall' }
if ($service -and ($Check -or $Background)) { throw '-Install and -Uninstall take neither -Check nor -Background' }
if ($Advise -and ($Check -or $WhatIf -or $Background -or $service -or $Cpu -or $Ppc)) {
  throw '-Advise plans the profile both ways on the cards and starts nothing: not with -Check, -WhatIf, -Background, -Install, -Uninstall, -Cpu or -Ppc'
}
if (-not $service -and ($Name -or $Manual -or $NoRestart)) { throw '-Name, -Manual and -NoRestart go with -Install or -Uninstall' }
if ($StopTimeoutS -lt 1 -or $StopTimeoutS -gt 86400) { throw '-StopTimeoutS takes 1 to 86400 seconds' }
if ($Uninstall -and ($Cpu -or $Model -or $Fetch)) { throw '-Cpu, -Model and -Fetch go with a start or -Install, not -Uninstall' }
if ($Cpu -and ($Bus -or $Device)) { throw '-Cpu uses no GPU: it takes neither -Bus nor -Device' }
# -Model with -Fetch: the model is the file given, and -Fetch fetches only what the profile declares beside it
# (its drafter, weight sidecar, chat template and Looper adapter); the Desktop app uses this when the model
# is on the PC and a companion file is not.
if ($ModelName -and -not ($Model -or $Fetch -or $Draft -or $Sidecar)) { throw '-ModelName says which model -Model, -Fetch, -Draft or -Sidecar replaces; give one of them' }
if ($Sidecar -and $Uninstall) { throw '-Sidecar goes with a start or -Install, not -Uninstall' }
if ($Draft -and ($Uninstall -or $Cpu)) { throw '-Draft goes with a start or -Install on cards: -Cpu serves no drafter, and -Uninstall starts nothing' }
if ($ModelDir -and -not $Fetch) { throw '-ModelDir is where -Fetch stores a model; give -Fetch' }
if ($KeepParts -and -not $Fetch) { throw '-KeepParts keeps the parts -Fetch joins; give -Fetch' }

# THE NOTICE (UPDATING above): one line when a newer release is on this install's channel, read
# from the cache the once-a-day check writes; never a network request here.
if (-not ($service -or $estimating) -and $updScript) { & $updScript -Notice -PackageDir $PSScriptRoot }
# FIRST RUN: no settings.json yet, a package (not a checkout), a start in this console that a person
# can answer: one line offers -Setup. Enter goes on with the defaults and writes a settings.json with
# no values, so it is not asked again. Never under -Background, -Install, -Check, -WhatIf, -Advise or
# with no console.
if (-not $settings.Exists -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'MANIFEST.json')) -and
    -not ($service -or $Background -or $Check -or $WhatIf -or $Advise) -and (Test-BrlCanAsk ([bool]$NoPrompt))) {
  Write-Host -NoNewline 'serve: Run serve.ps1 -Setup to save your model folder and cards; press Enter to continue with defaults '
  if ($null -eq [Console]::In.ReadLine()) { Write-Host '' }
  try { Write-BrlSettings $settingsFile ([ordered]@{ schema = $BrlSettingsSchema }); Write-Host "serve: (not asked again; $settingsFile holds no settings yet)" } catch { }
}

# The service's name: the profile's, unless one is given. Letters, digits, '.', '_' and '-' only, so
# it is the same word in sc.exe, the registry and the file names below.
# Only a .yaml or .yml extension comes off: a profile named with a dot (ltx-2.5-1card) keeps it.
$stem = [IO.Path]::GetFileName($Profile) -replace '\.ya?ml$', ''
if (-not $Name) { $Name = 'Brilliance-' + ($stem -replace '[^A-Za-z0-9._-]', '-') }
if ($service -and $Name -notmatch '^[A-Za-z0-9._-]{1,200}$') { throw "-Name '$Name': a service name here is letters, digits, '.', '_' and '-'" }

# ===================================================================================== service steps
# -Install and -Uninstall first decide every step from what is there now (reading only), then either
# print the list (-WhatIf) or run it, the same list either way: what -WhatIf prints is what runs.
# A step is a native command (run exactly as printed, its arguments one string with no PowerShell
# requoting) or a PowerShell statement (printed as written).
$SidSystem = 'S-1-5-18'; $SidAdmins = 'S-1-5-32-544'; $SidUsers = 'S-1-5-32-545'
$sys32 = Join-Path $env:SystemRoot 'System32'
$scExe = Join-Path $sys32 'sc.exe'          # not `sc`: that is Set-Content in PowerShell
$icaclsExe = Join-Path $sys32 'icacls.exe'
$dataDir = Join-Path $env:ProgramData 'Brilliance'
$svcDir = Join-Path $dataDir $Name
$keyDir = Join-Path $dataDir 'keys'
$keyFile = Join-Path $keyDir "$Name.key"
$regKey = "HKLM:\SYSTEM\CurrentControlSet\Services\$Name"

$steps = New-Object System.Collections.Generic.List[object]
function Add-Note([string]$text) { $steps.Add([pscustomobject]@{ Kind = 'note'; Text = $text }) }
function Add-Native([string]$exe, [string]$argLine, [int[]]$ok = @(0)) {
  $steps.Add([pscustomobject]@{ Kind = 'native'; Exe = $exe; Args = $argLine; Ok = $ok })
}
function Add-Ps([string]$shown, [scriptblock]$do, [hashtable]$data = @{}, [string]$body = '') {
  $steps.Add([pscustomobject]@{ Kind = 'ps'; Shown = $shown; Do = $do; Data = $data; Body = $body })
}

# One argument quoted so CommandLineToArgvW -- the CRT's split, and the SCM's of a service's command
# line -- gives it back unchanged (os::quote_arg in win\os).
function Quote-Arg([string]$a) {
  if ($a.Length -gt 0 -and $a -notmatch '[\s"]') { return $a }
  $sb = New-Object System.Text.StringBuilder
  [void]$sb.Append('"')
  $bs = 0
  foreach ($c in $a.ToCharArray()) {
    if ($c -eq '\') { $bs++; continue }
    if ($c -eq '"') { [void]$sb.Append('\' * (2 * $bs + 1)).Append('"'); $bs = 0; continue }
    if ($bs) { [void]$sb.Append('\' * $bs); $bs = 0 }
    [void]$sb.Append($c)
  }
  [void]$sb.Append('\' * (2 * $bs)).Append('"')
  return $sb.ToString()
}
function Quote-Ps([string]$s) { "'" + $s.Replace("'", "''") + "'" }

function Invoke-Native([string]$exe, [string]$argLine, [int[]]$ok) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $exe; $psi.Arguments = $argLine; $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
  $p = [System.Diagnostics.Process]::Start($psi)
  $errTask = $p.StandardError.ReadToEndAsync()
  $out = $p.StandardOutput.ReadToEnd()
  $p.WaitForExit()
  $text = ($out + $errTask.Result).Trim()
  if ($text) { $text -split "`r?`n" | ForEach-Object { Write-Host "     $_" } }
  if ($ok -notcontains $p.ExitCode) { throw "$([IO.Path]::GetFileName($exe)) exited with $($p.ExitCode)" }
}

function Show-Steps([string]$what) {
  Write-Host "serve: $what -WhatIf: these steps would run, in order, from an elevated PowerShell. Nothing was changed."
  $i = 0
  foreach ($s in $steps) {
    if ($s.Kind -eq 'note') { Write-Host "     # $($s.Text)"; continue }
    $i++
    $line = if ($s.Kind -eq 'native') { "$(Quote-Arg $s.Exe) $($s.Args)" } else { $s.Shown }
    Write-Host ("{0,3}  {1}" -f $i, $line)
    if ($s.Body) { $s.Body.TrimEnd("`n") -split "`n" | ForEach-Object { Write-Host "       | $_" } }
  }
}

function Invoke-Steps {
  $i = 0
  foreach ($s in $steps) {
    if ($s.Kind -eq 'note') { continue }
    $i++
    $line = if ($s.Kind -eq 'native') { "$(Quote-Arg $s.Exe) $($s.Args)" } else { $s.Shown }
    Write-Host ("{0,3}  {1}" -f $i, $line)
    if ($s.Kind -eq 'native') { Invoke-Native $s.Exe $s.Args $s.Ok }
    else { & $s.Do $s.Data }
  }
}

function Assert-Admin([string]$what) {
  $id = [Security.Principal.WindowsIdentity]::GetCurrent()
  if (-not (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "$what needs an elevated PowerShell (Run as administrator). -WhatIf prints what it would do without one."
  }
}

# %PROGRAMDATA% LETS ANY USER MAKE A FOLDER, WHICH ITS MAKER THEN OWNS, and its ACL lets Users add
# files and folders inside the folders below it. A Brilliance or keys folder made first by an
# ordinary user, or a junction planted in its place, would hand that user the API key or the YAML a
# LocalSystem service runs (a plugin path in it is code running as SYSTEM). So each folder is
# checked -- not a reparse point, owned by Administrators or SYSTEM -- and given a protected ACL:
# SYSTEM and Administrators full control, Users read where -UsersRead says (the YAML and the logs),
# nothing on keys. (Brilliance 0.2.2's -Install did the same to the same folders.)
function Get-Attributes([string]$path) {
  try { return [System.IO.File]::GetAttributes($path) }
  catch [System.IO.FileNotFoundException], [System.IO.DirectoryNotFoundException] { return $null }
}
function Assert-SafeDir([string]$dir) {
  $at = Get-Attributes $dir
  if ($null -eq $at) { throw "refusing: $dir is not there" }
  if ($at -band [IO.FileAttributes]::ReparsePoint) { throw "refusing: $dir is a junction or symbolic link. Remove it (rmdir, not del) and run again" }
  if (-not ($at -band [IO.FileAttributes]::Directory)) { throw "refusing: $dir is a file, not a folder. Remove it and run again" }
  $owner = (Get-Acl -LiteralPath $dir).GetOwner([Security.Principal.SecurityIdentifier])
  if ($owner.Value -notin @($SidSystem, $SidAdmins)) {
    $who = $owner.Value
    try { $who = $owner.Translate([Security.Principal.NTAccount]).Value } catch { }
    throw "refusing: $dir is owned by $who, not Administrators or SYSTEM, so someone else may have made it. Check what is in it, remove it, and run again"
  }
}
function Assert-ProtectedDir([string]$dir, [bool]$usersRead) {
  Assert-SafeDir $dir
  $acl = Get-Acl -LiteralPath $dir
  if (-not $acl.AreAccessRulesProtected) { throw "refusing: $dir still inherits its permissions" }
  $rx = [int]([Security.AccessControl.FileSystemRights]::ReadAndExecute -bor [Security.AccessControl.FileSystemRights]::Synchronize)
  foreach ($r in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
    $sid = $r.IdentityReference.Value
    if ($r.AccessControlType -ne 'Allow' -or $sid -in @($SidSystem, $SidAdmins)) { continue }
    if ($usersRead -and $sid -eq $SidUsers -and ([int]$r.FileSystemRights -band -bnot $rx) -eq 0) { continue }
    throw "refusing: $dir also grants $sid $($r.FileSystemRights); remove that entry (icacls $dir /remove *$sid) and run again"
  }
}
function Add-ProtectDir([string]$dir, [bool]$usersRead) {
  if ($null -eq (Get-Attributes $dir)) {
    # No -Force: it fails if something appeared there in the meantime.
    Add-Ps "New-Item -ItemType Directory -Path $(Quote-Ps $dir)" { param($d) New-Item -ItemType Directory -Path $d.Dir | Out-Null } @{ Dir = $dir }
    Add-Native $icaclsExe "$(Quote-Arg $dir) /setowner *$SidAdmins"
  } else {
    Add-Ps "Assert-SafeDir $(Quote-Ps $dir)" { param($d) Assert-SafeDir $d.Dir } @{ Dir = $dir }
  }
  $grants = "*${SidSystem}:(OI)(CI)F *${SidAdmins}:(OI)(CI)F"
  if ($usersRead) { $grants += " *${SidUsers}:(OI)(CI)RX" }
  Add-Native $icaclsExe "$(Quote-Arg $dir) /inheritance:r /grant:r $grants"
  # Read back, not assumed: an explicit entry icacls leaves alone could still let someone write.
  Add-Ps "Assert-ProtectedDir $(Quote-Ps $dir) `$$usersRead" { param($d) Assert-ProtectedDir $d.Dir $d.UsersRead } @{ Dir = $dir; UsersRead = $usersRead }
}
# A file is replaced, not overwritten: one already there may predate the protected folder and carry
# an ACL of its own. The new one has only the folder's.
function Add-ReplaceFile([string]$path, [string]$text, [string]$shownText, [string]$body) {
  $at = Get-Attributes $path
  if ($null -ne $at) {
    if ($at -band ([IO.FileAttributes]::ReparsePoint -bor [IO.FileAttributes]::Directory)) { throw "refusing: $path is a link or a folder. Remove it and run again" }
    Add-Ps "Remove-Item -LiteralPath $(Quote-Ps $path) -Force" { param($d) Remove-Item -LiteralPath $d.Path -Force } @{ Path = $path }
  }
  # UTF-8 without a byte-order mark, as the YAML reader and the key reader expect.
  Add-Ps "[IO.File]::WriteAllText($(Quote-Ps $path), $shownText)" { param($d) [IO.File]::WriteAllText($d.Path, $d.Text) } @{ Path = $path; Text = $text } $body
}

# WHAT A LOCALSYSTEM SERVICE RUNS IS CHECKED BEFORE IT IS REGISTERED. An account that can change
# radiance.exe, a DLL or plugin beside it, or swap a folder above them, runs code as SYSTEM. So every
# file in bin\, libexec\, share\ and the plugin homes, the package folder, and each folder up to the
# drive must be owned by SYSTEM, Administrators or TrustedInstaller and changeable by no one else. A
# link on the way is checked itself, then where it leads (an install -Update manages runs through
# current\). What cannot be read is refused. The permissions are never changed here: that is the
# administrator's decision.
function Get-PathSecurity([string]$path) {
  if ($path -eq [IO.Path]::GetPathRoot($path)) {
    $type = (New-Object IO.DriveInfo $path).DriveType
    if ($type -ne 'Fixed') { throw "its drive is $type, not a fixed local drive" }
  }
  $at = Get-Attributes $path
  if ($null -eq $at) { throw 'it is not there' }
  $link = [bool]($at -band [IO.FileAttributes]::ReparsePoint)
  $sidType = [Security.Principal.SecurityIdentifier]
  $acl = Get-Acl -LiteralPath $path   # a link's own, not its target's
  $sd = [Security.AccessControl.RawSecurityDescriptor]::new($acl.GetSecurityDescriptorBinaryForm(), 0)
  if ($null -eq $sd.DiscretionaryAcl) { throw 'no discretionary access control list' }
  return [pscustomobject]@{
    IsDir = [bool]($at -band [IO.FileAttributes]::Directory)
    IsLink = $link
    Target = $(if ($link) { "$(@((Get-Item -LiteralPath $path -Force).Target)[0])" } else { '' })
    Owner = $acl.GetOwner($sidType).Value
    Rules = @($acl.GetAccessRules($true, $true, $sidType) | ForEach-Object {
      [pscustomobject]@{ Sid = $_.IdentityReference.Value; Allow = ($_.AccessControlType -eq 'Allow'); Rights = [int]$_.FileSystemRights
                         InheritOnly = [bool]($_.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) } })
  }
}
function Get-PathEntries([string]$dir) { return [IO.Directory]::GetFileSystemEntries($dir) }
function Get-SidName([string]$sid) {
  try { return (New-Object Security.Principal.SecurityIdentifier $sid).Translate([Security.Principal.NTAccount]).Value } catch { return $sid }
}
# Why this file or folder is unsafe, or nothing. $content: someone who can add to it or change it
# counts. Otherwise it is a folder above, where only replacing what is below counts (any user may
# add a folder to C:\). A Deny entry is not weighed: an Allow it may cancel is still refused.
function Get-SecurityIssue($s, [bool]$content) {
  $trusted = @('S-1-5-18', 'S-1-5-32-544', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
  if ($s.Owner -notin $trusted) { return "is owned by $(Get-SidName $s.Owner)" }
  $mask = 0x100D0040                                  # delete, delete a child, permissions, owner, generic all
  if ($content) { $mask = $mask -bor 0x40000116 }     # write, append, attributes, generic write
  foreach ($r in $s.Rules) {
    # CREATOR OWNER and OWNER RIGHTS name the owner, who is trusted by now.
    if (-not $r.Allow -or $r.InheritOnly -or $r.Sid -in $trusted -or $r.Sid -in 'S-1-3-0', 'S-1-3-4') { continue }
    if ($r.Rights -band $mask) { return "can be changed by $(Get-SidName $r.Sid)" }
  }
}
function Add-PathIssue([string]$path, [bool]$content, $issues) {
  try {
    $s = Get-PathSecurity $path
    $why = Get-SecurityIssue $s ($content -or $s.IsLink)
  } catch { $s = $null; $why = "cannot be checked: $($_.Exception.Message)" }
  if ($why -and -not $issues.Contains("$path $why")) { $issues.Add("$path $why") }
  return $s
}
# Every folder from the drive down to $path, through any link; the path with its links resolved, or
# nothing when that cannot be told (and $issues says why).
function Resolve-ServicePath([string]$path, $issues) {
  for ($round = 0; $round -lt 32; $round++) {
    if ($path -notmatch '^[A-Za-z]:[\\/]') { $issues.Add("$path cannot be checked: it is not a full path on a local drive"); return }
    $parts = [IO.Path]::GetFullPath($path).TrimEnd('\').Split('\')
    $at = $parts[0] + '\'
    $next = ''
    for ($i = 0; $i -lt $parts.Count; $i++) {
      if ($i) { $at = [IO.Path]::Combine($at, $parts[$i]) }
      $s = Add-PathIssue $at $false $issues
      if (-not $s) { return }
      if (-not $s.IsLink) { continue }
      $t = "$($s.Target)"
      if ($t.StartsWith('\??\')) { $t = $t.Substring(4) }
      if (-not $t) { $issues.Add("$at cannot be checked: it is a link whose target cannot be read"); return }
      if (-not [IO.Path]::IsPathRooted($t)) { $t = [IO.Path]::Combine([IO.Path]::GetDirectoryName($at), $t) }
      $next = [IO.Path]::Combine($t, [string]::Join('\', $parts, $i + 1, $parts.Count - $i - 1))
      break
    }
    if (-not $next) { return $at }
    $path = $next
  }
  $issues.Add("$path cannot be checked: too many links")
}
# $trees with all they hold, and $folders themselves. The first few problems are enough to refuse.
function Get-ServicePathIssues([string[]]$trees, [string[]]$folders) {
  $issues = New-Object System.Collections.Generic.List[string]
  foreach ($f in $folders) {
    $real = Resolve-ServicePath $f $issues
    if ($real) { [void](Add-PathIssue $real $true $issues) }
  }
  $seen = @{}
  foreach ($t in $trees) {
    $real = Resolve-ServicePath $t $issues
    if (-not $real) { continue }
    if ($real -eq [IO.Path]::GetPathRoot($real)) { $issues.Add("$real is a whole drive, not a program folder"); continue }
    $todo = New-Object System.Collections.Generic.Stack[string]
    $todo.Push($real)
    while ($todo.Count -and $issues.Count -lt 5) {
      $p = $todo.Pop()
      if ($seen[$p]) { continue }
      $seen[$p] = $true
      $s = Add-PathIssue $p $true $issues
      if (-not $s) { continue }
      if ($s.IsLink) { $issues.Add("$p is a link inside the program's folders"); continue }
      if (-not $s.IsDir) { continue }
      try { foreach ($e in @(Get-PathEntries $p)) { $todo.Push($e) } }
      catch { $issues.Add("$p cannot be checked: $($_.Exception.Message)") }
    }
  }
  return $issues.ToArray()
}
# What the service at $exe loads code from: its own folder, libexec\ and share\ beside that, and the
# plugin homes. The package folder itself too, where a missing one of these could be added.
function Get-ServiceCode([string]$exe, [string[]]$homes) {
  $dir = [IO.Path]::GetDirectoryName($exe)
  $top = [IO.Path]::GetFullPath([IO.Path]::Combine($dir, '..'))
  $beside = @('libexec', 'share' | ForEach-Object { [IO.Path]::Combine($top, $_) } | Where-Object { Test-Path -LiteralPath $_ })
  $trees = @($dir) + $beside + @($homes | Where-Object { $_ })
  return [pscustomobject]@{ Trees = [string[]]$trees; Folders = [string[]]@($top) }
}
function Format-ServiceIssues([string[]]$issues) {
  return "the service would run as LocalSystem from files another account can change, or that cannot be checked:`n    $($issues -join "`n    ")`n" +
         "  Install from a package an administrator unpacked under $env:ProgramFiles, or correct the permissions yourself (serve.ps1 does not change them)."
}
function Assert-ServiceCode($code) {
  $issues = @(Get-ServicePathIssues $code.Trees $code.Folders)
  if ($issues.Count) { throw "refusing to register the service: $(Format-ServiceIssues $issues)" }
}
# The service's Environment MultiString, in Set-RunEnv's order of precedence: the shell's
# BRILLIANCE_HF_CACHE ($hfCache, a LocalSystem service has none of this shell's variables of its own),
# then the profile's lines and -Env ($envSet), then $serverEnv (-Ppc, RADIANCE_HOME, listener, ...).
# Names are unique case-insensitively; a $null in $serverEnv masks a lower value (console Set-RunEnv
# removes it for radiance), and a masked or empty value is omitted rather than written as NAME=.
function Get-ServiceEnvList($envSet, [string[]]$envOrder, $serverEnv, [string]$mask, [string]$hfCache) {
  $map = [System.Collections.Specialized.OrderedDictionary]::new([StringComparer]::OrdinalIgnoreCase)
  # Keep the card mask first in the printed install command. Assign its final value last.
  $map['HIP_VISIBLE_DEVICES'] = $null
  if ($hfCache) { $map['BRILLIANCE_HF_CACHE'] = $hfCache }
  foreach ($n in $envOrder) { $map[$n] = $envSet[$n] }
  foreach ($n in $serverEnv.Keys) { $map[$n] = $serverEnv[$n] }
  $map['HIP_VISIBLE_DEVICES'] = $mask
  $out = New-Object System.Collections.Generic.List[string]
  foreach ($n in @($map.Keys)) {
    if ($null -ne $map[$n] -and "$($map[$n])" -ne '') { $out.Add("$n=$($map[$n])") }
  }
  return $out.ToArray()
}
# A service that is registered already: the same check, on what the SCM has for it.
function Get-InstalledServiceIssues([string]$key, [string]$configDir) {
  $reg = Get-ItemProperty -LiteralPath $key
  if ("$($reg.ImagePath)" -notmatch '^\s*(?:"([^"]+)"|(.+?\.exe)(?=\s|$))') { return "its program path cannot be read from $key" }
  $exe = "$($Matches[1])$($Matches[2])"
  $homes = @($reg.Environment | Where-Object { $_ -like 'RADIANCE_HOME=*' } | ForEach-Object { $_.Substring(14) -split ';' })
  $code = Get-ServiceCode $exe $homes
  return Get-ServicePathIssues (@($code.Trees) + @($configDir)) $code.Folders
}

# The SCM settings sc.exe cannot make -- failure actions with an explicit "none" (sc.exe's own
# parser drops an empty action, and the SCM repeats the LAST action for every later failure, so a
# list ending in restart restarts forever), the flag that counts a non-zero exit as a failure, and
# the time the SCM waits at shutdown (PRESHUTDOWN) for the drain -- are radiance's own
# --service-config (win\os\service.h), ChangeServiceConfig2W as Brilliance 0.2.2's installer called
# it. This script compiled those calls into PowerShell before; antivirus heuristics flag that
# (issue #7).

# ===================================================================================== -Uninstall
# STOPPED FIRST, THEN DELETED. sc.exe delete alone only marks a running service for deletion: it
# keeps the cards until it exits, and an -Install meanwhile fails with 1072. The stop is the
# engine's drain; a service that has not stopped in -WaitS is reported and left alone -- not
# deleted, and never killed. The key file goes with the service; the YAML and the logs stay.
function Wait-ServiceStopped([string]$name, [int]$timeoutS) {
  $t0 = Get-Date; $next = 10
  for (;;) {
    $s = Get-Service -Name $name -ErrorAction SilentlyContinue
    if (-not $s -or $s.Status -eq 'Stopped') { Write-Host ("     stopped after {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds); return }
    $el = ((Get-Date) - $t0).TotalSeconds
    if ($el -ge $timeoutS) {
      $svcPid = (Get-CimInstance Win32_Service -Filter "Name='$name'" -ErrorAction SilentlyContinue).ProcessId
      throw ("$name is still $($s.Status) after $timeoutS s. It was NOT deleted and NOT killed: a process with work on a GPU is never ended by force. " +
             "Its log says what the drain waits on ($svcDir); brl-stacks $svcPid shows where it waits. Run -Uninstall again once it has stopped.")
    }
    if ($el -ge $next) { Write-Host ("     {0}, {1:N0} s after the stop" -f $s.Status, $el); $next += 10 }
    Start-Sleep -Milliseconds 500
  }
}

if ($Uninstall) {
  if (-not $WhatIf) { Assert-Admin '-Uninstall' }
  $svc = Get-Service -Name $Name -ErrorAction SilentlyContinue
  if (-not $svc) {
    Write-Host "serve: there is no service $Name$(if ($WhatIf) { '; -Uninstall would do nothing' })"
    if (Test-Path -LiteralPath $keyFile) { Write-Host "  (its key file $keyFile is still there; remove it by hand if the service is gone for good)" }
    exit $(if ($WhatIf) { 0 } else { 1 })
  }
  if ($svc.Status -ne 'Stopped') {
    Add-Note "stop it: the engine drains (ends its requests, releases the cards), then exits"
    Add-Native $scExe "stop $Name" @(0, 1062)
    Add-Ps "Wait-ServiceStopped $(Quote-Ps $Name) $WaitS" { param($d) Wait-ServiceStopped $d.Name $d.Wait } @{ Name = $Name; Wait = $WaitS }
  }
  Add-Native $scExe "delete $Name"
  if (Test-Path -LiteralPath $keyFile) {
    Add-Ps "Remove-Item -LiteralPath $(Quote-Ps $keyFile) -Force" { param($d) Remove-Item -LiteralPath $d.Path -Force } @{ Path = $keyFile }
  }
  Add-Note "kept: $svcDir (the YAML and the logs)"
  if ($WhatIf) { Show-Steps '-Uninstall'; exit 0 }
  Write-Host "serve: removing the service $Name"
  Invoke-Steps
  Write-Host "serve: $Name removed; its YAML and logs are still in $svcDir"
  exit 0
}

# ===================================================================================== the profile
# The package (bin\ beside this script) or the source tree (build-win\hip\bin above win\).
$packageEngine = -not $Exe -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'MANIFEST.json') -PathType Leaf)
if ($Exe) {
  if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { throw "-Exe ${Exe}: no such file" }
  $exePath = (Resolve-Path -LiteralPath $Exe).Path
  $bin = Split-Path -Parent $exePath
} else {
  $bin = Join-Path $PSScriptRoot 'bin'
  if (-not (Test-Path (Join-Path $bin 'radiance.exe'))) { $bin = Join-Path $PSScriptRoot '..\build-win\hip\bin' }
  if (-not (Test-Path (Join-Path $bin 'radiance.exe'))) { throw "no radiance.exe beside this script (bin\) or in build-win\hip\bin" }
  $bin = (Resolve-Path $bin).Path
  $exePath = Join-Path $bin 'radiance.exe'
}

# ---- deprecated models (DEPRECATED MODELS above). Radiance refuses each of these too, for its own
# reasons (a retired weight format, a drafter it does not serve); these tables say what was found
# and what replaces it, before a byte is fetched or loaded. A supported file never matches: an
# entry is an exact file or repository name of a container this release does not serve, or a
# header field only those containers carry.
$deprecatedSee = 'See docs/SUPPORT.md (win/SUPPORT.md in a checkout), "Deprecated and unsupported models".'
$inklingInstead = "StillDeadcode/inkling-2-mini-iq4r-v4 (the file inkling-2-mini-iq4r-v4.rad, 14.43 GiB) with the profile inkling2-mini-iqr-v4-1card: .\serve.ps1 inkling2-mini-iqr-v4-1card -Fetch -Bus <bus> fetches and serves it"
$q27Instead = "StillDeadcode/qwen3.8-27b-iqr-v4: qwen3.8-27b-iq4r-l-v4.rad (17.42 GiB) with the profile qwen27-preview (.\serve.ps1 qwen27-preview -Fetch -Bus <bus>), or qwen3.8-27b-iq8r-v4.rad (27.58 GiB) with qwen27-iq8r-1card or qwen27-iq8r-2card"
$fnInstead = "StillDeadcode/qwen3.8-next-flash-iqr-v4 (qwen3.8-next-flash-iqr-v4.rad, 113.32 GiB) with the profile flashnext-2card or flashnext-4card"
$deprecatedModels = @(
  @{ Files = @('deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad'); Repos = @('dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad'); Act = 'warn'
     What = 'the deprecated DeepSeek-V4.1-Flash-1017 UD-IQ1_S container'
     Instead = 'Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD (deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad) and deepseek41-1214-minja.jinja with deepseek41-2card or deepseek41-4card-wave4' }
  @{ Files = @('inkling-2-mini-iq8r.rad'); Repos = @('StillDeadcode/inkling-2-mini-iq8r'); Act = 'refuse'; Since = '0.3.2 (Radiance 2.3)'
     What = "Inkling 2 Mini IQ8R (StillDeadcode/inkling-2-mini-iq8r: int8 routed experts)"; Instead = $inklingInstead }
  @{ Files = @('inkling2-mini-i8-vl-dspark.rad'); Repos = @('gostar77/inkling2-mini-i8-dspark-radiance'); Act = 'refuse'; Since = '0.3.2 (Radiance 2.3)'
     What = "Inkling 2 Mini with DSpark (gostar77/inkling2-mini-i8-dspark-radiance: NVFP4 routed experts and the release's DSpark drafter)"; Instead = $inklingInstead }
  @{ Header = 'inkling2-dspark'; Act = 'refuse'; Since = '0.3.2 (Radiance 2.3)'
     What = "an Inkling 2 Mini container with the release's DSpark drafter (the form of Brilliance 0.3.1's two Inkling profiles)"; Instead = $inklingInstead }
  @{ Files = @('qwen3.8-27b-exl3-6.00bpw-plain.rad'); Repos = @('Hero422/qwen3.8-27b-exl3-turboderp-ladder'); Act = 'refuse'; Since = '0.3.0'
     What = "Brilliance 0.2.2's Qwen3.8-27B EXL3 container"; Instead = $q27Instead }
  @{ Files = @('qwen3.8-27b-fp8.rad'); Repos = @('StillDeadcode/qwen3.8-27b-fp8'); Act = 'refuse'; Since = '0.3.0'
     What = "Brilliance 0.2.2's Qwen3.8-27B FP8 container (block FP8 weights)"; Instead = $q27Instead }
  @{ Files = @('Qwen3.8-27B-FP8'); Repos = @('Qwen/Qwen3.8-27B-FP8'); Act = 'refuse'; Since = '0.3.0'
     What = "Qwen's Qwen3.8-27B-FP8 checkpoint (block FP8 weights)"; Instead = $q27Instead }
  @{ Files = @('qwen3.8-next-flash-fp8-iq4r-moe.rad', 'qwen3.8-next-flash-uncensored-fp8-iq4r-moe.rad')
     Repos = @('StillDeadcode/qwen3.8-next-flash-fp8-iq4r-moe', 'StillDeadcode/qwen3.8-next-flash-uncensored-fp8-iq4r-moe'); Act = 'refuse'; Since = '0.3.0'
     What = "Brilliance 0.2.2's Qwen3.8-Flash-Next FP8/IQ4R container"; Instead = $fnInstead }
  @{ Files = @('glm-5.3-flash-mxfp4.rad'); Repos = @('eniga/GLM-5.3-Flash-radiance-MXFP4'); Act = 'refuse'; Since = '0.3.0'
     What = "Brilliance 0.2.2's GLM-5.3-Flash MXFP4 container"; Instead = "glm53-flash-iqr-v4.rad from animusnull/glm-5.3-flash-iqr-v4, with the profile glm53-flash-4card (four cards)" }
  @{ Files = @('gemma4-26b-a4b-dflash-fp8.rad'); Repos = @('StillDeadcode/gemma4-26b-a4b-dflash-fp8'); Act = 'refuse'; Since = '0.3.0'
     What = "Brilliance 0.2.2's Gemma 4 26B-A4B FP8 container"; Instead = "no Gemma 4 26B-A4B profile; the profiled Gemma 4 models are keptn/gemma4-31b-a4 (gemma4-31b-1card) and keptn/gemma4-12b-i8g (gemma4-12b-1card)" }
  @{ Header = 'block-fp8'; Act = 'refuse'; Since = '0.3.0'
     What = 'a block-FP8 checkpoint (E4M3 weights under a scale a 128 x 128 block)'; Instead = "the model's published IQ8R or IQR-V4 .rad, or a conversion with an IQ8R recipe (bin\rad-convert.exe, share\radiance\recipes)" }
  @{ Header = 'rad-version'; Act = 'refuse'; Since = '0.3.0'
     What = 'a .rad container of an older format version (this build reads version 2 only)'; Instead = "the model's current container from its repository, or a fresh conversion with bin\rad-convert.exe" }
  @{ Files = @('deepseek-v4.1-flash-1017-exl3-2.25bpw.rad'); Repos = @('mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad'); Act = 'refuse'; Since = '0.3.3 (Radiance 2.4)'
     What = "mikoskinen's EXL3 DeepSeek-V4.1-Flash-1017 container (mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad: its routed experts use radiance-exl3's format-14 encoding, which Radiance 2.4 removed)"
     Instead = 'Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD (deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad, 251.94 GiB) with deepseek41-2card or deepseek41-4card-wave4' }
)
# The profiles this release no longer ships, by name, and what replaces each.
$removedProfiles = @{
  'inkling2-mini-1card'        = "it was removed in Brilliance 0.3.2: Radiance 2.3 no longer serves its model, Inkling 2 Mini IQ8R (StillDeadcode/inkling-2-mini-iq8r). Use instead $inklingInstead."
  'inkling2-mini-dspark-1card' = "it was removed in Brilliance 0.3.2: Radiance 2.3 no longer serves its model, Inkling 2 Mini with DSpark (gostar77/inkling2-mini-i8-dspark-radiance). Use instead $inklingInstead."
}
$old022 = "is a Brilliance 0.2.2 profile; 0.2.2's containers do not load in this version, and its .psd1 profiles are now YAML files in profiles\."
foreach ($n in 'qwen3.8-27b-exl3', 'qwen3.8-27b-fp8', 'qwen3.8-27b-iq8r') { $removedProfiles[$n] = "it $old022 Use instead $q27Instead." }
foreach ($n in 'flashnext', 'flashnext-standard', 'flashnext-uncensored') { $removedProfiles[$n] = "it $old022 Use instead StillDeadcode/qwen3.8-next-flash-iqr-v4 (113.32 GiB) with the profile flashnext-2card (two cards)." }
foreach ($n in 'flashnext-tp4', 'flashnext-tp2x2') { $removedProfiles[$n] = "it $old022 Use instead StillDeadcode/qwen3.8-next-flash-iqr-v4 (113.32 GiB) with the profile flashnext-4card (four cards)." }
$removedProfiles['deepseek41'] = "it $old022 Use instead the profile deepseek41-2card, with Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD (deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad)."
foreach ($n in 'deepseek41-4card', 'deepseek41-4card-heat', 'deepseek41-4card-b32') {
  $removedProfiles[$n] = 'The 16 GiB DeepSeek pool was retired. Choose deepseek41-4card-wave4 (52 GiB, DSpark) or deepseek41-4card-heat36 (42 GiB, BF16).'
}
foreach ($n in 'deepseek41-tp4', 'deepseek41-tp2x2') { $removedProfiles[$n] = "it $old022 Use instead the profile deepseek41-4card-wave4, with Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD (deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad)." }
$removedProfiles['glm53-flash-tp4'] = "it $old022 GLM-5.3-Flash is served from glm53-flash-iqr-v4.rad (animusnull/glm-5.3-flash-iqr-v4) with the profile glm53-flash-4card."
$removedProfiles['gemma4-26b-a4b-fp8'] = "it $old022 There is no Gemma 4 26B-A4B profile; the profiled Gemma 4 models are gemma4-31b-1card and gemma4-12b-1card."
# The profiles removed in 0.4.1, measurement variants and duplicates whose models still load: name =
# (what replaces it, why it went). SUPPORT.md's "Profiles removed in 0.4.1" table lists the same.
$removed041See = 'See docs/SUPPORT.md (win/SUPPORT.md in a checkout), "Profiles removed in 0.4.1".'
$removed041 = [ordered]@{
  'qwen27-8k-plain'               = @('qwen27-preview with -Draft off', 'it was a bring-up baseline, plain decoding at 8K')
  'qwen4-35b-1card-df2-nodraft'   = @('qwen4-35b-1card-df2 with -Draft off', 'it was a comparison copy with the drafter off')
  'qwen4-35b-1card-df2-ngram-ram' = @('qwen4-35b-1card-df2; for a pinned n-gram table, set ngram-placement: ram in a copy', 'it was a measurement copy: the same output with about 26 GiB more host memory')
  'flashnext-2card-fast'          = @('flashnext-2card; for the lossy wire, set tp-wire: wht6 in a copy', 'its lossy wire (wht6) with SDMA was experimental, and its decode gain was within noise')
  'hy4-4card-dfly'                = @('hy4-4card-m410, or hy4-4card-dfly-u4 with -Model naming the u3 file', "it was hy4-4card-dfly-u4's settings with the u3 file")
  'hy4-2card-u4'                  = @('hy4-2card-m300, or hy4-2card (u3, faster than u4 on two cards)', 'u4 on two cards was the slowest Hy4 layout')
  'hy4-2card-dfly'                = @('hy4-2card-m300 (the EXL3 m300 file with the DFly2 drafter, faster), or hy4-2card (u3, drafting off)', 'the m300 profile replaced u3 with DFly2 on two cards')
  'ernie55-4card-iq3rs'           = @('ernie55-4card-iq3rs-ppc-dspark or ernie55-4card-iq3rs-dspark, with -Draft off for no drafting', 'it was a drafting-off measurement copy')
  'ernie55-4card-iq3rs-b32'       = @('ernie55-4card-iq3rs-ppc-dspark or ernie55-4card-iq3rs-dspark, with -Draft off for no drafting', 'it was a drafting-off measurement copy')
  'ernie55-4card-iq3rs-dspark-b32' = @('ernie55-4card-iq3rs-ppc-dspark (faster) or ernie55-4card-iq3rs-dspark', 'it was a one-process measurement copy')
  'ernie55-4card-b32-dspark'      = @('ernie55-4card (DSpark was slower on this container)', 'it was a measurement copy')
  'ministral3-3b-1card-vision'    = @('ministral3-3b-1card, which reads pictures too', 'it was a duplicate of ministral3-3b-1card')
}
foreach ($n in $removed041.Keys) {
  $removedProfiles[$n] = "it was removed in Brilliance 0.4.1: $($removed041[$n][1]); its model still loads.`n  Use instead: $($removed041[$n][0])."
}

# A .rad's header, read without loading: magic, format version, architecture and the metadata's
# string values (abi\rad_format.h: RadFileHeader, then RadFileKV of 24 bytes each). $null when the
# file cannot be read or does not hold together; radiance's own reader says why.
function Read-RadHeader([string]$path) {
  try { $fs = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite) } catch { return $null }
  try {
    $len = [uint64]$fs.Length
    if ($len -lt 232) { return $null }
    $br = New-Object IO.BinaryReader($fs)
    $h = @{ Magic = $br.ReadUInt32(); Version = $br.ReadUInt32(); Arch = ''; Meta = @{} }
    if ($h.Magic -ne 0x31444152 -or $h.Version -ne 2) { return $h }
    $null = $br.ReadUInt64()
    $archOff = $br.ReadUInt64()
    $fs.Position = 56
    $strOff = $br.ReadUInt64(); $strBytes = $br.ReadUInt64(); $metaOff = $br.ReadUInt64(); $metaCount = $br.ReadUInt64()
    if ($strBytes -eq 0 -or $strBytes -gt 64MB -or $strOff + $strBytes -gt $len -or $metaCount -gt 1000000 -or
        $metaOff + $metaCount * 24 -gt $len) { return $null }
    $fs.Position = [int64]$strOff
    $blob = $br.ReadBytes([int]$strBytes)
    $str = {
      param([uint64]$o)
      if ($o -ge [uint64]$blob.Length) { return '' }
      $e = [Array]::IndexOf($blob, [byte]0, [int]$o)
      if ($e -lt 0) { return '' }
      return [Text.Encoding]::UTF8.GetString($blob, [int]$o, $e - [int]$o)
    }
    $h.Arch = & $str $archOff
    $fs.Position = [int64]$metaOff
    for ($i = [uint64]0; $i -lt $metaCount; $i++) {
      $k = $br.ReadUInt64(); $t = $br.ReadUInt32(); $null = $br.ReadUInt32(); $v = $br.ReadUInt64()
      if ($t -eq 2) { $h.Meta[(& $str $k)] = (& $str $v) }   # RAD_P_STR
    }
    return $h
  } catch { return $null } finally { $fs.Dispose() }
}
# A checkpoint folder's config.json states block FP8: quant_method fp8 with a 128 x 128 block.
function Test-BlockFp8Folder([string]$dir) {
  $cfg = Join-Path $dir 'config.json'
  if (-not (Test-Path -LiteralPath $cfg -PathType Leaf)) { return $false }
  try { $j = [IO.File]::ReadAllText($cfg) | ConvertFrom-Json } catch { return $false }
  foreach ($q in @($j.quantization_config, $j.text_config.quantization_config)) {
    if (-not $q) { continue }
    $blk = @($q.weight_block_size)
    if ("$($q.quant_method)" -eq 'fp8' -and $blk.Count -eq 2 -and "$($blk[0])" -eq '128' -and "$($blk[1])" -eq '128') { return $true }
  }
  return $false
}
# What a model: value (a file, a folder or a repository id) is, when this release does not serve it:
# the entry and how it was recognised; $null otherwise.
function Find-DeprecatedModel([string]$m) {
  $m = $m.Trim().Trim('"', "'").TrimEnd('/', '\')
  if (-not $m) { return $null }
  $segs = @($m -split '[\\/]' | Where-Object { $_ })
  $leaf = $segs[-1]
  $tail = if ($segs.Count -ge 2) { $segs[-2] + '/' + $segs[-1] } else { '' }
  foreach ($e in $deprecatedModels) {
    if ($e.Files -and ($e.Files -contains $leaf)) { return [pscustomobject]@{ Entry = $e; By = "its name, $leaf" } }
    if ($e.Repos -and $tail -and ($e.Repos -contains $tail)) { return [pscustomobject]@{ Entry = $e; By = "its Hugging Face repository, $tail" } }
  }
  $full = $null
  try { $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($m) } catch { }
  if (-not $full) { return $null }
  $byHeader = { param($k) $deprecatedModels | Where-Object { $_.Header -eq $k } | Select-Object -First 1 }
  if (Test-Path -LiteralPath $full -PathType Leaf) {
    $h = Read-RadHeader $full
    if (-not $h -or $h.Magic -ne 0x31444152) { return $null }
    if ($h.Version -ne 2) { return [pscustomobject]@{ Entry = (& $byHeader 'rad-version'); By = "its header, .rad format version $($h.Version)" } }
    if ($h.Arch -eq 'inkling2' -and $h.Meta['draft.model_type'] -eq 'inkling2_dspark') {
      return [pscustomobject]@{ Entry = (& $byHeader 'inkling2-dspark'); By = 'its header, architecture inkling2 with draft.model_type inkling2_dspark' }
    }
  } elseif (Test-Path -LiteralPath $full -PathType Container) {
    if (Test-BlockFp8Folder $full) { return [pscustomobject]@{ Entry = (& $byHeader 'block-fp8'); By = 'its config.json, quant_method fp8 with weight_block_size [128, 128]' } }
  }
  return $null
}
function Format-Deprecated($hit, [string]$label) {
  $e = $hit.Entry
  $since = if ($e.Since) { ", which Brilliance has not served since $($e.Since)" } else { '' }
  return "$label is $($e.What)$since (recognised by $($hit.By)).`n  Use instead: $($e.Instead).`n  $deprecatedSee"
}
# The profile's models: entries and each one's model: value, in a block layout (a flow mapping is
# left to radiance).
function Get-ProfileModels([string[]]$text) {
  $out = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $cur = $null; continue }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') { $cur = $Matches[1] }
    elseif ($cur -and $l -match '^\s{3,}model\s*:\s*(.*?)\s*(\s#.*)?$' -and $Matches[1]) {
      $out += [pscustomobject]@{ Name = $cur; Model = $Matches[1] }
    }
  }
  return $out
}

# The user's own profiles (user\profiles) come before the distributed profiles. A private checkout
# may also hold the test machine's bus-32 variants, which stay out of the package.
function Find-BrlProfile([string]$Name) {
  # Older scripts used a subfolder. Its Hy4 layout was text-only.
  if ($Name -match '^experimental[\\/]([a-z0-9][a-z0-9._-]*)$') {
    $Name = $Matches[1]
    if ($Name -eq 'hy4-2card-m300-batch2048') { $Name += '-legacy' }
  }
  $mine = Join-Path $userDir "profiles\$Name.yaml"
  $packaged = Join-Path $PSScriptRoot "profiles\$Name.yaml"
  if (Test-Path -LiteralPath $mine -PathType Leaf) {
    if (Test-Path -LiteralPath $packaged -PathType Leaf) { Write-Host "serve: profile $Name is your copy, $mine; the packaged one of that name is not used" }
    return $mine
  }
  if (Test-Path -LiteralPath $packaged -PathType Leaf) { return $packaged }
  $red = Join-Path $PSScriptRoot "profiles\red\$Name.yaml"
  if (Test-Path -LiteralPath $red -PathType Leaf) { return $red }

}

$yaml = if (Test-Path -LiteralPath $Profile -PathType Leaf) { $Profile } else { Find-BrlProfile $Profile }
if (-not $yaml -and $Profile -eq [IO.Path]::GetFileName($Profile)) {
  # Use the current names for Mistral profiles published under the earlier names.
  $renamedProfiles = @{
    'mistral-medium-35-4card-b32'            = 'mistral-medium-35-4card'
    'mistral-medium-35-4card-b32-eagle'      = 'mistral-medium-35-4card-eagle'
    'mistral-medium-35-4card-b32-q4ks-eagle' = 'mistral-medium-35-4card-q4ks-eagle'
    'mistral-medium-35-4card-b32-vision'     = 'mistral-medium-35-4card-vision'
  }
  $renamed = $renamedProfiles[$stem]
  if ($renamed) {
    $yaml = Find-BrlProfile $renamed
    if (-not $yaml) { throw "no profile '$Profile': it was renamed to '$renamed'" }
    Write-Host "serve: profile '$Profile' was renamed to '$renamed'; using $yaml"
  }
}
if (-not $yaml) {
  $goneKey = $stem -replace '\.psd1$', ''
  $gone = $removedProfiles[$goneKey]
  if ($gone) { throw "no profile '$Profile': $gone`n  $(if ($removed041.Contains($goneKey)) { $removed041See } else { $deprecatedSee })" }
  throw "no profile '$Profile' (looked for a file, and for profiles\$Profile.yaml)"
}
$yaml = (Resolve-Path $yaml).Path

$lines = [IO.File]::ReadAllLines($yaml)

# Match the settings, since Desktop can copy the profile under another name.
if (($lines -match '^\s+deepseek-v4\.1-flash:\s*$') -and ($lines -match '^\s+tp:\s*4\s*$') -and
    ($lines -match '^\s+host-pool-mib:\s*(32768|36864|43008|45056|53248)\s*$')) {
  if ($lines -match '^\s+host-pool-mib:\s*32768\s*$') {
    if ($lines -match '^\s+model:.*deepseek-v4\.1-flash-1214-tp4-phaseb-b5-mxfp4\.rad') {
      Write-Host 'DeepSeek TP4 V2 32 GiB host pool. Allow 78 GiB available RAM.'
    }
  } elseif ($lines -match '^\s+host-pool-mib:\s*43008\s*$') {
    Write-Host 'DeepSeek TP4 42 GiB host pool. Allow 80 GiB available RAM.'
  } elseif ($lines -match '^\s+host-pool-mib:\s*53248\s*$') {
    Write-Host 'DeepSeek TP4 52 GiB host pool. Allow 90 GiB available RAM.'
  } elseif ($lines -match '^\s+host-pool-mib:\s*45056\s*$') {
    Write-Host 'DeepSeek TP4 44 GiB host pool. Allow 90 GiB available RAM.'
  } else {
    Write-Host 'DeepSeek TP4 36 GiB host pool. Allow 98 GiB available RAM.'
  }
}

# This routing profile ships with the YAML. Check it before any model transfer.
# Desktop writes the absolute path in a tuned copy. Fleet resolves the original beside its YAML.
$expertFiles = @()
foreach ($line in $lines) {
  if ($line -match '^\s+expert-profile:\s*(?:"([^"]+)"|''([^'']+)''|([^#''"]+?))\s*(?:#.*)?$') {
    $expertPath = ([string]$Matches[1] + [string]$Matches[2] + [string]$Matches[3]).Trim()
    if (-not $expertPath) { continue }
    if (-not [IO.Path]::IsPathRooted($expertPath)) {
      $expertPath = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $yaml) $expertPath))
    }
    $expertFiles += [pscustomobject]@{ Line = $line; Path = $expertPath }
    Write-Host "serve: using expert recording $expertPath"
    if (-not (Test-Path -LiteralPath $expertPath -PathType Leaf)) {
      throw "Missing expert-profile for $yaml at $expertPath. Restore the file from the matching package."
    }
  }
}

# ---- the listener and the key, as asked: for radiance's own YAML reader (core\fleet\config.cpp),
# which applies them over the profile's server: block. The profile itself is what radiance reads,
# and rereads on a reload. Every one is named here, an unasked one as $null (unset for radiance), so
# a value left in this shell from elsewhere does not apply.
$serverEnv = [ordered]@{ BRILLIANCE_SERVER_HOST = $null; BRILLIANCE_SERVER_PORT = $null; BRILLIANCE_SERVER_API_KEY = $null
                         BRILLIANCE_DEVICE = $null; BRILLIANCE_SERVER_KERNELS = $null; BRILLIANCE_MODEL_SPECULATION = $null
                         BRILLIANCE_MODEL_PATH = $null; BRILLIANCE_MODEL_NAME = $null; BRILLIANCE_PPC = $null
                         BRILLIANCE_MODEL_DRAFT = $null; BRILLIANCE_MODEL_SIDECAR = $null; BRILLIANCE_MODEL_TEMPLATE = $null
                         BRILLIANCE_MODEL_ADAPTER = $null }
$serverFrom = @{ BRILLIANCE_SERVER_HOST = '-Listen'; BRILLIANCE_SERVER_PORT = '-Port'; BRILLIANCE_SERVER_API_KEY = '-ApiKey'
                 BRILLIANCE_DEVICE = '-Cpu'; BRILLIANCE_SERVER_KERNELS = '-Cpu'; BRILLIANCE_MODEL_SPECULATION = '-Cpu'
                 BRILLIANCE_MODEL_PATH = $(if ($Fetch -and -not $Model) { '-Fetch' } else { '-Model' }); BRILLIANCE_MODEL_NAME = '-ModelName'
                 BRILLIANCE_PPC = '-Ppc'; BRILLIANCE_MODEL_DRAFT = $(if ($Draft) { '-Draft and the drafter check' } else { 'the drafter check' })
                 BRILLIANCE_MODEL_SIDECAR = $(if ($Sidecar) { '-Sidecar and the sidecar check' } else { 'the sidecar check' })
                 BRILLIANCE_MODEL_TEMPLATE = 'the chat template check'; BRILLIANCE_MODEL_ADAPTER = 'the Looper adapter check' }
if ($Cpu) {
  # Process per card divides the pinned memory of cards: with none, there is nothing to divide.
  if ($Ppc -or ($lines -match '^\s*process-per-card:\s*(true|on|1)\b')) {
    $serverEnv['BRILLIANCE_PPC'] = '0'; $serverFrom['BRILLIANCE_PPC'] = '-Cpu'
    Write-Host 'serve: process per card is for cards; -Cpu serves in one process'
  }
} elseif ($Ppc) { $serverEnv['BRILLIANCE_PPC'] = '1' }
if ($Listen) { $serverEnv['BRILLIANCE_SERVER_HOST'] = $Listen }
if ($Port -gt 0) { $serverEnv['BRILLIANCE_SERVER_PORT'] = "$Port" }
if ($ApiKey) {
  if ($ApiKey -ne 'off' -and $ApiKey -notmatch '^env:[A-Za-z_][A-Za-z0-9_]*$') {
    throw "-ApiKey takes 'off', 'env:NAME' or 'file:PATH' (a key itself does not belong on a command line)"
  }
  $serverEnv['BRILLIANCE_SERVER_API_KEY'] = $ApiKey
}
# What settings.json gave (SETTINGS above) is named as its source in radiance's startup report.
foreach ($n in $settingsFrom.Keys) { $serverFrom[$n] = $settingsFrom[$n] }
if ($settingsHfCache) { $serverEnv['BRILLIANCE_HF_CACHE'] = $settingsHfCache; $serverFrom['BRILLIANCE_HF_CACHE'] = 'settings.json model_dir' }
$helperDir = Split-Path -Parent $settingsLib
. (Join-Path $helperDir 'activation.ps1')
$catalogPath = if ((Split-Path -Leaf $helperDir) -eq 'brilliance') { Join-Path $helperDir 'package.tsv' }
               else { Join-Path $PSScriptRoot 'cmake\package.tsv' }
$catalog = Import-Csv -LiteralPath $catalogPath -Delimiter "`t" -Encoding UTF8
$selection = Select-BrlActivation $lines $catalog ([bool]$Cpu)
if ($Cpu) {
  $serverEnv['BRILLIANCE_DEVICE'] = 'host'
  $serverEnv['BRILLIANCE_SERVER_KERNELS'] = 'libavx,libref'
  $serverEnv['BRILLIANCE_MODEL_SPECULATION'] = 'off'
  Assert-BrlCpuKernels $selection.Stock $bin $env:RADIANCE_HOME
}
if ($ModelName) { $serverEnv['BRILLIANCE_MODEL_NAME'] = $ModelName }
if ($Model) {
  $m = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Model)
  if (-not (Test-Path -LiteralPath $m)) { throw "-Model ${Model}: no such file or folder" }
  $serverEnv['BRILLIANCE_MODEL_PATH'] = $m
}

# A RADIANCE_HOME left in the environment (another Radiance, an older build) replaces this package's own
# plugin home for every profile, and nothing else would say so.
if ($env:RADIANCE_HOME) {
  $own = (Resolve-Path -LiteralPath (Join-Path $bin '..')).Path.TrimEnd('\') + '\'
  $foreign = @("$env:RADIANCE_HOME" -split ';' | Where-Object { $_ } | Where-Object {
    $full = try { [IO.Path]::GetFullPath($_) } catch { $_ }
    -not "$full\".StartsWith($own, [StringComparison]::OrdinalIgnoreCase) })
  if ($foreign.Count) {
    Write-Host "serve: WARNING: RADIANCE_HOME is set ($env:RADIANCE_HOME), so plugins load from $($foreign -join '; ') and not from this Brilliance's own share\radiance. Clear it (Remove-Item Env:RADIANCE_HOME here, and under Windows' environment variables) unless you meant it."
  }
}

# ---- the cards
# HIP's devices, asked of the HIP runtime by radiance --list-cards in a process of its own that exits
# straight after (device count, PCI ids and the integrated flag; no context, memory or queue on any
# card). -Whole clears HIP_VISIBLE_DEVICES for it, so the indices are HIP's whole numbering (what -Bus
# and -Device translate to); without it the caller's mask stands, so cards it hides are not asked
# about at all (HIP_VISIBLE_DEVICES=-1: none), and each index is the card's place among those shown.
# BRILLIANCE_SERVE_TEST_DEVICES replaces the question in win\tests (the whole table,
# INDEX:BUS:INTEGRATED,...; 'none' for a machine with no HIP), so those tests touch no card.
# The probe has a time limit (BRILLIANCE_SERVE_HIP_TIMEOUT_S, 60 s): past it the launch stops with
# an error naming the probe's process, which is left running, never ended by force.
$script:hipProbeFatal = $false
function Get-HipDevices([switch]$Whole) {
  # The runtime selector as first read, before even a test's table (THE RUNTIME SELECTOR above).
  Assert-BrlSelector
  $fake = $env:BRILLIANCE_SERVE_TEST_DEVICES
  if ($fake) {
    if ($fake -eq 'none') { throw 'no HIP runtime (BRILLIANCE_SERVE_TEST_DEVICES=none)' }
    $all = @($fake -split ',' | ForEach-Object {
      $f = $_ -split ':'
      if ($SwitchCheck -and $f[2] -notin '0','1') { throw 'Unknown HIP device type.' }
      [pscustomobject]@{ Index = [int]$f[0]; Bus = [int]$f[1]; Integrated = ($f[2] -eq '1') }
    })
    $m = $env:HIP_VISIBLE_DEVICES
    if ($Whole -or -not $m) { return $all }
    # as HIP does: the listed indices in order, renumbered from 0, up to the first it cannot use
    $shown = @()
    foreach ($t in ($m -split ',')) {
      $i = 0
      if (-not [int]::TryParse($t.Trim(), [ref]$i)) { break }
      $d = @($all | Where-Object { $_.Index -eq $i })
      if (-not $d.Count) { break }
      $shown += [pscustomobject]@{ Index = $shown.Count; Bus = $d[0].Bus; Integrated = $d[0].Integrated }
    }
    return $shown
  }
  $testProbe = $env:BRILLIANCE_SERVE_TEST_HIP_PROBE
  if (-not $testProbe -and -not (Test-Path -LiteralPath (Join-Path $bin 'amdhip64_7.dll'))) { throw "no HIP runtime beside radiance ($bin)" }
  # How long the probe may take (BRILLIANCE_SERVE_HIP_TIMEOUT_S, whole seconds). It answers in a
  # second or two; a graphics driver that is busy (a game holding a card) can stall it inside
  # hipGetDeviceCount with no end, and a launch must not hang on that silently.
  $limitS = 60
  $t = $env:BRILLIANCE_SERVE_HIP_TIMEOUT_S
  if ($t) {
    if (-not [int]::TryParse($t.Trim(), [ref]$limitS) -or $limitS -lt 1 -or $limitS -gt 3600) {
      $script:hipProbeFatal = $true
      throw "BRILLIANCE_SERVE_HIP_TIMEOUT_S='$t': the seconds the card probe may take, a whole number from 1 to 3600"
    }
  }
  # The probe is radiance itself (radiance --list-cards, win\device\list_cards.h), which asks HIP for
  # the count, each device's PCI id and its integrated flag, and nothing else. It used to be a
  # hidden PowerShell compiling those three calls into itself, which antivirus heuristics read as a
  # loader (issue #7). BRILLIANCE_SERVE_TEST_HIP_PROBE (win\tests only) names a program run in its
  # place with the same arguments, so a test can stand in one that stalls or answers without
  # loading the HIP runtime.
  $probeExe = if ($testProbe) { $testProbe } else { $exePath }
  # It is started through the shell (Start-Process with no redirection), which hands it this
  # environment and none of this process's handles: one left running must not hold a caller's pipe
  # (serve.ps1 ... | Tee, a test's 2>&1) open after this script has exited. It writes its answer to
  # a file in this process's temp folder (a .part renamed when whole), and one that answers after
  # this process has gone deletes it instead (--for-pid).
  # The shell start runs with SEE_MASK_NOZONECHECKS=1 (issue #22): a package unpacked with Explorer
  # from a downloaded ZIP marks radiance.exe as from the internet, and the shell's zone check then
  # opens "Open File - Security Warning". In a hidden PowerShell (the validation kit's, Desktop's,
  # any -WindowStyle Hidden caller) that dialog is created hidden as well, and the start waits on it
  # forever, before the time limit below begins. Every other start of radiance (the server through
  # cmd, & radiance) makes no zone check; this one now matches them.
  $outFile = Join-Path ([IO.Path]::GetTempPath()) ("brilliance-hip-probe-$PID-" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.txt')
  $savedMask = [Environment]::GetEnvironmentVariable('HIP_VISIBLE_DEVICES', 'Process')
  $savedZone = [Environment]::GetEnvironmentVariable('SEE_MASK_NOZONECHECKS', 'Process')
  $p = $null
  try {
    if ($Whole) { Set-BrlProcessEnv 'HIP_VISIBLE_DEVICES' $null }
    [Environment]::SetEnvironmentVariable('SEE_MASK_NOZONECHECKS', '1', 'Process')
    try {
      $p = Start-Process -FilePath $probeExe -ArgumentList "--list-cards --out `"$outFile`" --for-pid $PID" -WindowStyle Hidden -PassThru
    } finally { Set-BrlProcessEnv 'SEE_MASK_NOZONECHECKS' $savedZone }
    # Its handle now, so the exit code can still be read after the probe has gone.
    try { $null = $p.Handle } catch { }
    if (-not $p.WaitForExit($limitS * 1000)) {
      # Never ended by force: it has the HIP runtime loaded, and ending a process inside the graphics
      # driver can leave the cards unusable until Windows restarts. It ends when the driver answers.
      $script:hipProbeFatal = $true
      if ($estimating) {
        Write-Host "serve: GPU inventory is still waiting for the driver (PID $($p.Id))."
        # Keep Desktop's operation slot while the helper still has HIP open.
        $p.WaitForExit()
        Remove-Item -LiteralPath $outFile, "$outFile.part" -Force -ErrorAction SilentlyContinue
        throw 'the HIP runtime did not answer in time while listing the cards'
      }
      throw ("the HIP runtime did not answer within $limitS s while listing the cards (helper pid $($p.Id), left running). " +
             "The graphics driver may be busy: another program (a game, another GPU app) may be holding a card. " +
             "Close it or restart Windows, then try again. (BRILLIANCE_SERVE_HIP_TIMEOUT_S sets the limit.)")
    }
    $probeRc = $null
    try { $probeRc = $p.ExitCode } catch { }
    $o = @()
    if (Test-Path -LiteralPath $outFile) { $o = @([IO.File]::ReadAllLines($outFile) | Where-Object { $_ -ne '' }) }
  } finally {
    Set-BrlProcessEnv 'HIP_VISIBLE_DEVICES' $savedMask
    # A probe left running writes nothing once this process has gone (above).
    if (-not $script:hipProbeFatal) {
      Remove-Item -LiteralPath $outFile, "$outFile.part" -Force -ErrorAction SilentlyContinue
    }
  }
  # Exit 2 with no answer: radiance refused to start (settings.ps1, Get-BrlProbeRefusal). That stops the
  # launch whatever was asked, as a stalled probe does: the server would be refused the same way.
  if ($probeRc -eq 2 -and -not $o.Count) { throw (Get-BrlProbeRefusal $probeExe) }
  $devs = @(); $count = -1
  foreach ($l in $o) {
    if ($l -match '^error (.*)$') { throw "the HIP runtime answered $($Matches[1])" }
    if ($l -match '^count (\d+)$') { $count = [int]$Matches[1] }
    if ($l -match '^device (\d+) [0-9a-fA-F]+:([0-9a-fA-F]+):\S* (-?\d+)$') {
      if ($SwitchCheck -and $Matches[3] -notin '0','1') { throw 'Unknown HIP device type.' }
      $devs += [pscustomobject]@{ Index = [int]$Matches[1]; Bus = [Convert]::ToInt32($Matches[2], 16); Integrated = ($Matches[3] -eq '1') }
    }
  }
  if ($count -lt 0 -or $devs.Count -ne $count) { throw "the HIP runtime's devices could not be read ($(($o | Select-Object -First 3) -join ' / '))" }
  return $devs
}
# A bus as Windows shows it (decimal, Device Manager's "PCI bus 3"), as hex with 0x, or a whole PCI
# address as radiance's log prints it (0000:20:00.0, hex).
function ConvertTo-Bus([string]$t) {
  if ($t -match '^\d+$') { return [int]$t }
  if ($t -match '^0x([0-9a-fA-F]+)$') { return [Convert]::ToInt32($Matches[1], 16) }
  if ($t -match '^(?:[0-9a-fA-F]{4}:)?([0-9a-fA-F]{2}):[0-9a-fA-F]{2}\.[0-7]$') { return [Convert]::ToInt32($Matches[1], 16) }
  throw "-Bus '$t': a PCI bus is a decimal number as Windows shows it (3), hex with 0x (0x20), or a PCI address as radiance logs it (0000:20:00.0)"
}
function Format-Bus($d) {
  $s = "PCI bus $($d.Bus) ($('0x{0:x2}' -f $d.Bus))"
  if ($d.Integrated) { $s += ', integrated' }
  return $s
}

$busList = @($Bus -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { ConvertTo-Bus $_ })
$devList = @($Device -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })
$callerMask = [Environment]::GetEnvironmentVariable('HIP_VISIBLE_DEVICES', 'Process')
# No -Bus, -Device or HIP_VISIBLE_DEVICES: settings.json's cards for the profile's card count (its
# largest tp), as -Bus would name them. Plain -Check skips these, Desktop switch checks do not.
$busFromSettings = $false
$checkCards = -not $Cpu -and (-not $Check -or $SwitchCheck)
$useSavedCards = $checkCards -and -not $busList.Count -and -not $devList.Count -and -not $callerMask
if ($SwitchCheck -or $useSavedCards) {
  $needCards = 1
  foreach ($l in $lines) { if ($l -match '^\s+tp\s*:\s*(\d+)') { $needCards = [Math]::Max($needCards, [int]$Matches[1]) } }
}
if ($useSavedCards) {
  $sb = Get-BrlCardsFor $settings $needCards
  if ($null -ne $sb) {  # A single saved bus 0 is a selection too.
    $busList = @($sb)
    $busFromSettings = $true
    $fromSettings.Add("cards $($busList -join ',') for $needCards card$(if ($needCards -gt 1) { 's' }) (settings.json)")
  }
}
if ($fromSettings.Count) { Write-Host "serve: settings: $($fromSettings -join '; ')" }
# -Bus and -Device need HIP's whole numbering; with neither, the caller's mask (if any) stands and
# only what it shows is asked about. Plain -Check asks HIP only for -Bus.
$whole = ($busList.Count -gt 0) -or ($devList.Count -gt 0) -or -not $callerMask
$devs = $null; $devsWhy = 'not asked (-Check)'
# -Cpu: the HIP runtime is not asked anything, here or by radiance.
if ($checkCards -or $busList.Count) {
  # A probe that stalled stops the launch whatever was asked (radiance would stall the same way), as
  # do a time limit that cannot be read and a refused selector or radiance start.
  try { $devs = @(Get-HipDevices -Whole:$whole) } catch { if ($script:hipProbeFatal -or $script:BrlStartRefused) { throw }; $devsWhy = $_.Exception.Message }
}
$mask = $callerMask; $how = ''
if ($Cpu) {
  $mask = '-1'; $how = '-Cpu'
} elseif ($busList.Count -gt 0) {
  if ($null -eq $devs) { throw "-Bus needs the HIP runtime's PCI ids, and there are none: $devsWhy" }
  $idx = foreach ($b in $busList) {
    $d = @($devs | Where-Object { $_.Bus -eq $b })
    if (-not $d.Count) { throw "no HIP device on PCI bus $b (HIP shows $((($devs | ForEach-Object { Format-Bus $_ }) -join '; ')))" }
    if ($d[0].Integrated -and @($devs | Where-Object { -not $_.Integrated }).Count) {
      Write-Host "serve: note: PCI bus $b is the integrated GPU; beside a discrete card the engine does not run on it"
    }
    $d[0].Index
  }
  $mask = ($idx -join ','); $how = $(if ($busFromSettings) { "settings.json cards $($busList -join ',')" } else { "-Bus $($busList -join ',')" })
} elseif ($devList.Count -gt 0) {
  $mask = ($devList -join ','); $how = "-Device $($devList -join ',')"
} elseif ($callerMask) {
  $how = "HIP_VISIBLE_DEVICES as this shell set it"
} elseif ($null -ne $devs -and @($devs | Where-Object { $_.Integrated }).Count -and @($devs | Where-Object { -not $_.Integrated }).Count) {
  # The integrated GPU hidden from HIP, not only skipped by the engine: visible, it divides the
  # pinned-memory limit and turns elastic memory off (win\brt\hip_device.cpp, warn_visible_igpu).
  $mask = (@($devs | Where-Object { -not $_.Integrated } | ForEach-Object { $_.Index }) -join ',')
  $how = "no -Bus: every discrete card, the integrated GPU hidden"
} else {
  $how = "no -Bus: every card HIP shows"
}
# Use the selected devices for preflight membership and card counts. HIP assigns the server's
# device ordinals when it applies the mask, and the engine reports the ranks it opened.
$seen = $null
if ($null -ne $devs) {
  if (-not $whole) {
    $seen = $devs   # asked through the caller's mask: already what radiance will see
  } elseif ($mask) {
    $seen = @()
    foreach ($t in ($mask -split ',')) {
      $i = 0
      if (-not [int]::TryParse($t.Trim(), [ref]$i) -or $i -lt 0) { break }   # HIP stops at the first index it cannot use
      $d = @($devs | Where-Object { $_.Index -eq $i })
      if (-not $d.Count) { break }
      $seen += $d[0]
    }
  } else { $seen = $devs }
}
if ($SwitchCheck) {
  if ($null -eq $seen -or $seen.Count -lt $needCards -or
      ($busList.Count -and $seen.Count -ne $needCards)) {
    throw "Switch needs $needCards discrete HIP device(s). Check the selected PCI buses and Brilliance settings."
  }
  $used = @{}
  foreach ($card in $seen) {
    $b = $card.Bus
    if ($card.Integrated -or $used.ContainsKey($b) -or @($devs | Where-Object { $_.Bus -eq $b }).Count -ne 1) {
      throw "Switch needs a unique discrete HIP device on PCI bus $b."
    }
    $used[$b] = $true
  }
}
if ($estimating -and ($null -eq $seen -or @($seen).Count -ne 1 -or $seen[0].Integrated -or
    @($devs | Where-Object { $_.Bus -eq $estimateBus }).Count -ne 1)) {
  throw 'GPU memory estimation needs exactly one unambiguous discrete HIP device on the selected PCI bus.'
}
$cardLines = New-Object System.Collections.Generic.List[string]
$cardLines.Add("cards ($how)$(if ($mask) { ": HIP_VISIBLE_DEVICES=$mask" } else { ': HIP_VISIBLE_DEVICES not set' })")
if ($Cpu) {
  $cardLines.Add("  no GPU: radiance serves on the CPU with the host backend (BRILLIANCE_DEVICE=host; the HIP runtime is not asked for a device), the CPU kernels libavx,libref and no speculative decoding")
} elseif ($null -eq $seen) {
  $cardLines.Add("  the PCI buses are unknown here: $devsWhy")
} elseif (-not $seen.Count) {
  $cardLines.Add("  radiance sees no card")
} else {
  $ordinalScope = if ($whole) { 'before masking' } else { "with the caller's mask" }
  foreach ($d in $seen) {
    $cardLines.Add("  selected $(Format-Bus $d), HIP ordinal $($d.Index) $ordinalScope")
  }
  $hidden = @(if ($whole) { $devs | Where-Object { $seen -notcontains $_ } })
  if ($hidden.Count) { $cardLines.Add("  hidden from HIP: $(($hidden | ForEach-Object { Format-Bus $_ }) -join '; ')") }
  $igpuSeen = @($seen | Where-Object { $_.Integrated }).Count
  if ($igpuSeen -and $igpuSeen -lt $seen.Count) {
    $cardLines.Add("  the integrated GPU is visible: the engine does not run on it, but it divides the pinned-memory limit and turns elastic memory off. -Bus with the discrete cards' buses hides it")
  } elseif ($seen.Count -eq 1) {
    $cardLines.Add("  one visible card: elastic memory (VMM) can be on")
  } else {
    $cardLines.Add("  $($seen.Count) visible cards: elastic memory (VMM) is off by default")
  }
}
if (-not $Check) { foreach ($l in $cardLines) { Write-Host "serve: $l" } }
# NEVER CPU SPEED UNASKED: with no card left for radiance, a HIP build serves on the host backend.
# That is what -Cpu asks for; without it the start is refused, so a card that failed (or a mask that
# hides them all) is not quietly a CPU server.
if (-not $Cpu -and -not $Check -and $null -ne $seen -and -not $seen.Count) {
  throw ("radiance would see no card here ($how), and would serve on the CPU at a fraction of a card's speed. " +
         "That is never done unasked: to serve on the CPU, add -Cpu. Otherwise the cards HIP shows are above; " +
         "check the card in Device Manager, or name it with -Bus.")
}

# ---- a fleet's entries that need more cards than radiance will see
# radiance refuses to start a fleet with any entry whose tp exceeds its cards ("tp N needs N cards").
# A profile of several models (profiles\sandbox.yaml: every shipped profile, none loaded at start)
# is run without those entries: radiance reads a copy of the profile less them, beside the profile's
# name in %TEMP%, and each one dropped is named. A one-model profile is left to radiance's own
# refusal, and so is a file with groups: (a group may name what would be dropped) or per-model
# cards: lists. The count is the cards the engine runs on: the discrete ones, or the integrated GPU
# when it is the only one. Unknown cards (the HIP runtime not asked) drop nothing.
function Get-FleetEntries([string[]]$text) {
  $entries = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') {
      $inModels = ($Matches[1] -eq 'models'); $cur = $null
      if ($Matches[1] -eq 'groups') { return $null }
      continue
    }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') {
      $cur = [pscustomobject]@{ Name = $Matches[1]; Tp = 1; OwnCards = $false }
      $entries += $cur
    } elseif ($cur -and $l -match '^\s{3,}tp\s*:\s*(\d+)') {
      $cur.Tp = [int]$Matches[1]
    } elseif ($cur -and $l -match '^\s{3,}cards\s*:') {
      $cur.OwnCards = $true
    }
  }
  return $entries
}
# -Cpu: the host backend is one device, so a fleet's tp 2 and tp 4 entries go the same way.
if ($Cpu -or $null -ne $seen) {
  if ($Cpu) { $runOn = 1 }
  else {
    $runOn = @($seen | Where-Object { -not $_.Integrated }).Count
    if (-not $runOn) { $runOn = $seen.Count }
  }
  $entries = Get-FleetEntries $lines
  if ($entries -and $entries.Count -gt 1 -and -not @($entries | Where-Object { $_.OwnCards }).Count) {
    $drop = @($entries | Where-Object { $_.Tp -gt $runOn })
    if ($drop.Count -eq $entries.Count) {
      if ($Cpu) { throw "-Cpu serves on one device (the host backend), and every model in $yaml needs more (tp 2 or above)" }
      throw "every model in $yaml needs more than the $runOn card(s) radiance will see; name more with -Bus"
    }
    if ($drop.Count) {
      $names = @($drop | ForEach-Object { $_.Name })
      $out = New-Object System.Collections.Generic.List[string]
      $out.Add("# $yaml less the models that need more than $runOn card(s), written by serve.ps1: $($names -join ', ')")
      $inModels = $false; $skip = $false
      foreach ($l in $lines) {
        if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $skip = $false }
        elseif ($inModels -and $l -match '^  ([^\s#][^:]*?)\s*:') { $skip = ($names -contains $Matches[1]) }
        if (-not $skip) { $out.Add($l) }
      }
      $derived = Join-Path ([IO.Path]::GetTempPath()) ("brilliance-" + [IO.Path]::GetFileNameWithoutExtension($yaml) + "-$($runOn)card.yaml")
      [IO.File]::WriteAllText($derived, (($out -join "`n") + "`n"), (New-Object Text.UTF8Encoding($false)))
      foreach ($d in $drop) {
        $msg = if ($Cpu) { "dropped $($d.Name): it needs $($d.Tp) cards and -Cpu serves on one device" } else { "dropped $($d.Name): it needs $($d.Tp) cards and radiance will see $runOn" }
        if ($Check) { Write-Host "serve: $msg" } else { $cardLines.Add($msg); Write-Host "serve: $msg" }
      }
      Write-Host "serve: radiance reads $derived, the profile less those"
      $yaml = $derived
      $lines = $out.ToArray()
      # A removed model may have been the only one requesting the shadow.
      if ($selection.Looper) { $selection = Select-BrlActivation $lines $catalog ([bool]$Cpu) }
    }
  }
}

function Resolve-ModelActivation([string]$pluginHome) {
  $pluginFolder = Join-Path $PSScriptRoot "share\radiance-$pluginHome"
  # A bundled shadow home (plugin/tp4lab) also runs from a source build, where
  # its home is the catalog row's build folder beside bin\'s parent.
  $bundled = @($catalog | Where-Object { $_.type -eq 'shadow-architecture' -and $_.install_home -eq "radiance-$pluginHome" })
  if ($bundled.Count -eq 1) {
    foreach ($candidate in @($pluginFolder, (Join-Path $bin "..\share\radiance-$pluginHome"), (Join-Path $bin "..\$($bundled[0].build_home)"))) {
      if (Test-Path -LiteralPath (Join-Path $candidate "$($bundled[0].kind)\$($bundled[0].files)") -PathType Leaf) {
        $pluginFolder = (Resolve-Path -LiteralPath $candidate).Path
        break
      }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $pluginFolder "$($bundled[0].kind)\$($bundled[0].files)") -PathType Leaf)) {
      $why = "the model plugin $pluginHome needs share\radiance-$pluginHome\$($bundled[0].kind)\$($bundled[0].files). Extract the whole Brilliance ZIP again into a new folder"
      if (-not ($WhatIf -or $Check)) { throw $why }
      Write-Warning "$why; a start would stop here"
    }
  }
  # Use only the selected developer home for a private kernel with the same
  # stem as a bundled override. Stock remains last for all other operators.
  $selection.Prepend = @()
  if ($pluginFolder.Contains(';')) { throw 'The plugin home path cannot contain a semicolon.' }
  $customHomes = @($pluginFolder)
  if ($env:RADIANCE_HOME) { $customHomes += $env:RADIANCE_HOME }
  else {
    $baseSelection = Select-BrlActivation @() $catalog $false
    $customHomes += (Resolve-BrlActivation $baseSelection $bin '' $Profile $true).Homes
  }
  Resolve-BrlActivation $selection $bin ($customHomes -join ';') $Profile ($WhatIf -or $Check)
}

# Check the separate home before fetching the model or its adapter. The
# profile has already selected the architecture, even without a kernels list.
if ($selection.Looper) {
  $looperActivation = Resolve-BrlActivation $selection $bin $env:RADIANCE_HOME $Profile ($WhatIf -or $Check)
} elseif ($Fetch -and -not ($WhatIf -or $Check) -and $selection.Kernels -contains 'nano_r4d') {
  # Validate the same overlay and stock homes that will serve this file.
  if ($Plugin -eq 'mesh' -or (-not $Plugin -and ($lines -match '^\s*#\s*brilliance-plugin:\s*mesh\s*$'))) {
    $null = Resolve-ModelActivation 'mesh'
  } else {
    $null = Resolve-BrlActivation $selection $bin $env:RADIANCE_HOME $Profile $false
  }
}

# ---- the environment: the profile's `# brilliance-env:` lines, then -Env (ENVIRONMENT above).
# Read and checked here; set for radiance only at the start below, or written into the service.
$envOrder = New-Object System.Collections.Generic.List[string]
$envSet = @{}; $envFrom = @{}   # case-insensitive keys, as Windows' variable names are
function Add-EnvSpec([string]$spec, [string]$from) {
  foreach ($item in ($spec -split ',')) {
    $item = $item.Trim()
    if (-not $item) { continue }
    if ($item -notmatch '^([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { throw "${from}: '$item' is not NAME=VALUE" }
    $n = $Matches[1]; $v = $Matches[2].Trim()
    if ($n -eq $BrlSelectorEnv) { throw "${from}: $n is not a setting: no profile line, -Env or settings.json carries it, and serve.ps1 never sets it for radiance or a service" }
    if ($n -notmatch '^(GPU|HIP|AMD|BRILLIANCE|RADIANCE)_[A-Za-z0-9_]+$') {
      throw "${from}: $n is not one serve.ps1 sets. It takes GPU_*, HIP_*, AMD_*, BRILLIANCE_* and RADIANCE_* only (the HIP runtime's and the engine's own); set anything else in the shell yourself"
    }
    if ($n -eq 'HIP_VISIBLE_DEVICES') { throw "${from}: HIP_VISIBLE_DEVICES: choose the cards with -Bus (PCI buses) or -Device (HIP indices)" }
    if ($n -match '^BRILLIANCE_SERVER_') { throw "${from}: ${n}: the listener and key come from the profile's server: block, or -Listen, -Port and -ApiKey" }
    if ($n -match '^BRILLIANCE_(DEVICE|MODEL_PATH|MODEL_NAME|MODEL_SPECULATION)$') { throw "${from}: ${n}: -Cpu, -Model, -Fetch and -ModelName set it" }
    if ($n -eq 'BRILLIANCE_MODEL_DRAFT') { throw "${from}: ${n}: the drafter check sets it (THE DRAFTER: -NoPrompt, -Fetch)" }
    if ($n -eq 'BRILLIANCE_MODEL_SIDECAR') { throw "${from}: ${n}: -Sidecar and the sidecar check set it (THE SIDECAR: -Fetch)" }
    if ($n -eq 'BRILLIANCE_MODEL_ADAPTER') { throw "${from}: ${n}: the Looper adapter check sets it (THE LOOPER ADAPTER: -Fetch); point looper-adapter: at your file instead" }
    if ($n -eq 'BRILLIANCE_MODEL_TEMPLATE') { throw "${from}: ${n}: the chat template check sets it (THE CHAT TEMPLATE: -Fetch); point override-chat-template: at your file instead" }
    if ($n -match 'KEY|TOKEN|SECRET|PASSWORD') { throw "${from}: $n looks like a secret, and these values are printed and (with -Install) readable by local users. A key goes through -ApiKey env:NAME" }
    if (-not $v) { throw "${from}: $n has no value" }
    if ($v -match "[`r`n`0]") { throw "${from}: the value of $n is more than one line" }
    if (-not $envSet.ContainsKey($n)) { $envOrder.Add($n) }
    $envSet[$n] = $v; $envFrom[$n] = $from
  }
}
$profileLeaf = Split-Path -Leaf $yaml
foreach ($l in $lines) {
  if ($l -match '^\s*#\s*brilliance-env\s*:(.*)$') { Add-EnvSpec $Matches[1] "the profile $profileLeaf" }
}
foreach ($e in $Env) { Add-EnvSpec $e '-Env' }
foreach ($n in $envOrder) { Write-Host "serve: environment $n=$($envSet[$n]) (from $($envFrom[$n]))" }

# -Fetch. The profile's `# brilliance-fetch: <owner/repo> <revision> [<file>]` line names what; the
# store (-ModelDir, BRILLIANCE_HF_CACHE, radiance's own cache) where. hfget.ps1 runs in this console,
# so its plan and its progress are seen and Ctrl-C stops it; -WhatIf runs it with -Plan. A model's
# drafter declared with `# brilliance-fetch-draft:` (THE DRAFTER below) is fetched the same way.
function Get-FetchSpec([string]$mark, [string]$key, [string]$who) {
  $f = @(($mark -replace "^\s*#\s*$key\s*:", '').Trim() -split '\s+' | Where-Object { $_ })
  if ($f.Count -lt 2 -or $f.Count -gt 3 -or $f[0] -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$' -or
      ($f.Count -eq 3 -and ($f[2] -match '(^|[/\\])\.\.([/\\]|$)' -or $f[2] -match '^[/\\]|^[A-Za-z]:|[#?]'))) {
    throw "${who}: '$($mark.Trim())' is not '# ${key}: <owner/repo> <revision> [<file>]'"
  }
  return [pscustomobject]@{ Repo = $f[0]; Rev = $f[1]; File = $(if ($f.Count -eq 3) { $f[2] } else { '' }) }
}
function Get-FetchStore {
  $store = $ModelDir
  if (-not $store) { $store = $env:BRILLIANCE_HF_CACHE }
  if (-not $store) { $store = $settingsHfCache }
  if (-not $store -and $env:XDG_CACHE_HOME) { $store = Join-Path $env:XDG_CACHE_HOME 'radiance\hf' }
  if (-not $store -and $env:LOCALAPPDATA) { $store = Join-Path $env:LOCALAPPDATA 'radiance\hf' }
  if (-not $store) { throw '-Fetch: no store to fetch into: give -ModelDir' }
  return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($store)
}
# RENAMED REPOSITORIES (libexec\brilliance\repo-aliases.json, which says why): a repository its owner
# renamed is one model under both names. hfget.ps1 decides where a fetch goes and says which name it
# found (-ResolvedTo); here, a complete copy under either name counts, and a profile's model: path under
# one name that is not there is looked for under the other (win\tests\repo_alias_test.ps1).
$script:repoAliases = $null
function Get-RepoAliases {
  if ($null -ne $script:repoAliases) { return $script:repoAliases }
  $script:repoAliases = @()
  $map = $(if ($env:BRILLIANCE_REPO_ALIASES_TEST) { $env:BRILLIANCE_REPO_ALIASES_TEST } else {
    @((Join-Path $PSScriptRoot 'libexec\brilliance\repo-aliases.json'), (Join-Path $PSScriptRoot 'libexec\repo-aliases.json')) |
      Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1 })
  if ($map -and (Test-Path -LiteralPath $map -PathType Leaf)) {
    try { $script:repoAliases = @((ConvertFrom-Json -InputObject ([IO.File]::ReadAllText($map))).renamed | Where-Object { $_ -and $_.from -and $_.to }) }
    catch { Write-Host "serve: note: $map could not be read ($($_.Exception.Message)); renamed repositories are not recognized" }
  }
  return $script:repoAliases
}
# The current name and the old names of a repository id (the id itself first when it has no entry).
function Get-RepoNames([string]$repo) {
  $to = $repo
  foreach ($a in (Get-RepoAliases)) { if ([string]$a.from -ieq $repo) { $to = [string]$a.to; break } }
  return @(@($to) + @((Get-RepoAliases) | Where-Object { [string]$_.to -ieq $to } | ForEach-Object { [string]$_.from }))
}
# The download record of one file in a repository folder: its key from hfget's manifest, or ''.
function Get-FetchRecord([string]$dir, [string]$file) {
  foreach ($m in @((Join-Path $dir ('.hfget-manifest-' + ($file -replace '[\\/]', '_'))), (Join-Path $dir '.hfget-manifest'))) {
    if (-not (Test-Path -LiteralPath $m -PathType Leaf)) { continue }
    foreach ($line in [IO.File]::ReadAllLines($m)) { $t = $line.Split("`t", 2); if ($t.Count -eq 2 -and $t[1] -ceq $file) { return $t[0] } }
  }
  return ''
}
# A file under one name of a renamed repository that is not there, found under another name: $null, or
# its path, the name it was found under and how it was checked. A file the map verified must have that
# size, and a download record, when there is one, that SHA-256; any other file needs hfget's record.
function Find-RenamedCopy([string]$path) {
  $norm = $path -replace '/', '\'
  foreach ($a in (Get-RepoAliases)) {
    foreach ($pair in @(@([string]$a.from, [string]$a.to), @([string]$a.to, [string]$a.from))) {
      $seg = '\' + ($pair[0] -replace '/', '\') + '\'
      $i = $norm.IndexOf($seg, [StringComparison]::OrdinalIgnoreCase)
      if ($i -lt 0) { continue }
      $repoDir = $norm.Substring(0, $i) + '\' + ($pair[1] -replace '/', '\')
      $rel = $norm.Substring($i + $seg.Length)
      $other = Join-Path $repoDir $rel
      if (-not (Test-Path -LiteralPath $other -PathType Leaf)) { continue }
      $file = $rel -replace '\\', '/'
      $rec = Get-FetchRecord $repoDir $file
      $v = @($a.verified | Where-Object { $_ -and [string]$_.file -ieq $file }) | Select-Object -First 1
      if ($v) {
        $size = (Get-Item -LiteralPath $other).Length
        if ($size -ne [int64]$v.bytes) { Write-Host "serve: note: $other is $size bytes, not the $($v.bytes) of $($pair[1])'s $file; not used"; continue }
        if ($rec -and ($rec -replace '^sha256:', '') -ine [string]$v.sha256) { Write-Host "serve: note: $other's download record is not the SHA-256 of $($pair[1])'s $file; not used"; continue }
        $how = $(if ($rec) { 'its size and download record match' } else { 'its size matches; it has no download record, so -Fetch would check its SHA-256' })
      } elseif ($rec) { $how = 'a complete download recorded it' }
      else { continue }
      $kind = $(if ($pair[1] -ieq [string]$a.from) { 'old' } else { 'current' })
      return [pscustomobject]@{ Path = $other; Name = $pair[1]; Kind = $kind; How = $how }
    }
  }
  return $null
}
# Where a spec lands in the store, and the manifest hfget writes only once every file arrived whole
# and matched its SHA-256 (.hfget-manifest-<file> for one file, .hfget-manifest for a whole repo).
# A renamed repository's spec lands under its current name; a complete copy under an old name, or the
# folder hfget said it used (-ResolvedTo, kept in $fetchResolved), is where it is found.
$fetchResolved = @{}
function Get-FetchDest($spec) {
  $names = @(Get-RepoNames $spec.Repo)
  $mark = $(if ($spec.File) { '.hfget-manifest-' + ($spec.File -replace '[\\/]', '_') } else { '.hfget-manifest' })
  $store = Get-FetchStore
  $dest = Join-Path $store ($names[0] -replace '/', '\')
  $said = $fetchResolved["$($names[0])|$($spec.File)"]
  if ($said) { $dest = $said }
  elseif ($names.Count -gt 1 -and -not (Test-Path -LiteralPath (Join-Path $dest $mark) -PathType Leaf)) {
    foreach ($n in @($names | Select-Object -Skip 1)) {
      $d = Join-Path $store ($n -replace '/', '\')
      if (Test-Path -LiteralPath (Join-Path $d $mark) -PathType Leaf) { $dest = $d; break }
    }
  }
  $path = $(if ($spec.File) { Join-Path $dest ($spec.File -replace '/', '\') } else { $dest })
  return [pscustomobject]@{ Dest = $dest; Path = $path; Manifest = (Join-Path $dest $mark) }
}
# Desktop supplies a per-process capability. No variable means the ordinary CLI,
# including its interactive plans and downloads. Never pass it on to children.
$desktopPlan = $null
$desktopOffline = $env:BRILLIANCE_DESKTOP_FETCH_PLAN -ceq 'offline'
$desktopCalls = New-Object System.Collections.Queue
$changedPlan = 'The download details changed. Review the files before confirming.'
function Assert-DesktopFiles {
  foreach ($item in $desktopPlan.local.PSObject.Properties) {
    $file = Get-Item -LiteralPath $item.Value.path -Force -ErrorAction SilentlyContinue
    if (-not $file -or $file.PSIsContainer -or $file.Length -ne $item.Value.size -or
        [string]$file.LastWriteTimeUtc.ToFileTimeUtc() -cne $item.Value.mtime) { throw $changedPlan }
  }
}
if ($env:BRILLIANCE_DESKTOP_FETCH_PLAN) {
  if ($desktopOffline) {
    if ($Fetch) { throw $changedPlan }
  } else {
    $desktopPlan = ConvertFrom-Json -InputObject $env:BRILLIANCE_DESKTOP_FETCH_PLAN
    if (-not $Fetch -or -not $NoPrompt -or -not $ModelDir -or -not $desktopPlan -or
        $desktopPlan.files -isnot [array] -or -not $desktopPlan.local -or
        (Get-FetchStore) -ine $desktopPlan.destination -or
        [string]$serverEnv['BRILLIANCE_MODEL_PATH'] -ine [string]$desktopPlan.local.model.path) { throw $changedPlan }
    Assert-DesktopFiles
    foreach ($call in $desktopPlan.files) { $desktopCalls.Enqueue($call) }
  }
  $env:BRILLIANCE_DESKTOP_FETCH_PLAN = $null
}
# hfget.ps1 in this console (its plan and progress shown, each line indented); -Capture keeps its
# lines too, for the plan's byte count. Returns the exit code and the lines.
function Invoke-HfGet($spec, [switch]$Plan, [switch]$Capture, [string]$Kind) {
  if ($desktopOffline) { throw $changedPlan }
  if ($desktopPlan) {
    if ($Plan -or -not $desktopCalls.Count -or (Get-FetchStore) -ine $desktopPlan.destination) { throw $changedPlan }
    $call = $desktopCalls.Dequeue()
    if ($call.kind -cne $Kind -or $call.repo -cne $spec.Repo -or $call.revision -cne $spec.Rev -or
        [string]$call.file -cne [string]$spec.File) { throw $changedPlan }
  }
  $hfget = @((Join-Path $PSScriptRoot 'libexec\brilliance\hfget.ps1'), (Join-Path $PSScriptRoot 'libexec\hfget.ps1')) |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
  if (-not $hfget) { throw "-Fetch: no libexec\brilliance\hfget.ps1 beside this script" }
  $self = (Get-Process -Id $PID).Path
  $fargs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $hfget, $spec.Repo, (Get-FetchDest $spec).Dest, $spec.Rev)
  if ($spec.File) { $fargs += $spec.File }
  if ($Plan) { $fargs += '-Plan' }
  if ($KeepParts) { $fargs += '-KeepParts' }
  # The folder hfget used: a renamed repository's copy may be under its old name (RENAMED REPOSITORIES).
  $resolved = Join-Path ([IO.Path]::GetTempPath()) ('brl-hfget-' + [Guid]::NewGuid().ToString('N') + '.txt')
  $fargs += @('-ResolvedTo', $resolved)
  $seen = New-Object System.Collections.Generic.List[string]
  $ErrorActionPreference = 'Continue'
  & $self @fargs 2>&1 | ForEach-Object { $t = "$_"; if ($Capture) { $seen.Add($t) }; Write-Host "  $t" }
  $rc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  if (Test-Path -LiteralPath $resolved -PathType Leaf) {
    $dir = ([IO.File]::ReadAllText($resolved)).Trim()
    Remove-Item -LiteralPath $resolved -Force -ErrorAction SilentlyContinue
    if ($dir) { $fetchResolved["$(@(Get-RepoNames $spec.Repo)[0])|$($spec.File)"] = $dir }
  }
  if ($env:BRILLIANCE_FETCH_GATE -and $rc -eq 130) {
    Write-Host 'serve: download cancelled before Radiance started'
    exit 130
  }
  return [pscustomobject]@{ Rc = $rc; Lines = $seen.ToArray() }
}
# The path a fetch leaves for radiance: the named file, or a whole repo's lone container (as radiance
# serves a fetched repo id, core\hf_model.cpp). $who heads every refusal.
function Complete-Fetch($spec, [int]$rc, [string]$who) {
  $d = Get-FetchDest $spec
  $whole = Test-Path -LiteralPath $d.Manifest
  if ($WhatIf) {
    if ($rc -ne 0) { throw "$who -WhatIf: the fetcher's plan failed (exit $rc, above)" }
  } elseif ($rc -eq 3 -and $whole) {
    Write-Host "serve: ${who}: the fetcher changed nothing (exit 3, above: the hub could not be asked, or the file is in use); serving the copy a complete fetch left, verified then ($($d.Manifest))"
  } elseif ($rc -eq 4) {
    throw "${who}: $($spec.Repo) holds several containers and the profile's line names none; add the file to that line (one of those above)"
  } elseif ($rc -ne 0) {
    throw "${who}: the fetch did not complete (hfget exit $rc, above). Run the same command again: it resumes"
  } elseif (-not $whole) {
    throw "${who}: the fetcher exited 0 but left no manifest ($($d.Manifest))"
  }
  $path = $d.Path
  if (-not $spec.File -and -not $WhatIf) {
    $rads = @(Get-ChildItem -LiteralPath $d.Dest -Filter '*.rad' -File)
    if ($rads.Count -eq 1) { $path = $rads[0].FullName }
    elseif ($rads.Count -gt 1) { throw "${who}: $($d.Dest) holds $($rads.Count) containers; name one in the profile's line" }
  }
  if (-not $WhatIf -and -not (Test-Path -LiteralPath $path)) { throw "${who}: $path is not there after the fetch" }
  return $path
}
function Invoke-Fetch {
  $marks = @($lines | Where-Object { $_ -match '^\s*#\s*brilliance-fetch\s*:' })
  if (-not $marks.Count) {
    # A profile that declares only its drafter's source: -Fetch fetches that (THE DRAFTER below).
    if (@($companions | Where-Object { $_.Source }).Count -or @($sidecars | Where-Object { $_.Source }).Count -or @($templates | Where-Object { $_.Source }).Count -or @($adapters | Where-Object { $_.Source }).Count) {
      Write-Host "serve: -Fetch: the profile $profileLeaf names no source for its model (no brilliance-fetch line), so its model: is served as written; its drafter, weight sidecar, chat template or Looper adapter is fetched below"
      return
    }
    throw "-Fetch: the profile $profileLeaf has no '# brilliance-fetch: <owner/repo> <revision> [<file>]' line saying what to fetch. Fetch it yourself (libexec\brilliance\hfget.ps1) and pass -Model <the file>"
  }
  if ($marks.Count -gt 1) { throw "-Fetch: the profile $profileLeaf has $($marks.Count) brilliance-fetch lines; it takes one" }
  if ($marks[0] -cmatch '\s\[archived\]\s*$') { throw '-Fetch: Not downloadable: the source repository is archived. Use a local copy.' }
  $spec = Get-FetchSpec $marks[0] 'brilliance-fetch' '-Fetch'
  # A container this release does not serve is refused before any transfer.
  foreach ($what in @($(if ($spec.File) { "$($spec.Repo)/$($spec.File)" }), $spec.Repo)) {
    if (-not $what) { continue }
    $hit = Find-DeprecatedModel $what
    if ($hit -and $hit.Entry.Act -eq 'refuse') { throw ("-Fetch, in the profile $profileLeaf's brilliance-fetch line: " + (Format-Deprecated $hit $what)) }
  }
  $d = Get-FetchDest $spec
  Write-Host "serve: -Fetch: $($spec.Repo) at $($spec.Rev)$(if ($spec.File) { ", the file $($spec.File)" }) into $($d.Dest) (the profile's brilliance-fetch line)"
  $r = Invoke-HfGet $spec -Plan:$WhatIf -Kind 'model'
  $serverEnv['BRILLIANCE_MODEL_PATH'] = Complete-Fetch $spec $r.Rc '-Fetch'
}

# ---- THE DRAFTER (a model's separate drafter, its draft-model: file). Some models decode faster with
# a drafter shipped as a file of its own (an EAGLE head written by rad-drafter); a drafter merged into
# the model's container needs nothing here. When a model's draft-model: file is not on disk, radiance
# would refuse to load that model, so before it starts:
#   - a copy a complete fetch left in the store (THE MODEL FILE above) is served instead, and said so;
#   - otherwise the launcher warns: what is missing, the entry's `# brilliance-draft-note:` lines (the
#     speed it gives, how to make it), and, when the entry declares where it comes from,
#         # brilliance-fetch-draft: <owner/repo> <revision> [<file>]
#     the download (the fetcher's plan, with the size);
#   - in a console (a start, or -Background) it asks: download it now (through the same fetcher as
#     -Fetch: resumable, each file checked against its SHA-256), or, with no source, serve without it;
#   - with no console to ask (-NoPrompt, a redirected input, powershell -NonInteractive, -Install,
#     -WhatIf, -Advise) it serves that model without speculation and says how to fetch it later.
# Without it: BRILLIANCE_MODEL_DRAFT=<model>=off for radiance's reader (no draft-model, num-speculative-
# tokens 0 for that model alone). A fetched drafter outside the profile's path: <model>=<the file>.
# -Fetch fetches every declared drafter with the model. -Cpu serves no drafter at all (nothing to do).
# -Check only reports. The declaration lines sit inside the model's entry, indented like its keys, so
# the Sandbox's entry (win\tools\sandbox_profile.py) carries them too.
function Get-Companions([string[]]$text) {
  $out = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $cur = $null; continue }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') {
      $cur = [pscustomobject]@{ Name = $Matches[1]; Draft = ''; Source = $null; Notes = @() }
      $out += $cur; continue
    }
    if (-not $cur) { continue }
    if ($l -match '^\s{3,}draft-model\s*:\s*(.*?)\s*(\s#.*)?$') {
      $v = $Matches[1].Trim().Trim('"', "'")
      if ($v -and $v -ne 'none') { $cur.Draft = $v }
    } elseif ($l -match '^\s+#\s*brilliance-fetch-draft\s*:') {
      if ($cur.Source) { throw "the profile $profileLeaf's model $($cur.Name) has two brilliance-fetch-draft lines; it takes one" }
      $cur.Source = Get-FetchSpec $l 'brilliance-fetch-draft' "the profile $profileLeaf's model $($cur.Name)"
    } elseif ($l -match '^\s+#\s*brilliance-draft-note\s*:\s*(.*)$') {
      $cur.Notes += $Matches[1].Trim()
    }
  }
  foreach ($c in $out) {
    if ($c.Source -and -not $c.Draft) { Write-Host "serve: note: the profile's model $($c.Name) declares a drafter source (brilliance-fetch-draft) and has no draft-model: line; the line is not used" }
  }
  return @($out | Where-Object { $_.Draft })
}
# A console a person can answer in: not -NoPrompt, not a service or a redirected input, not
# powershell -NonInteractive. BRILLIANCE_SERVE_TEST_INTERACTIVE=1 (win\tests only) asks anyway and
# reads the answer from the redirected input.
function Test-CanAsk {
  if ($NoPrompt) { return $false }
  if ($env:BRILLIANCE_SERVE_TEST_INTERACTIVE -eq '1') { return $true }
  if (-not [Environment]::UserInteractive) { return $false }
  try { if ([Console]::IsInputRedirected) { return $false } } catch { return $false }
  if (@([Environment]::GetCommandLineArgs() | Where-Object { $_ -match '^-noni' }).Count) { return $false }
  return $true
}
# Yes or no, Enter taking the default. End of input is no answer ($null).
function Read-YesNo([string]$question, [bool]$default) {
  for ($i = 0; $i -lt 3; $i++) {
    Write-Host -NoNewline "serve: $question $(if ($default) { '[Y/n]' } else { '[y/N]' }) "
    $a = [Console]::In.ReadLine()
    if ($null -eq $a) { Write-Host ''; return $null }
    $a = $a.Trim()
    if ($a -eq '') { return $default }
    if ($a -match '^(y|yes)$') { return $true }
    if ($a -match '^(n|no)$') { return $false }
    Write-Host "serve: please answer y or n"
  }
  return $null
}
# -Fetch with -Model (the Desktop's download of a local model's missing files): a drafter, weight sidecar or
# chat template that is already here (the profile's path, a complete fetch in the store, or for a sidecar
# the same file beside the model) is used as a start without -Fetch would use it, not fetched again.
function Test-CompanionHere($source, [string]$want, [string]$name = '', [string]$file = '') {
  # Desktop also reviews the companions of a newly downloaded model.
  if (-not ($Fetch -and ($Model -or $desktopPlan))) { return $false }
  if (Test-Path -LiteralPath $want -PathType Leaf) { return $true }
  if ($file -and (Find-BesideModel $name $file)) { return $true }
  if (-not $source.File) { return $false }
  $d = Get-FetchDest $source
  return [bool]((Test-Path -LiteralPath $d.Manifest) -and (Test-Path -LiteralPath $d.Path -PathType Leaf))
}
function Resolve-Companions {
  $set = [ordered]@{}
  $ask = (Test-CanAsk) -and -not ($WhatIf -or $Install -or $Advise -or $Check)
  # -Draft: this start's drafter for one model, over its draft-model: and past the checks below.
  $target = ''
  if ($Draft) {
    $names = @(Get-ProfileModels $lines | ForEach-Object { $_.Name })
    $target = $(if ($ModelName) { $ModelName } elseif ($names.Count -eq 1) { $names[0] } else { '' })
    if (-not $target) { throw "-Draft: the profile $profileLeaf has $($names.Count) models ($($names -join ', ')); name the one with -ModelName" }
    if ($names -notcontains $target) { throw "-Draft: '$target' is not a model of the profile $profileLeaf ($($names -join ', '))" }
    if ($Draft -eq 'off') {
      $set[$target] = 'off'
      Write-Host "serve: -Draft off: '$target' serves without its drafter (no speculation)"
    } else {
      $file = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Draft)
      if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "-Draft ${Draft}: no such file" }
      $set[$target] = $file
      Write-Host "serve: -Draft: '$target' drafts with $file"
    }
  }
  foreach ($c in $companions) {
    if ($target -and $c.Name -eq $target) { continue }
    $want = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($c.Draft)
    $who = "the drafter of '$($c.Name)'"
    if ($Fetch -and $c.Source -and -not (Test-CompanionHere $c.Source $want)) {
      $d = Get-FetchDest $c.Source
      Write-Host "serve: -Fetch: $who, $($c.Source.Repo) at $($c.Source.Rev)$(if ($c.Source.File) { ", the file $($c.Source.File)" }) into $($d.Dest) (its brilliance-fetch-draft line)"
      $r = Invoke-HfGet $c.Source -Plan:$WhatIf -Kind 'draft'
      $got = Complete-Fetch $c.Source $r.Rc "-Fetch, $who"
      if ($got -ine $want) { $set[$c.Name] = $got }
      continue
    }
    if (Test-Path -LiteralPath $want -PathType Leaf) { continue }
    # A copy a complete fetch left in the store (an earlier -Fetch, or an earlier yes).
    if ($c.Source) {
      $d = Get-FetchDest $c.Source
      if ($c.Source.File -and (Test-Path -LiteralPath $d.Manifest) -and (Test-Path -LiteralPath $d.Path -PathType Leaf)) {
        Write-Host "serve: $who, $($c.Draft), is not there; serving the copy a complete fetch left, $($d.Path) (verified then: $($d.Manifest))"
        $set[$c.Name] = $d.Path
        continue
      }
    }
    Write-Host "serve: WARNING: $who is missing: $($c.Draft) is not there."
    Write-Host "serve:   It is the model's drafter for speculative decoding, a file of its own; without it '$($c.Name)' serves at plain decoding speed."
    foreach ($n in $c.Notes) { Write-Host "serve:   $n" }
    if ($Check) {
      if ($c.Source) { Write-Host "serve:   It comes from $($c.Source.Repo) at $($c.Source.Rev)$(if ($c.Source.File) { ", the file $($c.Source.File)" }); a start asks whether to download it, and -Fetch fetches it." }
      else { Write-Host "serve:   The profile names no download for it; a start asks whether to serve without it." }
      continue
    }
    $plan = $null
    if ($c.Source -and -not $estimating -and -not $desktopOffline) {
      $d = Get-FetchDest $c.Source
      Write-Host "serve:   It comes from $($c.Source.Repo) at $($c.Source.Rev)$(if ($c.Source.File) { ", the file $($c.Source.File)" }), into $($d.Dest). The fetcher's plan:"
      $plan = Invoke-HfGet $c.Source -Plan -Capture
      $size = 'its size unknown: the hub could not be asked (above)'
      foreach ($l in $plan.Lines) {
        if ($l -match '; ([\d,]+) bytes \(([\d.,]+) GiB\) to fetch') { $size = "$($Matches[1]) bytes, $($Matches[2]) GiB" }
      }
    } elseif (-not $c.Source) {
      Write-Host "serve:   The profile names no download for it (no brilliance-fetch-draft line in the model's entry)."
    }
    $yes = $null
    if ($ask) {
      if ($c.Source) {
        $yes = Read-YesNo "Download $who ($size) now? No serves '$($c.Name)' without speculation." $true
        if ($yes) {
          $r = Invoke-HfGet $c.Source
          $set[$c.Name] = Complete-Fetch $c.Source $r.Rc "the download of $who"
          continue
        }
      } else {
        $yes = Read-YesNo "Serve '$($c.Name)' without speculation?" $true
        if ($yes -eq $false) { throw "stopped: $who is missing ($($c.Draft)), and serving without it was declined. Put the file there (the notes above say how), then start again" }
      }
    }
    $set[$c.Name] = 'off'
    $how = if ($c.Source) { "Fetch it later with .\serve.ps1 $Profile -Fetch (it fetches the drafter with the model)" } else { 'Put the file there (the notes above say how) and start again' }
    $why = if ($ask -and $null -eq $yes) { 'no answer' } elseif ($ask) { 'as answered' } elseif ($NoPrompt) { '-NoPrompt' } elseif ($WhatIf) { '-WhatIf asks nothing; a start in a console would ask' } elseif ($Install) { 'a service has no console to ask in' } elseif ($Advise) { '-Advise plans without it' } else { 'no console to ask in' }
    Write-Host "serve: serving '$($c.Name)' without speculation ($why): BRILLIANCE_MODEL_DRAFT=$($c.Name)=off. $how."
  }
  if ($set.Count) {
    foreach ($k in $set.Keys) { if ($set[$k] -match '\|') { throw "the drafter path $($set[$k]) holds a '|'" } }
    $serverEnv['BRILLIANCE_MODEL_DRAFT'] = (@($set.Keys | ForEach-Object { "$_=$($set[$_])" }) -join '|')
  }
}
# THE SIDECAR (above): each model's weight-sidecar: and its `# brilliance-fetch-sidecar:` line.
function Get-Sidecars([string[]]$text) {
  $out = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $cur = $null; continue }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') { $cur = [pscustomobject]@{ Name = $Matches[1]; File = ''; Source = $null }; $out += $cur; continue }
    if (-not $cur) { continue }
    if ($l -match '^\s{3,}weight-sidecar\s*:\s*(.*?)\s*(\s#.*)?$') {
      $v = $Matches[1].Trim().Trim('"', "'")
      if ($v -and $v -ne 'none') { $cur.File = $v }
    } elseif ($l -match '^\s+#\s*brilliance-fetch-sidecar\s*:') {
      if ($cur.Source) { throw "the profile $profileLeaf's model $($cur.Name) has two brilliance-fetch-sidecar lines; it takes one" }
      $cur.Source = Get-FetchSpec $l 'brilliance-fetch-sidecar' "the profile $profileLeaf's model $($cur.Name)"
    }
  }
  return @($out | Where-Object { $_.File })
}
function Resolve-Sidecars {
  $set = [ordered]@{}
  $ask = (Test-CanAsk) -and -not ($WhatIf -or $Install -or $Advise -or $Check)
  $target = ''
  if ($Sidecar) {
    $names = @(Get-ProfileModels $lines | ForEach-Object { $_.Name })
    $target = $(if ($ModelName) { $ModelName } elseif ($names.Count -eq 1) { $names[0] } else { '' })
    if (-not $target) { throw "-Sidecar: the profile $profileLeaf has $($names.Count) models ($($names -join ', ')); name the one with -ModelName" }
    if ($names -notcontains $target) { throw "-Sidecar: '$target' is not a model of the profile $profileLeaf ($($names -join ', '))" }
    if ($Sidecar -eq 'off') {
      $set[$target] = 'off'
      Write-Host "serve: -Sidecar off: '$target' serves without its weight sidecar"
    } else {
      $file = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Sidecar)
      if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "-Sidecar ${Sidecar}: no such file" }
      $set[$target] = $file
      Write-Host "serve: -Sidecar: '$target' reads its weight sidecar from $file"
    }
  }
  foreach ($c in $sidecars) {
    if ($target -and $c.Name -eq $target) { continue }
    $want = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($c.File)
    $who = "the weight sidecar of '$($c.Name)'"
    if ($Fetch -and $c.Source -and -not (Test-CompanionHere $c.Source $want $c.Name $c.File)) {
      $d = Get-FetchDest $c.Source
      Write-Host "serve: -Fetch: $who, $($c.Source.Repo) at $($c.Source.Rev)$(if ($c.Source.File) { ", the file $($c.Source.File)" }) into $($d.Dest) (its brilliance-fetch-sidecar line)"
      $r = Invoke-HfGet $c.Source -Plan:$WhatIf -Kind 'sidecar'
      $got = Complete-Fetch $c.Source $r.Rc "-Fetch, $who"
      if ($got -ine $want) { $set[$c.Name] = $got }
      continue
    }
    if (Test-Path -LiteralPath $want -PathType Leaf) { continue }
    if ($c.Source) {
      $d = Get-FetchDest $c.Source
      if ($c.Source.File -and (Test-Path -LiteralPath $d.Manifest) -and (Test-Path -LiteralPath $d.Path -PathType Leaf)) {
        Write-Host "serve: $who, $($c.File), is not there; serving the copy a complete fetch left, $($d.Path) (verified then: $($d.Manifest))"
        $set[$c.Name] = $d.Path
        continue
      }
    }
    $beside = Find-BesideModel $c.Name $c.File
    if ($beside) {
      Write-Host "serve: $who, $($c.File), is not there; using $beside, beside the model"
      $set[$c.Name] = $beside
      continue
    }
    $from = if ($c.Source) { "$($c.Source.Repo) at $($c.Source.Rev)$(if ($c.Source.File) { ", the file $($c.Source.File)" })" } else { '' }
    $how = if ($c.Source) { ".\serve.ps1 $Profile -Fetch fetches it from $from" } else { 'the profile names no download for it' }
    Write-Host "serve: WARNING: $who is missing: $($c.File) is not there. It is a file of its own (such as a picture tower); $how. -Sidecar FILE serves another copy, -Sidecar off serves the model without it."
    if ($Check -or $WhatIf -or $Advise) { continue }
    if ($ask -and $c.Source) {
      $plan = Invoke-HfGet $c.Source -Plan -Capture
      $size = 'its size unknown: the hub could not be asked (above)'
      foreach ($l in $plan.Lines) { if ($l -match '; ([\d,]+) bytes \(([\d.,]+) GiB\) to fetch') { $size = "$($Matches[1]) bytes, $($Matches[2]) GiB" } }
      if (Read-YesNo "Download $who ($size) from $($c.Source.Repo) now?" $true) {
        $r = Invoke-HfGet $c.Source
        $set[$c.Name] = Complete-Fetch $c.Source $r.Rc "the download of $who"
        continue
      }
    }
    throw "stopped: $who is missing ($($c.File)); $how, or give -Sidecar FILE (another copy) or -Sidecar off (the model without it)"
  }
  if ($set.Count) {
    foreach ($k in $set.Keys) { if ($set[$k] -match '\|') { throw "the sidecar path $($set[$k]) holds a '|'" } }
    $serverEnv['BRILLIANCE_MODEL_SIDECAR'] = (@($set.Keys | ForEach-Object { "$_=$($set[$_])" }) -join '|')
  }
}
# THE CHAT TEMPLATE (above): each model's override-chat-template: and its
# `# brilliance-fetch-template:` line, which names a file (<owner/repo> <revision> <file>).
function Get-Templates([string[]]$text) {
  $out = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $cur = $null; continue }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') { $cur = [pscustomobject]@{ Name = $Matches[1]; File = ''; Source = $null }; $out += $cur; continue }
    if (-not $cur) { continue }
    if ($l -match '^\s{3,}override-chat-template\s*:\s*(.*?)\s*(\s#.*)?$') {
      $v = $Matches[1].Trim().Trim('"', "'")
      if ($v) { $cur.File = $v }
    } elseif ($l -match '^\s+#\s*brilliance-fetch-template\s*:') {
      if ($cur.Source) { throw "the profile $profileLeaf's model $($cur.Name) has two brilliance-fetch-template lines; it takes one" }
      $cur.Source = Get-FetchSpec $l 'brilliance-fetch-template' "the profile $profileLeaf's model $($cur.Name)"
      if (-not $cur.Source.File) { throw "the profile $profileLeaf's model $($cur.Name): its brilliance-fetch-template line names no file ('# brilliance-fetch-template: <owner/repo> <revision> <file>')" }
    }
  }
  foreach ($c in $out) {
    if ($c.Source -and -not $c.File) { Write-Host "serve: note: the profile's model $($c.Name) declares a chat template source (brilliance-fetch-template) and has no override-chat-template: line; the line is not used" }
  }
  return @($out | Where-Object { $_.File })
}
# The model file an entry serves (-Model's or -Fetch's over the profile's model:), $null for a repo id.
function Get-EntryModelPath([string]$name) {
  $all = @(Get-ProfileModels $lines)
  if ($serverEnv['BRILLIANCE_MODEL_PATH']) {
    $over = $(if ($ModelName) { $ModelName } elseif ($all.Count -eq 1) { $all[0].Name } else { '' })
    if ($name -eq $over) { return $serverEnv['BRILLIANCE_MODEL_PATH'] }
  }
  $e = @($all | Where-Object { $_.Name -eq $name }) | Select-Object -First 1
  if (-not $e) { return $null }
  $v = $e.Model.Trim().Trim('"', "'")
  if ($v -match '^[A-Za-z0-9][\w.-]*/[\w.-]+$' -and -not (Test-Path -LiteralPath $v)) { return $null }
  return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($v)
}
# A file of that name in the folder of the entry's model (a fetched repository brings its files there).
function Find-BesideModel([string]$name, [string]$file) {
  $mp = Get-EntryModelPath $name
  if (-not $mp) { return $null }
  $dir = $(if (Test-Path -LiteralPath $mp -PathType Container) { $mp } else { Split-Path -Parent $mp })
  if (-not $dir) { return $null }
  $c = Join-Path $dir ([IO.Path]::GetFileName($file.Replace('/', '\')))
  if (Test-Path -LiteralPath $c -PathType Leaf) { return $c }
  return $null
}
# The profile's path when it is there; else the copy beside the model; else, with -Fetch, the one its
# brilliance-fetch-template line fetches (checked against its SHA-256); else one a complete fetch left
# in the store. Each substitution says which file it used (BRILLIANCE_MODEL_TEMPLATE for radiance).
function Resolve-Templates {
  $set = [ordered]@{}
  $ask = (Test-CanAsk) -and -not ($WhatIf -or $Install -or $Advise -or $Check)
  foreach ($c in $templates) {
    $want = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($c.File)
    if (Test-Path -LiteralPath $want -PathType Leaf) { continue }
    $who = "the chat template of '$($c.Name)'"
    $leaf = [IO.Path]::GetFileName($c.File.Replace('/', '\'))
    $beside = Find-BesideModel $c.Name $c.File
    if ($beside) {
      Write-Host "serve: $who, $($c.File), is not there; using $beside, beside the model"
      $set[$c.Name] = $beside
      continue
    }
    if ($Fetch -and $c.Source -and -not (Test-CompanionHere $c.Source $want)) {
      $d = Get-FetchDest $c.Source
      Write-Host "serve: -Fetch: $who, $($c.Source.Repo) at $($c.Source.Rev), the file $($c.Source.File) into $($d.Dest) (its brilliance-fetch-template line)"
      $r = Invoke-HfGet $c.Source -Plan:$WhatIf -Kind 'template'
      $got = Complete-Fetch $c.Source $r.Rc "-Fetch, $who"
      Write-Host "serve: $who, $($c.File), is not there; using $got (its brilliance-fetch-template line)"
      $set[$c.Name] = $got
      continue
    }
    if ($c.Source) {
      $d = Get-FetchDest $c.Source
      if ((Test-Path -LiteralPath $d.Manifest) -and (Test-Path -LiteralPath $d.Path -PathType Leaf)) {
        Write-Host "serve: $who, $($c.File), is not there; using the copy a complete fetch left, $($d.Path) (verified then: $($d.Manifest))"
        $set[$c.Name] = $d.Path
        continue
      }
    }
    $how = $(if ($c.Source) { ".\serve.ps1 $Profile -Fetch fetches it from $($c.Source.Repo) at $($c.Source.Rev), the file $($c.Source.File) (the profile's brilliance-fetch-template line)" }
             else { 'the profile names no download for it (no brilliance-fetch-template line)' })
    Write-Host "serve: WARNING: $who is missing: $($c.File) is not there, and no $leaf is beside the model. The model needs it to read chat requests; $how."
    if ($Check -or $WhatIf -or $Advise) { continue }
    if ($ask -and $c.Source) {
      if (Read-YesNo "Download $who ($($c.Source.File)) from $($c.Source.Repo) now?" $true) {
        $r = Invoke-HfGet $c.Source
        $set[$c.Name] = Complete-Fetch $c.Source $r.Rc "the download of $who"
        continue
      }
    }
    throw "stopped: $who is missing ($($c.File)); $how, or put $leaf beside the model, or point override-chat-template: at your copy"
  }
  if ($set.Count) {
    foreach ($k in $set.Keys) { if ($set[$k] -match '\|') { throw "the chat template path $($set[$k]) holds a '|'" } }
    $serverEnv['BRILLIANCE_MODEL_TEMPLATE'] = (@($set.Keys | ForEach-Object { "$_=$($set[$_])" }) -join '|')
  }
}
# THE LOOPER ADAPTER (docs\LOOP.md): a Looper model's plugin-options looper-adapter: (a .safetensors file
# with its same-stem .json beside it, from the adapter's Hugging Face repository), declared inside the
# model's entry with
#     # brilliance-fetch-adapter: <owner/repo> <revision> <file.safetensors>
# The profile's path is used when it is there. Else a copy is looked up by that repository in the model
# folders (the -Fetch store: -ModelDir, BRILLIANCE_HF_CACHE or settings.json model_dir; the package's
# user\models and models; the hf folder the profile's own path names; and the folder the model sits in),
# each as <folder>\<owner>\<repo>\<file>. With -Fetch, or a yes in a console, the line's file and its .json
# are fetched (checked like the model). A substitution reaches radiance as BRILLIANCE_MODEL_ADAPTER, and
# the profile is not edited. Found nowhere, a start stops naming the file and how to get it.
function Get-Adapters([string[]]$text) {
  $out = @(); $inModels = $false; $cur = $null
  foreach ($l in $text) {
    if ($l -match '^([A-Za-z_][\w-]*)\s*:') { $inModels = ($Matches[1] -eq 'models'); $cur = $null; continue }
    if (-not $inModels) { continue }
    if ($l -match '^  ([^\s#][^:]*?)\s*:') { $cur = [pscustomobject]@{ Name = $Matches[1]; File = ''; Mode = ''; Source = $null }; $out += $cur; continue }
    if (-not $cur) { continue }
    if ($l -match '^\s{4,}looper-adapter\s*:\s*(.*?)\s*(\s#.*)?$') {
      $v = $Matches[1].Trim().Trim('"', "'")
      if ($v -and $v -notmatch '^(off|none)$') { $cur.File = $v }
    } elseif ($l -match '^\s{4,}looper-mode\s*:\s*["'']?([\w-]+)') {
      $cur.Mode = $Matches[1]
    } elseif ($l -match '^\s+#\s*brilliance-fetch-adapter\s*:') {
      if ($cur.Source) { throw "the profile $profileLeaf's model $($cur.Name) has two brilliance-fetch-adapter lines; it takes one" }
      $cur.Source = Get-FetchSpec $l 'brilliance-fetch-adapter' "the profile $profileLeaf's model $($cur.Name)"
      if ($cur.Source.File -notmatch '\.safetensors$') { throw "the profile $profileLeaf's model $($cur.Name): its brilliance-fetch-adapter line names no .safetensors file ('# brilliance-fetch-adapter: <owner/repo> <revision> <file.safetensors>')" }
    }
  }
  foreach ($c in $out) {
    if ($c.Source -and -not $c.File) { Write-Host "serve: note: the profile's model $($c.Name) declares an adapter source (brilliance-fetch-adapter) and has no looper-adapter: line; the line is not used" }
  }
  return @($out | Where-Object { $_.File -and $_.Mode -ne 'off' })
}
# The adapter's .json, beside it with the same stem (the Looper reads both).
function Get-AdapterJson([string]$file) { return [IO.Path]::ChangeExtension($file, '.json') }
# The model folders an adapter's repository is looked up in, each that exists, in order.
function Get-AdapterRoots($c) {
  $roots = New-Object System.Collections.Generic.List[string]
  $add = { param($p) if ($p -and (Test-Path -LiteralPath $p -PathType Container)) { $r = (Resolve-Path -LiteralPath $p).Path; if (-not $roots.Contains($r)) { $roots.Add($r) } } }
  try { & $add (Get-FetchStore) } catch { }
  & $add (Join-Path $PSScriptRoot 'user\models')
  & $add (Join-Path $PSScriptRoot 'models')
  $hf = $c.File.Replace('\', '/') -split '/hf/', 2
  if ($hf.Count -eq 2) { & $add ($hf[0] + '/hf') }
  $mp = Get-EntryModelPath $c.Name
  if ($mp) {
    $dir = $(if (Test-Path -LiteralPath $mp -PathType Container) { $mp } else { Split-Path -Parent $mp })
    # <folder>\<owner>\<repo>\<file>.rad: the folder two levels above the model's own.
    if ($dir) { $up = Split-Path -Parent $dir; if ($up) { & $add (Split-Path -Parent $up) } }
  }
  return @($roots)
}
function Find-Adapter($c) {
  if (-not $c.Source) { return $null }
  $names = @(Get-RepoNames $c.Source.Repo)
  foreach ($root in (Get-AdapterRoots $c)) {
    $f = Join-Path (Join-Path $root ($names[0] -replace '/', '\')) ($c.Source.File -replace '/', '\')
    if ((Test-Path -LiteralPath $f -PathType Leaf) -and (Test-Path -LiteralPath (Get-AdapterJson $f) -PathType Leaf)) { return $f }
    # A renamed repository (RENAMED REPOSITORIES): the same file under an old name's folder.
    if ($names.Count -gt 1) {
      $hit = Find-RenamedCopy $f
      if ($hit -and (Test-Path -LiteralPath (Get-AdapterJson $hit.Path) -PathType Leaf)) { return $hit.Path }
    }
  }
  return $null
}
# The adapter and its .json, fetched into the store (each checked against its SHA-256).
function Invoke-AdapterFetch($c, [string]$who, [switch]$Plan) {
  $json = [pscustomobject]@{ Repo = $c.Source.Repo; Rev = $c.Source.Rev; File = (Get-AdapterJson $c.Source.File) -replace '\\', '/' }
  $r = Invoke-HfGet $c.Source -Plan:$Plan -Kind 'adapter'
  $got = Complete-Fetch $c.Source $r.Rc $who
  $r = Invoke-HfGet $json -Plan:$Plan -Kind 'adapter'
  [void](Complete-Fetch $json $r.Rc "$who (its .json)")
  return $got
}
function Resolve-Adapters {
  $set = [ordered]@{}
  $ask = (Test-CanAsk) -and -not ($WhatIf -or $Install -or $Advise -or $Check)
  foreach ($c in $adapters) {
    $want = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($c.File)
    $who = "the Looper adapter of '$($c.Name)'"
    $from = if ($c.Source) { "$($c.Source.Repo) at $($c.Source.Rev), the file $($c.Source.File) and its .json" } else { '' }
    if ($Fetch -and $c.Source -and -not ((Test-Path -LiteralPath $want -PathType Leaf) -and (Test-Path -LiteralPath (Get-AdapterJson $want) -PathType Leaf))) {
      $found = Find-Adapter $c
      if (-not $found) {
        Write-Host "serve: -Fetch: $who, $from, into $((Get-FetchDest $c.Source).Dest) (its brilliance-fetch-adapter line)"
        $found = Invoke-AdapterFetch $c "-Fetch, $who" -Plan:$WhatIf
      }
      if ($found -ine $want) { Write-Host "serve: $who, $($c.File), is not there; using $found"; $set[$c.Name] = $found }
      continue
    }
    if ((Test-Path -LiteralPath $want -PathType Leaf) -and
        (-not $desktopOffline -or -not $c.Source -or (Test-Path -LiteralPath (Get-AdapterJson $want) -PathType Leaf))) {
      if (-not (Test-Path -LiteralPath (Get-AdapterJson $want) -PathType Leaf)) {
        Write-Host "serve: WARNING: $who, $want, has no $([IO.Path]::GetFileName((Get-AdapterJson $want))) beside it; the Looper reads both"
      }
      continue
    }
    $found = Find-Adapter $c
    if ($found) {
      Write-Host "serve: $who, $($c.File), is not there; using $found (found by its repository, $($c.Source.Repo), in the model folder)"
      $set[$c.Name] = $found
      continue
    }
    $looked = @(Get-AdapterRoots $c) -join '; '
    $how = if ($c.Source) { ".\serve.ps1 $Profile -Fetch fetches it from $from" } else { 'the profile names no download for it (no brilliance-fetch-adapter line)' }
    $where = if ($c.Source -and $looked) { ", and no copy of $($c.Source.Repo)/$($c.Source.File) is in the model folders ($looked)" } else { '' }
    Write-Host "serve: WARNING: $who is missing: $($c.File) is not there$where. $how."
    if ($Check -or $WhatIf -or $Advise) { continue }
    if ($ask -and $c.Source) {
      if (Read-YesNo "Download $who ($($c.Source.File) and its .json) from $($c.Source.Repo) now?" $true) {
        $set[$c.Name] = Invoke-AdapterFetch $c "the download of $who"
        continue
      }
    }
    throw "stopped: $who is missing: $($c.File) is not there$where; $how, or set looper-adapter: to your copy (docs\LOOP.md)"
  }
  if ($set.Count) {
    foreach ($k in $set.Keys) { if ($set[$k] -match '\|') { throw "the adapter path $($set[$k]) holds a '|'" } }
    $serverEnv['BRILLIANCE_MODEL_ADAPTER'] = (@($set.Keys | ForEach-Object { "$_=$($set[$_])" }) -join '|')
  }
}
$sidecars = @(Get-Sidecars $lines)
$companions = @(Get-Companions $lines)
$templates = @(Get-Templates $lines)
$adapters = @(Get-Adapters $lines)
# -Fetch: the profile's model, fetched (or found whole) and verified, then served as -Model would.
if ($Fetch -and -not $Model) { Invoke-Fetch }
elseif ($Fetch) { Write-Host "serve: -Fetch with -Model: the model is $($serverEnv['BRILLIANCE_MODEL_PATH']); only the files the profile declares beside it are fetched" }
# A profile's model: under one name of a renamed repository that is not there, found under the other
# (RENAMED REPOSITORIES above): served in place for a profile of one model, named for one of several.
if (-not $serverEnv['BRILLIANCE_MODEL_PATH']) {
  $profileModels = @(Get-ProfileModels $lines)
  foreach ($pmEntry in $profileModels) {
    $v = $pmEntry.Model.Trim().Trim('"', "'")
    if (-not $v -or $v -match '^[A-Za-z0-9][\w.-]*/[\w.-]+$' -or (Test-Path -LiteralPath $v)) { continue }
    $hit = Find-RenamedCopy ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($v))
    if (-not $hit) { continue }
    if ($profileModels.Count -eq 1) {
      $serverEnv['BRILLIANCE_MODEL_PATH'] = $hit.Path
      $serverFrom['BRILLIANCE_MODEL_PATH'] = 'the renamed-repository check'
      Write-Host "serve: the profile's model: $v is not there; using $($hit.Path), the same file under the repository's $($hit.Kind) name $($hit.Name) ($($hit.How); repo-aliases.json)"
    } else {
      Write-Host "serve: note: model $($pmEntry.Name)'s model: $v is not there; the same file is $($hit.Path), under the repository's $($hit.Kind) name $($hit.Name) ($($hit.How)). Serve it with -Model `"$($hit.Path)`" -ModelName $($pmEntry.Name)"
    }
  }
}
# The drafters (THE DRAFTER above). -Cpu turns drafting off for every model, the drafter files too.
if (-not $Cpu -and ($companions.Count -or $Draft)) { Resolve-Companions }
# The weight sidecars (THE SIDECAR above), for -Cpu too.
if ($sidecars.Count -or $Sidecar) { Resolve-Sidecars }
# The chat templates (THE CHAT TEMPLATE above), for -Cpu too.
if ($templates.Count) { Resolve-Templates }
# The Looper adapters (THE LOOPER ADAPTER above).
if ($adapters.Count) { Resolve-Adapters }
if ($desktopPlan) {
  if ($desktopCalls.Count) { throw $changedPlan }
  Assert-DesktopFiles
  # A higher-priority local substitute could appear while the model transfers.
  # Desktop always has one entry, so an override is a single name=path.
  foreach ($kind in 'draft', 'sidecar', 'template', 'adapter') {
    $local = $desktopPlan.local.$kind
    if (-not $local) { continue }
    $override = $serverEnv["BRILLIANCE_MODEL_$($kind.ToUpperInvariant())"]
    if ($override) {
      $actual = ($override -split '=', 2)[1]
    } else {
      $configured = switch ($kind) {
        draft { $companions[0].Draft }
        sidecar { $sidecars[0].File }
        template { $templates[0].File }
        adapter { $adapters[0].File }
      }
      $actual = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($configured)
    }
    if ($actual -ine $local.path) { throw $changedPlan }
  }
}
# BRILLIANCE_SERVE_TEST_NO_START=1 (win\tests only): a start decides everything above (the cards, the
# drafter answers, the variables), then prints it as -WhatIf does and starts nothing.
if ($env:BRILLIANCE_SERVE_TEST_NO_START -eq '1' -and -not ($Check -or $Install -or $Advise)) { $WhatIf = $true }

# The model each entry will serve: the profile's model: lines, with -Model's or -Fetch's file over
# the entry it replaces. One this release does not serve is refused here, before radiance loads
# anything; in a profile of several models (none of which need load at start) it is reported and
# left to radiance, as is an entry marked 'warn'.
$served = @(Get-ProfileModels $lines)
if ($serverEnv['BRILLIANCE_MODEL_PATH']) {
  $over = $(if ($ModelName) { $ModelName } elseif ($served.Count -eq 1) { $served[0].Name } else { '' })
  $served = @($served | Where-Object { $_.Name -ne $over }) +
            [pscustomobject]@{ Name = $over; Model = $serverEnv['BRILLIANCE_MODEL_PATH']; From = $serverFrom['BRILLIANCE_MODEL_PATH'] }
}
foreach ($s in $served) {
  $hit = Find-DeprecatedModel $s.Model
  if (-not $hit) { continue }
  $from = if ($s.PSObject.Properties['From']) { "$($s.From)'s model" } else { "the profile's model" }
  $label = $(if ($s.Name) { "$from for '$($s.Name)', $($s.Model)," } else { "$from, $($s.Model)," })
  $msg = Format-Deprecated $hit $label
  if ($hit.Entry.Act -eq 'refuse' -and ($served.Count -eq 1 -or $s.PSObject.Properties['From'])) { throw $msg }
  Write-Host "serve: note: $msg"
}
# Resolve after file and companion overrides so estimates and starts see the
# same container. The normal engine still owns architecture claims and ABI checks.
$directive = @($lines -match '^\s*#\s*brilliance-plugin:')
$pluginHome = ''
# OpenCast uses a separate catalog home and explicit kernel order. A model
# patch must never silently replace the user's steering configuration.
$openCast = $selection.Kernels -contains 'opencast'
if ($openCast -and ($Plugin -or $directive.Count)) {
  throw 'Choose either an OpenCast profile or a model patch.'
}
$effectivePlugin = if ($selection.Looper) { 'looper' } else { '' }
if ($Plugin -or $directive.Count) {
  if ($Cpu -or $served.Count -ne 1 -or $service) { throw 'Select a plugin for a single GPU-backed model outside service mode.' }
}
if (-not $openCast -and -not $service -and -not $Cpu -and $served.Count -eq 1 -and
    ($Plugin -or $directive.Count -or (-not $selection.Looper -and
     (-not $selection.Kernels.Count -or $selection.Kernels -contains 'nano_r4d' -or $selection.Kernels -contains 'q4g_kernels' -or $DesktopGeneration -ge 0 -or $SwitchCheck)))) {
  $inputModel = $served[0].Model
  if (-not $serverEnv['BRILLIANCE_MODEL_PATH']) { $inputModel = $inputModel.Trim().Trim('"', "'") }
  $resolver = Join-Path $PSScriptRoot 'dashboard\model_plugins.py'
  if ($inputModel -and [IO.Path]::GetExtension($inputModel) -eq '.rad' -and
      (Test-Path -LiteralPath $inputModel -PathType Leaf) -and (Test-Path -LiteralPath $resolver -PathType Leaf)) {
    $python = Join-Path $PSScriptRoot 'runtime\python\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source }
    $requested = if ($Plugin) { $Plugin } else { '-' }
    $stockSelection = Select-BrlActivation @() $catalog $false
    $stockHomes = @((Resolve-BrlActivation $stockSelection $bin $env:RADIANCE_HOME $Profile $true).Homes)
    $decision = & $python -I -B $resolver $inputModel $yaml $requested @stockHomes
    if ($LASTEXITCODE) { throw 'Could not select a model plugin. Check the plugin choice above.' }
    $decision = $decision | ConvertFrom-Json
    if ($selection.Looper -and ($decision.selected -ne 'looper' -or $decision.kernels -or $decision.home)) {
      throw 'The selected model patch would replace the Looper profile. Choose a stock profile to change patches.'
    }
    $effectivePlugin = $decision.selected
    if ($decision.warning) { Write-Warning $decision.warning }
    if ($decision.kernels) {
      $order = $decision.kernels -join ','
      $selection = Select-BrlActivation @("  kernels: $order") $catalog $false
      $serverEnv['BRILLIANCE_SERVER_KERNELS'] = $order
      $serverFrom['BRILLIANCE_SERVER_KERNELS'] = "model plugin $($decision.selected)"
      $pluginHome = $decision.home
      Write-Host "serve: model plugin $($decision.selected) for $($served[0].Name)"
    }
  } elseif ($Plugin -or $directive.Count) { throw 'Model patch selection requires a local .rad file and the packaged resolver.' }
}
if ($pluginHome) {
  $activation = Resolve-ModelActivation $pluginHome
  $activation.Reason = "model plugin $pluginHome"
} elseif ($selection.Looper) {
  $activation = $looperActivation
} else {
  $activation = Resolve-BrlActivation $selection $bin $env:RADIANCE_HOME $Profile ($WhatIf -or $Check)
}
if ($selection.Kernels -contains 'q4g_kernels') {
  # Only the selected child receives this switch. Coupled MTP depends on it.
  $serverEnv['Q4G_DRAFT_RERANK'] = '1'
  $serverFrom['Q4G_DRAFT_RERANK'] = 'Flash-Next Coder plugin'
}
if ($activation.Reason) {
  $serverEnv['RADIANCE_HOME'] = $activation.Homes -join ';'
  $serverFrom['RADIANCE_HOME'] = $activation.Reason
}
if ($selection.Looper) {
  # A host build can check option schemas and adapter paths. Only the
  # gfx12 build has device rows for loopk.
  if (-not ($Check -or $WhatIf) -and ($Cpu -or -not ($activation.Homes | Where-Object {
    Test-Path -LiteralPath (Join-Path $_ 'kernels\libr4d.dll') -PathType Leaf
  }))) { throw 'Looper GPU profiles require RDNA4 (gfx12). Choose a stock profile.' }
  # An explicit list filters out all unnamed kernels. Leave an implicit
  # list alone so the engine discovers every library in both homes.
  if ($selection.Kernels.Count -and -not ($selection.Kernels | Where-Object { (Get-BrlKernelStem $_) -eq 'loopk' })) {
    $serverEnv['BRILLIANCE_SERVER_KERNELS'] = ($selection.Kernels + 'loopk') -join ','
    $serverFrom['BRILLIANCE_SERVER_KERNELS'] = 'the profile''s Looper options'
  }
}
# BRILLIANCE_MODEL_NAME names the model BRILLIANCE_MODEL_PATH replaces; with -ModelName given for -Draft
# alone there is no path, and radiance's reader refuses the name without one.
if (-not $serverEnv['BRILLIANCE_MODEL_PATH']) { $serverEnv['BRILLIANCE_MODEL_NAME'] = $null }
foreach ($n in $serverEnv.Keys) { if ($serverEnv[$n]) { Write-Host "serve: environment $n=$($serverEnv[$n]) (from $($serverFrom[$n]); over the profile)" } }

# Set for radiance, and this shell's own values put back after it (a value like
# BRILLIANCE_MAILBOX_MEM would otherwise carry over to every later start from this console). The
# cards and the server overrides too; an unset one ($null) is removed for radiance (Set-BrlProcessEnv:
# under PowerShell 7.5 a plain SetEnvironmentVariable would leave it set to '', discussion #21).
$envSaved = @{}
function Set-RunEnv([hashtable]$extra = @{}) {
  # Every radiance start below comes through here: the runtime selector as first read, or nothing starts.
  Assert-BrlSelector
  $all = [ordered]@{}
  foreach ($n in $envOrder) { $all[$n] = $envSet[$n] }
  foreach ($n in $serverEnv.Keys) { $all[$n] = $serverEnv[$n] }
  $all['HIP_VISIBLE_DEVICES'] = $(if ($mask) { $mask } else { $null })
  foreach ($n in $secretEnv.Keys) { $all[$n] = $secretEnv[$n] }
  foreach ($n in $extra.Keys) { $all[$n] = $extra[$n] }
  foreach ($n in $all.Keys) {
    if (-not $envSaved.ContainsKey($n)) { $envSaved[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }
    Set-BrlProcessEnv $n $all[$n]
  }
}

# The listener and key as radiance's own reader takes them from this profile with these variables
# (radiance --check, which reads the file and serves nothing; no card): host, port, key and where
# each came from. Ok is false, with radiance's words in Out, when it refuses the file.
function Get-ServerView([hashtable]$extra = @{}) {
  Set-RunEnv $extra
  try {
    $ErrorActionPreference = 'Continue'
    $o = & $exePath --config $yaml --check 2>&1 | ForEach-Object { "$_" }
    $rc = $LASTEXITCODE
  } finally { Restore-RunEnv; $ErrorActionPreference = 'Stop' }
  $v = [pscustomobject]@{ Ok = ($rc -eq 0); Out = ($o -join "`n"); Host = ''; HostFrom = ''; Port = ''; PortFrom = ''; Key = '' ; KeyEnv = '' }
  foreach ($l in $o) {
    if ($l -match 'server host (\S*) \((.*?)\), port (\d+) \((.*?)\), api key (.*)$') {
      $v.Host = $Matches[1]; $v.HostFrom = $Matches[2]; $v.Port = $Matches[3]; $v.PortFrom = $Matches[4]; $v.Key = $Matches[5]
      if ($v.Key -match '^env (\S+)') { $v.KeyEnv = $Matches[1] }
    }
    if ($l -match '--api-key-env: (\S+) is unset') { $v.KeyEnv = $Matches[1] }
  }
  return $v
}
function Restore-RunEnv {
  foreach ($n in @($envSaved.Keys)) { Set-BrlProcessEnv $n $envSaved[$n] }
  $envSaved.Clear()
}

# ===================================================================================== -Install
if ($Install) {
  if (-not $WhatIf) { Assert-Admin '-Install' }
  if (Get-Service -Name $Name -ErrorAction SilentlyContinue) {
    $unsafe = @(try { Get-InstalledServiceIssues $regKey $svcDir } catch { "it cannot be checked: $($_.Exception.Message)" })
    if ($unsafe.Count) {
      Write-Host "serve: WARNING: the installed service $Name runs as LocalSystem from files another account can change, or that cannot be checked:`n    $($unsafe -join "`n    ")`n  Remove it with -Uninstall, then install from a package an administrator unpacked under $env:ProgramFiles."
    }
    throw "a service $Name is installed already: remove it first (.\serve.ps1 $Profile -Uninstall$(if ($PSBoundParameters.ContainsKey('Name')) { " -Name $Name" }))"
  }
  # The service's environment (cards, model store, profile/-Env lines and -Listen/-Port/-ApiKey/-Ppc/
  # RADIANCE_HOME), deduplicated in Set-RunEnv's precedence order. Computed first so the ACL check
  # below covers the RADIANCE_HOME the service will actually run with: set for it, else the
  # machine's, else the package's own.
  $svcEnv = @(Get-ServiceEnvList $envSet $envOrder $serverEnv $mask $env:BRILLIANCE_HF_CACHE)
  $svcHomeEntry = @($svcEnv | Where-Object { $_ -like 'RADIANCE_HOME=*' }) | Select-Object -First 1
  $svcHomeVal = $(if ($svcHomeEntry) { $svcHomeEntry.Substring(14) } else { [Environment]::GetEnvironmentVariable('RADIANCE_HOME', 'Machine') })
  $svcHomes = @(if ($svcHomeVal) { $svcHomeVal -split ';' } elseif (-not $env:RADIANCE_HOME) { $activation.Homes })
  $svcCode = Get-ServiceCode $exePath $svcHomes
  foreach ($recording in $expertFiles) { $svcCode.Trees += $recording.Path }
  if ($WhatIf) {
    $unsafe = @(Get-ServicePathIssues $svcCode.Trees $svcCode.Folders)
    if ($unsafe.Count) { Write-Host "serve: WARNING: -Install would refuse this: $(Format-ServiceIssues $unsafe)" }
  } else { Assert-ServiceCode $svcCode }
  $keyVar = ''
  $keyValue = ''
  if ($ApiKey -like 'env:*') {
    $keyVar = $ApiKey.Substring(4)
    $keyValue = $(if ($secretEnv.ContainsKey($keyVar)) { $secretEnv[$keyVar] } else { [Environment]::GetEnvironmentVariable($keyVar) })
    if (-not $keyValue) { throw "-ApiKey env:${keyVar}: $keyVar is not set in this shell, so there is no key to give the service. Set it (`$env:$keyVar = '...') and run again" }
    if ($keyValue -match "[`r`n]") { throw "-ApiKey env:${keyVar}: the key is more than one line" }
  }
  # What radiance's reader takes from the profile: first its own key setting (no -ApiKey), then the
  # listener as the service will have it.
  $fileView = Get-ServerView @{ BRILLIANCE_SERVER_API_KEY = $null }
  if (-not $fileView.Ok -and -not $fileView.KeyEnv) { throw "radiance refuses the profile ${yaml}:`n$($fileView.Out)" }
  # The service runs a copy of the profile as it is, readable by every local user (so are its logs):
  # a key does not go in it, whatever -ApiKey says.
  if ($fileView.Ok -and $fileView.Key -like 'in the file*') {
    throw "the profile holds an API key itself (api-key:), and the service's copy of it would be readable by every local user. Remove it from the profile and use -ApiKey env:NAME (the key goes in a file only SYSTEM and Administrators can read), or -ApiKey off"
  }
  $view = Get-ServerView @{ BRILLIANCE_SERVER_API_KEY = $(if ($ApiKey) { $ApiKey } else { 'off' }) }
  if (-not $view.Ok) { throw "radiance refuses the profile ${yaml} with these settings:`n$($view.Out)" }
  $svcKeyEnv = $(if ($keyVar) { $keyVar } elseif ($ApiKey -eq 'off') { '' } else { $fileView.KeyEnv })
  if (-not $ApiKey -and $fileView.KeyEnv) {
    Write-Host "serve: the profile names api-key-env: $($fileView.KeyEnv). The service (LocalSystem) reads it from the SYSTEM environment, not this shell's; -ApiKey env:$($fileView.KeyEnv) would store this shell's value in a key file only SYSTEM and Administrators can read instead."
  }
  Write-Host "serve: the service will listen on $($view.Host) port $($view.Port) (host from $($view.HostFrom), port from $($view.PortFrom)), $(if ($svcKeyEnv) { "API key from $svcKeyEnv" } else { 'no API key' })"
  if (-not $svcKeyEnv -and $view.Host -notin @('127.0.0.1', 'localhost', '::1')) {
    Write-Host "serve: the service will listen on $($view.Host) with no API key: whatever reaches that port can use it"
  }
  $srv = @{ host = $view.Host; port = $view.Port }
  if ($fromSettings.Count) { Write-Host "serve: the service takes these as this start would ($settingsFile and the environment), into its own environment: $($fromSettings -join '; ')" }

  $svcYaml = Join-Path $svcDir "$Name.yaml"
  $svcLog = if ($Log) { [IO.Path]::GetFullPath($Log) } else { Join-Path $svcDir "$Name.log" }
  $cmd = "$(Quote-Arg $exePath) --service $Name --config $(Quote-Arg $svcYaml)"
  if ($Log) { $cmd += " --log $(Quote-Arg $svcLog)" }
  if ($keyVar) { $cmd += " --env-from-file $(Quote-Arg "$keyVar=$keyFile")" }
  if ($StopTimeoutS -ne 180) { $cmd += " --stop-timeout $StopTimeoutS" }
  if ($cmd -match '%') { Write-Host "serve: note: the service's command line has a %; the SCM expands %NAME% in it when it starts the service" }

  Add-Note "the folders: $dataDir and $svcDir (SYSTEM and Administrators full control, local users read)"
  Add-ProtectDir $dataDir $true
  Add-ProtectDir $svcDir $true
  if ($keyVar) {
    Add-Note "the key folder: $keyDir (SYSTEM and Administrators only)"
    Add-ProtectDir $keyDir $false
  }
  $profileText = [IO.File]::ReadAllText($yaml, [Text.Encoding]::UTF8)
  foreach ($recording in $expertFiles) {
    # The service YAML moves to ProgramData. Keep pointing at the packaged routing file.
    $profileText = $profileText.Replace($recording.Line, (($recording.Line -replace 'expert-profile:.*$', '') + 'expert-profile: "' + $recording.Path.Replace('\', '/') + '"'))
  }
  Add-Note "the YAML the service runs: a copy of the profile $yaml. Edit this copy and reload (docs/SERVICE.md in the ZIP) to change a model"
  Add-ReplaceFile $svcYaml $profileText '<the profile below>' $profileText
  if ($keyVar) {
    Add-Note "the key: this shell's `$env:$keyVar, never printed; the service sets $keyVar from this file"
    Add-ReplaceFile $keyFile $keyValue "`$env:$keyVar <not shown>" ''
  }
  Add-Note "radiance reads the YAML the way the service will, with its BRILLIANCE_SERVER_* values (no card is used)"
  Add-Native $exePath "--config $(Quote-Arg $svcYaml) --check"
  Add-Note "checked again just before the service exists: only administrators can change what it runs"
  Add-Ps "Assert-ServiceCode $(($svcCode.Trees | ForEach-Object { Quote-Ps $_ }) -join ', ')" { param($d) Assert-ServiceCode $d.Code } @{ Code = $svcCode }
  Add-Note "the service: LocalSystem, its own process, $(if ($Manual) { 'started on demand' } else { 'a delayed automatic start at boot' })"
  $startType = if ($Manual) { 'demand' } else { 'delayed-auto' }
  Add-Native $scExe "create $Name binPath= $(Quote-Arg $cmd) start= $startType DisplayName= $(Quote-Arg "Brilliance ($stem)")"
  Add-Native $scExe "description $Name $(Quote-Arg "Brilliance (radiance) local inference server: $stem. docs/SERVICE.md")"
  if ($NoRestart) {
    Add-Note "recovery: none, ever (-NoRestart)"
    Add-Native $exePath "--service-config $(Quote-Arg $Name) --failure-actions 86400 none/0"
  } else {
    Add-Note "recovery: the first failure in a day restarts it after 2 minutes, every later one does nothing (not into a card that is in trouble again)"
    Add-Native $exePath "--service-config $(Quote-Arg $Name) --failure-actions 86400 restart/120000,none/0"
  }
  Add-Note "a non-zero exit nobody asked for is a failure too, not only a crash (a requested stop never is)"
  Add-Native $exePath "--service-config $(Quote-Arg $Name) --failure-actions-flag 1"
  $preMs = [Math]::Max(180000, $StopTimeoutS * 1000)
  Add-Note "at shutdown the SCM waits up to $($preMs / 1000) s (PRESHUTDOWN) for the drain"
  Add-Native $exePath "--service-config $(Quote-Arg $Name) --preshutdown-ms $preMs"
  if ($svcEnv.Count) {
    $shownEnv = ($svcEnv | ForEach-Object { Quote-Ps $_ }) -join ', '
    Add-Note "the service's environment (not secret: readable by local users)"
    Add-Ps "Set-ItemProperty -LiteralPath $(Quote-Ps $regKey) -Name Environment -Type MultiString -Value @($shownEnv)" {
      param($d) Set-ItemProperty -LiteralPath $d.Key -Name Environment -Type MultiString -Value $d.Env
    } @{ Key = $regKey; Env = [string[]]$svcEnv }
  }
  Add-Native $scExe "qfailure $Name"

  if ($WhatIf) {
    Show-Steps '-Install'
    exit 0
  }
  Write-Host "serve: installing the service $Name"
  # The check step reads the copy with the overrides the service will have.
  Set-RunEnv
  try { Invoke-Steps } finally { Restore-RunEnv }
  $h = if ($srv['host'] -and $srv['host'] -notin @('0.0.0.0', '::')) { $srv['host'] } else { '127.0.0.1' }
  $p = if ($srv['port']) { $srv['port'] } else { '8000' }
  Write-Host "serve: installed $Name. It is not started yet:"
  Write-Host "  start:   Start-Service $Name      (or sc.exe start $Name)"
  Write-Host "  ready:   Invoke-RestMethod http://${h}:$p/health   (a model takes minutes to load)"
  Write-Host "  log:     $svcLog"
  Write-Host "  stop:    Stop-Service $Name       (the drain; never a kill)"
  Write-Host "  remove:  .\serve.ps1 $Profile -Uninstall$(if ($PSBoundParameters.ContainsKey('Name')) { " -Name $Name" })"
  if ($srv['host'] -and $srv['host'] -notin @('127.0.0.1', 'localhost', '::1')) {
    Write-Host "  the LAN: allow the port for the private network only, if no rule does yet (elevated):"
    Write-Host "    New-NetFirewallRule -DisplayName '$Name' -Direction Inbound -Protocol TCP -LocalPort $p -Program '$exePath' -RemoteAddress LocalSubnet -Profile Private -Action Allow"
  }
  exit 0
}

$exe = $exePath
if ($Check) {
  # radiance's stderr as plain lines: under Windows PowerShell 5.1 a caller's 2>&1 (serve.ps1 ...
  # -Check 2>&1) turns each stderr line of a native command into an ErrorRecord, which this script's
  # 'Stop' made a terminating NativeCommandError at radiance's first line. The exit code is
  # $LASTEXITCODE's, never $?'s.
  Set-RunEnv
  try {
    $ErrorActionPreference = 'Continue'
    & $exe --config $yaml --check 2>&1 | ForEach-Object { "$_" }
    $rc = $LASTEXITCODE
    # The process-per-card advisor's machine half: no card is touched (DXGI and the RAM figures).
    if (-not $Cpu) {
      & $exe --machine-report 2>&1 | ForEach-Object { "serve: $_" }
      if ($LASTEXITCODE -ne 0) { Write-Host "serve: (the machine report could not be read; exit $LASTEXITCODE)" }
    }
  } finally { Restore-RunEnv; $ErrorActionPreference = 'Stop' }
  exit $rc
}
if ($estimating) {
  $dir = (Resolve-Path -LiteralPath $EstimateDir).Path
  $base = Join-Path $dir 'plan'
  $start = @{
    FilePath = $exePath
    ArgumentList = "--estimate-gpu-memory $estimateBus --config $(Quote-Arg $yaml)"
    WindowStyle = 'Hidden'
    RedirectStandardOutput = (Join-Path $dir 'plan.stdout.log')
    RedirectStandardError = (Join-Path $dir 'plan.stderr.log')
    PassThru = $true
  }
  Set-RunEnv @{ BRILLIANCE_PLAN_FIGURES = $base }
  try {
    $child = Start-Process @start
    # Windows PowerShell 5.1 can lose a redirected child's exit code unless its handle is
    # retained before the wait. A missing exit code would turn a refusal into exit 0.
    try { $null = $child.Handle } catch { }  # still wait for a child that exited immediately
  } finally { Restore-RunEnv }
  # On first use Windows can spend over two minutes loading the packaged
  # plugins. Keep the companion, browser and native walkthrough waits longer.
  if (-not $child.WaitForExit(240000)) {
    Write-Host "serve: GPU memory estimation timed out; requesting Ctrl-Break (PID $($child.Id))."
    try {
      & (Join-Path $PSScriptRoot 'tools\stop-server.ps1') -ProcessId $child.Id -Exe $exePath -WaitS 15
    } finally {
      # A stuck process retains the Desktop operation slot until it actually leaves.
      $child.WaitForExit()
    }
    exit 124
  }
  $child.WaitForExit()  # drain both redirected streams
  $estimateExit = $child.ExitCode
  if ($null -eq $estimateExit) { throw 'The GPU memory estimate exited without a readable exit code.' }
  exit $estimateExit
}
if ($Advise) {
  # The advisor's profile half (core\ppc\advise.h): two --plan-only starts of the profile as it is
  # (BRILLIANCE_MODEL_PLAN_ONLY=1 turns plan-only on for radiance's reader; nothing is copied), each
  # writing its figures beside its log, then radiance --ppc-advise reads them with the machine.
  if (-not $AdviseDir) { $AdviseDir = Join-Path $env:LOCALAPPDATA ('Brilliance\advise\' + [IO.Path]::GetFileNameWithoutExtension($yaml)) }
  $AdviseDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($AdviseDir)
  New-Item -ItemType Directory -Force $AdviseDir | Out-Null
  Get-ChildItem -LiteralPath $AdviseDir -Filter 'plan-*' -File -ErrorAction SilentlyContinue | Remove-Item -Force
  $rc = 0
  foreach ($shape in @('one', 'ppc')) {
    $base = Join-Path $AdviseDir "plan-$shape"
    $extra = @{ BRILLIANCE_MODEL_PLAN_ONLY = '1'; BRILLIANCE_PLAN_FIGURES = $base
                BRILLIANCE_PPC = $(if ($shape -eq 'ppc') { '1' } else { '0' }); BRILLIANCE_PPC_LOG = $base }
    Write-Host "serve: -Advise: planning $(if ($shape -eq 'ppc') { 'one process a card' } else { 'in one process' }) (--plan-only; no weight is loaded); log $base.log"
    Set-RunEnv $extra
    try {
      $ErrorActionPreference = 'Continue'
      & $exe --config $yaml 2>&1 | ForEach-Object { "$_" } | Out-File -Encoding ascii -FilePath "$base.log"
      $prc = $LASTEXITCODE
    } finally { Restore-RunEnv; $ErrorActionPreference = 'Stop' }
    Write-Host "serve: -Advise: $shape plan exit $prc$(if ($prc -ne 0) { ' (refused or failed: the advice below says why; the log has the rest)' })"
  }
  Set-RunEnv
  try {
    $ErrorActionPreference = 'Continue'
    & $exe --machine-report 2>&1 | ForEach-Object { "serve: $_" }
    & $exe --ppc-advise $AdviseDir --config $yaml 2>&1 | ForEach-Object { "$_" }
    $rc = $LASTEXITCODE
    & $exe --ppc-advise $AdviseDir --config $yaml --json 2>$null | Out-File -Encoding ascii -FilePath (Join-Path $AdviseDir 'advice.json')
  } finally { Restore-RunEnv; $ErrorActionPreference = 'Stop' }
  Write-Host "serve: -Advise: logs and figures in $AdviseDir (advice.json)"
  exit $rc
}
# radiance reads the profile itself, and rereads it on a reload.
$reloadHint = "radiance reads $yaml itself: to change a model while it runs, edit that file and run tools\reload-server.ps1 -ProcessId <radiance's pid> (or POST /admin/reload). server: and cards: changes need a restart"
if ($Background) {
  if (-not $Log) {
    $Log = "radiance-" + [IO.Path]::GetFileNameWithoutExtension($yaml) + ".log"
    if ($eff.log_dir.Value) { $Log = Join-Path $eff.log_dir.Value $Log }
  }
  # A full path against this shell's location, so the helper (another PowerShell) and the message
  # below name the same file.
  $Log = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Log)
  $tools = Join-Path $PSScriptRoot 'tools'
  if (-not (Test-Path (Join-Path $tools 'serve-bg.ps1'))) { $tools = $PSScriptRoot + '\tools' }
  # This shell's own executable, not 'powershell' looked up on PATH: a service account's or a
  # trimmed environment may not find it there.
  $self = (Get-Process -Id $PID).Path
  $bgScript = Join-Path $tools 'serve-bg.ps1'
}
if ($WhatIf) {
  Write-Host "serve: -WhatIf: nothing was started. A start would set, for radiance only:"
  if ($mask) { Write-Host "     HIP_VISIBLE_DEVICES=$mask" }
  else { Write-Host "     (no HIP_VISIBLE_DEVICES: radiance sees every card HIP shows)" }
  foreach ($n in $envOrder) { Write-Host "     $n=$($envSet[$n])" }
  foreach ($n in $serverEnv.Keys) { if ($serverEnv[$n]) { Write-Host "     $n=$($serverEnv[$n])" } }
  Write-Host "  and run:"
  if ($Background) { Write-Host "     $(Quote-Arg $self) -NoProfile -ExecutionPolicy Bypass -File $(Quote-Arg $bgScript) -Bin $(Quote-Arg $bin) -Config $(Quote-Arg $yaml) -Log $(Quote-Arg $Log) -Append" }
  else { Write-Host "     $(Quote-Arg $exe) --config $(Quote-Arg $yaml)" }
  # What radiance's own reader makes of the profile with those values (radiance --check).
  $view = Get-ServerView
  if (-not $view.Ok) {
    Write-Host "  radiance refuses the profile as it would start:"
    $view.Out -split "`n" | ForEach-Object { Write-Host "       | $_" }
    exit 1
  }
  Write-Host "  radiance reads the profile as: host $($view.Host) (from $($view.HostFrom)), port $($view.Port) (from $($view.PortFrom)), API key $($view.Key)"
  foreach ($l in ($view.Out -split "`n")) {
    if ($l -match ': (device host: .*|kernels .*|model \S+: model from .*)$') { Write-Host "  radiance reads: $($Matches[1].Trim())" }
  }
  Write-Host "  $reloadHint"
  exit 0
}
Write-Host "serve: $reloadHint"
function Enter-FetchLaunch {
  # The dashboard's cancellation and this final launch step compete to create
  # the same file. If the cancellation won, never start a server from this run.
  try {
    $gate = [IO.File]::Open($env:BRILLIANCE_FETCH_GATE, 'CreateNew', 'Write', 'None')
    $gate.Dispose()
  } catch [IO.IOException] {
    if (-not [IO.File]::Exists($env:BRILLIANCE_FETCH_GATE)) { throw }
    Write-Host 'serve: download cancelled before Radiance started'
    exit 130
  }
}
if ($Background) {
  # The helper appends radiance's output, including the actual rank lines, to the launch preamble.
  Write-Host "serve: radiance startup report will be in $Log"
  $head = New-Object System.Collections.Generic.List[string]
  $head.Add("serve: $(Get-Date -Format 'yyyy-MM-dd h:mm:ss tt') $exe --config $yaml")
  foreach ($l in $cardLines) { $head.Add("serve: $l") }
  foreach ($n in $envOrder) { $head.Add("serve: environment $n=$($envSet[$n])") }
  foreach ($n in $serverEnv.Keys) { if ($serverEnv[$n]) { $head.Add("serve: environment $n=$($serverEnv[$n]) (from $($serverFrom[$n]))") } }
  $head.Add("serve: $reloadHint")
  New-Item -ItemType Directory -Force ([IO.Path]::GetDirectoryName($Log)) | Out-Null
  [IO.File]::WriteAllText($Log, (($head -join "`r`n") + "`r`n"))
  if ($env:BRILLIANCE_FETCH_GATE) { Enter-FetchLaunch }
  # THE FIRST START (libexec\brilliance\settings.ps1): a log gets no note; the Desktop app names a file
  # in its load's own folder for this start's decision, and shows the note itself. On that start's first
  # start radiance runs with BRILLIANCE_FIRST_START=1 (Get-BrlFirstStartEnv).
  $firstEnv = Get-BrlFirstStartEnv $false $false
  if ($env:BRILLIANCE_FIRST_START_STATE) {
    try {
      $firstStart = Get-BrlFirstStart $PSScriptRoot $userDir
      $firstEnv = Get-BrlFirstStartEnv $firstStart.First (Write-BrlFirstStartState $env:BRILLIANCE_FIRST_START_STATE $firstStart)
    } catch { }
  }
  Set-RunEnv $firstEnv
  try {
    $ErrorActionPreference = 'Continue'
    if ($DesktopGeneration -ge 0) {
      # Preserve the helper's PID output even when the optional identity cannot be written.
      $serverPid = $null
      & $self -NoProfile -ExecutionPolicy Bypass -File $bgScript -Bin $bin -Config $yaml -Log $Log -Append |
        ForEach-Object {
          if ("$_".Trim() -match '^[0-9]+$') { $serverPid = "$_".Trim() }
          $_
        }
    } else {
      & $self -NoProfile -ExecutionPolicy Bypass -File $bgScript -Bin $bin -Config $yaml -Log $Log -Append
    }
    $rc = $LASTEXITCODE
  } finally { Restore-RunEnv; $ErrorActionPreference = 'Stop' }
  if ($DesktopGeneration -ge 0 -and $rc -eq 0 -and $serverPid) {
    try {
      $identity = @{ generation = $DesktopGeneration; pid = [long]$serverPid
                     model_path = $serverEnv['BRILLIANCE_MODEL_PATH']; plugin = $effectivePlugin }
      [IO.File]::WriteAllText("$Log.identity.json", ($identity | ConvertTo-Json -Compress))
    } catch { Write-Warning 'Could not record the running model identity.' }
  }
  exit $rc
}
# The once-a-day release check, in a runspace of this process while the server runs (UPDATING).
if ($updScript) { & $updScript -StartRefresh -PackageDir $PSScriptRoot }
$launchLine = "serve: $exe --config $yaml"
Write-Host $launchLine
# 'Continue' for the server's run: with a caller's 2>&1 (serve.ps1 ... 2>&1 | Tee-Object) its stderr
# lines arrive as ErrorRecords, and 'Stop' would end this script at the first one while radiance
# runs on. Without a redirect radiance writes to the console directly, as before.
if ($env:BRILLIANCE_FETCH_GATE) { Enter-FetchLaunch }
# THE FIRST START (libexec\brilliance\settings.ps1): on the first start of an unpacked copy, a watch
# reads this console's last lines while radiance writes to it, says once that Windows Security is
# checking the new files when nothing new has shown for a while, and records the copy when the server
# listens. Only for a person's console: never with the output redirected. It changes no time limit.
# While the watch runs, radiance runs with BRILLIANCE_FIRST_START=1 (Get-BrlFirstStartEnv).
$firstWatch = $null
$firstEnv = Get-BrlFirstStartEnv $false $false
try {
  $firstStart = Get-BrlFirstStart $PSScriptRoot $userDir
  $redirected = $true
  try { $redirected = [Console]::IsOutputRedirected -or [Console]::IsErrorRedirected } catch { }
  if (Test-BrlFirstStartWatch $firstStart.First $true $Host.Name $redirected) {
    $firstWatch = Start-BrlFirstStartWatch $firstStart $Host.UI.RawUI $launchLine
  }
  $firstEnv = Get-BrlFirstStartEnv $firstStart.First ($null -ne $firstWatch)
} catch { $firstWatch = $null; $firstEnv = Get-BrlFirstStartEnv $false $false }
Set-RunEnv $firstEnv
try {
  $ErrorActionPreference = 'Continue'
  & $exe --config $yaml
  $rc = $LASTEXITCODE
} finally { Stop-BrlFirstStartWatch $firstWatch; Restore-RunEnv; $ErrorActionPreference = 'Stop' }
exit $rc
