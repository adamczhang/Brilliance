#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the RX 9060 (gfx1200) validation kit. Checks this package on one Radeon RX 9060 series
  card (gfx1200) and writes one report to attach to a GitHub issue. It never posts anything.
.DESCRIPTION
  The package's GPU code is built for gfx1201 (Radeon AI PRO R9700, RX 9070 series) and gfx1200 (RX
  9060 series, a preview the maintainers cannot run). This kit is for RX 9060 owners: it checks the
  gfx1200 half on their card. Run it from the unzipped package (docs\VALIDATE-GFX1200.md walks
  through it):

    powershell -NoProfile -ExecutionPolicy Bypass -File tools\validate-gfx1200.ps1 -Model <minicpm5-2b-iq8r.rad>

  The steps, in order, each printed as one line "RESULT <step> pass|fail|skip [note]":

    preflight   the package, Windows, the driver and the cards; refuses while a Brilliance or
                test process is running (one GPU process per card)
    cards       radiance --list-cards: the HIP runtime's devices and their PCI buses; picks the
                card (-Bus, or the only discrete card)
    target      rad-info --plugins on that card: the card's architecture must be one this
                package was built for (MANIFEST.json, toolchain.gpu_targets), and every kernel
                plugin must be built for it. A CARD THE PACKAGE IS NOT BUILT FOR STOPS THE KIT
                HERE: its kernels cannot run there, so nothing more is run on it. On a gfx1201
                card the kit says it is for RX 9060 owners and runs the same steps as a general
                check of the package on that card, with nothing to file for gfx1200
    device_test bin\device_test.exe -perf_: the device layer (memory, copies, streams, events)
    selftest    bin\r4d_selftest.exe, named cases only (--case), one at a time, each checked
                with --which first; never its default catalogue
    model       serve.ps1 minicpm5-2b-1card -Model <file> -Bus <bus> -Background on this card,
                until /health answers
    chat        one chat request to it
    stop        tools\stop-server.ps1: Ctrl-Break, then the log must end "radiance exit status 0".
                Nothing is ever ended by force

  Without -Model the model, chat and stop steps are skipped (the kit downloads nothing).
  The report (report.md, beside every step's log in -Out) holds the results and the system details
  (GPU, driver, Windows build, package version, CPU, RAM), with personal paths, the user and computer
  names, e-mail and IP addresses, and anything shaped like a token or key replaced. At the end the
  kit prints how to file it: a prefilled new-issue link (the "gfx1200 validation" form) and a
  gh issue create command, for you to run yourself. It offers them only for a gfx1200 card.

  Exit status: 0 every step that ran passed; 1 a step failed; 2 the package is not built for the
  card's architecture, nothing was run on it; 3 refused before starting (a running process, no card,
  a wrong argument); 4 a process did not end within -StepTimeoutMin and was left running (never
  ended by force: restart Windows if it stays).

  Windows PowerShell 5.1 compatible; ASCII only.
.PARAMETER Bus
  The PCI bus of the card to check (decimal, as Device Manager shows it). Needed only when more
  than one discrete card is visible.
.PARAMETER Model
  The MiniCPM5-2B IQ8R container (minicpm5-2b-iq8r.rad, 3.04 GiB) for the model step. Without it
  the model, chat and stop steps are skipped.
.PARAMETER Port
  The loopback port the model step serves on (default 8000). It must be free.
.PARAMETER Out
  The folder for the report and the logs (default user\validation\<date-time> in the package).
.PARAMETER IgnoreOtherProcesses
  Start although another radiance, r4d_selftest or device_test process is running. Only for a
  machine with several cards where you know those processes use other cards: two GPU processes on
  one card can fail each other's checks.
.PARAMETER StepTimeoutMin
  How long one test process may run before the kit stops waiting for it (default 20). It is left
  running, never ended by force.
#>
[CmdletBinding()]
param(
  [string]$Bus = '',
  [string]$Model = '',
  [int]$Port = 8000,
  [string]$Out = '',
  [int]$StepTimeoutMin = 20,
  [switch]$IgnoreOtherProcesses
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Utf8 = New-Object Text.UTF8Encoding($false)
$Pkg = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $Pkg 'bin'
$Home_ = Join-Path $Pkg 'share\radiance'
$IssueRepo = 'adamczhang/Brilliance'
$IssueForm = 'gfx1200-validation.yml'
# The named r4d_selftest cases: the ten attn_prefill_h256 rows whose split check depends on the
# card's size, then one of each common kind (norms, GEMMs, embedding, attention, routing, logits).
$Cases = @(
  'attn_prefill_h256_gqa2_bf16kv', 'attn_prefill_h256_gqa2_i8',
  'attn_prefill_h256_gqa4_bf16kv', 'attn_prefill_h256_gqa4_i8',
  'attn_prefill_h256_gqa6_bf16kv', 'attn_prefill_h256_gqa6_i8',
  'attn_prefill_h256_gqa8_bf16kv', 'attn_prefill_h256_gqa8_i8',
  'attn_prefill_h256_gqa12_bf16kv', 'attn_prefill_h256_gqa12_i8',
  'rmsnorm_bf16', 'gemm_bf16_nt_tiled', 'gemm_iq8r_tiled', 'gemm_i8a8_tiled', 'embed_lookup_iqr',
  'qkv_norm_rope_kv_store_bf16', 'attn_decode_h256_gqa12_bf16kv', 'router_topk_bf16', 'logits_gemm_iqr'
)

$script:Results = New-Object System.Collections.Generic.List[object]
$script:Facts = [ordered]@{}
function Add-Result([string]$step, [string]$verdict, [string]$note = '') {
  $script:Results.Add([pscustomobject]@{ Step = $step; Verdict = $verdict; Note = $note })
  Write-Host ("RESULT {0} {1}{2}" -f $step, $verdict, $(if ($note) { " $note" } else { '' }))
}
function Say([string]$t) { Write-Host "validate: $t" }

# ------------------------------------------------------------------ scrubbing
# Applied to everything the report quotes. The longest, most specific paths first.
$script:Scrub = New-Object System.Collections.Generic.List[object]
function Add-Scrub([string]$text, [string]$with, [switch]$Word) {
  if (-not $text -or $text.Length -lt 3) { return }
  $pattern = [regex]::Escape($text)
  # A name (user, computer, domain) only as a whole word: a user "dev" must not turn device_test
  # into <user>ice_test. Paths are replaced wherever they appear.
  if ($Word) { $pattern = '(?<![A-Za-z0-9])' + $pattern + '(?![A-Za-z0-9])' }
  $script:Scrub.Add(@($pattern, $with))
}
function Initialize-Scrub {
  $paths = @(
    @($Out, '<out>'), @($Pkg, '<package>'), @($env:LOCALAPPDATA, '<localappdata>'), @($env:APPDATA, '<appdata>'),
    @($env:USERPROFILE, '<home>'), @($env:TEMP, '<temp>'), @($env:OneDrive, '<onedrive>')
  )
  foreach ($p in $paths) {
    if (-not $p[0]) { continue }
    $full = $p[0].TrimEnd('\')
    Add-Scrub $full $p[1]
    Add-Scrub ($full -replace '\\', '/') $p[1]
  }
  if ($Model) {
    Add-Scrub (Split-Path -Parent $Model) '<model folder>'
    Add-Scrub ((Split-Path -Parent $Model) -replace '\\', '/') '<model folder>'
  }
  Add-Scrub $env:USERNAME '<user>' -Word
  Add-Scrub $env:COMPUTERNAME '<computer>' -Word
  Add-Scrub $env:USERDOMAIN '<domain>' -Word
}
$ScrubPatterns = @(
  @('(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s"'']+', '<home>'),
  @('(?i)\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9$._-]+', '<share>'),
  @('\bhf_[A-Za-z0-9]{20,}\b', '<token>'),
  @('\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b', '<token>'),
  @('\bgithub_pat_[A-Za-z0-9_]{20,}\b', '<token>'),
  @('\bsk-[A-Za-z0-9_-]{16,}\b', '<key>'),
  @('\bxox[abprs]-[A-Za-z0-9-]{10,}\b', '<token>'),
  @('(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}', '$1 <token>'),
  @('(?i)\b(api[_-]?key|token|secret|password|passwd|authorization)(\s*[:=]\s*)("?)[^\s",;]{4,}', '$1$2$3<redacted>'),
  @('(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', '<email>'),
  @('\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b', '<ip>'),
  @('(?i)\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b', '<mac>')
)
function Protect-Text([string]$t) {
  if (-not $t) { return $t }
  # Whole addresses first: a user name scrubbed out of one would leave its domain behind.
  $t = [regex]::Replace($t, '(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', '<email>')
  foreach ($s in $script:Scrub) { $t = [regex]::Replace($t, $s[0], $s[1], 'IgnoreCase') }
  foreach ($p in $ScrubPatterns) { $t = [regex]::Replace($t, $p[0], $p[1]) }
  return $t
}

# ------------------------------------------------------------------ running things
# Every program runs hidden, its output to a file, and is waited for; never ended by force.
function Invoke-Step([string]$exe, [string[]]$argv, [string]$log, [hashtable]$envs = @{}) {
  $saved = @{}
  foreach ($k in $envs.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process'); [Environment]::SetEnvironmentVariable($k, $envs[$k], 'Process') }
  try {
    $quoted = @($argv | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } })
    $err = "$log.stderr"
    $p = Start-Process -FilePath $exe -ArgumentList $quoted -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput $log -RedirectStandardError $err
    # Windows PowerShell reports no ExitCode for a -PassThru process whose handle was never read.
    $null = $p.Handle
    if (-not $p.WaitForExit($StepTimeoutMin * 60000)) {
      $script:Stuck = $p.Id
      return $null
    }
    $p.WaitForExit()
    if (Test-Path -LiteralPath $err) {
      $e = [IO.File]::ReadAllText($err)
      if ($e) { [IO.File]::AppendAllText($log, $e) }
      Remove-Item -LiteralPath $err -Force -ErrorAction SilentlyContinue
    }
    return $p.ExitCode
  } finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
  }
}
# A running server's log is held open for writing by its console (cmd's >>): read it with a share
# that allows that writer, which [IO.File]::ReadAllText does not.
function Read-Log([string]$log) {
  if (-not (Test-Path -LiteralPath $log)) { return '' }
  $fs = New-Object IO.FileStream($log, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
  try { $sr = New-Object IO.StreamReader($fs, $true); return $sr.ReadToEnd() } finally { $fs.Dispose() }
}
function Stop-Stuck([string]$what) {
  Add-Result $what fail "still running after $StepTimeoutMin min (pid $script:Stuck); left running, never ended by force"
  Say "$what is still running (process $script:Stuck). Do not end it by force: wait for it, or restart Windows if it does not end."
  Write-Report
  exit 4
}

# ------------------------------------------------------------------ the report
function Get-Tail([string]$log, [int]$n) {
  $t = Read-Log $log
  if (-not $t) { return '' }
  $lines = $t.TrimEnd("`r", "`n") -split "`r?`n"
  return (($lines | Select-Object -Last $n) -join "`n")
}
# @($list) on a List[object] throws "Argument types do not match" in Windows PowerShell 5.1: use
# .Count and pipelines on these lists.
function Get-Overall {
  if ($script:Overall) { return $script:Overall }
  if (@($script:Results | Where-Object { $_.Verdict -eq 'fail' }).Count) { return 'FAIL' }
  return 'PASS'
}
function Write-Report {
  $r = New-Object Text.StringBuilder
  [void]$r.AppendLine('# RX 9060 (gfx1200) validation report')
  [void]$r.AppendLine('')
  $fails = @($script:Results | Where-Object { $_.Verdict -eq 'fail' }).Count
  $passes = @($script:Results | Where-Object { $_.Verdict -eq 'pass' }).Count
  [void]$r.AppendLine("Overall: **$(Get-Overall)** ($passes passed, $fails failed, $($script:Results.Count - $passes - $fails) skipped)")
  [void]$r.AppendLine('')
  [void]$r.AppendLine('## System')
  [void]$r.AppendLine('')
  [void]$r.AppendLine('| Item | Value |')
  [void]$r.AppendLine('|---|---|')
  foreach ($k in $script:Facts.Keys) { [void]$r.AppendLine("| $k | $((Protect-Text ([string]$script:Facts[$k])) -replace '\|', '/') |") }
  [void]$r.AppendLine('')
  [void]$r.AppendLine('## Results')
  [void]$r.AppendLine('')
  [void]$r.AppendLine('| Step | Result | Note |')
  [void]$r.AppendLine('|---|---|---|')
  foreach ($x in $script:Results) { [void]$r.AppendLine("| $($x.Step) | $($x.Verdict) | $((Protect-Text $x.Note) -replace '\|', '/') |") }
  [void]$r.AppendLine('')
  [void]$r.AppendLine('## Log excerpts')
  foreach ($e in $script:Excerpts) {
    [void]$r.AppendLine('')
    [void]$r.AppendLine("### $($e[0])")
    [void]$r.AppendLine('')
    [void]$r.AppendLine('```text')
    [void]$r.AppendLine((Protect-Text $e[1]))
    [void]$r.AppendLine('```')
  }
  [IO.File]::WriteAllText($script:ReportPath, $r.ToString(), $Utf8)
}
$script:Excerpts = New-Object System.Collections.Generic.List[object]
function Add-Excerpt([string]$title, [string]$text) { if ($text) { $script:Excerpts.Add(@($title, $text)) } }

function Show-Issue {
  $f = $script:Facts
  # A run on another chip is a general check of the package, not a gfx1200 result: no issue.
  if ($script:Arch -and $script:Arch -ne 'gfx1200') {
    Write-Host ''
    Write-Host "validate: the report is $script:ReportPath"
    Write-Host "validate: this card is $script:Arch, so this was a general check of the package on it, not a gfx1200 result: there is nothing to file with the gfx1200 validation form."
    return
  }
  $title = "gfx1200 validation: $(Get-Overall) on $($f['GPU']), Brilliance $($f['Package version'])"
  $summary = (@($script:Results | ForEach-Object { "$($_.Step): $($_.Verdict)" }) -join "`n")
  $q = @(
    "template=$IssueForm",
    "title=$([uri]::EscapeDataString((Protect-Text $title)))",
    "package=$([uri]::EscapeDataString((Protect-Text ([string]$f['Package']))))",
    "gpu=$([uri]::EscapeDataString((Protect-Text ([string]$f['GPU']))))",
    "driver=$([uri]::EscapeDataString((Protect-Text ([string]$f['AMD driver']))))",
    "windows=$([uri]::EscapeDataString((Protect-Text ([string]$f['Windows']))))",
    "summary=$([uri]::EscapeDataString((Protect-Text $summary)))"
  ) -join '&'
  $url = "https://github.com/$IssueRepo/issues/new?$q"
  Write-Host ''
  Write-Host "validate: the report is $script:ReportPath"
  Write-Host 'validate: read it first; then, to report it (nothing has been posted):'
  Write-Host "  1. open this link, paste the whole report into the form's Report field, and submit:"
  Write-Host "     $url"
  Write-Host '  2. or, with the GitHub CLI signed in:'
  Write-Host "     gh issue create --repo $IssueRepo --title `"$((Protect-Text $title) -replace '"', "'")`" --body-file `"$script:ReportPath`""
}

# ================================================================== the steps
if (-not (Test-Path -LiteralPath (Join-Path $Pkg 'MANIFEST.json'))) { throw "no MANIFEST.json in ${Pkg}: run this from tools\ of the unzipped package" }
if (-not $Out) { $Out = Join-Path $Pkg ('user\validation\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
New-Item -ItemType Directory -Force $Out | Out-Null
if ($Model) { $Model = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Model) }
$script:ReportPath = Join-Path $Out 'report.md'
Initialize-Scrub
Say "logs and the report go to $Out"

# ---- preflight
$man = [IO.File]::ReadAllText((Join-Path $Pkg 'MANIFEST.json')) | ConvertFrom-Json
# The chips the package's GPU code is built for: MANIFEST.json's toolchain.gpu_targets (0.4.5 on),
# or an older package's single toolchain.gpu_target.
$tcm = $man.toolchain
$wants = @($(if ($tcm.PSObject.Properties['gpu_targets'] -and $tcm.gpu_targets) { @($tcm.gpu_targets) } else { "$($tcm.gpu_target)" -split '[;, ]+' }) | Where-Object { $_ })
$script:Arch = ''
$script:Facts['Package'] = "$($man.package)"
$script:Facts['Package version'] = "$($man.brilliance)"
$script:Facts['Package GPU targets'] = ($wants -join ', ')
$script:Facts['Package source commit'] = "$($man.source_commit)"
$script:Facts['HIP runtime'] = "$($man.hip_runtime)"
$os = Get-CimInstance Win32_OperatingSystem
$script:Facts['Windows'] = "$($os.Caption) $($os.Version) (build $($os.BuildNumber))"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$script:Facts['CPU'] = "$($cpu.Name)".Trim()
$script:Facts['RAM'] = '{0:N1} GiB, {1:N1} GiB available' -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB)
$vcs = @(Get-CimInstance Win32_VideoController)
$script:Facts['Display adapters'] = (@($vcs | ForEach-Object { "$($_.Name) (driver $($_.DriverVersion))" }) -join '; ')
$amd = @($vcs | Where-Object { $_.Name -match 'Radeon' -and $_.Name -notmatch 'Graphics$' })
$script:Facts['GPU'] = $(if ($amd.Count) { "$($amd[0].Name)" } else { 'no discrete Radeon found' })
$script:Facts['AMD driver'] = $(if ($amd.Count) { "$($amd[0].DriverVersion)" } else { '' })
if ($wants -notcontains 'gfx1200') { Say "note: this package is built for $($wants -join ', '), not gfx1200; the kit checks the card against that" }
$busy = @(Get-Process -Name radiance, r4d_selftest, device_test, rad-info, rad-kbench -ErrorAction SilentlyContinue)
if ($busy.Count -and $IgnoreOtherProcesses) {
  Say "note: running beside $($busy.Count) other process(es) (-IgnoreOtherProcesses): $((@($busy | ForEach-Object { "$($_.Name) $($_.Id)" })) -join ', ')"
} elseif ($busy.Count) {
  Add-Result preflight fail "already running: $((@($busy | ForEach-Object { "$($_.Name) $($_.Id)" })) -join ', '); stop it first (one GPU process per card)"
  $script:Overall = 'NOT RUN'
  Write-Report
  exit 3
}
if ($StepTimeoutMin -lt 1) { throw '-StepTimeoutMin is at least 1' }
if ($Model -and -not (Test-Path -LiteralPath $Model -PathType Leaf)) { throw "-Model ${Model}: no such file" }
Add-Result preflight pass "$($man.package), $($script:Facts['GPU'])"

# ---- cards
$cardsLog = Join-Path $Out 'cards.log'
$cardsOut = Join-Path $Out 'cards.txt'
$saveMask = $env:HIP_VISIBLE_DEVICES
Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$rc = Invoke-Step (Join-Path $BinDir 'radiance.exe') @('--list-cards', '--out', $cardsOut) $cardsLog
if ($null -eq $rc) { Stop-Stuck cards }
$lines = @(); if (Test-Path -LiteralPath $cardsOut) { $lines = @([IO.File]::ReadAllLines($cardsOut) | Where-Object { $_ }) }
$devs = @()
foreach ($l in $lines) {
  if ($l -match '^device (\d+) [0-9a-fA-F]+:([0-9a-fA-F]+):\S* (-?\d+)$') {
    $devs += [pscustomobject]@{ Index = [int]$Matches[1]; Bus = [Convert]::ToInt32($Matches[2], 16); Integrated = ($Matches[3] -eq '1') }
  }
}
Add-Excerpt 'radiance --list-cards' (($lines -join "`n") + "`n" + (Get-Tail $cardsLog 10))
$discrete = @($devs | Where-Object { -not $_.Integrated })
$script:Facts['HIP devices'] = (@($devs | ForEach-Object { "$($_.Index): PCI bus $($_.Bus)$(if ($_.Integrated) { ' (integrated)' })" }) -join '; ')
$pick = $null
if ($Bus) {
  $b = 0
  if (-not [int]::TryParse($Bus, [ref]$b)) { throw "-Bus '$Bus': the decimal PCI bus Device Manager shows" }
  $pick = @($devs | Where-Object { $_.Bus -eq $b }) | Select-Object -First 1
  if (-not $pick) { Add-Result cards fail "no HIP device on PCI bus $Bus ($($script:Facts['HIP devices']))" }
} elseif ($discrete.Count -eq 1) {
  $pick = $discrete[0]
} elseif ($discrete.Count -gt 1) {
  Add-Result cards fail "$($discrete.Count) discrete cards: name the one to check with -Bus ($($script:Facts['HIP devices']))"
} else {
  Add-Result cards fail "the HIP runtime shows no discrete card ($(($lines | Select-Object -First 2) -join ' / '))"
}
if (-not $pick) { $script:Overall = 'NOT RUN'; Write-Report; Show-Issue; exit 3 }
$ord = "$($pick.Index)"
$script:Facts['Card checked'] = "PCI bus $($pick.Bus), HIP device $ord"
Add-Result cards pass "PCI bus $($pick.Bus), HIP device $ord"

# ---- target
$infoLog = Join-Path $Out 'target.log'
$cardEnv = @{ HIP_VISIBLE_DEVICES = $ord; RADIANCE_HOME = $Home_ }
$rc = Invoke-Step (Join-Path $BinDir 'rad-info.exe') @('--plugins', '--home', $Home_) $infoLog $cardEnv
if ($null -eq $rc) { Stop-Stuck target }
$info = Read-Log $infoLog
$arch = ''
if ($info -match 'device\(s\) \[0:(gfx[0-9a-z]+)') { $arch = $Matches[1] }
$script:Facts['Card architecture'] = $(if ($arch) { $arch } else { 'not reported' })
# Each kernel plugin's "built for" text: host code, or a target list (space or comma separated, as
# each plugin declares it) that names this card's architecture.
$plugins = @([regex]::Matches($info, '(?m)^\s+\d+\s+(\S+)\s+\S+\s+kernels\s+.*built for ([^\r\n]+)') | ForEach-Object { [pscustomobject]@{ Name = $_.Groups[1].Value; For = $_.Groups[2].Value.Trim() } })
$targets = @($plugins | ForEach-Object { "$($_.Name)=$($_.For)" })
$badPlugins = @($plugins | Where-Object { $_.For -notmatch '^(host|anything)\b' -and $_.For -notmatch ('(?<![0-9a-z-])' + [regex]::Escape($arch) + '(?![0-9a-z-])') } | ForEach-Object { "$($_.Name)=$($_.For)" })
Add-Excerpt 'rad-info --plugins (the kernel plugins)' ((@($info -split "`r?`n" | Where-Object { $_ -match 'device\(s\)|kernels |built for|declares it was built' })) -join "`n")
if (-not $arch) {
  Add-Result target fail "rad-info did not report the card's architecture (exit $rc)"
  $script:Overall = 'NOT RUN'; Write-Report; Show-Issue; exit 1
}
if ($wants -notcontains $arch) {
  Add-Result target fail "this card is $arch and this package is built for $($wants -join ', '): no test was run on it"
  $script:Overall = 'WRONG CARD'
  Write-Report
  Say "STOP: the card on PCI bus $($pick.Bus) is $arch. This package's GPU code is for $($wants -join ' and ') only and cannot run on it."
  Say "There is nothing to report for gfx1200 from this machine. The report is $script:ReportPath"
  exit 2
}
$script:Arch = $arch
if ($arch -ne 'gfx1200') {
  # The same package runs on this chip, so the steps below are a valid check of it here; they say
  # nothing about gfx1200, and the kit offers no issue for it.
  Say "note: this card is $arch. This kit is for RX 9060 (gfx1200) owners; on this card it runs the same steps as a general check of the package, and there is nothing to file for gfx1200."
}
if ($badPlugins.Count) {
  Add-Result target fail "kernel plugins built for another target: $($badPlugins -join ', ')"
} else {
  Add-Result target pass "card $arch; kernel plugins: $($targets -join ', ')"
}

# ---- device_test
$dtLog = Join-Path $Out 'device_test.log'
$tmp = Join-Path $Out 'tmp'
New-Item -ItemType Directory -Force $tmp | Out-Null
$rc = Invoke-Step (Join-Path $BinDir 'device_test.exe') @('-perf_') $dtLog ($cardEnv + @{ RAD_TEST_TMPDIR = $tmp })
if ($null -eq $rc) { Stop-Stuck device_test }
$dt = Read-Log $dtLog
$sum = ''
if ($dt -match '(?m)^\d+ check\(s\) over \d+ case\(s\).*$') { $sum = $Matches[0].Trim() }
Add-Excerpt 'device_test -perf_ (the end)' (Get-Tail $dtLog 25)
if ($rc -eq 0) { Add-Result device_test pass $sum }
elseif ($rc -eq 77) { Add-Result device_test skip "exit 77 (no usable card) $sum" }
else { Add-Result device_test fail "exit $rc $sum" }
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# ---- selftest: named cases only, one process at a time, each mode confirmed with --which first
$stDir = Join-Path $Out 'selftest'
New-Item -ItemType Directory -Force $stDir | Out-Null
$lib = Join-Path $Home_ 'kernels\libr4d.dll'
$st = Join-Path $BinDir 'r4d_selftest.exe'
$stFails = @()
$stPass = 0
foreach ($c in $Cases) {
  $wlog = Join-Path $stDir "$c.which.log"
  $rc = Invoke-Step $st @($lib, '--case', $c, '--which') $wlog $cardEnv
  if ($null -eq $rc) { Stop-Stuck "selftest $c" }
  $which = Read-Log $wlog
  if ($which -notmatch 'mode one device smoke case \(--case\)') {
    $stFails += "$c (--which said: $(($which -split "`r?`n" | Select-Object -First 1)))"
    continue   # not the named case mode: never run it
  }
  $log = Join-Path $stDir "$c.log"
  $rc = Invoke-Step $st @($lib, '--case', $c) $log $cardEnv
  if ($null -eq $rc) { Stop-Stuck "selftest $c" }
  $text = Read-Log $log
  $oks = ([regex]::Matches($text, '(?m)^\s*ok\s')).Count
  $bad = ([regex]::Matches($text, '(?m)^\s*FAIL\b')).Count
  if ($rc -eq 0 -and $oks -gt 0 -and $bad -eq 0) { $stPass++ }
  else {
    $stFails += "$c (exit $rc, $oks ok, $bad FAIL)"
    Add-Excerpt "r4d_selftest --case $c (the failures)" ((@($text -split "`r?`n" | Where-Object { $_ -match '\bFAIL\b|error|fault' } | Select-Object -First 30)) -join "`n")
  }
}
if ($stFails.Count) { Add-Result selftest fail "$stPass of $($Cases.Count) cases passed; failed: $($stFails -join '; ')" }
else { Add-Result selftest pass "$stPass of $($Cases.Count) named cases passed" }

# ---- model, chat, stop
if (-not $Model) {
  foreach ($s in 'model', 'chat', 'stop') { Add-Result $s skip 'no -Model given (minicpm5-2b-iq8r.rad)' }
} else {
  $srvLog = Join-Path $Out 'server.log'
  $listening = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
  if ($listening.Count) {
    Add-Result model fail "port $Port is in use; pass a free one with -Port"
    foreach ($s in 'chat', 'stop') { Add-Result $s skip 'no server' }
  } else {
    $serve = Join-Path $Pkg 'serve.ps1'
    $psExe = Join-Path $PSHOME 'powershell.exe'
    $startLog = Join-Path $Out 'serve-start.log'
    $env:BRILLIANCE_NO_UPDATE_CHECK = '1'
    $rc = Invoke-Step $psExe @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $serve, 'minicpm5-2b-1card',
                               '-Model', $Model, '-Bus', "$($pick.Bus)", '-Port', "$Port", '-Background', '-Log', $srvLog, '-NoPrompt') $startLog
    if ($null -eq $rc) { Stop-Stuck model }
    $startText = Read-Log $startLog
    $srvPid = 0
    foreach ($l in ($startText -split "`r?`n")) { if ($l.Trim() -match '^\d+$') { $srvPid = [int]$l.Trim() } }
    if ($rc -ne 0 -or -not $srvPid) {
      Add-Result model fail "serve.ps1 exit $rc, no server process"
      Add-Excerpt 'serve.ps1 (start)' (Get-Tail $startLog 30)
      Add-Excerpt 'server log (the end)' (Get-Tail $srvLog 40)
      foreach ($s in 'chat', 'stop') { Add-Result $s skip 'no server' }
    } else {
      $base = "http://127.0.0.1:$Port"
      $ready = $false
      # Whatever goes wrong from here on, the stop below still runs: never leave the server behind.
      try {
      $t0 = Get-Date
      while (((Get-Date) - $t0).TotalSeconds -lt 600) {
        if (-not (Get-Process -Id $srvPid -ErrorAction SilentlyContinue)) { break }
        try { $h = Invoke-WebRequest -UseBasicParsing -Uri "$base/health" -TimeoutSec 5; if ($h.StatusCode -eq 200) { $ready = $true; break } } catch { }
        Start-Sleep -Seconds 2
      }
      $loadS = [int]((Get-Date) - $t0).TotalSeconds
      $srv = Read-Log $srvLog
      if ($srv -match 'device\(s\) \[([^\]]+)\]') { $script:Facts['Server devices'] = $Matches[1] }
      if ($ready) { Add-Result model pass "listening after $loadS s" }
      else { Add-Result model fail "not ready after $loadS s$(if (-not (Get-Process -Id $srvPid -ErrorAction SilentlyContinue)) { '; the server exited' })" }
      if ($ready) {
        try {
          $models = Invoke-RestMethod -Uri "$base/v1/models" -TimeoutSec 30
          $mid = "$(@($models.data)[0].id)"
          $body = @{ model = $mid; temperature = 0; max_tokens = 64
                     messages = @(@{ role = 'user'; content = 'In one short sentence: what is the capital of France?' }) } | ConvertTo-Json -Depth 5
          $c0 = Get-Date
          $resp = Invoke-RestMethod -Method Post -Uri "$base/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 300
          $chatS = [math]::Round(((Get-Date) - $c0).TotalSeconds, 1)
          $answer = "$(@($resp.choices)[0].message.content)".Trim()
          $toks = "$($resp.usage.completion_tokens)"
          $script:Facts['Chat answer'] = ($answer -replace '\s+', ' ')
          if ($answer) { Add-Result chat pass "$toks tokens in $chatS s$(if ($answer -notmatch 'Paris') { '; the answer does not name Paris' })" }
          else { Add-Result chat fail 'an empty answer' }
        } catch {
          Add-Result chat fail "the request failed: $($_.Exception.Message)"
        }
      } else { Add-Result chat skip 'the server was not ready' }
      } catch {
        Add-Result chat fail "the kit stopped on an error: $($_.Exception.Message)"
      }
      # Stop: Ctrl-Break through the package's stop script, then wait. Never ended by force.
      $stopLog = Join-Path $Out 'stop.log'
      $rc = Invoke-Step $psExe @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Pkg 'tools\stop-server.ps1'), '-ProcessId', "$srvPid", '-WaitS', '180') $stopLog
      if ($null -eq $rc) { Stop-Stuck stop }
      $tries = 0
      while ((Get-Process -Id $srvPid -ErrorAction SilentlyContinue) -and $tries -lt 30) { Start-Sleep -Seconds 2; $tries++ }
      $srv = Read-Log $srvLog
      $exitLine = @($srv -split "`r?`n" | Where-Object { $_ -match 'radiance exit status' }) | Select-Object -Last 1
      $alive = [bool](Get-Process -Id $srvPid -ErrorAction SilentlyContinue)
      if (-not $alive -and $exitLine -match 'radiance exit status 0\b') { Add-Result stop pass 'Ctrl-Break; radiance exit status 0' }
      elseif ($alive) {
        Add-Result stop fail "the server (pid $srvPid) is still running after Ctrl-Break; left running, never ended by force"
        Say "The server (process $srvPid) did not stop. Do not end it by force: run tools\stop-server.ps1 -ProcessId $srvPid again, or restart Windows."
      } else { Add-Result stop fail "the log ends: $exitLine" }
      Add-Excerpt 'server log (the start report)' ((@($srv -split "`r?`n" | Where-Object { $_ -match '^serve:|device|kernel plugin|model |listening|warn|W |E ' } | Select-Object -First 40)) -join "`n")
      Add-Excerpt 'server log (the end)' (Get-Tail $srvLog 15)
      Add-Excerpt 'stop-server.ps1' (Get-Tail $stopLog 10)
    }
  }
}
if ($saveMask) { $env:HIP_VISIBLE_DEVICES = $saveMask }

$fails = @($script:Results | Where-Object { $_.Verdict -eq 'fail' }).Count
$script:Overall = $(if ($fails) { 'FAIL' } else { 'PASS' })
if ($script:Arch -and $script:Arch -ne 'gfx1200') { $script:Overall += " (on $($script:Arch): a general check, not a gfx1200 result)" }
Write-Report
Show-Issue
if ($fails) { exit 1 }
exit 0
