#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: the RDNA4 consumer-card validation kit. Checks this package on one Radeon RX 9060 series
  (gfx1200) or RX 9070 series (gfx1201) card and writes one report to attach to a GitHub issue. It
  never posts anything.
.DESCRIPTION
  The package's GPU code is built for gfx1201 (Radeon AI PRO R9700, RX 9070 series) and gfx1200 (RX
  9060 series). The maintainers run it on Radeon AI PRO R9700 cards only, so a report from an RX 9060
  or an RX 9070 card is what tells the next release what works there. Run it from the unzipped
  package (docs\VALIDATE-RDNA4.md walks through it):

    powershell -NoProfile -ExecutionPolicy Bypass -File tools\validate-rdna4.ps1 -Model <minicpm5-2b-iq8r.rad>

  tools\validate-gfx1200.ps1, the 0.4.5 name, runs this script with the same arguments.

  The steps, in order, each printed as one line "RESULT <step> pass|fail|skip [note]":

    preflight   the package, Windows, the driver and the cards; refuses while a Brilliance or
                test process is running (one GPU process per card)
    cards       radiance --list-cards: the HIP runtime's devices and their PCI buses; picks the
                card (-Bus, or the only discrete card), and names it and its VRAM from Windows
    target      rad-info --plugins on that card: the card's architecture must be one this
                package was built for, and both the stock and KTQ kernel declarations must
                cover the package targets. A CARD THE PACKAGE IS NOT BUILT FOR STOPS THE KIT
                HERE: its kernels cannot run there, so nothing more is run on it. The card is then
                sorted: an RX 9060 series card (gfx1200) and an RX 9070 series card (gfx1201, not a
                Radeon AI PRO) are results to file; on a Radeon AI PRO card, the maintainers' own,
                the same steps run as a general check of the package, with nothing to file
    device_test bin\device_test.exe -perf_: the device layer (memory, copies, streams, events)
    selftest    bin\r4d_selftest.exe, named cases only (--case), one at a time, each checked
                with --which first; never its default catalogue
    model       serve.ps1 minicpm5-2b-1card -Model <file> -Bus <bus> -Background on this card,
                on loopback with a fresh private key, until /health answers
    chat        one chat request to it
    stop        tools\stop-server.ps1: Ctrl-Break, then the log must end "radiance exit status 0".
                Nothing is ever ended by force
    qwen4_model, qwen4_chat, qwen4_stop
                the same three for Qwen4-35B-A3B on a 16 GB card (serve.ps1 qwen4-35b-1card-16g
                -Model <-Qwen4Model>), the recommended model for these cards. Skipped without
                -Qwen4Model, on a card with less than 16 GB, and on a machine with less than 32 GB
                of RAM. A second model requires a verified clean stop of the first

  Without -Model the model, chat and stop steps are skipped (the kit downloads nothing).
  The report (report.md, beside every step's log in -Out) holds the results and the system details
  (GPU, its VRAM, driver, Windows build, package version, CPU, RAM), with personal paths, the user and
  computer names, e-mail and IP addresses, and anything shaped like a token or key replaced. At the
  end the kit prints how to file it: a prefilled new-issue link (the "gfx1200 validation" form for an
  RX 9060, the "RX 9070 validation" form for an RX 9070) and a gh issue create command, for you to
  run yourself. It offers none for a Radeon AI PRO card.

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
.PARAMETER Qwen4Model
  The Qwen4-35B-A3B IQ4R-V4 + DFlash2 container (qwen4-35b-a3b-iq4r-v4-df2.rad, 39.85 GiB) for the
  qwen4 steps on a 16 GB card. Without it those steps are skipped.
.PARAMETER Port
  The loopback port the model steps serve on (default 8000). It must be free.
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
  [string]$Qwen4Model = '',
  [ValidateRange(1, 65535)][int]$Port = 8000,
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
# The issue form for each kind of card that has one (.github/ISSUE_TEMPLATE in the repository).
$IssueForms = @{ rx9060 = 'gfx1200-validation.yml'; rx9070 = 'rx9070-validation.yml' }
$CardLabels = @{ rx9060 = 'RX 9060 series (gfx1200)'; rx9070 = 'RX 9070 series (gfx1201)'; pro = 'Radeon AI PRO (gfx1201)' }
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
  if ($Qwen4Model) {
    Add-Scrub (Split-Path -Parent $Qwen4Model) '<model folder>'
    Add-Scrub ((Split-Path -Parent $Qwen4Model) -replace '\\', '/') '<model folder>'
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
# THIS PROCESS'S ENVIRONMENT, $null or '' meaning "remove it", in Windows PowerShell 5.1 and 7 alike
# (discussion #21): PowerShell hands $null to a .NET string parameter as '', which PowerShell 7.5 (.NET 9)
# keeps as an empty variable. The same helper as libexec\settings.ps1's; this tool runs on its own.
function Set-BrlProcessEnv([string]$Name, $Value) {
  if ($null -eq $Value -or "$Value" -eq '') { [Environment]::SetEnvironmentVariable($Name, [NullString]::Value, 'Process') }
  else { [Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process') }
}
function Invoke-Step([string]$exe, [string[]]$argv, [string]$log, [hashtable]$envs = @{}) {
  $saved = @{}
  try {
    foreach ($k in $envs.Keys) {
      $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
      Set-BrlProcessEnv $k $envs[$k]
    }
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
    foreach ($k in $saved.Keys) { Set-BrlProcessEnv $k $saved[$k] }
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
# rad_test.h prints each failing case and its assertion before the final
# summary. Later passing cases can push all failures out of the tail (#58).
function Get-DeviceFailures([string]$text) {
  $hits = [regex]::Matches($text, '(?m)^[ \t]*FAIL[ \t]+[^\r\n]+(?:\r?\n[ \t]{4}[^\r\n]+)?')
  $lines = @($hits | ForEach-Object { $_.Value } | Select-Object -Unique -First 30)
  return ($lines -join "`n")
}
# Check the other chip too, even when all local cards are gfx1201 (issue 58).
function Get-KernelTargets([string]$info, [string[]]$chips) {
  # rad-info prints each plugin's source DLL immediately below its row.
  $pattern = '(?m)^[ \t]+\d+[ \t]+(\S+)[ \t]+\S+[ \t]+kernels[ \t]+(\d+) kernel\(s\),[^\r\n]*built for ([^\r\n]+)' +
             '(?:\r?\n[ \t]+([^\r\n]+\.dll)[ \t]*\r?$)?'
  $rows = [regex]::Matches($info, $pattern)
  foreach ($row in $rows) {
    $targets = $row.Groups[3].Value.Trim()
    $missing = @()
    if ($targets -notmatch '^(host|anything)\b') {
      $tokens = @($targets -split '[,;\s]+')
      $missing = @($chips | Where-Object { $tokens -notcontains $_ })
    }
    [pscustomobject]@{ Name = $row.Groups[1].Value; For = $targets; Missing = $missing
                       KernelCount = [int]$row.Groups[2].Value; Path = $row.Groups[4].Value }
  }
}
# Full and the headless tools workspace share the Server receipt. Older ZIPs
# listed the files only in the root manifest, sometimes with KTQ inside stock.
function Get-KtqTargetProblem($manifest, [string]$stockInfo, [string[]]$chips, [string]$chip, [string]$ordinal) {
  $receipt = Join-Path $Pkg 'components\server\MANIFEST.json'
  $split = Test-Path -LiteralPath $receipt -PathType Leaf
  if (!$split -and $manifest.schema -ceq 'brilliance.validation.v1') {
    return 'missing components/server/MANIFEST.json in the tools workspace'
  }
  if ($split) {
    try { $paths = ((Read-Log $receipt) | ConvertFrom-Json).paths }
    catch { return 'cannot read components/server/MANIFEST.json for the KTQ target check' }
  } else {
    $paths = @($manifest.files.PSObject.Properties.Name)
    $split = $manifest.components.schema -eq 2 -or ($paths -match '^share/radiance-ktq/')
  }
  $ktqHome = $Home_
  $required = @('ktqi')
  $listing = $stockInfo
  if ($split) {
    $ktqHome = Join-Path $Pkg 'share\radiance-ktq'
    $required = @(foreach ($path in $paths) {
      if ($path -match '^share/radiance-ktq/kernels/([a-z0-9_]+)\.dll$') { $Matches[1] }
    })
    if ($required -cnotcontains 'ktqi') { return 'inventory is missing share/radiance-ktq/kernels/ktqi.dll' }
    foreach ($name in $required) {
      if (Test-Path -LiteralPath (Join-Path $Home_ "kernels\$name.dll")) {
        return "unexpected $name.dll in share/radiance/kernels (split KTQ package)"
      }
      if (!(Test-Path -LiteralPath (Join-Path $ktqHome "kernels\$name.dll") -PathType Leaf)) {
        return "missing share/radiance-ktq/kernels/$name.dll"
      }
    }
    # Match the launcher's home order. Automatic discovery deliberately omits
    # the NemoChonk and Muse Glimmer deltas. Name the whole provider for this
    # inventory only, leaving all subsequent steps on their stock environment.
    $homes = "$ktqHome;$Home_"
    $envs = @{
      HIP_VISIBLE_DEVICES = $ordinal
      RADIANCE_HOME = $homes
      RADIANCE_KERNELS = ($required + @('libr4d', 'libgeneric', 'libavx', 'libref', 'nano_r4d')) -join ','
    }
    $log = Join-Path $Out 'target-ktq.log'
    $exitCode = Invoke-Step (Join-Path $BinDir 'rad-info.exe') @('--plugins', '--home', $homes) $log $envs
    if ($null -eq $exitCode) { Stop-Stuck target }
    $listing = Read-Log $log
    $lines = @($listing -split "`r?`n" | Where-Object { $_ -match 'device\(s\)|^plugins on |kernels |[\\/]kernels[\\/]|no device code|^[WE] ' })
    Add-Excerpt 'rad-info --plugins (KTQ and stock, target declarations only)' ($lines -join "`n")
    if ($exitCode -ne 0) { return "KTQ rad-info exit $exitCode (see target-ktq.log)" }
    if ($listing -notmatch '(?m)^1 visible device\(s\) \[0:(gfx[0-9a-z]+)(?::[^\s\]]+)?\]\r?$' -or $Matches[1] -ne $chip) {
      return "KTQ rad-info did not report the same single $chip card (HIP device $ordinal)"
    }
  } elseif ($paths -notcontains 'share/radiance/kernels/ktqi.dll' -and $stockInfo -notmatch '(?m)^\s+\d+\s+ktqi\s') {
    return  # a stock-only legacy package
  }
  $rows = @(Get-KernelTargets $listing $chips)
  if ($split) {
    $stock = @($rows | Where-Object { $_.Name -ceq 'libr4d' })
    if ($stock.Count -ne 1 -or $stock[0].Path.Replace('\', '/') -ne "$Home_/kernels/libr4d.dll".Replace('\', '/')) {
      return 'KTQ rad-info did not register libr4d from share/radiance/kernels'
    }
  }
  $verified = @()
  foreach ($name in $required) {
    $found = @($rows | Where-Object { $_.Name -ceq $name })
    if ($found.Count -ne 1) { return "KTQ rad-info expected one $name kernel plugin, found $($found.Count)" }
    $row = $found[0]
    if ($row.Path.Replace('\', '/') -ne "$ktqHome/kernels/$name.dll".Replace('\', '/')) {
      return "KTQ $name did not register from share/$(Split-Path -Leaf $ktqHome)/kernels/$name.dll"
    }
    if (!$row.KernelCount -or $row.For -match '^(host|anything)\b|no device code' -or
        $listing -match "kernel plugin '$name' has no device code") {
      return "KTQ $name has no usable GPU declaration for $chip ($($row.For))"
    }
    if ($row.Missing.Count) { return "KTQ $name built for $($row.For), missing $($row.Missing -join ', ')" }
    $verified += "$name=$($row.For)"
  }
  $script:Facts['KTQ targets (inventory only, no kernel dispatch)'] = "$ktqHome - $($verified -join ', ')"
}
function Get-Tail([string]$log, [int]$n) {
  $t = Read-Log $log
  if (-not $t) { return '' }
  $lines = $t.TrimEnd("`r", "`n") -split "`r?`n"
  return (($lines | Select-Object -Last $n) -join "`n")
}
# A server log's error and warning lines ("E " and "W " at the start, case-sensitive), in log order:
# every error, then the latest warnings, up to $most lines in all. A failed start prints its STARTUP
# REPORT (about 100 lines) after the error that stopped it, so a tail alone misses the cause, such
# as "E KV pool: ..." before "E startup stopped: out of memory" (issue #22).
function Get-Problems([string]$text, [int]$most = 60) {
  if (-not $text) { return '' }
  $lines = @($text -split "`r?`n")
  $err = New-Object System.Collections.Generic.List[int]
  $warn = New-Object System.Collections.Generic.List[int]
  for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -cmatch '^E ') { $err.Add($i) } elseif ($lines[$i] -cmatch '^W ') { $warn.Add($i) }
  }
  $keep = New-Object System.Collections.Generic.List[int]
  for ($k = [Math]::Max(0, $err.Count - $most); $k -lt $err.Count; $k++) { $keep.Add($err[$k]) }
  $room = $most - $keep.Count
  if ($room -gt 0) { for ($k = [Math]::Max(0, $warn.Count - $room); $k -lt $warn.Count; $k++) { $keep.Add($warn[$k]) } }
  $keep.Sort()
  return ((@($keep | ForEach-Object { $lines[$_] })) -join "`n")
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
  $what = $(if ($script:Kind) { $CardLabels[$script:Kind] } else { 'RDNA4' })
  [void]$r.AppendLine("# Brilliance validation report: $what")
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
  # A Radeon AI PRO card is the maintainers' own: a general check of the package, nothing to file.
  # A card that stopped before it was sorted has nothing to file either.
  $form = $(if ($script:Kind) { $IssueForms[$script:Kind] })
  if (-not $form) {
    Write-Host ''
    Write-Host "validate: the report is $script:ReportPath"
    if ($script:Kind -eq 'pro') {
      Write-Host "validate: this card is a $($CardLabels['pro']) card, the maintainers' own, so this was a general check of the package on it: there is nothing to file."
    }
    return
  }
  $prefix = $(if ($script:Kind -eq 'rx9060') { 'gfx1200 validation' } else { 'RX 9070 validation' })
  $title = "${prefix}: $(Get-Overall) on $($f['GPU']), Brilliance $($f['Package version'])"
  $summary = (@($script:Results | ForEach-Object { "$($_.Step): $($_.Verdict)" }) -join "`n")
  $q = @(
    "template=$form",
    "title=$([uri]::EscapeDataString((Protect-Text $title)))",
    "package=$([uri]::EscapeDataString((Protect-Text ([string]$f['Package']))))",
    "gpu=$([uri]::EscapeDataString((Protect-Text ("$($f['GPU']) ($($f['Card VRAM']))"))))",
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

# The PCI bus in a device's DEVPKEY_Device_LocationInfo, whose words follow the Windows language:
# "PCI bus 3, device 0, function 0" in English, "PCI-Bus 3, ..." in German (issue
# #22), "Bus PCI 3, ..." in French. The first number after the word "bus"; -1 when there is none.
function ConvertFrom-PciLocation([string]$loc) {
  if ($loc -match '(?i)\bbus\b\D*?(\d+)') { return [int]$Matches[1] }
  return -1
}
# A PnP device's PCI bus: DEVPKEY_Device_BusNumber, a number in every Windows language, else the
# location text above. -1 when neither reads.
function Get-PciBusNumber([string]$instanceId) {
  $n = (Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_BusNumber -ErrorAction SilentlyContinue).Data
  if ($null -ne $n -and "$n" -match '^\d+$') { return [int]"$n" }
  return (ConvertFrom-PciLocation "$((Get-PnpDeviceProperty -InstanceId $instanceId -KeyName DEVPKEY_Device_LocationInfo -ErrorAction SilentlyContinue).Data)")
}

# The display adapter on a PCI bus, from Windows: its name, its driver version and its VRAM (the
# driver's HardwareInformation.qwMemorySize; Win32_VideoController's AdapterRAM stops at 4 GiB).
function Get-CardInfo([int]$bus) {
  $info = [pscustomobject]@{ Name = ''; Driver = ''; VramGiB = 0.0 }
  try {
    foreach ($d in @(Get-PnpDevice -Class Display -PresentOnly -ErrorAction Stop)) {
      if ((Get-PciBusNumber $d.InstanceId) -ne $bus) { continue }
      $info.Name = "$($d.FriendlyName)"
      $info.Driver = "$((Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_DriverVersion -ErrorAction SilentlyContinue).Data)"
      $drv = "$((Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_Driver -ErrorAction SilentlyContinue).Data)"
      if ($drv) {
        $mem = (Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\Class\$drv" -Name 'HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue).'HardwareInformation.qwMemorySize'
        if ($mem -is [byte[]] -and $mem.Length -ge 8) { $mem = [BitConverter]::ToUInt64($mem, 0) }
        if ($mem) { $info.VramGiB = [math]::Round([double]$mem / 1GB, 1) }
      }
      break
    }
  } catch { }
  return $info
}

# The VRAM already in use on the card on a PCI bus (the desktop, browsers, games, other programs), in
# GiB, from Windows' GPU adapter memory counters; each adapter's LUID is mapped to its bus through
# D3DKMT. $null when it cannot be read.
function Get-CardUsedGiB([int]$bus) {
  try {
    if (-not ('BrlKmt' -as [type])) {
      Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class BrlKmt {
  [StructLayout(LayoutKind.Sequential)] struct OpenLuid { public uint Low; public int High; public uint Adapter; }
  [StructLayout(LayoutKind.Sequential)] struct Query { public uint Adapter; public int Type; public IntPtr Data; public uint Size; }
  [DllImport("gdi32.dll")] static extern int D3DKMTOpenAdapterFromLuid(ref OpenLuid o);
  [DllImport("gdi32.dll")] static extern int D3DKMTQueryAdapterInfo(ref Query q);
  [DllImport("gdi32.dll")] static extern int D3DKMTCloseAdapter(ref uint h);
  public static int Bus(uint low, int high) {
    OpenLuid o = new OpenLuid(); o.Low = low; o.High = high;
    if (D3DKMTOpenAdapterFromLuid(ref o) != 0) return -1;
    IntPtr p = Marshal.AllocHGlobal(12);
    try {
      Query q = new Query(); q.Adapter = o.Adapter; q.Type = 6; q.Data = p; q.Size = 12;
      return D3DKMTQueryAdapterInfo(ref q) == 0 ? Marshal.ReadInt32(p) : -1;
    } finally { Marshal.FreeHGlobal(p); uint h = o.Adapter; D3DKMTCloseAdapter(ref h); }
  }
}
'@
    }
    $sum = 0.0; $seen = $false
    foreach ($c in @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction Stop)) {
      if ("$($c.Name)" -notmatch '^luid_0x([0-9a-f]{8})_0x([0-9a-f]{8})_phys_0$') { continue }
      $high = [Convert]::ToInt32($Matches[1], 16); $low = [Convert]::ToUInt32($Matches[2], 16)
      if ([BrlKmt]::Bus($low, $high) -eq $bus) { $sum += [double]$c.DedicatedUsage; $seen = $true }
    }
    if ($seen) { return [math]::Round($sum / 1GB, 2) }
  } catch { }
  return $null
}
# Which kind of RDNA4 card: rx9060 (gfx1200), pro (a Radeon AI PRO / Radeon PRO gfx1201 card, the
# maintainers'), rx9070 (any other gfx1201 card: the RX 9070, 9070 XT and 9070 GRE).
function Get-CardKind([string]$arch, [string]$name) {
  if ($arch -eq 'gfx1200') { return 'rx9060' }
  if ($arch -eq 'gfx1201') {
    if ($name -match '(?i)AI PRO|Radeon\s*\(TM\)\s*PRO|Radeon PRO|\bR9[0-9]00') { return 'pro' }
    return 'rx9070'
  }
  return ''
}

# Serve one profile on the card, send it one chat request, stop it: three results, <prefix>model,
# <prefix>chat and <prefix>stop (the first two without a prefix are MiniCPM's model and chat).
function Test-ModelServe([string]$prof, [string]$file, [string]$prefix, [string]$tag, [int]$maxTokens, [int]$readyS) {
  $mStep = $(if ($prefix) { "${prefix}_model" } else { 'model' })
  $cStep = $(if ($prefix) { "${prefix}_chat" } else { 'chat' })
  $sStep = $(if ($prefix) { "${prefix}_stop" } else { 'stop' })
  $srvLog = Join-Path $Out "server$tag.log"
  $listening = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
  if ($listening.Count) {
    Add-Result $mStep fail "port $Port is in use; pass a free one with -Port"
    foreach ($s in $cStep, $sStep) { Add-Result $s skip 'no server' }
    return
  }
  $serve = Join-Path $Pkg 'serve.ps1'
  $psExe = Join-Path $PSHOME 'powershell.exe'
  $startLog = Join-Path $Out "serve-start$tag.log"
  # Explicit switches override settings.json. Only the variable name reaches argv and the
  # launcher's environment summary. Invoke-Step restores the caller before the first request.
  try {
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $key = 'sk-' + [BitConverter]::ToString($bytes).Replace('-', '')
    Add-Scrub $key '<key>'
    $launchEnv = @{ HIP_VISIBLE_DEVICES = $null; BRILLIANCE_NO_UPDATE_CHECK = '1'; RADIANCE_API_KEY = $key }
    $rc = Invoke-Step $psExe @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $serve, $prof,
                               '-Model', $file, '-Bus', "$($pick.Bus)", '-Listen', '127.0.0.1', '-Port', "$Port",
                               '-ApiKey', 'env:RADIANCE_API_KEY', '-Background', '-Log', $srvLog, '-NoPrompt') $startLog $launchEnv
    if ($null -eq $rc) { Stop-Stuck $mStep }
    $startText = Read-Log $startLog
  } catch {
    Add-Result $mStep fail "could not confirm the launch of $prof; check the start log and running processes"
    foreach ($s in $cStep, $sStep) { Add-Result $s skip 'no confirmed server PID' }
    return
  }
  $srvPid = 0
  foreach ($l in ($startText -split "`r?`n")) { if ($l.Trim() -match '^\d+$') { $srvPid = [int]$l.Trim() } }
  if (-not $srvPid) {
    Add-Result $mStep fail "serve.ps1 $prof exit $rc, no server PID"
    Add-Excerpt "serve.ps1 $prof (start)" (Get-Tail $startLog 30)
    Add-Excerpt "$prof server log (errors and warnings)" (Get-Problems (Read-Log $srvLog))
    Add-Excerpt "$prof server log (the end)" (Get-Tail $srvLog 40)
    foreach ($s in $cStep, $sStep) { Add-Result $s skip 'no server' }
    return
  }
  # Whatever goes wrong from here on, the stop below still runs: never leave the server behind.
  try {
    if ($rc -ne 0) {
      Add-Result $mStep fail "serve.ps1 $prof exit $rc"
      Add-Result $cStep skip 'launch failed'
      return
    }
    $base = "http://127.0.0.1:$Port"
    $auth = @{ Headers = @{ Authorization = "Bearer $key" }; MaximumRedirection = 0; ErrorAction = 'Stop' }
    if ($PSVersionTable.PSVersion.Major -ge 6) { $auth.NoProxy = $true }
    $ready = $false
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt $readyS) {
      if (-not (Get-Process -Id $srvPid -ErrorAction SilentlyContinue)) { break }
      try { $h = Invoke-WebRequest @auth -UseBasicParsing -Uri "$base/health" -TimeoutSec 5; if ($h.StatusCode -eq 200) { $ready = $true; break } } catch { }
      Start-Sleep -Seconds 2
    }
    $loadS = [int]((Get-Date) - $t0).TotalSeconds
    $srv = Read-Log $srvLog
    if ($srv -match 'device\(s\) \[([^\]]+)\]') { $script:Facts['Server devices'] = $Matches[1] }
    if ($ready) { Add-Result $mStep pass "$prof listening after $loadS s" }
    else { Add-Result $mStep fail "$prof not ready after $loadS s$(if (-not (Get-Process -Id $srvPid -ErrorAction SilentlyContinue)) { '; the server exited' })" }
    if ($ready) {
      try {
        $models = Invoke-RestMethod @auth -Uri "$base/v1/models" -TimeoutSec 30
        $mid = "$(@($models.data)[0].id)"
        $body = @{ model = $mid; temperature = 0; max_tokens = $maxTokens
                   messages = @(@{ role = 'user'; content = 'In one short sentence: what is the capital of France?' }) } | ConvertTo-Json -Depth 5
        $c0 = Get-Date
        $resp = Invoke-RestMethod @auth -Method Post -Uri "$base/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 600
        $chatS = [math]::Round(((Get-Date) - $c0).TotalSeconds, 1)
        $answer = "$(@($resp.choices)[0].message.content)".Trim()
        $toks = "$($resp.usage.completion_tokens)"
        $script:Facts["Chat answer$tag"] = ($answer -replace '\s+', ' ')
        if ($answer) { Add-Result $cStep pass "$toks tokens in $chatS s$(if ($answer -notmatch 'Paris') { '; the answer does not name Paris' })" }
        else { Add-Result $cStep fail 'an empty answer' }
      } catch {
        # An HTTP exception may quote request headers or the response body.
        Add-Result $cStep fail 'the model list or chat request failed; see the server log'
      }
    } else { Add-Result $cStep skip 'the server was not ready' }
  } catch {
    Add-Result $mStep fail 'could not check server readiness'
    Add-Result $cStep skip 'the server was not ready'
  } finally {
    try {
      Stop-ModelServe $prof $srvPid $srvLog $tag $sStep
    } catch {
      Add-Result $sStep fail "could not verify shutdown of pid $srvPid; check the logs and running processes"
    }
  }
}

function Stop-ModelServe([string]$prof, [int]$srvPid, [string]$srvLog, [string]$tag, [string]$sStep) {
  # Stop: Ctrl-Break through the package's stop script, then wait. Never ended by force.
  $psExe = Join-Path $PSHOME 'powershell.exe'
  $stopLog = Join-Path $Out "stop$tag.log"
  $rc = Invoke-Step $psExe @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Pkg 'tools\stop-server.ps1'), '-ProcessId', "$srvPid", '-WaitS', '180') $stopLog
  if ($null -eq $rc) { Stop-Stuck $sStep }
  $tries = 0
  while ((Get-Process -Id $srvPid -ErrorAction SilentlyContinue) -and $tries -lt 30) { Start-Sleep -Seconds 2; $tries++ }
  $srv = Read-Log $srvLog
  $exitLine = ($srv.TrimEnd() -split "`r?`n")[-1]
  $alive = [bool](Get-Process -Id $srvPid -ErrorAction SilentlyContinue)
  if ($alive) {
    Add-Result $sStep fail "the server (pid $srvPid) is still running after Ctrl-Break; left running, never ended by force"
    Say "The server (process $srvPid) did not stop. Do not end it by force: run tools\stop-server.ps1 -ProcessId $srvPid again, or restart Windows."
  } elseif ($rc -ne 0) {
    # The supervisor may be gone with a rank still running.
    Add-Result $sStep fail "stop-server.ps1 exit $rc; check the stop log for remaining processes"
  } elseif ($exitLine -ceq 'radiance exit status 0') {
    Add-Result $sStep pass 'Ctrl-Break; radiance exit status 0'
  } else { Add-Result $sStep fail 'the server log did not end with radiance exit status 0' }
  # The level prefixes are case-sensitive and anchored ("W " and "E " start a warning or an error
  # line): matched without case, any line holding "w " or "e " filled the excerpt (issue #22).
  Add-Excerpt "$prof server log (the start report)" ((@($srv -split "`r?`n" | Where-Object { $_ -cmatch '^serve:|^[WE] ' -or $_ -match 'device|kernel plugin|model |listening' } | Select-Object -First 40)) -join "`n")
  Add-Excerpt "$prof server log (errors and warnings)" (Get-Problems $srv)
  Add-Excerpt "$prof server log (the end)" (Get-Tail $srvLog 15)
  Add-Excerpt "stop-server.ps1 ($prof)" (Get-Tail $stopLog 10)
}

function Invoke-ModelChecks {
  # ---- model, chat, stop: MiniCPM5-2B, the starter model
  if (-not $Model) {
    foreach ($s in 'model', 'chat', 'stop') { Add-Result $s skip 'no -Model given (minicpm5-2b-iq8r.rad)' }
  } else {
    Test-ModelServe 'minicpm5-2b-1card' $Model '' '' 64 600
  }

  # ---- qwen4: Qwen4-35B-A3B on a 16 GB card, the recommended model for these cards
  $q4 = @('qwen4_model', 'qwen4_chat', 'qwen4_stop')
  $stop = $script:Results | Where-Object { $_.Step -eq 'stop' } | Select-Object -Last 1
  $ramGiB = $os.TotalVisibleMemorySize / 1MB
  if (-not $Qwen4Model) {
    foreach ($s in $q4) { Add-Result $s skip 'no -Qwen4Model given (qwen4-35b-a3b-iq4r-v4-df2.rad)' }
  } elseif ($Model -and $stop.Verdict -ne 'pass') {
    foreach ($s in $q4) { Add-Result $s skip 'the first server was not confirmed stopped cleanly' }
  } elseif ($card.VramGiB -and $card.VramGiB -lt 15.5) {
    foreach ($s in $q4) { Add-Result $s skip "this card has $($card.VramGiB) GiB; qwen4-35b-1card-16g needs a 16 GB card" }
  } elseif ($ramGiB -lt 29.5) {
    foreach ($s in $q4) { Add-Result $s skip ('this machine has {0:N1} GiB of RAM; qwen4-35b-1card-16g needs 32 GB' -f $ramGiB) }
  } else {
    Say 'qwen4-35b-1card-16g holds the card to 14 GiB in all, counting what the desktop already uses. If this card also drives your monitors, close GPU-heavy apps; lower gpu-memory-mib if loading fails.'
    Test-ModelServe 'qwen4-35b-1card-16g' $Qwen4Model 'qwen4' '-qwen4' 512 900
  }
}

# A tools workspace is a local build artifact. It must not look like an updatable installation.
function Read-ValidationMetadata([string]$Root) {
  $manifest = Join-Path $Root 'MANIFEST.json'
  if (Test-Path -LiteralPath $manifest) {
    return ([IO.File]::ReadAllText($manifest) | ConvertFrom-Json)
  }
  $path = Join-Path $Root 'components\validation.json'
  if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
    throw 'Run this check from an extracted Full package or a staged tools workspace.'
  }
  $meta = [IO.File]::ReadAllText($path) | ConvertFrom-Json
  $chips = $meta.toolchain.gpu_targets
  if ($meta.schema -isnot [string] -or $meta.package -isnot [string] -or
      $meta.brilliance -isnot [string] -or $meta.source_commit -isnot [string] -or
      $meta.schema -cne 'brilliance.validation.v1' -or
      $meta.source_commit -cnotmatch '^[0-9a-f]{40}$' -or
      $meta.brilliance -cnotmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$' -or
      $meta.package -cnotin @("Brilliance-$($meta.brilliance)-$($meta.source_commit.Substring(0,7))-win64-full",
                              "Brilliance-$($meta.brilliance)-$($meta.source_commit.Substring(0,7))-dirty-win64-full") -or
      ($null -ne $meta.hip_runtime -and ($meta.hip_runtime -isnot [string] -or $meta.hip_runtime -notmatch '^[A-Za-z0-9][A-Za-z0-9 ._+(),-]{0,127}$')) -or
      $chips -isnot [array] -or $chips.Count -ne 2 -or
      $chips -cnotcontains 'gfx1200' -or $chips -cnotcontains 'gfx1201') {
    throw 'Expected a two-target Windows HIP tools workspace. Stage it again from Full.'
  }
  return $meta
}

# ================================================================== the steps
$man = Read-ValidationMetadata $Pkg
if (-not $Out) { $Out = Join-Path $Pkg ('user\validation\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
New-Item -ItemType Directory -Force $Out | Out-Null
if ($Model) { $Model = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Model) }
if ($Qwen4Model) { $Qwen4Model = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Qwen4Model) }
$script:ReportPath = Join-Path $Out 'report.md'
Initialize-Scrub
Say "logs and the report go to $Out"

# ---- preflight
# The chips the package's GPU code is built for: MANIFEST.json's toolchain.gpu_targets (0.4.5 on),
# or an older package's single toolchain.gpu_target.
$tcm = $man.toolchain
$wants = @($(if ($tcm.PSObject.Properties['gpu_targets'] -and $tcm.gpu_targets) { @($tcm.gpu_targets) } else { "$($tcm.gpu_target)" -split '[;, ]+' }) | Where-Object { $_ })
$script:Arch = ''
$script:Kind = ''
$script:Facts['Package'] = "$($man.package)"
$script:Facts['Package version'] = "$($man.brilliance)"
$script:Facts['Package GPU targets'] = ($wants -join ', ')
$script:Facts['Package source commit'] = "$($man.source_commit)"
$script:Facts['HIP runtime'] = "$($man.hip_runtime)"
# Whether the package's files carry the internet zone mark (unpacked with Explorer from a downloaded
# ZIP, not unblocked). serve.ps1 and stop-server.ps1 start radiance with no zone check since issue
# #22, where a 0.4.5 launcher's hidden security warning stalled the model step; the line tells a report
# from such a package apart.
$motw = $null
try { $motw = Get-Item -LiteralPath (Join-Path $BinDir 'radiance.exe') -Stream Zone.Identifier -ErrorAction Stop } catch { }
$script:Facts['Internet zone mark'] = $(if ($motw) { 'yes (bin\radiance.exe carries Zone.Identifier: the ZIP was not unblocked before unpacking)' } else { 'no' })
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
if ($Qwen4Model -and -not (Test-Path -LiteralPath $Qwen4Model -PathType Leaf)) { throw "-Qwen4Model ${Qwen4Model}: no such file" }
Add-Result preflight pass "$($man.package), $($script:Facts['GPU'])"

# ---- cards
$cardsLog = Join-Path $Out 'cards.log'
$cardsOut = Join-Path $Out 'cards.txt'
$rc = Invoke-Step (Join-Path $BinDir 'radiance.exe') @('--list-cards', '--out', $cardsOut) $cardsLog @{ HIP_VISIBLE_DEVICES = $null }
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
# Name the card on that bus from Windows, not the first Radeon it lists.
$card = Get-CardInfo $pick.Bus
if (-not $card.Name -and $amd.Count -eq 1) { $card.Name = "$($amd[0].Name)"; $card.Driver = "$($amd[0].DriverVersion)" }
if ($card.Name) { $script:Facts['GPU'] = $card.Name }
if ($card.Driver) { $script:Facts['AMD driver'] = $card.Driver }
$script:Facts['Card VRAM'] = $(if ($card.VramGiB) { '{0:N1} GiB' -f $card.VramGiB } else { 'not reported' })
$used = Get-CardUsedGiB $pick.Bus
$script:Facts['Card VRAM in use before the checks'] = $(if ($null -ne $used) { '{0:N2} GiB (the desktop and other programs on this card)' -f $used } else { 'not read' })
if ($null -ne $used) { Say ('{0:N2} GiB of this card is already in use (the desktop, browsers, other programs) before anything starts' -f $used) }
Add-Result cards pass "PCI bus $($pick.Bus), HIP device $ord"

# ---- target
$infoLog = Join-Path $Out 'target.log'
$cardEnv = @{ HIP_VISIBLE_DEVICES = $ord; RADIANCE_HOME = $Home_ }
$rc = Invoke-Step (Join-Path $BinDir 'rad-info.exe') @('--plugins', '--home', $Home_) $infoLog ($cardEnv + @{ RADIANCE_KERNELS = $null })
if ($null -eq $rc) { Stop-Stuck target }
$info = Read-Log $infoLog
$arch = ''
if ($info -match 'device\(s\) \[0:(gfx[0-9a-z]+)') { $arch = $Matches[1] }
$script:Facts['Card architecture'] = $(if ($arch) { $arch } else { 'not reported' })
$plugins = @(Get-KernelTargets $info $wants)
$targets = @($plugins | ForEach-Object { "$($_.Name)=$($_.For)" })
$badPlugins = @($plugins | Where-Object { $_.Missing.Count } | ForEach-Object { "$($_.Name)=$($_.For) missing $($_.Missing -join ', ')" })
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
  Say "There is nothing to file from this card. The report is $script:ReportPath"
  exit 2
}
$script:Arch = $arch
$script:Kind = Get-CardKind $arch "$($script:Facts['GPU'])"
$script:Facts['Card kind'] = $(if ($script:Kind) { $CardLabels[$script:Kind] } else { $arch })
if ($script:Kind -eq 'pro') {
  # The maintainers' card: the steps below are a valid check of the package here, with nothing to file.
  Say "note: this card is a $($CardLabels['pro']) card, the maintainers' own. The kit runs the same steps as a general check of the package, and there is nothing to file."
} elseif ($script:Kind -eq 'rx9070' -and "$($script:Facts['GPU'])" -notmatch '(?i)RX\s*9070') {
  Say "note: Windows names this gfx1201 card '$($script:Facts['GPU'])', not an RX 9070; the kit treats it as an RX 9070 series card. Say which card it is when you file the report."
} else {
  Say "this card is an $($CardLabels[$script:Kind]) card$(if ($card.VramGiB) { " with $($card.VramGiB) GiB" })"
}
if ($rc -ne 0 -or !$plugins.Count) {
  Add-Result target fail "rad-info exit $rc, parsed $($plugins.Count) kernel plugins"
} elseif ($badPlugins.Count) {
  Add-Result target fail "incomplete kernel targets: $($badPlugins -join ', ')"
} else {
  $problem = Get-KtqTargetProblem $man $info $wants $arch $ord
  if ($problem) { Add-Result target fail $problem }
  else {
    if ($script:Facts['KTQ targets (inventory only, no kernel dispatch)']) { $targets += 'KTQ declarations checked (see report)' }
    Add-Result target pass "card $arch; kernel plugins: $($targets -join ', ')"
  }
}

# ---- device_test
$dtLog = Join-Path $Out 'device_test.log'
# Remove only our scratch directory. A caller-supplied -Out may already contain a tmp folder.
$tmp = Join-Path $Out ('device-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$rc = Invoke-Step (Join-Path $BinDir 'device_test.exe') @('-perf_') $dtLog ($cardEnv + @{ RAD_TEST_TMPDIR = $tmp })
if ($null -eq $rc) { Stop-Stuck device_test }
$dt = Read-Log $dtLog
$sum = ''
if ($dt -match '(?m)^\d+ (?:check\(s\) over \d+ case\(s\)|failure\(s\)).*$') { $sum = $Matches[0].Trim() }
Add-Excerpt 'device_test -perf_ (failed checks)' (Get-DeviceFailures $dt)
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

Invoke-ModelChecks

$fails = @($script:Results | Where-Object { $_.Verdict -eq 'fail' }).Count
$script:Overall = $(if ($fails) { 'FAIL' } else { 'PASS' })
if ($script:Kind -eq 'pro') { $script:Overall += ' (on a Radeon AI PRO card: a general check, nothing to file)' }
Write-Report
Show-Issue
if ($fails) { exit 1 }
exit 0
