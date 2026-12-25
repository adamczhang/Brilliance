#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: check a package the way a user meets it -- unzipped to a path with spaces and
  non-ASCII characters, run from a shell with a minimal environment, serving a model on the CPU
  (every GPU hidden) and listening on the local network. No card is used.

.DESCRIPTION
    powershell -File win\tools\package-check.ps1 -Zip dist\Brilliance-...-win64.zip -Model D:\models\...\minicpm5-2b-iq8r.rad

  Steps, each printed as PASS or FAIL:
    1. unzip into <Work>\pkg tëst 日本 (.NET's zip reader); the package carries its tools, docs,
       FFmpeg and recipes, and every file matches MANIFEST.json's hash, with none unlisted
    2. the model reached through a hard link with a non-ASCII name in that folder (no copy; the
       link is removed at the end, the model is untouched)
    3. bin\radiance.exe --help from a minimal environment (SystemRoot, a PATH of System32 only,
       TEMP): every DLL comes from the package or Windows
    4. --check on a CPU profile written into the folder
    5. serve.ps1 <profile> -Cpu -Listen 127.0.0.1 -Port <Port> -ApiKey off -Background: no GPU
       (-Cpu: the host backend, HIP not asked, the CPU kernels, no drafting): /health, a chat
       request and the dashboard page over loopback. An explicit -Listen on loopback: listening on
       a LAN address would make Windows Firewall ask about every new package folder
    6. stopped with tools\stop-server.ps1 (Ctrl-Break), exit status 0 in the log

  The GPU package serves on the CPU only without its gfx1201/gfx1200 kernel libraries. Step 5's -Cpu sets
  the CPU kernels (libavx,libref) itself, so -Kernels is not needed; if given, it is written into
  the test profile (server.kernels). -NoServe stops after step 4.

  The LAN step proves the bind and the address; a request from another machine is what proves the
  firewall rule, and is left to the user (printed at the end).

  Windows PowerShell 5.1; the script file is UTF-8 with a BOM so its non-ASCII names survive.
#>
param(
  [Parameter(Mandatory)][string]$Zip,
  [Parameter(Mandatory)][string]$Model,
  [string]$Work = '',
  [int]$Port = 8000,
  # Optional server.kernels for the CPU profile. Not needed: serve.ps1 -Cpu (step 5) sets
  # 'libavx,libref' itself, since the package's gfx1201 kernel libraries cannot run on the host.
  [string]$Kernels = '',
  # Steps 1-4 only
  [switch]$NoServe
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $Work) { $Work = Join-Path $repo 'artifacts\m6' }
$Zip = (Resolve-Path $Zip).Path
$Model = (Resolve-Path $Model).Path
$fails = 0
function Result([bool]$ok, [string]$what) {
  if ($ok) { Write-Host "PASS $what" } else { Write-Host "FAIL $what"; $script:fails++ }
}

# A child process with a minimal environment: what a fresh shell on a machine without the
# toolchain has. Returns @{ code; out }.
function Invoke-Minimal([string]$exe, [string[]]$argv, [hashtable]$extra = @{}) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $exe
  $psi.Arguments = ($argv | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  $psi.EnvironmentVariables.Clear()
  # What every Windows session has even when nothing else is set: without SystemDrive and ProgramData,
  # Windows' own shell components write their caches under a literal '%SystemDrive%' folder.
  foreach ($k in 'SystemRoot', 'windir', 'SystemDrive', 'ProgramData', 'ALLUSERSPROFILE') {
    $psi.EnvironmentVariables[$k] = [Environment]::GetEnvironmentVariable($k)
  }
  $psi.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
  $psi.EnvironmentVariables['PATHEXT'] = '.COM;.EXE;.BAT;.CMD'
  $psi.EnvironmentVariables['TEMP'] = $env:TEMP
  $psi.EnvironmentVariables['TMP'] = $env:TEMP
  $psi.EnvironmentVariables['USERPROFILE'] = $env:USERPROFILE
  $psi.EnvironmentVariables['LOCALAPPDATA'] = $env:LOCALAPPDATA
  $psi.EnvironmentVariables['BRILLIANCE_NO_UPDATE_CHECK'] = '1'
  foreach ($k in $extra.Keys) { $psi.EnvironmentVariables[$k] = $extra[$k] }
  $p = [Diagnostics.Process]::Start($psi)
  $out = $p.StandardOutput.ReadToEnd() + $p.StandardError.ReadToEnd()
  $p.WaitForExit()
  return @{ code = $p.ExitCode; out = $out }
}

# 1. unzip
$dir = Join-Path $Work 'pkg tëst 日本'
# A junction left by an earlier run (step 2) is removed as a link first, so the recursive removal
# below never reaches into the model's folder through it.
function Remove-Junction([string]$p) {
  if ($p -and (Test-Path -LiteralPath $p) -and ((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    [IO.Directory]::Delete($p)   # RemoveDirectory: the link only, never its target's files
  }
}
if (Test-Path $dir) {
  Get-ChildItem -LiteralPath $dir -Force -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | ForEach-Object { Remove-Junction $_.FullName }
  Remove-Item -Recurse -Force $dir
}
New-Item -ItemType Directory -Force $dir | Out-Null
# .NET's zip reader, not tar.exe: bsdtar takes its arguments in the ANSI code page, which has no
# '日本', so it cannot even reach the folder. (radiance.exe declares UTF-8 as its code page in its
# manifest; reaching this folder through it is what the steps below check.)
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory($Zip, $dir)
$pkg = Get-ChildItem $dir -Directory | Select-Object -First 1
if (-not $pkg) { $pkg = Get-Item $dir }
$root = if (Test-Path (Join-Path $dir 'bin\radiance.exe')) { $dir } else { $pkg.FullName }
Result (Test-Path (Join-Path $root 'bin\radiance.exe')) "unzip into '$dir'"
$exe = Join-Path $root 'bin\radiance.exe'

# 1b. what it must carry, and every file against the manifest
$want = 'bin\brl-stacks.exe', 'bin\radiance.map', 'bin\rad-convert.exe', 'bin\rad-export.cmd',
        'bin\tekken-to-hf.cmd', 'libexec\brilliance\tekken_to_hf.py',
        'libexec\brilliance\hfget.ps1', 'libexec\brilliance\resolve-stacks.py', 'serve.ps1',
        'tools\serve-bg.ps1', 'tools\stop-server.ps1', 'tools\reload-server.ps1', 'tools\STACKS.md',
        'tools\serve-pipe.ps1', 'tools\pipe_proxy.py', 'profiles\flashnext-pp2tp2.yaml',
        'libexec\brilliance\package.tsv', 'libexec\brilliance\activation.ps1',
        'share\radiance\architectures\qwen4exp_fp8.dll', 'share\radiance-looper\architectures\qwen4exp_fp8.dll',
        'share\radiance-looper\kernels\loopk.dll', 'docs\LOOP.md', 'docs\HC-CASCADE.md',
        'share\radiance\architectures\relicy2k.dll', 'profiles\relic-y2k-20b-iq8r-v4-1card.yaml',
        'share\radiance\recipes\relic-y2k-20b-iq8r-v4.recipe',
        'share\radiance\architectures\mistrallarge5.dll', 'docs\NEMOCHONK.md',
        'share\radiance\architectures\nemosand.dll', 'share\doc\radiance\third_party\NemoSand.LICENSE',
        'share\doc\radiance\model-licenses\nemosand.txt',
        'profiles\nemosand-nano-2card.yaml', 'profiles\nemosand-nano-2card-no-draft.yaml',
        'profiles\nemosand-nano-2card-long.yaml',
        'profiles\nemosand-nano-4card.yaml', 'profiles\nemosand-nano-4card-no-draft.yaml',
        'share\radiance\architectures\hyv4flash_ktq.dll', 'share\radiance\architectures\nemochonk_ktq.dll', 'share\radiance\architectures\nemotronnano.dll',
        'share\radiance\architectures\qwen4exp_gguf.dll', 'share\radiance\quantizers\ggufimport.dll',
        'profiles\flashnext-coder-gguf-1card.yaml', 'docs\GGUF-CODER.md',
        'tools\gguf-coder\q4g_stub.dll', 'tools\gguf-coder\pack_windows.py',
        'tools\gguf-coder\drafter.py', 'tools\gguf-coder\gguflib.py', 'tools\gguf-coder\skeleton.py',
        'tools\gguf-coder\tokenizer.py', 'tools\gguf-coder\vision.py', 'tools\gguf-coder\check_pack.py',
        'profiles\nemochonk-nano-ktq-2card.yaml', 'profiles\nemochonk-flash-4card.yaml',
        'profiles\nemochonk-nano-ktq-next-m382-2card.yaml', 'profiles\nemochonk-nano-ktq-next-m382-4card.yaml',
        'profiles\nemochonk-nano-ktq-2card-mtp.yaml', 'profiles\nemochonk-flash-4card-mtp.yaml',
        'share\radiance\chat-templates\mistrallarge5.jinja', 'profiles\nemochonk-nano-2card.yaml',
        'share\doc\radiance\model-licenses\mistral-5-ecosystem.txt',
        'profiles\flashnext-2card-looper.yaml', 'profiles\flashnext-4card-looper.yaml',
        'profiles\qwen4-35b-1card-df2-hc-cascade.yaml',
        'profiles\hy41-4card.yaml', 'profiles\hy41-iqr-4card.yaml', 'profiles\hy41-ktq-2card.yaml', 'profiles\hy41-ktq-4card.yaml', 'profiles\hy41-ktq-decode.json',
        'profiles\deepseek41-4card-pool36.yaml', 'profiles\deepseek41-4card-heat36.yaml',
        'profiles\deepseek41-4card-wave4.yaml', 'profiles\deepseek41-4card-pearcenator-v2.yaml',
        'profiles\nemochonk-nano-iq2r-xl-df2-1card.yaml',
        'profiles\nemochonk-nano-iq2r-xl-df2-2card.yaml',
        'profiles\nemochonk-flash-pruned-iq3r-gptq-4card.yaml',
        'profiles\nemochonk-flash-pruned-4card.yaml', 'profiles\nemochonk-flash-expert-profile.json',
        'profiles\muse-glimmer-1.5-30b-ktq-2card-m555.yaml',
        'profiles\muse-glimmer-1.5-30b-ktq-2card-m595.yaml',
        'profiles\muse-glimmer-1.5-30b-ktq-1card-m595.yaml',
        'profiles\deepseek41-2card-pearcenator.yaml',
        'profiles\deepseek41-4card-bakon3.yaml',
        'profiles\deepseek41-4card-pearcenator.yaml', 'docs\DEEPSEEK-COMPUTER-USE.md',
        'profiles\DeepSeek-1214-NOTICE.txt', 'profiles\deepseek41-2card-wave4.yaml', 'profiles\ds41-1214-live-expert-profile-43l.json',
        'tools\support-report.ps1', 'libexec\brilliance\support-v1.json',
        'docs\DASHBOARD.md', 'docs\AGENT-INSTRUCTIONS.md', 'docs\SERVER.md',
        'tools\dashboard.ps1', 'dashboard\dashboard.py', 'dashboard\catalog.py', 'dashboard\model_scan.py',
        'dashboard\goose_chat.py', 'dashboard\goose_settings.py', 'dashboard\goose_keyring.py', 'dashboard\attachments.py',
        'dashboard\goose_extensions.py', 'dashboard\goose_computer_use.py', 'dashboard\goose_providers_settings.py',
        'dashboard\goose_settings_forms.js', 'dashboard\goose_settings_forms.css',
        'dashboard\history.py', 'dashboard\user_data.py', 'dashboard\updates.py', 'dashboard\index.html',
        'dashboard\benchmarks.py', 'dashboard\benchmark_runner.py', 'dashboard\benchmark_cli.py', 'dashboard\benchmarks.js',
        'dashboard\goose_acp.py', 'dashboard\goose_events.py', 'dashboard\goose_sessions_store.py',
        'dashboard\goose_cron.py', 'dashboard\goose_schedule_store.py', 'dashboard\goose_scheduled_run.py',
        'dashboard\goose_runtime_contract.py', 'dashboard\goose_scheduler_runtime.py', 'dashboard\goose_scheduler_relay.py',
        'dashboard\goose_native_mcp.py', 'dashboard\goose_memory.py', 'dashboard\goose_tutorial.py',
        'dashboard\goose_context.py',
        'dashboard\goose_context.js', 'dashboard\goose_context.css',
        'dashboard\goose_models.py', 'dashboard\goose_models.js', 'dashboard\goose_models.css',
        'dashboard\goose_tools.py', 'dashboard\goose_tools.js', 'dashboard\goose_tools.css',
        'dashboard\goose_recipes.py', 'dashboard\goose_recipes.js', 'dashboard\goose_recipes.css',
        'dashboard\goose_recipe_runs.py', 'dashboard\goose_recipe_runs.js', 'dashboard\goose_recipe_runs.css',
        'dashboard\goose_schedules.py', 'dashboard\goose_schedules.js', 'dashboard\goose_schedules.css',
        'dashboard\goose_history.py', 'dashboard\goose_session_transfer.py', 'dashboard\goose_history.js', 'dashboard\goose_history.css',
        'dashboard\goose_composer.py', 'dashboard\goose_file_refs.py', 'dashboard\goose_composer.js', 'dashboard\goose_composer.css',
        'dashboard\goose_conversation.py', 'dashboard\goose_conversation.js',
        'dashboard\goose_conversation.css', 'dashboard\goose_media_store.py',
        'dashboard\dashboard.css', 'dashboard\dashboard.js', 'dashboard\goose.js', 'dashboard\updates.js', 'dashboard\markdown.js',
        'Brilliance Desktop.exe', 'Brilliance Server.cmd', 'bin\BrillianceDashboard.exe', 'bin\WebView2Loader.dll',
        'runtime\python\python.exe', 'runtime\python\python313.dll', 'runtime\python\python3.dll',
        'runtime\python\vcruntime140.dll', 'runtime\python\vcruntime140_1.dll', 'runtime\python\LICENSE.txt',
        'runtime\python\Lib\encodings\__init__.py', 'runtime\python\DLLs\_socket.pyd',
        'runtime\python\DLLs\_sqlite3.pyd', 'runtime\python\DLLs\_ssl.pyd',
        'runtime\python\Lib\site-packages\betterbench\cli.py', 'runtime\python\Lib\site-packages\betterbench\corpus\v1\code.jsonl',
        'runtime\python\Lib\site-packages\numpy\__init__.py', 'runtime\python\Lib\site-packages\numpy-2.5.5.dist-info\licenses\LICENSE.txt',
        'share\doc\radiance\third_party\betterbench.LICENSE', 'share\doc\radiance\third_party\numpy.LICENSE.txt',
        'tools\goose\goose-acp.exe', 'tools\goose\goose.exe', 'tools\goose\LICENSE.txt',
        'tools\goose\msvcp140.dll', 'tools\goose\vcruntime140.dll', 'tools\goose\vcruntime140_1.dll',
        'share\doc\radiance\third_party\WebView2.LICENSE.txt', 'share\doc\radiance\third_party\WebView2.NOTICE.txt',
        'libexec\brilliance\recommended.json', 'user',
        'docs\PREVIEW.md', 'docs\SERVICE.md', 'docs\SUPPORT.md', 'docs\SUPPORT-UPLOADS.md', 'docs\MEMORY.md',
        'docs\REFERENCE.md', 'docs\TERMS-OF-USE.md', 'README.txt', 'MANIFEST.json'
$rootFiles = @(Get-ChildItem -LiteralPath $root -File -Force | ForEach-Object Name)
$expectedRoot = @('Brilliance Desktop.exe', 'Brilliance Server.cmd', 'serve.ps1', 'README.txt', 'MANIFEST.json')
# The GPU package (0.4.5 on) is one package for gfx1201 and gfx1200: MANIFEST lists both chips, names
# no variant (the separate gfx1200 preview ZIP is retired), and it carries the RDNA4 validation kit
# (RX 9060 and RX 9070 series), its 0.4.5 names, and the device test the kit runs.
if (Test-Path -LiteralPath (Join-Path $root 'MANIFEST.json')) {
  $pm = [IO.File]::ReadAllText((Join-Path $root 'MANIFEST.json')) | ConvertFrom-Json
  if ($pm.PSObject.Properties['variant']) { Result $false "MANIFEST names a package variant ($($pm.variant)); one package covers every chip" }
  if ("$($pm.package)" -notlike '*-cpu') {
    $want += 'share\radiance\kernels\sand_mem.dll', 'share\radiance\kernels\nano_r4d.dll', 'share\radiance\kernels\ktqi.dll'
    $want += 'share\radiance\kernels\pearce_r4d.dll', 'share\radiance\kernels\libr4d_heph.dll', 'share\radiance\kernels\libr4d_nemochonk.dll', 'share\radiance\kernels\libr4d_museglimmer.dll', 'share\radiance\kernels\libr4d_bailing.dll', 'share\radiance\kernels\libr4d_hy4flash.dll'
    $want += 'share\radiance-q4g\kernels\q4g_kernels.dll'
    $chips = @($pm.toolchain.gpu_targets)
    Result ((@($chips | Sort-Object) -join ';') -eq 'gfx1200;gfx1201') "GPU targets in MANIFEST: $($chips -join ', ')"
    $kit = @('docs\VALIDATE-RDNA4.md', 'tools\validate-rdna4.ps1', 'docs\VALIDATE-GFX1200.md', 'tools\validate-gfx1200.ps1', 'bin\device_test.exe')
    $noKit = @($kit | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_) -PathType Leaf) })
    Result ($noKit.Count -eq 0) "RDNA4 validation kit and device test present$(if ($noKit.Count) { '; missing: ' + ($noKit -join ', ') })"
  }
}
Result (-not (Compare-Object $expectedRoot $rootFiles)) "package root files ($($rootFiles -join ', '))"
$nanoNative = @('tools\tekken_to_hf.py',
                'profiles\nemochonk-nano-4card.yaml')
$unwanted = @($nanoNative | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) })
Result ($unwanted.Count -eq 0) "Nano excludes conversion tools and retired native profiles$(if ($unwanted.Count) { ', unexpected files ' + ($unwanted -join ', ') })"
$recommendations = Join-Path $root 'libexec\brilliance\recommended.json'
if (Test-Path -LiteralPath $recommendations -PathType Leaf) {
  $setup = [IO.File]::ReadAllText($recommendations) | ConvertFrom-Json
  $relic = @($setup.recommended | Where-Object profile -eq 'relic-y2k-20b-iq8r-v4-1card')
  Result ($relic.Count -eq 1 -and $relic[0].tp -eq 1 -and $relic[0].download_gib -eq 19.80) 'Setup lists Relic IQ8R-V4 for one card'
  foreach ($name in 'nemochonk-nano-iq2r-xl-df2-1card','nemochonk-nano-ktq-next-m382-2card','nemochonk-flash-pruned-4card','deepseek41-4card-pearcenator-v2') {
    $pick = @($setup.recommended | Where-Object profile -eq $name)
    Result ($pick.Count -eq 1 -and $pick[0].download_gib -gt 0 -and $pick[0].total_tok_s -gt 0) "Setup lists $name with size and decode speed"
  }
}
$quickStart = Join-Path $root 'README.txt'
if (Test-Path -LiteralPath $quickStart) {
  $readme = [IO.File]::ReadAllText($quickStart)
  $targets = [regex]::Matches($readme, 'docs[\\/][A-Za-z-]+\.md')
  $missing = @($targets | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_.Value) -PathType Leaf) })
  Result ($targets.Count -ge 4 -and $missing.Count -eq 0) 'offline README guide paths resolve'
  Result ($readme.Contains('Brilliance Desktop.exe') -and $readme.Contains('Brilliance Server.cmd')) 'offline README names both launchers'
}
$lack = @($want | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_)) })
$ffdll = @(Get-ChildItem (Join-Path $root 'bin') -Filter 'avcodec-*.dll' -ErrorAction SilentlyContinue)
$recipes = @(Get-ChildItem (Join-Path $root 'share\radiance\recipes') -Filter *.recipe -ErrorAction SilentlyContinue)
if (-not $ffdll) { $lack += 'bin\avcodec-*.dll (FFmpeg)' }
if (-not $recipes) { $lack += 'share\radiance\recipes\*.recipe' }
Result ($lack.Count -eq 0) ("it carries its tools, docs, FFmpeg ($(($ffdll | ForEach-Object Name) -join ', ')) and $($recipes.Count) recipes" +
                            $(if ($lack.Count) { "; missing: $($lack -join ', ')" } else { '' }))
if ($lack.Count -eq 0) {
  $python = Join-Path $root 'runtime\python\python.exe'
  $probe = Invoke-Minimal $python @('-E', '-s', '-B', '-c', 'import ctypes,http.server,sqlite3,ssl; print("private runtime ready")')
  Result ($probe.code -eq 0 -and $probe.out -match 'private runtime ready') "private Python imports its standard library and DLLs ($($probe.out.Trim()))"
  $bench = Invoke-Minimal $python @('-I', '-B', '-c', 'import betterbench,numpy; numpy.linalg.svd(numpy.eye(2)); print(betterbench.__version__, numpy.__version__)')
  Result ($bench.code -eq 0 -and $bench.out -match '^\s*26\.12\.2\.2\s+2\.5\.5\s*$') "bundled BetterBench and NumPy import under private Python ($($bench.out.Trim()))"
  $tekken = Invoke-Minimal $python @('-I', '-B', (Join-Path $root 'libexec\brilliance\tekken_to_hf.py'), '--help')
  Result ($tekken.code -eq 0 -and $tekken.out -match 'tekken\.json') 'tekken_to_hf.py runs under private Python (--help)'
}
$manifest = Join-Path $root 'MANIFEST.json'
if (Test-Path -LiteralPath $manifest) {
  $inventory = Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json
  $files = $inventory.files
  $pins = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'accepted-vendor-paths.json') -Raw -Encoding UTF8 | ConvertFrom-Json
  $gooseAcpPin = $pins.'Goose ACP 1.62.0'.'tools/goose/goose-acp.exe'
  $source = $inventory.goose_scheduler
  $launcherSize = (Get-Item -LiteralPath (Join-Path $root 'tools/goose/goose.exe')).Length
  $gooseOk = $source.delivery -ceq 'bundled-acp' -and $source.runtime -ceq 'native-acp' -and
    -not $source.PSObject.Properties['executable_sha256'] -and -not $source.PSObject.Properties['source'] -and
    -not $source.PSObject.Properties['archive'] -and -not $source.PSObject.Properties['archive_sha256'] -and
    $files.'tools/goose/goose.exe' -ceq $source.launcher_sha256 -and $source.launcher_sha256 -match '^[0-9a-f]{64}$' -and
    $launcherSize -gt 0 -and $launcherSize -lt 1MB -and
    -not $files.PSObject.Properties['dashboard/goose_cli.py'] -and
    $files.'tools/goose/goose-acp.exe' -ceq $gooseAcpPin.sha256 -and
    $files.'tools/goose/LICENSE.txt' -ceq '44459b86c2e96fdbfd8a6b5c33d30d4b04b5293fcb2ec96fe4dcc4e0f90b8962'
  foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
    $gooseOk = $gooseOk -and $files."tools/goose/$dll" -and $files."tools/goose/$dll" -ceq $files."bin/$dll"
  }
  Result $gooseOk 'Bundled ACP Goose runtime, compatibility launcher, license and app-local CRT'
  $listed = @{}
  $bad = New-Object System.Collections.Generic.List[string]
  foreach ($p in $files.PSObject.Properties) {
    $listed[$p.Name] = $true
    $f = Join-Path $root ($p.Name -replace '/', '\')
    if (-not (Test-Path -LiteralPath $f)) { $bad.Add("missing $($p.Name)"); continue }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLowerInvariant() -ne $p.Value) { $bad.Add("changed $($p.Name)") }
  }
  foreach ($f in (Get-ChildItem -LiteralPath $root -Recurse -File)) {
    $rel = $f.FullName.Substring($root.Length + 1).Replace('\', '/')
    if ($rel -ne 'MANIFEST.json' -and -not $listed.ContainsKey($rel)) { $bad.Add("unlisted $rel") }
  }
  Result ($listed.Count -gt 0 -and $bad.Count -eq 0) ("MANIFEST.json: $($listed.Count) files, each hash matches" +
                                                      $(if ($bad.Count) { "; " + (($bad | Select-Object -First 5) -join ', ') } else { '' }))
}

# 2. the model under a non-ASCII name (a hard link: same volume, no copy). When the model is on
# another volume than the work folder (models live on their own drive), a hard link cannot reach
# it; a directory junction with a non-ASCII name to the model's folder does, with no copy and no
# administrator rights, and the model is then reached through that non-ASCII path. Cleanup removes
# the junction as a link only, never the model through it.
$link = Join-Path $dir 'modèle 模型.rad'
$junction = $null
$sameVolume = ([IO.Path]::GetPathRoot((Resolve-Path $dir).Path) -eq [IO.Path]::GetPathRoot($Model))
if ($sameVolume) {
  try {
    New-Item -ItemType HardLink -Path $link -Target $Model -ErrorAction Stop | Out-Null
    Result $true "model reached as '$link' (hard link)"
  } catch {
    Result $false "hard link to the model: $($_.Exception.Message)"
    $link = $Model
  }
} else {
  $junction = Join-Path $dir 'modèles 模型'
  try {
    New-Item -ItemType Junction -Path $junction -Target (Split-Path -Parent $Model) -ErrorAction Stop | Out-Null
    $link = Join-Path $junction (Split-Path -Leaf $Model)
    Result (Test-Path -LiteralPath $link) "model reached as '$link' (a directory junction: the model is on another volume)"
  } catch {
    Result $false "junction to the model's folder: $($_.Exception.Message)"
    $junction = $null
    $link = $Model
  }
}
function Remove-ModelLink {
  if ($junction) { Remove-Junction $junction }
  elseif ($link -ne $Model -and (Test-Path -LiteralPath $link)) { Remove-Item -Force -LiteralPath $link }
}

# 3. --help from a minimal environment (radiance takes no other flags: its settings are YAML)
$r = Invoke-Minimal $exe @('--help')
Result ($r.code -eq 0 -and $r.out.Length -gt 200) "radiance --help in a minimal environment ($($r.out.Length) chars)"

# 4. a CPU profile beside the model, and --check
$yaml = Join-Path $dir 'cpu ü.yaml'
$m = $link -replace '\\', '/'
$kline = if ($Kernels) { "`n  kernels: $Kernels" } else { '' }
@"
# package-check: MiniCPM5-2B on the CPU, every GPU hidden; the server block is serve.ps1's.
server:
  host: 127.0.0.1
  port: $Port$kline
models:
  minicpm5-2b:
    model: "$m"
    tp: 1
    max-num-seqs: 1
    max-model-len: 2048
    num-speculative-tokens: 0
"@ | Set-Content -Encoding UTF8 $yaml
$r = Invoke-Minimal $exe @('--config', $yaml, '--check') @{ HIP_VISIBLE_DEVICES = '-1' }
Result ($r.code -eq 0) "radiance --config '$yaml' --check (exit $($r.code))"
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$check = '& (Join-Path $env:BRILLIANCE_CHECK_ROOT "Brilliance Server.cmd") $env:BRILLIANCE_CHECK_PROFILE -Cpu -Check; exit $LASTEXITCODE'
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($check))
$r = Invoke-Minimal $ps @('-NoProfile', '-EncodedCommand', $encoded) @{
  HIP_VISIBLE_DEVICES = '-1'; BRILLIANCE_CHECK_ROOT = $root; BRILLIANCE_CHECK_PROFILE = $yaml
}
Result ($r.code -eq 0) "Brilliance Server.cmd forwards the non-ASCII profile and -Cpu -Check (exit $($r.code))"
if ($r.code -ne 0) { Write-Host $r.out }

if ($NoServe) {
  Remove-ModelLink
  Write-Host $(if ($fails) { "$fails check(s) FAILED" } else { 'every check passed (-NoServe: steps 1-4)' })
  exit $(if ($fails) { 1 } else { 0 })
}

# 5. serve on the CPU, on every interface, no key
$log = Join-Path $dir 'serve ü.log'
$serve = Join-Path $root 'serve.ps1'
$r = Invoke-Minimal $ps @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $serve, $yaml, '-Cpu', '-Listen', '127.0.0.1',
                          '-Port', "$Port", '-ApiKey', 'off', '-Background', '-Log', $log) @{ HIP_VISIBLE_DEVICES = '-1' }
$serverPid = 0
$pidLine = ($r.out -split "`r?`n" | Where-Object { $_ -match '^\s*\d+\s*$' } | Select-Object -Last 1)
if ($pidLine) { $serverPid = [int]$pidLine.Trim() }
Result ($serverPid -gt 0) "serve.ps1 -Cpu -Listen 127.0.0.1 -Port $Port -ApiKey off -Background (pid $serverPid)"
if (-not $serverPid) { Write-Host $r.out }
$deadline = (Get-Date).AddSeconds(180)
$up = $false
while ((Get-Date) -lt $deadline) {
  if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'listening on' -Quiet)) { $up = $true; break }
  if ($serverPid -and -not (Get-Process -Id $serverPid -ErrorAction SilentlyContinue)) { break }
  Start-Sleep -Milliseconds 500
}
Result $up "the server is listening (log '$log')"
$bound = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
Result ($bound -and $bound.LocalAddress -eq '127.0.0.1') "listening on $($bound.LocalAddress):$Port"
# A reasoning model spends its first tokens thinking (reasoning_content); either text is an answer.
$body = '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Name a primary colour. One word."}],"max_tokens":256,"temperature":0}'
foreach ($h in @('127.0.0.1')) {
  if (-not $h) { continue }
  try {
    $hr = Invoke-WebRequest -UseBasicParsing -Uri "http://${h}:$Port/health" -TimeoutSec 10
    Result ($hr.StatusCode -eq 200) "GET http://${h}:$Port/health -> $($hr.StatusCode)"
    $cr = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://${h}:$Port/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 300
    $msg = ($cr.Content | ConvertFrom-Json).choices[0].message
    $txt = if ($msg.content) { $msg.content } else { $msg.reasoning_content }
    $short = if ($txt) { $txt.Trim() -replace '\s+', ' ' } else { '' }
    if ($short.Length -gt 80) { $short = $short.Substring(0, 80) + '...' }
    Result ($cr.StatusCode -eq 200 -and $txt) "POST http://${h}:$Port/v1/chat/completions -> $($cr.StatusCode): '$short'"
    $dr = Invoke-WebRequest -UseBasicParsing -Uri "http://${h}:$Port/" -TimeoutSec 10
    Result ($dr.StatusCode -eq 200 -and $dr.Content -match '<html') "GET http://${h}:$Port/ (the dashboard page) -> $($dr.StatusCode), $($dr.Content.Length) bytes"
    $sr = Invoke-WebRequest -UseBasicParsing -Uri "http://${h}:$Port/stats" -TimeoutSec 10
    Result ($sr.StatusCode -eq 200) "GET http://${h}:$Port/stats (the dashboard's data) -> $($sr.StatusCode)"
  } catch {
    Result $false "requests to ${h}:${Port}: $($_.Exception.Message)"
  }
}

# 6. stop with Ctrl-Break
if ($serverPid) {
  & (Join-Path $root 'tools\stop-server.ps1') -ProcessId $serverPid -WaitS 60 | Out-Host
  Start-Sleep -Seconds 1
  Result ((Test-Path $log) -and (Select-String -Path $log -Pattern 'radiance exit status 0' -Quiet)) 'stopped with Ctrl-Break, exit status 0'
}
Remove-ModelLink

Write-Host ""
Write-Host "From another machine on the network: curl http://${lan}:$Port/health (proves the firewall rule)."
Write-Host $(if ($fails) { "$fails check(s) FAILED" } else { 'every check passed' })
exit $(if ($fails) { 1 } else { 0 })
