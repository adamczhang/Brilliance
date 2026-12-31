#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: check a package the way a user meets it -- unzipped to a path with spaces and
  non-ASCII characters, run from a shell with a minimal environment, serving a model on the CPU
  (every GPU hidden) and listening on loopback. No card is used.

.DESCRIPTION
    powershell -File win\tools\package-check.ps1 -Zip dist\Brilliance-...-win64-full.zip -Model D:\models\...\minicpm5-2b-iq8r.rad

  Steps, each printed as PASS or FAIL:
    1. unzip into <Work>\pkg tëst 日本 (.NET's zip reader); the package carries its tools, docs,
       FFmpeg and (Full only) recipes, and every file matches MANIFEST.json's hash, with none unlisted
    2. the model reached through a hard link with a non-ASCII name in that folder (no copy; the
       link is removed at the end, the model is untouched)
    3. bin\radiance.exe --help from a minimal environment (SystemRoot, a PATH of System32 only,
       TEMP): every DLL comes from the package or Windows
    4. --check on a CPU profile written into the folder
    5. bundled Python engine\manage.py serve <profile> -Cpu -Listen 127.0.0.1 -Port <Port> -ApiKey off -Background: no GPU
       (-Cpu: the host backend, HIP not asked, the CPU kernels, no drafting): /health, a chat
       request and the dashboard page over loopback. An explicit -Listen on loopback: listening on
       a LAN address would make Windows Firewall ask about every new package folder
    6. stopped with tools\stop-server.ps1 (Ctrl-Break), exit status 0 in the log

  The GPU package serves on the CPU only without its gfx1201/gfx1200 kernel libraries. Step 5's -Cpu sets
  the CPU kernels (libavx,libref) itself, so -Kernels is not needed; if given, it is written into
  the test profile (server.kernels). -NoServe stops after step 4.

  This check covers local serving only. It leaves LAN access and firewall rules unchanged.

  Windows PowerShell 5.1. Construct the non-ASCII paths by code point for BOM-less source files.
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
  if ($exe -eq "$env:SystemRoot\System32\cmd.exe") {
    # cmd /s treats the outer quotes specially. Use only this fixed invocation,
    # with quoted environment variables for the two non-ASCII paths.
    $psi.Arguments = '/d /v:off /s /c ""%BRILLIANCE_CHECK_ROOT%\Brilliance Server.cmd" "%BRILLIANCE_CHECK_PROFILE%" -Cpu -Check"'
  }
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
  $psi.EnvironmentVariables.Clear()
  # What every Windows session has even when nothing else is set: without SystemDrive and ProgramData,
  # Windows' own shell components write their caches under a literal '%SystemDrive%' folder.
  foreach ($k in 'SystemRoot', 'windir', 'SystemDrive', 'ProgramData', 'ALLUSERSPROFILE') {
    $psi.EnvironmentVariables[$k] = [Environment]::GetEnvironmentVariable($k)
  }
  $psi.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
  $psi.EnvironmentVariables['PATHEXT'] = '.COM;.EXE;.BAT;.CMD'
  $psi.EnvironmentVariables['TEMP'] = $env:TEMP
  $psi.EnvironmentVariables['TMP'] = $env:TEMP
  $psi.EnvironmentVariables['USERPROFILE'] = $env:USERPROFILE
  $psi.EnvironmentVariables['LOCALAPPDATA'] = $env:LOCALAPPDATA
  $psi.EnvironmentVariables['BRILLIANCE_NO_UPDATE_CHECK'] = '1'
  foreach ($k in $extra.Keys) { $psi.EnvironmentVariables[$k] = $extra[$k] }
  $p = [Diagnostics.Process]::Start($psi)
  $stdout = $p.StandardOutput.ReadToEndAsync()
  $stderr = $p.StandardError.ReadToEndAsync()
  $p.WaitForExit()
  return @{ code = $p.ExitCode; out = $stdout.Result + $stderr.Result; stdout = $stdout.Result }
}

# 1. unzip
$dir = Join-Path $Work ('pkg t{0}st {1}{2}' -f [char]0xeb, [char]0x65e5, [char]0x672c)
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
$manifest = Join-Path $root 'MANIFEST.json'
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { throw 'Missing MANIFEST.json' }
$pm = [IO.File]::ReadAllText($manifest) | ConvertFrom-Json
if ($pm.PSObject.Properties['handoff']) { throw 'A legacy handoff is not a Full or Server package' }
$edition = 'full'
if ($pm.PSObject.Properties['edition']) {
  if ($pm.PSObject.Properties['edition'].Name -cne 'edition' -or
      $pm.edition -isnot [string] -or $pm.edition -cnotin 'full', 'server') { throw 'Invalid MANIFEST edition' }
  $edition = $pm.edition
}
$serverEdition = $edition -ceq 'server'
$gpuPackage = "$($pm.package)" -notlike '*-cpu'
$short = ([string]$pm.source_commit).Substring(0, 7)
$name = "Brilliance-$($pm.brilliance)-$short$(if ($pm.source_dirty) { '-dirty' })-win64"
if ($serverEdition) { $name += '-server' }
elseif ($gpuPackage) { $name += '-full' }
if (-not $gpuPackage) { $name += '-cpu' }
if ($pm.package -isnot [string] -or $pm.package -cne $name -or [IO.Path]::GetFileName($Zip) -cne "$name.zip") {
  throw "MANIFEST and ZIP must match the $edition package name $name"
}
if ($pm.PSObject.Properties['variant']) { throw 'MANIFEST must not name a package variant' }
if ($pm.files -isnot [pscustomobject]) { throw 'MANIFEST must include a file inventory' }
$hasProducts = $pm.components -and $pm.components.PSObject.Properties['products']
if ($serverEdition) {
  if ($pm.components.schema -ne 2) { throw 'Server requires components schema 2' }
  foreach ($key in 'upi', 'goose_scheduler', 'betterbench', 'desktop', 'goose') {
    if ($pm.PSObject.Properties[$key]) { throw "Server MANIFEST must not include $key" }
  }
  # Read the generated policy literal from the trusted checkout, without running any updater.
  $policy = [IO.File]::ReadAllText((Join-Path $repo 'win\libexec\update.ps1'))
  $literal = [regex]::Match($policy, '(?m)^\$UpdFullOnlyPath = ''(.+)''\r?$')
  if (-not $literal.Success) { throw 'Missing Full-only path policy' }
  $fullOnlyPath = $literal.Groups[1].Value.Replace("''", "'")
  # Earlier Server packages carried the stack tools and had no product receipts.
  if ($hasProducts) {
    $literal = [regex]::Match($policy, '(?m)^\$UpdProductDiagnostics = ''(.+)''\r?$')
    if (-not $literal.Success) { throw 'Missing Diagnostics path policy' }
    $fullOnlyPath += '|' + $literal.Groups[1].Value.Replace("''", "'")
  }
}
Result $true "MANIFEST edition and package name ($name)"
$indexPath = Join-Path $root 'share\architecture-index.json'
$archIndex = [IO.File]::ReadAllText($indexPath) | ConvertFrom-Json
$readers = @($pm.files.PSObject.Properties | Where-Object { $_.Name -match '/architectures/[^/]+\.dll$' })
$missing = @($readers | Where-Object { -not $archIndex.v1.PSObject.Properties[$_.Value] })
Result ($readers.Count -gt 0 -and -not $missing.Count) "architecture index covers $($readers.Count) packaged readers"
$want = 'libexec\brilliance\hfget.ps1', 'serve.ps1',
        'tools\serve-bg.ps1', 'tools\stop-server.ps1', 'tools\reload-server.ps1',
        'tools\serve-pipe.ps1', 'tools\pipe_proxy.py', 'profiles\flashnext-pp2tp2.yaml',
        'libexec\brilliance\package.tsv', 'engine\activation.py',
        'engine\cards.py', 'engine\model_files.py', 'engine\manage.py', 'engine\serve.py', 'engine\forward.ps1',
        'share\radiance\architectures\qwen4exp_fp8.dll', 'share\radiance-looper\architectures\qwen4exp_fp8.dll',
        'share\radiance-looper\kernels\loopk.dll', 'docs\LOOP.md', 'docs\HC-CASCADE.md',
        'share\radiance\architectures\relicy2k.dll', 'profiles\relic-y2k-20b-iq8r-v4-1card.yaml',
        'share\radiance\architectures\mistrallarge5.dll', 'docs\NEMOCHONK.md',
        'share\radiance\architectures\nemosand.dll', 'share\doc\radiance\third_party\NemoSand.LICENSE',
        'share\doc\radiance\model-licenses\nemosand.txt',
        'profiles\nemosand-nano-2card.yaml', 'profiles\nemosand-nano-2card-no-draft.yaml',
        'profiles\nemosand-nano-2card-long.yaml',
        'profiles\nemosand-nano-4card.yaml', 'profiles\nemosand-nano-4card-no-draft.yaml',
        'share\radiance\architectures\nemotronnano.dll',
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
        'profiles\muse-glimmer-1.5-30b-ktq-1card-m595-v23.yaml',
        'profiles\muse-glimmer-1.5-30b-ktq-2card-m595-v23.yaml',
        'profiles\deepseek41-2card-pearcenator.yaml',
        'profiles\deepseek41-4card-bakon3.yaml',
        'profiles\deepseek41-4card-pearcenator.yaml',
        'profiles\DeepSeek-1214-NOTICE.txt', 'profiles\deepseek41-2card-wave4.yaml', 'profiles\ds41-1214-live-expert-profile-43l.json',
        'tools\support-report.ps1', 'libexec\brilliance\support-v1.json',
        'docs\AGENT-INSTRUCTIONS.md', 'docs\SERVER.md', 'Updater.exe', 'Brilliance Server.cmd',
        'runtime\python\python.exe', 'runtime\python\python313.dll', 'runtime\python\python3.dll',
        'runtime\python\vcruntime140.dll', 'runtime\python\vcruntime140_1.dll', 'runtime\python\LICENSE.txt',
        'runtime\python\Lib\encodings\__init__.py', 'runtime\python\DLLs\_socket.pyd',
        'runtime\python\DLLs\_sqlite3.pyd', 'runtime\python\DLLs\_ssl.pyd',
        'libexec\brilliance\recommended.json', 'libexec\brilliance\verified-models.json', 'user',
        'docs\PREVIEW.md', 'docs\SERVICE.md', 'docs\SUPPORT.md', 'docs\TROUBLESHOOTING.md', 'docs\PERFORMANCE.md',
        'docs\REFERENCE.md', 'docs\TERMS-OF-USE.md', 'README.txt', 'MANIFEST.json'
if ($pm.PSObject.Properties['edition']) {
  $want += 'engine\model_plugins.py', 'libexec\brilliance\native-local.yaml'
  if (-not $serverEdition) { $want += 'dashboard\model_plugins.py' }
}
$rankModules = @([IO.File]::ReadAllLines((Join-Path $repo 'win\cmake\rank-modules.txt')) |
  ForEach-Object { "bin/brl_$($_).dll" })
$rankImages = @('bin/radiance.exe', 'bin/brl_engine.dll') + $rankModules
$rankMaps = @($rankImages | ForEach-Object { [IO.Path]::ChangeExtension($_, '.map') })
$want += 'bin\brl-stacks.exe'
$want += $rankImages
$fullOnly = 'bin\rad-info.exe',
        'libexec\brilliance\resolve-stacks.py', 'tools\STACKS.md',
        'bin\rad-convert.exe', 'bin\rad-sidecar.exe', 'bin\rad-tokcheck.exe',
        'bin\rad-export', 'bin\rad-export.cmd', 'bin\tekken-to-hf.cmd', 'libexec\brilliance\tekken_to_hf.py',
        'share\radiance\recipes\relic-y2k-20b-iq8r-v4.recipe', 'docs\DASHBOARD.md',
        'tools\dashboard.ps1', 'dashboard\dashboard.py', 'dashboard\catalog.py', 'dashboard\model_scan.py',
        'dashboard\profile_fit.py', 'dashboard\verified_models.py', 'dashboard\upi_chat.py', 'dashboard\attachments.py',
        'dashboard\user_data.py', 'dashboard\desktop_engine.py', 'dashboard\index.html',
        'dashboard\benchmarks.py', 'dashboard\benchmark_runner.py', 'dashboard\benchmark_cli.py', 'dashboard\benchmarks.js',
        'dashboard\dashboard.css', 'dashboard\dashboard.js', 'dashboard\chat.js', 'dashboard\chat.css',
        'dashboard\desktop_engine.js', 'dashboard\markdown.js',
        'Brilliance Desktop.exe', 'bin\BrillianceDashboard.exe', 'bin\WebView2Loader.dll',
        'runtime\python\Lib\site-packages\betterbench\cli.py', 'runtime\python\Lib\site-packages\betterbench\corpus\v1\code.jsonl',
        'runtime\python\Lib\site-packages\numpy\__init__.py', 'runtime\python\Lib\site-packages\numpy-2.5.5.dist-info\licenses\LICENSE.txt',
        'share\doc\radiance\third_party\betterbench.LICENSE', 'share\doc\radiance\third_party\numpy.LICENSE.txt',
        'tools\upi\upi.exe', 'tools\upi\LICENSE.txt',
        'bin\msvcp140.dll', 'bin\vcruntime140.dll', 'bin\vcruntime140_1.dll',
        'share\doc\radiance\third_party\WebView2.LICENSE.txt', 'share\doc\radiance\third_party\WebView2.NOTICE.txt'
$rootFiles = @(Get-ChildItem -LiteralPath $root -File -Force | ForEach-Object Name)
$expectedRoot = @('Updater.exe', 'Brilliance Server.cmd', 'serve.ps1', 'README.txt', 'MANIFEST.json')
if (-not $serverEdition) {
  $expectedRoot += 'Brilliance Desktop.exe'
  $want += $fullOnly + $rankMaps
}
$receipts = @()
if ($hasProducts) {
  $receipts = 'components/server/MANIFEST.json', 'components/updater/MANIFEST.json'
  if (-not $serverEdition) { $receipts += 'components/diagnostics/MANIFEST.json', 'components/desktop/MANIFEST.json' }
}
$retiredDashboard = @(@('dashboard\updates.py', 'dashboard\updates.js') | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) })
Result ($retiredDashboard.Count -eq 0) "no component updater in dashboard$(if ($retiredDashboard.Count) { ': ' + ($retiredDashboard -join ', ') })"
# Both GPU editions target gfx1201 and gfx1200. Full also carries the validation tools.
# Prior to schema 2, KTQ used the stock home.
# Choose one layout from the manifest, never by which DLL happens to exist.
$legacy = -not $pm.PSObject.Properties['components'] -or $pm.components.schema -eq 1
if (-not $legacy) { Result ($pm.components.schema -eq 2) 'isolated providers use components schema 2' }
$providerFiles = @()
$providerNames = @()
$catalog = Import-Csv -LiteralPath (Join-Path $repo 'win\cmake\package.tsv') -Delimiter "`t" -Encoding UTF8
foreach ($row in $catalog) {
  if ($row.project -ne 'ktq') { continue }
  $names = $row.files -split '\s+'
  $providerNames += $names
  if ($row.when -eq 'gfx12' -and -not $gpuPackage) { continue }
  $installHome = if ($legacy) { 'radiance' } else { $row.install_home }
  foreach ($name in $names) {
    $rel = "share\$installHome\$($row.kind)\$name"
    $providerFiles += $rel.Replace('\', '/')
    # The last pre-provider ZIP predates the Hy4 and HEPH additions.
    if ($legacy -and -not $pm.components.providers -and
        $name -in 'hyv4flash_ktq.dll', 'libr4d_heph.dll', 'libr4d_hy4flash.dll') { continue }
    $want += $rel
  }
}
if ($gpuPackage) {
  $want += 'share\radiance\kernels\sand_mem.dll', 'share\radiance\kernels\nano_r4d.dll', 'share\radiance\kernels\pearce_r4d.dll'
  $chips = @($pm.toolchain.gpu_targets)
  Result ((@($chips | Sort-Object) -join ';') -eq 'gfx1200;gfx1201') "GPU targets in MANIFEST: $($chips -join ', ')"
  $kit = 'docs\VALIDATE-RDNA4.md', 'docs\VALIDATE-GFX1200.md', 'tools\validate-rdna4.ps1', 'tools\validate-gfx1200.ps1', 'bin\device_test.exe'
  $wrong = @($kit | Where-Object { (Test-Path -LiteralPath (Join-Path $root $_) -PathType Leaf) -eq $serverEdition })
  Result ($wrong.Count -eq 0) "RDNA4 validation kit matches $edition$(if ($wrong.Count) { ': ' + ($wrong -join ', ') })"
}
Result (-not (Compare-Object $expectedRoot $rootFiles)) "package root files ($($rootFiles -join ', '))"
$nanoNative = @('tools\tekken_to_hf.py',
                'profiles\nemochonk-nano-4card.yaml')
$unwanted = @($nanoNative | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) })
Result ($unwanted.Count -eq 0) "Nano excludes conversion tools and retired native profiles$(if ($unwanted.Count) { ', unexpected files ' + ($unwanted -join ', ') })"
$recommendations = Join-Path $root 'libexec\brilliance\recommended.json'
if (Test-Path -LiteralPath $recommendations -PathType Leaf) {
  $setup = [IO.File]::ReadAllText($recommendations) | ConvertFrom-Json
  $one = @($setup.recommended | Where-Object profile -eq 'qwen4-35b-1card-df2')
  Result ($one.Count -eq 1 -and $one[0].tp -eq 1 -and $one[0].download_gib -eq 39.85) 'Setup lists Qwen4-35B DF2 for one card'
  foreach ($name in 'nemochonk-nano-iq2r-xl-df2-1card','nemochonk-nano-ktq-next-m382-2card','nemochonk-flash-pruned-4card','deepseek41-4card-pearcenator-v2') {
    $pick = @($setup.recommended | Where-Object profile -eq $name)
    Result ($pick.Count -eq 1 -and $pick[0].download_gib -gt 0 -and $pick[0].total_tok_s -gt 0) "Setup lists $name with size and decode speed"
  }
}
$quickStart = Join-Path $root 'README.txt'
if (Test-Path -LiteralPath $quickStart) {
  $readme = [IO.File]::ReadAllText($quickStart)
  $targets = [regex]::Matches($readme, 'docs[\\/][A-Za-z0-9-]+\.md')
  $missing = @($targets | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_.Value) -PathType Leaf) })
  Result ($targets.Count -ge 4 -and $missing.Count -eq 0) 'offline README guide paths resolve'
  if ($serverEdition) {
    $sourceReadme = Join-Path $repo 'win\app\README-server.txt'
    Result ($readme.Contains('Brilliance Server.cmd') -and
            (Get-FileHash -LiteralPath $quickStart).Hash -eq (Get-FileHash -LiteralPath $sourceReadme).Hash) 'offline Server README matches its source'
  } else {
    Result ($readme.Contains('Brilliance Desktop.exe') -and $readme.Contains('Brilliance Server.cmd')) 'offline README names both launchers'
  }
}
$lack = @($want | Where-Object {
  $kind = if ($_ -eq 'user') { 'Container' } else { 'Leaf' }
  -not (Test-Path -LiteralPath (Join-Path $root $_) -PathType $kind)
})
$ffdll = @(Get-ChildItem (Join-Path $root 'bin') -Filter 'avcodec-*.dll' -ErrorAction SilentlyContinue)
$recipes = @(Get-ChildItem (Join-Path $root 'share\radiance\recipes') -Filter *.recipe -ErrorAction SilentlyContinue)
if (-not $ffdll) { $lack += 'bin\avcodec-*.dll (FFmpeg)' }
if (-not $serverEdition -and -not $recipes) { $lack += 'share\radiance\recipes\*.recipe' }
Result ($lack.Count -eq 0) ("it carries its tools, docs, FFmpeg ($(($ffdll | ForEach-Object Name) -join ', ')) and $($recipes.Count) recipes" +
                            $(if ($lack.Count) { "; missing: $($lack -join ', ')" } else { '' }))
$files = $pm.files
if (-not $serverEdition) {
  $pins = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'accepted-vendor-paths.json') -Raw -Encoding UTF8 | ConvertFrom-Json
  $pin = $pins.'upi 0.5.15'.'tools/upi/upi.exe'
  $source = $pm.upi
  $upiOk = $pm.components.schema -eq 2 -and $pm.PSObject.Properties['upi'].Name -ceq 'upi' -and
    $source -is [pscustomobject] -and
    (@($source.PSObject.Properties.Name | Sort-Object) -join ',') -ceq 'sha256,version' -and
    $source.version -is [string] -and $source.version -ceq '0.5.15' -and
    $source.sha256 -is [string] -and $source.sha256 -ceq $pin.sha256 -and
    $pin.sha256 -cmatch '^[0-9a-f]{64}$' -and $pin.license_sha256 -cmatch '^[0-9a-f]{64}$' -and
    $files.PSObject.Properties['tools/upi/upi.exe'].Name -ceq 'tools/upi/upi.exe' -and
    $files.PSObject.Properties['tools/upi/LICENSE.txt'].Name -ceq 'tools/upi/LICENSE.txt' -and
    $files.'tools/upi/upi.exe' -ceq $pin.sha256 -and $files.'tools/upi/LICENSE.txt' -ceq $pin.license_sha256 -and
    -not $pm.PSObject.Properties['goose_scheduler'] -and -not $pm.PSObject.Properties['goose']
  Result $upiOk 'Bundled microPi 0.5.15 provenance, executable and licence'
  if (-not $upiOk) { throw 'Invalid microPi package' }
}

function Test-PackageFiles {
  # Check the current package contract before executing anything from the ZIP.
  $rt = $pm.brilliance_runtime
  $images = $rankImages
  if ($gpuPackage) {
    if ($rt -isnot [pscustomobject] -or
        (@($rt.PSObject.Properties.Name | Sort-Object) -join ',') -cne 'device,engine,mode,modules,rank,schema,source_commit,supervisor' -or
        ($rt.schema -isnot [int] -and $rt.schema -isnot [long]) -or
        $rt.schema -ne 4 -or $rt.rank -cne 'bin/radiance.exe' -or $rt.engine -cne 'bin/brl_engine.dll' -or
        $rt.supervisor -cne 'runtime/brt/radiance.exe' -or $rt.source_commit -cne $pm.source_commit -or
        $rt.device -cne 'brt-hip' -or $rt.mode -cne 'integrated' -or $rt.modules -isnot [array] -or
        $rt.modules.Count -ne $rankModules.Count) { throw 'Invalid Brilliance Runtime identity' }
    foreach ($key in 'rank','engine','supervisor','source_commit','device','mode') {
      if ($rt.$key -isnot [string]) { throw "Invalid Brilliance Runtime field $key" }
    }
    for ($i = 0; $i -lt $rankModules.Count; ++$i) {
      if ($rt.modules[$i] -isnot [string] -or $rt.modules[$i] -cne $rankModules[$i]) {
        throw "Invalid rank module at index $i"
      }
    }
    $images += 'runtime/brt/radiance.exe'
  } elseif ($pm.PSObject.Properties['brilliance_runtime'] -or (Test-Path -LiteralPath (Join-Path $root 'runtime\brt'))) {
    throw 'CPU package includes a supervisor runtime'
  }
  if (-not $serverEdition) {
    foreach ($map in $rankMaps) {
      if ($files.PSObject.Properties[$map].Name -cne $map) { throw "Missing Full link map $map" }
    }
  }
  $hashes = @{}
  foreach ($image in $images) {
    $field = $files.PSObject.Properties[$image]
    if (!$field -or $field.Name -cne $image -or $field.Value -isnot [string] -or
        $field.Value -cnotmatch '\A[0-9a-f]{64}\z' -or $hashes.ContainsKey($field.Value)) {
      throw "Missing or duplicate rank image hash for $image"
    }
    $hashes[$field.Value] = $true
  }
  $listed = @{}
  $bad = New-Object System.Collections.Generic.List[string]
  foreach ($p in $files.PSObject.Properties) {
    if ($p.Name -match '(^|/)\.{0,2}(/|$)|[:\\]' -or $p.Value -isnot [string] -or $p.Value -notmatch '^[a-f0-9]{64}$') {
      $bad.Add("invalid entry $($p.Name)")
      continue
    }
    $listed[$p.Name] = $true
    $f = Join-Path $root ($p.Name -replace '/', '\')
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { $bad.Add("missing $($p.Name)"); continue }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLowerInvariant() -ne $p.Value) { $bad.Add("changed $($p.Name)") }
  }
  foreach ($receipt in $receipts) {
    if (-not $listed.ContainsKey($receipt)) { $bad.Add("missing component receipt $receipt") }
  }
  $misplaced = @()
  foreach ($f in (Get-ChildItem -LiteralPath $root -Recurse -File -Force)) {
    $rel = $f.FullName.Substring($root.Length + 1).Replace('\', '/')
    if ($rel -match '(^|/)rad-(drafter|kbench|yaml|schemas)(\.(exe|pdb|map))?$|\.rkb$') {
      $bad.Add("developer file in ZIP: $rel")
    }
    if ($f.Name -match '^(brl_.*\.(dll|map)|radiance\.map)$' -and
        $rel -cnotin $rankImages -and ($serverEdition -or $rel -cnotin $rankMaps)) {
      $bad.Add("unexpected rank file $rel")
    }
    if ($serverEdition -and $rel -match $fullOnlyPath) {
      $bad.Add("Full-only file in Server: $rel")
    }
    if ($rel -match '^(tools/goose/|dashboard/goose)' -or
        ($rel -match '^tools/upi/' -and $rel -cnotin 'tools/upi/upi.exe', 'tools/upi/LICENSE.txt')) {
      $bad.Add("unexpected Desktop file $rel")
    }
    if ($rel -like 'components/*' -and $rel -cnotin $receipts) {
      $bad.Add("unexpected component file $rel")
    }
    if ($rel -ne 'MANIFEST.json' -and -not $listed.ContainsKey($rel)) { $bad.Add("unlisted $rel") }
    $retired = $f.Name -in 'qwen4exp_gguf.dll', 'ggufimport.dll', 'q4g_kernels.dll', 'q4g_ref.dll', 'q4g_stub.dll' -or
               $rel -match '^(share/radiance-(gguf|q4g)/|tools/gguf-coder/|share/doc/radiance/third_party/gguf-on-radiance\.)' -or
               $rel -in 'docs/GGUF-CODER.md', 'profiles/flashnext-coder-gguf-1card.yaml'
    if ($retired -or ($f.Extension -eq '.dll' -and ($f.Name -in $providerNames -or $rel -match '^share/radiance-ktq/') -and
        $rel -cnotin $providerFiles)) { $misplaced += $rel }
  }
  Result ($misplaced.Count -eq 0) "KTQ DLLs in their expected home and no retired payloads$(if ($misplaced.Count) { ': ' + ($misplaced -join ', ') })"
  Result ($listed.Count -gt 0 -and $bad.Count -eq 0) ("MANIFEST.json: $($listed.Count) files, each hash matches" +
                                                      $(if ($bad.Count) { "; " + (($bad | Select-Object -First 5) -join ', ') } else { '' }))
  if (-not $listed.Count -or $bad.Count -or $misplaced.Count) { throw 'Package integrity check failed' }
}
Test-PackageFiles

if ($lack.Count -eq 0) {
  $python = Join-Path $root 'runtime\python\python.exe'
  $probe = Invoke-Minimal $python @('-E', '-s', '-B', '-c', 'import ctypes,http.server,sqlite3,ssl; print("private runtime ready")')
  Result ($probe.code -eq 0 -and $probe.out -match 'private runtime ready') "private Python imports its standard library and DLLs ($($probe.out.Trim()))"
  if (-not $serverEdition) {
    $bench = Invoke-Minimal $python @('-I', '-B', '-c', 'import betterbench,numpy; numpy.linalg.svd(numpy.eye(2)); print(betterbench.__version__, numpy.__version__)')
    Result ($bench.code -eq 0 -and $bench.out -match '^\s*26\.12\.2\.2\s+2\.5\.5\s*$') "bundled BetterBench and NumPy import under private Python ($($bench.out.Trim()))"
    $tekken = Invoke-Minimal $python @('-I', '-B', (Join-Path $root 'libexec\brilliance\tekken_to_hf.py'), '--help')
    Result ($tekken.code -eq 0 -and $tekken.out -match 'tekken\.json') 'tekken_to_hf.py runs under private Python (--help)'
  }
}

# 2. the model under a non-ASCII name (a hard link: same volume, no copy). When the model is on
# another volume than the work folder (models live on their own drive), a hard link cannot reach
# it; a directory junction with a non-ASCII name to the model's folder does, with no copy and no
# administrator rights, and the model is then reached through that non-ASCII path. Cleanup removes
# the junction as a link only, never the model through it.
$modelName = 'mod{0}le {1}{2}' -f [char]0xe8, [char]0x6a21, [char]0x578b
$link = Join-Path $dir "$modelName.rad"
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
  $junction = Join-Path $dir $modelName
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
$yaml = Join-Path $dir ('cpu {0}.yaml' -f [char]0xfc)
$m = $link -replace '\\', '/'
$kline = if ($Kernels) { "`n  kernels: $Kernels" } else { '' }
@"
# package-check: MiniCPM5-2B on the CPU, every GPU hidden; the manager supplies the server block.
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
$r = Invoke-Minimal "$env:SystemRoot\System32\cmd.exe" @() @{
  HIP_VISIBLE_DEVICES = '-1'; BRILLIANCE_CHECK_ROOT = $root; BRILLIANCE_CHECK_PROFILE = $yaml
}
Result ($r.code -eq 0) "Brilliance Server.cmd forwards the non-ASCII profile and -Cpu -Check (exit $($r.code))"
if ($r.code -ne 0) { Write-Host $r.out }

if ($NoServe) {
  Remove-ModelLink
  Write-Host $(if ($fails) { "$fails check(s) FAILED" } else { 'every check passed (-NoServe: steps 1-4)' })
  exit $(if ($fails) { 1 } else { 0 })
}

# 5. serve on the CPU, on loopback, no key
$log = Join-Path $dir ('serve {0}.log' -f [char]0xfc)
$python = Join-Path $root 'runtime\python\python.exe'
$manager = Join-Path $root 'engine\manage.py'
$r = Invoke-Minimal $python @('-I', '-B', $manager, 'serve', $yaml, '-Cpu', '-Listen', '127.0.0.1',
                          '-Port', "$Port", '-ApiKey', 'off', '-Background', '-Log', $log) @{ HIP_VISIBLE_DEVICES = '-1' }
$serverPid = 0
$pidLine = ($r.out -split "`r?`n" | Where-Object { $_ -match '^\s*\d+\s*$' } | Select-Object -Last 1)
if ($pidLine) { $serverPid = [int]$pidLine.Trim() }
Result ($serverPid -gt 0 -and $r.code -eq 0 -and $r.stdout.Trim() -ceq "$serverPid") "manage.py serve -Cpu -Listen 127.0.0.1 -Port $Port -ApiKey off -Background (pid $serverPid)"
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
Write-Host $(if ($fails) { "$fails check(s) FAILED" } else { 'every check passed' })
exit $(if ($fails) { 1 } else { 0 })
