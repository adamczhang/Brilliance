#Requires -Version 5.1
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Python)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\serve_fixture.ps1"
$checkoutTool = Join-Path $PSScriptRoot '..\tools\support-report.ps1'
$contract = Join-Path $PSScriptRoot '..\support\contract\v1'
$fixtures = Join-Path $contract 'fixtures'
$utf8 = [Text.UTF8Encoding]::new($false, $true)
$base = if ($env:RAD_TEST_TMPDIR) { $env:RAD_TEST_TMPDIR } else { Join-Path $PSScriptRoot '..\..\build-win\host\tmp' }
$testDir = [IO.Path]::GetFullPath((Join-Path $base ('support-test-' + [Guid]::NewGuid().ToString('N'))))
[void][IO.Directory]::CreateDirectory($testDir)
$oldEndpoint = $env:BRILLIANCE_SUPPORT_ENDPOINT
$stub = $null
$port = $null

function Check([bool]$Condition, [string]$Message) {
  if (-not $Condition) { throw $Message }
}

function Refuses([scriptblock]$Action, [string]$Pattern) {
  try { & $Action | Out-Null }
  catch {
    if ($_.Exception.Message -match $Pattern) { return }
    throw "Expected $Pattern. Got: $($_.Exception.Message)"
  }
  throw "Expected a refusal matching $Pattern."
}

function Write-Text([string]$Path, [string]$Text) {
  [IO.File]::WriteAllText($Path, $Text, $utf8)
}
function Read-Text([string]$Path) {
  return [IO.File]::ReadAllText($Path, $utf8)
}

function Check-NoBom([string]$Path) {
  # ReadAllText consumes a BOM. Inspect the actual output bytes instead.
  $bytes = [IO.File]::ReadAllBytes($Path)
  $hasBom = $bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF
  Check (-not $hasBom) "Output has a UTF-8 BOM: $([IO.Path]::GetFileName($Path))"
}

function Check-UnavailableUpload([string]$Endpoint, [string]$Body, [string]$Ticket) {
  $config = [Diagnostics.ProcessStartInfo]::new()
  $config.FileName = (Get-Process -Id $PID).Path
  $config.Arguments = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -Upload -PreparedReport "{1}" -TicketFile "{2}" -ConfirmUpload' -f $tool,$Body,$Ticket
  $config.UseShellExecute = $false
  $config.CreateNoWindow = $true
  $config.RedirectStandardOutput = $true
  $config.RedirectStandardError = $true
  if ($Endpoint) { $config.EnvironmentVariables['BRILLIANCE_SUPPORT_ENDPOINT'] = $Endpoint }
  else { $config.EnvironmentVariables.Remove('BRILLIANCE_SUPPORT_ENDPOINT') }
  $child = [Diagnostics.Process]::Start($config)
  try {
    $stdout = $child.StandardOutput.ReadToEndAsync()
    $stderr = $child.StandardError.ReadToEndAsync()
    if (-not $child.WaitForExit(70000)) { $child.Kill(); throw 'Unavailable upload did not return.' }
    $expected = "Private upload isn't available yet; attach the prepared files to your GitHub issue instead. Prepared folder ""$([IO.Path]::GetDirectoryName($Body))""."
    $actual = $stderr.GetAwaiter().GetResult().TrimEnd()
    Check ($child.ExitCode -ne 0 -and -not $stdout.GetAwaiter().GetResult() -and $actual -ceq $expected) "Unavailable upload gave unexpected output: $actual"
    Check ((Read-Text $Ticket) -eq $ticketJson) 'Unavailable upload changed the ticket.'
  } finally { $child.Dispose() }
}

try {
  $package = Join-Path $testDir 'temporary package'
  Install-ServeFixture $package
  [void][IO.Directory]::CreateDirectory((Join-Path $package 'tools'))
  $tool = Join-Path $package 'tools\support-report.ps1'
  [IO.File]::Copy($checkoutTool, $tool)
  [IO.File]::Copy((Join-Path $contract 'policy.json'), (Join-Path $package 'libexec\brilliance\support-v1.json'))

  # Shaped like issue #14. All input strings are fabricated.
  $log = Join-Path $testDir 'crash.log'
  $profile = Join-Path $testDir 'qwen4-35b-1card-df2.yaml'
  $bench = Join-Path $testDir 'results.json'
  $sha = '0123456789abcdef' * 4
  $logText = @"
Brilliance 0.4.0
I AMD Radeon AI PRO R9700, rank 0
I config.yaml: model qwen4 = C:\Users\Fictional Owner\models\Qwen4-35B-IQ4R-V4.rad, tp 1
I config.yaml: server host 192.168.1.10 (environment), port 8000 (default), api key none
I DFlash2 model sha256 $sha
D[0] server.cpp:530  req chatcmpl-fixture last user: secret-prompt-only
I req chatcmpl-fixture model=qwen4 prompt_tokens=71
Authorization: Bearer fake-header-secret
Proxy-Authorization: Basic fake-proxy-secret
Authorization: Digest username="digest-user", response="digest-response"
serve: environment BRILLIANCE_SERVER_API_KEY=secret-api-key
client password="secret password with spaces"
token: secret-token
BRILLIANCE_SETTINGS_API_KEY=env:PRIVATE_KEY_REFERENCE
--api-key secret-cli-key
[2001:db8::2] ::ffff:198.51.100.23 0000:20:00.0
E DFlash2 fixture: inference stopped. hf_00000000000000000000
"@
  Write-Text $log (([string][char]0xFEFF) + $logText)
  Write-Text $profile @'
server:
  api-key: 'secret ''yaml single quote'''
  password: "secret \"yaml double quote\""
  api-key-env: PRIVATE_KEY_REFERENCE
  private-setting: |-
    private block line
    other block line
  private-options:
    alias: private-nested-value
  host: 127.0.0.1
  port: 8000
models:
  qwen4:
    model: C:/Users/Fictional Owner/models/Qwen4-35B-IQ4R-V4.rad
    tp: 1
    num-speculative-tokens: auto
'@
  Write-Text $bench @'
{"schema":2,"config":{"temperature":0.2},"env":{"host":"private-host","endpoint":"https://private.endpoint/v1","path":"C:\\Users\\Fictional Owner\\models\\Qwen4-35B-IQ4R-V4.rad","api-key":"json-api-key","auth_token":"json-auth-token"},"single_stream":{"general":[{"error":"HTTP 500: leaked \"quoted\" response\nsecond secret line","ttft_ms":1.2,"update_gaps_ms":[1.2,2.3]},{"error":"socket closed"}]},"concurrency":[],"prefill":[]}
'@
  $originals = @(foreach ($src in $log,$profile,$bench) { (Get-FileHash -LiteralPath $src).Hash })
  $out = Join-Path $testDir 'prepared'
  # Invalid endpoint proves that preparation never consults the transport setting.
  $env:BRILLIANCE_SUPPORT_ENDPOINT = 'unusable'
  $console = & $tool -Prepare -Issue 14 -Log $log -Profile $profile -BetterBench $bench -OutputDirectory $out -Zip
  $manifestPath = Join-Path $out 'manifest.json'
  $manifest = Read-Text $manifestPath | ConvertFrom-Json
  Check (($console | ConvertFrom-Json).files.Count -eq 3) 'The console manifest is missing files.'
  Check ($manifest.issue_number -eq 14 -and -not $manifest.include_conversation) 'Bad consent or issue number.'
  Check ($manifest.environment.brilliance_version -eq '0.4.0' -and
         ($manifest.environment.gpu -is [array] -or $manifest.environment.gpu -eq 'unknown') -and
         ($manifest.environment.ram_gib -eq 'unknown' -or $manifest.environment.ram_gib -gt 0) -and
         $manifest.environment.windows_build -match '^(unknown|\d+(\.\d+)?)$' -and
         $manifest.environment.resolved_settings.Count -eq 2) 'Resolved environment is incomplete.'
  $body = Join-Path $out 'report.json'
  Check-NoBom $manifestPath
  Check-NoBom $body
  Check ((Get-FileHash $body).Hash -ieq $manifest.upload_sha256) 'The review digest differs from the body.'
  foreach ($item in $manifest.files) {
    $file = Join-Path $out $item.name
    Check ((Get-Item -LiteralPath $file).Length -eq $item.size_bytes) 'Wrong file size.'
    Check ((Get-FileHash -LiteralPath $file).Hash -ieq $item.sha256) 'Wrong file digest.'
    Check-NoBom $file
  }
  $cleanLog = Read-Text (Join-Path $out 'crash.log')
  $cleanProfile = Read-Text (Join-Path $out ([IO.Path]::GetFileName($profile)))
  $cleanBench = Read-Text (Join-Path $out 'results.json')
  $joined = $cleanLog + $cleanProfile + $cleanBench
  Check ($joined -notmatch 'secret-prompt-only|fake-header-secret|fake-proxy-secret|digest-user|digest-response|secret-api-key|secret password|secret-token|PRIVATE_KEY_REFERENCE|secret-cli-key|hf_0000|192\.168\.1\.10|127\.0\.0\.1|2001:db8|198\.51\.100\.23|Fictional Owner|private block line|other block line|private-nested-value|yaml (single|double) quote|leaked|second secret line|private-host|private\.endpoint|json-api-key|json-auth-token') 'A recognized private value survived.'
  Check ($cleanLog -match $sha -and $cleanLog -match '0000:20:00\.0' -and $cleanLog -match 'prompt_tokens=71' -and
         $joined -match 'Qwen4-35B-IQ4R-V4\.rad') 'A diagnostic field was lost.'
  Check (($cleanBench | ConvertFrom-Json).single_stream.general[0].error -eq 'HTTP 500: [redacted]') 'BetterBench HTTP status was lost.'
  $counts = @($manifest.files | ForEach-Object { $_.redactions.PSObject.Properties.Name })
  foreach ($kind in 'authorization_header','api_key_or_token','private_setting','password','debug_prompt','branded_token','windows_user','ipv4','ipv6','betterbench_response_body') {
    Check ($kind -in $counts) "Missing redaction count $kind."
  }
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $zip = [IO.Compression.ZipFile]::OpenRead((Join-Path $out 'support-report.zip'))
  try {
    Check ($zip.Entries.Count -eq 4 -and 'report.json' -notin $zip.Entries.Name) 'Public ZIP has unexpected files.'
  } finally { $zip.Dispose() }

  $warnings = @()
  try { & $tool -Prepare -Log $log -OutputDirectory $out -WarningVariable warnings | Out-Null }
  catch { Check ($_.Exception.Message -match 'Force') 'Wrong overwrite refusal.' }
  Check ($warnings.Count -gt 0) 'No overwrite warning.'
  $keep = Join-Path $testDir 'keep'
  & $checkoutTool -Prepare -Log $log -BetterBench $bench -KeepPromptText -OutputDirectory $keep | Out-Null
  $keptManifest = Read-Text (Join-Path $keep 'manifest.json') | ConvertFrom-Json
  Check ($keptManifest.include_conversation -and
         ((Read-Text (Join-Path $keep 'crash.log')) -match 'secret-prompt-only') -and
         ((Read-Text (Join-Path $keep 'results.json')) -match 'second secret line')) 'The explicit prompt option did not keep excerpts.'
  & $tool -Prepare -Profile $profile -OutputDirectory $keep -Force | Out-Null
  Check (-not (Test-Path -LiteralPath (Join-Path $keep 'crash.log'))) 'A replaced report retained previous artifacts.'
  Refuses { & $tool -Prepare -Profile (Join-Path $keep ([IO.Path]::GetFileName($profile))) -OutputDirectory $keep -Force } 'input is in'
  for ($i = 0; $i -lt $originals.Count; $i++) {
    Check ((Get-FileHash -LiteralPath @($log,$profile,$bench)[$i]).Hash -eq $originals[$i]) 'An original changed.'
  }

  $rejected = Join-Path $testDir 'rejected'
  Refuses { & $tool -Prepare -OutputDirectory $rejected } 'at least one'
  Refuses { & $tool -Prepare -Log $profile -OutputDirectory $rejected } 'extensions'
  Refuses { & $tool -Prepare -Log '\\fixture.invalid\share\log.txt' -OutputDirectory $rejected } 'local drive'
  Refuses { & $tool -Prepare -BetterBench $profile -OutputDirectory $rejected } 'named results.json'
  $bad = Join-Path $testDir 'bad.txt'
  [IO.File]::WriteAllBytes($bad, [byte[]](0xC0,0xAF))
  Refuses { & $tool -Prepare -Log $bad -OutputDirectory $rejected } 'valid UTF-8'
  [IO.File]::WriteAllBytes($bad, [byte[]](0x41,0))
  Refuses { & $tool -Prepare -Log $bad -OutputDirectory $rejected } 'NUL'
  foreach ($case in @(
    @{Parameter='Log'; Name='large.log'; Limit=15MB},
    @{Parameter='Profile'; Name='large.yaml'; Limit=256KB},
    @{Parameter='BetterBench'; Name='results.json'; Limit=4MB}
  )) {
    $sizeDir = Join-Path $testDir $case.Parameter
    [void][IO.Directory]::CreateDirectory($sizeDir)
    $large = Join-Path $sizeDir $case.Name
    $stream = [IO.File]::Create($large)
    try { $stream.SetLength($case.Limit + 1) } finally { $stream.Dispose() }
    $argsForTool = @{ OutputDirectory=$rejected }
    $argsForTool[$case.Parameter] = $large
    Refuses { & $tool -Prepare @argsForTool } 'byte limit'
  }
  $unknown = Join-Path $testDir 'BetterBench\results.json'
  foreach ($schema in '{"schema":3}','{"schema":"2"}') {
    Write-Text $unknown $schema
    Refuses { & $tool -Prepare -BetterBench $unknown -OutputDirectory $rejected } 'Unsupported BetterBench schema'
  }
  Write-Text $unknown '{"schema":2,"config":{"example":"\u0000"}}'
  Refuses { & $tool -Prepare -BetterBench $unknown -OutputDirectory $rejected } 'decoded NUL'
  Write-Text $unknown '{"schema":2,"prefill":[{"ttft_ms":[-1]}]}'
  Refuses { & $tool -Prepare -BetterBench $unknown -OutputDirectory $rejected } 'out-of-bounds'
  Write-Text $unknown '{"schema":2'
  Refuses { & $tool -Prepare -BetterBench $unknown -OutputDirectory $rejected } 'valid JSON'
  Check (-not (Test-Path $rejected)) 'Invalid inputs produced output.'

  $responseFixture = Join-Path $fixtures 'responses.json'
  $responses = Read-Text $responseFixture | ConvertFrom-Json
  $ticket = Join-Path $testDir 'ticket.json'
  $ticketJson = ConvertTo-Json $responses.ticket -Compress
  $expired = $responses.ticket | Select-Object *
  $expired.expires_at = '2000-01-01T00:00:00Z'
  Write-Text $ticket (ConvertTo-Json $expired -Compress)
  $env:BRILLIANCE_SUPPORT_ENDPOINT = 'http://127.0.0.1:1/api/'
  Refuses { & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload } 'expired'
  Write-Text $ticket $ticketJson
  Check-UnavailableUpload '' $body $ticket
  $bodyBytes = [IO.File]::ReadAllBytes($body)
  [IO.File]::AppendAllText($body, ' ')
  Refuses { & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload } 'differs from its manifest'
  [IO.File]::WriteAllBytes($body, $bodyBytes)
  $reviewLog = Join-Path $out 'crash.log'
  [IO.File]::AppendAllText($reviewLog, ' changed')
  Refuses { & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload } 'attachment differs'
  Write-Text $reviewLog $cleanLog

  $ready = Join-Path $testDir 'port'
  $record = Join-Path $testDir 'requests'
  $stubScript = Join-Path $PSScriptRoot 'support_report_http_stub.py'
  $stub = Start-Process -FilePath $Python -ArgumentList ('"{0}" "{1}" "{2}" "{3}"' -f $stubScript,$record,$ready,$responseFixture) -WindowStyle Hidden -PassThru
  $deadline = [DateTime]::UtcNow.AddSeconds(10)
  while (-not [IO.File]::Exists($ready) -and -not $stub.HasExited -and [DateTime]::UtcNow -lt $deadline) {
    Start-Sleep -Milliseconds 50
  }
  $port = (Read-Text $ready).Trim()
  $baseUrl = "http://127.0.0.1:$port"
  foreach ($status in '400','401','405','409','410','413','415','429') {
    $env:BRILLIANCE_SUPPORT_ENDPOINT = "$baseUrl/$status/"
    Refuses { & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload 6>$null } ("HTTP $status")
    Check ((Read-Text $ticket) -eq $ticketJson) "HTTP $status changed the ticket."
  }
  foreach ($arm in 'missing','html','bogus_json','503','503_unavailable') {
    Check-UnavailableUpload "$baseUrl/$arm/" $body $ticket
  }
  $receiptFile = Join-Path $out 'receipt.json'
  Check (-not (Test-Path $receiptFile)) 'A failure saved a receipt.'
  $env:BRILLIANCE_SUPPORT_ENDPOINT = "$baseUrl/drop/"
  Refuses { & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload 6>$null } 'Retry with the same ticket'
  Check ((Read-Text $ticket) -eq $ticketJson) 'An ambiguous upload changed the ticket.'
  $receipt = & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload 6>$null | ConvertFrom-Json
  Check ($receipt.receipt -eq $responses.'200'.receipt -and (Test-Path $receiptFile) -and -not (Test-Path $ticket)) 'Retry failed to persist the receipt and delete the ticket.'
  Write-Text $ticket $ticketJson
  $env:BRILLIANCE_SUPPORT_ENDPOINT = "$baseUrl/201/"
  $receipt = & $tool -Upload -PreparedReport $body -TicketFile $ticket -ConfirmUpload 6>$null | ConvertFrom-Json
  Check ($receipt.receipt -eq $responses.'201'.receipt -and -not (Test-Path $ticket)) 'HTTP 201 failed.'
  $records = [IO.File]::ReadAllLines($record)
  Check ($records.Count -eq 16 -and @($records | Where-Object { $_ -notmatch " $($manifest.upload_sha256)$" }).Count -eq 0) 'An upload sent unexpected bytes or an invalid path reached the server.'
  Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$baseUrl/shutdown" -TimeoutSec 2 | Out-Null
  Check ($stub.WaitForExit(3000)) 'Loopback preview did not stop.'
  $port = $null
  Write-Text $ticket $ticketJson
  Check-UnavailableUpload "$baseUrl/reports/" $body $ticket
  Write-Host "support_report_test passed on PowerShell $($PSVersionTable.PSVersion)"
} finally {
  if ($port) {
    try { Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$port/shutdown" -TimeoutSec 2 | Out-Null } catch { }
  }
  if ($stub -and -not $stub.WaitForExit(2000)) { $stub.Kill(); $stub.WaitForExit() }
  $env:BRILLIANCE_SUPPORT_ENDPOINT = $oldEndpoint
  # This single direct child of the test base was allocated by this run.
  if ([IO.Path]::GetDirectoryName($testDir) -eq [IO.Path]::GetFullPath($base).TrimEnd('\') -and
      [IO.Path]::GetFileName($testDir) -match '^support-test-[a-f0-9]{32}$') {
    Remove-Item -LiteralPath $testDir -Recurse -Force
  }
}
