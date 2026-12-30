#Requires -Version 5.1
<#
.SYNOPSIS
  Prepare a local Brilliance support report or send a reviewed report to the support service.
.DESCRIPTION
  -Prepare reads the specified local artifacts and writes redacted copies and a manifest.
  Review the copies and manifest before attaching them to GitHub or passing report.json to -Upload.
  -Upload requires a ticket file from the support site and confirms the policy before sending.
#>
[CmdletBinding(DefaultParameterSetName='Prepare')]
param(
  [Parameter(ParameterSetName='Prepare')][switch]$Prepare,
  [Parameter(ParameterSetName='Prepare')][ValidateRange(1,9007199254740991)][long]$Issue,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$Log,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$Profile,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$BetterBench,
  [Parameter(ParameterSetName='Prepare')][ValidateNotNullOrEmpty()][string]$OutputDirectory = '.\support-report',
  [Parameter(ParameterSetName='Prepare')][switch]$KeepPromptText,
  [Parameter(ParameterSetName='Prepare')][switch]$Zip,
  [Parameter(ParameterSetName='Prepare')][switch]$Force,
  [Parameter(Mandatory,ParameterSetName='Upload')][switch]$Upload,
  [Parameter(Mandatory,ParameterSetName='Upload')][ValidateNotNullOrEmpty()][string]$PreparedReport,
  [Parameter(Mandatory,ParameterSetName='Upload')][ValidateNotNullOrEmpty()][string]$TicketFile,
  [Parameter(ParameterSetName='Upload')][switch]$ConfirmUpload
)
if ($PWD.Provider.Name -ne 'FileSystem') { throw 'Run from a local FileSystem directory.' }
$root = Split-Path -Parent $PSScriptRoot
foreach ($version in 'current','current.old') {
  if (Test-Path -LiteralPath "$root\$version" -ErrorAction Stop) {
    $root = Join-Path $root $version
    if (-not (Test-Path -LiteralPath "$root\engine\forward.ps1" -PathType Leaf)) {
      [Console]::Error.WriteLine("Missing $root\engine\forward.ps1. Run Updater.exe -Recovery -Repair.")
      exit 1
    }
    break
  }
}
$list = @()
foreach ($name in 'Prepare','Issue','Log','Profile','BetterBench','OutputDirectory','KeepPromptText','Zip',
                  'Force','Upload','PreparedReport','TicketFile','ConfirmUpload','Verbose') {
  if (-not $PSBoundParameters.ContainsKey($name)) { continue }
  $value = $PSBoundParameters[$name]
  if ($value -is [switch]) {
    if ($value) { $list += "-$name" }
  } else {
    $list += @("-$name", "$value")
  }
}

# Keep the PowerShell pipeline JSON-only. Show the review prompt immediately.
$message = ''
& "$root\engine\forward.ps1" support @list | ForEach-Object {
  if ($_.StartsWith('{')) { Write-Output $_ }
  elseif ($_.StartsWith('WARNING: ')) { Write-Warning $_.Substring(9) }
  elseif ($_.StartsWith('VERBOSE: ')) { Write-Verbose $_.Substring(9) }
  elseif ($_.StartsWith('INFO: ')) { Write-Host $_.Substring(6) }
  else { $message += $_ }
}
if ($LASTEXITCODE -ne 0) {
  if ($message.StartsWith("Private upload isn't available yet")) {
    [Console]::Error.WriteLine($message)
    exit 1
  }
  if ($message) { throw $message }
  throw 'Could not run Brilliance support reporting.'
}
exit 0
