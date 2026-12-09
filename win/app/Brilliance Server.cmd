@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" goto serve
if [%1]==[] goto help

:serve
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" %*
exit /b %errorlevel%

:help
echo Brilliance Server runs the production API for local AI models.
echo.
echo From a terminal opened in this folder, run:
echo   PowerShell:     ^& ".\Brilliance Server.cmd" ^<profile^> [switches]
echo   Command Prompt: "Brilliance Server.cmd" ^<profile^> [switches]
echo.
echo Recommended profiles:
set "BRILLIANCE_SERVER_HELP_ROOT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$root = $env:BRILLIANCE_SERVER_HELP_ROOT; $active = $root;" ^
  "foreach ($name in 'current', 'current.old') {" ^
  "  $candidate = Join-Path $root $name;" ^
  "  if (Test-Path -LiteralPath (Join-Path $candidate 'serve.ps1') -PathType Leaf) { $active = $candidate; break }" ^
  "}; $catalog = Join-Path $active 'libexec\brilliance\recommended.json';" ^
  "if (Test-Path -LiteralPath $catalog -PathType Leaf) {" ^
  "  $data = Get-Content -LiteralPath $catalog -Raw -Encoding UTF8 | ConvertFrom-Json;" ^
  "  $profiles = @($data.first_test.profile) + @($data.recommended | ForEach-Object { $_.profile });" ^
  "  $profiles | Where-Object { $_ } | Select-Object -Unique | ForEach-Object { Write-Host ('  ' + $_) }" ^
  "} else { Write-Host ('  See ' + (Join-Path $active 'profiles')) }"
echo.
echo Read README.txt and docs\PREVIEW.md for setup and API examples.
echo For the desktop sandbox, double-click Brilliance Desktop.exe.
echo.
pause
exit /b 0
