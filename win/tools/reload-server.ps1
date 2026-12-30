#Requires -Version 5.1
<#
.SYNOPSIS
  Brilliance: ask a running radiance to re-read its YAML file -- what `kill -HUP <pid>` does on Linux.
.DESCRIPTION
  Windows has no SIGHUP. radiance watches a named event of its own (os::on_reload,
  win/os/os_win32.cpp), Global\Brilliance-Reload-<pid> when it could create one (a service) or
  Local\Brilliance-Reload-<pid> (a console server); setting it makes the fleet reload the file, as
  POST /admin/reload does over HTTP. Changed models reload, removed ones unload, new ones are added;
  what the server refuses (server: and cards: changes need a restart) is said in its log.

  A server with one process per card: give the id serve.ps1 gave, the first process's. It passes the
  reload to rank 0, which holds the models, within about a second.

  The file reread is the one radiance was started on, its --config, which this prints first: the
  profile itself for a server serve.ps1 started, %ProgramData%\Brilliance\<Name>\<Name>.yaml for a
  service. serve.ps1's -Listen, -Port and -ApiKey (BRILLIANCE_SERVER_*) apply again over it. A
  server started by an older serve.ps1 runs on a temporary copy of its profile, which an edit to the
  profile does not reach; this says so, and a restart with the current serve.ps1 is the remedy.
.EXAMPLE
  powershell -File win\tools\reload-server.ps1 -ProcessId 1234
.NOTES
  Exit status: 0 the event was set; 2 no such event (not radiance, or a process that takes no reload),
  and the last line names POST /admin/reload.
  A service's Global\ event is opened, and its command line read, from an elevated shell.
#>
param([Parameter(Mandatory)][int]$ProcessId)
$list = @('-ProcessId', "$ProcessId")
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
& "$root/engine/forward.ps1" reload @list
exit $LASTEXITCODE
