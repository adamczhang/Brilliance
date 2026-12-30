@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "active=%~dp0"
rem Only an interrupted switch without current may use current.old.
if exist "%~dp0current.old\" set "active=%~dp0current.old\"
if exist "%~dp0current\" set "active=%~dp0current\"
if not exist "%active%engine\manage.py" goto legacy
if not exist "%active%runtime\python\python.exe" goto broken
if [%1]==[] goto help
"%active%runtime\python\python.exe" -I -B "%active%engine\manage.py" serve %*
exit /b %errorlevel%

:help
"%active%runtime\python\python.exe" -I -B "%active%engine\manage.py" help
if errorlevel 1 exit /b %errorlevel%
pause
exit /b 0

:legacy
rem Only a rollback to a package predating the Python manager uses this path.
if not exist "%active%serve.ps1" goto broken
if exist "%active%engine\forward.ps1" goto broken
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%active%serve.ps1" %*
exit /b %errorlevel%

:broken
echo Brilliance needs its bundled Python. Run Updater.exe -Recovery -Repair. 1>&2
exit /b 1
