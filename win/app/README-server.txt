Welcome to Brilliance Server

This is the Server edition of Brilliance 3. It includes the API and Fleet
web dashboard. Standalone Desktop can use this installation as its engine.
Full includes its own Desktop with BetterBench and adds model inspection,
conversion and stack symbol resolution.

Radeon RX 7000 (RDNA 3)

GPU acceleration in this ZIP requires RDNA 4. For experimental single-card
RDNA 3 support, download the source and build it in a separate folder.
https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows
For automation, read docs\AGENT-INSTRUCTIONS.md before downloading a model.

Get started

Use Windows 11 x64 and an AMD Radeon driver for GPU serving. Check your card
in docs\SUPPORT.md. Extract the entire ZIP into a new, empty, writable
folder such as C:\Brilliance. The launchers go directly in that folder.
Spaces are fine. Avoid ! and %. Keep the full path within 146 characters,
including room for \versions\<version> when the updater installs a version.

Serve your first model

Open the folder containing Brilliance Server.cmd in File Explorer. Type
powershell in the address bar and press Enter. Use this launcher after
updates too. Existing scripts can keep calling the adjacent serve.ps1.

With several GPUs, open Device Manager → Display adapters. Double-click
your card and read Location on the General tab. For PCI bus 3, add -Bus 3
to both commands below. Use the decimal bus number for one card.

Already have the file? Replace -Fetch in both commands with
-Model "C:\My Models\minicpm5-2b-iq8r.rad" using your own path.
Desktop normally downloads to user\models inside its installation.
Server uses %LOCALAPPDATA%\radiance\hf by default, or
%XDG_CACHE_HOME%\radiance\hf if set. To save a model folder and other
defaults, run & ".\Brilliance Server.cmd" -Setup in PowerShell.

1. Preview the 3.04 GiB MiniCPM5-2B download and launch settings.
   The preview with -Fetch can contact Hugging Face.

   & ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch -WhatIf

2. Check the file, destination, card and local address. Remove -WhatIf
   to start. Repeat the download command to resume an interrupted transfer.

   & ".\Brilliance Server.cmd" minicpm5-2b-1card -Fetch

3. If prompted, press Enter for defaults. Wait for the listening address
   and leave the window open. In a second PowerShell window, check for ok.

   Invoke-RestMethod http://127.0.0.1:8000/health

4. Open http://127.0.0.1:8000/ for Fleet. Try the model's Engine Sandbox
   or use http://127.0.0.1:8000/v1 and model ID minicpm5-2b in an
   OpenAI-compatible client. Try asking “What makes the sky blue?”
   With fresh settings, health checks, model listings and chat work on
   this PC without a key. If the client requires text, enter none.
   Fleet Start, Stop and POST /admin/reload require an API or operator
   key even here. Share API keys only with trusted administrators.

5. Press Ctrl+C once in the server window. Wait for requests to finish
   and the server to exit before starting a different profile.

Offline guides

  docs\SERVER.md           Chat requests, clients, LAN and Windows services
  docs\SUPPORT.md          Models, supported cards and memory planning
  docs\PERFORMANCE.md      Speed measurements and tuning
  docs\TROUBLESHOOTING.md  Startup, stall capture, support reports and recovery
  docs\REFERENCE.md        Advanced settings and command options
