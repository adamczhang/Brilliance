Welcome to Brilliance Desktop

Standalone Desktop needs a local Brilliance 3 Server or Full installation
to run models. Desktop includes Python and the µPi 0.5.15 chat client.
For a first installation with an engine and BetterBench speed tests, choose Full.

The Full and Server packages include GPU acceleration for RDNA 4.
Radeon RX 7000 users need a separate experimental RDNA 3 source build.
Standalone Desktop does not provide that GPU backend.
https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows

Connect your engine

1. On Windows 11 x64, extract Desktop into its own short, empty, writable
   folder without ! or %. Open Brilliance Desktop.exe. If WebView2 is missing,
   follow the setup steps in docs\DASHBOARD.md.
2. Open Settings and find Local Brilliance engine. Enter the full path
   to the trusted Full or Server folder containing Brilliance Server.cmd.
   Choose the top folder even if it contains a current subfolder.
3. Choose Select installation. Quit Desktop completely and reopen it.
   If the engine is unavailable, check that you selected a compatible,
   fully extracted installation with its own engine\manage.py and Python.

Your first chat

1. In Models, open Verified models and search for MiniCPM5. Choose
   MiniCPM5 2B IQ8R, a text model for one card. For an existing file,
   use Installed or Open .rad… instead. Desktop uses the file in place.
   Check or select minicpm5-2b-1card under Preset.
2. Under GPUs, pick one card by PCI bus. Automatic selection uses saved
   choices or the first discrete GPU.
3. Choose Load if available. Otherwise choose Review download… and check
   the source, folder and free space. Choose Browse for an external folder.
   Choose Download and load for the 3.04 GiB file, or Load without
   downloading if already present.
4. When the server shows Ready, open Chat, type “What makes the sky blue?”
   and press Enter. Copy replies before switching or quitting. Chat stays
   in memory with no save prompt.
5. Select another local model and choose Switch, or choose Stop in the
   server bar to free the card. Stop before downloading a different model.

Keep Desktop's user folder when moving the app. It holds settings and may
contain downloaded models. Standalone Desktop has no updater. Manage the
engine from its own installation. For speed tests, open Desktop in Full.

Offline guides

  docs\DASHBOARD.md        Chat, Agent, local files and WebView2 setup
  docs\SERVER.md           API requests, clients, LAN and Windows services
  docs\SUPPORT.md          Models, supported cards and memory planning
  docs\PERFORMANCE.md      Speed measurements and tuning
  docs\TROUBLESHOOTING.md  Startup problems, updates and recovery
  docs\REFERENCE.md        Advanced settings and command options
