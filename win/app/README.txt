Welcome to Brilliance Full

This is the Full edition of Brilliance 3. Chat in Desktop with the bundled
µPi client or run Server with its Fleet web dashboard. See Tools below
for speed tests, model conversion and troubleshooting.

Radeon RX 7000 (RDNA 3)

GPU acceleration in this ZIP requires RDNA 4. For experimental single-card
RDNA 3 support, download the source and build it in a separate folder.
https://github.com/adamczhang/Brilliance/blob/v2026.12.31/README.md#rdna-3-on-windows
For automation, read docs\AGENT-INSTRUCTIONS.md before downloading a model.

Get started

Use Windows 11 x64 and an AMD Radeon driver. Check your card in
docs\SUPPORT.md. Extract the entire ZIP into a new, empty, writable folder
such as C:\Brilliance. The launchers go directly in that folder. Spaces
are fine. Avoid ! and %. Keep the full path within 146 characters,
including room for \versions\<version> when the updater installs a version.

Your first chat

1. Double-click Brilliance Desktop.exe. In Models, open Verified models.
   Search for MiniCPM5 and choose MiniCPM5 2B IQ8R. Check that Load profile
   shows minicpm5-2b-1card.
   For an existing file, use Installed or Open .rad… instead. Desktop
   uses it in place. Check or select minicpm5-2b-1card under Preset.
2. Under GPUs, pick one card by PCI bus. Automatic selection uses saved
   choices or the first discrete GPU. To connect an app, see below first.
3. Choose Load if available. Otherwise choose Review download… and check
   the source, folder and free space. Use Browse for an external folder
   or type a path and choose Check folder. Choose Download and load for
   the 3.04 GiB file, or Load without downloading if already present.
4. Wait for Ready, open Chat and ask “What makes the sky blue?” Press
   Enter to send. Copy replies before switching or quitting. Chats stay
   in memory with no save prompt.
5. Select another local model and choose Switch, or choose Stop in the
   server bar to free the card. Stop before downloading a different model
   or choosing Run speed test in BetterBench.

Connect an app

Desktop generates a private chat key by default. Before loading, open
Advanced and choose Enable local API. Enter a reference to your own key,
such as env:RADIANCE_API_KEY for a variable available to Desktop. Reload
to apply changes. Copy the URL and model ID from Details. Give only a
trusted client the actual key. See docs\DASHBOARD.md for examples.

To serve independently, stop the Desktop model. Double-click
Brilliance Server.cmd to list profiles. For a shared download folder and other
defaults, run this command in PowerShell in this folder.

  & ".\Brilliance Server.cmd" -Setup

Keep using the launchers in this folder after updates. Back up user and
any external models before changing installations. Desktop normally saves
downloads in user\models. Deleting this folder deletes those models.
Server uses a separate cache by default. To reuse an existing file, use
Model file → Copy path in Desktop and pass that path to Server with -Model.

Tools

Open PowerShell in the extracted folder, or in current after an update.
Replace the example paths with your own.

  Check your GPU and memory
    .\bin\radiance.exe --machine-report
    For an RX 9060 or RX 9070 functional test, see docs\VALIDATE-RDNA4.md.

  Inspect a model without loading its weights
    .\bin\rad-info.exe "C:\Models\model.rad"

  Convert a checkpoint on the CPU or export a fine-tune
    .\bin\rad-convert.exe --help
    .\bin\rad-export.cmd --list-recipes
    See docs\REFERENCE.md for options and a dry run.

  Run BetterBench
    In Full's Desktop, select an installed chat model and stop any running
    model. Choose BetterBench → Run speed test.

  Create a local support report
    .\runtime\python\python.exe -I -B engine\manage.py support -Prepare `
        -Log C:\Reports\server.log -OutputDirectory C:\Reports\review
    Use a fresh output folder. Review the files before sharing anything.

  Troubleshoot a stalled server
    See “Stalls and crashes” in docs\TROUBLESHOOTING.md to save stacks
    with bin\brl-stacks.exe while the server is running. Never force it
    to exit. In Full, see tools\STACKS.md to resolve function names.

Offline guides

  docs\DASHBOARD.md        Chat, Agent, local files, WebView2 and BetterBench
  docs\SERVER.md           API requests, clients, LAN and Windows services
  docs\SUPPORT.md          Models, supported cards and memory planning
  docs\PERFORMANCE.md      Speed measurements and tuning
  docs\TROUBLESHOOTING.md  Startup problems, updates and recovery
  docs\REFERENCE.md        Advanced settings and command options
