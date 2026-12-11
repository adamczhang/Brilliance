Brilliance runs local AI models on Windows with AMD Radeon GPUs.

One package for Radeon AI PRO R9700 and RX 9070 series cards (gfx1201) and, as a preview, RX 9060 series
cards (gfx1200), which the maintainers have not tested and which fit small models only (16 GB or less).
RX 9060 owners: docs\VALIDATE-GFX1200.md is a ten-minute check whose report you can file as a GitHub issue.

Double-click Brilliance Desktop.exe for the desktop sandbox. Load a model, chat with Goose agents, run benchmarks and monitor your system.
For the production API server, open Command Prompt here and run ".\Brilliance Server.cmd" <profile>.
In PowerShell, run & ".\Brilliance Server.cmd" <profile>. Double-click Brilliance Server.cmd for recommended profiles.
Connect Open WebUI, OpenCode or your own client on this PC or the LAN. For PowerShell scripts, setup and updates, use serve.ps1.

Read docs\PREVIEW.md for the quick start and docs\DASHBOARD.md for the desktop guide.
For local coding agents, read docs\AGENT-INSTRUCTIONS.md. For API commands, read docs\SERVER.md.
Extract to a writable folder whose full path is at most 146 characters. Leave room for \versions\<version> when updating.
Requires Windows 11 x64 and the AMD Radeon driver. Tested with Adrenalin 26.11.2 (32.0.32029.2010).
