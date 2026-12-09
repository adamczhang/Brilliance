# Operate Brilliance with a local agent

Use the install path in the prompt. Read the user's task and any local operating instructions before starting a model. [Server command sheet](SERVER.md)

## Find the active package

- The install root holds `Brilliance Desktop.exe`, `Brilliance Server.cmd` and `serve.ps1`. A fresh ZIP has `bin`, `profiles`, `tools`, `libexec/brilliance` and `docs/` beside them. After an update, `current` points to the active package inside `versions`. Keep using the root launchers.
- Settings are in `user/settings.json`, custom profiles in `user/profiles/` and desktop state and companion logs in `user/dashboard/`. Resolve the model store from `-Setup -Show` and any user-supplied path. Keep model weights in their existing store.

## Choose a model and cards

1. Read `libexec/brilliance/recommended.json` in the active package. Match the profile's model and card count to the user's task and available AMD cards. Consult the memory and capability rows in [SUPPORT.md](SUPPORT.md#at-a-glance). Specify the intended PCI buses with `-Bus`, for example `-Bus 3` or `-Bus 3,9`. Use only cards available for this task.
2. Use `-Check` to validate the profile and `-WhatIf` to see the plan before launch. Review which model, card, listener and key policy will be used. Choose a free port and keep the listener local unless the user requests LAN access.
3. Check whether the model is already present. If it is missing, ask the user before any download and name the exact file, source repository and download size. Check the profile's fetch marker and the catalog first. After approval, use `-Fetch` with the selected profile. Fetching can start the server after verification.

## Start, verify and stop

From the install root, a PowerShell foreground start looks like this. Substitute the selected
profile, PCI bus and port. In Command Prompt use `"Brilliance Server.cmd" <profile>`.

```powershell
& ".\Brilliance Server.cmd" minicpm5-2b-1card -Bus 3 -Port 8000
```

Use `serve.ps1` directly for PowerShell automation, setup, updates and background runs.
For a background run, retain the returned process ID and the log path.

```powershell
$server = .\serve.ps1 minicpm5-2b-1card -Bus 3 -Port 8000 -Background -Log .\radiance-local.log
```

Wait for the listener to be ready. From a second shell, check `/health` and
`/v1/models`. Send one small request that the selected model supports to confirm it
answers. Use the address, port and API key policy printed at startup. [Request example](SERVER.md#check-a-request)

Keep the foreground console open and use Ctrl-C or Ctrl-Break to stop it. For a background
server, run `.\tools\stop-server.ps1 -ProcessId $server` to send Ctrl-Break. Send one signal,
wait for the drain and confirm that the process exits. Never force-kill a server. If it
stalls, preserve the log and ask the user before taking further action.

## Logs and support

The foreground console contains the engine log. A background start writes
`radiance-<profile>.log` unless `-Log` specifies another path. Review errors, the listener
and the stop result there. The desktop companion writes `user/dashboard/companion.log`.
Use `.\tools\support-report.ps1 -Prepare -Log .\radiance-local.log` to prepare a local, redacted bundle, then review it
before sharing. [Support report guide](SUPPORT-UPLOADS.md)

Only edit the user's own settings, profiles or files when the task calls for it. Leave shipped
profiles, executables, runtimes, manifests, version directories, junctions and model weights alone.
Keep API keys and other credentials out of prompts, logs and reports. Ask before changing driver,
firewall or tuning settings, exposing a listener on the network, or uploading a support bundle.
