# Brilliance as a Windows service (preview)

`serve.ps1 -Install` runs the server as a Windows service under LocalSystem. It is a **preview** in
Brilliance 0.4.1: the parts below that need an elevated install have not been run on a release.

| Checked by host tests | Not yet verified on an installed service |
|---|---|
| Install and uninstall dry runs: the YAML copy, environment, key handling, recovery settings | Install by the Service Control Manager (SCM) |
| Log rotation, simulated service controls and exit codes | Permissions on the installed key file |
| `radiance --service` in a console with no model: health, API key, stop through the service path and Ctrl-Break | Graceful stop and detachment under SCM; boot and shutdown |
| | Reinstall, and the one-restart recovery |

- **A GPU stall does not restart the service.** It shows in the log and in `/health`, but the
  process stays up, so SCM's recovery never starts. Someone has to act.
- The no-card recovery drill cannot run yet: the launcher's no-card guard refuses the install first.
- [Known issues](SUPPORT.md#known-issues) tracks these.

**For a first trial:**

1. From an elevated shell, unpack the package into a folder only administrators can change, such as
   `C:\Program Files\Brilliance`, and use full model paths. `-Install` refuses any other folder.
2. Review `.\serve.ps1 <profile> -Install -WhatIf`. It needs no elevation.
3. Install from an elevated PowerShell. Add `-Manual -NoRestart` to control every start yourself.
4. Before relying on it, check the log, `/health` and a test request, and with a key, the key
   file's permissions.

Workloads that depend on a proven start and stop should use the console launcher instead.

## Expected service behavior

SCM starts

    radiance.exe --service NAME --config FILE [--log FILE] [--env-from-file VAR=FILE]...
                 [--stop-timeout SECONDS]

That is radiance's own `main` with `--config FILE`: the same engine, the same YAML, the same fleet.
The service adds only what a service needs and a console already has:

| | |
|---|---|
| **Log** | stdout and stderr go to `--log FILE`, else `<config folder>\<config name>.log`. At each start the service tries to keep the previous log as `.log.1`; if that rename fails, it goes on without saying so. The service's own lines start `service:` with a time stamp. |
| **Secrets** | `--env-from-file VAR=FILE` sets the environment variable `VAR` to the one line in `FILE` before the engine reads its YAML. A YAML that says `api-key-env: VAR` (radiance's own key), or `BRILLIANCE_SERVER_API_KEY=env:VAR` in the service's environment (what `serve.ps1 -Install -ApiKey env:VAR` sets), then finds the key, and the key is on no command line and in no registry value. The log says that VAR was set, never the value. |
| **Working directory** | the config's folder. The SCM starts services in System32. |
| **Status** | `START_PENDING`, then `RUNNING` just before the engine starts, so `RUNNING` does not mean a model is ready. The model then loads (seconds to minutes). With a one-model profile, wait until `/health` answers and a test request gets an answer. |

**A stop asks the engine to drain.** `STOP` (`Stop-Service`, `sc.exe stop`), `PRESHUTDOWN`
(Windows shutting down) and `SHUTDOWN` all reach the engine as SIGTERM, which is what
Ctrl-Break does in a console.
The fleet stops admitting work, lets running requests finish for up to `scheduler.drain-timeout`
(30 s by default) and then ends them, releases the cards, and exits 0. A stop that arrives while a
model is loading waits for that load to finish first. A stop that arrives before the engine has
registered its handler (while it reads its configuration or probes the cards) is kept, and the
engine takes it as soon as it registers, before it loads anything.

While it drains, the service reports `STOP_PENDING` with a new checkpoint every 2 s (wait hint
10 s), so the SCM sees progress.

**Nothing ends the process by force.** Killing a process with work on a GPU has taken the display
driver down. If the drain has not finished after `--stop-timeout` (180 s by
default), the log says so, with the process id, and the checkpoint stops moving. The service stays
`STOP_PENDING` until the engine returns. Do not `taskkill /f` it. Run `brl-stacks <pid>` (in `bin\`)
to see where it waits, and decide from there.

**A hang is not ended either.** Upstream's guide describes Linux, where a device that stops making
progress turns `/health` to `"stuck"` and `scheduler.stuck-exit` ends the process, so a supervisor
restarts it. On Windows neither ends the process: the stall watch logs a stall and, after 60 s of a
blocked wait, `/health` answers 503 with `"status": "stuck"`, but `scheduler.stuck-exit` is never
acted on. The process stays up, the service stays `RUNNING`, and the recovery below never fires for
a hang. A person has to act (`SUPPORT.md`, "Hang detection").

**Exit status.** `sc.exe query NAME` shows `WIN32_EXIT_CODE` and `SERVICE_EXIT_CODE`:

| | Meaning |
|---|---|
| `0` | the engine returned normally, or returned an error after a stop was asked for (the log has the engine's status). A process that ends abruptly, such as the `fatal()` exit below, reports nothing here |
| `1066` / `1` | the engine failed without being asked to stop (no card, no model started, ...) |
| `1066` / `2` | the command line or the YAML was refused |
| `1066` / `3` | the log file could not be opened |
| `1066` / `4` | an `--env-from-file` file could not be read, was empty or had several lines |

A device error that stops a serving model's engine ends the process through upstream's `fatal()`: a
`radiance: fatal:` line in the log, then `_exit(70)`, with no stop reported to the Service Control
Manager. That covers a two-card host-mailbox fault the engine cannot recover (`SUPPORT.md`, known
issue 1) and any other device error (`RAD_E_DEVICE`) the step loop stops on; other stops (out of memory, an unload or a swap) do not
exit. The manager should then see the process end unexpectedly, which the recovery below counts
as a failure. Unverified: no such fault has been run under the service, so the codes `sc.exe query`
shows for it are not recorded.

**Recovery policy.** The installer configures SCM to restart the service 2 minutes after the first
failure and take no further action until 24 hours have passed without a failure. `-NoRestart`
configures no restart action. The policy is intended to apply to a crash or an unrequested
nonzero exit. A completed stop reports success. A stall that leaves the process running never
triggers recovery. The installed one-restart behavior remains unverified.

**Run from a console**, the same command line runs there as the service would. It prints
`not started by the Service Control Manager` and the log's path, writes its output to the log,
and stops on Ctrl-C or Ctrl-Break (`tools\stop-server.ps1 -ProcessId N`). Setting the event
`Local\brilliance-service-stop-<pid>` takes the service's own STOP path. In a console the status
the SCM would have been told goes to the log as `(console) status ...` lines. The host test
exercises this console path.

## Installing: `serve.ps1 -Install`

These are the intended settings and permissions. Review the dry run first and verify the
settings and ACLs on any service you install.

    .\win\serve.ps1 <profile> [-Bus N | -Device N] [-Listen ADDR] [-Port N] [-ApiKey off|env:NAME]
                    -Install [-Name NAME] [-Manual] [-NoRestart] [-StopTimeoutS S] [-Log FILE] [-Exe PATH] [-WhatIf]
    .\win\serve.ps1 <profile> -Uninstall [-Name NAME] [-WaitS S] [-WhatIf]

(In the package it is `.\serve.ps1`, beside `bin\`.)

- The service is named `Brilliance-<profile>` unless `-Name` says otherwise. It runs as LocalSystem,
  in its own process, with a delayed automatic start (about 2 minutes after boot). `-Manual` starts
  it only on demand.
- The YAML is a copy of the profile as it is, at `%ProgramData%\Brilliance\<Name>\<Name>.yaml`,
  and the log goes beside it. That folder is SYSTEM and Administrators full control, local users
  read. To change a model later, edit that copy and reload (`tools\reload-server.ps1 -ProcessId
  <pid>` from an elevated shell, or `POST /admin/reload`); the profile is not read again.
- `-Listen`, `-Port` and `-ApiKey` are not written into the YAML. They go into the service's
  environment as `BRILLIANCE_SERVER_HOST`, `BRILLIANCE_SERVER_PORT` and `BRILLIANCE_SERVER_API_KEY`
  (`off` or `env:NAME`), which radiance applies over the YAML's `server:` block at the start and at
  every reload. `-WhatIf` and `-Install` print the host, port and key radiance reads that way.
- `-ApiKey env:NAME` copies the value of `NAME` in the installing shell into
  `%ProgramData%\Brilliance\keys\<Name>.key`, readable by SYSTEM and Administrators only, and the
  service gets `--env-from-file NAME=<that file>` and `BRILLIANCE_SERVER_API_KEY=env:NAME`.
  `-ApiKey off` serves without a key. A profile with a literal `api-key:` is refused, with or without
  `-ApiKey`: its copy would hold the key, readable by every local user. A profile that already says `api-key-env: NAME`, installed with no
  `-ApiKey`, needs `NAME` twice: in the installing PowerShell, for the install's `--check`, and in
  the *system* environment, which is what the service (LocalSystem) reads when it starts. Use
  `-ApiKey env:NAME` instead to store the installing shell's value in the protected key file.
- The service's own environment (the registry value `Environment`) carries, in this order: the cards
  (`HIP_VISIBLE_DEVICES`, from `-Bus`, `-Device`, the shell's, or every discrete card with an
  integrated GPU hidden), `BRILLIANCE_HF_CACHE` from the installing shell, the profile's
  `# brilliance-env: NAME=VALUE` lines with any `-Env NAME=VALUE[,...]` given to `-Install` (`-Env`
  overrides the profile, and either overrides the shell's `BRILLIANCE_HF_CACHE`), then the
  `BRILLIANCE_SERVER_*` values above. Only `GPU_*`, `HIP_*`, `AMD_*`, `BRILLIANCE_*` and `RADIANCE_*`
  names are taken, not `HIP_VISIBLE_DEVICES` (use `-Bus`), not `BRILLIANCE_SERVER_*` (use `-Listen`,
  `-Port`, `-ApiKey`) and no name that looks like a secret; the value
  is readable by local users. A LocalSystem service has none of the user's variables. HIP indices
  are resolved at install, so after a card is added or moved, uninstall and install again; after a
  profile's environment changes, likewise.
- At shutdown the SCM waits up to 180 s (PRESHUTDOWN), or `-StopTimeoutS` if that is longer, for
  the drain.
- `-WhatIf` prints every step in order, exactly as it would run, and changes nothing. It needs no
  elevation. `-Install` and `-Uninstall` themselves need an elevated PowerShell.
- `-Uninstall` stops the service (the drain) and waits up to `-WaitS` (300 s) for it to stop. Only
  then does it delete the service and its key file. A service that is still stopping is reported and
  left alone: it is not deleted and not killed. The YAML and the logs stay.
- A service runs `radiance.exe` from where it was installed, as LocalSystem. Any account that can
  write to that folder can run code as SYSTEM. So `-Install` checks the permissions before it
  registers anything and again just before `sc.exe create`. Every file in the bin, libexec,
  share and plugin directories, the package folder and each folder up to the drive must belong to
  SYSTEM, Administrators or TrustedInstaller and be changeable by no other account, your own
  included. A junction is checked itself and then where it leads. A network or removable drive, or
  permissions that cannot be read, are refused too. The refusal names the first few paths.
  `serve.ps1` does not change these permissions; unpacking under `C:\Program Files` from an elevated
  shell gives the right ones. `-WhatIf` prints a warning and the steps.
- For a name that is registered already, `-Install` (or `-Install -WhatIf`) still refuses, and first
  warns when that service's own program or configuration folder fails the same check. `-Uninstall`
  makes no such check, so an unsafe service can always be removed. Model files and a `-Log` folder
  are not checked: keep both where only administrators can write.

## Moving a service to a new release

A service runs the `radiance.exe` it was installed from, and `-Install` refuses a name already
registered. So record the service's settings, uninstall it, and install it again from the new
folder. This follows the launcher's logic but has not been run on an installed service.

In an elevated PowerShell, from the new release's folder (unpacked beside the old one, never over it):

1. **Record what the service has.**

       Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
       $svc = 'Brilliance-qwen27-preview'      # the service's name
       $dir = "$env:ProgramData\Brilliance\$svc"
       sc.exe qc $svc         # BINARY_PATH_NAME (any --log, --env-from-file, --stop-timeout), START_TYPE
       sc.exe qfailure $svc   # a RESTART action, or none (installed with -NoRestart)
       (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$svc").Environment
       Copy-Item "$dir\$svc.yaml" "$dir\$svc.old.yaml"

   | What you see | The option to give |
   |---|---|
   | `START_TYPE` `DEMAND_START` | `-Manual` |
   | `--log FILE` | `-Log FILE` |
   | `--stop-timeout S` | `-StopTimeoutS S` |
   | `--env-from-file NAME=...` | `-ApiKey env:NAME` |
   | No failure action | `-NoRestart` |
   | `HIP_VISIBLE_DEVICES` in the environment | The same `-Bus` as before |
   | `BRILLIANCE_SERVER_HOST`, `_PORT`, `_API_KEY` | `-Listen`, `-Port`, `-ApiKey` |
   | Other names (besides `BRILLIANCE_HF_CACHE`) | `-Env NAME=VALUE` |

2. **Carry your edits over.** `-Install` copies the profile as it is. If you edited the service's
   copy after installing (a model path, a setting), make the same change in the new release's
   `profiles\<profile>.yaml`. Remove any `api-key:` line and use `-ApiKey env:NAME`.
3. **With a key, load it into this shell first.** `-Uninstall` deletes the key file, and `-Install`
   reads the key from the shell (`NAME` is the variable from `--env-from-file`):

       $env:NAME = ([IO.File]::ReadAllText("$env:ProgramData\Brilliance\keys\$svc.key")).Trim()

   `BRILLIANCE_HF_CACHE` also comes from the installing shell; set it if the old environment had it.
4. **Remove the old service** at a quiet moment: running requests end with the drain.

       .\serve.ps1 qwen27-preview -Uninstall -WhatIf
       .\serve.ps1 qwen27-preview -Uninstall

   Add `-Name` if it was installed with one. Services installed by 0.3.0-alpha.4 cut the profile
   name at its first dot (`Brilliance-ltx-2` for `ltx-2.5-1card`); give that name with `-Name`.
5. **Install from the new release**, with the options from step 1. Preview first:

       .\serve.ps1 qwen27-preview -Bus 3 -Install -WhatIf
       .\serve.ps1 qwen27-preview -Bus 3 -Install

   The `sc.exe create` line should name the new `bin\radiance.exe`.
6. **Start it and check it** (steps 3 and 4 of the qualification below), and that `/version`
   reports the new release. With a key, add `-Headers @{ Authorization = "Bearer $env:NAME" }`.

       Start-Service $svc
       (Invoke-RestMethod http://127.0.0.1:8000/version).brilliance.version

7. **Update a firewall rule that names the program:**

       Get-NetFirewallRule -DisplayName $svc | Set-NetFirewallApplicationFilter -Program "$PWD\bin\radiance.exe"

8. **Once it serves,** delete `$dir\$svc.old.yaml` and the old release's folder, and close this
   shell: it holds the key.

## Qualification, in an elevated PowerShell

The expected results, for anyone qualifying the service on their machine. These elevated steps and
the Windows restart have not been run on a release.

The service in these steps is `Brilliance-qwen27-preview`, the preview profile on the card on
PCI bus 3, loopback, no key. Adjust `-Bus`, `-Listen` and `-ApiKey` to the machine's policy; a
port opened to the network needs a firewall rule, which is the administrator's to add. Use a package
unpacked under `C:\Program Files`: `-Install` refuses a build in a source tree you can write to. Note
the GPU tuning in force when you record results.

0. **Open an elevated PowerShell** (Run as administrator) in the package's folder, where the script is
   `.\serve.ps1` rather than `.\win\serve.ps1`.

       $svc = 'Brilliance-qwen27-preview'
       $dir = "$env:ProgramData\Brilliance\$svc"

1. **Preview the install.** Read the steps: the folders, the YAML (check `model:`), the `sc.exe
   create` line, the recovery actions and the environment (`HIP_VISIBLE_DEVICES` should be the
   card on bus 3).

       .\win\serve.ps1 qwen27-preview -Bus 3 -Install -WhatIf

2. **Install.**

       .\win\serve.ps1 qwen27-preview -Bus 3 -Install

   Expect `radiance ... --check` to print the model line, then `sc.exe` `[SC] CreateService SUCCESS`,
   and the `qfailure` printout: `RESTART -- Delay = 120000 milliseconds` then `-- Delay = 0`. Check:

       sc.exe qc $svc                  # BINARY_PATH_NAME: radiance.exe --service ... --config ...yaml
                                       # START_TYPE: 2 AUTO_START (DELAYED); SERVICE_START_NAME: LocalSystem
       sc.exe qfailureflag $svc        # FAILURE_ACTIONS_ON_NONCRASH_FAILURES: TRUE
       Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$svc" | Select-Object PreshutdownTimeout, Environment
                                       # 180000; HIP_VISIBLE_DEVICES=<index>, BRILLIANCE_HF_CACHE=<the shell's>
       icacls "$env:ProgramData\Brilliance"   # SYSTEM and Administrators F, Users RX, nothing else

   With `-ApiKey env:NAME`, also: `icacls "$env:ProgramData\Brilliance\keys"` shows SYSTEM and
   Administrators only, `Select-String -Path "$dir\*.yaml" -Pattern api-key` shows no key, and the
   service's `Environment` holds `BRILLIANCE_SERVER_API_KEY=env:NAME`.

3. **Start it and watch the log.**

       Start-Service $svc; Get-Service $svc       # Running at once; the model loads in the background
       Get-Content "$dir\$svc.log" -Wait          # Ctrl-C ends the watching, not the service

   The log starts with `service: 'Brilliance-qwen27-preview' (pid N): ...radiance.exe --config ...`.
   The engine's own lines follow, through `server: listening on http://127.0.0.1:8000`.

4. **Check that it serves.**

       Invoke-RestMethod http://127.0.0.1:8000/health          # status ok, the model ready
       $body = '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Say hello in five words."}],"enable_thinking":false,"max_tokens":32}'
       $r = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
       $r.choices[0].message.content                            # a short greeting

   `"enable_thinking":false` matters here. Qwen3.8-27B thinks before it answers by default, and
   `max_tokens` counts the thinking too: without it, these 32 tokens can all go to reasoning, and the
   answer comes back empty with `finish_reason` `length`. With thinking on, give `max_tokens` room
   for the reasoning as well as the answer.

   With a key, add `-Headers @{ Authorization = "Bearer $env:NAME" }` to the chat request; the same
   request without it is refused with 401. `/health` answers with or without the key.

5. **Stop it under load, and check the drain.** In a second PowerShell window, start a long
   streamed request. The JSON goes in a file, because Windows PowerShell 5.1 strips the inner
   quotes from a JSON body typed on `curl.exe`'s command line (the server then answers 400):

       $f = "$env:TEMP\brl-stream.json"
       [IO.File]::WriteAllText($f, '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Tell a long story about a lighthouse."}],"enable_thinking":false,"max_tokens":2000,"stream":true}')
       curl.exe -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary "@$f"

   With a key, add `-H "Authorization: Bearer $env:NAME"` before `--data-binary`. While it streams,
   in the first window:

       $t = Get-Date; Stop-Service $svc; '{0:N1} s' -f ((Get-Date) - $t).TotalSeconds
       sc.exe query $svc                           # STOPPED, WIN32_EXIT_CODE 0, SERVICE_EXIT_CODE 0

   Expect the stream to end, either finished or cut off at `drain-timeout`, and the stop to take
   seconds, not minutes. The log ends with
   `service: STOP: draining ...`, `stopping: draining in-flight requests`, `service: stopped`.
   Also check that the display driver did not reset during the stop:

       Get-WinEvent -FilterHashtable @{ LogName = 'System'; Id = 4101; StartTime = $t } -ErrorAction SilentlyContinue
                                                   # nothing: no "display driver stopped responding"

6. **Restart it, three times.** Each start begins a new log and should keep the last one as
   `.log.1`. Each must serve again. Serving again does not by itself show that a stop leaked
   nothing: also note each card's free VRAM and the host's free memory before the first start and
   after each stop, and compare them.

       1..3 | ForEach-Object {
         Start-Service $svc
         do { Start-Sleep 5; try { $h = Invoke-RestMethod http://127.0.0.1:8000/health } catch { $h = $null } } until ($h -and $h.status -eq 'ok')
         $r = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
         "start $_ healthy, answered: $($r.choices[0].message.content)"; Stop-Service $svc; (Get-Service $svc).Status
       }
       Get-Item "$dir\$svc.log", "$dir\$svc.log.1"

   (A one-model profile opens its port only once the model has loaded, so the first `/health` that
   answers is a model that serves.)

7. **Boot and shutdown (optional, needs a restart of the machine).** Leave the service running and
   restart Windows. About 2 minutes after logging in, it should be `Running` and healthy again.
   The previous log (`$svc.log.1`) should end with `service: PRESHUTDOWN: draining ...` and
   `service: stopped`: the drain ran at shutdown.

8. **Recovery without a card (blocked).** When HIP enumeration succeeds, `-Device -1` leaves
   an empty device list. The launcher's no-card guard rejects the install before SCM registers
   the service. A replacement drill needs a CPU-only profile that passes the installer's
   preflight and then fails at service startup. One restart after about 2 minutes, followed by
   no further restart on the next failure, is the policy to verify.

9. **Uninstall, while it runs.**

       Start-Service $svc; Start-Sleep 60
       .\win\serve.ps1 qwen27-preview -Uninstall   # stops (the drain), waits, then deletes
       Get-Service $svc -ErrorAction SilentlyContinue   # nothing
       Get-ChildItem $dir                          # the YAML and the logs are still there

For each step you run, record the observed times, exit codes and last log lines.

## In the package

- **`serve.ps1`** is at the package root. Its `-Install` finds `bin\radiance.exe` beside it, so a
  package needs no `-Exe`, and the examples above read `.\serve.ps1`.
- **Nothing else is needed in `bin\`.** The service is `radiance.exe --service`, and
  `brl-stacks.exe`, which the overdue-drain message names, is there.
- **Not in the package:** the host tests (`win\tests\`, `service_win_test`); they run from a
  source build.
