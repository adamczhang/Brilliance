# Share a Brilliance support report

Run these commands from the extracted Brilliance package in Windows PowerShell
5.1 or PowerShell 7. From a source checkout, first change into `win`. The helper
reads only the diagnostic files you name. Preparation runs locally and leaves
those files unchanged.

## Find the files

- **Server log.** Use the path given to `serve.ps1 -Log` or shown by the
  launcher's startup message. With `-Background` and no `-Log`, look for
  `radiance-<profile>.log` in the configured log directory or the launch
  directory. A process-per-card launch can have additional `.rank<n>.log`
  files beside it. With a foreground launch from an interactive PowerShell,
  start a transcript before launching if you need a log for the next run.
  Include startup and the lines around the failure.
- **Effective profile.** Use the YAML named after `--config` in the startup log
  or in the launcher's `radiance reads …` message. If you selected by profile
  name, check `user\profiles` for a local copy before using the packaged
  `profiles` copy. If the launcher names a derived or installed profile, take
  that YAML. In the issue, include the original launch command and relevant
  overrides such as `-Bus`, `-Model`, `-Draft`, `-Sidecar` and `-Env`, with
  anything private removed. Environment and command-line overrides can apply
  over the YAML.
- **BetterBench.** Take the run's `results.json` from the path printed on its
  `output:` line. By default it is under `$BETTERBENCH_HOME\runs`, or under
  `$HOME\.betterbench\runs` if the variable is unset. If you used `--out`, take
  that run's file and give a copy the name `results.json` if needed.

To see what the launcher resolves now, repeat the original selection and
overrides with `serve.ps1 -Check`. It validates the YAML and reports the
resolved listener and key policy, model paths and tensor parallelism, kernels,
speculation and companion files where configured, plus the machine report on
GPU launches. Keep the actual startup log for the settings and card ranks
of the run that failed. To include a check transcript in the report, save it
as UTF-8 and pass it via `-Log`, or append it to a separate copy of your launch
log. Use the same local model files and leave `-Fetch` off.

```powershell
.\serve.ps1 qwen4-35b-1card-df2 -Bus 3 -Check *>&1 |
    Out-File -FilePath .\serve-check.txt -Encoding utf8
```

## Prepare and attach on GitHub

For a crash like a one-card Qwen4 35B IQ4R-V4 and DFlash2 failure, prepare the
startup log and the effective profile:

```powershell
.\tools\support-report.ps1 -Prepare -Issue 14 `
    -Log .\crash.log -Profile .\profiles\qwen4-35b-1card-df2.yaml `
    -OutputDirectory .\support-14 -Zip
```

For a BetterBench issue you have yet to file, prepare its run and effective
profile:

```powershell
.\tools\support-report.ps1 -Prepare -BetterBench .\runs\my-run\results.json `
    -Profile .\profiles\qwen4-35b-1card-df2.yaml -OutputDirectory .\support-bench
```

Supply any subset of one UTF-8 log (`.log` or `.txt`, up to 15 MiB), one UTF-8
YAML profile (`.yaml` or `.yml`, up to 256 KiB), and one BetterBench schema 2
`results.json` (up to 4 MiB). Use local paths. Choose a new output directory for
each report. `-Force` explicitly replaces a previous report after a warning.

Open the output directory and review the redacted copies and `manifest.json`.
The manifest lists size, SHA-256 and redaction counts for each prepared file
and gives a local machine summary, with unknowns marked explicitly. To omit a
file, leave it out of the attachment. To remove additional text, edit a
separate copy or prepare a fresh report from the edited files so the manifest
hashes still match. If you use the ZIP, review its contents and recreate it
from the revised files after any edits.

For a new issue, open the bug form and drag the reviewed redacted files and
manifest, or the reviewed ZIP, into a text field. For an existing issue, drag
them into a new comment and submit it on that issue. GitHub accepts `.log`,
`.txt`, `.yaml`, `.json` and `.zip` attachments up to 25 MB per file. The
helper preserves a `.yml` basename, so put that file in a ZIP or use a `.yaml`
copy when attaching individually. If you can share only a short excerpt, paste
it into a code block with the exact error, model and settings. [Open the Brilliance bug form](https://github.com/adamczhang/Brilliance/issues/new?template=bug_report.yml)

Attach the redacted copies and manifest, or the ZIP. Keep the helper's
`report.json` in the local folder.

Private upload is coming later and is unavailable in 0.4.2.

## Privacy review

The filter masks recognized authorization headers, API keys and tokens,
passwords, private named settings, IP addresses and the user-name segment in
Windows paths. It keeps diagnostic path suffixes, model and profile names,
and SHA-256 hashes. By default it also removes the last-user excerpt from the
Brilliance DEBUG request line and the HTTP response-body snippet from
BetterBench error fields. It retains the HTTP status. If you explicitly want
to share those excerpts, prepare with `-KeepPromptText` and review the result.
The manifest records this choice.

Read every file before sharing. Free-form notes, exception messages, custom
fields, filenames and remaining path segments can still contain private
details. Review the hardware and launch summary too. GitHub issues and their
attachments are public. An agent preparing a report should ask you to review
the exact files before sharing them publicly.
