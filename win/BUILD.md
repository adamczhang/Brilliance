# Build Brilliance on Windows

Run `python win/build.py` from the repository root with Python 3.10 or newer.
Use [setup.ps1](setup.ps1) for the pinned toolchain. For Desktop packaging,
see the [additional inputs](app/README.md).

**Every command previews by default.** The JSON lists jobs in dependency order,
their resource reservations and the remaining manual checks. `--plan` makes this
explicit. A preview does not compile, run tests, create a package or submit work.
Add `--submit --owner dev` to enqueue the jobs, replacing `dev` with your scheduler
owner name. Use `python win/build.py COMMAND --help` for options.

## Build and check a change

```powershell
python win/build.py host
python win/build.py hip --gpu-targets gfx1201
python win/build.py hip --gpu-targets both
python win/build.py provider engine
$stage = Join-Path 'artifacts' 'ktq-stage'
python win/build.py provider ktq --flavor hip --gpu-targets gfx1200 --stage-dir $stage
python win/build.py test --name harness_test --name engine_quiet_test
python win/build.py test
```

- `host` builds `build-win/host`. `hip` builds `build-win/hip` for both gfx1201
  and gfx1200 by default. Use either chip alone for development. HIP compilation
  needs a CPU slot and does not run device tests.
- `provider` defaults to host. It builds the named native component with its
  prerequisites. Optional staging requires a new or empty directory under this
  checkout's `artifacts`. Staging leaves installations and ZIPs untouched.
- `--keep-going` collects additional build errors. `--reconfigure` clears the
  CMake cache before configuring. It leaves existing objects in place.
- Local `test` needs a current host build. Repeat `--name` for exact CTest names.
  Schedule `oot_plugins` by itself when targeting it. Omit all names to run the
  full host suite. The job uses all logical processors and refuses missing test
  names. It appends Git's `usr\bin` to `PATH` so plugin builds find the MSVC
  linker before Git's `link.exe`. Read the log for failures and skips.

## Find affected targets and checks

```powershell
python win/build.py affected
python win/build.py affected --base main
python win/build.py affected --path README.md --path win/BUILD.md
python win/build.py affected --flavor hip --base main
python win/build.py affected --release
```

By default the [selector](tools/affected.py) compares the working tree to HEAD,
including staged and untracked changes. Choose a base commit or supply a list of
paths to simulate edits. An explicit list replaces change detection. Use a quiet,
current build tree for native analysis. The selector inspects Ninja dependencies,
link targets and CTest commands. Missing or ambiguous evidence requires full
validation. Check `selection.reasons` and `manual` in the JSON.

For host development, `affected --submit` queues the selected build and then the
selected checks with a dependency on the build. A checks-only change uses the
existing local host tree. An empty selection queues nothing. A full fallback
queues the default build and lists `host-suite` for a separate explicit `test`
submission. Complete all listed follow-ups, including Desktop, plugin and device
checks where applicable. HIP selection and `--release` are preview-only.
Targeted results never replace mandatory full validation or release gates.

## Submit and follow jobs

Submission uses `redsched.py` in the `Red-scheduler` directory beside the main
checkout. Nested project worktrees share that scheduler. Without it, the CLI
still previews and refuses to start jobs. Local submissions use one class C slot,
the appropriate tree lease, all logical processors and a host RAM reservation.
The scheduler enforces the 6 GiB host floor and controls admission and CPU caps.
Keep the checkout and inputs fixed until the last dependent job finishes.

```powershell
$build = python win/build.py host --submit --owner dev | ConvertFrom-Json
if ($LASTEXITCODE -eq 0 -and $build.jobs[0].id) {
    python win/build.py test --name build_cli_test --submit --owner dev --after $build.jobs[0].id
}
```

The scheduler prints receipts and warnings on stderr. The JSON on stdout gives
each accepted job's `id`. A successful submission means the jobs were queued.
Follow them using the scheduler's `ls`, `show ID` and `log ID` commands. Watch
CPU use and outstanding compiler work during builds. If submission fails partway
through, check the queue and earlier receipts before retrying. A failed prerequisite
holds its dependents. Keep the generated job directories under `artifacts` intact
until inspection is complete.

### Build on the managed Windows worker

```powershell
python win/build.py host --on green
python win/build.py test --on green --name build_cli_test --name affected_test
python win/build.py affected --on green --base main
python win/build.py test --on green --fresh
```

First confirm the worker is connected and reports **detected, ready** in the
scheduler. Leave an absent worker alone. Commit the intended changes and use a
clean checkout. The CLI checks HEAD and the working tree again before submitting.
Add `--submit --owner dev` to the chosen command. After each receipt, notify the
Green Build Manager once with the job ID, objective, commit and requesting thread.
Review its final report and the logs, including every requested name and any skips.

The scheduler sends that commit as a Git bundle to the worker. The worker owns
the host tree, toolchain, cache, full CPU count and build recipe. `host` requests
`host-build`. Each distinct `test --name` gets a separate `host-test` job in
request order. Each job builds the complete host tree first, then matches one
exact name. A typo fails its own job and holds later jobs. Use up to 296 letters,
digits, underscores or hyphens per name so the anchored pattern fits the
worker's 300-character limit.

For one to four selected checks, `affected` uses the same per-test jobs. For
five or more, it requests one fresh `host-build-test` for the whole suite, as
does `test` without names. If the selector reports `selection.full`, the build
and manual `host-suite` follow-up described above still apply.
Other worker jobs reuse a tree unless given `--fresh`.
Local cache, reconfigure and keep-going options do not apply. Only logs and
receipts return. Use the results for correctness and keep measurements local.

## Compiler cache

```powershell
python win/build.py host --compiler-cache off
$cache = Join-Path 'artifacts' 'compiler-cache'
python win/build.py hip --compiler-cache ccache --cache-root $cache
```

The default preserves [build.ps1](build.ps1)'s host CI settings. To opt in,
use CMake 3.25 or newer and place the official Windows x86-64
[ccache 4.14.4](https://github.com/ccache/ccache/releases/tag/v4.14.4)
executable in a folder named `compiler-cache` under the checkout's `artifacts`
directory. The build checks the SHA-256 of `ccache.exe`
against the value in [build_cache.ps1](tools/build_cache.ps1). Missing or
unverified binaries fall back to uncached compilation. Only C and C++ use
the cache. HIP device compilation stays uncached.
An explicit root points to the directory containing `ccache.exe`.
Nested worktrees may specify an absolute path under the main checkout's
`artifacts`. Each checkout and CMake target has a separate key so debug
information keeps the correct object path. Compiles that use precompiled
headers can bypass the cache. The store has a 5 GiB cleanup
limit. Check build diagnostics for uncached fallback. Use `off` in a fresh
checkout for independent rebuild comparisons.

## Package and verify

```powershell
python win/build.py package --edition Both
python win/build.py verify --zip $fullZip --model $smallRad
python win/build.py verify --zip $serverZip --model $smallRad
```

Build both chips from the current commit first. [package.ps1](package.ps1)
checks build identity and target coverage, audits the payload and writes ZIPs
under `dist`. Existing output with the same name is replaced. Full is the default.
Use `--betterbench-dir` to locate BetterBench when packaging Full or Both from
a worktree. Server omits Desktop and its additional inputs.

Set the ZIP variables to trusted local packages and `$smallRad` to an existing,
approved small CPU fixture such as MiniCPM5-2B (up to 4 GiB). Submit one check
per ZIP with `--after` the packaging job ID. [package-check.ps1](tools/package-check.ps1)
checks the unpacked files and manifest, runs a CPU chat over loopback on a leased
port, and checks clean shutdown. No download, publication or device proof is
part of this command.

The PowerShell entry points remain available for custom workflows and recovery.
Use the same scheduling and resource rules for those workflows on managed machines.
