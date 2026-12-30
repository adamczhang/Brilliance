"""Preview Windows development jobs or enqueue them with the local scheduler."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "win" / "tools"))
import affected

# Worktrees under artifacts use the same scheduler as their parent checkout.
PROJECT = ROOT.parents[2] if ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == "artifacts" else ROOT
SCHEDULER = PROJECT.parent / "Red-scheduler" / "redsched.py"
OWNER = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
JOB_ID = rf"[0-9]{{4}}-[0-9]{{6}}-[0-9a-f]{{4}}-{OWNER}"
NAME = r"[A-Za-z0-9_][A-Za-z0-9_.+-]*"


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="operation", required=True)

    def command(name, description):
        p = commands.add_parser(name, help=description, allow_abbrev=False)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--plan", action="store_true", help="print JSON only (default)")
        mode.add_argument("--submit", action="store_true", help="queue the planned jobs")
        p.add_argument("--owner", help="scheduler owner, required to submit")
        p.add_argument("--after", help="depend on this scheduler job ID")
        return p

    host = command("host", "build the CPU tree")
    hip = command("hip", "build one or both RDNA4 targets")
    provider = command("provider", "build a native provider and its dependencies")
    provider.add_argument("provider", choices=("engine", "ktq"))
    provider.add_argument("--stage-dir", help="new or empty directory under artifacts")
    changed = command("affected", "select affected targets and checks (host submissions only)")
    source = changed.add_mutually_exclusive_group()
    source.add_argument("--base", default="HEAD")
    source.add_argument("--path", action="append", help="explicit repo-relative change (repeatable)")
    changed.add_argument("--release", action="store_true", help="show required full coverage")
    for p in (provider, changed):
        p.add_argument("--flavor", choices=("host", "hip"), default="host")
    for p in (hip, provider):
        p.add_argument("--gpu-targets", choices=("gfx1201", "gfx1200", "both"),
                       help="default: both")
    for p in (host, hip, provider, changed):
        p.add_argument("--compiler-cache", choices=("default", "ccache", "off"))
        p.add_argument("--cache-root", help="project-local directory under artifacts for ccache")
    for p in (host, hip, provider):
        p.add_argument("--reconfigure", action="store_true")
        p.add_argument("--keep-going", action="store_true")

    test = command("test", "run CTest on an existing host build")
    test.add_argument("--name", action="append", help="exact test name (repeatable), omit for full suite")
    for p in (host, test, changed):
        p.add_argument("--on", choices=("local", "green"), default="local",
                       help="local jobs or a managed Windows worker objective")
        p.add_argument("--fresh", action="store_true", help="use a fresh worker tree (green only)")
    package = command("package", "package the current dual-target HIP build")
    package.add_argument("--edition", choices=("Full", "Server", "Both"), default="Full")
    package.add_argument("--betterbench-dir", help="BetterBench checkout for Full or Both")
    check = command("verify", "check one trusted local ZIP, including a CPU loopback chat")
    check.add_argument("--zip", required=True)
    check.add_argument("--model", required=True, help="small local .rad fixture")
    return cli


def path_arg(value, *, output=False, cache=False, suffix=None):
    # A path is always a separate -File argument. Refuse wildcards (Resolve-Path),
    # device paths, drive-relative forms, streams and parent traversal.
    p = Path(value)
    if (not value.strip() or re.search(r'[\x00-\x1f"*?<>|\[\]]', value)
            or ".." in p.parts or (p.anchor and not p.is_absolute())
            or value.startswith(("\\\\", "//")) or ":" in value[len(p.drive):]
            or (suffix and p.suffix.lower() != suffix)):
        raise ValueError(f"expected a local {suffix or 'directory'} path: {value!r}")
    absolute = ROOT / p
    if output or cache:
        roots = [ROOT / "artifacts"]
        if cache:
            if re.search(r"[;$%]", str(absolute)):
                raise ValueError("invalid compiler cache path")
            roots.append(PROJECT / "artifacts")
        reserved = getattr(os.path, "isreserved", lambda s: Path(s).is_reserved())
        if (not any(root in absolute.parents for root in roots) or absolute.resolve() != absolute
                or any(part.endswith((" ", ".")) or reserved(part) for part in absolute.parts[1:])):
            raise ValueError("output must be below project artifacts without links")
    return str(absolute)


def validate_names(names):
    if not all(re.fullmatch(NAME, name) for name in names):
        raise ValueError("expected exact build or test names")
    return list(dict.fromkeys(names))


def job(row, tree, ram, minutes, script, args=(), *, kind=None, ports=0):
    return dict(runbook=row, kind=kind or row, tree=str(ROOT / tree), ram=ram, est=minutes,
                ports=ports, script=script, args=list(args))


def build_job(a, flavor, targets=()):
    # Only literals and enumerated flags enter the script. Keep paths and graph
    # names in argv, including multiple targets (powershell -File loses arrays).
    args = []
    flags = ["-Flavor", flavor]
    if flavor == "hip":
        chips = getattr(a, "gpu_targets", None) or "both"
        dual = chips == "both"
        flags += ["-GpuTargets", "'gfx1201,gfx1200'" if dual else chips]
        ram, minutes = (36, 45) if dual else (32, 32)
    else:
        if getattr(a, "gpu_targets", None):
            raise ValueError("--gpu-targets requires HIP")
        ram, minutes = 20, 34
    if a.compiler_cache and a.compiler_cache != "default":
        flags += ["-CompilerCache", a.compiler_cache]
    if a.cache_root is not None:
        flags += ["-CacheRoot", "$args[0]"]
        args.append(a.cache_root)
    if getattr(a, "reconfigure", False):
        flags.append("-Reconfigure")
    if getattr(a, "keep_going", False):
        flags.append("-KeepGoing")
    if a.operation == "provider":
        flags += ["-Provider", a.provider]
        if a.stage_dir is not None:
            flags += ["-StageDir", f"$args[{len(args)}]"]
            args.append(path_arg(a.stage_dir, output=True))
    if targets:
        flags += ["-Target", f"($args[{len(args)}] -split ',')"]
        args.append(",".join(validate_names(targets)))
    return job(f"{flavor}-build", f"build-win/{flavor}", ram, minutes,
               r"& .\win\build.ps1 " + " ".join(flags), args)


# Set the pinned compiler and Git shell for out-of-tree plugin tests, too.
# Fail on *any* missing exact name, even when another requested test exists.
CTEST = r"""
$build = 'build-win\host'
$names = if ($args.Count) { $args[0] -split ',' }
if (!(Select-String -LiteralPath "$build\CMakeCache.txt" -Quiet -Pattern '^RAD_WITH_HIP:[A-Z]+=OFF$')) {
    throw 'Build the host tree first.'
}
. .\win\env.ps1
$git = Join-Path $env:ProgramFiles 'Git\usr\bin'
if (!(Test-Path -LiteralPath "$git\sh.exe")) { throw 'Git for Windows sh.exe is required.' }
$rocm = $env:HIP_PATH.Replace('\', '/')
$env:ROCM_PATH = $env:HIP_PATH = $rocm
$env:HIPCXX = $env:CXX = "$rocm/lib/llvm/bin/clang++.exe"
$env:CC = "$rocm/lib/llvm/bin/clang.exe"
# Git's link.exe must not shadow the MSVC linker during plugin builds.
$env:PATH = "$rocm/lib/llvm/bin;$rocm/bin;$env:PATH;$git"
$env:CMAKE_BUILD_PARALLEL_LEVEL = [Environment]::ProcessorCount
$selection = @()
if ($names) {
    $pattern = '^(' + (($names | ForEach-Object { [regex]::Escape($_) }) -join '|') + ')$'
    $selection = @('-R', $pattern)
    $listing = & ctest --test-dir $build --show-only=json-v1 @selection
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $found = ($listing -join [Environment]::NewLine | ConvertFrom-Json).tests
    foreach ($name in $names) {
        if ($found.name -cnotcontains $name) { throw "Unregistered host test: $name" }
    }
}
& ctest --test-dir $build -j ([Environment]::ProcessorCount) --timeout 900 --output-on-failure --no-tests=error @selection
""".strip()


def test_job(names):
    if not names:
        return job("host-suite", "build-win/host", 39, 37, CTEST)
    names = validate_names(names)
    if "oot_plugins" in names:
        if len(names) != 1:
            raise ValueError("schedule oot_plugins separately")
        return job("oot-plugins", "build-win/host", 7, 5, CTEST, names, kind="host-suite")
    # Even targeted runs may include high-memory parallel shards. Keep the
    # suite reservation except for known small, standalone selections.
    small = set(names) <= {"build_cli_test", "affected_test", "harness_test"}
    return job("host-tests", "build-win/host", 1 if small else 39, 5 if small else 37,
               CTEST, [",".join(names)], kind="host-suite")


VERIFY = r"""
if ($env:RED_SCHED_PORT -notmatch '^80[0-3][0-9]$') { throw 'Missing leased port' }
$model = Get-Item -LiteralPath $args[1]
if ($model.PSIsContainer -or $model.Length -gt 4GB) { throw 'Use a small CPU fixture (up to 4 GiB)' }
& .\win\tools\package-check.ps1 -Zip $args[0] -Model $args[1] -Work "$PSScriptRoot\check" -Port ([int]$env:RED_SCHED_PORT)
""".strip()


def selection(a):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./~^-]*", a.base):
        raise ValueError("expected a Git revision for --base")
    for path in a.path or []:
        if not path.strip() or Path(path).anchor or ".." in Path(path).parts or path.startswith("-"):
            raise ValueError("--path requires a repository-relative path")
    return affected.select(ROOT, a.flavor, base=a.base, paths=a.path, release=a.release)


def committed_head():
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                              stdout=subprocess.PIPE, check=True).stdout.strip()

    commit = git("rev-parse", "--verify", "HEAD").decode("ascii")
    if (not re.fullmatch("[0-9a-f]{40}", commit)
            or git("status", "--porcelain", "--untracked-files=normal", "--ignore-submodules=none")):
        raise ValueError("green needs a clean committed checkout, including untracked files")
    return commit


def green_jobs(a, change, commit):
    # The worker always builds its own host tree. It accepts a fixed objective
    # instead of a command, and its regex grammar has no escape character.
    def objective(name, tests=None):
        full = name == "host-build-test"
        fresh = full or a.fresh
        ram = 35 if full or tests else (24 if fresh else 16)
        return dict(runbook="green-objective", on="green", objective=name, project="Brilliance",
                    commit=commit, fresh=fresh, tests=tests, ram=ram, est=55 if full else 15)

    if change is not None:
        if change["full"]:
            return [objective("host-build")]
        if not change["checks"]:
            return [objective("host-build")] if change["targets"] else []
        names = change["checks"]
    elif a.operation == "host":
        return [objective("host-build")]
    elif not a.name:
        return [objective("host-build-test")]
    else:
        names = a.name

    names = validate_names(names)
    # Keep one changed test plus the three inventory checks targeted. Larger
    # inferred selections would otherwise rebuild the host tree for every test.
    if change is not None and len(names) > 4:
        return [objective("host-build-test")]

    # The worker fails only on zero matches. An alternation could silently
    # pass when one requested name is missing and another is registered.
    for name in names:
        if not re.fullmatch("[A-Za-z0-9_-]{1,296}", name):
            raise ValueError(f"cannot represent this exact name in a worker objective: {name}")
    return [objective("host-test", f"^({name})$") for name in names]


def plan(a):
    if a.submit and not a.owner:
        raise ValueError("--submit requires --owner")
    if a.owner is not None and not re.fullmatch(OWNER, a.owner):
        raise ValueError("invalid scheduler owner")
    if a.after is not None and not re.fullmatch(JOB_ID, a.after):
        raise ValueError("expected a full scheduler ID for --after")
    green = getattr(a, "on", "local") == "green"
    if getattr(a, "fresh", False) and not green:
        raise ValueError("--fresh requires --on green")
    if green and (getattr(a, "flavor", "host") != "host" or getattr(a, "release", False)
                  or any(getattr(a, opt, None) for opt in ("reconfigure", "keep_going", "compiler_cache"))
                  or getattr(a, "cache_root", None) is not None):
        raise ValueError("green accepts only managed host objectives, without local build flags")
    if getattr(a, "cache_root", None) is not None:
        if a.compiler_cache != "ccache":
            raise ValueError("--cache-root requires --compiler-cache ccache")
        a.cache_root = path_arg(a.cache_root, cache=True)
    jobs = []
    result = dict(operation=a.operation, owner=a.owner, after=a.after, jobs=jobs, manual=[],
                  mode="submit" if a.submit else "plan", cls="C", slots=1)
    commit = committed_head() if green else None
    if a.operation == "affected":
        if a.submit and (a.flavor != "host" or a.release):
            raise ValueError("only development host selections can be submitted")
        change = selection(a)
        result["selection"] = change
        manual = list(change.get("runbooks", []))
        if not green and (change["full"] or change["targets"]):
            jobs.append(build_job(a, a.flavor, () if change["full"] else change["targets"]))
        if change["full"] or a.release:
            manual.append("host-suite")
        elif change["checks"] and not green:
            if a.flavor == "host":
                jobs.append(test_job(change["checks"]))
            else:
                manual.append("hip-tests")
        result["manual"] = sorted(set(manual))
    if green:
        jobs.extend(green_jobs(a, result.get("selection"), commit))
        result["notice"] = "Confirm worker readiness. Notify Green Build Manager once per queued job with ID, objective, commit and requesting thread."
    elif a.operation == "test":
        jobs.append(test_job(a.name))
    elif a.operation == "package":
        args = []
        script = r"""if (!(Select-String -LiteralPath 'build-win\hip\CMakeCache.txt' -Quiet -Pattern '^RAD_WITH_HIP:[A-Z]+=ON$')) {
    throw 'Build the dual-target HIP tree first.'
}
& .\win\package.ps1 -Edition """ + a.edition
        if a.betterbench_dir is not None:
            if a.edition == "Server":
                raise ValueError("Server does not use BetterBench")
            script += " -BetterBenchDir $args[0]"
            args.append(path_arg(a.betterbench_dir))
        jobs.append(job("package", "build-win/hip", 8, 7, script, args))
    elif a.operation == "verify":
        archive = path_arg(a.zip, suffix=".zip")
        model = path_arg(a.model, suffix=".rad")
        folder = Path(archive).parent
        # The default ZIPs are replaced by package under its HIP tree lease.
        tree = "build-win/hip" if folder == ROOT / "dist" else folder
        jobs.append(job("package-check", tree, 8, 5, VERIFY, [archive, model], ports=1))
    elif a.operation != "affected":
        flavor = a.flavor if a.operation == "provider" else a.operation
        jobs.append(build_job(a, flavor))
    return result


GUARD = r"""
$ErrorActionPreference = 'Stop'
if (!$env:RED_SCHED_JOB -or !$env:RED_SCHED_SLOTS -or $env:RED_SCHED_BUSES) {
    throw 'Expected a scheduled CPU job'
}
$env:HIP_VISIBLE_DEVICES = '-1'
""".strip()


def local_command(item):
    folder = Path(path_arg(str(Path("artifacts") / "build-cli"), output=True))
    folder.mkdir(parents=True, exist_ok=True)
    # Keep the exact script until the asynchronous job and any inspection finish.
    directory = Path(tempfile.mkdtemp(dir=folder))
    script = directory / "job.ps1"
    script.write_bytes(f"{GUARD}\n{item['script']}\nexit $LASTEXITCODE\n".encode("ascii"))
    return ["--kind", item["kind"], "--tree", item["tree"], "--ports", str(item["ports"]),
            "--", "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(script), *item["args"]]


def enqueue(item, owner, after):
    if os.environ.get("REDSCHED_STATE") or os.environ.get("REDSCHED_CONFIG"):
        raise ValueError("refusing an alternate scheduler state or configuration")
    if not SCHEDULER.is_file():
        raise ValueError("local scheduler unavailable, no job submitted")
    row = item["runbook"]
    label = item.get("objective", row)
    cmd = [sys.executable, str(SCHEDULER), "submit", "--owner", owner, "--cls", "C", "--slots", "1",
           "--cwd", str(ROOT), "--title", f"Brilliance {label} (est {item['est']} min from runbook)",
           "--runbook", row, "--ram", str(item["ram"]), "--est", str(item["est"])]
    if after:
        cmd.extend(("--after", after))
    if "objective" in item:
        if committed_head() != item["commit"]:
            raise ValueError("checkout changed since planning, inspect the queue before retrying")
        for key in ("on", "objective", "project", "commit"):
            cmd.extend(("--" + key, item[key]))
        if item["tests"]:
            cmd.extend(("--tests", item["tests"]))
        if item["fresh"]:
            cmd.append("--fresh")
    else:
        cmd.extend(local_command(item))
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(proc.stdout, file=sys.stderr, end="", flush=True)
    if proc.returncode:
        raise ValueError(f"scheduler submission failed for {row} (exit {proc.returncode})")
    ids = re.findall(rf"^({JOB_ID}) \(queued\)\s*$", proc.stdout, re.MULTILINE)
    if len(ids) != 1 or ids[0].split("-", 3)[-1] != owner:
        raise ValueError("unconfirmed submission, inspect the queue before retrying")
    return ids[0]


def main(argv=None):
    cli = parser()
    a = cli.parse_args(argv)
    try:
        result = plan(a)
        if a.submit:
            after = a.after
            for item in result["jobs"]:
                after = item["id"] = enqueue(item, a.owner, after)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
