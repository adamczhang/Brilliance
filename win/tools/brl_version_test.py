"""Tests for win/tools/brl_version.py and win/tools/set-version.py (date versions after 0.4.6).

    python -I -B win/tools/brl_version_test.py

ctest runs it (win/tests/CMakeLists.txt, brl_version_test). It checks the ordering (every date
version above 0.4.6 and every 0.x and 0.3.0-alpha.N), the ship-date rules, same-date refusal, the Scoop
manifest's version and checkver for a date-named ZIP, docs_check --release's version check, that
Windows' updater (win/libexec/update.ps1's ConvertTo-UpdVersion and Compare-UpdVersion, run in
Windows PowerShell) orders every pair the same way, and set-version.py on a copy of the files it reads.
No network, no GPU; writes only under RAD_TEST_TMPDIR (else the system temp folder).
"""
import datetime
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bv = load("brl_version", "brl_version.py")
sv = load("set_version", "set-version.py")

FAILS = []


def check(what, ok, detail=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok or not detail else ": %s" % (detail,)))
    if not ok:
        FAILS.append(what)


# Every public tag so far that matters for ordering, oldest first, then date versions.
ORDERED = [
    "0.3.0-alpha.1", "0.3.0-alpha.2", "0.3.0-alpha.5", "0.3.0-alpha.10", "0.3.0", "0.3.1", "0.3.4",
    "0.4.0-rc1", "0.4.0", "0.4.3-0", "0.4.3", "0.4.5-rc.1", "0.4.5", "0.4.6", "0.4.7", "0.10.0",
    "2026.12.13-rc1", "2026.12.13", "2026.12.14", "2026.12.31", "2027.01.05", "2027.10.01",
]


def test_parse_and_order():
    check("parse strips v: v2026.12.13 -> 2026.12.13", str(bv.parse("v2026.12.13")) == "2026.12.13")
    check("parse keeps a pre-release", bv.parse("0.3.0-alpha.5").pre == "alpha.5")
    for bad in ("", "2026.12", "2026-12-13", "v", "1.2.3.4", "x2026.12.13", None, 2026):
        check("parse refuses %r" % (bad,), bv.parse(bad) is None)
    shuffled = list(reversed(ORDERED))
    check("sorted() gives the release order", [str(v) for v in sorted(bv.parse(s) for s in shuffled)] == ORDERED)
    for i, j in itertools.combinations(range(len(ORDERED)), 2):
        if bv.compare(ORDERED[i], ORDERED[j]) != -1 or bv.compare(ORDERED[j], ORDERED[i]) != 1:
            check("compare(%s, %s)" % (ORDERED[i], ORDERED[j]), False)
    check("every pair compares in order (%d pairs)" % (len(ORDERED) * (len(ORDERED) - 1) // 2), True)
    check("2026.12.13 > 0.4.6", bv.parse("2026.12.13") > bv.parse("0.4.6"))
    check("2026.12.13 > 0.3.0-alpha.5", bv.compare("2026.12.13", "0.3.0-alpha.5") == 1)
    check("v2026.12.13 == 2026.12.13", bv.parse("v2026.12.13") == bv.parse("2026.12.13"))
    try:
        bv.compare("2026.12.13", "nope")
        check("compare refuses a non-version", False)
    except ValueError:
        check("compare refuses a non-version", True)


def test_dates():
    check("date_of(2026.12.13)", bv.date_of("2026.12.13") == datetime.date(2026, 12, 13))
    check("date_of(v2026.12.13-rc1) is its date", bv.date_of("v2026.12.13-rc1") == datetime.date(2026, 12, 13))
    for v in ("0.4.6", "2026.13.01", "2026.02.30", "2026.1.5", "2026.12.5", "2025.12.13", "20261.12.13"):
        check("%s is not a ship-date version" % v, bv.date_of(v) is None and not (bv.parse(v) and bv.parse(v).is_date))
    check("date_version pads", bv.date_version(datetime.date(2027, 1, 5)) == "2027.01.05")
    check("2027.01.05 parses and is a date", bv.parse("2027.01.05").is_date)


def test_release_rules():
    check("2026.12.13 after 0.4.6: ok", bv.problems_for_release("2026.12.13", "0.4.6") == [])
    check("2026.12.14 after 2026.12.13: ok", bv.problems_for_release("2026.12.14", "2026.12.13") == [])
    check("2026.12.13-rc1 after 0.4.6: ok", bv.problems_for_release("2026.12.13-rc1", "0.4.6") == [])
    same = bv.problems_for_release("2026.12.13", "2026.12.13")
    check("the same date twice is refused, naming the shared date",
          len(same) == 1 and "share a ship date" in same[0])
    check("2026.12.13 after 2026.12.13-rc1: ok (the release after its candidate)",
          bv.problems_for_release("2026.12.13", "2026.12.13-rc1") == [])
    check("an older date is refused", bv.problems_for_release("2026.12.12", "2026.12.13") != [])
    check("0.4.7 after 0.4.6 is refused (not a ship date)", bv.problems_for_release("0.4.7", "0.4.6") != [])
    check("0.4.7 after 2026.12.13 is refused twice", len(bv.problems_for_release("0.4.7", "2026.12.13")) == 2)
    check("a non-version is refused", bv.problems_for_release("tomorrow") != [])


def test_updater_parity(tmp):
    """update.ps1's own functions, cut from the file, must order every pair as brl_version does."""
    shell = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0",
                         "powershell.exe")
    if not os.path.isfile(shell):
        print("skip  update.ps1 parity (no Windows PowerShell)")
        return
    with open(os.path.join(ROOT, "win", "libexec", "update.ps1"), encoding="utf-8") as fh:
        src = fh.read()
    m = re.search(r"^function ConvertTo-UpdVersion.*?(?=^# =+)", src, re.M | re.S)
    check("update.ps1 has ConvertTo-UpdVersion and Compare-UpdVersion",
          bool(m) and "function Compare-UpdVersion" in m.group(0))
    if not m:
        return
    cases = ORDERED + ["v2026.12.13", "v0.4.6"]
    pairs = [(a, b) for a in cases for b in cases]
    data = os.path.join(tmp, "pairs.json")
    with open(data, "w", encoding="utf-8") as fh:
        json.dump(pairs, fh)
    script = os.path.join(tmp, "parity.ps1")
    with open(script, "w", encoding="utf-8-sig") as fh:
        fh.write("$ErrorActionPreference = 'Stop'\n" + m.group(0) + "\n"
                 "$pairs = ConvertFrom-Json ([IO.File]::ReadAllText($args[0]))\n"
                 "$out = foreach ($p in $pairs) { Compare-UpdVersion (ConvertTo-UpdVersion $p[0]) (ConvertTo-UpdVersion $p[1]) }\n"
                 "[Console]::Out.Write(($out -join ','))\n")
    r = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script, data],
                       capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    got = r.stdout.strip().split(",") if r.returncode == 0 else []
    want = [str(bv.compare(a, b)) for a, b in pairs]
    diff = [(pairs[i], got[i], want[i]) for i in range(min(len(got), len(want))) if got[i] != want[i]]
    check("update.ps1 orders all %d pairs as brl_version does%s" % (
        len(pairs), "" if not diff and len(got) == len(want) else ": %s %s" % (diff[:5], r.stderr[-400:])),
        r.returncode == 0 and len(got) == len(want) and not diff)


def test_scoop_manifest(tmp):
    """scoop_manifest.py takes a date version from the ZIP's name, and its checkver regex reads it back."""
    import hashlib
    sm = load("scoop_manifest", "scoop_manifest.py")
    assets = os.path.join(tmp, "assets")
    os.makedirs(assets)
    name = "Brilliance-2026.12.13-abcdef1-win64-full.zip"
    for suffix in ("", "-server"):
        with open(os.path.join(assets, name.replace("-full.zip", suffix + ".zip")), "wb") as fh:
            fh.write(b"other asset")
    with open(os.path.join(assets, name), "wb") as fh:
        fh.write(b"zip")
    digest = hashlib.sha256(b"zip").hexdigest()
    with open(os.path.join(assets, name + ".sha256"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("%s  %s\n" % (digest, name))
    man, problems = sm.manifest_for(assets)
    url = "https://github.com/%s/releases/download/v2026.12.13/%s" % (sm.REPO, name)
    check("scoop manifest for %s: version 2026.12.13 and the v2026.12.13 URL" % name,
          not problems and man["version"] == "2026.12.13" and man["architecture"]["64bit"]["url"] == url, problems)
    rx = re.compile(sm.CHECKVER_REGEX.replace("(?<", "(?P<"))
    m = rx.search(url)
    check("scoop checkver reads version 2026.12.13 from the download URL",
          bool(m) and m.group("version") == "2026.12.13" and m.group("sha") == "abcdef1")
    check("scoop checkver skips the bootstrap and Server",
          all(not rx.search(url.replace("-full.zip", suffix + ".zip")) for suffix in ("", "-server")))


def run_sv(*args):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        try:
            rc = sv.main(list(args))
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 2
    return rc, buf.getvalue()


def test_set_version(tmp):
    root = os.path.join(tmp, "tree")
    for rel in (sv.CMAKE, "HISTORY.md", "README.md", "win/PREVIEW.md"):
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), os.path.join(root, rel))
    cmake = os.path.join(root, sv.CMAKE)
    before = open(cmake, "rb").read()
    start = sv.current_version(root)
    check("the tree's version is a ship-date version (%s)" % start, bv.date_of(start) is not None)

    rc, out = run_sv("--root", root, start)
    check("setting the same version changes nothing", rc == 0 and open(cmake, "rb").read() == before)
    nxt = bv.date_version(bv.date_of(start) + datetime.timedelta(days=1))
    rc, out = run_sv("--root", root, nxt)
    after = open(cmake, "rb").read()
    check("set %s: exit 0 and the line changed" % nxt, rc == 0 and sv.current_version(root) == nxt)
    # A prerelease suffix can change the byte length of the assignment.
    assignment = b'set(BRILLIANCE_VERSION "' + start.encode() + b'" CACHE INTERNAL'
    expected = before.replace(assignment, assignment.replace(start.encode(), nxt.encode()), 1)
    check("only the version changed (LF/CRLF kept, no BOM)",
          before.count(assignment) == 1 and after == expected and not after.startswith(b"\xef\xbb\xbf"))
    rc, out = run_sv("--root", root, start)
    check("an older date is refused", rc == 1 and "older" in out and sv.current_version(root) == nxt)
    for bad in ("0.4.7", "2026.13.01", "2026.1.5", "soon"):
        rc, out = run_sv("--root", root, bad)
        check("%s is refused" % bad, rc == 1 and sv.current_version(root) == nxt)
    rc, out = run_sv("--root", root, "--today", "--date", "2031-02-03")
    check("--today uses the date", rc == 0 and sv.current_version(root) == "2031.02.03")
    rc, out = run_sv("--root", root)
    check("no version and no --today is a usage error", rc == 2)

    # --check: the docs must name the version.
    rc, out = run_sv("--root", root, "--check")
    check("--check detects all three stale documents", rc == 1 and out.count("DIFF") == 3, out)
    for rel, old, new in (("README.md", r"^This guide covers Brilliance \S+?\.(?=\s|$)", "This guide covers Brilliance 2031.02.03."),
                          ("win/PREVIEW.md", r"^# Brilliance \S+ for Windows", "# Brilliance 2031.02.03 for Windows")):
        p = os.path.join(root, rel)
        text = open(p, encoding="utf-8", newline="").read()
        open(p, "w", encoding="utf-8", newline="").write(re.sub(old, new, text, count=1, flags=re.M))
    history = os.path.join(root, "HISTORY.md")
    with open(history, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n## What's new in 2031.02.03\n")
    rc, out = run_sv("--root", root, "--check")
    check("a later matching heading cannot hide a stale first HISTORY entry",
          rc == 1 and out.count("DIFF") == 1 and "(HISTORY.md)" in out, out)
    text = sv.read(root, "HISTORY.md")
    with open(history, "w", encoding="utf-8", newline="") as f:
        f.write(re.sub(r"^## What's new in \S+", "## What's new in 2031.02.03", text, count=1, flags=re.M))
    rc, out = run_sv("--root", root, "--check")
    check("--check passes once the docs agree", rc == 0 and out.count("ok ") >= 3)
    rc, out = run_sv("--root", root, "--check", "--today", "--date", "2031-02-04")
    check("--check --today fails on another day", rc == 1 and "not today's date" in out)
    rc, out = run_sv("--root", root, "--check", "--today", "--date", "2031-02-03")
    check("--check --today passes on the day", rc == 0)

    # docs_check --release makes the same check.
    dc = load("docs_check", "docs_check.py")
    os.makedirs(os.path.join(root, "win", "tools"), exist_ok=True)
    shutil.copyfile(os.path.join(HERE, "set-version.py"), os.path.join(root, "win", "tools", "set-version.py"))
    shutil.copyfile(os.path.join(HERE, "brl_version.py"), os.path.join(root, "win", "tools", "brl_version.py"))
    rep = dc.Report()
    dc.check_release_version(root, rep)
    check("docs_check --release: no error when the docs name the ship date", rep.errors == [], rep.errors)
    run_sv("--root", root, "2031.02.04")
    rep = dc.Report()
    dc.check_release_version(root, rep)
    check("docs_check --release: an error for each document that names another version",
          len(rep.errors) == 3 and all("not the release 2031.02.04" in e for e in rep.errors), rep.errors)


def main():
    base = os.environ.get("RAD_TEST_TMPDIR") or tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="brl-version-test-", dir=base)
    try:
        test_parse_and_order()
        test_dates()
        test_release_rules()
        test_updater_parity(tmp)
        test_scoop_manifest(tmp)
        test_set_version(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("brl_version_test: %d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
