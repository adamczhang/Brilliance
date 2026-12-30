#!/usr/bin/env python3
"""Brilliance: set the release version to the ship date, or check that the tree agrees on it.

Releases after 0.4.6 are named by the day they ship, YYYY.MM.DD, tagged v<version>.
win/tools/brl_version.py has the rules and the ordering. The version is stored in one
place, BRILLIANCE_VERSION in win/cmake/RadWindows.cmake. The build identity, the package and ZIP names,
MANIFEST.json, /version, the support report, the release commit's message and the Desktop app all read
it from there. Between releases the tree carries the next expected date; the release sets the real ship
date with this script when its documents are finalized (release step 2).

    python -I win/tools/set-version.py 2026.12.13          set BRILLIANCE_VERSION (a real date, from 2026)
    python -I win/tools/set-version.py --today             the same, with today's local date
    python -I win/tools/set-version.py --show              print the version and where the docs name it
    python -I win/tools/set-version.py --check [--today]   check HISTORY, README and PREVIEW against the
                                                           version and optionally today's date

Options: --root DIR (the repository root; default: the checkout this file sits in, two levels up).
Setting refuses a version older than the one in the tree (a release is never renumbered backwards) and
anything that is not a ship-date version. Setting the version it already has changes nothing.
At release step 2, update HISTORY's first "What's new in <ver>" heading, README's Status line and
PREVIEW's title by hand. Use --check to confirm they agree. This script uses the standard library
and writes UTF-8 without a BOM, keeping the file's line endings.
"""
import argparse
import datetime
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CMAKE = "win/cmake/RadWindows.cmake"
CMAKE_RE = re.compile(r'^(set\(BRILLIANCE_VERSION ")([^"]*)(" CACHE INTERNAL)', re.M)
# Where the release documents name the version (release step 2, item 2).
DOC_CHECKS = (
    ("HISTORY.md", re.compile(r"^## What's new in (\S+)\s*$", re.M), "HISTORY's first \"What's new in\" heading"),
    ("README.md", re.compile(r"^This guide covers Brilliance (\S+?)\.(?=\s|$)", re.M), "README's Status line"),
    ("win/PREVIEW.md", re.compile(r"^# Brilliance (\S+) for Windows\s*$", re.M), "PREVIEW's title"),
)


def load_brl_version():
    spec = importlib.util.spec_from_file_location("brl_version", os.path.join(HERE, "brl_version.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(root, rel):
    with open(os.path.join(root, rel), "rb") as fh:
        return fh.read().decode("utf-8")


def current_version(root):
    m = CMAKE_RE.search(read(root, CMAKE))
    if not m:
        raise SystemExit("%s: no set(BRILLIANCE_VERSION \"...\" CACHE INTERNAL ...) line" % CMAKE)
    return m.group(2)


def doc_versions(root):
    out = []
    for rel, rx, what in DOC_CHECKS:
        try:
            m = rx.search(read(root, rel))
        except OSError:
            m = None
        out.append((what, rel, m.group(1) if m else None))
    return out


def set_version(root, new, bv):
    path = os.path.join(root, CMAKE)
    with open(path, "rb") as fh:
        raw = fh.read()
    text = raw.decode("utf-8")
    old = current_version(root)
    if old == new:
        print("BRILLIANCE_VERSION is already %s: nothing changed" % new)
        return 0
    probs = bv.problems_for_release(new)
    if bv.parse(new) is not None and bv.parse(old) is not None and bv.compare(new, old) < 0:
        probs.append("%s is older than the tree's %s: a release is never renumbered backwards" % (new, old))
    if probs:
        for p in probs:
            print("refused: " + p)
        return 1
    text, n = CMAKE_RE.subn(lambda m: m.group(1) + new + m.group(3), text, count=1)
    if n != 1:
        print("refused: could not find the BRILLIANCE_VERSION line in %s" % CMAKE)
        return 1
    with open(path, "wb") as fh:
        fh.write(text.encode("utf-8"))
    print("BRILLIANCE_VERSION: %s -> %s (%s)" % (old, new, CMAKE))
    print("Set HISTORY's first \"What's new in\" heading, README's Status line and PREVIEW's title to %s."
          " Verify with --check." % new)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="set-version.py", description=__doc__.split("\n")[0])
    ap.add_argument("version", nargs="?", help="the ship date as YYYY.MM.DD (e.g. 2026.12.13)")
    ap.add_argument("--today", action="store_true", help="use today's local date, the day the release ships")
    ap.add_argument("--show", action="store_true", help="print the version and where the docs name it")
    ap.add_argument("--check", action="store_true", help="exit 1 unless HISTORY, README and PREVIEW name the version")
    ap.add_argument("--root", default=os.path.normpath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--date", help=argparse.SUPPRESS)  # tests: stands in for today's date (YYYY-MM-DD)
    a = ap.parse_args(argv)
    bv = load_brl_version()
    root = os.path.abspath(a.root)
    today = datetime.date.fromisoformat(a.date) if a.date else datetime.date.today()

    if a.show or a.check:
        if a.version:
            ap.error("--show and --check take no version")
        ver = current_version(root)
        d = bv.date_of(ver)
        print("BRILLIANCE_VERSION %s (%s)" % (ver, ("ship date %s" % d.isoformat()) if d else "not a ship-date version"))
        bad = 0
        for what, rel, found in doc_versions(root):
            ok = found == ver
            print("  %-4s %s (%s): %s" % ("ok" if ok else "DIFF", what, rel, found or "not found"))
            bad += not ok
        if a.check:
            if d is None:
                print("check: %s is not a ship-date version" % ver)
                bad += 1
            if a.today and d != today:
                print("check: %s is not today's date (%s); run set-version.py --today" % (ver, bv.date_version(today)))
                bad += 1
            print("check: %s" % ("ok" if not bad else "%d problem(s)" % bad))
            return 1 if bad else 0
        return 0

    if a.today == bool(a.version):
        ap.error("give the ship date (YYYY.MM.DD) or --today")
    new = bv.date_version(today) if a.today else a.version.strip()
    if new.startswith("v"):
        new = new[1:]
    return set_version(root, new, bv)


if __name__ == "__main__":
    sys.exit(main())
