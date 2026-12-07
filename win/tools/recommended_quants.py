#!/usr/bin/env python3
"""The release's model list (step 4's loads), read from README's "Recommended models" table.

    python -I win/tools/recommended_quants.py [REPO]        prints the list as JSON; exit 1 on a problem

Each release loads exactly the recommended quant of every model family (the owner, 2026-12-06), from
the package, one at a time, with a prompt of every input kind it accepts (step 4 of the release). The table is the source of truth, so the list is derived
from it whenever a release runs, never copied. The release's gate runner (win/tools/gate_runner.py,
a gate whose `smokes` is "readme") and the release kits both call this.

The rule, per family row of the section's first table:
  - the profiles are the backticked names in the "Profile" cell that are profiles in win/profiles (a
    repository or file name is not), one entry each: a family recommended on two card counts names
    both, as `deepseek41-4card` (4), `deepseek41-2card` (2);
  - each one's cards are the profile's `tp:` (1 when it has none);
  - a four-card layout takes every card of the test machine, bus 32 among them, so it smokes the
    profile's -b32 variant (a profile already ending in -b32 is its own). Two-card layouts run on
    buses 3 and 9, and one-card layouts off bus 32, so they smoke the profile itself;
  - the smoked profile must exist and must be in win/tools/profile-scope.json's profiles.
Standard library only; reads files, runs nothing.
"""
import json
import os
import re
import sys

SECTION = "## Recommended models"
OLD_SECTION = "### Recommended quant"   # README before 0.4.1's unified table: its second column, first profile only


def readme_smokes(repo):
    """([{"family", "profile", "tp", "recommended"}], problems) for the README in `repo`."""
    problems = []
    try:
        text = open(os.path.join(repo, "README.md"), encoding="utf-8").read()
    except OSError as e:
        return [], ["README.md: %s" % e]
    m = re.search(r"^%s\s*$(.*)" % re.escape(SECTION), text, re.MULTILINE | re.DOTALL)
    old = m is None
    if old:
        m = re.search(r"^%s\s*$(.*)" % re.escape(OLD_SECTION), text, re.MULTILINE | re.DOTALL)
    if not m:
        return [], ["README has no '%s' section" % SECTION]
    col = 1
    try:
        scope = json.load(open(os.path.join(repo, "win", "tools", "profile-scope.json"), encoding="utf-8"))
        in_scope = set((scope.get("profiles") or {}).keys())
    except (OSError, ValueError) as e:
        in_scope = None
        problems.append("win/tools/profile-scope.json: %s" % e)
    prof_dir = os.path.join(repo, "win", "profiles")
    rows, in_table = [], False
    for line in m.group(1).splitlines():   # the section's first table, and only it
        if not line.lstrip().startswith("|"):
            if in_table:
                break
            continue
        in_table = True
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Model":   # the header row: find the profile column
            if not old:
                if "Profile" not in cells:
                    problems.append("the '%s' table has no Profile column" % SECTION)
                    return [], problems
                col = cells.index("Profile")
            continue
        if len(cells) <= col or set(cells[0]) <= set("-: "):
            continue
        family = cells[0]
        names = re.findall(r"`([A-Za-z0-9][A-Za-z0-9._-]*)`", cells[col])
        profs = [p for p in names if os.path.isfile(os.path.join(prof_dir, p + ".yaml"))]
        if not profs:
            problems.append("%s: the Profile cell names no profile in win/profiles (%s)"
                            % (family, ", ".join(names) or "no backticked name"))
            continue
        for rec in (profs[:1] if old else profs):
            y = open(os.path.join(prof_dir, rec + ".yaml"), encoding="utf-8").read()
            tm = re.search(r"^\s*tp:\s*(\d+)", y, re.MULTILINE)
            tp = int(tm.group(1)) if tm else 1
            prof = rec
            if tp >= 4 and not rec.endswith("-b32"):
                prof = rec + "-b32"
                if not os.path.isfile(os.path.join(prof_dir, prof + ".yaml")):
                    problems.append("%s: %s uses four cards, bus 32 among them, and has no %s profile" % (family, rec, prof))
                    continue
            if in_scope is not None and prof not in in_scope:
                problems.append("%s: %s is not in win/tools/profile-scope.json" % (family, prof))
            rows.append({"family": family, "profile": prof, "tp": tp, "recommended": rec})
    if in_table is False:
        problems.append("the '%s' section has no table" % SECTION)
    elif not rows and not problems:
        problems.append("the '%s' table has no family row" % SECTION)
    return rows, problems


def main(argv):
    repo = argv[1] if len(argv) > 1 else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    rows, problems = readme_smokes(repo)
    json.dump({"smokes": rows, "problems": problems}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 1 if problems or not rows else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
