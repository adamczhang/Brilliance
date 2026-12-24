#!/usr/bin/env python3
"""The release's model list (step 4's loads), read from README's "Recommended models" table.

    python -I win/tools/recommended_quants.py [REPO]        prints the shipped list as JSON; exit 1 on a problem
    python -I win/tools/recommended_quants.py [REPO] --red  maps the list to test-machine variants
    python -I win/tools/recommended_quants.py [REPO] --setup [--out FILE]
                                                            what serve.ps1 -Setup suggests (setup_list)

Each release loads exactly the recommended quant of every model family (since 2026-12-06), from
the package, one at a time, with a prompt of every input kind it accepts (step 4 of the release). The table is the source of truth, so the list is derived
from it whenever a release runs, never copied. The release's gate runner (win/tools/gate_runner.py,
a gate whose `smokes` is "readme") and the release kits both call this.

The rule, per family row of the section's first table:
  - the profiles are the backticked names in the "Profile" cell that are profiles in win/profiles (a
    repository or file name is not), one entry each: a family recommended on two card counts names
    both, as `deepseek41-4card-pearcenator-v2` (4), `deepseek41-2card` (2);
  - each one's cards are the profile's `tp:` (1 when it has none);
  - each recommended profile must be in win/tools/profile-scope.json;
  - with --red, four-card layouts use the test machine's bus-32 variants when they need extra headroom
    for bus 32. Two-card layouts run on buses 3 and 9 and one-card
    layouts run off bus 32, so those use their shipped profiles.
Standard library only; reads files, runs nothing.
"""
import json
import os
from pathlib import Path
import re
import sys

SECTION = "## Recommended models"
OLD_SECTION = "### Recommended quant"   # README before 0.4.1's unified table: its second column, first profile only


# The uniform four-card Mistral layouts fit the test machine's fourth card as shipped.
RED_UNTRIMMED = frozenset((
    "mistral-medium-35-4card-eagle",
    "mistral-medium-35-4card-q4ks-eagle", "mistral-medium-35-4card-vision",
))


def source_profile_path(repo, name):
    """Find a profile in source, including the test machine's variants and older flat layouts."""
    profiles = os.path.join(repo, "win", "profiles")
    path = os.path.join(profiles, name + ".yaml")
    if os.path.isfile(path):
        return path
    return os.path.join(profiles, "red", name + ".yaml")


def readme_smokes(repo, *, red=False):
    """([{"family", "profile", "tp", "recommended"}], problems) for the README in `repo`."""
    problems = []
    try:
        text = Path(os.path.join(repo, "README.md")).read_text(encoding="utf-8")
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
        scope = json.loads((Path(repo) / "win/tools/profile-scope.json").read_text(encoding="utf-8"))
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
            y = Path(os.path.join(prof_dir, rec + ".yaml")).read_text(encoding="utf-8")
            tm = re.search(r"^\s*tp:\s*(\d+)", y, re.MULTILINE)
            tp = int(tm.group(1)) if tm else 1
            prof = rec
            if in_scope is not None and rec not in in_scope:
                problems.append("%s: %s is not in win/tools/profile-scope.json" % (family, rec))
            if red and tp >= 4 and rec not in RED_UNTRIMMED and not rec.endswith("-b32"):
                prof = rec + "-b32"
                if not os.path.isfile(source_profile_path(repo, prof)):
                    problems.append("%s: %s needs the test machine's bus-32 variant %s" % (family, rec, prof))
                    continue
            rows.append({"family": family, "profile": prof, "tp": tp, "recommended": rec})
    if in_table is False:
        problems.append("the '%s' section has no table" % SECTION)
    elif not rows and not problems:
        problems.append("the '%s' table has no family row" % SECTION)
    return rows, problems


TABLE = "### 3. Get a model"
FIRST_TEST = "minicpm5-2b-1card"


def _gib(cell):
    m = re.search(r"([\d.]+)\s*GiB", cell)
    return float(m.group(1)) if m else None


def _total(cell):
    """Return shipped throughput. A dagger marks a total measured with overrides."""
    m = None if "†" in cell else re.search(r"([\d,.]+)\s*total", cell)
    if not m:
        m = re.match(r"\s*([\d,.]+)", cell)
    try:
        return float(m.group(1).replace(",", "")) if m else None
    except ValueError:
        return None


def renamed_repos(repo):
    """{old name (casefolded): current name} from win/libexec/repo-aliases.json: a renamed Hugging Face
    repository is one model under both names, so README's row and a profile's fetch line match either way."""
    try:
        data = json.loads(Path(os.path.join(repo, "win", "libexec", "repo-aliases.json")).read_text(encoding="utf-8"))
        return {e["from"].casefold(): e["to"] for e in data.get("renamed", [])
                if isinstance(e, dict) and isinstance(e.get("from"), str) and isinstance(e.get("to"), str)}
    except (OSError, ValueError, AttributeError):
        return {}


def setup_list(repo):
    """What serve.ps1 -Setup suggests, as JSON-ready data: a quick first test, then README's recommended
    profiles with their tp, their download (every container file whose row names the profile, in GiB)
    and their best measured total at shipped settings; `suggested` names, per card count, the recommended profile with the best
    total speed (the fastest use of that many cards). Shipped in the package as
    libexec/brilliance/recommended.json (win/package.ps1)."""
    rows, problems = readme_smokes(repo)
    text = Path(os.path.join(repo, "README.md")).read_text(encoding="utf-8")
    sizes, files, repos = {}, {}, {}
    renamed = renamed_repos(repo)
    current = lambda name: renamed.get(name.casefold(), name).casefold()
    m = re.search(r"^%s\s*$(.*)" % re.escape(TABLE), text, re.MULTILINE | re.DOTALL)
    if m:
        in_table = False
        for line in m.group(1).splitlines():
            if not line.lstrip().startswith("|"):
                if in_table:
                    break
                continue
            in_table = True
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 4 or cells[0].startswith("Container") or set(cells[0]) <= set("-: "):
                continue
            g = _gib(cells[2])
            if g is None:
                continue
            for p in re.findall(r"`([A-Za-z0-9][A-Za-z0-9._-]*)`", cells[3]):
                sizes[p] = round(sizes.get(p, 0.0) + g, 2)
            fm = re.match(r"`([^`]+)`", cells[0])
            if fm:
                files[fm.group(1)] = g
            rm = re.search(r"\[`([^`]+/[^`]+)`\]", cells[1])
            if rm:
                repos.setdefault(current(rm.group(1)), []).append(g)
    else:
        problems.append("README has no '%s' section" % TABLE)
    speeds = {}
    m = re.search(r"^%s\s*$(.*)" % re.escape(SECTION), text, re.MULTILINE | re.DOTALL)
    head = None
    for line in (m.group(1).splitlines() if m else []):
        if not line.lstrip().startswith("|"):
            if head:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Model":
            head = cells
            continue
        if not head or set(cells[0]) <= set("-: "):
            continue
        for i, h in enumerate(head):
            cm = re.match(r"(\d+) cards?$", h)
            if cm and i < len(cells):
                speeds[(cells[0], int(cm.group(1)))] = _total(cells[i])
    def size_of(prof):
        """The table's figure for the profile, else the file its `# brilliance-fetch:` line names."""
        if prof in sizes:
            return sizes[prof]
        try:
            y = Path(os.path.join(repo, "win", "profiles", prof + ".yaml")).read_text(encoding="utf-8")
        except OSError:
            return None
        fm = re.search(r"^#\s*brilliance-fetch:\s*(\S+)\s+\S+(?:[ \t]+(\S+))?", y, re.MULTILINE)
        if not fm:
            return None
        if fm.group(2):
            return files.get(fm.group(2))
        one = repos.get(current(fm.group(1)), [])   # a repository of one container
        return one[0] if len(one) == 1 else None

    out, suggested, best = [], {}, {}
    for r in rows:
        e = {"family": r["family"], "profile": r["recommended"], "tp": r["tp"],
             "download_gib": size_of(r["recommended"]), "total_tok_s": speeds.get((r["family"], r["tp"]))}
        out.append(e)
        k = str(r["tp"])
        if e["total_tok_s"] is not None and (k not in best or e["total_tok_s"] > best[k]):
            best[k], suggested[k] = e["total_tok_s"], e["profile"]
    first = {"family": "MiniCPM5-2B", "profile": FIRST_TEST, "download_gib": sizes.get(FIRST_TEST)}
    if first["download_gib"] is None:
        problems.append("%s has no size in '%s'" % (FIRST_TEST, TABLE))
    return {"first_test": first, "recommended": out, "suggested": suggested}, problems


def main(argv):
    args = argv[1:]
    setup = "--setup" in args
    red = "--red" in args
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    args = [a for a in args if a not in ("--setup", "--red")]
    repo = args[0] if args else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if setup:
        data, problems = setup_list(repo)
        ok = not problems and data["recommended"]
    else:
        rows, problems = readme_smokes(repo, red=red)
        data = {"smokes": rows, "problems": problems}
        ok = not problems and rows
    text = json.dumps(data, indent=1) + "\n"
    if setup and problems:
        sys.stderr.write("".join("recommended_quants: %s\n" % p for p in problems))
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
