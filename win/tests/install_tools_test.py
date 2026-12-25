#!/usr/bin/env python3
"""The install tools' Python halves, offline:
  - win/tools/recommended_quants.py --setup (libexec/brilliance/recommended.json in the package, what
    serve.ps1 -Setup suggests): every recommended profile has a download size and a speed from
    README's tables, the first test is MiniCPM5-2B, and each card count's suggestion is the fastest;
  - the first test and every recommended profile pin their model download to a full commit id;
  - win/tools/scoop_manifest.py on a fixture assets folder: the version, URL and hash, the package
    one folder down, user\\ persisted, the checkver regex finding a release in GitHub's JSON, the
    autoupdate URL rebuilding the real one; a ZIP that does not match its .sha256, or has none,
    refused.

    python -I -B win/tests/install_tools_test.py [REPO]
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile

REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
failed = []


def check(ok, what):
    if not ok:
        failed.append(what)
        print("  FAIL " + what)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "win", "tools", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rq = load("recommended_quants")
check(rq._total("187.6 · 32 streams†: 1,296.1 total") == 187.6, "Setup ignores override totals")
check(rq._total("187.6 · 4 streams: 541.2 total") == 541.2, "Setup uses measured shipped totals")
check(rq._total("Run failed") is None, "a failed run cannot win Setup")
data, problems = rq.setup_list(REPO)
check(not problems, "setup_list has no problems: %s" % problems)
check(data["first_test"]["profile"] == "minicpm5-2b-1card" and data["first_test"]["download_gib"], "the first test: %s" % data["first_test"])
check(data["first_test"]["family"] == "MiniCPM5-2B", "the first test has a display name")
check(data["recommended"], "there are recommended profiles")
check([(e["tp"], e["download_gib"]) for e in data["recommended"] if e["profile"] == "relic-y2k-20b-iq8r-v4-1card"] == [(1, 19.80)],
      "Setup lists the single-card Relic conversion exactly once with its download size")
picks = {e["profile"]: (e["tp"], e["download_gib"]) for e in data["recommended"]}
# The package smoke test also names some profiles explicitly. Catch stale
# selections here, before compiling or unpacking the release ZIP.
with open(os.path.join(REPO, "win", "tools", "package-check.ps1"), encoding="utf-8") as f:
    setup_check = f.read().split("$recommendations = Join-Path", 1)[1].split("$quickStart =", 1)[0]
checked_picks = set(re.findall(r"'([a-z0-9][a-z0-9.-]*-[124]card[a-z0-9.-]*)'", setup_check))
check(bool(checked_picks) and checked_picks <= picks.keys(),
      "package-check must use current Setup picks, stale: %s" % sorted(checked_picks - picks.keys()))
for name, expected in {"nemochonk-nano-iq2r-xl-df2-1card": (1, 34.34),
                       "nemochonk-nano-ktq-next-m382-2card": (2, 50.56),
                       "nemochonk-flash-pruned-4card": (4, 160.46),
                       "deepseek41-4card-pearcenator-v2": (4, 236.20)}.items():
    check(picks.get(name) == expected, "Setup uses the verified model size for " + name)
check("nemosand-nano-2card" not in picks, "An unmeasured file stays available without a recommendation")
keys = {(e["family"], e["tp"]) for e in data["recommended"]}
# The support table and Setup must agree on every current recommendation.
with open(os.path.join(REPO, "win", "SUPPORT.md"), encoding="utf-8") as f:
    recommendations = f.read().split("### Recommended quant (one per model family)", 1)[1].split("### Speed card", 1)[0]
support_rates = {}
for line in recommendations.splitlines():
    if not line.startswith("| "):
        continue
    cells = [v.strip() for v in line.strip("|").split("|")]
    rates = {int(tp): float(value) for tp, value in re.findall(r"(\d+) cards? — ([\d.]+)", cells[3])}
    for name in re.findall(r"`([\w.-]+)`", cells[1]):
        support_rates[name] = rates.get(picks.get(name, (0,))[0])
check(support_rates == {e["profile"]: e["total_tok_s"] for e in data["recommended"]},
      "README, Setup and SUPPORT use the same profiles and 5,000-token rates")
with open(os.path.join(REPO, "win", "PREVIEW.md"), encoding="utf-8") as f:
    badges = {line.split("`")[1] for line in f if line.startswith("| `") and "**recommended**" in line.lower()}
check(badges == set(picks), "PREVIEW recommendation labels agree with Setup: %s" % sorted(badges ^ set(picks)))
with open(os.path.join(REPO, "README.md"), encoding="utf-8") as f:
    supported = f.read().split("## Supported models\n", 1)[1].split("\n## ", 1)[0]
labels = set(re.findall(r"`([\w.-]+)` \(\d+[^()\n]*\brecommended\b[^()\n]*\)", supported))
check(labels == set(picks), "README support labels agree with Setup: %s" % sorted(labels ^ set(picks)))
check(len(keys) == len(data["recommended"]), "One recommendation per family and card count")
for e in data["recommended"]:
    check(e["download_gib"] and e["download_gib"] > 0, "%s has a download size" % e["profile"])
    check((e["total_tok_s"] or 0) > 0, "%s has a measured speed" % e["profile"])
    check(os.path.isfile(os.path.join(REPO, "win", "profiles", e["profile"] + ".yaml")), "%s is a profile" % e["profile"])
for k, prof in data["suggested"].items():
    same = [e for e in data["recommended"] if str(e["tp"]) == k]
    pick = [e for e in same if e["profile"] == prof]
    check(len(pick) == 1, "the %s-card suggestion %s is recommended for %s cards" % (k, prof, k))
    if pick:
        check(pick[0]["total_tok_s"] == max(e["total_tok_s"] for e in same if e["total_tok_s"] is not None), "the %s-card suggestion is the fastest" % k)
check(set(data["suggested"]) >= {"1", "2", "4"}, "a suggestion for 1, 2 and 4 cards: %s" % data["suggested"])

# Each setup profile downloads the container tested with it (the hand-joined ones aside): one model `# brilliance-fetch:` line
# whose revision is a full commit id, never a branch such as `main` (serve.ps1 -Fetch and the desktop app
# both download from that line).
FETCH_LINE = re.compile(r"^\s*#\s*brilliance-fetch\s*:\s*(\S+)\s+(\S+)", re.MULTILINE)
smokes, smoke_problems = rq.readme_smokes(REPO)
check(not smoke_problems and smokes, "README's recommended list reads: %s" % smoke_problems)
for prof in sorted({r["recommended"] for r in smokes} | {data["first_test"]["profile"]}):
    with open(os.path.join(REPO, "win", "profiles", prof + ".yaml"), encoding="utf-8-sig") as f:
        lines = FETCH_LINE.findall(f.read())
    check(len(lines) == 1, "%s has one brilliance-fetch line: %s" % (prof, lines))
    check(all(re.fullmatch(r"[0-9a-f]{40}", rev) for _, rev in lines),
          "%s fetches at a full commit id, not a branch: %s" % (prof, lines))

# Keep the comparison profiles usable without letting them replace the suggested profiles.
recommended = {e["profile"] for e in data["recommended"]}
check(not any(n.endswith("-b32") for n in recommended), "setup lists only portable profiles")


def settings(name):
    with open(os.path.join(REPO, "win", "profiles", name + ".yaml"), encoding="utf-8") as f:
        return [line.rstrip() for line in f if line.strip() and not line.lstrip().startswith("#")]


def check_pair(default, suffix, key, value, previous):
    control = default + suffix
    alternate = default in {"qwen4-35b-2card-df2", "hy4-2card-m300", "ling-sante-w4a8-2card", "ernie55-u21-2card"}
    check((default in recommended) != alternate and control not in recommended, "Setup status for " + default)
    current, old = settings(default), settings(control)
    field = "    " + key + ": "
    after = [] if value is None else [field + value]
    check([s for s in current if s.startswith(field)] == after, default + " " + key)
    # Omitted keys use the engine default.
    before = [] if previous is None else [field + previous]
    check([s for s in old if s.startswith(field)] == before, control + " " + key)
    check([s for s in current if not s.startswith(field)] == [s for s in old if not s.startswith(field)],
          control + " matches every other setting")


for default in ("nemotron-bolt-e4b-i8g-1card", "nemotron-bolt-74b-2card", "qwen4-35b-2card-df2"):
    check_pair(default, "-fixed", "draft-window", "adaptive", "fixed")
check_pair("ornith-1.5-35b-1card", "-depth3", "num-speculative-tokens", "2", "3")
# These names predate the promotion of the faster settings to the defaults.
check_pair("flashnext-2card", "-depth3", "draft-depth-max", None, None)
check_pair("ling-sante-exl3-m300-2card", "-depth2", "num-speculative-tokens", "2", "2")
check_pair("ling-sante-w4a8-2card", "-depth2", "num-speculative-tokens", "2", "2")
for profile in ("hy4-4card-m410", "hy4-2card-m300", "hy4-2card-m300-batch2048"):
    lines = settings(profile)
    check("    vision-tower-placement: ram" in lines and "    mm-max-patches: 4096" in lines,
          profile + " serves the native vision tower from RAM")
check_pair("hy4-2card-m300", "-verify3", "draft-depth-lawless", None, "3")
check_pair("hy4-2card-m300-batch2048", "-verify3", "draft-depth-lawless", None, "3")
check_pair("ernie55-u21-2card", "-verify3", "draft-depth-lawless", None, "3")

sm = load("scoop_manifest")
base = os.environ.get("RAD_TEST_TMPDIR") or tempfile.gettempdir()
os.makedirs(base, exist_ok=True)
tmp = tempfile.mkdtemp(prefix="brl-install-tools-", dir=base)
try:
    assets = os.path.join(tmp, "assets-0.4.2")
    os.makedirs(assets)
    name = "Brilliance-0.4.2-abcdef1-win64.zip"
    body = b"PK fixture bytes"
    with open(os.path.join(assets, name), "wb") as f:
        f.write(body)
    h = hashlib.sha256(body).hexdigest()
    with open(os.path.join(assets, name + ".sha256"), "w", newline="\n") as f:
        f.write("%s  %s\n" % (h, name))
    with open(os.path.join(assets, "brilliance-ffmpeg-8.1.3-win64-lgpl-20261118.zip"), "wb") as f:
        f.write(b"other asset")
    out = os.path.join(tmp, "scoop", "brilliance.json")
    rc = sm.main(["scoop_manifest.py", "--assets", assets, "--out", out])
    check(rc == 0 and os.path.isfile(out), "the manifest is written (rc %s)" % rc)
    raw = open(out, "rb").read()
    check(not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw, "UTF-8 without a BOM, LF")
    m = json.loads(raw.decode("utf-8"))
    url = "https://github.com/adamczhang/Brilliance/releases/download/v0.4.2/" + name
    a64 = m["architecture"]["64bit"]
    check(m["version"] == "0.4.2" and a64["url"] == url and a64["hash"] == h, "version, URL and hash: %s" % a64)
    check(m["extract_to"] == "Brilliance", "the package one folder down, apart from Scoop's manifest.json")
    check(m["persist"] == "Brilliance\\user", "user\\ persisted: %s" % m["persist"])
    check(m["bin"] == [["Brilliance\\serve.ps1", "brilliance"]], "the brilliance command: %s" % m["bin"])
    check(any("brilliance -Setup" in n for n in m["notes"]), "the notes point at -Setup")
    # checkver's regex is .NET's; Python spells a named group (?P<...>).
    rx = re.compile(m["checkver"]["regex"].replace("(?<", "(?P<"))
    api = json.dumps({"tag_name": "v0.4.3", "assets": [{"browser_download_url": "https://github.com/adamczhang/Brilliance/releases/download/v0.4.3/Brilliance-0.4.3-1234abc-win64.zip"},
                                                        {"browser_download_url": "https://github.com/adamczhang/Brilliance/releases/download/v0.4.3/Brilliance-0.4.3-1234abc-win64.zip.sha256"}]})
    cm = rx.search(api)
    check(cm and cm.group("version") == "0.4.3" and cm.group("sha") == "1234abc", "checkver finds the release in GitHub's JSON")
    au = m["autoupdate"]["architecture"]["64bit"]
    rebuilt = au["url"].replace("$version", cm.group("version")).replace("$matchSha", cm.group("sha")) if cm else ""
    check(rebuilt == "https://github.com/adamczhang/Brilliance/releases/download/v0.4.3/Brilliance-0.4.3-1234abc-win64.zip", "autoupdate rebuilds the URL: %s" % rebuilt)
    check(au["hash"] == {"url": "$url.sha256"}, "autoupdate's hash from the .sha256")
    # Refusals.
    with open(os.path.join(assets, name + ".sha256"), "w", newline="\n") as f:
        f.write("%s  %s\n" % ("0" * 64, name))
    check(sm.main(["scoop_manifest.py", "--assets", assets, "--out", out + ".bad"]) == 1 and not os.path.exists(out + ".bad"), "a mismatch is refused")
    os.remove(os.path.join(assets, name + ".sha256"))
    check(sm.main(["scoop_manifest.py", "--assets", assets, "--out", out + ".bad"]) == 1, "a missing .sha256 is refused")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

if failed:
    print("install_tools_test: %d checks failed" % len(failed))
    sys.exit(1)
print("install_tools_test: all checks passed")
