#!/usr/bin/env python3
"""The install tools' Python halves, offline:
  - win/tools/recommended_quants.py --setup (libexec/brilliance/recommended.json in the package, what
    serve.ps1 -Setup suggests): every recommended profile has a download size and a speed from
    README's tables, the first test is MiniCPM5-2B, and each card count's suggestion is the fastest;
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
data, problems = rq.setup_list(REPO)
check(not problems, "setup_list has no problems: %s" % problems)
check(data["first_test"]["profile"] == "minicpm5-2b-1card" and data["first_test"]["download_gib"], "the first test: %s" % data["first_test"])
check(data["first_test"]["family"] == "MiniCPM5-2B", "the first test has a display name")
check(data["recommended"], "there are recommended profiles")
for e in data["recommended"]:
    check(e["download_gib"] and e["download_gib"] > 0, "%s has a download size" % e["profile"])
    check(e["total_tok_s"] is not None, "%s has a speed" % e["profile"])
    check(os.path.isfile(os.path.join(REPO, "win", "profiles", e["profile"] + ".yaml")), "%s is a profile" % e["profile"])
for k, prof in data["suggested"].items():
    same = [e for e in data["recommended"] if str(e["tp"]) == k]
    pick = [e for e in same if e["profile"] == prof]
    check(len(pick) == 1, "the %s-card suggestion %s is recommended for %s cards" % (k, prof, k))
    if pick:
        check(pick[0]["total_tok_s"] == max(e["total_tok_s"] for e in same), "the %s-card suggestion is the fastest" % k)
check(set(data["suggested"]) >= {"1", "2", "4"}, "a suggestion for 1, 2 and 4 cards: %s" % data["suggested"])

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
