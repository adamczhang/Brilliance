#!/usr/bin/env python3
"""A Scoop manifest for a Brilliance release, generated from the release's assets (release step 5).

    python -I win/tools/scoop_manifest.py --assets DIR [--out FILE]

DIR is the release's assets folder (what the release uploads to GitHub): it holds
exactly one Brilliance-<ver>-<sha>-win64-full.zip and its .sha256 (sha256sum format).
Scoop ignores Server and the plain -win64.zip legacy bootstrap. The manifest takes
the version from the name, the URL GitHub will serve it from, and the hash from the .sha256, after
checking the ZIP against it. Nothing is published: where the bucket lives is decided separately.

What the manifest does in Scoop:
  - extract_to "Brilliance": the package one folder down, because Scoop writes its own manifest.json
    into apps\\brilliance\\<version>\\, which on Windows is the same file as the package's MANIFEST.json;
  - persist "Brilliance\\user": user\\profiles and user\\settings.json stay across updates;
  - bin: a "brilliance" command that runs serve.ps1 (brilliance -Setup, brilliance <profile> -Fetch);
  - checkver and autoupdate: the newest release from GitHub's API, its URL and its .sha256;
  - notes: run "brilliance -Setup" first; "scoop update brilliance" updates (serve.ps1 -Update
    refuses under Scoop and says so).
Standard library only. Exit 0 with the manifest written, 1 on a problem.
"""
import hashlib
import json
import os
import re
import sys

REPO = "adamczhang/Brilliance"
ZIP_RE = re.compile(r"^Brilliance-(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)-([0-9a-f]{7,40})-win64-full\.zip$")
CHECKVER_REGEX = r'/download/v(?<version>[\d.]+)/Brilliance-[\d.]+-(?<sha>[0-9a-f]{7,40})-win64-full\.zip(?="|$)'


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest_for(assets):
    """(manifest, problems) for the assets folder."""
    problems = []
    zips = sorted(n for n in os.listdir(assets) if ZIP_RE.match(n))
    if len(zips) != 1:
        return None, ["%s holds %d Brilliance-<ver>-<sha>-win64-full.zip files; one is needed" % (assets, len(zips))]
    name = zips[0]
    m = ZIP_RE.match(name)
    version = m.group(1)
    sha_path = os.path.join(assets, name + ".sha256")
    if not os.path.isfile(sha_path):
        return None, ["%s.sha256 is missing; the manifest's hash comes from it" % name]
    text = open(sha_path, encoding="utf-8").read()
    sm = re.match(r"\s*([0-9a-f]{64})(?:\s+\*?(\S+))?", text)
    if not sm:
        return None, ["%s.sha256 holds no lowercase SHA-256" % name]
    if sm.group(2) and sm.group(2) != name:
        problems.append("%s.sha256 names %s" % (name, sm.group(2)))
    got = sha256(os.path.join(assets, name))
    if got != sm.group(1):
        problems.append("%s's SHA-256 is %s; its .sha256 says %s" % (name, got, sm.group(1)))
    url = "https://github.com/%s/releases/download/v%s/%s" % (REPO, version, name)
    man = {
        "version": version,
        "description": "Brilliance: the Radiance local inference server for Windows, on AMD Radeon AI PRO R9700 (gfx1201) cards",
        "homepage": "https://github.com/%s" % REPO,
        "license": "Apache-2.0",
        "notes": [
            "Open Brilliance/Brilliance Desktop.exe for the desktop app. Read Brilliance/README.txt and the guides in Brilliance/docs/.",
            "Open Brilliance/Brilliance Server.cmd for the production API profile list.",
            "Run 'brilliance -Setup' to save your model folder and cards, then 'brilliance <profile> -Fetch'.",
            "Your own profiles go in $persist_dir\\Brilliance\\user\\profiles; settings in $persist_dir\\Brilliance\\user\\settings.json. Both stay across updates.",
            "Update with 'scoop update brilliance' (serve.ps1 -Update is for unzipped installs).",
        ],
        "architecture": {"64bit": {"url": url, "hash": sm.group(1)}},
        "extract_to": "Brilliance",
        "bin": [["Brilliance\\serve.ps1", "brilliance"]],
        "persist": "Brilliance\\user",
        "checkver": {"url": "https://api.github.com/repos/%s/releases/latest" % REPO, "regex": CHECKVER_REGEX},
        "autoupdate": {"architecture": {"64bit": {
            "url": "https://github.com/%s/releases/download/v$version/Brilliance-$version-$matchSha-win64-full.zip" % REPO,
            "hash": {"url": "$url.sha256"}}}},
    }
    return man, problems


def main(argv):
    args = argv[1:]
    def opt(k):
        if k in args:
            i = args.index(k)
            if i + 1 < len(args):
                return args[i + 1]
        return None
    assets, out = opt("--assets"), opt("--out")
    if not assets or not os.path.isdir(assets):
        sys.stderr.write("usage: scoop_manifest.py --assets DIR [--out FILE]\n")
        return 1
    man, problems = manifest_for(assets)
    for p in problems:
        sys.stderr.write("scoop_manifest: %s\n" % p)
    if man is None or problems:
        return 1
    text = json.dumps(man, indent=4) + "\n"
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("scoop_manifest: wrote %s (Brilliance %s)" % (out, man["version"]))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
