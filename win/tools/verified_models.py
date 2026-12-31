"""Maintain the reviewed Windows registry offline. Run with python -I -B.

  win/tools/verified_models.py --check
  win/tools/verified_models.py --proofs PATH_TO_PROOF_DIRECTORY --date 2026-12-28 --hardware R9700
  win/tools/verified_models.py --proofs PATH_TO_PROOF_DIRECTORY --date 2026-12-29 --hardware R9700 --rechecked

With proofs, review the diff first. Repeat with --write to merge, then --check
to verify the same evidence is represented. Retain the package manifest, profiles
and model catalog, inventory, coverage, proofs, verified routes and run receipts.
For the December 29 refresh retain plan.json and local/new.json. --rechecked
also imports the three live repeats from rechecked/ under their own build.
Only those data files are read. No scanning, serving, model I/O or network.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import sys

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
from catalog import FETCH, parse_model_catalog
from verified_models import identity, matches_profile, require, token, validate

REGISTRY = WIN / "libexec" / "verified-models.json"

# Reviewed exceptions where the filename in the proof is not a published
# artifact, or the tested YAML does not pin this file. Never guess from a stem.
CONVERSIONS = {
    "google/embeddinggemma-2/embeddinggemma2-bf16.rad": "google/embeddinggemma-2",
    "mistralai/Ministral-3-3B-Instruct-2512-rad/ministral3-3b-vision-bf16.rad":
        "mistralai/Ministral-3-3B-Instruct-2512-BF16",
    "stabilityai/stable-diffusion-xl-base-1.0/sdxl-base-1.0-bf16.rad": "stabilityai/stable-diffusion-xl-base-1.0",
}
# Public pins independently recorded in the model library. M450 used the M500
# profile with a file override. Its revision and digest are entirely different.
M450 = "keptn/muse-glimmer-1.5-30b-ktq/muse-glimmer-1.5-30b-ktq-v1-m450-tp1.rad"
HY_KTQ = "Dyluhn/Hy4.1-flash-KTQ-3.5bpw-radiance/hy41-flash-ktq-m350.rad"

# The reviewed staging summary binds the eleven physical files to sizes,
# digests and (for Hub transfers) revisions. Never follow its receipt paths.
STAGING_SHA256 = "7b486d42d2903e823f6b3c26a9254adad1c69ddc08468f01f90be60ec22bd85f"
STAGED_NAMES = {
    "nvme0": "Qwen4 35B A3B KTQ M464 DFlash2",
    "nvme1": "Muse Glimmer 1.5 30B IQ8R",
    "nvme2": "Nemotron 3.5 Bolt E4B A4",
    "nvme3": "Muse Glimmer 1.5 30B KTQ H700",
    "nvme4": "NemoChonk Flash 422B IQ8R",
    "nvme5": "Hy4.1 Flash INT4 DFly2.1",
    "nvme6": "Qwen4 35B A3B IQ2R V4 DFlash2 1215",
    "nvme7": "Muse Glimmer 1.5 30B IQ4R",
    "nvme8": "Nemotron 3.5 Embed 1B BF16",
    "nvme9": "Nemotron 3.5 Embed 8B KTQ M488",
    "nvme10": "Nemotron 3.5 Bolt E4B EXL3 6.0 bpw",
}
RECHECKED = {"nvme6", "nvme9", "nvme10"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hub_path(path):
    """Hub-relative path from either a legacy <drive>:/models/hf/... or portable brl://hf/... location."""
    match = re.fullmatch(r"(?:[A-Za-z]:/models/hf/|brl://hf/)(.+)", path.replace("\\", "/"))
    require(match and all(token(p) for p in match[1].split("/")), "Review unexpected model location")
    return match[1]


def receipt(folder, row, route):
    case, job = row["id"], row["job"]
    require(token(case) and token(job) and row["evidence"] == f"runs/{job}/{case}", "Invalid receipt path")
    base = folder / row["evidence"]
    arm, proof = read(base / "arm.json"), read(base / "proof.json")
    spec = arm["spec"]
    require(row["passed"] is row["original_result"] is row["exit0"] is True and row["errors"] == []
            and arm["pass"] is arm["stopped"] is arm["exit0"] is True and arm["client"] == 0
            and arm["guard"]["tripped"] is False and arm["problems"] == []
            and proof["failed"] == [] and route["errors"] == [], f"Unsuccessful receipt {case}")
    require(arm["job"] == job and all(row[k] == spec[k] == route[k] for k in ("id", "file", "profile", "provider"))
            and row["kind"] == spec["kind"] == proof["kind"] and spec["model"] == proof["model"]
            and row["reader"] == spec["dll"] and row["extensions"] == spec["required"]
            and row["buses"] == spec["buses"] and set(row["buses"].split(",")) == set(route["buses"])
            and spec["cards"] == len(set(route["buses"])), f"Conflicting launch details {case}")
    if spec["override"]:
        require(hub_path(spec["override"]) == hub_path(row["file"]), f"Conflicting override {case}")
    require({hub_path(x) for x in route["model"]} == {hub_path(row["file"])}
            and set(route["claims"]) == {row["reader"]}
            and {x.split("/")[-1] for x in route["observed"] if "/architectures/" in x} == {row["reader"] + ".dll"}
            and any(x.endswith("/ktqi.dll") for x in route["observed"]) == (row["provider"] == "ktq"),
            f"Conflicting model or reader {case}")
    # In particular a stale summary must not turn a required-tool retry into
    # a successful automatic selection by omitting tool-required.json.
    tests = set(row["tests"])
    known = ("proof", "chat1", "chat2", "tool", "tool-required", "tool-weather", "vision", "video-red", "video-blue")
    require(tests == {t for t in known if (base / (t + ".json")).is_file()}, f"Test list mismatch {case}")
    if row["kind"] == "chat":
        require({"chat1", "chat2"} <= tests and bool(spec["tools"]) == ("tool" in tests)
                and bool(spec["picture"]) == ("vision" in tests), f"Incomplete chat checks {case}")
    else:
        require(len(proof["results"]) == 2 and all(x["passed"] is True for x in proof["results"]),
                f"Incomplete behavior checks {case}")
    return spec


def launch(row, spec, manifest, day, hardware):
    tests = set(row["tests"])
    checks = ["classification" if spec["model"] == "guard" else row["kind"]]
    limits = []
    if spec["tools"]:
        if "tool-required" in tests:
            checks.append("required tool")
            limits.append("Automatic tool selection failed in this run. Required selection passed.")
        else:
            checks.append("automatic tool")
            if "tool-weather" in tests:
                limits.append("Automatic tool selection passed on retry.")
    if spec["picture"]:
        checks.append("picture")
    if {"video-red", "video-blue"} <= tests:
        checks.append("two video orders")
        if "no_think" in row["notes"]:
            limits.append("Tool and video probes used no_think.")
    mode = "profile"
    if spec.get("custom"):
        mode = "custom"
        if "12 GiB optional expert RAM" in row["notes"]:
            limits.append("Adjusted profile used 12 GiB of expert RAM with file fallback.")
        elif "Whole experts" in row["notes"] and "30 GiB" in row["notes"]:
            limits.append("Adjusted profile used whole experts and a 30 GiB pinned pool with file fallback.")
        elif row["id"] == "hcbf":
            limits.append("Custom HC-Cascade profile used the BF16 adapter.")
        else:
            limits.append("Tested with a custom profile.")
    elif spec["override"]:
        mode = "override" if row["profile"] else "local"
        limits.append("Tested with a local model override." if row["profile"] else "Loaded directly from a folder.")
    if row["id"] == "hc":
        limits.append("HC-Cascade used the FP32 adapter.")
    if row["id"] == "nvme4":
        limits.append("One text session with disk fallback. Vision and drafting were disabled.")
    if row["id"] == "nvme5":
        limits.append("Used disk Engram, vision in RAM and thinking off.")
    digest = manifest["files"][f"profiles/{row['profile']}.yaml"] if mode == "profile" else None
    return dict(case=row["id"], date=day, build=manifest["source_commit"], edition=manifest["edition"],
                hardware=hardware, profile=row["profile"], profile_sha256=digest, mode=mode, provider=row["provider"],
                version=manifest["components"]["provider_versions"][row["provider"]], reader=row["reader"],
                extensions=row["extensions"], buses=list(map(int, row["buses"].split(","))), ppc=spec["ppc"],
                checks=checks, limitations=limits, result="pass")


def model_record(local, size, runs, pkg, metadata, files, staged=None):
    owner, name, *parts = local.split("/")
    repo, filename = owner + "/" + name, "/".join(parts)
    source = "rad" if filename else "checkpoint"
    limits, pins, hashes, offers = [], set(), set(), []
    if staged:
        require(hub_path(staged["file"]) == local and staged["size"] == size
                and all(r["case"] == staged["id"] for r in runs), "Staging identity mismatch")
        hashes.add(staged["staging_sha256"])
        if staged["source"] == "Hub":
            pins.add(staged["revision"])
    for run in runs:
        profile = run["profile"]
        require(not profile or token(profile), "Unsafe profile name")
        key = f"profiles/{profile}.yaml"
        if key not in files:
            require(run["mode"] in ("local", "custom"), "Missing tested profile")
            continue
        raw = (pkg / key).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == files[key], f"Modified profile {profile}")
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        fetch = [m.groups()[1:] for m in FETCH.finditer(text) if not m["kind"]]
        if staged and run["mode"] == "override":
            # A different file's preset supplies settings only. For Hy4.1 the
            # joined public checksum matches our local name (tracker/2026.12.25.md).
            if staged["id"] == "nvme5":
                require(hashes == {"639d44c67f7b5b3793732d42ffef8c1eaede502dc69f5cfb77fbe3483a8ce7e5"}
                        and fetch == [("dad-vibes/Hy4.1-Flash-INT4-W4A8-FP8-rad-DFLY2",
                                       "33ce285c5efb83f2dd819afb6ad4d589d76ae9ff",
                                       "Hy4.1-Flash-INT4-W4A8-FP8-Radiance-DFLY2.rad", None)],
                        "Review Hy4.1 joined file")
                repo, revision, filename, _ = fetch[0]
                pins.add(revision)
                limits = ["Local file matches the joined file from the 21 published parts."]
            else:
                require(staged["source"] == "Hub", "Unreviewed staged override")
            continue
        if local in CONVERSIONS:
            repo, source = CONVERSIONS[local], "conversion"
            limits = ["Locally converted RAD. The link opens the source checkpoint."]
            continue
        if local == M450:
            require(size == 25479135232 and run["mode"] == "override", "Review M450 override")
            pins.add("bf2c21ea870f4a6e978609d59a2ce56e47d50bdc")
            hashes.add("8f8f018546574e854b7af7f2df2a99814a87615ad776d7c86a83b560f9756d4d")
            limits = ["The built-in profile fetches M500. This run used M450."]
            continue
        if fetch:
            (remote, revision, target, archived), = fetch
            require(repo == remote, f"Review repository mismatch for {profile}")
            target = target or filename
            download = dict(repo=repo, revision=revision, file=target)
            prefix = metadata.versioned_dir(download)
            require("/".join(parts) == (prefix + "/" if prefix else "") + target,
                    f"Review filename mismatch for {profile}")
            filename = target
            pins.add(revision)
            exact = [x for x in metadata.downloads if identity(x) == identity(download)]
            for item in exact:
                require(item["bytes"] == size, f"Catalog size mismatch for {profile}")
                if item.get("sha256"):
                    hashes.add(item["sha256"])
            if archived:
                limits = ["The source repository is archived. Use a local copy."]
            elif run["mode"] == "profile" and fetch[0][2] == (filename or None):
                offers.append(profile)
        else:
            documented = re.search(r"^# The model file: (\S+) on Hugging Face \(revision ([0-9a-f]+)\)", text, re.M)
            if documented:
                require(documented[1] == repo and filename in text, "Review documented source")
                pins.add(documented[2])
        if re.search(r"^# .*repository is gated\b", text, re.M | re.I):
            limits = ["Gated repository. Accept the license on Hugging Face before downloading."]
        if filename and filename in text:
            hashes.update(re.findall(r"SHA-256:?\s*(?:#\s*)?([0-9a-f]{64})\b", text))
    if local == HY_KTQ and pins == {"bbfe74f8c95c39353072cc727fd380566df14641"}:
        hashes.add("dd3d9f143b5e419bc589f2e9499bfeb76310c1b4989025679b91acb2a6a6f21c")
    if (local == "gostar77/ernie-5.5-flash-iq8r-dspark-radiance/ernie55-iq3rs-iq8r-h8-dspark-experimental.rad"
            and pins == {"c5ed006bd22b94e3162513807f0399b931117da0"}):
        # The matching non-PPC DSpark profile records this digest.
        hashes.add("61900ebb87f1a589e04073eaf05aaad6c9c9dce5a532a696a22cc6a9c7d7afbd")
    if filename.endswith("-v1-next-m382.rad") and all(len(r["buses"]) == 4 for r in runs):
        limits.append("Verified on four cards only. An earlier two-card run stalled.")
    if local == "nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3":
        pins.add("8fdc246b")
    require(len(pins) <= 1 and len(hashes) <= 1, f"Conflicting pins for {local}")
    model = dict(name=Path(filename).stem if filename else name, repo=repo, file=filename, source=source,
                 revision=next(iter(pins), None), bytes=size, sha256=next(iter(hashes), None),
                 limitations=limits, download_profile=offers[0] if offers else None, runs=runs)
    if staged:
        model["name"] = STAGED_NAMES[staged["id"]]
        if staged["id"] == "nvme0":
            limits.append("A later file with this name differs. Check the SHA-256 before use.")
    if offers:
        require(matches_profile(pkg, model), f"Profile mismatch for {local}")
    return model


def import_proofs(folder, day, hardware, rechecked=False):
    proofs = read(folder / "proofs.json")
    require(proofs["missing"] == [], "Incomplete evidence")
    staged, plan = {}, None
    if rechecked or any(row["id"] in STAGED_NAMES for row in proofs["latest"]):
        raw = (folder / "local/new.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == STAGING_SHA256, "Review changed staging summary")
        staged = {x["id"]: x for x in json.loads(raw)["models"]}
        plan = read(folder / "plan.json")
        require(staged.keys() == STAGED_NAMES.keys() <= plan.keys(), "Incomplete staging evidence")
    batch = import_batch(folder, day, hardware, proofs, staged, plan)
    if not rechecked:
        return batch
    # The corrected package repeated three live loads. The remaining resolver
    # comparisons are not launch receipts and must never inherit a new build.
    repeat = folder / "rechecked"
    require(read(repeat / "plan.json") == plan, "Changed recheck plan")
    subset = import_batch(repeat, day, hardware, read(repeat / "proofs.json"), staged, plan, RECHECKED)
    full = {r["case"]: (identity(m), r) for m in batch["models"] for r in m["runs"]}
    for model in subset["models"]:
        for run in model["runs"]:
            key, prior = full[run["case"]]
            require(identity(model) == key and run["build"] != prior["build"]
                    and run == dict(prior, build=run["build"]), "Conflicting recheck")
    return merge(batch, subset)


def import_batch(folder, day, hardware, proofs, staged, plan, subset=None):
    pkg = folder / "pkg"
    manifest = read(pkg / "MANIFEST.json")
    metadata = parse_model_catalog(read(pkg / "libexec/brilliance/model-catalog.json"))
    verified = read(folder / "verified.json")
    routes = {r["id"]: r for r in verified["routes"]}
    require(metadata and manifest["source_dirty"] is False and verified["other"] == []
            and len(routes) == len(verified["routes"]) == len(proofs["latest"]) > 0, "Incomplete evidence")
    if plan is not None:
        expected = subset if subset is not None else plan.keys()
        require(routes.keys() == expected and sorted(proofs["missing"]) == sorted(plan.keys() - expected)
                and proofs["attempts"].keys() == expected, "Incomplete planned launches")
    models = {}
    for row in proofs["latest"]:
        if "attempts" in proofs:
            require(proofs["attempts"][row["id"]] and proofs["attempts"][row["id"]][-1] == row,
                    "Latest result disagrees with attempt history")
        spec = receipt(folder, row, routes.pop(row["id"]))
        if plan is not None:
            require(spec == plan[row["id"]], "Launch differs from plan")
        models.setdefault(row["file"], []).append(launch(row, spec, manifest, day, hardware))
    inventory = {item["file"]: item["size"] for item in read(folder / "inventory.json")}
    covered = set()
    for item in read(folder / "coverage.json"):
        if item["role"] == "RAD" or item["role"].endswith(" checkpoint"):
            if subset is not None and item["case"] in proofs["missing"]:
                require(item["status"] == "Pending", "Unproven recheck coverage")
                continue
            path = item["file"]
            # The harness checked junction identity. Native checkpoints can be
            # served via a different drive letter from the scanned shards.
            location = hub_path(path)
            matches = [f for f in models if location == hub_path(f) or location.startswith(hub_path(f) + "/")]
            require(item["status"] == "Pass" and path in inventory and len(matches) == 1
                    and item["case"] in {r["case"] for r in models[matches[0]]}, "Coverage mismatch")
            covered.add(matches[0])
    require(covered == models.keys(), "Missing inventory coverage")
    records = [model_record(hub_path(f), inventory[f] if f.endswith(".rad") else None, runs, pkg,
                            metadata, manifest["files"], staged.get(runs[0]["case"])) for f, runs in models.items()]
    return validate({"schema": 1, "models": records})


def merge(previous, incoming):
    """Keep other batches. Replace only the same dated build, edition and case."""
    models = {identity(m): m for m in previous["models"]}
    for m in incoming["models"]:
        old = models.get(identity(m))
        if old:
            require((m["sha256"], m["bytes"]) == (old["sha256"], old["bytes"]), "Changed file identity")
            m["name"] = old["name"]
            runs = {(r["date"], r["build"], r["edition"], r["case"]): r for r in old["runs"] + m["runs"]}
            m["runs"] = list(runs.values())
        models[identity(m)] = m
    return validate({"schema": 1, "models": sorted(models.values(), key=lambda m: m["name"].casefold())})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proofs", type=Path)
    parser.add_argument("--date")
    parser.add_argument("--hardware")
    parser.add_argument("--rechecked", action="store_true", help="Include the reviewed three-case repeat")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.proofs and not (args.date and args.hardware) or (args.write or args.rechecked) and not args.proofs:
        parser.error("Import requires --proofs DIR --date YYYY-MM-DD --hardware CARD")
    before = REGISTRY.read_text(encoding="utf-8") if REGISTRY.exists() else ""
    data = validate(json.loads(before)) if before else {"schema": 1, "models": []}
    if args.proofs:
        data = merge(data, import_proofs(args.proofs, args.date, args.hardware, args.rechecked))
    require(data["models"], "Empty registry")
    for model in data["models"]:
        if model["download_profile"]:
            require(matches_profile(WIN, model), f"Stale download for {model['name']}")
    after = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    print(f"{len(data['models'])} inputs, {sum(len(m['runs']) for m in data['models'])} launches")
    if args.write:
        REGISTRY.write_text(after, encoding="utf-8", newline="\n")
    elif after != before:
        sys.stdout.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True)))
        return int(args.check)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as error:
        sys.exit(f"Registry review failed: {error}")
