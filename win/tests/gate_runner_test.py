#!/usr/bin/env python3
"""win/tools/gate_runner.py with fixture candidates: pass, fail, skip and carryover paths.

    python -I win/tests/gate_runner_test.py [--tmp DIR]

Builds small fixture packages (a ZIP with MANIFEST.json, its unpack, logs, check plug-ins and
criteria files) in a fresh folder under --tmp (default: RAD_TEST_TMPDIR, else the build's tmp beside
this checkout), runs the runner on them as a child process, and reads the evidence record it writes.
No GPU, no server, no network. Prints "ok"/"FAIL" per check; exit 0 when every check passed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(os.path.dirname(HERE), "tools", "gate_runner.py")
FAILS = []


def check(what, cond, detail=""):
    if cond:
        print("  ok    " + what)
    else:
        FAILS.append(what)
        print("  FAIL  %s%s" % (what, ": " + detail if detail else ""))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def wjson(path, obj):
    return write(path, json.dumps(obj, indent=2))


COMMIT = "1234567abcdef0123456789abcdef0123456789a"
OLD_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"


def make_candidate(root, commit=COMMIT, version="9.9.9-test", tamper=False, sidecar=True):
    """A ZIP shaped like a package: <name>/MANIFEST.json and a few files; and its unpack."""
    name = "Brilliance-%s-%s-win64" % (version, commit[:7])
    files = {"bin/radiance.exe": b"not really an exe\n", "serve.ps1": b"# launcher\n",
             "share/doc/radiance/NOTICE": b"notice\n"}
    manifest = {"package": name, "brilliance": version, "source_commit": commit, "source_dirty": False,
                "upstream": "radiance v0.0.0 test",
                "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    mraw = json.dumps(manifest, indent=2).encode()
    os.makedirs(root, exist_ok=True)
    zpath = os.path.join(root, name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(name + "/" + k, v + (b"tampered" if tamper and k == "serve.ps1" else b""))
        z.writestr(name + "/MANIFEST.json", mraw)
    pkg = os.path.join(root, "pkg")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(pkg)
    pkg = os.path.join(pkg, name)
    digest = hashlib.sha256(open(zpath, "rb").read()).hexdigest()
    if sidecar:
        write(zpath + ".sha256", "%s  %s\n" % (digest, os.path.basename(zpath)))
    return zpath, pkg, digest


PY = sys.executable


def cmd_gate(gid, script, judge, **kw):
    g = {"id": gid, "title": gid, "kind": "command", "class": "C", "argv": [PY, "-I", "-c", script],
         "judge": judge}
    g.update(kw)
    return g


SUITE_LOG = """Test project
100% tests passed out of 12

The following tests did not run:
\t 48 - host_experts_test (Skipped)
\t 85 - vhead_test (Skipped)
"""


def base_plan(extra):
    return {"schema": "brilliance-gate-plan/1", "name": "fixture",
            "gates": [{"id": "identity", "kind": "identity", "title": "candidate identity"},
                      {"id": "manifest", "kind": "manifest", "title": "files against MANIFEST"}] + extra}


def run(tmp, tag, plan, inputs=None, zpath=None, pkg=None, extra=()):
    d = os.path.join(tmp, tag)
    os.makedirs(d, exist_ok=True)
    pp = wjson(os.path.join(d, "plan.json"), plan)
    argv = [PY, "-I", RUNNER, "--plan", pp, "--zip", zpath, "--out", os.path.join(d, "out")]
    if pkg:
        argv += ["--pkg", pkg]
    if inputs is not None:
        inputs = dict(inputs)
        inputs.setdefault("schema", "brilliance-gate-inputs/1")
        argv += ["--inputs", wjson(os.path.join(d, "inputs.json"), inputs)]
    argv += list(extra)
    p = subprocess.run(argv, capture_output=True, text=True)
    rec = None
    rp = os.path.join(d, "out", "evidence.json")
    if os.path.isfile(rp):
        rec = json.load(open(rp, encoding="utf-8"))
    return p, rec


def gate(rec, gid):
    return next((g for g in rec["gates"] if g["id"] == gid), None) if rec else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=os.environ.get("RAD_TEST_TMPDIR", ""))
    a = ap.parse_args()
    base = a.tmp or os.path.join(os.path.dirname(os.path.dirname(HERE)), "build-win", "host", "tmp")
    tmp = os.path.join(base, "gate-runner-test-" + uuid.uuid4().hex[:8])
    os.makedirs(tmp)
    print("fixtures in " + tmp)
    zpath, pkg, digest = make_candidate(os.path.join(tmp, "cand"))
    logs = os.path.join(tmp, "logs")
    good_log = write(os.path.join(logs, "suite-good.log"), SUITE_LOG)
    old_log = write(os.path.join(logs, "suite-old.log"), SUITE_LOG)
    bad_log = write(os.path.join(logs, "suite-bad.log"), SUITE_LOG.replace("100% tests passed out of 12",
                                                                             "91% tests passed, 1 tests failed out of 12")
                    + "\nThe following tests FAILED:\n\t 7 - terms_test (Failed)\n")
    surprise_log = write(os.path.join(logs, "suite-surprise.log"),
                         SUITE_LOG + "\t 99 - new_device_test (Skipped)\n")
    bound_log = write(os.path.join(logs, "pkgcheck.log"),
                      "PASS unzip %s\nPASS serve\nevery check passed\n" % os.path.basename(zpath))
    suite_gate = {"id": "suite", "kind": "log", "class": "C", "title": "host suite",
                  "min_binding": "declared",
                  "judge": {"ctest": True, "expected_skips": ["host_experts_test", "vhead_test"]}}
    pkgcheck_gate = {"id": "pkgcheck", "kind": "log", "class": "C", "binds": ["{zip_name}"],
                     "judge": {"require": ["^every check passed$"], "forbid": ["^FAIL "]}}

    # 1. the pass path ---------------------------------------------------------------------------
    print("1. pass: identity, manifest, a command, a bound log, a ctest log with expected skips")
    plan = base_plan([cmd_gate("docs", "print('docs_check: 9 release documents; 0 errors, 0 warnings')",
                               {"exit": 0, "require": [r"0 errors, 0 warnings$"], "forbid": ["^error: "]}),
                      pkgcheck_gate, suite_gate])
    p, rec = run(tmp, "pass", plan, {"evidence": {"pkgcheck": {"log": bound_log},
                                                  "suite": {"log": good_log, "for": COMMIT[:12]}}},
                 zpath, pkg)
    check("exit 0 (ready)", p.returncode == 0, p.stdout + p.stderr)
    check("record verdict ready", rec and rec["summary"]["verdict"] == "ready", rec and str(rec["summary"]))
    check("record carries the ZIP SHA-256", rec and rec["candidate"]["zip_sha256"] == digest)
    check("record carries the snapshot commit", rec and rec["candidate"]["source_commit"] == COMMIT)
    check("every gate tied to the same identity",
          rec and all(g["candidate"] == {"zip_sha256": digest, "source_commit": COMMIT} for g in rec["gates"]))
    check("sidecar .sha256 matched", rec and rec["candidate"].get("sidecar_sha256") == "match")
    check("unpacked folder checked", rec and any("unpacked folder" in d for d in gate(rec, "manifest")["details"]))
    check("command gate bound 'run', its log hashed",
          rec and gate(rec, "docs")["binding"] == "run" and len(gate(rec, "docs")["log"]["sha256"]) == 64)
    check("log naming the ZIP is bound 'verified'", rec and gate(rec, "pkgcheck")["binding"] == "verified")
    check("expected ctest skips recorded by name",
          rec and [s["test"] for s in gate(rec, "suite").get("skips", [])] == ["host_experts_test", "vhead_test"])
    check("EVIDENCE.md written", os.path.isfile(os.path.join(tmp, "pass", "out", "EVIDENCE.md")))

    # 2. fail paths ------------------------------------------------------------------------------
    print("2. fail: a FAIL line under exit 0, a failed ctest, a non-zero exit, later gates blocked")
    plan = base_plan([cmd_gate("quiet", "print('PASS a'); print('FAIL b'); print('every check passed')",
                               {"exit": 0, "require": ["^every check passed$"], "forbid": ["^FAIL "]}),
                      cmd_gate("later", "print('ok')", {"exit": 0})])
    p, rec = run(tmp, "fail-quiet", plan, None, zpath)
    check("exit 1 (fail)", p.returncode == 1, p.stdout)
    check("FAIL line under exit 0 fails the gate", rec and gate(rec, "quiet")["verdict"] == "fail",
          rec and gate(rec, "quiet")["reason"])
    check("the next gate is blocked, named", rec and gate(rec, "later")["verdict"] == "blocked"
          and "quiet" in gate(rec, "later")["reason"])
    p, rec = run(tmp, "fail-keep", plan, None, zpath, extra=["--keep-going"])
    check("--keep-going judges the next gate", rec and gate(rec, "later")["verdict"] == "pass")
    plan = base_plan([cmd_gate("exit3", "print('every check passed'); raise SystemExit(3)",
                               {"exit": 0, "require": ["every check passed"]})])
    p, rec = run(tmp, "fail-exit", plan, None, zpath)
    check("a PASS log with exit 3 fails", rec and gate(rec, "exit3")["verdict"] == "fail"
          and "exit 3" in gate(rec, "exit3")["reason"])
    plan = base_plan([suite_gate])
    p, rec = run(tmp, "fail-suite", plan, {"evidence": {"suite": {"log": bad_log}}}, zpath)
    check("a failed ctest test fails the gate, named", rec and gate(rec, "suite")["verdict"] == "fail"
          and "terms_test" in gate(rec, "suite")["reason"], rec and gate(rec, "suite")["reason"])
    p, rec = run(tmp, "fail-surprise", plan, {"evidence": {"suite": {"log": surprise_log}}}, zpath)
    check("an unexpected ctest skip fails the gate", rec and gate(rec, "suite")["verdict"] == "fail"
          and "new_device_test" in gate(rec, "suite")["reason"])
    p, rec = run(tmp, "fail-for", plan, {"evidence": {"suite": {"log": good_log, "for": OLD_COMMIT}}}, zpath)
    check("a log the inputs give for another candidate fails", rec and gate(rec, "suite")["verdict"] == "fail")
    # A release kit rehearsal's logs (step 4 on the previous release's ZIP) are never evidence for a candidate:
    # refused by their REHEARSAL line, and by a "<ver>-rehearsal" run folder in the path.
    marked_log = write(os.path.join(logs, "suite-rehearsal-marked.log"), "REHEARSAL step 4 on the previous release's ZIP\n"
                       + SUITE_LOG)
    p, rec = run(tmp, "fail-rehearsal-line", plan, {"evidence": {"suite": {"log": marked_log}}}, zpath)
    check("a log with a REHEARSAL line fails, named", rec and gate(rec, "suite")["verdict"] == "fail"
          and "rehearsal" in gate(rec, "suite")["reason"], rec and gate(rec, "suite")["reason"])
    folder_log = write(os.path.join(logs, "9.9.9-test-rehearsal", "suite.log"), SUITE_LOG)
    p, rec = run(tmp, "fail-rehearsal-folder", plan, {"evidence": {"suite": {"log": folder_log}}}, zpath)
    check("a log from a rehearsal run folder fails", rec and gate(rec, "suite")["verdict"] == "fail"
          and "rehearsal" in gate(rec, "suite")["reason"], rec and gate(rec, "suite")["reason"])
    tz, tpkg, _ = make_candidate(os.path.join(tmp, "tampered"), tamper=True)
    p, rec = run(tmp, "fail-manifest", base_plan([]), None, tz, tpkg)
    check("a changed file fails the manifest gate", rec and gate(rec, "manifest")["verdict"] == "fail"
          and "serve.ps1" in gate(rec, "manifest")["reason"])
    p, rec = run(tmp, "fail-identity", base_plan([cmd_gate("x", "print(1)", {"exit": 0})]),
                 {"expect": {"commit": OLD_COMMIT}}, zpath)
    check("an identity mismatch fails identity", rec and gate(rec, "identity")["verdict"] == "fail")
    check("... and blocks every other gate", rec and all(g["verdict"] == "blocked" for g in rec["gates"][1:]))
    check("... exit 1", p.returncode == 1)

    # The release kit collects independent failures together, after identity.
    verify = base_plan([cmd_gate("S2.docs_check", "raise SystemExit(1)", {"exit": 0}),
                        cmd_gate("S3.package_audit", "print('checked')", {"exit": 0, "require": ["checked"]})])
    for g in verify["gates"][2:]:
        g["class"] = "D"
    opts = ["--keep-going", "--parallel-package", "--only", "S2.docs_check,S3.package_audit"]
    p, rec = run(tmp, "package-batch", verify, None, zpath, extra=opts)
    check("package batch retains failure and independent audit in order", p.returncode == 1 and rec
          and [(g["id"], g["verdict"]) for g in rec["gates"][2:]]
          == [("S2.docs_check", "fail"), ("S3.package_audit", "pass")])
    p, rec = run(tmp, "package-id", verify, {"expect": {"commit": OLD_COMMIT}}, zpath, extra=opts)
    check("identity failure blocks parallel checks", p.returncode == 1 and rec
          and all(g["verdict"] == "blocked" for g in rec["gates"][2:]))
    verify["gates"][-1]["class"] = "F"
    p, _ = run(tmp, "package-device", verify, None, zpath, extra=opts)
    check("package batch refuses device jobs", p.returncode == 3)

    # 3. skip paths ------------------------------------------------------------------------------
    print("3. skip: by the inputs with a reason, by card lease, by run class, by missing input; never a pass")
    plan = base_plan([{"id": "smoke", "kind": "log", "class": "F", "cards": [3, 9], "title": "card smoke"},
                      {"id": "bench", "kind": "log", "class": "M", "title": "bench"},
                      {"id": "walk", "kind": "log", "class": "F", "cards": [32], "required": False},
                      {"id": "notes", "kind": "log", "class": "D"}])
    p, rec = run(tmp, "skip", plan, {"skips": [{"gate": "notes", "reason": "not written yet"}]}, zpath,
                 extra=["--allow-cards", "32"])
    check("exit 2 (incomplete)", p.returncode == 2, p.stdout + p.stderr)
    check("verdict incomplete, not ready", rec and rec["summary"]["verdict"] == "incomplete")
    check("a gate needing unleased cards is skipped with the buses named",
          rec and gate(rec, "smoke")["verdict"] == "skip" and "3,9" in gate(rec, "smoke")["reason"])
    check("an M gate without a solo window is skipped", rec and gate(rec, "bench")["verdict"] == "skip"
          and "solo window" in gate(rec, "bench")["reason"])
    check("a log gate with no evidence is skipped", rec and gate(rec, "walk")["verdict"] == "skip")
    check("the inputs' skip keeps its reason", rec and gate(rec, "notes")["reason"] == "not written yet")
    check("every required skip is listed as not ready",
          rec and sorted(x.split(":")[0] for x in rec["summary"]["not_ready"]) == ["bench", "notes", "smoke"])
    p, rec = run(tmp, "skip-noreason", plan, {"skips": [{"gate": "notes", "reason": "  "}]}, zpath)
    check("a skip without a reason is an error", rec and gate(rec, "notes")["verdict"] == "error")
    check("... and the record fails", p.returncode == 1)
    plan = base_plan([cmd_gate("docs", "print('ok')", {"exit": 0}, needs=["source"])])
    p, rec = run(tmp, "skip-source", plan, None, zpath)
    check("a gate needing --source is skipped, saying so", rec and gate(rec, "docs")["verdict"] == "skip"
          and "--source" in gate(rec, "docs")["reason"])
    p, rec = run(tmp, "skip-only", base_plan([cmd_gate("a", "print(1)", {"exit": 0}),
                                              cmd_gate("b", "print(1)", {"exit": 0})]), None, zpath,
                 extra=["--only", "a"])
    check("--only records the others as skipped", rec and gate(rec, "b")["verdict"] == "skip"
          and gate(rec, "a")["verdict"] == "pass" and p.returncode == 2)

    # 4. carryover paths -------------------------------------------------------------------------
    print("4. carryover: accepted with a reason and passing evidence; refused otherwise")
    plan = base_plan([suite_gate])
    good_carry = {"gate": "suite", "reason": "the new candidate changes serve.ps1 only; its tests passed on the fix",
                  "from": {"commit": OLD_COMMIT}, "changed_paths": ["win/serve.ps1"], "evidence": [old_log],
                  "approved_by": "the manager (fixture)"}
    p, rec = run(tmp, "carry", plan, {"carryovers": [good_carry]}, zpath)
    g = gate(rec, "suite")
    check("verdict carryover, record ready", g and g["verdict"] == "carryover" and p.returncode == 0,
          g and g["reason"])
    check("carryover keeps reason, source and evidence hash",
          g and g["reason"].startswith("the new candidate") and g["carried_from"]["commit"] == OLD_COMMIT
          and len(g["evidence"][0]["sha256"]) == 64)
    check("carryover is counted as such, not as a pass",
          rec and rec["summary"]["counts"]["carryover"] == 1 and rec["summary"]["counts"]["pass"] == 2)
    bad = dict(good_carry, evidence=[bad_log])
    p, rec = run(tmp, "carry-bad", plan, {"carryovers": [bad]}, zpath)
    check("carried-over evidence that fails the judge fails", gate(rec, "suite")["verdict"] == "fail")
    for tag, change, want in (("noreason", {"reason": ""}, "no reason"),
                              ("nofrom", {"from": {}}, "'from'"),
                              ("nopaths", {"changed_paths": None}, "changed_paths"),
                              ("self", {"from": {"commit": COMMIT}}, "this candidate"),
                              ("noev", {"evidence": []}, "no evidence")):
        c = dict(good_carry)
        c.update(change)
        if change.get("changed_paths", 1) is None:
            del c["changed_paths"]
        p, rec = run(tmp, "carry-" + tag, plan, {"carryovers": [c]}, zpath)
        g = gate(rec, "suite")
        check("carryover refused: %s" % tag, g and g["verdict"] == "error" and want in g["reason"],
              g and g["reason"])
    p, rec = run(tmp, "carry-identity", plan, {"carryovers": [dict(good_carry, gate="manifest")]}, zpath)
    check("the manifest gate cannot be carried over", gate(rec, "manifest")["verdict"] == "error")
    p, rec = run(tmp, "carry-and-skip", plan, {"carryovers": [good_carry],
                                               "skips": [{"gate": "suite", "reason": "x"}]}, zpath)
    check("a gate both skipped and carried over is an error", gate(rec, "suite")["verdict"] == "error")

    # 5. the extension points --------------------------------------------------------------------
    print("5. extension points: a checks folder (licence checks) and a criteria file (performance)")
    chk = os.path.join(tmp, "checks")
    write(os.path.join(chk, "notice_present.py"),
          "CHECK_ID = 'notice-present'\n"
          "def run(ctx):\n"
          "    ok = 'share/doc/radiance/NOTICE' in ctx.zip_names()\n"
          "    return {'verdict': 'pass' if ok else 'fail', 'reason': 'NOTICE ships' if ok else 'no NOTICE'}\n")
    write(os.path.join(chk, "_helper.py"), "raise SystemExit('a leading underscore is not a check')\n")
    plan = base_plan([{"id": "licences", "kind": "checks", "class": "D", "folder": chk}])
    p, rec = run(tmp, "checks", plan, None, zpath)
    g = gate(rec, "licences")
    check("a plug-in check runs and passes", g and g["verdict"] == "pass" and g["checks"][0]["check"] == "notice-present",
          g and str(g))
    write(os.path.join(chk, "broken.py"), "def run(ctx):\n    return {'verdict': 'maybe'}\n")
    p, rec = run(tmp, "checks-broken", plan, None, zpath)
    check("a check with a bad verdict is an error, not a pass", gate(rec, "licences")["verdict"] == "error")
    empty = os.path.join(tmp, "checks-empty")
    os.makedirs(empty)
    p, rec = run(tmp, "checks-empty", base_plan([{"id": "licences", "kind": "checks", "folder": empty}]), None, zpath)
    check("an empty checks folder is a skip", gate(rec, "licences")["verdict"] == "skip")

    crit = wjson(os.path.join(tmp, "criteria.json"), {
        "schema": "brilliance-perf-criteria/1", "noise_floor_pct": 3,
        "metrics": [{"id": "prefill_32k", "unit": "tok/s", "better": "higher", "target": 5000},
                    {"id": "decode_c1", "unit": "ms/token", "better": "lower", "target": 40}]})

    def meas(name, prefill, decode, zsha=digest, spread=1.0):
        return wjson(os.path.join(tmp, name), {
            "schema": "brilliance-perf-measurements/1", "candidate": {"zip_sha256": zsha},
            "metrics": {"prefill_32k": {"value": prefill, "spread_pct": spread}, "decode_c1": {"value": decode}}})
    cplan = base_plan([{"id": "perf", "kind": "criteria", "class": "M", "min_binding": "verified"}])
    solo = ["--solo-window", "fixture window"]
    p, rec = run(tmp, "crit-none", cplan, None, zpath, extra=solo)
    check("no criteria file: skip, saying so", gate(rec, "perf")["verdict"] == "skip"
          and "criteria" in gate(rec, "perf")["reason"])
    p, rec = run(tmp, "crit-pass", cplan, {"evidence": {"perf": {"measurements": meas("m1.json", 5100, 39)}}},
                 zpath, extra=solo + ["--criteria", crit])
    check("measurements meeting the targets pass", gate(rec, "perf")["verdict"] == "pass" and p.returncode == 0,
          gate(rec, "perf")["reason"])
    p, rec = run(tmp, "crit-near", cplan, {"evidence": {"perf": {"measurements": meas("m2.json", 4900, 41)}}},
                 zpath, extra=solo + ["--criteria", crit])
    check("within the noise floor passes, said so", gate(rec, "perf")["verdict"] == "pass"
          and any("noise floor" in d for d in gate(rec, "perf")["details"]))
    p, rec = run(tmp, "crit-fail", cplan, {"evidence": {"perf": {"measurements": meas("m3.json", 4000, 39)}}},
                 zpath, extra=solo + ["--criteria", crit])
    check("a missed target fails", gate(rec, "perf")["verdict"] == "fail")
    p, rec = run(tmp, "crit-noisy", cplan, {"evidence": {"perf": {"measurements": meas("m4.json", 5100, 39, spread=5)}}},
                 zpath, extra=solo + ["--criteria", crit])
    check("a spread over the noise floor fails", gate(rec, "perf")["verdict"] == "fail")
    p, rec = run(tmp, "crit-other", cplan, {"evidence": {"perf": {"measurements": meas("m5.json", 5100, 39, zsha="0" * 64)}}},
                 zpath, extra=solo + ["--criteria", crit])
    check("measurements of another ZIP fail", gate(rec, "perf")["verdict"] == "fail")

    print("5b. criteria cases: bus set per case, tuning, matched baseline or written verdict")
    prev_zip = "ab" * 32
    tuning = {"board_power_offset_pct": -20, "voltage_offset_mv": -50, "vram_mhz": 2518}
    ccrit = wjson(os.path.join(tmp, "criteria-cases.json"), {
        "schema": "brilliance-perf-criteria/1",
        "previous_release": {"tag": "v0", "zip_sha256": prev_zip},
        "run_conditions": {"tuning": tuning, "card_sets": {"tp2": [3, 9], "tp4": [3, 6, 9, 32], "odd": [7]}},
        "profiles": {"p2": {"card_set": "tp2"}, "p4": {"card_set": "tp4"}, "px": {"card_set": "odd"}},
        "cases": [{"id": "c2", "profile": "p2", "mode": "measured", "metrics": []},
                  {"id": "c4m", "profile": "p4", "mode": "matched", "metrics": []},
                  {"id": "hist", "profile": "px", "mode": "historical", "metrics": []}],
        "metrics": [{"id": "c2.x", "better": "higher", "target": 100, "noise_floor_pct": 3, "unit": "tok/s"},
                    {"id": "c4m.verdict_pass", "better": "higher", "target": 1, "noise_floor_pct": 0, "unit": "check"}]})
    wv_file = write(os.path.join(tmp, "verdict.md"), "TP4: no matched alpha.5 run; gap accepted (fixture)\n")

    def cmeas(name, buses2=(3, 9), c4=None, tun=tuning):
        cases = {"c2": {"buses": list(buses2)}}
        if c4 is not None:
            cases["c4m"] = c4
        return wjson(os.path.join(tmp, name), {
            "schema": "brilliance-perf-measurements/1", "candidate": {"zip_sha256": digest},
            "conditions": {"tuning": tun}, "cases": cases,
            "metrics": {"c2.x": 101, "c4m.verdict_pass": 1}})
    written = {"buses": [3, 6, 9, 32], "written_verdict": {"reviewer": "fixture", "reason": "no matched run",
                                                            "evidence": [wv_file]}}
    four = ["--allow-cards", "3,6,9,32"]
    p, rec = run(tmp, "case-pass", cplan, {"evidence": {"perf": {"measurements": cmeas("cm1.json", c4=written)}}},
                 zpath, extra=solo + four + ["--criteria", ccrit])
    g = gate(rec, "perf")
    check("cases with their bus sets and a written verdict pass", g and g["verdict"] == "pass", g and g["reason"])
    check("the record lists each case's bus set",
          g and {c["id"]: c["buses"] for c in g["cases"]} == {"c2": [3, 9], "c4m": [3, 6, 9, 32], "hist": [7]})
    check("the gate needs the union of the gating cases' buses", g and g["cards_needed"] == [3, 6, 9, 32])
    md = open(os.path.join(tmp, "case-pass", "out", "EVIDENCE.md"), encoding="utf-8").read()
    check("EVIDENCE.md has the case table with bus sets", "| c4m | matched | p4 | 3,6,9,32 (measured on 3,6,9,32) |" in md)
    check("the written verdict's file is hashed into the record",
          g and any(e.get("path", "").endswith("verdict.md") and e.get("sha256") for e in g["evidence"]))
    p, rec = run(tmp, "case-twobus", cplan, {"evidence": {"perf": {"measurements": cmeas("cm1.json", c4=written)}}},
                 zpath, extra=solo + ["--allow-cards", "3,9", "--criteria", ccrit])
    g = gate(rec, "perf")
    check("a two-card lease skips the gate, naming 3,6,9,32", g and g["verdict"] == "skip" and "3,6,9,32" in g["reason"],
          g and g["reason"])
    check("... and still records the cases' bus sets", g and len(g.get("cases", [])) == 3)
    p, rec = run(tmp, "case-wrongbus", cplan, {"evidence": {"perf": {"measurements": cmeas("cm2.json", (3, 6), written)}}},
                 zpath, extra=solo + four + ["--criteria", ccrit])
    check("a case run on the wrong buses fails", gate(rec, "perf")["verdict"] == "fail"
          and "c2: ran on buses 3,6" in gate(rec, "perf")["reason"], gate(rec, "perf")["reason"])
    p, rec = run(tmp, "case-nobus", cplan, {"evidence": {"perf": {"measurements": wjson(os.path.join(tmp, "cm3.json"), {
        "schema": "brilliance-perf-measurements/1", "candidate": {"zip_sha256": digest}, "conditions": {"tuning": tuning},
        "metrics": {"c2.x": 101, "c4m.verdict_pass": 1}, "cases": {"c4m": written}})}}},
        zpath, extra=solo + four + ["--criteria", ccrit])
    check("a measured case with no bus set recorded fails", gate(rec, "perf")["verdict"] == "fail"
          and "c2: the measurements do not record its bus set" in gate(rec, "perf")["reason"])
    p, rec = run(tmp, "case-nomatch", cplan, {"evidence": {"perf": {"measurements": cmeas("cm4.json", c4={"buses": [3, 6, 9, 32]})}}},
                 zpath, extra=solo + four + ["--criteria", ccrit])
    check("matched mode without a baseline or a written verdict fails", gate(rec, "perf")["verdict"] == "fail"
          and "matched previous-release baseline" in gate(rec, "perf")["reason"])
    base_bad = {"buses": [3, 6, 9, 32], "baseline": {"zip_sha256": "cd" * 32, "evidence": [wv_file]}}
    p, rec = run(tmp, "case-basebad", cplan, {"evidence": {"perf": {"measurements": cmeas("cm5.json", c4=base_bad)}}},
                 zpath, extra=solo + four + ["--criteria", ccrit])
    check("a baseline on another ZIP than the previous release fails", gate(rec, "perf")["verdict"] == "fail")
    base_ok = {"buses": [3, 6, 9, 32], "baseline": {"zip_sha256": prev_zip, "evidence": [wv_file]}}
    p, rec = run(tmp, "case-baseok", cplan, {"evidence": {"perf": {"measurements": cmeas("cm6.json", c4=base_ok)}}},
                 zpath, extra=solo + four + ["--criteria", ccrit])
    check("a matched baseline on the previous release passes", gate(rec, "perf")["verdict"] == "pass",
          gate(rec, "perf")["reason"])

    print("5c. a four-card case records bus 32's link")
    lcrit = wjson(os.path.join(tmp, "criteria-link.json"), {
        "schema": "brilliance-perf-criteria/1",
        "previous_release": {"tag": "v0", "zip_sha256": prev_zip},
        "run_conditions": {"tuning": tuning, "card_sets": {"tp4": [3, 6, 9, 32]}},
        "profiles": {"p4": {"card_set": "tp4"}},
        "cases": [{"id": "c4l", "profile": "p4", "mode": "measured", "metrics": [],
                   "bus32_link": {"record": True, "reference": {"gbps": 13.7, "gen": "Gen5 x4"}}}],
        "metrics": [{"id": "c4l.x", "better": "higher", "target": 100, "noise_floor_pct": 3, "unit": "tok/s"}]})

    def lmeas(name, link):
        case = {"buses": [3, 6, 9, 32]}
        if link is not None:
            case["bus32_link"] = link
        return wjson(os.path.join(tmp, name), {
            "schema": "brilliance-perf-measurements/1", "candidate": {"zip_sha256": digest},
            "conditions": {"tuning": tuning}, "cases": {"c4l": case}, "metrics": {"c4l.x": 101}})
    p, rec = run(tmp, "link-none", cplan, {"evidence": {"perf": {"measurements": lmeas("lm1.json", None)}}},
                 zpath, extra=solo + four + ["--criteria", lcrit])
    g = gate(rec, "perf")
    check("a four-card case without bus 32's link fails, naming the field", g and g["verdict"] == "fail"
          and "cases.c4l.bus32_link" in g["reason"], g and g["reason"])
    p, rec = run(tmp, "link-same", cplan, {"evidence": {"perf": {"measurements": lmeas(
        "lm2.json", {"gbps": 13.6, "gen": "Gen5 x4"})}}}, zpath, extra=solo + four + ["--criteria", lcrit])
    g = gate(rec, "perf")
    check("the reference's link passes and is recorded", g and g["verdict"] == "pass"
          and any("bus 32 at 13.6 GB/s (Gen5 x4)" in d and "slower" not in d for d in g["details"]),
          g and (g["reason"], g["details"]))
    check("... and the case row carries both links", g and {c["id"]: (c.get("measured_bus32_link") or {}).get("gbps")
          for c in g["cases"]} == {"c4l": 13.6} and g["cases"][0].get("bus32_link_reference") == 13.7)
    p, rec = run(tmp, "link-slow", cplan, {"evidence": {"perf": {"measurements": lmeas(
        "lm3.json", {"gbps": 6.9, "gen": "Gen4 x4"})}}}, zpath, extra=solo + four + ["--criteria", lcrit])
    g = gate(rec, "perf")
    check("a slower link is said, not failed", g and g["verdict"] == "pass"
          and any("slower than the reference's 13.7 GB/s" in d for d in g["details"]), g and g["reason"])
    p, rec = run(tmp, "link-bad", cplan, {"evidence": {"perf": {"measurements": lmeas(
        "lm4.json", {"gbps": "fast"})}}}, zpath, extra=solo + four + ["--criteria", lcrit])
    check("a link that is not a number fails", gate(rec, "perf")["verdict"] == "fail"
          and "not a number" in gate(rec, "perf")["reason"])
    p, rec = run(tmp, "case-tuning", cplan, {"evidence": {"perf": {"measurements": cmeas(
        "cm7.json", c4=written, tun=dict(tuning, voltage_offset_mv=0))}}}, zpath, extra=solo + four + ["--criteria", ccrit])
    check("measurements at other tuning fail", gate(rec, "perf")["verdict"] == "fail"
          and "tuning differs" in gate(rec, "perf")["reason"])
    real = os.path.join(os.path.dirname(HERE), "tools", "perf-criteria.json")
    if os.path.isfile(real):
        p, rec = run(tmp, "case-real", cplan, None, zpath, extra=solo + ["--allow-cards", "3,9", "--criteria", real])
        g = gate(rec, "perf")
        rows = {c["id"]: c for c in (g or {}).get("cases", [])}
        check("the shipped criteria: G6 needs buses 3,6,9,32", g and g["cards_needed"] == [3, 6, 9, 32]
              and g["verdict"] == "skip", g and g["reason"])
        check("the shipped criteria: TP4 cases on 3,6,9,32 and TP2 cases on 3,9",
              rows.get("flashnext_tp4_standard", {}).get("buses") == [3, 6, 9, 32]
              and rows.get("flashnext_tp2_default_prefill", {}).get("buses") == [3, 9], str(list(rows)[:3]))
    else:
        check("win/tools/perf-criteria.json is present", False, real)

    # 6. resume and the build lease --------------------------------------------------------------
    print("6. resume and the build lease")
    plan = base_plan([cmd_gate("docs", "print('0 errors, 0 warnings')", {"exit": 0})])
    run(tmp, "resume", plan, None, zpath)
    p, rec = run(tmp, "resume", plan, None, zpath, extra=["--resume"])
    check("--resume reuses a pass for the same candidate", gate(rec, "docs").get("reused") is True)
    lease = os.path.join(tmp, "build-lease")
    os.mkdir(lease)
    write(os.path.join(lease, "holder.txt"), "someone-else build 1:00 AM\n")
    plan = base_plan([cmd_gate("build", "print('built')", {"exit": 0}, lease="build")])
    p, rec = run(tmp, "lease-held", plan, None, zpath, extra=["--build-lease", lease])
    check("a held lease skips the gate, naming the holder", gate(rec, "build")["verdict"] == "skip"
          and "someone-else" in gate(rec, "build")["reason"])
    check("a held lease is left alone", os.path.isfile(os.path.join(lease, "holder.txt")))
    shutil.rmtree(lease)
    p, rec = run(tmp, "lease-free", plan, None, zpath, extra=["--build-lease", lease])
    check("a free lease is taken and released", gate(rec, "build")["verdict"] == "pass" and not os.path.exists(lease))
    plan = base_plan([cmd_gate("tmpdir", "import os; print(os.environ.get('RAD_TEST_TMPDIR', ''))", {"exit": 0})])
    p, rec_t = run(tmp, "tmpdir", plan, None, zpath)
    logtext = open(gate(rec_t, "tmpdir")["log"]["path"], encoding="utf-8").read()
    want = os.path.join(tmp, "tmpdir", "out", "tmp", "tmpdir")
    check("a command gate gets RAD_TEST_TMPDIR under the evidence folder",
          os.path.normcase(os.path.abspath(want)) in os.path.normcase(logtext) and os.path.isdir(want), logtext[-200:])
    check("the lease wait is recorded apart from the command's time",
          "lease_wait_s" in gate(rec, "build") and "run_s" in gate(rec, "build"))
    plan = base_plan([cmd_gate("cardgate", "import time; time.sleep(2); print('done')", {"exit": 0, "require": ["^done$"]},
                               cards=[32], timeout=1),
                      cmd_gate("cpugate", "import time; time.sleep(2); print('done')", {"exit": 0}, timeout=1)])
    p, rec = run(tmp, "timeouts", plan, None, zpath, extra=["--allow-cards", "32", "--keep-going"])
    check("a gate that uses cards is never given a timeout (nothing force-ended)",
          gate(rec, "cardgate")["verdict"] == "pass", gate(rec, "cardgate")["reason"])
    check("a CPU gate past its timeout fails", gate(rec, "cpugate")["verdict"] == "fail"
          and "no exit within" in gate(rec, "cpugate")["reason"])

    # 6b. a gate that lists its smokes (the release's model smokes) -------------------------------
    print("6b. a smoke list: every listed profile smoked and passing, nothing else")
    sjudge = {"per_log": True, "require": ["VERDICT \\S+: (\\d+) of \\1 checks passed; tuning unchanged; events 0"],
              "forbid": ["^\\S+ \\S+\\s+FAIL\\b"]}
    splan = base_plan([{"id": "smoke", "kind": "log", "class": "F", "judge": sjudge,
                        "smokes": [{"profile": "one-1card", "tp": 1}, {"profile": "four-4card-b32", "tp": 4}]}])

    def slog(name, prof, buses, ok=True):
        return write(os.path.join(tmp, "smokes", name + ".summary.txt"),
                     "1:00:00 PM  layout %s: %s on bus(es) %s\n1:00:05 PM  %s  chat Paris: 200 'Paris'\n"
                     "1:00:09 PM  VERDICT %s: %s of 13 checks passed; tuning unchanged; events 0\n"
                     % (name, prof, buses, "PASS" if ok else "FAIL", name, "13" if ok else "12"))
    a, b = slog("one", "one-1card", "6"), slog("four", "four-4card-b32", "3,6,9,32")
    p, rec = run(tmp, "smokes-good", splan, {"evidence": {"smoke": {"logs": [a, b]}}}, zpath, extra=["--allow-cards", "3,6,9,32"])
    check("every listed profile smoked and passing: pass", gate(rec, "smoke")["verdict"] == "pass", gate(rec, "smoke")["reason"])
    p, rec = run(tmp, "smokes-missing", splan, {"evidence": {"smoke": {"logs": [a]}}}, zpath, extra=["--allow-cards", "3,6,9,32"])
    check("a listed profile with no summary fails, naming it", gate(rec, "smoke")["verdict"] == "fail"
          and "four-4card-b32" in gate(rec, "smoke")["reason"], gate(rec, "smoke")["reason"])
    c = slog("other", "other-2card", "3,9")
    p, rec = run(tmp, "smokes-extra", splan, {"evidence": {"smoke": {"logs": [a, b, c]}}}, zpath, extra=["--allow-cards", "3,6,9,32"])
    check("a smoke outside the list fails", gate(rec, "smoke")["verdict"] == "fail"
          and "other-2card" in gate(rec, "smoke")["reason"], gate(rec, "smoke")["reason"])
    d = slog("four3", "four-4card-b32", "3,6,9")
    p, rec = run(tmp, "smokes-cards", splan, {"evidence": {"smoke": {"logs": [a, d]}}}, zpath, extra=["--allow-cards", "3,6,9,32"])
    check("a listed profile on another card count fails", gate(rec, "smoke")["verdict"] == "fail"
          and "the plan says 4" in gate(rec, "smoke")["reason"], gate(rec, "smoke")["reason"])
    e = slog("fourbad", "four-4card-b32", "3,6,9,32", ok=False)
    p, rec = run(tmp, "smokes-fail", splan, {"evidence": {"smoke": {"logs": [a, e]}}}, zpath, extra=["--allow-cards", "3,6,9,32"])
    check("a listed smoke whose checks failed fails the gate", gate(rec, "smoke")["verdict"] == "fail")
    p, rec = run(tmp, "smokes-badplan", base_plan([{"id": "smoke", "kind": "log", "class": "F", "smokes": []}]), None, zpath)
    check("an empty smoke list is a usage error (exit 3)", p.returncode == 3 and rec is None)
    # "smokes": "readme": the list is derived from the source tree's README when the gate runs.
    src = os.path.join(tmp, "readme-src")
    write(os.path.join(src, "README.md"),
          "# x\n\n## Recommended models\n\nIntro.\n\n| Model | Download | Profile | 1 card |\n|---|---|---|---|\n"
          "| One | [`owner/repo`](https://x) | `one-1card` | 1 |\n| Four | [`four-file.rad`](https://x) | `four-4card` (4) | 2 |\n\n"
          "| Other table | `not-a-smoke` |\n|---|---|\n")
    for name, tp in (("one-1card", 1), ("four-4card", 4), ("not-a-smoke", 1)):
        write(os.path.join(src, "win", "profiles", name + ".yaml"), "server:\n  tp: %d\n" % tp)
    wjson(os.path.join(src, "win", "tools", "profile-scope.json"),
          {"profiles": {"one-1card": {}, "four-4card": {}, "not-a-smoke": {}}})

    def src_commit(msg):
        """Commit the fixture source tree; a candidate at that commit (identity checks --source's HEAD)."""
        g = ["git", "-C", src, "-c", "user.name=t", "-c", "user.email=fixture", "-c", "core.autocrlf=false"]
        if not os.path.isdir(os.path.join(src, ".git")):
            subprocess.run(["git", "init", "-q", src], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-q", "-m", msg], check=True)
        head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        z, _, _ = make_candidate(os.path.join(tmp, "cand-" + msg), commit=head)
        return z

    rplan = base_plan([{"id": "smoke", "kind": "log", "class": "F", "judge": sjudge, "smokes": "readme", "needs": ["source"]}])
    published = slog("four-published", "four-4card", "3,6,9,32")
    rz = src_commit("readme-public")
    p, rec = run(tmp, "smokes-readme-public", rplan, {"evidence": {"smoke": {"logs": [a, published]}}}, rz,
                 extra=["--allow-cards", "3,6,9,32", "--source", src])
    check("public source: the canonical four-card summary passes without local variants",
          gate(rec, "smoke")["verdict"] == "pass", gate(rec, "smoke")["reason"])
    p, rec = run(tmp, "smokes-readme-public-variant", rplan, {"evidence": {"smoke": {"logs": [a, b]}}}, rz,
                 extra=["--allow-cards", "3,6,9,32", "--source", src])
    check("public source: a local variant name cannot replace the canonical summary",
          gate(rec, "smoke")["verdict"] == "fail" and "no smoke for four-4card " in gate(rec, "smoke")["reason"],
          gate(rec, "smoke")["reason"])
    write(os.path.join(src, "win", "profiles", "red", "four-4card-b32.yaml"), "server:\n  tp: 4\n")
    rz = src_commit("readme-private")
    p, rec = run(tmp, "smokes-readme-private", rplan, {"evidence": {"smoke": {"logs": [a, b]}}}, rz,
                 extra=["--allow-cards", "3,6,9,32", "--source", src])
    check("private source: the four-card local variant summary passes",
          gate(rec, "smoke")["verdict"] == "pass", gate(rec, "smoke")["reason"])
    p, rec = run(tmp, "smokes-readme-private-default", rplan, {"evidence": {"smoke": {"logs": [a, published]}}}, rz,
                 extra=["--allow-cards", "3,6,9,32", "--source", src])
    check("private source: a canonical summary cannot replace the required variant",
          gate(rec, "smoke")["verdict"] == "fail" and "no smoke for four-4card-b32 " in gate(rec, "smoke")["reason"],
          gate(rec, "smoke")["reason"])
    write(os.path.join(src, "README.md"), open(os.path.join(src, "README.md"), encoding="utf-8").read()
          .replace("| Four | [`four-file.rad`](https://x) | `four-4card` (4) | 2 |\n",
                   "| Four | [`four-file.rad`](https://x) | `four-4card` (4) | 2 |\n| Two | [x](https://x) | `two-2card` | 3 |\n"))
    write(os.path.join(src, "win", "profiles", "two-2card.yaml"), "server:\n  tp: 2\n")
    rz = src_commit("readme2")
    p, rec = run(tmp, "smokes-readme-new", rplan, {"evidence": {"smoke": {"logs": [a, b]}}}, rz,
                 extra=["--allow-cards", "3,6,9,32", "--source", src])
    check("a family added to README is smoked by the next run: no smoke for it fails",
          gate(rec, "smoke")["verdict"] == "fail" and "two-2card" in gate(rec, "smoke")["reason"], gate(rec, "smoke")["reason"])
    check("... and a profile outside profile-scope is named", "profile-scope" in gate(rec, "smoke")["reason"],
          gate(rec, "smoke")["reason"])

    # 7. refused plans and inputs ----------------------------------------------------------------
    print("7. usage errors: nothing judged")
    p, rec = run(tmp, "bad-plan", {"schema": "brilliance-gate-plan/1", "gates": [{"id": "x", "kind": "command"}]},
                 None, zpath)
    check("a plan not starting with identity exits 3", p.returncode == 3 and rec is None)
    p, rec = run(tmp, "bad-inputs", base_plan([]), {"skips": [{"gate": "nope", "reason": "r"}]}, zpath)
    check("inputs naming an unknown gate exit 3", p.returncode == 3)

    # 8. release steps (the release process's five steps, the owner 2026-12-06) ------------------
    print("8. steps: every gate names a step of the plan; EVIDENCE.md has a Step column")
    stepped = base_plan([cmd_gate("docs", "print('ok')", {"exit": 0})])
    stepped["steps"] = [{"n": 1, "title": "one"}, {"n": 2, "title": "two"}]
    for g, n in zip(stepped["gates"][1:], (1, 2)):
        g["step"] = n
    p, rec = run(tmp, "steps", stepped, None, zpath, pkg)
    check("a stepped plan runs, each result carrying its step",
          p.returncode == 0 and rec and [g.get("step") for g in rec["gates"]] == [None, 1, 2], p.stdout + p.stderr)
    md = open(os.path.join(tmp, "steps", "out", "EVIDENCE.md"), encoding="utf-8").read() if rec else ""
    check("EVIDENCE.md has the Step column", "| Step | Gate | Verdict | Bound | Reason |" in md and "| 2 | docs |" in md)
    bad = json.loads(json.dumps(stepped))
    bad["gates"][2]["step"] = 3
    p, rec = run(tmp, "steps-bad", bad, None, zpath, pkg)
    check("a gate naming a step the plan lacks exits 3", p.returncode == 3 and rec is None, p.stdout + p.stderr)
    bad = base_plan([cmd_gate("docs", "print('ok')", {"exit": 0})])
    bad["gates"][2]["step"] = 1
    p, rec = run(tmp, "steps-none", bad, None, zpath, pkg)
    check("a step in a plan without steps exits 3", p.returncode == 3 and rec is None, p.stdout + p.stderr)

    # 9. waivers: a recorded acceptance of one exact known failure (2026.12.19: the judged plan copies retired) ---
    print("9. waivers: exact matches only, listed apart, a waiver that matches nothing fails")
    known = "FAIL stale list: share\\recipes\\nano.recipe"
    pc_log = write(os.path.join(logs, "pc-known.log"), "PASS unzip %s\n%s\n1 check(s) FAILED\n"
                   % (os.path.basename(zpath), known))
    pc_extra = write(os.path.join(logs, "pc-extra.log"), "PASS unzip %s\n%s\nFAIL another\n2 check(s) FAILED\n"
                     % (os.path.basename(zpath), known))
    suite_known = write(os.path.join(logs, "suite-known.log"),
                        open(bad_log, encoding="utf-8").read().replace(
                            "\t 85 - vhead_test (Skipped)\n", "\t 85 - vhead_test (Skipped)\n\t 99 - new_device_test (Skipped)\n"))
    suite_extra = write(os.path.join(logs, "suite-extra.log"),
                        open(suite_known, encoding="utf-8").read().replace("1 tests failed", "2 tests failed")
                        .replace("\t 7 - terms_test (Failed)\n", "\t 7 - terms_test (Failed)\n\t 8 - util_test (Failed)\n"))
    who = {"reason": "known, fixed next", "approved_by": "the manager", "date": "2026-12-19",
           "candidate": {"commit": COMMIT}}
    W = [dict(gate="pkgcheck", line=known, unmet=["^every check passed$"], **who),
         dict(gate="suite", test="terms_test", status="Failed", **who),
         dict(gate="suite", test="new_device_test", status="Skipped", **who)]
    plan = base_plan([pkgcheck_gate, suite_gate])

    def wrun(tag, waivers, pc=pc_log, suite=suite_known, extra=(), plan=plan, inputs_extra=None):
        wp = wjson(os.path.join(tmp, tag + "-waivers.json"), {"schema": "brilliance-gate-waivers/1", "waivers": waivers})
        ids = {g["id"] for g in plan["gates"]}
        inputs = {"evidence": {k: v for k, v in (("pkgcheck", {"log": pc}), ("suite", {"log": suite})) if k in ids}}
        inputs.update(inputs_extra or {})
        return run(tmp, tag, plan, inputs, zpath, extra=["--waivers", wp, "--keep-going"] + list(extra))

    p, rec = run(tmp, "w-none", plan, {"evidence": {"pkgcheck": {"log": pc_log}, "suite": {"log": suite_known}}}, zpath,
                 extra=["--keep-going"])
    check("without waivers both known failures fail", rec and gate(rec, "pkgcheck")["verdict"] == "fail"
          and gate(rec, "suite")["verdict"] == "fail")
    p, rec = wrun("w-pass", W)
    check("the waived record is ready (exit 0)", p.returncode == 0 and rec and rec["summary"]["verdict"] == "ready",
          p.stdout + p.stderr)
    check("each waived gate says so in its reason, never a plain pass",
          rec and all(gate(rec, g)["verdict"] == "pass" and "waived item" in gate(rec, g)["reason"]
                      for g in ("pkgcheck", "suite")), rec and str([gate(rec, g)["reason"] for g in ("pkgcheck", "suite")]))
    check("the record lists the three waived items with what each matched",
          rec and [(x["n"], x["gate"]) for x in rec["summary"]["waived"]] == [(1, "pkgcheck"), (2, "suite"), (3, "suite")]
          and any("unmet require" in m for m in rec["summary"]["waived"][0]["matched"]), rec and str(rec["summary"]))
    md = open(os.path.join(tmp, "w-pass", "out", "EVIDENCE.md"), encoding="utf-8").read() if rec else ""
    check("EVIDENCE.md has a Waived items section naming the line, the tests and the approver",
          "## Waived items" in md and "stale list" in md and "test terms_test (Failed)" in md and "the manager, 2026-12-19" in md)
    check("the record hashes the waiver file", rec and len((rec["runner"].get("waivers") or {}).get("sha256", "")) == 64)
    p, rec = wrun("w-extra", W, pc_extra, suite_extra)
    check("an extra FAIL line still fails the waived gate", rec and gate(rec, "pkgcheck")["verdict"] == "fail"
          and "FAIL another" in gate(rec, "pkgcheck")["reason"], rec and gate(rec, "pkgcheck")["reason"])
    check("an extra failed test still fails, named alone", rec and gate(rec, "suite")["verdict"] == "fail"
          and "util_test" in gate(rec, "suite")["reason"] and "terms_test" not in gate(rec, "suite")["reason"],
          rec and gate(rec, "suite")["reason"])
    p, rec = wrun("w-unused", W + [dict(gate="suite", test="vhead_test", status="Failed", **who)])
    check("a waiver that matches nothing fails its gate and the record", p.returncode == 1 and rec
          and gate(rec, "suite")["verdict"] == "fail" and "#4" in gate(rec, "suite")["reason"]
          and "matched nothing" in gate(rec, "suite")["reason"] and "waivers" in rec["summary"]["failed"],
          rec and gate(rec, "suite")["reason"])
    md = open(os.path.join(tmp, "w-unused", "out", "EVIDENCE.md"), encoding="utf-8").read() if rec else ""
    check("EVIDENCE.md marks the unmatched waiver", "**NOTHING:" in md)
    sub = [dict(W[0], line=known[:-7])] + W[1:]
    p, rec = wrun("w-substring", sub)
    check("a line waiver must match the whole line", rec and gate(rec, "pkgcheck")["verdict"] == "fail"
          and "matched nothing" in gate(rec, "pkgcheck")["reason"])
    p, rec = wrun("w-status", [W[0], dict(W[1], status="Timeout"), W[2]])
    check("a test waiver must match the ctest status", rec and gate(rec, "suite")["verdict"] == "fail"
          and "terms_test" in gate(rec, "suite")["reason"])
    p, rec = wrun("w-unmet-met", [dict(W[0], unmet=["^every check passed$"])], pc=bound_log,
                  plan=base_plan([pkgcheck_gate]))
    check("a waiver whose line is absent matches nothing", rec and gate(rec, "pkgcheck")["verdict"] == "fail")
    p, rec = wrun("w-other", [dict(W[0], candidate={"commit": OLD_COMMIT})], plan=base_plan([pkgcheck_gate]))
    check("a waiver for another candidate is an error", rec and gate(rec, "pkgcheck")["verdict"] == "error"
          and "another" not in gate(rec, "pkgcheck")["reason"] and OLD_COMMIT in gate(rec, "pkgcheck")["reason"])
    p, rec = wrun("w-only", W, extra=["--only", "suite"])
    check("--only leaving a waiver's gate out reports it as not judged, not as a failure",
          rec and [x["n"] for x in rec["summary"]["waivers_not_judged"]] == [1] and "waivers" not in rec["summary"]["failed"]
          and gate(rec, "suite")["verdict"] == "pass", rec and str(rec["summary"]))
    p, rec = run(tmp, "w-inputs", plan, {"evidence": {"pkgcheck": {"log": pc_log}, "suite": {"log": suite_known}},
                                         "waivers": "../w-pass-waivers.json"}, zpath)
    check("the inputs may name the waiver file, relative to themselves", p.returncode == 0 and rec
          and len(rec["summary"]["waived"]) == 3, p.stdout + p.stderr)
    cplan = base_plan([cmd_gate("cmdk", "print('FAIL known one'); raise SystemExit(1)",
                                {"exit": 0, "forbid": ["^FAIL "]})])
    p, rec = wrun("w-exit", [dict(who, gate="cmdk", line="FAIL known one", exit=1)], plan=cplan)
    check("a command gate's waiver names the exit its failure leaves", rec and gate(rec, "cmdk")["verdict"] == "pass",
          rec and gate(rec, "cmdk")["reason"])
    p, rec = wrun("w-noexit", [dict(who, gate="cmdk", line="FAIL known one")], plan=cplan)
    check("... without it the exit still fails the gate", rec and gate(rec, "cmdk")["verdict"] == "fail"
          and "exit 1" in gate(rec, "cmdk")["reason"])
    for tag, bad in (("w-noapprover", [dict(W[0], approved_by="")]),
                     ("w-nodate", [dict(W[0], date="19 Dec")]),
                     ("w-badunmet", [dict(W[0], unmet=["^every check$"])]),
                     ("w-badgate", [dict(W[0], gate="nope")]),
                     ("w-logexit", [dict(W[0], exit=1)]),
                     ("w-both", [dict(W[1], line="x")]),
                     ("w-dup", [W[1], W[1]]),
                     ("w-unknown", [dict(W[0], scope="all")])):
        p, rec = wrun(tag, bad)
        check("a malformed waiver file exits 3, nothing judged (%s)" % tag[2:], p.returncode == 3 and rec is None,
              p.stdout + p.stderr)

    if not FAILS:
        shutil.rmtree(tmp, ignore_errors=True)
    print("gate_runner_test: %d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
