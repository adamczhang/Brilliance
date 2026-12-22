"""Explicit Windows host-build regression. Only the two dedicated build targets are staged."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_released(job):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_ctl = kernel.OpenFileMappingW
    open_ctl.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    open_ctl.restype = wintypes.HANDLE
    handle = open_ctl(4, False, "Local\\Brilliance-" + job + "-ctl")  # FILE_MAP_READ
    error = ctypes.get_last_error()
    if handle:
        kernel.CloseHandle(wintypes.HANDLE(handle))
    require(not handle and error == 2, f"{job} control section still visible or unknown ({error})")


def regression(root, host, fixture):
    subprocess.run([str(fixture), "--release-cases"], cwd=root, check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    print("PASS bound release order")
    package = root / "host with spaces"
    stage = package / "runtime" / "brt"
    stage.mkdir(parents=True)
    ranks = package / "bin"
    ranks.mkdir(parents=True)
    exe = stage / "radiance.exe"
    shutil.copyfile(host, exe)
    for dll in host.parent.glob("*.dll"):
        shutil.copyfile(dll, stage / dll.name)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("BRILLIANCE_MODEL_", "BRILLIANCE_SERVER_", "RADIANCE_PIPE_")) or key in {
            "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "KMP_BLOCKTIME", "KMP_LIBRARY", "FIXTURE_OMP",
            "BRL_BRT_PPC_BOUND", "BRL_BRT_PPC_GENERATION", "BRILLIANCE_MAILBOX_SECTIONS",
            "BRILLIANCE_PPC_RING_MIB", "BRILLIANCE_PPC_PIN_LIMIT_GIB", "BRILLIANCE_PPC_RAM_FLOOR_GIB",
            "BRILLIANCE_PIN_LIMIT_GIB",
            "BRILLIANCE_PPC", "BRILLIANCE_PPC_JOB", "BRILLIANCE_PPC_RANK", "BRILLIANCE_PPC_WORLD",
            "BRILLIANCE_PPC_SUPERVISOR", "BRILLIANCE_PPC_SEAM", "BRILLIANCE_DEVICE", "BRL_BRT_PRIVATE_IMPL",
            "BRILLIANCE_TEST_PPC_FAIL_LAUNCH", "FIXTURE_BAD_PROBE", "FIXTURE_DUPLICATE", "RADIANCE_HOME", "RADIANCE_KERNELS",
        }:
            del env[key]
    # Synthetic ordinals for physical_cards. The child has no device code.
    env["HIP_VISIBLE_DEVICES"] = "5,2"
    profile = "my profile.yaml"
    args = ("--config", profile)
    yaml = ("server:\n  process-per-card: true\nmodels:\n  demo:\n"
            "    model: placeholder.rad\n    tp: 2\n    plan-only: true\n    deterministic: true\n")

    def case(label, expected, *, argv=args, config=yaml, changes=None, seen=(), message=""):
        cwd = root / label
        cwd.mkdir()
        (cwd / "placeholder.rad").touch()  # attributes only
        if "@bakon@" in config:
            stub = cwd / "deepseek-v4.1-flash-1214-uncensored.rad"
            stub.write_bytes(b"wrong size")
            config = config.replace("@bakon@", stub.as_posix())
        if "@stub@" in config:
            stub = cwd / "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad"
            template = cwd / "deepseek41-1214-minja.jinja"
            stub.write_bytes(b"wrong size")
            template.write_bytes(b"fixture")
            config = config.replace("@stub@", stub.as_posix()).replace("@template@", template.as_posix())
        (cwd / profile).write_text(config, encoding="utf-8")
        # A child resolved via cwd, PATH or a guessed env override must not work.
        shutil.copyfile(fixture, cwd / "radiance.exe")
        local = dict(env, PATH=str(cwd) + os.pathsep + env.get("PATH", ""),
                     BRILLIANCE_PPC_LOG=str(cwd / "leader.log"),
                     BRILLIANCE_PPC_EXE=str(cwd / "radiance.exe"))
        local.update(changes or {})
        with subprocess.Popen([str(exe), *argv], cwd=cwd, env=local, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            output = proc.communicate()[0].decode("utf-8", "replace")
        detail = f"{label} rc={proc.returncode}\n{output}"
        require(proc.returncode == expected and message in output, detail)
        def phase(name):
            return f"brt-ppc-host pid={proc.pid} phase={name} hip=absent"
        require(phase("before") in output and phase("after") in output and
                output.index(phase("before")) < output.index(phase("after")), detail)
        found = {p.stem: p.read_text(encoding="ascii") for p in cwd.glob("*.seen")}
        require(set(found) == set(seen), f"{found}\n{detail}")
        if "probe" in found:
            require(phase("prelaunch") in output and found["probe"] == "5,2", detail)
        jobs = set()
        for key, ordinal in (("rank0", "5"), ("rank1", "2")):
            if key in found:
                job, supervisor, mask = found[key].split()
                require(supervisor == str(proc.pid) and mask == ordinal, detail)
                jobs.add(job)
        if expected == 0:
            require("card 5 bus 9" in output and "card 2 bus 3" in output, detail)
        if jobs:
            require(len(jobs) == 1, detail)
            check_released(jobs.pop())
        print("PASS", label)

    case("missing sibling", 2, message="required sibling")
    shutil.copyfile(fixture, ranks / "radiance.exe")
    for i, argv in enumerate(((), ("--ppc-probe",), ("--ppc-rank", "0"), ("--service", "x"),
                              ("--list-cards",), ("--help",), ("--config", ""), ("--config", "--ppc-rank"),
                              (*args, "--check"), (*args, "--ppc-rank", "1"), (*args, *args))):
        case(f"argv-{i}", 2, argv=argv, message="accepts only")
    for key in ("BRILLIANCE_PPC_RANK", "BRILLIANCE_PPC_JOB", "BRILLIANCE_PPC_WORLD",
                "BRILLIANCE_PPC_SUPERVISOR", "RADIANCE_PIPE_STAGE", "RADIANCE_PIPE_REQUIRED"):
        case(key, 2, changes={key: "1"}, message="inherited rank")
    case("bootstrap", 2, changes={"BRL_BRT_PRIVATE_IMPL": "invalid"}, message="BRL_BRT_PRIVATE_IMPL")
    bound = {"BRL_BRT_PPC_BOUND": "1"}
    for i, value in enumerate(("", "0", "on", "true", "01", " 1", "1 ", "2", "invalid")):
        case(f"bound-invalid-{i}", 2, changes={"BRL_BRT_PPC_BOUND": value}, message="BRL_BRT_PPC_BOUND")
    case("bound profile lock", 2, changes=bound, argv=("--config", "missing.yaml"),
         message="lock and parse")
    case("retired reference", 2, changes=dict(bound, BRL_BRT_PRIVATE_IMPL="reference"),
         message="is retired")
    case("bound candidate", 2, changes=dict(bound, BRL_BRT_PRIVATE_IMPL="candidate"),
         message="is retired")
    case("bound ppc disabled", 2, changes=dict(bound, BRILLIANCE_PPC="0"),
         message="effective process-per-card")
    case("bound mailbox off", 2, changes=dict(bound, BRILLIANCE_MAILBOX_SECTIONS="off"),
         message="section mailboxes")
    for tp in (2, 3, 4):
        case(f"bound unrelated profile {tp}", 2, changes=bound,
             config=yaml.replace("tp: 2", f"tp: {tp}"), message="requires DS1214 with its template or a supported TP4 profile")
    shaped = yaml.replace("server:", "server:\n  kernels: libr4d,libref").replace("placeholder.rad", '"@stub@"\n    override-chat-template: "@template@"')
    shaped += "    num-speculative-tokens: 0\n"
    children = ("probe", "rank0", "rank1")
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    require(ctypes.windll.kernel32.GetProcessAffinityMask(
        ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)), "process affinity")
    team = max(1, bin(mask.value).count("1") // 2)
    case("ordinary team", 0, changes={"FIXTURE_OMP": "///"}, seen=children)
    for label, controls, expected in [
        ("defaults", {}, f"{team}/PASSIVE//"),
        ("team", {"OMP_NUM_THREADS": "3"}, "3/PASSIVE//"),
        ("wait", {"OMP_WAIT_POLICY": "ACTIVE"}, f"{team}/ACTIVE//"),
        ("blocktime", {"KMP_BLOCKTIME": "50"}, f"{team}//50/"),
        ("library", {"KMP_LIBRARY": "turnaround"}, f"{team}///turnaround"),
    ]:
        case("DS1214 workers " + label, 0, config=shaped, seen=children,
             changes=dict(controls, FIXTURE_OMP=expected))
    bakon = shaped.replace('"@stub@"\n    override-chat-template: "@template@"', '"@bakon@"')
    case("bakon3 default workers", 0, config=bakon, seen=children,
         changes={"FIXTURE_OMP": f"{team}/PASSIVE//"})
    case("bakon3 inherited workers", 0, config=bakon, seen=children,
         changes={"OMP_NUM_THREADS": "3", "OMP_WAIT_POLICY": "ACTIVE", "FIXTURE_OMP": "3/ACTIVE//"})
    case("unbound DS1214 profile", 2, config=shaped + "    expert-profile: ds41-1214-live-expert-profile-43l.json\n",
         message="requires the bound supervisor")
    case("unbound DS1214 fp8", 2, config=shaped + "    kv-cache-dtype: fp8\n",
         message="requires the bound supervisor")
    coupled = (shaped.replace("num-speculative-tokens: 0", "num-speculative-tokens: 5") +
               "    draft-coupling: on\n    draft-window: fixed\n    draft-verify: traversal\n"
               "    draft-hybrid: off\n")
    case("bound DS1214 missing spechub", 2, changes=bound, config=coupled,
         message="requires DS1214 with its template or a supported TP4 profile")
    coupled = coupled.replace("libr4d,libref", "libr4d,spechub,libref")
    case("unbound DS1214 coupled", 2, config=coupled, message="requires the bound supervisor")
    bakon_coupled = coupled.replace('"@stub@"\n    override-chat-template: "@template@"', '"@bakon@"').replace(
        "tp: 2", "tp: 4")
    case("unbound bakon3 coupled", 2, config=bakon_coupled, message="requires the bound supervisor")
    case("bound bakon3 coupled stub", 1, changes=bound, config=bakon_coupled,
         message="input or image identity unavailable")
    case("bound DS1214 coupled stub", 1, changes=bound, config=coupled,
         message="input or image identity unavailable")
    # Radiance 2.12.0 turns hybrid drafting on by default; the bound DSpark proofs ran without it.
    # Not set: bound with it off, and one line says so. Explicitly off (above): bound. On: refused.
    unset = coupled.replace("    draft-hybrid: off\n", "")
    hybrid = coupled.replace("draft-hybrid: off", "draft-hybrid: on")
    case("bound DS1214 coupled, hybrid unset", 1, changes=bound, config=unset,
         message="input or image identity unavailable")
    case("bound DS1214 coupled, hybrid unset, said", 1, changes=bound, config=unset,
         message="the profile does not set draft-hybrid; DS1214 drafting runs with it off")
    case("bound DS1214 coupled, hybrid on", 2, changes=bound, config=hybrid,
         message="requires DS1214 with its template or a supported TP4 profile")
    case("unbound DS1214 coupled, hybrid on", 2, config=hybrid, message="only with draft-hybrid: off")
    case("bound wrong world", 2, changes=bound, config=shaped.replace("tp: 2", "tp: 3"),
         message="requires DS1214 with its template or a supported TP4 profile")
    for key, value in (("BRL_BRT_PPC_GENERATION", "1"), ("BRILLIANCE_PIN_LIMIT_GIB", "1.5"),
                       ("BRILLIANCE_PPC_RING_MIB", "8x"), ("BRILLIANCE_PPC_PIN_LIMIT_GIB", "nan"),
                       ("BRILLIANCE_PPC_RAM_FLOOR_GIB", "bad")):
        case("bound " + key, 2, changes={**bound, key: value}, config=shaped,
             message="invalid bound launch inputs")
    for tp in (2, 4):
        case(f"bound incomplete inventory {tp}", 1, changes=bound,
             config=shaped.replace("tp: 2", f"tp: {tp}"), message="input or image identity unavailable")
    case("cpu", 2, changes={"BRILLIANCE_DEVICE": "host"}, message="GPU ranks")
    case("seam", 2, changes={"BRILLIANCE_PPC_SEAM": "1"}, message="in-process seam")
    case("mailbox", 2, changes={"BRILLIANCE_MAILBOX_SECTIONS": "off"}, message="section mailboxes")
    case("options", 2, config=yaml + "    plugin-options: {example: {key: value}}\n",
         message="cannot validate plugin-options")
    case("malformed", 2, config="models: [")
    case("missing profile", 2, argv=("--config", "missing.yaml"))
    case("missing model", 2, config=yaml.replace("placeholder.rad", "missing.rad"), message="local model")
    case("two models", 2, config=yaml + "  b: {model: placeholder.rad, tp: 2}\n", message="one real model")
    case("lazy", 2, config=yaml + "    preload: false\n", message="preloaded")
    case("tp1", 2, config=yaml.replace("tp: 2", "tp: 1"), message="tp 2 to 8")
    case("no ppc", 2, config=yaml.replace("process-per-card: true", "process-per-card: false"))
    for value in ("0", "invalid"):
        case("override-" + value, 2, changes={"BRILLIANCE_PPC": value}, message="effective process-per-card")
    case("failed probe", 1, changes={"FIXTURE_BAD_PROBE": "1"}, seen=("probe",), message="staged probe")
    for rank, seen in (("0", ("probe",)), ("1", ("probe", "rank0"))):
        case("failed launch " + rank, 1, changes={"BRILLIANCE_TEST_PPC_FAIL_LAUNCH": rank},
             seen=seen, message="a launch failed")
    case("duplicate single-card identity", 1, changes={"FIXTURE_DUPLICATE": "1"},
         seen=("probe",), message="missing or duplicated")
    case("both ranks", 0, seen=("probe", "rank0", "rank1"), message="exit codes [0 0]")
    case("opt in", 0, config=yaml.replace("process-per-card: true", "process-per-card: false"),
         changes={"BRILLIANCE_PPC": "1"}, seen=("probe", "rank0", "rank1"))


if __name__ == "__main__":
    host, fixture = (Path(p).resolve(strict=True) for p in sys.argv[1:])
    require(sys.platform == "win32" and host.name == "brt_ppc_host.exe" and
            fixture.name == "brt_ppc_fixture.exe" and host.parent == fixture.parent and
            not list(host.parent.glob("amdhip64*.dll")), "dedicated host-build targets required")
    with tempfile.TemporaryDirectory(prefix="ppc fixture ", dir=host.parent) as tmp:
        regression(Path(tmp), host, fixture)
