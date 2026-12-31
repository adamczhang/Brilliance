"""Explicit Windows host-build regression. Only the two dedicated build targets are staged."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


MODULES = tuple(f"brl_{name}.dll" for name in
                (Path(__file__).resolve().parents[1] / "cmake" / "rank-modules.txt").read_text(
                    encoding="utf-8").splitlines())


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
            "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "KMP_BLOCKTIME", "KMP_LIBRARY", "FIXTURE_OMP", "FIXTURE_LAST_RESORT",
            "BRILLIANCE_PPC_LAST_RESORT", "FIXTURE_FETCHED", "FIXTURE_COUNT", "FIXTURE_FETCH_EXIT", "BRILLIANCE_PPC_MODELS",
            "BRL_BRT_PPC_BOUND", "BRL_BRT_PPC_GENERATION", "BRILLIANCE_MAILBOX_SECTIONS",
            "BRILLIANCE_PPC_RING_MIB", "BRILLIANCE_PPC_PIN_LIMIT_GIB", "BRILLIANCE_PPC_RAM_FLOOR_GIB",
            "BRILLIANCE_PIN_LIMIT_GIB",
            "BRILLIANCE_PPC", "BRILLIANCE_PPC_JOB", "BRILLIANCE_PPC_RANK", "BRILLIANCE_PPC_RANK_CARD",
            "BRILLIANCE_PPC_WORLD",
            "BRILLIANCE_PPC_SUPERVISOR", "BRILLIANCE_PPC_SEAM", "BRILLIANCE_DEVICE", "BRL_BRT_PRIVATE_IMPL",
            "BRILLIANCE_TEST_PPC_FAIL_LAUNCH", "FIXTURE_BAD_PROBE", "FIXTURE_BAD_WHOLE", "FIXTURE_SLOW_WHOLE",
            "FIXTURE_DUPLICATE", "RADIANCE_HOME", "RADIANCE_KERNELS",
        }:
            del env[key]
    # Synthetic ordinals for physical_cards. The child has no device code.
    env["HIP_VISIBLE_DEVICES"] = "5,2"
    profile = "my profile.yaml"
    args = ("--config", profile)
    yaml = ("server:\n  process-per-card: true\nmodels:\n  demo:\n"
            "    model: placeholder.rad\n    tp: 2\n    plan-only: true\n    deterministic: true\n")

    # Ordinal 2 is bus 3 and ordinal 5 bus 9. HIP shows them in that order whatever the list's, so one
    # process's rank 0 holds ordinal 2, which the profile counts as card 0.
    in_order = (("2", "0"), ("5", "1"))

    def case(label, expected, *, argv=args, config=yaml, changes=None, seen=(), message="", cards=in_order):
        cwd = root / label
        cwd.mkdir()
        (cwd / "placeholder.rad").touch()  # attributes only
        if "@bakon@" in config:
            stub = cwd / "deepseek-v4.1-flash-1214-uncensored.rad"
            stub.write_bytes(b"wrong size")
            config = config.replace("@bakon@", stub.as_posix())
        for mark, name in (("@stub@", "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad"),
                           ("@second@", "deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad")):
            if mark not in config:
                continue
            stub = cwd / name
            template = cwd / "deepseek41-1214-minja.jinja"
            stub.write_bytes(b"wrong size")
            template.write_bytes(b"fixture")
            config = config.replace(mark, stub.as_posix()).replace("@template@", template.as_posix())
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
            require(phase("prelaunch") in output and found["probe"] == local["HIP_VISIBLE_DEVICES"], detail)
        require(found.get("whole", "2,5") == "2,5", detail)  # the operator's list in rising order
        jobs = set()
        for key, (ordinal, number) in zip(("rank0", "rank1"), cards):
            if key in found:
                job, supervisor, mask, card = found[key].split()
                require(supervisor == str(proc.pid) and mask == ordinal and card == number, detail)
                jobs.add(job)
        if expected == 0:
            bus = {"2": "3", "5": "9"}
            for rank, (ordinal, _) in enumerate(cards):
                require(any(f"rank {rank} pid " in part and f"card {ordinal} bus {bus[ordinal]}" in part
                            for part in output.replace("(", ";").split(";")), detail)
        if jobs:
            require(len(jobs) == 1, detail)
            check_released(jobs.pop())
        print("PASS", label)

    case("missing sibling", 2, message="required sibling")
    shutil.copyfile(fixture, ranks / "radiance.exe")
    # Synthetic ranks never load code. Only bin may hold the rank DLLs.
    for name in MODULES:
        (ranks / name).write_bytes(b"fixture only")
    engine_dll = ranks / "brl_engine.dll"
    case("missing engine", 2, message="brl_engine.dll")
    engine_dll.mkdir()
    case("engine directory", 2, message="brl_engine.dll")
    engine_dll.rmdir()
    engine_dll.write_bytes(b"fixture only")
    for name in MODULES:
        dll = ranks / name
        dll.unlink()
        case(f"missing {name}", 2, message=name)
        dll.write_bytes(b"fixture only")
    private = ranks / MODULES[0]
    duplicate = stage / private.name
    duplicate.write_bytes(b"fixture only")
    case("private in supervisor", 2, message="must be absent from runtime/brt")
    duplicate.unlink()
    private.unlink()
    private.mkdir()
    case("private directory", 2, message=private.name)
    private.rmdir()
    private.touch()
    case("empty private DLL", 2, message=private.name)
    private.unlink()
    os.link(engine_dll, private)
    case("aliased rank DLL", 2, message="unavailable or redirected")
    private.unlink()
    private.write_bytes(b"fixture only")
    for i, argv in enumerate(((), ("--ppc-probe",), ("--ppc-rank", "0"), ("--service", "x"),
                              ("--list-cards",), ("--help",), ("--config", ""), ("--config", "--ppc-rank"),
                              (*args, "--check"), (*args, "--ppc-rank", "1"), (*args, *args))):
        case(f"argv-{i}", 2, argv=argv, message="accepts only")
    for key in ("BRILLIANCE_PPC_RANK", "BRILLIANCE_PPC_RANK_CARD", "BRILLIANCE_PPC_JOB", "BRILLIANCE_PPC_WORLD",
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
    children = ("probe", "whole", "rank0", "rank1")
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    require(ctypes.windll.kernel32.GetProcessAffinityMask(
        ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)), "process affinity")
    team = max(1, bin(mask.value).count("1") // 2)
    # The ranks of every GPU model share the CPU and wait passively (DS1214 alone did until 2026-12-22).
    case("ordinary team", 0, changes={"FIXTURE_OMP": f"{team}/PASSIVE//"}, seen=children)
    case("ordinary inherited team", 0, seen=children,
         changes={"OMP_NUM_THREADS": "3", "KMP_BLOCKTIME": "50", "FIXTURE_OMP": "3//50/"})
    # The last resort (core/ppc/life.h) is on unless the user turns it off; no launch sets it.
    case("last resort default", 0, seen=children, changes={"FIXTURE_LAST_RESORT": "/"})
    for value in ("off", "on"):
        case("last resort " + value, 0, seen=children, config=shaped,
             changes={"BRILLIANCE_PPC_LAST_RESORT": value, "FIXTURE_LAST_RESORT": value + "/"})
    # A model named by its repository is fetched once, before a rank starts. A stand-in counts the calls;
    # nothing here reaches a network.
    import _winapi
    engine = package / "engine"
    engine.mkdir()
    (engine / "manage.py").write_text(r"""
import os
from pathlib import Path
import sys

command, repo, dest, option, note = sys.argv[1:]
assert sys.flags.isolated and sys.dont_write_bytecode
assert command == "hfget" and option == "-ResolvedTo" and Path(note).is_absolute()
with Path(os.environ["FIXTURE_COUNT"]).open("a", encoding="ascii") as f:
    f.write(repo + "\n")
if os.environ.get("FIXTURE_FETCH_EXIT"):
    sys.exit(int(os.environ["FIXTURE_FETCH_EXIT"]))
Path(dest).mkdir(parents=True, exist_ok=True)
(Path(dest) / "m.rad").touch()
Path(note).write_text(dest, encoding="utf-8")
""", encoding="ascii")
    cache, count = root / "hf cache", root / "fetches"
    named = yaml.replace("placeholder.rad", "owner/name").replace(
        "server:", f'server:\n  download-dir: "{cache.as_posix()}"')
    interpreter = Path(sys.executable).parent
    case("repository missing private Python", 1, config=named, seen=("probe", "whole"),
         message="fetcher is incomplete", changes={"FIXTURE_COUNT": str(count),
                                                   "PATH": str(interpreter) + os.pathsep + env.get("PATH", "")})
    require(not count.exists(), "the incomplete package used Python from PATH")
    runtime = package / "runtime" / "python"
    _winapi.CreateJunction(str(interpreter), str(runtime))
    try:
        case("repository", 0, config=named, seen=children,
             changes={"FIXTURE_COUNT": str(count),
                      "FIXTURE_FETCHED": f"demo\towner/name\t{cache.as_posix()}/owner/name/m.rad\n"})
        require(count.read_text(encoding="ascii") == "owner/name\n", "the repository was not fetched exactly once")
        case("repository not fetched", 1, config=named, seen=("probe", "whole"), message="no rank was started",
             changes={"FIXTURE_COUNT": str(count), "FIXTURE_FETCH_EXIT": "1"})
        require(count.read_text(encoding="ascii") == "owner/name\n" * 2, "the failing fetch did not run once")
    finally:
        runtime.rmdir()  # Remove only the fixture junction.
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
    # No model needs the bound launch: these start their ranks as any profile does.
    case("ordinary DS1214 profile", 0, config=shaped + "    expert-profile: ds41-1214-live-expert-profile-43l.json\n",
         seen=children)
    case("ordinary DS1214 fp8", 0, config=shaped + "    kv-cache-dtype: fp8\n", seen=children)
    coupled = (shaped.replace("num-speculative-tokens: 0", "num-speculative-tokens: 5") +
               "    draft-coupling: on\n    draft-window: fixed\n    draft-verify: traversal\n"
               "    draft-hybrid: off\n")
    case("bound DS1214 missing spechub", 2, changes=bound, config=coupled,
         message="requires DS1214 with its template or a supported TP4 profile")
    coupled = coupled.replace("libr4d,libref", "libr4d,spechub,libref")
    case("ordinary DS1214 coupled", 0, config=coupled, seen=children)
    bakon_two = coupled.replace('"@stub@"\n    override-chat-template: "@template@"', '"@bakon@"')
    case("ordinary bakon3 coupled", 0, config=bakon_two, seen=children)
    # The 1.83 bpw 1214 file (V2) has no row in the bound launch and needs none.
    second = coupled.replace('"@stub@"', '"@second@"') + "    expert-profile: ds41-1214-live-expert-profile-43l.json\n"
    case("ordinary DS1214 V2 coupled", 0, config=second, seen=children)
    bakon_coupled = coupled.replace('"@stub@"\n    override-chat-template: "@template@"', '"@bakon@"').replace(
        "tp: 2", "tp: 4")
    case("bound bakon3 coupled stub", 1, changes=bound, config=bakon_coupled,
         message="input or image identity unavailable")
    case("bound DS1214 coupled stub", 1, changes=bound, config=coupled,
         message="input or image identity unavailable")
    # A bound launch wants draft-hybrid: off, and the profile says it: nothing changes a setting on the way.
    unset = coupled.replace("    draft-hybrid: off\n", "")
    hybrid = coupled.replace("draft-hybrid: off", "draft-hybrid: on")
    for label, config in (("unset", unset), ("on", hybrid)):
        case("bound DS1214 coupled, hybrid " + label, 2, changes=bound, config=config,
             message="requires DS1214 with its template or a supported TP4 profile")
        case("ordinary DS1214 coupled, hybrid " + label, 0, config=config, seen=children)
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
    # The ranks load the plugins, so they check the options, the model file and when to load it.
    case("options", 0, config=yaml + "    plugin-options: {example: {key: value}}\n", seen=children)
    case("malformed", 2, config="models: [")
    case("missing profile", 2, argv=("--config", "missing.yaml"))
    case("two models", 0, config=yaml + "  b: {model: placeholder.rad, tp: 2}\n", seen=children)
    case("two models, one on fewer cards", 2, config=yaml + "  b: {model: placeholder.rad}\n",
         seen=("probe",), message="cards")
    case("lazy", 0, config=yaml + "    preload: false\n", seen=children)
    case("bound two models", 2, changes=bound, config=yaml + "  b: {model: placeholder.rad, tp: 2}\n",
         message="one real model")
    case("bound lazy", 2, changes=bound, config=shaped + "    preload: false\n", message="preloaded")
    case("tp1", 2, config=yaml.replace("tp: 2", "tp: 1"), message="tp 2 to 8")
    case("no ppc", 2, config=yaml.replace("process-per-card: true", "process-per-card: false"))
    for value in ("0", "invalid"):
        case("override-" + value, 2, changes={"BRILLIANCE_PPC": value}, message="effective process-per-card")
    case("failed probe", 1, changes={"FIXTURE_BAD_PROBE": "1"}, seen=("probe",), message="staged probe")
    for rank, seen in (("0", ("probe", "whole")), ("1", ("probe", "whole", "rank0"))):
        case("failed launch " + rank, 1, changes={"BRILLIANCE_TEST_PPC_FAIL_LAUNCH": rank},
             seen=seen, message="a launch failed")
    case("duplicate single-card identity", 1, changes={"FIXTURE_DUPLICATE": "1"},
         seen=("probe", "whole"), message="missing or duplicated")
    case("both ranks", 0, seen=children, message="exit codes [0 0]")
    case("ascending list", 0, seen=("probe", "rank0", "rank1"), changes={"HIP_VISIBLE_DEVICES": "2,5"})
    # Without the second probe the start goes on in the list's order, and says so.
    unmatched = (("5", "1"), ("2", "0"))
    case("unmatched list", 0, seen=children, changes={"FIXTURE_BAD_WHOLE": "1"}, cards=unmatched,
         message="could not be matched by PCI address: staged probe did not exit successfully")
    case("unanswered list", 0, seen=children, cards=unmatched,
         changes={"FIXTURE_SLOW_WHOLE": "1", "BRILLIANCE_PROBE_TIMEOUT_MS": "5000"},
         message="could not be matched by PCI address")
    time.sleep(5)  # that probe is left to end by itself, and holds its image until then
    reserve = "memory:\n  card-headroom-mib: {%d: 256}\n" + yaml
    case("reserve on a card", 0, config=reserve % 1, seen=children,
         message="rank 1 holds card 1, which keeps 256 MiB free")
    case("reserve on a card that is not there", 2, config=reserve % 3, seen=("probe",),
         message="card-headroom-mib names card 3, which is not a usable card here")
    case("opt in", 0, config=yaml.replace("process-per-card: true", "process-per-card: false"),
         changes={"BRILLIANCE_PPC": "1"}, seen=children)


if __name__ == "__main__":
    host, fixture = (Path(p).resolve(strict=True) for p in sys.argv[1:])
    require(sys.platform == "win32" and host.name == "brt_ppc_host.exe" and
            fixture.name == "brt_ppc_fixture.exe" and host.parent == fixture.parent and
            not list(host.parent.glob("amdhip64*.dll")) and
            not any((host.parent / name).exists() for name in (*MODULES, "brl_engine.dll")),
            "dedicated host-build targets required")
    with tempfile.TemporaryDirectory(prefix="ppc fixture ", dir=host.parent) as tmp:
        regression(Path(tmp), host, fixture)
