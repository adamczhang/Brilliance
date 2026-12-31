"""Hidden Windows server consoles, log summaries, Ctrl-Break shutdown, and config reload."""

from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys
import time


class PathRefusal(ValueError):
    """The Desktop maps this diagnostic to its folder-name remedy (exit 2)."""


# Plan::tier_line uses humanb, so keep its rounded sizes and exact unit counts.
_COUNT = r"[0-9]{1,20}"
_SIZE = rf"{_COUNT}(?:\.[0-9]{{2}})? (?:[KMGT]i)?B"
_TIER = rf"({_SIZE}) \(({_COUNT})\)"
_PLACEMENT = re.compile(
    rf"I(?:\[([0-9]{{1,2}})\])? tiers: rank ([0-9]{{1,2}}) routed experts: VRAM {_TIER}, "
    rf"pinned pool {_TIER}, RAM store ({_SIZE}) \(({_COUNT}) of a {_SIZE} budget\), "
    rf"drive {_TIER}(?:, mapped {_TIER})?; file tier:")
_PPC = re.compile(r"I process-per-card: rank ([0-7]) of ([2-8]) \(job ([A-Za-z0-9_.-]{1,64})\),")
_MOVER = re.compile(r"I(?:\[([0-9]{1,2})\])? mover: [0-9]+ dispatches, [0-9]+ promotions,")
_READS = re.compile(rf"  file tier: ({_COUNT}) demand reads \(({_SIZE})\),")
_COPIES = re.compile(rf"  expert ram: ({_COUNT}) weights copied from RAM \(({_SIZE})\) and ")
_TRANSFERS = re.compile(
    rf"I(?:\[([0-9]{{1,2}})\])? expert transfers: rank ([0-9]{{1,2}}), "
    rf"({_COUNT}) RAM weights \(({_SIZE})\), ({_COUNT}) file reads \(({_SIZE})\), "
    rf"({_SIZE}) prefill staged, ({_COUNT}) promotions, ({_COUNT}\.[0-9]{{2}}) s waiting on windows")


def _expert_rows(log):
    """One process log. A new session or repeated placement supersedes earlier observations."""
    rows = {}
    ppc = mover = None
    single = False
    for line in log.splitlines():
        # Mover::report is one message. Only its indented continuation lines
        # belong to this rank. Stager bytes and relaid bytes overlap demand reads.
        if mover is not None and line.startswith("  "):
            if match := _READS.match(line):
                mover["reads"] = f"{match[1]} ({match[2]})"
            elif match := _COPIES.match(line):
                mover["copies"] = f"{match[1]} ({match[2]})"
            continue
        mover = None
        if re.match(r"I Brilliance Runtime: engine [0-9]+ opened session ", line):
            rows.clear()
            ppc = None
            single = False
        elif match := _PPC.match(line):
            rows.clear()
            ppc = match.groups()
            single = False
        elif match := _PLACEMENT.match(line):
            tag, rank, *values = match.groups()
            if (tag is not None and tag != rank) or (ppc and rank != ppc[0]):
                continue
            if rank in rows:
                rows.clear()
            single = tag is None and rank == "0" and not ppc
            labels = ("VRAM", "pinned RAM", "RAM store", "drive", "mapped")
            tiers = [f"{label} {size} ({count})" for label, size, count in
                     zip(labels, values[::2], values[1::2]) if size is not None]
            rows[rank] = {"placement": ", ".join(tiers)} if any(int(n) for n in values[1::2] if n) else {}
        elif match := _TRANSFERS.fullmatch(line):
            tag, rank, copies, ram, reads, file_bytes, staged, promotions, wait = match.groups()
            if (tag is not None and tag != rank) or (ppc and rank != ppc[0]):
                continue
            rows.setdefault(rank, {}).update(
                copies=f"{copies} ({ram})", reads=f"{reads} ({file_bytes})",
                details=f", prefill staged {staged}, promotions {promotions}, staging window wait {wait} s")
        elif match := _MOVER.match(line):
            rank = match[1] or ("0" if single and len(rows) == 1 else None)
            if rank is not None and (not ppc or rank == ppc[0]):
                # A long log can retain a tagged report past the startup lines.
                mover = rows.setdefault(rank, {})
                mover.pop("copies", None)
                mover.pop("reads", None)
                mover.pop("details", None)
    return ppc, rows


def expert_streaming(log, follower_log=None):
    """Local display only. Use only validated figures, never paths or free-form log text."""
    ppc, rows = _expert_rows(log)
    if follower_log and ppc and ppc[0] == "0":
        for rank in range(1, int(ppc[1])):
            other, follower = _expert_rows(follower_log(rank))
            if other == (str(rank), *ppc[1:]):
                rows.update(follower)
    lines = []
    for rank in sorted(rows, key=int):
        row = rows[rank]
        if row:
            lines.append(f"Rank {rank} | Startup placement (routed units) | {row.get('placement', 'unknown')}")
            lines.append(f"Observed RAM copies (weights) {row.get('copies', 'unknown')}, "
                         f"file reads {row.get('reads', 'unknown')}{row.get('details', '')}")
    return lines


def is_source_tree(root):
    return (root / "cmake/RadWindows.cmake").is_file() and not os.path.lexists(root / "MANIFEST.json")


def launch_executable(root: Path, explicit="") -> Path:
    """Return the candidate for launch or setup. Only a checkout can use build-win."""
    if explicit:
        return Path(explicit).absolute()
    packaged = root / "bin/radiance.exe"
    if not packaged.is_file() and is_source_tree(root):
        built = root.parent / "build-win/hip/bin/radiance.exe"
        if built.is_file():
            return built
    return packaged


def hidden_console():
    # CREATE_NO_WINDOW would leave the engine without a console to attach to.
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return dict(creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
                stdin=subprocess.DEVNULL)


def _log_server(exe, config, log, mode):
    # This small waiter survives the launcher. Only radiance and its ranks share
    # the new console, so Ctrl-Break cannot interrupt writing the final status.
    with open(log, mode, buffering=0) as output:
        try:
            server = subprocess.Popen([exe, "--config", config], **hidden_console(),
                                      stdout=output, stderr=subprocess.STDOUT)
        except OSError as exc:
            output.write(f"{exc}\r\n".encode("utf-8", "replace"))
            return 1
        try:
            print(server.pid, flush=True)
        except OSError:
            pass  # the launcher left, still collect the exit status
        status = ct.c_int32(server.wait()).value  # cmd's signed errorlevel
        output.write(f"radiance exit status {status}\r\n".encode("ascii"))
    return 0


def check_background_paths(exe: Path, config: Path, log: Path):
    """Apply the same path restrictions before previewing or writing a launch log."""
    for path in map(os.path.abspath, (exe, config, log)):
        if "!" in str(path) or "%" in str(path):
            raise PathRefusal("serve-bg: stopped: Brilliance can't start from a folder whose path "
                              f"contains ! or %: {path}. Move or rename the folder.")


def background(exe: Path, config: Path, log: Path, env: dict[str, str], append=True) -> int:
    """Return the actual server/supervisor PID. env is the complete child environment."""
    exe, config, log = (Path(os.path.abspath(p)) for p in (exe, config, log))
    check_background_paths(exe, config, log)
    if not exe.parent.is_dir() or not config.is_file():
        raise FileNotFoundError(f"radiance did not start: no such bin or config ({exe.parent}, {config})")
    log.parent.mkdir(parents=True, exist_ok=True)
    waiter = subprocess.Popen(
        [sys.executable, "-I", "-B", __file__, "--log-server", exe,
         config, log, "ab" if append else "wb"], env=env,
        creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    # Do not wait for EOF: the logging process lives as long as the server.
    with waiter.stdout:
        pid = waiter.stdout.readline().strip()
    if not pid.isdigit():
        raise RuntimeError(f"radiance did not start (see {log})")
    return int(pid)


def _kernel():
    dll = ct.WinDLL("kernel32", use_last_error=True)
    dll.CloseHandle.argtypes = [wt.HANDLE]
    return dll


class _ProcessEntry(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("usage", wt.DWORD), ("pid", wt.DWORD),
                ("heap", ct.c_size_t), ("module", wt.DWORD), ("threads", wt.DWORD),
                ("parent", wt.DWORD), ("priority", wt.LONG), ("flags", wt.DWORD),
                ("name", wt.WCHAR * 260)]


def snapshot() -> list[tuple[int, int, str]]:
    """System-wide (pid, parent pid, image name) including inaccessible processes."""
    k = _kernel()
    k.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
    k.CreateToolhelp32Snapshot.restype = wt.HANDLE
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wt.HANDLE, ct.POINTER(_ProcessEntry)]
    handle = k.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if handle == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        entry = _ProcessEntry()
        entry.size = ct.sizeof(entry)
        if not k.Process32FirstW(handle, ct.byref(entry)):
            raise ct.WinError(ct.get_last_error())
        rows = []
        while True:
            rows.append((entry.pid, entry.parent, entry.name))
            if not k.Process32NextW(handle, ct.byref(entry)):
                if ct.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise ct.WinError(ct.get_last_error())
                return rows
    finally:
        k.CloseHandle(handle)


@contextmanager
def _query(pid):
    k = _kernel()
    k.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k.OpenProcess.restype = wt.HANDLE
    handle = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    try:
        yield k, handle
    finally:
        if handle:
            k.CloseHandle(handle)


def image_path(pid: int) -> Path | None:
    with _query(pid) as (k, handle):
        k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, wt.LPDWORD]
        buf = ct.create_unicode_buffer(32768)
        size = wt.DWORD(len(buf))
        if handle and k.QueryFullProcessImageNameW(handle, 0, buf, ct.byref(size)):
            return Path(buf.value)
    return None


def command_line(pid: int) -> str:
    # ProcessCommandLineInformation returns a UNICODE_STRING in the supplied
    # buffer. No debug privilege or access to the process's memory is needed.
    class UnicodeString(ct.Structure):
        _fields_ = [("length", wt.USHORT), ("capacity", wt.USHORT), ("text", ct.c_void_p)]

    with _query(pid) as (_, handle):
        query = ct.WinDLL("ntdll").NtQueryInformationProcess
        query.argtypes = [wt.HANDLE, wt.ULONG, ct.c_void_p, wt.ULONG, wt.PULONG]
        buf = ct.create_string_buffer(65536 + ct.sizeof(UnicodeString))
        if not handle or query(handle, 60, buf, len(buf), None) != 0:
            return ""
        value = UnicodeString.from_buffer(buf)
        return ct.wstring_at(value.text, value.length // 2) if value.length else ""


def running(pid: int) -> bool:
    return bool(pid) and any(p == pid for p, _, _ in snapshot())


def _send(exe, *args):
    # CreateProcess directly avoids a hidden shell zone prompt (issue #22).
    proc = subprocess.Popen([exe, "--send-ctrl-break", *args], **hidden_console(),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.wait()


def _candidates(root, pid):
    yield root / "bin" / "radiance.exe"
    own = image_path(pid)
    if own and own.name.lower() == "radiance.exe":
        yield own
    if is_source_tree(root):
        for build in ("hip", "host"):
            yield root.parent / "build-win" / build / "bin" / "radiance.exe"


def stop_delivery(output: bytes, pid: int) -> str:
    """Only a single complete record for the managed PID proves delivery or rejection."""
    records = [line for line in output.splitlines() if line.startswith(b"brilliance-stop:")]
    for state in ("sent", "rejected"):
        if records == [f"brilliance-stop: v1 {pid} {state}".encode("ascii")]:
            return state
    return "unknown"


def stop(root: Path, pid: int, wait_s=120, exe="") -> int:
    def acknowledge(state):
        print(f"brilliance-stop: v1 {pid} {state}", flush=True)

    rows = snapshot()
    if not pid or not any(p == pid for p, _, _ in rows):
        print(f"stop: {pid} is not running")
        return 0
    ranks = [p for p, parent, name in rows if parent == pid and name.lower() == "radiance.exe"]
    if ranks:
        print(f"stop: {pid} supervises {len(ranks)} rank process(es): {', '.join(map(str, ranks))}")

    if exe and not Path(exe).is_file():
        acknowledge("rejected")
        print(f"stop: -Exe {exe}: no such file")
        return 1
    candidates = [Path(os.path.abspath(exe))] if exe else list(_candidates(root, pid))
    for sender in candidates:
        # With no target, exit 1 is usage. Older builds reject the flag with 2.
        if sender.is_file() and _send(sender) == 1:
            break
    else:
        acknowledge("rejected")
        print("stop: no radiance.exe that takes --send-ctrl-break "
              f"(looked at: {'; '.join(map(str, candidates))}). "
              "Build radiance, or give one with -Exe. Nothing was sent.")
        return 1
    try:
        code = _send(sender, str(pid))
    except FileNotFoundError:
        acknowledge("rejected")
        raise
    # A pipeline peer can drain this stage between snapshot() and AttachConsole.
    # Windows can release the console before the exiting PID disappears. Never
    # retry the signal, and still check any ranks from the original snapshot.
    if code not in (0, 2):
        if code in (4, 5):  # documented send and shield failures
            acknowledge("rejected")
        print(f"stop: radiance --send-ctrl-break could not reach {pid}'s console "
              f"(exit {code}: 2 attach, 4 send, 5 shield; {sender})")
        return 1
    if code == 0:
        acknowledge("sent")
        print(f"stop: Ctrl-Break to {pid}'s console (radiance --send-ctrl-break, {sender})", flush=True)
    start = time.monotonic()
    limit = min(1.0, wait_s) if code == 2 else wait_s
    while running(pid):
        if time.monotonic() - start >= limit:
            if code == 2:
                acknowledge("rejected")
                print(f"stop: could not attach to {pid}'s console (exit 2, {sender}). Process still running.")
                return 1
            print(f"stop: {pid} still running after {wait_s} s. Not killed; ask the user.")
            return 3
        time.sleep(0.25)
    if code == 2:
        print(f"stop: {pid} exited before Ctrl-Break could attach")
    print(f"stop: {pid} exited in {time.monotonic() - start:.1f} s")
    left = [str(p) for p in ranks if running(p)]
    if left:
        print(f"stop: rank process(es) {', '.join(left)} still running after their supervisor left. "
              "Not killed; ask the user.")
        return 3
    return 0


def _set_event(name):
    k = _kernel()
    k.OpenEventW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
    k.OpenEventW.restype = wt.HANDLE
    k.SetEvent.argtypes = [wt.HANDLE]
    handle = k.OpenEventW(2, False, name)  # EVENT_MODIFY_STATE
    if not handle:
        return False
    try:
        return bool(k.SetEvent(handle))
    finally:
        k.CloseHandle(handle)


def reload_server(pid: int) -> int:
    match = re.search(r'--config\s+(?:"([^"]*)"|(\S+))', command_line(pid), re.I)
    if match:
        file = match[1] or match[2]
        print(f"reload: process {pid} rereads {file}")
        tmp = os.environ.get("TEMP")
        if (tmp and Path(os.path.abspath(file)).parent == Path(os.path.abspath(tmp))
                and re.fullmatch(r"brilliance-.*-\d+\.yaml", Path(file).name, re.I)):
            print("reload: an older launcher made a temporary copy of this profile. "
                  "Edits to the original will not reach it. Stop the server with Ctrl-Break "
                  "and restart it with the current Brilliance Server launcher and the original profile.")
    elif running(pid):
        print(f"reload: process {pid}'s command line could not be read here (a service's needs an "
              "elevated shell); it rereads the file it was started on")
    for scope in ("Global", "Local"):
        name = f"{scope}\\Brilliance-Reload-{pid}"
        if _set_event(name):
            print(f"reload: set {name}; the server's log says what the reload did")
            return 0
    print(f"reload: nothing was reloaded: process {pid} takes no reload by its process id; "
          "if it is a radiance server, use POST /admin/reload on its port")
    return 2


def main(root: Path, command: str, argv: list[str]) -> int:
    argv = [a.lower() if a.startswith("-") else a for a in argv]
    parser = argparse.ArgumentParser(prog=command, allow_abbrev=False)
    if command == "pipeline":
        from . import pipeline
        return pipeline.main(root, argv)
    if command == "background":
        for key in ("bin", "config", "log"):
            parser.add_argument("-" + key, type=Path, required=True)
        parser.add_argument("-devices")
        parser.add_argument("-radiancehome")
        parser.add_argument("-ppc", action="store_true")
        parser.add_argument("-append", action="store_true")
        args = parser.parse_args(argv)
        env = os.environ.copy()
        if args.devices:
            env["HIP_VISIBLE_DEVICES"] = args.devices
        if args.radiancehome:
            env["RADIANCE_HOME"] = args.radiancehome
        if args.ppc:
            env["BRILLIANCE_PPC"] = "1"
        try:
            print(background(args.bin / "radiance.exe", args.config, args.log, env, args.append))
        except PathRefusal as exc:
            print(exc)
            return 2
        return 0

    parser.add_argument("-processid", type=int, required=True)
    if command == "reload":
        return reload_server(parser.parse_args(argv).processid)
    if command != "stop":
        raise ValueError(f"unknown process command: {command}")
    parser.add_argument("-waits", type=int, default=120)
    parser.add_argument("-exe", default="")
    args = parser.parse_args(argv)
    return stop(root, args.processid, args.waits, args.exe)


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "--log-server" or sys.argv[-1] not in ("ab", "wb"):
        raise SystemExit(2)
    raise SystemExit(_log_server(*sys.argv[2:]))
