"""Start two TP2 stages in sequence, then their proxy. Stop in reverse order."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

from . import model_files, processes, settings


def _say(message):
    print(f"serve-pipe: {time.strftime('%I:%M:%S %p').lstrip('0')} {message}", flush=True)


def _listeners():
    """(port, PID) pairs, including non-loopback listeners. No probe connections."""
    table = ct.WinDLL("iphlpapi").GetExtendedTcpTable
    table.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulong), ct.c_int,
                      ct.c_ulong, ct.c_int, ct.c_ulong]
    # The IPv4 and IPv6 OWNER_PID rows end in the PID. LocalPort is in network byte order.
    for family, layout, port_index in ((socket.AF_INET, "<6I", 2), (socket.AF_INET6, "<14I", 5)):
        size = ct.c_ulong()
        buf = None
        while True:
            status = table(buf, ct.byref(size), False, family, 3, 0)  # TCP_TABLE_OWNER_PID_LISTENER
            if status != 122:  # ERROR_INSUFFICIENT_BUFFER, also when the table grew
                break
            buf = ct.create_string_buffer(size.value)
        if status:
            raise ct.WinError(status)
        count, = struct.unpack_from("<I", buf)
        for index in range(count):
            row = struct.unpack_from(layout, buf, 4 + index * struct.calcsize(layout))
            yield socket.ntohs(row[port_index] & 0xffff), row[-1]


def _profile(root, name):
    path = model_files.find_profile(root, settings.user_dir(root), name)
    if not model_files.pipeline_required(path.read_text(encoding="utf-8-sig")):
        raise ValueError(f"serve-pipe: {path} is not a pipeline profile "
                         "(no RADIANCE_PIPE_REQUIRED=1 line)")
    return path


def _save(path, state):
    # A partial write must not lose the only record of a live stage.
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(state, stream, indent=2)
            stream.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_log(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _stage(root, args, state, state_path, index, buses):
    port = args.port + index + 1
    key = f"stage{index}"
    folder = Path(state["logdir"])
    log = folder / f"{key}.log"
    report = folder / f"{key}-serve-ps1.txt"
    settings = [f"RADIANCE_PIPE_STAGE={index}/2", f"BRILLIANCE_PIPE_JOB={state['job']}",
                f"BRILLIANCE_PIPE_LOG={folder / key}"]
    if args.cut > 0:
        settings.append(f"RADIANCE_PIPE_CUT={args.cut}")
    command = [sys.executable, "-I", "-B", root / "engine" / "manage.py", "serve",
               state["profile"], "-Bus", buses, "-Port", str(port), "-Background",
               "-NoPrompt", "-Log", log, "-Env", ",".join(settings + args.env)]
    if args.model:
        command.extend(["-Model", args.model])
    if args.exe:
        command.extend(["-Exe", args.exe])
    _say(f"stage {index} on buses {buses}, port {port} (log {log})")
    interrupted = False
    # The manager reserves stdout for exactly one PID. A diagnostic containing
    # a number on its own line must never become a target for cleanup.
    with report.open("wb") as output, tempfile.TemporaryFile(dir=folder) as reply:
        launcher = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=reply,
                                    stderr=output, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            code = launcher.wait()
        except KeyboardInterrupt:
            # The hidden launcher cannot see our Ctrl-C. Collect its PID line
            # before unwinding so the cleanup below can drain the stage.
            interrupted = True
            code = launcher.wait()
        reply.seek(0)
        raw_pid = reply.read().strip()
    if not raw_pid.isdigit() or not 0 < int(raw_pid) <= 0xffffffff:
        raise RuntimeError(f"serve-pipe: stage {index} did not start (see {report})")
    pid = state[key] = int(raw_pid)
    _save(state_path, state)
    if interrupted:
        raise KeyboardInterrupt
    if code:
        raise RuntimeError(f"serve-pipe: stage {index} did not start (see {report})")

    start = time.monotonic()
    while time.monotonic() - start < args.waits:
        text = _read_log(log).lower()
        if "exit status" in text or not processes.running(pid):
            break
        if "listening on" in text:
            _say(f"stage {index} listening ({pid}) after {round(time.monotonic() - start)} s")
            return
        time.sleep(1)
    tail = " | ".join(_read_log(log).rstrip().splitlines()[-3:])
    print(f"serve-pipe: stage {index} did not come up: {tail}")
    raise RuntimeError(f"stage {index}")


def _proxy(root, args, state, state_path, python):
    log = Path(state["logdir"]) / "proxy.log"
    port = args.port
    cmd = [python, "-I", "-B", root / "tools" / "pipe_proxy.py", "--port", str(port),
           "--first", str(port + 1), "--last", str(port + 2), "--listen", args.listen,
           "--log", log]
    proxy = subprocess.Popen(cmd, **processes.hidden_console(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    state["proxy"] = proxy.pid
    _save(state_path, state)
    for _ in range(50):
        if proxy.poll() is not None:
            break
        if (port, proxy.pid) in _listeners():
            return
        time.sleep(0.2)
    raise RuntimeError(f"the proxy did not listen on {port} (see {log})")


def _stop_all(root, state, exe):
    # Ctrl-Break also works for the proxy in its private console. Check the
    # command line before touching a PID from a possibly stale state file.
    failed = False
    for key, label in (("proxy", "the proxy"), ("stage1", "stage 1"), ("stage0", "stage 0")):
        pid = state.get(key)
        if not pid:
            continue
        try:
            if not processes.running(pid):
                if key != "proxy":
                    print(f"serve-pipe: {label} ({pid}) is not running")
                continue
            sender = exe
            if key == "proxy":
                cmd = processes.command_line(pid)
                port = int(state["port"])
                if not re.search(rf'[/\\]pipe_proxy\.py"?\s+--port\s+{port}(?:\s|$)', cmd, re.I):
                    print(f"serve-pipe: cannot verify the proxy ({pid}); nothing sent to it")
                    failed = True
                    continue
                # With a custom build the stage's own executable may be the only
                # sender available when a later -Stop omits -Exe.
                if not exe and not (root / "bin" / "radiance.exe").is_file():
                    for stage in ("stage1", "stage0"):
                        image = processes.image_path(state[stage]) if state.get(stage) else None
                        if image and image.name.lower() == "radiance.exe":
                            sender = image
                            break
                _say(f"stopping the proxy ({pid})")
            else:
                _say(f"stopping {label} ({pid}) with Ctrl-Break")
            if processes.stop(root, pid, exe=sender):
                failed = True
        except (OSError, ValueError) as exc:
            print(f"serve-pipe: could not stop {label} ({pid}): {exc}")
            failed = True
    left = [str(state.get(k)) for k in ("stage0", "stage1", "proxy") if processes.running(state.get(k))]
    if left:
        print(f"serve-pipe: still running: {', '.join(left)} -- left for a person to decide about "
              "(nothing is force-ended)")
    return 3 if left or failed else 0


def main(root: Path, argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="serve-pipe", allow_abbrev=False)
    for name in ("profile", "first", "last", "exe", "logdir", "state", "model"):
        parser.add_argument("-" + name, default="")
    parser.add_argument("-port", type=int, default=8000)
    parser.add_argument("-cut", type=int, default=0)
    parser.add_argument("-listen", default="127.0.0.1")
    parser.add_argument("-python", default=sys.executable)
    parser.add_argument("-staggers", type=int, default=90)
    parser.add_argument("-waits", type=int, default=900)
    parser.add_argument("-env", action="append", default=[])
    parser.add_argument("-stop", action="store_true")
    args = parser.parse_args(argv)
    port = args.port
    folder = Path(os.path.abspath(args.logdir or root / "logs" / f"pipe-{port}"))
    path = Path(args.state or folder.parent / f"pipe-{port}.json")
    previous = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else None
    if args.stop:
        if previous is None:
            print(f"serve-pipe: no pipeline state at {path}")
            return 0
        code = _stop_all(root, previous, args.exe)
        if not code:
            path.unlink(missing_ok=True)
            _say("stopped")
        return code

    if not (args.profile and args.first and args.last):
        raise ValueError("serve-pipe: -Profile, -First and -Last are needed (or -Stop)")
    if not 1 <= port <= 65533:
        raise ValueError("serve-pipe: -Port and the two following ports must be valid TCP ports")
    profile = _profile(root, args.profile)
    if args.model:
        if not Path(args.model).is_file():
            raise ValueError(f"serve-pipe: no model file {args.model}")
        args.model = os.path.abspath(args.model)
    python = shutil.which(args.python)
    if not python:
        raise ValueError("serve-pipe: Python 3 is required for the proxy. Give its executable path with -Python.")
    if previous and any(processes.running(previous.get(k)) for k in ("stage0", "stage1", "proxy")):
        raise RuntimeError(f"serve-pipe: a pipeline on port {port} is running ({path}): stop it first (-Stop)")
    used = {p for p, _ in _listeners()}
    for p in range(port, port + 3):
        if p in used:
            raise RuntimeError(f"serve-pipe: port {p} is in use")
    folder.mkdir(parents=True, exist_ok=True)
    job = f"p{port}-" + time.strftime("%Y%m%d%H%M%S")
    state = dict(job=job, port=port, profile=str(profile), first=args.first, last=args.last,
                 logdir=str(folder), stage0=0, stage1=0, proxy=0)
    _save(path, state)
    try:
        _stage(root, args, state, path, 0, args.first)
        if args.staggers > 0:
            _say(f"waiting {args.staggers} s before stage 1 (one big load at a time)")
            time.sleep(args.staggers)
        if not processes.running(state["stage0"]):
            raise RuntimeError("stage 0 ended while stage 1 waited")
        _stage(root, args, state, path, 1, args.last)
        _proxy(root, args, state, path, python)
        _say(f"pipeline {job} serving on {args.listen}:{port} (stage 0 {state['stage0']}, "
             f"stage 1 {state['stage1']}, proxy {state['proxy']}); state {path}")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        _say(f"failed: {exc}; stopping what started")
        _stop_all(root, state, args.exe)
        return 1
