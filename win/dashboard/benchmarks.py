"""Configure and track BetterBench jobs owned by this Dashboard installation."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from user_data import disk_lock, load_json, store_json

PHASES = ("decode", "prefill", "concurrency")
ACTIVE = {"submitting", "held", "queued", "starting", "running", "lingering", "draining", "cancelling"}
JOB_ID = re.compile(r"\d{4}-\d{6}-[0-9a-f]{4}-dashboard-betterbench")
RUN_ID = re.compile(r"[0-9a-f]{32}")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def betterbench_python():
    configured = os.environ.get("BRILLIANCE_BETTERBENCH_PYTHON")
    if configured:
        path = Path(configured)
        return path.resolve() if path.is_absolute() and path.is_file() else None
    runtime = Path(__file__).resolve().parents[1] / "runtime/python"
    path = runtime / "python.exe"
    packages = runtime / "Lib/site-packages"
    return path if (path.is_file() and (packages / "betterbench/__init__.py").is_file()
                    and (packages / "numpy/__init__.py").is_file()) else None


def scheduler_script():
    configured = (os.environ.get("BRILLIANCE_DASHBOARD_SCHEDULER")
                  or os.environ.get("BRILLIANCE_DASHBOARD_RED_SCHEDULER"))
    if not configured:
        return None
    path = Path(configured)
    if path.is_absolute() and path.is_file():
        return path.resolve()
    raise ValueError("The local scheduler is unavailable. Set BRILLIANCE_DASHBOARD_SCHEDULER to its script and reopen Brilliance.")


def schedule_number(value, label, maximum):
    if type(value) not in (int, float) or not 0 < value <= maximum:
        raise ValueError(f"{label} must be greater than zero and at most {maximum:,}.")
    return value


def scheduler_command(script, args, cwd):
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(script), *args], cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=12,
                          creationflags=NO_WINDOW)


def read_scheduler_job(script, job_id, cwd):
    result = scheduler_command(script, ["show", job_id], cwd)
    if result.returncode:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(result.stdout.lstrip())
        return value if value.get("id") == job_id else None
    except (AttributeError, ValueError):
        return None


def process_alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258
        finally:
            kernel.CloseHandle(handle)
    return False


class Benchmarks:
    def __init__(self, app, package):
        self.app = app
        self.package = package
        self.root = app.user / "dashboard/benchmarks"

    def directory(self, run_id):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ValueError("Choose a BetterBench run.")
        folder = self.root / run_id
        if folder.resolve() != self.root.resolve() / run_id or not (folder / "run.json").is_file():
            raise ValueError("That BetterBench run is unavailable.")
        return folder

    def snapshot(self, folder):
        run = load_json(folder / "run.json", {})
        status = load_json(folder / "status.json", {"phase": "submitting", "message": ""})
        phase, message = status["phase"], status.get("message", "")
        job_id = run.get("job")
        if job_id and JOB_ID.fullmatch(job_id) and phase in ACTIVE:
            try:
                job = read_scheduler_job(run["scheduler"], job_id, folder)
            except (OSError, subprocess.TimeoutExpired):
                job = None
            if job:
                state = job.get("state")
                if state in ("held", "queued", "cancelled", "lingering"):
                    phase = state
                    message = {"held": "Waiting for manager approval.", "queued": "Waiting for a solo benchmark window.",
                               "cancelled": "Cancelled before starting.", "lingering": "Waiting for engine processes to exit."}[state]
                elif state in ("failed", "done"):
                    phase = state
                    message = message or ("BetterBench finished." if state == "done" else
                                          "The local scheduler reported a failed run. See its job log.")
                elif state == "running" and phase in ("submitting", "held", "queued", "cancelling"):
                    phase, message = "starting", "The local scheduler admitted the benchmark."
        elif phase in ACTIVE and not run.get("scheduler") and time.time() - run["created"] > 15:
            if not process_alive(status.get("pid") or run.get("pid")):
                phase, message = "failed", "The benchmark runner exited before reporting a result."
        return {"id": folder.name, "created": run["created"], "profile": run["launch"]["profile"],
                "phases": run["phases"], "quick": run["quick"], "buses": run["launch"]["buses"],
                "job": job_id, "phase": phase, "message": message, "model": status.get("model"),
                "has_result": phase == "done" and (folder / "summary.json").is_file(),
                "can_cancel": bool(job_id and phase in ("held", "queued"))}

    def runs(self, active_only=False):
        if not self.root.is_dir():
            return []
        records = []
        for folder in self.root.iterdir():
            if (not RUN_ID.fullmatch(folder.name) or folder.resolve() != self.root.resolve() / folder.name
                    or not (folder / "run.json").is_file()):
                continue
            try:
                if active_only:
                    status = load_json(folder / "status.json", {"phase": "submitting"})
                    # A completed worker no longer holds Radiance even if scheduler bookkeeping lags.
                    if status["phase"] in ("done", "failed", "cancelled"):
                        continue
                record = self.snapshot(folder)
                if active_only and record["phase"] in ("cancelled", "done", "failed"):
                    store_json(folder / "status.json", {"schema": 1, "phase": record["phase"],
                                                        "message": record["message"], "model": record["model"]})
                else:
                    records.append(record)
            except (ValueError, OSError, KeyError):
                continue
        return sorted(records, key=lambda item: item["created"], reverse=True)

    def active(self):
        return any(item["phase"] in ACTIVE for item in self.runs(active_only=True))

    def listing(self):
        try:
            scheduled = scheduler_script() is not None
            error = ""
        except ValueError as failure:
            scheduled, error = True, str(failure)
        if not error and not betterbench_python():
            error = "The bundled BetterBench runtime is unavailable. Extract the complete Brilliance ZIP."
        return {"runs": self.runs(), "scheduled": scheduled, "error": error, "observe": self.app.observe}

    def enqueue(self, body):
        from dashboard import model_file

        scheduler = scheduler_script()
        python = betterbench_python()
        if not python:
            raise ValueError("The bundled BetterBench runtime is unavailable. Extract the complete Brilliance ZIP.")
        phases = body.get("phases")
        quick = body.get("quick", True)
        if not isinstance(phases, list) or not phases or any(item not in PHASES for item in phases) or type(quick) is not bool:
            raise ValueError("Choose at least one BetterBench phase.")
        launch = {key: body[key] for key in ("profile", "model_path", "buses", "context", "parallel", "drafting")
                  if key in body}
        name, profile, source, info, buses, *_rest = self.app.launch_options(launch)
        model = model_file(launch.get("model_path") or info["entries"][0]["detected"])
        launch.update({"model_path": str(model), "buses": buses})
        cards = buses.split(",") if buses else []
        if scheduler:
            tp = info["entries"][0]["defaults"].get("tp", "1")
            if not cards or str(len(cards)) != tp:
                raise ValueError("Specify the PCI buses that match the profile's GPU count for scheduler admission.")
        identity = model.stat()
        estimate = schedule_number(body.get("estimate", 5 if quick else 30), "Estimated minutes", 1440)
        default_ram = max(8, math.ceil(identity.st_size / (1024 ** 3)) + 2)
        supplied_ram = body.get("ram")
        ram = schedule_number(default_ram if supplied_ram is None else supplied_ram, "Host RAM estimate", 4096)
        worker_script = self.package / "dashboard/benchmark_runner.py"
        try:
            compile(worker_script.read_bytes(), str(worker_script), "exec")
        except (SyntaxError, OSError) as error:
            raise ValueError("Brilliance could not read its BetterBench runner. Extract the complete app package.") from error
        with disk_lock(self.root):
            if self.active():
                raise ValueError("Finish or cancel the current BetterBench run first.")
            folder = self.root / uuid.uuid4().hex
            folder.mkdir()
            config = {
                "schema": 1, "created": time.time(), "launch": launch,
                "profile": str(profile.path), "profile_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "model_size": identity.st_size, "model_mtime": identity.st_mtime_ns,
                "user_dir": str(self.app.user), "desktop": self.app.desktop,
                "engine": str(self.app.exe) if self.app.exe else None,
                "betterbench_python": str(python), "scheduler": str(scheduler) if scheduler else None,
                "phases": [phase for phase in PHASES if phase in phases], "quick": quick, "job": None,
            }
            store_json(folder / "run.json", config)
            store_json(folder / "status.json", {"schema": 1, "phase": "submitting", "message": "Submitting BetterBench…"})
            worker = [sys.executable, "-E", "-s", "-B", "-X", "utf8", str(worker_script), str(folder)]
            try:
                if scheduler:
                    args = ["submit", "--owner", "dashboard-betterbench", "--title", f"BetterBench {name}",
                            "--cls", "M", "--hold", "--est", str(estimate), "--ram", str(ram),
                            "--kind", "betterbench", "--buses", buses, "--ports", "1", "--cwd", str(folder)]
                    try:
                        result = scheduler_command(scheduler, args + ["--"] + worker, folder)
                        stdout, detail = result.stdout, result.stderr
                    except subprocess.TimeoutExpired as timeout:
                        stdout = (timeout.stdout or b"").decode("utf-8", errors="replace")
                        detail = "Scheduler submission timed out."
                    match = re.search(rf"(?m)^({JOB_ID.pattern}) \(held until the manager approves\)", stdout)
                    if not match:
                        raise ValueError("The local scheduler did not confirm a held job. " + (stdout + detail).strip()[-1200:])
                    config["job"] = match[1]
                    initial = {"phase": "held", "message": "Waiting for manager approval."}
                else:
                    with (folder / "worker.log").open("wb") as log:
                        process = subprocess.Popen(worker, cwd=folder, stdin=subprocess.DEVNULL, stdout=log,
                                                   stderr=log, creationflags=NO_WINDOW)
                    config["pid"] = process.pid
                    initial = None
                store_json(folder / "run.json", config)
                if initial:
                    store_json(folder / "status.json", {"schema": 1, **initial})
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                store_json(folder / "status.json", {"schema": 1, "phase": "failed", "message": str(error)})
                raise ValueError(str(error)) from error
            return {"id": folder.name, "job": config["job"], "phase": "held" if scheduler else "starting"}

    def cancel(self, run_id):
        folder = self.directory(run_id)
        with disk_lock(self.root):
            run = load_json(folder / "run.json", {})
            job = run.get("job")
            if not job or not JOB_ID.fullmatch(job) or not self.snapshot(folder)["can_cancel"]:
                raise ValueError("Only a waiting scheduled benchmark can be cancelled here.")
            result = scheduler_command(run["scheduler"], ["cancel", job], folder)
            if result.returncode:
                raise ValueError("The local scheduler could not cancel the waiting job. Refresh its status.")
            store_json(folder / "status.json", {"schema": 1, "phase": "cancelling", "message": "Waiting for the local scheduler to cancel the job."})

    def result(self, run_id):
        folder = self.directory(run_id)
        if not self.snapshot(folder)["has_result"]:
            raise ValueError("BetterBench has no completed result for this run.")
        return load_json(folder / "summary.json", {})
