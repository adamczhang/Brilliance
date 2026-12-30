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

from catalog import local_path
from user_data import disk_lock, load_json, store_json

PHASES = ("decode", "prefill", "concurrency")
ACTIVE = {"submitting", "held", "queued", "starting", "running", "lingering", "draining", "cancelling"}
JOB_ID = re.compile(r"\d{4}-\d{6}-[0-9a-f]{4}-dashboard-betterbench")
RUN_ID = re.compile(r"[0-9a-f]{32}")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def betterbench_python(package):
    """Check Desktop's own runtime or the explicit override without importing optional packages."""
    configured = os.environ.get("BRILLIANCE_BETTERBENCH_PYTHON")
    if configured:
        path = Path(configured)
        return path.resolve() if path.is_absolute() and path.is_file() else None
    runtime = package / "runtime/python"
    path = runtime / "python.exe"
    packages = runtime / "Lib/site-packages"
    return path if (path.is_file() and (packages / "betterbench/__init__.py").is_file()
                    and (packages / "numpy/__init__.py").is_file()) else None


def missing_betterbench():
    if os.environ.get("BRILLIANCE_BETTERBENCH_PYTHON"):
        return ("BRILLIANCE_BETTERBENCH_PYTHON must be the full path to a Python executable with "
                "BetterBench and NumPy installed. Correct or clear the setting and reopen Desktop.")
    return ("BetterBench is optional and unavailable in this Desktop installation. "
            "Open Desktop in Brilliance Full or set BRILLIANCE_BETTERBENCH_PYTHON to the full path "
            "of a Python executable with BetterBench and NumPy installed, then reopen Desktop.")


# The row of the development tree's test runbook (RUNBOOK-TESTS.md) this held job follows. The development
# machine's scheduler refuses a job under the Brilliance project folder that names none; other schedulers keep it.
RUNBOOK_ID = "dashboard-betterbench"


def scheduler_script():
    configured = os.environ.get("BRILLIANCE_DASHBOARD_SCHEDULER")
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


def benchmark_patch(launch, model, source, win=None):
    from dashboard import plugin_choice

    # Keep the caller's override (including explicit Auto) separate from its
    # effective ID. Inheriting a profile can also preserve its kernel order.
    return plugin_choice(launch, model, source, win, effective=True)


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


def submission_title(run):
    return f"BetterBench {run['launch']['profile']} [{run['submission']}]"


def scheduled_job(run, folder):
    """Only show can establish identity. A listing can lag submit or omit archived jobs."""
    job_id = run.get("job")
    if not job_id:
        if run.get("submission") != folder.name or run.get("dispatched") is not True:
            return None
        result = scheduler_command(run["scheduler"], ["ls", "--all"], folder)
        if result.returncode:
            return None
        rows = [line.split() for line in result.stdout.splitlines() if f"[{folder.name}]" in line]
        if len(rows) != 1 or len(rows[0]) < 2:
            return None
        job_id = rows[0][1]
    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        return None
    job = read_scheduler_job(run["scheduler"], job_id, folder)
    if not job or "submission" not in run:  # Older records only have the scheduler ID.
        return job
    if (job.get("state") not in ("held", "queued", "running", "lingering", "done", "failed", "cancelled")
            or run["submission"] != folder.name or job.get("title") != submission_title(run)
            or job.get("owner") != "dashboard-betterbench" or job.get("kind") != "betterbench"
            or job.get("cls") != "M" or job.get("cwd") != str(folder)
            or not run.get("worker") or job.get("cmd") != run["worker"]
            or job.get("buses") != [int(bus) for bus in run["launch"]["buses"].split(",")]):
        return None
    if not run.get("job"):
        store_json(folder / "run.json", {**run, "job": job_id})
    return job


def process_alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            # An inaccessible worker may still own the engine. Only an unknown
            # PID (ERROR_INVALID_PARAMETER) establishes exit without a handle.
            return ctypes.get_last_error() != 87
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0  # Only WAIT_OBJECT_0 proves exit.
        finally:
            kernel.CloseHandle(handle)
    return False


class Benchmarks:
    def __init__(self, app, package):
        self.app = app
        self.package = package
        self.engine_root = getattr(app, "engine_root", None)
        self.root = app.user / "dashboard/benchmarks"
        self.local_worker = None

    def require_engine(self):
        if self.engine_root is None:
            raise ValueError(self.app.engine_info.get("detail") or "No local Brilliance engine is connected.")
        return self.engine_root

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
        job = None
        if run.get("scheduler") and phase in ACTIVE:
            try:
                if job_id:
                    job = scheduled_job(run, folder)
                else:
                    # The submitter holds this lock through publication of the dispatch marker.
                    # Re-read after taking it so a live submitter cannot be declared dead.
                    with disk_lock(folder):
                        current = load_json(folder / "run.json", {})
                        if (current.get("submission") == folder.name and not current.get("job")
                                and current.get("dispatched") is False and phase == "submitting"):
                            phase, message = "failed", "BetterBench was interrupted before scheduler submission."
                        else:
                            job = scheduled_job(current, folder)
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
                # Even failure to publish a recovered ID must leave the run active.
                pass
            if not job and phase == "submitting":
                message = f"Waiting to verify scheduler submission {folder.name}. Check the local scheduler."
            if job:
                job_id = job["id"]
                state = job.get("state")
                if state in ("held", "queued", "cancelled", "lingering"):
                    phase = state
                    message = {"held": "Waiting for manager approval.", "queued": "Waiting for a solo benchmark window.",
                               "cancelled": "Cancelled before starting.", "lingering": "Waiting for engine processes to exit."}[state]
                elif state in ("failed", "done"):
                    # An active worker message ("Waiting for manager approval", "Stopping…")
                    # cannot describe the outcome. A worker's own terminal status wins above.
                    if state == "done" and (folder / "summary.json").is_file():
                        phase, message = "done", "BetterBench finished."
                    else:
                        message = (f"The local scheduler reported failure. Last recorded phase was {phase}."
                                   if state == "failed" else "The benchmark job ended without a summary.")
                        phase, message = "failed", f"{message} See the scheduler log for {job_id}."
                elif state == "running" and phase in ("submitting", "held", "queued", "cancelling"):
                    phase, message = "starting", "The local scheduler admitted the benchmark."
        elif phase in ACTIVE and not run.get("scheduler") and time.time() - run["created"] > 15:
            if not process_alive(status.get("pid") or run.get("pid")):
                step = "startup" if phase == "submitting" else phase
                phase, message = "failed", (f"The benchmark runner exited before reporting a result. Last phase was {step}. "
                                            f"See dashboard/benchmarks/{folder.name}/worker.log in the user folder.")
        model_path = run["launch"].get("model_path")
        return {"id": folder.name, "created": run["created"], "profile": run["launch"]["profile"],
                "model_file": Path(model_path).name if isinstance(model_path, str) else "",
                "phases": run["phases"], "quick": run["quick"], "buses": run["launch"]["buses"],
                "job": job_id, "phase": phase, "message": message, "model": status.get("model"),
                "has_result": phase == "done" and (folder / "summary.json").is_file(),
                "can_cancel": bool(job and job.get("state") in ("held", "queued"))}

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
                # A broken record is not proof that its worker has stopped.
                records.append({"id": folder.name, "created": 0, "profile": "Unverified BetterBench run",
                                "phases": [], "quick": False, "buses": "", "job": None, "phase": "submitting",
                                "message": f"Could not verify dashboard/benchmarks/{folder.name}. Check the run files.",
                                "model": None, "has_result": False, "can_cancel": False})
        return sorted(records, key=lambda item: item["created"], reverse=True)

    def local_running(self):
        # Keep the actual process handle. Stale records and jobs owned by
        # an external scheduler must never prevent this Desktop from quitting.
        return self.local_worker is not None and self.local_worker.poll() is None

    def active(self):
        return self.local_running() or any(item["phase"] in ACTIVE for item in self.runs(active_only=True))

    def listing(self):
        if self.engine_root is None:
            return {"runs": self.runs(), "scheduled": False,
                    "error": self.app.engine_info.get("detail") or "No local Brilliance engine is connected.",
                    "observe": self.app.observe}
        try:
            scheduled = scheduler_script() is not None
            error = ""
        except ValueError as failure:
            scheduled, error = True, str(failure)
        if not error and not betterbench_python(self.package):
            error = missing_betterbench()
        return {"runs": self.runs(), "scheduled": scheduled, "error": error, "observe": self.app.observe}

    def enqueue(self, body):
        from dashboard import check_local_preset, model_file

        root = self.require_engine()
        scheduler = scheduler_script()
        python = betterbench_python(self.package)
        if not python:
            raise ValueError(missing_betterbench())
        phases = body.get("phases")
        quick = body.get("quick", True)
        if not isinstance(phases, list) or not phases or any(item not in PHASES for item in phases) or type(quick) is not bool:
            raise ValueError("Choose at least one BetterBench phase.")
        launch = {key: body[key] for key in ("profile", "model_path", "buses", "context", "parallel", "drafting",
                                             "provider", "plugin", "swa_kv") if key in body}
        name, profile, source, info, buses, *_rest = self.app.launch_options(launch)
        entry = info["entries"][0]
        if entry.get("capability"):
            raise ValueError("Choose a chat profile for BetterBench.")
        model = model_file(launch.get("model_path") or entry["detected"])
        check_local_preset(model, entry["detected"])
        selected_plugin = benchmark_patch(launch, model, source, root)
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
        for script in (worker_script, worker_script.with_name("benchmark_cli.py")):
            try:
                compile(script.read_bytes(), str(script), "exec")
            except (SyntaxError, OSError) as error:
                raise ValueError(f"Brilliance could not read {script.name}. Extract the complete app package.") from error
        with disk_lock(self.root):
            if self.active():
                raise ValueError("Finish or cancel the current BetterBench run first.")
            folder = self.root / uuid.uuid4().hex
            folder.mkdir()
            config = {
                "schema": 1, "created": time.time(), "launch": launch,
                "selected_plugin": selected_plugin,
                "profile": str(profile.path), "profile_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "model_size": identity.st_size, "model_mtime": identity.st_mtime_ns,
                "user_dir": str(self.app.user), "desktop": self.app.desktop,
                "download_store": (str(local_path(self.app.catalog.store_for(name), root))
                                   if self.app.desktop else None),
                "engine": str(root),
                "engine_root": str(root),
                "exe": str(self.app.exe) if self.app.exe else None,
                "betterbench_python": str(python), "scheduler": str(scheduler) if scheduler else None,
                "phases": [phase for phase in PHASES if phase in phases], "quick": quick, "job": None,
            }
            worker = [sys.executable, "-E", "-s", "-B", "-X", "utf8", str(worker_script), str(folder)]
            if scheduler:
                config.update(submission=folder.name, dispatched=False, worker=worker)
            with disk_lock(folder):
                store_json(folder / "run.json", config)
                store_json(folder / "status.json", {"schema": 1, "phase": "submitting", "message": "Submitting BetterBench…"})
                if scheduler:
                    # From this write on, absence from ls cannot prove a job was never accepted.
                    config["dispatched"] = True
                    store_json(folder / "run.json", config)
            try:
                if scheduler:
                    args = ["submit", "--owner", "dashboard-betterbench", "--title", submission_title(config),
                            "--cls", "M", "--hold", "--est", str(estimate), "--ram", str(ram),
                            "--kind", "betterbench", "--runbook", RUNBOOK_ID, "--buses", buses, "--ports", "1",
                            "--cwd", str(folder)]
                    refused = False
                    try:
                        result = scheduler_command(scheduler, args + ["--"] + worker, folder)
                        stdout, detail = result.stdout, result.stderr
                        refused = result.returncode == 2 and any(line.startswith("REFUSED:") for line in stdout.splitlines())
                    except subprocess.TimeoutExpired as timeout:
                        stdout = timeout.stdout or ""
                        if isinstance(stdout, bytes):
                            stdout = stdout.decode("utf-8", errors="replace")
                        detail = "Scheduler submission timed out."
                    matches = re.findall(rf"(?m)^({JOB_ID.pattern}) \(held until the manager approves\)\r?$", stdout)
                    if len(matches) != 1:
                        message = "The local scheduler did not confirm a held job. " + (stdout + detail).strip()[-1200:]
                        if refused and not matches:
                            store_json(folder / "status.json", {"schema": 1, "phase": "failed", "message": message})
                        raise ValueError(message)
                    config["job"] = matches[0]
                else:
                    with (folder / "worker.log").open("wb") as log:
                        process = subprocess.Popen(worker, cwd=folder, stdin=subprocess.DEVNULL, stdout=log,
                                                   stderr=log, creationflags=NO_WINDOW)
                    self.local_worker = process
                    config["pid"] = process.pid
                store_json(folder / "run.json", config)
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                if not scheduler:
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
