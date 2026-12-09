"""Run one Dashboard BetterBench job with a private temporary Radiance server."""

import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from benchmarks import scheduler_script
from dashboard import Dashboard, HERE, LOOPBACK, model_file
from user_data import load_json, store_json


def engine_port(config, folder):
    job = os.environ.get("RED_SCHED_JOB")
    if config["scheduler"] or scheduler_script():
        # The submitter records the job ID before the manager can approve the run.
        for _ in range(40):
            if config.get("job"):
                break
            time.sleep(0.25)
            config = load_json(folder / "run.json", {})
        if not job or job != config.get("job") or os.environ.get("RED_SCHED_BUSES") != config["launch"]["buses"]:
            raise ValueError("This benchmark must be admitted by the local scheduler with the reviewed GPU assignment.")
        port = os.environ.get("RED_SCHED_PORT", "")
        if port.isdecimal() and 1 <= int(port) <= 65535:
            return int(port)
        raise ValueError("The local scheduler did not assign an engine port.")
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


def run(folder):
    def status(phase, message, model=None):
        store_json(folder / "status.json", {"schema": 1, "pid": os.getpid(), "phase": phase,
                                            "message": message, "model": model})

    config = load_json(folder / "run.json", {})
    selected_id = None
    app = None
    error = ""
    key = ""
    waited = False
    try:
        port = engine_port(config, folder)
        model = model_file(config["launch"]["model_path"])
        facts = model.stat()
        if (facts.st_size, facts.st_mtime_ns) != (config["model_size"], config["model_mtime"]):
            raise ValueError("The selected model file changed. Queue the run again with the new file.")
        user = Path(config["user_dir"])
        options = SimpleNamespace(user_dir=user, desktop=config.get("desktop", False),
                                  state_dir=folder / "engine", port=0, engine_port=port,
                                  observe=None, model_dir=[], goose=None,
                                  exe=Path(config["engine"]) if config["engine"] else None)
        os.environ["BRILLIANCE_NO_UPDATE_CHECK"] = "1"
        app = Dashboard(options)
        resolved = app.launch_options(config["launch"])
        name, profile, source, *_ = resolved
        if profile.path != Path(config["profile"]) or hashlib.sha256(source.encode("utf-8")).hexdigest() != config["profile_sha256"]:
            raise ValueError(f"The {name} profile changed. Queue the run again.")
        status("starting", "Loading the benchmark model.")
        app.start(config["launch"], benchmark_options=resolved)
        key = app.key
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            engine = app.status()
            if engine["ready"] and len(engine["models"]) == 1:
                selected_id = engine["models"][0]
                break
            if engine["stage"] == "failed":
                raise ValueError(engine["message"])
            time.sleep(0.5)
        if not selected_id:
            raise ValueError("The benchmark model did not become ready.")
        status("running", "BetterBench is measuring the model.", selected_id)
        out = folder / "results.json"
        args = ["run", "--endpoint", f"http://{LOOPBACK}:{port}/v1", "--model", selected_id,
                "--out", str(out), "--no-update-check", "--note", f"profile={name}"]
        args += [f"--{phase}" for phase in config["phases"]]
        if config["quick"]:
            args += ["--quick"]
        with (folder / "betterbench.log").open("wb") as log:
            result = subprocess.run([config["betterbench_python"], "-I", "-B", "-X", "utf8", str(HERE / "benchmark_cli.py"),
                                     str(out), *args], cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    env={**app.child_environment(), "BETTERBENCH_API_KEY": key, "BETTERBENCH_HOME": str(folder)},
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode or not (folder / "summary.json").is_file():
            raise ValueError(f"BetterBench exited with code {result.returncode}. See betterbench.log in the run folder.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as failure:
        error = str(failure)
        if key:
            error = error.replace(key, "[redacted]")
    finally:
        if app:
            status("draining", "Stopping the benchmark model.", selected_id)
            while not app.shutdown():
                waited = True
                status("draining", "Radiance is still running. The runner will retry graceful stop.", selected_id)
                time.sleep(15)
    complete = "BetterBench finished. Radiance stopped after a graceful retry." if waited else "BetterBench finished."
    status("failed" if error else "done", error or complete, selected_id)
    print(f"RESULT betterbench {'fail' if error else 'pass'} {error}", flush=True)
    return int(bool(error))


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]).resolve()))
