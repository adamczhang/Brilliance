"""Run one Dashboard BetterBench job with a private temporary Radiance server."""

import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from benchmarks import benchmark_patch, scheduler_script
from catalog import canonical_profile, local_path
from dashboard import Dashboard, HERE, KEY_NAME, LOOPBACK, model_file
from user_data import load_json, store_json


def engine_port(config, folder):
    job = os.environ.get("RED_SCHED_JOB")
    if config["scheduler"] or scheduler_script():
        # Publication or recovery of the job ID can race the scheduler's release of a held job.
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


def run_cli(python, folder, env, args, *, key=None):
    # No engine credentials for the import check. Both invocations use isolated imports.
    env = {**env, "BETTERBENCH_HOME": str(folder)}
    for name in list(env):
        if name.upper() in (KEY_NAME, "BETTERBENCH_API_KEY"):
            del env[name]
    if key is not None:
        env["BETTERBENCH_API_KEY"] = key
    command = [python, "-I", "-B", "-X", "utf8", str(HERE / "benchmark_cli.py"), *args]
    with (folder / "betterbench.log").open("wb" if key is None else "ab") as log:
        result = subprocess.run(command, cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                env=env, creationflags=subprocess.CREATE_NO_WINDOW,
                                timeout=60 if key is None else None)
    if result.returncode:
        raise ValueError(f"BetterBench exited with code {result.returncode}.")


def run(folder):
    def status(phase, message, model=None):
        store_json(folder / "status.json", {"schema": 1, "pid": os.getpid(), "phase": phase,
                                            "message": message, "model": model})

    def draining(message):
        # Failure to publish progress must never prevent the graceful shutdown.
        try:
            status("draining", message, selected_id)
        except OSError:
            # The log can be on the same full or inaccessible volume.
            pass

    selected_id = None
    app = None
    error = ""
    key = ""
    waited = False
    step = "Worker startup"
    logs = ""
    try:
        config = load_json(folder / "run.json", {})
        status("starting", "Checking the benchmark assignment and model.")
        port = engine_port(config, folder)
        model = model_file(config["launch"]["model_path"])

        def check_model():
            facts = model.stat()
            if (facts.st_size, facts.st_mtime_ns) != (config["model_size"], config["model_mtime"]):
                raise ValueError("The selected model file changed. Queue the run again with the new file.")

        check_model()
        user = Path(config["user_dir"])
        # Pin the worker to the validated engine chosen by the Dashboard; never
        # fall back to a relative engine folder alongside the Desktop assets.
        options = SimpleNamespace(user_dir=user, desktop=config.get("desktop", False),
                                  engine_root=config.get("engine_root", config.get("engine")),
                                  state_dir=folder / "engine", port=0, engine_port=port,
                                  observe=None, model_dir=[], upi=None,
                                  exe=Path(config["exe"]) if config.get("exe") else None)
        os.environ["BRILLIANCE_NO_UPDATE_CHECK"] = "1"
        app = Dashboard(options)
        # This private Dashboard never displays fit estimates. Resolving a
        # profile must not start a second machine report during a benchmark.
        app.catalog.budget = None
        # The scheduler may have a different cache environment. Use the folder
        # selected at submission for this private Dashboard only.
        if app.desktop and config.get("download_store"):
            app.catalog.stores[canonical_profile(config["launch"]["profile"])] = {
                "base": app.catalog.download_root, "folder": str(local_path(config["download_store"]))}
        resolved = app.launch_options(config["launch"])
        name, profile, source, info, *_ = resolved
        if profile.path != Path(config["profile"]) or hashlib.sha256(source.encode("utf-8")).hexdigest() != config["profile_sha256"]:
            raise ValueError(f"The {name} profile changed. Queue the run again.")
        step, logs = "BetterBench runtime check", "betterbench.log"
        status("starting", "Checking the BetterBench runtime.")
        run_cli(config["betterbench_python"], folder, app.child_environment(), ["--check"])
        step, logs = "Model startup", ""
        check_model()
        selected = benchmark_patch(config["launch"], model, source, app.require_engine())
        if selected != config.get("selected_plugin", selected):
            raise ValueError("The model patch selection changed. Queue the run again.")
        status("starting", "Loading the benchmark model.")
        app.start(config["launch"], benchmark_options=resolved)
        key = app.key
        logs = f"engine/{app.logs[0].parent.name}/ (launcher.log and server.log)"
        deadline = time.monotonic() + 1200
        expected_id = info["entries"][0]["id"]
        while time.monotonic() < deadline:
            engine = app.status(include_log=False)
            if engine["stage"] == "unauthorized":
                raise ValueError("The private benchmark server rejected its temporary API key.")
            if engine["stage"] == "failed":
                cause = engine.get("cause") or {}
                # Only use the classified explanation, never a raw log line or command.
                detail = cause.get("summary") or engine["message"]
                if cause.get("cause") in ("host-pool", "host-ram") and cause.get("next"):
                    detail += " " + cause["next"]
                raise ValueError(detail)
            if engine["ready"]:
                # Ready covers all capabilities. The same profile ID can also
                # serve different files (notably native-local's local-model).
                active = engine.get("active") or {}
                if engine["models"] != [expected_id] or active.get("chat_model") != expected_id:
                    raise ValueError("The private server did not start the selected chat model.")
                if active.get("model_path") and Path(active["model_path"]) != model:
                    raise ValueError("The private server loaded a different model file.")
                provider = config["launch"].get("provider")
                if provider and active.get("provider") and active["provider"] != provider:
                    raise ValueError("The private server loaded a different model provider.")
                selected_id = expected_id
                break
            time.sleep(0.5)
        if not selected_id:
            raise ValueError("The benchmark model did not become ready.")
        step, logs = "BetterBench measurement and report", "betterbench.log"
        status("running", "BetterBench is measuring the model.", selected_id)
        out = folder / "results.json"
        args = ["run", "--endpoint", f"http://{LOOPBACK}:{port}/v1", "--model", selected_id,
                "--out", str(out), "--no-update-check", "--note", f"profile={name}"]
        args += [f"--{phase}" for phase in config["phases"]]
        if config["quick"]:
            args += ["--quick"]
        run_cli(config["betterbench_python"], folder, app.child_environment(), [str(out), *args], key=key)
        if not (folder / "summary.json").is_file():
            raise ValueError("BetterBench exited without writing a summary.")
    except Exception as failure:
        # The worker is the exception boundary. Never send a raw traceback, CLI
        # command or engine log to the Dashboard.
        detail = str(failure) if isinstance(failure, (OSError, ValueError, KeyError)) else ""
        if isinstance(failure, subprocess.TimeoutExpired) and step == "BetterBench runtime check":
            detail = "The runtime check timed out."
        error = f"{step} failed. {detail or type(failure).__name__}"
        if logs:
            error += f" See dashboard/benchmarks/{folder.name}/{logs} in the user folder."
        if app and app.key:
            error = error.replace(app.key, "[redacted]")
    finally:
        if app:
            draining("Stopping the benchmark model.")
            while not app.shutdown():
                waited = True
                draining("The engine is still running. The runner will retry a graceful stop.")
                time.sleep(15)
    complete = "BetterBench finished. The engine stopped after a graceful retry." if waited else "BetterBench finished."
    status("failed" if error else "done", error or complete, selected_id)
    print(f"RESULT betterbench {'fail' if error else 'pass'} {error}", flush=True)
    return int(bool(error))


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]).resolve()))
