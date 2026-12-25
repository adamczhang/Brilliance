"""CPU-only integration check for native scheduling through bundled goose-acp."""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace


WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))

import goose_scheduler_runtime as runtime_module
from dashboard import Dashboard, Server
from goose_runtime_contract import SchedulerPaths
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER, SchedulerRadianceRelay
from goose_scheduler_runtime import GooseSchedulerRuntime


class FakeProvider(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_json(self, body):
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.send_json({"data": [{"id": "fake-model", "state": self.server.model_state}]})

    def do_POST(self):
        if authorize := getattr(self.server, "authorize", None):
            if not authorize(self.headers.get("Authorization")):
                self.send_error(401)
                return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if capture := getattr(self.server, "capture", None):
            capture(body)
        if body["model"] != "fake-model":
            self.send_error(404)
            return
        self.server.calls += 1
        self.server.requested.set()
        self.server.reply.wait(12)
        try:
            self.send_json({"id": "fake-completion", "object": "chat.completion", "created": 1,
                            "model": "fake-model", "choices": [
                                {"index": 0, "message": {"role": "assistant", "content": "Fake provider ready."},
                                 "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})
        except (ConnectionError, OSError):
            pass


def until(predicate, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(.2)
    raise AssertionError("Timed out waiting for the scheduled event.")


def recipe(provider, model):
    return {"title": "Scheduler smoke", "description": "Exercise the native scheduler.",
            "prompt": "Reply with a short acknowledgement.", "extensions": [],
            "settings": {"goose_provider": provider, "goose_model": model, "max_turns": 2}}


def status(runtime, ident):
    return runtime.request("schedules/running-job/inspect", {"jobId": ident})


def assert_no_developer_tools(provider):
    tools = {tool["function"]["name"] for tool in provider.requests[-1].get("tools", [])}
    assert not any("developer" in name for name in tools), tools
    assert not tools & {"shell", "write", "edit", "bash", "apply_patch"}, tools
    return tools


def assert_native_contract(runtime, lean, module):
    assert Path(runtime.executable) == Path(lean)
    assert set(runtime.snapshot()) == {"available", "state", "message"}
    assert runtime.snapshot()["state"] != "needs-cli"
    for name in ("_endpoint", "_process", "cli_installed"):
        assert not hasattr(runtime, name), name
    for name in ("SchedulerHttp", "_listeners", "GOOSE_CLI_SHA256"):
        assert not hasattr(module, name), name


def check(lean, root, provider, real_model=None):
    external = "custom_brilliance_schedule_" + "b" * 32
    if real_model is None:
        port = provider.server_port
        with Server(0) as dashboard_server:
            verify_runtime(lean, root, dashboard_server, port, external, provider, real_model)
    else:
        with Server(0) as dashboard_server:
            verify_runtime(lean, root, dashboard_server, provider, external, None, real_model)


def verify_runtime(lean, root, dashboard_server, upstream_port, external, fixture, real_model):
    options = SimpleNamespace(user_dir=root, state_dir=root, model_dir=[], exe=None,
                              observe=None, engine_port=upstream_port, port=dashboard_server.server_port,
                              goose=lean, desktop=False)
    app = dashboard_server.dashboard = Dashboard(options)
    app.process = SimpleNamespace(running=lambda: True)
    relay = app.scheduler_relay = SchedulerRadianceRelay(app, dashboard_server.server_port)
    runtime = GooseSchedulerRuntime(lean, app.scheduler_paths, relay=relay, keyring=False)
    external_def = {"name": external, "engine": "openai", "display_name": "Fake external provider",
                    "base_url": f"http://127.0.0.1:{upstream_port}", "requires_auth": False,
                    "supports_streaming": False, "dynamic_models": False,
                    "models": [{"name": "fake-model", "context_limit": 4096}]}
    http_loop = threading.Thread(target=dashboard_server.serve_forever, daemon=True)
    http_loop.start()
    try:
        app.register_goose_runtime(runtime)
        assert runtime.health(), runtime.snapshot()
        assert_native_contract(runtime, lean, runtime_module)

        # A second runtime cannot take ownership of the same user-data folder.
        rival = GooseSchedulerRuntime(lean, app.scheduler_paths, keyring=False)
        rival.start()
        assert not rival.health() and "another" in rival.snapshot()["message"].lower(), rival.snapshot()
        assert rival.stop()
        assert runtime.health()
        print("RESULT scheduler-owner-native pass", flush=True)

        if fixture is not None:
            due = datetime.now() + timedelta(seconds=6)
            cron = f"{due.second} {due.minute} {due.hour} {due.day} {due.month} *"
            runtime.create("clock-run", cron, recipe(external, "fake-model"),
                           provider_definition=external_def)
            until(lambda: fixture.calls)
            sessions = lambda: runtime.request("schedules/sessions/list", {"scheduleId": "clock-run", "limit": 10})["sessions"]
            rows = until(lambda: [row for row in sessions() if row.get("state") == "completed"])
            assert len(rows) == 1 and type(rows[0]["tokens"]) is int and rows[0]["tokens"] > 0, rows
            assert "Fake provider ready." in runtime.session_preview("clock-run", rows[0]["sessionId"])
            tools = assert_no_developer_tools(fixture)
            print("RESULT scheduler-cron-external pass", flush=True)
        else:
            tools = set()

        far_cron = "0 0 0 1 1 *"
        local = recipe(SCHEDULER_RADIANCE_PROVIDER, real_model or "fake-model")
        runtime.create("local-run", far_cron, local)
        if fixture is not None:
            fixture.model_state = "unloaded"
            calls = fixture.calls
            result = runtime.run_now("local-run")
            skips = relay.skipped_runs("local-run")
            assert len(skips) == 1 and skips[0]["reason"] == "model_not_loaded", skips
            assert result["status"] == "skipped", result
            assert fixture.calls == calls
            print("RESULT scheduler-local-skip pass", flush=True)
            fixture.model_state = "resident"

        result = runtime.run_now("local-run")
        assert result.get("status") == "completed" and result.get("sessionId"), result
        if fixture is not None:
            assert fixture.calls > calls, "The ready local request did not reach its engine."
            print("RESULT scheduler-local-generation-ready pass", flush=True)
        preview = runtime.session_preview("local-run", result["sessionId"])
        assert "Assistant" in preview and (fixture is None or "Fake provider ready." in preview)
        print("RESULT scheduler-local-inference pass", flush=True)
        if fixture is None:
            assert runtime.drain() and runtime.stop()
            return

        runtime.request("schedules/pause", {"scheduleId": "local-run"})
        runtime.create("local-switch", far_cron, local)
        fixture.requested.clear()
        fixture.reply.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(runtime.run_now, "local-switch")
            try:
                assert fixture.requested.wait(15)
                with app.lock:
                    app.advance_engine_generation()
                result = pending.result(timeout=20)
                assert result.get("reason") == "engine_changed" and result.get("status") == "skipped", result
                assert len(relay.skipped_runs("local-switch")) == 1
            finally:
                fixture.reply.set()
        print("RESULT scheduler-generation-switch pass", flush=True)

        # Individual cancel uses the opaque active run id, never a job-wide kill.
        runtime.create("cancel-run", far_cron, recipe(external, "fake-model"),
                       provider_definition=external_def)
        fixture.requested.clear()
        fixture.reply.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(runtime.run_now, "cancel-run")
            try:
                assert fixture.requested.wait(20)
                assert status(runtime, "cancel-run")["running"]
                active = app.schedules.detail("cancel-run")["active"]
                assert active["running"] and active["can_cancel"] and active["session_id"], active
                assert runtime.cancel_run_if_current("cancel-run", "stale-run-0000") is False
                assert status(runtime, "cancel-run")["running"]
                assert runtime.cancel_run_if_current("cancel-run", active["session_id"]) is True
                assert running.result(timeout=20)["status"] == "cancelled"
            finally:
                fixture.reply.set()
        runs = runtime.request("schedules/sessions/list", {"scheduleId": "cancel-run", "limit": 10})["sessions"]
        assert any(row["sessionId"] == active["session_id"] and row["state"] == "cancelled" for row in runs), runs
        assert runtime.cancel_run_if_current("cancel-run", active["session_id"]) is False

        # Drain also cancels an in-flight run and leaves nothing busy.
        fixture.requested.clear()
        fixture.reply.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(runtime.run_now, "cancel-run")
            try:
                assert fixture.requested.wait(20)
                assert runtime.drain(), runtime.snapshot()
                assert running.result(timeout=15)["status"] == "cancelled"
            finally:
                fixture.reply.set()
        assert runtime.stop()

        # Once migrated, schedules and history live in SQLite, not schedule.json.
        sqlite_path = runtime.paths.root / "schedules.sqlite3"
        assert sqlite_path.is_file(), sqlite_path
        legacy_state = runtime.paths.root / "data/schedule.json"
        legacy_state.parent.mkdir(parents=True, exist_ok=True)
        legacy_state.write_text("{broken", encoding="utf-8")

        assert runtime.restart() and runtime.health()
        assert_native_contract(runtime, lean, runtime_module)
        jobs = {job["id"]: job for job in runtime.request("schedules/list")["jobs"]}
        assert sorted(jobs) == ["cancel-run", "clock-run", "local-run", "local-switch"], sorted(jobs)
        assert jobs["local-run"]["paused"] and not jobs["clock-run"]["paused"]
        assert not jobs["cancel-run"]["currentlyRunning"] and len(sessions()) == 1
        assert "Fake provider ready." in runtime.session_preview("clock-run", rows[0]["sessionId"])
        assert relay.skipped_runs("local-run") == skips
        assert runtime.stop()
        print("RESULT scheduler-cancel-drain-restart pass", flush=True)

        # A corrupt legacy store is only read on first startup before SQLite exists.
        bad_root = root / "invalid-first-start"
        bad_paths = SchedulerPaths(bad_root / "scheduler", bad_root / "workspace", bad_root / "owner.lock")
        (bad_paths.root / "data").mkdir(parents=True, exist_ok=True)
        (bad_paths.root / "data" / "schedule.json").write_text("{broken", encoding="utf-8")
        failed = GooseSchedulerRuntime(lean, bad_paths, keyring=False)
        failed.start()
        try:
            assert failed.snapshot()["state"] == "disabled" and not failed.health(), failed.snapshot()
            assert not hasattr(failed, "_process")
        finally:
            failed.stop()
        print("RESULT scheduler-invalid-store pass", flush=True)
    finally:
        runtime.stop()
        dashboard_server.shutdown()
        http_loop.join(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lean", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--real-model")
    args = parser.parse_args()
    assert args.lean.is_file(), args.lean
    port = int(os.environ["RED_SCHED_PORT"])
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="Scheduler profile ",
                                     ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        if args.real_model:
            check(args.lean, root, port, args.real_model)
            return
        with ThreadingHTTPServer(("127.0.0.1", port), FakeProvider) as provider:
            provider.calls = 0
            provider.model_state = "resident"
            provider.requests = []
            provider.capture = provider.requests.append
            provider.requested, provider.reply = threading.Event(), threading.Event()
            provider.reply.set()
            worker = threading.Thread(target=provider.serve_forever, daemon=True)
            worker.start()
            try:
                check(args.lean, root, provider)
            finally:
                provider.shutdown()
                worker.join(timeout=5)


if __name__ == "__main__":
    main()
