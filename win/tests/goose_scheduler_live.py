"""CPU-only integration check against the approved Goose 1.62 executable."""

import argparse
import http.client
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit


WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))

from dashboard import Dashboard, Server
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER, SchedulerRadianceRelay
from goose_scheduler_runtime import GOOSE_CLI_SHA256, GooseSchedulerRuntime, SchedulerError, _listeners, file_digest
from user_data import store_json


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


def until(predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(.2)
    raise AssertionError("Timed out waiting for the scheduled event.")


def recipe(provider, model):
    return {"title": "Scheduler smoke", "description": "Exercise the pinned native scheduler.",
            "prompt": "Reply with a short acknowledgement.", "extensions": [],
            "settings": {"goose_provider": provider, "goose_model": model, "max_turns": 2}}


def status(runtime, ident):
    return runtime.request("schedules/running-job/inspect", {"jobId": ident})


def http_status(runtime, route, method="GET"):
    port = urlsplit(runtime._endpoint.url).port
    payload = b'{"jsonrpc":"2.0","method":"initialize","id":1,"params":{"protocolVersion":1}}'
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    with closing(conn):
        conn.request(method, route, payload if method == "POST" else None,
                     {"Content-Type": "application/json"} if method == "POST" else {})
        with conn.getresponse() as res:
            res.read()
            return res.status


def check(exe, root, provider, real_model=None):
    external = "custom_brilliance_fake"
    if real_model is None:
        # The fake engine and fake external provider share the reserved listener.
        port = provider.server_port
        with Server(0) as dashboard_server:
            verify_runtime(exe, root, dashboard_server, port, external, provider, real_model)
    else:
        with Server(0) as dashboard_server:
            verify_runtime(exe, root, dashboard_server, provider, external, None, real_model)


def verify_runtime(exe, root, dashboard_server, upstream_port, external, fixture, real_model):
    options = SimpleNamespace(user_dir=root, state_dir=root, model_dir=[], exe=None,
                              observe=None, engine_port=upstream_port, port=dashboard_server.server_port,
                              goose=None, desktop=False)
    app = dashboard_server.dashboard = Dashboard(options)
    app.process = SimpleNamespace(running=lambda: True)
    relay = app.scheduler_relay = SchedulerRadianceRelay(app, dashboard_server.server_port)
    runtime = GooseSchedulerRuntime(exe, app.scheduler_paths, relay=relay, keyring=False)
    config = runtime.paths.root / "config/custom_providers" / (external + ".json")
    config.parent.mkdir(parents=True)
    store_json(config, {"name": external, "engine": "openai", "display_name": "Fake external provider",
                        "base_url": f"http://127.0.0.1:{upstream_port}", "requires_auth": False,
                        "supports_streaming": False, "dynamic_models": False,
                        "models": [{"name": "fake-model", "context_limit": 4096}]})
    http_loop = threading.Thread(target=dashboard_server.serve_forever, daemon=True)
    http_loop.start()
    try:
        app.register_goose_runtime(runtime)
        assert runtime.health(), runtime.snapshot()
        assert http_status(runtime, "/acp", "POST") == 401
        assert http_status(runtime, "/health") == http_status(runtime, "/status") == 200
        assert set(runtime.snapshot()) == {"available", "state", "message"}
        listener_pid = runtime._process.pid
        listeners = _listeners(listener_pid)
        assert len(listeners) == 2 and {address for address, _ in listeners} == {"127.0.0.1"}, listeners
        assert ("127.0.0.1", urlsplit(runtime._endpoint.url).port) in listeners
        rival = GooseSchedulerRuntime(exe, app.scheduler_paths)
        rival.start()
        assert not rival.health() and "another" in rival.snapshot()["message"].lower(), rival.snapshot()
        print("RESULT scheduler-auth-owner pass", flush=True)

        if fixture is not None:
            due = datetime.now() + timedelta(seconds=5)
            cron = f"{due.second} {due.minute} {due.hour} {due.day} {due.month} *"
            runtime.create("clock-run", cron, recipe(external, "fake-model"))
            until(lambda: fixture.calls)
            sessions = lambda: runtime.request("schedules/sessions/list", {"scheduleId": "clock-run", "limit": 10})["sessions"]
            assert len(until(sessions)) == 1
            print("RESULT scheduler-cron-external pass", flush=True)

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
                assert fixture.requested.wait(10)
                with app.lock:
                    app.advance_engine_generation()
                result = pending.result(timeout=20)
                assert result.get("reason") == "engine_changed", result
                assert len(relay.skipped_runs("local-switch")) == 1
            finally:
                fixture.reply.set()
        print("RESULT scheduler-generation-switch pass", flush=True)

        runtime.create("cancel-run", far_cron, recipe(external, "fake-model"))
        before = runtime._endpoint
        fixture.requested.clear()
        fixture.reply.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(runtime.run_now, "cancel-run")
            try:
                assert fixture.requested.wait(10)
                assert status(runtime, "cancel-run")["running"]
                assert runtime.drain(), runtime.snapshot()
                assert running.result(timeout=6)["status"] == "cancelled"
            finally:
                fixture.reply.set()
        assert runtime.stop()
        assert not _listeners(listener_pid)
        assert runtime.restart() and runtime._endpoint.secret != before.secret
        new_pid = runtime._process.pid
        new_listeners = _listeners(new_pid)
        assert {address for address, _ in new_listeners} == {"127.0.0.1"} and len(new_listeners) == 2
        jobs = {job["id"]: job for job in runtime.request("schedules/list")["jobs"]}
        assert sorted(jobs) == ["cancel-run", "clock-run", "local-run", "local-switch"], sorted(jobs)
        assert jobs["local-run"]["paused"] and not jobs["clock-run"]["paused"]
        assert not jobs["cancel-run"]["currentlyRunning"] and len(sessions()) == 1
        assert relay.skipped_runs("local-run") == skips
        print("RESULT scheduler-cancel-restart pass", flush=True)
        assert runtime.stop()
        assert not _listeners(new_pid)

        # Refuse malformed or unconsented restored native state before spawning.
        state = runtime.paths.root / "data/schedule.json"
        state.write_text("{broken", encoding="utf-8")
        failed = GooseSchedulerRuntime(exe, app.scheduler_paths)
        failed.start()
        assert failed.snapshot()["state"] == "disabled" and failed._process is None
        print("RESULT scheduler-invalid-store pass", flush=True)
    finally:
        runtime.stop()
        dashboard_server.shutdown()
        http_loop.join(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goose", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--real-model")
    args = parser.parse_args()
    assert file_digest(args.goose) == GOOSE_CLI_SHA256
    port = int(os.environ["RED_SCHED_PORT"])
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="Scheduler profile ",
                                     ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        if args.real_model:
            check(args.goose, root, port, args.real_model)
            return
        with ThreadingHTTPServer(("127.0.0.1", port), FakeProvider) as provider:
            provider.calls = 0
            provider.requested, provider.reply = threading.Event(), threading.Event()
            provider.reply.set()
            worker = threading.Thread(target=provider.serve_forever, daemon=True)
            worker.start()
            try:
                check(args.goose, root, provider)
            finally:
                provider.shutdown()
                worker.join(timeout=5)


if __name__ == "__main__":
    main()
