"""Check schedule management through authenticated companion routes and pinned Goose."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from unittest.mock import patch

from goose_scheduler_live import Dashboard, FakeProvider, Server, file_digest, until
from goose_models import LOCAL_PROVIDER
from goose_scheduler_relay import SchedulerRadianceRelay
from goose_scheduler_runtime import GOOSE_CLI_SHA256, GooseSchedulerRuntime, SchedulerHttp
from goose_schedules import ROOT, next_cron_occurrence
from user_data import store_json


EXTERNAL = "custom_stage13_fake"
MODEL = "fake-model"
LOCAL = "minicpm5-2b"
CRON = "0 0 0 1 1 *"
HEADER = {"X-Brilliance-Dashboard": "1", "Content-Type": "application/json"}
PREVIEW_NOW = datetime(2026, 1, 9, 15, 7, 21, tzinfo=timezone.utc)


@contextmanager
def companion(goose, lean, folder, port, *, loaded=False):
    with Server(0) as server:
        app = server.dashboard = Dashboard(SimpleNamespace(
            user_dir=folder, state_dir=folder, model_dir=[], exe=None, observe=None,
            engine_port=port, port=server.server_port, goose=lean, desktop=True,
        ))
        app.data.set_welcome_hidden(True)
        if loaded:
            app.process = SimpleNamespace(running=lambda: True)
        app.scheduler_relay = SchedulerRadianceRelay(app, server.server_port)
        runtime = GooseSchedulerRuntime(goose, app.scheduler_paths, relay=app.scheduler_relay, keyring=False)
        app.register_goose_runtime(runtime)
        assert runtime.snapshot()["available"], runtime.snapshot()
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server, app, runtime
        finally:
            assert runtime.drain() and app.schedules.settle() and runtime.stop(), runtime.snapshot()
            app.recipe_runs.shutdown()
            app.chat.shutdown()
            server.shutdown()
            worker.join(timeout=5)


def api(server, suffix="", body=None, *, expected=200, headers=HEADER):
    with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=30)) as conn:
        conn.request("GET" if body is None else "POST", ROOT + suffix,
                     None if body is None else json.dumps(body), headers)
        response = conn.getresponse()
        value = json.loads(response.read())
        assert response.status == expected, (suffix, response.status, value)
        return value


def make_recipe(app, title, **fields):
    recipe = {"title": title, "description": "Controlled scheduler fixture.",
              "prompt": "Acknowledge this schedule briefly.", **fields}
    imported = app.recipes.import_preview({"format": "yaml", "content": json.dumps(recipe)})
    return app.recipes.save({"import_token": imported["import_token"], "fields": {}})["id"]


def configure_provider(app, port):
    path = app.chat.settings.custom_providers.file(EXTERNAL)
    path.parent.mkdir(parents=True, exist_ok=True)
    store_json(path, {"name": EXTERNAL, "engine": "openai", "display_name": "Fake external provider",
                      "base_url": f"http://127.0.0.1:{port}", "requires_auth": False, "supports_streaming": False,
                      "dynamic_models": False, "models": [{"name": MODEL, "context_limit": 4096}]})
    return path


def prepare(server, recipe, replace=None):
    body = {"id": recipe}
    if replace:
        body["replaces"] = replace
    return api(server, "/prepare", body)["review"]


def bind(server, review, provider=EXTERNAL, model=MODEL, *, values=None, cron=CRON, expected=200):
    return api(server, "/bind", {"review": review, "provider": provider, "model": model,
                                "cron": cron, "parameters": values or {}}, expected=expected)


def approve(server, review, bound, *, confirmed=True, expected=200):
    return api(server, "/approve", {"review": review, "consent": bound["consent"],
                                   "confirmed": confirmed}, expected=expected)


def add(server, recipe, provider=EXTERNAL, model=MODEL, *, cron=CRON, replace=None):
    review = prepare(server, recipe, replace)
    bound = bind(server, review, provider, model, cron=cron)
    return approve(server, review, bound)["schedule"]["id"]


def detail(server, schedule):
    return api(server, "/detail?" + urlencode({"id": schedule}))


def preview(server, schedule, session, *, expected=200):
    return api(server, "/preview?" + urlencode({"id": schedule, "session": session}), expected=expected)


def manual(server, schedule, *states, seconds=15):
    return until(lambda: (row if (row := detail(server, schedule)["job"]["manual"])["state"] in states else None),
                 seconds)


def check_cron_preview(server):
    preview_cron = partial(next_cron_occurrence, now=PREVIEW_NOW, zone=timezone.utc)
    for cron, expected in [
        ("0 9 * * *", "2026-01-10T09:00:00"),
        ("0 8 * * MON-FRI", "2026-01-12T08:00:00"),
        ("0 8 * * 7", "2026-01-11T08:00:00"),
        ("*/15 * * * *", "2026-01-09T15:15:00"),
        ("*/10 * * * * *", "2026-01-09T15:07:30"),
    ]:
        assert preview_cron(cron) == {"state": "available", "wall_time": expected, "timezone": "UTC (UTC+0000)"}
    for cron in ("", "0 25 * * *", "*/0 * * * *", "0 9 * * 9"):
        assert preview_cron(cron)["state"] == "invalid"
    assert preview_cron(CRON)["state"] == "unavailable"
    with patch("goose_schedules.unique_local_time", side_effect=[PREVIEW_NOW, None]):
        assert preview_cron("0 9 * * *")["state"] == "unavailable"
    with patch("goose_schedules.unique_local_time", side_effect=[PREVIEW_NOW, PREVIEW_NOW.astimezone(
            timezone(timedelta(hours=1)))]):
        assert preview_cron("0 9 * * *")["state"] == "unavailable"
    with patch("goose_schedules.next_cron_occurrence", side_effect=preview_cron):
        path = "/cron-preview?" + urlencode({"cron": "0 9 * * *"})
        api(server, path, headers={}, expected=403)
        assert api(server, path) == preview_cron("0 9 * * *")
        assert not api(server)["jobs"]
    print("RESULT schedules-cron-preview pass", flush=True)


def seed_benchmark_result(app):
    folder = app.benchmarks.root / ("a" * 32)
    folder.mkdir(parents=True)
    store_json(folder / "run.json", {"schema": 1, "created": PREVIEW_NOW.timestamp(),
                                    "launch": {"profile": "Fixture", "buses": "3"},
                                    "phases": ["decode"], "quick": True})
    store_json(folder / "status.json", {"schema": 1, "phase": "done", "model": "Benchmark fixture"})
    store_json(folder / "summary.json", {"schema": 1, "combined": {"decode": 12.3, "ttft_p50": 45.6},
                                        "decode": [{"category": "Synthetic example", "decode_med": 12.3,
                                                    "ttft_p50": 45.6}], "prefill": [], "concurrency": []})


def check_external(goose, lean, root, port, provider, edge=None, evidence=None):
    with companion(goose, lean, root, port) as (server, app, runtime):
        path = configure_provider(app, port)
        required = {"key": "topic", "description": "Subject", "input_type": "string", "requirement": "required"}
        if edge:
            profile = root / "edge"
            driver = Path(__file__).with_name("goose_schedules_browser_test.mjs")
            url = f"http://127.0.0.1:{server.server_port}/#recipes"
            keyed = "custom_stage13_optional_key"
            store_json(app.chat.settings.custom_providers.file(keyed), {
                **json.loads(path.read_bytes()), "name": keyed, "display_name": "Optional key fixture",
                "requires_auth": True, "api_key_env": keyed.upper() + "_API_KEY",
            })
            seed_benchmark_result(app)
            with (patch("goose_schedules.next_cron_occurrence",
                        side_effect=partial(next_cron_occurrence, now=PREVIEW_NOW, zone=timezone.utc)),
                  patch("benchmarks.betterbench_python", return_value=Path(sys.executable)),
                  patch("benchmarks.scheduler_script", return_value=None)):
                check = subprocess.run(["node", str(driver), str(edge), url, str(profile), str(evidence)],
                                       capture_output=True, text=True, encoding="utf-8",
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            print(check.stdout, end="", flush=True)
            assert check.returncode == 0 and "RESULT schedules-browser pass" in check.stdout, check.stderr
            return
        check_cron_preview(server)
        recipe = make_recipe(app, "External schedule fixture", prompt="Acknowledge {{ topic }}.",
                             parameters=[{**required, "default": "the fixture"}])
        api(server, headers={}, expected=403)
        start = api(server)
        assert start["timezone"] and not start["jobs"]
        assert "selected" not in start.get("runtime", {}) and not start["keep_running"]
        missing = make_recipe(app, "Missing input", prompt="Acknowledge {{ topic }}.", parameters=[required])
        tracker = prepare(server, missing)
        assert "Enter a value" in str(bind(server, tracker, expected=400))
        bound = bind(server, tracker, values={"topic": "bound value"})
        assert "bound value" in bound["definition"]["prompt"]
        assert bound["next_occurrence"]["state"] == "unavailable"
        assert approve(server, tracker, bound, confirmed=False, expected=400)
        assert not api(server)["jobs"]
        api(server, "/cancel-review", {"review": tracker})

        unsafe = make_recipe(app, "Interactive extension",
                             extensions=[{"name": "remote", "type": "streamable_http",
                                          "uri": "http://127.0.0.1:9/mcp"}])
        assert "Todo extension" in str(api(server, "/prepare", {"id": unsafe}, expected=400))
        raw = json.loads(path.read_bytes())
        store_json(path, {**raw, "requires_auth": True})
        assert api(server, "/prepare", {"id": recipe}, expected=400)
        store_json(path, raw)
        tracker = prepare(server, recipe)
        bound = bind(server, tracker)
        store_json(path, {**raw, "base_url": "http://127.0.0.1:9"})
        assert "changed" in str(approve(server, tracker, bound, expected=400))
        store_json(path, raw)
        assert not api(server)["jobs"]
        print("RESULT schedules-consent-and-no-defaults pass", flush=True)

        ident = approve(server, tracker, bound)["schedule"]["id"]
        assert detail(server, ident)["job"]["cron"] == CRON
        provider.requested.clear()
        provider.reply.clear()
        assert api(server, "/run-now", {"id": ident})["accepted"]
        assert not api(server, "/run-now", {"id": ident})["accepted"]
        try:
            assert provider.requested.wait(10), (detail(server, ident), provider.calls)
            active = detail(server, ident)["active"]
            assert active["running"] and active["started"]
        finally:
            provider.reply.set()
        outcome = manual(server, ident, "completed", "unknown")
        assert outcome["state"] == "completed", outcome
        assert "Fake provider ready." in preview(server, ident, outcome["session_id"])["text"]
        assert detail(server, ident)["runs"][0]["state"] == "completed"
        print("Pinned Goose baseline tools:", sorted(tool["function"]["name"]
              for tool in provider.requests[-1].get("tools", [])), flush=True)
        print("RESULT schedules-external-run-preview-dedupe pass", flush=True)

        assert api(server, "/pause", {"id": ident})["job"]["paused"]
        assert api(server, "/cron", {"id": ident, "cron": "0 25 * * *"}, expected=400)
        assert detail(server, ident)["job"]["cron"] == CRON
        updated = api(server, "/cron", {"id": ident, "cron": "0 8 * * 1"})["job"]
        assert updated["id"] == ident and updated["paused"] and updated["cron"] == "0 8 * * 1"
        assert not api(server, "/unpause", {"id": ident})["job"]["paused"]

        replacement = make_recipe(app, "Replacement schedule fixture",
                                  extensions=[{"type": "platform", "name": "todo"}])
        new_id = add(server, replacement, replace=ident)
        assert new_id != ident and [row["id"] for row in api(server)["jobs"]] == [new_id]
        preview(server, new_id, outcome["session_id"], expected=400)
        provider.requested.clear()
        provider.reply.clear()
        try:
            assert api(server, "/run-now", {"id": new_id})["accepted"]
            assert provider.requested.wait(10), detail(server, new_id)
            assert "todo__todo_write" in {tool["function"]["name"] for tool in provider.requests[-1].get("tools", [])}
            assert api(server, "/cancel-run", {"id": new_id})["cancellation_requested"]
            assert manual(server, new_id, "cancelled", "unknown")["state"] == "cancelled"
        finally:
            provider.reply.set()
        assert api(server, "/delete", {"id": new_id})["deleted"] == new_id and not api(server)["jobs"]
        print("RESULT schedules-edit-replace-cancel-delete pass", flush=True)

        due = datetime.now() + timedelta(seconds=8)
        cron = f"{due.second} {due.minute} {due.hour} {due.day} {due.month} *"
        calls = provider.calls
        due_id = add(server, recipe, cron=cron)
        until(lambda: provider.calls == calls + 1)
        until(lambda: detail(server, due_id)["runs"])
        assert not detail(server, due_id)["active"]["running"] or until(lambda: not detail(server, due_id)["active"]["running"])
        assert detail(server, due_id)["runs"][0]["state"] == "unknown"
        # Same app-side drain sequence used by full Quit. The Windows tray is UAT.
        second_due = datetime.now() + timedelta(seconds=8)
        next_cron = f"{second_due.second} {second_due.minute} {second_due.hour} {second_due.day} {second_due.month} *"
        api(server, "/cron", {"id": due_id, "cron": next_cron})
        assert app.shutdown()
        until(lambda: datetime.now() > second_due)
        assert provider.calls == calls + 1
        store_json(runtime.paths.root / "brilliance-run-status.json",
                   {"manual": {due_id: {"state": "starting", "created": due.isoformat()}}, "sessions": {}})
    with companion(goose, lean, root, port) as (server, app, runtime):
        restored = api(server)["jobs"]
        assert len(restored) == 1 and restored[0]["id"] == due_id and not restored[0]["paused"]
        assert restored[0]["manual"]["state"] == "interrupted"
        assert len(detail(server, due_id)["runs"]) == 1
        print("RESULT schedules-due-full-quit-reopen pass", flush=True)


def check_local(args, port):
    loaded = args.mode == "local-loaded"
    with companion(args.goose, args.lean, args.scratch, port, loaded=loaded) as (server, app, runtime):
        if loaded:
            recipe = make_recipe(app, "CPU Radiance fixture", prompt="Reply with the single word ready and stop.",
                                 settings={"goose_provider": LOCAL_PROVIDER, "goose_model": LOCAL, "max_turns": 2})
            ident = add(server, recipe, LOCAL_PROVIDER, LOCAL)
        else:
            jobs = api(server)["jobs"]
            assert len(jobs) == 1 and jobs[0]["model"] == LOCAL
            ident = jobs[0]["id"]
        assert api(server, "/run-now", {"id": ident})["accepted"]
        row = manual(server, ident, "completed", "skipped", "unknown", seconds=75 if loaded else 15)
        run = detail(server, ident)["runs"][0]
        assert row["state"] == ("completed" if loaded else "skipped"), row
        assert run["id"] == row["session_id"], run
        if loaded:
            assert "Assistant" in preview(server, ident, run["id"])["text"]
        else:
            assert run["state"] == "skipped" and "not loaded" in run["message"]
            assert app.process is None
            assert api(server, "/delete", {"id": ident})["deleted"] == ident
        print("RESULT schedules-local-" + ("resident" if loaded else "unloaded-skip") + " pass", flush=True)


class FixtureKeyring:
    """Native credential-resolution double with a disposable in-memory entry."""

    def __init__(self):
        self.entries = {}

    @contextmanager
    def create(self, reference):
        self.entries[reference] = secrets.token_hex(24)
        try:
            yield
        finally:
            del self.entries[reference]


def check_keyed(goose, lean, root, port, provider):
    with companion(goose, lean, root, port) as (server, app, runtime):
        path = configure_provider(app, port)
        key_reference = EXTERNAL.upper() + "_API_KEY"
        raw = json.loads(path.read_bytes())
        store_json(path, {**raw, "requires_auth": True, "api_key_env": key_reference})
        oauth = "custom_stage13_browser_sign_in"
        store_json(app.chat.settings.custom_providers.file(oauth),
                   {**raw, "name": oauth, "display_name": "Browser sign-in fixture", "auth": {"type": "oauth"}})
        recipe = make_recipe(app, "Keyed schedule fixture", settings={"goose_provider": EXTERNAL, "goose_model": MODEL})
        path = "/provider-access"
        rows = {row["id"]: row for row in api(server, path)["providers"]}
        assert rows[EXTERNAL]["eligible"] and not rows[EXTERNAL]["enabled"]
        assert not rows[oauth]["eligible"] and "OAuth" in rows[oauth]["reason"]
        assert "OAuth" in str(api(server, path, {"id": oauth, "enabled": True}, expected=400))
        assert "Provider access" in str(api(server, "/prepare", {"id": recipe}, expected=400))
        assert api(server, path, {"id": EXTERNAL, "enabled": True, "revision": "stale"}, expected=400)
        grant = {"id": EXTERNAL, "enabled": True, "revision": rows[EXTERNAL]["revision"]}
        assert next(row for row in api(server, path, grant)["providers"] if row["id"] == EXTERNAL)["enabled"]
        review = prepare(server, recipe)
        binding = bind(server, review)
        assert binding["keyed"] and binding["provider_label"] == "Fake external provider"
        ident = approve(server, review, binding)["schedule"]["id"]
        calls = provider.calls
        assert api(server, "/run-now", {"id": ident})["accepted"]
        failed = manual(server, ident, "failed")
        assert "could not find the provider key" in failed["message"] and provider.calls == calls
        print("RESULT schedules-keyed-opt-in-missing-key-oauth pass", flush=True)

        keyring = FixtureKeyring()
        original_call = SchedulerHttp.call

        def native_call(client, method, params, timeout=5):
            if method == "providers/custom/read":
                assert params == {"providerId": grant["revision"]}
                return {"provider": {"apiKeySet": key_reference in keyring.entries}}
            if method == "schedules/run-now":
                assert params == {"scheduleId": ident}
                with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
                    conn.request("POST", "/chat/completions", json.dumps({"model": MODEL}), {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + keyring.entries[key_reference],
                    })
                    response = conn.getresponse()
                    assert response.status == 200
                    response.read()
                return {"status": "completed", "sessionId": "fixture-keyed-session"}
            return original_call(client, method, params, timeout)

        with keyring.create(key_reference), patch.object(SchedulerHttp, "call", native_call):
            provider.authorize = lambda header: secrets.compare_digest(header or "", "Bearer " + keyring.entries[key_reference])
            try:
                assert api(server, "/run-now", {"id": ident})["accepted"]
                assert manual(server, ident, "completed")["state"] == "completed" and provider.calls == calls + 1
            finally:
                provider.authorize = None
        assert not keyring.entries
        api(server, path, {"id": EXTERNAL, "enabled": False})
        disabled = detail(server, ident)["job"]
        assert disabled["paused"] and not disabled["provider_enabled"]
        api(server, "/run-now", {"id": ident}, expected=400)
        api(server, "/unpause", {"id": ident}, expected=400)
    with companion(goose, lean, root, port) as (server, app, runtime):
        restored = detail(server, ident)["job"]
        assert restored["paused"] and not restored["provider_enabled"]
        api(server, "/provider-access", grant)
        assert api(server, "/unpause", {"id": ident})["job"]["provider_enabled"]
    print("RESULT schedules-keyed-fixture-key-and-revocation pass", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goose", type=Path)
    parser.add_argument("lean", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("mode", choices=["external", "keyed", "local-loaded", "local-unloaded"])
    parser.add_argument("--edge", type=Path)
    args = parser.parse_args()
    assert file_digest(args.goose) == GOOSE_CLI_SHA256
    port = int(os.environ["RED_SCHED_PORT"])
    if args.mode.startswith("local-"):
        check_local(args, port)
        return
    with ThreadingHTTPServer(("127.0.0.1", port), FakeProvider) as provider:
        provider.calls = 0
        provider.requests = []
        provider.capture = provider.requests.append
        provider.requested, provider.reply = threading.Event(), threading.Event()
        provider.reply.set()
        worker = threading.Thread(target=provider.serve_forever, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory(dir=args.scratch, prefix="stage13-", ignore_cleanup_errors=True) as folder:
                if args.mode == "keyed":
                    check_keyed(args.goose, args.lean, Path(folder), port, provider)
                else:
                    evidence = args.scratch / "browser-evidence"
                    if args.edge:
                        evidence.mkdir(exist_ok=True)
                    check_external(args.goose, args.lean, Path(folder), port, provider, args.edge, evidence)
        finally:
            provider.shutdown()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
