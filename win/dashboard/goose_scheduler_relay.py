"""A separate inference-only Radiance identity for native scheduled recipes."""

import hmac
import http.client
import json
import re
import secrets
import socket
import threading
from collections import OrderedDict
from datetime import datetime, timezone

from attachments import GooseError
from user_data import checked_path, store_json


SCHEDULER_RADIANCE_PROVIDER = "custom_brilliance_scheduler_radiance"
SCHEDULER_RADIANCE_PATH = "/goose-scheduler/v1/chat/completions"
SCHEDULER_SESSION_HEADER = "agent-session-id"
SESSION_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
RELAY_KEY = "BRILLIANCE_GOOSE_SCHEDULER_RELAY_KEY"
BODY_LIMIT = 64 * 1024 * 1024
RUN_LIMIT = 512


class SchedulerRadianceRelay:
    def __init__(self, dashboard, port):
        self.app = dashboard
        self.port = port
        self.lock = threading.Lock()
        self.token = None
        self.generations = {}
        self.connections = set()
        self.skips = OrderedDict()

    def prepare(self, root):
        config = checked_path(root, "config", "custom_providers", SCHEDULER_RADIANCE_PROVIDER + ".json")
        config.parent.mkdir(parents=True, exist_ok=True)
        store_json(config, {
            "name": SCHEDULER_RADIANCE_PROVIDER, "engine": "openai", "display_name": "Brilliance Radiance (scheduled)",
            "base_url": f"http://127.0.0.1:{self.port}", "base_path": SCHEDULER_RADIANCE_PATH.lstrip("/"),
            "api_key_env": RELAY_KEY, "requires_auth": True, "dynamic_models": False,
            "supports_streaming": False,
            "models": [{"name": "radiance", "context_limit": 4096}],
        })
        path = checked_path(root, "brilliance-skips.json")
        try:
            history = json.loads(path.read_bytes()) if path.stat().st_size <= 1024 * 1024 else []
        except FileNotFoundError:
            history = []
        if not isinstance(history, list):
            raise GooseError("The local scheduler run history is invalid.")
        with self.lock:
            self.journal = path
            self.skips = OrderedDict((entry["session_id"], entry) for entry in history[-RUN_LIMIT:]
                                     if isinstance(entry, dict) and isinstance(entry.get("session_id"), str))
            self.token = secrets.token_hex(32)
            return {RELAY_KEY: self.token}

    def disable(self):
        with self.lock:
            self.token = None
            self.generations.clear()
            self._disconnect()

    def invalidate(self):
        """Called under Dashboard.lock before stopping/switching its engine."""
        with self.lock:
            self._disconnect()

    def _disconnect(self):
        for conn in tuple(self.connections):
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def authenticated(self, auth):
        with self.lock:
            expected = self.token
        return bool(expected and auth.isascii() and hmac.compare_digest(auth, "Bearer " + expected))

    def skip(self, schedule_id, session_id, model, reason):
        with self.lock:
            if session_id in self.skips:
                return
            record = {"schedule_id": schedule_id, "session_id": session_id, "model": model,
                      "status": "skipped", "reason": reason, "created": datetime.now(timezone.utc).isoformat()}
            history = [*self.skips.values(), record][-RUN_LIMIT:]
            store_json(self.journal, history)
            self.skips = OrderedDict((entry["session_id"], entry) for entry in history)

    def skipped_runs(self, schedule_id):
        """Stage 13 joins skip reasons to native run history by session ID."""
        with self.lock:
            return [dict(entry) for entry in self.skips.values() if entry.get("schedule_id") == schedule_id]

    def skip_for_session(self, session_id):
        with self.lock:
            return self.skips.get(session_id)

    def redact(self, text):
        with self.lock:
            return text.replace(self.token, "[redacted]") if self.token else text

    @staticmethod
    def message(handler, code, message):
        handler.json(code, {"error": {"message": message}})

    def forward(self, handler):
        session = handler.headers.get(SCHEDULER_SESSION_HEADER, "")
        auth = handler.headers.get("Authorization", "")
        if not handler.allowed(False) or not self.authenticated(auth) or not SESSION_ID.fullmatch(session):
            self.message(handler, 403, "Scheduled Radiance access is unavailable.")
            return
        try:
            binding = self.app.scheduler.local_run(session, SCHEDULER_RADIANCE_PROVIDER)
        except GooseError:
            binding = None
        if binding is None:
            self.message(handler, 403, "There is no active approved Radiance schedule for this session.")
            return
        schedule_id, model, active_sessions = binding
        body = handler.read_body(BODY_LIMIT)
        if body.get("model") != model or not isinstance(body.get("messages"), list):
            self.message(handler, 400, "The scheduled request does not match the approved model.")
            return
        readiness = self.app.scheduler_engine_readiness(model)
        with self.lock:
            pinned = self.generations.get(session)
            self.generations = {ident: generation for ident, generation in self.generations.items()
                                if ident in active_sessions}
        if pinned is not None and pinned != readiness.generation:
            self.skip(schedule_id, session, model, "engine_changed")
            self.message(handler, 409, "The scheduled run was skipped because the engine changed.")
            return
        if not readiness.ready:
            self.skip(schedule_id, session, model, "model_not_loaded")
            self.message(handler, 409, "The scheduled run was skipped because its model is not loaded.")
            return

        conn = self.app.connection(timeout=600)
        upstream = None
        started = False
        try:
            conn.connect()
            upstream = conn.sock
            with self.app.lock, self.lock:
                if (not self.token or auth != "Bearer " + self.token or self.app.closing
                        or readiness.generation != self.app.generation
                        or session in self.skips
                        or self.generations.get(session, readiness.generation) != readiness.generation):
                    allowed = False
                else:
                    allowed = True
                    self.generations[session] = readiness.generation
                    self.connections.add(upstream)
                    key = self.app.key
            if not allowed:
                self.skip(schedule_id, session, model, "engine_changed")
                self.message(handler, 409, "The scheduled run was skipped because the engine changed.")
                return
            headers = {**self.app.headers(key), "Content-Type": "application/json"}
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    self.message(handler, response.status, "Radiance rejected the scheduled request.")
                    return
                handler.respond(200, None, response.getheader("Content-Type") or "application/json")
                started = True
                while chunk := response.read1(16_384):
                    handler.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            with self.app.lock:
                changed = readiness.generation != self.app.generation
            if changed:
                self.skip(schedule_id, session, model, "engine_changed")
            if not started:
                self.message(handler, 409 if changed else 502, "Radiance disconnected during the scheduled run.")
        finally:
            conn.close()
            with self.app.lock:
                changed = readiness.generation != self.app.generation
            with self.lock:
                self.connections.discard(upstream)
            if started and changed:
                self.skip(schedule_id, session, model, "engine_changed")
