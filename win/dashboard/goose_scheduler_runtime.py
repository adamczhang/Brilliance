"""Own the pinned, authenticated Goose HTTP scheduler for one Dashboard."""

import ctypes
import hashlib
import http.client
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import threading
import time
from contextlib import closing
from ctypes import wintypes
from pathlib import Path
from urllib.parse import urlsplit

from attachments import GooseError
from goose_acp import MAX_FRAME, PREFIX, initialize
from goose_runtime_contract import SchedulerEndpoint
from goose_scheduler_relay import SESSION_ID
from goose_settings import private_environment, safe_config
from user_data import atomic_bytes, checked_path, store_json


GOOSE_CLI = Path("tools/goose/goose.exe")
GOOSE_CLI_SHA256 = "3082fbc3eba628d7bff8ec220ab5b75b97a03a94bde5bacd643ec6a0c26f9c6a"
LOOPBACK = "127.0.0.1"
SCHEDULE_ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
SCHEDULE_PROVIDER = re.compile(r"custom_brilliance_schedule_[0-9a-f]{32}\Z")
SOURCE_PROVIDER = re.compile(r"custom_[a-z0-9_][a-z0-9_.-]{0,120}\Z")
PREVIEW_LIMIT = 32_000
SCHEDULE_CALLS = frozenset({
    "schedules/list", "schedules/update", "schedules/pause", "schedules/unpause",
    "schedules/sessions/list", "schedules/running-job/inspect", "schedules/running-job/kill",
})


class SchedulerError(GooseError):
    pass


class SchedulerDeclined(SchedulerError):
    def __init__(self, invalid_parameters):
        self.invalid_parameters = invalid_parameters
        super().__init__("Goose declined the scheduler request.")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundled_goose_cli(package_root):
    """Find the verified full CLI beside the packaged lean ACP binary."""
    try:
        path = checked_path(Path(package_root), *GOOSE_CLI.parts)
        if path.is_file() and file_digest(path) == GOOSE_CLI_SHA256:
            return path
    except (OSError, ValueError):
        pass
    return None


class SchedulerHttp:
    """One authenticated ACP connection per operation, including its SSE reader."""

    def __init__(self, endpoint):
        self._endpoint = endpoint
        self._port = urlsplit(endpoint.url).port
        self._connection_id = None

    def _open(self, method, *, timeout, message=None, session_id=None):
        # Goose 1.62 has static, unauthenticated loopback /health and /status
        # routes. Brilliance uses authenticated /acp even for readiness.
        # Its separate, nonce-gated loopback MCP guest listener is unused.
        headers = {"X-Secret-Key": self._endpoint.secret,
                   "Accept": "text/event-stream" if method == "GET" else "application/json"}
        if self._connection_id is not None:
            headers["Acp-Connection-Id"] = self._connection_id
        if session_id:
            headers["Acp-Session-Id"] = session_id
        if message is not None:
            headers["Content-Type"] = "application/json"
            message = json.dumps({"jsonrpc": "2.0", **message}).encode("utf-8")
        conn = http.client.HTTPConnection(LOOPBACK, self._port, timeout=timeout)
        try:
            conn.request(method, "/acp", message, headers)
            return conn, conn.getresponse()
        except (OSError, http.client.HTTPException):
            conn.close()
            raise SchedulerError("The Goose scheduler connection closed.") from None

    @staticmethod
    def _result(payload, wire_id):
        message = json.loads(payload)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or message.get("id") != wire_id:
            raise SchedulerError("Goose returned an invalid scheduler response.")
        if "error" in message:
            # Native error data can repeat recipe text, configuration or provider output.
            error = message["error"]
            raise SchedulerDeclined(isinstance(error, dict) and error.get("code") == -32602)
        result = message.get("result")
        if not isinstance(result, dict):
            raise SchedulerError("Goose returned an invalid scheduler result.")
        return result

    def _initialize(self, params, timeout):
        conn, response = self._open("POST", timeout=timeout,
                                    message={"id": 1, "method": "initialize", "params": params})
        with closing(conn), response:
            connection_id = response.getheader("Acp-Connection-Id")
            if response.status != 200:
                raise SchedulerError(f"Goose rejected scheduler initialization (HTTP {response.status}).")
            if not connection_id or not re.fullmatch(r"[!-~]{1,128}", connection_id):
                raise SchedulerError("Goose returned an invalid scheduler connection ID.")
            self._connection_id = connection_id
            return self._result(response.read(MAX_FRAME), 1)

    def request(self, method, params, timeout=5):
        try:
            if method == "initialize":
                return self._initialize(params, timeout)
            # ACP HTTP routes replies containing a sessionId request parameter
            # to a separate SSE stream within the same connection.
            session_id = params.get("sessionId")
            stream, events = self._open("GET", timeout=timeout, session_id=session_id)
            with closing(stream), events:
                if events.status != 200 or events.headers.get_content_type() != "text/event-stream":
                    raise SchedulerError("Goose did not open its scheduler event stream.")
                conn, response = self._open("POST", timeout=timeout,
                                            message={"id": 2, "method": method, "params": params},
                                            session_id=session_id)
                with closing(conn), response:
                    if response.status != 202:
                        raise SchedulerError("Goose did not accept the scheduler request.")
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    line = events.readline(MAX_FRAME)
                    if not line.endswith(b"\n"):
                        break
                    if not line.startswith(b"data:"):
                        continue
                    message = json.loads(line[5:])
                    if not isinstance(message, dict):
                        break
                    if "method" not in message and message.get("id") == 2:
                        return self._result(line[5:], 2)
                    if "method" in message and type(message.get("id")) in (str, int):
                        self._reject_callback(message["id"], session_id)
                raise SchedulerError("Goose did not answer the scheduler request.")
        except SchedulerError:
            raise
        except TimeoutError:
            raise SchedulerError("Goose did not answer the scheduler request in time.") from None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise SchedulerError("The Goose scheduler response could not be read.") from None

    def _reject_callback(self, wire_id, session_id):
        conn, response = self._open("POST", timeout=2, session_id=session_id, message={
            "id": wire_id, "error": {"code": -32601, "message": "Scheduler client method unavailable"},
        })
        with closing(conn), response:
            if response.status != 202:
                raise SchedulerError("The Goose scheduler callback could not be declined.")

    def call(self, method, params, timeout=5):
        try:
            initialize(self, min(timeout, 3))
            return self.request(PREFIX + method, params, timeout)
        finally:
            if self._connection_id is not None:
                try:
                    conn, response = self._open("DELETE", timeout=1)
                    with closing(conn), response:
                        pass
                except SchedulerError:
                    pass


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("reads", "writes", "others", "read_bytes", "written_bytes", "other_bytes")]


class _JobLimits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
                ("max_working_set", ctypes.c_size_t), ("max_processes", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD)]


class _JobInfo(ctypes.Structure):
    _fields_ = [("limits", _JobLimits), ("io", _IoCounters),
                ("max_process_memory", ctypes.c_size_t), ("max_job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class SchedulerJob:
    """A Windows Job keeps Goose's CPU process tree tied to its companion."""

    def __init__(self, owner_path):
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        self.api.CreateJobObjectW.restype = wintypes.HANDLE
        self.api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                     ctypes.c_void_p, wintypes.DWORD)
        self.api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self.api.CloseHandle.argtypes = (wintypes.HANDLE,)
        name = hashlib.sha256(os.path.normcase(str(owner_path)).encode()).hexdigest()
        self.handle = self.api.CreateJobObjectW(None, "Local\\Brilliance.GooseScheduler." + name)
        self.attached = False
        already_exists = ctypes.get_last_error() == 183
        limits = _JobInfo()
        limits.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (not self.handle or already_exists
                or not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))):
            self.close()
            raise SchedulerError("Brilliance could not acquire the Goose scheduler process group.")

    def attach(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise SchedulerError("Brilliance could not own the Goose scheduler process.")
        self.attached = True

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def _tcp_listener_rows(family, row):
    tcp_table = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    tcp_table.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
                          wintypes.ULONG, ctypes.c_int, wintypes.ULONG)
    tcp_table.restype = wintypes.DWORD
    size = wintypes.DWORD()
    result = tcp_table(None, ctypes.byref(size), False, family, 3, 0)
    if family == socket.AF_INET6 and result == 50:  # IPv6 support is disabled.
        return []
    if result != 122:
        raise SchedulerError("Brilliance could not inspect the Goose scheduler listener.")
    table = ctypes.create_string_buffer(size.value)
    result = tcp_table(table, ctypes.byref(size), False, family, 3, 0)
    if result == 122:  # The table grew between the two calls.
        return []
    if result:
        raise SchedulerError("Brilliance could not inspect the Goose scheduler listener.")
    count, = struct.unpack_from("<I", table)
    return [row.unpack_from(table, 4 + row.size * index) for index in range(count)]


def _listeners(pid):
    """Find IPv4 and IPv6 listener addresses for this Goose PID."""
    ipv4 = _tcp_listener_rows(socket.AF_INET, struct.Struct("<6I"))
    ipv6 = _tcp_listener_rows(socket.AF_INET6, struct.Struct("<16sII16sIIII"))
    return {(socket.inet_ntoa(struct.pack("<I", address)), socket.ntohs(port & 0xFFFF))
            for _, address, port, _, _, owner in ipv4 if owner == pid} | {
                (socket.inet_ntop(socket.AF_INET6, address), socket.ntohs(port & 0xFFFF))
                for address, _, port, _, _, _, _, owner in ipv6 if owner == pid
            }


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((LOOPBACK, 0))
        return listener.getsockname()[1]


class GooseSchedulerRuntime:
    """Own the native scheduler and consent journal without routing credentials to UI."""

    def __init__(self, executable, paths, *, relay=None, disabled=None, keyring=True):
        self.executable = executable
        self.paths = paths
        self.relay = relay
        self.disabled = disabled
        self.keyring = keyring
        self._lifecycle = threading.RLock()
        self._lock = threading.RLock()
        self._mutations = threading.Lock()
        self._owner = None
        self._job = None
        self._process = None
        self._endpoint = None
        self._state = "stopped"
        self._detail = ""
        self._drained = False
        self._closing = False
        self._runs = set()
        self._consents = {}
        self._provider_opt_ins = {}
        self._restarts = 0
        self._monitor = None
        self._pending_start = None

    def _status(self, state, detail=""):
        with self._lock:
            self._state, self._detail = state, detail

    def snapshot(self):
        with self._lock:
            return {"state": self._state, "message": self._detail, "available": self._state == "ready"}

    def _own(self):
        owner = checked_path(self.paths.runtime_owner.parent, self.paths.runtime_owner.name)
        owner.parent.mkdir(parents=True, exist_ok=True)
        stream = owner.open("a+b")
        stream.seek(0)
        import msvcrt

        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            stream.close()
            raise SchedulerError("Another Brilliance companion owns schedules for this user-data folder.") from None
        self._owner = stream
        self._job = SchedulerJob(owner)

    def _json(self, *parts, fallback):
        path = checked_path(self.paths.root, *parts)
        if not path.exists():
            return path, fallback
        if not path.is_file() or path.stat().st_size > MAX_FRAME:
            raise SchedulerError("The private scheduler state is invalid.")
        try:
            return path, json.loads(path.read_bytes())
        except (UnicodeError, ValueError, RecursionError):
            raise SchedulerError("The private scheduler state is invalid.") from None

    def _restore_plan(self):
        path, jobs = self._json("data", "schedule.json", fallback=[])
        _, consents = self._json("brilliance-consent.json", fallback={})
        _, opt_ins = self._json("brilliance-provider-opt-ins.json", fallback={})
        journal, resume = self._json("brilliance-resume.json", fallback=[])
        if (not isinstance(jobs, list) or not isinstance(consents, dict) or not isinstance(resume, list)
                or any(not isinstance(item, str) for item in resume) or not isinstance(opt_ins, dict)
                or any(not SOURCE_PROVIDER.fullmatch(key) or not isinstance(value, str)
                       or not SCHEDULE_PROVIDER.fullmatch(value) for key, value in opt_ins.items())):
            raise SchedulerError("The private scheduler state is invalid.")
        self._provider_opt_ins = opt_ins
        ids = set()
        active = set()
        for job in jobs:
            ident = job.get("id", "") if isinstance(job, dict) else ""
            if not isinstance(ident, str) or not SCHEDULE_ID.fullmatch(ident) or ident.casefold() in ids:
                raise SchedulerError("The private scheduler contains an invalid or duplicate schedule ID.")
            ids.add(ident.casefold())
            recipe = checked_path(self.paths.root, "data", "scheduled_recipes", ident + ".yaml")
            consent = consents.get(ident)
            if (not isinstance(consent, dict) or not recipe.is_file()
                    or Path(job.get("source", "")) != recipe or job.get("parameters", [])
                    or job.get("recipe_base_dir") is not None
                    or file_digest(recipe) != consent.get("sha256")):
                raise SchedulerError("A saved schedule has no matching approved recipe snapshot.")
            if "workspace" in consent and consent["workspace"] != self._workspace_identity():
                raise SchedulerError("The approved scheduler working folder changed.")
            if "provider_sha256" in consent:
                declaration = self._provider_file(consent.get("provider"))
                if (not declaration.is_file() or declaration.stat().st_size > MAX_FRAME
                        or file_digest(declaration) != consent["provider_sha256"]):
                    raise SchedulerError("A saved schedule's approved provider configuration changed.")
            if not job.get("paused") or ident in resume:
                if self._provider_enabled(consent):
                    active.add(ident)
                job["paused"] = True
        # Journal intent before temporarily pausing restores. Goose may otherwise
        # fire restored cron jobs before the process and ACP endpoint are verified.
        if jobs:
            store_json(journal, sorted(active))
            store_json(path, jobs)
        self._consents = consents
        return journal, ids, active

    def _call(self, method, params=None, timeout=5):
        with self._lock:
            endpoint = self._endpoint
            process = self._process
        if endpoint is None or process is None or process.poll() is not None:
            raise SchedulerError("The Goose scheduler is unavailable.")
        return SchedulerHttp(endpoint).call(method, params or {}, timeout)

    def _jobs(self):
        jobs = self._call("schedules/list", timeout=3).get("jobs")
        if not isinstance(jobs, list) or any(not isinstance(job, dict) or not isinstance(job.get("id"), str)
                                             for job in jobs):
            raise SchedulerError("Goose returned an invalid schedule list.")
        return jobs

    def _start(self):
        # Resolve and verify the packaged binary only when a daemon is needed.
        executable = self.executable() if callable(self.executable) else self.executable
        if self.disabled or not executable or os.name != "nt":
            self._status("disabled", self.disabled or "The pinned Goose scheduler is missing or unavailable.")
            return
        self._status("starting")
        try:
            self._own()
            root = checked_path(self.paths.root)
            workspace = checked_path(self.paths.workspace)
            workspace.mkdir(parents=True, exist_ok=True)
            safe_config(root)
            for folder in ("data", "state", ".agents", "config"):
                checked_path(root, folder)
            journal, expected_ids, active = self._restore_plan()
            env = private_environment(root)
            private_home = checked_path(root, "home")
            private_home.mkdir(exist_ok=True)
            env.update(HOME=str(private_home), USERPROFILE=str(private_home), APPDATA=str(private_home),
                       LOCALAPPDATA=str(private_home), GOOSE_TELEMETRY_OFF="1", RUST_LOG="off")
            # Goose resolves opted-in provider references itself. Keep the
            # scheduler environment free of inherited provider credentials.
            if not self.keyring:
                env["GOOSE_DISABLE_KEYRING"] = "1"
            if self.relay:
                env.update(self.relay.prepare(root))
            secret = env["GOOSE_SERVER__SECRET_KEY"] = secrets.token_hex(32)
            port = _free_port()
            process = self._process = subprocess.Popen(
                [executable, "serve", "--platform", "desktop", "--enable-scheduler",
                 "--host", LOOPBACK, "--port", str(port)],
                cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self._job.attach(process)
            deadline = time.monotonic() + 8
            while process.poll() is None and time.monotonic() < deadline:
                listeners = _listeners(process.pid)
                if any(address != LOOPBACK for address, _ in listeners):
                    raise SchedulerError("Goose attempted to listen outside IPv4 loopback.")
                if (LOOPBACK, port) in listeners:
                    self._endpoint = SchedulerEndpoint(f"http://{LOOPBACK}:{port}", secret)
                    if {job["id"].casefold() for job in self._jobs()} != expected_ids:
                        raise SchedulerError("Goose could not restore all approved schedules.")
                    break
                time.sleep(.1)
            else:
                raise SchedulerError("The pinned Goose scheduler did not pass its authenticated readiness check.")
            # Relay lookups may run while the first restored schedule is resuming.
            for ident in sorted(active):
                self._call("schedules/unpause", {"scheduleId": ident})
            journal.unlink(missing_ok=True)
            self._status("ready")
        except (OSError, ValueError, TypeError, SchedulerError) as error:
            message = str(error) if isinstance(error, SchedulerError) else "Brilliance could not start the private Goose scheduler."
            try:
                self._dispose()
            except (OSError, subprocess.TimeoutExpired):
                message = "Brilliance could not close the failed Goose scheduler. Retry Quit."
            self._status("disabled", message)

    def prepare(self):
        """Restore saved jobs off the UI startup path. Empty installs wait for Recipes."""
        if self.disabled or not self.executable:
            self.start()
            return
        try:
            _, jobs = self._json("data", "schedule.json", fallback=[])
        except (OSError, ValueError, SchedulerError):
            jobs = None  # Let normal startup validate and report the error.
        self._status("idle")
        if jobs != []:
            self.activate()

    def activate(self):
        with self._lock:
            if self._closing or self._state != "idle":
                return
            self._state = "starting"
            ticket = self._pending_start = object()
        threading.Thread(target=lambda: self._start_pending(ticket), daemon=True).start()

    def _start_pending(self, ticket):
        with self._lifecycle:
            # Recovery can put a new request in "starting" before the old worker runs.
            with self._lock:
                if self._pending_start is not ticket or self._closing or self._state != "starting":
                    return
                self._pending_start = None
            self.start()

    def start(self):
        with self._lifecycle:
            if self._process is not None or self._closing and self._state != "stopped":
                return
            self._closing = self._drained = False
            self._start()
            self._ensure_monitor()

    def _ensure_monitor(self):
        if self._process is not None and (self._monitor is None or not self._monitor.is_alive()):
            self._monitor = threading.Thread(target=self._watch, daemon=True)
            self._monitor.start()

    def _watch(self):
        failures = 0
        next_probe = 0
        while True:
            time.sleep(4)
            with self._lifecycle:
                if self._closing or self._process is None:
                    self._monitor = None
                    return
                if self._process.poll() is None:
                    if time.monotonic() < next_probe:
                        continue
                    try:
                        jobs = self._jobs()
                        next_probe = 0 if jobs else time.monotonic() + 30
                        failures = 0
                        self._status("ready")
                    except SchedulerError:
                        failures += 1
                        if failures >= 2:
                            self._status("unreachable", "The Goose scheduler stopped responding. Retry or reopen Brilliance.")
                    continue
                with self._mutations:
                    self._dispose()
                    if self._restarts:
                        self._status("disabled", "The Goose scheduler exited again. Reopen Brilliance to retry.")
                        return
                    self._restarts += 1
                    next_probe = failures = 0
                    self._start()

    def health(self):
        if not self.snapshot()["available"]:
            return False
        try:
            self._jobs()
            return True
        except SchedulerError:
            return False

    def _require_ready(self):
        if self._state != "ready" or self._closing:
            raise SchedulerError("The Goose scheduler is unavailable.")

    def request(self, method, params=None):
        """Stage 13 operations using Goose's native schedule request shapes."""
        if method not in SCHEDULE_CALLS:
            raise SchedulerError("Unsupported scheduler operation.")
        with self._mutations:
            with self._lock:
                self._require_ready()
                if method == "schedules/unpause":
                    self._require_enabled((params or {}).get("scheduleId"))
            return self._call(method, params)

    def _write_consents(self, consents):
        store_json(checked_path(self.paths.root, "brilliance-consent.json"), consents)
        self._consents = consents

    def schedule_approval(self, ident):
        with self._lock:
            approval = self._consents.get(ident, {})
            return {"provider": approval.get("provider"), "model": approval.get("model"),
                    "keyed_provider": approval.get("keyed_provider"),
                    "provider_enabled": self._provider_enabled(approval),
                    **approval.get("presentation", {})}

    def _provider_enabled(self, consent):
        source = consent.get("keyed_provider")
        return source is None or self._provider_opt_ins.get(source) == consent.get("provider")

    def _require_enabled(self, ident):
        if not self._provider_enabled(self._consents.get(ident, {})):
            raise SchedulerError("Enable this provider for schedules before running or resuming the job.")

    def provider_opt_ins(self):
        with self._lock:
            return dict(self._provider_opt_ins)

    def set_provider_opt_in(self, source, provider):
        if (not isinstance(source, str) or not SOURCE_PROVIDER.fullmatch(source)
                or (provider is not None and not SCHEDULE_PROVIDER.fullmatch(provider))):
            raise SchedulerError("Choose a valid scheduled provider.")
        with self._mutations, self._lock:
            self._require_ready()
            approved = {key: value for key, value in self._provider_opt_ins.items() if key != source}
            if provider is not None:
                approved[source] = provider
            store_json(checked_path(self.paths.root, "brilliance-provider-opt-ins.json"), approved)
            self._provider_opt_ins = approved

    def _key_is_set(self, provider):
        result = self._call("providers/custom/read", {"providerId": provider}).get("provider", {})
        return isinstance(result, dict) and result.get("apiKeySet") is True

    def provider_key_available(self, ident):
        with self._mutations:
            with self._lock:
                self._require_ready()
                consent = self._consents.get(ident, {})
                if not consent.get("keyed_provider") or not self._provider_enabled(consent):
                    return None
            return self._key_is_set(consent["provider"])

    def _workspace_identity(self):
        folder = checked_path(self.paths.workspace)
        st = folder.stat()
        return [str(folder), st.st_dev, st.st_ino]

    def _provider_file(self, provider):
        if not isinstance(provider, str) or not SCHEDULE_PROVIDER.fullmatch(provider):
            raise SchedulerError("The approved scheduler provider is invalid.")
        return checked_path(self.paths.root, "config", "custom_providers", provider + ".json")

    def create(self, ident, cron, approved_recipe, *, presentation=None, provider_definition=None, keyed_provider=None):
        """Stage 13 passes its explicitly consented, fully bound recipe DTO here."""
        settings = approved_recipe.get("settings") or {}
        provider, model = settings.get("goose_provider"), settings.get("goose_model")
        if (not isinstance(ident, str) or not SCHEDULE_ID.fullmatch(ident)
                or not isinstance(provider, str) or not provider or not isinstance(model, str) or not model
                or not isinstance(approved_recipe.get("extensions"), list)
                or approved_recipe.get("sub_recipes")):
            raise SchedulerError("Approve a self-contained recipe with an explicit provider, model and extensions.")
        with self._mutations:
            with self._lock:
                self._require_ready()
                if any(ident.casefold() == key.casefold() for key in self._consents):
                    raise SchedulerError("This schedule ID is already in use.")
                if provider_definition and provider_definition.get("requires_auth") is True:
                    if not keyed_provider or self._provider_opt_ins.get(keyed_provider) != provider:
                        raise SchedulerError("Enable the keyed provider for schedules before approving this recipe.")
                elif keyed_provider is not None:
                    raise SchedulerError("The keyed provider does not match the approved schedule.")
            yaml = self._call("recipes/to-yaml", {"recipe": approved_recipe}).get("yaml")
            if not isinstance(yaml, str) or len(yaml.encode()) > 1024 * 1024:
                raise SchedulerError("Goose could not serialize the approved recipe.")
            entry = {"sha256": hashlib.sha256(yaml.encode()).hexdigest(), "provider": provider, "model": model}
            if presentation is not None:
                entry.update(presentation=presentation, workspace=self._workspace_identity())
            if keyed_provider is not None:
                entry["keyed_provider"] = keyed_provider
            if provider_definition is not None:
                declaration = self._provider_file(provider)
                if provider_definition.get("name") != provider:
                    raise SchedulerError("The approved scheduler provider is invalid.")
                declaration.parent.mkdir(parents=True, exist_ok=True)
                raw = (json.dumps(provider_definition, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
                if declaration.exists() and (declaration.stat().st_size != len(raw) or declaration.read_bytes() != raw):
                    raise SchedulerError("The pinned scheduler provider changed.")
                if not declaration.exists():
                    atomic_bytes(declaration, raw)
                entry["provider_sha256"] = hashlib.sha256(raw).hexdigest()
            with self._lock:
                self._write_consents({**self._consents, ident: entry})
            try:
                return self._call("schedules/create", {"id": ident, "cron": cron, "recipe": approved_recipe})
            except SchedulerDeclined:
                # A timed-out create can still commit in Goose. Preserve the
                # consent for uncertain transport failures.
                if not any(job["id"] == ident for job in self._jobs()):
                    with self._lock:
                        self._write_consents({key: value for key, value in self._consents.items() if key != ident})
                raise

    def delete(self, ident):
        with self._mutations:
            with self._lock:
                self._require_ready()
            self._call("schedules/delete", {"scheduleId": ident})
            with self._lock:
                self._write_consents({key: value for key, value in self._consents.items() if key != ident})

    def run_now(self, ident):
        with self._mutations, self._lock:
            self._require_ready()
            self._require_enabled(ident)
            if ident in self._runs:
                raise SchedulerError("This schedule is already running.")
            self._runs.add(ident)
            endpoint = self._endpoint
            consent = self._consents.get(ident, {})
        try:
            if consent.get("keyed_provider") and not self._key_is_set(consent["provider"]):
                return {"status": "failed", "reason": "provider_key_missing"}
            result = SchedulerHttp(endpoint).call("schedules/run-now", {"scheduleId": ident}, timeout=600)
            if self.relay and (skip := self.relay.skip_for_session(result.get("sessionId"))):
                return {**result, "status": "skipped", "reason": skip["reason"]}
            return result
        finally:
            with self._lock:
                self._runs.discard(ident)

    def local_run(self, session_id, provider):
        """Match a native session to an active, approved unattended recipe."""
        active = {job.get("currentSessionId"): job["id"] for job in self._jobs() if job.get("currentlyRunning")}
        ident = active.get(session_id)
        with self._lock:
            consent = self._consents.get(ident, {})
            if ident and not self._closing and consent.get("provider") == provider:
                return ident, consent["model"], active.keys()
        return None

    def session_preview(self, ident, session_id):
        """A bounded read from sessions belonging to this schedule's private store."""
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            raise SchedulerError("Choose a valid scheduled session.")
        params = {"scheduleId": ident, "limit": 50}
        with self._mutations:
            with self._lock:
                self._require_ready()
                secret = self._endpoint.secret
            sessions = self._call("schedules/sessions/list", params).get("sessions", [])
            if not any(session.get("sessionId") == session_id for session in sessions):
                raise SchedulerError("This session does not belong to the requested schedule.")
            preview = self._call("session/export", {"sessionId": session_id, "format": "markdown"}, timeout=12).get("data")
            if not isinstance(preview, str):
                raise SchedulerError("Goose returned an invalid scheduled session preview.")
            preview = preview.replace(secret, "[redacted]")
            if self.relay:
                preview = self.relay.redact(preview)
            return preview if len(preview) <= PREVIEW_LIMIT else preview[:PREVIEW_LIMIT] + "\n[Preview truncated]"

    def drain(self):
        with self._lifecycle, self._mutations:
            with self._lock:
                self._closing = True
                self._pending_start = None
            if self._process is None or self._process.poll() is not None:
                self._drained = True
                return True
            self._status("draining")
            deadline = time.monotonic() + 8
            try:
                jobs = self._jobs()
                journal, resume = self._json("brilliance-resume.json", fallback=[])
                store_json(journal, sorted(set(resume) | {job["id"] for job in jobs if not job.get("paused")}))
                idle_reads = 0
                while time.monotonic() < deadline:
                    if self._process.poll() is not None:
                        break
                    busy = False
                    for job in self._jobs():
                        try:
                            if job.get("currentlyRunning"):
                                busy = True
                                self._call("schedules/running-job/kill", {"jobId": job["id"]}, timeout=2)
                            elif not job.get("paused"):
                                busy = True
                                self._call("schedules/pause", {"scheduleId": job["id"]}, timeout=2)
                        except SchedulerError:
                            # A native cron can start or finish between list and mutation.
                            busy = True
                    with self._lock:
                        busy = busy or bool(self._runs)
                    idle_reads = 0 if busy else idle_reads + 1
                    if idle_reads >= 2:
                        break
                    time.sleep(.2)
                else:
                    return False
            except (OSError, ValueError, SchedulerError):
                return False
            self._drained = True
            return True

    def _dispose(self):
        if self.relay:
            self.relay.disable()
        process = self._process
        attached = self._job and self._job.attached
        if self._job:
            self._job.close()
            self._job = None
        if process is not None:
            if not attached and process.poll() is None:
                # Assignment failed before any scheduler work was enabled.
                process.terminate()
            process.wait(timeout=5)
        self._process = self._endpoint = None
        if self._owner:
            self._owner.close()
            self._owner = None

    def stop(self):
        with self._lifecycle:
            if not self._drained and not self.drain():
                return False
            try:
                self._dispose()
            except (OSError, subprocess.TimeoutExpired):
                return False
            self._status("stopped")
            return True

    def resume_after_drain(self):
        """Recover even if closing failed before the recipe runner shut down."""
        with self._lifecycle:
            if not self._closing:
                return
            if self._process is None:
                self._closing = self._drained = False
                self.prepare()
                return
            if self._drained or self._process.poll() is not None:
                # A failed dispose may have already disabled the relay.
                if not self.restart():
                    self._status("disabled", "Scheduler recovery failed. Reopen Brilliance to retry.")
                return
            # A partial drain may still have active jobs. Restore only jobs that
            # were running or enabled before this drain, respecting opt-outs.
            with self._mutations:
                try:
                    journal, resume = self._json("brilliance-resume.json", fallback=[])
                    if not isinstance(resume, list) or not all(isinstance(item, str) for item in resume):
                        raise SchedulerError("The private scheduler state is invalid.")
                    for job in self._jobs():
                        ident = job["id"]
                        if not job.get("paused") or ident not in resume:
                            continue
                        consent = self._consents.get(ident)
                        if not isinstance(consent, dict):
                            raise SchedulerError("The saved schedule approval is missing.")
                        if self._provider_enabled(consent):
                            self._call("schedules/unpause", {"scheduleId": ident})
                    journal.unlink(missing_ok=True)
                except (KeyError, OSError, ValueError, SchedulerError):
                    # Some jobs may already have resumed. Disconnect the relay and
                    # close the owned scheduler, preserving the journal for next start.
                    try:
                        self._dispose()
                    except (OSError, subprocess.TimeoutExpired):
                        self._status("disabled", "Could not close the failed scheduler. Retry Quit.")
                    else:
                        self._status("disabled", "Could not restore schedules. Reopen Brilliance to retry.")
                    return
                self._closing = False
                self._status("ready")
            self._ensure_monitor()

    def restart(self):
        with self._lifecycle:
            if not self.stop():
                return False
            self._closing = self._drained = False
            self._restarts = 0
            self.start()
            return self.health()
