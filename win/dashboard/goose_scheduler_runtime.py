"""Desktop-owned recipe scheduling. All SQLite access is serialized under _lock."""

import ctypes
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

import goose_schedule_store as store
from attachments import GooseError
from goose_acp import MAX_FRAME
from goose_keyring import GooseKeyring
from goose_scheduled_run import check_recipe, execute
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER
from goose_settings import private_environment, safe_config
from user_data import atomic_bytes, checked_path, store_json


SCHEDULE_ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
SCHEDULE_PROVIDER = re.compile(r"custom_brilliance_schedule_[0-9a-f]{32}\Z")
SOURCE_PROVIDER = re.compile(r"custom_[a-z0-9_][a-z0-9_.-]{0,120}\Z")


class SchedulerError(GooseError):
    pass


class SchedulerDeclined(SchedulerError):
    def __init__(self, invalid_parameters):
        self.invalid_parameters = invalid_parameters
        super().__init__("The scheduler could not apply the request.")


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
        already_exists = ctypes.get_last_error() == 183
        limits = _JobInfo()
        limits.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (not self.handle or already_exists
                or not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))):
            self.close()
            raise SchedulerError("Brilliance could not acquire the scheduled ACP process group.")

    def attach(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise SchedulerError("Brilliance could not own the scheduled ACP process.")

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None

@dataclass
class Run:
    job: str
    started: float
    id: str = field(default_factory=lambda: secrets.token_hex(16))
    session: str | None = None
    acp: object = None
    cancelled: bool = False


class GooseSchedulerRuntime:
    def __init__(self, executable, paths, *, relay=None, disabled=None, keyring=True):
        self.executable = executable
        self.paths = paths
        self.relay = relay
        self.disabled = disabled
        self.keyring = keyring
        self._lifecycle = threading.RLock()
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._owner = self._job = self._db = self._clock = self._pending_start = None
        self._state, self._detail = "stopped", ""
        self._closing = False
        self._runs = {}
        self._provider_opt_ins = {}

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

    @staticmethod
    def validate_id(ident):
        if not isinstance(ident, str) or not SCHEDULE_ID.fullmatch(ident):
            raise SchedulerError("Invalid schedule ID.")

    def _environment(self):
        env = private_environment(self.paths.root)
        env.update(GOOSE_TELEMETRY_OFF="1", RUST_LOG="off")
        if not self.keyring:
            env["GOOSE_DISABLE_KEYRING"] = "1"
        return env

    def prepare(self):
        if self.disabled or not self.executable:
            self.start()
            return
        try:
            saved = checked_path(self.paths.root, "schedules.sqlite3").exists() or bool(
                self._json("data", "schedule.json", fallback=[])[1])
        except (OSError, ValueError, AttributeError):
            saved = True
        self._status("idle")
        if saved:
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
            if self._db is not None or self._closing and self._state != "stopped":
                return
            self._closing = False
            self._start()

    def _start(self):
        if self.disabled or not self.executable or os.name != "nt":
            self._status("disabled", self.disabled or "The bundled Goose ACP executable is unavailable.")
            return
        self._status("starting")
        try:
            self._own()
            checked_path(self.paths.workspace).mkdir(parents=True, exist_ok=True)
            safe_config(self.paths.root)
            _, options = self._json("brilliance-scheduler.json", fallback={})
            self.limit = options.get("max_concurrent", 2)
            if type(self.limit) is not int or not 1 <= self.limit <= 8:
                raise SchedulerError("Set max_concurrent in brilliance-scheduler.json to an integer from 1 to 8.")
            _, grants = self._json("brilliance-provider-opt-ins.json", fallback={})
            if not isinstance(grants, dict) or any(not SOURCE_PROVIDER.fullmatch(k)
                    or not SCHEDULE_PROVIDER.fullmatch(v) for k, v in grants.items()):
                raise SchedulerError("Invalid schedule provider approvals.")
            self._provider_opt_ins = grants
            if self.relay:
                self.relay.prepare(self.paths.root)
            self._db = store.open_store(self, time.time())
            with self._lock:
                self._dispatch(time.time(), restoring=True)
                self._clock = threading.Thread(target=self._loop, name="Recipe clock", daemon=True)
                self._clock.start()
                self._status("ready")
        except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, sqlite3.Error) as exc:
            self._dispose()
            self._status("disabled", str(exc) if type(exc) is SchedulerError else
                         "Could not safely restore scheduled recipes. Check the saved schedules and approvals.")

    def health(self):
        return self.snapshot()["available"] and self._clock.is_alive()

    def _require_ready(self):
        if self._state != "ready" or self._closing:
            raise SchedulerError("The recipe scheduler is unavailable.")

    def _row(self, ident):
        self._require_ready()
        row = self._db.execute("SELECT * FROM schedules WHERE id=?", (ident,)).fetchone()
        if not row or row["id"] != ident:
            raise SchedulerError("This schedule is no longer available.")
        return row

    def _approval(self, ident):
        return json.loads(self._row(ident)["consent"])

    def _validate_consent(self, consent):
        if "workspace" in consent and consent["workspace"] != self._workspace_identity():
            raise SchedulerError("The approved scheduler working folder changed.")
        provider = consent["provider"]
        if provider == SCHEDULER_RADIANCE_PROVIDER:
            if not self.relay or consent.get("keyed_provider"):
                raise SchedulerError("Local scheduling is unavailable.")
            return None
        path = self._provider_file(provider)
        if path.stat().st_size > MAX_FRAME:
            raise SchedulerError("The approved provider is invalid.")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != consent.get("provider_sha256"):
            raise SchedulerError("The approved schedule provider changed.")
        definition = json.loads(raw)
        source = consent.get("keyed_provider")
        if (definition["name"] != provider or bool(definition["requires_auth"]) != bool(source)
                or source and definition["api_key_env"] != source.upper() + "_API_KEY"):
            raise SchedulerError("Invalid provider approval.")
        return definition

    def schedule_approval(self, ident):
        with self._lock:
            approval = self._approval(ident)
            return {"provider": approval.get("provider"), "model": approval.get("model"),
                    "keyed_provider": approval.get("keyed_provider"),
                    "provider_enabled": self._provider_enabled(approval),
                    **approval.get("presentation", {})}

    def _provider_enabled(self, consent):
        source = consent.get("keyed_provider")
        return source is None or self._provider_opt_ins.get(source) == consent.get("provider")

    def _require_enabled(self, ident):
        if not self._provider_enabled(self._approval(ident)):
            raise SchedulerError("Enable this provider for schedules before running or resuming the job.")

    def provider_opt_ins(self):
        with self._lock:
            return dict(self._provider_opt_ins)

    def set_provider_opt_in(self, source, provider):
        if (not isinstance(source, str) or not SOURCE_PROVIDER.fullmatch(source)
                or (provider is not None and not SCHEDULE_PROVIDER.fullmatch(provider))):
            raise SchedulerError("Choose a valid scheduled provider.")
        with self._lock:
            self._require_ready()
            if any(self._approval(ident).get("keyed_provider") == source for ident in self._runs):
                raise SchedulerError("Wait for the active run to finish.")
            approved = {key: value for key, value in self._provider_opt_ins.items() if key != source}
            if provider is not None:
                approved[source] = provider
            store_json(checked_path(self.paths.root, "brilliance-provider-opt-ins.json"), approved)
            self._provider_opt_ins = approved

    def _key_is_set(self, provider):
        if not self.keyring:
            return False
        try:
            definition = json.loads(self._provider_file(provider).read_bytes())
            return bool((GooseKeyring().read_fields() or {}).get(definition["api_key_env"]))
        except (KeyError, OSError, ValueError):
            raise SchedulerError("Could not verify the saved provider key.") from None

    def provider_key_available(self, ident):
        with self._lock:
            consent = self._approval(ident)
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

    def create(self, ident, cron, approved_recipe, *, presentation=None, provider_definition=None, keyed_provider=None,
               replaces=None):
        self.validate_id(ident)
        settings = approved_recipe.get("settings") or {}
        provider = settings.get("goose_provider")
        entry = dict(provider=provider, model=settings.get("goose_model"), workspace=self._workspace_identity(),
                     presentation=presentation or {}, keyed_provider=keyed_provider)
        check_recipe(approved_recipe, entry)
        with self._wake:
            self._require_ready()
            if not self._provider_enabled(entry):
                raise SchedulerError("Enable this provider for schedules first.")
            if provider_definition:
                declaration = self._provider_file(provider)
                raw = (json.dumps(provider_definition, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
                declaration.parent.mkdir(parents=True, exist_ok=True)
                if declaration.exists():
                    if declaration.stat().st_size != len(raw) or declaration.read_bytes() != raw:
                        raise SchedulerError("The pinned scheduler provider changed.")
                else:
                    atomic_bytes(declaration, raw)
                entry["provider_sha256"] = hashlib.sha256(raw).hexdigest()
            self._validate_consent(entry)
            try:
                with self._db:
                    # Retire the previous snapshot only if the replacement commits.
                    if replaces:
                        self._row(replaces)
                        if replaces in self._runs:
                            raise SchedulerError("Wait for the active run to finish.")
                        self._db.execute("DELETE FROM schedules WHERE id=?", (replaces,))
                    store.insert(self._db, time.time(), ident, cron, approved_recipe, entry)
            except SchedulerError:
                raise
            except (ValueError, sqlite3.IntegrityError):
                raise SchedulerDeclined(True) from None
            self._wake.notify_all()

    def delete(self, ident):
        self.request("schedules/delete", {"scheduleId": ident})

    def _jobs(self):
        jobs = []
        for row in self._db.execute("SELECT id,cron,paused,due FROM schedules ORDER BY rowid"):
            ident = row["id"]
            last = store.history(self._db, ident, 1)
            jobs.append(dict(id=ident, cron=row["cron"], paused=bool(row["paused"]),
                             manual=store.manual_status(self._db, ident),
                             currentlyRunning=ident in self._runs, nextRun=store.iso(row["due"]),
                             lastRun=last[0]["createdAt"] if last else None, lastResult=last[0] if last else None))
        return jobs

    def request(self, method, params=None):
        with self._wake:
            self._require_ready()
            if method == "schedules/list":
                return {"jobs": self._jobs()}
            ident = params.get("scheduleId") or params.get("jobId")
            job = self._row(ident)
            run = self._runs.get(ident)
            if method == "schedules/running-job/inspect":
                return (dict(running=True, sessionId=run.id, jobStartTime=store.iso(run.started),
                             runningDurationSeconds=max(0, time.time() - run.started)) if run else {"running": False})
            if method == "schedules/sessions/list":
                return {"sessions": store.history(self._db, ident, min(30, params.get("limit", 30)))}
            if run and method != "schedules/pause":
                raise SchedulerError("Wait for the active run to finish.")
            with self._db:
                if method == "schedules/delete":
                    self._db.execute("DELETE FROM schedules WHERE id=?", (ident,))
                elif method in ("schedules/update", "schedules/pause", "schedules/unpause"):
                    paused = job["paused"] if method == "schedules/update" else method == "schedules/pause"
                    cron = params["cron"] if method == "schedules/update" else job["cron"]
                    if not paused:
                        self._require_enabled(ident)
                    try:
                        due = store.next_due(cron, time.time())
                    except ValueError:
                        raise SchedulerDeclined(True) from None
                    self._db.execute("UPDATE schedules SET cron=?,paused=?,due=? WHERE id=?",
                                     (cron, paused, None if paused else due, ident))
                else:
                    raise SchedulerError("Unsupported scheduler operation.")
            self._wake.notify_all()
            return {}

    def session_preview(self, ident, session_id):
        with self._lock:
            self._row(ident)
            row = self._db.execute("SELECT preview,message FROM runs WHERE job=? AND id=?", (ident, session_id)).fetchone()
            if not row:
                raise SchedulerError("This session does not belong to the requested schedule.")
            return row["preview"] or row["message"] or "No output recorded."

    def local_run(self, run_id, session):
        with self._lock:
            for run in self._runs.values():
                if run.id == run_id and run.session == session and not run.cancelled and not self._closing:
                    consent = self._approval(run.job)
                    if consent["provider"] == SCHEDULER_RADIANCE_PROVIDER:
                        return run.job, consent["model"], {other.id for other in self._runs.values()}
        return None

    def _loop(self):
        # Advance the deadline and reserve its run in one transaction before
        # starting ACP. A crash can interrupt a run, never replay its tools.
        with self._wake:
            while not self._closing and self._state == "ready":
                try:
                    now = time.time()
                    self._dispatch(now)
                    due = self._db.execute("SELECT MIN(due) FROM schedules").fetchone()[0]
                    # Recheck wall time after suspend or a clock adjustment.
                    self._wake.wait(None if due is None else max(0, min(15, due - time.time())))
                except (sqlite3.Error, OSError, ValueError, RuntimeError):
                    self._status("disabled", "The schedule clock stopped. Check the saved data and reopen Brilliance.")
                    return

    def _dispatch(self, now, *, restoring=False):
        for job in self._db.execute("SELECT id,cron,due FROM schedules WHERE due<=? ORDER BY due", (now,)).fetchall():
            ident = job["id"]
            reason = None
            if restoring or now - job["due"] > 2:
                reason = "One or more start times passed while scheduling was unavailable."
            elif ident in self._runs:
                reason = "The previous run was still active."
            elif len(self._runs) >= self.limit:
                reason = "The concurrent schedule limit was reached."
            run = Run(ident, now)
            with self._db:
                self._db.execute("UPDATE schedules SET due=? WHERE id=?", (store.next_due(job["cron"], now), ident))
                store.record(self._db, run, reason)
            if not reason:
                self._launch(run)

    def _launch(self, run):
        self._runs[run.job] = run
        try:
            threading.Thread(target=self._perform, args=(run,), daemon=True).start()
        except RuntimeError:
            self._finish(run, {"status": "failed", "message": "The worker could not start."})

    def run_now(self, ident, *, background=False):
        # Reserve synchronously, before acknowledging the click. Manual and
        # timed requests share the same concurrency limit and cancellation IDs.
        with self._lock:
            self._require_ready()
            self._require_enabled(ident)
            if ident in self._runs:
                if background:
                    return False
                raise SchedulerError("The schedule is already running.")
            if len(self._runs) >= self.limit:
                raise SchedulerError("Wait for an active recipe to finish.")
            run = Run(ident, time.time())
            with self._db:
                store.record(self._db, run, manual=True)
            if background:
                self._launch(run)
                return True
            self._runs[ident] = run
        return self._perform(run)

    def _perform(self, run):
        result = {"status": "failed", "message": "Could not run the approved recipe. Check the setup and provider."}
        try:
            with self._lock:
                row = self._row(run.job)
                approval = json.loads(row["consent"])
                self._require_enabled(run.job)
                definition = self._validate_consent(approval)
                if hashlib.sha256(row["recipe"].encode()).hexdigest() != approval["snapshot"]:
                    raise SchedulerError("The stored recipe changed.")
            if approval.get("keyed_provider") and not self._key_is_set(approval["provider"]):
                result.update(reason="provider_key_missing", message="Goose could not find the provider key. Save it in Goose settings.")
            else:
                result = execute(self, run, json.loads(row["recipe"]), approval, definition)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, sqlite3.Error):
            # Never include native error text. It may contain recipe data or credentials.
            pass
        finally:
            if self.relay:
                self.relay.revoke(run.id)
                skip = self.relay.skip_for_session(run.id)
                if skip:
                    result = {"status": "skipped", "reason": skip["reason"],
                              "message": ("The approved local model was not loaded." if skip["reason"] == "model_not_loaded"
                                          else "The local server changed during this run.")}
            with self._wake:
                if run.cancelled and result.get("status") != "completed":
                    result = {"status": "cancelled"}
                self._finish(run, result)
        return {**result, "sessionId": run.id}

    def _finish(self, run, result):
        try:
            with self._db:
                self._db.execute("UPDATE runs SET state=?,seconds=?,tokens=?,message=?,preview=? WHERE id=?",
                                 (result["status"], max(0, time.time() - run.started), result.get("tokens"),
                                  result.get("message"), result.get("preview"), run.id))
        except sqlite3.Error:
            self._status("disabled", "Could not save schedule history. Check disk space and reopen Brilliance.")
        finally:
            self._runs.pop(run.job)
            self._wake.notify_all()

    def cancel_run_if_current(self, ident, expected):
        with self._lock:
            run = self._runs.get(ident)
            if not run or run.id != expected:
                return False
            if not run.cancelled:
                run.cancelled = True
                if run.acp:
                    try:
                        run.acp.send({"method": "session/cancel", "params": {"sessionId": run.session}})
                    except GooseError:
                        pass
                    # Give the isolated ACP child a chance to acknowledge cancellation.
                    timer = threading.Timer(2, run.acp.disconnect)
                    timer.daemon = True
                    timer.start()
                if self.relay:
                    self.relay.revoke(run.id)
            return True

    def drain(self):
        with self._lifecycle, self._wake:
            self._closing = True
            self._pending_start = None
            if self._state == "stopped":
                return True
            self._status("draining")
            self._wake.notify_all()
            for run in list(self._runs.values()):
                self.cancel_run_if_current(run.job, run.id)
            return self._wake.wait_for(lambda: not self._runs, 10)

    def _dispose(self):
        if self.relay:
            self.relay.disable()
        for attr in ("_db", "_job", "_owner"):
            resource = getattr(self, attr)
            if resource is not None:
                resource.close()
                setattr(self, attr, None)

    def stop(self):
        with self._lifecycle:
            if not self.drain():
                return False
            if self._clock and self._clock.is_alive():
                self._clock.join()
            self._clock = None
            self._dispose()
            self._status("stopped")
            return True

    def resume_after_drain(self):
        with self._lifecycle:
            if self._closing and self.stop():
                self._closing = False
                self.prepare()

    def restart(self):
        if not self.stop():
            return False
        self.start()
        return self.health()
