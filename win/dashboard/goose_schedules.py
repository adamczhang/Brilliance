"""User-facing schedule mutations and native run history for Recipes."""

import hashlib
import json
import re
import secrets
import threading
import time
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import product
from urllib.parse import urlsplit

from goose_extensions import checked_url
from goose_models import LOCAL_PROVIDER, Selection, model_id
from goose_providers_settings import ENGINES, checked_id
from goose_recipe_runs import folder_identity
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER, SESSION_ID
from goose_scheduler_runtime import SCHEDULE_ID, SchedulerDeclined, SchedulerError
from user_data import checked_path, load_json, store_json


ROOT = "/api/goose/schedules"
HISTORY_LIMIT = 30
RECORD_LIMIT = 512
CRON_FIELD = re.compile(r"[a-zA-Z0-9*?/,#-]+")
CRON_WEEKDAYS = dict(zip(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"), range(7)))
EXTENSION_FIELDS = {"name", "type", "description", "timeout", "available_tools", "bundled"}
RUN_STATES = {"starting", "completed", "cancelled", "interrupted", "unknown", "skipped", "failed"}
SKIP_REASONS = {
    "model_not_loaded": "The approved local model was not loaded.",
    "engine_changed": "The local server changed during this run.",
}
MISSING_KEY = "Goose could not find the provider key. Save the key in Goose settings and reopen Brilliance."
SELECT_PROVIDER = "Choose Brilliance (local) or an eligible custom provider. Enable keyed providers under Provider access. OAuth sign-in is unavailable for schedules."


def cron_expression(value):
    fields = value.split() if isinstance(value, str) and len(value) <= 120 else []
    if len(fields) not in (5, 6) or any(not CRON_FIELD.fullmatch(part) for part in fields):
        raise SchedulerError("Enter a five- or six-field cron expression. A sixth field adds seconds at the start.")
    return " ".join(fields)


def machine_timezone(local=None):
    local = local if local is not None else datetime.now().astimezone()
    return f"{local.tzname()} (UTC{local:%z})"


def preview_clock_field(field, limit):
    if field == "*":
        return range(limit + 1)
    if field.isdecimal():
        value = int(field)
        if value <= limit:
            return (value,)
        raise ValueError
    if field.startswith("*/") and field[2:].isdecimal():
        step = int(field[2:])
        if 1 <= step <= limit + 1:
            return range(0, limit + 1, step)
        if step == 0:
            raise ValueError
    return None


def preview_weekdays(field):
    if field == "*":
        return range(7)
    parts = field.upper().split("-")
    if len(parts) > 2:
        return None
    if len(parts) == 2 and parts[1] == "SUN":
        parts[1] = "7"  # Croner expands a range ending in SUN through day 7.
    days = [int(part) if part.isdecimal() else CRON_WEEKDAYS.get(part) for part in parts]
    if any(day is None for day in days):
        return None
    if not 0 <= days[0] <= days[-1] <= 7:
        raise ValueError
    return {day % 7 for day in range(days[0], days[-1] + 1)}


def unique_local_time(wall, zone):
    def resolve(fold):
        candidate = wall.replace(tzinfo=zone, fold=fold)
        return candidate.astimezone() if zone is None else candidate

    first, second = resolve(0), resolve(1)
    instant = first.astimezone(timezone.utc)
    if instant == second.astimezone(timezone.utc) and instant.astimezone(zone).replace(tzinfo=None) == wall:
        return first
    return None


def next_cron_occurrence(value, *, now=None, zone=None):
    """Read-only preview of a verified subset of the pinned Goose cron format."""
    unavailable = {"state": "unavailable"}
    try:
        fields = cron_expression(value).split()
    except SchedulerError as error:
        return {"state": "invalid", "message": str(error)}
    if len(fields) == 5:
        fields.insert(0, "0")
    second, minute, hour, day_of_month, month, weekday = fields
    try:
        seconds = preview_clock_field(second, 59)
        minutes = preview_clock_field(minute, 59)
        hours = preview_clock_field(hour, 23)
        days = preview_weekdays(weekday)
    except ValueError:
        return {"state": "invalid", "message": "Check the cron field values."}
    if day_of_month != "*" or month != "*" or None in (seconds, minutes, hours, days):
        return unavailable

    # Goose 1.62 uses Croner with seconds and the machine's local timezone.
    # Decline to predict across a clock change, skipped hour or repeated hour.
    try:
        local = (now if now is not None else datetime.now(timezone.utc)).astimezone(zone)
        wall = local.replace(tzinfo=None)
        if unique_local_time(wall, zone) is None:
            return unavailable
        minimum = wall.replace(microsecond=0) + timedelta(seconds=1)
        for delta in range(8):
            day = minimum.date() + timedelta(days=delta)
            if (day.weekday() + 1) % 7 not in days:
                continue
            cutoff = (minimum.hour, minimum.minute, minimum.second) if delta == 0 else (0, 0, 0)
            for h, m in product(hours, minutes):
                if (h, m) < cutoff[:2]:
                    continue
                index = bisect_left(seconds, cutoff[2]) if (h, m) == cutoff[:2] else 0
                if index == len(seconds):
                    continue
                candidate = datetime(day.year, day.month, day.day, h, m, seconds[index])
                occurrence = unique_local_time(candidate, zone)
                if occurrence is None or occurrence.utcoffset() != local.utcoffset():
                    return unavailable
                return {"state": "available", "wall_time": candidate.isoformat(),
                        "timezone": machine_timezone(occurrence)}
    except (OSError, OverflowError, ValueError):
        return unavailable
    return unavailable


def valid_id(value, pattern, label):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise SchedulerError(f"Choose a valid {label}.")
    return value


def unattended_extensions(recipe):
    # The pinned platform Todo is kept in the native session. Setup does not
    # start a subprocess, connect to an endpoint, or resolve any credentials.
    for ext in recipe.get("extensions") or []:
        if (ext.get("type") != "platform" or ext.get("name") != "todo"
                or ext.keys() - EXTENSION_FIELDS or ext.get("bundled") is True):
            raise SchedulerError("Schedules support only the built-in Todo extension. Remove other extensions from the recipe before scheduling it.")


def external_definition(raw, source):
    engine = raw.get("engine")
    if isinstance(engine, str):
        engine = engine.removesuffix("_compatible")
    if raw.get("auth") or raw.get("oauth"):
        raise SchedulerError("Providers that use OAuth or sign-in commands are unavailable for schedules.")
    requires_auth = raw.get("requires_auth")
    if (engine not in ENGINES or type(requires_auth) is not bool or raw.get("headers") or raw.get("env_vars")):
        raise SchedulerError(SELECT_PROVIDER)
    key_reference = source.upper() + "_API_KEY"
    if requires_auth and raw.get("api_key_env") != key_reference:
        raise SchedulerError("Use a provider key saved for this custom provider through Goose settings.")
    endpoint = checked_url(raw.get("base_url"), "provider endpoint")
    host = urlsplit(endpoint).hostname
    if not endpoint.startswith("https://") and host not in ("localhost", "127.0.0.1", "::1"):
        raise SchedulerError("Unattended provider endpoints use HTTPS or local loopback HTTP.")
    path = raw.get("base_path")
    if path is not None and (not isinstance(path, str) or not re.fullmatch(r"/?[A-Za-z0-9_./-]{1,512}", path)
                             or "//" in path or ".." in path.split("/")):
        raise SchedulerError("The custom provider has an unsupported API path.")
    models = raw.get("models")
    if not isinstance(models, list) or not 1 <= len(models) <= 48:
        raise SchedulerError("Configure an explicit model list for the unattended provider.")
    pinned = {"engine": engine, "requires_auth": requires_auth, "base_url": endpoint,
              "display_name": model_id(raw.get("display_name"), "provider name"), "dynamic_models": False,
              "models": []}
    if requires_auth:
        pinned["api_key_env"] = key_reference
    for row in models:
        if not isinstance(row, dict):
            raise SchedulerError("The custom provider has an invalid model list.")
        model = {"name": model_id(row.get("name"), "model")}
        if type(row.get("context_limit")) is int and row["context_limit"] > 0:
            model["context_limit"] = row["context_limit"]
        pinned["models"].append(model)
    if path is not None:
        pinned["base_path"] = path
    for name in ("supports_streaming", "preserves_thinking", "toolshim"):
        if type(raw.get(name)) is bool:
            pinned[name] = raw[name]
    digest = hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest()
    return {"name": "custom_brilliance_schedule_" + digest[:32], **pinned}


@dataclass
class ScheduleReview:
    recipe_id: str
    replaces: str | None
    deadline: float
    old_cron: str | None = None
    cron: str | None = None
    selection: Selection | None = None
    provider: dict | None = None


class Schedules:
    def __init__(self, app):
        self.app = app
        self.lock = threading.RLock()
        self.reviews = {}
        self.workers = {}
        self.cancelling = {}
        self.manual = None
        self.records = None

    @property
    def runtime(self):
        runtime = self.app.scheduler
        if self.app.closing or not runtime or not runtime.snapshot()["available"]:
            raise SchedulerError("The Goose scheduler is unavailable.")
        return runtime

    def jobs(self):
        return self.runtime.request("schedules/list")["jobs"]

    def job(self, ident):
        valid_id(ident, SCHEDULE_ID, "schedule")
        for job in self.jobs():
            if job["id"] == ident:
                return job
        raise SchedulerError("This schedule is no longer available.")

    def read_state(self):
        if self.manual is not None:
            return
        path = checked_path(self.runtime.paths.root, "brilliance-run-status.json")
        raw = load_json(path, {}) if not path.exists() or path.stat().st_size <= 1024 * 1024 else {}
        self.manual, self.records = {}, {}
        if isinstance(raw, dict):
            for section, dest, pattern in (("manual", self.manual, SCHEDULE_ID), ("sessions", self.records, SESSION_ID)):
                entries = raw.get(section)
                if not isinstance(entries, dict):
                    continue
                for key, row in list(entries.items())[-RECORD_LIMIT:]:
                    if not pattern.fullmatch(key) or not isinstance(row, dict) or row.get("state") not in RUN_STATES:
                        continue
                    state = row["state"]
                    dest[key] = {**row, "state": "interrupted" if state == "starting" else state}

    def save_state(self, runtime):
        path = checked_path(runtime.paths.root, "brilliance-run-status.json")
        store_json(path, {"manual": self.manual, "sessions": self.records})

    @staticmethod
    def remember(mapping, ident, row):
        mapping.pop(ident, None)
        mapping[ident] = row
        if len(mapping) > RECORD_LIMIT:
            del mapping[next(iter(mapping))]

    def show_job(self, job):
        ident = job["id"]
        approval = self.runtime.schedule_approval(ident)
        provider = approval.get("provider")
        manual = self.manual.get(ident)
        manual_status = dict(manual) if manual else None
        if manual_status and manual_status["state"] == "starting" and ident not in self.workers:
            manual_status["state"] = "interrupted"
        return {"id": ident, "title": approval.get("title") or ident, "cron": job["cron"],
                "provider": ("Brilliance (local)" if provider == SCHEDULER_RADIANCE_PROVIDER
                             else approval.get("provider_label") or provider),
                "provider_enabled": approval["provider_enabled"],
                "model": approval.get("model"), "recipe_id": approval.get("recipe_id"),
                "paused": job["paused"], "running": job["currentlyRunning"], "last_run": job.get("lastRun"),
                "manual": manual_status}

    def list(self):
        state = self.app.scheduler.snapshot() if self.app.scheduler else {
            "available": False, "state": "disabled", "message": "Schedules require the packaged desktop app.",
        }
        if state.get("state") == "idle" and not self.app.closing:
            self.app.scheduler.activate()
            state = self.app.scheduler.snapshot()
        with self.lock:
            jobs = []
            if state["available"] and not self.app.closing:
                self.read_state()
                jobs = [self.show_job(job) for job in self.jobs()]
            return {"runtime": state, "timezone": machine_timezone(), "jobs": jobs,
                    "keep_running": (self.app.data.folder / "tray-enabled").is_file()}

    def declared_providers(self):
        catalog = self.app.chat.settings.custom_providers
        directory = checked_path(catalog.root, "config", "custom_providers")
        if directory.is_dir():
            for path in sorted(directory.glob("custom_*.json"))[:128]:
                try:
                    yield path.stem, catalog.declaration(path.stem)
                except (OSError, ValueError, RecursionError):
                    continue

    def provider_access(self):
        with self.lock:
            opted_in = self.runtime.provider_opt_ins()
            rows = []
            for source, raw in self.declared_providers():
                if raw.get("requires_auth") is not True and not raw.get("auth") and not raw.get("oauth"):
                    continue
                label = raw.get("display_name")
                label = label if isinstance(label, str) and 0 < len(label) <= 1024 else source
                try:
                    provider = external_definition(raw, source)
                except ValueError as error:
                    rows.append({"id": source, "name": label, "eligible": False, "reason": str(error),
                                 "enabled": False, "revocable": source in opted_in})
                    continue
                rows.append({"id": source, "name": label, "eligible": True, "endpoint": provider["base_url"],
                             "revision": provider["name"],
                             "enabled": opted_in.get(source) == provider["name"], "revocable": source in opted_in})
            known = {row["id"] for row in rows}
            rows.extend({"id": source, "name": source, "eligible": False, "enabled": False, "revocable": True,
                         "reason": "The provider was removed from Goose settings."} for source in opted_in.keys() - known)
            return {"providers": rows}

    def set_provider_access(self, body):
        with self.lock:
            runtime = self.runtime
            source = checked_id(body.get("id"))
            enabled = body.get("enabled")
            if type(enabled) is not bool:
                raise SchedulerError("Choose whether to allow this provider in schedules.")
            alias = None
            if enabled:
                raw = self.app.chat.settings.custom_providers.declaration(source)
                definition = external_definition(raw, source)
                if not definition["requires_auth"]:
                    raise SchedulerError("This provider does not use a key.")
                if body.get("revision") != definition["name"]:
                    raise SchedulerError("The provider configuration changed. Review provider access again.")
                alias = definition["name"]
            if runtime.provider_opt_ins().get(source) == alias:
                return self.provider_access()
            affected = [job for job in self.jobs() if runtime.schedule_approval(job["id"])["keyed_provider"] == source]
            for job in affected:
                self.require_idle(job)
            for job in affected:
                if not job["paused"]:
                    runtime.request("schedules/pause", {"scheduleId": job["id"]})
            if any(not self.job(job["id"])["paused"] for job in affected):
                raise SchedulerError("Goose did not confirm that the provider's schedules paused.")
            runtime.set_provider_opt_in(source, alias)
            return self.provider_access()

    def providers(self, saved_model=None):
        providers = {}
        models = set(self.app.model_routes.relay().models)
        if saved_model:
            models.add(saved_model)
        if models:
            providers[LOCAL_PROVIDER] = ({"id": LOCAL_PROVIDER, "label": "Brilliance (local)", "default_model": "",
                                          "models": [{"id": model, "label": model} for model in sorted(models)]}, None)
        opted_in = self.runtime.provider_opt_ins()
        for source, raw in self.declared_providers():
            try:
                definition = external_definition(raw, source)
            except ValueError:
                continue
            keyed = definition["requires_auth"]
            if keyed and opted_in.get(source) != definition["name"]:
                continue
            providers[source] = ({
                "id": source, "label": definition["display_name"], "default_model": "", "keyed": keyed,
                "models": [{"id": item["name"], "label": item["name"]} for item in definition["models"]],
            }, definition)
        return providers

    def provider_catalog(self, snapshot):
        settings = snapshot.recipe.get("settings") or {}
        return self.providers(settings.get("goose_model") if settings.get("goose_provider") == LOCAL_PROVIDER else None)

    def prepare(self, body):
        with self.lock:
            runtime = self.runtime
            replacement = body.get("replaces")
            old = self.job(replacement) if replacement is not None else None
            snapshot = self.app.recipes.lookup(body.get("id"), expected_digest=body.get("digest"))
            unattended_extensions(snapshot.recipe)
            if snapshot.recipe.get("sub_recipes"):
                raise SchedulerError("Use a standalone recipe for scheduling.")
            if any(item.get("input_type") == "file" for item in snapshot.recipe.get("parameters") or []):
                raise SchedulerError("Use text parameters for schedules. The recipe cannot read a file during unattended setup.")
            providers = self.provider_catalog(snapshot)
            fixed = (snapshot.recipe.get("settings") or {}).get("goose_provider")
            if not providers or (fixed and fixed not in providers):
                raise SchedulerError(SELECT_PROVIDER)
            response = self.app.recipe_runs.prepare(
                {"id": snapshot.id, "digest": snapshot.digest},
                scheduled_providers=[public for public, _ in providers.values()],
            )
            now = time.monotonic()
            self.reviews = {key: value for key, value in self.reviews.items() if value.deadline > now}
            self.reviews[response["review"]] = ScheduleReview(snapshot.id, replacement, now + 300,
                                                            old["cron"] if old else None)
            return {**response, "workspace": str(runtime.paths.workspace), "timezone": machine_timezone(),
                    "cron": old["cron"] if old else "0 9 * * *"}

    def review(self, body):
        token = body.get("review")
        review = self.reviews.get(token) if isinstance(token, str) else None
        if review is None or review.deadline <= time.monotonic():
            raise SchedulerError("The schedule review expired. Open it again.")
        return review

    def cron_preview(self, value):
        try:
            self.runtime
        except SchedulerError:
            return {"state": "unavailable"}
        return next_cron_occurrence(value)

    def bind(self, body):
        with self.lock:
            runtime = self.runtime
            review = self.review(body)
            selection = Selection(model_id(body.get("provider"), "provider"), model_id(body.get("model"), "model"))
            cron = cron_expression(body.get("cron"))
            snapshot = self.app.recipes.lookup(review.recipe_id)
            unattended_extensions(snapshot.recipe)
            providers = self.provider_catalog(snapshot)
            chosen = providers.get(selection.provider)
            if not chosen:
                raise SchedulerError(SELECT_PROVIDER)
            public, definition = chosen
            parameters = body.get("parameters", {})
            if not isinstance(parameters, dict):
                raise SchedulerError("Enter answers for the recipe's listed parameters.")
            binding = self.app.recipe_runs.bind(
                {**body, "parameters": {key: value for key, value in parameters.items() if value != ""}},
                scheduled=True, workspace=runtime.paths.workspace, selection=selection,
                scheduled_providers=[public], scheduled_provider=definition["name"] if definition else None,
            )
            review.cron, review.selection, review.provider = cron, selection, definition
            return {**binding, "cron": cron, "timezone": machine_timezone(), "replaces": review.replaces is not None,
                    "next_occurrence": next_cron_occurrence(cron),
                    "provider_label": public["label"], "endpoint": definition["base_url"] if definition else None,
                    "api_path": definition.get("base_path") if definition else None, "keyed": public.get("keyed", False)}

    def approve(self, body):
        with self.lock:
            runtime = self.runtime
            review = self.review(body)
            selection = review.selection
            if selection is None:
                raise SchedulerError("Review and approve the recipe before creating the schedule.")
            old = self.job(review.replaces) if review.replaces else None
            if old:
                self.require_idle(old)
                if old["cron"] != review.old_cron:
                    raise SchedulerError("The old schedule's timing changed. Review the replacement again.")
            if review.provider is not None:
                catalog = self.app.chat.settings.custom_providers
                if external_definition(catalog.declaration(selection.provider), selection.provider) != review.provider:
                    raise SchedulerError("The unattended provider configuration changed. Review it again.")
            approved = self.app.recipe_runs.approve(body, scheduled=True)
            unattended_extensions(approved.recipe)
            ident = "recipe-" + secrets.token_hex(16)
            presentation = {
                "title": approved.recipe["title"], "recipe_id": review.recipe_id, "digest": approved.digest,
                "provider_label": review.provider["display_name"] if review.provider else "Brilliance (local)",
            }
            keyed = selection.provider if review.provider and review.provider["requires_auth"] else None
            if keyed and runtime.provider_opt_ins().get(keyed) != review.provider["name"]:
                raise SchedulerError("Provider access changed. Enable this provider and review its schedule again.")
            if folder_identity(approved.workspace) != approved.folder_identity:
                raise SchedulerError("The scheduler working folder changed. Review it again.")
            if old and not old["paused"]:
                runtime.request("schedules/pause", {"scheduleId": old["id"]})
                if not self.job(old["id"])["paused"]:
                    raise SchedulerError("Goose did not confirm that the old schedule paused.")
            try:
                runtime.create(ident, review.cron, approved.recipe, presentation=presentation,
                               provider_definition=review.provider, keyed_provider=keyed)
            except SchedulerDeclined as error:
                if old and not old["paused"]:
                    runtime.request("schedules/unpause", {"scheduleId": old["id"]})
                if error.invalid_parameters:
                    raise SchedulerError("Goose rejected the cron expression or the recipe. Reopen the review to try again.") from None
                raise
            except SchedulerError:
                if not any(job["id"] == ident for job in self.jobs()):
                    raise SchedulerError("Goose did not confirm creation. Refresh Schedules before retrying.") from None
            warning = ""
            if old:
                try:
                    runtime.delete(old["id"])
                except SchedulerError:
                    if any(job["id"] == old["id"] for job in self.jobs()):
                        warning = "The replacement is active. The old schedule is still paused. Delete it from Schedules."
            self.read_state()
            return {"state": "done", "schedule": self.show_job(self.job(ident)), "warning": warning}

    def cancel_review(self, body):
        with self.lock:
            self.review(body)
            self.reviews.pop(body["review"], None)
            return self.app.recipe_runs.cancel(body)

    def require_idle(self, job):
        if job["currentlyRunning"] or job["id"] in self.workers:
            raise SchedulerError("Wait for the active run to finish.")

    def active_run(self, runtime, ident):
        info = runtime.request("schedules/running-job/inspect", {"jobId": ident})
        running = info.get("running") is True
        session = info.get("sessionId") if running else None
        if not isinstance(session, str) or not SESSION_ID.fullmatch(session):
            session = None
        if info.get("running") is False or (session and self.cancelling.get(ident) != session):
            self.cancelling.pop(ident, None)
        return {"running": running, "session_id": session, "started": info.get("jobStartTime"),
                "seconds": info.get("runningDurationSeconds"),
                "cancelling": bool(session and self.cancelling.get(ident) == session),
                "can_cancel": bool(session and callable(getattr(runtime, "cancel_run_if_current", None)))}

    def change(self, action, body):
        with self.lock:
            runtime = self.runtime
            self.read_state()
            job = self.job(body.get("id"))
            ident = job["id"]
            if action != "cancel-run":
                self.require_idle(job)
            params = {"scheduleId": ident}
            if action == "delete":
                # Pause first so a time trigger cannot race the delete.
                if not job["paused"]:
                    runtime.request("schedules/pause", params)
                runtime.delete(ident)
                if any(item["id"] == ident for item in self.jobs()):
                    raise SchedulerError("Goose did not confirm deletion.")
                self.manual.pop(ident, None)
                self.cancelling.pop(ident, None)
                self.save_state(runtime)
                return {"deleted": ident}
            if action == "cron":
                cron = cron_expression(body.get("cron"))
                try:
                    runtime.request("schedules/update", {**params, "cron": cron})
                except SchedulerDeclined as error:
                    if error.invalid_parameters:
                        raise SchedulerError("Goose rejected this cron expression. The schedule timing was retained.") from None
                    raise
            elif action == "cancel-run":
                expected = valid_id(body.get("session_id"), SESSION_ID, "run")
                active = self.active_run(runtime, ident)
                if expected != active["session_id"]:
                    raise SchedulerError("The displayed run ended or changed. Refresh the schedule.")
                # Native cron can start another run even under our lock. Only an atomic
                # compare-and-cancel operation is safe. Never fall back to job-wide kill.
                if not active["can_cancel"]:
                    raise SchedulerError("This Goose version cannot safely cancel an individual run.")
                if not active["cancelling"]:
                    if runtime.cancel_run_if_current(ident, expected) is not True:
                        raise SchedulerError("Cancellation was not confirmed. Refresh the schedule.")
                    self.cancelling[ident] = expected
            else:
                runtime.request("schedules/" + action, params)
            current = self.job(ident)
            if ((action == "cron" and current["cron"] != cron)
                    or (action in ("pause", "unpause") and current["paused"] != (action == "pause"))):
                raise SchedulerError("Goose did not confirm the schedule change.")
            return {"job": self.show_job(current), "cancellation_requested": action == "cancel-run"}

    def run_now(self, body):
        with self.lock:
            runtime = self.runtime
            self.read_state()
            job = self.job(body.get("id"))
            ident = job["id"]
            if not runtime.schedule_approval(ident)["provider_enabled"]:
                raise SchedulerError("Enable this provider for schedules before running the job.")
            if ident in self.workers or job["currentlyRunning"]:
                return {"accepted": False, "job": self.show_job(job)}
            record = {"state": "starting", "created": datetime.now(timezone.utc).isoformat()}
            self.remember(self.manual, ident, record)
            self.save_state(runtime)
            worker = threading.Thread(target=self.run_worker, args=(runtime, ident, record), daemon=True)
            self.workers[ident] = worker
            try:
                worker.start()
            except RuntimeError:
                self.workers.pop(ident, None)
                record["state"] = "interrupted"
                self.save_state(runtime)
                raise SchedulerError("The Run now worker could not start.") from None
            return {"accepted": True, "job": self.show_job(job)}

    def run_worker(self, runtime, ident, record):
        try:
            result = runtime.run_now(ident)
            confirmed = result.get("status")
            state = confirmed if confirmed in {"completed", "cancelled", "skipped", "failed"} else "unknown"
            session = result.get("sessionId")
            message = MISSING_KEY if result.get("reason") == "provider_key_missing" else None
        except (OSError, ValueError):
            state, session, message = "unknown", None, None
        with self.lock:
            row = {**record, "state": state}
            if message:
                row["message"] = message
            if isinstance(session, str) and SESSION_ID.fullmatch(session):
                row["session_id"] = session
                self.remember(self.records, session, {"state": state, "schedule_id": ident})
            if self.manual.get(ident) is record:
                self.manual[ident] = row
            try:
                self.save_state(runtime)
            finally:
                self.workers.pop(ident, None)

    def settle(self):
        with self.lock:
            workers = tuple(self.workers.values())
        for worker in workers:
            worker.join(timeout=2)
        return all(not worker.is_alive() for worker in workers)

    def detail(self, ident):
        with self.lock:
            runtime = self.runtime
            self.read_state()
            job = self.job(ident)
            active = self.active_run(runtime, ident)
            sessions = runtime.request("schedules/sessions/list", {"scheduleId": ident, "limit": HISTORY_LIMIT})
            relay = self.app.scheduler_relay
            skips = {row["session_id"]: row for row in relay.skipped_runs(ident)} if relay else {}
            rows = []
            for row in sessions.get("sessions", [])[:HISTORY_LIMIT]:
                session = row.get("sessionId")
                if not isinstance(session, str) or not SESSION_ID.fullmatch(session):
                    continue
                skip = skips.get(session)
                record = self.records.get(session, {})
                state = "unknown"
                message = None
                if skip:
                    state = "skipped"
                    message = SKIP_REASONS.get(skip.get("reason"), "The scheduler skipped this run.")
                elif active["session_id"] == session:
                    state = "running"
                elif record.get("schedule_id") == ident:
                    state = record["state"]
                rows.append({"id": session, "created": row.get("createdAt") or row.get("updatedAt"),
                             "state": state, "message": message})
            try:
                key_available = runtime.provider_key_available(ident)
            except SchedulerError:
                key_available = None
            return {"job": self.show_job(job), "runs": rows,
                    "provider_message": MISSING_KEY if key_available is False else None,
                    "active": active}

    def preview(self, query):
        with self.lock:
            ident = query.get("id", [""])[0]
            self.job(ident)
            session = valid_id(query.get("session", [""])[0], SESSION_ID, "scheduled session")
            return {"text": self.runtime.session_preview(ident, session)}


def register_schedules(app):
    schedules = app.schedules = Schedules(app)
    for asset in ("goose_schedules.js", "goose_schedules.css"):
        app.register_feature_asset(asset)
    app.register_feature_route("GET", ROOT, lambda *_: schedules.list())
    app.register_feature_route("GET", ROOT + "/detail",
                               lambda query, _: schedules.detail(query.get("id", [""])[0]))
    app.register_feature_route("GET", ROOT + "/preview", lambda query, _: schedules.preview(query))
    app.register_feature_route("GET", ROOT + "/cron-preview",
                               lambda query, _: schedules.cron_preview(query.get("cron", [""])[0]))
    app.register_feature_route("GET", ROOT + "/provider-access", lambda *_: schedules.provider_access())
    actions = {"prepare": schedules.prepare, "bind": schedules.bind, "approve": schedules.approve,
               "cancel-review": schedules.cancel_review, "run-now": schedules.run_now,
               "provider-access": schedules.set_provider_access}
    for action in ("cron", "pause", "unpause", "delete", "cancel-run"):
        actions[action] = lambda body, action=action: schedules.change(action, body)
    for action, handler in actions.items():
        app.register_feature_route("POST", f"{ROOT}/{action}",
                                   lambda _, body, run=handler: run(body), body_limit=192 * 1024)
