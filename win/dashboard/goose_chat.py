"""Brilliance's local Goose ACP client and chat session state."""

import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
import os
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path

from attachments import (GOOSE_IMAGE_ERROR, GOOSE_MEDIA_ERROR, GooseError, acp_attachment,
                         data_url, historical_media, image_digest, media_urls, restore_media, save_media)
from goose_acp import (Acp, AcpDisconnected, AcpRemoteError, AcpTimeout, PREFIX, UPDATE_METHODS, initialize)
from goose_composer import Composer
from goose_context import ChatContext, compacted_control_rows
from goose_conversation import Conversation
from goose_events import Projection, items, message_id, native_key, obj, reconcile
from goose_models import (LOCAL_PROVIDER, PROVIDER_COMPLETIONS, PROVIDER_ROOT, RELAY_KEY, UNBOUND_RELAY_KEY,
                          Relay, Selection, applied, configure, write_relay)
from goose_sessions_store import Locator, SessionStores, StoreBusy
from goose_settings import GooseSettings, safe_config
from goose_tools import Elicitation, FORM_METHOD
from user_data import atomic_bytes, checked_path


STORE_CLEANUP_WAIT = 4


def goose_command(configured, local):
    if configured:
        path = Path(configured).expanduser().resolve()
        if path.is_file() and (os.name != "nt" or path.suffix.lower() == ".exe"):
            return [str(path)] if path.stem.lower() == "goose-acp" else [str(path), "acp"]
        return None
    for name in ("goose-acp", "goose"):
        bundled = local / (name + (".exe" if os.name == "nt" else ""))
        path = str(bundled) if bundled.is_file() else shutil.which(bundled.name)
        if path:
            return [path] if name == "goose-acp" else [path, "acp"]
    return None


class GooseChat:
    def __init__(self, command, root, provider_url, history=None, *, full_cli=None):
        self.command = command
        self.root = root
        self.provider_url = provider_url
        self.history = history
        self.stores = SessionStores(root)
        if history:
            history.stores = self.stores
        self.collecting = False
        self.cleanup_idle = threading.Event()
        self.cleanup_idle.set()
        self.cleanup_requested = False
        self.settings = GooseSettings(root / "settings", command, full_cli=full_cli)
        self.conversation = Conversation(self) if history else None
        self.lock = threading.RLock()
        self.revision = 0
        self.current = None
        self.recipe_opening = None
        self.parked = {}
        self.composer = Composer(self)
        self.workers = set()
        self.missing = "Goose ACP is missing. Download and extract Goose ACP for Windows, then restart " \
                       'Brilliance Desktop with -Goose "C:\\path\\to\\goose-acp.exe".'

    def snapshot(self, since=None):
        with self.lock:
            if since == str(self.revision):
                return None
            session = self.current
            if not session:
                return {"revision": self.revision, "state": "idle" if self.command else "missing",
                        "error": "" if self.command else self.missing, "model": None,
                        "messages": [], "tools": [], "busy": False}
            return session.snapshot(self.revision)

    def worker(self, target, *args):
        def run():
            try:
                target(*args)
            finally:
                with self.lock:
                    self.workers.remove(threading.current_thread())

        thread = threading.Thread(target=run, daemon=True)
        self.workers.add(thread)
        thread.start()

    def touch(self):
        self.revision += 1

    def park_recipe_source(self, session):
        self.parked[session.id] = session
        if self.history:
            self.history.recipe_sources = frozenset(self.parked)

    def take_recipe_source(self, session_id):
        session = self.parked.pop(session_id, None)
        if self.history:
            self.history.recipe_sources = frozenset(self.parked)
        return session

    def bind(self, model, key, context, workspace=None, record=None, local=True, provider=LOCAL_PROVIDER, vision=False,
             media=(), *, engine_generation=None, setup=None, client_handlers=None, relay=None, if_empty=False):
        with self.lock:
            if not self.command:
                raise GooseError(self.missing)
            if if_empty and self.current:
                raise GooseError("A Sandbox chat opened. Review it before changing its model.")
            if self.current and self.current.operating:
                raise GooseError("Wait for the current Goose operation before opening another chat.")
            if record and self.current and self.current.id == record["id"]:
                if (self.current.state != "failed" and self.current.engine_generation == engine_generation):
                    return
                if self.current.operating or self.current.busy:
                    raise GooseError("Wait for this conversation to finish before rebinding.")
            parked = self.parked.get(record["id"]) if record else None
            if parked and parked.state == "ready" and not parked.model_blocked and (
                    not local or parked.engine_generation == engine_generation and not parked.engine_unavailable):
                self.reset()
                self.current = self.take_recipe_source(parked.id)
                self.touch()
                return
            predecessor = self.reset()
            if parked:
                self.take_recipe_source(parked.id)
                self.worker(parked.close)
            session = Session(self, model, key, context, workspace, record, local, provider, vision, media,
                              engine_generation=engine_generation, setup=setup, client_handlers=client_handlers,
                              relay=relay)
            self.current = session
            self.touch()
            session.opening.clear()
            self.worker(session.open_after, predecessor, parked.closed if parked else None)

    def expire(self):
        # History writes journal entries before hiding expired/deleted records.
        if not self.history or not self.history.cleanup_keys():
            return
        self.cleanup_requested = True
        if not self.collecting:
            self.collecting = True
            self.cleanup_idle.clear()
            self.worker(self.collect)

    def collect(self):
        try:
            while True:
                with self.lock:
                    self.cleanup_requested = False
                self.conversation.collect_abandoned()
                self.stores.collect(self.history, self.delete_native)
                with self.lock:
                    if not self.cleanup_requested:
                        self.collecting = False
                        self.cleanup_idle.set()
                        return
        except (OSError, ValueError) as error:
            with self.lock:
                self.collecting = False
                self.cleanup_idle.set()
            print(f"Could not reconcile Goose history cleanup: {error}", file=sys.stderr)

    @contextmanager
    def store_client(self, store_id, *, branch_local=False, **acp_options):
        """Use with a held store lease for detached native operations."""
        if not self.command:
            raise GooseError(self.missing)
        private = self.stores.store(store_id)
        safe_config(private)
        env = self.settings.environment(private)
        if branch_local:
            # Native fork activates the saved provider to build its setup
            # response. Neither the current nor a legacy store can infer
            # through the relay while it is detached.
            env[RELAY_KEY] = UNBOUND_RELAY_KEY
            env["OPENAI_API_KEY"] = UNBOUND_RELAY_KEY
        acp = Acp(self.command, private, env, lambda *_: None, **acp_options)
        try:
            initialize(acp)
            yield acp
        finally:
            acp.close()

    def delete_native(self, locator):
        with self.store_client(locator.store_id) as acp:
            acp.request("session/delete", {"sessionId": locator.session_id}, 12)

    def saved(self, chat_id=None, *, summarize=None):
        with self.lock:
            keep = self.current.id if self.current else None
            try:
                if chat_id is None:
                    record, _ = self.history.list(keep, summarize=summarize)
                else:
                    record, _ = self.history.read(chat_id, keep)
            except sqlite3.Error as error:
                raise GooseError(f"Could not read local chat history: {error}") from error
            self.expire()
            if record is None:
                raise GooseError("This saved chat is unavailable. It may have expired or been deleted.")
            return record

    def delete(self, chat_id):
        with self.lock:
            if self.current and self.current.id == chat_id:
                raise GooseError("Start a new chat or stop the model before deleting the open chat.")
            if parked := self.take_recipe_source(chat_id):
                self.worker(parked.close)
            try:
                self.history.delete(chat_id)
                self.composer.states.pop(chat_id, None)
            except sqlite3.Error as error:
                raise GooseError(f"Could not delete the saved chat: {error}") from error
            self.expire()

    def idle(self, operation, *, chat_id=None, expected_generation=None):
        """Serialize a native idle operation with prompt dispatch."""
        with self.lock:
            session = self.current
            if (not session or session.state != "ready" or session.busy or session.operating or
                    (chat_id is not None and session.id != chat_id) or
                    (expected_generation is not None and session.generation != expected_generation)):
                raise GooseError("Wait for this conversation to be ready and try again.")
            session.operating = True
            self.touch()
        try:
            result = operation(session)
            with self.lock:
                if self.current is not session:
                    raise GooseError("The conversation changed during the Goose operation.")
            return result
        finally:
            with self.lock:
                session.operating = False
                self.touch()

    def reset(self):
        with self.lock:
            session = self.current
            if not session:
                return None
            session.cancel()
            self.composer.turn_finished(session, normal=False)
            self.composer.pause(session, "This chat was switched. Review the queue before sending.")
            self.composer.state(session).editing = None
            if session.busy and not session.replacement:
                session.retire_context()
                session.archive(interrupted=True)
            self.current = None
            self.touch()
            self.worker(session.close)
            return session.closed

    def extension_action(self, chat_id, body=None):
        if not isinstance(chat_id, str) or not re.fullmatch(r"[0-9a-f]{32}", chat_id):
            raise GooseError("Choose the active Sandbox chat.")
        extensions = self.settings.extensions

        def operation(session):
            if body is not None:
                installed = {}
                if body.get("action") == "add":
                    with self.settings.client() as settings_acp:
                        installed, _ = extensions.config_entries(settings_acp)
                extensions.change_live(session, body, installed)
                session.refresh_extensions(body["key"], adding=body["action"] == "add")
            with self.settings.client() as settings_acp:
                return extensions.inventory(session, settings_acp)

        if body is not None:
            return self.idle(operation, chat_id=chat_id)
        with self.lock:
            session = self.current
            if not session or session.id != chat_id or session.state != "ready" or session.operating or session.busy:
                raise GooseError("Wait for this conversation to be ready and try again.")
            revision = session.extension_revision
        result = operation(session)
        with self.lock:
            if (self.current is not session or session.state != "ready" or session.operating or session.busy
                    or session.extension_revision != revision):
                raise GooseError("The chat extensions changed. Refresh the inventory and try again.")
        return result

    def shutdown(self):
        with self.lock:
            self.composer.closed = True
            self.reset()
            for session in self.parked.values():
                self.worker(session.close)
            self.parked.clear()
            if self.history:
                self.history.recipe_sources = frozenset()
            self.composer.states.clear()
        while True:
            with self.lock:
                workers = tuple(self.workers)
            if not workers:
                return
            for worker in workers:
                worker.join()

    def provider_session(self, token, engine_generation=None):
        with self.lock:
            session = self.current
            if (session and session.local and session.relay_enabled and session.state == "ready"
                    and not session.model_switching
                    and not session.engine_unavailable and not session.model_blocked
                    and token.isascii() and secrets.compare_digest(session.token, token)
                    and (session.engine_generation is None or engine_generation is None
                         or session.engine_generation == engine_generation)):
                return session
        return None

    def action(self, body, action):
        if action == "prompt":
            return self.composer.action(body, "send")
        with self.lock:
            session = self.current
            if not session or session.id != body.get("session"):
                raise GooseError("The Goose session changed. Open a new chat or retry your message.")
            if action == "permission":
                session.decide(body.get("request"), body.get("option"))
            else:
                session.cancel()


class Session:
    def __init__(self, chat, model, key, context, workspace=None, record=None, local=True, provider=LOCAL_PROVIDER,
                 vision=False, media=(), *, engine_generation=None, setup=None, client_handlers=None, relay=None, chat_id=None):
        self.chat = chat
        self.model = model
        self.context = context
        self.engine_key = key
        self.local = local
        self.provider = LOCAL_PROVIDER if local else provider
        self.effort = record.get("effort") if record else None
        self.engine_generation = engine_generation
        self.launch_setup = setup
        self.vision = vision
        self.transport_images = False
        self.relay = relay or Relay(engine_generation, key, {
            model: {"context": context, "media": tuple(dict.fromkeys((*media, *(("image",) if vision else ()))))}
        } if local else {})
        self.engine_unavailable = bool(relay and local and model not in relay.models)
        self.model_blocked = False
        self.model_switching = False
        self.relay_enabled = local
        self.verify_initial_model = relay is not None
        self.has_legacy_alias = bool(record and record.get("local", True) and record.get("provider") == "openai")
        self.accepts_images = False
        self.accepts_text_files = False
        self.media = tuple(kind for kind in ("video", "audio") if local and kind in media)
        self.pending_images = ()
        self.pending_media = ()
        # This token grants inference on one model through the loopback relay. Goose's tool
        # processes inherit its environment, so the Radiance administrative key stays here.
        self.token = secrets.token_urlsafe(32)
        self.id = record["id"] if record else chat_id or secrets.token_hex(16)
        self.existing = record is not None
        self.recipe_source = None
        self.recipe_instructions = ""
        self.title = record["title"] if record else None
        self.root = chat.root / self.id
        self.selected_workspace = workspace
        self.workspace_id = record.get("workspace_id") if record else None
        if workspace is None and self.workspace_id is None:
            self.workspace_id = self.id
        self.workspace = workspace or chat.root / self.workspace_id / "workspace"
        self.media_folder = self.root / "attachments"
        self.legacy_media_folder = self.root / "acp" / "attachments"
        self.locator = Locator.read(record.get("locator")) if record else None
        self.store_id = self.locator.store_id if self.locator else self.id
        self.generation = record.get("generation", 0) if record else 0
        self.session_id = None
        self.retired_id = None
        self.acp = None
        self.opening = threading.Event()
        self.opening.set()
        self.conversation_done = threading.Event()
        self.conversation_done.set()
        self.closed = threading.Event()
        self.lease = None
        self.setup_connection = None
        self.staging = {}
        self.setup_scope = object()
        self.state = "starting"
        self.error = ""
        self.failure = ""
        self.messages = deepcopy(record["messages"]) if record else []
        if record and not self.locator:
            for row in self.messages:
                row.update(display_only=True, context_retired=True)
        self.events = list(record.get("events", [])) if record else []
        saved_private_tools = record.get("private_form_tools", []) if record else []
        self.private_form_tools = {key for item in items(saved_private_tools, 4096) if (key := message_id(item))}
        self.private_form_results = saved_private_tools is True
        self.media_refs = {
            item["ref"]: item for message in self.messages for item in message.get("attachments", [])
            if isinstance(item, dict) and item.get("kind") in ("video", "audio")
            and isinstance(item.get("ref"), str) and re.fullmatch(r"[0-9a-f]{32}", item["ref"])
        }
        self.resume_id = self.locator.session_id if self.locator else None
        self.projection = self.new_projection()
        self.context_view = ChatContext()
        self.live_extensions = {}
        self.extension_failures = set()
        self.extension_error = ""
        self.extension_revision = 0
        self.extension_tools = []
        self.tool_permission_error = {}
        self.provider_registry = ""
        self.projection.rows = {row["anchor"]["message_id"]: row for row in record.get("native_rows", [])
                                if message_id(obj(obj(row).get("anchor")).get("message_id"))} if record else {}
        self.tools = self.projection.tools
        self.operating = False
        self.client_handlers = dict(client_handlers or {})
        self.permissions = {}
        self.elicitation = Elicitation(self)
        self.connections = set()
        self.busy = False
        self.cancelling = False
        self.stop_reason = ""
        self.context_reset = bool(record and not self.resume_id)
        self.reply = None
        self.user_message = None
        self.turn = None
        self.metrics = None
        self.edit_draft = record.get("edit_draft") if record else None
        self.replacement = None

    def adopt_conversation(self, record):
        self.generation = record["generation"]
        self.locator = Locator.read(record.get("locator"))
        self.resume_id = self.locator.session_id if self.locator else None
        self.messages = deepcopy(record["messages"])
        self.events = list(record.get("events", []))
        self.edit_draft = record.get("edit_draft")
        self.media_refs = {item["ref"]: item for row in self.messages for item in row.get("attachments", [])
                           if item.get("kind") in ("audio", "video") and
                           re.fullmatch(r"[0-9a-f]{32}", item.get("ref") or "")}

    def cleaned(self, value, limit=None):
        for secret in (self.engine_key, self.token):
            if secret:
                value = value.replace(secret, "[redacted]")
        return value[:limit]

    def new_projection(self):
        return Projection(self.cleaned, lambda text: any(secret and secret in text
                                                          for secret in (self.engine_key, self.token)),
                          private_tools=self.private_form_tools, private_results=self.private_form_results)

    def event(self, kind, data):
        if self.chat.history:
            clean = json.loads(self.cleaned(json.dumps(data, ensure_ascii=False)))
            self.events.append({"time": time.time_ns() // 1_000_000, "kind": kind, "data": clean})

    def archive(self, interrupted=False, pending=False, commit=True):
        if not self.chat.history or (not self.messages and not self.existing and not self.title):
            return
        if interrupted and self.user_message:
            self.user_message.update(status="interrupted", display_only=True)
            self.event("turn_interrupted", {"message": self.user_message["id"]})
        try:
            if self.session_id and not self.locator:
                self.locator = Locator(self.store_id, self.session_id)
            self.chat.history.save(
                self.id, self.model, str(self.selected_workspace) if self.selected_workspace else None,
                self.locator, self.messages, expected_generation=self.generation, commit=commit and not pending,
                touch_time=commit, events=self.events[-512:], working_folder=str(self.workspace), workspace_id=self.workspace_id,
                provider=self.provider, local=self.local, effort=self.effort, needs_provider=False,
                title=self.title if not self.existing and self.generation == 0 else None,
                private_form_tools=True if self.private_form_results else sorted(self.private_form_tools),
                native_rows=list(self.projection.rows.values()), edit_draft=self.edit_draft)
            self.generation += int(commit and not pending)
            if self.title is None:
                self.title = self.chat.history.default_title(self.messages)
            self.chat.expire()
        except (OSError, ValueError, sqlite3.Error) as error:
            self.error = f"Could not save local chat history: {error}"
            print(self.error, file=sys.stderr)

    def attachment_types(self):
        types = list(self.media)
        if self.accepts_images:
            types.append("image")
        if self.accepts_text_files:
            types.append("text")
        return types

    def snapshot(self, revision):
        # Materialize the snapshot under the chat lock. ACP can update it as soon as it returns.
        return {"revision": revision, "session": self.id, "state": self.state,
                "model": self.model, "error": self.error, "busy": self.busy,
                "cancelling": self.cancelling, "stop_reason": self.stop_reason,
                "cancel_resets_context": bool(self.busy and not self.replacement and not self.engine_unavailable),
                "workspace": str(self.workspace),
                "selected_workspace": str(self.selected_workspace) if self.selected_workspace else "",
                "context_reset": self.context_reset,
                "older_messages": max(0, len(self.messages) - 60),
                "provider": self.provider, "local": self.local, "effort": self.effort, "title": self.title,
                "generation": self.generation, "failure": self.failure, "operating": self.operating,
                "extension_revision": self.extension_revision, "extension_error": self.extension_error,
                "composer": self.chat.composer.snapshot(self),
                "engine_unavailable": self.engine_unavailable, "model_blocked": self.model_blocked,
                "recipe_source": self.recipe_source if self.recipe_source in self.chat.parked else None,
                "recipe_instructions": self.recipe_instructions,
                "elicitation": deepcopy(self.elicitation.snapshot()),
                "editable_context": bool(self.locator and self.session_id),
                "edit_draft": deepcopy(self.edit_draft),
                "projection": deepcopy(self.projection.snapshot()),
                "context": deepcopy(self.context_view.snapshot(self)),
                "accepts_images": self.accepts_images, "attachment_types": self.attachment_types(),
                "messages": deepcopy(self.messages[-60:]),
                "tools": deepcopy(self.visible_tools())}

    def visible_tools(self):
        pending = {record["card"]["tool"] for record in self.elicitation.pending.values()}
        recent = set(list(self.tools)[-120:])
        return [tool for key, tool in self.tools.items() if key in recent or key in pending or "permission" in tool]

    def environment(self, root):
        env = self.chat.settings.environment(root)
        path = str(self.chat.settings.config)
        env["GOOSE_ADDITIONAL_CONFIG_FILES"] = f'"{path}"' if os.name == "nt" and ";" in path else path
        env[RELAY_KEY] = self.token if self.relay_enabled else UNBOUND_RELAY_KEY
        return env

    def open_after(self, *predecessors):
        for predecessor in predecessors:
            if predecessor:
                predecessor.wait()
        self.open()

    def opening_active(self):
        return self.chat.current is self or self.chat.recipe_opening is self

    def open(self, *, require_resume=False):
        acp = None
        try:
            with self.chat.lock:
                if not self.opening_active():
                    return
                if require_resume and not self.resume_id:
                    raise GooseError("Goose cannot reopen this conversation without its native session ID.")
            if self.lease is None:
                owners = {"chat_id": self.id, "store_id": self.store_id, "workspace_id": self.workspace_id}
                try:
                    self.acquire_store(owners)
                except StoreBusy:
                    if not self.existing:
                        raise
                    # Retired locators are cleaned by a detached client that can
                    # still hold this chat's store while History is reopened.
                    self.chat.cleanup_idle.wait(STORE_CLEANUP_WAIT)
                    with self.chat.lock:
                        if self.chat.current is not self:
                            return
                    try:
                        self.acquire_store(owners)
                    except StoreBusy as error:
                        raise StoreBusy("Goose is still closing this chat. Try reopening it from History.") from error
                if self.existing and self.chat.history:
                    current, _ = self.chat.history.read(self.id, keep=self.id)
                    if (not current or current["generation"] != self.generation
                            or Locator.read(current.get("locator")) != self.locator):
                        raise GooseError("This saved chat changed. Open it again from History.")
                    if self.locator:
                        recovered = self.chat.conversation.recover(current, self.locator)
                        if recovered is not current:
                            self.adopt_conversation(recovered)
            self.root = self.chat.stores.chat_root(self.id)
            self.root.mkdir(parents=True, exist_ok=True)
            self.media_folder = self.chat.stores.chat_root(self.id, "attachments")
            if self.selected_workspace is None:
                self.workspace = self.chat.stores.chat_root(self.workspace_id, "workspace")
                self.workspace.mkdir(parents=True, exist_ok=True)
            elif not self.workspace.is_dir():
                raise GooseError("The working folder no longer exists. Choose another folder and start a new chat.")
            private = self.chat.stores.store(self.store_id)
            self.chat.settings.prepare()
            config = safe_config(private)
            # Use Goose's native per-session provider shape. Keeping this value
            # stable also avoids changing the provider while reviewing history.
            model_config = {"active_provider": self.provider, "providers": {
                self.provider: {"enabled": True, "configured": True, "model": self.model}}}
            atomic_bytes(config / "config.yaml", json.dumps(model_config).encode())
            write_relay(config, self.chat.provider_url, self.relay,
                        self.model if self.local else "unbound", local=self.local, legacy=self.has_legacy_alias)
            env = self.environment(private)
            self.provider_registry = self.chat.settings.custom_providers.prepare_store(config)
            permissions = self.chat.settings.config.parent / "permission.yaml"
            if permissions.is_file():
                atomic_bytes(config / "permission.yaml", permissions.read_bytes())
            hints = self.chat.settings.hints_path(None)
            if self.selected_workspace is None and hints.is_file():
                atomic_bytes(self.workspace / ".goosehints", hints.read_bytes())
            acp = Acp(self.chat.command, self.workspace, env, self.receive)
            with self.chat.lock:
                self.setup_connection = acp
                self.staging = {}
            hello = initialize(acp, recipe_parameters=PREFIX + "session/recipe/request-params" in self.client_handlers,
                               form_elicitation=True)
            capabilities = obj(obj(hello.get("agentCapabilities")).get("promptCapabilities"))
            params = {"cwd": str(self.workspace), "mcpServers": []}
            if self.resume_id:
                params["sessionId"] = self.resume_id
            method = "session/load" if self.resume_id else "session/new"
            launch = self.launch_setup if not self.resume_id else None
            run_setup = getattr(launch, "request", None)
            if launch and not callable(run_setup):
                method, extra = launch
                params.update(extra)
            try:
                if callable(run_setup):
                    result = run_setup(self, acp, hello, params)
                else:
                    result = acp.request(method, params, 25, setup=None if self.resume_id else self.setup_scope)
            except AcpRemoteError as error:
                if not error.missing_session or require_resume or self.edit_draft:
                    raise
                with self.chat.lock:
                    self.staging.clear()
                    self.resume_id = None
                    self.context_reset = True
                    for row in self.messages:
                        row.update(display_only=True, context_retired=True)
                params.pop("sessionId")
                result = acp.request("session/new", params, 25, setup=self.setup_scope)
            safe_config(private)
            session_id = self.resume_id or message_id(result.get("sessionId"))
            if not session_id:
                raise GooseError("Goose did not return an ACP session ID.")
            options = result.get("configOptions")
            expected = self.selection()
            verified = not self.launch_setup and bool(
                self.verify_initial_model or applied(options) or require_resume or self.has_legacy_alias)
            if verified:
                options = configure(acp, session_id, options, expected)
                result["configOptions"] = options
            live_extensions, extension_failures, extension_error = self.chat.settings.extensions.initial(
                acp, session_id, result)
            if callable(validate := getattr(self.launch_setup, "validate", None)):
                validate(self, result, live_extensions, extension_failures, extension_error)
            with self.chat.lock:
                if self.opening_active() and not acp.closed:
                    acp.cancel_scope(self.setup_scope)
                    self.acp = acp
                    self.session_id = session_id
                    self.locator = Locator(self.store_id, session_id)
                    self.live_extensions = live_extensions
                    self.extension_failures = extension_failures
                    self.extension_error = extension_error
                    self.tool_permission_error.clear()
                    self.extension_revision += 1
                    projection = self.staging.pop(session_id, None) or self.new_projection()
                    projection.setup(result)
                    if verified:
                        projection.options(options)
                    if chosen := applied(options):
                        self.effort = chosen.effort
                    hidden = compacted_control_rows(self.events)
                    self.messages = reconcile(self.messages, [row for row in projection.messages
                                                              if native_key(row) not in hidden])
                    self.projection = projection
                    self.tools = projection.tools
                    self.transport_images = capabilities.get("image") is True
                    self.accepts_images = self.vision and self.transport_images
                    self.accepts_text_files = capabilities.get("embeddedContext") is True
                    self.state = "ready"
                    self.failure = ""
                    if self.chat.current is self and not self.operating:
                        self.archive(commit=False)
                    self.chat.touch()
                    return
                if self.opening_active():
                    raise AcpDisconnected("Goose ACP exited during setup. Reopen this chat.")
        except (OSError, ValueError, AttributeError) as error:
            with self.chat.lock:
                if self.opening_active():
                    self.state = "failed"
                    self.failure = "disconnected" if isinstance(error, (AcpDisconnected, AcpTimeout)) else "setup"
                    setup_error = getattr(self.launch_setup, "error", None)
                    self.error = setup_error(error) if callable(setup_error) else self.cleaned(str(error), 500)
                    if self.chat.current is self:
                        self.chat.touch()
        finally:
            if acp and self.acp is not acp:
                acp.close()
            with self.chat.lock:
                self.setup_connection = None
                self.staging.clear()
                if self.acp is None:
                    self.release()
            self.opening.set()

    def refresh_extensions(self, key, *, adding):
        extensions = self.chat.settings.extensions
        params = {"sessionId": self.session_id}
        try:
            live = extensions.session_entries(self.acp, self.session_id)
        except GooseError:
            with self.chat.lock:
                self.extension_error = "Goose could not verify this extension change. Open Extensions to refresh."
            raise
        tools = commands = None
        try:
            tools = extensions.request(self.acp, "tools/list", params).get("tools")
            commands = extensions.request(self.acp, "slash-commands/list", params).get("availableCommands")
        except GooseError:
            pass
        verified = (key in live) == adding
        with self.chat.lock:
            self.live_extensions = live
            self.extension_revision += 1
            if verified:
                self.extension_failures.discard(key)
            self.extension_tools = [self.cleaned(item["name"], 256) for item in tools[:512]
                                    if isinstance(item, dict) and isinstance(item.get("name"), str)
                                    ] if isinstance(tools, list) else []
            if isinstance(commands, list):
                self.projection.apply("session/update", {
                    "sessionUpdate": "available_commands_update", "availableCommands": commands})
            self.extension_error = "" if isinstance(tools, list) and isinstance(commands, list) else (
                "Extension state was verified. Goose could not refresh the tools or commands.")
        if not verified:
            raise GooseError("Goose did not confirm the requested extension change.")

    def refresh_provider_registry(self, *, force=False):
        """Call within GooseChat.idle before switching to a changed custom provider."""
        config = safe_config(self.chat.stores.store(self.store_id))
        revision = self.chat.settings.custom_providers.prepare_store(config)
        if not force and revision == self.provider_registry:
            return
        with self.chat.lock:
            if (self.chat.current is not self or not self.operating or self.state != "ready"
                    or not self.acp or not self.session_id):
                raise GooseError("Wait for this conversation to be ready before refreshing providers.")
            previous = self.acp
            self.acp = None
            self.resume_id = self.session_id
            self.state = "starting"
            self.opening.clear()
            self.chat.touch()
        try:
            previous.close(self.session_id)
            self.open(require_resume=True)
        finally:
            self.opening.set()
        if self.state != "ready":
            raise GooseError("Goose could not reopen the same conversation after a provider change.")

    def acquire_store(self, owners):
        lease = self.chat.stores.bind(**owners)
        lease.__enter__()
        self.lease = lease

    def release(self):
        if self.lease:
            self.lease.__exit__(None, None, None)
            self.lease = None
            self.chat.expire()

    def close(self):
        try:
            self.conversation_done.wait()
            self.opening.wait()
            if self.acp:
                self.acp.close(self.session_id or self.retired_id)
        finally:
            with self.chat.lock:
                self.release()
            self.closed.set()

    def prompt(self, text, files=(), *, file_refs=(), conversation_edit=False):
        if self.state != "ready" or self.busy or (self.operating and not conversation_edit):
            raise GooseError("Wait for Goose to be ready or for the current turn to finish.")
        if self.engine_unavailable or self.model_blocked:
            raise GooseError("Choose and apply a ready model before sending another message.")
        if self.tool_permission_error:
            raise GooseError(next(iter(self.tool_permission_error.values())))
        if self.edit_draft and not conversation_edit:
            raise GooseError("Retry or discard the replacement draft before sending another prompt.")
        self.error = self.stop_reason = ""
        self.context_reset = False
        self.reply = None
        self.metrics = None
        self.projection.last_message = None
        self.projection.last_visible = None
        self.context_view.auto_completed = False
        self.projection.info["activeRunId"] = None
        self.user_message = {"id": secrets.token_hex(8), "role": "user", "text": self.cleaned(text, 64_000),
                             "time": time.time_ns() // 1_000_000, "model_selection": self.selection().json()}
        if file_refs:
            self.user_message["file_refs"] = [self.cleaned(path) for path in file_refs]
        # Images and text resources live in the native Goose conversation.
        # Video and audio use a reference to private data with the same retention.
        content = [{"type": "text", "text": self.user_message["text"]}] if text else []
        images, other, references = [], [], {}
        try:
            for file in files:
                kind = file["kind"]
                label = {"name": self.cleaned(file["name"]), "mimeType": file["mimeType"]}
                if kind in ("audio", "video"):
                    ref = secrets.token_hex(16)
                    label.update(kind=kind, ref=ref, size=len(file["data"]),
                                 sha256=hashlib.sha256(file["data"]).hexdigest())
                    content.append(save_media(self.media_folder, file, ref))
                    references[ref] = label
                else:
                    content.append(acp_attachment({**file, "name": label["name"]}))
                if kind == "image":
                    images.append(label)
                else:
                    other.append({**label, "kind": kind})
        except OSError:
            for ref in references:
                (self.media_folder / ref).unlink(missing_ok=True)
            raise
        if images:
            self.user_message["images"] = images
        if other:
            self.user_message["attachments"] = other
        self.media_refs.update(references)
        self.user_message["display_only"] = True
        self.messages.append(self.user_message)
        self.archive(pending=True)
        if self.error:
            raise GooseError(self.error)
        try:
            pending = self.acp.begin("session/prompt", {
                "sessionId": self.session_id, "prompt": content,
            })
        except GooseError:
            self.archive(interrupted=True)
            raise
        self.pending_images = tuple(image_digest(data_url(file["mimeType"], file["data"]))
                                    for file in files if self.local and file["kind"] == "image")
        self.pending_media = tuple(references)
        self.busy = True
        self.turn = threading.Event()
        self.chat.touch()
        self.chat.worker(self.run_prompt, pending)

    def check_images(self, messages):
        if self.pending_images:
            # Reject the turn before inference if Goose drops the current
            # prompt's images. Prior turns' images do not satisfy this check.
            latest = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), {})
            if tuple(map(image_digest, media_urls(latest))) != self.pending_images:
                raise GooseError(GOOSE_IMAGE_ERROR)
            self.pending_images = ()

    def forward_attachments(self, messages):
        self.check_images(messages)
        if self.media_refs:
            latest = restore_media(messages, self.media_folder, self.media_refs, self.media,
                                   legacy=self.legacy_media_folder)
            if self.pending_media and latest != self.pending_media:
                raise GooseError(GOOSE_MEDIA_ERROR)
            self.pending_media = ()

    def inference_active(self):
        return (self.busy or self.context_view.manual is not None) and not self.cancelling

    def record_metrics(self, metrics):
        with self.chat.lock:
            if self.chat.current is self and self.busy:
                self.metrics = {**metrics, "context": self.context}
                if self.reply:
                    self.reply["metrics"] = self.metrics
                    self.chat.touch()

    def run_prompt(self, pending):
        reason, error = "", ""
        disconnected = False
        acp = self.acp
        try:
            result = acp.reply("session/prompt", *pending, 1800)
            reason = result.get("stopReason", "")
        except GooseError as exc:
            if isinstance(exc, AcpRemoteError) and self.elicitation.answered_turn is self.turn:
                error = "Goose reported an error after receiving a tool form answer."
            else:
                error = self.cleaned(str(exc), 500)
            disconnected = isinstance(exc, (AcpDisconnected, AcpTimeout))
        finally:
            with self.chat.lock:
                self.turn.set()
                if self.chat.current is self:
                    self.finish_turn(acp, reason, error, disconnected)

    def finish_turn(self, acp, reason, error, disconnected):
        self.finish_permissions()
        self.elicitation.cancel()
        self.disconnect_engine()
        if not error:
            if self.pending_images:
                error = GOOSE_IMAGE_ERROR
            elif self.pending_media:
                error = GOOSE_MEDIA_ERROR
        self.pending_images = self.pending_media = ()
        if self.cancelling:
            reason, error = "cancelled", ""
        if self.reply and self.metrics and not error and reason != "cancelled":
            self.reply["metrics"] = self.metrics
        self.busy = self.cancelling = False
        self.stop_reason = reason
        replacement, self.replacement = self.replacement, None
        if replacement and (error or reason in ("cancelled", "refusal")):
            self.chat.composer.turn_finished(self, normal=False)
            self.chat.conversation.failed(self, error)
            return
        if replacement:
            self.edit_draft = None
        if disconnected and reason != "cancelled":
            self.state = "failed"
            self.failure = "disconnected"
            self.error = error
            if self.user_message:
                self.user_message.update(status="interrupted", display_only=True)
            if self.reply:
                self.reply.update(partial=True, display_only=True)
            self.token = secrets.token_urlsafe(32)
            self.chat.worker(acp.close, self.session_id)
        elif self.engine_unavailable:
            if self.user_message:
                self.user_message.update(status="interrupted", display_only=True)
            if self.reply:
                self.reply.update(partial=True, display_only=True)
        elif error or reason in ("cancelled", "refusal"):
            # A terminal provider failure or explicit Stop retires the
            # partial native context, preserving the display transcript.
            if error:
                self.error = error
                if self.reply:
                    self.event("provider_error", {"message": self.reply["id"]})
                    self.messages.remove(self.reply)
                    self.reply = None
            self.retire_context()
            self.opening.clear()
            self.state = "starting"
            self.chat.worker(self.reopen, acp)
        elif self.user_message:
            self.user_message.pop("display_only", None)
        self.event("turn_complete", {"reason": reason, "failed": bool(error)})
        self.archive()
        if replacement and not self.error:
            self.chat.conversation.complete(replacement)
        self.chat.composer.turn_finished(self, normal=not error and reason == "end_turn")
        self.chat.touch()

    def retire_context(self):
        self.retired_id = self.session_id
        self.session_id = self.resume_id = None
        self.locator = None
        self.token = secrets.token_urlsafe(32)
        if self.user_message:
            self.user_message["status"] = "cancelled" if self.stop_reason == "cancelled" else "failed"
        if self.reply:
            self.reply["partial"] = True
        for row in self.messages:
            row.update(display_only=True, context_retired=True)
        self.projection.rows.clear()
        self.context_reset = True

    def reopen(self, acp):
        with self.chat.lock:
            self.acp = None
        try:
            acp.close(self.retired_id)
        finally:
            self.open()

    def cancel(self):
        if not self.busy or self.cancelling:
            return
        self.cancelling = True
        self.chat.composer.pause(self, "The reply was cancelled. Review the queue before sending.")
        self.chat.touch()
        self.elicitation.cancel()
        try:
            self.acp.send({"method": "session/cancel", "params": {"sessionId": self.session_id}})
            self.acp.cancel_scope(self.session_id)
        except GooseError:
            pass
        self.finish_permissions()
        self.disconnect_engine()
        self.chat.worker(self.await_cancel, self.turn, self.acp)

    def await_cancel(self, turn, acp):
        if not turn.wait(12):
            with self.chat.lock:
                if self.chat.current is self and self.turn is turn and self.cancelling:
                    self.error = "Goose did not complete cancellation. Reconnecting with fresh context."
                    acp.cancel_scope(self.session_id, calls=True)
                    self.chat.touch()

    def disconnect_engine(self):
        for disconnect in tuple(self.connections):
            disconnect()

    def finish_permissions(self):
        for request in tuple(self.permissions):
            self.finish_permission(request, None, "Cancelled")

    def decide(self, request, option):
        if not isinstance(request, str) or not isinstance(option, str) or request not in self.permissions:
            raise GooseError("This tool request is no longer pending.")
        _, _, _, choices = self.permissions[request]
        if option not in choices:
            raise GooseError("Choose Allow once or Deny for this tool request.")
        self.finish_permission(request, option, choices[option])

    def finish_permission(self, request, option, label):
        acp, callback, tool_id, _ = self.permissions.pop(request)
        outcome = {"outcome": "cancelled"} if option is None else {"outcome": "selected", "optionId": option}
        try:
            answered = acp.answer(callback, {"result": {"outcome": outcome}})
            if not answered:
                label = "Cancelled"
        except GooseError as exc:
            self.error = str(exc)
            label = "Cancelled"
        tool = self.tools[tool_id]
        tool.pop("permission", None)
        tool["decision"] = label
        self.event("permission_decision", {"toolCallId": tool_id, "decision": label})
        self.chat.touch()

    def receive(self, acp, message):
        with self.chat.lock:
            if not self.opening_active() and self.chat.parked.get(self.id) is not self:
                return
            active = acp is self.acp
            staging = acp is self.setup_connection
            if not active and not staging:
                return
            if message is None:
                if active:
                    self.finish_permissions()
                    self.elicitation.cancel()
                    self.state = "failed"
                    self.failure = "disconnected"
                    self.error = self.error or "Goose ACP disconnected. Reopen this chat to reconnect."
                    self.chat.composer.pause(self, "Goose disconnected. Reopen the chat and review the queue.")
                    self.chat.touch()
                return
            method, params = message["method"], obj(message.get("params"))
            session_id = message_id(params.get("sessionId"))
            if "id" in message:
                self.client_request(acp, method, message["id"], params, session_id, active, staging)
                return
            if method not in UPDATE_METHODS or session_id is None:
                return
            update = obj(params.get("update"))
            if active and self.chat.current is self and self.state == "ready" and session_id == self.session_id:
                self.update(method, update)
            elif staging and (not self.resume_id or session_id == self.resume_id):
                if session_id not in self.staging and len(self.staging) < 4:
                    self.staging[session_id] = self.new_projection()
                if session_id in self.staging:
                    self.staging[session_id].apply(method, update)

    def client_request(self, acp, method, wire_id, params, session_id, active, staging):
        cancel = {"error": {"code": -32601, "message": "Client method unavailable"}}
        if method == FORM_METHOD:
            self.elicitation.receive(acp, wire_id, params, active and self.chat.current is self and session_id == self.session_id)
            return
        if method == "session/request_permission":
            cancel = {"result": {"outcome": {"outcome": "cancelled"}}}
            callback = acp.register_callback(wire_id, session_id, cancel, 1800)
            if callback:
                self.permission(acp, callback, params)
            return
        handler = self.client_handlers.get(method) if method == PREFIX + "session/recipe/request-params" else None
        scoped = active and self.chat.current is self and session_id == self.session_id
        setup = staging and self.launch_setup and not self.resume_id
        if handler and (scoped or setup):
            cancel = {"result": {"action": "cancel"}}
        callback = acp.register_callback(wire_id, self.setup_scope if setup else session_id, cancel, 120)
        if callback:
            if handler and (scoped or setup):
                self.chat.worker(handler, acp, callback, params)
            else:
                acp.answer(callback, cancel)

    def permission(self, acp, callback, params):
        if (self.acp is acp and self.busy and not self.cancelling and callback.scope == self.session_id):
            tool = self.projection.tool_update(obj(params.get("toolCall")), self.user_message)
            choices = {}
            for choice in map(obj, items(params.get("options"), 32)):
                option, kind = message_id(choice.get("optionId")), choice.get("kind")
                if option:
                    if kind == "reject_once":
                        choices[option] = "Deny"
                    elif kind == "allow_once" and tool and tool.get("input") and not tool.get("input_incomplete"):
                        choices[option] = "Allow once"
            if tool and choices and "permission" not in tool:
                request = secrets.token_hex(8)
                self.permissions[request] = (acp, callback, tool["id"], choices)
                tool["permission"] = {"id": request, "workspace": str(self.workspace), "options": [
                    {"id": option, "label": label} for option, label in choices.items()]}
                self.event("permission_request", {"toolCallId": tool["id"]})
                self.chat.touch()
                return
        acp.answer(callback, callback.cancel)

    def update(self, method, update):
        view = self.context_view
        view.sync(self)
        kind = update.get("sessionUpdate")
        if view.manual is not None and kind in ("user_message_chunk", "agent_message_chunk", "agent_thought_chunk"):
            key, _ = self.projection.remember_row(update, "user" if kind == "user_message_chunk" else "goose")
            if key and key not in view.manual["rows"] and len(view.manual["rows"]) < 32:
                view.manual["rows"].append(key)
            content = obj(update.get("content"))
            if kind == "agent_message_chunk" and content.get("type") == "text" and isinstance(content.get("text"), str):
                view.manual["text"] = self.cleaned(view.manual["text"] + content["text"], 1000)
            return
        message = self.projection.apply(method, update, self.user_message if self.busy else None)
        if kind == "status_message":
            view.status(self, self.projection.status[-1])
        if kind == "config_option_update" and not self.operating:
            actual = applied(self.projection.config_options)
            if actual and (actual.provider, actual.model) != (self.provider, self.model):
                self.model_blocked = True
                self.error = "Goose changed the active configuration. Apply a model before sending."
            elif actual and not self.busy and actual.effort != self.effort:
                self.effort = actual.effort
                self.archive(commit=False)
        if message:
            if not any(row is message for row in self.messages):
                self.messages.append(message)
            if self.busy and message["role"] == "goose":
                message["model_selection"] = self.selection().json()
                self.reply = message
            elif message["role"] == "user":
                self.chat.composer.chunk(self, message)
        self.chat.touch()

    def selection(self):
        return Selection(self.provider, self.model, self.effort)

    def install_model(self, selection, relay, media):
        self.model, self.provider, self.effort = selection.model, selection.provider, selection.effort
        self.local = selection.local
        self.relay = relay
        self.engine_generation = relay.generation if selection.local else None
        self.engine_key = relay.key if selection.local else ""
        self.context = relay.capabilities(selection.model).get("context") if selection.local else None
        self.media = tuple(kind for kind in ("video", "audio") if selection.local and kind in media)
        self.vision = "image" in media
        self.accepts_images = self.vision and self.transport_images
        self.engine_unavailable = False

    def invalidate_engine(self):
        if self.local and not self.engine_unavailable:
            self.engine_unavailable = True
            self.cancel()
            self.chat.touch()

    def reopen_model(self, selection, relay, media, *, disable_relay=False):
        with self.chat.lock:
            if self.chat.current is not self:
                raise GooseError("The conversation changed during the model switch.")
            previous, self.acp = self.acp, None
            self.resume_id = self.session_id
            self.state = "starting"
            self.error = ""
            self.stop_reason = ""
            self.opening.clear()
            self.has_legacy_alias = False
            self.token = secrets.token_urlsafe(32)
            self.relay_enabled = selection.local and not disable_relay
            self.install_model(selection, relay, media)
        try:
            if previous:
                previous.close(self.resume_id)
        finally:
            self.open(require_resume=True)
        if self.state != "ready":
            raise GooseError(self.error or "Goose could not reopen the same conversation.")

    def switch_model(self, selected, relay, media, check_binding, refresh=None):
        with self.chat.lock:
            previous = self.selection()
            previous_relay = self.relay
            previous_media = self.attachment_types()
            previous_unavailable = self.engine_unavailable
            had_legacy_alias = self.has_legacy_alias
            if not self.transport_images and "image" in historical_media(self.messages):
                raise GooseError("This Goose connection cannot continue a chat containing images.")
        try:
            outgoing = previous.local and not selected.local
            if outgoing or had_legacy_alias:
                # External provider setup and discovery run in a process that has no live relay credential.
                self.reopen_model(previous, previous_relay, previous_media, disable_relay=outgoing)
            if refresh:
                refresh()
            with self.chat.lock:
                initial_options = deepcopy(self.projection.config_options)
            options = configure(self.acp, self.session_id, initial_options, selected)
            chosen = applied(options)
            check_binding(chosen, relay)
            if chosen.local and (not self.relay_enabled or relay != previous_relay or previous_unavailable):
                self.reopen_model(chosen, relay, media)
                check_binding(chosen, relay)
            else:
                with self.chat.lock:
                    self.projection.options(options)
                    self.install_model(chosen, relay, media)
            with self.chat.lock:
                if self.chat.current is not self:
                    raise GooseError("The conversation changed during the model switch.")
                self.model_blocked = False
                self.error = ""
                self.archive()
                if self.error:
                    raise GooseError(self.error)
        except (OSError, ValueError) as failure:
            try:
                if self.acp and self.state == "ready" and self.selection().local == previous.local:
                    with self.chat.lock:
                        failed_options = deepcopy(self.projection.config_options)
                    restored = configure(self.acp, self.session_id, failed_options, previous, force=True)
                    with self.chat.lock:
                        self.projection.options(restored)
                        self.install_model(applied(restored), previous_relay, previous_media)
                    if previous.local and not self.relay_enabled:
                        self.reopen_model(applied(restored), previous_relay, previous_media)
                else:
                    self.reopen_model(previous, previous_relay, previous_media)
                try:
                    check_binding(previous, previous_relay)
                except GooseError:
                    previous_unavailable = True
                with self.chat.lock:
                    self.engine_unavailable = previous_unavailable
                    self.model_blocked = False
                    self.archive(commit=False)
            except (OSError, ValueError):
                with self.chat.lock:
                    self.model_blocked = True
                    actual = applied(self.projection.config_options)
                    if actual:
                        self.install_model(actual, relay, ())
                    self.error = "Goose could not restore the previous model. Apply a verified model to continue."
            raise GooseError(self.cleaned(str(failure), 300)) from failure
