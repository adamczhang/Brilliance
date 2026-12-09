"""Brilliance's local Goose ACP client and chat session state."""

import json
import os
import queue
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from attachments import (GOOSE_IMAGE_ERROR, GOOSE_MEDIA_ERROR, GooseError, acp_attachment,
                         data_url, image_digest, media_urls, prompt_attachments, restore_media, save_media)
from goose_settings import GooseSettings, private_environment, safe_config
from user_data import atomic_bytes


PROVIDER_ROOT = "/goose/v1"
PROVIDER_COMPLETIONS = PROVIDER_ROOT + "/chat/completions"


class Acp:
    """One Goose process, using ACP v1's newline-delimited JSON-RPC transport."""

    def __init__(self, command, cwd, env, on_message):
        self.process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.lock = threading.Lock()
        self.sequence = 0
        self.pending = {}
        self.closed = False
        self.closing = False
        self.reader = threading.Thread(target=self.read, args=(on_message,), daemon=True)
        self.reader.start()

    def write_locked(self, message):
        if self.closed:
            raise GooseError("Goose ACP disconnected. Start a new chat to reconnect.")
        try:
            self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except OSError as error:
            raise GooseError("Goose ACP disconnected. Start a new chat to reconnect.") from error

    def send(self, message):
        with self.lock:
            self.write_locked(message)

    def request(self, method, params, timeout):
        return self.reply(method, *self.begin(method, params), timeout)

    def begin(self, method, params):
        replies = queue.Queue()
        with self.lock:
            self.sequence += 1
            request = self.sequence
            self.write_locked({"method": method, "params": params, "id": request})
            self.pending[request] = replies
        return request, replies

    def reply(self, method, request, replies, timeout):
        try:
            response = replies.get(timeout=timeout)
        except queue.Empty as error:
            raise GooseError(f"Goose did not answer {method}. Start a new chat to reconnect.") from error
        finally:
            with self.lock:
                self.pending.pop(request, None)
        if response is None:
            raise GooseError("Goose ACP exited or sent invalid protocol data. Use a compatible Goose release.")
        if "error" in response:
            error = response["error"] or {}
            detail = error.get("data")
            reason = detail if isinstance(detail, str) else error.get("message", "Unknown ACP error")
            raise GooseError(f"Goose {method} failed. {reason}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise GooseError(f"Goose returned an invalid {method} response.")
        return result

    def read(self, on_message):
        try:
            while line := self.process.stdout.readline(8 * 1024 * 1024):
                if not line.endswith(b"\n"):
                    break
                message = json.loads(line)
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    break
                if "method" in message:
                    on_message(self, message)
                else:
                    with self.lock:
                        replies = self.pending.get(message.get("id"))
                        if replies:
                            replies.put(message)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        finally:
            with self.lock:
                self.closed = True
                for replies in self.pending.values():
                    replies.put(None)
            on_message(self, None)

    def close(self):
        # Closing stdin asks ACP to shut down. This subprocess is Goose, never Radiance.
        with self.lock:
            if self.closing:
                return
            self.closing = True
            self.closed = True
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()
        self.reader.join()
        self.process.stdout.close()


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
    def __init__(self, command, root, provider_url, history=None):
        self.command = command
        self.root = root
        self.provider_url = provider_url
        self.history = history
        self.settings = GooseSettings(root / "settings", command)
        self.lock = threading.RLock()
        self.revision = 0
        self.current = None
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

    def bind(self, model, key, context, workspace=None, record=None, local=True, provider="openai", vision=False,
             media=()):
        with self.lock:
            if not self.command:
                raise GooseError(self.missing)
            if record and self.current and self.current.id == record["id"]:
                if self.current.state == "failed":
                    raise GooseError("Start a new chat before retrying this saved chat.")
                return
            self.reset()
            session = Session(self, model, key, context, workspace, record, local, provider, vision, media)
            self.current = session
            self.touch()
            self.worker(session.open)

    def expire(self, ids):
        for chat_id in ids:
            try:
                self.history.validate(chat_id)
                private = self.root / chat_id / "acp"
                if private.resolve() == self.root.resolve() / chat_id / "acp":
                    shutil.rmtree(private)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as error:
                print(f"Could not remove private Goose data for {chat_id}: {error}", file=sys.stderr)

    def saved(self, chat_id=None):
        with self.lock:
            keep = self.current.id if self.current else None
            try:
                record, expired = self.history.list(keep) if chat_id is None else self.history.read(chat_id, keep)
            except sqlite3.Error as error:
                raise GooseError(f"Could not read local chat history: {error}") from error
            self.expire(expired)
            if record is None:
                raise GooseError("This saved chat is unavailable. It may have expired or been deleted.")
            return record

    def delete(self, chat_id):
        with self.lock:
            if self.current and self.current.id == chat_id:
                raise GooseError("Start a new chat or stop the model before deleting the open chat.")
            try:
                self.history.delete(chat_id)
            except sqlite3.Error as error:
                raise GooseError(f"Could not delete the saved chat: {error}") from error
            self.expire([chat_id])

    def reset(self):
        with self.lock:
            session = self.current
            if session:
                session.cancel()
                if session.busy:
                    session.archive(interrupted=True)
                self.current = None
                self.touch()
                if session.acp:
                    self.worker(session.acp.close)

    def shutdown(self):
        self.reset()
        with self.lock:
            workers = tuple(self.workers)
        for worker in workers:
            worker.join()

    def provider_session(self, token):
        with self.lock:
            session = self.current
            if session and session.local and token.isascii() and secrets.compare_digest(session.token, token):
                return session
        return None

    def action(self, body, action):
        with self.lock:
            session = self.current
            if not session or session.id != body.get("session"):
                raise GooseError("The Goose session changed. Open a new chat or retry your message.")
            if action == "prompt":
                prompt = body.get("text")
                if not isinstance(prompt, str) or len(prompt) > 64_000:
                    raise GooseError("Keep the message text to 64,000 characters or less.")
                files = prompt_attachments(body.get("attachments", body.get("images", [])), session.attachment_types())
                if not prompt.strip() and not files:
                    raise GooseError("Enter a message or attach a file.")
                session.prompt(prompt.strip(), files)
            elif action == "permission":
                session.decide(body.get("request"), body.get("option"))
            else:
                session.cancel()


class Session:
    def __init__(self, chat, model, key, context, workspace=None, record=None, local=True, provider="openai",
                 vision=False, media=()):
        self.chat = chat
        self.model = model
        self.context = context
        self.engine_key = key
        self.local = local
        self.provider = provider
        self.vision = local and provider == "openai" and vision
        self.accepts_images = False
        self.accepts_text_files = False
        self.media = tuple(kind for kind in ("video", "audio") if local and kind in media)
        self.pending_images = ()
        self.pending_media = ()
        # This token grants inference on one model through the loopback relay. Goose's tool
        # processes inherit its environment, so the Radiance administrative key stays here.
        self.token = secrets.token_urlsafe(32)
        self.id = record["id"] if record else secrets.token_hex(16)
        self.root = chat.root / self.id
        self.selected_workspace = workspace
        self.workspace = workspace or self.root / "workspace"
        self.media_folder = self.root / "acp" / "attachments"
        self.session_id = None
        self.acp = None
        self.state = "starting"
        self.error = ""
        self.messages = record["messages"] if record else []
        self.events = record.get("events", []) if record else []
        self.media_refs = {
            item["ref"]: item for message in self.messages for item in message.get("attachments", [])
            if isinstance(item, dict) and item.get("kind") in ("video", "audio")
            and isinstance(item.get("ref"), str) and re.fullmatch(r"[0-9a-f]{32}", item["ref"])
        }
        self.resume_id = record["acp_session"] if record else None
        self.tools = {}
        self.permissions = {}
        self.connections = set()
        self.busy = False
        self.cancelling = False
        self.stop_reason = ""
        self.context_reset = bool(record and not self.resume_id)
        self.reply = None
        self.user_message = None
        self.turn = None
        self.metrics = None

    def cleaned(self, value, limit=None):
        for secret in (self.engine_key, self.token):
            if secret:
                value = value.replace(secret, "[redacted]")
        return value[:limit]

    def event(self, kind, data):
        if self.chat.history:
            clean = json.loads(self.cleaned(json.dumps(data, ensure_ascii=False)))
            self.events.append({"time": time.time_ns() // 1_000_000, "kind": kind, "data": clean})

    def archive(self, interrupted=False, pending=False):
        if not self.chat.history or not self.messages:
            return
        if interrupted and self.user_message:
            self.user_message["status"] = "interrupted"
            self.event("turn_interrupted", {"message": self.user_message["id"]})
        try:
            self.chat.expire(self.chat.history.save(
                self.id, self.model, str(self.selected_workspace) if self.selected_workspace else None,
                None if interrupted or pending else self.session_id, self.messages, events=self.events,
                working_folder=str(self.workspace), provider=self.provider, local=self.local))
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
                "workspace": str(self.workspace),
                "selected_workspace": str(self.selected_workspace) if self.selected_workspace else "",
                "context_reset": self.context_reset,
                "older_messages": max(0, len(self.messages) - 60),
                "provider": self.provider, "local": self.local,
                "accepts_images": self.accepts_images, "attachment_types": self.attachment_types(),
                "messages": [message.copy() for message in self.messages[-60:]],
                "tools": [tool.copy() for tool in self.tools.values()]}

    def environment(self, root):
        env = private_environment(root)
        path = str(self.chat.settings.config)
        env["GOOSE_ADDITIONAL_CONFIG_FILES"] = f'"{path}"' if os.name == "nt" and ";" in path else path
        if self.local:
            url = urlsplit(self.chat.provider_url)
            if (url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port
                    or url.netloc != f"127.0.0.1:{url.port}" or url.path or url.query or url.fragment):
                raise GooseError("The Sandbox inference relay must be on the verified local address.")
            env.update(OPENAI_BASE_URL=self.chat.provider_url, OPENAI_BASE_PATH=PROVIDER_COMPLETIONS.lstrip("/"),
                       OPENAI_API_KEY=self.token)
        return env

    def open(self):
        acp = None
        try:
            with self.chat.lock:
                if self.chat.current is not self:
                    return
            self.root.mkdir(parents=True, exist_ok=True)
            if self.selected_workspace is None:
                self.workspace.mkdir(exist_ok=True)
            elif not self.workspace.is_dir():
                raise GooseError("The working folder no longer exists. Choose another folder and start a new chat.")
            private = self.root / "acp"
            self.chat.settings.prepare()
            config = safe_config(private)
            # Use Goose's native per-session provider shape. Keeping this value
            # stable also avoids changing the provider while reviewing history.
            model_config = {"active_provider": self.provider, "providers": {
                self.provider: {"enabled": True, "configured": True, "model": self.model}}}
            atomic_bytes(config / "config.yaml", json.dumps(model_config).encode())
            env = self.environment(private)
            declaration = config / "custom_providers" / "openai.json"
            if self.vision:
                # This process-private provider keeps the original ID for ACP
                # resumption and declares the actual Radiance model's capability.
                declaration.parent.mkdir(exist_ok=True)
                atomic_bytes(declaration, json.dumps({
                    "name": "openai", "engine": "openai", "display_name": "Radiance",
                    "base_url": env["OPENAI_BASE_URL"], "base_path": env["OPENAI_BASE_PATH"],
                    "api_key_env": "OPENAI_API_KEY", "dynamic_models": False,
                    "preserves_thinking": True,
                    "models": [{"name": self.model, "context_limit": self.context, "supports_vision": True}],
                }).encode())
            else:
                declaration.unlink(missing_ok=True)
            permissions = self.chat.settings.config.parent / "permission.yaml"
            if permissions.is_file():
                atomic_bytes(config / "permission.yaml", permissions.read_bytes())
            hints = self.chat.settings.hints_path(None)
            if self.selected_workspace is None and hints.is_file():
                atomic_bytes(self.workspace / ".goosehints", hints.read_bytes())
            acp = Acp(self.chat.command, self.workspace, env, self.receive)
            hello = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                               "clientInfo": {"name": "Brilliance Desktop", "version": "1"}}, 15)
            if hello.get("protocolVersion") != 1:
                raise GooseError("Goose does not support ACP v1. Install a compatible release.")
            capabilities = (hello.get("agentCapabilities") or {}).get("promptCapabilities") or {}
            params = {"cwd": str(self.workspace), "mcpServers": []}
            if self.resume_id:
                params["sessionId"] = self.resume_id
            result = acp.request("session/load" if self.resume_id else "session/new", params, 25)
            safe_config(private)
            session_id = self.resume_id or result.get("sessionId")
            if not isinstance(session_id, str) or not session_id:
                raise GooseError("Goose did not return an ACP session ID.")
            with self.chat.lock:
                if self.chat.current is self and not acp.closed:
                    self.acp = acp
                    self.session_id = session_id
                    self.accepts_images = self.vision and capabilities.get("image") is True
                    self.accepts_text_files = capabilities.get("embeddedContext") is True
                    self.state = "ready"
                    self.chat.touch()
                    return
                if self.chat.current is self:
                    raise GooseError("Goose ACP exited during setup. Check the installed release.")
        except (OSError, ValueError, AttributeError) as error:
            with self.chat.lock:
                if self.chat.current is self:
                    self.state = "failed"
                    self.error = self.cleaned(str(error), 500)
                    self.chat.touch()
        if acp:
            acp.close()

    def prompt(self, text, files=()):
        if self.state != "ready" or self.busy:
            raise GooseError("Wait for Goose to be ready or for the current turn to finish.")
        self.error = self.stop_reason = ""
        self.context_reset = False
        self.reply = None
        self.metrics = None
        self.tools = dict(list(self.tools.items())[-30:])
        self.user_message = {"id": secrets.token_hex(8), "role": "user", "text": self.cleaned(text, 64_000),
                             "time": time.time_ns() // 1_000_000}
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
                    label.update(kind=kind, ref=ref)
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
                                    for file in files if file["kind"] == "image")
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
            latest = restore_media(messages, self.media_folder, self.media_refs, self.media)
            if self.pending_media and latest != self.pending_media:
                raise GooseError(GOOSE_MEDIA_ERROR)
            self.pending_media = ()

    def record_metrics(self, metrics):
        with self.chat.lock:
            if self.chat.current is self and self.busy:
                self.metrics = {**metrics, "context": self.context}
                if self.reply:
                    self.reply["metrics"] = self.metrics
                    self.chat.touch()

    def run_prompt(self, pending):
        reason, error = "", ""
        acp = self.acp
        try:
            result = acp.reply("session/prompt", *pending, 1800)
            reason = result.get("stopReason", "")
        except GooseError as exc:
            error = self.cleaned(str(exc), 500)
        finally:
            with self.chat.lock:
                self.turn.set()
                if self.chat.current is self:
                    self.finish_permissions()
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
                    if error:
                        self.error = error
                        # Goose can emit its provider error as an assistant update and then
                        # report the same failure in the ACP result. Show the structured error.
                        if self.reply:
                            self.event("provider_error", {"text": self.reply["text"], "message": self.reply["id"]})
                            self.messages.remove(self.reply)
                            self.reply = None
                    if error or reason in ("cancelled", "refusal"):
                        # ACP v1 has no rollback for a partial turn. Retire its context while
                        # leaving the visible transcript and workspace in the dashboard chat.
                        self.acp, self.session_id = None, None
                        self.resume_id = None
                        self.token = secrets.token_urlsafe(32)
                        if self.user_message:
                            self.user_message["status"] = "cancelled" if reason == "cancelled" else "failed"
                        if self.reply:
                            self.reply["partial"] = True
                        self.state = "starting"
                        self.context_reset = True
                        self.chat.worker(self.reopen, acp)
                    self.event("turn_complete", {"reason": reason, "error": error})
                    self.archive()
                    self.chat.touch()

    def reopen(self, acp):
        acp.close()
        self.open()

    def cancel(self):
        if not self.busy or self.cancelling:
            return
        self.cancelling = True
        self.chat.touch()
        try:
            self.acp.send({"method": "session/cancel", "params": {"sessionId": self.session_id}})
        except GooseError:
            pass
        self.finish_permissions()
        self.disconnect_engine()
        self.chat.worker(self.await_cancel, self.turn)

    def await_cancel(self, turn):
        if not turn.wait(12):
            with self.chat.lock:
                if self.chat.current is self and self.turn is turn and self.cancelling:
                    self.state = "failed"
                    self.error = "Goose did not complete cancellation. Start a new chat to reconnect."
                    self.chat.touch()
                    self.chat.worker(self.acp.close)

    def disconnect_engine(self):
        for disconnect in tuple(self.connections):
            disconnect()

    def finish_permissions(self):
        for request in tuple(self.permissions):
            self.finish_permission(request, None, "Cancelled")

    def decide(self, request, option):
        if not isinstance(request, str) or not isinstance(option, str) or request not in self.permissions:
            raise GooseError("This tool request is no longer pending.")
        _, _, choices = self.permissions[request]
        if option not in choices:
            raise GooseError("Choose Allow once or Deny for this tool request.")
        self.finish_permission(request, option, choices[option])

    def finish_permission(self, request, option, label):
        wire_id, tool_id, _ = self.permissions.pop(request)
        outcome = {"outcome": "cancelled"} if option is None else {"outcome": "selected", "optionId": option}
        try:
            self.acp.send({"id": wire_id, "result": {"outcome": outcome}})
        except GooseError as exc:
            self.error = str(exc)
        tool = self.tools[tool_id]
        tool.pop("permission", None)
        tool["decision"] = label
        self.event("permission_decision", {"toolCallId": tool_id, "decision": label})
        self.chat.touch()

    def receive(self, acp, message):
        with self.chat.lock:
            if message is None:
                if self.chat.current is self and self.acp is acp:
                    self.state = "failed"
                    self.error = self.error or "Goose ACP disconnected. Start a new chat to reconnect."
                    self.chat.touch()
                return
            method, params = message["method"], message.get("params") or {}
            if "id" in message:
                if method == "session/request_permission":
                    self.permission(acp, message["id"], params)
                else:
                    # The browser exposes no ACP filesystem, terminal or other client services.
                    acp.send({"id": message["id"], "error": {"code": -32601, "message": "Client method unavailable"}})
            elif (method == "session/update" and self.chat.current is self and self.busy
                  and params.get("sessionId") == self.session_id):
                self.update(params.get("update") or {})

    def permission(self, acp, wire_id, params):
        if (self.chat.current is self and self.busy and not self.cancelling
                and params.get("sessionId") == self.session_id):
            call = params.get("toolCall") or {}
            self.event("permission_request", call)
            tool = self.tool_update(call)
            choices = {}
            for choice in params.get("options", []):
                option, kind = choice.get("optionId"), choice.get("kind")
                if isinstance(option, str):
                    if kind == "reject_once":
                        choices[option] = "Deny"
                    elif kind == "allow_once" and tool and tool.get("input") and not tool.get("input_incomplete"):
                        choices[option] = "Allow once"
            if tool and choices and "permission" not in tool:
                request = secrets.token_hex(8)
                self.permissions[request] = (wire_id, tool["id"], choices)
                tool["permission"] = {"id": request, "workspace": str(self.workspace), "options": [
                    {"id": option, "label": label} for option, label in choices.items()]}
                self.chat.touch()
                return
        acp.send({"id": wire_id, "result": {"outcome": {"outcome": "cancelled"}}})

    def tool_update(self, update):
        tool_id = update.get("toolCallId")
        if not isinstance(tool_id, str) or not tool_id:
            return None
        if tool_id not in self.tools and len(self.tools) >= 120:
            return None
        tool = self.tools.setdefault(tool_id, {"id": tool_id, "title": "Goose tool", "status": "pending"})
        for field in ("title", "status"):
            if isinstance(update.get(field), str):
                tool[field] = self.cleaned(update[field], 280)
        if update.get("rawInput") is not None:
            raw = json.dumps(update["rawInput"], ensure_ascii=False, indent=2)
            tool["input"] = self.cleaned(raw, 32_000)
            tool["input_incomplete"] = len(raw) > 32_000 or any(
                secret and secret in raw for secret in (self.engine_key, self.token))
        if "content" in update:
            parts = [item.get("content", {}).get("text", "") for item in update["content"] or ()
                     if item.get("type") == "content"]
            tool["output"] = self.cleaned("\n".join(parts), 8000)
        return tool

    def update(self, update):
        kind = update.get("sessionUpdate")
        if kind in ("tool_call", "tool_call_update"):
            self.event(kind, update)
            self.tool_update(update)
            self.chat.touch()
        elif kind == "agent_message_chunk":
            text = (update.get("content") or {}).get("text")
            if not isinstance(text, str) or not text:
                return
            if not self.reply:
                self.reply = {"id": secrets.token_hex(8), "role": "goose", "text": "",
                              "time": time.time_ns() // 1_000_000}
                self.messages.append(self.reply)
            self.reply["text"] = self.cleaned(self.reply["text"] + text)
            self.chat.touch()
