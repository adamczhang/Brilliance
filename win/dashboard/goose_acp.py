"""Goose ACP v1 stdio. One reader and one ordered writer per connection."""

import itertools
import json
import queue
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from attachments import GooseError


PREFIX = "_goose/unstable/"
UPDATE_METHODS = {"session/update", PREFIX + "session/update"}
MAX_FRAME = 8 * 1024 * 1024
DISCONNECTED = "Goose ACP disconnected. Reopen this chat to reconnect."
GENERATIONS = itertools.count(1)


class AcpDisconnected(GooseError):
    pass


class AcpTimeout(GooseError):
    pass


class AcpRemoteError(GooseError):
    def __init__(self, method, session_id, error):
        self.code = error.get("code")
        detail = error.get("data")
        self.detail = detail
        reason = detail if isinstance(detail, str) else error.get("message", "Unknown ACP error")
        super().__init__(f"Goose {method} failed. {reason}")
        self.missing_session = (
            method == "session/load" and detail == f"Session not found: {session_id}"
            or method == "session/delete" and reason == "Session not found"
        )


def initialize(acp, timeout=15, *, recipe_parameters=False, form_elicitation=False):
    extensions = {"customNotifications": True}
    if recipe_parameters:
        extensions["recipeParameterRequests"] = True
    capabilities = {"_meta": {"goose": extensions}}
    if form_elicitation:
        capabilities["elicitation"] = {"form": {}}
    result = acp.request("initialize", {
        "protocolVersion": 1,
        "clientCapabilities": capabilities,
        "clientInfo": {"name": "Brilliance Desktop", "version": "1"},
    }, timeout)
    if result.get("protocolVersion") != 1:
        raise GooseError("Goose does not support ACP v1. Install a compatible release.")
    return result


@dataclass(eq=False)
class Pending:
    generation: int
    wire_id: int
    method: str
    scope: object
    replies: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=1))


@dataclass(eq=False)
class Callback:
    generation: int
    wire_id: object
    scope: object
    deadline: float
    cancel: dict


class Acp:
    def __init__(self, command, cwd, env, on_message, *, max_frame=MAX_FRAME):
        self.max_frame = max_frame
        self.process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.generation = next(GENERATIONS)
        self.lock = threading.Lock()
        self.sequence = 0
        self.pending = {}
        self.callbacks = {}
        self.answered = OrderedDict()
        self.outgoing = queue.Queue(maxsize=256)
        self.closed = False
        self.closing = False
        self.finished = threading.Event()
        self.stopped = threading.Event()
        self.writer = threading.Thread(target=self.write, daemon=True)
        self.reader = threading.Thread(target=self.read, args=(on_message,), daemon=True)
        self.reaper = threading.Thread(target=self.reap_callbacks, daemon=True)
        self.writer.start()
        self.reaper.start()
        self.reader.start()

    def enqueue(self, message):
        if self.closed:
            raise AcpDisconnected(DISCONNECTED)
        try:
            self.outgoing.put_nowait(message)
        except queue.Full as error:
            raise AcpDisconnected("Goose ACP's writer is stalled. Reopen this chat to reconnect.") from error

    def send(self, message):
        with self.lock:
            self.enqueue(message)

    def write(self):
        try:
            while not self.finished.is_set():
                try:
                    message = self.outgoing.get(timeout=.2)
                except queue.Empty:
                    continue
                self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode("utf-8") + b"\n")
                self.process.stdin.flush()
        except (OSError, ValueError, TypeError):
            self.disconnect()
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass

    def request(self, method, params, timeout, *, setup=None):
        pending = self.begin(method, params, setup=setup)
        return self.reply(method, *pending, timeout)

    def begin(self, method, params, *, setup=None):
        with self.lock:
            self.sequence += 1
            scope = setup if setup is not None else params.get("sessionId")
            pending = Pending(self.generation, self.sequence, method, scope)
            self.pending[pending.wire_id] = pending
            try:
                self.enqueue({"method": method, "params": params, "id": pending.wire_id})
            except AcpDisconnected:
                self.pending.pop(pending.wire_id)
                raise
        return pending.wire_id, pending

    def complete(self, wire_id, response, expected=None):
        # The first terminal event owns delivery, even on the timeout/response boundary.
        pending = self.pending.get(wire_id)
        if pending is not None and (expected is None or pending is expected):
            del self.pending[wire_id]
            pending.replies.put_nowait(response)

    def reply(self, method, wire_id, pending, timeout):
        try:
            response = pending.replies.get(timeout=timeout)
        except queue.Empty:
            with self.lock:
                self.complete(wire_id, AcpTimeout(f"Goose did not answer {method}. Reopen this chat."), pending)
            response = pending.replies.get_nowait()
        if isinstance(response, GooseError):
            raise response
        if "error" in response:
            error = response["error"]
            if not isinstance(error, dict):
                raise GooseError(f"Goose returned an invalid {method} error.")
            raise AcpRemoteError(method, pending.scope, error)
        result = response.get("result")
        if not isinstance(result, dict):
            raise GooseError(f"Goose returned an invalid {method} response.")
        response_session = result.get("sessionId")
        if method == "session/load" and response_session is not None and response_session != pending.scope:
            raise GooseError(f"Goose returned a mismatched {method} session.")
        return result

    def register_callback(self, wire_id, scope, cancel, timeout):
        """Reserve one agent request. Scope can be a session ID or a setup token."""
        with self.lock:
            if self.closed or wire_id in self.answered or wire_id in self.callbacks:
                return None
            if len(self.callbacks) >= 128:
                self.enqueue({"id": wire_id, **cancel})
                self.remember_answer(wire_id)
                return None
            callback = Callback(self.generation, wire_id, scope, time.monotonic() + timeout, cancel)
            self.callbacks[wire_id] = callback
            return callback

    def remember_answer(self, wire_id):
        self.answered[wire_id] = None
        if len(self.answered) > 512:
            self.answered.popitem(last=False)

    def answer_locked(self, callback, response):
        wire_id = callback.wire_id
        if self.callbacks.get(wire_id) is not callback:
            return False
        del self.callbacks[wire_id]
        self.remember_answer(wire_id)
        if not self.closed:
            self.enqueue({"id": wire_id, **response})
        return True

    def answer(self, callback, response):
        with self.lock:
            return self.answer_locked(callback, response)

    def cancel_scope(self, scope, *, calls=False):
        with self.lock:
            for callback in tuple(self.callbacks.values()):
                if callback.scope == scope:
                    self.answer_locked(callback, callback.cancel)
            if calls:
                for pending in tuple(self.pending.values()):
                    if pending.scope == scope:
                        self.complete(pending.wire_id, AcpDisconnected(DISCONNECTED))

    def reap_callbacks(self):
        while not self.finished.wait(.25):
            try:
                with self.lock:
                    now = time.monotonic()
                    for callback in tuple(self.callbacks.values()):
                        if callback.deadline <= now:
                            self.answer_locked(callback, callback.cancel)
            except AcpDisconnected:
                self.disconnect()

    def disconnect(self):
        with self.lock:
            self.closed = True
            for wire_id in tuple(self.pending):
                self.complete(wire_id, AcpDisconnected(DISCONNECTED))
            self.callbacks.clear()
            self.finished.set()

    def read(self, on_message):
        try:
            while line := self.process.stdout.readline(self.max_frame):
                if not line.endswith(b"\n"):
                    break
                message = json.loads(line)
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    break
                wire_id = message.get("id")
                if "method" in message:
                    if isinstance(message["method"], str) and ("id" not in message or
                                                               type(wire_id) in (str, int)):
                        on_message(self, message)
                elif type(wire_id) is int:
                    with self.lock:
                        self.complete(wire_id, message)
        except (OSError, ValueError, TypeError, RecursionError):
            pass
        finally:
            self.disconnect()
            on_message(self, None)

    def close(self, session_id=None):
        # Only a Goose child owns these pipes. No Radiance process is affected.
        with self.lock:
            already_closing = self.closing
            self.closing = True
        if already_closing:
            self.stopped.wait()
            return
        try:
            try:
                if session_id and not self.closed:
                    self.cancel_scope(session_id)
                    self.request("session/close", {"sessionId": session_id}, 3)
            except GooseError:
                pass
            finally:
                self.disconnect()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
            self.reader.join()
            self.writer.join()
            self.reaper.join()
            self.process.stdout.close()
        finally:
            self.stopped.set()
