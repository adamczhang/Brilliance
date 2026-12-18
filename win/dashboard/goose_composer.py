"""Sandbox command discovery, isolated draft queues, and active-run steering."""

import re
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field

from attachments import GooseError, acp_attachment, prompt_attachments
from goose_acp import AcpRemoteError, PREFIX
from goose_computer_use import KEY as COMPUTER_USE
from goose_events import command_fields, message_id, native_key, obj
from goose_file_refs import listing, prompt_text, references


MAX_DRAFTS = 8
MAX_PENDING = 32
STEER = PREFIX + "session/steer"
LIST = PREFIX + "slash-commands/list"
RACE = "That reply ended or changed. Review the draft and choose Queue or Send."
ACTIONS = {"send", "queue", "begin-edit", "end-edit", "edit", "move", "remove", "resume", "steer"}
ROUTE = "/api/goose/composer"


def register_composer(app, selected, prompt_limit):
    composer = app.chat.composer

    def shortcuts():
        route = app.feature_routes.get(("GET", "/api/goose/recipes/shortcuts"))
        if route is None:
            return []
        handler, _ = route
        return handler({}, {}).get("shortcuts", [])

    def commands(query, _body):
        with app.chat.lock:
            session = composer.current(query.get("session", [None])[0])
        catalog = composer.list_commands(session, selected() if session is None else None)
        return {"commands": list(catalog.values())[:512]}

    def files(query, _body):
        session_id = query.get("session", [None])[0]
        workspace = composer.workspace(session_id, selected)
        result = listing(workspace, query.get("q", [""])[0])
        if workspace != composer.workspace(session_id, selected):
            raise GooseError("The working folder changed. Open the file picker again.")
        return result

    def action(_query, body):
        with app.lock:
            if app.closing:
                raise GooseError("Brilliance is closing.")
        verb = body.get("action")
        if not isinstance(verb, str) or verb not in ACTIONS:
            raise GooseError("Choose a Sandbox composer action.")
        return composer.action(body, verb)

    composer.shortcuts = shortcuts
    app.register_feature_route("GET", ROUTE + "/commands", commands)
    app.register_feature_route("GET", ROUTE + "/files", files)
    app.register_feature_route("POST", ROUTE, action, body_limit=prompt_limit)
    for asset in ("goose_composer.js", "goose_composer.css"):
        app.register_feature_asset(asset)


def slash(text):
    # Goose splits on a literal space and normalizes case and leading slashes.
    if not text.startswith("/"):
        return "", ""
    name, _, args = text.partition(" ")
    return name.lstrip("/").lower(), args.strip()


@dataclass
class Draft:
    id: str
    text: str
    files: list
    refs: list
    recipe_name: str | None = None

    def check_recipe_inputs(self):
        if self.files or self.refs:
            raise GooseError("Recipe shortcuts cannot use attachments or workspace references. "
                             "Keep the draft or remove the files and use reviewed recipe parameters.")

    def public(self, clean):
        return {"id": self.id, "text": clean(self.text), "references": [clean(path) for path in self.refs],
                "files": [clean(file["name"]) for file in self.files]}


@dataclass
class Receipt:
    draft: Draft | None
    turn: object
    run_id: str
    status: str = "sending"
    message_id: str | None = None
    error: str = ""
    queue_index: int | None = None

    def restore_draft(self, state):
        if self.queue_index is None:
            state.queue.append(self.draft)
        else:
            state.queue.insert(self.queue_index, self.draft)


@dataclass
class ChatDrafts:
    queue: list = field(default_factory=list)
    receipts: dict = field(default_factory=dict)
    early_chunks: dict = field(default_factory=dict)
    seen: OrderedDict = field(default_factory=OrderedDict)
    pause: str = ""
    editing: str | None = None

    def snapshot(self, clean):
        return {
            "queue": [draft.public(clean) for draft in self.queue],
            "paused": self.pause,
            "editing": self.editing,
            "steers": [{"id": key, "status": receipt.status, "message_id": receipt.message_id,
                        "error": receipt.error} for key, receipt in self.receipts.items()],
        }

    def pending(self):
        return len(self.queue) + sum(receipt.status in ("sending", "accepted") for receipt in self.receipts.values())

    def remember(self, draft_id):
        self.seen[draft_id] = None
        if len(self.seen) > 128:
            self.seen.popitem(last=False)


class Composer:
    def __init__(self, chat):
        self.chat = chat
        self.states = {}
        self.shortcuts = lambda: []
        self.closed = False

    def current(self, session_id):
        session = self.chat.current
        if self.closed or (session.id if session else None) != session_id:
            raise GooseError("The Sandbox chat changed. Review your draft in the current chat.")
        return session

    def state(self, session):
        if session.id not in self.states and len(self.states) >= 50:
            unused = next((key for key, value in self.states.items() if not value.pending()), None)
            if unused:
                del self.states[unused]
        return self.states.setdefault(session.id, ChatDrafts())

    def snapshot(self, session):
        data = self.state(session).snapshot(session.cleaned)
        data["run_id"] = self.run_id(session)
        return data

    @staticmethod
    def run_id(session):
        return session.projection.info.get("activeRunId") if session.busy and not session.cancelling else None

    def workspace(self, session_id, selected):
        with self.chat.lock:
            session = self.current(session_id)
            return session.workspace if session else selected()

    def list_commands(self, session, selected=None):
        with self.chat.lock:
            self.current(session.id if session else None)
            if session is not self.chat.current:
                raise GooseError("The Sandbox chat changed. Open the command menu again.")
            if session:
                if session.state != "ready":
                    raise GooseError("Wait for Goose to be ready.")
                acp, native = session.acp, session.session_id
                fallback = list(session.projection.commands)
            else:
                acp, native = None, None
                fallback = []
        library = self.shortcuts()
        if acp:
            raw = self.discover(acp, {"sessionId": native}, fallback, session.cleaned)
        else:
            with self.chat.settings.client() as agent:
                raw = self.discover(agent, {"cwd": str(selected)} if selected else {}, fallback)
        with self.chat.lock:
            self.current(session.id if session else None)
            if session and (self.chat.current is not session or session.acp is not acp):
                raise GooseError("The Sandbox chat changed. Open the command menu again.")
        merged = {entry["name"].lower(): entry for entry in raw}
        for entry in library if isinstance(library, list) else ():
            name = obj(entry).get("name")
            recipe_id = message_id(obj(entry).get("recipe_id"))
            if not valid_name(name) or not recipe_id:
                continue
            key = name.lower()
            mapped = merged.get(key)
            if mapped and mapped.get("kind") in ("builtin", "prompt"):
                continue
            description = entry.get("description")
            merged[key] = {"name": name, "kind": "recipe", "recipe_id": recipe_id,
                           "description": description[:1024] if isinstance(description, str) else "",
                           **({"source_path": mapped["source_path"]} if mapped and mapped.get("source_path") else {})}
        return merged

    @staticmethod
    def discover(acp, params, fallback, clean=lambda value, limit: value[:limit]):
        try:
            result = acp.request(LIST, params, 12)
        except AcpRemoteError as error:
            if error.code != -32601:
                raise
            commands = fallback
        else:
            if not isinstance(result.get("availableCommands"), list):
                raise GooseError("Goose returned an invalid command list.")
            commands = [command_fields(obj(item), clean) for item in result["availableCommands"]]
        return [command for command in commands if valid_name(command.get("name"))]

    def draft(self, session, body, draft_id):
        text = body.get("text")
        if not isinstance(text, str) or len(text) > 64_000:
            raise GooseError("Keep the message text to 64,000 characters or less.")
        files = prompt_attachments(body.get("attachments", body.get("images", [])), session.attachment_types())
        refs = references(session.workspace, body.get("references", []))
        text = text.strip()
        recipe = body.get("recipe_name")
        if recipe is not None and (not valid_name(recipe) or slash(text)[0] != recipe.lower()):
            raise GooseError("The selected recipe shortcut changed. Choose it again.")
        if not text and not files and not refs:
            raise GooseError("Enter a message, reference a file, or attach a file.")
        return Draft(draft_id, text, files, refs, recipe)

    def recheck(self, session, draft, *, steer=False):
        allowed = session.attachment_types()
        for file in draft.files:
            kind = file["kind"]
            if kind not in allowed:
                raise GooseError(f"This Sandbox session cannot accept {kind} attachments.")
            if steer and kind in ("audio", "video"):
                raise GooseError(f"Queue the {kind} attachment for the next reply.")
        text = prompt_text(draft.text, references(session.workspace, draft.refs))
        if len(text) > 64_000:
            raise GooseError("Keep the message and workspace references to 64,000 characters in total.")
        return text

    def recipe(self, session, draft, draft_id=None):
        name, args = slash(draft.text)
        if not name:
            return None
        entry = self.list_commands(session).get(name, {})
        if entry.get("kind") == "recipe":
            draft.check_recipe_inputs()
            return {"recipe_id": entry.get("recipe_id"), "name": entry["name"],
                    "source_path": entry.get("source_path"), "arguments": session.cleaned(args),
                    "session": session.id, "workspace": str(session.workspace), "draft_id": draft_id}
        if draft.recipe_name:
            raise GooseError("That recipe shortcut is no longer available. Choose a current recipe.")
        return None

    def pause(self, session, reason):
        state = self.state(session)
        if state.queue or state.pending():
            state.pause = reason
            self.chat.touch()

    def capacity(self, state):
        if state.pending() >= MAX_DRAFTS or sum(item.pending() for item in self.states.values()) >= MAX_PENDING:
            raise GooseError("The Sandbox draft queue is full. Remove a draft before adding another.")

    def send(self, session, draft, state, *, queued=False, automatic=False):
        released = False
        try:
            recipe = self.recipe(session, draft, draft.id if queued else None)
            with self.chat.lock:
                if self.current(session.id) is not session or session.state != "ready" or session.busy:
                    raise GooseError("The chat changed while preparing the draft. Review it before sending.")
                if automatic and state.pause:
                    return None
                if queued and (not state.queue or state.queue[0] is not draft):
                    raise GooseError("The queued draft changed. Review the queue and try again.")
                if recipe:
                    if queued:
                        self.pause(session, "Review the recipe shortcut before running it.")
                    return {"recipe": recipe}
                text = self.recheck(session, draft)
                session.operating = False
                released = True
                session.prompt(text, draft.files, file_refs=draft.refs)
                if queued:
                    state.queue.pop(0)
                    state.pause = ""
                state.remember(draft.id)
                return {"ok": True}
        except (GooseError, OSError) as error:
            with self.chat.lock:
                if queued and self.chat.current is session:
                    self.pause(session, session.cleaned(str(error), 500))
            if not automatic:
                raise
            return None
        finally:
            with self.chat.lock:
                if not released:
                    session.operating = False
                self.chat.touch()

    def auto_dispatch(self, session):
        state = self.state(session)
        if session.state == "ready" and state.queue and not state.pause:
            if COMPUTER_USE in session.live_extensions:
                self.pause(session, "Computer Use is connected. Review and send each queued draft yourself.")
                return
            session.operating = True
            self.chat.touch()
            self.chat.worker(self.send_auto, session, state, state.queue[0])

    def send_auto(self, session, state, draft):
        self.send(session, draft, state, queued=True, automatic=True)

    def consume_recipe_draft(self, session_id, draft_id):
        """Stage 10 can remove a queue entry after successful, consented activation."""
        with self.chat.lock:
            state = self.states.get(session_id)
            if state:
                state.queue[:] = [draft for draft in state.queue if draft.id != draft_id]
                if not state.queue:
                    state.pause = ""
                self.chat.touch()

    def action(self, body, action):
        with self.chat.lock:
            session = self.current(body.get("session"))
            if not session:
                raise GooseError("Open a Sandbox chat first.")
            if "expectedSelection" in body:
                expected = obj(body["expectedSelection"])
                if (expected.get("provider") != session.provider or expected.get("model") != session.model
                        or expected.get("local") is not session.local or expected.get("mode") != session.mode):
                    raise GooseError("The chat provider, model or mode changed. Review the draft before sending.")
            if action in ("send", "resume", "steer") and session.policy_error:
                raise GooseError(session.policy_error)
            state = self.state(session)
            draft_id = body.get("id")
            if action == "send" and draft_id is None:
                # Older callers use the existing /api/chat/prompt shape.
                draft_id = secrets.token_hex(16)
            if not isinstance(draft_id, str) or not re.fullmatch(r"[0-9a-f]{32}", draft_id):
                raise GooseError("Choose a valid Sandbox draft.")
            if draft_id in state.receipts and state.receipts[draft_id].status == "sending":
                raise GooseError("Goose is still receiving this steer.")
            index = next((index for index, draft in enumerate(state.queue) if draft.id == draft_id), None)
            queued_steer = action == "steer" and index is not None
            if action in ("send", "steer", "queue") and draft_id in state.seen and not queued_steer:
                return {"ok": True}
            if session.operating:
                raise GooseError("Wait for Goose to be ready or for the current turn to finish.")
            if action in ("begin-edit", "end-edit", "edit", "move", "remove", "resume"):
                if index is None:
                    raise GooseError("The queued draft changed. Review the queue and try again.")
                if action != "resume":
                    self.edit_queue(session, state, action, index, body)
                    self.chat.touch()
                    return {"ok": True}
                if index != 0:
                    raise GooseError("Review the first queued draft before resuming.")
                if state.editing:
                    raise GooseError("Finish editing the queued draft before resuming.")
                draft = state.queue[0]
            else:
                if session.state != "ready" and action != "queue":
                    raise GooseError("Wait for Goose to be ready.")
                if queued_steer and state.editing == draft_id:
                    raise GooseError("Finish editing this draft before steering.")
                draft = state.queue[index] if queued_steer else self.draft(session, body, draft_id)
                if action == "queue":
                    self.capacity(state)
                    state.queue.append(draft)
                    state.remember(draft_id)
                    if not session.busy or session.cancelling:
                        self.pause(session, "Review the queue before sending.")
                    self.chat.touch()
                    return {"ok": True}
                if action == "steer":
                    expected = body.get("run_id")
                    if not message_id(expected) or expected != self.run_id(session):
                        raise GooseError(RACE)
                    if queued_steer:
                        state.queue.pop(index)
                    else:
                        self.capacity(state)
                    receipt = Receipt(draft, session.turn, expected, queue_index=index if queued_steer else None)
                    state.receipts[draft.id] = receipt
                    self.chat.touch()
            if action != "steer":
                if session.state != "ready" or session.busy:
                    raise GooseError("Wait for the current reply, or choose Queue.")
                session.operating = True
                self.chat.touch()
        if action == "steer":
            return self.steer(session, state, receipt)
        return self.send(session, draft, state, queued=action == "resume")

    def edit_queue(self, session, state, action, index, body):
        draft = state.queue[index]
        if action == "begin-edit":
            if state.editing and state.editing != draft.id:
                raise GooseError("Finish editing the other queued draft first.")
            state.editing = draft.id
        elif action == "end-edit":
            if state.editing == draft.id:
                state.editing = None
        elif action == "edit":
            text = body.get("text")
            if not isinstance(text, str) or len(text) > 64_000 or not (text.strip() or draft.files or draft.refs):
                raise GooseError("Enter a draft of up to 64,000 characters.")
            # A review holds the exact draft object. Editing invalidates that review.
            name = draft.recipe_name
            if name and slash(text.strip())[0] != name.lower():
                name = None
            state.queue[index] = Draft(draft.id, text.strip(), draft.files, draft.refs, name)
            if state.editing == draft.id:
                state.editing = None
        elif action == "move":
            direction = body.get("direction")
            if type(direction) is not int or direction not in (-1, 1):
                raise GooseError("Move a queued draft up or down one position.")
            to = index + direction
            if 0 <= to < len(state.queue):
                state.queue[to], state.queue[index] = state.queue[index], state.queue[to]
        else:
            state.queue.pop(index)
            if state.editing == draft.id:
                state.editing = None
            if not state.queue:
                state.pause = ""

    def steer(self, session, state, receipt):
        draft = receipt.draft
        try:
            if self.recipe(session, draft):
                raise GooseError("Recipe shortcuts need review. Choose Queue or Send.")
            with self.chat.lock:
                if (self.current(session.id) is not session or session.turn is not receipt.turn
                        or self.run_id(session) != receipt.run_id):
                    raise GooseError(RACE)
                text = self.recheck(session, draft, steer=True)
                prompt = [{"type": "text", "text": session.cleaned(text)}] if text else []
                prompt.extend(acp_attachment({**file, "name": session.cleaned(file["name"])}) for file in draft.files)
                acp = session.acp
                pending = acp.begin(STEER, {"sessionId": session.session_id, "expectedRunId": receipt.run_id,
                                            "prompt": prompt})
            result = acp.reply(STEER, *pending, 12)
            if result.get("runId") != receipt.run_id or not (key := message_id(result.get("messageId"))):
                raise GooseError("Goose did not confirm the steer for this reply.")
        except (GooseError, OSError) as error:
            with self.chat.lock:
                state.receipts.pop(draft.id, None)
                if receipt.queue_index is not None:
                    receipt.restore_draft(state)
                    self.pause(session, "Review the queued draft before sending.")
                raced = receipt.turn.is_set() or self.chat.current is not session or self.run_id(session) != receipt.run_id
                if isinstance(error, AcpRemoteError) and error.code == -32602:
                    raced |= error.detail == "no active run to steer" or "actualRunId" in obj(error.detail)
                self.forget_chunks(state, receipt.turn)
                self.chat.touch()
            raise GooseError(RACE if raced else session.cleaned(str(error), 500)) from error
        with self.chat.lock:
            state.remember(draft.id)
            receipt.message_id = key
            receipt.status = "accepted"
            if receipt.queue_index is not None and not state.queue:
                state.pause = ""
            early = state.early_chunks.get((receipt.turn, key))
            if early is not None:
                self.apply_steer(session, receipt, early)
            elif receipt.turn.is_set() or self.chat.current is not session:
                self.fail_steer(state, receipt)
            self.forget_chunks(state, receipt.turn)
            self.prune(state)
            self.chat.touch()
        return {"ok": True}

    @staticmethod
    def forget_chunks(state, turn):
        if not any(item.status == "sending" and item.turn is turn for item in state.receipts.values()):
            state.early_chunks = {key: value for key, value in state.early_chunks.items() if key[0] is not turn}

    @staticmethod
    def apply_steer(session, receipt, message):
        receipt.status = "applied"
        if receipt.draft.refs:
            message["file_refs"] = [session.cleaned(path) for path in receipt.draft.refs]
        for file in receipt.draft.files:
            field = "images" if file["kind"] == "image" else "attachments"
            message.setdefault(field, []).append({"name": session.cleaned(file["name"]), "mimeType": file["mimeType"],
                                                  "kind": file["kind"]})
        receipt.draft = None
        if not session.busy and session.chat.current is session:
            session.archive(commit=False)

    @staticmethod
    def fail_steer(state, receipt):
        receipt.status = "failed"
        receipt.error = "Goose accepted this steer but the reply ended before applying it. The draft is in the queue."
        receipt.restore_draft(state)
        state.pause = "Review the unapplied steer before sending."
        receipt.draft = None

    @staticmethod
    def prune(state):
        terminal = [key for key, item in state.receipts.items() if item.status in ("applied", "failed")]
        for key in terminal[:-8]:
            del state.receipts[key]

    def chunk(self, session, message):
        if not session.busy or not obj(message.get("goose")).get("steer") or not (key := native_key(message)):
            return
        state = self.state(session)
        for receipt in state.receipts.values():
            if receipt.turn is session.turn and receipt.status == "accepted" and receipt.message_id == key:
                self.apply_steer(session, receipt, message)
                return
        if len(state.early_chunks) < MAX_DRAFTS and any(
                receipt.turn is session.turn and receipt.status == "sending" for receipt in state.receipts.values()):
            state.early_chunks[session.turn, key] = message

    def turn_finished(self, session, normal):
        state = self.state(session)
        for receipt in state.receipts.values():
            if receipt.turn is session.turn and receipt.status == "accepted":
                self.fail_steer(state, receipt)
        self.prune(state)
        if not normal:
            self.pause(session, "The reply stopped. Review the queue before sending.")
        elif state.editing:
            self.pause(session, "The reply ended during editing. Review the queue before sending.")
        elif any(item.status == "sending" and item.turn is session.turn for item in state.receipts.values()):
            self.pause(session, "The reply ended during steering. Review the queue before sending.")
        else:
            self.auto_dispatch(session)


def valid_name(value):
    return (isinstance(value, str) and 0 < len(value) <= 128 and "/" not in value
            and all(char.isprintable() and not char.isspace() for char in value))
