"""One restricted Goose ACP process and disposable profile per unattended recipe."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

from attachments import GooseError
from goose_acp import Acp, PREFIX, initialize
from goose_extensions import wire_extension
from goose_models import applied
from goose_recipe_runs import reviewable_recipe
from goose_recipes import validate_recipe
from goose_scheduler_relay import SESSION_ID
from user_data import store_json


PREVIEW_LIMIT = 32_000


def check_recipe(recipe, consent):
    # Import locally to avoid a cycle with the HTTP consent controller.
    from goose_schedules import unattended_extensions

    validate_recipe(recipe)
    unattended_extensions(recipe)
    settings = recipe.get("settings") or {}
    if (reviewable_recipe(recipe) or recipe.get("sub_recipes")
            or (recipe.get("prompt") or recipe.get("instructions") or "").lstrip().startswith("/")
            or not consent.get("provider") or not consent.get("model")
            or settings.get("goose_provider") != consent["provider"]
            or settings.get("goose_model") != consent["model"]):
        raise ValueError("The recipe is not a fully approved standalone schedule.")


@contextmanager
def client(owner, receive, *, run=None, definition=None):
    with tempfile.TemporaryDirectory(dir=owner.paths.root, prefix="occurrence-") as folder:
        root = Path(folder)
        config = root / "config"
        providers = config / "custom_providers"
        providers.mkdir(parents=True)
        # An empty map makes Goose install Developer by default, including shell access.
        store_json(config / "config.yaml", {
            "GOOSE_MODE": "auto", "GOOSE_DISABLE_SESSION_NAMING": True,
            "extensions": {"developer": {"name": "developer", "type": "builtin", "enabled": False}},
        })
        env = owner._environment()
        env.update(GOOSE_PATH_ROOT=folder, HOME=folder, USERPROFILE=folder, APPDATA=folder,
                   LOCALAPPDATA=folder, TEMP=folder, TMP=folder, TMPDIR=folder)
        if definition:
            store_json(providers / (definition["name"] + ".json"), definition)
        elif run:
            env.update(owner.relay.issue(root, run.id))
        acp = Acp([str(owner.executable)], owner.paths.workspace, env, receive)
        try:
            owner._job.attach(acp.process)
            initialize(acp)
            yield acp
        finally:
            acp.close()


def import_recipes(owner, rows):
    if rows:
        with client(owner, receive_no_input) as acp:
            for row in rows:
                row["recipe"] = acp.request(PREFIX + "recipes/parse", {"content": row.pop("yaml")}, 10)["recipe"]
                check_recipe(row["recipe"], row["consent"])


def receive_no_input(acp, message):
    if message and "id" in message:
        acp.send({"id": message["id"], "error": {"code": -32601, "message": "Unattended session"}})


def execute(owner, run, recipe, consent, definition):
    fragments = []
    size = 0

    def receive(acp, message):
        nonlocal size
        receive_no_input(acp, message)
        if not message or message["method"] != "session/update":
            return
        params = message.get("params", {})
        update = params.get("update", {})
        if params.get("sessionId") == run.session and update.get("sessionUpdate") == "agent_message_chunk":
            text = update.get("content", {}).get("text")
            if isinstance(text, str) and size < PREVIEW_LIMIT:
                fragments.append(text[:PREVIEW_LIMIT - size])
                size += len(fragments[-1])

    check_recipe(recipe, consent)
    if run.cancelled:
        return {}
    with client(owner, receive, run=run, definition=definition) as acp:
        link = acp.request(PREFIX + "recipes/encode", {"recipe": recipe}, 10)["deeplink"]
        extensions = recipe.get("extensions") or []
        setup = {"recipeDeeplink": link, "enabledExtensions": [wire_extension(e) for e in extensions]}
        result = acp.request("session/new", {"cwd": str(owner.paths.workspace), "mcpServers": [], "_meta": setup}, 25)
        sid = result["sessionId"]
        meta = result["_meta"]
        returned = meta["recipe"]
        target = applied(result.get("configOptions"))
        if (not SESSION_ID.fullmatch(sid) or not target or target.provider != consent["provider"]
                or target.model != consent["model"] or Path(meta["workingDir"]) != owner.paths.workspace
                or result["modes"]["currentModeId"] != "auto"
                or any((returned.get(k) or "") != (recipe.get(k) or "") for k in ("instructions", "prompt"))
                or any(not row.get("success") for row in meta.get("extensionResults", []))):
            raise GooseError("The scheduled session did not match the approved setup.")
        live = acp.request(PREFIX + "session/extensions/list", {"sessionId": sid}, 8)["extensions"]
        if (len(live) != len(extensions)
                or any(e["extensionKey"] != "todo" or e["extension"]["type"] != "platform" for e in live)):
            raise GooseError("Unexpected tools in the scheduled session.")
        prompt = recipe.get("prompt") or recipe["instructions"]
        with owner._lock:
            if run.cancelled or owner._closing:
                return {}
            owner._validate_consent(consent)
            run.session, run.acp = sid, acp
            pending = acp.begin("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": prompt}]})
        try:
            answer = acp.reply("session/prompt", *pending, 1800)
        finally:
            with owner._lock:
                run.acp = None
        tokens = (answer.get("usage") or {}).get("totalTokens")
        reason = answer.get("stopReason")
        state = {"end_turn": "completed", "cancelled": "cancelled"}.get(reason, "failed")
        text = "Assistant\n\n" + "".join(fragments)
        if owner.relay:
            text = owner.relay.redact(text)
        return {"status": state, "tokens": tokens if type(tokens) is int else None, "preview": text,
                "message": "The model stopped before completing the recipe." if state == "failed" else None}
