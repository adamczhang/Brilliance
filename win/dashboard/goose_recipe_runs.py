"""Review and activate an exact Goose recipe independently of the source chat."""

import hashlib
import re
import secrets
import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PureWindowsPath

from attachments import GooseError
from goose_acp import PREFIX
from goose_chat import Session
from goose_composer import slash
from goose_events import message_id, obj
from goose_extensions import CATALOG, SENSITIVE_ARG, checked_key, checked_url, extension_key, wire_extension
from goose_computer_use import KEY as COMPUTER_USE
from goose_models import LOCAL_PROVIDER, Selection, applied, model_id
from goose_recipes import MAX_RECIPE, bounded_json, recipe_id, text
from goose_scheduler_relay import SCHEDULER_RADIANCE_PROVIDER
from goose_sessions_store import remove_tree
from user_data import atomic_bytes, checked_path

PARAMETER_METHOD = PREFIX + "session/recipe/request-params"
PARAMETER_KEY = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,63}")
VARIABLE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z_0-9]*)\s*\}\}")
TEMPLATE = re.compile(r"\{[{%#]")
SECRET = re.compile(r"\b(?:pass(?:word|phrase|wd)|secret|api[ _-]?key|(?:access|auth|bearer)[ _-]?token|token)\b", re.I)
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
TEXT_FIELDS = {"instructions", "prompt"}
REVIEW_LIFETIME = 300
MAX_REVIEWS = 8
MAX_PARKED = 8
MAX_FILE = 48_000


def read_input(path, limit):
    try:
        if not path.is_file():
            raise ValueError()
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) <= limit and b"\0" not in raw:
            return raw, raw.decode("utf-8-sig")
    except (OSError, ValueError):
        pass
    raise ValueError("A referenced file is missing or is not bounded UTF-8 text.")


def parameter_specs(recipe):
    specs = {}
    for item in recipe.get("parameters") or []:
        key = item.get("key")
        kind = item.get("input_type")
        description = text(item.get("description"), "a parameter description", 4096)
        if (kind in ("password", "secret") or item.get("sensitive") or item.get("secret")
                or (isinstance(key, str) and SECRET.search(key.replace("_", " ")))
                or SECRET.search(description)):
            raise ValueError("This recipe asks for a secret. Goose retains recipe inputs in native history. Use provider or extension settings for secrets.")
        if (not isinstance(key, str) or not PARAMETER_KEY.fullmatch(key) or key in specs or key == "recipe_dir"
                or item.get("requirement") not in ("required", "optional", "user_prompt")
                or kind not in ("string", "number", "boolean", "date", "select", "file")):
            raise ValueError("This recipe has an unsupported parameter definition.")
        if kind == "file" and item.get("default") is not None:
            raise ValueError("Choose a file during review. File parameters cannot have saved defaults.")
        specs[key] = item
    return specs


def has_template(value):
    if isinstance(value, str):
        return bool(TEMPLATE.search(value))
    if isinstance(value, dict):
        return any(has_template(key) or has_template(child) for key, child in value.items())
    if isinstance(value, list):
        return any(map(has_template, value))
    return False


def render_text(value, values):
    def replace(match):
        name = match[1]
        if name not in values:
            raise ValueError(f"Resolve the recipe parameter {name} before continuing.")
        return values[name]

    if TEMPLATE.search(VARIABLE.sub("", value)):
        raise ValueError("Run supports named parameter placeholders in instructions and the initial prompt. Expand other template expressions in the recipe editor.")
    rendered = VARIABLE.sub(replace, value)
    if TEMPLATE.search(rendered):
        raise ValueError("Recipe answers and file contents must be literal text without template delimiters.")
    return rendered


def reviewable_recipe(recipe):
    if has_template({key: value for key, value in recipe.items() if key not in TEXT_FIELDS}):
        raise ValueError("Only recipe instructions and the initial prompt can use parameter placeholders.")
    if obj(recipe.get("retry")).get("checks") or obj(recipe.get("retry")).get("on_failure"):
        raise ValueError("Remove shell retry checks and failure commands before running this recipe. Goose runs them outside Sandbox tool approval.")
    return parameter_specs(recipe)


def typed_answers(specs, supplied, workspace):
    if not isinstance(supplied, dict) or supplied.keys() - specs.keys():
        raise ValueError("Enter answers for the recipe's listed parameters.")
    answers, replacements, files = {}, {}, []
    for key, spec in specs.items():
        kind = spec["input_type"]
        value = supplied.get(key, spec.get("default"))
        if value is None or value == "":
            raise ValueError(f"Enter a value for {key}.")
        value = text(value, f"a value for {key}", 4096)
        valid = bool(value.strip())
        if kind == "number":
            valid = bool(NUMBER.fullmatch(value))
        elif kind == "boolean":
            valid = value in ("true", "false")
        elif kind == "date":
            try:
                valid = date.fromisoformat(value).isoformat() == value
            except ValueError:
                valid = False
        elif kind == "select":
            valid = value in (spec.get("options") or [])
        elif kind == "file":
            if workspace is None:
                raise ValueError(f"Choose a working folder before selecting {key}.")
            relative = PureWindowsPath(value)
            if (relative.anchor or ".." in relative.parts or ":" in value or not relative.parts
                    or any(part.endswith((" ", ".")) for part in relative.parts)):
                raise ValueError(f"Choose a relative file within the reviewed working folder for {key}.")
            path = checked_path(workspace, *relative.parts, cloud_workspace=workspace)
            raw, content = read_input(path, MAX_FILE)
            files.append(InputFile(key, path, hashlib.sha256(raw).hexdigest(), content))
            replacements[key] = content
            # Goose's tagged native store persists callback answers. The file data
            # is already bound to the reviewed prompt, so the callback needs no path.
            value = "reviewed file"
        if not valid:
            raise ValueError(f"Enter a valid {kind} value for {key}.")
        answers[key] = value
        replacements.setdefault(key, value)
    return answers, replacements, files


@dataclass(frozen=True)
class InputFile:
    label: str
    path: Path = field(repr=False)
    digest: str
    content: str = field(repr=False)


@dataclass(frozen=True)
class SubRecipe:
    file: InputFile
    parts: tuple
    children: tuple


def reviewed_children(library, acp, recipe, directory, relative=(), parents=(), found=None):
    found = {} if found is None else found
    children = []
    for child in recipe.get("sub_recipes") or []:
        parts = (*relative, *PureWindowsPath(child["path"]).parts)
        path = checked_path(directory, *parts)
        if path in parents or len(parents) >= 4 or (len(found) >= 12 and path not in found):
            raise ValueError("The recipe has circular or too many nested sub-recipes.")
        if child.get("values"):
            raise ValueError("Sub-recipes must be standalone before they can be reviewed.")
        if path not in found:
            try:
                raw, content = read_input(path, MAX_FILE)
                definition = library.parse(acp, content)
                if (reviewable_recipe(definition) or has_template(definition) or definition.get("extensions")
                        or definition.get("settings") or library.scan(acp, definition)):
                    raise ValueError()
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot review sub-recipe {child['path']}. Use a standalone, static library recipe.") from error
            dependency = InputFile(str(PureWindowsPath(*parts)), path, hashlib.sha256(raw).hexdigest(), content)
            found[path] = SubRecipe(dependency, parts, reviewed_children(
                library, acp, definition, directory, parts[:-1], (*parents, path), found))
        children.append(found[path])
    return tuple(children)


def child_files(children):
    files = {}
    for child in children:
        files[child.parts] = child.file
        files.update(child_files(child.children))
    return files


def reviewed_extensions(recipe, settings):
    native, names = [], set()
    for extension in recipe.get("extensions") or []:
        name = extension["name"]
        key = checked_key(extension_key(name))
        if key == COMPUTER_USE:
            raise ValueError("Computer Use needs an interactive Agent chat and cannot be a recipe extension.")
        kind = extension["type"]
        if key in names:
            raise ValueError("Use unique extension names in the recipe.")
        names.add(key)
        if any(extension.get(field) for field in ("envs", "headers", "env_keys", "socket", "cwd",
                                                  "client_id", "client_secret_key", "scopes")):
            raise ValueError(f"Extension {name} uses private or unsupported launch settings. Review a standalone extension definition without embedded credentials.")
        spec = {field: extension[field] for field in ("name", "type", "timeout", "description", "available_tools")
                if field in extension}
        if kind in ("builtin", "platform"):
            builtin = CATALOG.get(key)
            if builtin is None:
                raise ValueError(f"Extension {name} is unavailable in this Goose runtime.")
            if builtin[2] == "native":
                spec.update(settings.extensions.native_command(key), bundled=True)
            else:
                spec["type"] = "platform"
        elif kind == "stdio":
            args = extension.get("args") or []
            if not isinstance(args, list) or any(not isinstance(arg, str) or SENSITIVE_ARG.search(arg)
                                                or "://" in arg and "@" in arg for arg in args):
                raise ValueError(f"Review the executable arguments for extension {name} without credentials.")
            command = text(extension.get("cmd"), "an extension executable", 1024)
            if not command.strip():
                raise ValueError(f"Choose an executable for extension {name}.")
            spec.update(cmd=command, args=args)
        else:
            spec.update(uri=checked_url(extension.get("uri")), headers={})
        native.append(wire_extension(spec))
    return native, names


@dataclass
class Review:
    identifier: str
    digest: str
    source: object = field(repr=False)
    source_generation: int | None
    draft: object = field(repr=False)
    chat_id: str
    deadline: float
    children: tuple = field(repr=False)
    stage: str = "inputs"
    bound: object = field(default=None, repr=False)
    consent: str | None = None
    session: object = field(default=None, repr=False)
    error: str = ""
    result: str | None = None


@dataclass(frozen=True)
class BoundRecipe:
    """Server-only snapshot and the validated callback answers."""
    digest: str
    recipe: dict = field(repr=False)
    selection: Selection
    workspace: Path | None
    folder_identity: tuple
    relay: object = field(repr=False)
    media: tuple
    answers: dict = field(repr=False)
    files: tuple = field(repr=False)
    children: tuple = field(repr=False)
    extension_selection: list = field(repr=False)
    extension_names: set = field(repr=False)
    scheduled: bool = False


def folder_identity(folder):
    try:
        if folder is None or not folder.is_dir() or checked_path(folder, cloud_workspace=folder) != folder:
            raise ValueError()
        stat = folder.stat()
        return stat.st_dev, stat.st_ino
    except (OSError, ValueError) as error:
        raise ValueError("The working folder is missing or redirects to another location.") from error


class RecipeSetup:
    def __init__(self, owner, review, bound):
        self.owner = owner
        self.review = review
        self.bound = bound
        self.scope = secrets.token_hex(16)
        self.parameters = []
        self.callback_session = None
        self.prompt = ""
        self.instructions = ""

    def request(self, session, acp, hello, params):
        bound = self.bound
        recipe = deepcopy(bound.recipe)
        recipe.pop("extensions", None)
        if bound.children:
            directory = checked_path(session.chat.stores.store(session.store_id), "config", "recipes")
            for parts, dependency in child_files(bound.children).items():
                path = checked_path(directory, *parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_bytes(path, dependency.content.encode("utf-8"))
        if bound.answers:
            caps = obj(obj(obj(hello.get("agentCapabilities")).get("_meta")).get("goose"))
            if "recipeParameterScopes" not in caps:
                raise GooseError("This Goose runtime cannot scope recipe parameter callbacks.")
            # Values are already rendered in typed recipe text and serialized by
            # Goose. Reference the callback values without interpolating into YAML.
            self.parameters = [{"key": key, "input_type": "string", "requirement": "required",
                                "description": "Approved recipe input"} for key in bound.answers]
            recipe["parameters"] = self.parameters
            recipe["description"] += "".join("{{ " + key + " and '' }}" for key in bound.answers)
        encoded = self.owner.app.recipes.request(acp, "encode", {"recipe": recipe}).get("deeplink")
        if not isinstance(encoded, str) or not encoded or len(encoded) > 512 * 1024:
            raise GooseError("Goose could not encode the approved recipe.")
        try:
            self.owner.recheck(self.review, bound)
        except ValueError as error:
            raise GooseError(str(error)) from None
        params["_meta"] = {"recipeDeeplink": encoded, "recipeParameterScopeId": self.scope,
                           "enabledExtensions": bound.extension_selection}
        with self.owner.chat.lock:
            if self.review.stage != "starting":
                raise GooseError("Recipe setup was cancelled.")
            pending = acp.begin("session/new", params, setup=session.setup_scope)
        return acp.reply("session/new", *pending, 25)

    def callback(self, acp, callback, params):
        with self.owner.chat.lock:
            session_id = message_id(params.get("sessionId"))
            if (self.review.stage != "starting" or self.callback_session or not session_id
                    or params.get("parameterScopeId") != self.scope or params.get("parameters") != self.parameters):
                acp.answer(callback, callback.cancel)
                return
            self.callback_session = session_id
            acp.answer(callback, {"result": {"action": "submit", "values": self.bound.answers.copy()}})

    def validate(self, session, result, extensions, failures, extension_error):
        bound = self.bound
        if failures or extension_error or set(extensions) != bound.extension_names:
            raise GooseError("Goose could not initialize the reviewed extension set.")
        selected = applied(result.get("configOptions"))
        if (selected is None or (selected.provider, selected.model) !=
                (bound.selection.provider, bound.selection.model)):
            raise GooseError("Goose did not apply the reviewed provider and model.")
        meta = obj(result.get("_meta"))
        returned = obj(meta.get("recipe"))
        returned_cwd = meta.get("workingDir")
        if (not returned or (bound.answers and self.callback_session != result.get("sessionId"))
                or not isinstance(returned_cwd, str) or session.workspace != type(session.workspace)(returned_cwd)):
            raise GooseError("Goose did not return the reviewed session metadata.")
        for key in TEXT_FIELDS:
            if (returned.get(key) or "") != (bound.recipe.get(key) or ""):
                raise GooseError("Goose did not render the reviewed recipe text.")
        self.prompt = returned.get("prompt") or ""
        self.instructions = returned.get("instructions") or ""

    @staticmethod
    def error(error):
        # Native failures can echo recipe text, callback values or endpoints.
        if type(error) is GooseError:
            return str(error)
        return "Goose could not activate the recipe. Check the recipe, model and extensions, then review it again."


class RecipeRuns:
    def __init__(self, app, working_folder):
        self.app = app
        self.chat = app.chat
        self.working_folder = working_folder
        self.reviews = {}
        self.closed = False

    def review(self, token):
        if not isinstance(token, str):
            raise ValueError("Review the recipe before continuing.")
        review = self.reviews.get(token)
        if review is None or (review.deadline < time.monotonic() and review.stage != "starting"):
            raise ValueError("The recipe review expired. Open it again.")
        return review

    def source_check(self, review):
        source = self.chat.current
        if (source is not review.source or (source and (source.generation != review.source_generation
                or source.state != "ready" or source.busy or source.operating))):
            raise ValueError("The source chat changed or is busy. Review the recipe again when Sandbox is ready.")
        if review.draft is not None:
            state = self.chat.composer.state(source)
            if state.editing == review.draft.id or not any(item is review.draft for item in state.queue):
                raise ValueError("The queued recipe shortcut changed. Review it again.")
            review.draft.check_recipe_inputs()

    def prepare(self, body, *, scheduled_providers=None):
        """Open a review for a library snapshot and inspect its static dependencies."""
        identifier = recipe_id(body.get("id"))
        if any(body.get(key) for key in ("attachments", "images", "references")):
            raise ValueError("Remove attachments and references and use reviewed recipe parameters.")
        with self.chat.lock:
            source = self.chat.current
            if body.get("source") is not None and (not source or source.id != body["source"]):
                raise ValueError("Open the source chat again before using its recipe shortcut.")
            generation = source.generation if source else None
            draft_id = body.get("draft_id")
            draft = None
            if draft_id is not None:
                if source and isinstance(draft_id, str):
                    draft = next((item for item in self.chat.composer.state(source).queue
                                  if item.id == draft_id and slash(item.text)[0] == body.get("shortcut")), None)
                if draft is None:
                    raise ValueError("The queued recipe shortcut changed. Review it again.")
                draft.check_recipe_inputs()
        library = self.app.recipes
        try:
            with library.connection() as acp:
                snapshot = library.snapshot(acp, identifier)
                if body.get("digest") is not None and body["digest"] != snapshot.digest:
                    raise ValueError("The recipe changed. Reopen the saved recipe and review it.")
                if body.get("shortcut") is not None and body["shortcut"] != snapshot.shortcut:
                    raise ValueError("The recipe shortcut changed. Choose the current shortcut.")
                recipe = snapshot.recipe
                specs = reviewable_recipe(recipe)
                if library.scan(acp, recipe):
                    raise ValueError("Goose found hidden characters in the recipe. Review and update the definition.")
                children = reviewed_children(library, acp, recipe, snapshot.path.parent, parents=(snapshot.path,))
        except OSError as error:
            raise ValueError("The recipe or a referenced file is unavailable.") from error
        if not self.chat.command:
            raise ValueError(self.chat.missing)
        saved = obj(recipe.get("settings"))
        scheduled = scheduled_providers is not None
        if scheduled:
            inventory, defaults, workspace = scheduled_providers, {}, ""
        else:
            inventory = self.app.model_routes.inventory({}, None)["providers"]
            defaults = source.selection().json() if source else self.chat.settings.provider_defaults()
            workspace = (str(source.selected_workspace or "") if source else
                         self.app.data.read()["workspaces"]["selected"])
        providers = [entry for entry in inventory if not saved.get("goose_provider")
                     or entry["id"] == saved["goose_provider"]]
        if not providers:
            raise ValueError("The recipe's provider is unavailable here. Configure an eligible provider or update the recipe.")
        candidate = saved.get("goose_provider") or defaults.get("provider")
        provider = next((entry for entry in providers if entry["id"] == candidate), providers[0])
        model = saved.get("goose_model") or (defaults.get("model") if provider["id"] == candidate else None)
        token = secrets.token_hex(16)
        review = Review(identifier, snapshot.digest, source, generation, draft, secrets.token_hex(16),
                        time.monotonic() + REVIEW_LIFETIME, children)
        native, _ = reviewed_extensions(recipe, self.chat.settings)
        with self.chat.lock:
            now = time.monotonic()
            for stale, previous in tuple(self.reviews.items()):
                if previous.deadline < now and previous.stage != "starting":
                    del self.reviews[stale]
            if self.closed or len(self.reviews) >= MAX_REVIEWS:
                raise ValueError("Close an open recipe review before starting another.")
            self.reviews[token] = review
        return {"review": token, "title": recipe["title"], "description": recipe["description"],
                "instructions": recipe.get("instructions"), "prompt": recipe.get("prompt"),
                "parameters": list(specs.values()), "providers": providers,
                "provider": (saved.get("goose_provider") or "") if scheduled else provider["id"],
                "model": model if scheduled else model or provider["default_model"], "fixed_model": saved.get("goose_model"),
                "workspace": workspace or "", "extensions": native,
                "dependencies": [item.label for item in child_files(children).values()]}

    def bind(self, body, *, scheduled=False, workspace=None, selection=None,
             scheduled_providers=None, scheduled_provider=None):
        """Bind validated answers to a review. Scheduler callers supply their fixed folder and selection."""
        with self.chat.lock:
            review = self.review(body.get("review"))
            if self.closed or review.stage not in ("inputs", "bound"):
                raise ValueError("This recipe review is already being used.")
            review.stage, review.bound, review.consent = "binding", None, None
        try:
            return self.bind_inputs(review, body, scheduled=scheduled, workspace=workspace, selection=selection,
                                    scheduled_providers=scheduled_providers, scheduled_provider=scheduled_provider)
        finally:
            with self.chat.lock:
                if review.stage == "binding":
                    review.stage = "inputs"

    def bind_inputs(self, review, body, *, scheduled, workspace, selection, scheduled_providers, scheduled_provider):
        snapshot = self.app.recipes.lookup(review.identifier, expected_digest=review.digest)
        recipe = deepcopy(snapshot.recipe)
        specs = reviewable_recipe(recipe)
        workspace = workspace if scheduled else self.working_folder(body.get("workspace"))
        identity = folder_identity(workspace) if workspace is not None else ()
        answers, replacements, files = typed_answers(specs, body.get("parameters", {}), workspace)
        for key in TEXT_FIELDS:
            if isinstance(recipe.get(key), str):
                recipe[key] = render_text(recipe[key], replacements)
        if (recipe.get("prompt") or "").lstrip().startswith("/"):
            raise ValueError("An initial recipe prompt cannot invoke a Sandbox slash command.")
        recipe.pop("parameters", None)
        settings = recipe.setdefault("settings", {})
        if not isinstance(settings, dict):
            settings = recipe["settings"] = {}
        if selection is None:
            selection = Selection(model_id(body.get("provider"), "provider"), model_id(body.get("model"), "model"))
        if ((settings.get("goose_provider") and settings["goose_provider"] != selection.provider)
                or (settings.get("goose_model") and settings["goose_model"] != selection.model)):
            raise ValueError("The provider or model differs from the saved recipe. Edit the recipe before choosing another.")
        runtime_provider = selection.provider
        if scheduled:
            runtime_provider = SCHEDULER_RADIANCE_PROVIDER if selection.local else scheduled_provider or selection.provider
        settings.update(goose_provider=runtime_provider, goose_model=selection.model)
        inventory = scheduled_providers
        if inventory is None:
            inventory = self.app.model_routes.inventory({}, None)["providers"]
        provider = next((item for item in inventory if item["id"] == selection.provider), None)
        if not provider or selection.model not in ({item["id"] for item in provider["models"]} |
                                                   {provider["default_model"]}):
            raise ValueError("Choose an available recipe provider and model. Load a local model first if needed.")
        relay, media = None, ()
        if scheduled_providers is None:
            relay = self.app.model_routes.relay()
            media = tuple(self.app.model_routes.target(selection, relay))
        recipe["extensions"] = recipe.get("extensions") or []
        native, names = reviewed_extensions(recipe, self.chat.settings)
        if scheduled and (workspace is None or files or review.children):
            raise ValueError("Scheduled recipes need a dedicated folder and standalone text inputs.")
        bounded_json(recipe)
        bound = BoundRecipe(review.digest, recipe, selection, workspace, identity, relay, media, answers,
                            tuple(files), review.children, native, names, scheduled)
        self.recheck(review, bound)
        with self.chat.lock:
            if self.closed or review.stage != "binding":
                raise ValueError("The recipe review changed. Open it again.")
            consent = secrets.token_hex(16)
            review.stage, review.bound, review.consent = "bound", bound, consent
        return {"consent": consent, "title": recipe["title"], "provider": selection.provider, "model": selection.model,
                "provider_label": provider.get("label") or selection.provider,
                "external": not selection.local, "definition": recipe,
                "workspace": str(workspace or self.chat.stores.chat_root(review.chat_id, "workspace")),
                "new_workspace": workspace is None, "extensions": native,
                "dependencies": [{"label": item.label, "content": item.content} for item in (
                    *files, *child_files(review.children).values())]}

    def recheck(self, review, bound):
        self.app.recipes.lookup(review.identifier, expected_digest=bound.digest)
        if bound.workspace is not None and folder_identity(bound.workspace) != bound.folder_identity:
            raise ValueError("The working folder changed. Review it again.")
        # Child recipes live in the private store, outside workspace policy.
        for item, workspace in ([(file, bound.workspace) for file in bound.files] +
                                [(file, None) for file in child_files(bound.children).values()]):
            try:
                path = checked_path(item.path.parent, item.path.name, cloud_workspace=workspace)
                raw, _ = read_input(path, MAX_FILE)
            except (OSError, ValueError) as error:
                raise ValueError(f"Referenced input {item.label} is unavailable. Review it again.") from error
            if hashlib.sha256(raw).hexdigest() != item.digest:
                raise ValueError(f"Referenced input {item.label} changed. Review it again.")
        if bound.relay is not None:
            self.app.model_routes.check_binding(bound.selection, bound.relay)
            if not bound.selection.local and tuple(self.app.model_routes.target(bound.selection, bound.relay)) != bound.media:
                raise ValueError("The provider capabilities changed. Review the recipe again.")
        native, _ = reviewed_extensions(bound.recipe, self.chat.settings)
        if native != bound.extension_selection:
            raise ValueError("The extension configuration changed. Review it again.")

    def approve(self, body, *, scheduled=False):
        """Consume explicit consent for the bound snapshot. Schedules receive a bound native DTO and cwd."""
        with self.chat.lock:
            review = self.review(body.get("review"))
            bound = review.bound
            if (self.closed or review.stage != "bound" or bound is None or bound.scheduled != scheduled
                    or body.get("confirmed") is not True or body.get("consent") != review.consent):
                raise ValueError("Review and approve the recipe before continuing.")
            if (bound.files or bound.children) and body.get("reviewed_dependencies") is not True:
                raise ValueError("Review and approve the referenced file contents before continuing.")
            if not scheduled:
                self.source_check(review)
                if self.chat.recipe_opening or len(self.chat.parked) >= MAX_PARKED:
                    raise ValueError("No recipe session slot is free. Return to an earlier chat or wait for setup to finish.")
            review.stage = "checking"
            review.deadline = time.monotonic() + REVIEW_LIFETIME
        try:
            self.recheck(review, bound)
            with self.chat.lock:
                if self.closed or review.stage != "checking":
                    raise ValueError("Recipe setup was cancelled.")
                review.bound = None
                if scheduled:
                    review.stage = "done"
                    return bound
                self.source_check(review)
                if self.chat.recipe_opening or len(self.chat.parked) >= MAX_PARKED:
                    raise ValueError("No recipe session slot is free. Return to an earlier chat or wait for setup to finish.")
                selection = bound.selection
                setup = RecipeSetup(self, review, bound)
                local = selection.local
                session = Session(self.chat, selection.model, bound.relay.key if local else "",
                                  bound.relay.capabilities(selection.model).get("context") if local else None,
                                  bound.workspace, local=local, provider=selection.provider,
                                  vision="image" in bound.media, media=bound.media,
                                  engine_generation=bound.relay.generation if local else None,
                                  setup=setup, client_handlers={PARAMETER_METHOD: setup.callback},
                                  relay=bound.relay, chat_id=review.chat_id)
                review.session = self.chat.recipe_opening = session
                review.stage = "starting"
                session.opening.clear()
                self.chat.worker(self.activate, review, setup)
                return self.status(review)
        except (OSError, ValueError):
            with self.chat.lock:
                review.bound = None
                if review.stage == "checking":
                    review.stage = "failed"
            raise

    def activate(self, review, setup):
        session = review.session
        activated = False
        try:
            session.open()
            if session.state != "ready":
                raise GooseError(session.error or "Goose could not open the approved recipe.")
            self.recheck(review, setup.bound)
            with self.chat.lock:
                if self.closed or review.stage != "starting" or session.state != "ready" or session.acp.closed:
                    raise GooseError("Recipe setup was cancelled or Goose disconnected.")
                self.source_check(review)
                # Stop and model changes take the Dashboard lock before the chat
                # lock. The relay also checks the engine generation at dispatch.
                if session.local and self.app.generation != session.engine_generation:
                    raise GooseError("The server changed while starting the recipe. Review it again.")
                source = review.source
                session.recipe_origin = True
                session.launch_setup = None
                session.client_handlers.pop(PARAMETER_METHOD, None)
                session.title = setup.bound.recipe["title"]
                session.recipe_instructions = setup.instructions if not setup.prompt else ""
                session.recipe_source = source.id if source else None
                if source:
                    # Give an otherwise blank source a History entry if it has
                    # other queued drafts. Attachments remain in memory only.
                    queue = self.chat.composer.state(source).queue
                    if (not source.title and not source.existing and not source.messages
                            and any(item is not review.draft for item in queue)):
                        source.title = "New chat"
                        source.archive(commit=False)
                        if source.error:
                            source.title = None
                            raise GooseError("Could not preserve the source chat. Review its queued drafts.")
                    self.chat.park_recipe_source(source)
                self.chat.current = session
                try:
                    if setup.prompt:
                        session.prompt(setup.prompt)
                    else:
                        session.archive()
                        if session.error:
                            raise GooseError("Brilliance could not save the new recipe chat.")
                except (OSError, ValueError):
                    self.chat.current = source
                    if source:
                        self.chat.take_recipe_source(source.id)
                    raise
                if source and review.draft:
                    self.chat.composer.consume_recipe_draft(source.id, review.draft.id)
                activated = True
                review.result = session.id
                review.stage = "done"
                review.deadline = time.monotonic() + REVIEW_LIFETIME
                self.chat.touch()
        except (OSError, ValueError) as error:
            with self.chat.lock:
                if review.stage != "cancelled":
                    review.stage = "failed"
                    review.error = str(error) if isinstance(error, ValueError) else "The recipe setup could not be completed."
        finally:
            with self.chat.lock:
                self.chat.recipe_opening = None
                review.session = None
                review.source = review.draft = None
                session.launch_setup = None
                session.client_handlers.clear()
            if not activated:
                session.close()
                try:
                    if self.chat.history:
                        with self.chat.history.locked():
                            self.chat.history.remove(session.id)
                    remove_tree(self.chat.stores.chat_root(session.id))
                except (OSError, ValueError):
                    with self.chat.lock:
                        review.error = "Recipe setup ended. Its private files could not be cleaned up."

    @staticmethod
    def status(review):
        return {"state": review.stage, "session": review.result, "error": review.error}

    def poll(self, body):
        with self.chat.lock:
            return self.status(self.review(body.get("review")))

    def cancel(self, body):
        with self.chat.lock:
            review = self.review(body.get("review"))
            if review.stage == "done":
                self.reviews.pop(body["review"], None)
            elif review.stage != "cancelled":
                review.stage = "cancelled"
                review.bound = None
                session = review.session
                if session and session.setup_connection:
                    session.setup_connection.cancel_scope(session.setup_scope, calls=True)
                if not session:
                    self.reviews.pop(body["review"], None)
            return self.status(review)

    def return_to_source(self, body):
        with self.chat.lock:
            current = self.chat.current
            if (not current or current.id != body.get("session") or current.busy or current.operating
                    or current.state not in ("ready", "failed")):
                raise ValueError("Wait for the current recipe turn to finish before returning.")
            source = self.chat.parked.get(current.recipe_source)
            if source is None:
                raise ValueError("The source chat is no longer open. Check History for the saved chat.")
            self.chat.reset(next_session=source)
            if source.local and self.app.generation != source.engine_generation:
                source.invalidate_engine()
            self.chat.touch()
            return {"session": source.id}

    def shutdown(self):
        with self.chat.lock:
            self.closed = True
            for token, review in tuple(self.reviews.items()):
                if review.stage in ("inputs", "binding", "bound", "checking", "starting"):
                    self.cancel({"review": token})


def register_recipe_runs(app, working_folder):
    runs = app.recipe_runs = RecipeRuns(app, working_folder)
    for asset in ("goose_recipe_runs.js", "goose_recipe_runs.css"):
        app.register_feature_asset(asset)
    for action, handler in (("prepare", runs.prepare), ("bind", runs.bind), ("approve", runs.approve),
                            ("status", runs.poll), ("cancel", runs.cancel), ("return", runs.return_to_source)):
        app.register_feature_route("POST", f"/api/goose/recipe-run/{action}",
                                   lambda _query, body, run=handler: run(body), body_limit=192 * 1024)
