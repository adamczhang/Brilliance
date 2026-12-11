"""Sandbox model selection, ACP verification, and Radiance relay configuration."""

from dataclasses import dataclass, field
import json
import re
from urllib.parse import urlsplit

from attachments import GooseError, historical_media
from goose_acp import PREFIX
from goose_events import items, obj
from user_data import atomic_bytes, checked_path


LOCAL_PROVIDER = "brilliance-radiance"
RELAY_KEY = "BRILLIANCE_SANDBOX_RELAY_TOKEN"
PROVIDER_ROOT = "/goose/v1"
PROVIDER_COMPLETIONS = PROVIDER_ROOT + "/chat/completions"
UNBOUND_RELAY_KEY = "radiance-unbound"
DEFAULT_PROVIDER = "goose"

# ACP's inventory and canonical-model-info DTO do not expose vision in 1.62.
# Only exact, verified provider/model combinations qualify here.
VISION_MODELS = {
    "openai": frozenset(("gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini")),
    "anthropic": frozenset(("claude-sonnet-4-5-20250929", "claude-haiku-4-5-20251001")),
}


@dataclass(frozen=True)
class Selection:
    provider: str
    model: str
    effort: str | None = None

    @property
    def local(self):
        return self.provider == LOCAL_PROVIDER

    def json(self):
        return {"provider": self.provider, "model": self.model, "effort": self.effort}


@dataclass(frozen=True)
class Relay:
    generation: int | None
    key: str = field(repr=False)
    models: dict

    def capabilities(self, model):
        return self.models.get(model, {})

    def declaration(self, fallback):
        models = {**self.models}
        if fallback not in models:
            models[fallback] = {}
        return [{"name": name, "supports_vision": "image" in caps.get("media", ()),
                 **({"context_limit": caps["context"]} if caps.get("context") else {})}
                for name, caps in models.items()]


def write_relay(config, url, relay, fallback, *, local, legacy=False):
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.netloc != f"127.0.0.1:{endpoint.port}" or endpoint.path or endpoint.query or endpoint.fragment):
        if local:
            raise GooseError("The Sandbox inference relay must use the verified loopback address.")
        return
    definitions = checked_path(config, "custom_providers")
    definitions.mkdir(exist_ok=True)
    provider = {
        "engine": "openai", "display_name": "Local Radiance",
        "base_url": url, "base_path": PROVIDER_COMPLETIONS.lstrip("/"),
        "api_key_env": RELAY_KEY, "dynamic_models": False, "preserves_thinking": True,
        "models": relay.declaration(fallback),
    }
    atomic_bytes(checked_path(definitions, f"{LOCAL_PROVIDER}.json"),
                 json.dumps({**provider, "name": LOCAL_PROVIDER}).encode())
    alias = checked_path(definitions, "openai.json")
    if legacy:
        atomic_bytes(alias, json.dumps({**provider, "name": "openai"}).encode())
    else:
        alias.unlink(missing_ok=True)


def choices(options, option_id):
    option = next((option for option in map(obj, items(options, 64)) if option.get("id") == option_id), {})
    entries = []
    for item in map(obj, items(option.get("options"), 1024)):
        entries.extend(items(item["options"], 1024) if "options" in item else [item])
    return {item["value"]: item.get("name", item["value"]) for item in map(obj, entries)
            if isinstance(item.get("value"), str) and isinstance(item.get("name", ""), str)}


def applied(options):
    config = {option.get("id"): option.get("currentValue") for option in map(obj, items(options, 64))}
    provider, model, effort = (config.get(key) for key in ("provider", "model", "thinking_effort"))
    if not isinstance(provider, str) or not provider or not isinstance(model, str) or not model:
        return None
    return Selection(provider, model, effort if isinstance(effort, str) and effort else None)


def configure(acp, session_id, options, wanted, *, force=False):
    """Apply each native choice in order, using the returned config as readback."""
    def set_option(option, value):
        result = acp.request("session/set_config_option", {
            "sessionId": session_id, "configId": option, "value": value,
        }, 12)
        options = result.get("configOptions")
        if applied(options) is None:
            raise GooseError("Goose did not return its applied model configuration.")
        return options

    current = applied(options)
    if force or current is None or current.provider != wanted.provider:
        options = set_option("provider", wanted.provider)
        current = applied(options)
        if current.provider != wanted.provider:
            raise GooseError("Goose applied a different provider.")
    if force or current.model != wanted.model:
        options = set_option("model", wanted.model)
        current = applied(options)
    if (current.provider, current.model) != (wanted.provider, wanted.model):
        raise GooseError("Goose applied a different provider or model.")
    if wanted.effort is not None and current.effort != wanted.effort:
        if wanted.effort not in choices(options, "thinking_effort"):
            raise GooseError("Goose does not advertise that thinking effort for this model.")
        options = set_option("thinking_effort", wanted.effort)
        if applied(options) != wanted:
            raise GooseError("Goose applied a different thinking effort.")
    return options


def validate_transition(messages, target, media, *, confirmed, old):
    previous = historical_media(messages)
    unsupported = previous.difference(media)
    if unsupported:
        kinds = ", ".join(sorted(unsupported))
        raise GooseError(f"This chat has {kinds} in its history. Choose a model that supports it or start a new chat.")
    if not target.local and old.provider != target.provider and (old.local or messages) and not confirmed:
        raise GooseError("Confirm sending this conversation and compatible attachments to the new provider.")


def external_capabilities(settings, acp, provider, model):
    if model in VISION_MODELS.get(provider, ()):
        # A gateway using the same model name can have different capabilities.
        if not any(settings.read_public(acp, key) for key in (
                ("OPENAI_BASE_URL", "OPENAI_HOST") if provider == "openai" else ("ANTHROPIC_HOST",))):
            return ("image",)
    if settings.custom_providers.model_vision(provider, model) is True:
        return ("image",)
    return ()


def external_inventory(settings, acp):
    providers = {}
    for entry in settings.providers(acp):
        provider = entry["providerId"]
        if (provider in (LOCAL_PROVIDER, DEFAULT_PROVIDER) or not entry.get("configured")
                or not entry.get("available") or entry.get("deprecated")):
            continue
        models = [item for item in map(obj, items(entry.get("models"), 1024)) if item.get("id")]
        providers[provider] = {
            "id": provider, "label": entry.get("providerName") or provider,
            "default_model": entry.get("defaultModel") or "",
            "models": [{"id": item["id"], "label": item.get("name") or item["id"]} for item in models],
        }
    return providers


def model_id(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 1024 or re.search(r"[\x00-\x1f\x7f]", value):
        raise GooseError(f"Choose a valid {label}.")
    return value


class ModelRoutes:
    def __init__(self, app):
        self.app = app
        app.register_feature_route("GET", "/api/goose/chat-models", self.inventory)
        app.register_feature_route("POST", "/api/goose/chat-models", self.switch)
        for asset in ("goose_models.js", "goose_models.css"):
            app.register_feature_asset(asset)

    def relay(self):
        app = self.app
        with app.lock:
            app.refresh()
            generation, key = app.generation, app.key
            running = not app.closing and (app.observe or app.process) and app.stage != "stopping"
        cards = None
        if running:
            try:
                cards = app.model_cards(app.read_engine("/v1/models", key))
            except (OSError, ValueError):
                pass
        with app.lock:
            app.refresh()
            if app.closing or generation != app.generation:
                return Relay(app.generation, "", {})
        return Relay(generation, key, {
            name: {"context": (card["max_model_len"] if type(card.get("max_model_len")) is int
                               and card["max_model_len"] > 0 else None),
                   "media": tuple(app.media_inputs(card))}
            for name in app.available_ids(cards)
            if (card := cards[name])
        })

    def inventory(self, query, _body):
        settings = self.app.chat.settings
        with settings.client() as acp:
            providers = external_inventory(settings, acp)
            requested = query.get("provider", [""])[0]
            if requested in providers and query.get("refresh") == ["1"]:
                result = acp.request(PREFIX + "providers/supported-models/list", {"providerId": requested}, 12)
                entries = {item["id"]: item for item in providers[requested]["models"]}
                for model in items(result.get("models"), 1024):
                    if isinstance(model, str):
                        entries.setdefault(model, {"id": model, "label": model})
                providers[requested]["models"] = list(entries.values())
        relay = self.relay()
        return {"providers": [
            {"id": LOCAL_PROVIDER, "label": "Local Radiance", "default_model": next(iter(relay.models), ""),
             "models": [{"id": model, "label": model} for model in relay.models]}, *providers.values()]}

    def target(self, selection, relay):
        if selection.local:
            if selection.model not in relay.models:
                raise GooseError("That model is no longer served by Radiance. Load it before choosing it.")
            return relay.capabilities(selection.model).get("media", ())
        settings = self.app.chat.settings
        with settings.client() as acp:
            if selection.provider not in external_inventory(settings, acp):
                raise GooseError("Choose a configured Goose provider.")
            return external_capabilities(settings, acp, selection.provider, selection.model)

    def switch(self, _query, body):
        session_id = model_id(body.get("session"), "conversation")
        expected = body.get("generation")
        if type(expected) is not int or expected < 0:
            raise GooseError("Refresh the conversation and try again.")
        effort = body.get("effort")
        selected = Selection(model_id(body.get("provider"), "provider"), model_id(body.get("model"), "model"),
                             model_id(effort, "thinking effort") if effort is not None else None)
        engine = body.get("local_engine")
        if "local_engine" in body and (type(engine) is not int or not selected.local):
            raise GooseError("Choose the current local Radiance model.")

        def operation(session):
            relay = self.relay()
            if engine is not None and (not session.local or engine != relay.generation):
                raise GooseError("The chat or running Radiance model changed. Review it before continuing.")
            media = self.target(selected, relay)
            validate_transition(session.messages, selected, media, confirmed=body.get("confirmed") is True,
                                old=session.selection())
            with session.chat.lock:
                session.model_switching = True
            try:
                refresh = session.refresh_provider_registry if selected.provider.startswith("custom_") else None
                session.switch_model(selected, relay, media, self.check_binding, refresh)
            finally:
                with session.chat.lock:
                    session.model_switching = False

        self.app.chat.idle(operation, chat_id=session_id, expected_generation=expected)
        return self.app.chat.snapshot()

    def check_binding(self, selected, relay):
        if selected.local:
            current = self.relay()
            if ((current.generation, current.key) != (relay.generation, relay.key)
                    or current.models.get(selected.model) != relay.models.get(selected.model)):
                raise GooseError("Radiance changed while applying the model. Choose the model again.")
