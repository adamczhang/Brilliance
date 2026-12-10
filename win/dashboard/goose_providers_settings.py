"""Structured custom provider settings and per-store declarations."""

import hashlib
import json
import re

from attachments import GooseError
from goose_extensions import PREFIX, checked_url, field, mapping, sequence
from user_data import checked_path, disk_lock, load_json, store_json


PROVIDER_ID = re.compile(r"[a-z0-9_][a-z0-9_.-]{0,127}")
ENGINES = ("openai", "anthropic", "ollama")
MAX_DECLARATION = 128_000


def checked_id(value):
    if (not isinstance(value, str) or not value.startswith("custom_") or not PROVIDER_ID.fullmatch(value)
            or value.endswith(".")):
        raise ValueError("Choose a custom provider from Goose.")
    return value


def validate_models(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 48:
        raise ValueError("Enter between 1 and 48 model IDs.")
    result = {}
    for model in rows:
        model = mapping(model)
        name = field(model.get("id"), "model ID", 256)
        if name in result:
            raise ValueError("Use unique model IDs.")
        vision = model.get("vision")
        if type(vision) is not bool:
            raise ValueError("Choose whether the model accepts images.")
        result[name] = vision
    return result


class GooseProviders:
    def __init__(self, root):
        self.root = root

    @staticmethod
    def request(acp, method, params=None):
        try:
            return mapping(acp.request(PREFIX + method, params or {}, 12))
        except (OSError, GooseError):
            raise GooseError("Goose could not complete the custom provider operation. Check the provider settings.") from None

    def file(self, provider_id):
        return checked_path(self.root, "config", "custom_providers", checked_id(provider_id) + ".json")

    def declaration(self, provider_id):
        path = self.file(provider_id)
        if not path.is_file() or path.stat().st_size > MAX_DECLARATION:
            raise GooseError("Goose did not save a readable provider declaration.")
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or data.get("name") != provider_id:
            raise GooseError("Goose returned a mismatched custom provider declaration.")
        return data

    def provider(self, acp, provider_id):
        response = self.request(acp, "providers/custom/read", {"providerId": checked_id(provider_id)})
        provider = mapping(response.get("provider"))
        if provider.get("providerId") != provider_id or response.get("editable") is not True:
            raise ValueError("This Goose provider cannot be edited here.")
        return provider

    def public(self, acp, provider_id):
        provider = self.provider(acp, provider_id)
        models = sequence(self.declaration(provider_id).get("models"))
        image_ids = {model.get("name") for model in models
                     if isinstance(model, dict) and model.get("supports_vision") is True}
        endpoint = provider.get("apiUrl")
        try:
            endpoint = checked_url(endpoint, "provider endpoint")
        except ValueError:
            endpoint = ""
        return {"id": provider_id, "name": provider["displayName"], "engine": provider["engine"],
                "endpoint": endpoint, "requires_auth": provider["requiresAuth"] is True,
                "key_field": provider.get("apiKeyEnv"), "key_set": provider.get("apiKeySet") is True,
                "base_path": provider.get("basePath") or "",
                "models": [{"id": name, "vision": name in image_ids} for name in provider["models"]]}

    def catalog(self, acp):
        return [{"id": entry["providerId"], "name": entry["name"]}
                for entry in sequence(self.request(acp, "providers/catalog/list").get("providers"))
                if isinstance(entry, dict) and entry.get("format") in ENGINES and entry.get("providerId")
                and entry.get("name")]

    def template(self, acp, template_id):
        template_id = field(template_id, "provider template", 128)
        template = mapping(self.request(acp, "providers/catalog/template", {"providerId": template_id}).get("template"))
        if template.get("format") not in ENGINES:
            raise ValueError("Choose a compatible Goose provider template.")
        return {"template_id": template_id, "name": template["name"], "engine": template["format"],
                "endpoint": checked_url(template["apiUrl"], "provider endpoint"), "base_path": "",
                "requires_auth": template["format"] != "ollama",
                # Generic attachment capability does not prove image support.
                "models": [{"id": row["id"], "vision": False}
                           for row in sequence(template.get("models"))[:48]
                           if isinstance(row, dict) and row.get("id") and not row.get("deprecated")]}

    def change(self, acp, body):
        action = body.get("action")
        provider_id = body.get("id")
        previous = self.provider(acp, provider_id) if provider_id is not None else {}
        if action == "custom-provider-remove":
            if not previous:
                raise ValueError("Choose the custom provider to remove.")
            self.request(acp, "providers/custom/delete", {"providerId": provider_id})
            return
        if action != "custom-provider-save":
            raise ValueError("Choose Save or Remove.")
        engine = body.get("engine")
        requires_auth = body.get("requires_auth")
        if engine not in ENGINES or type(requires_auth) is not bool:
            raise ValueError("Choose a provider engine and whether it needs an API key.")
        api_key = field(body.get("api_key", ""), "API key", 4096, empty=True)
        if requires_auth and not api_key and not previous.get("apiKeySet"):
            raise ValueError("Enter an API key for this provider.")
        models = validate_models(body.get("models"))
        base_path = field(body.get("base_path", ""), "API path", 512, empty=True)
        if base_path and (not re.fullmatch(r"/?[A-Za-z0-9_./-]+", base_path) or "//" in base_path
                          or ".." in base_path.split("/")):
            raise ValueError("Enter an API path such as /v1/chat/completions.")
        params = {"displayName": field(body.get("name"), "provider display name", 80), "engine": engine,
                  "apiUrl": checked_url(body.get("endpoint"), "provider endpoint"), "requiresAuth": requires_auth,
                  "models": list(models), "toolshim": previous.get("toolshim") is True,
                  "headers": mapping(previous.get("headers")), "basePath": base_path or None,
                  "supportsStreaming": previous.get("supportsStreaming")}
        if api_key and requires_auth:
            params["apiKey"] = api_key
        if body.get("template_id"):
            params["catalogProviderId"] = self.template(acp, body["template_id"])["template_id"]
        elif previous.get("catalogProviderId"):
            params["catalogProviderId"] = previous["catalogProviderId"]
        if previous:
            params.update(providerId=provider_id, preservesThinking=previous.get("preservesThinking"))
        result = self.request(acp, "providers/custom/" + ("update" if previous else "create"), params)
        saved_id = checked_id(result.get("providerId"))
        if previous and saved_id != provider_id:
            raise GooseError("Goose returned a different provider ID after the edit.")
        saved = self.declaration(saved_id)
        for model in saved["models"]:
            if model.get("name") in models:
                model["supports_vision"] = models[model["name"]]
        store_json(self.file(saved_id), saved)

    def overlay(self, config):
        """Publish only validated non-secret definitions into a chat's native config."""
        manifest = checked_path(config, "brilliance-provider-overlay.json")
        previous = sequence(load_json(manifest, {}).get("providers"))
        definitions = {}
        directory = checked_path(self.root, "config", "custom_providers")
        if directory.is_dir():
            for path in sorted(directory.glob("custom_*.json")):
                try:
                    declared = self.declaration(path.stem)
                    endpoint = checked_url(declared.get("base_url"), "provider endpoint")
                    if not isinstance(declared.get("models"), list):
                        continue
                except (OSError, ValueError):
                    continue
                # The structured form stores keys in Goose keyring. Older
                # declarations with arbitrary headers or auth commands stay in
                # the settings root, since those fields could hold secrets.
                if declared.get("headers") or declared.get("auth"):
                    continue
                definitions[path.stem] = {key: declared[key] for key in (
                    "name", "engine", "display_name", "base_path", "api_key_env", "dynamic_models",
                    "preserves_thinking", "supports_streaming", "requires_auth", "toolshim", "catalog_provider_id"
                ) if key in declared}
                definitions[path.stem].update(base_url=endpoint, models=[
                    {key: model[key] for key in ("name", "context_limit", "supports_vision") if key in model}
                    for model in declared["models"] if isinstance(model, dict) and isinstance(model.get("name"), str)])
        target = checked_path(config, "custom_providers")
        if definitions:
            target.mkdir(exist_ok=True)
        for provider_id, data in definitions.items():
            store_json(checked_path(target, provider_id + ".json"), data)
        for provider_id in previous:
            checked_id(provider_id)
            if provider_id not in definitions:
                checked_path(target, provider_id + ".json").unlink(missing_ok=True)
        if previous or definitions:
            store_json(manifest, {"schema": 1, "providers": list(definitions)})
        return hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()

    def prepare_store(self, config):
        with disk_lock(self.root):
            return self.overlay(config)

    def model_vision(self, provider_id, model_id):
        """Explicit custom vision declaration for the Stage 4 provider picker."""
        try:
            declared = self.declaration(provider_id)
        except (OSError, ValueError):
            return False
        return any(model.get("name") == model_id and model.get("supports_vision") is True
                   for model in sequence(declared.get("models")) if isinstance(model, dict))
