"""Goose v1.62 settings and its native ACP configuration methods."""

import json
import os
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit

from goose_extensions import GooseExtensions
from goose_keyring import GooseKeyring
from goose_models import LOCAL_PROVIDER
from goose_providers_settings import GooseProviders
from user_data import atomic_bytes, checked_path, disk_lock, load_json, store_json


ACP_PREFIX = "_goose/unstable/"
# Legacy 0.4.2 settings used this value to select local Radiance.
LOCAL_URL = "http://127.0.0.1/goose/v1"
MODES = {
    # crates/oi-kit-provider-types/src/goose_mode.rs:19-32, Goose v1.62.0.
    "auto": "Automatically approve tool calls",
    "approve": "Ask before every tool call",
    "smart_approve": "Ask only for sensitive tool calls",
}


def safe_config(root):
    config = checked_path(root, "config")
    if os.path.lexists(config / "secrets.yaml"):
        raise ValueError("Goose found config/secrets.yaml. Move that file out of the private Goose folder before starting Sandbox. Provider keys belong in Windows Credential Manager.")
    config.mkdir(parents=True, exist_ok=True)
    return config


def private_environment(root, recipes=None):
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "OS", "LANG"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    scratch = checked_path(root, "temp")
    scratch.mkdir(parents=True, exist_ok=True)
    env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch), GOOSE_PATH_ROOT=str(root))
    if recipes is not None:
        env["GOOSE_RECIPE_PATH"] = str(recipes)
    return env


def native_request(acp, method, params=None):
    return acp.request(ACP_PREFIX + method, params or {}, 12)


def read_config(acp, key):
    return native_request(acp, "config/read", {"key": key, "isSecret": False}).get("value")


def write_config(acp, key, value):
    native_request(acp, "config/upsert", {"key": key, "value": value, "isSecret": False})


class GooseSettings:
    read_public = staticmethod(read_config)

    def __init__(self, root, command, *, full_cli=None):
        self.root = root
        self.command = command
        self.lock = threading.Lock()
        self.extensions = GooseExtensions(full_cli)
        self.custom_providers = GooseProviders(root)

    @property
    def config(self):
        return self.root / "config" / "config.yaml"

    def app_settings(self):
        # Versioned Brilliance-only references. Goose still owns native config.
        with disk_lock(self.root):
            path = checked_path(self.root, "brilliance.json")
            defaults = {"scheduler_enabled": False, "provider_refs": {}, "extension_refs": {}}
            value = {**defaults, **load_json(path, defaults)}
            if not path.exists():
                store_json(path, value)
            return value

    def prepare(self):
        safe_config(self.root)
        with disk_lock(self.root):
            if not self.config.exists():
                values = {
                    "GOOSE_MODE": "approve",
                    "GOOSE_DISABLE_SESSION_NAMING": True,
                    "active_provider": LOCAL_PROVIDER,
                    "providers": {},
                    "extensions": {"developer": {"enabled": True, "type": "builtin", "name": "developer"}},
                }
                # JSON flow mappings and scalars are valid YAML. This only seeds
                # the file. Goose owns parsing and saving it thereafter.
                atomic_bytes(self.config, (json.dumps(values, indent=2) + "\n").encode())
        self.app_settings()

    def environment(self, root):
        from goose_recipes import recipe_root

        return private_environment(root, recipe_root(self.root.parent))

    @contextmanager
    def client(self):
        if not self.command:
            raise ValueError("Goose ACP is unavailable.")
        from goose_acp import Acp, initialize

        with self.lock:
            self.prepare()
            with disk_lock(self.root):
                acp = Acp(self.command, self.root, self.environment(self.root), lambda *_: None)
                try:
                    hello = initialize(acp, 12)
                    agent = hello.get("agentInfo")
                    acp.goose_version = agent.get("version") if isinstance(agent, dict) else None
                    if read_config(acp, "GOOSE_DISABLE_KEYRING"):
                        raise ValueError("Remove GOOSE_DISABLE_KEYRING from Goose config to use Windows Credential Manager.")
                    self.migrate_local_default(acp)
                    yield acp
                    safe_config(self.root)
                finally:
                    acp.close()

    def defaults(self, acp):
        provider = native_request(acp, "defaults/read")
        provider_id = provider.get("providerId") or ""
        model_id = provider.get("modelId") or ""
        return {"provider": provider_id, "model": model_id, "local": provider_id == LOCAL_PROVIDER}

    def migrate_local_default(self, acp):
        if read_config(acp, "OPENAI_BASE_URL") != LOCAL_URL:
            return
        previous = self.defaults(acp)
        if previous["provider"] == "openai":
            write_config(acp, "GOOSE_PROVIDER", LOCAL_PROVIDER)
        native_request(acp, "config/remove", {"key": "OPENAI_BASE_URL", "isSecret": False})

    def provider_defaults(self):
        with self.client() as acp:
            return self.defaults(acp)

    @staticmethod
    def providers(acp):
        data = native_request(acp, "providers/list")
        return [entry for entry in data["entries"] if entry.get("providerId")]

    def fields(self, acp, provider):
        fields = native_request(acp, "providers/config/read", {"providerId": provider})["fields"]
        clean = [{**item, "value": None if item["isSecret"] else item.get("value")} for item in fields]
        if provider == "openai" and not any(item["key"] == "OPENAI_BASE_URL" for item in clean):
            # openai_def.rs resolves this native config key even though the setup
            # metadata presents the API key as its primary field.
            url = read_config(acp, "OPENAI_BASE_URL")
            clean.append({"key": "OPENAI_BASE_URL", "value": url, "isSet": bool(url),
                          "isSecret": False, "required": False})
        return clean

    def snapshot(self, provider, workspace):
        with self.client() as acp:
            defaults = self.defaults(acp)
            mode = read_config(acp, "GOOSE_MODE") or "auto"
            extensions = self.extensions.public_config(acp)
            chosen = provider or defaults["provider"]
            providers = [{"providerId": LOCAL_PROVIDER, "providerName": "Local Radiance", "models": []},
                         *self.providers(acp)]
            fields = self.fields(acp, chosen) if chosen != LOCAL_PROVIDER and any(
                entry["providerId"] == chosen for entry in providers) else []
            hints = self.hints_path(workspace)
            try:
                text = hints.read_text(encoding="utf-8-sig") if hints.stat().st_size <= 64_000 else None
            except FileNotFoundError:
                text = ""
            permission_path = self.config.parent / "permission.yaml"
            permissions = permission_path.read_text(encoding="utf-8-sig")[:64_000] if permission_path.is_file() else ""
            return {"defaults": defaults, "providers": providers, "fields": fields,
                    "mode": "approve" if mode == "chat" else mode, "modes": MODES,
                    "disable_naming": read_config(acp, "GOOSE_DISABLE_SESSION_NAMING") is True,
                    "extensions": extensions, "hints": text, "hints_path": str(hints), "permissions": permissions,
                    "local_provider": LOCAL_PROVIDER}

    def hints_path(self, workspace):
        return (workspace or self.config.parent) / ".goosehints"

    def update(self, body, workspace):
        action = body.get("action")
        with self.client() as acp:
            if action == "mode":
                mode = body.get("mode")
                if mode not in MODES:
                    raise ValueError("Choose a Goose mode.")
                write_config(acp, "GOOSE_MODE", mode)
                if type(body.get("disable_naming")) is bool:
                    write_config(acp, "GOOSE_DISABLE_SESSION_NAMING", body["disable_naming"])
            elif action == "defaults":
                provider, model = body.get("provider"), body.get("model")
                inventory = self.providers(acp)
                if provider != LOCAL_PROVIDER and not any(entry["providerId"] == provider for entry in inventory):
                    raise ValueError("Choose a provider listed by Goose.")
                if not isinstance(model, str) or len(model) > 1024:
                    raise ValueError("Enter a Goose model ID.")
                write_config(acp, "GOOSE_PROVIDER", provider)
                if model.strip():
                    write_config(acp, "GOOSE_MODEL", model.strip())
            elif action in ("field", "remove-secret"):
                self.update_field(acp, body)
            elif action in ("extension", "extension-install", "extension-save", "extension-remove"):
                self.extensions.change_config(acp, body)
            elif action in ("custom-provider-save", "custom-provider-remove"):
                if action == "custom-provider-remove" and self.defaults(acp)["provider"] == body.get("id"):
                    raise ValueError("Choose another default provider before removing this one.")
                self.custom_providers.change(acp, body)
            elif action == "permissions":
                native_request(acp, "tools/permissions/set", {"toolPermissions": body.get("toolPermissions")})
            elif action == "hints":
                text = body.get("text")
                if not isinstance(text, str) or len(text.encode("utf-8")) > 64_000:
                    raise ValueError("Enter up to 64,000 bytes of Goose hints.")
                path = self.hints_path(workspace)
                atomic_bytes(path, text.encode())
            else:
                raise ValueError("Choose a native Goose setting.")

    def update_field(self, acp, body):
        provider, key, value = (body.get(name) for name in ("provider", "key", "value"))
        if not isinstance(provider, str) or not isinstance(key, str):
            raise ValueError("Choose a native Goose provider field.")
        field = next((item for item in self.fields(acp, provider) if item["key"] == key), None)
        if not field:
            raise ValueError("Goose does not define this provider field.")
        deleting = body["action"] == "remove-secret"
        if not deleting and (not isinstance(value, str) or len(value) > 4096):
            raise ValueError("Enter a valid provider field value.")
        if field["isSecret"]:
            if not deleting and not value:
                raise ValueError("Enter the provider key or choose Remove.")
            GooseKeyring().update(key, None if deleting else value)
        elif not deleting:
            if key in ("OPENAI_BASE_URL", "OPENAI_HOST") and value:
                url = urlsplit(value)
                if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
                    raise ValueError("Enter an HTTP or HTTPS provider URL without credentials.")
            write_config(acp, key, value)
