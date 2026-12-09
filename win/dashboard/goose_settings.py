"""Goose v1.62 settings and its native ACP configuration methods."""

import json
import os
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit

from goose_keyring import GooseKeyring
from user_data import atomic_bytes, disk_lock


ACP_PREFIX = "_goose/unstable/"
# The shipped OpenAI provider uses OPENAI_BASE_URL. This stable loopback URL
# identifies the local choice; each bound process receives its actual relay port.
LOCAL_URL = "http://127.0.0.1/goose/v1"
MODES = {
    # crates/oi-kit-provider-types/src/goose_mode.rs:19-32, Goose v1.62.0.
    "auto": "Automatically approve tool calls",
    "approve": "Ask before every tool call",
    "smart_approve": "Ask only for sensitive tool calls",
}


def safe_config(root):
    config = root / "config"
    if os.path.lexists(config / "secrets.yaml"):
        raise ValueError("Goose found config/secrets.yaml. Move that file out of the private Goose folder before starting Sandbox. Provider keys belong in Windows Credential Manager.")
    config.mkdir(parents=True, exist_ok=True)
    return config


def private_environment(root):
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "OS", "LANG"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    scratch = root / "temp"
    scratch.mkdir(parents=True, exist_ok=True)
    env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch), GOOSE_PATH_ROOT=str(root))
    return env


def native_request(acp, method, params=None):
    return acp.request(ACP_PREFIX + method, params or {}, 12)


def read_config(acp, key):
    return native_request(acp, "config/read", {"key": key, "isSecret": False}).get("value")


def write_config(acp, key, value):
    native_request(acp, "config/upsert", {"key": key, "value": value, "isSecret": False})


class GooseSettings:
    def __init__(self, root, command):
        self.root = root
        self.command = command
        self.lock = threading.Lock()

    @property
    def config(self):
        return self.root / "config" / "config.yaml"

    def prepare(self):
        safe_config(self.root)
        with disk_lock(self.root):
            if not self.config.exists():
                values = {
                    "GOOSE_MODE": "approve",
                    "GOOSE_DISABLE_SESSION_NAMING": True,
                    "active_provider": "openai",
                    "providers": {},
                    "OPENAI_BASE_URL": LOCAL_URL,
                    "extensions": {"developer": {"enabled": True, "type": "builtin", "name": "developer"}},
                }
                # JSON flow mappings and scalars are valid YAML. This only seeds
                # the file. Goose owns parsing and saving it thereafter.
                atomic_bytes(self.config, (json.dumps(values, indent=2) + "\n").encode())

    @contextmanager
    def client(self):
        if not self.command:
            raise ValueError("Goose ACP is unavailable.")
        from goose_chat import Acp

        with self.lock:
            self.prepare()
            acp = Acp(self.command, self.root, private_environment(self.root), lambda *_: None)
            try:
                acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                          "clientInfo": {"name": "Brilliance Desktop", "version": "1"}}, 12)
                if read_config(acp, "GOOSE_DISABLE_KEYRING"):
                    raise ValueError("Remove GOOSE_DISABLE_KEYRING from Goose config to use Windows Credential Manager.")
                yield acp
                safe_config(self.root)
            finally:
                acp.close()

    def defaults(self, acp):
        provider = native_request(acp, "defaults/read")
        provider_id = provider.get("providerId") or ""
        model_id = provider.get("modelId") or ""
        endpoint = read_config(acp, "OPENAI_BASE_URL") if provider_id == "openai" else None
        return {"provider": provider_id, "model": model_id, "local": endpoint == LOCAL_URL}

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
            extensions = native_request(acp, "config/extensions/list")
            chosen = provider or defaults["provider"]
            fields = self.fields(acp, chosen) if chosen else []
            providers = self.providers(acp)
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
                    "local_endpoint": LOCAL_URL}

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
                if not any(entry["providerId"] == provider for entry in inventory):
                    raise ValueError("Choose a provider listed by Goose.")
                if not isinstance(model, str) or len(model) > 1024:
                    raise ValueError("Enter a Goose model ID.")
                write_config(acp, "GOOSE_PROVIDER", provider)
                if model.strip():
                    write_config(acp, "GOOSE_MODEL", model.strip())
            elif action in ("field", "remove-secret"):
                self.update_field(acp, body)
            elif action == "extension":
                native_request(acp, "config/extensions/set-enabled",
                               {"configKey": body.get("key"), "enabled": body.get("enabled") is True})
            elif action == "extension-add":
                native_request(acp, "config/extensions/add", {"extension": body.get("extension"), "enabled": True})
            elif action == "extension-remove":
                native_request(acp, "config/extensions/remove", {"configKey": body.get("key")})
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
