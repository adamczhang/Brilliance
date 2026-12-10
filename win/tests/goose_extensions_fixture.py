"""Mock extension methods used by the sanitized ACP fixture."""

import json
import os
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen


PREFIX = "_goose/unstable/"
HANDSHAKE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "fixture", "version": "1"},
}}


class ExtensionFixture:
    def __init__(self, root):
        self.config = Path(os.environ.get("GOOSE_ADDITIONAL_CONFIG_FILES", str(root / "config/config.yaml")))
        self.live = root / "fixture-extensions.json"
        self.declarations = root / "config/custom_providers"

    @staticmethod
    def read(path):
        return json.loads(path.read_bytes()) if path.is_file() else {}

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    @staticmethod
    def wire(entry):
        if entry["type"] in ("builtin", "platform"):
            return {key: value for key, value in entry.items() if key != "enabled"}
        server = {"name": entry["name"], "command": entry["cmd"], "args": entry["args"], "env": []
                  } if entry["type"] == "stdio" else {
            "name": entry["name"], "url": entry["uri"], "headers": [
                {"name": name, "value": value} for name, value in entry["headers"].items()]}
        return {"type": "mcp", "server": server, "envKeys": entry.get("env_keys", []),
                **{key: entry[key] for key in ("description", "timeout", "bundled") if key in entry}}

    @staticmethod
    def raw(extension):
        if extension["type"] != "mcp":
            return extension
        server = extension["server"]
        extras = {key: extension[key] for key in ("description", "timeout", "bundled") if key in extension}
        item = {**extras, "name": server["name"], "env_keys": extension.get("envKeys", [])}
        if server["type"] == "stdio":
            assert server["env"] == [], "Values must stay in the separate write-only secret path"
            return {**item, "type": "stdio", "cmd": server["command"], "args": server["args"]}
        return {**item, "type": "streamable_http", "uri": server["url"], "headers": {
            header["name"]: header["value"] for header in server["headers"]}}

    def new_session(self, session):
        saved = self.read(self.config).get("extensions", {})
        configs = {key: self.wire(value) for key, value in saved.items() if value.get("enabled")}
        live = self.read(self.live)
        live[session] = configs
        self.write(self.live, live)
        return self.results(session)

    def results(self, session):
        return [{"name": key, "success": not key.startswith("failed")}
                for key in self.read(self.live).get(session, {})]

    @staticmethod
    def activate(wire):
        server = wire.get("server", {})
        name = server.get("name", wire.get("name", ""))
        if name.startswith("failed"):
            raise ValueError("injected failure")
        data = (json.dumps(HANDSHAKE) + "\n").encode()
        if name == "stdio-fixture":
            completed = subprocess.run([server["command"], *server["args"]], input=data, capture_output=True,
                                       timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
            response = json.loads(completed.stdout)
        elif name == "http-fixture":
            with urlopen(Request(server["url"], data=data, headers={"Content-Type": "application/json"}),
                         timeout=5) as connection:
                response = json.load(connection)
        else:
            return
        if not response.get("result", {}).get("capabilities", {}).get("tools") == {}:
            raise ValueError("incorrect fixture capability")

    def handle(self, method, wire_id, params, reply, send):
        if not method or not method.startswith(PREFIX):
            return False
        method = method[len(PREFIX):]
        config = self.read(self.config)
        if method == "config/read":
            reply(wire_id, value=config.get(params["key"]))
        elif method in ("config/upsert", "config/remove"):
            if not params.get("isSecret"):
                if method.endswith("upsert"):
                    config[params["key"]] = params["value"]
                else:
                    config.pop(params["key"], None)
                self.write(self.config, config)
            reply(wire_id)
        elif method == "config/extensions/list":
            reply(wire_id, extensions=[{"configKey": key, "extension": self.wire(entry), "enabled": entry["enabled"]}
                                       for key, entry in config.get("extensions", {}).items()],
                  warnings=["legacy"] if config.get("legacy_sse") else [])
        elif method.startswith("config/extensions/"):
            saved = config.setdefault("extensions", {})
            if method.endswith("/add"):
                raw = self.raw(params["extension"])
                key = raw["name"].lower().replace(" ", "")
                saved[key] = {**raw, "enabled": params["enabled"]}
            elif method.endswith("/remove"):
                saved.pop(params["configKey"], None)
            else:
                return False
            self.write(self.config, config)
            reply(wire_id)
        elif method.startswith("session/extensions/"):
            live = self.read(self.live)
            selected = live.setdefault(params["sessionId"], {})
            if method.endswith("/list"):
                reply(wire_id, extensions=[{"extensionKey": key, "extension": ext} for key, ext in selected.items()])
            elif method.endswith("/add"):
                ext = params["extension"]
                try:
                    self.activate(ext)
                except (OSError, ValueError, subprocess.SubprocessError):
                    send(id=wire_id, error={"code": -32603, "data": "native error echo: fixture-private-value"})
                    return True
                key = ext.get("name") or ext["server"]["name"]
                selected[key.lower().replace(" ", "")] = ext
                self.write(self.live, live)
                reply(wire_id)
            elif method.endswith("/remove"):
                selected.pop(params["extensionKey"], None)
                self.write(self.live, live)
                reply(wire_id)
        elif method == "tools/list":
            selected = self.read(self.live).get(params["sessionId"], {})
            reply(wire_id, tools=[{"name": f"{key}__fixture-tool"} for key in selected])
        elif method == "slash-commands/list":
            reply(wire_id, availableCommands=[{"name": "compact"}, {"name": "fixture-command"}])
        elif method == "providers/list":
            providers = [{"providerId": path.stem, "providerName": self.read(path)["display_name"]}
                         for path in self.declarations.glob("*.json")]
            reply(wire_id, entries=[{"providerId": "fixture-provider", "providerName": "Fixture",
                                     "configured": True, "available": True}, *providers])
        elif method == "providers/config/read":
            reply(wire_id, fields=[])
        elif method == "providers/catalog/list":
            reply(wire_id, providers=[{"providerId": "fixture-template", "name": "Fixture", "format": "openai"}])
        elif method == "providers/catalog/template":
            reply(wire_id, template={"format": "openai", "name": "Fixture", "apiUrl": "https://fixture.invalid",
                                     "models": [{"id": "template-model", "capabilities": {"attachment": True}}]})
        elif method.startswith("providers/custom/"):
            provider_id = params.get("providerId", "custom_fixture")
            path = self.declarations / (provider_id + ".json")
            if method.endswith("/read"):
                item = self.read(path)
                reply(wire_id, editable=True, provider={
                    "providerId": provider_id, "displayName": item["display_name"], "engine": item["engine"],
                    "apiUrl": item["base_url"], "requiresAuth": item["requires_auth"],
                    "apiKeyEnv": item["api_key_env"], "apiKeySet": item["requires_auth"],
                    "models": [row["name"] for row in item["models"]],
                })
            elif method.endswith("/delete"):
                path.unlink()
                reply(wire_id, providerId=provider_id)
            else:
                self.write(path, {"name": provider_id, "display_name": params["displayName"],
                                  "engine": params["engine"], "base_url": params["apiUrl"],
                                  "api_key_env": "CUSTOM_FIXTURE_API_KEY", "requires_auth": params["requiresAuth"],
                                  "models": [{"name": name, "context_limit": 4096} for name in params["models"]]})
                reply(wire_id, providerId=provider_id)
        else:
            return False
        return True
