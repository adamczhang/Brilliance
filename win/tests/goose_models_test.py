"""Model switching through the Dashboard and a pinned-wire ACP fixture."""

import base64
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from attachments import GooseError
from dashboard import Dashboard
from goose_models import LOCAL_PROVIDER, RELAY_KEY, UNBOUND_RELAY_KEY


class ModelAcp:
    def __init__(self, fixture, env, receive):
        self.fixture = fixture
        self.env = env
        self.receive = receive
        self.closed = False
        self.generation = len(fixture.connections) + 1
        self.config = Path(env["GOOSE_PATH_ROOT"]) / "config"
        self.default = json.loads((self.config / "config.yaml").read_bytes())
        self.declaration = json.loads((self.config / "custom_providers" / f"{LOCAL_PROVIDER}.json").read_bytes())
        fixture.connections.append(self)

    def options(self):
        efforts = ("off", "low", "high") if self.selection["provider"] == "openai" else ("off",)
        return [{
            "id": key, "type": "select", "currentValue": value,
            "options": [{"value": effort, "name": effort} for effort in efforts] if key == "thinking_effort" else [],
        } for key, value in self.selection.items()]

    def request(self, method, params, _timeout, **_kwargs):
        if method == "initialize":
            return {"protocolVersion": 1, "agentCapabilities": {
                "promptCapabilities": {"image": True, "embeddedContext": True}
            }}
        if method == "session/new":
            provider = self.default["active_provider"]
            model = self.default["providers"][provider]["model"]
            self.selection = {"provider": provider, "model": model, "thinking_effort": "off"}
            self.fixture.sessions["native-1"] = self.selection
            return {"sessionId": "native-1", "configOptions": self.options()}
        if method == "session/load":
            self.selection = self.fixture.sessions[params["sessionId"]]
            for kind, message_id, text in self.fixture.transcript:
                self.chunk(kind, message_id, text)
            return {"configOptions": self.options()}
        if method == "session/set_config_option":
            key, value = params["configId"], params["value"]
            self.fixture.writes.append((key, value))
            self.fixture.write_credentials.append(self.env[RELAY_KEY])
            if (key, value) in self.fixture.failures:
                self.fixture.failures.remove((key, value))
                raise GooseError("fixture config refused")
            self.selection[key] = value
            if key == "provider":
                self.selection.update(model="provider-default", thinking_effort="off")
            self.receive(self, {"method": "session/update", "params": {"sessionId": "native-1", "update": {
                "sessionUpdate": "config_option_update", "configOptions": self.options(),
            }}})
            return {"configOptions": self.options()}
        if method == "_goose/unstable/session/extensions/list":
            return {"extensions": []}
        raise AssertionError(method)

    def chunk(self, kind, message_id, text):
        self.receive(self, {"method": "session/update", "params": {"sessionId": "native-1", "update": {
            "sessionUpdate": kind, "messageId": message_id, "content": {"type": "text", "text": text},
        }}})

    def cancel_scope(self, *_args):
        pass

    def close(self, *_args):
        self.closed = True

    def begin(self, _method, params):
        return (1, params)

    def reply(self, _method, _wire, params, _timeout):
        blocks = params["prompt"]
        self.fixture.sent.append((dict(self.selection), self.env[RELAY_KEY], blocks))
        index = len(self.fixture.transcript)
        text = "".join(block["text"] for block in blocks if block["type"] == "text")
        for row in (("user_message_chunk", f"u{index}", text), ("agent_message_chunk", f"a{index}", "fixture reply")):
            self.fixture.transcript.append(row)
            self.chunk(*row)
        return {"stopReason": "end_turn"}


class SwitchingTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(temp)
        self.app = Dashboard(SimpleNamespace(user_dir=root, state_dir=root, model_dir=[], observe=8000,
                                             exe=None, goose=None, port=8338, engine_port=8000))
        self.fixture = SimpleNamespace(connections=[], sessions={}, transcript=[], writes=[], write_credentials=[],
                                       failures=set(), sent=[])
        self.enterContext(patch("goose_chat.Acp", side_effect=lambda _args, _cwd, env, receive:
                                ModelAcp(self.fixture, env, receive)))
        self.app.chat.command = ["fixture"]
        settings = self.app.chat.settings
        self.providers = [
            {"providerId": provider, "providerName": provider, "configured": True, "available": True,
             "models": [{"id": model}]}
            for provider, model in (("openai", "gpt-4o"), ("other", "small"), ("custom_fixture", "image-custom"))
        ]
        settings.provider_defaults = Mock(return_value={"provider": LOCAL_PROVIDER, "model": "", "local": True})
        settings.client = Mock(side_effect=lambda: nullcontext(Mock()))
        settings.providers = Mock(return_value=self.providers)
        settings.read_public = Mock(return_value=None)
        self.app.read_engine = Mock(return_value={"data": [self.card("small")]})
        self.addCleanup(self.app.chat.shutdown)
        self.app.chat_session("small")
        self.wait_for(lambda chat: chat["state"] == "ready")
        self.session = self.app.chat.current

    @staticmethod
    def card(model):
        return {"id": model, "state": "ready", "max_model_len": 4096,
                "capabilities": {"chat": True, "image": False, "audio": False}}

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            chat = self.app.chat.snapshot()
            if chat.get("state") == "failed":
                self.fail(chat.get("error"))
            if predicate(chat):
                return chat
            time.sleep(.01)
        self.fail(self.app.chat.snapshot())

    def send(self, text, **kwargs):
        self.app.chat_action({"session": self.session.id, "text": text, **kwargs}, "prompt")
        return self.wait_for(lambda chat: not chat["busy"])

    def pick(self, provider, model, **kwargs):
        return self.app.model_routes.switch({}, {
            "session": self.session.id, "generation": self.session.generation,
            "provider": provider, "model": model, **kwargs,
        })

    def test_provider_collision_consent_effort_and_provenance(self):
        self.send("original text")
        source = self.session.locator
        local = self.fixture.connections[-1]
        token = self.session.token
        self.assertEqual(local.declaration["name"], LOCAL_PROVIDER)
        self.assertEqual(local.declaration["api_key_env"], RELAY_KEY)
        self.assertNotIn("OPENAI_BASE_URL", local.env)
        self.assertNotIn("OPENAI_API_KEY", local.env)
        self.assertFalse((local.config / "custom_providers/openai.json").exists())
        with self.assertRaisesRegex(GooseError, "Confirm sending"):
            self.pick("openai", "gpt-4o")
        self.assertEqual(self.fixture.writes, [])
        switched = self.pick("openai", "gpt-4o", confirmed=True, effort="high")
        self.assertEqual(self.fixture.writes, [("provider", "openai"), ("model", "gpt-4o"), ("thinking_effort", "high")])
        self.assertEqual(self.fixture.write_credentials, [UNBOUND_RELAY_KEY] * 3)
        self.assertIn("image", switched["attachment_types"])
        self.assertTrue(local.closed)
        self.assertIsNone(self.app.chat.provider_session(token, 0))
        self.assertEqual(self.fixture.connections[-1].env[RELAY_KEY], UNBOUND_RELAY_KEY)
        result = self.send("second turn")
        self.assertEqual(result["messages"][1]["model_selection"]["provider"], LOCAL_PROVIDER)
        self.assertEqual(result["messages"][-1]["model_selection"],
                         {"provider": "openai", "model": "gpt-4o", "effort": "high"})
        self.assertEqual(self.app.chat.saved(self.session.id)["effort"], "high")
        self.assertEqual(self.session.locator, source)
        third = self.pick("other", "small", confirmed=True)
        self.assertEqual(third["attachment_types"], ["text"])

    def test_partial_switch_restores_native_tuple_and_keeps_history(self):
        self.send("first turn")
        source = self.session.locator
        self.fixture.failures = {("model", "gpt-4o")}
        with self.assertRaisesRegex(GooseError, "config refused"):
            self.pick("openai", "gpt-4o", confirmed=True)
        self.assertEqual(self.session.selection().provider, LOCAL_PROVIDER)
        self.assertEqual(self.fixture.sessions["native-1"]["model"], "small")
        self.assertEqual(self.session.locator, source)
        self.assertFalse(self.session.model_blocked)
        self.send("still local")

    def test_failed_restore_requires_reverification(self):
        self.fixture.failures = {("model", "gpt-4o"), ("provider", LOCAL_PROVIDER)}
        with self.assertRaises(GooseError):
            self.pick("openai", "gpt-4o", confirmed=True)
        self.assertTrue(self.session.model_blocked)
        self.assertEqual(self.app.chat.snapshot()["provider"], "openai")
        with self.assertRaisesRegex(GooseError, "ready model"):
            self.send("must stay unsent")

    def test_engine_restart_rotates_token_and_reopens_same_session(self):
        self.send("first turn")
        source = self.session.locator
        token = self.session.token
        with self.app.lock:
            self.app.generation += 1
            self.app.invalidate_local_chat()
        self.app.read_engine.return_value = {"data": [self.card("other-local")]}
        with self.assertRaisesRegex(GooseError, "ready model"):
            self.send("must stay unsent")
        self.assertIsNone(self.app.chat.provider_session(token, self.app.generation))
        with self.assertRaisesRegex(GooseError, "running Radiance model changed"):
            self.pick(LOCAL_PROVIDER, "other-local", local_engine=self.app.generation - 1)
        result = self.pick(LOCAL_PROVIDER, "other-local", local_engine=self.app.generation)
        self.assertEqual(self.session.locator, source)
        self.assertEqual(result["messages"][0]["text"], "first turn")
        self.assertEqual(result["model"], "other-local")
        self.assertNotEqual(self.session.token, token)
        self.assertIs(self.app.chat.provider_session(self.session.token, self.app.generation), self.session)
        self.assertIsNone(self.app.chat.provider_session(token, self.app.generation))

    def test_running_model_shortcut_keeps_external_chats_and_uses_explicit_local_provider(self):
        self.pick("openai", "gpt-4o", confirmed=True)
        with self.assertRaisesRegex(GooseError, "chat or running Radiance model changed"):
            self.pick(LOCAL_PROVIDER, "small", local_engine=self.app.generation)
        with self.assertRaisesRegex(GooseError, "chat opened"):
            self.app.chat_session("small", local_engine=self.app.generation)
        self.assertIs(self.app.chat.current, self.session)
        self.assertEqual(self.session.selection().provider, "openai")
        with self.app.chat.lock:
            self.app.chat.reset()
        self.app.chat.settings.provider_defaults.return_value = {
            "provider": "openai", "model": "gpt-4o", "local": False,
        }
        self.app.chat_session("small", local_engine=self.app.generation)
        chat = self.wait_for(lambda snapshot: snapshot["state"] == "ready")
        self.assertEqual((chat["provider"], chat["model"]), (LOCAL_PROVIDER, "small"))

    def test_images_require_positive_support_and_history_is_gated(self):
        data = base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
        image = {"mimeType": "image/png", "data": data, "name": "image.png"}
        self.pick("other", "small", confirmed=True)
        with self.assertRaises(GooseError):
            self.send("unknown capability", images=[image])
        self.app.chat.settings.read_public.return_value = "https://gateway.example.invalid"
        result = self.pick("openai", "gpt-4o")
        self.assertNotIn("image", result["attachment_types"])
        self.app.chat.settings.read_public.return_value = None
        self.pick("openai", "gpt-4o")
        self.send("describe this", images=[image])
        self.assertEqual(self.fixture.sent[-1][2][-1], {"type": "image", "mimeType": "image/png", "data": data})
        with self.assertRaisesRegex(GooseError, "image in its history"):
            self.pick("other", "small", confirmed=True)

    def test_custom_vision_and_registry_contract(self):
        custom = self.app.chat.settings.custom_providers
        definition = custom.file("custom_fixture")
        definition.parent.mkdir(exist_ok=True)
        definition.write_text(json.dumps({"name": "custom_fixture", "display_name": "Fixture vision",
                                          "base_url": "http://127.0.0.1:1111", "engine": "openai",
                                          "requires_auth": False, "models": [
                                              {"name": "image-custom", "supports_vision": True},
                                          ]}), encoding="utf-8")
        self.session.refresh_provider_registry = Mock(wraps=self.session.refresh_provider_registry)
        result = self.pick("custom_fixture", "image-custom", confirmed=True)
        self.session.refresh_provider_registry.assert_called_once()
        self.assertTrue((self.fixture.connections[-1].config / "custom_providers/custom_fixture.json").exists())
        self.assertIn("image", result["attachment_types"])

    def test_imported_history_requires_confirmed_provider_selection(self):
        identifier = "1" * 32
        self.app.chat.history.save(identifier, "portable", None, None,
                                   [{"id": "1", "role": "user", "text": "Imported"}], needs_provider=True)
        with self.assertRaisesRegex(GooseError, "Choose and confirm"):
            self.app.chat_session(None, saved=identifier)
        with self.assertRaisesRegex(GooseError, "Choose and confirm"):
            self.app.chat_session(None, saved=identifier, provider_selection={
                "local": False, "provider": "openai", "model": "small",
            })
        self.assertEqual(self.app.chat.current.id, self.session.id)


if __name__ == "__main__":
    unittest.main()
