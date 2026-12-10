"""Exercise the native Goose settings and the shared Windows credential format."""

import base64
import ctypes
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from attachments import data_url, media_urls, openai_parts
from dashboard import Server
from goose_acp import Acp
from goose_chat import GooseChat
from goose_keyring import GENERIC, GooseKeyring
from goose_settings import MODES, private_environment, safe_config
from history import History


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRSUAAAAASUVORK5CYII="
IMAGE = {"name": "pixel.png", "mimeType": "image/png", "data": PNG}
VIDEO = b"\x00\x00\x00\x18ftypmp42video fixture"
AUDIO = b"RIFF\x00\x00\x00\x00WAVEaudio fixture"
TEXT = b"Attached text fixture ZEBRA-790."


def delete_fixture(store):
    delete = store.credentials.CredDeleteW
    delete.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
    if store.exists() and not delete(store.target, GENERIC, 0):
        raise OSError("Could not remove the test credential.")
    assert not store.exists()


def credential_api():
    store = GooseKeyring(f"Brilliance-test-{secrets.token_hex(8)}")
    assert not store.exists()
    try:
        store.update("TEST_FIRST", "example-日本")
        store.update("TEST_SECOND", "unchanged")
        store.update("TEST_FIRST", "replacement")
        assert store.read_fields() == {"TEST_FIRST": "replacement", "TEST_SECOND": "unchanged"}
        store.update("TEST_FIRST", None)
        assert store.read_fields() == {"TEST_SECOND": "unchanged"}
        store.update("TEST_SECOND", None)
        assert store.exists() and store.read_fields() == {}
    finally:
        delete_fixture(store)
    print("RESULT goose-credential-api pass")


def wait_for(chat, condition):
    limit = time.monotonic() + 25
    while time.monotonic() < limit:
        snapshot = chat.snapshot()
        if snapshot.get("error"):
            raise RuntimeError(snapshot["error"])
        if condition(snapshot):
            return snapshot
        time.sleep(.05)
    raise TimeoutError("Goose did not finish the test operation.")


class FakeProvider(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.end_json({"object": "list", "data": [{"id": "fixture-model", "object": "model"}]})

    def end_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        valid = self.headers.get("Authorization") == f"Bearer {self.server.expected_key}"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if hasattr(self.server, "calls"):
            messages = body["messages"]
            urls = [url for message in messages for url in media_urls(message)]
            self.server.calls.append((self.path, valid, urls == [f"data:image/png;base64,{PNG}"]))
            inputs = [part.get("text", "") for message in messages if message.get("role") == "user"
                      for part in openai_parts(message) if isinstance(part, dict)]
            self.server.media_calls.append((
                [url for message in messages for url in media_urls(message, "video")] == [data_url("video/mp4", VIDEO)],
                [url for message in messages for url in media_urls(message, "audio")] == [data_url("audio/wav", AUDIO)],
                any(TEXT.decode() in item for item in inputs),
                any("brilliance-media:" in item for item in inputs),
            ))
        if valid:
            self.server.received.set()
        if not valid or body.get("model") != getattr(self.server, "model", "fixture-model"):
            self.send_error(401)
            return
        reply = {"id": "fixture", "created": 1, "model": "fixture-model"}
        usage = {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}
        if body.get("stream"):
            data = [
                {**reply, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "Fixture answer"}, "finish_reason": None}]},
                {**reply, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**reply, "object": "chat.completion.chunk", "choices": [], "usage": usage},
            ]
            payload = "".join(f"data: {json.dumps(item)}\n\n" for item in data) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload.encode())
        else:
            self.end_json({**reply, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Fixture answer"}, "finish_reason": "stop"}]})


def native(command, folder):
    store = GooseKeyring()
    # Even a Goose config snapshot can consult its provider secrets. Keep the
    # native fixture out of a Windows account with an existing Goose credential.
    if store.exists():
        print("RESULT goose-native-settings skip Existing standalone Goose credential is present.")
        return
    chat = GooseChat([command], folder / "goose", "http://127.0.0.1:1")
    settings = chat.settings
    start = settings.snapshot("", None)
    assert start["defaults"]["local"] and start["mode"] == "approve" and start["modes"] == MODES
    settings.update({"action": "mode", "mode": "smart_approve"}, None)
    assert settings.snapshot("", None)["mode"] == "smart_approve"
    guard = settings.config.parent / "secrets.yaml"
    guard.write_text("{}", encoding="utf-8")
    try:
        try:
            safe_config(settings.root)
        except ValueError:
            pass
        else:
            raise AssertionError("The plaintext secrets guard did not run.")
    finally:
        guard.unlink()
    print("RESULT goose-native-settings pass")
    port = int(os.environ["RED_SCHED_PORT"])
    with ThreadingHTTPServer(("127.0.0.1", port), FakeProvider) as provider:
        provider.received = threading.Event()
        background = threading.Thread(target=provider.serve_forever)
        background.start()
        fixture_created = False
        try:
            chat.provider_url = f"http://127.0.0.1:{port}"
            chat.bind("fixture-model", "engine-fixture-key", None)
            active = wait_for(chat, lambda status: status["state"] == "ready")
            provider.expected_key = chat.current.token
            chat.action({"session": active["session"], "text": "Say fixture answer."}, "prompt")
            assert provider.received.wait(20), "Goose did not use the local inference token."
            assert wait_for(chat, lambda status: not status["busy"])["messages"][-1]["text"] == "Fixture answer"
            assert provider.expected_key.encode() not in (chat.current.root / "acp/config/config.yaml").read_bytes()
            chat.shutdown()
            print("RESULT goose-native-local-provider pass")
            if store.exists():
                print("RESULT goose-native-keyring skip Existing standalone Goose credential is present.")
                return
            provider.received.clear()
            provider.expected_key = "fixture-provider-key"
            settings.update({"action": "field", "provider": "openai", "key": "OPENAI_BASE_URL",
                             "value": f"http://127.0.0.1:{port}"}, None)
            settings.update({"action": "defaults", "provider": "openai", "model": "fixture-model"}, None)
            store.update("OPENAI_API_KEY", "fixture-provider-key", require_new=True)
            fixture_created = True
            field = next(item for item in settings.snapshot("openai", None)["fields"] if item["key"] == "OPENAI_API_KEY")
            assert field["isSet"] and field["value"] is None
            chat.bind("fixture-model", "", None, local=False, provider="openai")
            active = wait_for(chat, lambda status: status["state"] == "ready")
            chat.action({"session": active["session"], "text": "Say fixture answer."}, "prompt")
            assert provider.received.wait(20), "Goose did not send the keyring key to the fixture."
            complete = wait_for(chat, lambda status: not status["busy"])
            assert complete["messages"][-1]["text"] == "Fixture answer"
            chat.shutdown()
            settings.update({"action": "remove-secret", "provider": "openai", "key": "OPENAI_API_KEY"}, None)
            field = next(item for item in settings.snapshot("openai", None)["fields"] if item["key"] == "OPENAI_API_KEY")
            assert not field["isSet"] and field["value"] is None
            assert not list(folder.rglob("secrets.yaml*")), "Goose created a plaintext secrets file."
            print("RESULT goose-native-keyring pass")
        finally:
            chat.shutdown()
            provider.shutdown()
            background.join()
            if fixture_created:
                delete_fixture(store)


def vision_provider_isolation(command, folder):
    store = GooseKeyring()
    if store.exists():
        print("RESULT goose-vision-provider-isolation skip Existing standalone Goose credential is present.")
        return
    model = "qwen4-35b-a3b"
    engine_key = "fixture-engine-only-key"
    external_key = "fixture-external-keyring-key"
    with (ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider) as engine,
          ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider) as external,
          Server(0) as dashboard):
        for server in (engine, external):
            server.model = model
            server.received = threading.Event()
            server.calls = []
            server.media_calls = []
        engine.expected_key, external.expected_key = engine_key, external_key
        servers = (engine, external, dashboard)
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        chat = GooseChat([command], folder / "goose", f"http://127.0.0.1:{dashboard.server_port}", History(folder))
        dashboard.dashboard = SimpleNamespace(
            chat=chat, connection=lambda timeout: HTTPConnection("127.0.0.1", engine.server_port, timeout=timeout),
            headers=lambda key: {"Authorization": f"Bearer {key}"},
        )
        external_url = f"http://127.0.0.1:{external.server_port}/v1"
        fixture_created = False

        def prompt(active, text, images=()):
            chat.action({"session": active["session"], "text": text, "images": list(images)}, "prompt")
            complete = wait_for(chat, lambda status: not status["busy"])
            assert complete["messages"][-1]["text"] == "Fixture answer"

        try:
            settings = chat.settings
            settings.update({"action": "field", "provider": "openai", "key": "OPENAI_BASE_URL",
                             "value": external_url}, None)
            settings.update({"action": "defaults", "provider": "openai", "model": model}, None)
            store.update("OPENAI_API_KEY", external_key, require_new=True)
            fixture_created = True
            saved_settings = settings.config.read_bytes()
            assert not settings.provider_defaults()["local"]

            # Even with the external endpoint and credential already configured,
            # this explicitly local chat must use its own relay token and endpoint.
            chat.bind(model, engine_key, 4096, vision=True, media=("video", "audio"))
            active = wait_for(chat, lambda status: status["state"] == "ready")
            local_root = chat.current.root / "acp"
            relay_token = chat.current.token
            assert active["accepts_images"]
            prompt(active, "Describe the attached fixture.", (IMAGE,))
            assert engine.calls == [("/v1/chat/completions", True, True)]
            assert not external.calls
            declaration = local_root / "config/custom_providers/openai.json"
            config = declaration.read_bytes()
            assert json.loads(config)["base_url"] == chat.provider_url
            assert all(secret.encode() not in config for secret in (relay_token, external_key, engine_key))
            saved = chat.saved(active["session"])
            assert saved["locator"] and saved["messages"][0]["images"] == [
                {"name": IMAGE["name"], "mimeType": IMAGE["mimeType"]}]
            assert PNG not in json.dumps(saved)
            chat.shutdown()

            # A newly launched ACP process restores the original image from the
            # native session database when the next turn goes through the relay.
            chat.bind(model, engine_key, 4096, record=saved, vision=True, media=("video", "audio"))
            active = wait_for(chat, lambda status: status["state"] == "ready")
            prompt(active, "Refer to the original image.")
            assert engine.calls == [("/v1/chat/completions", True, True)] * 2
            assert not external.calls
            print("RESULT goose-vision-relay-and-resume pass")

            media = [{"name": name, "mimeType": mime, "data": base64.b64encode(data).decode()}
                     for name, mime, data in (("scene.mp4", "video/mp4", VIDEO), ("clip.wav", "audio/wav", AUDIO),
                                              ("notes.txt", "text/plain", TEXT))]
            prompt(active, "Use these media attachments and notes.", media)
            assert engine.media_calls[-1] == (True, True, True, False)
            saved = chat.saved(active["session"])
            chat.shutdown()
            chat.bind(model, engine_key, 4096, record=saved, vision=True, media=("video", "audio"))
            active = wait_for(chat, lambda status: status["state"] == "ready")
            prompt(active, "Review the previous attachments.")
            assert engine.media_calls[-1] == (True, True, True, False)
            chat.shutdown()
            print("RESULT goose-video-audio-text-relay-and-resume pass")

            chat.bind(model, "", None, local=False, provider="openai")
            active = wait_for(chat, lambda status: status["state"] == "ready")
            assert not active["accepts_images"]
            assert not (chat.current.root / "acp/config/custom_providers/openai.json").exists()
            child_env = chat.current.environment(chat.current.root / "acp")
            assert "OPENAI_API_KEY" not in child_env and "OPENAI_BASE_URL" not in child_env
            prompt(active, "Use the external fixture.", [media[-1]])
            chat.shutdown()
            assert external.calls == [("/v1/chat/completions", True, False)]
            assert external.media_calls == [(False, False, True, False)]
            assert len(engine.calls) == 4
            assert settings.config.read_bytes() == saved_settings
            assert not (settings.config.parent / "custom_providers/openai.json").exists()

            # Exercise the same Goose executable outside the app's state tree.
            standalone = folder.parent / "standalone-goose"
            standalone_config = safe_config(standalone) / "config.yaml"
            standalone_config.write_text(json.dumps({
                "active_provider": "openai", "providers": {"openai": {"model": model, "enabled": True, "configured": True}},
                "OPENAI_BASE_URL": external_url, "GOOSE_DISABLE_SESSION_NAMING": True,
            }), encoding="utf-8")
            acp = Acp([command], standalone, private_environment(standalone), lambda *_: None)
            try:
                acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, 15)
                params = {"cwd": str(standalone), "mcpServers": []}
                session_id = acp.request("session/new", params, 25)["sessionId"]
                reply = acp.request("session/prompt", {"sessionId": session_id, "prompt": [
                    {"type": "text", "text": "Standalone fixture."}]}, 25)
                assert reply["stopReason"] == "end_turn"
            finally:
                acp.close()
            assert external.calls == [("/v1/chat/completions", True, False)] * 2
            assert len(engine.calls) == 4
            assert not list(folder.parent.rglob("secrets.yaml*")), "Goose created a plaintext secrets file."
            print("RESULT goose-vision-provider-isolation pass")
        finally:
            chat.shutdown()
            for server in servers:
                server.shutdown()
            if fixture_created:
                delete_fixture(store)


if __name__ == "__main__":
    credential_api()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        native(sys.argv[1], folder / "settings")
        vision_provider_isolation(sys.argv[1], folder / "vision")
