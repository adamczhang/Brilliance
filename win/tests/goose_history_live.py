"""Round-trip real native sessions with the Goose ACP executable from a package."""

import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from uuid import uuid4

from goose_foundation_test import GooseChat, History, wait_for
from goose_acp import PREFIX
from goose_session_transfer import Transfers
from goose_sessions_store import Locator
from goose_settings import safe_config
from user_data import atomic_bytes


TITLE = "Goose transfer fixture"
ROWS = [
    {"id": name, "role": role, "created": 1700000000 + index,
     "content": [{"type": "text", "text": message}], "metadata": metadata}
    for index, (name, role, message, metadata) in enumerate((
        ("user-1", "user", "Round-trip question", {"userVisible": True, "agentVisible": True}),
        ("assistant-1", "assistant", "Round-trip reply", {"userVisible": True, "agentVisible": True}),
        ("summary-1", "assistant", "Retained context",
         {"userVisible": False, "agentVisible": True, "compactionSummary": True}),
    ))
]


def seed(chat, folder):
    """Supply a native session independently of the product transfer adapter."""
    chat_id = uuid4().hex
    with chat.stores.bind(chat_id=chat_id, store_id=chat_id):
        config = safe_config(chat.stores.store(chat_id))
        atomic_bytes(config / "config.yaml", b'{"GOOSE_MODE":"approve","extensions":{}}')
        source = {"id": "fixture", "name": TITLE, "working_dir": str(folder),
                  "created_at": "2023-11-14T22:13:20Z", "updated_at": "2023-11-14T22:13:23Z",
                  "user_set_name": True, "session_type": "user", "goose_mode": "approve",
                  "extension_data": {}, "message_count": len(ROWS), "conversation": ROWS}
        with chat.store_client(chat_id) as acp:
            result = acp.request(PREFIX + "session/import", {"input": json.dumps(source)}, 15)
        locator = Locator(chat_id, result["sessionId"])
        chat.history.save(chat_id, "fixture-model", None, locator, [], title=TITLE)
    return chat_id


def run(executable, folder):
    chat = GooseChat([str(executable)], folder / "goose", "http://127.0.0.1:1", History(folder))
    transfers = Transfers(chat)
    environment = chat.settings.environment
    with patch.object(chat.settings, "environment", side_effect=lambda root: {
        **environment(root), "GOOSE_DISABLE_KEYRING": "1", "GOOSE_TELEMETRY_OFF": "1",
    }):
        try:
            for format in ("brilliance", "goose", "legacy-brilliance"):
                initial = seed(chat, folder)
                exported = transfers.export(initial, format.split("-")[-1], False)
                content = exported["content"]
                if format == "legacy-brilliance":
                    old = json.loads(content)
                    for row in old["goose"]["conversation"]:
                        row["metadata"] = {
                            {"userVisible": "user_visible", "agentVisible": "agent_visible",
                             "compactionSummary": "compaction_summary"}[key]: value
                            for key, value in row["metadata"].items()
                        }
                    content = json.dumps(old)
                chat.delete(initial)
                assert all(row["id"] != initial for row in chat.saved())
                wait_for(lambda: {"clean": not chat.history.cleanup_keys()}, lambda value: value["clean"])
                body = {"format": "json", "content": content, "includeMedia": False}
                preview = transfers.import_request(body, preview=True)
                assert preview["hiddenContext"] == 1
                result = transfers.import_request({**body, "fingerprint": preview["fingerprint"]}, preview=False)
                restored = chat.saved(result["id"])
                assert restored["id"] != initial and restored["title"] == TITLE and result["resumable"]
                assert [row["text"] for row in restored["messages"]] == [
                    "Round-trip question", "Round-trip reply",
                ]
                locator = Locator.read(restored["locator"])
                with chat.stores.bind(store_id=locator.store_id):
                    native = json.loads(transfers.native_export(locator))
                assert [row["content"] for row in native["conversation"]] == [row["content"] for row in ROWS]
                for actual, expected in zip(native["conversation"], ROWS, strict=True):
                    assert all(actual["metadata"][key] is value for key, value in expected["metadata"].items())
                print(f"RESULT goose-transfer-{format}-live pass", flush=True)
        finally:
            chat.shutdown()


if __name__ == "__main__":
    assert os.environ["GOOSE_DISABLE_KEYRING"] == "1"
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as scratch:
        run(binary, Path(scratch))
