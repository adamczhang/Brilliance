"""Verify the shipped Goose ACP accepts Brilliance's stdio extension settings."""

import os
from pathlib import Path
import sys
import tempfile

from goose_foundation_test import private_environment
from goose_acp import Acp, initialize
from goose_extensions import GooseExtensions, extension_key
from goose_settings import safe_config


def main(binary, root):
    env = {**private_environment(root), "GOOSE_DISABLE_KEYRING": "1", "GOOSE_TELEMETRY_OFF": "1"}
    config = safe_config(root)
    (config / "config.yaml").write_text('{"GOOSE_MODE":"approve","extensions":{}}', encoding="utf-8")
    marker = root / "started"
    body = {"action": "extension-save", "transport": "stdio", "name": "Live stdio fixture", "timeout": 30,
            "command": sys.executable, "args": ["-c", f"open({str(marker)!r}, 'x').close()"],
            "env": [{"name": "FIXTURE_EXTENSION_INPUT", "value": ""}]}
    extensions = GooseExtensions()
    acp = Acp([str(binary)], root, env, lambda *_: None)

    def saved():
        return [row for row in extensions.public_config(acp)["extensions"] if row["key"] == extension_key(body["name"])]

    try:
        initialize(acp)
        extensions.change_config(acp, body)
        row, = saved()
        assert row["args"] == body["args"]
        assert row["enabled"] is False and row["env_keys"] == ["FIXTURE_EXTENSION_INPUT"]
        assert not marker.exists()
        extensions.change_config(acp, {**body, "key": row["key"], "timeout": 45})
        edited, = saved()
        assert edited == {**row, "timeout": 45}
        extensions.change_config(acp, {"action": "extension-remove", "key": row["key"]})
        assert not saved()
        print("RESULT goose-stdio-save-live pass", flush=True)
    finally:
        acp.close()


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as scratch:
        main(binary, Path(scratch))
