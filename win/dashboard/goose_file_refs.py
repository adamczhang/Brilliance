"""Bounded, metadata-only workspace file references for the Sandbox composer."""

import json
import os
import re
import stat
import unicodedata
from pathlib import Path

from attachments import GooseError


MAX_PATH = 1024
MAX_REFS = 8
MAX_SCANNED = 2048
MAX_RESULTS = 60
UNAVAILABLE = "This workspace path is unavailable or outside the working folder."
DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.IGNORECASE)


def linked(attrs):
    return stat.S_ISLNK(attrs.st_mode) or bool(getattr(attrs, "st_file_attributes", 0) & 0x400)


def relative_parts(path):
    if not isinstance(path, str) or len(path) > MAX_PATH:
        raise GooseError(UNAVAILABLE)
    parts = path.replace("\\", "/").split("/")
    for part in parts:
        if (not part or part in (".", "..") or part.endswith((".", " "))
                or re.search(r'[:*?"<>|]', part) or DEVICE.fullmatch(part.split(".")[0].rstrip())
                or any(unicodedata.category(char).startswith("C") for char in part)):
            raise GooseError(UNAVAILABLE)
    return parts


def contained(workspace, parts, *, directory):
    if workspace is None:
        raise GooseError("Choose a working folder to reference its files.")
    try:
        root = Path(workspace).absolute()
        if root != root.resolve(strict=True) or linked(root.lstat()) or not root.is_dir():
            raise GooseError(UNAVAILABLE)
        current = root
        for part in parts:
            current /= part
            mode = current.lstat()
            if linked(mode):
                raise GooseError(UNAVAILABLE)
        resolved = current.resolve(strict=True)
        kind = stat.S_IFMT(current.lstat().st_mode)
        expected = stat.S_IFDIR if directory else stat.S_IFREG
        allowed = (stat.S_IFDIR, stat.S_IFREG) if directory is None else (expected,)
        if (not resolved.is_relative_to(root) or resolved != current
                or kind not in allowed):
            raise GooseError(UNAVAILABLE)
        return current
    except (OSError, RuntimeError, UnicodeError) as error:
        raise GooseError(UNAVAILABLE) from error


def references(workspace, value):
    if not isinstance(value, list) or len(value) > MAX_REFS:
        raise GooseError(f"Reference up to {MAX_REFS} workspace files per message.")
    refs = []
    for raw in value:
        parts = relative_parts(raw)
        contained(workspace, parts, directory=False)
        refs.append("/".join(parts))
    return list(dict.fromkeys(refs))


def listing(workspace, query):
    if not isinstance(query, str) or len(query) > MAX_PATH:
        raise GooseError(UNAVAILABLE)
    prefix, separator, name = query.replace("\\", "/").rpartition("/")
    parts = relative_parts(prefix) if separator else []
    folder = contained(workspace, parts, directory=True)
    exact = None
    if name:
        # A search prefix may end in a space or dot while the user is typing.
        relative_parts(name + "_")
        try:
            candidate = contained(workspace, relative_parts(query), directory=None)
            exact = {"path": "/".join([*parts, candidate.name]), "directory": candidate.is_dir()}
        except (GooseError, OSError):
            pass
    matches = []
    truncated = False
    try:
        with os.scandir(folder) as entries:
            for count, entry in enumerate(entries):
                if count == MAX_SCANNED:
                    truncated = True
                    break
                if not entry.name.casefold().startswith(name.casefold()):
                    continue
                path = "/".join([*parts, entry.name])
                try:
                    relative_parts(path)
                    attrs = entry.stat(follow_symlinks=False)
                except (OSError, GooseError):
                    continue
                if linked(attrs):
                    continue
                if stat.S_ISDIR(attrs.st_mode):
                    matches.append({"path": path, "directory": True})
                elif stat.S_ISREG(attrs.st_mode):
                    matches.append({"path": path, "directory": False})
    except (OSError, UnicodeError) as error:
        raise GooseError(UNAVAILABLE) from error
    matches.sort(key=lambda item: (not item["directory"], item["path"].casefold(), item["path"]))
    if exact:
        key = os.path.normcase(exact["path"])
        matches = [exact, *(item for item in matches if os.path.normcase(item["path"]) != key)]
    return {"files": matches[:MAX_RESULTS], "truncated": truncated or len(matches) > MAX_RESULTS}


def prompt_text(text, refs):
    if not refs:
        return text
    suffix = "Workspace file references (relative paths):\n" + "\n".join(
        "- " + json.dumps(path, ensure_ascii=False) for path in refs
    )
    return f"{text}\n\n{suffix}" if text else suffix
