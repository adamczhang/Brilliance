"""Verified audio and video ownership for conversation branches."""

import hashlib
import base64
from urllib.parse import quote

from attachments import (MAX_ATTACHMENT_BYTES, MEDIA_REF, GooseError, valid_signature)
from goose_sessions_store import valid_id
from user_data import atomic_bytes, checked_path


def media_labels(messages):
    return {item["ref"]: item for row in messages for item in row.get("attachments", [])
            if item.get("kind") in ("audio", "video") and valid_id(item.get("ref"))}


def row_refs(row):
    if row["role"] != "user":
        return set()
    return {ref for block in row["content"] if block.get("type") == "text"
            for ref in MEDIA_REF.findall(block.get("text", ""))}


def native_refs(rows):
    return set().union(*(row_refs(row) for row in rows))


def read_media(stores, owner, ref, label):
    path = stores.chat_root(owner, "attachments", ref)
    if not path.is_file():
        path = stores.chat_root(owner, "acp", "attachments", ref)
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_ATTACHMENT_BYTES + 1)
    except OSError as error:
        raise GooseError("A saved audio or video attachment is unavailable.") from error
    digest = hashlib.sha256(data).hexdigest()
    if (not data or len(data) > MAX_ATTACHMENT_BYTES or label.get("size", len(data)) != len(data)
            or label.get("sha256", digest) != digest or not valid_signature(label.get("mimeType"), data)):
        raise GooseError("A saved audio or video attachment failed verification.")
    return {**label, "size": len(data), "sha256": digest}, data


def copy_media(stores, source, target, messages, refs):
    labels = media_labels(messages)
    if not refs <= labels.keys():
        raise GooseError("Some retained audio or video has no verified attachment record.")
    for ref in sorted(refs):
        label, data = read_media(stores, source, ref, labels[ref])
        path = stores.chat_root(target, "attachments", ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(path, data)
        labels[ref].update(label)


def release_media(stores, owner, refs):
    for ref in refs:
        if valid_id(ref):
            stores.chat_root(owner, "attachments", ref).unlink(missing_ok=True)
            stores.chat_root(owner, "acp", "attachments", ref).unlink(missing_ok=True)


def reuse_inputs(stores, owner, row, message):
    """Reconstitute original prompt attachments for normal prompt validation."""
    images = iter(message.get("images", []))
    labels = media_labels([message])
    texts = {f"--- Resource: attachment:///{quote(item['name'])} ---\n": item
             for item in message.get("attachments", []) if item.get("kind") == "text"}
    seen_text = set()
    files = []
    for block in row["content"]:
        kind = block.get("type")
        if kind == "image":
            image = next(images, {})
            files.append({"kind": "image", "mimeType": block.get("mimeType"), "data": block.get("data"),
                          "name": image.get("name", "Image")})
        elif kind == "text":
            text = block.get("text", "")
            for ref in MEDIA_REF.findall(text):
                label = labels.get(ref)
                if not label:
                    raise GooseError("An original audio or video attachment has no verified record.")
                label, data = read_media(stores, owner, ref, label)
                files.append({"kind": label["kind"], "name": label["name"], "mimeType": label["mimeType"],
                              "data": base64.b64encode(data).decode("ascii")})
            header = text.partition("\n")[0] + "\n"
            if header in texts and text.endswith("\n---\n"):
                label = texts[header]
                seen_text.add(header)
                raw = text[len(header):-5].encode("utf-8")
                files.append({"kind": "text", "name": label["name"], "mimeType": label["mimeType"],
                              "data": base64.b64encode(raw).decode("ascii")})
    if seen_text != texts.keys():
        raise GooseError("An original text attachment cannot be verified. Clear its attachment selection to edit.")
    return files
