"""Validate Sandbox attachments and map private media references to Radiance parts."""

import base64
import hashlib
import re
from pathlib import PurePosixPath
from urllib.parse import quote

from user_data import atomic_bytes, checked_path


MAX_ATTACHMENTS = 4
MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024
MAX_ATTACHMENT_DATA = 4 * ((MAX_ATTACHMENT_BYTES + 2) // 3)
MAX_TEXT_FILE_BYTES = 64_000
MAX_RELAY_MEDIA_DATA = 32 * 1024 * 1024
ACCEPTED_TYPES = {
    "image": {
        "image/png", "image/jpeg", "image/webp", "image/gif",
    },
    "video": {
        "video/mp4", "video/webm", "video/quicktime", "video/x-matroska",
    },
    "audio": {
        "audio/wav", "audio/x-wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/mp4", "audio/x-m4a",
    },
    "text": {
        "text/plain", "text/markdown", "text/csv", "text/tab-separated-values", "application/json",
    },
}
MEDIA_REF = re.compile(r"\[\[brilliance-media:([0-9a-f]{32})\]\]")
MEDIA_ERROR = "Choose a supported image, video, audio, or UTF-8 text file."
GOOSE_IMAGE_ERROR = "Goose did not forward all attached images. Start a new chat and try again."
GOOSE_MEDIA_ERROR = "Goose did not forward all attached media. Start a new chat and try again."


class GooseError(ValueError):
    pass


def valid_signature(mime, data):
    riff = data.startswith(b"RIFF")
    bmff = data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide")
    ebml = data.startswith(b"\x1a\x45\xdf\xa3")
    wave = riff and data[8:12] == b"WAVE"
    return {
        "image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": data.startswith(b"\xff\xd8\xff"),
        "image/webp": riff and data[8:12] == b"WEBP",
        "image/gif": data.startswith((b"GIF87a", b"GIF89a")),
        "video/mp4": bmff, "video/quicktime": bmff,
        "video/webm": ebml, "video/x-matroska": ebml,
        "audio/wav": wave, "audio/x-wav": wave,
        "audio/mpeg": data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xff and data[1] & 0xe0 == 0xe0),
        "audio/flac": data.startswith(b"fLaC"),
        "audio/ogg": data.startswith(b"OggS"),
        "audio/mp4": bmff, "audio/x-m4a": bmff,
    }.get(mime, False)


def prompt_attachments(value, allowed):
    if not isinstance(value, list) or len(value) > MAX_ATTACHMENTS:
        raise GooseError(f"Attach up to {MAX_ATTACHMENTS} files per message.")
    files = []
    total = 0
    for file in value:
        if not isinstance(file, dict):
            raise GooseError(MEDIA_ERROR)
        name, mime, encoded = (file.get(key) for key in ("name", "mimeType", "data"))
        kind = next((kind for kind, types in ACCEPTED_TYPES.items() if isinstance(mime, str) and mime in types), "")
        if not kind or not isinstance(encoded, str) or not encoded:
            raise GooseError(MEDIA_ERROR)
        if kind not in allowed:
            raise GooseError(f"This Sandbox session cannot accept {kind} attachments.")
        if len(encoded) > MAX_ATTACHMENT_DATA:
            raise GooseError("Attached files must total 4 MiB or less per message.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise GooseError(MEDIA_ERROR) from error
        total += len(data)
        if total > MAX_ATTACHMENT_BYTES:
            raise GooseError("Attached files must total 4 MiB or less per message.")
        if kind == "text":
            if len(data) > MAX_TEXT_FILE_BYTES:
                raise GooseError("Text attachments must be 64,000 bytes or less per file.")
            try:
                text = data.decode("utf-8-sig")
            except UnicodeError as error:
                raise GooseError("Save text attachments as UTF-8.") from error
            if "\0" in text:
                raise GooseError("Choose a UTF-8 text file.")
        elif not valid_signature(mime, data):
            raise GooseError(MEDIA_ERROR)
        else:
            text = ""
        name = PurePosixPath(name.replace("\\", "/")).name if isinstance(name, str) else ""
        name = "".join(char for char in name if char.isprintable()).strip()
        files.append({"name": name[:180] or "Attachment", "mimeType": mime, "kind": kind, "data": data, "text": text})
    return files


def data_url(mime, data):
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def image_digest(url):
    return hashlib.sha256(url.encode("utf-8")).digest()


def openai_parts(message):
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content if isinstance(content, list) else []


def media_urls(message, kind="image"):
    field = f"{kind}_url"
    for part in openai_parts(message):
        if isinstance(part, dict) and part.get("type") == field:
            resource = part.get(field)
            if isinstance(resource, dict) and isinstance(resource.get("url"), str):
                yield resource["url"]


def acp_attachment(file):
    if file["kind"] == "image":
        return {"type": "image", "mimeType": file["mimeType"], "data": base64.b64encode(file["data"]).decode("ascii")}
    return {"type": "resource", "resource": {
        "uri": "attachment:///" + quote(file["name"]), "mimeType": file["mimeType"], "text": file["text"],
    }}


def save_media(folder, file, ref):
    folder = checked_path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_bytes(checked_path(folder, ref), file["data"])
    return {"type": "text", "text": f"[[brilliance-media:{ref}]]"}


def historical_media(messages):
    """Identify media carried by native context using the saved labels and replay blocks."""
    kinds = set()
    for message in messages:
        if message.get("context_retired"):
            continue
        if message.get("images"):
            kinds.add("image")
        for key, field in (("attachments", "kind"), ("blocks", "type")):
            for item in message.get(key, ()):
                if isinstance(item, dict) and item.get(field) in ("image", "audio", "video"):
                    kinds.add(item[field])
    return kinds


def restore_media(messages, folder, refs, allowed, *, legacy=None):
    """Expand references in user messages only, including history and tool follow-ups."""
    remaining = MAX_RELAY_MEDIA_DATA
    latest = ()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        seen, parts = [], []
        for part in openai_parts(message):
            text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
            if not isinstance(text, str):
                parts.append(part)
                continue
            position = 0
            for match in MEDIA_REF.finditer(text):
                ref = match.group(1)
                attachment = refs.get(ref)
                if attachment is None:
                    continue
                kind = attachment["kind"]
                if kind not in allowed:
                    raise GooseError(f"The loaded Radiance model does not accept {kind} from this chat.")
                try:
                    path = checked_path(folder, ref)
                    if not path.is_file() and legacy:
                        path = checked_path(legacy, ref)
                    with path.open("rb") as stream:
                        data = stream.read(MAX_ATTACHMENT_BYTES + 1)
                except (OSError, ValueError) as error:
                    raise GooseError("A saved media attachment is unavailable. Start a new chat to continue.") from error
                size, digest = attachment.get("size"), attachment.get("sha256")
                if (not data or len(data) > MAX_ATTACHMENT_BYTES or (size is not None and size != len(data))
                        or (digest is not None and digest != hashlib.sha256(data).hexdigest())):
                    raise GooseError("A saved media attachment is invalid. Start a new chat to continue.")
                remaining -= 4 * ((len(data) + 2) // 3)
                if remaining < 0:
                    raise GooseError("Saved media exceeds the request limit. Start a new chat to continue.")
                if match.start() > position:
                    parts.append({"type": "text", "text": text[position:match.start()]})
                field = f"{kind}_url"
                parts.append({"type": field, field: {"url": data_url(attachment["mimeType"], data)}})
                position = match.end()
                seen.append(ref)
            if position < len(text):
                parts.append({"type": "text", "text": text[position:]})
        if seen:
            message["content"] = parts
        latest = tuple(seen)
    return latest
