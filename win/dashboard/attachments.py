"""Validate local images before handing a turn to µPi."""

import base64


MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
IMAGE_ERROR = "Attach PNG, JPEG, WebP or GIF images only."


def valid_signature(mime, data):
    # Reject truncated containers even when the magic bytes match. The
    # composer also decodes each image before submitting the turn.
    if mime == "image/png":
        return (data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") and b"IDAT" in data
                and b"\0\0\0\0IEND\xaeB\x60\x82" in data)
    if mime == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff") and b"\xff\xda" in data and b"\xff\xd9" in data
    if mime == "image/webp":
        return (data.startswith(b"RIFF") and data[8:12] == b"WEBP" and data[12:16] in (b"VP8 ", b"VP8L", b"VP8X")
                and 12 < int.from_bytes(data[4:8], "little") <= len(data) - 8)
    if mime == "image/gif":
        # A frame descriptor after the logical screen, then a block terminator and trailer.
        frame = data.find(b"\x2c", 13)
        return data.startswith((b"GIF87a", b"GIF89a")) and frame >= 0 and data.find(b"\x00\x3b", frame + 10) >= 0
    return False


def image_urls(value):
    """Accept inline images only. Never resolve a URL or open a client-supplied path."""
    if not isinstance(value, list) or len(value) > MAX_IMAGES:
        raise ValueError(f"Attach up to {MAX_IMAGES} images per message.")
    total = 0
    for url in value:
        if not isinstance(url, str) or not url.startswith("data:image/"):
            raise ValueError(IMAGE_ERROR)
        mime, marker, encoded = url[5:].partition(";base64,")
        if not marker:
            raise ValueError(IMAGE_ERROR)
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError(IMAGE_ERROR) from error
        if not valid_signature(mime, data):
            raise ValueError(IMAGE_ERROR)
        total += len(data)
        if total > MAX_IMAGE_BYTES:
            raise ValueError("Attached images must total 4 MiB or less per message.")
    return value
