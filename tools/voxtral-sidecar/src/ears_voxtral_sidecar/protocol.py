"""Wire format of the ears-voxtral/1 sidecar protocol.

One connection carries at most one stream. Every frame is

    u32 big-endian length N | u8 kind | N-1 payload bytes

``kind`` is ``J`` (0x4A, UTF-8 JSON object) or ``A`` (0x41, mono PCM as
little-endian float32 at the sample rate given in ``open``). Frames larger than
``MAX_FRAME`` are a protocol error. See README.md for the message catalogue.
"""

from __future__ import annotations

import asyncio
import json
import struct
from typing import Any

PROTOCOL = "ears-voxtral/1"
KIND_JSON = 0x4A  # 'J'
KIND_AUDIO = 0x41  # 'A'
MAX_FRAME = 1 << 20  # 1 MiB, about 5.4 s of 48 kHz float32 audio

_HEADER = struct.Struct(">I")


class ProtocolError(Exception):
    """Malformed or out-of-order input; the stream is failed explicitly."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def encode_frame(kind: int, payload: bytes) -> bytes:
    if kind not in (KIND_JSON, KIND_AUDIO):
        raise ValueError(f"unknown frame kind {kind:#x}")
    size = len(payload) + 1
    if size > MAX_FRAME:
        raise ValueError(f"frame of {size} bytes exceeds {MAX_FRAME}")
    return _HEADER.pack(size) + bytes([kind]) + payload


def encode_json(message: dict[str, Any]) -> bytes:
    return encode_frame(KIND_JSON, json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode())


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    """Return (kind, payload), or None on a clean EOF between frames."""
    try:
        header = await reader.readexactly(_HEADER.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise ProtocolError("bad_frame", "connection closed inside a frame header") from exc
    (size,) = _HEADER.unpack(header)
    if size < 1 or size > MAX_FRAME:
        raise ProtocolError("bad_frame", f"frame length {size} outside 1..{MAX_FRAME}")
    try:
        body = await reader.readexactly(size)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("bad_frame", "connection closed inside a frame") from exc
    kind = body[0]
    if kind not in (KIND_JSON, KIND_AUDIO):
        raise ProtocolError("bad_frame", f"unknown frame kind {kind:#x}")
    return kind, body[1:]


def decode_json(payload: bytes) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("bad_json", f"invalid JSON frame: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise ProtocolError("bad_json", "JSON frame must be an object with a string 'type'")
    return value


def request_id(message: dict[str, Any]) -> int:
    """`id` of flush/drain: a non-negative integer echoed in the reply."""
    value = message.get("id", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= 1 << 63:
        raise ProtocolError("bad_request", f"{message['type']}.id must be an integer in 0..2^63")
    return value
