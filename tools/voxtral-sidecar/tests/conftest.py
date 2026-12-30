from __future__ import annotations

import asyncio
import contextlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from ears_voxtral_sidecar.protocol import KIND_AUDIO, KIND_JSON, encode_frame, encode_json, read_frame
from ears_voxtral_sidecar.server import ServerConfig, SidecarServer


class Client:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer

    async def send(self, msg: dict) -> None:
        self.writer.write(encode_json(msg))
        await self.writer.drain()

    async def audio(self, samples: np.ndarray) -> None:
        self.writer.write(encode_frame(KIND_AUDIO, samples.astype("<f4").tobytes()))
        await self.writer.drain()

    async def raw(self, data: bytes) -> None:
        self.writer.write(data)
        await self.writer.drain()

    async def recv(self, timeout: float = 5.0) -> dict | None:
        frame = await asyncio.wait_for(read_frame(self.reader), timeout)
        if frame is None:
            return None
        kind, payload = frame
        assert kind == KIND_JSON
        return json.loads(payload)

    async def until(self, mtype: str, timeout: float = 10.0) -> list[dict]:
        """Collect messages up to and including the first of type mtype."""
        out = []
        while True:
            msg = await self.recv(timeout)
            assert msg is not None, f"EOF before {mtype}; got {out}"
            out.append(msg)
            if msg["type"] == mtype:
                return out
            if msg["type"] == "error" and mtype != "error":
                raise AssertionError(f"error before {mtype}: {msg}")

    async def close(self) -> None:
        self.writer.close()
        with contextlib.suppress(Exception):
            await self.writer.wait_closed()


@contextlib.asynccontextmanager
async def running(backend, **cfg):
    tmp = tempfile.mkdtemp(prefix="vxs-")
    sock = str(Path(tmp) / "s.sock")
    await backend.start()
    server = SidecarServer(backend, ServerConfig(**cfg))
    endpoint = await server.listen(f"unix:{sock}")

    async def connect() -> Client:
        reader, writer = await asyncio.open_unix_connection(sock)
        client = Client(reader, writer)
        hello = await client.recv()
        assert hello["type"] == "hello" and hello["protocol"] == "ears-voxtral/1"
        return client

    try:
        yield server, connect, endpoint
    finally:
        await server.close()
        await backend.close()


def voiced(seconds: float, rate: int = 16000) -> np.ndarray:
    return np.full(int(seconds * rate), 0.1, dtype=np.float32)


def silence(seconds: float, rate: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.float32)


def frame_header(size: int, kind: int) -> bytes:
    return struct.pack(">I", size) + bytes([kind])
