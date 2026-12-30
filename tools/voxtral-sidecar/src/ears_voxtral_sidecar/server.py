"""asyncio server for the ears-voxtral/1 protocol (one stream per connection)."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backends.base import SAMPLE_RATE, Backend, BackendStream
from .protocol import (
    KIND_AUDIO,
    KIND_JSON,
    PROTOCOL,
    ProtocolError,
    decode_json,
    encode_json,
    read_frame,
    request_id,
)

log = logging.getLogger("ears_voxtral_sidecar")

OPEN_TIMEOUT_S = 10.0
MIN_RATE, MAX_RATE = 8_000, 96_000


@dataclass
class ServerConfig:
    max_streams: int = 8
    max_backlog_s: float = 8.0
    token: str | None = None
    out_queue: int = 4096  # events per connection before the client counts as stalled


class Resampler:
    """Stateful resampler to 16 kHz that keeps its delay line across flushes."""

    def __init__(self, rate: int):
        self.rate = rate
        self._stream = None
        if rate != SAMPLE_RATE:
            import soxr

            self._stream = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")

    def push(self, samples: np.ndarray, last: bool = False) -> np.ndarray:
        if self._stream is None:
            return samples
        return self._stream.resample_chunk(samples, last=last)


class _Events:
    """StreamEvents implementation that serialises backend events for one connection."""

    def __init__(self, conn: "_Connection"):
        self._conn = conn

    def text(self, delta: str, t: float | None) -> None:
        msg: dict[str, Any] = {"type": "text", "delta": delta}
        if t is not None:
            msg["t"] = round(t, 3)
        self._conn.send(msg)

    def flushed(self, request_id: int, text: str) -> None:
        self._conn.send({"type": "flushed", "id": request_id, "text": text})

    def drained(self, request_id: int, text: str) -> None:
        self._conn.send({"type": "drained", "id": request_id, "text": text})
        self._conn.finish()

    def failed(self, code: str, message: str) -> None:
        self._conn.fail(code, message)


class _Connection:
    def __init__(self, server: "SidecarServer", reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.server = server
        self.reader = reader
        self.writer = writer
        # Unbounded so the terminal sentinel always fits; send() enforces the limit.
        self.out: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.stream: BackendStream | None = None
        self.closed = False
        self.terminal = False  # drain requested
        self.failed = False
        self.serve_exited = asyncio.Event()
        self.done = asyncio.Event()

    def send(self, msg: dict[str, Any]) -> None:
        if self.closed:
            return
        if self.out.qsize() >= self.server.config.out_queue:
            self.fail("client_stalled", "client is not reading sidecar events")
            return
        self.out.put_nowait(encode_json(msg))

    def finish(self) -> None:
        """Normal end (after drained): flush queued frames, then close."""
        if self.closed:
            return
        self.closed = True
        self._release()
        self.out.put_nowait(None)
        self.done.set()

    def fail(self, code: str, message: str) -> None:
        if self.closed:
            return
        log.warning("stream failed: %s: %s", code, message)
        self.failed = True
        self.out.put_nowait(encode_json({"type": "error", "code": code, "message": message}))
        self.closed = True
        if self.stream is not None:
            self.stream.cancel()
        self._release()
        self.out.put_nowait(None)
        self.done.set()

    def abort(self) -> None:
        """Peer went away: cancel immediately and free the slot."""
        if self.stream is not None and not self.closed:
            self.stream.cancel()
        self.closed = True
        self._release()
        self.done.set()

    def _release(self) -> None:
        if self.stream is not None:
            self.server._release(self)
            self.stream = None


class SidecarServer:
    def __init__(self, backend: Backend, config: ServerConfig):
        self.backend = backend
        self.config = config
        self._active: set[_Connection] = set()  # connections holding a stream slot
        self._conns: set[_Connection] = set()
        self._servers: list[asyncio.AbstractServer] = []
        self.started_at = time.time()

    def hello(self) -> dict[str, Any]:
        info = dict(self.backend.info())
        info.update(
            type="hello",
            protocol=PROTOCOL,
            sample_rate=SAMPLE_RATE,
            languages=[],
            max_streams=self.config.max_streams,
            active_streams=len(self._active),
            auth=self.config.token is not None,
        )
        return info

    async def listen(self, endpoint: str) -> str:
        """Listen on ``unix:/path`` or ``tcp:host:port``; return the bound endpoint."""
        if endpoint.startswith("unix:"):
            path = Path(endpoint[5:])
            if path.exists() and stat.S_ISSOCK(path.stat().st_mode):
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            old = os.umask(0o177)
            try:
                srv = await asyncio.start_unix_server(self._handle, path=str(path))
            finally:
                os.umask(old)
            os.chmod(path, 0o600)
            self._servers.append(srv)
            return f"unix:{path}"
        if endpoint.startswith("tcp:"):
            host, _, port = endpoint[4:].rpartition(":")
            if host not in ("127.0.0.1", "::1", "localhost") and self.config.token is None:
                raise SystemExit("refusing a non-loopback TCP listener without --token")
            srv = await asyncio.start_server(self._handle, host=host.strip("[]"), port=int(port))
            self._servers.append(srv)
            sock = srv.sockets[0].getsockname()
            return f"tcp:{host}:{sock[1]}"
        raise SystemExit(f"unsupported endpoint {endpoint!r} (use unix:/path or tcp:host:port)")

    async def close(self) -> None:
        for srv in self._servers:
            srv.close()
        for conn in list(self._conns):
            conn.abort()
            conn.writer.close()
        for srv in self._servers:
            await srv.wait_closed()

    def _release(self, conn: _Connection) -> None:
        self._active.discard(conn)

    async def _writer(self, conn: _Connection) -> None:
        try:
            while True:
                frame = await conn.out.get()
                if frame is None:
                    break
                conn.writer.write(frame)
                await conn.writer.drain()
            if conn.failed and conn.writer.can_write_eof():
                # Half-close and discard what the peer still sends, so its
                # pending writes do not fail before it has read the error.
                conn.writer.write_eof()
                await conn.serve_exited.wait()  # the reader is ours now
                try:
                    async with asyncio.timeout(2.0):
                        while await conn.reader.read(65536):
                            pass
                except (TimeoutError, ConnectionError, OSError):
                    pass
        except (ConnectionError, OSError):
            conn.abort()
        finally:
            try:
                conn.writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = _Connection(self, reader, writer)
        self._conns.add(conn)
        writer_task = asyncio.create_task(self._writer(conn))
        conn.send(self.hello())
        try:
            await self._serve(conn)
        except ProtocolError as exc:
            conn.fail(exc.code, exc.message)
        except (ConnectionError, OSError, asyncio.IncompleteReadError):
            conn.abort()
        except Exception as exc:  # noqa: BLE001
            log.exception("connection handler failed")
            conn.fail("internal_error", f"{type(exc).__name__}: {exc}")
        finally:
            conn.serve_exited.set()
            if not conn.closed:
                conn.abort()
            if not writer_task.done():
                conn.out.put_nowait(None)
            try:
                await writer_task
            except asyncio.CancelledError:
                pass
            self._conns.discard(conn)

    async def _serve(self, conn: _Connection) -> None:
        try:
            frame = await asyncio.wait_for(read_frame(conn.reader), OPEN_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise ProtocolError("timeout", "no open/status request within 10 s") from None
        if frame is None:
            return
        kind, payload = frame
        if kind != KIND_JSON:
            raise ProtocolError("bad_request", "first frame must be a JSON open or status request")
        msg = decode_json(payload)
        self._authorize(msg)
        if msg["type"] == "status":
            status = self.hello()
            status["type"] = "status"
            status["uptime_s"] = round(time.time() - self.started_at, 1)
            conn.send(status)
            conn.finish()
            return
        if msg["type"] != "open":
            raise ProtocolError("bad_request", f"expected open, got {msg['type']!r}")
        rate = msg.get("sample_rate", SAMPLE_RATE)
        if isinstance(rate, bool) or not isinstance(rate, int) or not MIN_RATE <= rate <= MAX_RATE:
            raise ProtocolError("bad_request", f"sample_rate must be an integer in {MIN_RATE}..{MAX_RATE}")
        if msg.get("language") not in (None, "", "auto"):
            raise ProtocolError(
                "unsupported", f"backend {self.backend.name} cannot force a language ({msg['language']!r})"
            )
        if len(self._active) >= self.config.max_streams:
            raise ProtocolError("busy", f"all {self.config.max_streams} streams are in use")
        admission = getattr(self.backend, "admission_error", None)
        reason = admission() if admission else None
        if reason:
            raise ProtocolError("memory_limit", reason)
        resampler = Resampler(rate)
        conn.stream = self.backend.open_stream(_Events(conn), asyncio.get_running_loop())
        self._active.add(conn)
        conn.send({"type": "opened", "sample_rate": rate, "max_backlog_s": self.config.max_backlog_s})
        max_backlog = int(self.config.max_backlog_s * SAMPLE_RATE)
        while not conn.closed:
            read = asyncio.ensure_future(read_frame(conn.reader))
            waiter = asyncio.ensure_future(conn.done.wait())
            await asyncio.wait({read, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if not read.done():
                # Stream ended (drained or failed) while the peer was idle.
                read.cancel()
                waiter.cancel()
                return
            waiter.cancel()
            frame = read.result()
            if frame is None:
                # Peer closed its side: abort, also during a drain. A client
                # that gave up must not keep a slot busy decoding its backlog.
                if not conn.closed:
                    conn.abort()
                return
            kind, payload = frame
            if conn.closed:
                return
            if kind == KIND_AUDIO:
                if conn.terminal:
                    raise ProtocolError("after_drain", "audio after drain")
                if len(payload) % 4:
                    raise ProtocolError("bad_audio", "audio payload is not a whole number of float32 samples")
                samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
                if not np.isfinite(samples).all():
                    raise ProtocolError("bad_audio", "audio contains NaN or infinity")
                out = resampler.push(samples)
                if out.size:
                    conn.stream.push(out)
                if conn.stream.backlog_samples() > max_backlog:
                    raise ProtocolError(
                        "backlog_exceeded",
                        f"more than {self.config.max_backlog_s} s of audio queued; the backend is not keeping up",
                    )
                continue
            msg = decode_json(payload)
            mtype = msg["type"]
            if mtype == "flush":
                if conn.terminal:
                    raise ProtocolError("after_drain", "flush after drain")
                conn.stream.flush(request_id(msg))
            elif mtype == "drain":
                if conn.terminal:
                    raise ProtocolError("after_drain", "second drain")
                rid = request_id(msg)
                tail = resampler.push(np.zeros(0, dtype=np.float32), last=True)
                if tail.size:
                    conn.stream.push(tail)
                conn.terminal = True
                conn.stream.drain(rid)
            elif mtype == "cancel":
                conn.abort()
                return
            elif mtype == "ping":
                conn.send({"type": "pong", "id": msg.get("id"), "backlog_s": conn.stream.backlog_samples() / SAMPLE_RATE})
            else:
                raise ProtocolError("bad_request", f"unknown message type {mtype!r}")

    def _authorize(self, msg: dict[str, Any]) -> None:
        if self.config.token is None:
            return
        token = msg.get("token")
        if not isinstance(token, str) or not hmac.compare_digest(token, self.config.token):
            raise ProtocolError("unauthorized", "missing or wrong token")
