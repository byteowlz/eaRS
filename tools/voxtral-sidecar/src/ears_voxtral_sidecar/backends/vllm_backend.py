"""Adapter from ears-voxtral/1 streams to a vLLM ``/v1/realtime`` server (NVIDIA path).

vLLM batches all realtime sessions itself (continuous batching over streaming
inputs), so the sidecar only translates. One sidecar stream owns one vLLM
WebSocket for its whole life:

  open                 connect, wait ``session.created``, send
                       ``session.update {model}`` and ``input_audio_buffer.commit``
                       (starts the first generation)
  audio frame          16 kHz float32 -> PCM16 -> base64
                       ``input_audio_buffer.append``
  vLLM ``transcription.delta``   -> ``text``
  flush/drain          ``input_audio_buffer.commit {final: true}``; wait for
                       ``transcription.done``; reply ``flushed``/``drained`` with
                       its text; after a flush, ``commit`` again for the next
                       segment
  cancel / disconnect  close the vLLM socket (vLLM aborts the request)

vLLM clears its connection's audio queue after ``transcription.done``, so audio
that arrives after a flush is held in this adapter's FIFO until the next
generation has been started; nothing is sent across the boundary early. The
transcription delay is a vLLM server setting (``transcription_delay_ms`` in the
model's tekken.json) and vLLM offers no language control.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any

import numpy as np

from .base import SAMPLE_RATE

log = logging.getLogger("ears_voxtral_sidecar")

CONNECT_TIMEOUT_S = 10.0
SEGMENT_TIMEOUT_S = 30.0


class _VllmStream:
    def __init__(self, backend: "VllmBackend", events, loop: asyncio.AbstractEventLoop):
        self.b = backend
        self.events = events
        self.q: asyncio.Queue = asyncio.Queue()
        self.pending = 0
        self.cancelled = False
        self.finished = False
        self.sent_samples = 0
        self.seg_parts: list[str] = []
        self.seg_done: asyncio.Future | None = None
        self.task = loop.create_task(self._run())
        backend._streams.add(self)

    # BackendStream API -----------------------------------------------------
    def push(self, samples: np.ndarray) -> None:
        if samples.size and not self.cancelled:
            self.q.put_nowait(("audio", samples))
            self.pending += int(samples.size)

    def flush(self, request_id: int) -> None:
        self.q.put_nowait(("flush", request_id))

    def drain(self, request_id: int) -> None:
        self.q.put_nowait(("drain", request_id))

    def cancel(self) -> None:
        self.cancelled = True
        self.pending = 0
        self.task.cancel()

    def backlog_samples(self) -> int:
        return self.pending

    # implementation --------------------------------------------------------
    def _emit(self, fn, *args) -> None:
        if not self.cancelled and not self.finished:
            fn(*args)

    def _fail(self, code: str, message: str) -> None:
        if not self.cancelled and not self.finished:
            self.finished = True
            self.events.failed(code, message)

    async def _run(self) -> None:
        import websockets

        headers = {"Authorization": f"Bearer {self.b.api_key}"} if self.b.api_key else None
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                ws = await websockets.connect(self.b.url, additional_headers=headers, max_size=1 << 22)
                first = json.loads(await ws.recv())
                if first.get("type") != "session.created":
                    raise RuntimeError(f"expected session.created, got {first.get('type')!r}")
            await ws.send(json.dumps({"type": "session.update", "model": self.b.vllm_model}))
            reader = asyncio.create_task(self._reader(ws))
            try:
                await self._start_segment(ws)
                await self._pump(ws)
            finally:
                reader.cancel()
                await ws.close()
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            log.warning("vLLM stream failed: %s", exc)
            self._fail("backend_unavailable", f"vLLM realtime: {type(exc).__name__}: {exc}")
        finally:
            self.b._streams.discard(self)

    async def _start_segment(self, ws) -> None:
        self.seg_parts = []
        self.seg_done = asyncio.get_running_loop().create_future()
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def _pump(self, ws) -> None:
        while True:
            kind, value = await self.q.get()
            if kind == "audio":
                pcm = (np.clip(value, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))
                self.pending = max(0, self.pending - int(value.size))
                self.sent_samples += int(value.size)
                continue
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
            text = await asyncio.wait_for(asyncio.shield(self.seg_done), SEGMENT_TIMEOUT_S)
            if kind == "drain":
                self._emit(self.events.drained, value, text)
                self.finished = True
                return
            self._emit(self.events.flushed, value, text)
            await self._start_segment(ws)

    async def _reader(self, ws) -> None:
        try:
            async for raw in ws:
                msg: dict[str, Any] = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "transcription.delta":
                    delta = msg.get("delta") or ""
                    if delta:
                        self.seg_parts.append(delta)
                        t = max(0.0, self.sent_samples / SAMPLE_RATE - self.b.delay_ms / 1000)
                        self._emit(self.events.text, delta, t)
                elif mtype == "transcription.done":
                    text = msg.get("text")
                    if text is None:
                        text = "".join(self.seg_parts)
                    if self.seg_done is not None and not self.seg_done.done():
                        self.seg_done.set_result(text)
                elif mtype == "error":
                    self._fail("backend_error", f"vLLM: {msg.get('code')}: {msg.get('error')}")
                    self.task.cancel()
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail("backend_unavailable", f"vLLM connection lost: {exc}")
            self.task.cancel()
            return
        if not self.finished:
            self._fail("backend_unavailable", "vLLM closed the realtime connection")
            self.task.cancel()


class VllmBackend:
    name = "vllm"
    batching = "vllm"

    def __init__(self, url: str, model: str, delay_ms: int = 480, api_key: str | None = None):
        self.url = url
        self.vllm_model = model
        self.model = model
        self.delay_ms = delay_ms
        self.api_key = api_key
        self._streams: set[_VllmStream] = set()
        self.stats = {"rounds": 0, "busy_s": 0.0}

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.vllm_model, "delay_ms": self.delay_ms, "batching": self.batching, "upstream": self.url}

    def admission_error(self) -> str | None:
        return None  # vLLM does its own KV-cache admission

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        for s in list(self._streams):
            s.cancel()

    def open_stream(self, events, loop):
        return _VllmStream(self, events, loop)
