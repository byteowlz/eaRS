"""vLLM /v1/realtime adapter against a fake server with vLLM's event semantics.

The fake mirrors vllm/entrypoints/speech_to_text/realtime/connection.py at
261042b: session.created on accept, session.update validates the model,
commit starts a generation over the audio queue, commit{final} ends it with
transcription.done, and the queue is cleared after done (so audio sent across
a boundary too early would be lost).
"""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np
from conftest import running, voiced

from ears_voxtral_sidecar.backends.vllm_backend import VllmBackend

MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"


class FakeVllm:
    """One delta ' v<n>' per 0.5 s of PCM16 audio; counts per connection."""

    def __init__(self):
        self.connections = 0
        self.closed = 0
        self.lost_samples = 0
        self.fail_on_append = False

    async def handler(self, ws):
        self.connections += 1
        queue: asyncio.Queue = asyncio.Queue()
        validated = False
        gen: asyncio.Task | None = None
        n = 0

        async def generation():
            nonlocal n
            text, acc = "", 0
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                acc += chunk.size
                while acc >= 8000:
                    acc -= 8000
                    n += 1
                    delta = f" v{n}"
                    text += delta
                    await ws.send(json.dumps({"type": "transcription.delta", "delta": delta}))
            await ws.send(json.dumps({"type": "transcription.done", "text": text, "usage": None}))
            while not queue.empty():  # vLLM: "Clear queue for next utterance"
                item = queue.get_nowait()
                if item is not None:
                    self.lost_samples += item.size

        await ws.send(json.dumps({"type": "session.created", "id": "sess-1", "created": 0}))
        try:
            async for raw in ws:
                ev = json.loads(raw)
                t = ev["type"]
                if t == "session.update":
                    validated = ev.get("model") == MODEL
                    if not validated:
                        await ws.send(json.dumps({"type": "error", "error": "no such model", "code": "model_not_found"}))
                elif t == "input_audio_buffer.append":
                    if self.fail_on_append:
                        await ws.send(json.dumps({"type": "error", "error": "boom", "code": "processing_error"}))
                        continue
                    pcm = np.frombuffer(base64.b64decode(ev["audio"]), dtype="<i2")
                    queue.put_nowait(pcm)
                elif t == "input_audio_buffer.commit":
                    if not validated:
                        await ws.send(json.dumps({"type": "error", "error": "not validated", "code": "model_not_validated"}))
                    elif ev.get("final"):
                        queue.put_nowait(None)
                    elif gen is None or gen.done():
                        gen = asyncio.create_task(generation())
        finally:
            self.closed += 1


async def with_fake(fn):
    import websockets

    fake = FakeVllm()
    async with websockets.serve(fake.handler, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        backend = VllmBackend(url=f"ws://127.0.0.1:{port}/v1/realtime", model=MODEL)
        async with running(backend) as (server, connect, _ep):
            await fn(fake, server, connect)


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 30))


def test_deltas_flush_rotation_and_drain_lose_no_audio():
    async def body(fake, server, connect):
        c = await connect()
        await c.send({"type": "open", "sample_rate": 16000})
        assert (await c.recv())["type"] == "opened"
        await c.audio(voiced(1.0))
        await c.send({"type": "flush", "id": 1})
        # Arrives before vLLM finished segment 1; must not be cleared by vLLM.
        await c.audio(voiced(1.5))
        await c.send({"type": "drain", "id": 2})
        msgs = await c.until("drained")
        idx = next(i for i, m in enumerate(msgs) if m["type"] == "flushed")
        assert msgs[idx] == {"type": "flushed", "id": 1, "text": " v1 v2"}
        assert "".join(m["delta"] for m in msgs[idx:] if m["type"] == "text") == " v3 v4 v5"
        assert msgs[-1] == {"type": "drained", "id": 2, "text": " v3 v4 v5"}
        assert fake.lost_samples == 0
        assert fake.connections == 1
        assert await c.recv() is None
        for _ in range(50):
            if fake.closed:
                break
            await asyncio.sleep(0.02)
        assert fake.closed == 1 and not server._active

    run(with_fake(body))


def test_disconnect_closes_the_vllm_session():
    async def body(fake, server, connect):
        c = await connect()
        await c.send({"type": "open", "sample_rate": 24000})
        assert (await c.recv())["type"] == "opened"
        await c.audio(voiced(0.3, 24000))
        await asyncio.sleep(0.2)
        await c.close()
        for _ in range(100):
            if fake.closed and not server._active:
                break
            await asyncio.sleep(0.02)
        assert fake.closed == 1 and not server._active

    run(with_fake(body))


def test_vllm_error_fails_the_stream_without_drained():
    async def body(fake, server, connect):
        fake.fail_on_append = True
        c = await connect()
        await c.send({"type": "open", "sample_rate": 16000})
        assert (await c.recv())["type"] == "opened"
        await c.audio(voiced(0.5))
        await c.send({"type": "drain", "id": 1})
        msgs = await c.until("error")
        assert msgs[-1]["code"] == "backend_error"
        assert not any(m["type"] == "drained" for m in msgs)

    run(with_fake(body))


def test_unreachable_vllm_is_reported_as_backend_unavailable():
    async def body():
        backend = VllmBackend(url="ws://127.0.0.1:9/v1/realtime", model=MODEL)
        async with running(backend) as (_, connect, _ep):
            c = await connect()
            await c.send({"type": "open", "sample_rate": 16000})
            assert (await c.recv())["type"] == "opened"
            msgs = await c.until("error")
            assert msgs[-1]["code"] == "backend_unavailable"

    run(body())
