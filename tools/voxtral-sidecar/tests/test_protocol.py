"""ears-voxtral/1 protocol contract, exercised with the deterministic fake backend."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from conftest import frame_header, running, silence, voiced

from ears_voxtral_sidecar.backends.fake import FakeBackend
from ears_voxtral_sidecar.protocol import KIND_AUDIO, MAX_FRAME


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 30))


def texts(msgs):
    return "".join(m["delta"] for m in msgs if m["type"] == "text")


async def open_stream(connect, **extra):
    c = await connect()
    await c.send({"type": "open", "sample_rate": 16000, **extra})
    opened = await c.recv()
    return c, opened


def test_open_audio_drain_orders_text_before_drained_and_closes():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c, opened = await open_stream(connect)
            assert opened["type"] == "opened"
            await c.audio(voiced(2.25))
            await c.send({"type": "drain", "id": 7})
            msgs = await c.until("drained")
            assert texts(msgs) == " word1 word2 tail"
            assert msgs[-1] == {"type": "drained", "id": 7, "text": " word1 word2 tail"}
            assert all(isinstance(m.get("t"), float) for m in msgs if m["type"] == "text")
            assert await c.recv() is None  # sidecar closes after drained

    run(body())


def test_flush_splits_segments_in_fifo_order():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c, _ = await open_stream(connect)
            await c.audio(voiced(1.0))
            await c.send({"type": "flush", "id": 1})
            # Sent before flush 1 was answered: must land in segment 2.
            await c.audio(voiced(1.0))
            await c.audio(silence(0.5))
            await c.send({"type": "drain", "id": 2})
            msgs = await c.until("drained")
            kinds = [m["type"] for m in msgs]
            first = kinds.index("flushed")
            assert msgs[first] == {"type": "flushed", "id": 1, "text": " word1"}
            assert texts(msgs[:first]) == " word1"
            assert texts(msgs[first:]) == " word2"
            assert msgs[-1]["text"] == " word2"
            # stream time keeps running across segments
            t2 = [m["t"] for m in msgs[first:] if m["type"] == "text"]
            assert t2[0] == pytest.approx(2.0, abs=0.01)

    run(body())


def test_resamples_24k_input_statefully():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c = await connect()
            await c.send({"type": "open", "sample_rate": 24000})
            assert (await c.recv())["type"] == "opened"
            audio = voiced(2.0, 24000)
            for s in range(0, audio.size, 1920):  # 80 ms frames like eaRS
                await c.audio(audio[s : s + 1920])
            await c.send({"type": "drain", "id": 1})
            msgs = await c.until("drained")
            assert msgs[-1]["text"].startswith(" word1 word2")

    run(body())


def test_busy_when_all_streams_are_in_use_and_slot_freed_on_disconnect():
    async def body():
        async with running(FakeBackend(), max_streams=1) as (server, connect, _ep):
            a, opened = await open_stream(connect)
            assert opened["type"] == "opened"
            b, err = await open_stream(connect)
            assert err["type"] == "error" and err["code"] == "busy"
            assert await b.recv() is None
            await a.audio(voiced(0.5))
            await a.close()  # disconnect without drain: abort, free the slot promptly
            for _ in range(50):
                if not server._active:
                    break
                await asyncio.sleep(0.02)
            assert not server._active
            c, opened = await open_stream(connect)
            assert opened["type"] == "opened"

    run(body())


def test_status_reports_capacity_without_opening_a_stream():
    async def body():
        async with running(FakeBackend(), max_streams=3) as (_, connect, _ep):
            c = await connect()
            await c.send({"type": "status"})
            st = await c.recv()
            assert st["type"] == "status" and st["max_streams"] == 3 and st["active_streams"] == 0
            assert st["languages"] == [] and st["backend"] == "fake"
            assert await c.recv() is None

    run(body())


def test_token_is_required_when_configured():
    async def body():
        async with running(FakeBackend(), token="s3cret") as (_, connect, _ep):
            c, err = await open_stream(connect)
            assert err["code"] == "unauthorized"
            c, ok = await open_stream(connect, token="s3cret")
            assert ok["type"] == "opened"

    run(body())


def test_forced_language_is_refused_honestly():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c, err = await open_stream(connect, language="de")
            assert err["type"] == "error" and err["code"] == "unsupported"
            c, ok = await open_stream(connect, language="auto")
            assert ok["type"] == "opened"

    run(body())


@pytest.mark.parametrize(
    "payload,code",
    [
        (b"\x00\x00\x80", "bad_audio"),
        (np.array([np.nan], dtype="<f4").tobytes(), "bad_audio"),
    ],
)
def test_bad_audio_fails_stream_explicitly_and_frees_slot(payload, code):
    async def body():
        async with running(FakeBackend(), max_streams=1) as (server, connect, _ep):
            c, _ = await open_stream(connect)
            await c.raw(frame_header(len(payload) + 1, KIND_AUDIO) + payload)
            err = await c.recv()
            assert err["type"] == "error" and err["code"] == code
            assert await c.recv() is None
            assert not server._active

    run(body())


def test_oversize_frame_is_a_protocol_error():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c, _ = await open_stream(connect)
            await c.raw(frame_header(MAX_FRAME + 1, KIND_AUDIO))
            err = await c.recv()
            assert err["code"] == "bad_frame"

    run(body())


def test_audio_after_drain_is_rejected():
    async def body():
        async with running(FakeBackend(step_ms=200)) as (_, connect, _ep):
            c, _ = await open_stream(connect)
            await c.audio(voiced(0.2))
            await c.send({"type": "drain", "id": 1})
            await c.audio(voiced(0.2))
            msgs = await c.until("error")
            assert msgs[-1]["code"] == "after_drain"
            assert not any(m["type"] == "drained" for m in msgs)

    run(body())


def test_backlog_is_bounded_with_an_explicit_error():
    async def body():
        async with running(FakeBackend(step_ms=300), max_backlog_s=1.0) as (server, connect, _ep):
            c, _ = await open_stream(connect)
            # 3 s offered in one write while each fake round costs 300 ms.
            chunk = voiced(0.1).astype("<f4").tobytes()
            await c.raw(b"".join(
                frame_header(len(chunk) + 1, KIND_AUDIO) + chunk for _ in range(30)
            ))
            msgs = await c.until("error")
            assert msgs[-1]["code"] == "backlog_exceeded"
            assert await c.recv() is None
            assert not server._active

    run(body())


def test_backend_failure_never_produces_drained():
    async def body():
        async with running(FakeBackend(fail_after_s=0.5)) as (_, connect, _ep):
            c, _ = await open_stream(connect)
            await c.audio(voiced(1.0))
            await c.send({"type": "drain", "id": 9})
            msgs = await c.until("error")
            assert msgs[-1]["code"] == "backend_error"
            assert await c.recv() is None
            assert not any(m["type"] == "drained" for m in msgs)

    run(body())


def test_concurrent_streams_are_isolated():
    async def body():
        async with running(FakeBackend(step_ms=5), max_streams=4) as (_, connect, _ep):
            async def one(seconds):
                c, _ = await open_stream(connect)
                for _ in range(int(seconds * 10)):
                    await c.audio(voiced(0.1))
                await c.audio(silence(0.05))
                await c.send({"type": "drain", "id": 1})
                msgs = await c.until("drained")
                return msgs[-1]["text"]

            results = await asyncio.gather(*(one(s) for s in (1, 2, 3, 4)))
            # Word numbering is per stream: every stream starts at word1.
            assert results == [" word1", " word1 word2", " word1 word2 word3", " word1 word2 word3 word4"]

    run(body())


def test_ping_reports_backlog():
    async def body():
        async with running(FakeBackend()) as (_, connect, _ep):
            c, _ = await open_stream(connect)
            await c.send({"type": "ping", "id": 3})
            pong = await c.recv()
            assert pong["type"] == "pong" and pong["id"] == 3 and pong["backlog_s"] >= 0

    run(body())


def test_disconnect_during_drain_aborts_and_frees_the_slot_promptly():
    async def body():
        async with running(FakeBackend(step_ms=300), max_streams=1) as (server, connect, _ep):
            c, _ = await open_stream(connect)
            for _ in range(20):
                await c.audio(voiced(0.1))
            await c.send({"type": "drain", "id": 1})
            await c.close()  # gave up waiting (e.g. eaRS finish timeout)
            for _ in range(25):
                if not server._active:
                    break
                await asyncio.sleep(0.02)
            assert not server._active, "slot still held by an abandoned drain"
            c, opened = await open_stream(connect)
            assert opened["type"] == "opened"

    run(body())


def test_stream_beyond_max_streams_is_refused_before_any_allocation():
    async def body():
        backend = FakeBackend()
        async with running(backend, max_streams=2) as (_, connect, _ep):
            a, _ = await open_stream(connect)
            b, _ = await open_stream(connect)
            c, err = await open_stream(connect)
            assert err["type"] == "error" and err["code"] == "busy"
            assert backend.opened == 2, "a refused stream must not reach the backend"

    run(body())


def test_memory_admission_refuses_new_streams_explicitly():
    async def body():
        backend = FakeBackend(memory_limit_gb=1.0)
        backend.base_bytes = int(0.8 * (1 << 30))  # above 75 % of the limit
        async with running(backend) as (_, connect, _ep):
            c, err = await open_stream(connect)
            assert err["type"] == "error" and err["code"] == "memory_limit"
            assert backend.opened == 0
            hello_mem = backend.info()
            assert hello_mem["memory_limit_gb"] == 1.0 and hello_mem["memory_used_gb"] == 0.8

    run(body())


def test_exceeding_the_memory_limit_fails_streams_and_releases_buffers():
    async def body():
        # 0.6 GiB per second of audio against a 1 GiB limit: the second
        # second of audio crosses it.
        backend = FakeBackend(memory_limit_gb=1.0, bytes_per_second=int(0.6 * (1 << 30)))
        async with running(backend, max_streams=2) as (server, connect, _ep):
            c, _ = await open_stream(connect)
            await c.audio(voiced(1.0))
            await c.audio(voiced(1.0))
            await c.send({"type": "drain", "id": 1})
            msgs = await c.until("error")
            assert msgs[-1]["code"] == "memory_limit"
            assert not any(m["type"] == "drained" for m in msgs)
            assert backend.released >= 1 and backend.memory_used() == 0
            for _ in range(50):
                if not server._active:
                    break
                await asyncio.sleep(0.02)
            assert not server._active
            c, opened = await open_stream(connect)  # memory released: admitted again
            assert opened["type"] == "opened"

    run(body())
