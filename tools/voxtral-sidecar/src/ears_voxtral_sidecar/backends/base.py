"""Backend interface plus the single-worker-thread scheduler used by MLX and fake.

All model work happens on one worker thread (MLX state is not shared between
threads). The asyncio server talks to a backend only through `BackendStream`
and receives results through `StreamEvents`, which are always invoked on the
event loop, in emission order per stream.

Ordering contract (what the eaRS engine relies on):
  * audio pushed before a flush/drain marker is decoded into the segment the
    marker closes; audio pushed after it goes to the next segment;
  * every `text` event of a segment precedes its `flushed`/`drained` event;
  * `drained` is the last event of a stream; a failure never produces it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

log = logging.getLogger("ears_voxtral_sidecar")

SAMPLE_RATE = 16_000
GIB = 1 << 30


class MemoryLimitExceeded(RuntimeError):
    """The backend's accelerator memory passed its configured hard limit."""


class StreamEvents(Protocol):
    def text(self, delta: str, t: float | None) -> None: ...
    def flushed(self, request_id: int, text: str) -> None: ...
    def drained(self, request_id: int, text: str) -> None: ...
    def failed(self, code: str, message: str) -> None: ...


class BackendStream(Protocol):
    def push(self, samples: np.ndarray) -> None:
        """Queue 16 kHz float32 mono audio (cheap, never blocks on the model)."""

    def flush(self, request_id: int) -> None:
        """End the current segment after all previously pushed audio."""

    def drain(self, request_id: int) -> None:
        """Like flush, then end the stream."""

    def cancel(self) -> None:
        """Abort now: discard queued audio, emit nothing further, free the slot."""

    def backlog_samples(self) -> int:
        """Accepted audio not yet consumed by the model."""


class Backend(Protocol):
    name: str
    model: str
    delay_ms: int
    batching: str

    def info(self) -> dict[str, Any]: ...
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    def open_stream(self, events: StreamEvents, loop: asyncio.AbstractEventLoop) -> BackendStream: ...


@dataclass
class _WorkerStream:
    sid: int
    events: StreamEvents
    loop: asyncio.AbstractEventLoop
    cmds: deque = field(default_factory=deque)
    pending: int = 0  # samples queued (cmds + inbox), not yet fed to the model
    cancelled: bool = False
    finished: bool = False
    # worker-thread only
    seg: Any = None
    marker: tuple[str, int] | None = None
    soft: bool = False  # marker is a state-keeping flush in progress
    offset_samples: int = 0  # real audio consumed by completed segments
    seg_text: list[str] = field(default_factory=list)

    def post(self, fn: Callable, *args) -> None:
        if self.cancelled:
            return
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:  # loop closed during shutdown
            pass


class _Handle:
    def __init__(self, backend: "WorkerBackend", stream: _WorkerStream):
        self._b = backend
        self._s = stream

    def push(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        with self._b._cond:
            self._s.cmds.append(("audio", samples))
            self._s.pending += int(samples.size)
            self._b._cond.notify()

    def flush(self, request_id: int) -> None:
        with self._b._cond:
            self._s.cmds.append(("flush", request_id))
            self._b._cond.notify()

    def drain(self, request_id: int) -> None:
        with self._b._cond:
            self._s.cmds.append(("drain", request_id))
            self._b._cond.notify()

    def cancel(self) -> None:
        with self._b._cond:
            self._s.cancelled = True
            self._s.cmds.clear()
            self._s.pending = 0
            self._b._cond.notify()

    def backlog_samples(self) -> int:
        with self._b._cond:
            return self._s.pending


class WorkerBackend:
    """Round-based scheduler over all open streams on one worker thread.

    Subclasses implement the model-specific segment API:
      load()                      load weights (runs on the worker thread)
      new_segment(stream)         fresh decoder state for one segment
      feed(seg, samples)          append 16 kHz audio
      close_segment(seg)          end of segment audio (right padding etc.)
      step(segs) -> bool          one scheduling round over all segments;
                                  call seg_emit(seg, delta, t) for text;
                                  return True if any progress was made
      segment_done(seg) -> bool   segment fully decoded after close
    """

    name = "worker"
    batching = "none"

    def __init__(self, model: str, delay_ms: int, memory_limit_gb: float = 16.0, admit_fraction: float = 0.75):
        self.model = model
        self.delay_ms = delay_ms
        # Hard ceiling on accelerator memory (active + cached buffers). Above it
        # every live stream fails with memory_limit and buffers are released;
        # new streams are refused once usage passes admit_fraction of it.
        self.memory_limit = int(memory_limit_gb * GIB)
        self.admit_fraction = admit_fraction
        self._cond = threading.Condition()
        self._streams: dict[int, _WorkerStream] = {}
        self._next_id = 1
        self._stop = False
        self._ready = threading.Event()
        self._load_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self.stats = {"rounds": 0, "busy_s": 0.0}

    # -- subclass hooks -------------------------------------------------
    def load(self) -> None:
        pass

    def new_segment(self, stream: _WorkerStream) -> Any:
        raise NotImplementedError

    def feed(self, seg: Any, samples: np.ndarray) -> None:
        raise NotImplementedError

    def close_segment(self, seg: Any) -> None:
        raise NotImplementedError

    def step(self, segs: list[Any]) -> bool:
        raise NotImplementedError

    def segment_done(self, seg: Any) -> bool:
        raise NotImplementedError

    def memory_used(self) -> int:
        """Bytes of accelerator memory held now (active + cache); 0 if unknown."""
        return 0

    def release_memory(self) -> None:
        """Drop cached buffers after streams were failed for memory."""

    def memory_info(self) -> dict[str, Any]:
        return {"memory_used_gb": round(self.memory_used() / GIB, 2), "memory_limit_gb": round(self.memory_limit / GIB, 2)}

    def admission_error(self) -> str | None:
        """Why a new stream must be refused right now, or None."""
        used = self.memory_used()
        if used > self.admit_fraction * self.memory_limit:
            return (
                f"backend memory {used / GIB:.1f} GiB is above {self.admit_fraction:.0%} of its "
                f"{self.memory_limit / GIB:.1f} GiB limit"
            )
        return None

    def soft_flush(self, seg: Any) -> bool:
        """Start an end-of-utterance flush that keeps decoder state.

        Return False (default) to close the segment and start a fresh one.
        """
        return False

    def soft_flush_done(self, seg: Any) -> bool:
        return True

    # -- public API -------------------------------------------------------
    def info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model,
            "delay_ms": self.delay_ms,
            "batching": self.batching,
            **self.memory_info(),
        }

    async def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"{self.name}-worker", daemon=True)
        self._thread.start()
        await asyncio.to_thread(self._ready.wait)
        if self._load_error is not None:
            raise RuntimeError(f"model load failed: {self._load_error}") from self._load_error

    async def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 10)

    def open_stream(self, events: StreamEvents, loop: asyncio.AbstractEventLoop) -> BackendStream:
        with self._cond:
            sid = self._next_id
            self._next_id += 1
            stream = _WorkerStream(sid=sid, events=events, loop=loop)
            self._streams[sid] = stream
        return _Handle(self, stream)

    def active_streams(self) -> int:
        with self._cond:
            return sum(1 for s in self._streams.values() if not s.cancelled and not s.finished)

    # -- worker thread ----------------------------------------------------
    def seg_emit(self, seg: Any, delta: str, t: float | None) -> None:
        stream: _WorkerStream = seg.stream
        if delta:
            stream.seg_text.append(delta)
            stream.post(stream.events.text, delta, t)

    def _run(self) -> None:
        try:
            self.load()
        except BaseException as exc:  # noqa: BLE001 - reported to start()
            self._load_error = exc
            log.error("model load failed: %s", traceback.format_exc())
            self._ready.set()
            return
        self._ready.set()
        progressed = False
        while True:
            with self._cond:
                if not progressed:
                    while not self._stop and not self._has_input():
                        self._cond.wait(0.5)
                if self._stop:
                    return
                work = self._collect()
            started = time.perf_counter()
            progressed = self._round(work)
            if progressed:
                self.stats["rounds"] += 1
                self.stats["busy_s"] += time.perf_counter() - started

    def _has_input(self) -> bool:
        return any(s.cmds or s.cancelled for s in self._streams.values())

    def _collect(self) -> list[tuple[_WorkerStream, list[np.ndarray]]]:
        """Under the lock: drop cancelled streams, take audio up to the next marker."""
        work = []
        for sid in list(self._streams):
            s = self._streams[sid]
            if s.cancelled or s.finished:
                del self._streams[sid]
                continue
            audio = []
            while s.cmds and s.marker is None:
                kind, value = s.cmds.popleft()
                if kind == "audio":
                    audio.append(value)
                else:
                    s.marker = (kind, value)
            work.append((s, audio))
        return work

    def _fail(self, stream: _WorkerStream, code: str, message: str) -> None:
        stream.post(stream.events.failed, code, message)
        with self._cond:
            stream.finished = True

    def _round(self, work: list[tuple[_WorkerStream, list[np.ndarray]]]) -> bool:
        progressed = False
        live = []
        for s, audio in work:
            try:
                if s.seg is None:
                    s.seg = self.new_segment(s)
                    s.seg_text = []
                if audio:
                    samples = np.concatenate(audio) if len(audio) > 1 else audio[0]
                    self.feed(s.seg, samples)
                    with self._cond:
                        s.pending = max(0, s.pending - int(samples.size))
                    progressed = True
                if s.marker is not None and not s.seg.closing and not s.soft:
                    if s.marker[0] == "flush" and self.soft_flush(s.seg):
                        s.soft = True
                    else:
                        self.close_segment(s.seg)
                    progressed = True
                live.append(s)
            except Exception as exc:  # noqa: BLE001
                log.error("stream %d failed: %s", s.sid, traceback.format_exc())
                self._fail(s, "backend_error", f"{type(exc).__name__}: {exc}")
        if not live:
            return progressed
        try:
            progressed |= self.step([s.seg for s in live])
            used = self.memory_used()
            if used > self.memory_limit:
                raise MemoryLimitExceeded(
                    f"backend memory {used / GIB:.1f} GiB exceeds its {self.memory_limit / GIB:.1f} GiB limit"
                )
        except MemoryLimitExceeded as exc:
            log.error("%s; failing %d stream(s)", exc, len(live))
            for s in live:
                s.seg = None
                self._fail(s, "memory_limit", str(exc))
            self.release_memory()
            return True
        except Exception as exc:  # noqa: BLE001
            # A failed batched step cannot be attributed to one stream.
            log.error("batched step failed: %s", traceback.format_exc())
            for s in live:
                self._fail(s, "backend_error", f"{type(exc).__name__}: {exc}")
            return True
        for s in live:
            if s.marker is not None and s.soft:
                if self.soft_flush_done(s.seg):
                    s.post(s.events.flushed, s.marker[1], "".join(s.seg_text))
                    s.seg_text = []
                    s.marker = None
                    s.soft = False
                    progressed = True
                continue
            if s.marker is None or not self.segment_done(s.seg):
                continue
            kind, request_id = s.marker
            text = "".join(s.seg_text)
            s.offset_samples += s.seg.samples
            s.seg = None
            s.marker = None
            progressed = True
            if kind == "drain":
                s.post(s.events.drained, request_id, text)
                with self._cond:
                    s.finished = True
            else:
                s.post(s.events.flushed, request_id, text)
        return progressed
