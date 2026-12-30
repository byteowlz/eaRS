"""Deterministic model-free backend for protocol and engine tests.

Every full second of "voiced" audio (mean |x| > 1e-3) in a segment produces
the word ``word<n>`` (n counts per stream), emitted as two deltas (" wo",
"rd<n>") so clients must join sub-word fragments. Closing a segment with at
least 0.1 s of unreported voiced audio emits " tail". ``step_ms`` sleeps per
round to simulate model cost; ``fail_after_s`` raises once a segment has seen
that much audio (error-path tests).
"""

from __future__ import annotations

import time

import numpy as np

from .base import SAMPLE_RATE, WorkerBackend, _WorkerStream


class _Seg:
    def __init__(self, stream: _WorkerStream):
        self.stream = stream
        self.closing = False
        self.done = False
        self.samples = 0
        self.voiced = 0
        self.queue: list[np.ndarray] = []


class FakeBackend(WorkerBackend):
    name = "fake"
    batching = "packed"

    def __init__(
        self,
        delay_ms: int = 480,
        step_ms: float = 0.0,
        fail_after_s: float | None = None,
        memory_limit_gb: float = 16.0,
        bytes_per_second: int = 0,
    ):
        super().__init__(model="fake", delay_ms=delay_ms, memory_limit_gb=memory_limit_gb)
        self.step_ms = step_ms
        self.fail_after_s = fail_after_s
        # Simulated accelerator memory: a fixed base plus bytes_per_second for
        # every second of audio held by an open segment.
        self.base_bytes = 0
        self.bytes_per_second = bytes_per_second
        self._held = 0
        self.released = 0
        self.opened = 0
        self._words: dict[int, int] = {}

    def new_segment(self, stream: _WorkerStream) -> _Seg:
        return _Seg(stream)

    def open_stream(self, events, loop):
        self.opened += 1
        return super().open_stream(events, loop)

    def memory_used(self) -> int:
        return self.base_bytes + self._held

    def release_memory(self) -> None:
        self.released += 1
        self._held = 0

    def feed(self, seg: _Seg, samples: np.ndarray) -> None:
        seg.queue.append(samples)

    def close_segment(self, seg: _Seg) -> None:
        seg.closing = True

    def segment_done(self, seg: _Seg) -> bool:
        return seg.done

    def step(self, segs: list[_Seg]) -> bool:
        progressed = False
        if self.step_ms and any(s.queue or (s.closing and not s.done) for s in segs):
            time.sleep(self.step_ms / 1000)
        for seg in segs:
            for chunk in seg.queue:
                progressed = True
                cum = seg.voiced + np.cumsum(np.abs(chunk) > 1e-3)
                base = seg.samples
                for k in range(1, int(cum[-1]) // SAMPLE_RATE + 1):
                    idx = int(np.searchsorted(cum, k * SAMPLE_RATE))
                    seg.samples = base + idx + 1
                    self._word(seg, " wo")
                seg.samples = base + chunk.size
                seg.voiced = int(cum[-1]) % SAMPLE_RATE
                self._held += chunk.size * self.bytes_per_second // SAMPLE_RATE
                if self.fail_after_s is not None and seg.samples >= self.fail_after_s * SAMPLE_RATE:
                    raise RuntimeError("injected backend failure")
            seg.queue.clear()
            if seg.closing and not seg.done:
                if seg.voiced >= SAMPLE_RATE // 10:
                    self.seg_emit(seg, " tail", self._t(seg))
                seg.voiced = 0
                seg.done = True
                progressed = True
        return progressed

    def _t(self, seg: _Seg) -> float:
        return (seg.stream.offset_samples + seg.samples) / SAMPLE_RATE

    def _word(self, seg: _Seg, head: str) -> None:
        n = self._words.get(seg.stream.sid, 0) + 1
        self._words[seg.stream.sid] = n
        t = self._t(seg)
        self.seg_emit(seg, head, t)
        self.seg_emit(seg, f"rd{n}", t)
