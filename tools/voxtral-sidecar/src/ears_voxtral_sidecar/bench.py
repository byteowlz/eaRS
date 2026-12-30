"""Drive a backend directly (no socket) with N concurrent streams.

Used to answer "how many streams does one Mac serve in real time" for the
packed and sequential schedulers, and to check that packed batching gives the
same hypotheses as mlx-audio's per-stream session. Each stream plays its next
clip as soon as the previous one drained, in 80 ms chunks; ``--pace 1`` is
wall-clock real time, ``--pace 0`` pushes as fast as the backend accepts.

Output JSONL rows follow scripts/asr_baseline_ws.py (id, hyp, error, ...).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

CHUNK = 1280  # 80 ms at 16 kHz


def add_args(p) -> None:
    p.add_argument("--backend", choices=["mlx", "fake"], default="mlx")
    p.add_argument("--batching", choices=["packed", "sequential"], default="packed")
    p.add_argument("--delay-ms", type=int, default=480)
    p.add_argument("--records", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--ids")
    p.add_argument("--limit", type=int)
    p.add_argument("--streams", type=int, default=1)
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument("--tail-s", type=float, default=0.5, help="silence appended to each clip")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--enc-min-frames", type=int, default=16)
    p.add_argument("--memory-limit-gb", type=float, default=16.0)
    p.add_argument("--cache-limit-gb", type=float, default=2.0)
    p.add_argument("--flush-mode", choices=["continue", "segment"], default="continue")


def _load(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: expected 16 kHz")
    return audio


class _Ev:
    def __init__(self):
        self.parts: list[str] = []
        self.first: float | None = None
        self.done = asyncio.Event()
        self.error: str | None = None
        self.final_text: str | None = None

    def text(self, delta, t):
        if self.first is None:
            self.first = time.perf_counter()
        self.parts.append(delta)

    def flushed(self, rid, text):
        pass

    def drained(self, rid, text):
        self.final_text = text
        self.done.set()

    def failed(self, code, message):
        self.error = f"{code}: {message}"
        self.done.set()


MAX_LOCAL_STREAMS = 8  # more belongs to the reserved-host capacity benchmark (trx-vfq5.6)


async def _amain(a) -> int:
    if a.streams > MAX_LOCAL_STREAMS:
        raise SystemExit(f"--streams {a.streams} refused: at most {MAX_LOCAL_STREAMS} local streams")
    if a.backend == "fake":
        from .backends.fake import FakeBackend

        backend = FakeBackend(delay_ms=a.delay_ms)
    else:
        from .backends.mlx_backend import MlxBackend

        backend = MlxBackend(memory_limit_gb=a.memory_limit_gb, cache_limit_gb=a.cache_limit_gb, model=a.model, revision=a.revision, delay_ms=a.delay_ms, batching=a.batching, allow_download=a.allow_download,
                              decode_steps=a.decode_steps, flush_mode=a.flush_mode,
                              enc_min_frames=a.enc_min_frames)
    await backend.start()
    recs = [json.loads(line) for line in open(a.records, encoding="utf-8")]
    if a.ids:
        by = {r["id"]: r for r in recs}
        recs = [by[i.strip()] for i in open(a.ids) if i.strip()]
    if a.limit:
        recs = recs[: a.limit]
    root = Path(a.data_root)
    queue: asyncio.Queue = asyncio.Queue()
    for r in recs:
        queue.put_nowait(r)
    loop = asyncio.get_running_loop()
    out = open(a.out, "a", encoding="utf-8")
    meta = {"system": f"sidecar-{a.backend}-{a.batching}", "streams": a.streams, "pace": a.pace, "delay_ms": a.delay_ms}
    t_start = time.perf_counter()
    audio_total = 0.0

    async def worker(w: int) -> None:
        nonlocal audio_total
        while not queue.empty():
            r = queue.get_nowait()
            audio = _load(root / r["wav"])
            audio = np.concatenate([audio, np.zeros(int(a.tail_s * 16000), dtype=np.float32)])
            ev = _Ev()
            h = backend.open_stream(ev, loop)
            t0 = time.perf_counter()
            for i, s in enumerate(range(0, len(audio), CHUNK)):
                if a.pace > 0:
                    due = t0 + (i * CHUNK / 16000) / a.pace
                    delay = due - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                h.push(audio[s : s + CHUNK])
                if a.pace <= 0 and i % 8 == 0:
                    await asyncio.sleep(0)
            t_last = time.perf_counter()
            backlog_at_end = h.backlog_samples() / 16000
            h.drain(1)
            await ev.done.wait()
            t_end = time.perf_counter()
            audio_total += len(audio) / 16000
            row = {
                "id": r["id"],
                "sentence_id": r.get("sentence_id"),
                "duration_s": r.get("duration_s", len(audio) / 16000),
                **meta,
                "worker": w,
                "hyp": None if ev.error else "".join(ev.parts).strip(),
                "error": ev.error,
                "finalize_s": round(t_end - t_last, 4),
                "first_text_s": round(ev.first - t0, 4) if ev.first else None,
                "time_to_final_s": round(t_end - t0, 4),
                "backlog_at_end_s": round(backlog_at_end, 3),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    await asyncio.gather(*(worker(w) for w in range(a.streams)))
    wall = time.perf_counter() - t_start
    stats = dict(backend.stats)
    mem = backend.memory_info()
    await backend.close()
    print(json.dumps({"streams": a.streams, "batching": a.batching, "pace": a.pace, "wall_s": round(wall, 2),
                      "audio_s": round(audio_total, 2), "aggregate_rtf": round(wall / audio_total, 4) if audio_total else None,
                      "busy_s": round(stats["busy_s"], 2), "rounds": stats["rounds"],
                      **{k: round(v, 2) for k, v in stats.items() if k in ("enc_s", "dec_s")}, "dec_steps": stats.get("dec_steps"), **mem}))
    return 0


def run(a) -> int:
    return asyncio.run(_amain(a))
