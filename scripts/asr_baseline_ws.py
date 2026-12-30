# /// script
# requires-python = ">=3.11"
# dependencies = ["websockets>=13", "numpy", "soundfile", "soxr"]
# ///
"""Stream evaluation clips through a running eaRS server's WebSocket path.

One utterance per connection, exactly like a dictation client:

1. connect, send {"type":"setengine"} and wait for its enginechanged + capabilities;
2. optionally send {"type":"setlanguage"} and wait for languagechanged (or error);
3. stream 24 kHz mono f32 LE PCM in fixed chunks, paced at `--pace` x real time
   (1.0 = real time, 0 = as fast as the socket accepts);
4. finalize with the ordered `drain` when the session advertises `dictation-drain/1`,
   otherwise with `stop` (the engine flushes and sends a Final on stop);
5. record the drain's terminal Final (or the last Final before close) as hypothesis.

`--concurrency N` runs N such clients at once (each paced independently) for the
multi-user load test. Output: one JSON line per utterance (resumable via --resume).

Example:
  uv run scripts/asr_baseline_ws.py --url ws://127.0.0.1:18775/ --engine parakeet-rs \
      --records records.jsonl --data-root DATA --out nemotron.jsonl --pace 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import websockets

SR = 24_000


def load_pcm(path: Path, trailing_silence_s: float) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = soxr.resample(audio, sr, SR, quality="VHQ").astype(np.float32)
    if trailing_silence_s > 0:
        audio = np.concatenate([audio, np.zeros(int(SR * trailing_silence_s), np.float32)])
    return np.clip(audio, -1.0, 1.0).astype("<f4")


async def recv_json(ws, timeout: float):
    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    if isinstance(raw, bytes):
        return {"type": "_binary", "len": len(raw)}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"type": "_text", "text": raw}


async def run_one(args, rec: dict, data_root: Path, worker: int) -> dict:
    out = {
        "id": rec["id"],
        "sentence_id": rec.get("sentence_id"),
        "duration_s": rec.get("duration_s"),
        "engine": args.engine,
        "lang": args.lang,
        "pace": args.pace,
        "concurrency": args.concurrency,
        "worker": worker,
        "hyp": None,
        "error": None,
    }
    pcm = load_pcm(data_root / rec["wav"], args.trailing_silence)
    audio_s = len(pcm) / SR
    out["streamed_audio_s"] = round(audio_s, 4)
    chunk = int(SR * args.chunk_ms / 1000)
    events: list[dict] = []
    finals: list[str] = []
    t_conn = time.perf_counter()
    try:
        async with websockets.connect(
            args.url, max_size=None, open_timeout=30, ping_interval=None
        ) as ws:
            await ws.send(json.dumps({"type": "setengine", "engine": args.engine}))
            caps = None
            engine_ok = False
            deadline = time.perf_counter() + args.setup_timeout
            while not (engine_ok and caps is not None):
                msg = await recv_json(ws, max(0.1, deadline - time.perf_counter()))
                t = msg.get("type")
                if t == "enginechanged":
                    engine_ok = msg.get("engine") == args.engine
                    caps = None  # wait for the capabilities that follow this engine
                elif t == "capabilities" and engine_ok:
                    caps = msg
                elif t == "error":
                    raise RuntimeError(f"setup error: {msg.get('message')}")
            out["capabilities"] = caps
            if not args.boundary_vad:
                # Per-connection opt-out of the server's ingress speech boundaries.
                await ws.send(json.dumps({"type": "setboundaryvad", "enabled": False}))
            if args.lang:
                await ws.send(json.dumps({"type": "setlanguage", "lang": args.lang}))
                if args.wait_language:
                    while True:
                        msg = await recv_json(ws, args.setup_timeout)
                        if msg.get("type") == "languagechanged":
                            out["lang_confirmed"] = msg.get("lang")
                            break
                        if msg.get("type") == "error":
                            raise RuntimeError(f"setlanguage error: {msg.get('message')}")
                        if msg.get("type") == "status":
                            out["lang_status"] = msg
                            break

            first_word_t = None
            first_interim_t = None
            words = 0
            interims = 0
            done = asyncio.Event()
            drained = asyncio.Event()
            t0 = time.perf_counter()

            async def reader():
                nonlocal first_word_t, first_interim_t, words, interims
                try:
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue
                        msg = json.loads(raw)
                        t = msg.get("type")
                        now = time.perf_counter() - t0
                        if t == "word":
                            words += 1
                            if first_word_t is None:
                                first_word_t = now
                        elif t == "interim":
                            interims += 1
                            if first_interim_t is None:
                                first_interim_t = now
                        elif t == "final":
                            finals.append(msg.get("text", ""))
                            events.append({"t": round(now, 4), "type": "final"})
                        elif t == "drained":
                            events.append({"t": round(now, 4), "type": "drained"})
                            drained.set()
                        elif t == "error":
                            events.append({"t": round(now, 4), "type": "error", "message": msg.get("message")})
                except websockets.ConnectionClosed:
                    pass
                finally:
                    done.set()

            rtask = asyncio.create_task(reader())
            step_s = args.chunk_ms / 1000 / args.pace if args.pace > 0 else 0.0
            for i, start in enumerate(range(0, len(pcm), chunk)):
                if step_s:
                    delay = t0 + i * step_s - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                await ws.send(pcm[start : start + chunk].tobytes())
            t_last = time.perf_counter() - t0
            features = (caps or {}).get("features", [])
            if "dictation-drain/1" in features:
                out["finalize"] = "drain"
                await ws.send(json.dumps({"type": "drain", "request_id": 1}))
            else:
                out["finalize"] = "stop"
                await ws.send(json.dumps({"type": "stop"}))
            try:
                await asyncio.wait_for(done.wait(), timeout=args.final_timeout)
            except asyncio.TimeoutError:
                out["error"] = "final timeout"
            t_end = time.perf_counter() - t0
            rtask.cancel()
            final_t = next((e["t"] for e in reversed(events) if e["type"] == "final"), None)
            out.update(
                {
                    "t_last_send_s": round(t_last, 4),
                    "t_final_s": final_t,
                    "t_close_s": round(t_end, 4),
                    "first_word_s": None if first_word_t is None else round(first_word_t, 4),
                    "word_msgs": words,
                    "first_interim_s": None if first_interim_t is None else round(first_interim_t, 4),
                    "interim_msgs": interims,
                    "finals": finals,
                    "drained": drained.is_set(),
                    "events": events,
                    "setup_s": round(t0 - t_conn, 4),
                }
            )
            if final_t is not None:
                out["finalize_latency_s"] = round(final_t - t_last, 4)
                out["proc_rtf"] = round(final_t / audio_s, 5)
            if out["finalize"] == "drain" and not drained.is_set() and out["error"] is None:
                out["error"] = "drain not acknowledged"
            if finals:
                # Drain contract: the terminal Final is cumulative for the session.
                out["hyp"] = finals[-1] if out["finalize"] == "drain" else " ".join(
                    f for f in finals if f.strip()
                )
            elif out["error"] is None:
                out["error"] = "no final"
            errs = [e for e in events if e["type"] == "error"]
            if errs and out["error"] is None:
                out["error"] = "server error: " + "; ".join(str(e.get("message")) for e in errs)
    except Exception as exc:  # noqa: BLE001 - record and continue
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def load_records(args) -> list[dict]:
    recs = [json.loads(l) for l in open(args.records, encoding="utf-8")]
    if args.ids:
        wanted = [l.strip() for l in open(args.ids) if l.strip()]
        by_id = {r["id"]: r for r in recs}
        recs = [by_id[i] for i in wanted]
    if args.limit:
        recs = recs[: args.limit]
    return recs


async def main_async(args) -> int:
    recs = load_records(args)
    out_path = Path(args.out)
    done_ids: set[str] = set()
    if args.resume and out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error") is None:
                done_ids.add(r["id"])
    todo = [r for r in recs if r["id"] not in done_ids]
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(todo)
    print(f"{len(todo)} utterances to run ({len(done_ids)} already done)", file=sys.stderr)
    q: asyncio.Queue = asyncio.Queue()
    for r in todo:
        q.put_nowait(r)
    data_root = Path(args.data_root)
    lock = asyncio.Lock()
    fh = open(out_path, "a", encoding="utf-8")
    counter = {"n": 0, "err": 0}
    t_start = time.perf_counter()

    async def worker(w: int):
        if args.stagger_ms and w:
            await asyncio.sleep(w * args.stagger_ms / 1000)
        while True:
            try:
                rec = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await run_one(args, rec, data_root, w)
            res["wall_start_s"] = round(time.perf_counter() - t_start, 3)
            async with lock:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                counter["n"] += 1
                counter["err"] += res["error"] is not None
                if counter["n"] % 25 == 0 or res["error"]:
                    print(
                        f"[{counter['n']}/{len(todo)}] err={counter['err']} last={res['id']} "
                        f"rtf={res.get('proc_rtf')} fin_lat={res.get('finalize_latency_s')} "
                        f"error={res['error']}",
                        file=sys.stderr,
                    )

    await asyncio.gather(*(worker(w) for w in range(args.concurrency)))
    fh.close()
    print(f"done: {counter['n']} utterances, {counter['err']} errors, "
          f"{time.perf_counter() - t_start:.1f}s wall", file=sys.stderr)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:18775/")
    p.add_argument("--engine", required=True, help="parakeet-rs | moonshine | ...")
    p.add_argument("--lang", help="send setlanguage with this code before audio")
    p.add_argument("--wait-language", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--boundary-vad", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-boundary-vad sends setboundaryvad false (no server speech boundaries)")
    p.add_argument("--records", required=True, help="JSONL with id, wav (relative), duration_s")
    p.add_argument("--data-root", required=True)
    p.add_argument("--ids", help="file with one id per line (subset, in order)")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pace", type=float, default=1.0, help="x real time; 0 = unpaced")
    p.add_argument("--chunk-ms", type=float, default=80.0)
    p.add_argument("--trailing-silence", type=float, default=0.5, help="seconds of zeros appended")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--stagger-ms", type=float, default=0.0, help="offset worker start times")
    p.add_argument("--shuffle-seed", type=int)
    p.add_argument("--setup-timeout", type=float, default=30.0)
    p.add_argument("--final-timeout", type=float, default=60.0)
    args = p.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
