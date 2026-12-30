# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx-audio[stt]==0.6.5", "parakeet-mlx==0.7.0", "numpy", "soundfile"]
# ///
"""Run external German-capable ASR candidates on the same clips (Apple MLX, local).

Systems:
  voxtral-rt          mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16 through
                      mlx-audio's incremental VoxtralStreamingSession: 80 ms chunks are
                      fed one at a time and decoded as they arrive (greedy,
                      transcription_delay_ms configurable, default 480).
  parakeet-tdt-v3     mlx-community/parakeet-tdt-0.6b-v3 offline (full attention,
                      whole utterance), an accuracy upper bound for that model.
  parakeet-tdt-v3-stream
                      same weights through parakeet-mlx's StreamingParakeet with local
                      attention context (left, right) frames (80 ms per frame) and
                      --chunk-ms audio pushes.

Audio is processed as fast as the model runs (not wall-clock paced); compute_s is the
model time per utterance, so compute RTF = compute_s / duration. Output JSONL rows
match asr_baseline_ws.py (id, hyp, error, compute_s, ...).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def load16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: expected 16 kHz, got {sr}")
    return audio


def make_runner(a):
    import mlx.core as mx

    if a.system == "voxtral-rt":
        from mlx_audio.stt.models.voxtral_realtime.streaming import VoxtralStreamingSession
        from mlx_audio.stt.utils import load

        model = load(a.model or "mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16")
        chunk = int(16000 * a.chunk_ms / 1000)

        def run(audio: np.ndarray) -> str:
            sess = VoxtralStreamingSession(
                model, temperature=0.0, transcription_delay_ms=a.delay_ms
            )
            if sess.input_sample_rate != 16000:
                raise SystemExit(f"unexpected Voxtral input rate {sess.input_sample_rate}")
            out: list[str] = []
            for s in range(0, len(audio), chunk):
                sess.feed(audio[s : s + chunk])
                out.extend(sess.step(max_decode_tokens=a.max_decode_tokens))
            sess.close()
            while not sess.done:
                out.extend(sess.step(max_decode_tokens=64))
            return "".join(out)

        return run

    from parakeet_mlx import from_pretrained

    model = from_pretrained(a.model or "mlx-community/parakeet-tdt-0.6b-v3")
    if a.system == "parakeet-tdt-v3":
        from parakeet_mlx.audio import get_logmel

        def run(audio: np.ndarray) -> str:
            # same path as parakeet-mlx transcribe(): float32 audio -> log-mel -> generate
            mel = get_logmel(mx.array(audio, dtype=mx.float32), model.preprocessor_config)
            return model.generate(mel)[0].text

        return run

    chunk = int(16000 * a.chunk_ms / 1000)
    ctx = tuple(int(x) for x in a.context.split(","))

    def run(audio: np.ndarray) -> str:
        with model.transcribe_stream(context_size=ctx) as st:
            for s in range(0, len(audio), chunk):
                st.add_audio(mx.array(audio[s : s + chunk], dtype=mx.float32))
            return st.result.text

    return run


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=["voxtral-rt", "parakeet-tdt-v3", "parakeet-tdt-v3-stream"])
    p.add_argument("--model", help="override HF model id / local path")
    p.add_argument("--records", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--ids")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--chunk-ms", type=float, default=80.0)
    p.add_argument("--delay-ms", type=int, default=480, help="Voxtral transcription delay")
    p.add_argument("--max-decode-tokens", type=int, default=8)
    p.add_argument("--context", default="256,16", help="parakeet stream (left,right) frames")
    p.add_argument("--warmup", type=int, default=2)
    a = p.parse_args()

    recs = [json.loads(l) for l in open(a.records, encoding="utf-8")]
    if a.ids:
        by = {r["id"]: r for r in recs}
        recs = [by[i.strip()] for i in open(a.ids) if i.strip()]
    if a.limit:
        recs = recs[: a.limit]
    done = set()
    if a.resume and Path(a.out).exists():
        done = {json.loads(l)["id"] for l in open(a.out) if json.loads(l).get("error") is None}
    todo = [r for r in recs if r["id"] not in done]
    run = make_runner(a)
    root = Path(a.data_root)
    for r in todo[: a.warmup]:
        run(load16k(root / r["wav"]))
    meta = {"system": a.system, "model": a.model, "chunk_ms": a.chunk_ms,
            "delay_ms": a.delay_ms if a.system == "voxtral-rt" else None,
            "context": a.context if a.system == "parakeet-tdt-v3-stream" else None}
    with open(a.out, "a", encoding="utf-8") as fh:
        for n, r in enumerate(todo, 1):
            audio = load16k(root / r["wav"])
            row = {"id": r["id"], "sentence_id": r["sentence_id"], "duration_s": r["duration_s"], **meta,
                   "hyp": None, "error": None}
            t = time.perf_counter()
            try:
                row["hyp"] = run(audio).strip()
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["compute_s"] = round(time.perf_counter() - t, 4)
            row["compute_rtf"] = round(row["compute_s"] / r["duration_s"], 5)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0 or row["error"]:
                print(f"[{n}/{len(todo)}] rtf={row['compute_rtf']} err={row['error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
