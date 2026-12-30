"""Summarize latency/errors of asr_baseline_ws.py runs (stdlib only).

usage: python3 -I scripts/asr_baseline_latency.py [--ids subset.txt] name=run.jsonl ...

finalize latency = time from the last audio chunk sent to the terminal Final
(audio includes 0.5 s trailing silence); first word = time from the first chunk
to the first `word` message; wall/audio = connection wall time / streamed audio.
"""

import argparse
import json
import statistics


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ids")
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    ids = {l.strip() for l in open(a.ids) if l.strip()} if a.ids else None
    print("| run | n | errors | finalize p50 s | p95 s | max s | first word p50 s | wall/audio p50 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for spec in a.runs:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if ids is not None:
            rows = [r for r in rows if r["id"] in ids]
        err = [r for r in rows if r.get("error")]
        ok = [r for r in rows if not r.get("error")]
        lat = [r["finalize_latency_s"] for r in ok if r.get("finalize_latency_s") is not None]
        fw = [r["first_word_s"] for r in ok if r.get("first_word_s") is not None]
        wa = [r["t_close_s"] / r["streamed_audio_s"] for r in ok if r.get("t_close_s")]
        print(f"| {name} | {len(rows)} | {len(err)} | {pct(lat, 50):.2f} | {pct(lat, 95):.2f} | "
              f"{max(lat) if lat else float('nan'):.2f} | {pct(fw, 50):.2f} | {pct(wa, 50):.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
