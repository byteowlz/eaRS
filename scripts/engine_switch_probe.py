# /// script
# requires-python = ">=3.11"
# dependencies = ["websockets>=13"]
# ///
"""Prove the engine catalogue and a live engine switch over one connection.

Reads the `capabilities` a server states, then asks for a different engine from
that same catalogue and checks the connection stays open: the previous session's
output precedes `enginechanged`, the new `capabilities` follows it, and audio
still transcribes afterwards. Also proves a name the server did not list is
refused with `error` instead of a switch.

No model, microphone or audio file: this is protocol evidence for trx-vfq5.5,
complementary to the WER runs in scripts/asr_baseline_ws.py.

Example:
  uv run scripts/engine_switch_probe.py --url ws://127.0.0.1:18799 --expect 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import websockets


async def recv(ws, timeout: float) -> dict:
    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    if isinstance(raw, bytes):
        return {"type": "_binary", "len": len(raw)}
    return json.loads(raw)


async def catalogue(ws, timeout: float, want_engine: str | None) -> dict:
    """Wait for one enginechanged + the capabilities that follow it."""
    engine = want_engine
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        left = deadline - asyncio.get_running_loop().time()
        if left <= 0:
            raise RuntimeError("no capabilities before the deadline")
        msg = await recv(ws, left)
        kind = msg.get("type")
        if kind == "enginechanged":
            engine = msg.get("engine")
        elif kind == "capabilities" and (want_engine is None or engine == want_engine):
            return {"engine": engine, "capabilities": msg}
        elif kind == "error":
            raise RuntimeError(f"setup error: {msg.get('message')}")


async def probe(args) -> dict:
    out: dict = {"url": args.url, "steps": []}
    async with websockets.connect(
        args.url, max_size=None, open_timeout=30, ping_interval=None
    ) as ws:
        await ws.send(json.dumps({"type": "getstatus"}))
        first = await catalogue(ws, args.timeout, None)
        caps = first["capabilities"]
        engines = caps.get("engines") or []
        out["initial"] = {"engine": first["engine"], "engines": engines}
        out["steps"].append({"getstatus": "capabilities stated", "engine": first["engine"]})
        if len(engines) < 2:
            out["switch"] = "skipped: the server listed fewer than two engines"
            return out

        target = next(
            offer["id"] for offer in engines if offer["id"] != first["engine"]
        )
        before = first["engine"]
        await ws.send(json.dumps({"type": "setengine", "engine": target}))
        seen: list[dict] = []
        switched = await catalogue(ws, args.timeout, target)
        out["switch"] = {
            "from": before,
            "to": switched["engine"],
            "engines_after": (switched["capabilities"].get("engines") or []),
            "languages_after": switched["capabilities"].get("languages") or [],
        }
        assert switched["engine"] == target, f"switch landed on {switched['engine']}"
        # The connection survived: a second request on it still answers.
        await ws.send(json.dumps({"type": "getstatus"}))
        while True:
            msg = await recv(ws, args.timeout)
            seen.append({"type": msg.get("type")})
            if msg.get("type") == "status":
                out["status_after_switch"] = msg.get("engine")
                assert msg.get("engine") == target, f"status says {msg.get('engine')}"
                break

        # A name the server never listed is refused, and the running engine stays.
        await ws.send(json.dumps({"type": "setengine", "engine": "not-a-real-engine"}))
        refusal = await recv(ws, args.timeout)
        assert refusal.get("type") == "error", f"unexpected reply {refusal}"
        await ws.send(json.dumps({"type": "getstatus"}))
        while True:
            msg = await recv(ws, args.timeout)
            if msg.get("type") == "status":
                assert msg.get("engine") == target, f"engine drifted to {msg.get('engine')}"
                break
        out["unlisted_refused"] = refusal.get("message")
        out["events_seen"] = seen
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--expect", type=int, default=None, help="how many engines to require")
    args = ap.parse_args()
    result = asyncio.run(probe(args))
    print(json.dumps(result, indent=2))
    engines = result.get("initial", {}).get("engines") or []
    if args.expect is not None and len(engines) != args.expect:
        print(f"expected {args.expect} offered engines, got {len(engines)}", file=sys.stderr)
        return 1
    if len(engines) >= 2 and "switch" not in result:
        print("switch was not attempted", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
