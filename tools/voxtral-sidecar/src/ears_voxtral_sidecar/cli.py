"""Command line: serve, fetch-model, check-model, bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import threading

from .server import ServerConfig, SidecarServer

log = logging.getLogger("ears_voxtral_sidecar")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    from .backends.mlx_backend import DEFAULT_MODEL, DEFAULT_REVISION

    p.add_argument("--model", default=DEFAULT_MODEL, help="local MLX model directory or Hugging Face repo id")
    p.add_argument(
        "--revision",
        default=None,
        help=f"Hugging Face revision (default for {DEFAULT_MODEL}: {DEFAULT_REVISION}; 'main' for others)",
    )


def _revision(a) -> str | None:
    from .backends.mlx_backend import DEFAULT_MODEL, DEFAULT_REVISION

    if a.revision:
        return a.revision
    return DEFAULT_REVISION if a.model == DEFAULT_MODEL else None


def make_backend(a):
    if a.backend == "fake":
        from .backends.fake import FakeBackend

        return FakeBackend(delay_ms=a.delay_ms, step_ms=a.fake_step_ms)
    if a.backend == "mlx":
        from .backends.mlx_backend import MlxBackend

        return MlxBackend(
            memory_limit_gb=a.memory_limit_gb,
            cache_limit_gb=a.cache_limit_gb,
            model=a.model,
            revision=_revision(a),
            delay_ms=a.delay_ms,
            batching=a.batching,
            allow_download=a.allow_download,
            flush_mode=a.flush_mode,
            decode_steps=a.decode_steps,
            enc_min_frames=a.enc_min_frames,
        )
    if a.backend == "vllm":
        from .backends.vllm_backend import VllmBackend

        if not a.vllm_url:
            raise SystemExit("--backend vllm needs --vllm-url ws://host:port/v1/realtime")
        api_key = os.environ.get(a.vllm_api_key_env) if a.vllm_api_key_env else None
        return VllmBackend(
            url=a.vllm_url,
            model=a.vllm_model,
            delay_ms=a.delay_ms,
            api_key=api_key,
        )
    raise SystemExit(f"unknown backend {a.backend}")


async def _serve(a) -> int:
    token = os.environ.get(a.token_env) if a.token_env else None
    if a.token_env and not token:
        raise SystemExit(f"--token-env {a.token_env} is set but the variable is empty")
    if a.backend == "mlx" and a.max_streams > a.stream_ceiling:
        log.warning(
            "--max-streams %d is above the local stream ceiling %d; serving %d (raise --stream-ceiling only on a host sized for it)",
            a.max_streams, a.stream_ceiling, a.stream_ceiling,
        )
        a.max_streams = a.stream_ceiling
    backend = make_backend(a)
    await backend.start()
    server = SidecarServer(
        backend, ServerConfig(max_streams=a.max_streams, max_backlog_s=a.max_backlog_s, token=token)
    )
    bound = await server.listen(a.listen)
    ready = {"event": "ready", "listen": bound, **server.hello()}
    ready.pop("type", None)
    print(json.dumps(ready), flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    if a.exit_on_stdin_eof:
        # The supervising eaRS server keeps our stdin open; EOF means it died.
        def watch() -> None:
            try:
                while sys.stdin.buffer.read(4096):
                    pass
            except Exception:  # noqa: BLE001
                pass
            loop.call_soon_threadsafe(stop.set)

        threading.Thread(target=watch, name="stdin-watch", daemon=True).start()
    await stop.wait()
    log.info("shutting down")
    await server.close()
    await backend.close()
    if bound.startswith("unix:"):
        try:
            os.unlink(bound[5:])
        except OSError:
            pass
        if a.exit_on_stdin_eof:
            # Supervised: the socket directory is private to this sidecar
            # (the server may have been killed without cleaning up).
            try:
                os.rmdir(os.path.dirname(bound[5:]))
            except OSError:
                pass
    return 0


def cmd_fetch(a) -> int:
    from .backends.mlx_backend import resolve_model

    path = resolve_model(a.model, _revision(a), allow_download=True)
    print(json.dumps({"model": a.model, "revision": _revision(a), "path": str(path)}))
    return 0


def cmd_check(a) -> int:
    from .backends.mlx_backend import resolve_model

    try:
        path = resolve_model(a.model, _revision(a), allow_download=False)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, "model": a.model, "revision": _revision(a), "path": str(path)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ears-voxtral-sidecar", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="load the model once and serve streams")
    s.add_argument("--backend", choices=["mlx", "vllm", "fake"], default="mlx")
    _add_model_args(s)
    s.add_argument("--listen", required=True, help="unix:/path/to.sock or tcp:127.0.0.1:PORT (port 0 = any)")
    s.add_argument("--delay-ms", type=int, default=480, help="transcription delay (mlx/fake; vLLM sets it server-side)")
    s.add_argument("--batching", choices=["packed", "sequential"], default="packed", help="mlx multi-stream scheduling")
    s.add_argument(
        "--flush-mode",
        choices=["continue", "segment"],
        default="continue",
        help="end of utterance: keep decoder context and decode through injected silence (continue), "
        "or close the segment and start fresh (segment)",
    )
    s.add_argument("--decode-steps", type=int, default=16, help="mlx packed: decoder steps per scheduling round")
    s.add_argument("--enc-min-frames", type=int, default=16, help="mlx packed: conv frames (20 ms) gathered before encoding")
    s.add_argument("--max-streams", type=int, default=8)
    s.add_argument("--stream-ceiling", type=int, default=8, help="mlx: hard cap on --max-streams for this host")
    s.add_argument("--memory-limit-gb", type=float, default=16.0,
                   help="mlx: hard limit on Metal memory (active + cache); above it streams fail with memory_limit")
    s.add_argument("--cache-limit-gb", type=float, default=2.0, help="mlx: limit on MLX's freed-buffer cache")
    s.add_argument("--max-backlog-s", type=float, default=8.0, help="queued audio per stream before backlog_exceeded")
    s.add_argument("--token-env", help="environment variable holding the shared token clients must send")
    s.add_argument("--allow-download", action="store_true", help="download a missing model (off by default)")
    s.add_argument("--exit-on-stdin-eof", action="store_true", help="exit when stdin closes (supervised mode)")
    s.add_argument("--vllm-url", help="vLLM realtime endpoint, e.g. ws://127.0.0.1:8000/v1/realtime")
    s.add_argument("--vllm-model", default="mistralai/Voxtral-Mini-4B-Realtime-2602")
    s.add_argument("--vllm-api-key-env", help="environment variable with a bearer token for vLLM")
    s.add_argument("--fake-step-ms", type=float, default=0.0, help=argparse.SUPPRESS)
    s.add_argument("--log-level", default="INFO")

    f = sub.add_parser("fetch-model", help="explicitly download the MLX model into the Hugging Face cache")
    _add_model_args(f)
    c = sub.add_parser("check-model", help="report whether the MLX model is installed (never downloads)")
    _add_model_args(c)

    b = sub.add_parser("bench", help="drive the MLX backend directly with N concurrent streams")
    from .bench import add_args as bench_args

    bench_args(b)
    _add_model_args(b)

    a = p.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, getattr(a, "log_level", "INFO").upper(), logging.INFO),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if a.cmd == "serve":
        return asyncio.run(_serve(a))
    if a.cmd == "fetch-model":
        return cmd_fetch(a)
    if a.cmd == "check-model":
        return cmd_check(a)
    if a.cmd == "bench":
        from .bench import run

        a.revision = _revision(a)
        return run(a)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
