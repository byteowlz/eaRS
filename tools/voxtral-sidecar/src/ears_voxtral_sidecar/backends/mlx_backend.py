"""Voxtral Realtime on Apple MLX (mlx-audio 0.6.5).

Two scheduling modes over the same weights, both on one worker thread:

``sequential``
    one `VoxtralStreamingSession` per segment, stepped round-robin. This is
    mlx-audio's own streaming path; it is kept as the parity reference.

``packed`` (default)
    multi-stream batching. mlx-audio has no batch dimension (every module
    takes ``[seq, dim]`` and one KV cache), so each round packs the pending
    audio frames of all streams into one ``[sum_frames, dim]`` tensor for the
    encoder and one ``[n_streams, dim]`` tensor for each decoder step. All
    position-wise work (norms, projections, SwiGLU FFN, adapter, LM head) runs
    once over the packed rows, so the 4-bit weights are read once per round
    instead of once per stream. Decoder attention is batched too, over one
    slot-per-stream KV buffer (`_DecoderSlots`); encoder attention runs per
    stream against its own 750-frame rotating cache, gathered in 320 ms chunks.
    On burst30 the hypotheses equal mlx-audio's per-stream session 30/30 at
    1, 4 and 8 streams.

Per-stream audio frontend state (StreamingMel, StreamingConvStem) is reused from
mlx-audio unchanged.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from .base import SAMPLE_RATE, WorkerBackend, _WorkerStream

log = logging.getLogger("ears_voxtral_sidecar")

DEFAULT_MODEL = "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"
DEFAULT_REVISION = "fdebf7b2af834a1db4b8a3c99ab7480b333adf9e"
TOKEN_S = 0.08  # one decoder token per 80 ms of audio
# Decoder steps per scheduling round. Each round also pays a fixed per-stream
# encoder cost, so a small cap makes decoding lag behind real time at 8 streams
# (measured: 4 steps -> 0.52 s rounds and growing decode lag; 64 -> catch-up).
DEFAULT_DECODE_STEPS = 16
ENC_MAX_FRAMES = 256  # conv frames (20 ms each) per stream per round
# Encoder attention runs per stream (32 layers of small ops), a fixed cost per
# call. At 8 real-time streams, encoding as audio arrives took 23 s of a 50 s
# run and fell behind; gathering 16 conv frames (320 ms) took 7.6 s and kept up
# (8 frames did not help). Costs at most ~240 ms extra word latency; flushes
# and drains always encode at once.
DEFAULT_ENC_MIN_FRAMES = 16
# Memory guard. Without a cache limit MLX keeps every freed Metal buffer for
# reuse: one 8-stream run reached a 42 GB footprint, and an earlier 24-stream
# probe drove a shared 192 GB Mac into a kernel panic. 4-bit weights plus 8
# streams of short utterances need about 4-6 GB.
DEFAULT_MEMORY_LIMIT_GB = 16.0
DEFAULT_CACHE_LIMIT_GB = 2.0


def resolve_model(model: str, revision: str | None, allow_download: bool) -> Path:
    """Local directory, or a Hugging Face snapshot that is already cached.

    Never downloads unless ``allow_download`` is set (``fetch-model`` or
    ``serve --allow-download``).
    """
    path = Path(model).expanduser()
    if path.exists():
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"{path} has no config.json; not a Voxtral MLX model directory")
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=not allow_download))
    except LocalEntryNotFoundError as exc:
        raise FileNotFoundError(
            f"model {model}@{revision or 'main'} is not in the Hugging Face cache. Install it explicitly: "
            f"`ears-voxtral-sidecar fetch-model --model {model}"
            + (f" --revision {revision}" if revision else "")
            + "` (or `just voxtral-sidecar-fetch-model`), or pass --allow-download."
        ) from exc


class _SeqSeg:
    """Segment backed by mlx-audio's VoxtralStreamingSession."""

    def __init__(self, stream: _WorkerStream, session, n_left: int, n_delay: int):
        self.stream = stream
        self.session = session
        self.closing = False
        self.samples = 0
        self.n_left = n_left
        self.n_delay = n_delay


class _PackedSeg:
    def __init__(self, stream: _WorkerStream, backend: "MlxBackend"):
        from mlx_audio.lm.generate import StreamingDetokenizer
        from mlx_audio.lm.models.cache import RotatingKVCache
        from mlx_audio.stt.models.voxtral_realtime.streaming import StreamingConvStem, StreamingMel

        m = backend.m
        aec = m.config.audio_encoding_args
        self.stream = stream
        self.closing = False
        self.done = False
        self.samples = 0  # real audio fed (excludes padding)
        self.smel = StreamingMel(
            backend.mel_filters,
            window_size=aec.window_size,
            hop_length=aec.hop_length,
            global_log_mel_max=aec.global_log_mel_max,
        )
        self.sconv = StreamingConvStem(m.encoder)
        self.pending_mel = None
        self.conv: list = []  # conv-stem frames awaiting the encoder
        self.enc_cache = [RotatingKVCache(max_size=backend.enc_sw, keep=0) for _ in m.encoder.transformer_layers]
        self.enc_pos = 0
        self.ds_buf = None  # encoder frames awaiting 4x downsampling
        self.adapter: list = []
        self.n_adapter = 0
        self.prefilled = False
        self.slot: int | None = None
        self.next_tok: int | None = None
        self.pos = backend.prompt_len
        self.generated = 0
        self.detok = StreamingDetokenizer(m._tokenizer)
        self.left_seeded = False
        self.flushed_close = False
        self.raw_fed = 0  # samples into the mel frontend, incl. padding
        self.injected_tok = 0  # silence tokens added by soft flushes
        self.flush_target = 0
        self.flushing = False


class _DecoderSlots:
    """Batched decoder KV cache: one row ("slot") per active segment.

    Per layer, keys and values live in ``[slots, kv_heads, W, head_dim]``
    buffers, so one decoder step runs a single RoPE (per-row offsets), one
    scatter per buffer and one SDPA for every stream, instead of a Python loop
    of per-stream attention calls. Rows that are not ready this step compute
    garbage that is never read: it lands at their own next position, which
    their next real step overwrites before the mask admits it. W grows in
    256-token steps up to the decoder sliding window (8192); beyond that it is
    a ring, which with an all-valid mask is exactly the sliding window.
    """

    GROW = 256

    def __init__(self, mx, n_layers: int, kv_heads: int, head_dim: int, window: int, dtype):
        self.mx = mx
        self.n_layers = n_layers
        self.kv = kv_heads
        self.hd = head_dim
        self.window = window
        self.dtype = dtype
        self.cap = 0  # slots
        self.width = 0  # W
        self.keys: list = []
        self.values: list = []
        self.owner: list = []  # segment per slot, or None

    def _alloc(self, cap: int, width: int) -> None:
        mx = self.mx
        if cap == self.cap and width == self.width:
            return
        new_k, new_v = [], []
        for li in range(self.n_layers):
            for src, dst in ((self.keys, new_k), (self.values, new_v)):
                buf = mx.zeros((cap, self.kv, width, self.hd), dtype=self.dtype)
                if self.cap:
                    buf[: self.cap, :, : self.width, :] = src[li]
                dst.append(buf)
        mx.eval(new_k, new_v)
        self.keys, self.values = new_k, new_v
        self.owner.extend([None] * (cap - self.cap))
        self.cap, self.width = cap, width

    def ensure_width(self, max_pos: int) -> None:
        need = min(self.window, -(-(max_pos + 1) // self.GROW) * self.GROW)
        if need > self.width:
            self._alloc(self.cap, need)

    def acquire(self, seg, cache, prompt_len: int) -> int:
        """Take a free slot for seg and copy its prefill KV (positions 0..prompt_len-1)."""
        if None not in self.owner:
            self._alloc(max(4, self.cap * 2), max(self.width, self.GROW))
        self.ensure_width(prompt_len)
        slot = self.owner.index(None)
        self.owner[slot] = seg
        for li, c in enumerate(cache):
            k = c.keys[..., :prompt_len, :]
            v = c.values[..., :prompt_len, :]
            self.keys[li][slot : slot + 1, :, :prompt_len, :] = k.astype(self.dtype)
            self.values[li][slot : slot + 1, :, :prompt_len, :] = v.astype(self.dtype)
        return slot

    def release_stale(self, live: set) -> None:
        for i, seg in enumerate(self.owner):
            if seg is not None and (seg.done or id(seg) not in live):
                self.owner[i] = None
                seg.slot = None

    def active(self) -> int:
        return sum(1 for o in self.owner if o is not None)


class MlxBackend(WorkerBackend):
    name = "mlx"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        revision: str | None = DEFAULT_REVISION,
        delay_ms: int = 480,
        batching: str = "packed",
        allow_download: bool = False,
        max_tokens: int = 1 << 30,
        flush_mode: str = "continue",
        decode_steps: int = DEFAULT_DECODE_STEPS,
        enc_min_frames: int = DEFAULT_ENC_MIN_FRAMES,
        memory_limit_gb: float = DEFAULT_MEMORY_LIMIT_GB,
        cache_limit_gb: float = DEFAULT_CACHE_LIMIT_GB,
    ):
        super().__init__(model=model, delay_ms=delay_ms, memory_limit_gb=memory_limit_gb)
        self.cache_limit = int(cache_limit_gb * (1 << 30))
        if batching not in ("packed", "sequential"):
            raise ValueError("batching must be packed or sequential")
        if delay_ms % 80 or not (80 <= delay_ms <= 1200 or delay_ms == 2400):
            raise ValueError("delay_ms must be a multiple of 80 in 80..1200, or 2400")
        if flush_mode not in ("continue", "segment"):
            raise ValueError("flush_mode must be continue or segment")
        self.revision = revision
        self.flush_mode = flush_mode
        self.decode_steps = max(1, decode_steps)
        self.enc_min_frames = max(1, enc_min_frames)
        self.batching = batching
        self.allow_download = allow_download
        self.max_tokens = max_tokens
        self.model_path: Path | None = None
        self.m = None

    def info(self):
        info = super().info()
        info["revision"] = self.revision
        info["flush_mode"] = self.flush_mode if self.batching == "packed" else "segment"
        info["model_path"] = str(self.model_path) if self.model_path else None
        return info

    # -- loading ------------------------------------------------------------
    def load(self) -> None:
        import mlx.core as mx
        from mlx_audio.stt.models.voxtral_realtime.config import RAW_AUDIO_LENGTH_PER_TOK, _num_delay_tokens
        from mlx_audio.stt.utils import load

        self.mx = mx
        # Allocations above the limit make MLX wait, then raise; the worker's
        # own check fails streams explicitly before that point.
        mx.set_memory_limit(self.memory_limit)
        mx.set_cache_limit(self.cache_limit)
        self.model_path = resolve_model(self.model, self.revision, self.allow_download)
        log.info("loading %s", self.model_path)
        m = load(str(self.model_path))
        self.m = m
        cfg = m.config
        self.raw_tok = RAW_AUDIO_LENGTH_PER_TOK
        self.n_delay = _num_delay_tokens(self.delay_ms)
        self.n_left = cfg.n_left_pad_tokens
        self.prompt_len = 1 + self.n_left + self.n_delay
        self.mel_group = RAW_AUDIO_LENGTH_PER_TOK // cfg.audio_encoding_args.hop_length
        self.enc_sw = m.encoder.config.sliding_window
        self.ds = m.encoder.config.downsample_factor
        self.eos = cfg.eos_token_id
        m._ensure_ada_scales(self.delay_ms)
        self.mel_filters = m._ensure_mel_filters()
        prompt = [cfg.bos_token_id] + [cfg.streaming_pad_token_id] * (self.n_left + self.n_delay)
        self.prompt_embeds = m.decoder.embed_tokens(mx.array(prompt))
        mx.eval(self.prompt_embeds)
        dcfg = cfg.decoder
        self.slots = _DecoderSlots(
            mx, dcfg.n_layers, dcfg.n_kv_heads, dcfg.head_dim, dcfg.sliding_window, self.prompt_embeds.dtype
        )
        self._steps = 0
        log.info("model ready (batching=%s, delay=%d ms)", self.batching, self.delay_ms)

    # -- segment API -------------------------------------------------------------
    def new_segment(self, stream: _WorkerStream):
        if self.batching == "sequential":
            from mlx_audio.stt.models.voxtral_realtime.streaming import VoxtralStreamingSession

            sess = VoxtralStreamingSession(
                self.m, temperature=0.0, transcription_delay_ms=self.delay_ms, max_tokens=self.max_tokens
            )
            return _SeqSeg(stream, sess, self.n_left, self.n_delay)
        return _PackedSeg(stream, self)

    def feed(self, seg, samples: np.ndarray) -> None:
        seg.samples += int(samples.size)
        if self.batching == "sequential":
            seg.session.feed(samples)
            return
        self._seed(seg)
        self._feed_raw(seg, samples)

    def _feed_raw(self, seg, samples: np.ndarray) -> None:
        seg.raw_fed += int(samples.size)
        self._ingest_mel(seg, seg.smel.append(samples))

    def close_segment(self, seg) -> None:
        seg.closing = True
        if self.batching == "sequential":
            seg.session.close()
            return
        self._seed(seg)
        right = np.zeros(((self.n_delay + 1) + 10) * self.raw_tok, dtype=np.float32)
        self._ingest_mel(seg, seg.smel.append(right))
        self._ingest_mel(seg, seg.smel.close())
        if seg.pending_mel is not None and seg.pending_mel.shape[1]:
            seg.conv.append(seg.sconv.step(seg.pending_mel))
            seg.pending_mel = None
        seg.flushed_close = True

    def segment_done(self, seg) -> bool:
        if self.batching == "sequential":
            return seg.session.done
        return seg.done

    def memory_used(self) -> int:
        if self.m is None:
            return 0
        return int(self.mx.get_active_memory() + self.mx.get_cache_memory())

    def release_memory(self) -> None:
        if self.m is not None:
            self.slots.release_stale(set())
            self.mx.clear_cache()

    def memory_info(self):
        info = super().memory_info()
        info["cache_limit_gb"] = round(self.cache_limit / (1 << 30), 2)
        if self.m is not None:
            info["memory_peak_gb"] = round(self.mx.get_peak_memory() / (1 << 30), 2)
        return info

    def soft_flush(self, seg) -> bool:
        """End of utterance without losing context (packed mode only).

        Inject silence covering the transcription delay so every word spoken so
        far is decoded, then continue the same decoder state. The flush is done
        once the decoder has passed the speech end plus the delay.
        """
        if self.batching != "packed" or self.flush_mode != "continue":
            return False
        self._seed(seg)
        speech_end_tok = -(-seg.raw_fed // self.raw_tok)
        seg.flush_target = speech_end_tok + self.n_delay + 3
        seg.flushing = True
        pad_tok = self.n_delay + 5
        seg.injected_tok += pad_tok
        self._feed_raw(seg, np.zeros(pad_tok * self.raw_tok, dtype=np.float32))
        return True

    def soft_flush_done(self, seg) -> bool:
        done = seg.prefilled and seg.pos >= seg.flush_target
        # Otherwise: nothing left to decode until new audio, which the marker holds back.
        if not done and not seg.conv:
            done = seg.n_adapter <= seg.pos if seg.prefilled else seg.n_adapter < self.prompt_len
        if done:
            seg.flushing = False
        return done

    def _t(self, seg, pos: int) -> float:
        """Approximate stream time of a token emitted at decoder position pos."""
        audio_tok = max(0, pos - self.n_left - self.n_delay - getattr(seg, "injected_tok", 0))
        return seg.stream.offset_samples / SAMPLE_RATE + min(audio_tok * TOKEN_S, seg.samples / SAMPLE_RATE)

    # -- scheduling ------------------------------------------------------------
    def step(self, segs) -> bool:
        if self.batching == "sequential":
            progressed = False
            for seg in segs:
                before = len(seg.session.generated)
                for delta in seg.session.step(max_decode_tokens=8):
                    self.seg_emit(seg, delta, self._t(seg, seg.session._pos))
                progressed |= len(seg.session.generated) != before or (seg.closing and seg.session.done)
            return progressed
        t0 = time.perf_counter()
        progressed = self._encode(segs)
        self.stats["enc_s"] = self.stats.get("enc_s", 0.0) + time.perf_counter() - t0
        for seg in segs:
            if not seg.prefilled and not seg.done:
                if seg.n_adapter >= self.prompt_len:
                    self._prefill(seg)
                    progressed = True
                elif seg.flushed_close and not seg.conv:
                    seg.done = True  # closed before enough audio for a prompt
                    progressed = True
        t2 = time.perf_counter()
        for _ in range(self.decode_steps):
            if not self._decode(segs):
                break
            progressed = True
            self.stats["dec_steps"] = self.stats.get("dec_steps", 0) + 1
        self.stats["dec_s"] = self.stats.get("dec_s", 0.0) + time.perf_counter() - t2
        return progressed

    # -- packed implementation -------------------------------------------------
    def _seed(self, seg) -> None:
        if not seg.left_seeded:
            seg.left_seeded = True
            self._feed_raw(seg, np.zeros(self.n_left * self.raw_tok, dtype=np.float32))

    def _ingest_mel(self, seg, mel) -> None:
        mx = self.mx
        if mel is None or mel.shape[1] == 0:
            return
        if seg.pending_mel is not None:
            mel = mx.concatenate([seg.pending_mel, mel], axis=1)
        usable = mel.shape[1] - (mel.shape[1] % self.mel_group)
        seg.pending_mel = mel[:, usable:] if usable < mel.shape[1] else None
        if usable:
            # The conv stem is stateful and chunking-invariant; one call per batch of groups.
            out = seg.sconv.step(mel[:, :usable])
            if out.shape[0]:
                seg.conv.append(out)

    def _encode(self, segs) -> bool:
        mx = self.mx
        enc = self.m.encoder
        work = []
        for s in segs:
            if not s.conv:
                continue
            urgent = s.flushed_close or s.flushing or not s.prefilled
            if not urgent and sum(c.shape[0] for c in s.conv) < self.enc_min_frames:
                continue
            frames = mx.concatenate(s.conv, axis=0) if len(s.conv) > 1 else s.conv[0]
            # Bound one stream's share of a round (and stay inside the
            # encoder's 750-frame sliding window); the rest waits a round.
            s.conv = [frames[ENC_MAX_FRAMES:]] if frames.shape[0] > ENC_MAX_FRAMES else []
            work.append((s, frames[:ENC_MAX_FRAMES]))
        if not work:
            return False
        lens = [x.shape[0] for _, x in work]
        x = mx.concatenate([c for _, c in work], axis=0) if len(work) > 1 else work[0][1]
        masks = [s.enc_cache[0].make_mask(n, window_size=self.enc_sw, return_array=True) for (s, _), n in zip(work, lens)]
        for li, layer in enumerate(enc.transformer_layers):
            att = layer.attention
            h = layer.attention_norm(x)
            q, k, v = att.wq(h), att.wk(h), att.wv(h)
            outs, off = [], 0
            for (s, _), n, mask in zip(work, lens, masks):
                outs.append(self._attend(att, q[off : off + n], k[off : off + n], v[off : off + n], s.enc_pos, s.enc_cache[li], mask, att.n_heads, att.n_heads))
                off += n
            x = x + att.wo(mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0])
            h = layer.ffn_norm(x)
            x = x + layer.feed_forward_w2(_silu(layer.feed_forward_w1(h)) * layer.feed_forward_w3(h))
        x = enc.transformer_norm(x)
        # 4x downsample per stream, then one packed adapter projection.
        groups, owners, off = [], [], 0
        for (s, _), n in zip(work, lens):
            s.enc_pos += n
            part = x[off : off + n]
            off += n
            if s.ds_buf is not None:
                part = mx.concatenate([s.ds_buf, part], axis=0)
            usable = part.shape[0] - part.shape[0] % self.ds
            s.ds_buf = part[usable:] if usable < part.shape[0] else None
            if usable:
                groups.append(part[:usable].reshape(usable // self.ds, enc.config.dim * self.ds))
                owners.append(s)
        if groups:
            y = mx.concatenate(groups, axis=0) if len(groups) > 1 else groups[0]
            y = enc.audio_language_projection_2(_gelu(enc.audio_language_projection_0(y)))
            off = 0
            for s, g in zip(owners, groups):
                n = g.shape[0]
                piece = y[off : off + n]
                off += n
                s.adapter.append(piece)
                s.n_adapter += n
            mx.eval([s.adapter[-1] for s in owners])
        else:
            mx.eval([s.enc_cache[-1].keys for s, _ in work])
        return True

    def _attend(self, att, q, k, v, offset, cache, mask, n_heads, n_kv):
        mx = self.mx
        n = q.shape[0]
        hd = att.head_dim
        q = q.reshape(1, n, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(1, n, n_kv, hd).transpose(0, 2, 1, 3)
        v = v.reshape(1, n, n_kv, hd).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, hd, traditional=True, base=att.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, hd, traditional=True, base=att.rope_theta, scale=1.0, offset=offset)
        k, v = cache.update_and_fetch(k, v)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (hd**0.5), mask=mask)
        return o.transpose(0, 2, 1, 3).reshape(n, n_heads * hd)

    def _adapter_rows(self, seg, start: int, end: int):
        mx = self.mx
        if len(seg.adapter) > 1:
            seg.adapter = [mx.concatenate(seg.adapter, axis=0)]
        return seg.adapter[0][start:end]

    def _prefill(self, seg) -> None:
        mx = self.mx
        dec = self.m.decoder
        embeds = self._adapter_rows(seg, 0, self.prompt_len) + self.prompt_embeds
        h, cache = dec.forward(embeds, start_pos=0)
        logits = dec.logits(h[-1])
        tok = mx.argmax(logits)
        mx.eval(tok)
        seg.next_tok = int(tok.item())
        seg.slot = self.slots.acquire(seg, cache, self.prompt_len)
        seg.prefilled = True

    def _emit_token(self, seg, token: int) -> None:
        seg.generated += 1
        if token != self.eos:
            seg.detok.add_token(token)
            if text := seg.detok.last_segment:
                self.seg_emit(seg, text, self._t(seg, seg.pos))
        if token == self.eos or seg.generated > self.max_tokens:
            seg.detok.finalize()
            if text := seg.detok.last_segment:
                self.seg_emit(seg, text, self._t(seg, seg.pos))
            seg.done = True

    def _decode(self, segs) -> bool:
        """One packed decoder step for every stream that has its next audio frame."""
        mx = self.mx
        dec = self.m.decoder
        ready, progressed = [], False
        for s in segs:
            if not s.prefilled or s.done:
                continue
            if s.n_adapter > s.pos:
                ready.append(s)
            elif s.flushed_close and not s.conv:
                # Closed and out of audio: the right padding already gave the
                # model room to finish; take the pending token as the last one.
                self._emit_token(s, s.next_tok)
                if not s.done:
                    s.detok.finalize()
                    if text := s.detok.last_segment:
                        self.seg_emit(s, text, self._t(s, s.pos))
                    s.done = True
                progressed = True
        if not ready:
            return progressed
        sl = self.slots
        sl.release_stale({id(s) for s in segs if not s.done})
        sl.ensure_width(max(s.pos for s in ready))
        n, width = sl.cap, sl.width
        ready_rows = {s.slot: s for s in ready}
        rows = [ready_rows.get(i) for i in range(n)]
        # Per-row position: ready rows decode at pos; other active rows write
        # (ignored) garbage at their own next position; free rows at 0.
        pos = [r.pos if r is not None else (o.pos if o is not None else 0) for r, o in zip(rows, sl.owner)]
        ring = width >= sl.window
        wpos = [p % width if ring else p for p in pos]
        toks = mx.array([r.next_tok if r is not None else 0 for r in rows])
        zero = mx.zeros((self.m.config.decoder.dim,), dtype=sl.dtype)
        audio = mx.stack([self._adapter_rows(r, r.pos, r.pos + 1)[0] if r is not None else zero for r in rows])
        x = audio + dec.tok_embeddings(toks)
        valid = [min(p + 1, width) if r is not None else 1 for p, r in zip(pos, rows)]
        mask = mx.where(
            mx.arange(width)[None, :] < mx.array(valid)[:, None], 0.0, float("-inf")
        ).astype(sl.dtype)[:, None, None, :]
        offsets = mx.array(pos)
        kvh, hd = sl.kv, sl.hd
        idx = ((mx.arange(n)[:, None] * kvh + mx.arange(kvh)[None, :]) * width + mx.array(wpos)[:, None]).reshape(-1)
        scales = dec._ada_scales
        for li, layer in enumerate(dec.layers):
            att = layer.attention
            h = layer.attention_norm(x)
            q = att.wq(h).reshape(n, 1, att.n_heads, hd).transpose(0, 2, 1, 3)
            k = att.wk(h).reshape(n, 1, kvh, hd).transpose(0, 2, 1, 3)
            v = att.wv(h).reshape(n * kvh, hd)
            q = mx.fast.rope(q, hd, traditional=True, base=att.rope_theta, scale=1.0, offset=offsets)
            k = mx.fast.rope(k, hd, traditional=True, base=att.rope_theta, scale=1.0, offset=offsets)
            kf = sl.keys[li].reshape(-1, hd)
            kf[idx] = k.reshape(n * kvh, hd)
            vf = sl.values[li].reshape(-1, hd)
            vf[idx] = v
            sl.keys[li] = kf.reshape(n, kvh, width, hd)
            sl.values[li] = vf.reshape(n, kvh, width, hd)
            o = mx.fast.scaled_dot_product_attention(
                q, sl.keys[li], sl.values[li], scale=1.0 / (hd**0.5), mask=mask
            )
            x = x + att.wo(o.transpose(0, 2, 1, 3).reshape(n, att.n_heads * hd))
            h = layer.ffn_norm(x)
            if layer.ada_rms_norm_t_cond is not None and scales is not None and scales[li] is not None:
                h = h * (1.0 + scales[li])
            x = x + layer.feed_forward_w2(_silu(layer.feed_forward_w1(h)) * layer.feed_forward_w3(h))
        logits = dec.logits(dec.norm(x))
        nxt = mx.argmax(logits, axis=-1)
        mx.eval(nxt, sl.keys, sl.values)
        new = nxt.tolist()
        for s in ready:
            prev = s.next_tok
            s.next_tok = int(new[s.slot])
            self._emit_token(s, prev)
            if not s.done:
                s.pos += 1
        self._steps += 1
        if self._steps % 256 == 0:
            mx.clear_cache()
        return True


def _silu(x):
    import mlx.nn as nn

    return nn.silu(x)


def _gelu(x):
    import mlx.nn as nn

    return nn.gelu(x)
