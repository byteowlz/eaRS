# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.5", "torch==2.15.0", "transformers==5.27.1"]
# ///
"""Offline reference inference for the public Cohere Nano Redux step-22000 export."""

import argparse
import hashlib
import json
import mmap
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, CohereAsrV2Config, CohereAsrV2ForConditionalGeneration
from transformers.generation import GenerationConfig

MODEL_SIZE = 175_184_448
MODEL_SHA256 = "63585974246d9884d0b9a278f1b029e6545144af63441b7d3473ea9069ca532c"
MODEL_NAME = "cohere-nano-redux.bin"
LANGUAGES = ("en", "es", "fr", "de", "it", "pt", "nl", "pl", "el", "zh", "ja", "ko", "vi", "ar")
RATE = 16000
MAX_SECONDS = 30
HEADER = struct.Struct("<4s23I5Q")
ENTRY = struct.Struct("<64s6I4Q")


def tensor_name(name):
    if name == "dec.proj_out":
        return "proj_out.weight"
    if name == "dec.embed_tokens":
        return "model.decoder.embed_tokens.weight"
    prefix, _, suffix = name.partition(".")
    if ".pointwise_conv" in suffix:
        suffix = suffix.replace(".linear.", ".")
    module = {"enc": "encoder", "dec": "decoder", "proj": "multi_modal_projector"}[prefix]
    return f"model.{module}.{suffix}"


def unpack_weights(data, kind, shape, scales=None):
    if kind == 0:
        return np.frombuffer(data, dtype="<f4").reshape(shape).copy()
    packed = np.frombuffer(data, dtype=np.uint8)
    factors = np.frombuffer(scales, dtype="<f4" if kind == 2 else "<f2").astype(np.float32)
    if kind == 2:
        vals = packed.reshape(-1, shape[-1]).astype(np.float32) - 128
    elif kind in (3, 4):
        bits = 2 if kind == 3 else 4
        vals = ((packed[:, None] >> np.arange(0, 8, bits, dtype=np.uint8)) & ((1 << bits) - 1))
        if kind == 3 and np.any(vals == 3):
            raise ValueError("Invalid ternary code")
        vals = vals.reshape(-1, 128).astype(np.float32) - (1 if kind == 3 else 8)
    else:
        raise ValueError(f"Unsupported CNRD encoding {kind}")
    return (vals * factors[:, None]).reshape(shape)


def read_cnrd(buf, expected):
    magic, version, count, *_dims, table, tok, tok_size, start, end = HEADER.unpack_from(buf)
    if (magic, version, count, table, end) != (b"CNRD", 1, 906, 256, len(buf)):
        raise ValueError("Unexpected CNRD header")
    if not table + ENTRY.size * count <= tok < tok + tok_size <= start < end:
        raise ValueError("Invalid CNRD sections")
    embedded_tokenizer = buf[tok : tok + tok_size]
    seen = set()
    for i in range(count):
        raw, kind, ndim, *fields = ENTRY.unpack_from(buf, table + i * ENTRY.size)
        name = raw.partition(b"\0")[0].decode("ascii")
        key = name if name == "mel_filters" else tensor_name(name)
        if key in seen or key not in expected or not 1 <= ndim <= 4:
            raise ValueError(f"Unexpected CNRD tensor {name}")
        seen.add(key)
        shape = tuple(fields[:ndim])
        pos, size, spos, ssize = fields[4:]
        if name.endswith(".num_batches_tracked") and shape == (1,) and expected[key] == ():
            pass  # The exporter represents scalar tensors as one-element arrays.
        elif shape != expected[key] and shape + (1,) != expected[key]:
            raise ValueError(f"Unexpected CNRD shape for {name}: {shape}")
        elems = int(np.prod(shape))
        group = shape[-1] if kind == 2 else 128
        if kind not in (0, 2, 3, 4) or (kind in (3, 4) and shape[-1] % group):
            raise ValueError(f"Invalid CNRD encoding for {name}")
        want_size = {0: elems * 4, 2: elems, 3: elems // 4, 4: elems // 2}[kind]
        want_ssize = 0 if kind == 0 else elems // group * (4 if kind == 2 else 2)
        if size != want_size or not start <= pos < pos + size <= end or ssize != want_ssize:
            raise ValueError(f"Invalid CNRD tensor extent for {name}")
        if ssize and not start <= spos < spos + ssize <= end:
            raise ValueError(f"Invalid CNRD scale extent for {name}")
        scales = buf[spos : spos + ssize] if ssize else None
        value = unpack_weights(buf[pos : pos + size], kind, shape, scales).reshape(expected[key])
        yield key, value
    yield "tokenizer", embedded_tokenizer


class Redux:
    def __init__(self, path, metadata, threads=4):
        torch.set_num_threads(threads)
        cfg = CohereAsrV2Config.from_json_file(metadata / "config.json")
        if cfg.encoder_config.hidden_size != 768 or cfg.encoder_config.num_hidden_layers != 24:
            raise ValueError("Expected the Nano config, not the full Cohere model")
        cfg.tie_word_embeddings = False  # The published pack quantizes input and output separately.
        with torch.device("meta"):
            self.model = CohereAsrV2ForConditionalGeneration(cfg)
        self.model.alignment_head = None  # The released weights omit it.
        expected = {key: tuple(value.shape) for key, value in self.model.state_dict().items()}
        expected["mel_filters"] = (128, 257)
        with Path(path).open("rb") as f:
            if f.seek(0, 2) != MODEL_SIZE:
                raise ValueError("Wrong size for the pinned public Redux export")
            f.seek(0)
            if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("Wrong SHA-256 for the pinned public Redux export")
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                params = {}
                for key, val in read_cnrd(buf, expected):
                    if key == "tokenizer":
                        if json.loads(val) != json.loads((metadata / "tokenizer.json").read_bytes()):
                            raise ValueError("Nano tokenizer does not match the Redux export")
                    elif key == "mel_filters":
                        mel = val
                    else:
                        if key.endswith("num_batches_tracked"):
                            val = val.astype(np.int64)
                        params[key] = torch.from_numpy(val)
        # Rotary embeddings carry non-persistent buffers initialized by the model.
        for stack in (self.model.model.encoder, self.model.model.decoder):
            rotary = stack.rotary_emb
            stack.rotary_emb = type(rotary)(rotary.config)
        self.model.load_state_dict(params, assign=True, strict=True)
        self.model.eval()
        self.model.generation_config = GenerationConfig.from_pretrained(metadata, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(metadata, local_files_only=True)
        self.processor.feature_extractor.mel_filters = torch.from_numpy(mel)

    @torch.inference_mode()
    def decode(self, audio, lang):
        if not len(audio) or not np.any(audio):
            return ""
        if len(audio) > RATE * MAX_SECONDS or not np.isfinite(audio).all():
            raise ValueError("Expected finite audio up to 30 seconds")
        request = self.processor.apply_transcription_request(
            [audio], language=None if lang == "auto" else lang, transcript_mode="clean",
        )
        generated = self.model.generate(**request, do_sample=False, max_length=262)
        return self.processor.decode(generated, skip_special_tokens=True)[0].strip()


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected a 16 kHz mono PCM16 WAV")
        if source.getnframes() > RATE * MAX_SECONDS:
            raise ValueError("Expected a WAV no longer than 30 seconds")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768


def read_exact(reader, n):
    data = reader.read(n)
    if len(data) != n:
        raise EOFError("Truncated Redux worker request")
    return data


def serve(model, reader, writer):
    """Versioned protocol on an inherited socket, not a listening service."""
    writer.write(b"CNR1")
    writer.flush()
    while prefix := reader.read(4):
        if len(prefix) != 4:
            raise EOFError("Truncated Redux worker frame")
        count = struct.unpack("<I", prefix)[0]
        if not 0 < count <= RATE * MAX_SECONDS:
            raise ValueError("Invalid Redux worker sample count")
        length = read_exact(reader, 1)[0]
        if not 0 < length <= 4:
            raise ValueError("Invalid Redux worker language length")
        lang = read_exact(reader, length).decode("ascii")
        if lang not in ("auto", *LANGUAGES):
            raise ValueError("Invalid Redux worker language")
        pcm = np.frombuffer(read_exact(reader, count * 4), dtype="<f4").copy()
        text = model.decode(pcm, lang).encode("utf-8")
        if len(text) > 32768:
            raise ValueError("Oversize Redux worker response")
        writer.write(struct.pack("<I", len(text)))
        writer.write(text)
        writer.flush()


def self_test():
    from io import BytesIO

    half = np.array([0.5], dtype="<f2").tobytes()
    row = np.array([0.25], dtype="<f4").tobytes()
    np.testing.assert_array_equal(unpack_weights(bytes([0b10010010] * 32), 3, (1, 128), half),
                                  np.array([[0.5, -0.5, 0, 0.5] * 32]))
    np.testing.assert_array_equal(unpack_weights(bytes([0xF0] * 64), 4, (1, 128), half),
                                  np.array([[-4.0, 3.5] * 64]))
    np.testing.assert_array_equal(unpack_weights(bytes([127, 128, 130]), 2, (1, 3), row),
                                  np.array([[-0.25, 0, 0.5]]))

    class Stub:
        def decode(self, pcm, lang):
            np.testing.assert_array_equal(pcm, [0.25])
            assert lang == "de"
            return "Grüße"

    output = BytesIO()
    serve(Stub(), BytesIO(struct.pack("<IB2sf", 1, 2, b"de", 0.25)), output)
    expected = "Grüße".encode()
    assert output.getvalue() == b"CNR1" + struct.pack("<I", len(expected)) + expected
    print("Redux packed weights and worker protocol: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--self-test", action="store_true", help="Test encodings and protocol without weights")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17), metavar="1..16")
    parser.add_argument("--lang", choices=("auto", *LANGUAGES), default="auto")
    parser.add_argument("--serve", action="store_true", help="Use the eaRS worker protocol")
    parser.add_argument("wav", type=Path, nargs="?")
    a = parser.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.model or not a.metadata or a.serve == (a.wav is not None):
        parser.error("provide --model and --metadata, and either --serve or a WAV path")
    model = Redux(a.model, a.metadata, a.threads)
    if a.serve:
        serve(model, sys.stdin.buffer, sys.stdout.buffer)
    else:
        print(model.decode(read_wav(a.wav), a.lang))


if __name__ == "__main__":
    main()
