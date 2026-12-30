"""Offline Earlybird CPU worker. Standard I/O is a private socket to eaRS."""

import hashlib
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np


# The reviewed custom decoder ships beside, not inside, the safetensors.
# Accept only these exact bytes from sahilmahendrakar/Earlybird-29M
# b24d6bd6b92ab2a0ef31e438b775662d495c0860. Never import from the model path.
FILES = {
    "earlybird.py": "97f189797f288a876adb97494ab14577fd8d35b9f435e9dc3f2ab9e39ff116a9",
    "earlybird.safetensors": "ef56c731f5270515e27f2fbd32a95b86b47b34874a58fccd1800d4f154695be2",
    "config.json": "60a8c3595143aee9253aa679bc3369cdc582a2b48d362a5775dd0c1eaf0bb754",
    "generation_config.json": "76738b486ca48ac8504af13a4978f62ff80502be99ed0dd9fdc286cfa8f9cb99",
    "tokenizer.json": "3f8d7c0b5de24149c35ed0a56d88af2ab2a2a0b6c25a90448efa802b074ab987",
    "tokenizer_config.json": "83b7b9730c9a9b4c794985f4ddd865edf125bce0cf1c00ccfe46561a11957a57",
}


def load(root):
    # Use a private snapshot to prevent substitutions between verification
    # and loading. This also excludes extra import hooks and bytecode.
    with tempfile.TemporaryDirectory(prefix="ears-earlybird-") as directory:
        for name, digest in FILES.items():
            with (root / name).open("rb") as source:
                data = source.read(18_000_000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Earlybird checksum mismatch for {name}")
            (Path(directory) / name).write_bytes(data)
        spec = importlib.util.spec_from_file_location(
            "earlybird", Path(directory) / "earlybird.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Earlybird.from_pretrained(directory, threads=1)


def run(model):
    source, target = sys.stdin.buffer, sys.stdout.buffer
    stream = model.stream(guess=0)
    target.write(b"EAR1")
    target.flush()
    while header := source.read(5):
        op, count = struct.unpack("<cI", header)
        if count > 1280:
            raise ValueError("invalid Earlybird block")
        pcm = np.frombuffer(source.read(4 * count), dtype="<f4", count=count)
        if op == b"A" and count == 1280:
            (update,) = stream.feed(pcm)
            text = update.text
        elif op == b"F" and count < 1280:
            # The encoder frames audio every 5 ms. Keep the final fraction
            # of a frame by rounding up with silence only at this boundary.
            stream.feed(np.pad(pcm, (0, -count % 80)))
            text = stream.finish().text
            stream.reset()
        elif op == b"X" and count == 0:
            stream.reset()
            text = ""
        else:
            raise ValueError("invalid Earlybird operation")
        data = text.encode("utf-8")
        target.write(struct.pack("<I", len(data)) + data)
        target.flush()


if __name__ == "__main__":
    run(load(Path(sys.argv[1])))
