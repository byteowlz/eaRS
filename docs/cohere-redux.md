# Cohere Nano Redux (experimental host backend)

eaRS can run the public [Apache-2.0 Redux checkpoint](https://huggingface.co/d-s-b/cohere-nano-redux-1.58bit) locally. This is the **step-22,000** checkpoint by Deepesh Bansal, distilled from [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). eaRS does not redistribute the weights or use the author's native inference engine. The reference worker unpacks the released tensors to FP32 in memory and runs the Transformers model on CPU. The model file is 167 MiB; runtime RAM and Python dependencies are much larger than that. It is not a browser download.

## Install and try

Use the canonical eaRS checkout on Unix, with Rust, `uv`, and the Hugging Face `hf` CLI. Provision explicitly once (network required):

```bash
MODEL_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/ears/cohere-redux"
hf download d-s-b/cohere-nano-redux-1.58bit cohere-nano-redux.bin \
  --revision 2631330c1dadf86fe153a32ca801e7b550dda504 --local-dir "$MODEL_DIR"
hf download CohereLabs/cohere-transcribe-2.0-nano \
  config.json generation_config.json chat_template.jinja processor_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json \
  alignment_tokenizer/tokenizer.json alignment_tokenizer/tokenizer_config.json \
  --revision bb5db01cc62986c11ea68c7e141ca95a262cc35b \
  --local-dir "$MODEL_DIR/nano-metadata"
uv sync --script tools/cohere-redux-sidecar/redux.py --python 3.12
cargo build --locked --release --no-default-features --features cohere-redux --bin ears
```

The worker checks the exact 175,184,448-byte CNRD file and SHA-256 `63585974246d9884d0b9a278f1b029e6545144af63441b7d3473ea9069ca532c` before using it. Serving never downloads the model or dependencies. The worker communicates over an inherited Unix socket; it never opens a listening port and does not write WAVs.

Add to `${XDG_CONFIG_HOME:-$HOME/.config}/ears/config.toml`, using real **absolute paths**:

```toml
[cohere_redux]
command = [
  "/path/to/uv", "run", "--offline", "--python", "3.12", "--script",
  "/path/to/eaRS/tools/cohere-redux-sidecar/redux.py",
  "--model", "/path/to/cohere-redux/cohere-nano-redux.bin",
  "--metadata", "/path/to/cohere-redux/nano-metadata", "--serve",
]
```

```bash
target/release/ears server run --engine cohere-redux --bind 127.0.0.1:8765
# In another shell:
target/release/ears --server ws://127.0.0.1:8765/ --lang de --file clip.wav
```

To test alongside an existing server, use a separate config/state directory and different unused loopback port. To offer Redux as a second engine, build with the usual features plus `cohere-redux`, configure the worker, and keep the existing `--engine`. An empty command disables Redux.

## Oqto and fxln

- **Oqto:** use its existing hosted eaRS route. For paired devices using the Oqto runner, point `OQTO_VOICE_EARS_URL` at the loopback eaRS WebSocket on that host. Standalone browser/native dictation keeps its existing on-device recognizer.
- **fxln Character Lab:** set `ears_url = "ws://127.0.0.1:8765/"` under `[speech]` on the fxln host. The relay uses the eaRS server's default model; no model is downloaded to the browser.

The English and German upstream sample WAVs were checked through the eaRS file CLI, the Oqto eaRS SDK, and the fxln Character Lab speech relay. This verifies the host speech paths, not a physical microphone or a deployed app. The worker serves one session at a time and emits text after a speech boundary or finish (and at 30 s for very long utterances), not live partials. It has no word-level alignment. Cross-language switches inside one utterance and accuracy versus existing engines are not qualified. The author's native latency does not apply to this reference runtime.
