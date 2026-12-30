![ears_banner](banner.png)

# eaRS

eaRS streams speech to text in Rust. Fresh servers use [TinyASR](#local-tinyasr)
with automatic German and English recognition. You can add a local Cohere Nano
pass for the final words or choose Nemotron, Parakeet-TDT, Moonshine or a
transcribe.cpp GGUF model.

- **Server management**: `ears server start|stop` launches and controls the inference backend. [Optional paired/open HTTPS management](docs/server-management.md) adds client pairing, revocation and status; model reload and native pairing UI remain separate.
- **Client capture**: Running `ears` without subcommands streams microphone audio to the server and prints live transcripts.
- **Dictation**: `ears dictation start|stop` enables system-wide dictation with hotkey control, dictionary replacements, and transcript history.
- **Companion UI**: `ears-ui` (see `apps/ears-ui`) is an optional native desktop app (GPUI) with a floating dictation island, tray icon and settings for dictionaries, context profiles and overlay preferences. [Optional word/subtitle/pointer previews](docs/overlay-presentation.md) retain the current pill and defaults.

## Browser recognition

[`@byteowlz/ears-browser`](packages/browser/README.md) runs local streaming
recognition with Moonshine for English and German or [TinyASR](packages/browser/README.md#local-tinyasr-streaming)
with 94 selectable output codes. Both run locally on CPU/WebAssembly. An explicit eaRS WebSocket
adapter is also available. Callers own capture and UI.
See the [runtime compatibility and browser proof](docs/browser-recognition.md).

## Installation

### Using just (Recommended)

eaRS uses [just](https://github.com/casey/just) as a command runner. Install it first:

```bash
# macOS
brew install just

# Arch Linux
sudo pacman -S just

# Ubuntu/Debian
sudo apt install just

# Or via cargo
cargo install just
```

Then install eaRS with automatic hardware detection:

```bash

# Install with all features and auto-detected acceleration
just install-all

# Interactive installation - detects your hardware and offers feature selection
just install-ears

# Or use presets for specific configurations:
just install-ears-metal         # macOS with Metal acceleration (Apple Silicon)
just install-ears-cuda          # Linux/Windows with NVIDIA GPU (CUDA)
just install-ears-default       # CPU with TinyASR and Parakeet

# Install with custom feature combinations
just install-ears-features "apple,parakeet-rs,hooks"
```

The `just install-ears` command will:

1. Check system dependencies (Opus, plus Homebrew build tools on macOS)
2. Detect your hardware (GPU type, Wayland session, etc.)
3. Set appropriate environment variables (CUDA paths, Wayland compat, etc.)
4. Let you choose which features to enable
5. Build and install the binaries

**Available features:**

| Feature    | Description                                            |
| ---------- | ------------------------------------------------------ |
| `nvidia`   | CUDA for engines with a GPU backend (parakeet-rs, transcribe-cpp) |
| `apple`    | Metal for transcribe-cpp                               |
| `amd`      | Reserved (no effect yet)                               |
| `directml` | Reserved (no effect yet)                               |
| `tinyasr` | Local streaming, automatic language selection and verified model downloads (default) |
| `parakeet-rs` | Nemotron cache-aware streaming through parakeet-rs (default feature; ONNX Runtime is loaded at runtime) |
| `parakeet-tdt` | Parakeet-TDT 0.6B v3 utterance engine through parakeet-rs (default feature; same ONNX Runtime, no extra dependencies) |
| `moonshine` | Optional native CPU Moonshine Tiny or Small Streaming, including local fine-tuned ORT exports |
| `earlybird` | [Predictive English previews](#earlybird-optional) with a pinned CPU worker on Unix |
| `cohere-redux` | Experimental local Cohere Nano Redux backend on Unix; [setup](docs/cohere-redux.md) |
| `transcribe-cpp` | Enable ggml GGUF models via transcribe.cpp 0.6.0 (streaming models, plus offline ones such as Cohere Transcribe 2; built from source, needs cmake; `apple`/`nvidia` add Metal/CUDA compute) |
| `hooks`       | Enable shell command hooks for dictation state changes    |

### Manual Installation

If you prefer not to use just:

```bash
cargo install --locked --path .                               # TinyASR + Parakeet, CPU
cargo install --locked --path . --features nvidia             # add CUDA for Nemotron
cargo install --locked --path . --features moonshine          # add Moonshine
cargo install --locked --path . --features apple,transcribe-cpp # add transcribe.cpp (GGUF, Metal)
cargo install --locked --path . --no-default-features --features moonshine # Moonshine only
```

For a lightweight server build, use `--no-default-features --features tinyasr`.
A build without any engine (`--no-default-features`, as used by the desktop
client release) still provides the client, dictation and UI, but `ears server`
refuses to start with "this build has no ASR engine".

## System Dependencies

### Linux

eaRS links the system Opus library through `kaudio`: install `libopus-dev`
(Debian/Ubuntu), `opus-devel` (Fedora) or `opus` (Arch) plus `pkg-config`.

### macOS

On macOS, eaRS depends on Opus through `kaudio`; install the system Opus package so `audiopus_sys` does not fall back to its bundled CMake build:

```bash
brew install pkg-config opus cmake
```

If you see an `audiopus_sys` error mentioning `Compatibility with CMake < 3.5 has been removed from CMake`, Opus was not found by `pkg-config`. Install the packages above and rebuild. The `just check-deps` and `just install-*` recipes install these Homebrew dependencies automatically.

### Windows

No manual installation is required on Windows.

## Wayland/Linux Keyboard Emulation

eaRS dictation uses the Linux **uinput** kernel interface for reliable keyboard input. This approach works on both Wayland and X11, unlike X11-only tools like `xdotool`.

### Why uinput?

Wayland's security model prevents applications from injecting keystrokes into other windows using traditional X11 methods. eaRS solves this by creating a virtual keyboard device at the kernel level via `/dev/uinput`, which:

- Works on **all** Wayland compositors (Sway, Hyprland, KWin, GNOME, etc.)
- Works on X11 as well (unified codebase)
- Is compositor-agnostic (no protocol negotiation needed)
- Provides reliable, low-latency input

### Quick Setup

Run the automated setup script:

```bash
./scripts/setup-dictation-linux.sh
```

The script will:

1. Load the uinput kernel module
2. Configure uinput to load on boot
3. Create a udev rule for proper `/dev/uinput` permissions
4. Add your user to the `input` group
5. Verify the configuration

**You must log out and log back in after setup for group changes to take effect.**

### Manual Setup

If you prefer to configure manually:

```bash
# 1. Load the uinput kernel module
sudo modprobe uinput

# 2. Make it load on boot
echo "uinput" | sudo tee /etc/modules-load.d/uinput.conf

# 3. Create udev rule for proper permissions
echo 'KERNEL=="uinput", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' | \
    sudo tee /etc/udev/rules.d/99-uinput.conf
sudo udevadm control --reload-rules
sudo udevadm trigger

# 4. Reload uinput to apply permissions
sudo rmmod uinput && sudo modprobe uinput

# 5. Add your user to the input group
sudo usermod -a -G input $USER

# 6. Log out and log back in (required!)

# 7. Verify setup
groups | grep input
ls -l /dev/uinput
```

Expected output:

```
crw-rw---- 1 root input 10, 223 Dec 12 10:00 /dev/uinput
```

### Troubleshooting Dictation

| Issue                         | Solution                                                                       |
| ----------------------------- | ------------------------------------------------------------------------------ |
| "Failed to open /dev/uinput"  | Check permissions: `ls -l /dev/uinput` (should show `crw-rw---- 1 root input`) |
| Wrong group on /dev/uinput    | Create/update udev rule (step 3 above), then reload uinput                     |
| uinput module not loaded      | Run `sudo modprobe uinput` and verify with `lsmod \| grep uinput`              |
| Not in input group            | Run `groups \| grep input` - if missing, add yourself and **log out/in**       |
| Dictation startup fails       | Check logs at `$XDG_STATE_HOME/ears/dictation.log` (default: `~/.local/state/ears/dictation.log`) |
| Server unreachable on start   | `ears dictation start` now fails fast if the endpoint is not stably reachable; verify configured `dictation.servers` host/port (or `--server` URL) |
| Still not working after setup | Reboot to ensure all changes take effect                                       |

### How It Works

```
[Speech] -> [ears server] -> [WebSocket] -> [ears-dictation]
                                                   |
                                                   v
                                          [uinput device]
                                                   |
                                                   v
                                          [/dev/uinput]
                                                   |
                                                   v
                                          [Linux kernel]
                                                   |
                                                   v
                                        [Focused application]
```

The `src/virtual_keyboard.rs` module provides a cross-platform abstraction:

- **Linux**: Uses uinput directly (works on Wayland and X11)
- **macOS/Windows**: Falls back to enigo library

## Context profiles

Profiles change dictation per app: dictionaries, recognition language and how
text is inserted. They live in `~/.config/ears/profiles.toml` (hot-reloaded)
and can be edited in Settings, by hand, or with the CLI:

```bash
ears profile list | show NAME | add NAME --bundle-id ID ... | remove NAME
ears profile test --delay 5   # frontmost app and the profile it matches
ears profile prompt           # instructions a coding agent can follow to create profiles
```

All Settings choices are plain TOML too: `config.toml` (servers, shortcuts,
wake, auto-pause, dictionaries) and `ui.toml` (overlay, insert mode, language).

## Build

For development builds:

```bash
cargo build --release                                      # CPU only
cargo build --release --features apple                     # Apple Silicon (Metal)
cargo build --release --features nvidia                    # NVIDIA GPU (CUDA)
cargo build --release --features parakeet-rs               # Nemotron streaming
cargo build --release --features "apple,parakeet-rs,hooks" # Typical macOS build
```

All binaries are emitted into `./target/release/`.

## Just Commands Reference

| Command                              | Description                                            |
| ------------------------------------ | ------------------------------------------------------ |
| `just`                               | Show all available commands                            |
| `just install`                       | Prepare environment (detect hardware, fetch deps)      |
| `just install-ears`                  | Interactive installation with feature selection        |
| `just install-all`                   | Install with all features + auto-detected acceleration |
| `just install-ears-features "f1,f2"` | Install with specific features                         |
| `just check-deps`                    | Check/install system dependencies only                 |
| `just build`                         | Debug build                                            |
| `just build-release`                 | Release build                                          |
| `just check`                         | Fast compile check (no build)                          |
| `just test`                          | Run tests (uses cargo-nextest)                         |
| `just fmt`                           | Format code                                            |
| `just clippy` / `just lint`          | Run linter                                             |
| `just fix`                           | Auto-fix lint warnings                                 |
| `just clean`                         | Clean build artifacts                                  |
| `just update`                        | Update dependencies                                    |
| `just docs`                          | Generate and open documentation                        |

## Quick start

```bash
# 1. Start the transcription server (runs in the background)
./target/release/ears server start

# 2. Stream your microphone to the server and print live text
./target/release/ears

# 3. (Optional) Enable system-wide dictation
./target/release/ears dictation start

# 4. (Optional) Add speech-specific replacements
./target/release/ears dictionary add \
  --replacement "Nemotron" \
  --phrase "nemo tron" \
  --phrase "nemo trap"
```

Press `Ctrl+C` in the client to stop streaming. When you are done with the backend:

If the local server is not running, `ears` will start it automatically before connecting.

```bash
./target/release/ears server stop
```

## Local TinyASR

Start with `ears server start --bind 127.0.0.1:8765` for local use. The default
`auto` mode detects German or English for each turn. The first run downloads
about 71.5 MB for two recognizers, TinyLID and Silero. Audio stays on the
server. A browser using the separate local SDK keeps audio on the device.

```bash
ears tinyasr list                 # output code, spoken class and pack
ears tinyasr pull de en ja        # optional prefetch
ears server start --engine tinyasr --tinyasr-lang auto:de,en,ja
```

A fixed code such as `de` skips detection and loads one pack. Use `auto-8`
for German, English, French, Spanish, Italian, Portuguese, Russian and
Ukrainian. For other combinations choose one output per spoken class,
such as `auto:en,zh-Hant`. Each selected pack occupies memory on the
server. Clients can switch to loaded codes listed in `capabilities.languages`.
The [shared catalog](packages/browser/README.md#local-tinyasr-streaming)
distinguishes 94 writing choices and 74 spoken classes.

TinyASR verifies SHA-256 digests before loading. It checks
`$XDG_DATA_HOME/ears/tinyasr-v1` (normally `~/.local/share/ears/tinyasr-v1`)
and caches downloads under `ears/tinyasr/<revision>` in the OS cache.
For offline use, pass `--tinyasr-model-dir DIR` with the original
[`.tzf.gz` files, `silero_vad.onnx.gz` and, for automatic selection, `tinylid.bin.gz`](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models).
This disables TinyASR downloads. A missing or corrupt asset stops startup.

### Optional Cohere Nano finals

```bash
cargo install --locked --path . --features transcribe-cpp
ears server start --engine tinyasr --tinyasr-cohere-model cohere-transcribe-2.0-nano
```

The slug downloads a separate GGUF (about 528 MB). An existing Nano GGUF
path works offline. On macOS, build with `--features apple,transcribe-cpp`
to enable Metal. A requested model must load successfully at startup.
During dictation TinyASR streams drafts. At a pause, stop or drain, Nano
can revise the current turn before eaRS sends any words for insertion.
Nano revisions carry the turn's onset without per-word alignment.
If the language is unsupported, the model is busy, decoding fails, no text
returns or the turn exceeds 30 seconds, eaRS keeps the TinyASR words.
A silent turn never triggers a second pass.

The default pause for a TinyASR server is 1.6 seconds to preserve language
context through short pauses. Use `--boundary-vad-hangover-ms` to change it.
Push-to-talk clients can end an active turn explicitly or drain on release.

## Server commands

```bash
ears server start \
    [--bind 0.0.0.0:8765] \
    [--engine tinyasr|parakeet-rs|parakeet-tdt|moonshine|transcribe-cpp|earlybird] \
    [--tinyasr-lang auto|auto-8|auto:de,en,ja|de|...] [--tinyasr-model-dir DIR] \
    [--tinyasr-cohere-model /path/to/nano.gguf] \
    [--parakeet-rs-model /path/to/nemotron-model] \
    [--parakeet-rs-lang auto|en|de|es|ja] \
    [--parakeet-tdt-model /path/to/tdt-onnx] [--parakeet-tdt-interim-ms 1000] \
    [--parakeet-tdt-instances 1] [--parakeet-tdt-threads 0] \
    [--transcribe-cpp-model /path/to/model.gguf] \
    [--transcribe-cpp-lang auto|en|de|...] \
    [--cpu] [--timestamps] [--vad]

# Restart accepts the same arguments as start.
ears server restart --engine parakeet-rs --parakeet-rs-lang de
```

- `--bind`: Override the default bind address (`0.0.0.0:<port-from-config>`).
- `--engine` selects the starting engine. Fresh builds prefer TinyASR, then Nemotron, then Moonshine, depending on enabled features. With no explicit engine or TinyASR settings, existing Nemotron model, non-default language, thread settings or Nemotron CLI flags keep Nemotron as the default when compiled. Specify `--engine parakeet-rs` to keep using Nemotron on otherwise unconfigured servers. Kyutai has been removed: `--engine kyutai`, `--hf-repo` and `--with-kyutai` are rejected, and old `[storage]` / `[model]` config tables are ignored with a warning. The server refuses to start if the default engine cannot be loaded instead of silently serving another one. The legacy prkt-based `parakeet` engine and `parakeet-*` acceleration features have been removed; for Nemotron use `parakeet-rs` (with `nvidia` for CUDA).
- `--parakeet-rs-model`: Override `[parakeet_rs].model_dir`. parakeet-rs loads ONNX Runtime >= 1.24 at runtime: set `ORT_DYLIB_PATH`, or the server looks next to the `ears` binary, its sibling `lib/`, `/opt/homebrew/lib`, `/usr/local/lib` and the usual Linux library directories (`brew install onnxruntime` / `pacman -S onnxruntime`).
- `--parakeet-rs-lang`: Override `[parakeet_rs].language` (default `auto`); a dictation client `setlanguage` overrides it per session. The server advertises the codes it accepts in `capabilities.languages`, and Settings offers a Language field only when it does.
- `--parakeet-tdt-model`: Parakeet-TDT directory (overrides `[parakeet_tdt].model_dir`) with `encoder-model.onnx` (+ `.data`, or the int8 variant), `decoder_joint-model.onnx` and `vocab.txt`. Setting it also loads the engine next to the default one. With `--engine parakeet-tdt` and no directory, the pinned fp32 export `istupakov/parakeet-tdt-0.6b-v3-onnx@8f23f0c0` (about 2.5 GB, CC-BY-4.0, of `nvidia/parakeet-tdt-0.6b-v3`) downloads into the HF cache with SHA-256 checks. See [Parakeet-TDT v3](#parakeet-tdt-v3) below.
- `--parakeet-tdt-interim-ms`: Audio between revisable interim re-decodes of the current utterance (default 1000; `0` turns interims off).
- `--parakeet-tdt-instances` / `--parakeet-tdt-threads`: Model copies that decode at the same time (default 1) and ONNX Runtime threads per copy (default 0 = 4). Sessions are still bounded by `--max-sessions`.
- `--transcribe-cpp-model`: transcribe.cpp GGUF model (overrides `[transcribe_cpp].model_path`). Streaming models show interim text; models without a streaming path (e.g. `cohere-transcribe-2.0-nano`, 14 languages) are decoded once per utterance, so their text appears at each pause, drain or stop, with no interim preview. Accepts either an existing `.gguf` path or a known model slug, which is auto-downloaded from the `handy-computer` Hugging Face org into the shared HF cache on first use. Append `@QUANT` (e.g. `nemotron-3.5-asr-streaming-0.6b@Q5_K_M`) to pick a non-default quant. One session at a time: the model's compute lease is held per active stream.

Browse and pre-download models (requires the `transcribe-cpp` feature):

```bash
ears models list                 # show known streaming models
ears models pull                 # fzf-pick a model and download it
ears models pull nemotron        # seed the fuzzy picker with a query
ears models pull nemotron-3.5-asr-streaming-0.6b   # exact slug: download directly
ears models refresh              # update the local catalog to the latest list
```

`models pull` prints the cached `.gguf` path to stdout (so `--transcribe-cpp-model "$(ears models pull ...)"` works) and falls back to a numbered prompt when `fzf` is not installed.

The catalog is data, not code: `src/server/catalog.json` is baked into the binary (so `models list` works offline) and generated from the `handy-computer` Hugging Face org by `scripts/gen_catalog.py`. A weekly GitHub Action regenerates it and opens a PR, so newly published streaming models get picked up automatically; offline models are admitted only through the script's curated list (currently Cohere Transcribe 2 and 2 Nano). `ears models refresh` fetches the maintained catalog into the platform config dir (`~/.config/ears/models.json` on Linux, `~/Library/Application Support/ears/models.json` on macOS), which then overrides the baked copy — so you get new models without reinstalling. Set `EARS_CATALOG_URL` to point at a different source. Any `handy-computer/*-gguf` slug also works directly via `--transcribe-cpp-model`, listed or not.
- `--transcribe-cpp-lang`: Override `[transcribe_cpp].language` for multilingual GGUF models.
- `--cpu`: Force parakeet-rs (Nemotron and Parakeet-TDT) CPU execution (otherwise its GPU execution provider is used when available).
- `--timestamps`: Include word timestamps in the server stream.
- `--vad`: Reported in `status`; speech boundaries come from the engine-agnostic ingress VAD for every engine.

The server writes a PID file to `$XDG_STATE_HOME/ears/server.pid` (or `~/.local/state/ears/server.pid`). `ears server stop` stops the local server and associated local dictation. `ears server restart` keeps dictation alive so it reconnects to the new server automatically.

## Parakeet-TDT v3

`--engine parakeet-tdt` serves NVIDIA Parakeet-TDT 0.6B v3 (25 European languages, CC-BY-4.0) on CPU through ONNX Runtime. The model detects the language itself, so the engine advertises no language list and rejects `setlanguage`.

TDT is not a cache-aware streaming model, so the engine decodes whole utterances:

- **Words arrive per utterance**, at the server's speech boundary (a pause of `--boundary-vad-hangover-ms`, default 300 ms), at a drain or stop, or after 600 ms of silence when the client turned the boundary VAD off. Expect phrase-level insertion, like Moonshine, not Nemotron's word-by-word typing.
- **Interims**: while you speak, the current utterance is re-decoded every `interim_interval_ms` of audio and sent as a revisable `interim` (committed text plus the tentative utterance). Interims are skipped while a model copy is busy or the session is behind, and take at most a third of the wall time.
- **Left context**: each decode starts with up to `left_context_secs` (4 s) of the audio before the utterance; only words after it are used, so a short pause does not cut the model's context.
- **Long speech without pauses**: after `max_utterance_secs` (20 s) the words that end well before the buffer end are committed, so decode time stays bounded.
- Ordered `drain` works as for Nemotron: the terminal `final` holds the whole session, then `drained`.

On German FLEURS through the eaRS server it scores 6.1 % WER (offline Parakeet-TDT v3: 5.1 %, Nemotron: 11.0 %). On an M2 Ultra CPU one model copy (about 5.5 GB RAM) served 4 real-time streams without errors. Interims cost about 2.6x the CPU of the finals; for many streams raise `--parakeet-tdt-interim-ms` or set it to 0, or add model copies with `--parakeet-tdt-instances`.

```toml
[parakeet_tdt]
# model_dir = "~/Models/parakeet-tdt-0.6b-v3-onnx"   # unset: pinned export in the HF cache
interim_interval_ms = 1000
instances = 1            # model copies decoding at the same time
threads = 0              # ORT intra-op threads per copy (0 = 4)
max_utterance_secs = 20.0
endpoint_silence_ms = 600
left_context_secs = 4.0  # committed audio decoded before each utterance
```

## Native Moonshine (optional)

`just install-all` includes Moonshine on Apple Silicon and Linux x86_64/arm64.
Other targets skip it because native deployment is not yet qualified. You can
also select the feature explicitly:

```bash
just install-ears-features "apple,parakeet-rs,transcribe-cpp,hooks,moonshine" # Mac
# CPU-only trial: just install-ears-features "moonshine"

# Public German Tiny base: downloads once, then reuses the HF cache root.
ears server run --engine moonshine

# Local Tiny or Small Streaming bundle, including private fine-tunes.
ears server run --engine moonshine --moonshine-model /path/to/native-export

# In another terminal (file transcription or ordinary microphone dictation):
ears --server ws://127.0.0.1:8765 -f sample.wav
ears dictation start --server ws://127.0.0.1:8765 --engine moonshine
```

`--moonshine-model` overrides `[moonshine].model_dir` in `config.toml`. With neither set, the official German Tiny `quantized_26_08_24` runtime assets download from `download.moonshine.ai` into `$HF_HOME/moonshine/` (default `~/.cache/huggingface/moonshine/`), with pinned SHA-256 checks. These are **native ORT assets**, not the PyTorch checkpoint on HF; they are not presented as an HF Hub snapshot. `HF_HUB_OFFLINE=1` requires a complete verified cache.

A local model must be a **Tiny or Small Streaming native export bundle** containing `adapter.ort`, `cross_kv.ort`, `decoder_kv.ort`, `encoder.ort`, `frontend.model.ort`, `frontend.weights.ort`, `streaming_config.json`, and `tokenizer.bin`. A Transformers checkpoint or LoRA adapter directory cannot be loaded directly: export/merge it first. Existing private ORT bundles are supported without copying them into the public cache. Keep private weights outside git; all model-file symlink targets must be available on the machine running the server.

For quiet recordings, try `--moonshine-adaptive-gain` with `ears server run` or `ears-server`. The option is off by default. It boosts modulated low-level audio before speech detection and decoding. The server reads the local model size from `streaming_config.json` and rejects unknown dimensions.

The native model processes audio incrementally and emits revisable `Interim` previews. For safe keyboard insertion, only finalized lines become `Word` events: **expect phrase-level insertion, not Nemotron-style word-by-word typing**. One client session at a time; CPU execution; language is fixed by the model, not a session `--lang` prompt. This export has line-level timing, not exact per-word alignment. This is an opt-in trial, not a claim that fine-tune quality or no-speech regressions are resolved.

Repeated partial agreement still permits later word revisions; it is not a safe commit signal.

The [vendored `moonshine-rs` runtime](docs/moonshine-runtime-fix.md) includes the final-audio repair; pinned native build dependencies download once when not cached. Apple Silicon uses static libraries. On Linux, `just install-all` and `just install-ears-features` copy the SDK shared libraries beside the installed binaries; a manual `cargo install` also needs `bash scripts/install-moonshine-runtime.sh` (optional arguments: binary directory, Cargo target directory). Windows and Intel Mac native deployment are not yet qualified.

## Earlybird (optional)

[Earlybird 29M](https://huggingface.co/sahilmahendrakar/Earlybird-29M)
is an English-only Moonshine fine-tune with a custom 4-bit checkpoint.
The Rust server keeps one Python CPU worker warm on a private Unix socket
pair. The 16.8 MB weights expand in memory, and the Python runtime needs
additional space. It serves one session at a time. Defaults are unchanged.

Use a new private directory and install [uv](https://docs.astral.sh/uv/)
and curl. The setup script downloads the runtime and a pinned revision
of the public model. The server verifies the decoder and model files
before loading them offline. This build requires explicit engine selection.

```sh
cargo build --locked --release --no-default-features --features earlybird --bin ears-server
root="$HOME/.local/share/ears/earlybird-29m"
bash scripts/setup-earlybird.sh "$root"
export EARS_EARLYBIRD_PYTHON="$root/venv/bin/python"
export EARS_EARLYBIRD_MODEL="$root/model"
target/release/ears-server --engine earlybird --max-sessions 1 --bind 127.0.0.1:8765
```

The worker processes 80 ms blocks, with future-word guesses disabled.
Treat every interim as replaceable. Earlybird may revise even a confident
word and can add words on short commands. The server commits words at
speech boundaries, after 30 seconds of continuous audio, or on drain or
stop. Word timestamps indicate the start of the segment. An ordered drain
flushes the last fragment and sends the cumulative final transcript before
the matching acknowledgement. A cancelled connection discards its pending
audio. Command clients should wait for that final transcript and matching
acknowledgement before acting.

## Client options

```
./target/release/ears [--device 1] [--server ws://host:port/] [--timestamps] [--list-devices]
```

- `--list-devices`: Print available input devices and exit.
- `--device`: Select a specific capture device by index.
- `--server`: Point the client at a remote server (`ws://127.0.0.1:<config-port>/` by default).
- `ears-dictation --codec opus`: Use the bandwidth-saving Opus transport for a remote dictation server. It overrides `[dictation].codec`; PCM remains the accuracy-first default.
- `--timestamps`: Print the final transcript with per-word timing instead of live text.
- `--codec`: Audio transport codec, `pcm` (default) or `opus`. Opus cuts upstream
  bandwidth roughly 30x (~768 kbps raw f32 vs ~25 kbps) with no practical accuracy
  loss — useful when the server is remote or the link is slow. The client sends a
  `{"type":"setcodec","codec":"opus"}` command before streaming ogg-opus frames;
  third-party clients can do the same.

The client streams raw 24 kHz mono PCM to the server (or ogg-opus with `--codec opus`) and displays each live word as it appears. When the backend signals completion, the final transcript (and optional timestamps) is printed.

## Dictionary replacements

eaRS can apply a fast dictionary pass to dictation output before typing. This is useful for project names, product names, acronyms, and words that speech-to-text engines consistently mishear.

Dictionary entries map multiple observed phrases to one canonical replacement:

```toml
version = 1

[[entries]]
replace = "Nemotron"
phrases = ["nemo tron", "nemo trap", "nehmo tron"]

[[entries]]
replace = "byteowlz"
phrases = ["byte owls", "bite owls", "by alts"]
```

The default global dictionary lives at:

```text
$XDG_CONFIG_HOME/ears/dictionaries/global.toml
# or ~/.config/ears/dictionaries/global.toml
```

Manage it with:

```bash
ears dictionary list
ears dictionary add --replacement "oqto" --phrase "octo" --phrase "O Q T O"
ears dictionary remove --phrase "octo"
ears dictionary remove --replacement "oqto"
ears dictionary test "cute eye inside pie agent"
```

`dictionary add` is flag-based on purpose: `--replacement` is the canonical text, and each `--phrase` is an observed phrase to replace. Repeated adds for the same replacement merge into the existing entry. If a phrase already belongs to another entry, it is moved so each phrase has one owner. Use `dictionary remove --phrase "..."` to remove observed phrases, or `dictionary remove --replacement "..."` to remove an entire canonical entry.

`ears-dictation` hot-reloads dictionary files when they change. Multi-word phrases may span separate streaming events: ordinary text is typed immediately, while a possible dictionary-phrase prefix of at least two characters is held for up to 1.5 seconds awaiting the next word. Single letters remain immediate. After installing a new eaRS binary you still need to restart `ears-dictation` once; after that, dictionary edits are picked up automatically.

The ingress boundary VAD flushes the final uncommitted word after 300 ms of silence by default. Adjust the latency/phrase-pause trade-off with `ears server run --boundary-vad-hangover-ms <MS>` (or the equivalent `start`/`restart` command).

## Transcript history

Dictation transcript history is enabled by default. Live word events and final events are buffered in memory and periodically appended to JSONL files:

```text
$XDG_STATE_HOME/ears/transcripts/YYYY-MM-DD.jsonl
# or ~/.local/state/ears/transcripts/YYYY-MM-DD.jsonl
```

Unchanged live words omit the `replaced` field by default:

```json
{"ts":1782720576,"type":"word","raw":"and","changed":false}
{"ts":1782720576,"type":"word","raw":"nemo tron","replaced":"Nemotron","changed":true}
```

Buffers flush every few seconds, after enough events, on disconnect, and on shutdown. This avoids writing to disk for every live word while keeping recent dictation persisted.

## Automatic pause (opt-in)

`[dictation.auto_pause] idle_ms = 3000` requests a pause after three seconds of
capture-VAD silence and rearms wake locally, independently of ASR support or
connection. Pending transcription finishes separately; legacy/unconfirmed tails
are reported truthfully, not treated as timer success. Recording retention is
independent, and a held push-to-talk key is never cut. Default: off.
Tune `speech_threshold` (default `0.5`) in config.toml or Settings → Dictation →
Auto-pause; higher rejects more noise but may miss quiet speech.
See [configuration, protocol and qualification limits](docs/auto-pause.md).

## Wake speaker annotations (opt-in)

Desktop builds include CPU speaker recognition for local experiments. `ears speaker`
provides explicit enrollment, configuration previews, WAV probes and recent wake
annotations without a separate voqx installation. It does not filter audio or
restrict who can trigger existing wake actions. See [setup and qualification limits](docs/wake-speaker.md).

## Audio history (opt-in)

With `[dictation.audio_history] enabled = true`, dictation also keeps the audio of every committed utterance, so your own dictation becomes training and evaluation data (your voice, microphones and vocabulary). It is off by default and never enabled implicitly. While it is on, the "Dictation enabled" notification says `(audio history on)` and `ears dictation status` reports it.

```text
$XDG_STATE_HOME/ears/audio-history/index.jsonl                 # one record per utterance
$XDG_STATE_HOME/ears/audio-history/audio/YYYY-MM-DD/<id>.wav   # mono 16-bit, 24 kHz
```

Each record holds the utterance ID, UTC time, session ID, engine, backend, language, input device, duration, SHA-256, raw and dictionary-replaced transcript, the inserted text and the target app's bundle id (never a window title), with `label_status = "unreviewed"` and `training_eligible = false`.

- Local only: directories are `0700`, files `0600`, and a path inside a git repository is refused.
- Nothing is kept while an excluded app (password managers by default) is frontmost or while macOS Secure Event Input is active.
- `max_total_mb` and `max_age_days` delete the oldest utterances first.
- Only enable it for your own speech; do not retain meetings or other people. Keeping audio is not consent to voice cloning, speaker enrollment, upload or redistribution.

```bash
ears dictation history path                       # directory and whether retention is on
ears dictation history list [--json]
ears dictation history audio-path ID              # verified local WAV path for playback, e.g. afplay on macOS
ears dictation history export --out DIR           # copies audio + manifest.jsonl with session-disjoint split hints
ears dictation history purge --id ID | --session ID | --before YYYY-MM-DD | --all
```

For capture-owned acoustic boundaries instead of ASR-arrival slicing, see
[client-side VAD](docs/client-vad.md). This optional mode saves untranscribed clips
and keeps original recognition as explicitly unassigned suggestions; it never
silently creates training pairs. [Microphone conversion](docs/audio-input.md)
preserves continuous resampling state and original amplitude.

Utterance audio is cut from the first recognised word (minus `pre_roll_ms`) to the server's end-of-speech boundary, by arrival time. It is suitable as training data but is not authoritative speaker-gate evidence.

## Configuration

Runtime configuration lives at:

```
$XDG_CONFIG_HOME/ears/config.toml
# or ~/.config/ears/config.toml
```

Key sections:

- `[tinyasr]` accepts `language`, `model_dir` and `cohere_model`. CLI flags override individual fields.
- `[parakeet_rs]`: Set the default Nemotron model directory and multilingual language prompt. CLI server flags override these values; client `--lang` overrides the language per session.
- `[parakeet_tdt]`: Parakeet-TDT v3 model directory, interim interval, model copies and threads (see [Parakeet-TDT v3](#parakeet-tdt-v3)).
- `[transcribe_cpp]`: Set the default transcribe.cpp GGUF model path and language hint (requires the `transcribe-cpp` feature).
- `[dictation].codec`: Set `"pcm"` (default, accuracy-first) or `"opus"` (bandwidth-saving for remote servers). `ears-dictation --codec` overrides the config value.
- `[server]`: Default WebSocket port used by `ears server start` and the capture client.
- `[dictation]`: Enable live typing and configure in-app hotkeys.
- Linux specifics (tray, Hyprland window rules, microphone, `uinput` typing): [docs/linux.md](docs/linux.md).
- `[hotkeys]`: Set hotkey bindings and mode (`toggle`, `push_to_talk`, or `hybrid`).
- `[hotkeys].push_to_talk`: Add a dedicated hold-to-talk key alongside any mode, including
  modifier-only ones (`right_option`, `right_cmd`, `fn`) and `cmd+…` chords. Hold, speak,
  release to insert; a release under 300 ms, or another key during a modifier-only hold,
  discards the take instead of inserting it (the Hex app's rule).
- `[dictation]`: `start_paused = true|false` controls whether dictation starts paused or live.
- `[dictation.notifications]`: Toggle desktop popups and customise start/pause/stop messages shown for dictation state changes.
- `[dictation.hooks]` (requires `cargo build --features hooks`): Run shell commands on start, pause, or stop transitions (e.g., change colours in status bars).
- `[replacement]`: Enable dictionary replacement, configure dictionary paths, and choose case-sensitive matching.
- `[transcripts]`: Enable transcript JSONL history and configure buffering.

Example engine, replacement, and transcript settings:

```toml
[parakeet_rs]
model_dir = "~/Models/parakeet-rs/nemotron-3.5-asr-streaming-0.6b-onnx"
language = "auto"

[replacement]
enabled = true
dictionary_paths = ["~/.config/ears/dictionaries/global.toml"]
case_sensitive = false

[transcripts]
enabled = true
path = "default"
store_raw = true
store_replaced = true
store_unchanged_replaced = false
flush_interval_ms = 2000
flush_max_events = 50
```

If the file does not exist, it is created on first run together with the reference audio bundle.

## WebSocket protocol

The server emits JSON events:

- `{"type":"word","word":"hello","start_time":1.23,"end_time":null}` – live word updates.
- `{"type":"final","text":"…","words":[…]}` – final transcript with timestamp list.

Clients may send `{"type":"stop"}` to end the current session (the capture client does this automatically when interrupted).

## Troubleshooting

- **`ears server start` reports "already running"** – Use `ears server stop` to terminate the existing instance. If the PID no longer exists, `stop` will clean up the stale PID file.
- **Client prints "failed to connect"** – Ensure the server is running and reachable at the URL passed via `--server` (check the configured port).
- **High latency** – Run the server on the same machine as the client or enable GPU acceleration (`--features cuda` or `--features metal`).
