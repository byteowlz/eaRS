# Changelog

## Unreleased

- Fresh servers now use TinyASR for local German and English streaming.
  Use `ears tinyasr list` and `ears tinyasr pull` to select other packs.
  Builds with `transcribe-cpp` can optionally use Cohere Nano for finals.
  Existing explicit engine selections still apply. [Setup](README.md#local-tinyasr)

- The browser SDK adds an opt-in TinyASR streaming provider with 94 output codes.
  For automatic mode choose one output per spoken class from the staged packs.
  Update the worker, WASM and SDK together to use the expanded catalog.
  It can select a language per utterance and load the matching pack on demand.
  The offline TinyLID build now verifies the Apache 2.0 source license alongside
  its existing source digest. See the [staging instructions](packages/browser/README.md#local-tinyasr-streaming).

- Browser Moonshine 0.1.5-ears.2 caps shared WebAssembly memory at 512 MiB for
  Tiny and 768 MiB for Small to reduce mobile allocation failures. Restage under
  a fresh URL. The native runtime, archive, WASM and model weights are unchanged.

### Wake endpoint measurement diagnostics (trx-x6q1.1)

- Links existing retained client-VAD clips to live wake detections using opaque
  run/generation and exact source/history clock origins. No additional capture,
  audio logging, trimming, model or recording-default changes.
- Adds a read-only endpoint report with explicit reviewed labels/uncertainty;
  old or mismatched clocks are unavailable, not guessed from transcript arrival.
- Serializes complete concurrent wake/speaker log rows before append. Wake tests
  now wait for actual event consumption rather than fixed scheduling sleeps.
  See `docs/wake-timing.md` for the bounded measurement protocol.

### transcribe.cpp ordered drain and cancellation (trx-vfq5.10)

- The transcribe.cpp engine (Voxtral Realtime and streaming GGUFs such as
  Nemotron/Parakeet) now advertises `dictation-drain/1`: audio, language,
  boundary, stop and drain share one bounded FIFO, so a drain runs only after
  every accepted chunk, emits the session's cumulative `Final` and then the
  matching `drained`. Auto-pause finalization therefore works against a
  transcribe.cpp server instead of falling back to legacy stop.
- Its worker polls session cancellation between feeds and drops the native
  stream without a Final or ACK when the client leaves, releasing the model's
  compute permit immediately (the old unbounded channels are now one bounded
  queue with an explicit error instead of a silent drop).
- The session loop is behind a small stream seam, so drain ordering,
  cumulative text and cancellation are proven with a deterministic stream and
  no GGUF model.

### Engine selection in Settings (trx-vfq5.5)

- `capabilities` now carries `engines`: every engine the running server process
  loaded, in CLI listing order, each with a short label for its configured model
  (the loaded model directory or file name, so a fine-tuned Moonshine export is
  distinguishable from the public base). Nothing that is not loaded is listed,
  and an engine the server never listed is refused with `error`.
- Settings' Engine field becomes a selector only when the connected server
  lists more than one engine; one engine stays a readout, and no key is shown
  that could not act. A switch is per-session (`setengine`, confirmed by
  `enginechanged`; the previous session finalizes first), is requested only for
  an engine the server listed, and is persisted to `ui.toml` as
  `dictation.engine` for the next start. `ears-dictation --engine` remains the
  CLI equivalent.
- The Model field now shows the acknowledged engine's model label where the
  server states one that says more than the engine id, instead of always
  "Not reported".
- Loading more than one engine on one server is config-driven and unchanged:
  the default engine plus any engine whose model is configured
  (`[moonshine].model_dir`, `[parakeet_tdt].model_dir`,
  `[transcribe_cpp].model_path`, `[voxtral]`, `[parakeet_ultra]`).

### Server session lifecycle (trx-vfq5.2)

- Disconnecting clients cancel their sessions: parakeet-rs and Moonshine
  discard queued audio instead of decoding it, so session permits are free
  within one in-flight chunk and new connections are served (trx-tf91.2).
- A client that leaves while its drain or stop is still being finalized also
  cancels the work instead of holding the session until the 10 s deadline.
- A full engine audio queue now returns an explicit "engine overloaded" error
  and cancels the stream, never a Final or drain acknowledgement.
- `setengine` and `restart` keep the connection open: each engine session has
  its own sink, the old session's Final precedes the new `enginechanged`, only
  the newest session's close ends the connection, and a requested language is
  re-applied to the new session (trx-pyjn).

### Kyutai removed

- Removes the Kyutai (moshi/Candle) engine, `--engine kyutai`, `--hf-repo`,
  `--with-kyutai`, `--verbose-injection`, Kyutai examples and the language-priming
  reference-audio install. FLEURS-de WER was 69% versus 5-15% for the remaining
  engines (history/german-asr-baseline-phase0.md). Drops moshi, candle, cudarc,
  indicatif and the vendored SentencePiece build; hf-hub is now engine-only.
- Default engine is parakeet-rs (multilingual Nemotron) when compiled, else
  Moonshine; a build without either refuses `ears server` with "this build has no
  ASR engine" before touching config or pid files. `parakeet-rs` is now a default
  cargo feature; desktop client releases (`--no-default-features`) and ears-ui
  remain engine-free.
- Existing config.toml files with `[storage]` or `[model]` (`prime_languages`) keep
  loading; the tables are ignored with a one-line warning and dropped on save.
- `ears-dictation --engine` validates against the protocol's engine names, not the
  engines compiled into the client build.

### Local wake speaker experiments

- Wires the pinned CPU FASTDIAR phrase encoder into the existing wake capture ring,
  using detector-clock windows and one bounded worker. No second microphone,
  per-wake speaker process, retained WAV, filtering or voice-derived authority.
- Adds `ears speaker` for offline pinned-model installation, explicit recognition-only
  canonical enrollment, safe configuration preview/apply, WAV probes and bounded
  event queries. Sources remain untouched; no synthesis or publication consent is
  inferred. Duration bounds and optional matching strictness stay caller-controlled.
- Preserves portable abstentions and diagnostic scores; no tuning means Uncalibrated,
  never a forced nearest identity. Generation/deadline/shutdown and registry-change
  checks suppress stale names. Results remain explicitly unqualified local tuning.
- Normal desktop clients compile this capability and report it in build-info, but
  inference remains opt-in. Settings visuals, enrollment capture and independent
  speaker/phone accuracy are not supplied by this slice. See `docs/wake-speaker.md`.

### FASTDIAR short-span speaker provider

- Consumes the public voqx snapshot with opt-in, caller-selected short-phrase bounds.
  Prepared phrase encoders now work at 300/600/800 ms rather than inheriting the legacy
  1.52 s floor. Canonical references and explicit thresholds must match the selected band.
  Changing thresholds changes the provider revision even when the policy ID is reused.
- Compensates ingress FFT filter delay and emits the exact resampled source duration;
  source clocks no longer follow padded FFT block lengths. No silence is added to satisfy
  a phrase minimum. Scope reports the selected floor and actual ingress/observed durations.
- Activates dynamic ORT for `speaker-fastdiar`, avoiding static protobuf collisions with
  SentencePiece. Fifteen deterministic provider tests, a source-tail resampling test and
  two actual CPU graph tests pass with an explicit ONNX Runtime 1.24.2 library. These
  generated-signal checks do not qualify speaker accuracy. Live annotation setup is
  described above; default-disabled filtering remains unchanged.

- Adds `speaker_gate::fastdiar` (feature `speaker-fastdiar`): an in-process provider for
  1.52-10 s spans, which the existing gate could not evaluate because it requires exactly
  one 10 s WeSpeaker window. The encoder is the pinned explicit-state FASTDIAR graph; the
  references are a read-only snapshot of canonical profiles. Engine, model version and
  dimensions never mix with WeSpeaker profiles.
- Uncalibrated snapshots abstain (`Unknown`), never naming the nearest neighbour; errors and
  cancellation are reported as errors, never as negative identity. Evidence is not
  authorization and does not enable filtering (`Mode::Disabled` remains the default).
- `voqx-recognition` now has `default-features = false` in this build; `speaker-voqx`
  enables its WeSpeaker backend explicitly, so the FASTDIAR backend pulls neither speakrs
  nor OpenBLAS. The voqx pin moves to the public snapshot that carries the new API.
- Verified: 10 deterministic tests through the public provider interface (span bounds at
  the 24 kHz ingress clock, resampling, non-finite/silent input, cancellation fencing,
  incompatible space/calibration, uncalibrated abstention, calibrated naming, backend
  failure). The opt-in real-graph test needs `ORT_DYLIB_PATH`: this build pins `ort` as
  `load-dynamic`, so a matching ONNX Runtime dylib must be supplied at runtime.

All notable changes to eaRS are documented in this file.

## [Unreleased]

## [0.6.1] - 2026-11-05

### Features

- **settings**: all four tabs are one native receiver device. Dictation, Overlay, Dictionaries and Profiles share a top display, a microphone Test key and one navigation row; changes apply immediately, with lamp keys for switches, steppers for choices and native text fields set into the recessed displays.
- **settings**: Test streams recognised speech into the top display. It captures with every output target replaced by a sink, so nothing is typed, copied, kept in audio history or written to transcript logs, even if a context profile changes the insertion mode mid-test.
- **settings**: `--edit-settings-layout` moves and resizes elements on the real device (0.2-unit snapping, modules carry their controls, Cmd-S saves to `settings-layout.json`). It is a tuning tool; the committed grid stays the default.
- **settings**: the window is frameless, with real 3D rounded slabs, engraved legends, key-light shadows and fixed-pitch dot-matrix displays drawn on the device surfaces.

### Fixes

- **hotkeys**: a device key click is no longer dropped while a text-only frame renders, so toggles act on the first click.
- **hotkeys**: hold-to-talk and auto-pause log their decisions under `EARS_UI_VERBOSE`, so an early stop can be diagnosed.
- **ui**: Black paints the collapsed pill too, and the idle waveform draws a flat baseline instead of one dot.
- **ui**: plates no longer show shadow blotches and the brushed finish reads as fine machining.

### Removed

- **engines**: remove the legacy prkt-based `parakeet` engine, vendored prkt crate, legacy model/device/chunk flags and `parakeet-*` acceleration features. Nemotron (`parakeet-rs`) and its model/language flags are unchanged; use `apple,parakeet-rs` or `nvidia,parakeet-rs` rather than the removed feature aliases. Installers, benchmark clients and older app selectors now request the supported engine.

### Fixes

- **wake speaker annotation**: invoke the documented voqx command with only the WAV positional argument, keep the expected identity local, and parse complete multiline JSON. Named matches require a confident status and matching identity; missing evidence or low confidence stays unknown. Bound both output streams and the full call deadline without blocking capture/insertion; errors are logged without raw provider text. Filtering remains unimplemented. Includes an opt-in actual-CLI contract test using an isolated generated-signal registry.
- **ui**: activate the app before opening Settings from the notch to avoid a macOS GPUI focus-callback deadlock.
- **ui**: add outward notch throats and move the indicator toward the outer wing; remove macOS popup chrome from floating overlays and keep long settings hints from clipping controls. Reduced Motion is still honored by default, with an explicit per-app animation override.
- **ui**: attach the macOS notch panel to the screen edge and keep its active width stable as partial transcripts change. A synthetic `--preview-placement` fixture exercises the real screen anchor without starting dictation.
- **dictation**: on macOS, listen to physical hotkey events without rdev's HIToolbox text translation, which can trap on the hotkey thread. Input Monitoring remains required.
- **installation**: activate the exact ONNX Runtime Rust binding pin for `parakeet-rs` and use `--locked` in installers. Fresh `cargo install` no longer selects incompatible `ort` rc.15 (`Session::builder` E0061) on macOS or Linux.

### Features

- **wake phrases**: `ears wake catalog|install|list|bind|unbind|remove` install published waqy heads from the Hugging Face catalog (`catalog.json`, every file sha256-verified, shared front end downloaded once) and bind them to actions in config.toml, keeping its comments. Only bound heads run, composed into one local release folder; a custom detector command is never replaced. New `stop_dictation` action: Escape semantics (discard pending words, pause) for a phrase like "Jupp stop!"; when one is bound the detector also hears dictation. Warns above 8 active heads (false triggers add up; CPU measured at 4.9 ms for 2 heads and 11.4 ms for 24 heads per 80 ms). New default feature `wake-models` (ureq) for the downloader.
- **speaker setup**: `ears dictation speaker-probe --json` discovers a voqx executable and checks its versioned capability contract without recording, loading models, opening the registry or changing settings. Supports an explicit `--voqx` override, companion/PATH/per-user lookup and bounded subprocess checks. Models and reference profiles remain explicitly unchecked; the reference-recording settings flow is not implemented yet.
- **ui**: optional Oqtopus vector indicator using a locally supplied pack and a shared motion runtime also used by procedural Ears bars. Includes a no-dictation pack check and preview; existing indicators and reduced-motion preferences remain available. Legacy Oqtopus packs remain supported.
- **engines**: optional native `moonshine` engine with a public German Tiny base cached under `HF_HOME/moonshine`, verified against pinned SHA-256 hashes, and `--moonshine-model` / `[moonshine].model_dir` for private native ORT fine-tune bundles. Explicit local paths never download or silently fall back. Tentative lines are previews; finalized phrases are safe for typing. Included by `install-all` on Apple Silicon and supported Linux hosts.
- **dictation**: opt-in wake phrases (`[dictation.wake]`, off by default). eaRS stays the only microphone owner and, while dictation is paused, streams 16 kHz audio to any detector process speaking `wake-stream/1` (binary PCM frames in, JSON-line detections out; reference implementation `wake listen --manifest <release>` in the `wake` repository). Phrases map to actions in config (`start_dictation` or `ignore`), so models are swapped by changing the command, not eaRS. The reference detector is `waqy listen` from the [waqy](https://github.com/byteowlz/waqy) repository (Apache-2.0); any program speaking `wake-stream/1` works. A detection does what the toggle hotkey does and nothing more; an unavailable detector is reported while dictation keeps working. See `docs/wake.md`.
- **dictation**: wake follow-ups: pre-roll after a wake (`preroll_ms`, default 1.5 s) so the first words after the phrase are kept, with the wake phrase stripped once (`strip_words`); configurable whole-utterance `stop_phrases` (e.g. "oqto stopp") that pause capture without typing, held back like the `eaRS` prefix and punctuation-insensitive; a local wake log of detections and near misses (no audio) plus one console line per wake.
- **dictation**: opt-in local audio history (`[dictation.audio_history]`, off by default): one private WAV plus metadata per committed utterance, excluded apps and macOS Secure Event Input pause it, size/age limits evict oldest first, and `ears dictation history path|list|export|purge` manage it. Export writes a manifest with session-disjoint split hints; nothing is marked training-eligible.
- **speaker gate**: add bounded completed-audio ASR/evidence joining and single-use, scoped instruction dispatch with synthetic regression proof. The optional prepared-voqx adapter is evidence-only; enabled legacy WebSocket consumers fail closed because exact audio/final binding is unsupported. Ordinary disabled dictation is unchanged. See `docs/speaker-gate.md`; no live-filter or robot-readiness claim.
- **dictation**: add opt-in client-side deterministic command-aware and command-only modes with exact reserved `eaRS` controls, VAD-bounded literal-text commands, fail-closed TOML registry and word-by-word provisional island preview. Normal dictation remains streaming; no speculative keystroke retraction. See `docs/voice-commands.md` for current adapter limits.
- **evaluation**: run pinned local Kev-0.5B offline against synthetic completed utterances with a reproducible shadow runner; results in `docs/kev-shadow.md`. Kev is not in the production command path.
- **ui**: add `ears-ui` (apps/ears-ui), a GPUI companion UI: floating
  dictation island (non-activating, all-spaces panel with live partials,
  morph animation, island/notch mode, drag + click-through), tray/menu-bar
  presence with launch-at-login, and a settings window (backend switcher,
  dictionaries with live test, context-profile editor, overlay preferences).
  Supersedes the deprecated Tauri `apps/simple_gui`.
- **dictation**: extract the headless engine from the `ears-dictation`
  binary into `ears::dictation` (library) with typed commands/events so
  front ends can embed it; the binary is now a thin wrapper.
- **dictation**: runtime-switchable hotkey mode and escape-cancels
  (`SetHotkeyMode` / `SetEscapeCancels` commands).
- **profiles**: context profiles (`ears profile add|list|remove|test`)
  matching the frontmost application (bundle id / binary / window-title
  regex) to dictionary sets, language and insertion mode.
- **dictation**: insertion modes `clipboard` and `send_as_prompt` alongside
  cursor insertion; `PromptReady` event for agent front ends.
- **dictation**: backend identity + latency events; optional live text
  observation for UIs.

## [0.6.0] - 2026-09-07

### Features

- **server**: add transcribe.cpp GGUF streaming engine
- **server**: auto-download transcribe.cpp models by slug
- **server**: engine-agnostic boundary VAD emits Speech events at audio ingress
- **server**: additive `Speech { active }` VAD boundary message
- **server**: per-connection `SetBoundaryVad` command to opt out of Speech events
- **server**: `--no-boundary-vad` flag to disable the ingress boundary VAD
- **cli**: externalize model catalog to JSON with auto-refresh
- **cli**: add `ears models list` and fzf-based `models pull`
- **dictation**: flush held words on speech boundary, shorten phrase hold to 700 ms
- **dictation**: support optional Opus transport
- **dictation**: configurable boundary VAD hangover
- **protocol**: optional Opus audio transport via `setcodec` command
- **parakeet-rs**: auto-download missing Nemotron model files from Hugging Face

### Bug Fixes

- **build**: support CUDA 13.3 toolkits and resolve cblas link failure on Arch
- **cuda**: propagate NCCL when static ggml-cuda detects it
- **dictation**: replace phrases across stream events
- **dictation**: fix single-letter replacement delay
- **transcribe-cpp**: stream interim text and restart at utterance boundaries
- **transcribe-cpp**: resolve short language codes to model locales
- **parakeet-rs**: retain short utterances across VAD boundaries
- **parakeet-rs**: gate model input during long silence to protect utterance onsets
- **parakeet-rs**: resolve hf_hub symlinks before placing model files

### Documentation

- Updated config example

### Removed

- sherpa-onnx engine
- whisper post-processing feature

## [0.5.0] - 2026-07-11

### Features

- **sherpa**: add multilingual streaming engine for CPU
- **parakeet**: add streaming dedup, buffer trim fix, test harness, and hub dataset
- **dictation**: add dictionary replacement with automatic word replacement
- **dictation**: add dictionary `add`/`remove` commands
- **dictation**: add hotkey modes (toggle/push_to_talk/hybrid) and `start_paused`
- **dictation**: add punctuation spacing and session language switching
- **dictation**: buffer live dictation replacements
- **server**: add restart with start arguments
- **debug**: add WebSocket ingress telemetry for stalls
- **debug**: add opt-in Kyutai backend telemetry log
- **config**: add parakeet-rs defaults

### Bug Fixes

- **kyutai**: recover from silent dictation stalls and capture server logs
- **dictation**: stop via SIGINT first so stop hooks run
- **dictation**: fix dictation stop shutdown and allow hooks to run
- **dictation**: enforce strict dictation startup checks
- **parakeet**: force-advance buffer after 3 consecutive empty chunks
- **parakeet-rs**: flush trailing word after speaking pause
- **parakeet-rs**: buffer partial SentencePiece word deltas
- **parakeet-rs**: dynamically load ORT beside eaRS
- **sherpa**: macOS rpath and dylib install
- **sherpa**: include in install-all and embed `$ORIGIN` rpath
- **sherpa**: expose CLI flags via `ears server start`
- **security**: update dependencies to resolve known vulnerabilities
- **build**: use git dependency for parakeet-rs instead of local path
- **build**: install Opus dependency on macOS
- **release**: set `CMAKE_POLICY_VERSION_MINIMUM` for Opus build on CMake 4
- **release**: pin Darwin builds to macos-14 runner
- **release**: drop Linux prebuilt targets to unblock release
- **release**: vendor OpenSSL on Linux for cross-compiled builds
- **release**: install libdbus-1-dev for Linux builds
- **release**: remove unsupported AUR installer from dist config

### Documentation

- Document dictionary replacement status

[0.6.0]: https://github.com/byteowlz/eaRS/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/byteowlz/eaRS/compare/v0.4.6...v0.5.0
