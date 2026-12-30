# Wake phrases

Start dictation by saying a wake phrase instead of pressing the toggle hotkey, and stop it
with a stop phrase instead of Escape. Off by default (`[dictation.wake]`, see
`examples/config.toml`).

## Install heads and bind them to actions

```sh
ears wake catalog                         # published heads (waqy Hugging Face catalog)
ears wake install hey_jupp jupp-stop      # download, verify every sha256
ears wake bind hey_jupp start-dictation
ears wake bind jupp-stop stop-dictation
ears wake list                            # installed heads, actions, what runs
ears wake unbind hey_jupp                 # stays installed, stops running
ears wake remove hey_jupp
```

- The catalog (`catalog.json`, schema `waqy-catalog/1`) lists every published release and
  head with file, sha256 and size. `install` downloads the shared front end once and each
  head as a content-addressed blob under `$XDG_DATA_HOME/ears/wake/`; a hash mismatch is
  refused and nothing is recorded. `--release` pins a release; `--catalog` (or
  `[dictation.wake].catalog`) points at another catalog URL or a local path.
- If the default Hugging Face repo has no `catalog.json` yet (HTTP 404), eaRS builds the
  list from the published release manifests (currently `spqx-pub1`); sizes show as `-`
  and every file is still verified by sha256. Other catalogs never fall back.
- Only heads bound to `start_dictation` or `stop_dictation` run. Binding rebuilds
  `$XDG_DATA_HOME/ears/wake/active/`, a normal waqy release folder with exactly those heads,
  and points `[dictation.wake].command` at it when the command is empty or already managed
  there; a custom command is never replaced. config.toml keeps its comments.
- How many heads: CPU is not the limit (measured on an M2 Ultra: 2 heads 4.9 ms, 24 heads
  11.4 ms per 80 ms of audio, a shared front end plus ~0.3 ms per head). False triggers are:
  every active head adds its own, so `list` and `bind` warn above 8 active heads. Bind only
  what you use.
- Changes apply when dictation restarts. Builds with the `wake-native` feature (default
  builds and the desktop app) run the installed heads in-process; others need `waqy` on PATH.

## Share a private selection with other clients

Start from a trusted local waqy release directory. Use a new output directory
under an existing private parent. For example, with a release containing these IDs:

```sh
just wake-pack "$source" "$out" hey_oqto oqto --stop halt-stop
ears wake catalog --catalog "$out/catalog.json" --json
ears wake install --catalog "$out/catalog.json" hey_oqto oqto halt-stop
ears wake list --json
```

The packer checks each selected file against the input manifest, keeps the
shared front end, and prints `catalog`, `starts` and (if requested) `stops` paths.
The two immutable release directories share one catalog. Pass only `starts` to
start-only clients such as Oqto (`[voice].wake_release`); stop phrases must not
appear as ways to start listening. Select the IDs explicitly: a model's `kind`
does not determine the action. The application still controls opt-in and playback
muting. `install` alone does not bind or enable anything. To use the local catalog
by default set `[dictation.wake].catalog` to its absolute `catalog.json` path.

The speech WebSocket does not deliver wake models. A separate client needs a
verified release and a local detector. Keep private packs outside repositories,
public assets and unauthorised servers. Successful packaging is not an accuracy
or redistribution review. Run `just test-wake-pack` for the offline fixture tests.

## How it works

- eaRS remains the only microphone owner. While dictation is **paused**, the captured
  24 kHz audio is resampled to 16 kHz and given to the detector. While
  dictation is capturing, audio goes to the detector only if some phrase is bound to
  `stop_dictation`; the detector is reset when capture pauses.
- A `waqy listen --manifest <dir>` command runs **in-process** through the waqy library when
  eaRS is built with `wake-native` (the default and the desktop app), so app bundles need no
  `waqy` on PATH. Supported options: `--threshold`, `--report-above`, `--threads`,
  `--silence-gate-dbfs`, `--dither`, `--backend native`; any other option, any other
  program, or `backend = "process"` in `[dictation.wake]` spawns the command instead.
  Detections, near misses, reset and the playback gate behave the same either way.
- A spawned detector is any command speaking `wake-stream/1`:
  - stdin: binary frames `kind: u8`, `len: u32 LE`, payload. `A` = 16 kHz mono s16le
    audio, `P` = playback gate (1 byte), `R` = reset, `Q` = quit.
  - stdout: JSON lines. First `{"type":"ready","protocol":"wake-stream/1","sample_rate":16000,"phrases":[...]}`,
    then `{"type":"detection","phrase":"...","score":0.91,"at_sample":123456}` or
    `{"type":"error","message":"..."}`. stderr is free-form logging.
- `actions` maps reported phrases to an action. Unlisted phrases do nothing; `min_score`
  adds an optional floor.
- `threshold` is the wake sensitivity, set live from Settings → Dictation → Wake word.
  eaRS applies it to every reported score: detections below it are ignored, and near
  misses at or above it wake like detections. It can only go as low as the detector's
  `--report-above`, because weaker peaks are never reported; without that flag it can
  only raise the bar. Unset keeps the detector's own threshold. A distant microphone
  (e.g. a webcam) scores the same voice markedly lower: observed mean 0.41 on a BRIO
  webcam versus 0.63 on the MacBook's built-in microphone with the same model.

  | action | while paused | while capturing |
  |---|---|---|
  | `start_dictation` | start capture, like the toggle hotkey (pre-roll kept) | logged `already_capturing` |
  | `stop_dictation` | logged `not_capturing` | discard the pending words and pause, like Escape, so the stop phrase is not typed |
  | `ignore` | logged only (the head does not run when installed through `ears wake`) | same |

  Bind `stop_dictation` only to phrases that are hard to say by accident ("Jupp stop!",
  "Halt stop!"): the detector then hears all dictation. Transcript `stop_phrases` (below)
  still work as a second path; listing the same phrase there covers a missed detection.
- The reference detector is `waqy listen --manifest <release-dir>` from the
  [waqy](https://github.com/byteowlz/waqy) repository. A release directory (`manifest.json` with a sha256 per file) holds the
  shared front end and one classifier per phrase, so swapping models means pointing the
  command at another directory.

## After a wake: pre-roll and phrase stripping

While paused, eaRS keeps the last few seconds of captured audio. When a mapped phrase
starts capture, the audio from `preroll_ms` (default 1500) before the detection is sent to
the server first, so "Hey Oqto, schreib bitte ..." keeps its first words. That audio also
contains the wake phrase, so up to three leading words found in `strip_words` are dropped
once (as typed text and at the utterance boundary). A hotkey start sends no pre-roll and
strips nothing. An utterance that is only the wake phrase types nothing.

For partial/fused ASR wake spellings, measure the actual phrase endpoint rather than
blindly deleting prefixes or muting a fixed post-detection interval. Optional clock
links in existing logs/history support this without enabling new recording or
changing ASR input; see `docs/wake-timing.md`.

## Stop phrases

`stop_phrases` (e.g. `"oqto stopp"`) are whole utterances that pause capture, like the
reserved `eaRS cancel`. They are matched after removing punctuation ("Okto, stopp." works),
only at the start of an utterance: a possible stop phrase is held back briefly like the
`eaRS` prefix and released (typed) as soon as it cannot match. Nothing is typed for a stop
phrase. They need no detector: the transcript decides, at the end of the utterance
(about half a second after you stop speaking). A bare "stopp" is deliberately not
supported; it would stop dictation whenever the word is dictated.

## Speaker-tool discovery (read-only)

```sh
ears dictation speaker-probe --json
ears dictation speaker-probe --voqx /path/to/voqx --json
```

The shared discovery operation looks beside the eaRS executable, along PATH, then
in supported per-user installation locations (including Cargo/local bin and macOS
Homebrew prefixes). An explicit override takes precedence and never silently falls
back. It invokes only `voqx capabilities --json`, with bounded output and a two-second
deadline; it does not load eaRS settings, rewrite the configured speaker command,
record, enroll, download models or start a service.

Results distinguish missing/nonexecutable files, probe failure, unsupported capabilities
and `compatible_executable`. Failures still emit structured JSON and exit nonzero. Older
builds without the capability command may report `probe_failed`, not an empty voice list.
`model_state` and `registry_state` remain `not_checked`; executable compatibility is not
model/profile readiness or calibrated filtering. The CLI/API is the nonvisual foundation
for the planned eaRS reference-setup flow (`trx-pbfx`); no settings UI is added here.

## After a wake: the speaker check (Layer 2, annotation only)

A wake can additionally ask a speaker command whether the voice belongs to an enrolled
person. It is off unless `[dictation.wake.speaker]` sets `command`, and it **annotates**: the
verdict is written to the wake log and stderr, and nothing about the dictation changes.

```toml
[dictation.wake.speaker]
command = ["voqx", "identify", "--json", "--mode", "cpu"]
identity = "vox-owner" # expected voice_id; checked locally, never passed to the command
threshold = 0.6      # uncalibrated example, not a recommended filtering threshold
mode = "annotate"    # annotate (default) | filter
min_ms = 3000        # shorter audio is not judged: the verdict is unknown
timeout_ms = 4000
```

Only the WAV path is appended to the configured command arguments. `identity` is a local
comparison target, **not** an extra positional argument to `voqx identify`. The command
must emit exactly one JSON object; compact and pretty-printed multiline JSON both work.
Diagnostics belong on stderr, not before/after the JSON. Custom tools needing a target
argument must put it explicitly in `command`; the adapter does not invent one.

For a configured identity, `voice_id`, `status = "confident"`, and a finite score meeting
the consumer threshold are required. Matching IDs produce *owner*, a different confident
ID produces *other*. Missing IDs/status, tentative/insufficient/incompatible results, and
scores below the consumer threshold produce *unknown*—low similarity is not proof of a
different speaker. A custom score-only verifier is supported only with no configured
identity; it must define its own target. These labels remain uncalibrated evidence.

Stdout and stderr are drained concurrently, each limited to 64 KiB. The deadline covers
process exit and both streams; failures kill/reap the direct child and yield *unknown*.
Raw stderr is not copied into evidence. Trusted wrapper commands must manage their own
subprocesses. Run checks on a blocking worker, never the audio or insertion thread.

For voqx's opt-in masked profiles, add `"--preprocessing", "valid-v1"` to the command and
enroll the matching profile explicitly first; there is no automatic registry migration.

The adapter invokes a command, so a separately installed voqx binary (or compatible tool)
is required at runtime; no voqx daemon is needed. The audio it is given is
the pre-roll plus what follows the wake, up to about 12 s, kept under
`$XDG_STATE_HOME/ears/wake-speaker/` so a logged verdict can be inspected. The log gains lines
like `{"type":"speaker","verdict":"owner","speaker_score":0.71,"audio_ms":3120,...}`.
Snapshot privacy/retention still needs the shared audio-history controls (`trx-hava`);
keep collection disabled for normal use until that follow-up is addressed.

`min_ms = 3000` is the existing conservative buffer default, not measured speech duration
or a fundamental model limit. Earlier duration claims confounded leading silence, padding
and unconfirmed speaker labels. No real-speaker operating point has been qualified here.
`filter` is parsed but **not wired**: it records the verdict and logs that filtering is not
implemented. Every failure resolves to *unknown*, never a filtering decision.

Live words are typed as they arrive. A future filter must hold text **before insertion**;
it cannot safely discard text retroactively. Annotation does not delay or alter insertion.
Unknown reasons in the JSONL log are bounded adapter diagnostics, not raw provider text.

Speaker evidence is not authentication or permission to act. Enrollment of other people
requires its own appropriate consent; it is not a default.

### Verification

`cargo test --lib wake_speaker` covers the argument boundary, multiline JSON, identity and
status checks, concurrent pipe draining, output limits and timeout behavior. With the
updated voqx binary and cached weights available, run the real CLI contract test:

```sh
VOQX_BINARY=/path/to/voqx cargo test --test wake_speaker_voqx -- --ignored
```

That test creates a generated-signal fixture and isolated registry, exercises enrollment
and identification through the actual CLI, and verifies that queries do not mutate the
registry. It does not use a personal registry or claim microphone/speaker accuracy.

## Wake log

With `log = true` (default when wake is enabled) every detection and near miss is appended
to `$XDG_STATE_HOME/ears/wake-log.jsonl` (mode 0600): time, phrase, score and what eaRS did
(`started`, `ignored`, `below_min_score`, `unmapped`, `already_capturing`; near misses
`none`). No audio. Near misses need a detector that reports them (`waqy listen
--report-above 0.3`). The console shows the same as `wake: hey_oqto 0.74 -> started`.

## Boundaries

A detection is evidence that a phrase was probably spoken. Here it can only do what
the toggle hotkey does: start capture (with the same notifications and hooks). It never
authenticates a speaker, selects a session or runs a command. If the detector cannot
start or exits, eaRS reports an error and dictation keeps working with the hotkey.

## Known limits

- After a pause (and after host playback), the detector needs about 2 s of audio before it
  can score again, so a wake phrase said immediately after pausing is missed.
- Pre-roll timing maps detector samples back to capture samples; a few tens of
  milliseconds of offset are possible.
- eaRS does not play audio itself, so the playback gate (`P`) is not driven yet;
  hosts that speak (Foxline, Oqto read-aloud) must gate it.
- Measured false-trigger rates come from the detector's own evaluation, not from eaRS.
