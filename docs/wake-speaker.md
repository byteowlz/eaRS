# Local wake speaker testing

Experimental, opt-in **annotation only**. Speaker evidence does not filter PCM,
change wake actions, grant authority or defeat replay. Any voice can still trigger
existing wake/stop actions. Independent real-speaker/session and phone qualification
is outstanding. Native Settings and the CLI share one setup and test model; see
**Settings** below.

The desktop build links the FASTDIAR CPU library. No voqx executable, second
microphone, Python process, inference server or per-wake speaker subprocess is
required. The existing acoustic wake configuration remains unchanged.

## Setup

The bundled CLI is `~/Applications/eaRS.app/Contents/MacOS/ears` on macOS; use
`ears` on PATH for a source/portable installation built with `speaker-fastdiar`.
Speaker commands print JSON except `template`, which prints TOML. Nothing here
records a microphone automatically. The installed CLI includes its template/schema;
no source checkout is needed.

```sh
# macOS; use an absolute ears executable path on other platforms.
EARS="$HOME/Applications/eaRS.app/Contents/MacOS/ears"
PROFILE="${XDG_CONFIG_HOME:-$HOME/.config}/ears/wake-speaker.toml"
```

1. Supply the pinned FASTDIAR ONNX graph from a trusted local source. Model
   installation is offline, hash/size checked and immutable; it never downloads
   or overwrites different bytes. A hash is not redistribution permission.

   ```sh
   "$EARS" speaker install-model /explicit/encoder.onnx          # preview
   "$EARS" speaker install-model /explicit/encoder.onnx --apply  # managed local copy
   ```

2. Generate a private profile using the managed path returned above. These
   duration values are explicit starting choices, not an accuracy recommendation:

   ```sh
   mkdir -p "$(dirname "$PROFILE")"
   (umask 077; "$EARS" speaker template /returned/managed/encoder.onnx \
     --minimum-ms 300 --maximum-ms 2000 --window-ms 1200 > "$PROFILE")
   "$EARS" speaker schema  # JSON schema is also available in the installed CLI
   ```

   `examples/wake-speaker.toml` is an equivalent source example. The bundled runtime is discovered
   without shell initialization. Source builds need an explicit trusted `runtime`
   path (or `ORT_DYLIB_PATH`); the CPU proof uses ORT1.24.2 and desktop packaging
   pins ORT1.28.0. Explicit invalid overrides fail rather than fall back.
   Relative profile-file paths resolve beside that file, not against the app CWD.

3. Prepare explicitly selected **mono 24 kHz PCM16/float32 WAVs**, within your
   selected duration band. Three same-microphone wake phrases are a starting
   experiment, not independent accuracy evidence. Other formats must be converted
   deliberately beforehand; no implicit first-channel selection, rate conversion,
   truncation or silence padding is performed here.

   ```sh
   "$EARS" speaker enroll --profile "$PROFILE" --name Owner \
     --reference /explicit/take1.wav /explicit/take2.wav /explicit/take3.wav \
     --consent-enrollment
   ```

   Use `--voice-id EXACT_ID` instead of `--name` for an existing canonical identity.
   Put the returned ID in the profile's `voice_ids`; empty never means all voices.
   Changing an existing phrase profile requires explicit `--replace-profile`.
   Enrollment uses voqx's own storage in the canonical shared voice-registry, not
   an eaRS identity database: each reference becomes a reusable source recording
   on the identity (`identities/<id>/sources/src-N.wav`, 24 kHz) and the profile
   keeps one 16 kHz sample per vector
   (`identities/<id>/recognition/<engine>/sample-N.wav`), so a later band or model
   can be re-derived without re-recording. Recognition-only consent tags are kept;
   synthesis and publication are not enabled. Replacing a profile keeps the
   sources and removes only the superseded derived samples. A refused or failed
   enrollment removes the files it created. Your original WAVs are never changed.
   Only enroll speakers you are authorized to enroll; never repurpose children's
   or other people's wake negatives as enrollment material.

4. Check/probe before changing live configuration:

   ```sh
   "$EARS" speaker inspect --profile "$PROFILE"
   "$EARS" speaker test /explicit/query.wav --profile "$PROFILE"
   "$EARS" speaker configure --profile "$PROFILE"  # preview, no model load/writes
   ```

   Without `[tuning]`, expect `uncalibrated`, a null resolved `voice_id` and
   diagnostic candidate cosines. Candidates are not recognized identities and
   cosines are not probabilities. For provisional classification, explicitly
   supply all four tuning fields: `confident`, `tentative`, `minimum_margin`,
   `numerical_guard`. No threshold values are silently chosen. Every result stays
   `local-tuning-not-qualified`, even when its policy calls the match `confident`.

5. Quit the app before applying, then restart dictation/app normally:

   ```sh
   "$EARS" speaker configure --profile "$PROFILE" --apply
   "$EARS" speaker events --limit 10
   ```

   Apply validates the selected model/profiles, edits only the speaker table,
   preserves unrelated TOML/comments and retains an exact private backup. It does
   not enable the wake listener, change its action bindings, start the app or alter
   permissions/management/ASR settings. `wake_active` reports whether the existing
   listener is configured. Explicit `--replace-command` is needed to remove a
   legacy speaker command. Symlink/hardlinked config targets refuse replacement;
   use `--config` with their actual canonical file path if appropriate. Native
   Settings writers do not participate in the CLI's cooperative lock: quit first.

## Settings and the matching CLI

Settings → Dictation → **Speaker** (Delivery plate) swaps the two lower plates for
speaker setup and its test. The CLI operates on the same config and registry:

| Settings | CLI |
|---|---|
| Speaker list, profile state | `ears speaker list` |
| Use | `ears speaker select VOICE_ID [--apply]` |
| Annotate wakes | `ears speaker annotation on\|off [--apply]` |
| Record / Import, then Enroll and Confirm | `ears speaker enroll ... --consent-enrollment` |
| Test, Who is speaking, Missed, Tally | `ears speaker trial --expected VOICE_ID\|none WAV...` (files; no wake detector) |

- **Selection and annotation are separate.** `local.voice_ids` is the selected
  speaker; `[dictation.wake.speaker] enabled` is the annotation switch. A first
  selection saves `enabled = false`, so choosing or enrolling a speaker never turns
  annotation on. An absent `enabled` keeps the earlier meaning (on whenever a profile
  is configured). Only identities whose profile fits the configured phrase band can
  be used; another band is shown, never mixed.
- **One reviewed reference.** Record captures the wake phrase once (up to the band
  maximum) with the selected microphone, or Import reads one mono 24 kHz WAV. Play
  listens back. While a reference is open this client's dictation is paused, so the
  wake phrase cannot start dictation; Enroll, Discard, Done and closing Settings
  resume it. Drafts live in memory only. Enroll asks for a second Confirm press
  stating recognition-only consent and whether a profile is replaced.
- **Test.** The engine's speaker-test mode scores each wake's exact detector span
  with the same worker and selected profiles as live annotation, independent of the
  annotation switch. Test wakes start no dictation, type nothing, run no action and
  write no wake-log entry; refused while dictating, without wake listening or
  without a selected speaker. State who is speaking (the selected speaker or someone
  else) before each try; press **Missed** when you said the phrase and nothing fired.
  Outcomes: correct, wrong (false accept, false reject, other speaker), no decision,
  wake missed. Only calibrated confident evidence names a speaker; without `tuning`
  every wake is *no decision*, with the nearest cosine shown as a diagnostic. The
  tally and its score means live in memory for the Settings session only.
- Previews (`ears-ui --preview-settings-speaker`) use fictional identities and never
  read the registry, config or microphone.

## What runs live

One worker loads the pinned graph and explicitly selected compatible profiles once
per dictation start. At an accepted wake start, it observes up to the selected
`window_ms` interval ending at the detector timestamp in the shared 24 kHz capture
ring, excluding later buffered speech. It does not wait for an extra VAD pause.
Missing source intervals are not padded or replaced with arbitrary arrival audio.
At most one span is queued; overload, expired work, stopped/new generations and
worker shutdown never supply a cached name or command fallback.

The worker cannot alter capture, ASR insertion or actions. Raw portable outcomes
retain Uncalibrated/Tentative/Ambiguous/Unknown rather than forcing a nearest label.
Too-short audio remains InsufficientAudio; resource/backend errors remain unavailable,
not a confident non-owner. Wake evidence delimits the interval; overlap/speaker purity
is **not assessed** (`speaker_consistency = unsupported`). No live admission is qualified.

Results go to stderr and, when wake logging is enabled, the existing private JSONL
log as `type = speaker, backend = fastdiar`, with capture generation, detector
position, exact ingress scope, reference/policy revisions and compute time. No PCM
or reference vectors are logged or written. `ears speaker events` reads only these
new rows from a bounded tail; `truncated` means older rows may be omitted. It is not
an absence proof or live speaker state. Logging disabled means no new JSONL rows.

Duration bounds are versioned profile semantics: changing minimum/maximum requires
compatible re-enrollment and policy review. `window_ms` and all matching strictness
values are tunable. The 80 ms floor is structural, not a recommended operating point.
Restart dictation after enrollment/config changes; loaded snapshots are immutable.
Registry changes/removal invalidate an active snapshot and suppress names until
restart, including changes detected during an inference call. This conservative
check also invalidates after unrelated registry edits; it does not auto-reload.
Self-matching generated/reference audio proves the pipeline, not FAR/FRR or accuracy.

Schema: `docs/wake-speaker.schema.json`. Software gates: `just test-speaker-local`;
opt-in generated-signal graph proof: `just test-speaker-local-model MODEL` with a
trusted runtime selected. `just test-speaker-worker-model MODEL` additionally runs
the exact shared-capture ring selector through the persistent worker and real CPU
graph against a temporary synthetic canonical profile. It verifies detector-time
scope, current generation, uncalibrated/null identity, no audio in the result and
an unchanged source ring. This isolated CPU recipe needs no default ASR/server
features. No microphone, private speaker recording or physical-device accuracy
claim is part of those checks. Browser hosts can compose the same versioned phrase
space through voqx's no-fetch `PhraseSpeaker` and waqy's optional
`WakeSpeakerObserver`; neither changes the acoustic wake protocol or enables filtering.
