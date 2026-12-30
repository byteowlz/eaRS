# Browser recognition SDK

The standalone implementation and deployment contract live in
[`packages/browser`](../packages/browser/README.md). The browser can run Moonshine
or TinyASR locally on CPU/WASM, or stream to an explicitly selected eaRS server.
It does not depend on Foxline, capture microphones, inject text or execute commands.
Tracked as `trx-2kmg`; Oqto integration is `oqto-d0pc` with ADR 0051 there.

## TinyASR streaming

The [optional TinyASR provider](../packages/browser/README.md#local-tinyasr-streaming)
keeps one worker per preparation. It streams provisional and committed words from
the live Session API. Fixed mode loads just one pack and Silero. Automatic mode
starts with TinyLID and Silero. It selects among configured languages and checks
the required pack before replaying the opening audio once. Model files stay
in the worker until finish, cancellation or failure. The original three packs cover eight languages. Stage
more packs with the matching SDK, WASM and worker for up to 94 output codes
across 74 spoken classes. Choose a single writing system per class when
enabling automatic selection. The SDK defaults to German and English.

## Automatic German and English with Moonshine

The optional [TinyLID deployment](../packages/browser/README.md#automatic-german-and-english-recognition)
uses both streaming Tiny models and a separate local detector. The detector
waits for a confident selection before replaying the opening audio. Silero
handles turn boundaries. Running Moonshine's own speech threshold again lost
quiet English speech, so automatic mode sets `vad_threshold=0` and limits
Moonshine segments to 30 seconds. Only the English route applies adaptive
gain by default. Fixed-language mode retains Moonshine's own threshold and
leaves gain off. Keep the explicit selection when the language is already known.

### Verifying a streaming choice

The [optional language check](../packages/browser/README.md#verify-the-language-before-committing)
uses unamplified audio at the turn boundary. In a panel of 64 German and
64 English FLEURS recordings, two German openings triggered English at
2.4 seconds. The second still scored 0.94 for English at 3.2 seconds.
At the end, both scored above 0.91 for German. These failures motivated
the check, so the following replays measure the fix on known cases.

With experimental Tiny decoder adapters, the two recordings had 46 word
errors over 40 reference words in the original Node WASM run. With the
check enabled, both Node and isolated desktop Chromium measured one error
in total. Both recordings retained the streaming line ID and emitted
only one final each. The two detector calls took 111 and 184 ms and the
replacement decodes took 129 and 203 ms. The combined static payload
including the SDK, both models, workers, TinyLID and Silero was
98,004,071 bytes. The SDK still selects the original models by default.

On 370 earlier streaming turns, no full-turn vote reversed the initial
choice. The extra detector pass took a median 125 ms and a 95th percentile
206 ms in warm Node WASM, excluding worker messaging. These measurements
do not establish accuracy on spontaneous speech or phone latency. Use
`verifyLanguage: true` when the added delay is acceptable.

### Recovery at the end of a turn

By default, automatic mode [compares both decoders](../packages/browser/README.md#recovery-of-uncertain-speech)
on eligible low-confidence speech. It compares the words both models
recognize and checks how they change under small timing shifts. The
eight-file models provide no usable word confidence. Stability
measures repeatability and cannot guarantee correct words. Unresolved speech
still returns a null language. Applications can disable this step with
`recoverUncertain: false`.

Two English failures motivated additional checks for long transcripts.
On the first, the preferred model kept all its words after a 50 ms shift.
The competing model was also stable and recognized much of the same text.
On the second, a 100 ms shift confirmed two slightly different readings
from the preferred model while the competing model was inconsistent.
With experimental v1 adapters, replaying those two cases replaced 43
deletions with six word errors. The other 16 low-confidence recordings
from six earlier panels kept their transcripts. These are development
cases selected for their errors.

In paced desktop Chromium the two recovered lines arrived 1.26 and
1.44 seconds after playback ended under concurrent load. Each retained
the first unshifted result and emitted one completion without trial previews.
The static download totaled 98,004,651 bytes.

On 2,054 separate English LibriSpeech and German FLEURS recordings, a
detector screen found 30 eligible turns. We replayed those recordings
with the actual decoders. Existing recovery accepted 16. Neither new
check changed an output, so this test does not establish a general WER
improvement. With `verifyLanguage: true`, the existing language check
corrected all five initially wrong routes in a separate replay of those
cases. We did not transcribe the entire screen.

Automatic mode assumes German or English speech. The previous and updated
SDKs both misidentified one of 24 Dutch recordings as German. Neither
produced text on 24 Spanish recordings or 24 synthetic noise and silence
controls.

### Original recovery comparison

A panel of 48 FLEURS train sentence pairs was set aside before selecting
the initial recovery settings. Both CPU/WASM runs scored 1,929 words under Node,
including empty output as deletions. The models were unchanged.

| Mode | German WER | English WER | Pooled WER | Blank clips |
| --- | ---: | ---: | ---: | ---: |
| Original automatic | 9.41% | 17.57% | 13.48% | 3 |
| Automatic with recovery | 9.72% | 15.70% | 12.70% | 1 |

Two English clips went from 36 deletions to 18 edits. Neither run made a
wrong-language choice or transcribed the ten synthetic non-speech controls.
Ten other transcripts varied despite identical routing, adding three net
errors. The paired 95% bootstrap interval for the pooled change was −2.24
to +0.26 percentage points. A larger evaluation is needed to establish the
average effect.

In a separate paced Chromium test, five previously skipped recordings produced
five completions, no trial previews and 20 edits across 74 words. Median time
from the first trial to the result was 797 ms under concurrent CPU load.
Confident German and English controls retained their streaming previews. Static
recognition files totaled 98,000,857 bytes with all 16 model assets fetched once.

Replaying every selected turn as a fresh batch gave 219 vs 217 errors on
1,821 development words and 179 vs 179 on a second set of 1,384 words.
That extra pass added a median 263 ms and 871 ms respectively under different
loads. The SDK keeps the streaming final for confidently routed speech.

### Original routing experiments before recovery

On 96 public development recordings, accepting the first score of at least
0.50 sent four German recordings to the English model. Stronger confirmation
prevented those errors. Keeping the detected turn together helped more than
gain on this panel. The separate 64-recording check used 32 other German and
English FLEURS sentence pairs selected before decoding.

| Evaluation | German WER | English WER | Pooled WER |
| --- | ---: | ---: | ---: |
| Development, first score ≥ 0.50 | 17.50% | 15.27% | 16.42% |
| Development, stronger confirmation | 11.95% | 15.84% | 13.84% |
| Development, plus external turn boundaries | 11.53% | 12.67% | 12.08% |
| Development, plus English gain | 11.53% | 12.56% | 12.03% |
| Separate check, original automatic | 8.27% | 18.03% | 13.01% |
| Separate check, correct fixed language | 8.27% | 16.69% | 12.36% |

These are streaming CPU/WASM runs under Node with a local host adapter.
The scorer lowercases completed text, removes punctuation, splits on whitespace
and charges a deletion for every missing reference word. The 96 recordings
include 88 FLEURS and eight LibriSpeech clips. The separate check used
1,384 words from FLEURS train, held out locally. Upstream exposure is unknown.
These are read-speech results. They do not predict live dictation accuracy.

On the separate check, no turn selected the wrong language. Two English
recordings produced no text and a third had an unresolved turn alongside a
correct English selection. The two empty results accounted for 37 deletions.
The automatic versus fixed difference was +0.65 percentage points with a
paired bootstrap 95% interval of −2.44 to +4.38. The benefit of automatic
selection is the ability to switch between turns.

Replaying just the two empty clips in explicit English mode reduced their
37 deletions to 10 edits. Substituting these two outputs would give 153 edits
in 1,384 words (11.05% WER). This follow-up uses the correct language supplied
by the evaluator. It requires a caller-managed retry and is excluded from
the automatic result.

In isolated desktop Chromium the recognition files totaled 97,998,077 bytes
before compression, excluding test pages, fixtures and protocol overhead.
Four paced recordings reached the first preview in a median 2.40 s with
automatic selection and 1.87 s with explicit selection, excluding preparation.
A continuous German recording, 1.5 s pause and English recording produced
two distinct completions. Five seconds of silence produced none. The existing
Moonshine worker needed CSP `'unsafe-eval'` in that test. The page and the
detector worker did not. The download figure does not measure memory use.
Phone performance, live microphones and switches within a sentence remain
unverified.

## Original runtime/model pairing

A real isolated Chromium probe found that npm's `@moonshine-ai/moonshine-wasm`
0.1.5 binary does not match the same-version GitHub release. The npm binary rejects
the August split-frontends with `Invalid argument`; its catalog also lacks German.
Its WASM SHA-256 is
`d0e783f661f8be68f7af48d859d3bbc7a6381a980b35b4128fc36344218a6682`.

The SDK's stage script pins the working GitHub v0.1.5 artifact:

- Archive SHA-256:
  `c515bf7691e12048f70a92cc82b3b0894c16c3773ffcacb7d48944fb150e4837`.
- WASM SHA-256:
  `22fca4a5b2dc50fe36dc68e4d25fab73b0250b71f744d9fea511c3a308b2420a`.
- English Tiny streaming: `quantized_26_08_21`; German Tiny streaming:
  `quantized_26_08_24`.

This is a load-time compatibility finding, not an ASR accuracy benchmark. Never
substitute a same-version binary without testing the actual language/model pair.
No native Rust engine/default was changed.

## Original fixed-language proof

`bun install`, `just check`, `just test` (14 tests), and `just build` pass inside
`packages/browser`. The SDK build is approximately 15 KB, excluding the staged
13 MB WASM and model downloads. Tests cover explicit language confirmation,
replacement previews, boundary/cumulative finals, finish timeout, queue overflow,
resampling chunk invariance, cancellation during preparation and late-event fences.

The reproducible `just browser-smoke <english.wav> <german.wav>` harness uses
`agent-browser` and external public/consented WAV files. It paces audio into the
real off-thread runtime, checks unique non-empty completions and installs hard
WebSocket/non-GET-fetch guards in the page and STT worker. Page request capture
also showed GET-only traffic. Runtime binaries, fixtures and browser state are
not checked into the repository.

On this Apple Silicon host, a Chromium run on 2026-10-01 produced:

| Fixture | Duration | Completed recognition |
| --- | ---: | --- |
| LibriSpeech `1272-128104-0001` | 4.815 s | Nor is Mr. Crawter's manner less interesting than his matter. |
| FLEURS German `1738` | 11.16 s | Er griff auch alles an, was ins Wasser kam. Selbst ein großer Dinosaurier wie der T-Rex war ihm nicht gewachsen. |

English emitted five preview revisions and one completion; German emitted eight
previews and two completions with distinct opaque decimal IDs. Preparation was
approximately 4.3 seconds for each language in that run; cache/network conditions
are not controlled, so these are smoke-test timings, not cold-start benchmarks.
The English proper noun is imperfect; no general accuracy claim is implied.

Cross-origin isolation/HTTPS is required for the pinned threaded release. The
SDK has no server fallback and no bundled single-thread fallback. Physical
microphones, Safari/mobile runtime performance, mixed-language speech, offline
cache retention and a real remote eaRS server session remain unverified. Remote
behavior currently has source-contract review and fixture regression tests only.
