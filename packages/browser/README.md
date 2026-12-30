# eaRS browser recognition

Standalone recognition for callers that own their microphone and UI. No Foxline,
Brain, desktop injection, command execution or implicit provider fallback.

```ts
import { Recognizer } from "@byteowlz/ears-browser";

const recognizer = new Recognizer();
const unsubscribe = recognizer.subscribe(event => {
  // Replace a preview by event.id; only completed events are committed text.
  console.log(event);
});
await recognizer.prepare({
  provider: "moonshine", language: "de", sampleRate: 48000,
  runtimeBaseUrl: "/speech/moonshine-0.1.5-ears.2/",
});
recognizer.feed(monoFloat32Pcm);
await recognizer.finish(); // drains inference, then releases the worker
recognizer.dispose();
unsubscribe();
```

`prepare` starts one recognition session. Local Moonshine supports English,
German and optional automatic selection between them. Local TinyASR supports
94 output codes with optional spoken-language selection per utterance. The
remote eaRS provider accepts explicit English, German and Spanish (`"es"`).
`feed` accepts finite normalized mono Float32 PCM at the declared 8–96 kHz rate.
`finish` drains once; `cancel` drops provisional text and fences late results.
Changing the provider or configured mode requires a new preparation. Failures require an
explicit retry. Events are state, byte progress, replacement preview, completed,
optional speech boundary and error. IDs are opaque strings scoped to preparation;
never parse them as numbers. Only completed events may populate committed text.
Synthesis and conversational turn authority are outside this package.

### Capture provenance (v1, opt-in per PCM block)

```ts
recognizer.feed(pcm, { version: 1, startMs: captureStartMs, endMs: captureEndMs });
```

Both bounds refer to the caller's monotonic capture clock, in milliseconds, not
when the buffer arrived on the main thread. The SDK maps provider PCM offsets
back through the input sample rate and the clocked blocks from this preparation.
`preview` and `completed` may include `capture` with `{ version, startMs, endMs,
granularity }`. Timed committed words may also emit a `word` event with `capture`;
this is evidence, not a second completion or permission to interrupt playback.
Older calls without a clock behave as before.

TinyASR reports line and committed word bounds relative to the session audio.
Moonshine exposes line bounds and, when its runtime supplies them, absolute
word bounds on completion. eaRS maps `Word.start_time`/`end_time` and timed word
lists structurally; a revisable `Interim` has no such proof. Word bounds may be
coarse depending on the engine. Missing, invalid, not-yet-fed, or evicted offsets
and intervals across omitted/untimed audio have no provenance. A host should
also check the playback generation and its own acoustic admission before using
any timing as interruption evidence.

## Local TinyASR streaming

Use `provider: "tinyasr"` for local live dictation. Each preparation owns one
dedicated CPU/WASM worker. A fixed language such as `language: "de"` skips
TinyLID and loads one recognizer during preparation. This gives the quickest
first preview when you already know the language.

```ts
import { Recognizer } from "@byteowlz/ears-browser";

const recognizer = new Recognizer();
recognizer.subscribe(event => {
  if (event.type === "completed") console.log(event.text);
  if (event.type === "language" && !event.language) console.warn("Language uncertain");
  if (event.type === "error") console.error(event.message);
});
await recognizer.prepare({
  provider: "tinyasr",
  sampleRate: 48000,
  runtimeBaseUrl: "/speech/tinyasr-v1/",
  language: "auto",
  languages: ["de", "en", "fr", "es", "it", "pt"],
});
for (const block of firstTurn) recognizer.feed(block);
await recognizer.endUtterance();
for (const block of secondTurn) recognizer.feed(block);
await recognizer.finish();
```

With `"auto"`, omitting `languages` enables German and English. Choose at least
two distinct spoken languages from the packs you stage. Each turn uses a single
language. Call `endUtterance()` at a push-to-talk boundary to switch languages
without reloading the worker. Automatic mode also ends a turn after about
1.6 seconds of quiet following speech. Fixed mode relies on the recognizer's
own sentence boundaries. A preview with empty text clears its draft.

| Languages enabled by the caller | Pack fetched on first use | Download |
| --- | --- | ---: |
| German `de`, French `fr` | `fr-de.tzf.gz` | 32.27 MB |
| English `en`, Russian `ru`, Ukrainian `uk` | `en-ru-uk.tzf.gz` | 33.40 MB |
| Spanish `es`, Italian `it`, Portuguese `pt` | `en-es-it-pt.tzf.gz` | 32.20 MB |

The table covers the original eight languages. Existing clients can keep
using those packs. Additional languages require a matching new SDK, worker,
manifest and WASM. The SDK exports three catalog views.

- `TINYASR_LANGUAGES` includes every exact output code accepted in fixed mode.
- `TINYASR_AUTO_LANGUAGES` lists one writing choice per spoken class. Select
  only the entries you need. When updating a client that passed the entire
  `TINYASR_LANGUAGES` array to auto mode, use an explicit list of staged
  choices instead. To prefer Traditional Chinese, use
  `languages: ["de", "en", "zh-Hant"]`. Listing both `zh-Hans` and `zh-Hant`
  is rejected. The same rule applies to choices such as `sr` and `sr_latn`.
- `TINYASR_PACKS[code]` gives the canonical pack name without `.tzf.gz`.
  English always selects `en-ru-uk`, even when the Spanish pack is resident.
  Bengali and Persian use `bn` and `fa`. The alternative `en-fa` archive
  provides no unique output codes and is unnecessary for these routes.

The [pinned model card](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/README.md)
advertises 75 languages and script variants. The 38 archives contain 94
distinct outputs across 73 base tags. TinyLID distinguishes 74 corresponding
spoken classes. It distinguishes Kurmanji and Sorani but uses one class for
both Norwegian writing systems. It cannot choose a script or Arabic dialect
from this audio. Its score depends on the enabled list. Related languages
outside the list can contribute to the score of an enabled language.

Automatic mode initially loads only the runtime, TinyLID and Silero. Using
German and English costs about 73.2 MB total, or 105.4 MB after all three
packs have been used. These are decimal transfer sizes excluding the SDK
bundle. The worker keeps at most three recently used packs. Returning to an
evicted pack reloads it. A first-use download can delay the first preview.
Use a versioned directory and cache all files needed offline before
disconnecting. Requests for pack filenames reveal the selected group
to the static host. Audio stays in the worker and the calling application.

TinyLID first checks the buffered opening after about 1.6 seconds with speech
present. It requires a score of 0.85 for an early decision, then 0.5 after
four seconds or at a boundary. For uncertain German or English at eight
seconds, or a longer unresolved turn at its end, the worker can retry with a
3.4 kHz low-pass filter. The filtered prediction must agree with the original
candidate and reach 0.5. Recognition always uses unfiltered audio. Unresolved
speech returns a null language at the boundary or after 29.6 seconds. Silence
alone produces no transcript. Keep the candidate list narrow and offer an
explicit language for ambiguous, very short or noisy speech.

After a live language decision, the worker decodes the buffered opening in
80 ms blocks. This lets it emit previews while it catches up with incoming
speech. Several revisions can arrive close together. Replace the preview for
each line ID and use only completed text for the final transcript. A decision
made at the end of a turn still processes the opening in one pass.

The worker processes ordered audio and boundary requests. More than 30 seconds
of queued audio, a worker timeout or an asset failure ends recognition with an
error. There is no remote fallback. Cancel discards queued audio and terminates
the worker, including a pending pack fetch. Retry with a new preparation.

### Build and stage the TinyASR worker

From this package directory, use Node 22.12+, an edition 2024 Rust compiler with
the `wasm32-unknown-unknown` target, and [the pinned TinyASR source](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84).
The eaRS repository includes it in `../../vendor/tinyasr`. Only its
`src/` and `LICENSE` are required. The build checks both before
compiling offline. Download the [pinned Apache 2.0 model files](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models)
and the [Silero VAD 6.2.0 wheel](https://pypi.org/project/silero-vad/6.2.0/).
Do not substitute the VAD packaged on the model hub. Prepare a local asset
directory outside the source tree with the following files.

- Keep selected `.tzf.gz` files compressed with their exact [catalog](scripts/tinyasr-catalog.json) names, or use `--download` for missing packs.
- Unpack `tinylid.bin.gz` to `tinylid.bin` and extract `silero_vad/data/silero_vad.onnx` from the wheel as `silero_vad.onnx`.
- Copy the pinned TinyASR `LICENSE` to `TINYASR-LICENSE.txt` and the wheel's MIT license to `SILERO-LICENSE.txt`.

```sh
sh scripts/build-tinyasr.sh /path/to/tinyasr /tmp/tinyasr.wasm
node scripts/check-tinyasr.mjs --wasm /tmp/tinyasr.wasm --assets /path/to/assets
node scripts/stage-tinyasr.mjs --assets /path/to/assets --wasm /tmp/tinyasr.wasm \
  --out public/speech/tinyasr-v1 --packs fr-de,en-ru-uk,en-es-it-pt
```

For a smaller deployment pass `--packs fr-de,en-ru-uk`. Alternatively,
select packs by output code. The following example explicitly downloads
missing German, English, Japanese and Chinese packs into the input directory
before staging. The detector files and license notices must already be present.

```sh
node scripts/stage-tinyasr.mjs --assets /path/to/assets --wasm /tmp/tinyasr.wasm \
  --out public/speech/tinyasr-v2 --languages de,en,ja,zh-Hant --download
node scripts/check-tinyasr.mjs --wasm /tmp/tinyasr.wasm --assets /path/to/assets \
  --packs fr-de,en-ru-uk,ja,zh
```

Staging runs offline unless you opt in to downloads. It checks each archive's
byte length and pinned SHA-256 from the model revision before unpacking.
It bounds the unpacked size and records the raw digest in the deployed
`tinyasr-assets.js`. Serve that generated file alongside the worker.
A damaged local file causes an error. Existing input files remain untouched.
The output directory must be new or empty. The exported
`stageTinyASR({ assets, wasm, out, packs })` from
`@byteowlz/ears-browser/stage-tinyasr` accepts an array of pack names or
`languages` instead. Set `download: true` and await the call for network access.

The optional ABI check tests the three original packs with `--assets` by
default. Supply `--packs` to test any selected subset, or omit `--assets`
to check only the module. After changing the catalog, regenerate the SDK
constants with `node scripts/generate-tinyasr.mjs` and rebuild WASM.

Serve the staged directory and license notices on the application's own origin
over HTTPS or localhost. Serve `.js` as JavaScript and `.wasm` as
`application/wasm`. Serve `.tzf.gz` as binary bytes **without**
`Content-Encoding: gzip`. The loader verifies both compressed and unpacked
SHA-256 digests, rejects asset redirects and never fetches a missing model
from a third party. Host the worker, manifest and locally built WASM as
trusted application code. The single-threaded worker requires WebAssembly
SIMD, Web Crypto and `DecompressionStream("gzip")`. It can run without
cross-origin isolation.

## Local Moonshine runtime deployment

The package vendors **Moonshine 0.1.5-ears.1**, including the final-audio and
encoder-lookahead repair. Its archive, source provenance and WASM digest are
pinned; no upstream PR, SDK download or sibling checkout is needed. Do not
substitute stock v0.1.5 or its older npm core. Stage the verified worker tree:

```js
import { stageMoonshineRuntime } from "@byteowlz/ears-browser/stage-runtime";
await stageMoonshineRuntime("public/speech/moonshine-0.1.5-ears.2");
```

Staging verifies and extracts the approximately 6.5 MB archive included with this
package, entirely offline. Missing or corrupted bytes fail without a network or
stock-runtime fallback. Browser revision **0.1.5-ears.2** caps shared memory
and heap growth at 512 MiB for Tiny and 768 MiB for Small instead of 4 GiB.
The worker selects the Small loader only for that model. Both retain the 64 MiB
initial allocation and original WASM. The staged manifest records both loader
digests, worker digest and limits separately from the archive version. Restage
all files under a fresh URL to invalidate cached loaders.

The published runtime is threaded CPU/WASM (not WebGPU). HTTPS/localhost, Worker,
WebAssembly SIMD and **cross-origin isolation** are required. Send these headers
on the application and runtime assets:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Do not enable isolation blindly in an application that embeds external content:
it affects cross-origin frames/resources and opener relationships. Check those
integrations or deploy a compatible single-thread Moonshine build separately;
the published package does not ship that fallback. Without isolation preparation
fails explicitly; there is no audio-upload fallback. CSP must permit the hosted
module/pthread workers, WASM compilation, the capture worklet (a Blob in Oqto),
and model downloads. The runtime modules are served intact, not rebundled.

Pinned streaming Tiny model directories: English `quantized_26_08_21`, German
`quantized_26_08_24`. The eight files total approximately 45 MB English / 32 MB
German, plus approximately 13 MB runtime WASM. To explicitly try Small, pass
`modelSize: "small"` to `prepare`; Tiny remains the default. The official German
Small bundle is approximately 122 MB and is experimental. When using a custom
`modelBaseUrl`, select the architecture matching that bundle. Models download via GET from `download.moonshine.ai`, with upstream
Cache API caching (`moonshine-models-v1`). Microphone audio stays in a local
worker. Use `modelBaseUrl` for an equivalent self-hosted model directory (absolute
URL, trailing slash). Runtime caching uses normal HTTP caching; model downloads
are optional external network traffic, not speech uploads. Warm-cache offline
operation depends on the host caching the runtime and on browser storage retention.

## Automatic German and English recognition

Use this opt-in mode when the language can change between utterances. It loads
both streaming Tiny specialists into one Moonshine worker. A separate local
worker runs TinyLID and Silero. Fixed-language mode avoids the second model,
the detection delay and the extra build steps.

```ts
const recognizer = new Recognizer();
recognizer.subscribe(event => {
  if (event.type === "language" && event.language === null) showRetry();
  if (event.type === "completed") commit(event.id, event.text);
});
await recognizer.prepare({
  provider: "moonshine", language: "auto", sampleRate: 48000,
  runtimeBaseUrl: "/speech/moonshine-0.1.5-ears.2/",
  tinyLidBaseUrl: "/speech/lid/",
});
// Feed small blocks at capture speed, including silence between turns.
recognizer.feed(monoFloat32Pcm);
await recognizer.endUtterance(); // optional push-to-talk boundary, keeps models warm
// Feed the next utterance in either language.
await recognizer.finish(); // flush the last turn and release both workers
```

For self-hosting, set `modelBaseUrls` to an object with distinct `de` and `en`
absolute directory URLs ending in a slash. Otherwise the two official Tiny
directories above are used. Audio remains local. Small requires an explicit
language. Automatic mode applies adaptive gain to quiet English by default.
Set `adaptiveGain` to `false` for neither language, `true` for both, or `"de"`
or `"en"` for one. Fixed mode accepts a boolean and defaults to off.

The detector checks the unmodified 16 kHz prefix every 800 ms through 5.6 s.
A score of at least 0.80 or two consecutive selections of the same language
at 0.50 or higher starts a stream and replays the buffered audio once. The
detector tries again at the boundary. A score of at least 0.50 starts the
selected decoder directly. For a lower score, the recognizer may check both
decoders as described below. An unresolved speech turn emits a `language`
event with `language: null` and produces no transcript. Silence alone can
produce no event. The detector keeps 800 ms of
pre-roll when trimming long leading silence and bounds unresolved turns at
29.6 s. A pause of about 800 ms or `endUtterance()` resets selection. Callers
that omit silent PCM should supply explicit boundaries. Each turn produces
text from one language, including any code-switches. A five-second queue limit protects
against feeding faster than the workers can consume audio.

On stopping an automatically selected stream, Tiny can suddenly double a
whole line. The recognizer keeps one copy only when the final repeats the
last preview exactly, two recent previews agree through the penultimate
word, and at most half a second of audio has elapsed since the last preview.
This requires at least eight words with five distinct words per copy.
Lines with provider word timings or missing line times pass through unchanged.
Repetitions already present in the preview are preserved.

### Verify the language before committing

For dictation where an incorrect language costs more than a delay at the
end, set `verifyLanguage: true` alongside `language: "auto"`. The default
is off. Early previews are unchanged and can be in the wrong language.
For a streaming choice made before the end of a turn, the recognizer
retains up to 15 seconds of unamplified audio in memory. It asks TinyLID
again at stop if exactly one line is pending and no line has been
committed. Longer turns and decisions already based on the full turn
skip verification.

If the other language scores at least 0.80, the recognizer tries that
decoder once. One nonempty replacement triggers a second `language`
event with `correction: true` and the new score. Treat it as a revision
of the preceding selection. The single `completed` event keeps the
preview ID and uses the replacement decoder's text and timing.
An inconclusive vote or unusable replacement keeps the streaming final.
Verification is independent of `recoverUncertain`. It adds one local
detector pass to eligible turns and another decode only on disagreement.

### Recovery of uncertain speech

Automatic mode can recover a turn at the boundary if TinyLID has a preferred
language with a score at least 0.05 and below 0.50, the turn lasts 1.6–15 seconds,
and Silero has detected at least eight speech frames. Set
`recoverUncertain: false` to skip this step and keep the original 0.50 cutoff.
This option applies only to automatic mode.

The worker tries both Tiny models locally. The preferred result must contain
3–128 normalized words and at least two distinct words. Similarity is one
minus word edit distance divided by the longer word count. The language
event describes how the recognizer chose the transcript.

- `recovery: "agreement"` means both decoders returned identical normalized words.
- `recovery: "stability"` compares each decoder's output with and without
  50 ms of leading silence. Normally the preferred model must keep at least
  75% similarity and beat the other model's stability by 20 percentage points.
  If it scores at least two thirds but below 75%, a third reading with 100 ms
  of leading silence must agree at least 75% with **each** earlier reading.
  The competing decoder must then have at most one third stability.
- `recovery: "consensus"` means the preferred model kept the same words,
  the competing model changed, and both competing readings agreed with at
  least two thirds similarity to the preferred text. This can resolve a
  smaller stability lead.

The third reading and consensus both require at least eight words with five
distinct words in the preferred result. Recovery uses at most five decodes.
Only the selected, unshifted completion can reach the caller. Trial previews
are suppressed and `score` remains the original TinyLID score. A recovered
line can still be wrong. Check `event.recovery` to flag such text for review.

These extra passes can delay an uncertain final. Confident turns use their
existing streaming path. This mode assumes German or English input. Other
languages can be misidentified even when the score looks confident.

For push-to-talk recovery, the caller can retain one clip in memory until
recognition finishes. If the clip produced a null decision and no completed
text, offer an explicit German or English retry. After the user selects the
language, prepare fixed mode and feed that clip again in paced blocks. Discard
the clip afterward. Replaying a whole clip after a partial success can duplicate
the words already committed. The SDK never stores a retry recording on disk.

### Optional detector assets

Stage Moonshine as above. Separately prepare a same-origin directory for the
four detector files. From this package directory, use an edition 2024 Rust
compiler with the `wasm32-unknown-unknown` target and a checkout of
[dkaraush/tinyasr at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84).
The build checks the entire upstream source tree before compiling offline.

```sh
mkdir -p public/speech/lid
sh scripts/build-tinylid.sh /path/to/tinyasr public/speech/lid/tinylid.wasm
cp scripts/tinylid-worker.js public/speech/lid/
gzip -dc /path/to/tinylid.bin.gz > public/speech/lid/tinylid.bin
cp /path/to/silero_vad/data/silero_vad.onnx public/speech/lid/
```

Use the pinned [TinyLID weights](https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/tinylid.bin.gz)
and `silero_vad/data/silero_vad.onnx` from the
[Silero VAD 6.2.0 wheel](https://pypi.org/project/silero-vad/6.2.0/).
The worker checks both uncompressed SHA-256 digests and rejects redirects.
Host these files with the isolation headers above. Keep the module worker
beside its assets and serve JavaScript with a JavaScript MIME type.
The build checks the [Apache 2.0 TinyASR license](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/LICENSE)
alongside the source. Keep that license and Silero's MIT notice with deployed
assets. Detector binaries, third-party source and weights are separate from
the SDK.

## Explicit remote recognition

```ts
await recognizer.prepare({
  provider: "ears", language: "en", sampleRate: 48000,
  url: "wss://example.test/recognize",
});
```

This is explicit consent to stream audio to that endpoint. The adapter requests
PCM, boundary VAD and language confirmation before accepting audio. It resamples
to mono 24 kHz little-endian float32. The local path resamples to 16 kHz. The
streaming area-average filter preserves fractional bins across chunks; it is an
ASR-oriented filter, not studio-quality reconstruction.

`Interim` replaces the preview; `Word` builds an append-only preview when no
interim is present. `Speech(active:false)` commits a flushed segment. `Final`
finishes the stream; in boundary mode its cumulative word list is indexed after
already completed words so a teardown summary does not insert them again.
`Pause` and client-side silence timers do not commit previews. Older servers
without boundaries only complete on `Final`. Unsupported language, queue overflow,
disconnection or missing final are errors, never silently dropped audio or a
local/server switch. Authentication is supplied by the caller's endpoint URL;
do not log credential-bearing URLs.

## Development

Use Bun: `bun install`, then `just check`, `just test`, `just build`.
For real CPU/WASM streaming proof, install `agent-browser` and run
`just browser-smoke /path/to/english.wav /path/to/german.wav`. For the
experimental German Small option, use `just browser-smoke-small` with the same
arguments (only the German fixture is run). The harness paces public/consented fixtures, checks non-empty exactly-once completions,
and forbids WebSockets/non-GET fetches in the page and STT worker. Audio
fixtures, browser state and runtime binaries stay outside git.
The package exports TypeScript source for Bun/Vite consumers; `dist/index.js` is
an independently usable browser ESM build. Keep generated/runtime assets and
private evaluation audio outside git. Oqto vendors this small source package for
checkout-independent builds; sync it explicitly after SDK updates, never fork it.
