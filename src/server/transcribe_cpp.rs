//! transcribe.cpp ASR engine.
//!
//! Wraps the `transcribe-cpp` bindings (ggml-based GGUF models such as
//! multitalker-parakeet or nemotron-3.5). Audio arrives from the server at
//! 24 kHz and is resampled to the model's native rate; the stream API returns
//! a committed/tentative text split. Append-only clients consume committed
//! eaRS `Word` events; revisable-preview clients consume authoritative
//! `Interim { text }` snapshots (`committed + tentative`).
//!
//! Models without a streaming path (Cohere Transcribe 2, Whisper, Qwen3-ASR)
//! run offline behind the same stream seam: each utterance is buffered and
//! decoded once at its end (speech boundary, drain or stop), so they show no
//! interim text, but drain ordering, cancellation and the cumulative Final
//! are the same code as for streaming models.
//!
//! The library allows one active stream per loaded model (the stream holds
//! the model's compute lease from begin to finalize), so this engine serves
//! one session at a time regardless of `--max-sessions`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use transcribe_cpp::{
    Model as TcModel, RunOptions, StreamExtension, StreamOptions, StreamText, StreamUpdate,
    VoxtralRealtimeStreamOptions,
};

use crate::server::engine::{Engine, EngineKind, EngineSession, queue_command};
use crate::server::resample::StreamResampler;
use crate::server::{SessionSink, current_timestamp};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};

const SERVER_SAMPLE_RATE: usize = 24_000;
/// Feed the stream in 560 ms slices (matches the benchmark configuration).
const FEED_CHUNK_MS: usize = 560;
/// Voxtral Realtime emits one token per 80 ms after a fixed delay, so it can
/// decode far more often than transcribe.cpp's 1 s family default: feed it
/// smaller chunks and decode every 240 ms, or dictation text trails speech by
/// several seconds (measured on an RTX 3070: first word ~5 s into a clip).
const VOXTRAL_FEED_CHUNK_MS: usize = 240;
const VOXTRAL_MIN_DECODE_MS: i32 = 240;
/// An offline utterance longer than this is decoded early, bounding memory
/// and the wait at the end of a long hold-to-talk (Cohere chunks internally
/// at 35 s, so this is a memory/latency bound, not a model limit).
const OFFLINE_MAX_SECS: usize = 300;
/// Shorter buffers (a drain right after a boundary) are not worth a decode,
/// and decoder models can invent text for a near-empty input.
const OFFLINE_MIN_MS: usize = 100;

/// Per-architecture streaming setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Streaming {
    Generic,
    VoxtralRealtime,
    /// No streaming path: decode each utterance once, at most `max_samples`
    /// native-rate samples at a time.
    Offline {
        max_samples: usize,
    },
}

impl Streaming {
    /// `max_audio_ms` is the model's hard input limit (0 = none).
    fn of(arch: &str, supports_streaming: bool, native_rate: usize, max_audio_ms: i64) -> Self {
        if !supports_streaming {
            let mut max_secs_ms = OFFLINE_MAX_SECS * 1000;
            if max_audio_ms > 0 {
                max_secs_ms = max_secs_ms.min(max_audio_ms as usize);
            }
            Self::Offline {
                max_samples: native_rate * max_secs_ms / 1000,
            }
        } else if arch == "voxtral_realtime" {
            Self::VoxtralRealtime
        } else {
            Self::Generic
        }
    }
    fn feed_chunk_ms(self) -> usize {
        match self {
            Self::Generic | Self::Offline { .. } => FEED_CHUNK_MS,
            Self::VoxtralRealtime => VOXTRAL_FEED_CHUNK_MS,
        }
    }
    fn options(self) -> StreamOptions {
        match self {
            Self::Generic | Self::Offline { .. } => StreamOptions::default(),
            Self::VoxtralRealtime => StreamOptions {
                family: Some(StreamExtension::VoxtralRealtime(
                    VoxtralRealtimeStreamOptions {
                        num_delay_tokens: None,
                        min_decode_interval_ms: Some(VOXTRAL_MIN_DECODE_MS),
                    },
                )),
                ..Default::default()
            },
        }
    }
    /// Voxtral Realtime's streaming processor is auto-detect only
    /// (transcribe.cpp docs/models/voxtral-realtime.md): a language request
    /// would be accepted and confirmed but change nothing, so offer none.
    fn languages(self, model_languages: Vec<String>) -> Vec<String> {
        match self {
            Self::Generic | Self::Offline { .. } => model_languages,
            Self::VoxtralRealtime => Vec::new(),
        }
    }
}

/// A known streaming GGUF model, downloadable by short slug from the
/// `handy-computer` Hugging Face org. This is data, not judgment: each entry is
/// just a repo + default quant, mirroring handy's bundled catalog. An explicit
/// file path always bypasses this table, and any `handy-computer/*-gguf` repo
/// works by passing its slug even if it is not listed here.
use crate::server::catalog;

const HF_ORG: &str = "handy-computer";

/// Download a catalog model (or `slug@QUANT`) into the shared HF cache and
/// return its on-disk path. Reuses the same resolution as the engine loader.
///
/// # Errors
///
/// Returns an error if the download fails.
pub fn pull(spec: &str) -> Result<PathBuf> {
    resolve_model(Path::new(spec))
}

/// Resolve a `--transcribe-cpp-model` spec to an on-disk GGUF path.
///
/// - An existing file path is used verbatim.
/// - Otherwise the spec is treated as a catalog slug (optionally `slug@QUANT`)
///   and the matching GGUF is downloaded from `handy-computer/{slug}-gguf`
///   into the shared Hugging Face cache on first use, like handy does.
fn resolve_model(spec: &Path) -> Result<PathBuf> {
    if spec.is_file() {
        return Ok(spec.to_path_buf());
    }
    let raw = spec.to_string_lossy();
    // A path-looking spec that does not exist is a mistake, not a slug.
    if raw.contains('/') || raw.ends_with(".gguf") {
        bail!(
            "transcribe.cpp model file not found: {}\n\
             Pass an existing .gguf path, or a known model slug ({})",
            spec.display(),
            catalog_slugs()
        );
    }
    let (slug, quant) = match raw.split_once('@') {
        Some((s, q)) => (s.to_string(), Some(q.to_string())),
        None => (raw.to_string(), None),
    };
    let quant = quant
        .or_else(|| {
            catalog::load()
                .into_iter()
                .find(|m| m.slug == slug)
                .map(|m| m.default_quant)
        })
        .unwrap_or_else(|| "Q8_0".to_string());
    let repo_id = format!("{HF_ORG}/{slug}-gguf");
    let filename = format!("{slug}-{quant}.gguf");
    eprintln!("[transcribe-cpp] resolving model {slug} ({quant}) from {repo_id}");
    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_progress(true)
        .build()
        .context("failed to build Hugging Face API client")?;
    let path = api.model(repo_id.clone()).get(&filename).with_context(|| {
        format!(
            "failed to download {filename} from {repo_id}\n\
             (known slugs: {}; or pass an explicit .gguf path)",
            catalog_slugs()
        )
    })?;
    Ok(path)
}

fn catalog_slugs() -> String {
    catalog::load()
        .into_iter()
        .map(|m| m.slug)
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Debug, Clone)]
pub struct TranscribeCppEngineConfig {
    /// Either an existing `.gguf` path or a catalog slug (auto-downloaded).
    pub model_path: PathBuf,
    /// Language hint (e.g. "de"). "auto"/None lets the model autodetect.
    pub lang: Option<String>,
}

pub struct TranscribeCppEngine {
    model: TcModel,
    lang: Option<String>,
    native_sample_rate: usize,
    supported_languages: Vec<String>,
    streaming: Streaming,
    semaphore: Arc<Semaphore>,
    /// Loaded GGUF's file name, advertised as the model label.
    label: Option<String>,
}

fn normalize_lang(lang: Option<&str>) -> Option<String> {
    match lang {
        None | Some("auto") | Some("") => None,
        Some(l) => Some(l.to_string()),
    }
}

impl TranscribeCppEngine {
    pub fn load(cfg: TranscribeCppEngineConfig) -> Result<Self> {
        let model_path = resolve_model(&cfg.model_path)?;
        let model = TcModel::load(&model_path).map_err(|e| {
            anyhow::anyhow!(
                "transcribe.cpp model load failed for {}: {e}",
                model_path.display()
            )
        })?;
        let caps = model.capabilities().map_err(|e| {
            anyhow::anyhow!(
                "{} ({}) is not a speech recognition model: {e}",
                model_path.display(),
                model.arch()
            )
        })?;
        let streaming = Streaming::of(
            &model.arch(),
            caps.supports_streaming,
            caps.native_sample_rate as usize,
            caps.max_audio_ms as i64,
        );
        let lang = match streaming {
            Streaming::VoxtralRealtime => None,
            Streaming::Generic | Streaming::Offline { .. } => normalize_lang(cfg.lang.as_deref()),
        };
        let languages = streaming.languages(caps.languages.clone());
        eprintln!(
            "[transcribe-cpp] loaded {} ({}, backend {}, {} Hz, {}, lang={}, languages={:?})",
            model_path.display(),
            model.arch(),
            model.backend(),
            caps.native_sample_rate,
            match streaming {
                Streaming::Offline { .. } =>
                    "offline: each utterance decodes at its end, no interim text",
                _ => "streaming",
            },
            lang.as_deref().unwrap_or("auto"),
            languages,
        );
        Ok(Self {
            native_sample_rate: caps.native_sample_rate as usize,
            supported_languages: languages,
            streaming,
            label: super::engine::model_label(&model_path),
            model,
            lang,
            // One active stream per model: the stream holds the compute lease.
            semaphore: Arc::new(Semaphore::new(1)),
        })
    }
}

impl Engine for TranscribeCppEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::TranscribeCpp
    }

    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        let permit = match self.semaphore.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => return Ok(None),
        };

        let model = self.model.clone();
        let lang = self.lang.clone();
        let native_rate = self.native_sample_rate;
        let streaming = self.streaming;
        let (tx, rx) = bounded::<TranscribeCppCommand>(COMMAND_QUEUE);
        let handle = TranscribeCppSessionHandle {
            tx,
            supported_languages: self.supported_languages.clone(),
        };

        std::thread::spawn(move || {
            let mut sink = sink;
            if let Err(err) = run_transcribe_cpp_session(
                model,
                lang,
                native_rate,
                streaming,
                rx,
                &mut sink,
                permit,
            ) {
                eprintln!("[transcribe-cpp] session failed: {err:#}");
            }
            sink.close();
        });

        Ok(Some(Box::new(handle) as Box<dyn EngineSession>))
    }
}

/// One bounded FIFO for everything a session does, so an ordered drain sits
/// behind all accepted audio instead of racing it (trx-vfq5.10).
#[derive(Debug)]
enum TranscribeCppCommand {
    Audio(Vec<f32>),
    /// Session-scoped language change: finalize at the next boundary and begin
    /// a fresh native stream with the new hint.
    Language(String),
    /// Acoustic end-of-utterance from the server ingress VAD. Finalize the
    /// current native stream, emit its complete snapshot, then begin a fresh
    /// stream while keeping the client session alive.
    UtteranceEnd,
    Stop,
    /// Ordered drain: after all accepted audio, finalize, emit the cumulative
    /// Final, acknowledge exactly this id, then close.
    Drain(u64),
}

/// Queue depth: enough for a slow GPU decode without buffering audio a live
/// client would never hear. A full queue is an explicit error, never a drop.
const COMMAND_QUEUE: usize = 256;

struct TranscribeCppSessionHandle {
    tx: Sender<TranscribeCppCommand>,
    supported_languages: Vec<String>,
}

impl EngineSession for TranscribeCppSessionHandle {
    fn engine(&self) -> EngineKind {
        EngineKind::TranscribeCpp
    }

    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        queue_command(&self.tx, TranscribeCppCommand::Audio(pcm))
    }

    fn set_language(&self, lang: String) -> Result<()> {
        let normalized = lang.to_ascii_lowercase();
        let resolved = if normalized == "auto" {
            Some("auto".to_string())
        } else {
            self.supported_languages
                .iter()
                .find(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                .or_else(|| {
                    let prefix = format!("{normalized}-");
                    self.supported_languages
                        .iter()
                        .find(|candidate| candidate.to_ascii_lowercase().starts_with(&prefix))
                })
                .cloned()
        };
        let resolved = resolved.with_context(|| {
            format!(
                "transcribe-cpp model does not support language {lang:?}; supported: {:?}",
                self.supported_languages
            )
        })?;
        queue_command(&self.tx, TranscribeCppCommand::Language(resolved))
    }

    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        queue_command(&self.tx, TranscribeCppCommand::UtteranceEnd)?;
        // The engine owns Speech(false): it emits it only after finalization so
        // trailing words cannot arrive after the gateway commits the turn.
        Ok(true)
    }

    fn supports_ordered_drain(&self) -> bool {
        true
    }

    fn request_drain(&self, request_id: u64) -> Result<()> {
        if request_id == 0 {
            anyhow::bail!("drain request_id must be nonzero");
        }
        queue_command(&self.tx, TranscribeCppCommand::Drain(request_id))
    }

    fn request_stop(&self) {
        // Bounded admission; dropping the handle disconnects even a full FIFO.
        let _ = queue_command(&self.tx, TranscribeCppCommand::Stop);
    }

    fn supports_language(&self) -> bool {
        !self.supported_languages.is_empty()
    }

    fn languages(&self) -> Vec<String> {
        if self.supported_languages.is_empty() {
            return Vec::new();
        }
        std::iter::once("auto".to_string())
            .chain(self.supported_languages.iter().cloned())
            .collect()
    }
}

/// Tracks how much of the stream's committed text has been emitted as words,
/// holding back a trailing fragment that does not end on whitespace.
struct CommittedEmitter {
    emitted_bytes: usize,
    pending: String,
}

impl CommittedEmitter {
    fn new() -> Self {
        Self {
            emitted_bytes: 0,
            pending: String::new(),
        }
    }

    /// Absorb newly committed text and return words ready to emit.
    fn absorb(&mut self, committed: &str, flush: bool) -> Vec<String> {
        if committed.len() > self.emitted_bytes {
            self.pending.push_str(&committed[self.emitted_bytes..]);
            self.emitted_bytes = committed.len();
        }
        let boundary = if flush {
            Some(self.pending.len())
        } else {
            self.pending
                .char_indices()
                .rev()
                .find(|(_, ch)| ch.is_whitespace())
                .map(|(idx, ch)| idx + ch.len_utf8())
        };
        let Some(boundary) = boundary else {
            return Vec::new();
        };
        let ready = self.pending[..boundary].to_string();
        self.pending.replace_range(..boundary, "");
        ready.split_whitespace().map(str::to_string).collect()
    }
}

fn emit_interim(text: String, sink: &mut SessionSink) {
    if !text.trim().is_empty() {
        sink.handle_message(WebSocketMessage::Interim { text });
    }
}

fn emit_words(
    words: Vec<String>,
    start_time: f64,
    committed_words: &mut Vec<WordTimestamp>,
    sink: &mut SessionSink,
) {
    for word in words {
        sink.handle_message(WebSocketMessage::Word {
            word: word.clone(),
            start_time,
            end_time: None,
        });
        committed_words.push(WordTimestamp {
            word,
            start_time,
            end_time: None,
        });
    }
}

/// The stream operations one session needs. Production owns the real
/// `transcribe.cpp` session; the same seam is what makes drain ordering,
/// cancellation and the cumulative Final provable deterministically without a
/// GGUF model or audio.
trait StreamSource {
    type Stream<'a>: StreamOps
    where
        Self: 'a;
    fn begin(&mut self, language: Option<&str>) -> Result<Self::Stream<'_>>;
}

trait StreamOps {
    fn feed(&mut self, pcm: &[f32]) -> Result<StreamUpdate>;
    fn text(&self) -> StreamText;
    fn finalize(&mut self) -> Result<StreamUpdate>;
}

struct TranscriberSessions {
    session: transcribe_cpp::Session,
    streaming: Streaming,
    /// Offline only: buffers shorter than this are not decoded.
    min_samples: usize,
}

impl StreamSource for TranscriberSessions {
    type Stream<'a> = TranscriberStream<'a>;

    fn begin(&mut self, language: Option<&str>) -> Result<Self::Stream<'_>> {
        let run = RunOptions {
            language: language.map(str::to_owned),
            ..Default::default()
        };
        if let Streaming::Offline { max_samples } = self.streaming {
            let session = &mut self.session;
            let decode: OfflineDecode<'_> = Box::new(move |pcm: &[f32]| {
                match session.run(pcm, &run) {
                    Ok(transcript) => Ok(transcript.text),
                    // Truncated/repetition-stopped/aborted decodes keep their text.
                    Err(err) => match err.partial() {
                        Some(partial) => {
                            eprintln!("[transcribe-cpp] offline decode kept partial text: {err}");
                            Ok(partial.text.clone())
                        }
                        None => Err(err.into()),
                    },
                }
            });
            return Ok(TranscriberStream::Offline(OfflineStream::new(
                decode,
                max_samples,
                self.min_samples,
            )));
        }
        Ok(TranscriberStream::Live(
            self.session.stream(&run, &self.streaming.options())?,
        ))
    }
}

type OfflineDecode<'a> = Box<dyn FnMut(&[f32]) -> Result<String> + 'a>;

enum TranscriberStream<'a> {
    Live(transcribe_cpp::Stream<'a>),
    Offline(OfflineStream<OfflineDecode<'a>>),
}

impl StreamOps for TranscriberStream<'_> {
    fn feed(&mut self, pcm: &[f32]) -> Result<StreamUpdate> {
        match self {
            Self::Live(stream) => Ok(stream.feed(pcm)?),
            Self::Offline(stream) => stream.feed(pcm),
        }
    }
    fn text(&self) -> StreamText {
        match self {
            Self::Live(stream) => stream.text(),
            Self::Offline(stream) => stream.text(),
        }
    }
    fn finalize(&mut self) -> Result<StreamUpdate> {
        match self {
            Self::Live(stream) => Ok(stream.finalize()?),
            Self::Offline(stream) => stream.finalize(),
        }
    }
}

/// A stream over a model that only decodes whole clips: audio is buffered
/// and decoded at `finalize`, or early when the buffer reaches its bound.
/// Everything decoded is committed text; there is never tentative text.
struct OfflineStream<D: FnMut(&[f32]) -> Result<String>> {
    decode: D,
    pcm: Vec<f32>,
    text: StreamText,
    max_samples: usize,
    min_samples: usize,
}

impl<D: FnMut(&[f32]) -> Result<String>> OfflineStream<D> {
    fn new(decode: D, max_samples: usize, min_samples: usize) -> Self {
        Self {
            decode,
            pcm: Vec::new(),
            text: StreamText::default(),
            max_samples: max_samples.max(1),
            min_samples,
        }
    }

    /// Decode the buffered audio and append it to the committed text.
    fn commit(&mut self) -> Result<bool> {
        let audio = std::mem::take(&mut self.pcm);
        if audio.len() < self.min_samples {
            return Ok(false);
        }
        let decoded = (self.decode)(&audio)?;
        let decoded = decoded.trim();
        if decoded.is_empty() {
            return Ok(false);
        }
        if !self.text.committed.is_empty() {
            self.text.committed.push(' ');
        }
        self.text.committed.push_str(decoded);
        self.text.full = self.text.committed.clone();
        Ok(true)
    }
}

impl<D: FnMut(&[f32]) -> Result<String>> StreamOps for OfflineStream<D> {
    fn feed(&mut self, pcm: &[f32]) -> Result<StreamUpdate> {
        let mut rest = pcm;
        let mut changed = false;
        while !rest.is_empty() {
            let room = self.max_samples - self.pcm.len();
            let take = room.min(rest.len());
            self.pcm.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pcm.len() >= self.max_samples {
                changed |= self.commit()?;
            }
        }
        Ok(StreamUpdate {
            committed_changed: changed,
            result_changed: changed,
            ..Default::default()
        })
    }

    fn text(&self) -> StreamText {
        self.text.clone()
    }

    fn finalize(&mut self) -> Result<StreamUpdate> {
        let changed = self.commit()?;
        Ok(StreamUpdate {
            committed_changed: changed,
            result_changed: changed,
            is_final: true,
            ..Default::default()
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_transcribe_cpp_session(
    model: TcModel,
    mut lang: Option<String>,
    native_rate: usize,
    streaming: Streaming,
    command_rx: Receiver<TranscribeCppCommand>,
    sink: &mut SessionSink,
    permit: OwnedSemaphorePermit,
) -> Result<()> {
    let mut source = TranscriberSessions {
        session: model.session().context("failed to create session")?,
        streaming,
        min_samples: native_rate * OFFLINE_MIN_MS / 1000,
    };
    run_session_loop(
        &mut source,
        streaming.feed_chunk_ms(),
        native_rate,
        lang.take(),
        command_rx,
        sink,
        permit,
    )
}

/// The session loop, independent of what streams audio. Everything that
/// arrives is handled in FIFO order, so a `Drain` can only ever run after all
/// audio the client was told was accepted.
#[allow(clippy::too_many_arguments)]
fn run_session_loop(
    source: &mut impl StreamSource,
    feed_chunk_ms: usize,
    native_rate: usize,
    mut lang: Option<String>,
    command_rx: Receiver<TranscribeCppCommand>,
    sink: &mut SessionSink,
    _permit: OwnedSemaphorePermit,
) -> Result<()> {
    let feed_samples = native_rate * feed_chunk_ms / 1000;
    // Stateful: per-chunk resampling inserted delay silence and lost each
    // chunk's tail (trx-vfq5.7).
    let mut resampler = StreamResampler::new(SERVER_SAMPLE_RATE, native_rate);
    let mut buffer_native: Vec<f32> = Vec::new();
    let mut committed_words: Vec<WordTimestamp> = Vec::new();
    let mut total_input_secs: f64 = 0.0;
    // Sticky terminal state: `Some(None)` is a stop, `Some(Some(id))` a drain
    // that must still be acknowledged after the final text.
    let mut terminal: Option<Option<u64>> = None;

    'stream: while terminal.is_none() {
        let mut stream = source.begin(lang.as_deref())?;
        let mut emitter = CommittedEmitter::new();
        let mut pending_lang: Option<String> = None;
        let mut utterance_end_requested = false;

        loop {
            // The client left: drop the stream and release the compute lease
            // instead of decoding a backlog nobody receives (trx-tf91.2).
            if sink.is_cancelled() {
                return Ok(());
            }
            match command_rx.recv_timeout(Duration::from_millis(10)) {
                Ok(TranscribeCppCommand::Audio(chunk)) => {
                    resampler.push(&chunk, &mut buffer_native);
                    total_input_secs += chunk.len() as f64 / SERVER_SAMPLE_RATE as f64;
                }
                Ok(TranscribeCppCommand::Language(new_lang)) => pending_lang = Some(new_lang),
                Ok(TranscribeCppCommand::UtteranceEnd) => utterance_end_requested = true,
                Ok(TranscribeCppCommand::Stop) => terminal = Some(None),
                Ok(TranscribeCppCommand::Drain(request_id)) => terminal = Some(Some(request_id)),
                Err(RecvTimeoutError::Timeout) => {}
                // The handle was dropped: legacy shutdown, never an ACK.
                Err(RecvTimeoutError::Disconnected) => terminal = Some(None),
            }

            while buffer_native.len() >= feed_samples {
                if sink.is_cancelled() {
                    return Ok(());
                }
                let chunk: Vec<f32> = buffer_native.drain(..feed_samples).collect();
                match stream.feed(&chunk) {
                    Ok(update) => {
                        if std::env::var("EARS_DEBUG_ENGINE").is_ok() {
                            let t = stream.text();
                            eprintln!(
                                "[transcribe-cpp] feed: committed={:?} tentative={:?} changed={}",
                                t.committed.len(),
                                t.tentative,
                                update.committed_changed
                            );
                        }
                        if update.committed_changed {
                            let words = emitter.absorb(&stream.text().committed, false);
                            emit_words(words, total_input_secs, &mut committed_words, sink);
                        }
                        if update.committed_changed || update.tentative_changed {
                            emit_interim(stream.text().display(), sink);
                        }
                    }
                    Err(err) => eprintln!("[transcribe-cpp] stream feed failed: {err}"),
                }
            }

            if terminal.is_none() && pending_lang.is_none() && !utterance_end_requested {
                continue;
            }

            // Feed the resampled tail (including the newest ~1 ms still waiting
            // for resampler lookahead), then finalize to promote every remaining
            // tentative token into committed text.
            resampler.flush(&mut buffer_native);
            if !buffer_native.is_empty() {
                let tail = std::mem::take(&mut buffer_native);
                if let Err(err) = stream.feed(&tail) {
                    eprintln!("[transcribe-cpp] tail feed failed: {err}");
                }
            }
            match stream.finalize() {
                Ok(_) => {
                    let final_text = stream.text().full;
                    let words = emitter.absorb(&final_text, true);
                    emit_words(words, total_input_secs, &mut committed_words, sink);
                    emit_interim(final_text, sink);
                }
                Err(err) => eprintln!("[transcribe-cpp] finalize failed: {err}"),
            }
            drop(stream);

            if terminal.is_some() {
                break 'stream;
            }
            if let Some(new_lang) = pending_lang.take() {
                lang = normalize_lang(Some(&new_lang));
                sink.handle_message(WebSocketMessage::LanguageChanged {
                    lang: new_lang.clone(),
                });
                eprintln!("[transcribe-cpp] switched session language to {new_lang}");
            } else {
                sink.handle_message(WebSocketMessage::Speech {
                    active: false,
                    timestamp: current_timestamp(),
                });
                eprintln!("[transcribe-cpp] utterance finalized; restarting stream");
            }
            continue 'stream;
        }
    }

    // Cumulative for the session: every word already emitted through `Word`,
    // in order, which is what `dictation-drain/1` requires of the terminal Final.
    sink.handle_message(WebSocketMessage::Final {
        text: committed_words
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        words: committed_words,
    });
    if let Some(Some(request_id)) = terminal {
        sink.handle_message(WebSocketMessage::Drained { request_id });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn voxtral_realtime_decodes_often_and_offers_no_ineffective_language() {
        let vx = Streaming::of("voxtral_realtime", true, 16_000, 0);
        assert_eq!(vx, Streaming::VoxtralRealtime);
        assert!(vx.languages(vec!["de".into(), "en".into()]).is_empty());
        assert!(vx.feed_chunk_ms() < FEED_CHUNK_MS);
        match vx.options().family {
            Some(StreamExtension::VoxtralRealtime(o)) => {
                assert_eq!(o.min_decode_interval_ms, Some(VOXTRAL_MIN_DECODE_MS))
            }
            other => panic!("unexpected stream extension {other:?}"),
        }
        let generic = Streaming::of("parakeet_tdt", true, 16_000, 0);
        assert_eq!(generic.languages(vec!["de".into()]), vec!["de".to_string()]);
        assert_eq!(generic.options(), StreamOptions::default());
    }

    use super::*;

    #[test]
    fn committed_emitter_holds_trailing_fragment() {
        let mut e = CommittedEmitter::new();
        assert_eq!(e.absorb("hello wor", false), vec!["hello".to_string()]);
        assert_eq!(
            e.absorb("hello world again", false),
            vec!["world".to_string()]
        );
        assert_eq!(
            e.absorb("hello world again", true),
            vec!["again".to_string()]
        );
        assert!(e.absorb("hello world again", true).is_empty());
    }

    #[test]
    fn committed_emitter_never_splits_a_word_before_a_real_boundary() {
        let mut e = CommittedEmitter::new();
        assert!(e.absorb("Irwi", false).is_empty());
        assert_eq!(e.absorb("Irwin ", false), vec!["Irwin".to_string()]);
    }

    #[test]
    fn session_rejects_unsupported_language_without_sending_command() {
        let (tx, rx) = bounded(8);
        let handle = TranscribeCppSessionHandle {
            tx,
            supported_languages: vec!["en-US".to_string(), "de-DE".to_string()],
        };
        assert!(handle.set_language("xx".to_string()).is_err());
        assert!(rx.try_recv().is_err());
        assert!(handle.set_language("en".to_string()).is_ok());
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Language(lang) if lang == "en-US"
        ));
        assert!(handle.set_language("de-DE".to_string()).is_ok());
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Language(lang) if lang == "de-DE"
        ));
        assert!(handle.set_language("auto".to_string()).is_ok());
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Language(lang) if lang == "auto"
        ));
    }

    // ---- ordered drain and cancellation, deterministically ----

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio_tungstenite::tungstenite::Message;

    /// Deterministic stream state: each fed chunk commits the next scripted
    /// word, like a model promoting one token per chunk.
    #[derive(Default)]
    struct Script {
        next: usize,
        committed: String,
    }

    struct FakeSessions {
        words: Vec<&'static str>,
        begins: Arc<AtomicUsize>,
        feeds: Arc<AtomicUsize>,
        finalizes: Arc<AtomicUsize>,
        script: Arc<std::sync::Mutex<Script>>,
    }

    impl FakeSessions {
        fn new(words: Vec<&'static str>) -> Self {
            Self {
                words,
                begins: Arc::default(),
                feeds: Arc::default(),
                finalizes: Arc::default(),
                script: Arc::default(),
            }
        }
    }

    impl StreamSource for FakeSessions {
        type Stream<'a> = FakeStream;

        fn begin(&mut self, _language: Option<&str>) -> Result<Self::Stream<'_>> {
            self.begins.fetch_add(1, Ordering::SeqCst);
            // A new stream starts with empty text; the scripted words continue,
            // like fresh audio after an utterance boundary.
            self.script.lock().unwrap().committed.clear();
            Ok(FakeStream {
                words: self.words.clone(),
                feeds: self.feeds.clone(),
                finalizes: self.finalizes.clone(),
                script: self.script.clone(),
            })
        }
    }

    struct FakeStream {
        words: Vec<&'static str>,
        feeds: Arc<AtomicUsize>,
        finalizes: Arc<AtomicUsize>,
        script: Arc<std::sync::Mutex<Script>>,
    }

    impl StreamOps for FakeStream {
        fn feed(&mut self, _pcm: &[f32]) -> Result<StreamUpdate> {
            self.feeds.fetch_add(1, Ordering::SeqCst);
            let mut script = self.script.lock().unwrap();
            match self.words.get(script.next).copied() {
                Some(word) => {
                    script.committed.push_str(word);
                    script.committed.push(' ');
                    script.next += 1;
                    Ok(StreamUpdate {
                        committed_changed: true,
                        tentative_changed: true,
                        ..Default::default()
                    })
                }
                None => Ok(StreamUpdate::default()),
            }
        }

        fn text(&self) -> StreamText {
            let committed = self.script.lock().unwrap().committed.clone();
            StreamText {
                full: committed.clone(),
                committed,
                tentative: String::new(),
            }
        }

        fn finalize(&mut self) -> Result<StreamUpdate> {
            self.finalizes.fetch_add(1, Ordering::SeqCst);
            Ok(StreamUpdate {
                committed_changed: true,
                is_final: true,
                ..Default::default()
            })
        }
    }

    /// 1 ms of audio at the model rate: one fed chunk per command frame.
    const ONE_FEED: usize = 24;

    struct Harness {
        messages: Vec<serde_json::Value>,
        closes: usize,
        feeds: usize,
        finalizes: usize,
        begins: usize,
        permits: usize,
        result: Result<()>,
    }

    fn run(words: Vec<&'static str>, commands: Vec<TranscribeCppCommand>, cancel: bool) -> Harness {
        let (tx, rx) = bounded(4096);
        for command in commands {
            tx.send(command).unwrap();
        }
        drop(tx);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        if cancel {
            sink.cancel_all();
        }
        let mut sessions = FakeSessions::new(words);
        let (feeds, finalizes, begins) = (
            sessions.feeds.clone(),
            sessions.finalizes.clone(),
            sessions.begins.clone(),
        );
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let result = run_session_loop(
            &mut sessions,
            1,
            SERVER_SAMPLE_RATE,
            None,
            rx,
            &mut sink,
            permit,
        );
        sink.close();
        let mut messages = Vec::new();
        let mut closes = 0;
        while let Ok(message) = msg_rx.try_recv() {
            match message {
                Message::Text(text) => messages.push(serde_json::from_str(&text).unwrap()),
                Message::Close(_) => closes += 1,
                other => panic!("unexpected worker output {other:?}"),
            }
        }
        Harness {
            messages,
            closes,
            feeds: feeds.load(Ordering::SeqCst),
            finalizes: finalizes.load(Ordering::SeqCst),
            begins: begins.load(Ordering::SeqCst),
            permits: semaphore.available_permits(),
            result,
        }
    }

    /// The text-bearing events, without interims: those are a preview channel
    /// and revisable, so their count is not part of the ordering proof.
    fn types(messages: &[serde_json::Value]) -> Vec<String> {
        messages
            .iter()
            .filter(|m| m["type"] != "interim")
            .map(|m| m["type"].as_str().unwrap().to_string())
            .collect()
    }

    fn words(messages: &[serde_json::Value]) -> Vec<String> {
        messages
            .iter()
            .filter(|m| m["type"] == "word")
            .map(|m| m["word"].as_str().unwrap().to_string())
            .collect()
    }

    /// An offline source whose fake decoder names each utterance by its
    /// sample count, so tests can see exactly which audio was decoded.
    struct OfflineSessions {
        decoded: Arc<std::sync::Mutex<Vec<usize>>>,
        max_samples: usize,
    }

    impl StreamSource for OfflineSessions {
        type Stream<'a> = OfflineStream<Box<dyn FnMut(&[f32]) -> Result<String> + 'a>>;
        fn begin(&mut self, _language: Option<&str>) -> Result<Self::Stream<'_>> {
            let decoded = self.decoded.clone();
            let decode: Box<dyn FnMut(&[f32]) -> Result<String>> = Box::new(move |pcm| {
                decoded.lock().unwrap().push(pcm.len());
                Ok(format!(" n{} ", pcm.len()))
            });
            Ok(OfflineStream::new(decode, self.max_samples, 10))
        }
    }

    fn run_offline(
        commands: Vec<TranscribeCppCommand>,
        max_samples: usize,
    ) -> (Vec<serde_json::Value>, Vec<usize>) {
        let (tx, rx) = bounded(4096);
        for command in commands {
            tx.send(command).unwrap();
        }
        drop(tx);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        let decoded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sessions = OfflineSessions {
            decoded: decoded.clone(),
            max_samples,
        };
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        // Identity rate: the resampler is a pass-through, so counts are exact.
        run_session_loop(
            &mut sessions,
            560,
            SERVER_SAMPLE_RATE,
            None,
            rx,
            &mut sink,
            permit,
        )
        .unwrap();
        sink.close();
        let mut messages = Vec::new();
        while let Ok(message) = msg_rx.try_recv() {
            if let Message::Text(text) = message {
                messages.push(serde_json::from_str(&text).unwrap());
            }
        }
        let decoded = decoded.lock().unwrap().clone();
        (messages, decoded)
    }

    #[test]
    fn offline_stream_decodes_once_at_finalize_and_never_has_tentative_text() {
        let mut calls = 0;
        let mut stream = OfflineStream::new(
            |pcm: &[f32]| {
                calls += 1;
                Ok(format!("{} samples", pcm.len()))
            },
            1_000,
            10,
        );
        for _ in 0..5 {
            let update = stream.feed(&[0.1; 100]).unwrap();
            assert!(!update.committed_changed && !update.tentative_changed);
        }
        assert_eq!(stream.text().full, "", "nothing is decoded before the end");
        let update = stream.finalize().unwrap();
        assert!(update.committed_changed && update.is_final);
        let text = stream.text();
        assert_eq!(
            (text.full.as_str(), text.tentative.as_str()),
            ("500 samples", "")
        );
        drop(stream);
        assert_eq!(calls, 1);
    }

    #[test]
    fn offline_stream_decodes_early_at_its_bound_and_skips_tiny_tails() {
        let mut sizes = Vec::new();
        let mut stream = OfflineStream::new(
            |pcm: &[f32]| {
                sizes.push(pcm.len());
                Ok("x".to_string())
            },
            300,
            10,
        );
        // 650 samples in one call: two full 300-sample decodes, 50 buffered.
        assert!(stream.feed(&[0.1; 650]).unwrap().committed_changed);
        assert_eq!(stream.text().committed, "x x");
        stream.finalize().unwrap();
        assert_eq!(stream.text().committed, "x x x");
        // A 5-sample remainder is below the minimum: no decode, no invented text.
        stream.feed(&[0.1; 5]).unwrap();
        assert!(!stream.finalize().unwrap().committed_changed);
        drop(stream);
        assert_eq!(sizes, [300, 300, 50]);
    }

    #[test]
    fn offline_models_decode_each_utterance_and_drain_acks_after_the_final() {
        let audio = |n| TranscribeCppCommand::Audio(vec![0.1; n]);
        let (messages, decoded) = run_offline(
            vec![
                audio(2_400),
                audio(2_400),
                TranscribeCppCommand::UtteranceEnd,
                audio(1_200),
                TranscribeCppCommand::Drain(9),
            ],
            SERVER_SAMPLE_RATE * 60,
        );
        // One decode per utterance, covering every accepted sample.
        assert_eq!(decoded, [4_800, 1_200]);
        assert_eq!(words(&messages), ["n4800", "n1200"]);
        let final_msg = messages.iter().find(|m| m["type"] == "final").unwrap();
        assert_eq!(final_msg["text"], "n4800 n1200");
        assert_eq!(messages.last().unwrap()["type"], "drained");
        assert_eq!(messages.last().unwrap()["request_id"], 9);
    }

    #[test]
    fn drain_finalizes_every_accepted_chunk_then_acks_once() {
        let audio = || TranscribeCppCommand::Audio(vec![0.1; ONE_FEED]);
        let h = run(
            vec!["a10", "a20", "a30"],
            vec![audio(), audio(), audio(), TranscribeCppCommand::Drain(7)],
            false,
        );
        h.result.unwrap();
        assert_eq!(
            types(&h.messages),
            ["word", "word", "word", "final", "drained"]
        );
        assert_eq!(words(&h.messages), ["a10", "a20", "a30"]);
        // The terminal Final is cumulative for the session, never utterance-local.
        let final_msg = h.messages.iter().find(|m| m["type"] == "final").unwrap();
        assert_eq!(final_msg["text"], "a10 a20 a30");
        assert_eq!(h.messages.last().unwrap()["request_id"], 7);
        assert_eq!((h.feeds, h.finalizes, h.begins), (3, 1, 1));
        assert_eq!(h.closes, 1);
        assert_eq!(h.permits, 1, "the session permit returns with the drain");
    }

    #[test]
    fn drain_covers_audio_accepted_before_an_utterance_end_and_keeps_text_cumulative() {
        let audio = || TranscribeCppCommand::Audio(vec![0.1; ONE_FEED]);
        let h = run(
            vec!["a10", "a20", "a30"],
            vec![
                audio(),
                audio(),
                TranscribeCppCommand::UtteranceEnd,
                audio(),
                TranscribeCppCommand::Drain(9),
            ],
            false,
        );
        h.result.unwrap();
        assert_eq!(
            types(&h.messages),
            ["word", "word", "speech", "word", "final", "drained"]
        );
        let speech = h.messages.iter().find(|m| m["type"] == "speech").unwrap();
        assert_eq!(speech["active"], false);
        assert_eq!(
            h.messages.iter().find(|m| m["type"] == "final").unwrap()["text"],
            "a10 a20 a30",
            "words committed before the boundary stay in the session's Final"
        );
        assert_eq!(h.messages.last().unwrap()["request_id"], 9);
        assert_eq!(h.permits, 1);
    }

    #[test]
    fn a_left_client_stops_decoding_and_never_acks() {
        let audio = || TranscribeCppCommand::Audio(vec![0.1; ONE_FEED]);
        let h = run(
            vec!["a10", "a20", "a30"],
            vec![audio(), audio(), audio(), TranscribeCppCommand::Drain(4)],
            true,
        );
        h.result.unwrap();
        assert_eq!(h.feeds, 0, "queued audio is dropped, not decoded");
        assert_eq!(h.finalizes, 0);
        assert_eq!(h.permits, 1, "the permit is released before decoding");
        let finals = h
            .messages
            .iter()
            .filter(|m| m["type"] == "final" || m["type"] == "drained")
            .count();
        assert_eq!(finals, 0, "no Final and no ACK for a client that left");
    }

    #[test]
    fn a_legacy_stop_finalizes_without_a_drain_ack() {
        let h = run(
            vec!["a10"],
            vec![
                TranscribeCppCommand::Audio(vec![0.1; ONE_FEED]),
                TranscribeCppCommand::Stop,
            ],
            false,
        );
        h.result.unwrap();
        assert_eq!(types(&h.messages), ["word", "final"]);
        assert_eq!(h.permits, 1);
    }

    #[test]
    fn the_fifo_is_bounded_and_drain_requests_are_validated() {
        let (tx, rx) = bounded(2);
        let handle = TranscribeCppSessionHandle {
            tx,
            supported_languages: vec![],
        };
        assert!(handle.supports_ordered_drain());
        assert!(handle.request_drain(0).is_err());
        assert!(handle.send_audio(vec![0.0; ONE_FEED]).is_ok());
        assert!(handle.request_drain(3).is_ok());
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Audio(_)
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Drain(3)
        ));
        // A full queue is an explicit error, never a silent drop.
        assert!(handle.send_audio(vec![0.0; ONE_FEED]).is_ok());
        assert!(handle.send_audio(vec![0.0; ONE_FEED]).is_ok());
        assert!(handle.send_audio(vec![0.0; ONE_FEED]).is_err());
        assert!(matches!(
            rx.try_recv().unwrap(),
            TranscribeCppCommand::Audio(_)
        ));
    }

    #[test]
    fn normalize_lang_auto_is_none() {
        assert_eq!(normalize_lang(None), None);
        assert_eq!(normalize_lang(Some("auto")), None);
        assert_eq!(normalize_lang(Some("")), None);
        assert_eq!(normalize_lang(Some("de")), Some("de".to_string()));
    }
}
