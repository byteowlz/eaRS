//! Parakeet-TDT 0.6B v3 utterance engine (multilingual, automatic language
//! detection) over parakeet-rs `ParakeetTDT` and a dynamically loaded ONNX
//! Runtime.
//!
//! TDT is not cache-aware, so this engine does not stream chunk by chunk.
//! Each session buffers the current utterance at 16 kHz and decodes it whole:
//!
//! - **Finals.** At the server's speech boundary (`send_speech_boundary`), at
//!   the engine's own silence endpoint (when the client turned the boundary
//!   VAD off) and at a drain or stop, the utterance is decoded and its words
//!   become append-only `Word` events. A drain then emits the cumulative
//!   session `Final` and its `Drained` ACK, in FIFO order with accepted audio.
//! - **Interims.** While speech continues, the utterance is re-decoded every
//!   `interim_interval_ms` of new audio and published as a revisable
//!   `Interim { text }` (`committed + tentative`). Interims are best effort:
//!   they never wait for a busy model, never run while the session's queue is
//!   behind, and at most a third of the wall time goes to them.
//! - **Left context.** Every decode is preceded by up to `left_context_secs`
//!   of the audio before the utterance (already committed), and only words
//!   that start after it are used. Short pauses would otherwise cut the
//!   model's context: on FLEURS-de that cost 2.6 WER points.
//! - **Long utterances.** Past `max_utterance_secs` without a pause, the
//!   words that end well before the buffer end are committed and their audio
//!   is dropped, so decode cost and the model's input length stay bounded.
//!
//! The model is shared across sessions (parakeet-rs keeps no per-stream
//! state for TDT). `instances` independent copies allow that many decodes at
//! once; sessions are bounded by `--max-sessions`. v3 detects the language
//! itself, so the engine advertises no language list.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, bounded};
use parakeet_rs::{ParakeetTDT, TimestampMode, Transcriber};
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::engine::{Engine, EngineKind, EngineSession, queue_command};
use super::onnx_runtime::{ensure_onnx_runtime, execution_config, ort_install_hint};
use super::resample::StreamResampler;
use super::vad::BoundaryVad;
use super::{SessionSink, current_timestamp};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};

const SERVER_SAMPLE_RATE: usize = 24_000;
const MODEL_SAMPLE_RATE: usize = 16_000;

/// ONNX export of `nvidia/parakeet-tdt-0.6b-v3` (CC-BY-4.0) whose file names
/// parakeet-rs's `ParakeetTDT` expects. Pinned revision; the export repo also
/// declares CC-BY-4.0.
pub const HF_REPO: &str = "istupakov/parakeet-tdt-0.6b-v3-onnx";
pub const HF_REVISION: &str = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce";
/// fp32 files fetched into the HF cache, with their sha256 at `HF_REVISION`.
const MODEL_FILES: &[(&str, &str)] = &[
    (
        "encoder-model.onnx",
        "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1",
    ),
    (
        "encoder-model.onnx.data",
        "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36",
    ),
    (
        "decoder_joint-model.onnx",
        "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1",
    ),
    (
        "vocab.txt",
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    ),
];

/// TDT token times run up to ~0.4 s early and shift with the context, so the
/// context/utterance split is found by aligning the decode with the committed
/// context words; times only break ties. A kept word starting this far inside
/// the context, or a dropped one starting this far into the utterance, costs
/// half an edit.
const CONTEXT_SLACK_SECS: f64 = 0.6;
/// Silence appended to every decode so the last word is released.
const TAIL_PAD_SECS: f64 = 0.5;
/// Leading silence kept before the first speech of an utterance.
const PREROLL_SECS: f64 = 0.5;
/// Audio kept undecided at a forced split of a long utterance.
const SPLIT_KEEP_TAIL_SECS: f64 = 3.0;
/// Chunk RMS that marks an utterance as containing speech (same level as the
/// server's boundary VAD).
const SPEECH_RMS: f32 = 0.0025;
/// Skip an interim when this many commands are already queued (>= 160 ms of
/// 80 ms frames behind real time): finals and accepted audio come first.
const INTERIM_BACKLOG_SKIP: usize = 2;
/// Command FIFO depth per session (audio and controls share it). Decoding
/// is bursty (a whole utterance at a boundary or split), so the queue holds
/// about 20 s of 80 ms frames: a 20 s utterance decode on a loaded CPU must
/// not hit the server's 1 s admission timeout.
const QUEUE_DEPTH: usize = 256;

#[derive(Debug, Clone)]
pub struct ParakeetTdtEngineConfig {
    /// Local directory with `encoder-model.onnx` (+ `.data`, or the int8
    /// variant), `decoder_joint-model.onnx` and `vocab.txt`. `None` downloads
    /// the pinned fp32 export into the Hugging Face cache on first start.
    pub model_dir: Option<PathBuf>,
    /// Force CPU even in builds with the `nvidia` feature.
    pub cpu: bool,
    /// ONNX Runtime intra-op threads per model instance (0 = parakeet-rs default, 4).
    pub threads: usize,
    /// Independent model copies; that many utterances decode at the same time.
    pub instances: usize,
    /// New audio between interim re-decodes; 0 disables interims.
    pub interim_interval_ms: u64,
    /// Longest utterance decoded as one piece before a forced split.
    pub max_utterance_secs: f64,
    /// Engine-side silence endpoint for connections without server speech
    /// boundaries; 0 relies on the server's boundary VAD alone.
    pub endpoint_silence_ms: u64,
    /// Already committed audio decoded before each utterance as context.
    pub left_context_secs: f64,
}

impl Default for ParakeetTdtEngineConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            cpu: false,
            threads: 0,
            instances: 1,
            interim_interval_ms: 1000,
            max_utterance_secs: 20.0,
            endpoint_silence_ms: 600,
            left_context_secs: DEFAULT_LEFT_CONTEXT_SECS,
        }
    }
}

/// Default `left_context_secs`.
pub const DEFAULT_LEFT_CONTEXT_SECS: f64 = 4.0;

/// Engine settings from `[parakeet_tdt]` with command-line overrides.
pub fn parakeet_tdt_options(
    config: &crate::config::ParakeetTdtConfig,
    model: Option<&str>,
    interim_ms: Option<u64>,
    instances: Option<usize>,
    threads: Option<usize>,
) -> ParakeetTdtEngineConfig {
    ParakeetTdtEngineConfig {
        model_dir: model
            .map(str::to_owned)
            .or_else(|| config.model_dir.clone())
            .map(|dir| crate::replacement::expand_tilde(&dir)),
        cpu: false,
        threads: threads.unwrap_or(config.threads),
        instances: instances.unwrap_or(config.instances).max(1),
        interim_interval_ms: interim_ms.unwrap_or(config.interim_interval_ms),
        max_utterance_secs: config.max_utterance_secs,
        endpoint_silence_ms: config.endpoint_silence_ms,
        left_context_secs: config.left_context_secs,
    }
}

/// Download (if needed) and verify the pinned export in the HF cache. Returns
/// the snapshot directory, which parakeet-rs reads directly.
fn ensure_default_model() -> Result<PathBuf> {
    let repo = hf_hub::Repo::with_revision(
        HF_REPO.to_string(),
        hf_hub::RepoType::Model,
        HF_REVISION.to_string(),
    );
    let cache = hf_hub::Cache::from_env().repo(repo.clone());
    let missing: Vec<&(&str, &str)> = MODEL_FILES
        .iter()
        .filter(|(name, _)| cache.get(name).is_none())
        .collect();
    if !missing.is_empty() {
        eprintln!(
            "[parakeet-tdt] downloading {} file(s) of {HF_REPO}@{} (~2.5 GB) into the HF cache",
            missing.len(),
            &HF_REVISION[..8]
        );
        let api = hf_hub::api::sync::ApiBuilder::from_env()
            .with_progress(true)
            .build()
            .context("failed to build Hugging Face API client")?;
        let api_repo = api.repo(repo);
        for (name, sha256) in missing {
            let path = api_repo
                .get(name)
                .with_context(|| format!("failed to download {name} from {HF_REPO}"))?;
            verify_sha256(&path, sha256)?;
        }
    }
    let mut dir = None;
    for (name, _) in MODEL_FILES {
        let path = cache
            .get(name)
            .ok_or_else(|| anyhow!("{name} missing from the HF cache after download"))?;
        dir = path.parent().map(Path::to_path_buf);
    }
    dir.ok_or_else(|| anyhow!("empty Parakeet-TDT file list"))
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    let actual = hash
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if actual != expected {
        // Remove the bad blob so the next start downloads it again.
        let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let _ = std::fs::remove_file(&real);
        let _ = std::fs::remove_file(path);
        bail!(
            "{} has sha256 {actual}, expected {expected}; removed, retry the start",
            path.display()
        );
    }
    Ok(())
}

/// An explicit directory is used as is (never downloaded into); report the
/// files parakeet-rs will look for instead of failing inside ONNX Runtime.
fn validate_local_model(dir: &Path) -> Result<()> {
    if !dir.is_dir() {
        bail!(
            "Parakeet-TDT model directory {} does not exist",
            dir.display()
        );
    }
    let has = |names: &[&str]| names.iter().any(|n| dir.join(n).is_file());
    let mut missing = Vec::new();
    if !has(&[
        "encoder-model.onnx",
        "encoder.onnx",
        "encoder-model.int8.onnx",
    ]) {
        missing.push("encoder-model.onnx (or encoder-model.int8.onnx)");
    }
    if !has(&[
        "decoder_joint-model.onnx",
        "decoder_joint-model.int8.onnx",
        "decoder_joint.onnx",
    ]) {
        missing.push("decoder_joint-model.onnx (or decoder_joint-model.int8.onnx)");
    }
    if !has(&["vocab.txt"]) {
        missing.push("vocab.txt");
    }
    if dir.join("encoder-model.onnx").is_file() && !dir.join("encoder-model.onnx.data").is_file() {
        missing.push("encoder-model.onnx.data");
    }
    if !missing.is_empty() {
        bail!(
            "Parakeet-TDT model directory {} lacks {} (export: {HF_REPO})",
            dir.display(),
            missing.join(", ")
        );
    }
    Ok(())
}

/// One timed SentencePiece token as parakeet-rs reports it: `text` starts
/// with a space when it begins a word; times are seconds into the decoded
/// audio.
#[derive(Debug, Clone, PartialEq)]
struct Piece {
    text: String,
    start: f64,
    end: f64,
}

/// Whole-utterance decoder shared by all sessions of an engine.
trait UtteranceDecoder: Send + Sync {
    /// Decode, waiting for a free model instance (finals).
    fn decode(&self, audio_16k: &[f32]) -> Result<Vec<Piece>>;
    /// Decode only if a model instance is free right now (interims).
    fn try_decode(&self, audio_16k: &[f32]) -> Result<Option<Vec<Piece>>>;
}

/// `instances` independent `ParakeetTDT` copies behind mutexes.
struct TdtPool {
    instances: Vec<Mutex<ParakeetTDT>>,
    next: AtomicUsize,
}

impl TdtPool {
    fn run(model: &mut ParakeetTDT, audio_16k: &[f32]) -> Result<Vec<Piece>> {
        let result = model
            .transcribe_samples(
                audio_16k.to_vec(),
                MODEL_SAMPLE_RATE as u32,
                1,
                Some(TimestampMode::Tokens),
            )
            .map_err(|e| anyhow!("parakeet-tdt decode failed: {e}"))?;
        Ok(result
            .tokens
            .into_iter()
            .map(|t| Piece {
                text: t.text,
                start: f64::from(t.start),
                end: f64::from(t.end),
            })
            .collect())
    }
}

impl UtteranceDecoder for TdtPool {
    fn decode(&self, audio_16k: &[f32]) -> Result<Vec<Piece>> {
        let n = self.instances.len();
        let first = self.next.fetch_add(1, Ordering::Relaxed) % n;
        for i in 0..n {
            match self.instances[(first + i) % n].try_lock() {
                Ok(mut model) => return Self::run(&mut model, audio_16k),
                Err(TryLockError::Poisoned(p)) => return Self::run(&mut p.into_inner(), audio_16k),
                Err(TryLockError::WouldBlock) => {}
            }
        }
        let mut model = self.instances[first]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Self::run(&mut model, audio_16k)
    }

    fn try_decode(&self, audio_16k: &[f32]) -> Result<Option<Vec<Piece>>> {
        for instance in &self.instances {
            match instance.try_lock() {
                Ok(mut model) => return Self::run(&mut model, audio_16k).map(Some),
                Err(TryLockError::Poisoned(p)) => {
                    return Self::run(&mut p.into_inner(), audio_16k).map(Some);
                }
                Err(TryLockError::WouldBlock) => {}
            }
        }
        Ok(None)
    }
}

/// Per-session timing policy, in 16 kHz samples.
#[derive(Debug, Clone)]
struct WorkerSettings {
    interim_interval: usize,
    max_utterance: usize,
    endpoint_hangover_ms: usize,
    left_context: usize,
}

impl WorkerSettings {
    fn from_config(cfg: &ParakeetTdtEngineConfig) -> Self {
        let samples = |ms: f64| (ms / 1000.0 * MODEL_SAMPLE_RATE as f64).round() as usize;
        // A split keeps SPLIT_KEEP_TAIL_SECS undecided, so the bound must exceed it.
        let max_secs = cfg.max_utterance_secs.max(SPLIT_KEEP_TAIL_SECS + 2.0);
        Self {
            interim_interval: samples(cfg.interim_interval_ms as f64),
            max_utterance: samples(max_secs * 1000.0),
            endpoint_hangover_ms: cfg.endpoint_silence_ms as usize,
            left_context: samples(cfg.left_context_secs.clamp(0.0, 30.0) * 1000.0),
        }
    }
}

pub struct ParakeetTdtEngine {
    decoder: Arc<dyn UtteranceDecoder>,
    settings: WorkerSettings,
    semaphore: Arc<Semaphore>,
    /// Loaded model directory name, advertised as the model label.
    label: Option<String>,
}

impl ParakeetTdtEngine {
    pub fn load(cfg: ParakeetTdtEngineConfig, max_sessions: usize) -> Result<Self> {
        let (ort_path, ort_version) = ensure_onnx_runtime()?;
        eprintln!(
            "[parakeet-tdt] using ONNX Runtime {ort_version} from {}",
            ort_path.display()
        );
        let model_dir = match &cfg.model_dir {
            Some(dir) => {
                validate_local_model(dir)?;
                dir.clone()
            }
            None => ensure_default_model()?,
        };
        let instances = cfg.instances.max(1);
        let threads = (cfg.threads > 0).then_some(cfg.threads);
        let mut models = Vec::with_capacity(instances);
        for _ in 0..instances {
            let exec = execution_config(cfg.cpu, threads);
            // Backstop: an `ort` load panic becomes a startup error.
            let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ParakeetTDT::from_pretrained(&model_dir, exec)
            }))
            .map_err(|panic| {
                let reason = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("unknown panic");
                anyhow!(
                    "failed to load ONNX Runtime from {}: {reason}. {}",
                    ort_path.display(),
                    ort_install_hint()
                )
            })?;
            let model = loaded.map_err(|e| {
                anyhow!(
                    "Parakeet-TDT model load failed for {}: {e}",
                    model_dir.display()
                )
            })?;
            models.push(Mutex::new(model));
        }
        let settings = WorkerSettings::from_config(&cfg);
        eprintln!(
            "[parakeet-tdt] loaded {} ({} instance(s), {} ORT threads each{}); interim every {} ms, \
             split after {:.0} s, endpoint {} ms, left context {:.1} s; language: automatic",
            model_dir.display(),
            instances,
            threads.map_or("default".to_string(), |t| t.to_string()),
            if cfg!(feature = "nvidia") && !cfg.cpu {
                ", CUDA"
            } else {
                ""
            },
            cfg.interim_interval_ms,
            settings.max_utterance as f64 / MODEL_SAMPLE_RATE as f64,
            cfg.endpoint_silence_ms,
            settings.left_context as f64 / MODEL_SAMPLE_RATE as f64,
        );
        Ok(Self {
            decoder: Arc::new(TdtPool {
                instances: models,
                next: AtomicUsize::new(0),
            }),
            settings,
            semaphore: Arc::new(Semaphore::new(max_sessions.max(1))),
            label: super::engine::model_label(&model_dir),
        })
    }
}

impl Engine for ParakeetTdtEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::ParakeetTdt
    }

    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        spawn_session(
            &self.semaphore,
            self.decoder.clone(),
            self.settings.clone(),
            sink,
        )
    }
}

/// Admission plus worker spawn, shared with the tests' fake-decoder engine.
fn spawn_session(
    semaphore: &Arc<Semaphore>,
    decoder: Arc<dyn UtteranceDecoder>,
    settings: WorkerSettings,
    sink: SessionSink,
) -> Result<Option<Box<dyn EngineSession>>> {
    let Ok(permit) = semaphore.clone().try_acquire_owned() else {
        return Ok(None);
    };
    // Audio and controls share one FIFO, so a drain is a barrier after all
    // accepted audio.
    let (tx, rx) = bounded(QUEUE_DEPTH);
    std::thread::Builder::new()
        .name("parakeet-tdt-session".into())
        .spawn(move || {
            let mut sink = sink;
            if let Err(err) = run_session(decoder.as_ref(), rx, &mut sink, permit, settings) {
                eprintln!("[parakeet-tdt] session failed: {err:#}");
            }
            sink.close();
        })
        .context("failed to spawn parakeet-tdt session thread")?;
    Ok(Some(Box::new(ParakeetTdtSessionHandle { tx })))
}

#[derive(Debug)]
enum Command {
    Audio(Vec<f32>),
    UtteranceEnd,
    Stop,
    Drain(u64),
}

struct ParakeetTdtSessionHandle {
    tx: Sender<Command>,
}

impl EngineSession for ParakeetTdtSessionHandle {
    fn engine(&self) -> EngineKind {
        EngineKind::ParakeetTdt
    }

    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        queue_command(&self.tx, Command::Audio(pcm))
    }

    fn set_language(&self, lang: String) -> Result<()> {
        bail!("parakeet-tdt detects the language automatically ({lang:?} not applied)")
    }

    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        // The worker emits `Speech { active: false }` after the utterance's words.
        queue_command(&self.tx, Command::UtteranceEnd)?;
        Ok(true)
    }

    fn supports_ordered_drain(&self) -> bool {
        true
    }

    fn request_drain(&self, request_id: u64) -> Result<()> {
        if request_id == 0 {
            bail!("drain request_id must be nonzero");
        }
        queue_command(&self.tx, Command::Drain(request_id))
    }

    fn request_stop(&self) {
        // Bounded; dropping the handle afterwards disconnects even a full FIFO.
        let _ = queue_command(&self.tx, Command::Stop);
    }

    fn supports_language(&self) -> bool {
        false
    }
}

/// A word with absolute session times.
#[derive(Debug, Clone, PartialEq)]
struct TimedWord {
    text: String,
    start: f64,
    end: f64,
}

/// Group timed pieces into whitespace-separated words exactly as the model
/// spelled them (punctuation stays attached, repeats are kept).
fn group_words(pieces: &[Piece], offset: f64) -> Vec<TimedWord> {
    let mut words: Vec<TimedWord> = Vec::new();
    let mut open = false;
    for piece in pieces {
        let starts_word = piece.text.starts_with(char::is_whitespace);
        let mut parts = piece.text.split_whitespace().peekable();
        if parts.peek().is_none() {
            // A bare word-boundary piece.
            open = false;
            continue;
        }
        let mut first = true;
        for part in parts {
            if first && open && !starts_word {
                if let Some(word) = words.last_mut() {
                    word.text.push_str(part);
                    word.end = offset + piece.end;
                }
            } else {
                words.push(TimedWord {
                    text: part.to_string(),
                    start: offset + piece.start,
                    end: offset + piece.end,
                });
            }
            first = false;
        }
        open = !piece.text.ends_with(char::is_whitespace);
    }
    words
}

/// Comparison form of a word: lowercase alphanumerics only.
fn word_key(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// How many leading `words` (times relative to the utterance start) re-decode
/// the committed `context` words: the prefix with the smallest word edit
/// distance to the context, with soft time penalties as tie-breakers.
fn context_split(context: &[&str], words: &[TimedWord]) -> usize {
    if context.is_empty() {
        // Context of silence only: drop words only if the model clearly
        // placed them inside it (far earlier than its early-token bias).
        return words
            .iter()
            .take_while(|w| w.start < -CONTEXT_SLACK_SECS)
            .count();
    }
    let c: Vec<String> = context.iter().map(|w| word_key(w)).collect();
    let n: Vec<String> = words.iter().map(|w| word_key(&w.text)).collect();
    // prev[j] = edit distance between the context so far and n[..j].
    let mut prev: Vec<usize> = (0..=n.len()).collect();
    for (i, cw) in c.iter().enumerate() {
        let mut row = vec![i + 1; n.len() + 1];
        for j in 1..=n.len() {
            let subst = prev[j - 1] + usize::from(*cw != n[j - 1]);
            row[j] = subst.min(prev[j] + 1).min(row[j - 1] + 1);
        }
        prev = row;
    }
    let cost = |k: usize| {
        let mut cost = 2.0 * prev[k] as f64;
        if k < words.len() && words[k].start < -CONTEXT_SLACK_SECS {
            cost += 1.0;
        }
        if k > 0 && words[k - 1].start > CONTEXT_SLACK_SECS {
            cost += 1.0;
        }
        cost
    };
    (0..=words.len())
        .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
        .unwrap_or(0)
}

fn rms(chunk: &[f32]) -> f32 {
    if chunk.is_empty() {
        return 0.0;
    }
    (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32).sqrt()
}

fn secs(samples_16k: usize) -> f64 {
    samples_16k as f64 / MODEL_SAMPLE_RATE as f64
}

struct Session<'a> {
    decoder: &'a dyn UtteranceDecoder,
    settings: WorkerSettings,
    resampler: StreamResampler,
    endpointer: Option<BoundaryVad>,
    endpoint_pending: bool,
    /// Audio immediately before `utterance` (at most `left_context` samples).
    context: Vec<f32>,
    /// Current utterance at 16 kHz and its session start time.
    utterance: Vec<f32>,
    utterance_offset: f64,
    has_speech: bool,
    new_since_interim: usize,
    next_interim_at: Instant,
    last_interim: Option<String>,
    committed: Vec<WordTimestamp>,
}

impl<'a> Session<'a> {
    fn new(decoder: &'a dyn UtteranceDecoder, settings: WorkerSettings) -> Self {
        let endpointer = (settings.endpoint_hangover_ms > 0)
            .then(|| BoundaryVad::new(true, SERVER_SAMPLE_RATE, settings.endpoint_hangover_ms));
        Self {
            decoder,
            settings,
            resampler: StreamResampler::new(SERVER_SAMPLE_RATE, MODEL_SAMPLE_RATE),
            endpointer,
            endpoint_pending: false,
            context: Vec::new(),
            utterance: Vec::new(),
            utterance_offset: 0.0,
            has_speech: false,
            new_since_interim: 0,
            next_interim_at: Instant::now(),
            last_interim: None,
            committed: Vec::new(),
        }
    }

    fn push_audio(&mut self, chunk_24k: &[f32]) {
        if rms(chunk_24k) > SPEECH_RMS {
            self.has_speech = true;
        }
        if let Some(endpointer) = self.endpointer.as_mut() {
            if endpointer.observe(chunk_24k) == Some(false) {
                self.endpoint_pending = true;
            }
        }
        let before = self.utterance.len();
        self.resampler.push(chunk_24k, &mut self.utterance);
        self.new_since_interim += self.utterance.len() - before;
        self.trim_leading_silence();
    }

    /// Without speech, keep only a short pre-roll so silence costs nothing.
    fn trim_leading_silence(&mut self) {
        let preroll = (PREROLL_SECS * MODEL_SAMPLE_RATE as f64) as usize;
        if !self.has_speech && self.utterance.len() > 2 * preroll {
            let drop = self.utterance.len() - preroll;
            self.retire_to_context(drop);
            self.utterance_offset += secs(drop);
            self.new_since_interim = 0;
        }
    }

    /// Move the first `n` utterance samples into the bounded left context,
    /// which stays the audio immediately before `utterance`.
    fn retire_to_context(&mut self, n: usize) {
        let n = n.min(self.utterance.len());
        self.context.extend(self.utterance.drain(..n));
        let keep = self.settings.left_context;
        if self.context.len() > keep {
            let excess = self.context.len() - keep;
            self.context.drain(..excess);
        }
    }

    /// Left context, the utterance and the release pad, plus the context
    /// length in seconds.
    fn padded(&self) -> (Vec<f32>, f64) {
        let pad = (TAIL_PAD_SECS * MODEL_SAMPLE_RATE as f64) as usize;
        let mut audio = Vec::with_capacity(self.context.len() + self.utterance.len() + pad);
        audio.extend_from_slice(&self.context);
        audio.extend_from_slice(&self.utterance);
        audio.resize(audio.len() + pad, 0.0);
        (audio, secs(self.context.len()))
    }

    /// Words of a context+utterance decode that belong to the utterance,
    /// timed from the utterance start. The leading words that re-decode the
    /// context (already committed) are dropped.
    fn utterance_words(&self, pieces: &[Piece], context_secs: f64) -> Vec<TimedWord> {
        let words = group_words(pieces, -context_secs);
        if context_secs <= 0.0 {
            return words;
        }
        let context_start = self.utterance_offset - context_secs;
        let context: Vec<&str> = self
            .committed
            .iter()
            .filter(|w| w.end_time.unwrap_or(w.start_time) > context_start)
            .map(|w| w.word.as_str())
            .collect();
        let k = context_split(&context, &words);
        words.into_iter().skip(k).collect()
    }

    fn committed_text(&self) -> String {
        self.committed
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn emit_words(&mut self, words: &[TimedWord], sink: &mut SessionSink) {
        for word in words {
            sink.handle_message(WebSocketMessage::Word {
                word: word.text.clone(),
                start_time: word.start,
                end_time: Some(word.end),
            });
            self.committed.push(WordTimestamp {
                word: word.text.clone(),
                start_time: word.start,
                end_time: Some(word.end),
            });
        }
    }

    /// Replace a shown tentative preview with the committed text.
    fn retire_interim(&mut self, sink: &mut SessionSink) {
        if let Some(shown) = self.last_interim.take() {
            let committed = self.committed_text();
            if shown != committed {
                sink.handle_message(WebSocketMessage::Interim { text: committed });
            }
        }
        self.new_since_interim = 0;
    }

    /// Decode the whole utterance and commit all of its words.
    fn commit(&mut self, sink: &mut SessionSink) -> Result<()> {
        self.endpoint_pending = false;
        // All accepted audio belongs to this utterance, including the last ~1 ms.
        self.resampler.flush(&mut self.utterance);
        if !self.utterance.is_empty() && self.has_speech {
            let (audio, context_secs) = self.padded();
            let pieces = self
                .decoder
                .decode(&audio)
                .context("parakeet-tdt utterance decode")?;
            let offset = self.utterance_offset;
            let words: Vec<TimedWord> = self
                .utterance_words(&pieces, context_secs)
                .into_iter()
                .map(|w| TimedWord {
                    start: (w.start + offset).max(offset),
                    end: w.end + offset,
                    text: w.text,
                })
                .collect();
            self.emit_words(&words, sink);
        }
        self.utterance_offset += secs(self.utterance.len());
        self.retire_to_context(self.utterance.len());
        self.has_speech = false;
        self.retire_interim(sink);
        Ok(())
    }

    /// Bound a long utterance: commit the words that end well before the
    /// buffer end and drop their audio; keep the rest undecided.
    fn split(&mut self, sink: &mut SessionSink) -> Result<()> {
        let (audio, context_secs) = self.padded();
        let pieces = self
            .decoder
            .decode(&audio)
            .context("parakeet-tdt split decode")?;
        let words = self.utterance_words(&pieces, context_secs);
        let keep_from = secs(self.utterance.len()) - SPLIT_KEEP_TAIL_SECS;
        let mut n = words.iter().take_while(|w| w.end <= keep_from).count();
        if n == words.len() {
            // The last word may continue past the buffer end.
            n = n.saturating_sub(1);
        }
        let cut = if words.is_empty() {
            keep_from
        } else if n == 0 {
            words[0].start - 0.04
        } else {
            // Half a 80 ms encoder frame before the next word's first token.
            (words[n].start - 0.04).max(words[n - 1].start + 0.08)
        };
        let cut_samples = (cut.max(0.0) * MODEL_SAMPLE_RATE as f64) as usize;
        if cut_samples < MODEL_SAMPLE_RATE {
            // No usable split point: decode it as one utterance instead.
            return self.commit(sink);
        }
        let offset = self.utterance_offset;
        let shifted: Vec<TimedWord> = words[..n]
            .iter()
            .map(|w| TimedWord {
                text: w.text.clone(),
                start: (w.start + offset).max(offset),
                end: w.end + offset,
            })
            .collect();
        self.emit_words(&shifted, sink);
        let cut_samples = cut_samples.min(self.utterance.len());
        self.retire_to_context(cut_samples);
        self.utterance_offset += secs(cut_samples);
        self.retire_interim(sink);
        Ok(())
    }

    fn interim_due(&self) -> bool {
        self.settings.interim_interval > 0
            && self.has_speech
            && self.new_since_interim >= self.settings.interim_interval
            && Instant::now() >= self.next_interim_at
    }

    fn interim(&mut self, sink: &mut SessionSink) {
        let started = Instant::now();
        let (audio, context_secs) = self.padded();
        match self.decoder.try_decode(&audio) {
            Ok(None) => {} // Every model instance is busy; retry on the next audio.
            Ok(Some(pieces)) => {
                let elapsed = started.elapsed();
                // At most a third of the wall time goes to interims.
                self.next_interim_at = Instant::now() + 2 * elapsed;
                self.new_since_interim = 0;
                let tentative = self
                    .utterance_words(&pieces, context_secs)
                    .into_iter()
                    .map(|w| w.text)
                    .collect::<Vec<_>>()
                    .join(" ");
                let committed = self.committed_text();
                let text = match (committed.is_empty(), tentative.is_empty()) {
                    (true, _) => tentative,
                    (false, true) => committed,
                    (false, false) => format!("{committed} {tentative}"),
                };
                if self.last_interim.as_deref() != Some(text.as_str()) {
                    sink.handle_message(WebSocketMessage::Interim { text: text.clone() });
                    self.last_interim = Some(text);
                }
            }
            Err(err) => {
                // Interims are advisory; the next final reports a real failure.
                eprintln!("[parakeet-tdt] interim decode failed: {err:#}");
                self.new_since_interim = 0;
                self.next_interim_at = Instant::now() + Duration::from_secs(1);
            }
        }
    }
}

fn run_session(
    decoder: &dyn UtteranceDecoder,
    rx: Receiver<Command>,
    sink: &mut SessionSink,
    _permit: OwnedSemaphorePermit,
    settings: WorkerSettings,
) -> Result<()> {
    let mut session = Session::new(decoder, settings);
    loop {
        // Disconnection is legacy shutdown, never an acknowledged drain.
        let command = rx.recv().unwrap_or(Command::Stop);
        // The client left or this session's output was dropped: release the
        // permit instead of decoding a backlog nobody receives. Each command
        // runs at most one decode, so cancellation waits for one at most.
        if sink.is_cancelled() {
            return Ok(());
        }
        match command {
            Command::Audio(chunk) => {
                session.push_audio(&chunk);
                if session.endpoint_pending {
                    session.commit(sink)?;
                } else if session.utterance.len() >= session.settings.max_utterance {
                    session.split(sink)?;
                } else if session.interim_due() && rx.len() < INTERIM_BACKLOG_SKIP {
                    session.interim(sink);
                }
            }
            Command::UtteranceEnd => {
                session.commit(sink)?;
                sink.handle_message(WebSocketMessage::Speech {
                    active: false,
                    timestamp: current_timestamp(),
                });
            }
            terminal @ (Command::Stop | Command::Drain(_)) => {
                session.commit(sink)?;
                sink.handle_message(WebSocketMessage::Final {
                    text: session.committed_text(),
                    words: std::mem::take(&mut session.committed),
                });
                if let Command::Drain(request_id) = terminal {
                    sink.handle_message(WebSocketMessage::Drained { request_id });
                }
                return Ok(());
            }
        }
    }
}

#[cfg(all(test, feature = "transcribe-cpp"))]
#[path = "preview_replay.rs"]
mod preview_replay;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Deterministic stand-in for the model: every run of constant nonzero
    /// amplitude `v` lasting >= 50 ms becomes the word `a{round(100 v)}`.
    #[derive(Default)]
    struct FakeDecoder {
        decodes: AtomicUsize,
        interims: AtomicUsize,
        busy: AtomicBool,
        fail: AtomicBool,
        lengths: Mutex<Vec<usize>>,
    }

    impl FakeDecoder {
        fn words(&self, audio: &[f32]) -> Result<Vec<Piece>> {
            if self.fail.load(Ordering::SeqCst) {
                bail!("injected decode failure");
            }
            self.lengths.lock().unwrap().push(audio.len());
            let mut pieces = Vec::new();
            let mut run_start = 0;
            for i in 1..=audio.len() {
                let level = |s: f32| (s * 100.0).round() as i32;
                if i == audio.len() || level(audio[i]) != level(audio[run_start]) {
                    let value = level(audio[run_start]);
                    if value != 0 && i - run_start >= 800 {
                        pieces.push(Piece {
                            text: format!(" a{value}"),
                            start: secs(run_start),
                            end: secs(i),
                        });
                    }
                    run_start = i;
                }
            }
            Ok(pieces)
        }
    }

    impl UtteranceDecoder for FakeDecoder {
        fn decode(&self, audio: &[f32]) -> Result<Vec<Piece>> {
            self.decodes.fetch_add(1, Ordering::SeqCst);
            self.words(audio)
        }
        fn try_decode(&self, audio: &[f32]) -> Result<Option<Vec<Piece>>> {
            if self.busy.load(Ordering::SeqCst) {
                return Ok(None);
            }
            self.interims.fetch_add(1, Ordering::SeqCst);
            self.words(audio).map(Some)
        }
    }

    fn settings(interim_ms: u64, max_secs: f64, endpoint_ms: u64) -> WorkerSettings {
        WorkerSettings::from_config(&ParakeetTdtEngineConfig {
            interim_interval_ms: interim_ms,
            max_utterance_secs: max_secs,
            endpoint_silence_ms: endpoint_ms,
            ..Default::default()
        })
    }

    /// 80 ms frames of constant amplitude.
    fn frames(value: f32, secs: f64) -> Vec<Command> {
        let n = (secs / 0.08).round() as usize;
        (0..n).map(|_| Command::Audio(vec![value; 1920])).collect()
    }

    fn collect(
        rx: &mut tokio::sync::mpsc::UnboundedReceiver<tokio_tungstenite::tungstenite::Message>,
    ) -> (Vec<serde_json::Value>, usize) {
        let mut messages = Vec::new();
        let mut closes = 0;
        while let Ok(message) = rx.try_recv() {
            match message {
                tokio_tungstenite::tungstenite::Message::Text(text) => {
                    messages.push(serde_json::from_str(&text).unwrap())
                }
                tokio_tungstenite::tungstenite::Message::Close(_) => closes += 1,
                other => panic!("unexpected worker output {other:?}"),
            }
        }
        (messages, closes)
    }

    /// Run the production worker over a pre-filled FIFO (always behind, so no
    /// interims) and check that the permit is released.
    fn run_prefilled(
        decoder: &FakeDecoder,
        commands: Vec<Command>,
        settings: WorkerSettings,
    ) -> (Result<()>, Vec<serde_json::Value>) {
        let (tx, rx) = bounded(4096);
        for command in commands {
            tx.send(command).unwrap();
        }
        drop(tx);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let result = run_session(decoder, rx, &mut sink, permit, settings);
        sink.close();
        assert_eq!(semaphore.available_permits(), 1, "permit must be released");
        let (messages, closes) = collect(&mut msg_rx);
        assert_eq!(closes, 1);
        (result, messages)
    }

    fn words_of(messages: &[serde_json::Value]) -> Vec<String> {
        messages
            .iter()
            .filter(|m| m["type"] == "word")
            .map(|m| m["word"].as_str().unwrap().to_string())
            .collect()
    }

    fn assert_cumulative_final(messages: &[serde_json::Value]) {
        let final_msg = messages.iter().find(|m| m["type"] == "final").unwrap();
        assert_eq!(final_msg["text"], words_of(messages).join(" "));
    }

    #[test]
    fn boundary_commits_utterance_words_then_speech_event() {
        let decoder = FakeDecoder::default();
        let mut commands = frames(0.1, 0.8);
        commands.extend(frames(0.0, 0.32));
        commands.push(Command::UtteranceEnd);
        commands.extend(frames(0.2, 0.8));
        commands.push(Command::Drain(7));
        let (result, messages) = run_prefilled(&decoder, commands, settings(0, 20.0, 0));
        result.unwrap();
        let types: Vec<&str> = messages
            .iter()
            .map(|m| m["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["word", "speech", "word", "final", "drained"]);
        assert_eq!(words_of(&messages), ["a10", "a20"]);
        assert_eq!(messages[1]["active"], false);
        // Second utterance's word is placed on the session clock.
        let second_start = messages[2]["start_time"].as_f64().unwrap();
        assert!((second_start - 1.12).abs() < 0.01, "{second_start}");
        assert_eq!(messages[4]["request_id"], 7);
        assert_cumulative_final(&messages);
        assert_eq!(decoder.decodes.load(Ordering::SeqCst), 2);
        assert_eq!(decoder.interims.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn left_context_precedes_each_decode_and_is_never_reemitted() {
        let run = |context_secs: f64| {
            let decoder = FakeDecoder::default();
            let mut commands = frames(0.1, 0.8);
            commands.extend(frames(0.0, 0.32));
            commands.push(Command::UtteranceEnd);
            commands.extend(frames(0.2, 0.8));
            commands.extend(frames(0.0, 0.32));
            commands.push(Command::UtteranceEnd);
            commands.extend(frames(0.3, 0.8));
            commands.push(Command::Drain(4));
            let settings = WorkerSettings::from_config(&ParakeetTdtEngineConfig {
                interim_interval_ms: 0,
                endpoint_silence_ms: 0,
                left_context_secs: context_secs,
                ..Default::default()
            });
            let (result, messages) = run_prefilled(&decoder, commands, settings);
            result.unwrap();
            let lengths = decoder.lengths.lock().unwrap().clone();
            (words_of(&messages), lengths, messages)
        };
        let (words, lengths, messages) = run(1.5);
        // The context word a10 / a20 is heard again but never re-emitted.
        assert_eq!(words, ["a10", "a20", "a30"]);
        assert_cumulative_final(&messages);
        // 1.12 s utterances + 0.5 s pad; then the same plus 1.12 s, then
        // plus the 1.5 s cap of context.
        let utt = (1.12 * 16000.0) as usize;
        assert_eq!(lengths.len(), 3);
        assert!(lengths[0].abs_diff(utt + 8000) <= 2, "{lengths:?}");
        assert!(lengths[1].abs_diff(2 * utt + 8000) <= 2, "{lengths:?}");
        let last = (0.8 * 16000.0) as usize + 24_000 + 8000;
        assert!(lengths[2].abs_diff(last) <= 2, "{lengths:?}");
        // Session times are unchanged by the context.
        let starts: Vec<f64> = messages
            .iter()
            .filter(|m| m["type"] == "word")
            .map(|m| m["start_time"].as_f64().unwrap())
            .collect();
        assert!(
            (starts[1] - 1.12).abs() < 0.01 && (starts[2] - 2.24).abs() < 0.01,
            "{starts:?}"
        );
        // Without context every decode covers only its own utterance.
        let (words, lengths, _) = run(0.0);
        assert_eq!(words, ["a10", "a20", "a30"]);
        assert!(lengths[1].abs_diff(utt + 8000) <= 2, "{lengths:?}");
    }

    #[test]
    fn context_split_aligns_by_text_and_uses_time_only_as_tie_break() {
        let w = |text: &str, start: f64| TimedWord {
            text: text.into(),
            start,
            end: start + 0.2,
        };
        // Exact re-decode, punctuation and case differ, early token times.
        let words = [
            w("das", -2.0),
            w("Schwimmen", -1.6),
            w("ist", -1.0),
            w("hier", -0.7),
            w("sicher.", -0.15),
        ];
        assert_eq!(
            context_split(&["Das", "Schwimmen", "ist", "hier."], &words),
            4
        );
        // The model revises a context word: still dropped, nothing re-emitted.
        let words = [w("das", -1.6), w("Schwimmern", -1.2), w("sicher", 0.1)];
        assert_eq!(context_split(&["Das", "Schwimmen"], &words), 2);
        // A merged compound counts as one edit, the split stays right.
        let words = [w("inbegriffen", -0.9), w("und", 0.2)];
        assert_eq!(context_split(&["in", "begriffen"], &words), 1);
        // Context of silence: an early first token is kept...
        assert_eq!(context_split(&[], &[w("Er", -0.16), w("griff", 0.2)]), 0);
        // ...unless the model put it deep inside the context.
        assert_eq!(context_split(&[], &[w("äh", -2.0), w("Er", 0.0)]), 1);
        // Nothing heard in the context window: all words are new.
        assert_eq!(context_split(&["hier."], &[w("sicher", 0.1)]), 0);
        // Repeated words are resolved by time.
        let words = [w("ja", -0.8), w("ja", 0.3)];
        assert_eq!(context_split(&["ja"], &words), 1);
    }

    #[test]
    fn early_token_times_in_the_context_do_not_drop_or_repeat_words() {
        // Decoder that reports every word 0.3 s early, like TDT on real audio.
        struct EarlyDecoder(FakeDecoder);
        impl UtteranceDecoder for EarlyDecoder {
            fn decode(&self, audio: &[f32]) -> Result<Vec<Piece>> {
                let mut pieces = self.0.decode(audio)?;
                for p in &mut pieces {
                    p.start = (p.start - 0.3).max(0.0);
                }
                Ok(pieces)
            }
            fn try_decode(&self, audio: &[f32]) -> Result<Option<Vec<Piece>>> {
                self.decode(audio).map(Some)
            }
        }
        let decoder = EarlyDecoder(FakeDecoder::default());
        let mut commands = frames(0.0, 0.4);
        commands.extend(frames(0.1, 0.8));
        commands.extend(frames(0.0, 0.32));
        commands.push(Command::UtteranceEnd);
        commands.extend(frames(0.2, 0.8));
        commands.extend(frames(0.0, 0.32));
        commands.push(Command::UtteranceEnd);
        commands.extend(frames(0.3, 0.8));
        commands.push(Command::Drain(5));
        let (tx, rx) = bounded(4096);
        for command in commands {
            tx.send(command).unwrap();
        }
        drop(tx);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        run_session(&decoder, rx, &mut sink, permit, settings(0, 20.0, 0)).unwrap();
        let (messages, _) = collect(&mut msg_rx);
        assert_eq!(words_of(&messages), ["a10", "a20", "a30"]);
        assert_cumulative_final(&messages);
    }

    #[test]
    fn drain_is_a_fifo_barrier_and_flushes_the_accepted_tail() {
        let decoder = FakeDecoder::default();
        let mut commands = frames(0.3, 0.4);
        // A short tail below one resampler window must still be decoded.
        commands.push(Command::Audio(vec![0.3; 100]));
        commands.push(Command::Drain(42));
        // Never processed: the drain is terminal.
        commands.extend(frames(0.7, 1.0));
        commands.push(Command::Drain(99));
        let (result, messages) = run_prefilled(&decoder, commands, settings(0, 20.0, 0));
        result.unwrap();
        assert_eq!(words_of(&messages), ["a30"]);
        let n = messages.len();
        assert_eq!(messages[n - 2]["type"], "final");
        assert_eq!(
            messages[n - 1],
            serde_json::json!({"type":"drained","request_id":42})
        );
        assert_cumulative_final(&messages);
        // 0.4 s + 100 samples at 24 kHz, fully resampled (+ 0.5 s pad).
        let expected = (0.4 * 16000.0) as usize + 67 + 8000;
        let len = decoder.lengths.lock().unwrap()[0];
        assert!(len.abs_diff(expected) <= 1, "{len} vs {expected}");
    }

    #[test]
    fn legacy_stop_and_disconnect_emit_final_without_ack() {
        for terminal in [Some(Command::Stop), None] {
            let decoder = FakeDecoder::default();
            let mut commands = frames(0.1, 0.4);
            commands.extend(terminal);
            let (result, messages) = run_prefilled(&decoder, commands, settings(0, 20.0, 0));
            result.unwrap();
            assert_eq!(messages.last().unwrap()["type"], "final");
            assert_eq!(messages.last().unwrap()["text"], "a10");
            assert!(!messages.iter().any(|m| m["type"] == "drained"));
        }
    }

    #[test]
    fn cancelled_session_skips_backlog_and_releases_permit() {
        let decoder = FakeDecoder::default();
        let (tx, rx) = bounded(4096);
        for command in frames(0.1, 4.0) {
            tx.send(command).unwrap();
        }
        tx.send(Command::UtteranceEnd).unwrap();
        tx.send(Command::Drain(8)).unwrap();
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        sink.cancel_all();
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        run_session(&decoder, rx, &mut sink, permit, settings(250, 20.0, 600)).unwrap();
        assert_eq!(semaphore.available_permits(), 1);
        assert_eq!(decoder.decodes.load(Ordering::SeqCst), 0);
        assert_eq!(decoder.interims.load(Ordering::SeqCst), 0);
        let (messages, _) = collect(&mut msg_rx);
        assert!(messages.is_empty(), "{messages:?}");
        // The queued backlog stays undecoded.
        assert!(tx.len() > 40);
    }

    #[test]
    fn decoder_failure_never_acks_and_releases_permit() {
        let decoder = FakeDecoder::default();
        decoder.fail.store(true, Ordering::SeqCst);
        let mut commands = frames(0.1, 0.4);
        commands.push(Command::Drain(5));
        let (result, messages) = run_prefilled(&decoder, commands, settings(0, 20.0, 0));
        assert!(result.is_err());
        assert!(
            !messages
                .iter()
                .any(|m| m["type"] == "drained" || m["type"] == "final")
        );
    }

    #[test]
    fn silence_only_session_never_decodes() {
        let decoder = FakeDecoder::default();
        let mut commands = frames(0.0, 3.0);
        commands.push(Command::UtteranceEnd);
        commands.extend(frames(0.0, 1.0));
        commands.push(Command::Drain(1));
        let (result, messages) = run_prefilled(&decoder, commands, settings(250, 20.0, 600));
        result.unwrap();
        assert_eq!(decoder.decodes.load(Ordering::SeqCst), 0);
        assert_eq!(decoder.interims.load(Ordering::SeqCst), 0);
        assert_eq!(
            messages.iter().find(|m| m["type"] == "final").unwrap()["text"],
            ""
        );
    }

    #[test]
    fn engine_endpoint_commits_without_server_boundaries() {
        let decoder = FakeDecoder::default();
        let mut commands = frames(0.1, 0.8);
        commands.extend(frames(0.0, 0.8)); // > 600 ms hangover
        commands.extend(frames(0.2, 0.8));
        commands.push(Command::Drain(3));
        let (result, messages) = run_prefilled(&decoder, commands, settings(0, 20.0, 600));
        result.unwrap();
        let types: Vec<&str> = messages
            .iter()
            .map(|m| m["type"].as_str().unwrap())
            .collect();
        // The engine endpoint commits words but leaves Speech events to the server VAD.
        assert_eq!(types, ["word", "word", "final", "drained"]);
        assert_eq!(decoder.decodes.load(Ordering::SeqCst), 2);
        assert_cumulative_final(&messages);
    }

    #[test]
    fn long_utterance_is_split_without_losing_or_repeating_words() {
        let decoder = FakeDecoder::default();
        let mut commands = Vec::new();
        // 12 words of 0.8 s each, no pause: 9.6 s against a 5 s bound.
        for i in 1..=12 {
            commands.extend(frames(i as f32 / 100.0, 0.8));
        }
        commands.push(Command::Drain(9));
        let (result, messages) = run_prefilled(&decoder, commands, settings(0, 5.0, 0));
        result.unwrap();
        let expected: Vec<String> = (1..=12).map(|i| format!("a{i}")).collect();
        assert_eq!(words_of(&messages), expected);
        assert_cumulative_final(&messages);
        let first_final = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert!(first_final > 2);
        // Words were committed before the drain, and every decode stayed bounded.
        assert!(decoder.decodes.load(Ordering::SeqCst) >= 3);
        let max_len = *decoder.lengths.lock().unwrap().iter().max().unwrap();
        // Bound + 4 s left context + 0.5 s pad + one frame.
        assert!(max_len <= 9 * 16000 + 8000 + 1920, "{max_len}");
        // Word times stay monotonic on the session clock.
        let starts: Vec<f64> = messages
            .iter()
            .filter(|m| m["type"] == "word")
            .map(|m| m["start_time"].as_f64().unwrap())
            .collect();
        assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
        assert!((starts[11] - 8.8).abs() < 0.02, "{starts:?}");
    }

    /// Feed commands one at a time, waiting until the worker has taken each,
    /// like a real-time client that the worker keeps up with.
    fn run_live(
        decoder: Arc<FakeDecoder>,
        commands: Vec<Command>,
        settings: WorkerSettings,
    ) -> Vec<serde_json::Value> {
        let (tx, rx) = bounded(QUEUE_DEPTH);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let worker = std::thread::spawn({
            let decoder = decoder.clone();
            move || {
                let mut sink = SessionSink::new(msg_tx);
                let result = run_session(decoder.as_ref(), rx, &mut sink, permit, settings);
                sink.close();
                result
            }
        });
        for command in commands {
            tx.send(command).unwrap();
            // Sleep rather than spin: a spinning feeder starves the worker on
            // a loaded host and makes interim timing flaky.
            while !tx.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        drop(tx);
        worker.join().unwrap().unwrap();
        assert_eq!(semaphore.available_permits(), 1);
        collect(&mut msg_rx).0
    }

    #[test]
    fn interims_are_revisable_bounded_and_never_words() {
        let decoder = Arc::new(FakeDecoder::default());
        let mut commands = frames(0.1, 0.8);
        commands.extend(frames(0.2, 0.8));
        commands.push(Command::UtteranceEnd);
        commands.extend(frames(0.3, 0.8));
        commands.push(Command::Drain(11));
        let messages = run_live(decoder.clone(), commands, settings(250, 20.0, 0));
        let interims: Vec<&str> = messages
            .iter()
            .filter(|m| m["type"] == "interim")
            .map(|m| m["text"].as_str().unwrap())
            .collect();
        // 2.4 s of speech at a 250 ms interval: bounded by audio, deduplicated.
        let runs = decoder.interims.load(Ordering::SeqCst);
        assert!((3..=10).contains(&runs), "{runs} interim decodes");
        assert!(interims.contains(&"a10"), "{interims:?}");
        assert!(interims.contains(&"a10 a20"), "{interims:?}");
        // Second utterance previews on top of the committed words.
        assert!(interims.iter().any(|t| *t == "a10 a20 a30"), "{interims:?}");
        assert!(interims.windows(2).all(|w| w[0] != w[1]));
        // The first word arrives only at the boundary, after the previews.
        let first_word = messages.iter().position(|m| m["type"] == "word").unwrap();
        let first_interim = messages
            .iter()
            .position(|m| m["type"] == "interim")
            .unwrap();
        assert!(first_interim < first_word);
        assert_eq!(words_of(&messages), ["a10", "a20", "a30"]);
        assert_cumulative_final(&messages);
        let n = messages.len();
        assert_eq!(messages[n - 1]["type"], "drained");
        assert_eq!(messages[n - 2]["type"], "final");
    }

    #[test]
    fn interims_yield_to_busy_models_and_backlog() {
        // Busy shared model: no interim runs, finals still decode.
        let decoder = Arc::new(FakeDecoder::default());
        decoder.busy.store(true, Ordering::SeqCst);
        let mut commands = frames(0.1, 1.6);
        commands.push(Command::Drain(2));
        let messages = run_live(decoder.clone(), commands, settings(250, 20.0, 0));
        assert_eq!(decoder.interims.load(Ordering::SeqCst), 0);
        assert!(!messages.iter().any(|m| m["type"] == "interim"));
        assert_eq!(words_of(&messages), ["a10"]);
        // A worker behind real time skips interims: of the 6 due over 1.6 s at
        // 250 ms, only one can run, once the backlog has shrunk to the drain.
        let decoder = FakeDecoder::default();
        let mut commands = frames(0.1, 1.6);
        commands.push(Command::Drain(2));
        let (result, _) = run_prefilled(&decoder, commands, settings(250, 20.0, 0));
        result.unwrap();
        assert!(decoder.interims.load(Ordering::SeqCst) <= 1);
        assert_eq!(decoder.decodes.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn session_handle_queues_in_order_and_offers_no_language() {
        let (tx, rx) = bounded(4);
        let handle = ParakeetTdtSessionHandle { tx };
        assert!(handle.supports_ordered_drain());
        assert!(!handle.supports_language());
        assert!(handle.languages().is_empty());
        assert!(handle.initial_language().is_none());
        assert!(handle.set_language("de".into()).is_err());
        assert!(handle.request_drain(0).is_err());
        assert!(rx.is_empty());
        handle.send_audio(vec![0.1]).unwrap();
        assert!(!handle.send_speech_boundary(true).unwrap());
        assert!(handle.send_speech_boundary(false).unwrap());
        handle.request_drain(42).unwrap();
        drop(handle);
        assert!(matches!(rx.recv().unwrap(), Command::Audio(_)));
        assert!(matches!(rx.recv().unwrap(), Command::UtteranceEnd));
        assert!(matches!(rx.recv().unwrap(), Command::Drain(42)));
        assert!(rx.recv().is_err());
    }

    struct FakeEngine {
        decoder: Arc<FakeDecoder>,
        semaphore: Arc<Semaphore>,
        settings: WorkerSettings,
    }

    impl Engine for FakeEngine {
        fn kind(&self) -> EngineKind {
            EngineKind::ParakeetTdt
        }
        fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
            spawn_session(
                &self.semaphore,
                self.decoder.clone(),
                self.settings.clone(),
                sink,
            )
        }
    }

    #[test]
    fn admission_is_bounded_and_permits_return_when_handles_drop() {
        let engine = FakeEngine {
            decoder: Arc::new(FakeDecoder::default()),
            semaphore: Arc::new(Semaphore::new(2)),
            settings: settings(250, 20.0, 600),
        };
        // Live receivers: a closed writer would mark the sessions cancelled.
        let receivers = std::cell::RefCell::new(Vec::new());
        let sink = || {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            receivers.borrow_mut().push(rx);
            SessionSink::new(tx)
        };
        let a = engine.allocate(sink()).unwrap().unwrap();
        let b = engine.allocate(sink()).unwrap().unwrap();
        assert!(engine.allocate(sink()).unwrap().is_none(), "max sessions");
        for _ in 0..50 {
            a.send_audio(vec![0.1; 1920]).unwrap();
            b.send_audio(vec![0.1; 1920]).unwrap();
        }
        // Disconnect paths: one legacy stop, one bare drop.
        a.request_stop();
        drop(a);
        drop(b);
        let deadline = Instant::now() + Duration::from_secs(2);
        while engine.semaphore.available_permits() < 2 {
            assert!(Instant::now() < deadline, "permits not released");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(engine.allocate(sink()).unwrap().is_some());
    }

    #[tokio::test]
    async fn websocket_drain_through_run_connection_with_fake_decoder() {
        use futures::{SinkExt, StreamExt};
        use tokio_tungstenite::{connect_async, tungstenite::Message};

        let decoder = Arc::new(FakeDecoder::default());
        let semaphore = Arc::new(Semaphore::new(1));
        let mut manager = super::super::engine::EngineManager::new();
        manager.register(Arc::new(FakeEngine {
            decoder: decoder.clone(),
            semaphore: semaphore.clone(),
            settings: settings(0, 20.0, 600),
        }));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let registry = super::super::listener::StreamRegistry::new();
        let reg = registry.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = tcp.accept().await.unwrap();
            super::super::run_connection(
                stream,
                manager,
                Some(reg),
                None,
                EngineKind::ParakeetTdt,
                crate::TranscriptionOptions::default(),
                Duration::from_secs(2),
            )
            .await
        });
        let (mut client, _) = connect_async(format!("ws://{addr}")).await.unwrap();
        // Speech, a pause long enough for the server boundary VAD, more speech.
        for (value, n) in [(0.1f32, 10), (0.0, 6), (0.2, 10)] {
            for _ in 0..n {
                let pcm: Vec<u8> = vec![value; 1920]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                client.send(Message::binary(pcm)).await.unwrap();
            }
        }
        client
            .send(Message::text(r#"{"type":"drain","request_id":42}"#))
            .await
            .unwrap();
        let mut messages: Vec<serde_json::Value> = Vec::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(3), client.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            {
                Message::Text(text) => messages.push(serde_json::from_str(&text).unwrap()),
                Message::Close(_) => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(messages[0]["engine"], "parakeet-tdt");
        // No language list and no initial language: v3 detects it itself.
        assert_eq!(
            messages[1],
            serde_json::json!({
                "type":"capabilities",
                "features":["dictation-drain/1", "utterance-end/1"],
                // This fake engine states no model, so the id is the label.
                "engines":[{"id":"parakeet-tdt","label":"parakeet-tdt"}]
            })
        );
        assert_eq!(words_of(&messages), ["a10", "a20"]);
        let first_word = messages.iter().position(|m| m["type"] == "word").unwrap();
        let speech_end = messages
            .iter()
            .position(|m| m["type"] == "speech" && m["active"] == false)
            .unwrap();
        assert!(first_word < speech_end, "words precede the boundary event");
        let final_idx = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(messages[final_idx]["text"], "a10 a20");
        assert_eq!(
            messages[final_idx + 1],
            serde_json::json!({"type":"drained","request_id":42})
        );
        assert_eq!(messages.len(), final_idx + 2);
        tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        assert_eq!(semaphore.available_permits(), 1);
    }

    #[test]
    fn group_words_keeps_model_spelling_punctuation_and_repeats() {
        let piece = |text: &str, start: f64, end: f64| Piece {
            text: text.into(),
            start,
            end,
        };
        let pieces = [
            piece(" Hal", 0.0, 0.2),
            piece("lo", 0.2, 0.4),
            piece(",", 0.4, 0.5),
            piece(" das", 0.6, 0.8),
            piece(" das", 0.9, 1.1),
            piece(" 19", 1.2, 1.3),
            piece("90", 1.3, 1.5),
            piece(".", 1.5, 1.51),
        ];
        let words = group_words(&pieces, 10.0);
        let text: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(text, ["Hallo,", "das", "das", "1990."]);
        assert_eq!(words[0].start, 10.0);
        assert!((words[0].end - 10.5).abs() < 1e-9);
        assert!((words[3].start - 11.2).abs() < 1e-9);
        // A first piece without a leading space still starts a word.
        assert_eq!(group_words(&[piece("Ja", 0.0, 0.1)], 0.0)[0].text, "Ja");
    }

    #[test]
    fn worker_settings_bound_split_and_disable_interims() {
        let s = settings(0, 1.0, 0);
        assert_eq!(s.interim_interval, 0);
        assert_eq!(
            s.max_utterance,
            5 * 16_000,
            "split bound exceeds the kept tail"
        );
        let s = settings(1000, 20.0, 600);
        assert_eq!(s.left_context, 4 * 16_000);
        assert_eq!(s.interim_interval, 16_000);
        assert_eq!(s.max_utterance, 20 * 16_000);
    }

    #[test]
    fn local_model_dir_reports_missing_files() {
        let dir = std::env::temp_dir().join(format!("ears-tdt-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("encoder-model.onnx"), b"").unwrap();
        let err = validate_local_model(&dir).unwrap_err().to_string();
        assert!(err.contains("decoder_joint-model.onnx"), "{err}");
        assert!(err.contains("vocab.txt"), "{err}");
        assert!(err.contains("encoder-model.onnx.data"), "{err}");
        for name in [
            "encoder-model.onnx.data",
            "decoder_joint-model.onnx",
            "vocab.txt",
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        validate_local_model(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(validate_local_model(&dir).is_err());
    }
}
