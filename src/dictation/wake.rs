//! Wake-phrase triggers for dictation.
//!
//! eaRS stays the only microphone owner. While dictation is paused, the captured audio
//! (24 kHz) is resampled to 16 kHz and given to a detector. A `waqy listen` command runs
//! in-process through the waqy library when this build has the `wake-native` feature, so
//! app bundles need no `waqy` on PATH. Any other command, or `backend = "process"`, is
//! spawned and spoken to in `wake-stream/1` (waqy `src/protocol.rs`): binary PCM frames on
//! stdin, JSON-line detections on stdout. eaRS learns the phrases from the `ready` line and
//! maps them to actions.
//!
//! A detection is evidence that a phrase was probably spoken. The only actions it can
//! take here are what the hotkeys can already do: start capture (toggle) or discard the
//! pending words and pause (Escape).

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

pub const PROTOCOL: &str = "wake-stream/1";
const CAPTURE_RATE: usize = 24_000;
const DETECTOR_RATE: usize = 16_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeAction {
    /// Same as pressing the toggle hotkey while paused.
    StartDictation,
    /// Same as Escape while capturing: discard the pending words and pause, so the stop
    /// phrase itself is never typed. Binding one makes the detector also listen during
    /// dictation; bind it only to a phrase that is hard to say by accident ("Jupp stop").
    StopDictation,
    /// Recognised but deliberately unused (e.g. logged for evaluation).
    Ignore,
}

/// How `[dictation.wake].command` runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeBackend {
    /// A `waqy listen` command with options the library honors runs in-process (feature
    /// `wake-native`); anything else is spawned.
    #[default]
    Auto,
    /// Always spawn `command` as a process (developer override).
    Process,
}

/// The settings of a `waqy listen` command, when the in-process detector can honor all of them.
#[derive(Debug, Clone, PartialEq)]
pub struct WaqyListen {
    pub manifest: std::path::PathBuf,
    pub threshold: Option<f32>,
    pub report_above: Option<f32>,
    pub threads: usize,
    pub silence_gate_dbfs: Option<f32>,
    pub dither: Option<f32>,
}

/// Parse `waqy listen --manifest DIR [options]`. Returns `None` for any other program,
/// subcommand or an option the library path does not reproduce (e.g. `--scores`, another
/// backend), so such commands keep running as a process.
pub fn waqy_listen(command: &[String]) -> Option<WaqyListen> {
    let (program, rest) = command.split_first()?;
    let name = std::path::Path::new(program).file_stem()?.to_str()?;
    if name != "waqy" || rest.first().map(String::as_str) != Some("listen") {
        return None;
    }
    let mut spec = WaqyListen {
        manifest: std::path::PathBuf::new(),
        threshold: None,
        report_above: None,
        threads: 1,
        silence_gate_dbfs: None,
        dither: None,
    };
    let mut args = rest[1..].iter();
    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value.to_string())),
            _ => (arg.as_str(), None),
        };
        let mut value = || inline.clone().or_else(|| args.next().cloned());
        match flag {
            "--manifest" => spec.manifest = value()?.into(),
            "--threshold" => spec.threshold = Some(value()?.parse().ok()?),
            "--report-above" => spec.report_above = Some(value()?.parse().ok()?),
            "--threads" => spec.threads = value()?.parse().ok()?,
            "--silence-gate-dbfs" => spec.silence_gate_dbfs = Some(value()?.parse().ok()?),
            "--dither" => spec.dither = Some(value()?.parse().ok()?),
            "--backend" if value()? == "native" => {}
            _ => return None,
        }
    }
    (!spec.manifest.as_os_str().is_empty()).then_some(spec)
}

/// `[dictation.wake]`. Off by default; nothing runs unless `enabled` and `command` are set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WakeConfig {
    pub enabled: bool,
    /// Detector process and arguments, e.g.
    /// `["waqy", "listen", "--manifest", "/path/to/release"]`.
    pub command: Vec<String>,
    /// Phrase reported by the detector -> action. Phrases not listed are ignored.
    pub actions: HashMap<String, WakeAction>,
    /// Optional extra floor on top of the detector's own threshold.
    pub min_score: Option<f32>,
    /// eaRS wake sensitivity. Detections below it are ignored; near misses at
    /// or above it act like detections (they are reported down to the
    /// detector's `--report-above`). `None` keeps the detector's own threshold.
    pub threshold: Option<f32>,
    /// Audio before the detection sent to the server after a wake, so the first words
    /// after the phrase are not lost. The phrase itself is then stripped (`strip_words`).
    pub preroll_ms: u32,
    /// Leading words dropped once after a wake (the wake phrase as the ASR spells it).
    pub strip_words: Vec<String>,
    /// Whole utterances that pause capture without typing (e.g. "oqto stopp"). Works
    /// with or without a detector; matched after punctuation is removed.
    pub stop_phrases: Vec<String>,
    /// Optional Layer 2 speaker check after a wake: is this the enrolled owner?
    /// Annotation-first (`mode = "annotate"`); see `wake_speaker`.
    pub speaker: super::wake_speaker::SpeakerConfig,
    /// Write every detection and near miss (no audio) to a local JSONL log.
    pub log: bool,
    /// Log path; empty = $XDG_STATE_HOME/ears/wake-log.jsonl.
    pub log_path: String,
    /// Published head catalog for `ears wake catalog/install`; empty = the waqy HF repo.
    pub catalog: String,
    /// `auto` runs a `waqy listen` command in-process when possible; `process` always spawns.
    pub backend: WakeBackend,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            command: Vec::new(),
            actions: HashMap::new(),
            min_score: None,
            threshold: None,
            preroll_ms: 1500,
            strip_words: [
                "hey", "hi", "he", "hej", "ey", "oqto", "okto", "octo", "otto", "ok", "to", "okay",
            ]
            .map(String::from)
            .to_vec(),
            stop_phrases: Vec::new(),
            speaker: super::wake_speaker::SpeakerConfig::default(),
            log: true,
            log_path: String::new(),
            catalog: String::new(),
            backend: WakeBackend::Auto,
        }
    }
}

impl WakeConfig {
    pub fn active(&self) -> bool {
        self.enabled && !self.command.is_empty()
    }

    /// Whether any phrase stops dictation, so the detector must also hear capture audio.
    pub fn listens_while_capturing(&self) -> bool {
        self.actions
            .values()
            .any(|a| *a == WakeAction::StopDictation)
    }

    /// What a detection does, given whether capture is running. Pure, so every case is
    /// testable; the event thread only executes the step.
    pub fn route(&self, phrase: &str, score: f32, capturing: bool) -> WakeStep {
        match (self.decide(phrase, score), capturing) {
            (Some(WakeAction::StartDictation), false) => WakeStep::Start,
            (Some(WakeAction::StopDictation), true) => WakeStep::Stop,
            (Some(WakeAction::StartDictation), true) => WakeStep::Outcome("already_capturing"),
            (Some(WakeAction::StopDictation), false) => WakeStep::Outcome("not_capturing"),
            (Some(WakeAction::Ignore), _) => WakeStep::Outcome("ignored"),
            (None, _) => WakeStep::Outcome(match self.actions.get(phrase) {
                Some(WakeAction::Ignore) => "ignored",
                Some(_) => "below_min_score",
                None => "unmapped",
            }),
        }
    }

    /// The action for a detection, if any.
    pub fn decide(&self, phrase: &str, score: f32) -> Option<WakeAction> {
        if self.min_score.is_some_and(|floor| score < floor) {
            return None;
        }
        self.actions
            .get(phrase)
            .copied()
            .filter(|a| *a != WakeAction::Ignore)
    }
}

/// Lowest score the detector reports (its `--report-above`), if configured:
/// the floor below which a sensitivity setting cannot reach.
pub fn report_floor(command: &[String]) -> Option<f32> {
    command
        .windows(2)
        .find(|w| w[0] == "--report-above")
        .and_then(|w| w[1].parse().ok())
        .or_else(|| {
            command
                .iter()
                .find_map(|a| a.strip_prefix("--report-above=")?.parse().ok())
        })
}

/// Whether a reported score counts as a wake under the live sensitivity.
/// `near_miss` marks a peak the detector reported below its own threshold.
pub fn counts_as_wake(score: f32, near_miss: bool, threshold: Option<f32>) -> bool {
    match threshold {
        Some(threshold) => score >= threshold,
        None => !near_miss,
    }
}

/// One detection's effect (see [`WakeConfig::route`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeStep {
    Start,
    Stop,
    /// Nothing happens; the string is the logged outcome.
    Outcome(&'static str),
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Detection {
    pub phrase: String,
    pub score: f32,
    pub at_sample: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Ready {
    pub protocol: String,
    pub sample_rate: u32,
    pub phrases: Vec<String>,
    #[serde(default)]
    pub detector: String,
    #[serde(default)]
    pub release: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WakeMessage {
    Detection(Detection),
    /// Near miss below the detector's threshold: logged, never acted upon.
    Candidate(Detection),
    Error(String),
    Exited,
}

const HALF_WIDTH: usize = 16;
type Kernel = [f64; 2 * HALF_WIDTH];

/// Streaming windowed-sinc resampler shared by device capture and wake.
pub struct Resampler {
    history: Vec<f32>,
    position: f64, // input index of the next output sample, relative to `history`
    step: f64,
    cutoff: f64,
    phases: Option<Box<[Kernel; 2]>>,
}

impl Resampler {
    pub fn new(from: usize, to: usize) -> Self {
        let step = from as f64 / to as f64;
        let cutoff = 0.95 * (to as f64 / from as f64).min(1.0);
        // 48 -> 24 and 24 -> 16 kHz visit only exact integer/half-sample
        // positions, even after history drains. Never round other ratios.
        let phases = ((step * 2.0).fract() == 0.0).then(|| {
            Box::new([0.0, 0.5].map(|phase| {
                std::array::from_fn(|i| {
                    Self::kernel(cutoff, phase + (HALF_WIDTH - 1) as f64 - i as f64)
                })
            }))
        });
        Self {
            history: Vec::new(),
            position: 0.0,
            step,
            cutoff,
            phases,
        }
    }

    fn kernel(cutoff: f64, d: f64) -> f64 {
        let w = HALF_WIDTH as f64;
        if d.abs() >= w {
            return 0.0;
        }
        let x = std::f64::consts::PI * d * cutoff;
        let sinc = if d.abs() < 1e-9 { 1.0 } else { x.sin() / x };
        let hann = 0.5 + 0.5 * (std::f64::consts::PI * d / w).cos();
        cutoff * sinc * hann
    }

    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        self.history.extend_from_slice(input);
        let mut out = Vec::with_capacity((input.len() as f64 / self.step) as usize + 1);
        while self.position + (HALF_WIDTH as f64) < self.history.len() as f64 {
            let center = self.position.floor() as usize;
            let start = center.saturating_sub(HALF_WIDTH - 1);
            let samples = &self.history[start..=center + HALF_WIDTH];
            let mut acc = 0.0;
            if let Some(phases) = &self.phases {
                let taps = &phases[usize::from(self.position != center as f64)];
                // The first window may be missing samples on the left.
                for (&sample, &tap) in samples.iter().zip(&taps[taps.len() - samples.len()..]) {
                    acc += f64::from(sample) * tap;
                }
            } else {
                for (i, &sample) in samples.iter().enumerate() {
                    acc += f64::from(sample)
                        * Self::kernel(self.cutoff, self.position - (start + i) as f64);
                }
            }
            out.push(acc as f32);
            self.position += self.step;
        }
        let keep_from = (self.position.floor() as usize).saturating_sub(HALF_WIDTH);
        if keep_from > 0 {
            self.history.drain(..keep_from);
            self.position -= keep_from as f64;
        }
        out
    }
}

enum Transport {
    Process {
        child: Child,
        stdin: ChildStdin,
    },
    #[cfg(feature = "wake-native")]
    Library {
        detector: Box<waqy::detector::EmbeddingHeads>,
        events: Sender<WakeMessage>,
    },
}

/// A running detector: an in-process waqy release or a spawned `wake-stream/1` process.
pub struct WakeClient {
    transport: Transport,
    resampler: Resampler,
    pub ready: Ready,
    pub messages: Receiver<WakeMessage>,
}

fn frame(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(kind);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

impl WakeClient {
    /// The detector `config` asks for: in-process for a `waqy listen` command when the build
    /// includes waqy and `backend` allows it, otherwise the spawned command.
    pub fn start(config: &WakeConfig, ready_timeout: Duration) -> Result<Self> {
        #[cfg(feature = "wake-native")]
        if config.backend == WakeBackend::Auto {
            if let Some(spec) = waqy_listen(&config.command) {
                return Self::load(&spec);
            }
        }
        Self::spawn(&config.command, ready_timeout)
    }

    /// Load a waqy release in-process; detections arrive on `messages` as from a process.
    #[cfg(feature = "wake-native")]
    pub fn load(spec: &WaqyListen) -> Result<Self> {
        use waqy::detector::{Backend, EmbeddingHeads, WakeDetector};
        let mut detector =
            EmbeddingHeads::load_with(&spec.manifest, spec.threshold, Backend::Native)
                .with_context(|| format!("loading wake release {}", spec.manifest.display()))?
                .with_threads(spec.threads)
                .with_silence_gate(spec.silence_gate_dbfs)
                .report_above(spec.report_above);
        if let Some(dither) = spec.dither {
            detector = detector.with_dither(dither);
        }
        let ready = Ready {
            protocol: PROTOCOL.into(),
            sample_rate: DETECTOR_RATE as u32,
            phrases: detector.phrases(),
            detector: "embedding-heads (in-process)".into(),
            release: detector.release().to_string(),
        };
        let (events, messages) = unbounded();
        Ok(Self {
            transport: Transport::Library {
                detector: Box::new(detector),
                events,
            },
            resampler: Resampler::new(CAPTURE_RATE, DETECTOR_RATE),
            ready,
            messages,
        })
    }

    pub fn spawn(command: &[String], ready_timeout: Duration) -> Result<Self> {
        let (program, args) = command
            .split_first()
            .ok_or_else(|| anyhow!("wake command is empty"))?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("starting wake detector {program}"))?;
        let stdin = child.stdin.take().context("detector stdin")?;
        let stdout = child.stdout.take().context("detector stdout")?;
        let (tx, rx): (Sender<WakeMessage>, Receiver<WakeMessage>) = unbounded();
        let (ready_tx, ready_rx) = unbounded::<Result<Ready, String>>();
        std::thread::Builder::new()
            .name("ears-wake-reader".into())
            .spawn(move || read_events(BufReader::new(stdout), ready_tx, tx))
            .context("spawning wake reader thread")?;
        let ready = match ready_rx.recv_timeout(ready_timeout) {
            Ok(Ok(ready)) => ready,
            Ok(Err(message)) => {
                let _ = child.kill();
                bail!("wake detector did not start: {message}");
            }
            Err(_) => {
                let _ = child.kill();
                bail!("wake detector sent no ready line within {ready_timeout:?}");
            }
        };
        if ready.protocol != PROTOCOL || ready.sample_rate as usize != DETECTOR_RATE {
            let _ = child.kill();
            bail!(
                "wake detector speaks {} at {} Hz; eaRS needs {PROTOCOL} at {DETECTOR_RATE} Hz",
                ready.protocol,
                ready.sample_rate
            );
        }
        Ok(Self {
            transport: Transport::Process { child, stdin },
            resampler: Resampler::new(CAPTURE_RATE, DETECTOR_RATE),
            ready,
            messages: rx,
        })
    }

    /// Feed captured 24 kHz audio.
    pub fn push_capture(&mut self, pcm: &[f32]) -> Result<()> {
        let resampled = self.resampler.push(pcm);
        if resampled.is_empty() {
            return Ok(());
        }
        match &mut self.transport {
            Transport::Process { stdin, .. } => {
                let bytes: Vec<u8> = resampled
                    .iter()
                    .flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
                    .collect();
                stdin.write_all(&frame(b'A', &bytes))?;
            }
            #[cfg(feature = "wake-native")]
            Transport::Library { detector, events } => {
                use waqy::detector::WakeDetector;
                let pcm: Vec<f32> = resampled.iter().map(|x| x.clamp(-1.0, 1.0)).collect();
                let convert = |d: waqy::detector::Detection| Detection {
                    phrase: d.phrase,
                    score: d.score,
                    at_sample: d.at_sample,
                };
                for d in detector.push(&pcm)? {
                    let _ = events.send(WakeMessage::Detection(convert(d)));
                }
                for d in detector.drain_candidates() {
                    let _ = events.send(WakeMessage::Candidate(convert(d)));
                }
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.resampler = Resampler::new(CAPTURE_RATE, DETECTOR_RATE);
        self.control(b'R', &[])
    }

    pub fn set_playback(&mut self, active: bool) -> Result<()> {
        self.control(b'P', &[active as u8])
    }

    /// A wake-stream/1 control frame: written to a process, applied directly in-process.
    fn control(&mut self, kind: u8, payload: &[u8]) -> Result<()> {
        match &mut self.transport {
            Transport::Process { stdin, .. } => stdin.write_all(&frame(kind, payload))?,
            #[cfg(feature = "wake-native")]
            Transport::Library { detector, .. } => {
                use waqy::detector::WakeDetector;
                match kind {
                    b'R' => detector.reset(),
                    b'P' => detector.set_playback(payload.first() == Some(&1)),
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

impl Drop for WakeClient {
    fn drop(&mut self) {
        if let Transport::Process { child, stdin } = &mut self.transport {
            let _ = stdin.write_all(&frame(b'Q', &[]));
            let _ = stdin.flush();
            std::thread::sleep(Duration::from_millis(50));
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn read_events(
    stdout: impl BufRead,
    ready: Sender<Result<Ready, String>>,
    events: Sender<WakeMessage>,
) {
    let mut readied = false;
    for line in stdout.lines() {
        let Ok(line) = line else { break };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue; // detectors log to stderr; tolerate stray stdout lines
        };
        match value.get("type").and_then(|t| t.as_str()) {
            Some("ready") if !readied => {
                readied = true;
                let _ = ready.send(serde_json::from_value(value).map_err(|e| e.to_string()));
            }
            Some(kind @ ("detection" | "candidate")) => {
                let candidate = kind == "candidate";
                if let Ok(d) = serde_json::from_value::<Detection>(value) {
                    let _ = events.send(if candidate {
                        WakeMessage::Candidate(d)
                    } else {
                        WakeMessage::Detection(d)
                    });
                }
            }
            Some("error") => {
                let message = value
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("detector error")
                    .to_string();
                if readied {
                    let _ = events.send(WakeMessage::Error(message));
                } else {
                    let _ = ready.send(Err(message));
                    return;
                }
            }
            _ => {}
        }
    }
    if !readied {
        let _ = ready.send(Err("detector exited before ready".into()));
    }
    let _ = events.send(WakeMessage::Exited);
}

/// Local JSONL log of detections and near misses (no audio). Failures disable it quietly.
struct WakeLog(Option<std::fs::File>);

impl WakeLog {
    fn open(config: &WakeConfig) -> Self {
        if !config.log {
            return Self(None);
        }
        let path = if config.log_path.is_empty() {
            let state = std::env::var_os("XDG_STATE_HOME")
                .map(std::path::PathBuf::from)
                .or_else(|| dirs::home_dir().map(|h| h.join(".local/state")));
            match state {
                Some(dir) => dir.join("ears").join("wake-log.jsonl"),
                None => return Self(None),
            }
        } else {
            std::path::PathBuf::from(&config.log_path)
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut options = std::fs::OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        Self(options.open(&path).ok())
    }

    fn append(&mut self, kind: &str, mut line: serde_json::Value) {
        line["type"] = serde_json::json!(kind);
        line["at"] = serde_json::json!(
            time::OffsetDateTime::now_utc()
                .format(&time::format_description::well_known::Rfc3339)
                .unwrap_or_default()
        );
        if let Some(file) = self.0.as_mut() {
            // Serialize before append: Value's Display otherwise performs many writes.
            let _ = file.write_all(format!("{line}\n").as_bytes());
        }
    }

    fn write_speaker(
        &mut self,
        verdict: &super::wake_speaker::SpeakerVerdict,
        audio_ms: u32,
        audio: &std::path::Path,
    ) {
        if self.0.is_none() {
            return;
        }
        let line = serde_json::json!({
            "verdict": verdict.label(),
            "speaker_score": verdict.score(),
            "reason": match verdict {
                super::wake_speaker::SpeakerVerdict::Unknown { reason } => Some(reason.as_str()),
                _ => None,
            },
            "audio_ms": audio_ms,
            "audio": audio.display().to_string(),
        });
        self.append("speaker", line);
    }

    fn write_local(&mut self, mut evidence: serde_json::Value) {
        evidence["annotation_only"] = serde_json::json!(true);
        evidence["qualification"] = serde_json::json!("local-tuning-not-qualified");
        eprintln!(
            "wake speaker (annotation only): status={} voice={} nearest={}",
            evidence["status"],
            evidence["voice_id"],
            evidence
                .pointer("/evidence/candidates/0/nearest")
                .unwrap_or(&serde_json::Value::Null)
        );
        evidence["backend"] = serde_json::json!("fastdiar");
        self.append("speaker", evidence);
    }

    fn write_audio_scope(&mut self, run_id: &str, wake: (u64, u64), source: std::ops::Range<u64>) {
        self.append("audio_scope", serde_json::json!({
            "format": "ears-wake-audio-scope/1",
            "run_id": run_id, "generation": wake.1,
            "detector_rate": DETECTOR_RATE, "detector_at_sample": wake.0,
            "source_rate": CAPTURE_RATE, "source_start_sample": source.start, "source_end_sample": source.end,
        }));
    }

    fn write(&mut self, kind: &str, d: &Detection, outcome: &str) {
        self.append(
            kind,
            serde_json::json!({
                "phrase": d.phrase, "score": d.score, "at_sample": d.at_sample, "outcome": outcome,
            }),
        );
    }
}

/// Score one Settings test wake over the exact detector span, at most one queued job.
fn serve_trial(
    worker: &mut Option<super::wake_speaker::local::Worker>,
    config: &super::wake_speaker::SpeakerConfig,
    shared: &std::sync::Arc<super::Shared>,
    (ring, fed): (&std::collections::VecDeque<f32>, u64),
    (at, seq): (u64, u64),
) {
    use super::wake_speaker::{local, trial::TrialEvent};
    let unavailable = |reason: &str| {
        shared.emit(super::DictationEvent::SpeakerTrial(TrialEvent::Result {
            seq,
            result: serde_json::json!({"status":"unavailable", "reason":reason, "voice_id":null}),
        }))
    };
    let Some(width) = config.local.as_ref().map(|l| l.window_samples()) else {
        return unavailable("no_selected_speaker");
    };
    if at.saturating_mul(3) / 2 > fed {
        // The detector reported a span the tee has not fed yet: retry on the next chunk.
        return shared.defer_speaker_trial_request((at, seq));
    }
    if worker.is_none() {
        *worker = local::spawn_trial(config, shared.clone());
    }
    let Some(worker) = worker.as_ref() else {
        return unavailable("local_model_or_profile_not_ready");
    };
    let Some((start_sample, pcm)) = local::select_window(ring, fed, at, width) else {
        return unavailable("span_unavailable");
    };
    let job = local::Job {
        generation: seq,
        at_sample: at,
        start_sample,
        pcm,
        deadline: std::time::Instant::now() + config.timeout(),
    };
    if !worker.submit(job) {
        unavailable("busy");
    }
}

/// Judge one wake's speaker on a helper thread so capture never waits on the model.
///
/// Annotation only: the verdict goes to the wake log and stderr, and nothing about the dictation
/// changes. Filtering would need to hold text before insertion; already typed text cannot be
/// safely discarded retroactively. This helper has no access to capture or insertion state.
fn spawn_speaker_check(
    config: &super::wake_speaker::SpeakerConfig,
    log_config: &WakeConfig,
    samples: Vec<f32>,
) {
    let config = config.clone();
    let log_config = log_config.clone();
    let result = std::thread::Builder::new()
        .name("ears-wake-speaker".into())
        .spawn(move || {
            let dir = speaker_audio_dir();
            let wav = match super::wake_speaker::write_wav(&dir, &samples, CAPTURE_RATE as u32) {
                Ok(path) => path,
                Err(error) => {
                    eprintln!("wake speaker: could not write audio: {error}");
                    return;
                }
            };
            let ms = ((samples.len() as u64 * 1000) / CAPTURE_RATE as u64) as u32;
            let verdict = super::wake_speaker::check(&config, &wav, ms);
            eprintln!(
                "wake speaker: {} score {:?} over {}ms (mode {:?})",
                verdict.label(),
                verdict.score(),
                ms,
                config.mode
            );
            if config.mode == super::wake_speaker::SpeakerMode::Filter {
                eprintln!("wake speaker: filter mode is not wired yet; verdict recorded only");
            }
            let mut log = WakeLog::open(&log_config);
            log.write_speaker(&verdict, ms, &wav);
        });
    if let Err(error) = result {
        eprintln!("wake speaker: could not start check thread: {error}");
    }
}

/// Where a speaker verdict's audio is kept: beside the wake log, so a logged verdict can be
/// inspected later. Kept out of git and out of any release by construction (state directory).
fn speaker_audio_dir() -> std::path::PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/state")))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("ears")
        .join("wake-speaker")
}

/// Pre-roll position requested by a wake: detector-domain (16 kHz) sample of the detection.
type PrerollRequest = std::sync::Arc<std::sync::Mutex<Option<(u64, u64)>>>;

/// Start the detector and the tee. While capture is paused, captured audio goes to the
/// detector and into a short ring buffer, not to the engine. When a mapped phrase starts
/// capture, the ring from `preroll_ms` before the detection is sent to the engine first,
/// so words right after the wake phrase are not lost; while capturing, every chunk goes
/// to the engine as before. If the detector cannot start, audio flows to the engine
/// exactly as without wake support and the failure is reported.
pub(crate) fn spawn_tee(
    config: &WakeConfig,
    capture_rx: Receiver<Vec<f32>>,
    engine_tx: Sender<Vec<f32>>,
    shared: std::sync::Arc<super::Shared>,
) -> Result<()> {
    let client = match WakeClient::start(config, Duration::from_secs(30)) {
        Ok(client) => {
            let missing: Vec<&String> = config
                .actions
                .keys()
                .filter(|p| !client.ready.phrases.contains(p))
                .collect();
            eprintln!(
                "wake detector ready: {} {} phrases {:?}{}",
                client.ready.detector,
                client.ready.release,
                client.ready.phrases,
                if missing.is_empty() {
                    String::new()
                } else {
                    format!(" (actions for unknown phrases {missing:?})")
                }
            );
            Some(client)
        }
        Err(err) => {
            shared.emit(super::DictationEvent::Error {
                message: format!("wake detector unavailable: {err:#}"),
            });
            None
        }
    };
    let preroll: PrerollRequest = Default::default();

    if let Some(client) = &client {
        let messages = client.messages.clone();
        let config = config.clone();
        let shared = shared.clone();
        let preroll = preroll.clone();
        let mut log = WakeLog::open(&config);
        std::thread::Builder::new()
            .name("ears-wake-events".into())
            .spawn(move || {
                for message in messages {
                    match message {
                        WakeMessage::Detection(_) | WakeMessage::Candidate(_) => {
                            let (d, near_miss) = match message {
                                WakeMessage::Detection(d) => (d, false),
                                WakeMessage::Candidate(d) => (d, true),
                                _ => unreachable!(),
                            };
                            let counts =
                                counts_as_wake(d.score, near_miss, shared.wake_threshold());
                            // Settings speaker test: report and score the exact wake span, and
                            // nothing else. No action, capture, typing or wake log entry.
                            if shared.speaker_trial_active() && !shared.is_capturing() {
                                use super::wake_speaker::trial::TrialEvent;
                                shared.emit(super::DictationEvent::SpeakerTrial(if counts {
                                    TrialEvent::Wake {
                                        seq: shared.request_speaker_trial(d.at_sample),
                                        phrase: d.phrase.clone(),
                                        score: d.score,
                                    }
                                } else {
                                    TrialEvent::NearMiss {
                                        phrase: d.phrase.clone(),
                                        score: d.score,
                                    }
                                }));
                                continue;
                            }
                            // The live sensitivity decides, not only the detector's own
                            // threshold: weak detections drop, strong near misses count.
                            if !counts {
                                if !shared.is_capturing() {
                                    eprintln!("wake: near miss {} {:.2}", d.phrase, d.score);
                                    let outcome =
                                        if near_miss { "none" } else { "below_threshold" };
                                    log.write("candidate", &d, outcome);
                                }
                                continue;
                            }
                            let outcome =
                                match config.route(&d.phrase, d.score, shared.is_capturing()) {
                                    WakeStep::Start => {
                                        let generation = shared.capture_generation() + 1;
                                        let mut request = preroll.lock().unwrap();
                                        shared.mark_wake_started();
                                        if shared.set_capturing(true) {
                                            *request = Some((d.at_sample, generation));
                                            shared.emit(super::DictationEvent::Wake {
                                                phrase: d.phrase.clone(),
                                                score: d.score,
                                            });
                                            "started"
                                        } else {
                                            "already_capturing"
                                        }
                                    }
                                    WakeStep::Stop => {
                                        // Escape semantics: the pending words (the stop phrase) are
                                        // discarded and capture pauses; the engine emits Cancelled.
                                        shared.command(super::DictationCommand::Cancel);
                                        "stopped"
                                    }
                                    WakeStep::Outcome(outcome) => outcome,
                                };
                            eprintln!("wake: {} {:.2} -> {outcome}", d.phrase, d.score);
                            log.write("detection", &d, outcome);
                        }
                        WakeMessage::Error(message) => shared.emit(super::DictationEvent::Error {
                            message: format!("wake detector: {message}"),
                        }),
                        WakeMessage::Exited => {
                            shared.emit(super::DictationEvent::Error {
                                message: "wake detector exited".into(),
                            });
                            break;
                        }
                    }
                }
            })
            .context("spawning wake event thread")?;
    }

    let preroll_samples = config.preroll_ms as u64 * CAPTURE_RATE as u64 / 1000;
    let listen_while_capturing = config.listens_while_capturing();
    let speaker_config = config.speaker.clone();
    let speaker_log_config = config.clone();
    let local_log_config = config.clone();
    let local_worker =
        super::wake_speaker::local::spawn(&speaker_config, shared.clone(), move |value| {
            WakeLog::open(&local_log_config).write_local(value);
        });
    let local_width = speaker_config
        .local
        .as_ref()
        .filter(|c| c.validate().is_ok())
        .map_or(0, |c| c.window_samples());
    std::thread::Builder::new()
        .name("ears-wake-tee".into())
        .spawn(move || {
            let mut client = client;
            let mut was_capturing = true; // reset the detector on the first paused chunk
            let mut ring: std::collections::VecDeque<f32> = std::collections::VecDeque::new();
            let ring_cap = (CAPTURE_RATE * 4).max(local_width);
            let mut fed: u64 = 0; // capture-rate samples fed to the detector since its last reset
            let mut tap =
                super::wake_speaker::SpeakerTap::new(speaker_config.min_ms(), CAPTURE_RATE, 12_000);
            // Created on the first Settings test wake; live annotation keeps its own worker.
            let mut trial_worker = None;
            for chunk in capture_rx {
                let capturing = shared.is_capturing();
                if client.is_none() {
                    // No detector: behave exactly like eaRS without wake support.
                    if engine_tx.send(chunk).is_err() {
                        break;
                    }
                    continue;
                }
                if capturing {
                    if !was_capturing {
                        if let Some((at, generation)) = preroll.lock().unwrap().take() {
                            if let Some(worker) = local_worker
                                .as_ref()
                                .filter(|_| generation == shared.capture_generation())
                            {
                                super::wake_speaker::local::submit_window(
                                    worker,
                                    &speaker_config,
                                    &ring,
                                    fed,
                                    (at, generation),
                                );
                            }
                            let at_capture = at * CAPTURE_RATE as u64 / DETECTOR_RATE as u64;
                            let start = at_capture.saturating_sub(preroll_samples);
                            let ring_start = fed - ring.len() as u64;
                            let skip = start.saturating_sub(ring_start) as usize;
                            let audio: Vec<f32> = ring.iter().skip(skip).copied().collect();
                            WakeLog::open(&speaker_log_config).write_audio_scope(
                                &shared.capture_run_id,
                                (at, generation),
                                (ring_start + skip.min(ring.len()) as u64)..fed,
                            );
                            for piece in audio.chunks(CAPTURE_RATE / 50) {
                                if engine_tx.send(piece.to_vec()).is_err() {
                                    return;
                                }
                            }
                            // Layer 2: judge the speaker over the pre-roll plus what follows, and
                            // only once there is enough audio for a verdict to mean anything.
                            if speaker_config.local.is_none() && speaker_config.active() {
                                tap.arm(&audio);
                            }
                        }
                        ring.clear();
                    }
                    was_capturing = true;
                    if listen_while_capturing {
                        // A stop phrase must be heard during dictation too. Detector errors here
                        // drop wake support but never interrupt dictation.
                        if let Some(Err(err)) = client.as_mut().map(|d| d.push_capture(&chunk)) {
                            shared.emit(super::DictationEvent::Error {
                                message: format!("wake detector stopped: {err}"),
                            });
                            client = None;
                        }
                    }
                    if let Some(samples) = tap.push(&chunk) {
                        spawn_speaker_check(&speaker_config, &speaker_log_config, samples);
                    }
                    if engine_tx.send(chunk).is_err() {
                        break;
                    }
                    continue;
                }
                let detector = client.as_mut().unwrap();
                let mut result = Ok(());
                if was_capturing {
                    tap.disarm();
                    result = detector.reset();
                    ring.clear();
                    fed = 0;
                    preroll.lock().unwrap().take();
                }
                if result.is_ok() {
                    result = detector.push_capture(&chunk);
                }
                if let Err(err) = result {
                    shared.emit(super::DictationEvent::Error {
                        message: format!("wake detector stopped: {err}"),
                    });
                    client = None;
                }
                fed += chunk.len() as u64;
                ring.extend(chunk.iter().copied());
                while ring.len() > ring_cap {
                    ring.pop_front();
                }
                if let Some(request) = shared.take_speaker_trial_request() {
                    serve_trial(
                        &mut trial_worker,
                        &speaker_config,
                        &shared,
                        (&ring, fed),
                        request,
                    );
                }
                was_capturing = false;
            }
        })
        .context("spawning wake tee thread")?;
    Ok(())
}

#[cfg(test)]
mod sensitivity_tests {
    use super::*;

    #[test]
    fn sensitivity_promotes_strong_near_misses_and_drops_weak_detections() {
        // Detector default: only its own detections count.
        assert!(counts_as_wake(0.55, false, None));
        assert!(!counts_as_wake(0.45, true, None));
        // Lowered for a distant microphone: a 0.45 near miss now wakes.
        assert!(counts_as_wake(0.45, true, Some(0.40)));
        assert!(!counts_as_wake(0.35, true, Some(0.40)));
        // Raised against false wakes: a 0.55 detection is dropped.
        assert!(!counts_as_wake(0.55, false, Some(0.60)));
        assert!(counts_as_wake(0.60, false, Some(0.60)));
    }

    #[test]
    fn report_floor_is_read_from_either_argument_form() {
        let split: Vec<String> = ["waqy", "listen", "--report-above", "0.3"]
            .map(String::from)
            .into();
        assert_eq!(report_floor(&split), Some(0.3));
        let joined: Vec<String> = ["waqy", "--report-above=0.25"].map(String::from).into();
        assert_eq!(report_floor(&joined), Some(0.25));
        assert_eq!(report_floor(&["waqy".to_string()]), None);
        let toml: WakeConfig = toml::from_str("enabled = true\nthreshold = 0.42\n").unwrap();
        assert_eq!(toml.threshold, Some(0.42));
        assert_eq!(WakeConfig::default().threshold, None);
    }
}

#[cfg(test)]
mod tee_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_maps_phrases_and_respects_floor() {
        let mut config = WakeConfig {
            enabled: true,
            command: vec!["waqy".into()],
            ..Default::default()
        };
        config
            .actions
            .insert("hey_oqto".into(), WakeAction::StartDictation);
        config.actions.insert("oqto".into(), WakeAction::Ignore);
        assert_eq!(
            config.decide("hey_oqto", 0.9),
            Some(WakeAction::StartDictation)
        );
        assert_eq!(config.decide("oqto", 0.9), None);
        assert_eq!(config.decide("stopp", 0.9), None);
        config.min_score = Some(0.7);
        assert_eq!(config.decide("hey_oqto", 0.6), None);
        assert!(!WakeConfig::default().active());
    }

    #[test]
    fn config_parses_from_toml() {
        let config: WakeConfig = toml::from_str(
            "enabled = true\ncommand = [\"wake\", \"listen\", \"--manifest\", \"/m\"]\n[actions]\nhey_oqto = \"start_dictation\"\n",
        )
        .unwrap();
        assert!(config.active());
        assert_eq!(config.actions["hey_oqto"], WakeAction::StartDictation);
    }

    #[test]
    fn stop_phrases_route_only_while_capturing_and_enable_listening() {
        let config: WakeConfig = toml::from_str(
            "enabled = true\ncommand = [\"waqy\"]\nmin_score = 0.6\n[actions]\nhey_jupp = \"start_dictation\"\njupp-stop = \"stop_dictation\"\noqto = \"ignore\"\n",
        )
        .unwrap();
        assert!(config.listens_while_capturing());
        assert_eq!(config.route("hey_jupp", 0.9, false), WakeStep::Start);
        assert_eq!(
            config.route("hey_jupp", 0.9, true),
            WakeStep::Outcome("already_capturing")
        );
        assert_eq!(config.route("jupp-stop", 0.9, true), WakeStep::Stop);
        assert_eq!(
            config.route("jupp-stop", 0.9, false),
            WakeStep::Outcome("not_capturing")
        );
        assert_eq!(
            config.route("jupp-stop", 0.5, true),
            WakeStep::Outcome("below_min_score")
        );
        assert_eq!(
            config.route("oqto", 0.9, false),
            WakeStep::Outcome("ignored")
        );
        assert_eq!(
            config.route("hex", 0.9, false),
            WakeStep::Outcome("unmapped")
        );
        // Without a stop binding nothing extra listens during dictation.
        let start_only: WakeConfig =
            toml::from_str("[actions]\nhey_oqto = \"start_dictation\"\n").unwrap();
        assert!(!start_only.listens_while_capturing());
    }

    #[test]
    fn resampler_cached_phases_match_direct_filter_sample_for_sample() {
        let input: Vec<f32> = (0..8192)
            .map(|i| (i as f32 * 0.17).sin() + (i as f32 * 1.91).cos())
            .collect();
        for (from, to) in [(48_000, 24_000), (24_000, 16_000), (12_000, 24_000)] {
            let mut reference = Resampler::new(from, to);
            reference.phases = None;
            let expected = reference.push(&input);
            // Recreate the stream as on detector reset; startup has partial windows.
            for size in [1, 16, 97, 480, input.len()] {
                let mut stream = Resampler::new(from, to);
                assert!(stream.phases.is_some());
                let mut offset = 0;
                for chunk in input.chunks(size) {
                    let actual = stream.push(chunk);
                    let end = offset + actual.len();
                    assert!(
                        actual
                            .iter()
                            .zip(&expected[offset..end])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{from}->{to} at {offset}"
                    );
                    offset = end;
                }
                assert_eq!(offset, expected.len());
            }
        }
        assert!(Resampler::new(44_100, 24_000).phases.is_none());
    }

    #[test]
    fn resampler_keeps_rate_and_tone() {
        let mut r = Resampler::new(24_000, 16_000);
        let tone: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 24_000.0).sin() * 0.5)
            .collect();
        let mut out = Vec::new();
        for chunk in tone.chunks(480) {
            out.extend(r.push(chunk)); // capture-sized chunks
        }
        assert!(
            (out.len() as i64 - 16_000).abs() < 40,
            "length {}",
            out.len()
        );
        // 1 kHz survives at the right frequency: correlate with a 16 kHz reference tone
        let body = &out[200..out.len() - 200];
        let (mut s, mut c) = (0.0f64, 0.0f64);
        for (i, &x) in body.iter().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * (i + 200) as f64 / 16_000.0;
            s += x as f64 * phase.sin();
            c += x as f64 * phase.cos();
        }
        let amplitude = 2.0 * (s * s + c * c).sqrt() / body.len() as f64;
        assert!((amplitude - 0.5).abs() < 0.03, "amplitude {amplitude}");
        // 10 kHz (above the new Nyquist) is suppressed rather than aliased to 6 kHz
        let mut r = Resampler::new(24_000, 16_000);
        let high: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 10_000.0 * i as f32 / 24_000.0).sin() * 0.5)
            .collect();
        let out = r.push(&high);
        let rms = (out[100..out.len() - 100]
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            / (out.len() - 200) as f64)
            .sqrt();
        assert!(rms < 0.02, "alias rms {rms}");
    }

    use super::tee_tests::{fake_detector, run_tee};

    #[test]
    fn detection_starts_dictation_with_preroll_and_unmapped_phrases_do_not() {
        use super::super::DictationEvent;
        let dir = std::env::temp_dir().join(format!("ears-wake-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // detection at 16 kHz sample 16000 = capture sample 24000 (1.0 s)
        let line = r#"{"type":"detection","phrase":"hey_oqto","score":0.91,"at_sample":16000}"#;
        let (capturing, events, received) = run_tee(
            fake_detector(&dir, line),
            &[("hey_oqto", WakeAction::StartDictation)],
            500,
        );
        assert!(capturing, "a mapped detection starts capture");
        assert!(
            events
                .iter()
                .any(|e| matches!(e, DictationEvent::Wake { phrase, .. } if phrase == "hey_oqto"))
        );
        let first = (received[0] / 1e-6).round() as i64;
        assert!(
            (first - 12_000).abs() < 50,
            "pre-roll starts 500 ms before the detection, got sample {first}"
        );
        let mut previous = first - 1;
        for &x in &received {
            let i = (x / 1e-6).round() as i64;
            assert_eq!(
                i,
                previous + 1,
                "pre-roll then live audio, contiguous, no duplicates"
            );
            previous = i;
        }
        assert_eq!(
            previous,
            110 * 480 - 1,
            "every chunk after the wake reached the engine"
        );

        let other = r#"{"type":"detection","phrase":"oqto","score":0.99,"at_sample":16000}"#;
        let (capturing, events, received) = run_tee(
            fake_detector(&dir, other),
            &[
                ("hey_oqto", WakeAction::StartDictation),
                ("oqto", WakeAction::Ignore),
            ],
            500,
        );
        assert!(!capturing, "an ignored phrase does nothing");
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, DictationEvent::Wake { .. }))
        );
        assert!(received.is_empty(), "paused audio never reaches the engine");

        let (capturing, events, received) = run_tee(
            vec!["/nonexistent/wake-detector".into()],
            &[("hey_oqto", WakeAction::StartDictation)],
            500,
        );
        assert!(!capturing);
        assert!(events.iter().any(|e| matches!(e, DictationEvent::Error { message } if message.contains("wake detector unavailable"))));
        assert_eq!(
            received.len(),
            110 * 480,
            "without a detector, audio flows to the engine as before"
        );
    }

    /// Real detector over the real protocol, with 24 kHz input as captured by eaRS.
    /// Set WAKE_BIN, WAKE_MANIFEST and WAKE_CLIP_24K (mono 24 kHz WAV containing a wake phrase).
    #[test]
    fn real_detector_hears_a_24k_clip() {
        let (Ok(bin), Ok(manifest), Ok(clip)) = (
            std::env::var("WAKE_BIN"),
            std::env::var("WAKE_MANIFEST"),
            std::env::var("WAKE_CLIP_24K"),
        ) else {
            eprintln!("skipped: set WAKE_BIN, WAKE_MANIFEST, WAKE_CLIP_24K");
            return;
        };
        // canonical 44-byte header, PCM16 mono (e.g. written by Python's wave module)
        let bytes = std::fs::read(&clip).unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            24_000,
            "clip must be 24 kHz"
        );
        let pcm: Vec<f32> = bytes[44..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
            .collect();
        let mut client = WakeClient::spawn(
            &[bin, "listen".into(), "--manifest".into(), manifest],
            Duration::from_secs(30),
        )
        .unwrap();
        let silence = vec![0.0f32; 24_000];
        client.push_capture(&silence).unwrap();
        for chunk in pcm.chunks(480) {
            client.push_capture(chunk).unwrap();
        }
        client.push_capture(&silence).unwrap();
        let mut found = Vec::new();
        while let Ok(WakeMessage::Detection(d)) =
            client.messages.recv_timeout(Duration::from_secs(3))
        {
            found.push(d);
        }
        eprintln!("detections: {found:?}");
        assert!(
            found
                .iter()
                .any(|d| d.phrase == "hey_oqto" && d.score >= 0.5)
        );
    }

    #[test]
    fn two_heads_firing_on_one_utterance_start_capture_once() {
        use super::super::DictationEvent;
        // "Hey Okto" contains "Okto": both heads report the same utterance.
        let dir = std::env::temp_dir().join(format!("ears-wake-test2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let two = "{\"type\":\"detection\",\"phrase\":\"hey_oqto\",\"score\":0.91,\"at_sample\":16000}\n{\"type\":\"detection\",\"phrase\":\"oqto\",\"score\":0.88,\"at_sample\":16160}";
        let (capturing, events, _) = run_tee(
            fake_detector(&dir, two),
            &[
                ("hey_oqto", WakeAction::StartDictation),
                ("oqto", WakeAction::StartDictation),
            ],
            500,
        );
        assert!(capturing);
        let wakes: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, DictationEvent::Wake { .. }))
            .collect();
        assert_eq!(wakes.len(), 1, "only the first detection acts: {wakes:?}");
        // and the state change is emitted once
        let listening: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, DictationEvent::State(s) if *s == super::super::DictationState::Listening))
            .collect();
        assert_eq!(listening.len(), 1, "one capture start, not two");
    }

    #[test]
    fn reader_reports_ready_then_detections() {
        let input = "not json\n{\"type\":\"ready\",\"protocol\":\"wake-stream/1\",\"sample_rate\":16000,\"phrases\":[\"hey_oqto\"]}\n{\"type\":\"detection\",\"phrase\":\"hey_oqto\",\"score\":0.9,\"at_sample\":32000}\n";
        let (ready_tx, ready_rx) = unbounded();
        let (tx, rx) = unbounded();
        read_events(BufReader::new(input.as_bytes()), ready_tx, tx);
        let ready = ready_rx.recv().unwrap().unwrap();
        assert_eq!(ready.phrases, vec!["hey_oqto"]);
        assert_eq!(
            rx.recv().unwrap(),
            WakeMessage::Detection(Detection {
                phrase: "hey_oqto".into(),
                score: 0.9,
                at_sample: 32000
            })
        );
        assert_eq!(rx.recv().unwrap(), WakeMessage::Exited);
    }
}

#[cfg(test)]
mod backend_tests {
    use super::*;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn waqy_listen_commands_parse_into_library_settings() {
        let spec = waqy_listen(&args(&[
            "/opt/tools/bin/waqy",
            "listen",
            "--manifest",
            "/rel",
            "--report-above=0.3",
            "--threads",
            "2",
            "--silence-gate-dbfs",
            "-55",
            "--backend",
            "native",
        ]))
        .unwrap();
        assert_eq!(spec.manifest, std::path::PathBuf::from("/rel"));
        assert_eq!(spec.report_above, Some(0.3));
        assert_eq!(spec.threads, 2);
        assert_eq!(spec.silence_gate_dbfs, Some(-55.0));
        assert_eq!(spec.threshold, None);
    }

    #[test]
    fn other_detectors_and_unsupported_options_stay_processes() {
        for command in [
            args(&["custom-detector", "listen", "--manifest", "/rel"]),
            args(&["waqy", "check", "--manifest", "/rel"]),
            args(&["waqy", "listen"]),
            args(&["waqy", "listen", "--manifest", "/rel", "--scores"]),
            args(&["waqy", "listen", "--manifest", "/rel", "--backend", "ort"]),
            args(&["waqy", "listen", "--manifest", "/rel", "--threads", "two"]),
            Vec::new(),
        ] {
            assert_eq!(waqy_listen(&command), None, "{command:?}");
        }
    }

    #[test]
    fn existing_configs_default_to_auto_and_accept_a_process_override() {
        let config: WakeConfig = toml::from_str("command = [\"waqy\", \"listen\"]").unwrap();
        assert_eq!(config.backend, WakeBackend::Auto);
        let config: WakeConfig = toml::from_str("backend = \"process\"").unwrap();
        assert_eq!(config.backend, WakeBackend::Process);
    }

    /// Same audio through the in-process library and the spawned `waqy listen` gives the same
    /// detections and near misses. Needs a release, a 24 kHz mono f32le clip and `waqy` on PATH:
    /// EARS_WAKE_TEST_RELEASE=<dir> EARS_WAKE_TEST_PCM=<file.f32> cargo test ... -- --ignored
    #[cfg(feature = "wake-native")]
    #[test]
    #[ignore = "needs a waqy release, a test clip and waqy on PATH"]
    fn in_process_waqy_matches_the_spawned_process() {
        let release = std::env::var("EARS_WAKE_TEST_RELEASE").expect("EARS_WAKE_TEST_RELEASE");
        let pcm_path = std::env::var("EARS_WAKE_TEST_PCM").expect("EARS_WAKE_TEST_PCM");
        let bytes = std::fs::read(pcm_path).unwrap();
        let pcm: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut config = WakeConfig {
            enabled: true,
            command: args(&[
                "waqy",
                "listen",
                "--manifest",
                &release,
                "--report-above",
                "0.05",
            ]),
            ..WakeConfig::default()
        };
        let run = |config: &WakeConfig| {
            let mut client = WakeClient::start(config, Duration::from_secs(30)).unwrap();
            for chunk in pcm.chunks(480) {
                client.push_capture(chunk).unwrap();
            }
            let mut out = Vec::new();
            while let Ok(message) = client.messages.recv_timeout(Duration::from_secs(3)) {
                match message {
                    WakeMessage::Detection(d) => out.push((false, d)),
                    WakeMessage::Candidate(d) => out.push((true, d)),
                    other => panic!("unexpected {other:?}"),
                }
            }
            (client.ready.detector.clone(), out)
        };
        let (library_kind, library) = run(&config);
        config.backend = WakeBackend::Process;
        let (process_kind, process) = run(&config);
        assert!(library_kind.contains("in-process"), "{library_kind}");
        assert!(!process_kind.contains("in-process"), "{process_kind}");
        assert!(
            !library.is_empty(),
            "the clip produced no events; choose a clip with the phrase"
        );
        assert_eq!(library.len(), process.len(), "{library:?}\n{process:?}");
        for ((a_near, a), (b_near, b)) in library.iter().zip(&process) {
            assert_eq!(
                (a_near, &a.phrase, a.at_sample),
                (b_near, &b.phrase, b.at_sample)
            );
            // The process path quantizes to 16-bit PCM; the library gets the float samples.
            assert!((a.score - b.score).abs() < 0.02, "{a:?} vs {b:?}");
        }
        eprintln!(
            "{} matching events, e.g. {:?}",
            library.len(),
            library.first()
        );
    }
}
