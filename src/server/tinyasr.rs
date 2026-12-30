//! Native TinyASR. A connection owns one ordered command queue and decoder.
//! Models are immutable and shared. No native session outlives its models.

mod routing;

use std::path::PathBuf;
use std::sync::Arc;

use ::tinyasr::{Event, Files, Models, Options, Session, Vad, Word, lid};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::{Receiver, Sender, bounded};
use tokio::sync::Semaphore;

use super::engine::{Engine, EngineKind, EngineSession, queue_command};
use super::resample::StreamResampler;
use super::{SessionSink, current_timestamp, tinyasr_assets};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};
use routing::{Detector, Opening};

const RATE: usize = 16_000;
const BLOCK: usize = RATE * 80 / 1000;
// Catch-up after a late language choice can briefly stall the decoder. Keep
// room for 256 short packets, with at most 1.875 MiB of queued PCM per stream.
const WIRE_BLOCK: usize = 24_000 * 80 / 1000;
const QUEUE_DEPTH: usize = 256;
const MAX_SECOND_PASS: usize = RATE * 30;
const PAIR: &[&str] = &["de", "en"];
const ALL: &[&str] = &["de", "en", "fr", "es", "it", "pt", "ru", "uk"];

pub(super) trait Finalizer: Send + Sync {
    fn transcribe(&self, pcm_16khz: &[f32], language: &str) -> Result<String>;
}

pub(super) struct TinyAsrEngineConfig {
    pub model_dir: Option<PathBuf>,
    pub language: String,
    pub finalizer: Option<Arc<dyn Finalizer>>,
}

#[derive(Clone, Debug)]
struct Mode {
    name: String,
    codes: Vec<&'static str>,
}

impl Mode {
    fn parse(value: &str) -> Result<Self> {
        let codes = match value {
            "auto" => PAIR.to_vec(),
            "auto-8" => ALL.to_vec(),
            _ => {
                let (automatic, list) = match value.strip_prefix("auto:") {
                    Some(list) => (true, list),
                    None => (false, value),
                };
                let mut codes = Vec::new();
                for requested in list.split(',') {
                    let code = tinyasr_assets::languages()
                        .find(|code| *code == requested)
                        .with_context(|| format!("unsupported TinyASR language {requested:?}"))?;
                    ensure!(!codes.contains(&code), "duplicate TinyASR language {code}");
                    codes.push(code);
                }
                ensure!(
                    automatic == (codes.len() > 1),
                    "select one TinyASR language or use auto: with at least two codes"
                );
                codes
            }
        };
        if codes.len() > 1 {
            let mut seen = std::collections::BTreeSet::new();
            for code in &codes {
                let detector =
                    tinyasr_assets::detector_for(code).context("missing detector mapping")?;
                ensure!(
                    seen.insert(detector),
                    "choose only one TinyASR output for {detector}"
                );
            }
        }
        Ok(Self {
            name: value.into(),
            codes,
        })
    }

    fn automatic(&self) -> bool {
        self.codes.len() > 1
    }
}

struct Runtime {
    initial: Mode,
    choices: Vec<String>,
    packs: Vec<(&'static str, Models)>,
    detector: Option<Detector>,
    finalizer: Option<Arc<dyn Finalizer>>,
}

impl Runtime {
    fn start(&self, code: &str) -> Result<Session<'_>> {
        let pack = tinyasr_assets::pack_for(code).context("no TinyASR pack for language")?;
        let (_, model) = self
            .packs
            .iter()
            .find(|(name, _)| *name == pack)
            .context("TinyASR pack not loaded")?;
        Session::new(model, code, Options::default()).map_err(anyhow::Error::msg)
    }
}

pub(super) struct TinyAsrEngine {
    runtime: Arc<Runtime>,
    slots: Arc<Semaphore>,
}

impl TinyAsrEngine {
    pub(super) fn new(config: TinyAsrEngineConfig, max_sessions: usize) -> Result<Self> {
        ensure!(
            (1..=Semaphore::MAX_PERMITS).contains(&max_sessions),
            "invalid TinyASR session count"
        );
        let initial = Mode::parse(&config.language)?;
        let read = |file: &str| tinyasr_assets::read(config.model_dir.as_deref(), file);
        let vad = read("silero_vad.onnx")?;
        let mut choices = Vec::new();
        let detector = if initial.automatic() {
            choices.push(initial.name.clone());
            if initial.name != "auto" && PAIR.iter().all(|code| initial.codes.contains(code)) {
                choices.push("auto".into());
            }
            let mut lid =
                lid::Model::from_bytes(&read("tinylid.bin")?).map_err(anyhow::Error::msg)?;
            lid.set_vad(&vad).map_err(anyhow::Error::msg)?;
            Some(Detector {
                vad: Vad::from_onnx(&vad).map_err(anyhow::Error::msg)?,
                lid,
            })
        } else {
            None
        };
        let mut packs = Vec::new();
        for code in &initial.codes {
            let name = tinyasr_assets::pack_for(code).context("missing TinyASR pack")?;
            if !packs.iter().any(|(loaded, _)| *loaded == name) {
                let model = Models::load(Files {
                    asr: &read(&format!("{name}.tzf"))?,
                    vad: &vad,
                })
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("loading TinyASR {name}"))?;
                packs.push((name, model));
            }
        }
        for code in tinyasr_assets::languages() {
            if let Some((_, model)) = packs
                .iter()
                .find(|(name, _)| tinyasr_assets::pack_for(code) == Some(*name))
                && model.langs().contains(&code)
            {
                choices.push(code.into());
            }
        }
        ensure!(
            initial
                .codes
                .iter()
                .all(|&code| choices.iter().any(|choice| choice == code)),
            "loaded TinyASR pack does not support requested language"
        );
        Ok(Self {
            runtime: Arc::new(Runtime {
                initial,
                choices,
                packs,
                detector,
                finalizer: config.finalizer,
            }),
            slots: Arc::new(Semaphore::new(max_sessions)),
        })
    }
}

impl Engine for TinyAsrEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::TinyAsr
    }

    fn label(&self) -> Option<String> {
        let pass = if self.runtime.finalizer.is_some() {
            " + Cohere Nano"
        } else {
            ""
        };
        let mode = &self.runtime.initial;
        let name = if mode.name.len() > 38 {
            format!("auto, {} languages", mode.codes.len())
        } else {
            mode.name.clone()
        };
        Some(format!("TinyASR ({name}){pass}"))
    }

    fn allocate(&self, mut sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        let Ok(permit) = self.slots.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let (tx, rx) = bounded(QUEUE_DEPTH);
        let runtime = self.runtime.clone();
        std::thread::Builder::new()
            .name("ears-tinyasr".into())
            .spawn(move || {
                let _permit = permit;
                if let Err(err) = run_session(&runtime, rx, &mut sink) {
                    eprintln!("[tinyasr] session failed: {err:#}");
                }
                sink.close();
            })?;
        Ok(Some(Box::new(Handle {
            tx,
            initial: self.runtime.initial.name.clone(),
            choices: self.runtime.choices.clone(),
        })))
    }
}

enum Input {
    Audio(Vec<f32>),
    Boundary(bool),
    Language(Mode),
    Drain(u64),
    Stop,
}

struct Handle {
    tx: Sender<Input>,
    initial: String,
    choices: Vec<String>,
}

impl EngineSession for Handle {
    fn engine(&self) -> EngineKind {
        EngineKind::TinyAsr
    }
    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        if pcm.len() <= WIRE_BLOCK {
            return queue_command(&self.tx, Input::Audio(pcm));
        }
        for block in pcm.chunks(WIRE_BLOCK) {
            queue_command(&self.tx, Input::Audio(block.to_vec()))?;
        }
        Ok(())
    }
    fn set_language(&self, lang: String) -> Result<()> {
        ensure!(
            self.choices.contains(&lang),
            "TinyASR language {lang} is not loaded"
        );
        queue_command(&self.tx, Input::Language(Mode::parse(&lang)?))
    }
    fn supports_language(&self) -> bool {
        true
    }
    fn languages(&self) -> Vec<String> {
        self.choices.clone()
    }
    fn initial_language(&self) -> Option<String> {
        Some(self.initial.clone())
    }
    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        queue_command(&self.tx, Input::Boundary(active))?;
        Ok(true)
    }
    fn supports_ordered_drain(&self) -> bool {
        true
    }
    fn request_drain(&self, id: u64) -> Result<()> {
        ensure!(id != 0, "drain request_id must be nonzero");
        queue_command(&self.tx, Input::Drain(id))
    }
    fn request_stop(&self) {
        let _ = queue_command(&self.tx, Input::Stop);
    }
}

// A recognizer Commit is append-only. While a second pass is possible those
// words are visible only through Interim. No correction can reach sent words.
#[derive(Default)]
struct Output {
    words: Vec<WordTimestamp>,
    turn: usize,
    sent: usize,
    shown: String,
}

fn text(words: &[WordTimestamp]) -> String {
    words
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

impl Output {
    fn preview(&mut self, tail: impl Iterator<Item = Word>, sink: &mut SessionSink) {
        let mut next = text(&self.words);
        for w in tail {
            if !next.is_empty() && !w.join {
                next.push(' ');
            }
            next.push_str(w.text.trim());
        }
        if next != self.shown {
            self.shown.clone_from(&next);
            sink.handle_message(WebSocketMessage::Interim { text: next });
        }
    }

    fn emit(&mut self, sink: &mut SessionSink) {
        for word in &self.words[self.sent..] {
            sink.handle_message(WebSocketMessage::Word {
                word: word.word.clone(),
                start_time: word.start_time,
                end_time: word.end_time,
            });
        }
        self.sent = self.words.len();
    }

    fn events(
        &mut self,
        events: Vec<Event>,
        offset: usize,
        hold: bool,
        sink: &mut SessionSink,
    ) -> Result<()> {
        for event in events {
            match event {
                Event::Partial { open, tail } => self.preview(open.into_iter().chain(tail), sink),
                Event::Commit(words) => {
                    let start = self.words.len();
                    for w in words {
                        let time = offset as f64 / RATE as f64;
                        let mut join = w.join;
                        for token in w.text.split_whitespace() {
                            let end_time = Some(time + f64::from(w.end));
                            if join && self.words.len() > start {
                                let last = self.words.last_mut().unwrap();
                                last.word.push_str(token);
                                last.end_time = end_time;
                            } else {
                                self.words.push(WordTimestamp {
                                    word: token.into(),
                                    start_time: time + f64::from(w.start),
                                    end_time,
                                });
                            }
                            join = false;
                        }
                    }
                    if !hold {
                        self.emit(sink);
                    }
                    self.preview(std::iter::empty(), sink);
                }
                Event::Eou { .. } => {}
                // TinyPar is deliberately disabled for an append-only wire.
                Event::Replace(_) => bail!("unexpected TinyASR session rewrite"),
            }
        }
        Ok(())
    }

    fn close_turn(&mut self, pass: Option<(&dyn Finalizer, &[f32], &str)>, sink: &mut SessionSink) {
        if let Some((finalizer, pcm, language)) = pass
            && let Some(first) = self.words.get(self.turn)
            && !sink.is_cancelled()
        {
            debug_assert_eq!(self.turn, self.sent);
            let start_time = first.start_time;
            match finalizer.transcribe(pcm, language) {
                Ok(revised) if !revised.trim().is_empty() => {
                    // This pass returns text only. Keep the utterance onset
                    // without inventing word alignments for a new sentence.
                    self.words.truncate(self.turn);
                    self.words
                        .extend(revised.split_whitespace().map(|token| WordTimestamp {
                            word: token.into(),
                            start_time,
                            end_time: None,
                        }));
                }
                Ok(_) => {}
                Err(_) => eprintln!("[tinyasr] second pass unavailable, keeping local transcript"),
            }
        }
        if !sink.is_cancelled() {
            self.emit(sink);
            self.preview(std::iter::empty(), sink);
        }
        self.turn = self.words.len();
    }

    fn finish(self, request: Option<u64>, sink: &mut SessionSink) {
        sink.handle_message(WebSocketMessage::Final {
            text: text(&self.words),
            words: self.words,
        });
        if let Some(request_id) = request {
            sink.handle_message(WebSocketMessage::Drained { request_id });
        }
    }
}

struct Stream<'m> {
    runtime: &'m Runtime,
    mode: Mode,
    opening: Opening,
    session: Option<Session<'m>>,
    // The session clock includes silence discarded before detection.
    samples: usize,
    offset: usize,
    // None on the single-pass path or after this turn exceeded the limit.
    recorded: Option<Vec<f32>>,
    leading_quiet: bool,
    output: Output,
}

impl<'m> Stream<'m> {
    fn new(runtime: &'m Runtime) -> Self {
        Self {
            runtime,
            mode: runtime.initial.clone(),
            opening: Opening::default(),
            session: None,
            samples: 0,
            offset: 0,
            recorded: runtime.finalizer.as_ref().map(|_| Vec::new()),
            leading_quiet: true,
            output: Output::default(),
        }
    }

    // Only retain audio delivered to the decoder. Automatic routing already
    // discards long idle prefixes. Fixed mode has no opening detector, so
    // keep half a second of pre-roll until the first non-quiet block.
    fn record(&mut self, block: &[f32], sink: &mut SessionSink) {
        let Some(audio) = &mut self.recorded else {
            return;
        };
        if !self.mode.automatic() && self.leading_quiet {
            self.leading_quiet = block.iter().all(|x| x.abs() < 0.0025);
            if self.leading_quiet && audio.len() > RATE / 2 {
                audio.drain(..audio.len() - RATE / 2);
            }
        }
        if audio.len() + block.len() > MAX_SECOND_PASS {
            // Never send a truncated utterance to the second pass.
            self.recorded = None;
            self.output.emit(sink);
        } else {
            audio.extend_from_slice(block);
        }
    }

    fn decode(&mut self, pcm: &[f32], sink: &mut SessionSink) -> Result<()> {
        // push() returns all revisions as a batch. Split the buffered opening
        // too, so its first preview is visible while recognition catches up.
        for block in pcm.chunks(BLOCK) {
            if sink.is_cancelled() {
                break;
            }
            self.record(block, sink);
            let session = self.session.as_mut().context("missing TinyASR session")?;
            self.output.events(
                session.push(block),
                self.offset,
                self.recorded.is_some(),
                sink,
            )?;
        }
        Ok(())
    }

    fn route(&mut self, code: &str, sink: &mut SessionSink) -> Result<()> {
        let audio = std::mem::take(&mut self.opening).audio;
        self.offset = self.samples - audio.len();
        self.session = Some(self.runtime.start(code)?);
        self.decode(&audio, sink)
    }

    fn push(&mut self, pcm: &[f32], sink: &mut SessionSink) -> Result<()> {
        for block in pcm.chunks(BLOCK) {
            if sink.is_cancelled() {
                break;
            }
            if self.session.is_none() && !self.mode.automatic() {
                self.offset = self.samples;
                self.session = Some(self.runtime.start(self.mode.codes[0])?);
            }
            self.samples += block.len();
            if self.session.is_some() {
                self.decode(block, sink)?;
            } else if let Some(detector) = &self.runtime.detector
                && let Some(code) = self.opening.push(block, detector, &self.mode.codes)
            {
                self.route(code, sink)?;
            }
        }
        Ok(())
    }

    fn close_turn(&mut self, sink: &mut SessionSink) -> Result<()> {
        if self.session.is_none()
            && self.mode.automatic()
            && let Some(detector) = &self.runtime.detector
            && let Some(code) = self.opening.finish(detector, &self.mode.codes)
        {
            self.route(code, sink)?;
        }
        if let Some(mut session) = self.session.take()
            && !sink.is_cancelled()
        {
            self.output
                .events(session.finish(), self.offset, self.recorded.is_some(), sink)?;
            let pass = self
                .runtime
                .finalizer
                .as_deref()
                .zip(self.recorded.as_deref())
                .map(|(finalizer, audio)| (finalizer, audio, session.lang()));
            self.output.close_turn(pass, sink);
        }
        self.opening = Opening::default();
        self.recorded = self.runtime.finalizer.as_ref().map(|_| Vec::new());
        self.leading_quiet = true;
        Ok(())
    }
}

fn run_session(runtime: &Runtime, rx: Receiver<Input>, sink: &mut SessionSink) -> Result<()> {
    let mut resampler = StreamResampler::new(24_000, RATE);
    let mut stream = Stream::new(runtime);
    let mut pcm = Vec::new();
    loop {
        let input = rx.recv().unwrap_or(Input::Stop);
        if sink.is_cancelled() {
            return Ok(());
        }
        pcm.clear();
        match input {
            Input::Audio(mut samples) => {
                for sample in &mut samples {
                    *sample = if sample.is_finite() {
                        sample.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
                resampler.push(&samples, &mut pcm);
                stream.push(&pcm, sink)?;
                continue;
            }
            Input::Boundary(true) => {}
            _ => {
                resampler.flush(&mut pcm);
                stream.push(&pcm, sink)?;
                stream.close_turn(sink)?;
            }
        }
        if sink.is_cancelled() {
            return Ok(());
        }
        match input {
            Input::Boundary(active) => sink.handle_message(WebSocketMessage::Speech {
                active,
                timestamp: current_timestamp(),
            }),
            Input::Language(mode) => {
                stream.mode = mode;
                sink.handle_message(WebSocketMessage::LanguageChanged {
                    lang: stream.mode.name.clone(),
                });
            }
            Input::Drain(_) | Input::Stop => {
                let request = if let Input::Drain(id) = input {
                    Some(id)
                } else {
                    None
                };
                stream.output.finish(request, sink);
                return Ok(());
            }
            Input::Audio(_) => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests;
