//! Utterance-level inference in the local Cohere Redux reference worker.

use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};

use super::engine::{Engine, EngineKind, EngineSession, queue_command};
use super::local_worker::{LocalWorker, Worker};
use super::resample::StreamResampler;
use super::{SessionSink, current_timestamp};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};

const INPUT_RATE: usize = 24_000;
const MODEL_RATE: usize = 16_000;
const MAX_SAMPLES: usize = MODEL_RATE * 30;
const MIN_SAMPLES: usize = MODEL_RATE / 10;
const LANGUAGES: &[&str] = &[
    "auto", "en", "es", "fr", "de", "it", "pt", "nl", "pl", "el", "zh", "ja", "ko", "vi", "ar",
];

impl Worker {
    fn decode(&mut self, pcm: &[f32], lang: &str) -> Result<String> {
        let mut request = Vec::with_capacity(5 + lang.len() + pcm.len() * 4);
        request.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        request.push(lang.len() as u8);
        request.extend_from_slice(lang.as_bytes());
        for &sample in pcm {
            request.extend_from_slice(&sample.to_le_bytes());
        }
        self.exchange(&request)
    }
}

pub(super) struct ReduxEngine(LocalWorker);

impl ReduxEngine {
    pub(super) fn load(command: &[String]) -> Result<Self> {
        let (program, args) = command
            .split_first()
            .context("cohere-redux needs [cohere_redux].command; see docs/cohere-redux.md")?;
        Ok(Self(LocalWorker::start(
            "cohere-redux",
            Command::new(program).args(args),
            b"CNR1",
        )?))
    }
}

impl Engine for ReduxEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::CohereRedux
    }

    fn label(&self) -> Option<String> {
        Some("Cohere Nano Redux (step 22000)".into())
    }

    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        let (tx, rx) = bounded(64);
        if !self
            .0
            .allocate(sink, move |worker, sink| run_session(worker, sink, rx))?
        {
            return Ok(None);
        }
        Ok(Some(Box::new(ReduxSession(tx))))
    }
}

enum Input {
    Audio(Vec<f32>),
    Language(&'static str),
    Boundary,
    Drain(u64),
    Stop,
}

struct ReduxSession(Sender<Input>);

fn language_code(value: &str) -> Result<&'static str> {
    let primary = value.split(['-', '_']).next().unwrap_or_default();
    LANGUAGES
        .iter()
        .copied()
        .find(|code| code.eq_ignore_ascii_case(primary))
        .with_context(|| format!("unsupported Cohere Redux language {value:?}"))
}

impl EngineSession for ReduxSession {
    fn engine(&self) -> EngineKind {
        EngineKind::CohereRedux
    }
    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        queue_command(&self.0, Input::Audio(pcm))
    }
    fn set_language(&self, lang: String) -> Result<()> {
        queue_command(&self.0, Input::Language(language_code(&lang)?))
    }
    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        queue_command(&self.0, Input::Boundary).map(|()| true)
    }
    fn supports_ordered_drain(&self) -> bool {
        true
    }
    fn request_drain(&self, id: u64) -> Result<()> {
        ensure!(id != 0, "drain request_id must be nonzero");
        queue_command(&self.0, Input::Drain(id))
    }
    fn request_stop(&self) {
        if let Err(err) = queue_command(&self.0, Input::Stop) {
            eprintln!("[cohere-redux] could not queue session stop: {err:#}");
        }
    }
    fn supports_language(&self) -> bool {
        true
    }
    fn languages(&self) -> Vec<String> {
        LANGUAGES.iter().map(|&code| code.into()).collect()
    }
    fn initial_language(&self) -> Option<String> {
        Some("auto".into())
    }
}

struct Utterance {
    resampler: StreamResampler,
    pending: Vec<f32>,
    words: Vec<WordTimestamp>,
    lang: &'static str,
    samples_done: usize,
}

impl Utterance {
    fn decode(
        &mut self,
        worker: &mut Worker,
        sink: &mut SessionSink,
        finalize: bool,
    ) -> Result<()> {
        if finalize {
            self.resampler.flush(&mut self.pending);
        }
        let mut used = 0;
        while self.pending.len() - used >= MAX_SAMPLES || (finalize && used < self.pending.len()) {
            if sink.is_cancelled() {
                break;
            }
            let end = (used + MAX_SAMPLES).min(self.pending.len());
            let pcm = &self.pending[used..end];
            let start_time = self.samples_done as f64 / MODEL_RATE as f64;
            if pcm.len() >= MIN_SAMPLES {
                let text = worker.decode(pcm, self.lang)?;
                if sink.is_cancelled() {
                    break;
                }
                for word in text.split_whitespace() {
                    let word = word.to_owned();
                    sink.handle_message(WebSocketMessage::Word {
                        word: word.clone(),
                        start_time,
                        end_time: None,
                    });
                    self.words.push(WordTimestamp {
                        word,
                        start_time,
                        end_time: None,
                    });
                }
            }
            self.samples_done += pcm.len();
            used = end;
        }
        self.pending.drain(..used);
        Ok(())
    }
}

fn run_session(worker: &mut Worker, sink: &mut SessionSink, rx: Receiver<Input>) -> Result<()> {
    let mut utterance = Utterance {
        resampler: StreamResampler::new(INPUT_RATE, MODEL_RATE),
        pending: Vec::new(),
        words: Vec::new(),
        lang: "auto",
        samples_done: 0,
    };
    let requested = loop {
        if sink.is_cancelled() {
            return Ok(());
        }
        let input = match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(input) => input,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => continue,
        };
        match input {
            Input::Audio(mut pcm) => {
                for sample in &mut pcm {
                    *sample = if sample.is_finite() {
                        sample.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
                utterance.resampler.push(&pcm, &mut utterance.pending);
                utterance.decode(worker, sink, false)?;
            }
            Input::Boundary => {
                utterance.decode(worker, sink, true)?;
                sink.handle_message(WebSocketMessage::Speech {
                    active: false,
                    timestamp: current_timestamp(),
                });
            }
            Input::Language(next) => {
                utterance.decode(worker, sink, true)?;
                utterance.lang = next;
                sink.handle_message(WebSocketMessage::LanguageChanged { lang: next.into() });
            }
            Input::Drain(id) => break Some(id),
            Input::Stop => break None,
        }
    };
    utterance.decode(worker, sink, true)?;
    if sink.is_cancelled() {
        return Ok(());
    }
    sink.handle_message(WebSocketMessage::Final {
        text: utterance
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        words: utterance.words,
    });
    if let Some(request_id) = requested {
        sink.handle_message(WebSocketMessage::Drained { request_id });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_language_hints_without_guessing_an_unsupported_language() {
        assert_eq!(language_code("de-DE").unwrap(), "de");
        assert_eq!(language_code("EN_us").unwrap(), "en");
        assert_eq!(language_code("auto").unwrap(), "auto");
        assert!(language_code("sv-SE").is_err());
    }
}
