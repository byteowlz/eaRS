//! Earlybird's hypothesis can change on each 80 ms step. Keep it confined
//! to Interim until an utterance boundary or the session's terminal barrier.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};

use super::engine::{Engine, EngineKind, EngineSession, queue_command};
use super::local_worker::LocalWorker;
use super::resample::StreamResampler;
use super::{SessionSink, current_timestamp};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};

const RATE: usize = 16_000;
const BLOCK: usize = 1280;
const SEGMENT: usize = 30 * RATE;
const WORKER: &str = include_str!("earlybird_worker.py");

pub(super) struct EarlybirdEngine(LocalWorker);

impl EarlybirdEngine {
    pub(super) fn load() -> Result<Self> {
        let path = |name| -> Result<PathBuf> {
            let path = PathBuf::from(
                std::env::var_os(name)
                    .with_context(|| format!("set {name} for --engine earlybird"))?,
            );
            ensure!(path.is_absolute(), "{name} must be an absolute path");
            Ok(path)
        };
        let python = path("EARS_EARLYBIRD_PYTHON")?;
        let model = path("EARS_EARLYBIRD_MODEL")?;
        let mut command = Command::new(python);
        command
            .args(["-I", "-B", "-c", WORKER])
            .arg(model)
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("TOKENIZERS_PARALLELISM", "false");
        Ok(Self(LocalWorker::start(
            "earlybird",
            &mut command,
            b"EAR1",
        )?))
    }
}

impl Engine for EarlybirdEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Earlybird
    }
    fn label(&self) -> Option<String> {
        Some("Earlybird 29M (English)".into())
    }
    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        let (tx, rx) = bounded(64);
        if !self.0.allocate(sink, move |worker, sink| {
            run_session(sink, rx, |frame| worker.exchange(frame))
        })? {
            return Ok(None);
        }
        Ok(Some(Box::new(Session(tx))))
    }
}

enum Input {
    Audio(Vec<f32>),
    Boundary,
    Drain(u64),
    Stop,
}
struct Session(Sender<Input>);
impl EngineSession for Session {
    fn engine(&self) -> EngineKind {
        EngineKind::Earlybird
    }
    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        if pcm.len() <= 24_000 {
            return queue_command(&self.0, Input::Audio(pcm));
        }
        for chunk in pcm.chunks(24_000) {
            queue_command(&self.0, Input::Audio(chunk.to_vec()))?;
        }
        Ok(())
    }
    fn supports_language(&self) -> bool {
        false
    }
    fn set_language(&self, _: String) -> Result<()> {
        bail!("Earlybird supports English only")
    }
    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        queue_command(&self.0, Input::Boundary)?;
        Ok(true)
    }
    fn supports_ordered_drain(&self) -> bool {
        true
    }
    fn request_drain(&self, id: u64) -> Result<()> {
        ensure!(id != 0, "drain request_id must be nonzero");
        queue_command(&self.0, Input::Drain(id))
    }
    fn request_stop(&self) {
        let _ = queue_command(&self.0, Input::Stop);
    }
}

fn frame(op: u8, pcm: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(5 + pcm.len() * 4);
    bytes.push(op);
    bytes.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    for x in pcm {
        bytes.extend_from_slice(&x.clamp(-1., 1.).to_le_bytes());
    }
    bytes
}

#[derive(Default)]
struct Transcript {
    words: Vec<WordTimestamp>,
    committed: String,
    preview: String,
    samples: usize,
    segment_start: usize,
    audible: bool,
}

impl Transcript {
    fn decode(
        &mut self,
        pcm: &[f32],
        finish: bool,
        sink: &mut SessionSink,
        exchange: &mut impl FnMut(&[u8]) -> Result<String>,
    ) -> Result<()> {
        self.samples += pcm.len();
        self.audible |= pcm.iter().any(|v| v.abs() > 0.0025);
        let prediction = exchange(&frame(if finish { b'F' } else { b'A' }, pcm))?;
        if sink.is_cancelled() {
            return Ok(());
        }
        let text = if self.audible { prediction.trim() } else { "" };
        if finish {
            let start_time = self.segment_start as f64 / RATE as f64;
            for word in text.split_whitespace() {
                if !self.committed.is_empty() {
                    self.committed.push(' ');
                }
                self.committed.push_str(word);
                sink.handle_message(WebSocketMessage::Word {
                    word: word.to_owned(),
                    start_time,
                    end_time: None,
                });
                self.words.push(WordTimestamp {
                    word: word.to_owned(),
                    start_time,
                    end_time: None,
                });
            }
            self.segment_start = self.samples;
            self.audible = false;
        }
        let mut display = self.committed.clone();
        if !finish && !text.is_empty() {
            if !display.is_empty() {
                display.push(' ');
            }
            display.push_str(text);
        }
        if display != self.preview {
            self.preview.clone_from(&display);
            sink.handle_message(WebSocketMessage::Interim { text: display });
        }
        Ok(())
    }
}

fn run_session(
    sink: &mut SessionSink,
    rx: Receiver<Input>,
    mut exchange: impl FnMut(&[u8]) -> Result<String>,
) -> Result<()> {
    let mut resampler = StreamResampler::new(24_000, RATE);
    let mut pending = Vec::new();
    let mut transcript = Transcript::default();
    let requested = loop {
        if sink.is_cancelled() {
            break None;
        }
        let input = match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(input) => input,
            Err(RecvTimeoutError::Disconnected) => break None,
            Err(RecvTimeoutError::Timeout) => continue,
        };
        let boundary = !matches!(input, Input::Audio(_));
        if let Input::Audio(ref pcm) = input {
            resampler.push(pcm, &mut pending);
        }
        if boundary {
            resampler.flush(&mut pending);
        }
        let mut used = 0;
        while pending.len() - used >= BLOCK && !sink.is_cancelled() {
            transcript.decode(&pending[used..used + BLOCK], false, sink, &mut exchange)?;
            used += BLOCK;
            if transcript.samples - transcript.segment_start >= SEGMENT && !sink.is_cancelled() {
                transcript.decode(&[], true, sink, &mut exchange)?;
            }
        }
        pending.drain(..used);
        if sink.is_cancelled() {
            break None;
        }
        if boundary {
            transcript.decode(&pending, true, sink, &mut exchange)?;
            pending.clear();
        }
        if sink.is_cancelled() {
            break None;
        }
        match input {
            Input::Audio(_) => (),
            Input::Boundary => sink.handle_message(WebSocketMessage::Speech {
                active: false,
                timestamp: current_timestamp(),
            }),
            Input::Drain(id) => break Some(Some(id)),
            Input::Stop => break Some(None),
        }
    };
    let Some(requested) = requested else {
        // Reset before releasing the worker to a replacement connection.
        ensure!(
            exchange(&frame(b'X', &[]))?.is_empty(),
            "invalid Earlybird reset response"
        );
        return Ok(());
    };
    sink.handle_message(WebSocketMessage::Final {
        text: transcript.committed,
        words: transcript.words,
    });
    if let Some(request_id) = requested {
        sink.handle_message(WebSocketMessage::Drained { request_id });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use tokio::sync::mpsc;
    use tokio_tungstenite::tungstenite::Message;

    fn messages(rx: &mut mpsc::UnboundedReceiver<Message>) -> Vec<Value> {
        let mut out = Vec::new();
        while let Ok(message) = rx.try_recv() {
            out.push(serde_json::from_str(message.to_text().unwrap()).unwrap());
        }
        out
    }

    #[test]
    fn revised_previews_never_commit_and_drain_appends_the_exact_tail() {
        let (tx, rx) = bounded(8);
        let session = Session(tx);
        assert!(session.request_drain(0).is_err());
        assert!(session.supports_ordered_drain());
        for _ in 0..5 {
            session.send_audio(vec![0.4; 480]).unwrap();
        }
        assert!(session.send_speech_boundary(false).unwrap());
        session.send_audio(vec![0.4; 2400]).unwrap();
        session.request_drain(42).unwrap();
        let (out, mut received) = mpsc::unbounded_channel();
        let mut frames = Vec::new();
        run_session(&mut SessionSink::new(out), rx, |bytes| {
            let n = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
            assert_eq!(bytes.len(), 5 + n * 4);
            frames.push((bytes[0], n));
            Ok(["Wrong", "Open", "Camera", "Calculator"][frames.len() - 1].into())
        })
        .unwrap();
        assert_eq!(
            frames,
            [(b'A', 1280), (b'F', 320), (b'A', 1280), (b'F', 320)]
        );
        let wire = messages(&mut received);
        assert_eq!(wire[0]["type"], "interim");
        assert_eq!(wire[0]["text"], "Wrong");
        assert!(
            wire.iter()
                .any(|v| v["type"] == "interim" && v["text"] == "Open Camera")
        );
        let words: Vec<_> = wire
            .iter()
            .filter(|v| v["type"] == "word")
            .map(|v| v["word"].as_str().unwrap())
            .collect();
        assert_eq!(words, ["Open", "Calculator"]);
        let terminal = &wire[wire.len() - 2..];
        assert_eq!(terminal[0]["type"], "final");
        assert_eq!(terminal[0]["text"], "Open Calculator");
        assert_eq!(terminal[1]["type"], "drained");
        assert_eq!(terminal[1]["request_id"], 42);
    }

    #[test]
    fn cancellation_resets_worker_without_final_or_queued_drain() {
        let (tx, rx) = bounded(3);
        tx.send(Input::Audio(vec![0.3; 4000])).unwrap();
        tx.send(Input::Drain(8)).unwrap();
        let (out, mut received) = mpsc::unbounded_channel();
        let mut sink = SessionSink::new(out);
        let cancel = sink.clone();
        let mut ops = Vec::new();
        run_session(&mut sink, rx, |request| {
            ops.push(request[0]);
            if request[0] == b'A' {
                cancel.cancel_all();
                return Ok("discard".into());
            }
            Ok(String::new())
        })
        .unwrap();
        assert_eq!(ops, b"AX");
        assert!(messages(&mut received).is_empty());
    }

    #[test]
    fn an_incomplete_worker_reply_cannot_acknowledge_a_drain() {
        let (tx, rx) = bounded(3);
        tx.send(Input::Audio(vec![0.25; 160])).unwrap();
        tx.send(Input::Drain(11)).unwrap();
        let (out, mut received) = mpsc::unbounded_channel();
        assert!(run_session(&mut SessionSink::new(out), rx, |_| bail!("read failed")).is_err());
        assert!(messages(&mut received).is_empty());
    }

    #[test]
    fn silence_and_legacy_stop_do_not_invent_transcripts_or_acks() {
        let (tx, rx) = bounded(3);
        tx.send(Input::Audio(vec![0.; 4800])).unwrap();
        tx.send(Input::Stop).unwrap();
        let (out, mut received) = mpsc::unbounded_channel();
        run_session(&mut SessionSink::new(out), rx, |_| Ok("spurious".into())).unwrap();
        let wire = messages(&mut received);
        assert_eq!(wire.len(), 1);
        assert_eq!(wire[0]["type"], "final");
        assert_eq!(wire[0]["text"], "");
    }
}
