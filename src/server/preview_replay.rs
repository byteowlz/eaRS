//! Opt-in, local-only diagnostic. No listener, keyboard, action router or model download.
use super::*;
use anyhow::ensure;
use serde_json::json;
use transcribe_cpp::{Model, RunOptions};

#[path = "preview_memory.rs"]
mod memory;
#[path = "preview_streaming.rs"]
mod streaming;
#[cfg(feature = "moonshine")]
#[path = "preview_tiny.rs"]
mod tiny;
#[path = "preview_worker.rs"]
mod worker;
use worker::{Lane, Worker};

const LIMIT: usize = 20 * SERVER_SAMPLE_RATE;
const FRAME: usize = 1920;

// Unlike a scrolling preview, the final must own every accepted sample. A
// failed or superseded decode is terminal, never a reason to commit a preview.
#[derive(Default)]
struct Take {
    pcm: Vec<f32>,
    rate: Option<StreamResampler>,
    accepted: usize,
}

impl Take {
    fn push(&mut self, frame: &[f32]) -> Result<()> {
        ensure!(
            frame.len() <= LIMIT - self.accepted,
            "utterance exceeds probe limit"
        );
        ensure!(frame.iter().all(|x| x.is_finite()), "nonfinite PCM");
        self.rate
            .get_or_insert_with(|| StreamResampler::new(SERVER_SAMPLE_RATE, MODEL_SAMPLE_RATE))
            .push(frame, &mut self.pcm);
        self.accepted += frame.len();
        Ok(())
    }

    fn finish(mut self, decode: impl FnOnce(&[f32]) -> Result<String>) -> Result<String> {
        ensure!(self.accepted >= SERVER_SAMPLE_RATE / 10, "short take");
        self.rate.as_mut().unwrap().flush(&mut self.pcm);
        ensure!(self.pcm.len() == (self.accepted * MODEL_SAMPLE_RATE).div_ceil(SERVER_SAMPLE_RATE));
        decode(&self.pcm)
    }
}

#[test]
fn full_take_preserves_queued_tail_and_does_not_promote_failed_decodes() -> Result<()> {
    let mut pcm = vec![0.0; FRAME * 2 + 19];
    *pcm.last_mut().unwrap() = 0.9;
    let mut take = Take::default();
    for frame in pcm.chunks(FRAME) {
        take.push(frame)?;
    }
    let mut expected = Vec::new();
    let mut rate = StreamResampler::new(SERVER_SAMPLE_RATE, MODEL_SAMPLE_RATE);
    rate.push(&pcm, &mut expected);
    rate.flush(&mut expected);
    assert!(
        take.finish(|audio| {
            assert_eq!(audio, expected);
            assert!(audio.last().unwrap().abs() > 0.01);
            bail!("synthetic decode failure")
        })
        .is_err()
    );
    assert!(Take::default().push(&vec![0.0; LIMIT + 1]).is_err());
    assert!(Take::default().finish(|_| unreachable!()).is_err());
    Ok(())
}

fn local(key: &str) -> Result<PathBuf> {
    let path = PathBuf::from(std::env::var(key).with_context(|| format!("set {key}"))?);
    ensure!(path.is_absolute() && path.exists(), "missing local {key}");
    Ok(path)
}

fn load_final(key: &str) -> Result<Model> {
    let model = Model::load(local(key)?)?;
    let expected = if key == "COHERE_GGUF" {
        "cohere_v2"
    } else {
        "parakeet"
    };
    ensure!(model.arch() == expected, "wrong final architecture");
    let caps = model.capabilities()?;
    eprintln!(
        "{key}: {} {} max_ms={}",
        model.arch(),
        model.backend(),
        caps.max_audio_ms
    );
    ensure!(caps.native_sample_rate as usize == MODEL_SAMPLE_RATE);
    ensure!(caps.max_audio_ms == 0 || caps.max_audio_ms >= 20_000);
    Ok(model)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn push_preview(
    session: &mut Session<'_>,
    lane: Option<&Lane<'_>>,
    sink: &mut SessionSink,
    clock: (Instant, Instant),
    updates: &mut Vec<(f64, String)>,
) -> Result<()> {
    let (start, release) = clock;
    if let Some(lane) = lane {
        return lane.tick(session, start, release, updates);
    }
    if session.interim_due() {
        let before = session.last_interim.clone();
        session.interim(sink);
        if session.last_interim != before {
            updates.push((ms(start), session.last_interim.clone().unwrap_or_default()));
        }
    }
    Ok(())
}

enum Playback {
    Burst,
    Paced,
    Streaming(Sender<(Vec<f32>, Instant, Instant)>),
}

impl Playback {
    fn pace_frame(&self, start: Instant, samples: usize) -> Duration {
        let at = Duration::from_secs_f64(samples as f64 / SERVER_SAMPLE_RATE as f64);
        if !matches!(self, Self::Burst) {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
        }
        at
    }

    fn send_prefix(&self, frame: &[f32], start: Instant, release: Instant) -> Result<()> {
        if let Self::Streaming(tx) = self {
            if Instant::now() < release {
                tx.try_send((frame.to_vec(), start, release))
                    .context("streaming preview queue stalled")?;
            }
        }
        Ok(())
    }
}

fn replay(
    pcm: &[f32],
    tdt: Option<&ParakeetTdtEngine>,
    model: Option<&Model>,
    lane: Option<Lane<'_>>,
    playback: Playback,
) -> Result<serde_json::Value> {
    ensure!((FRAME * 2..=LIMIT).contains(&pcm.len()) && pcm.iter().all(|s| s.is_finite()));
    let mut preview = tdt.map(|e| Session::new(e.decoder.as_ref(), e.settings.clone()));
    let offline = model.map(Model::session).transpose()?;
    let mut take = Take::default();
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let mut sink = SessionSink::new(tx);
    let mut revisions = Vec::new();
    let paced = !matches!(playback, Playback::Burst);
    let start = Instant::now();
    // The final 80 ms are queued at synthetic release, not extra silence.
    let (prefix, tail) = pcm.split_at(pcm.len() - FRAME);
    let scheduled =
        start + Duration::from_secs_f64(prefix.len() as f64 / SERVER_SAMPLE_RATE as f64);
    for (i, frame) in prefix.chunks(FRAME).enumerate() {
        let at = playback.pace_frame(start, ((i + 1) * FRAME).min(prefix.len()));
        if offline.is_some() {
            take.push(frame)?;
        }
        playback.send_prefix(frame, start, scheduled)?;
        if let Some(s) = &mut preview {
            s.push_audio(frame);
            if paced && (lane.is_some() || start.elapsed() < at + Duration::from_millis(160)) {
                push_preview(
                    s,
                    lane.as_ref(),
                    &mut sink,
                    (start, scheduled),
                    &mut revisions,
                )?;
            }
        }
    }
    // Do not start the release clock *after* a blocking interim. Its overrun
    // matters even when no revision was emitted.
    let drain = Instant::now();
    let release = if paced { scheduled } else { drain };
    drop(lane);
    let text = if let Some(mut session) = offline {
        // Never feed preview output or its padded/trimmed audio to the final.
        take.push(tail)?;
        take.finish(|audio| Ok(session.run(audio, &RunOptions::default())?.text))?
    } else {
        let mut s = preview.context("no decoder")?;
        s.push_audio(tail);
        s.commit(&mut sink)?;
        s.committed_text()
    };
    let ready = Instant::now();
    Ok(json!({
        "tail_to_text_ms":ready.duration_since(drain).as_secs_f64() * 1000.0,
        "release_to_text_ms":ready.duration_since(release).as_secs_f64() * 1000.0,
        "text":text, "updates":revisions
    }))
}

fn load_tdt(mode: &str) -> Result<Option<ParakeetTdtEngine>> {
    let policy = std::env::var_os("REPLAY_TDT_MEMORY");
    ensure!(
        policy.is_none() || mode == "background",
        "memory controls require background mode"
    );
    if !matches!(mode, "tdt" | "dual" | "background") {
        return Ok(None);
    }
    let cfg = ParakeetTdtEngineConfig {
        model_dir: Some(local("PARAKEET_ONNX")?),
        cpu: true,
        threads: 4,
        endpoint_silence_ms: 0,
        ..Default::default()
    };
    match policy {
        Some(name) => memory::load(cfg, name.to_str().context("invalid memory control")?).map(Some),
        None => ParakeetTdtEngine::load(cfg, 1).map(Some),
    }
}

fn fixture(root: &Path, id: usize) -> Result<Vec<f32>> {
    let file = root.join(format!("{id}.f32"));
    ensure!(file.metadata()?.len() <= (4 * LIMIT) as u64);
    let bytes = std::fs::read(file)?;
    ensure!(bytes.len() % 4 == 0);
    Ok(bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

#[test]
#[ignore = "requires explicit local models and approved 24 kHz mono float fixtures"]
fn local_preview_replay() -> Result<()> {
    let mode = std::env::var("REPLAY_MODE")?;
    let root = local("REPLAY_DIR")?;
    let count: usize = std::env::var("REPLAY_COUNT")?.parse()?;
    ensure!((1..=8).contains(&count));
    let start = Instant::now();
    let model = match mode.as_str() {
        #[cfg(feature = "moonshine")]
        "tiny" => Some(load_final("COHERE_GGUF")?),
        "tdt" => None,
        "dual" | "background" | "cohere" | "nemo-cpu" | "nemo-auto" => {
            Some(load_final("COHERE_GGUF")?)
        }
        "gguf" => Some(load_final("PARAKEET_GGUF")?),
        _ => bail!("unknown mode"),
    };
    let tdt = load_tdt(&mode)?;
    let mut worker = if mode == "background" {
        Some(Worker::start(
            tdt.as_ref().context("missing preview")?.decoder.clone(),
        ))
    } else {
        None
    };
    let streaming = streaming::Source::load(&mode, count)?;
    eprintln!("load_ms={:.2}", ms(start));
    for i in 0..=count {
        let id = i.saturating_sub(1);
        let pcm = fixture(&root, id)?;
        let clock = if i == 0 {
            Playback::Burst
        } else {
            Playback::Paced
        };
        let lane = worker.as_mut().map(Worker::begin);
        let result = match &streaming {
            Some(source) if i > 0 => {
                source.run(id, &pcm, model.as_ref().context("missing final")?)?
            }
            _ => replay(&pcm, tdt.as_ref(), model.as_ref(), lane, clock)?,
        };
        println!(
            "REPLAY {}",
            json!({"id":id,"cold":i==0,"mode":mode,"samples":pcm.len(),"result":result})
        );
    }
    if let Some(worker) = worker {
        worker.shutdown()?;
    }
    Ok(())
}
