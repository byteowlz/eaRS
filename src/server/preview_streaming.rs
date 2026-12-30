//! Compare stateful draft engines on one bounded frame queue, never a final route.
use super::*;
use transcribe_cpp::{Backend, ModelOptions, StreamOptions};

pub(super) type Frames = Receiver<(Vec<f32>, Instant, Instant)>;

pub(super) enum Source {
    #[cfg(feature = "moonshine")]
    Tiny(tiny::Pair),
    Nemotron(Model),
}

impl Source {
    pub(super) fn load(mode: &str, _count: usize) -> Result<Option<Self>> {
        match mode {
            #[cfg(feature = "moonshine")]
            "tiny" => Ok(Some(Self::Tiny(tiny::Pair::load(_count)?))),
            "nemo-cpu" | "nemo-auto" => {
                let mut options = ModelOptions::default();
                if mode == "nemo-cpu" {
                    options.backend = Backend::Cpu;
                }
                let model = Model::load_with(local("NEMOTRON_GGUF")?, &options)?;
                let caps = model.capabilities()?;
                eprintln!(
                    "draft={} {} {} rate={} streams={} detect={}",
                    model.arch(),
                    model.variant(),
                    model.backend(),
                    caps.native_sample_rate,
                    caps.supports_streaming,
                    caps.supports_language_detect
                );
                ensure!(
                    model.arch() == "parakeet"
                        && model.variant() == "nemotron-3.5-asr-streaming-0.6b",
                    "wrong preview model"
                );
                ensure!(
                    caps.native_sample_rate as usize == MODEL_SAMPLE_RATE
                        && caps.supports_streaming
                );
                Ok(Some(Self::Nemotron(model)))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn run(&self, id: usize, pcm: &[f32], model: &Model) -> Result<serde_json::Value> {
        std::thread::scope(|scope| {
            // Stateful streaming cannot skip audio. Fail instead of blocking the
            // final or silently discarding an input frame under backpressure.
            let (tx, rx) = bounded(4);
            let worker = scope.spawn(move || self.drafts(id, rx));
            let result = replay(pcm, None, Some(model), None, Playback::Streaming(tx));
            // replay already timed the authoritative final. Join only to collect
            // measurements. No forced preview decode or post-release updates.
            let (language, updates) = worker
                .join()
                .map_err(|_| anyhow!("preview worker panicked"))??;
            let mut row = result?;
            row["updates"] = json!(updates);
            row["preview_language"] = json!(language);
            Ok(row)
        })
    }

    fn drafts(&self, _id: usize, rx: Frames) -> Result<(&str, Vec<(f64, String)>)> {
        match self {
            #[cfg(feature = "moonshine")]
            Self::Tiny(pair) => pair.drafts(_id, rx),
            Self::Nemotron(model) => Ok(("auto", nemotron(model, rx)?)),
        }
    }
}

fn nemotron(model: &Model, rx: Frames) -> Result<Vec<(f64, String)>> {
    let mut session = model.session()?;
    let run = RunOptions {
        language: Some("auto".into()),
        ..Default::default()
    };
    let mut stream = session.stream(&run, &StreamOptions::default())?;
    let mut rate = StreamResampler::new(SERVER_SAMPLE_RATE, MODEL_SAMPLE_RATE);
    let mut pcm = Vec::new();
    collect(rx, |frame| {
        pcm.clear();
        rate.push(frame, &mut pcm);
        stream.feed(&pcm)?;
        Ok(stream.text().display())
    })
}

pub(super) fn collect(
    rx: Frames,
    mut feed: impl FnMut(&[f32]) -> Result<String>,
) -> Result<Vec<(f64, String)>> {
    let mut updates = Vec::new();
    let mut last = String::new();
    for (frame, start, release) in rx {
        if Instant::now() >= release {
            break;
        }
        let text = feed(&frame)?;
        let ready = Instant::now();
        if ready < release && text != last {
            updates.push(((ready - start).as_secs_f64() * 1000.0, text.clone()));
            last = text;
        }
    }
    Ok(updates)
}

#[test]
fn streaming_drafts_revise_without_promoting_or_feeding_late_frames() -> Result<()> {
    let (tx, rx) = bounded(4);
    let start = Instant::now();
    for id in [1.0, 1.0, 2.0] {
        tx.send((vec![id], start, start + Duration::from_secs(3)))?;
    }
    tx.send((vec![3.0], start, start))?;
    drop(tx);
    let rows = collect(rx, |frame| {
        assert_ne!(frame[0], 3.0);
        Ok(frame[0].to_string())
    })?;
    assert_eq!(
        rows.into_iter().map(|(_, text)| text).collect::<Vec<_>>(),
        ["1", "2"]
    );
    Ok(())
}
