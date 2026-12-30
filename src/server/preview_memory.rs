//! Opt-in ORT controls for the existing CPU background replay only. Never
//! change process-wide allocator settings or truncate the final decoder's PCM.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Policy {
    NoArena,
    Lean,
    LeanWindow,
}

impl Policy {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "no-arena" => Ok(Self::NoArena),
            "lean" => Ok(Self::Lean),
            "lean-window" => Ok(Self::LeanWindow),
            _ => bail!("unknown REPLAY_TDT_MEMORY policy"),
        }
    }

    fn config(self, threads: usize) -> parakeet_rs::ExecutionConfig {
        parakeet_rs::ExecutionConfig::default()
            .with_intra_threads(threads)
            .with_custom_configure(move |builder| {
                let cpu = ort::ep::CPU::default()
                    .with_arena_allocator(false)
                    .build()
                    .error_on_failure();
                let builder = builder.with_execution_providers([cpu])?;
                if self == Self::NoArena {
                    return Ok(builder);
                }
                Ok(builder.with_memory_pattern(false)?.with_prepacking(false)?)
            })
    }

    fn prefix(self, audio: &[f32]) -> (&[f32], f64) {
        // Session::padded has already appended the release pad. Keep four
        // seconds of actual input in addition to that pad for a rolling draft.
        let keep = 4 * MODEL_SAMPLE_RATE + (TAIL_PAD_SECS * MODEL_SAMPLE_RATE as f64) as usize;
        let skip = if self == Self::LeanWindow {
            audio.len().saturating_sub(keep)
        } else {
            0
        };
        (&audio[skip..], secs(skip))
    }
}

struct PreviewOnly {
    pool: TdtPool,
    policy: Policy,
}

impl UtteranceDecoder for PreviewOnly {
    fn decode(&self, _: &[f32]) -> Result<Vec<Piece>> {
        bail!("memory probe cannot supply final text")
    }

    fn try_decode(&self, audio: &[f32]) -> Result<Option<Vec<Piece>>> {
        let (prefix, offset) = self.policy.prefix(audio);
        let mut pieces = self.pool.try_decode(prefix)?;
        if let Some(words) = &mut pieces {
            for piece in words {
                piece.start += offset;
                piece.end += offset;
            }
        }
        Ok(pieces)
    }
}

pub(super) fn load(cfg: ParakeetTdtEngineConfig, name: &str) -> Result<ParakeetTdtEngine> {
    let policy = Policy::parse(name)?;
    let dir = cfg.model_dir.as_ref().context("missing local model")?;
    validate_local_model(dir)?;
    let (_, version) = ensure_onnx_runtime()?;
    eprintln!(
        "REPLAY_TDT_MEMORY={name} ORT={version} threads={}",
        cfg.threads
    );
    let model = ParakeetTDT::from_pretrained(dir, Some(policy.config(cfg.threads)))
        .map_err(|err| anyhow!("memory probe model load failed: {err}"))?;
    Ok(ParakeetTdtEngine {
        decoder: Arc::new(PreviewOnly {
            pool: TdtPool {
                instances: vec![Mutex::new(model)],
                next: AtomicUsize::new(0),
            },
            policy,
        }),
        settings: WorkerSettings::from_config(&cfg),
        semaphore: Arc::new(Semaphore::new(1)),
        label: None,
    })
}

#[test]
fn rolling_preview_keeps_tail_pad_and_original_timebase() {
    let mut pcm = vec![0.1; 7 * MODEL_SAMPLE_RATE];
    pcm.resize(pcm.len() + MODEL_SAMPLE_RATE / 2, 0.0);
    let (slice, offset) = Policy::LeanWindow.prefix(&pcm);
    assert_eq!(offset, 3.0);
    assert_eq!(slice, &pcm[3 * MODEL_SAMPLE_RATE..]);
    assert_eq!(slice[4 * MODEL_SAMPLE_RATE - 1], 0.1);
    assert_eq!(slice[4 * MODEL_SAMPLE_RATE], 0.0);
    assert_eq!(Policy::LeanWindow.prefix(&pcm[..FRAME]).1, 0.0);
    for policy in [Policy::Lean, Policy::NoArena] {
        assert_eq!(policy.prefix(&pcm), (pcm.as_slice(), 0.0));
    }
    assert!(Policy::parse("typo").is_err());
}
