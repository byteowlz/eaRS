//! Pinned CPU graph and read-only canonical snapshots. Explicit CLI enrollment is separate.
use super::{Job, LocalConfig};
use crate::speaker_gate::{
    EvidenceProvider,
    fastdiar::{FastdiarProvider, resample},
};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};
use voqx_core::VoiceRegistry;
use voqx_recognition::{
    fastdiar::{FastdiarWindowEncoder, phrase_embedding_space},
    speaker::{SpeakerCalibration, SpeakerMatcher},
    speaker_registry::reference_snapshot,
};

mod enrollment;
pub use enrollment::{
    EnrollmentTarget, Receipt, Reference, enroll, enroll_references, registry_revision,
};
pub mod setup;

pub struct LocalModel {
    provider: FastdiarProvider,
    registry_path: PathBuf,
    registry_digest: [u8; 32],
    invalidated: bool,
}

impl LocalModel {
    pub fn load(config: &LocalConfig) -> Result<Self> {
        config.validate()?;
        ensure!(
            !config.voice_ids.is_empty(),
            "select canonical voice_ids explicitly"
        );
        let paths = config.registry_paths()?;
        let bytes = registry_bytes(&paths.registry_file)?;
        let registry: VoiceRegistry = serde_json::from_slice(&bytes)?;
        ensure!(
            registry.version <= voqx_core::REGISTRY_VERSION,
            "unsupported canonical registry version"
        );
        let registry_digest = Sha256::digest(&bytes).into();
        let space = phrase_embedding_space(
            config.minimum_ms as usize * 16,
            config.maximum_ms as usize * 16,
        )?;
        let ids = config
            .voice_ids
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let snapshot = reference_snapshot(&registry, &space, &ids)?;
        let calibration = if let Some(tuning) = &config.tuning {
            let matcher = SpeakerMatcher::new(snapshot.clone())?;
            Some(SpeakerCalibration {
                id: format!("ears-local-tuning-not-qualified:{}", resample::REVISION),
                reference_revision: matcher.reference_revision().into(),
                minimum_samples: space.minimum_samples,
                maximum_samples: space.maximum_samples,
                confident: tuning.confident,
                tentative: tuning.tentative,
                minimum_margin: tuning.minimum_margin,
                numerical_guard: tuning.numerical_guard,
            })
        } else {
            None
        };
        initialize_runtime(config)?;
        let encoder = FastdiarWindowEncoder::load_phrase(
            &config.model,
            space.minimum_samples,
            space.maximum_samples,
        )?;
        let provider = FastdiarProvider::from_prepared(encoder, snapshot, calibration)
            .map_err(|r| anyhow!("{r:?}"))?;
        let model = Self {
            provider,
            registry_path: paths.registry_file,
            registry_digest,
            invalidated: false,
        };
        ensure!(
            model.registry_unchanged(),
            "registry changed while preparing resources; retry"
        );
        Ok(model)
    }

    /// A local tuning probe only; no ASR admission or instruction decision is returned.
    pub fn evaluate(&mut self, pcm: &[f32]) -> Value {
        let (minimum, _) = self.provider.supported_span();
        self.invalidated |= !self.registry_unchanged();
        let mut result = if self.invalidated {
            json!({"status":"unavailable", "reason":"registry_changed_restart_required", "voice_id":null})
        } else if pcm.len() < minimum {
            json!({"status":"insufficient_audio", "voice_id":null})
        } else {
            match self.provider.observe(pcm, &AtomicBool::new(false)) {
                Ok(evidence) => {
                    json!({"status":evidence.status, "voice_id":evidence.voice_id, "evidence":evidence})
                }
                Err(crate::speaker_gate::Reason::InsufficientAudio) => {
                    json!({"status":"insufficient_audio", "voice_id":null})
                }
                Err(reason) => json!({"status":"unavailable", "reason":reason, "voice_id":null}),
            }
        };
        self.invalidated |= !self.registry_unchanged();
        if self.invalidated {
            result = json!({"status":"unavailable", "reason":"registry_changed_restart_required", "voice_id":null});
        }
        let revision = self.provider.revision();
        result["revision"] =
            json!({"engine":revision.engine, "model":revision.model, "profiles":revision.profiles});
        result["qualification"] = json!("local-tuning-not-qualified");
        result["annotation_only"] = json!(true);
        result["speaker_consistency"] = json!("unsupported");
        result
    }

    fn registry_unchanged(&self) -> bool {
        !self.invalidated
            && registry_bytes(&self.registry_path).is_ok_and(|bytes| {
                let digest: [u8; 32] = Sha256::digest(bytes).into();
                digest == self.registry_digest
            })
    }

    pub(super) fn annotate(&mut self, job: &Job) -> Value {
        let mut result = self.evaluate(&job.pcm);
        if let Some(observation) = result.pointer_mut("/evidence/observation") {
            let length = observation["end_sample"].as_u64().unwrap_or(0);
            let start = job.start_sample * 2 / 3;
            observation["generation"] = json!(job.generation);
            observation["start_sample"] = json!(start);
            observation["end_sample"] = json!(start + length);
        }
        result
    }
}

/// A single bounded read binds parsing and revision to the same canonical bytes.
fn registry_bytes(path: &Path) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path).map_err(anyhow::Error::from)?;
    ensure!(
        file.metadata()?.is_file(),
        "registry must be a regular file"
    );
    let mut bytes = Vec::new();
    file.take(16 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 16 * 1024 * 1024, "registry exceeds 16 MiB");
    Ok(bytes)
}

/// Explicit runtime, then `ORT_DYLIB_PATH`, then the library bundled next to the app.
fn runtime_candidate(config: &LocalConfig) -> Option<PathBuf> {
    config
        .runtime
        .clone()
        .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(Into::into))
        .or_else(|| {
            std::env::current_exe().ok().and_then(|exe| {
                exe.parent().map(|p| {
                    p.join(match std::env::consts::OS {
                        "macos" => "../Frameworks/libonnxruntime.dylib",
                        "windows" => "onnxruntime.dll",
                        _ => "libonnxruntime.so",
                    })
                })
            })
        })
}

/// Coordinate ORT before session creation: missing native libraries are errors, never lazy-load panics.
fn initialize_runtime(config: &LocalConfig) -> Result<()> {
    let path =
        runtime_candidate(config).ok_or_else(|| anyhow!("no trusted ONNX Runtime selected"))?;
    ensure!(
        path.is_absolute() && path.is_file(),
        "ONNX Runtime unavailable; use the bundled app or an explicit trusted runtime path"
    );
    ort::init_from(&path)?.commit();
    Ok(())
}

/// Same mono 24 kHz ingress used by live capture. Reuses voqx's WAV probe contract.
/// No implicit channel choice, rate conversion, truncation or minimum-duration padding.
pub fn read_wav(path: &Path, maximum_ms: u32) -> Result<Vec<f32>> {
    let file = std::fs::File::open(path)?;
    ensure!(
        file.metadata()?.len() <= 2 * 1024 * 1024,
        "WAV exceeds 2 MiB"
    );
    let mut reader = hound::WavReader::new(file)?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1 && spec.sample_rate == 24_000,
        "WAV must be mono 24 kHz; no implicit channel choice or resampling"
    );
    ensure!(
        reader.duration() as usize <= maximum_ms as usize * 24,
        "WAV exceeds selected maximum; never truncating"
    );
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|n| f32::from(n) / 32768.0))
            .collect::<Result<_, _>>()?,
        _ => anyhow::bail!("WAV must be PCM16 or float32"),
    };
    ensure!(samples.iter().all(|s| s.is_finite()), "non-finite PCM");
    Ok(samples)
}
