//! FASTDIAR speaker provider with explicitly selected phrase/window duration bounds.
//!
//! Complements [`super::voqx`], which requires exactly one 10 s WeSpeaker window. A wake
//! word is far shorter than that, so post-wake verification needs a span-agnostic encoder.
//! Profiles are distinct: the engine id, model version and vector dimensions never mix, and
//! an uncalibrated snapshot abstains instead of naming its nearest neighbour.
//!
//! Audio scope is the supplied span, not detected speech. The caller delimits the span
//! (for example from a wake detector); this provider neither runs nor replaces a VAD.

pub(crate) mod resample;

use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicBool, Ordering};

use voqx_core::recognition::{AudioObservation, Recognition, RecognitionStatus};
use voqx_recognition::{
    fastdiar::{FastdiarWindowEncoder, embedding_space, phrase_embedding_space},
    speaker::{
        EmbeddingSpace, ReferenceSnapshot, SpeakerCalibration, SpeakerEmbedding, SpeakerMatcher,
        SpeakerObservation, SpeakerStatus, SpeechActivity, WindowEncoder,
    },
};

use super::{Evidence, Reason, Revision, SpeakerConsistency};

/// Provider rate after resampling from the 24 kHz ASR ingress.
pub const SAMPLE_RATE: usize = 16_000;

/// The live ingress conversion (24 kHz capture to the encoder's 16 kHz), for offline
/// probes that must feed the encoder exactly what live annotation would.
///
/// # Errors
///
/// Returns `ProviderError` if the resampler cannot be built or run.
pub fn ingress_16k(pcm: &[f32]) -> Result<Vec<f32>, Reason> {
    resample::exact_16k(pcm)
}

/// One prepared, owned FASTDIAR recognizer. Nothing is downloaded or persisted.
///
/// The encoder is a type parameter so tests can inject a deterministic one; the default
/// is the pinned ONNX graph.
pub struct FastdiarProvider<E: WindowEncoder = FastdiarWindowEncoder> {
    encoder: E,
    matcher: SpeakerMatcher,
    space: EmbeddingSpace,
}

impl<E: WindowEncoder> std::fmt::Debug for FastdiarProvider<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastdiarProvider")
            .field("engine", &self.space.engine)
            .field("model", &self.space.model_version)
            .finish_non_exhaustive()
    }
}

impl<E: WindowEncoder> FastdiarProvider<E> {
    /// Accept only explicitly prepared resources: a pinned local graph and a read-only
    /// snapshot of canonical profiles, optionally with a caller-declared operating point.
    ///
    /// # Errors
    ///
    /// Returns `IncompatibleModel` when the encoder, snapshot and calibration do not describe
    /// one exact model/preprocessing/reference revision.
    pub fn from_prepared(
        encoder: E,
        snapshot: ReferenceSnapshot,
        calibration: Option<SpeakerCalibration>,
    ) -> Result<Self, Reason> {
        let space = encoder.space().clone();
        let phrase = phrase_embedding_space(space.minimum_samples, space.maximum_samples).ok();
        if snapshot.space != space
            || (space != embedding_space() && phrase.as_ref() != Some(&space))
        {
            return Err(Reason::IncompatibleModel);
        }
        let mut matcher = SpeakerMatcher::new(snapshot).map_err(|_| Reason::IncompatibleModel)?;
        if let Some(calibration) = calibration {
            matcher = matcher
                .with_calibration(calibration)
                .map_err(|_| Reason::IncompatibleModel)?;
        }
        Ok(Self {
            encoder,
            matcher,
            space,
        })
    }

    /// Exact span this provider can evaluate, in 24 kHz ingress samples.
    #[must_use]
    pub fn supported_span(&self) -> (usize, usize) {
        ingress_bounds(&self.space)
    }
}

fn ingress_bounds(space: &EmbeddingSpace) -> (usize, usize) {
    (
        (space.minimum_samples * super::SAMPLE_RATE).div_ceil(SAMPLE_RATE),
        space.maximum_samples * super::SAMPLE_RATE / SAMPLE_RATE,
    )
}

impl<E: WindowEncoder + Send + 'static> super::EvidenceProvider for FastdiarProvider<E> {
    fn revision(&self) -> Revision {
        Revision {
            engine: self.space.engine.clone(),
            model: format!("{}:{}", self.space.model_version, resample::REVISION),
            profiles: format!(
                "{:x}",
                Sha256::digest(format!(
                    "{}:{}",
                    self.matcher.reference_revision(),
                    self.matcher
                        .calibration_revision()
                        .unwrap_or("uncalibrated")
                ))
            ),
        }
    }

    /// A speaker match never authorizes an instruction. Downstream policy stays separate.
    fn instruction_capable(&self) -> bool {
        false
    }

    fn evaluate(&mut self, pcm: &[f32], cancelled: &AtomicBool) -> Result<Evidence, Reason> {
        let evidence = self.observe(pcm, cancelled)?;
        let recognition = to_recognition(&evidence, pcm.len(), pcm.len() * 2 / 3);
        match recognition.status {
            RecognitionStatus::Confident => Ok(Evidence {
                recognition,
                revision: self.revision(),
                covered_samples: pcm.len(),
                speaker_consistency: SpeakerConsistency::Unsupported,
            }),
            RecognitionStatus::Tentative => Err(Reason::Tentative),
            RecognitionStatus::Unknown => Err(Reason::Unknown),
            RecognitionStatus::InsufficientAudio => Err(Reason::InsufficientAudio),
            RecognitionStatus::IncompatibleModel => Err(Reason::IncompatibleModel),
        }
    }
}

impl<E: WindowEncoder> FastdiarProvider<E> {
    /// One-shot annotation, retaining all portable abstention states and diagnostic scores.
    /// The supplied span is caller-delimited speech evidence, not verified speaker purity.
    /// Unlike the instruction adapter, this never flattens ambiguous/uncalibrated outcomes.
    pub fn observe(
        &mut self,
        pcm: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<voqx_recognition::speaker::SpeakerEvidence, Reason> {
        let (minimum, maximum) = self.supported_span();
        if pcm.is_empty()
            || pcm.iter().any(|sample| !sample.is_finite())
            || !(minimum..=maximum).contains(&pcm.len())
        {
            return Err(Reason::UnsupportedCoverage);
        }
        if pcm.iter().all(|sample| *sample == 0.0) {
            return Err(Reason::InsufficientAudio);
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(Reason::Stale);
        }
        let samples = resample::exact_16k(pcm)?;
        if cancelled.load(Ordering::Acquire) {
            return Err(Reason::Stale);
        }
        let embedding = self
            .encoder
            .encode(&samples)
            .map_err(|_| Reason::ProviderError)?;
        if cancelled.load(Ordering::Acquire) {
            return Err(Reason::Stale);
        }
        let observation = SpeakerObservation {
            generation: 1,
            start_sample: 0,
            end_sample: samples.len() as u64,
            activity: SpeechActivity::Speech,
        };
        let evidence = self
            .matcher
            .evaluate(observation, Some(&embedding))
            .map_err(|_| Reason::ProviderError)?;
        Ok(evidence)
    }
}

/// Map portable evidence onto the core recognition record; never invent a candidate.
fn to_recognition(
    evidence: &voqx_recognition::speaker::SpeakerEvidence,
    samples_24k: usize,
    samples_16k: usize,
) -> Recognition {
    let status = match evidence.status {
        SpeakerStatus::Confident => RecognitionStatus::Confident,
        SpeakerStatus::Tentative => RecognitionStatus::Tentative,
        SpeakerStatus::InsufficientAudio => RecognitionStatus::InsufficientAudio,
        SpeakerStatus::IncompatibleModel => RecognitionStatus::IncompatibleModel,
        // Ambiguous, no speech, overlap and uncalibrated evidence all abstain.
        SpeakerStatus::Unknown
        | SpeakerStatus::Uncalibrated
        | SpeakerStatus::Ambiguous
        | SpeakerStatus::NoSpeech
        | SpeakerStatus::Overlap => RecognitionStatus::Unknown,
    };
    let top = evidence.voice_id.as_ref().and_then(|id| {
        evidence
            .candidates
            .iter()
            .find(|candidate| &candidate.voice_id == id)
    });
    Recognition {
        voice_id: evidence.voice_id.clone(),
        display_name: None,
        engine: evidence.space.engine.clone(),
        score: top.map(|candidate| candidate.nearest as f32),
        score_sample: top.map(|candidate| candidate.nearest as f32),
        score_centroid: top.and_then(|candidate| candidate.centroid.map(|value| value as f32)),
        audio: Some(AudioObservation {
            sample_rate: SAMPLE_RATE as u32,
            input_duration_seconds: samples_24k as f64 / super::SAMPLE_RATE as f64,
            observed_duration_seconds: samples_16k as f64 / SAMPLE_RATE as f64,
            minimum_duration_seconds: evidence.space.minimum_samples as f64 / SAMPLE_RATE as f64,
            padded: false,
            truncated: false,
            calibration_band: evidence.calibration_id.clone(),
        }),
        status,
    }
}

/// Build an embedding for tests and diagnostics from a known span.
///
/// # Errors
///
/// Propagates descriptor and vector validation failures.
pub fn embedding(values: Vec<f32>) -> Result<SpeakerEmbedding, Reason> {
    SpeakerEmbedding::new(embedding_space(), values).map_err(|_| Reason::IncompatibleModel)
}
