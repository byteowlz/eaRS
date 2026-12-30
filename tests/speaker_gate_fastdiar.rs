//! FASTDIAR provider contract. Deterministic encoder; no speaker accuracy is claimed.
#![cfg(feature = "speaker-fastdiar")]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use ears::speaker_gate::{EvidenceProvider, Reason, fastdiar::FastdiarProvider};
use voqx_recognition::{
    fastdiar::{ENGINE_ID, FastdiarWindowEncoder, embedding_space, phrase_embedding_space},
    speaker::{
        EmbeddingSpace, ReferenceSnapshot, ReferenceVoice, SpeakerCalibration, SpeakerEmbedding,
        SpeakerError, SpeakerResult, WindowEncoder,
    },
};

const RATE_24K: usize = 24_000;

/// Deterministic stand-in: the first two unit directions identify the two test voices.
#[derive(Debug)]
struct FakeEncoder {
    space: EmbeddingSpace,
    fail: bool,
    calls: usize,
    last_samples: Arc<AtomicUsize>,
    cancel_after: Option<Arc<AtomicBool>>,
    values: Option<Vec<f32>>,
}

impl FakeEncoder {
    fn new(fail: bool) -> Self {
        Self {
            space: embedding_space(),
            fail,
            calls: 0,
            last_samples: Arc::new(AtomicUsize::new(0)),
            cancel_after: None,
            values: None,
        }
    }
}

impl WindowEncoder for FakeEncoder {
    fn space(&self) -> &EmbeddingSpace {
        &self.space
    }
    fn encode(&mut self, samples: &[f32]) -> SpeakerResult<SpeakerEmbedding> {
        self.calls += 1;
        self.last_samples.store(samples.len(), Ordering::Release);
        if let Some(cancel) = &self.cancel_after {
            cancel.store(true, Ordering::Release);
        }
        if self.fail {
            return Err(SpeakerError::Backend("injected".into()));
        }
        let positive = samples.first().copied().unwrap_or(0.0) > 0.0;
        let vector = (0..192)
            .map(|i| match (positive, i) {
                (true, 0) | (false, 1) => 1.0,
                _ => 0.0,
            })
            .collect();
        SpeakerEmbedding::new(self.space.clone(), self.values.clone().unwrap_or(vector))
    }
}

fn snapshot() -> ReferenceSnapshot {
    snapshot_in(embedding_space())
}

fn snapshot_in(space: EmbeddingSpace) -> ReferenceSnapshot {
    ReferenceSnapshot {
        space,
        voices: vec![
            ReferenceVoice {
                voice_id: "vox-fixture-a".into(),
                embeddings: vec![unit(0)],
            },
            ReferenceVoice {
                voice_id: "vox-fixture-b".into(),
                embeddings: vec![unit(1)],
            },
        ],
    }
}

fn unit(index: usize) -> Vec<f32> {
    (0..192)
        .map(|i| if i == index { 1.0 } else { 0.0 })
        .collect()
}

fn calibration(snapshot: &ReferenceSnapshot, confident: f64) -> SpeakerCalibration {
    let probe =
        voqx_recognition::speaker::SpeakerMatcher::new(snapshot.clone()).expect("fixture snapshot");
    SpeakerCalibration {
        id: "fixture-only".into(),
        reference_revision: probe.reference_revision().into(),
        minimum_samples: snapshot.space.minimum_samples,
        maximum_samples: snapshot.space.maximum_samples,
        confident,
        tentative: 0.4,
        minimum_margin: 0.05,
        numerical_guard: 0.001,
    }
}

/// 24 kHz PCM whose first sample selects the fake voice; never silent.
fn pcm(samples: usize, positive: bool) -> Vec<f32> {
    let mut pcm = vec![0.0; samples];
    pcm[0] = if positive { 0.5 } else { -0.5 };
    pcm[samples / 2] = 0.25;
    pcm
}

fn provider(calibrated: bool, fail: bool) -> FastdiarProvider<FakeEncoder> {
    let snapshot = snapshot();
    let policy = calibrated.then(|| calibration(&snapshot, 0.9));
    FastdiarProvider::from_prepared(FakeEncoder::new(fail), snapshot, policy)
        .expect("fixture provider")
}

#[test]
fn raw_annotation_keeps_uncalibrated_ambiguous_and_tentative_states_without_forced_names() {
    use voqx_recognition::speaker::SpeakerStatus;
    let input = pcm(48_000, true);
    let cancel = AtomicBool::new(false);
    let uncalibrated = provider(false, false).observe(&input, &cancel).unwrap();
    assert_eq!(uncalibrated.status, SpeakerStatus::Uncalibrated);
    assert!(uncalibrated.voice_id.is_none());
    assert!(!uncalibrated.candidates.is_empty());
    let mut references = snapshot();
    references.voices[1].embeddings = vec![unit(0)];
    let policy = calibration(&references, 0.9);
    let mut ambiguous =
        FastdiarProvider::from_prepared(FakeEncoder::new(false), references, Some(policy)).unwrap();
    let evidence = ambiguous.observe(&input, &cancel).unwrap();
    assert_eq!(evidence.status, SpeakerStatus::Ambiguous);
    assert!(evidence.voice_id.is_none());
    let references = snapshot();
    let policy = calibration(&references, 0.9);
    let mut encoder = FakeEncoder::new(false);
    let mut values = vec![0.0; 192];
    values[0] = 0.7;
    values[2] = (1.0_f32 - 0.49).sqrt();
    encoder.values = Some(values);
    let mut tentative = FastdiarProvider::from_prepared(encoder, references, Some(policy)).unwrap();
    let evidence = tentative.observe(&input, &cancel).unwrap();
    assert_eq!(evidence.status, SpeakerStatus::Tentative);
    assert!(evidence.voice_id.is_none());
    assert!(!tentative.instruction_capable());
}

#[test]
fn span_contract_is_the_pinned_fastdiar_profile() {
    assert_eq!(embedding_space().engine, ENGINE_ID);
    assert_eq!(embedding_space().dimensions, 192);
    // 1.52 s floor and 10 s ceiling, converted to the 24 kHz ingress clock.
    assert_eq!(provider(true, false).supported_span(), (36_480, 240_000));
}

#[test]
fn revision_carries_engine_model_and_reference_fingerprint() {
    let revision = provider(true, false).revision();
    assert_eq!(revision.engine, ENGINE_ID);
    assert!(revision.model.starts_with("cold80-mean-f64-l2-f32-v1:"));
    assert_eq!(revision.profiles.len(), 64);
    assert!(!provider(true, false).instruction_capable());
}

#[test]
fn wrong_space_or_calibration_is_incompatible() {
    let mut other = snapshot();
    other.space.model_version.push_str("-other");
    assert!(matches!(
        FastdiarProvider::from_prepared(FakeEncoder::new(false), other, None),
        Err(Reason::IncompatibleModel)
    ));
    let snapshot = snapshot();
    let mut policy = calibration(&snapshot, 0.9);
    policy.reference_revision = "0".repeat(64);
    assert!(matches!(
        FastdiarProvider::from_prepared(FakeEncoder::new(false), snapshot, Some(policy)),
        Err(Reason::IncompatibleModel)
    ));
}

#[test]
fn unsupported_spans_nonfinite_and_silence_never_reach_the_encoder() {
    let mut provider = provider(true, false);
    let cancelled = AtomicBool::new(false);
    for pcm in [vec![0.1; 36_479], vec![0.1; 240_001], Vec::new()] {
        assert!(matches!(
            provider.evaluate(&pcm, &cancelled),
            Err(Reason::UnsupportedCoverage)
        ));
    }
    let mut nonfinite = pcm(38_400, true);
    nonfinite[10] = f32::NAN;
    assert!(matches!(
        provider.evaluate(&nonfinite, &cancelled),
        Err(Reason::UnsupportedCoverage)
    ));
    assert!(matches!(
        provider.evaluate(&vec![0.0; 38_400], &cancelled),
        Err(Reason::InsufficientAudio)
    ));
}

#[test]
fn cancellation_is_fenced_before_and_after_inference() {
    let mut provider = provider(true, false);
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        provider.evaluate(&pcm(38_400, true), &cancelled),
        Err(Reason::Stale)
    ));
    let cancelled = AtomicBool::new(false);
    assert!(provider.evaluate(&pcm(38_400, true), &cancelled).is_ok());
}

#[test]
fn uncalibrated_evidence_abstains_instead_of_naming_a_neighbour() {
    let mut provider = provider(false, false);
    assert!(matches!(
        provider.evaluate(&pcm(38_400, true), &AtomicBool::new(false)),
        Err(Reason::Unknown)
    ));
}

#[test]
fn calibrated_evidence_names_the_reference_and_reports_scope() {
    let mut provider = provider(true, false);
    let audio = pcm(38_400, true);
    let evidence = provider
        .evaluate(&audio, &AtomicBool::new(false))
        .expect("confident fixture");
    assert_eq!(
        evidence.recognition.voice_id.as_deref(),
        Some("vox-fixture-a")
    );
    assert_eq!(evidence.revision, provider.revision());
    assert_eq!(evidence.covered_samples, audio.len());
    let audio = evidence.recognition.audio.as_ref().expect("scope");
    assert_eq!(audio.sample_rate, 16_000);
    assert!(!audio.padded && !audio.truncated);
    assert!(evidence.recognition.score.is_some_and(|score| score > 0.99));

    let other = provider
        .evaluate(&pcm(38_400, false), &AtomicBool::new(false))
        .expect("confident fixture");
    assert_eq!(other.recognition.voice_id.as_deref(), Some("vox-fixture-b"));
}

#[test]
fn backend_failure_is_an_error_not_negative_evidence() {
    let mut provider = provider(true, true);
    assert!(matches!(
        provider.evaluate(&pcm(38_400, true), &AtomicBool::new(false)),
        Err(Reason::ProviderError)
    ));
}

#[test]
fn spans_below_the_native_floor_are_rejected_above_it_accepted() {
    // The native cold-window profile needs 1.52 s: a wake word plus the start of a follow-up
    // utterance fits, a bare ~0.8 s wake word does not (variable spans are separate work).
    let mut provider = provider(true, false);
    assert!(matches!(
        provider.evaluate(&pcm(23_000, true), &AtomicBool::new(false)),
        Err(Reason::UnsupportedCoverage)
    ));
    let observed = pcm(38_400, true);
    let evidence = provider
        .evaluate(&observed, &AtomicBool::new(false))
        .expect("1.6 s span");
    let audio = evidence.recognition.audio.as_ref().expect("scope");
    assert_eq!(audio.input_duration_seconds, 1.6);
    assert_eq!(audio.observed_duration_seconds, 1.6);
    assert!(evidence.covered_samples == observed.len());
}

#[test]
#[ignore = "requires VOQX_FASTDIAR_MODEL pointing at the pinned local ONNX graph"]
fn real_graph_scores_a_synthetic_reference() -> anyhow::Result<()> {
    let model = std::env::var_os("VOQX_FASTDIAR_MODEL").expect("explicit local graph path");
    let encoder = FastdiarWindowEncoder::load(std::path::Path::new(&model))
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let reference = encoder.space().clone();
    // A single self-comparison only proves the graph runs and vectors normalize; it is not
    // speaker accuracy evidence and would not justify a threshold.
    let reference_tone: Vec<f32> = (0..25_600).map(|i| 0.1 * (i as f32 / 7.0).sin()).collect();
    let tone: Vec<f32> = (0..38_400).map(|i| 0.1 * (i as f32 / 10.5).sin()).collect();
    let mut encoder = encoder;
    let vector = encoder
        .encode(&reference_tone)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let snapshot = ReferenceSnapshot {
        space: reference.clone(),
        voices: vec![ReferenceVoice {
            voice_id: "vox-self".into(),
            embeddings: vec![vector.values().to_vec()],
        }],
    };
    let mut provider = FastdiarProvider::from_prepared(encoder, snapshot, None)
        .map_err(|_| anyhow::anyhow!("incompatible prepared resources"))?;
    assert_eq!(provider.revision().engine, ENGINE_ID);
    // Uncalibrated by construction: the graph runs, and it must abstain.
    assert!(matches!(
        provider.evaluate(&tone, &AtomicBool::new(false)),
        Err(Reason::Unknown)
    ));
    Ok(())
}

fn phrase_encoder(minimum: usize, maximum: usize) -> FakeEncoder {
    FakeEncoder {
        space: phrase_embedding_space(minimum, maximum).expect("phrase fixture space"),
        values: Some(unit(0)),
        ..FakeEncoder::new(false)
    }
}

#[test]
fn selected_phrase_bounds_are_used_at_ingress_and_after_exact_resampling() {
    let encoder = phrase_encoder(4800, 12_800); // 300–800 ms, not the legacy floor.
    let seen = encoder.last_samples.clone();
    let bank = snapshot_in(encoder.space.clone());
    let policy = calibration(&bank, 0.9);
    let mut provider = FastdiarProvider::from_prepared(encoder, bank, Some(policy)).unwrap();
    assert_eq!(provider.supported_span(), (7200, 19_200));
    let cancelled = AtomicBool::new(false);
    for rejected in [7199, 19_201] {
        assert!(matches!(
            provider.evaluate(&pcm(rejected, true), &cancelled),
            Err(Reason::UnsupportedCoverage)
        ));
        assert_eq!(seen.load(Ordering::Acquire), 0);
    }
    for count in [7200, 7201, 14_400, 19_200] {
        let evidence = provider
            .evaluate(&pcm(count, true), &cancelled)
            .expect("selected short phrase");
        assert_eq!(seen.load(Ordering::Acquire), count * 2 / 3);
        assert_eq!(evidence.covered_samples, count);
        assert_eq!(
            evidence.recognition.voice_id.as_deref(),
            Some("vox-fixture-a")
        );
        let audio = evidence.recognition.audio.unwrap();
        assert_eq!(audio.minimum_duration_seconds, 0.3);
        assert_eq!(audio.input_duration_seconds, count as f64 / 24_000.0);
        assert_eq!(
            audio.observed_duration_seconds,
            (count * 2 / 3) as f64 / 16_000.0
        );
        assert!(!audio.padded && !audio.truncated);
    }
}

#[test]
fn odd_profile_bounds_round_conservatively_in_the_source_clock() {
    let encoder = phrase_encoder(4801, 9599);
    let bank = snapshot_in(encoder.space.clone());
    let policy = calibration(&bank, 0.9);
    let mut provider = FastdiarProvider::from_prepared(encoder, bank, Some(policy)).unwrap();
    assert_eq!(provider.supported_span(), (7202, 14_398));
    for count in [7202, 14_398] {
        assert!(
            provider
                .evaluate(&pcm(count, true), &AtomicBool::new(false))
                .is_ok()
        );
    }
    for count in [7201, 14_399] {
        assert!(matches!(
            provider.evaluate(&pcm(count, true), &AtomicBool::new(false)),
            Err(Reason::UnsupportedCoverage)
        ));
    }
}

#[test]
fn short_phrase_policy_is_optional_and_strictness_changes_revision() {
    let space = phrase_embedding_space(4800, 12_800).unwrap();
    let mut revisions = Vec::new();
    for threshold in [None, Some(0.7), Some(0.9)] {
        let mut encoder = phrase_encoder(4800, 12_800);
        let mut values = vec![0.0; 192];
        values[0] = 0.8;
        values[1] = 0.6;
        encoder.values = Some(values);
        let bank = snapshot_in(space.clone());
        let policy = threshold.map(|value| calibration(&bank, value));
        let mut provider = FastdiarProvider::from_prepared(encoder, bank, policy).unwrap();
        revisions.push(provider.revision());
        let result = provider.evaluate(&pcm(7200, true), &AtomicBool::new(false));
        match threshold {
            None => assert!(matches!(result, Err(Reason::Unknown))),
            Some(value) if value < 0.8 => assert_eq!(
                result.unwrap().recognition.voice_id.as_deref(),
                Some("vox-fixture-a")
            ),
            _ => assert!(matches!(result, Err(Reason::Tentative))),
        }
        assert!(!provider.instruction_capable());
    }
    assert_ne!(revisions[0], revisions[1]);
    assert_ne!(revisions[1], revisions[2]);
}

#[test]
fn phrase_band_model_reference_and_policy_mismatches_fail_closed() {
    let bank = snapshot_in(phrase_embedding_space(4800, 12_800).unwrap());
    let old_policy = calibration(&bank, 0.9);
    for encoder in [FakeEncoder::new(false), phrase_encoder(9600, 12_800)] {
        assert!(matches!(
            FastdiarProvider::from_prepared(encoder, bank.clone(), None),
            Err(Reason::IncompatibleModel)
        ));
    }
    let mut tampered = phrase_encoder(4800, 12_800);
    tampered.space.model_version.push_str(":other");
    let tampered_bank = snapshot_in(tampered.space.clone());
    assert!(matches!(
        FastdiarProvider::from_prepared(tampered, tampered_bank, None),
        Err(Reason::IncompatibleModel)
    ));
    let other = phrase_encoder(9600, 12_800);
    let changed_bank = snapshot_in(other.space.clone());
    assert!(matches!(
        FastdiarProvider::from_prepared(other, changed_bank, Some(old_policy)),
        Err(Reason::IncompatibleModel)
    ));
}

#[test]
fn cancellation_after_short_phrase_inference_never_returns_a_name() {
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut encoder = phrase_encoder(4800, 12_800);
    encoder.cancel_after = Some(cancelled.clone());
    let seen = encoder.last_samples.clone();
    let bank = snapshot_in(encoder.space.clone());
    let policy = calibration(&bank, 0.9);
    let mut provider = FastdiarProvider::from_prepared(encoder, bank, Some(policy)).unwrap();
    assert!(matches!(
        provider.evaluate(&pcm(7200, true), &cancelled),
        Err(Reason::Stale)
    ));
    assert_eq!(seen.load(Ordering::Acquire), 4800);
}

#[test]
#[ignore = "requires explicit VOQX_FASTDIAR_MODEL and compatible ORT_DYLIB_PATH; no microphone"]
fn real_graph_runs_selected_short_phrase_band_in_ears() -> anyhow::Result<()> {
    let model = std::env::var_os("VOQX_FASTDIAR_MODEL").expect("explicit graph path");
    let mut encoder =
        FastdiarWindowEncoder::load_phrase(std::path::Path::new(&model), 4800, 12_800)?;
    let reference: Vec<f32> = (0..4800).map(|i| 0.1 * (i as f32 / 7.0).sin()).collect();
    let vector = encoder.encode(&reference)?;
    let bank = ReferenceSnapshot {
        space: encoder.space().clone(),
        voices: vec![ReferenceVoice {
            voice_id: "vox-generated-signal".into(),
            embeddings: vec![vector.values().to_vec()],
        }],
    };
    let mut provider = FastdiarProvider::from_prepared(encoder, bank, None)
        .map_err(|_| anyhow::anyhow!("prepared provider"))?;
    for count in [7200, 14_400, 19_200] {
        let signal: Vec<f32> = (0..count).map(|i| 0.1 * (i as f32 / 10.5).sin()).collect();
        assert!(matches!(
            provider.evaluate(&signal, &AtomicBool::new(false)),
            Err(Reason::Unknown)
        ));
    }
    Ok(())
}

#[test]
fn rate_constants_stay_consistent() {
    assert_eq!(RATE_24K, 24_000);
    assert_eq!(embedding_space().sample_rate, 16_000);
}
