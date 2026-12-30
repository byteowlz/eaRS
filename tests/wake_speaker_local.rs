//! Local setup/model proof with generated PCM, not real-speaker accuracy or microphone proof.
#![cfg(feature = "speaker-fastdiar")]
use anyhow::Result;
use ears::dictation::wake_speaker::local::{
    EnrollmentTarget, LocalConfig, LocalModel, Tuning, enroll, read_wav,
};
use std::path::PathBuf;

fn config(root: &std::path::Path) -> LocalConfig {
    LocalConfig {
        model: root.join("absent.onnx"),
        runtime: None,
        registry: Some(root.join("registry")),
        voice_ids: Vec::new(),
        minimum_ms: 300,
        maximum_ms: 2000,
        window_ms: 1200,
        tuning: None,
    }
}

#[test]
fn enrollment_requires_affirmation_before_reading_model_audio_or_creating_a_registry() {
    let root = std::env::temp_dir().join(format!(
        "ears-enrollment-no-consent-{}",
        uuid::Uuid::new_v4()
    ));
    let cfg = config(&root);
    let error = enroll(
        &cfg,
        EnrollmentTarget::New("Fixture"),
        &[root.join("private-reference.wav")],
        false,
        false,
    )
    .unwrap_err();
    assert!(error.to_string().contains("consent-enrollment"));
    assert!(
        !root.exists(),
        "no source reads requiring real files and no registry writes"
    );
}

#[test]
fn wav_input_rejects_rates_channels_nonfinite_data_and_excess_duration_without_truncation()
-> Result<()> {
    let root = std::env::temp_dir().join(format!("ears-wake-input-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root)?;
    let path = root.join("fixture.wav");
    for (channels, rate, sample, count) in [
        (1, 16000, 0.1, 5000),
        (2, 24000, 0.1, 5000),
        (1, 24000, f32::NAN, 5000),
        (1, 24000, 0.1, 48001),
    ] {
        let mut writer = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for _ in 0..count {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        assert!(read_wav(&path, 2000).is_err());
    }
    std::fs::write(
        &path,
        ears::dictation::audio_history::encode_wav(&vec![0.2; 7200], 24000),
    )?;
    assert_eq!(read_wav(&path, 2000)?.len(), 7200);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
#[ignore = "explicit pinned CPU graph + trusted ONNX Runtime; no microphone"]
fn local_enrollment_and_live_probe_share_canonical_profiles_and_processing() -> Result<()> {
    let model = PathBuf::from(std::env::var("VOQX_FASTDIAR_MODEL")?);
    let root = std::env::temp_dir().join(format!("ears-local-model-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root)?;
    let mut cfg = config(&root);
    cfg.model = model;
    let mut paths = Vec::new();
    for ms in [300, 600, 800] {
        let pcm = (0..ms * 24)
            .map(|i| {
                let t = i as f32 / 24000.0;
                0.2 * (t * 200.0 * std::f32::consts::TAU).sin()
                    + 0.05 * (t * 350.0 * std::f32::consts::TAU).cos()
            })
            .collect::<Vec<_>>();
        let path = root.join(format!("reference-{ms}.wav"));
        std::fs::write(
            &path,
            ears::dictation::audio_history::encode_wav(&pcm, 24000),
        )?;
        paths.push(path);
    }
    let source_before = std::fs::read(&paths[0])?;
    let id = enroll(
        &cfg,
        EnrollmentTarget::New("SyntheticFixture"),
        &paths,
        true,
        false,
    )?
    .voice_id;
    cfg.voice_ids = vec![id.clone()];
    let registry_path = cfg.registry_paths()?;
    let registry_before = std::fs::read(&registry_path.registry_file)?;
    let registry = voqx_core::VoiceRegistry::load(&registry_path)?;
    let identity = registry.find(&id).unwrap();
    // voqx storage: each reviewed reference is a reusable source, and the profile keeps one
    // aligned 16 kHz sample per embedding. Nothing else is created.
    assert_eq!(identity.sources.len(), 3);
    assert!(identity.synthesis_profiles.is_empty() && identity.wake_profiles.is_empty());
    assert_eq!(identity.recognition_profiles.len(), 1);
    let profile = &identity.recognition_profiles[0];
    assert_eq!(profile.embeddings.len(), 3);
    assert_eq!(profile.samples.len(), 3);
    for source in &identity.sources {
        let stored = read_wav(&registry_path.root.join(&source.audio), cfg.maximum_ms)?;
        assert!(!stored.is_empty());
    }
    assert!(
        profile
            .tags
            .iter()
            .any(|tag| tag == "ears:consent:recognition-only:v1")
    );
    assert_eq!(std::fs::read(&paths[0])?, source_before);
    let pcm = read_wav(&paths[0], cfg.maximum_ms)?;
    let result = LocalModel::load(&cfg)?.evaluate(&pcm);
    assert_eq!(result["status"], "uncalibrated");
    assert!(result["voice_id"].is_null());
    assert_eq!(result["evidence"]["candidates"][0]["voice_id"], id);
    cfg.tuning = Some(Tuning {
        confident: 0.9,
        tentative: 0.8,
        minimum_margin: 0.05,
        numerical_guard: 0.001,
    });
    let mut model = LocalModel::load(&cfg)?;
    let result = model.evaluate(&pcm);
    assert_eq!(result["status"], "confident");
    assert_eq!(result["voice_id"], id);
    assert_eq!(result["annotation_only"], true);
    assert_eq!(result["qualification"], "local-tuning-not-qualified");
    assert_eq!(model.evaluate(&pcm[..4000])["status"], "insufficient_audio");
    assert!(enroll(&cfg, EnrollmentTarget::Existing(&id), &paths, true, false).is_err());
    assert_eq!(
        std::fs::read(&registry_path.registry_file)?,
        registry_before
    );
    let mut different = cfg.clone();
    different.minimum_ms = 600;
    assert!(
        LocalModel::load(&different).is_err(),
        "a different duration profile never reuses these vectors/policy"
    );
    assert_eq!(
        std::fs::read(&registry_path.registry_file)?,
        registry_before
    );
    voqx_core::RegistryStore::new(registry_path.clone()).edit(|registry| {
        registry.remove(&id);
        Ok(())
    })?;
    let revoked = model.evaluate(&pcm);
    assert_eq!(revoked["status"], "unavailable");
    assert_eq!(revoked["reason"], "registry_changed_restart_required");
    assert!(revoked["voice_id"].is_null());
    // Restoring bytes does not reactivate an already-invalidated loaded snapshot.
    std::fs::write(&registry_path.registry_file, &registry_before)?;
    assert_eq!(model.evaluate(&pcm)["status"], "unavailable");
    std::fs::remove_dir_all(root)?;
    Ok(())
}
