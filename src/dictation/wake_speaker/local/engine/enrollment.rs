//! Explicit consented recognition-only enrollment in the shared canonical voqx registry.
//!
//! Storage follows voqx's own enrollment: each reviewed reference becomes a reusable
//! `SourceRecording` on the identity (`identities/<id>/sources/src-N.wav`, the 24 kHz
//! capture), and the recognition profile keeps one 16 kHz sample per embedding under
//! `identities/<id>/recognition/<engine>/sample-N.wav`, aligned with its vector. Sources let a
//! later band or model re-derive a profile without re-recording. No other identity store.
use super::{LocalConfig, read_wav, resample};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
};
use voqx_core::{RegistryPaths, RegistryStore, SourceRecording};
use voqx_recognition::{
    fastdiar::FastdiarWindowEncoder, speaker::WindowEncoder, speaker_registry::recognition_profile,
};

/// Exactly one explicitly selected canonical target; never infer identity from a score.
pub enum EnrollmentTarget<'a> {
    Existing(&'a str),
    New(&'a str),
}

/// One reviewed reference at the 24 kHz capture clock. The note is stored on the source.
pub struct Reference {
    pub pcm: Vec<f32>,
    pub note: String,
}

/// What an enrollment committed. `registry_revision` is the SHA-256 of the registry bytes
/// observed right after the commit; another writer may commit later.
#[derive(Debug, Clone, Serialize)]
pub struct Receipt {
    pub voice_id: String,
    pub source_ids: Vec<String>,
    pub references: usize,
    pub replaced_profile: bool,
    pub registry_revision: Option<String>,
    pub recognition_only: bool,
    pub source_audio_retained: bool,
    pub synthesis_enabled_by_this_operation: bool,
    pub qualification: &'static str,
}

const CONSENT_TAG: &str = "ears:consent:recognition-only:v1";

/// File-based enrollment (CLI): reads mono 24 kHz WAVs and stores them as voqx sources.
pub fn enroll(
    config: &LocalConfig,
    target: EnrollmentTarget<'_>,
    references: &[PathBuf],
    consent: bool,
    replace: bool,
) -> Result<Receipt> {
    ensure!(
        consent,
        "explicit --consent-enrollment is required before reading reference audio"
    );
    ensure!(
        (1..=32).contains(&references.len()),
        "supply 1..32 explicit reference WAVs"
    );
    let references = references
        .iter()
        .map(|path| {
            Ok(Reference {
                pcm: read_wav(path, config.maximum_ms)?,
                note: format!(
                    "eaRS reviewed reference ({}); consent: recognition only",
                    path.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    enroll_references(config, target, &references, consent, replace, None)
}

/// Enroll already reviewed in-memory references (Settings). `expected_revision` refuses a
/// registry that changed since the caller listed it.
pub fn enroll_references(
    config: &LocalConfig,
    target: EnrollmentTarget<'_>,
    references: &[Reference],
    consent: bool,
    replace: bool,
    expected_revision: Option<&str>,
) -> Result<Receipt> {
    ensure!(
        consent,
        "explicit recognition-only consent is required before enrollment"
    );
    config.validate()?;
    ensure!(
        (1..=32).contains(&references.len()),
        "supply 1..32 reviewed references"
    );
    let (minimum, maximum) = (
        config.minimum_ms as usize * 24,
        config.maximum_ms as usize * 24,
    );
    for reference in references {
        ensure!(
            reference.pcm.iter().all(|s| s.is_finite()),
            "reference contains non-finite audio"
        );
        ensure!(
            reference.pcm.len() >= minimum,
            "reference is shorter than {} ms; never padding",
            config.minimum_ms
        );
        ensure!(
            reference.pcm.len() <= maximum,
            "reference is longer than {} ms; never truncating",
            config.maximum_ms
        );
        ensure!(
            reference.pcm.iter().any(|s| *s != 0.0),
            "reference is silent"
        );
    }
    let prepared = prepare(config, references)?;
    persist(
        config.registry_paths()?,
        target,
        prepared,
        replace,
        expected_revision,
    )
}

struct Prepared {
    profile: voqx_core::RecognitionProfile,
    sources: Vec<(Vec<f32>, String)>,
    samples: Vec<Vec<f32>>,
}

fn prepare(config: &LocalConfig, references: &[Reference]) -> Result<Prepared> {
    super::initialize_runtime(config)?;
    let mut encoder = FastdiarWindowEncoder::load_phrase(
        &config.model,
        config.minimum_ms as usize * 16,
        config.maximum_ms as usize * 16,
    )?;
    let mut embeddings = Vec::with_capacity(references.len());
    let mut samples = Vec::with_capacity(references.len());
    for reference in references {
        let pcm16 = resample::exact_16k(&reference.pcm).map_err(|r| anyhow!("{r:?}"))?;
        embeddings.push(encoder.encode(&pcm16)?);
        samples.push(pcm16);
    }
    let mut profile = recognition_profile(&embeddings)?;
    profile.tags = vec![
        CONSENT_TAG.into(),
        "ears:source-retained:voqx-sources".into(),
        format!("ears:ingress:{}", resample::REVISION),
    ];
    Ok(Prepared {
        profile,
        sources: references
            .iter()
            .map(|r| (r.pcm.clone(), r.note.clone()))
            .collect(),
        samples,
    })
}

/// SHA-256 of the exact registry bytes, or `None` when no registry exists yet.
pub fn registry_revision(paths: &RegistryPaths) -> Result<Option<String>> {
    match std::fs::read(&paths.registry_file) {
        Ok(bytes) => Ok(Some(format!("{:x}", Sha256::digest(bytes)))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn persist(
    paths: RegistryPaths,
    target: EnrollmentTarget<'_>,
    prepared: Prepared,
    replace: bool,
    expected_revision: Option<&str>,
) -> Result<Receipt> {
    let created: RefCell<Vec<PathBuf>> = RefCell::new(Vec::new());
    let superseded: RefCell<Vec<PathBuf>> = RefCell::new(Vec::new());
    let store = RegistryStore::new(paths.clone());
    let references = prepared.samples.len();
    let result = store.edit(|registry| {
        // Checked under the writer lock, before any asset is written.
        if let Some(expected) = expected_revision {
            let observed = registry_revision(&paths)?.unwrap_or_default();
            ensure!(
                observed == expected,
                "the voice registry changed since it was listed; reopen and retry"
            );
        }
        let id = match target {
            EnrollmentTarget::Existing(id) => {
                ensure!(registry.find(id).is_some(), "unknown canonical voice_id");
                id.to_string()
            }
            EnrollmentTarget::New(name) => {
                let name = name.trim();
                ensure!(
                    !name.is_empty() && name.len() <= 256 && !name.chars().any(char::is_control),
                    "invalid display name"
                );
                ensure!(
                    registry.id_for_name(name).is_none(),
                    "name already exists; select that speaker instead"
                );
                registry.create_identity(name)
            }
        };
        let identity = registry
            .find_mut(&id)
            .ok_or_else(|| anyhow!("canonical identity disappeared"))?;
        let engine = prepared.profile.engine.clone();
        let slots: Vec<_> = identity
            .recognition_profiles
            .iter()
            .enumerate()
            .filter(|(_, p)| p.engine == engine)
            .map(|(i, _)| i)
            .collect();
        ensure!(
            slots.len() <= 1,
            "duplicate profile slots; repair the registry explicitly"
        );
        if !slots.is_empty() {
            ensure!(
                replace,
                "this speaker already has a profile; confirm replacing it"
            );
        }
        let identity_dir = paths.identity_dir(&id);
        let mut source_ids = Vec::new();
        for (pcm, note) in &prepared.sources {
            let (source_id, path) = next_free(
                &identity_dir.join("sources"),
                "src",
                identity.sources.iter().map(|s| s.id.as_str()),
            )?;
            write_new_wav(&path, pcm, 24_000, &created)?;
            identity.sources.push(SourceRecording {
                id: source_id.clone(),
                audio: relative(&paths, &path)?,
                transcript: None,
                language: None,
                note: note.clone(),
                created_at_unix: now(),
            });
            source_ids.push(source_id);
        }
        let mut profile = prepared.profile.clone();
        let sample_dir = identity_dir.join("recognition").join(&engine);
        let mut sample_paths = Vec::new();
        for pcm in &prepared.samples {
            let (_, path) = next_free(&sample_dir, "sample", std::iter::empty())?;
            write_new_wav(&path, pcm, 16_000, &created)?;
            sample_paths.push(relative(&paths, &path)?);
        }
        profile.samples = sample_paths;
        let replaced = if let Some(index) = slots.first() {
            let old = std::mem::replace(&mut identity.recognition_profiles[*index], profile);
            superseded
                .borrow_mut()
                .extend(old.samples.iter().map(|s| paths.root.join(s)));
            true
        } else {
            identity.recognition_profiles.push(profile);
            false
        };
        identity.touch();
        Ok((id, source_ids, replaced))
    });
    match result {
        Ok((voice_id, source_ids, replaced_profile)) => {
            // Replaced profile samples were eaRS-derived copies in the engine slot; sources stay.
            let current: Vec<PathBuf> = created.borrow().clone();
            for path in superseded.borrow().iter() {
                if path.starts_with(&paths.identities_dir) && !current.contains(path) {
                    let _ = std::fs::remove_file(path);
                }
            }
            Ok(Receipt {
                voice_id,
                source_ids,
                references,
                replaced_profile,
                registry_revision: registry_revision(&paths).ok().flatten(),
                recognition_only: true,
                source_audio_retained: true,
                synthesis_enabled_by_this_operation: false,
                qualification: "local-tuning-not-qualified",
            })
        }
        Err(error) => {
            // The registry was not committed: remove the assets this attempt created.
            for path in created.borrow().iter() {
                let _ = std::fs::remove_file(path);
            }
            Err(error)
        }
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// First `<prefix>-N` whose id is unused and whose file does not exist yet.
fn next_free<'a>(
    dir: &Path,
    prefix: &str,
    taken: impl Iterator<Item = &'a str>,
) -> Result<(String, PathBuf)> {
    let taken: Vec<&str> = taken.collect();
    for n in 1..=10_000 {
        let id = format!("{prefix}-{n}");
        let path = dir.join(format!("{id}.wav"));
        if !taken.contains(&id.as_str()) && !path.exists() {
            return Ok((id, path));
        }
    }
    bail!("no free {prefix} slot in {}", dir.display())
}

/// Write a private mono float WAV that must not already exist; never overwrite.
fn write_new_wav(
    path: &Path,
    pcm: &[f32],
    rate: u32,
    created: &RefCell<Vec<PathBuf>>,
) -> Result<()> {
    let parent = path.parent().context("asset has no parent directory")?;
    std::fs::create_dir_all(parent)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    created.borrow_mut().push(path.to_path_buf());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)?;
    for sample in pcm {
        writer.write_sample(*sample)?;
    }
    writer.finalize()?;
    Ok(())
}

fn relative(paths: &RegistryPaths, path: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(&paths.root)
        .context("asset outside the registry root")?
        .to_string_lossy()
        .replace('\\', "/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, RegistryPaths, Prepared) {
        let dir = tempfile::tempdir().unwrap();
        let paths = RegistryPaths::from_root(dir.path().join("voice-registry"));
        let mut profile = voqx_core::RecognitionProfile::new(
            "fastdiar-small-cold80-phrase-f32-v1",
            "fixture:phrase-v1:4800-32000",
            vec![vec![1.0, 0.0, 0.0]],
            Vec::new(),
        );
        profile.tags = vec![CONSENT_TAG.into()];
        let prepared = Prepared {
            profile,
            sources: vec![(vec![0.1; 24_000], "fixture reference".into())],
            samples: vec![vec![0.1; 16_000]],
        };
        (dir, paths, prepared)
    }

    fn take(prepared: &Prepared) -> Prepared {
        Prepared {
            profile: prepared.profile.clone(),
            sources: prepared.sources.clone(),
            samples: prepared.samples.clone(),
        }
    }

    #[test]
    fn enrollment_stores_voqx_sources_and_aligned_samples() {
        let (_dir, paths, prepared) = fixture();
        let receipt = persist(
            paths.clone(),
            EnrollmentTarget::New("Fixture A"),
            take(&prepared),
            false,
            None,
        )
        .unwrap();
        assert_eq!(receipt.source_ids, vec!["src-1"]);
        assert!(!receipt.replaced_profile && receipt.source_audio_retained);
        let registry = RegistryStore::new(paths.clone()).load().unwrap();
        let identity = registry.find(&receipt.voice_id).unwrap();
        let source = &identity.sources[0];
        assert_eq!(
            source.audio,
            format!("identities/{}/sources/src-1.wav", receipt.voice_id)
        );
        let profile = &identity.recognition_profiles[0];
        assert_eq!(profile.embeddings.len(), profile.samples.len());
        let sample = paths.root.join(&profile.samples[0]);
        let reader = hound::WavReader::open(&sample).unwrap();
        assert_eq!(
            (reader.spec().sample_rate, reader.spec().channels),
            (16_000, 1)
        );
        let source = hound::WavReader::open(paths.root.join(&source.audio)).unwrap();
        assert_eq!(source.spec().sample_rate, 24_000);
        assert_eq!(
            receipt.registry_revision,
            registry_revision(&paths).unwrap()
        );
    }

    #[test]
    fn replacement_needs_consent_flag_keeps_sources_and_drops_old_samples() {
        let (_dir, paths, prepared) = fixture();
        let first = persist(
            paths.clone(),
            EnrollmentTarget::New("Fixture A"),
            take(&prepared),
            false,
            None,
        )
        .unwrap();
        let old_sample = {
            let registry = RegistryStore::new(paths.clone()).load().unwrap();
            paths
                .root
                .join(&registry.find(&first.voice_id).unwrap().recognition_profiles[0].samples[0])
        };
        let before = std::fs::read(&paths.registry_file).unwrap();
        // An existing profile is not replaced without an explicit choice.
        assert!(
            persist(
                paths.clone(),
                EnrollmentTarget::Existing(&first.voice_id),
                take(&prepared),
                false,
                None,
            )
            .is_err()
        );
        assert_eq!(std::fs::read(&paths.registry_file).unwrap(), before);
        // Nothing written by the refused attempt remains.
        assert!(
            !paths
                .identity_dir(&first.voice_id)
                .join("sources/src-2.wav")
                .exists()
        );
        let second = persist(
            paths.clone(),
            EnrollmentTarget::Existing(&first.voice_id),
            take(&prepared),
            true,
            None,
        )
        .unwrap();
        assert!(second.replaced_profile);
        assert_eq!(second.source_ids, vec!["src-2"]);
        let registry = RegistryStore::new(paths.clone()).load().unwrap();
        let identity = registry.find(&first.voice_id).unwrap();
        assert_eq!(identity.sources.len(), 2, "sources stay reusable");
        assert_eq!(identity.recognition_profiles.len(), 1);
        assert!(!old_sample.exists(), "superseded derived sample removed");
        assert!(
            paths
                .root
                .join(&identity.recognition_profiles[0].samples[0])
                .exists()
        );
    }

    #[test]
    fn stale_revision_and_duplicate_names_write_nothing() {
        let (_dir, paths, prepared) = fixture();
        persist(
            paths.clone(),
            EnrollmentTarget::New("Fixture A"),
            take(&prepared),
            false,
            None,
        )
        .unwrap();
        let before = std::fs::read(&paths.registry_file).unwrap();
        assert!(
            persist(
                paths.clone(),
                EnrollmentTarget::New("Fixture B"),
                take(&prepared),
                false,
                Some("0000"),
            )
            .is_err()
        );
        assert!(
            persist(
                paths.clone(),
                EnrollmentTarget::New("Fixture A"),
                take(&prepared),
                false,
                None,
            )
            .is_err()
        );
        assert_eq!(std::fs::read(&paths.registry_file).unwrap(), before);
        let revision = registry_revision(&paths).unwrap();
        assert!(
            persist(
                paths.clone(),
                EnrollmentTarget::New("Fixture B"),
                take(&prepared),
                false,
                revision.as_deref(),
            )
            .is_ok()
        );
    }
}
