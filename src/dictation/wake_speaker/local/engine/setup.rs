//! Read-only speaker setup facts for Settings and the CLI: which canonical identities exist,
//! whether each has a profile that fits the configured phrase band, and whether the pinned
//! model and runtime are present. Nothing here loads a model, records or writes.
use super::{LocalConfig, registry_bytes};
use crate::dictation::wake_speaker::local::{
    DEFAULT_MAXIMUM_MS, DEFAULT_MINIMUM_MS, DEFAULT_WINDOW_MS,
};
use anyhow::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use voqx_core::VoiceRegistry;
use voqx_recognition::fastdiar::{MODEL_BYTES, MODEL_SHA256, phrase_embedding_space};

/// How an identity's recognition profile relates to the configured phrase band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    /// A profile in exactly this engine slot and band: usable for annotation and tests.
    Ready,
    /// Same engine slot, different band or model: never mixed; re-enroll to replace it.
    OtherBand,
    /// No profile in this engine slot (other engines, e.g. WeSpeaker, do not count).
    None,
}

#[derive(Debug, Clone, Serialize)]
pub struct Identity {
    pub voice_id: String,
    pub name: String,
    pub fit: Fit,
    pub references: usize,
    /// Reusable voqx source recordings attached to this identity.
    pub sources: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Directory {
    pub registry: PathBuf,
    /// SHA-256 of the registry bytes; pass back to enrollment to refuse stale writes.
    pub revision: Option<String>,
    pub engine: String,
    pub model_version: String,
    pub identities: Vec<Identity>,
}

/// List canonical identities and their fit, from one bounded read of the registry.
pub fn directory(config: &LocalConfig) -> Result<Directory> {
    let paths = config.registry_paths()?;
    let space = phrase_embedding_space(
        config.minimum_ms as usize * 16,
        config.maximum_ms as usize * 16,
    )?;
    let (registry, revision) = match registry_bytes(&paths.registry_file) {
        Ok(bytes) => {
            let registry: VoiceRegistry = serde_json::from_slice(&bytes)?;
            anyhow::ensure!(
                registry.version <= voqx_core::REGISTRY_VERSION,
                "unsupported canonical registry version"
            );
            (registry, Some(format!("{:x}", Sha256::digest(&bytes))))
        }
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
        {
            (VoiceRegistry::default(), None)
        }
        Err(e) => return Err(e),
    };
    let identities = registry
        .identities
        .iter()
        .map(|identity| {
            let slot = identity
                .recognition_profiles
                .iter()
                .find(|p| p.engine == space.engine);
            let fit = match slot {
                Some(p) if p.model_version == space.model_version && !p.embeddings.is_empty() => {
                    Fit::Ready
                }
                Some(_) => Fit::OtherBand,
                None => Fit::None,
            };
            Identity {
                voice_id: identity.id.clone(),
                name: identity.display_name.clone(),
                fit,
                references: slot.map_or(0, |p| p.embeddings.len()),
                sources: identity.sources.len(),
            }
        })
        .collect();
    Ok(Directory {
        registry: paths.root,
        revision,
        engine: space.engine,
        model_version: space.model_version,
        identities,
    })
}

/// Presence of the pinned graph at a path: size only, no hashing or loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Present,
    Missing,
    WrongSize,
}

pub fn model_state(path: &std::path::Path) -> ModelState {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() == MODEL_BYTES as u64 => ModelState::Present,
        Ok(_) => ModelState::WrongSize,
        Err(_) => ModelState::Missing,
    }
}

/// Where `ears speaker install-model` keeps the verified graph.
pub fn managed_model() -> Option<PathBuf> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))?;
    Some(
        data.join("byteowlz/models/fastdiar-small")
            .join(MODEL_SHA256)
            .join("encoder.onnx"),
    )
}

/// The runtime the worker would use: explicit, `ORT_DYLIB_PATH`, then the app bundle.
pub fn runtime_path(config: &LocalConfig) -> Option<PathBuf> {
    super::runtime_candidate(config).filter(|p| p.is_absolute() && p.is_file())
}

/// A starting profile when none is configured: the managed (or given) model, the bundled
/// runtime and the canonical registry. Durations are explicit starting choices that match
/// the existing owner profile, not an accuracy recommendation. No voice selected yet.
pub fn starting_profile(model: PathBuf) -> LocalConfig {
    LocalConfig {
        model,
        runtime: None,
        registry: None,
        voice_ids: Vec::new(),
        minimum_ms: DEFAULT_MINIMUM_MS,
        maximum_ms: DEFAULT_MAXIMUM_MS,
        window_ms: DEFAULT_WINDOW_MS,
        tuning: None,
    }
}

/// The whole speaker setup state, shared by Settings and `ears speaker list`.
#[derive(Debug, Clone, Serialize)]
pub struct Status {
    /// A local profile exists in config.toml (otherwise the starting profile is shown).
    pub profile_configured: bool,
    pub selected: Option<String>,
    /// Live wake annotation is on. Annotation only; filtering is unsupported.
    pub annotating: bool,
    pub model: PathBuf,
    pub model_state: ModelState,
    pub runtime_found: bool,
    pub minimum_ms: u32,
    pub maximum_ms: u32,
    pub directory: Directory,
    pub filtering: &'static str,
    pub qualification: &'static str,
}

/// The configured local profile, or the starting profile over the managed model.
pub fn effective_profile(speaker: &crate::dictation::wake_speaker::SpeakerConfig) -> LocalConfig {
    speaker
        .local
        .clone()
        .unwrap_or_else(|| starting_profile(managed_model().unwrap_or_default()))
}

pub fn status(speaker: &crate::dictation::wake_speaker::SpeakerConfig) -> Result<Status> {
    let profile = effective_profile(speaker);
    Ok(Status {
        profile_configured: speaker.local.is_some(),
        selected: speaker
            .local
            .as_ref()
            .and_then(|l| l.voice_ids.first().cloned()),
        annotating: speaker.active() && speaker.local.is_some(),
        model_state: model_state(&profile.model),
        model: profile.model.clone(),
        runtime_found: runtime_path(&profile).is_some(),
        minimum_ms: profile.minimum_ms,
        maximum_ms: profile.maximum_ms,
        directory: directory(&profile)?,
        filtering: "unsupported",
        qualification: "local-tuning-not-qualified",
    })
}

fn read_speaker(text: &str) -> Result<crate::dictation::wake_speaker::SpeakerConfig> {
    let root: toml::Value = toml::from_str(text)?;
    Ok(root
        .get("dictation")
        .and_then(|d| d.get("wake"))
        .and_then(|w| w.get("speaker"))
        .cloned()
        .map(toml::Value::try_into)
        .transpose()?
        .unwrap_or_default())
}

/// Persist the selection of an identity whose profile fits the configured band. Never
/// changes the annotation switch (a first selection saves annotation off).
pub fn persist_selection(
    path: &std::path::Path,
    voice_id: &str,
) -> Result<crate::dictation::wake_speaker::SpeakerConfig> {
    let mut applied = None;
    crate::config_edit::persist_edit(path, |text| {
        let speaker = read_speaker(text)?;
        let profile = effective_profile(&speaker);
        let listed = directory(&profile)?;
        let identity = listed
            .identities
            .iter()
            .find(|i| i.voice_id == voice_id)
            .ok_or_else(|| anyhow::anyhow!("unknown canonical voice_id"))?;
        anyhow::ensure!(
            identity.fit == Fit::Ready,
            "{} has no voice profile for this phrase band; enroll a reference first",
            identity.name
        );
        let after = crate::dictation::wake_speaker::local::select(text, voice_id, &profile)?;
        applied = Some(read_speaker(&after)?);
        Ok(after)
    })?;
    applied.ok_or_else(|| anyhow::anyhow!("selection was not applied"))
}

/// Persist the live annotation switch for the selected profile.
pub fn persist_annotation(
    path: &std::path::Path,
    on: bool,
) -> Result<crate::dictation::wake_speaker::SpeakerConfig> {
    let mut applied = None;
    crate::config_edit::persist_edit(path, |text| {
        let after = crate::dictation::wake_speaker::local::set_annotation(text, on)?;
        applied = Some(read_speaker(&after)?);
        Ok(after)
    })?;
    applied.ok_or_else(|| anyhow::anyhow!("annotation switch was not applied"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_selection_requires_a_fitting_profile_and_keeps_annotation_off() {
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("voice-registry");
        let config_path = dir.path().join("config.toml");
        let profile = format!(
            "# keep\n[dictation.wake.speaker]\nenabled = false\n[dictation.wake.speaker.local]\nmodel = '/explicit/model.onnx'\nregistry = '{}'\nvoice_ids = []\nminimum_ms = 300\nmaximum_ms = 2000\nwindow_ms = 1200\n",
            registry.display()
        );
        std::fs::write(&config_path, &profile).unwrap();
        let space = phrase_embedding_space(300 * 16, 2000 * 16).unwrap();
        let (ready, bare) =
            voqx_core::RegistryStore::new(voqx_core::RegistryPaths::from_root(registry.clone()))
                .edit(|r| {
                    let ready = r.create_identity("Ready");
                    let bare = r.create_identity("Bare");
                    r.find_mut(&ready).unwrap().recognition_profiles.push(
                        voqx_core::RecognitionProfile::new(
                            &space.engine,
                            &space.model_version,
                            vec![vec![1.0]],
                            vec![],
                        ),
                    );
                    Ok((ready, bare))
                })
                .unwrap();
        assert!(persist_selection(&config_path, &bare).is_err());
        assert!(persist_selection(&config_path, "vox-missing").is_err());
        assert_eq!(std::fs::read_to_string(&config_path).unwrap(), profile);
        let speaker = persist_selection(&config_path, &ready).unwrap();
        assert_eq!(speaker.local.as_ref().unwrap().voice_ids, [ready.clone()]);
        assert!(!speaker.active(), "selection never enables annotation");
        let on = persist_annotation(&config_path, true).unwrap();
        assert!(on.active());
        let text = std::fs::read_to_string(&config_path).unwrap();
        assert!(text.contains("# keep"));
        let shown = status(&on).unwrap();
        assert_eq!(shown.selected.as_deref(), Some(ready.as_str()));
        assert!(shown.annotating && shown.filtering == "unsupported");
    }

    #[test]
    fn directory_reports_fit_per_engine_slot_without_mixing_bands() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = starting_profile(dir.path().join("encoder.onnx"));
        config.registry = Some(dir.path().join("voice-registry"));
        // No registry yet: empty, no revision, nothing created.
        let empty = directory(&config).unwrap();
        assert!(empty.identities.is_empty() && empty.revision.is_none());
        assert!(!dir.path().join("voice-registry").exists());

        let space = phrase_embedding_space(300 * 16, 2000 * 16).unwrap();
        let paths = config.registry_paths().unwrap();
        voqx_core::RegistryStore::new(paths)
            .edit(|registry| {
                let ready = registry.create_identity("Ready");
                let other = registry.create_identity("Other band");
                let none = registry.create_identity("WeSpeaker only");
                registry
                    .find_mut(&ready)
                    .unwrap()
                    .recognition_profiles
                    .push(voqx_core::RecognitionProfile::new(
                        &space.engine,
                        &space.model_version,
                        vec![vec![1.0]],
                        vec![],
                    ));
                registry
                    .find_mut(&other)
                    .unwrap()
                    .recognition_profiles
                    .push(voqx_core::RecognitionProfile::new(
                        &space.engine,
                        "another-band",
                        vec![vec![1.0]],
                        vec![],
                    ));
                registry.find_mut(&none).unwrap().recognition_profiles.push(
                    voqx_core::RecognitionProfile::new(
                        "speakrs-wespeaker",
                        "v1",
                        vec![vec![1.0]],
                        vec![],
                    ),
                );
                Ok(())
            })
            .unwrap();
        let listed = directory(&config).unwrap();
        let fits: Vec<_> = listed
            .identities
            .iter()
            .map(|i| (i.name.as_str(), i.fit))
            .collect();
        assert_eq!(
            fits,
            vec![
                ("Ready", Fit::Ready),
                ("Other band", Fit::OtherBand),
                ("WeSpeaker only", Fit::None)
            ]
        );
        assert!(listed.revision.is_some());
        assert_eq!(model_state(&config.model), ModelState::Missing);
    }
}
