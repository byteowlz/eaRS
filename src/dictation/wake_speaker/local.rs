//! In-process, annotation-only wake evidence. No audio persistence or capture authority.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};

#[cfg(feature = "speaker-fastdiar")]
mod engine;
#[cfg(feature = "speaker-fastdiar")]
pub use engine::{
    EnrollmentTarget, LocalModel, Receipt, Reference, enroll, enroll_references, read_wav,
    registry_revision, setup,
};

/// Starting duration choices when Settings creates the first local profile. They match the
/// existing owner profile and are explicit starting points, not accuracy qualification.
pub const DEFAULT_MINIMUM_MS: u32 = 300;
pub const DEFAULT_MAXIMUM_MS: u32 = 2000;
pub const DEFAULT_WINDOW_MS: u32 = 1200;
mod worker;
pub(crate) use worker::{Job, Worker};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    pub model: PathBuf,
    /// Explicit trusted ORT library; otherwise use ORT_DYLIB_PATH or the app's bundled runtime.
    pub runtime: Option<PathBuf>,
    /// Omitted means the canonical shared XDG voice-registry, not an eaRS identity store.
    pub registry: Option<PathBuf>,
    pub voice_ids: Vec<String>,
    pub minimum_ms: u32,
    pub maximum_ms: u32,
    /// Source interval ending at the wake detector timestamp; never waits for a VAD pause.
    pub window_ms: u32,
    /// Explicit local tuning only. Absent means Uncalibrated, with diagnostic candidates.
    pub tuning: Option<Tuning>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tuning {
    pub confident: f64,
    pub tentative: f64,
    pub minimum_margin: f64,
    pub numerical_guard: f64,
}

impl LocalConfig {
    pub fn read(path: &Path) -> Result<Self> {
        ensure!(
            std::fs::metadata(path)?.len() <= 65_536,
            "profile exceeds 64 KiB"
        );
        let mut config: Self = toml::from_str(&std::fs::read_to_string(path)?)?;
        let base = path.canonicalize()?.parent().unwrap().to_path_buf();
        if config.model.is_relative() {
            config.model = base.join(&config.model);
        }
        if let Some(runtime) = &mut config.runtime
            && runtime.is_relative()
        {
            *runtime = base.join(&*runtime);
        }
        if let Some(root) = &mut config.registry
            && root.is_relative()
        {
            *root = base.join(&*root);
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.model.is_absolute(), "model path must be absolute");
        ensure!(
            self.runtime.as_ref().is_none_or(|p| p.is_absolute()),
            "runtime path must be absolute"
        );
        ensure!(
            self.registry.as_ref().is_none_or(|p| p.is_absolute()),
            "registry path must be absolute"
        );
        ensure!(
            (80..=10_000).contains(&self.minimum_ms)
                && self.minimum_ms <= self.window_ms
                && self.window_ms <= self.maximum_ms
                && self.maximum_ms <= 10_000,
            "require 80 <= minimum_ms <= window_ms <= maximum_ms <= 10000; not an accuracy guarantee"
        );
        ensure!(
            self.voice_ids.len() <= 64
                && self
                    .voice_ids
                    .iter()
                    .all(|id| !id.is_empty() && id.len() <= 256),
            "invalid voice selection"
        );
        let distinct: std::collections::HashSet<_> = self.voice_ids.iter().collect();
        ensure!(distinct.len() == self.voice_ids.len(), "duplicate voice_id");
        if let Some(t) = &self.tuning {
            ensure!(
                [
                    t.confident,
                    t.tentative,
                    t.minimum_margin,
                    t.numerical_guard
                ]
                .iter()
                .all(|x| x.is_finite())
                    && (-1.0..=1.0).contains(&t.tentative)
                    && t.tentative <= t.confident
                    && t.numerical_guard >= 0.0
                    && t.confident + t.numerical_guard <= 1.0
                    && (0.0..=2.0).contains(&t.minimum_margin),
                "invalid local tuning thresholds"
            );
        }
        Ok(())
    }

    pub fn registry_paths(&self) -> Result<voqx_core::RegistryPaths> {
        match &self.registry {
            Some(root) => Ok(voqx_core::RegistryPaths::from_root(root.clone())),
            None => voqx_core::RegistryPaths::from_default_data_dir(),
        }
    }

    pub(crate) fn window_samples(&self) -> usize {
        self.window_ms as usize * 24
    }
}

/// Pure selection in the exact 24 kHz capture clock. No silence padding or post-wake tail.
pub(crate) fn select_window(
    ring: &VecDeque<f32>,
    fed: u64,
    at_16k: u64,
    width: usize,
) -> Option<(u64, Vec<f32>)> {
    let end = at_16k.checked_mul(3)? / 2;
    let start = end.saturating_sub(width as u64);
    let oldest = fed.checked_sub(ring.len() as u64)?;
    if end > fed || start < oldest || end < oldest {
        return None;
    }
    Some((
        start,
        ring.iter()
            .skip((start - oldest) as usize)
            .take((end - start) as usize)
            .copied()
            .collect(),
    ))
}

/// Prepare only the local speaker table; preserves comments and all unrelated config values.
/// Callers separately validate resources, request apply and save the returned text.
pub fn configure(text: &str, config: &LocalConfig, replace_command: bool) -> Result<String> {
    config.validate()?;
    ensure!(
        !config.voice_ids.is_empty(),
        "select at least one canonical voice_id"
    );
    let mut doc = text.parse::<toml_edit::DocumentMut>()?;
    let speaker = &mut doc["dictation"]["wake"]["speaker"];
    let command_present = speaker
        .get("command")
        .and_then(toml_edit::Item::as_array)
        .is_some_and(|a| !a.is_empty());
    if command_present && !replace_command {
        bail!(
            "legacy speaker command is configured; use --replace-command to replace it explicitly"
        );
    }
    if replace_command {
        speaker["command"] = toml_edit::value(toml_edit::Array::new());
    }
    speaker["mode"] = toml_edit::value("annotate");
    let profile = toml::to_string(config)?.parse::<toml_edit::DocumentMut>()?;
    speaker["local"] = toml_edit::Item::Table(profile.as_table().clone());
    Ok(doc.to_string())
}

fn speaker_item(doc: &mut toml_edit::DocumentMut) -> &mut toml_edit::Item {
    &mut doc["dictation"]["wake"]["speaker"]
}

fn parsed_speaker(text: &str) -> Result<super::SpeakerConfig> {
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

/// Save which canonical identity live annotation and the Settings test use. Selection never
/// turns annotation on: a newly created local profile is saved with `enabled = false`, and an
/// existing profile keeps its own switch. Other profile fields and unrelated config are kept.
pub fn select(text: &str, voice_id: &str, starting: &LocalConfig) -> Result<String> {
    ensure!(
        !voice_id.is_empty() && voice_id.len() <= 256 && !voice_id.chars().any(char::is_control),
        "invalid voice_id"
    );
    let before = parsed_speaker(text)?;
    ensure!(
        before.command.is_empty(),
        "a legacy speaker command is configured; replace it with ears speaker configure first"
    );
    let mut doc = text.parse::<toml_edit::DocumentMut>()?;
    let speaker = speaker_item(&mut doc);
    let ids = toml_edit::Array::from_iter([voice_id]);
    if before.local.is_some() {
        speaker["local"]["voice_ids"] = toml_edit::value(ids);
    } else {
        let mut profile = starting.clone();
        profile.voice_ids = vec![voice_id.to_owned()];
        profile.validate()?;
        let table = toml::to_string(&profile)?.parse::<toml_edit::DocumentMut>()?;
        speaker["local"] = toml_edit::Item::Table(table.as_table().clone());
        speaker["mode"] = toml_edit::value("annotate");
        speaker["enabled"] = toml_edit::value(false);
    }
    let after = doc.to_string();
    let parsed = parsed_speaker(&after)?;
    let local = parsed
        .local
        .as_ref()
        .context("local profile missing after selection")?;
    local.validate()?;
    ensure!(local.voice_ids == [voice_id], "selection was not applied");
    // An existing profile keeps its switch; a new one starts with annotation off.
    let expected = before.local.is_some() && before.active();
    ensure!(
        parsed.active() == expected,
        "selection must not change the annotation switch"
    );
    Ok(after)
}

/// Turn live wake annotation on or off for the selected local profile. Annotation only:
/// this never filters wakes or text, and filtering stays unsupported.
pub fn set_annotation(text: &str, on: bool) -> Result<String> {
    let before = parsed_speaker(text)?;
    ensure!(
        before.command.is_empty(),
        "a legacy speaker command is configured; replace it with ears speaker configure first"
    );
    let local = before
        .local
        .as_ref()
        .context("select an enrolled speaker first")?;
    ensure!(
        !on || !local.voice_ids.is_empty(),
        "select an enrolled speaker first"
    );
    let mut doc = text.parse::<toml_edit::DocumentMut>()?;
    let speaker = speaker_item(&mut doc);
    speaker["enabled"] = toml_edit::value(on);
    if on {
        speaker["mode"] = toml_edit::value("annotate");
    }
    let after = doc.to_string();
    ensure!(
        parsed_speaker(&after)?.active() == on,
        "annotation switch was not applied"
    );
    Ok(after)
}

/// Native job construction belongs to this module, not the capture/action state machine.
pub(crate) fn submit_window(
    worker: &Worker,
    config: &super::SpeakerConfig,
    ring: &VecDeque<f32>,
    fed: u64,
    wake: (u64, u64),
) {
    let Some(local) = &config.local else {
        return;
    };
    let Some((start_sample, pcm)) = select_window(ring, fed, wake.0, local.window_samples()) else {
        eprintln!("wake speaker: detector span no longer available; no padding or fallback");
        return;
    };
    let job = Job {
        generation: wake.1,
        at_sample: wake.0,
        start_sample,
        pcm,
        deadline: std::time::Instant::now() + config.timeout(),
    };
    if !worker.submit(job) {
        eprintln!("wake speaker: busy or unavailable; no fallback");
    }
}

/// Settings test worker: the same pinned model and selected profiles as live annotation, but
/// independent of the annotation switch. Results go to Settings only, never to the wake log.
pub(crate) fn spawn_trial(
    config: &super::SpeakerConfig,
    shared: std::sync::Arc<super::super::Shared>,
) -> Option<Worker> {
    let local = config.local.as_ref()?.clone();
    if !config.command.is_empty() || local.validate().is_err() || local.voice_ids.is_empty() {
        return None;
    }
    let weak = std::sync::Arc::downgrade(&shared);
    let current = move |_seq| {
        weak.upgrade()
            .is_some_and(|s| s.speaker_trial_active() && !s.is_capturing())
    };
    let weak = std::sync::Arc::downgrade(&shared);
    let sink = move |value: serde_json::Value| {
        use super::trial::TrialEvent;
        let Some(shared) = weak.upgrade() else { return };
        let event = match value["generation"].as_u64() {
            Some(seq) => TrialEvent::Result { seq, result: value },
            None => TrialEvent::Unavailable {
                reason: value["reason"]
                    .as_str()
                    .unwrap_or("speaker model not ready")
                    .to_owned(),
            },
        };
        shared.emit(super::super::DictationEvent::SpeakerTrial(event));
    };
    #[cfg(feature = "speaker-fastdiar")]
    let make = move || {
        let mut model = LocalModel::load(&local)?;
        Ok(move |job: &Job| model.annotate(job))
    };
    #[cfg(not(feature = "speaker-fastdiar"))]
    let make = move || -> Result<fn(&Job) -> serde_json::Value> {
        let _ = local;
        bail!("speaker-fastdiar not compiled")
    };
    worker::spawn(make, current, sink).ok()
}

pub(crate) fn spawn(
    config: &super::SpeakerConfig,
    shared: std::sync::Arc<super::super::Shared>,
    sink: impl Fn(serde_json::Value) + Send + 'static,
) -> Option<Worker> {
    // A saved selection with annotation switched off loads nothing for live wakes.
    if !config.active() {
        return None;
    }
    let local = config.local.as_ref()?.clone();
    if !config.command.is_empty() || local.validate().is_err() {
        eprintln!(
            "wake speaker: invalid local configuration or conflicting legacy command; no fallback"
        );
        return None;
    }
    if config.mode == super::SpeakerMode::Filter {
        eprintln!("wake speaker: filtering is unsupported; local evidence is annotation-only");
    }
    let shared = std::sync::Arc::downgrade(&shared);
    let current = move |generation| {
        shared
            .upgrade()
            .is_some_and(|s| s.is_capturing() && s.capture_generation() == generation)
    };
    #[cfg(feature = "speaker-fastdiar")]
    let make = move || {
        let mut model = LocalModel::load(&local)?;
        Ok(move |job: &Job| model.annotate(job))
    };
    #[cfg(not(feature = "speaker-fastdiar"))]
    let make = move || -> Result<fn(&Job) -> serde_json::Value> {
        let _ = local;
        eprintln!("wake speaker: this build lacks speaker-fastdiar; no fallback");
        bail!("speaker-fastdiar not compiled")
    };
    worker::spawn(make, current, sink)
        .map_err(|e| eprintln!("wake speaker: worker unavailable: {e}"))
        .ok()
}

#[cfg(test)]
mod tests;
