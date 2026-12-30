//! Explicit local speaker setup/probes. No microphone, synthesis, upload or capture authority.
use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use ears::dictation::wake_speaker::local::{
    EnrollmentTarget, LocalConfig, LocalModel, enroll, read_wav, setup,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

mod files;

#[derive(Subcommand)]
pub enum SpeakerCommand {
    /// Print a TOML profile template; all duration choices are explicit. No files/models are opened.
    Template {
        model: PathBuf,
        #[arg(long)]
        minimum_ms: u32,
        #[arg(long)]
        maximum_ms: u32,
        #[arg(long)]
        window_ms: u32,
    },
    /// Print the profile JSON schema from the installed executable; no checkout required.
    Schema,
    /// Verify/copy the pinned local graph into managed assets. No download; preview unless --apply.
    InstallModel {
        source: PathBuf,
        #[arg(long)]
        apply: bool,
    },
    /// Create/replace recognition-only vectors in the canonical registry; source WAVs stay untouched.
    Enroll {
        #[arg(long)]
        profile: PathBuf,
        #[arg(long, conflicts_with = "name", required_unless_present = "name")]
        voice_id: Option<String>,
        #[arg(
            long,
            conflicts_with = "voice_id",
            required_unless_present = "voice_id"
        )]
        name: Option<String>,
        #[arg(long, required=true, num_args=1..)]
        reference: Vec<PathBuf>,
        /// Affirm authorization to enroll these speakers for local recognition, not synthesis/publication.
        #[arg(long)]
        consent_enrollment: bool,
        #[arg(long)]
        replace_profile: bool,
    },
    /// Validate resources and configure live annotation. Preview unless --apply; restart dictation after apply.
    Configure {
        #[arg(long)]
        profile: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        replace_command: bool,
    },
    /// Check the explicitly selected model/profiles without capture or config changes.
    Inspect {
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Probe a mono 24 kHz WAV through the same encoder/snapshot as live wakes. Never truncates/pads input.
    Test {
        audio: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Selected speaker, annotation switch, model/runtime presence and every canonical
    /// identity with its fit for the configured phrase band. Read-only; no model is loaded.
    List,
    /// Select the speaker live annotation and the Settings test use. Never turns annotation on;
    /// the identity needs a profile for the configured band. Preview unless --apply.
    Select {
        voice_id: String,
        #[arg(long)]
        apply: bool,
    },
    /// Turn live wake annotation on or off for the selected speaker. Annotation only; filtering
    /// is unsupported. Preview unless --apply; restart dictation after applying.
    Annotation {
        #[arg(value_parser = ["on", "off"])]
        state: String,
        #[arg(long)]
        apply: bool,
    },
    /// Score explicit mono 24 kHz WAVs against stated ground truth, like the Settings test:
    /// per-file outcome plus a tally. `--expected none` means someone not enrolled. No storage.
    Trial {
        #[arg(long)]
        expected: String,
        #[arg(required = true, num_args = 1..)]
        audio: Vec<PathBuf>,
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Read recent local FASTDIAR annotations (bounded tail); no recording or inference.
    Events {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        path: Option<PathBuf>,
    },
}

fn configured_speaker() -> Result<ears::dictation::wake_speaker::SpeakerConfig> {
    let text = files::read_config(&ears::config::AppConfig::path()?)?;
    let doc: toml::Value = toml::from_str(&text)?;
    Ok(doc
        .get("dictation")
        .and_then(|d| d.get("wake"))
        .and_then(|w| w.get("speaker"))
        .cloned()
        .map(toml::Value::try_into)
        .transpose()?
        .unwrap_or_default())
}

fn profile(explicit: Option<&Path>) -> Result<LocalConfig> {
    if let Some(path) = explicit {
        return LocalConfig::read(path);
    }
    let text = files::read_config(&ears::config::AppConfig::path()?)?;
    let doc: toml::Value = toml::from_str(&text)?;
    let speaker: ears::dictation::wake_speaker::SpeakerConfig = doc
        .get("dictation")
        .and_then(|d| d.get("wake"))
        .and_then(|w| w.get("speaker"))
        .cloned()
        .context("no local speaker configuration; supply --profile")?
        .try_into()?;
    ensure!(
        speaker.command.is_empty(),
        "legacy command conflicts with local configuration"
    );
    speaker.local.context("no local speaker profile configured")
}

pub fn handle(command: SpeakerCommand) -> Result<()> {
    let output = match command {
        SpeakerCommand::Template {
            model,
            minimum_ms,
            maximum_ms,
            window_ms,
        } => {
            let profile = LocalConfig {
                model: std::path::absolute(model)?,
                runtime: None,
                registry: None,
                voice_ids: Vec::new(),
                minimum_ms,
                maximum_ms,
                window_ms,
                tuning: None,
            };
            profile.validate()?;
            println!(
                "# Recognition only; choose canonical voice_ids after explicit enrollment.\n# No tuning thresholds are supplied; these duration choices are not accuracy qualification.\n{}",
                toml::to_string(&profile)?
            );
            return Ok(());
        }
        SpeakerCommand::Schema => {
            serde_json::from_str(include_str!("../docs/wake-speaker.schema.json"))?
        }
        SpeakerCommand::InstallModel { source, apply } => files::install_model(&source, apply)?,
        SpeakerCommand::Enroll {
            profile: path,
            voice_id,
            name,
            reference,
            consent_enrollment,
            replace_profile,
        } => {
            let config = LocalConfig::read(&path)?;
            let target = match (voice_id.as_deref(), name.as_deref()) {
                (Some(id), None) => EnrollmentTarget::Existing(id),
                (None, Some(name)) => EnrollmentTarget::New(name),
                _ => anyhow::bail!("select exactly one --voice-id or --name"),
            };
            let receipt = enroll(
                &config,
                target,
                &reference,
                consent_enrollment,
                replace_profile,
            )?;
            let mut value = serde_json::to_value(receipt)?;
            value["publication_consent_granted"] = json!(false);
            value
        }
        SpeakerCommand::Configure {
            profile: path,
            config,
            apply,
            replace_command,
        } => configure(&path, config.as_deref(), apply, replace_command)?,
        SpeakerCommand::Inspect { profile: path } => {
            let config = profile(path.as_deref())?;
            let _ = LocalModel::load(&config)?;
            json!({"resources_ready":true,"voice_ids":config.voice_ids,"minimum_ms":config.minimum_ms,"maximum_ms":config.maximum_ms,
                "window_ms":config.window_ms,"tuning_supplied":config.tuning.is_some(),"annotation_only":true,"qualification":"local-tuning-not-qualified"})
        }
        SpeakerCommand::Test {
            audio,
            profile: path,
        } => {
            let config = profile(path.as_deref())?;
            let mut model = LocalModel::load(&config)?;
            let pcm = read_wav(&audio, config.maximum_ms)?;
            let started = std::time::Instant::now();
            let mut result = model.evaluate(&pcm);
            result["compute_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
            result["input_duration_ms"] = json!(pcm.len() as f64 / 24.0);
            result
        }
        SpeakerCommand::Events { limit, path } => files::events(path.as_deref(), limit)?,
        SpeakerCommand::List => {
            let speaker = configured_speaker()?;
            serde_json::to_value(setup::status(&speaker)?)?
        }
        SpeakerCommand::Select { voice_id, apply } => {
            let path = ears::config::AppConfig::path()?;
            if apply {
                let speaker = setup::persist_selection(&path, &voice_id)?;
                json!({"applied":true,"selected":voice_id,"annotating":speaker.active(),
                    "restart_dictation_required":true})
            } else {
                let speaker = configured_speaker()?;
                let profile = setup::effective_profile(&speaker);
                let listed = setup::directory(&profile)?;
                let fit = listed
                    .identities
                    .iter()
                    .find(|i| i.voice_id == voice_id)
                    .map(|i| i.fit);
                json!({"applied":false,"selected":voice_id,"fit":fit,
                    "would_enable_annotation":false})
            }
        }
        SpeakerCommand::Annotation { state, apply } => {
            let on = state == "on";
            let path = ears::config::AppConfig::path()?;
            if apply {
                let speaker = setup::persist_annotation(&path, on)?;
                json!({"applied":true,"annotating":speaker.active(),"filtering":"unsupported",
                    "restart_dictation_required":true})
            } else {
                let text = files::read_config(&path)?;
                ears::dictation::wake_speaker::local::set_annotation(&text, on)?;
                json!({"applied":false,"annotating":on,"filtering":"unsupported"})
            }
        }
        SpeakerCommand::Trial {
            expected,
            audio,
            profile: path,
        } => {
            use ears::dictation::wake_speaker::trial::{Expected, Tally, classify};
            let config = profile(path.as_deref())?;
            let expected = Expected::parse(&expected);
            if let Expected::Speaker(id) = &expected {
                ensure!(
                    config.voice_ids.contains(id),
                    "expected speaker is not selected in this profile"
                );
            }
            let mut model = LocalModel::load(&config)?;
            let mut tally = Tally::default();
            let mut trials = Vec::new();
            for file in &audio {
                let pcm = read_wav(file, config.maximum_ms)?;
                let started = std::time::Instant::now();
                let result = model.evaluate(&pcm);
                let outcome = classify(&expected, &result);
                tally.record(&expected, &outcome, Some(&result));
                trials.push(json!({"audio":file,"outcome":outcome,"status":result["status"],
                    "nearest":ears::dictation::wake_speaker::trial::nearest(&result, match &expected {
                        Expected::Speaker(id) => Some(id.as_str()),
                        Expected::NotEnrolled => None,
                    }),
                    "compute_ms":started.elapsed().as_secs_f64() * 1000.0,
                    "input_duration_ms":pcm.len() as f64 / 24.0}));
            }
            json!({"expected":expected,"trials":trials,"tally":tally,"summary":tally.line(),
                "wake":"not evaluated for files","stored":false,"qualification":"local-tuning-not-qualified"})
        }
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn configure(
    path: &Path,
    explicit: Option<&Path>,
    apply: bool,
    replace_command: bool,
) -> Result<Value> {
    let profile = LocalConfig::read(path)?;
    let path = match explicit {
        Some(path) => path.to_path_buf(),
        None => ears::config::AppConfig::path()?,
    };
    let path = std::path::absolute(path)?;
    let before = files::read_config(&path)?;
    let after =
        ears::dictation::wake_speaker::local::configure(&before, &profile, replace_command)?;
    let parsed: toml::Value = toml::from_str(&after)?;
    let wake: ears::dictation::wake::WakeConfig = parsed["dictation"]["wake"].clone().try_into()?;
    if apply {
        let _ =
            LocalModel::load(&profile).context("resources not ready; configuration unchanged")?;
    }
    let backup = if apply && after != before {
        Some(files::replace_config(&path, &before, &after)?)
    } else {
        None
    };
    Ok(
        json!({"applied":apply,"changed":before != after,"config":path,"backup":backup,
        "voice_ids":profile.voice_ids,"wake_active":wake.active(),"annotation_only":true,
        "qualification":"local-tuning-not-qualified","restart_dictation_required":apply && before != after,
        "note":"No wake/action, ASR, permission or management setting is enabled by this operation. Quit the app before --apply."}),
    )
}

#[cfg(test)]
mod tests;
