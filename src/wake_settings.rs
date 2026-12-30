//! Wake on/off is a narrow saved intent, not model installation or enrollment.
//! CLI applies it on the next client start; native callers restart only their
//! own paused dictation client after a successful save.
use crate::dictation::wake::{WakeAction, WakeConfig};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub fn configured(wake: &WakeConfig) -> bool {
    !wake.command.is_empty() && wake.actions.values().any(|a| *a != WakeAction::Ignore)
}

fn parse(original: &str) -> Result<WakeConfig> {
    let root: toml::Value = toml::from_str(original).context("Invalid config.toml")?;
    if let Some(dictation) = root.get("dictation") {
        ensure!(dictation.is_table(), "[dictation] must be a table");
    }
    let wake = root
        .get("dictation")
        .and_then(|d| d.get("wake"))
        .cloned()
        .unwrap_or_else(|| toml::Value::Table(Default::default()));
    wake.try_into().context("Invalid [dictation.wake]")
}

pub fn edit_enabled(original: &str, expected: bool, enabled: bool) -> Result<(String, WakeConfig)> {
    let mut wake = parse(original)?;
    ensure!(
        wake.enabled == expected,
        "Wake configuration changed; reopen Settings or retry"
    );
    ensure!(
        !enabled || configured(&wake),
        "Configure a wake detector and action first (ears wake list / bind)"
    );
    let mut doc: toml_edit::DocumentMut = original.parse()?;
    doc["dictation"]["wake"]["enabled"] = toml_edit::value(enabled);
    wake.enabled = enabled;
    Ok((doc.to_string(), wake))
}

pub fn persist_enabled(path: &Path, expected: bool, enabled: bool) -> Result<WakeConfig> {
    let mut applied = None;
    crate::config_edit::persist_edit(path, |original| {
        let (updated, wake) = edit_enabled(original, expected, enabled)?;
        applied = Some(wake);
        Ok(updated)
    })?;
    applied.context("Wake configuration was not applied")
}

#[cfg(test)]
mod tests {
    use super::*;
    const SOURCE: &str = "# preserve\n[dictation]\ninput_device='Synthetic microphone'\n[dictation.wake]\nenabled=false\ncommand=['synthetic-detector']\n[dictation.wake.actions]\nhello='start_dictation'\n";
    #[test]
    fn toggle_keeps_bindings_commands_comments_and_other_settings() {
        let (on, wake) = edit_enabled(SOURCE, false, true).unwrap();
        assert!(wake.enabled && on.contains("# preserve") && on.contains("Synthetic microphone"));
        let (before, after): (toml::Value, toml::Value) = (
            toml::from_str(SOURCE).unwrap(),
            toml::from_str(&on).unwrap(),
        );
        assert_eq!(
            before["dictation"]["wake"]["actions"],
            after["dictation"]["wake"]["actions"]
        );
        let (off, wake) = edit_enabled(&on, true, false).unwrap();
        assert!(!wake.enabled);
        assert_eq!(before, toml::from_str::<toml::Value>(&off).unwrap());
    }
    #[test]
    fn stale_unconfigured_or_malformed_intent_cannot_write() {
        assert!(edit_enabled(SOURCE, true, false).is_err());
        for source in [
            "",
            "dictation='wrong'",
            "[dictation]\nwake=false",
            "[dictation.wake]\ncommand=['synthetic']",
        ] {
            assert!(edit_enabled(source, false, true).is_err(), "{source}");
        }
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.toml");
        std::fs::write(&p, SOURCE).unwrap();
        assert!(persist_enabled(&p, true, false).is_err());
        assert_eq!(std::fs::read_to_string(p).unwrap(), SOURCE);
    }
}
