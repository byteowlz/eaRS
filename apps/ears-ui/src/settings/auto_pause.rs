//! Atomic narrow config edits; never save a stale copy of the entire engine config.
pub(super) use ears::config_edit::persist_edit;

#[cfg(test)]
use std::fs;

#[cfg(test)]
mod tests {
    use super::super::live_settings::{LiveSetting, persist};
    use super::*;

    #[test]
    fn atomic_save_failure_and_symlink_preserve_existing_state() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "# keep\n[dictation.auto_pause]\nidle_ms=3000\n").unwrap();
        persist(&path, LiveSetting::SpeechThreshold, 0.75).unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert!(saved.contains("# keep") && saved.contains("0.75"));
        assert!(persist(&path, LiveSetting::SpeechThreshold, 1.0).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), saved);
        #[cfg(unix)]
        {
            let link = dir.path().join("linked.toml");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            persist(&link, LiveSetting::PauseAfterSilence, 2.5).unwrap();
            assert!(link.is_symlink());
            let parsed: toml::Value = toml::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
            assert_eq!(
                parsed["dictation"]["auto_pause"]["idle_ms"].as_integer(),
                Some(2500)
            );
        }
    }
}
