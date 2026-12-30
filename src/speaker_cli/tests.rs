use super::*;
use clap::Parser;

fn temp() -> PathBuf {
    let root = std::env::temp_dir().join(format!("ears-speaker-cli-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    root
}

#[test]
fn root_cli_registers_speaker_commands_and_requires_an_explicit_enrollment_target() {
    assert!(crate::Cli::try_parse_from(["ears", "speaker", "inspect"]).is_ok());
    assert!(
        crate::Cli::try_parse_from([
            "ears",
            "speaker",
            "test",
            "clip.wav",
            "--profile",
            "profile.toml"
        ])
        .is_ok()
    );
    assert!(
        crate::Cli::try_parse_from(["ears", "speaker", "configure", "--profile", "profile.toml"])
            .is_ok()
    );
    assert!(
        crate::Cli::try_parse_from([
            "ears",
            "speaker",
            "enroll",
            "--profile",
            "p.toml",
            "--reference",
            "r.wav"
        ])
        .is_err()
    );
    assert!(
        crate::Cli::try_parse_from([
            "ears",
            "speaker",
            "enroll",
            "--profile",
            "p.toml",
            "--reference",
            "r.wav",
            "--name",
            "Alpha",
            "--voice-id",
            "vox-alpha"
        ])
        .is_err()
    );
    assert!(
        crate::Cli::try_parse_from([
            "ears",
            "speaker",
            "enroll",
            "--profile",
            "p.toml",
            "--reference",
            "a.wav",
            "b.wav",
            "c.wav",
            "--name",
            "Alpha",
            "--consent-enrollment"
        ])
        .is_ok()
    );
}

#[test]
fn atomic_config_edit_keeps_exact_private_backup_and_refuses_concurrent_bytes() {
    let root = temp();
    let path = root.join("config.toml");
    let before = "# original\n[dictation]\nserver_url = 'fixture'\n";
    std::fs::write(&path, before).unwrap();
    let backup = files::replace_config(&path, before, "# edited\n").unwrap();
    assert_eq!(std::fs::read_to_string(&backup).unwrap(), before);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "# edited\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(backup).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    assert!(files::replace_config(&path, before, "wrong").is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "# edited\n");
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn config_symlinks_are_not_replaced_or_followed_for_writes() {
    let root = temp();
    let target = root.join("actual.toml");
    let link = root.join("config.toml");
    std::fs::write(&target, "# unchanged").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(files::replace_config(&link, "# unchanged", "# unwanted").is_err());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "# unchanged");
    assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn configure_preview_has_no_model_registry_or_config_write_side_effects() {
    let root = temp();
    let profile = root.join("profile.toml");
    let config = root.join("config.toml");
    std::fs::write(&profile, "model = 'absent.onnx'\nvoice_ids = ['vox-alpha']\nminimum_ms = 300\nmaximum_ms = 2000\nwindow_ms = 1200\n").unwrap();
    let plan = configure(&profile, Some(&config), false, false).unwrap();
    assert_eq!(plan["applied"], false);
    assert_eq!(plan["wake_active"], false);
    assert!(!config.exists());
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    assert!(configure(&profile, Some(&config), true, false).is_err());
    assert!(!config.exists());
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn event_query_ignores_legacy_audio_rows_and_bounds_selection() {
    let root = temp();
    let log = root.join("wake.jsonl");
    std::fs::write(&log, "broken\n{\"type\":\"speaker\",\"audio\":\"must-not-appear\"}\n{\"type\":\"speaker\",\"backend\":\"fastdiar\",\"generation\":1}\n{\"type\":\"speaker\",\"backend\":\"fastdiar\",\"generation\":2}\n").unwrap();
    let result = files::events(Some(&log), 1).unwrap();
    assert_eq!(result["events"].as_array().unwrap().len(), 1);
    assert_eq!(result["events"][0]["generation"], 2);
    assert!(!result.to_string().contains("must-not-appear"));
    assert!(files::events(Some(&log), 0).is_err());
    assert!(files::events(Some(&log), 129).is_err());
    assert_eq!(
        files::events(Some(&root.join("missing")), 10).unwrap()["events"],
        json!([])
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn wrong_model_bytes_are_not_installed_even_with_explicit_apply() {
    let root = temp();
    let source = root.join("not-a-model.onnx");
    std::fs::write(&source, b"not the pinned graph").unwrap();
    assert!(files::install_model(&source, false).is_err());
    assert!(files::install_model(&source, true).is_err());
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    std::fs::remove_dir_all(root).unwrap();
}
