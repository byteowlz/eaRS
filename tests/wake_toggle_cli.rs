//! Real headless CLI parity for native wake on/off; isolated config/state only.
#![cfg(feature = "wake-models")]
use std::{fs, process::Command};

fn call(root: &std::path::Path, action: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ears"))
        .args(["wake", action])
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_STATE_HOME", root.join("state"))
        .output()
        .unwrap()
}

#[test]
fn enable_and_disable_keep_the_detector_bindings_and_other_config() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("config/ears/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "# preserve this comment\n[dictation.wake]\nenabled=false\ncommand=['synthetic-detector']\n[dictation.wake.actions]\nhello='start_dictation'\n";
    fs::write(&path, original).unwrap();
    for (action, expected) in [("enable", true), ("disable", false)] {
        let out = call(root.path(), action);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let saved = fs::read_to_string(&path).unwrap();
        assert!(saved.contains("# preserve this comment"));
        let value: toml::Value = toml::from_str(&saved).unwrap();
        assert_eq!(
            value["dictation"]["wake"]["enabled"].as_bool(),
            Some(expected)
        );
        assert_eq!(
            value["dictation"]["wake"]["actions"]["hello"].as_str(),
            Some("start_dictation")
        );
    }
    let before: toml::Value = toml::from_str(original).unwrap();
    assert_eq!(
        before,
        toml::from_str::<toml::Value>(&fs::read_to_string(path).unwrap()).unwrap()
    );
}

#[test]
fn enabling_an_unconfigured_detector_fails_without_changing_bytes() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("config/ears/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "# still off\n[dictation.wake]\nenabled=false\n").unwrap();
    let before = fs::read(&path).unwrap();
    let out = call(root.path(), "enable");
    assert!(!out.status.success());
    assert_eq!(fs::read(path).unwrap(), before);
}
