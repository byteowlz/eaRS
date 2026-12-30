//! Removed engines (legacy Parakeet, Kyutai) must not become aliases for another one.

use std::process::Command;

#[test]
fn legacy_engine_is_rejected_by_all_entry_points() {
    for engine in ["parakeet", "kyutai", "moshi"] {
        for (binary, args) in [
            (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
            (env!("CARGO_BIN_EXE_ears-server"), vec![]),
            (env!("CARGO_BIN_EXE_ears-dictation"), vec![]),
        ] {
            let output = Command::new(binary)
                .args(args)
                .args(["--engine", engine])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{binary}: {output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!("invalid value '{engine}'")),
                "{stderr}"
            );
        }
    }
}

#[test]
fn kyutai_server_flags_are_gone() {
    for (binary, args) in [
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
        (env!("CARGO_BIN_EXE_ears-server"), vec![]),
    ] {
        for flag in [
            &["--hf-repo", "kyutai/stt-1b-en_fr-candle"][..],
            &["--with-kyutai"],
            &["--verbose-injection"],
        ] {
            let output = Command::new(binary)
                .args(&args)
                .args(flag)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{binary} accepted {flag:?}");
        }
    }
}

/// A client-only build has no engine: starting a server fails clearly, before
/// any config, pid file or listener is created.
#[cfg(not(any(
    feature = "parakeet-rs",
    feature = "parakeet-tdt",
    feature = "moonshine",
    feature = "transcribe-cpp",
    feature = "parakeet-ultra",
    feature = "voxtral",
    all(unix, any(feature = "earlybird", feature = "cohere-redux"))
)))]
#[test]
fn engine_less_build_refuses_to_serve() {
    let dir = tempfile::tempdir().unwrap();
    for (binary, args) in [
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "start"]),
        (env!("CARGO_BIN_EXE_ears-server"), vec![]),
    ] {
        let output = Command::new(binary)
            .args(&args)
            .env("XDG_CONFIG_HOME", dir.path().join("config"))
            .env("XDG_STATE_HOME", dir.path().join("state"))
            .env("HOME", dir.path())
            .output()
            .unwrap();
        assert!(!output.status.success(), "{binary} {args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("this build has no ASR engine"), "{stderr}");
    }
    assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
}

#[cfg(feature = "parakeet-rs")]
#[test]
fn nemotron_remains_available_and_legacy_flags_are_gone() {
    for (binary, args) in [
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
        (env!("CARGO_BIN_EXE_ears-server"), vec![]),
    ] {
        let output = Command::new(binary)
            .args(&args)
            .arg("--help")
            .output()
            .unwrap();
        assert!(output.status.success());
        let help = String::from_utf8_lossy(&output.stdout);
        assert!(help.contains("--parakeet-rs-model"), "{help}");
        assert!(help.contains("--parakeet-rs-lang"), "{help}");
        for flag in [
            "--parakeet-device",
            "--parakeet-model-dir",
            "--parakeet-repo",
        ] {
            let output = Command::new(binary)
                .args(&args)
                .arg(flag)
                .arg("unused")
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{binary} accepted {flag}");
        }
    }
    let output = Command::new(env!("CARGO_BIN_EXE_ears-dictation"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&output.stdout).contains("parakeet-rs"));
}

#[cfg(feature = "parakeet-tdt")]
#[test]
fn parakeet_tdt_flags_are_offered_by_both_server_entry_points() {
    for (binary, args) in [
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
        (env!("CARGO_BIN_EXE_ears-server"), vec![]),
    ] {
        let output = Command::new(binary)
            .args(&args)
            .arg("--help")
            .output()
            .unwrap();
        assert!(output.status.success());
        let help = String::from_utf8_lossy(&output.stdout);
        for flag in [
            "--parakeet-tdt-model",
            "--parakeet-tdt-interim-ms",
            "--parakeet-tdt-instances",
            "--parakeet-tdt-threads",
            "parakeet-tdt",
        ] {
            assert!(help.contains(flag), "{binary} lacks {flag}: {help}");
        }
        // v3 detects the language itself: no language flag to fake a selector.
        assert!(!help.contains("--parakeet-tdt-lang"), "{help}");
    }
}

#[cfg(all(unix, feature = "earlybird"))]
#[test]
fn earlybird_requires_explicit_runtime_and_selection() {
    let dir = tempfile::tempdir().unwrap();
    for (binary, args) in [
        (env!("CARGO_BIN_EXE_ears"), vec!["server", "run"]),
        (env!("CARGO_BIN_EXE_ears-server"), vec![]),
    ] {
        let output = Command::new(binary)
            .args(args)
            .args(["--engine", "earlybird"])
            .env("XDG_CONFIG_HOME", dir.path().join("config"))
            .env("XDG_STATE_HOME", dir.path().join("state"))
            .env("HOME", dir.path())
            .env_remove("EARS_EARLYBIRD_PYTHON")
            .env_remove("EARS_EARLYBIRD_MODEL")
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("EARS_EARLYBIRD_PYTHON"), "{stderr}");
    }
}
