//! Conservative offline two-pass guard; no vocabulary substitutions or defaults.
use super::{Arch, Args};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeSet, process::Command, time::Instant};

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split_whitespace().map(|word| {
        word.chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect()
    })
}

fn protected(word: &str) -> bool {
    let letters: Vec<_> = word.chars().filter(|c| c.is_alphabetic()).collect();
    word.chars().any(char::is_numeric)
        || (letters.len() >= 2 && letters.iter().all(|c| c.is_uppercase()))
}

fn missing_tokens(current: &str, merged: &str) -> Vec<String> {
    let available: BTreeSet<_> = words(merged).map(|w| w.to_lowercase()).collect();
    words(current)
        .filter(|word| protected(word))
        .map(|word| word.to_lowercase())
        .collect::<BTreeSet<_>>()
        .difference(&available)
        .cloned()
        .collect()
}

fn seconds(pass: &Value, field: &str) -> Result<f64> {
    let value = pass[field].as_f64().context("Missing pass timing")?;
    ensure!(value >= 0.0, "Invalid pass timing");
    Ok(value)
}

fn select(current: Value, merged: Value) -> Result<Value> {
    for field in [
        "input_sha256",
        "model_files",
        "runtime",
        "runtime_provenance",
        "source_seconds",
        "adaptive_gain",
        "packet_ms",
        "tail_ms",
    ] {
        let expected = current.get(field).context("Missing pass provenance")?;
        ensure!(
            Some(expected) == merged.get(field),
            "Pass provenance differs: {field}"
        );
    }
    ensure!(
        current["profile"] == "current" && merged["profile"] == "merge800",
        "Unexpected pass profiles"
    );
    let before = current["text"].as_str().context("Missing current text")?;
    let after = merged["text"].as_str().context("Missing merged text")?;
    let missing = missing_tokens(before, after);
    let guard = json!({
        "selected_profile": if missing.is_empty() { "merge800" } else { "current" },
        "missing_protected_tokens": missing,
        "current_text": before,
        "merged_text": after,
        "scope": "acronym/numeric token presence only; neither confidence nor semantic equivalence"
    });
    let inference = seconds(&current, "inference_s")? + seconds(&merged, "inference_s")?;
    let loading = seconds(&current, "load_s")? + seconds(&merged, "load_s")?;
    let mut selected = if missing.is_empty() { merged } else { current };
    selected["profile"] = json!("guarded_merge");
    selected["revision_guard"] = guard;
    selected["inference_s"] = json!(inference);
    selected["load_s"] = json!(loading);
    selected["selected_pass_final_delay_proxy_s"] = selected["final_delay_proxy_s"].clone();
    // This command runs two recording-level passes, not a live two-pass stream.
    selected["final_delay_proxy_s"] = Value::Null;
    Ok(selected)
}

fn pass(args: &Args, profile: &str) -> Result<Value> {
    let output = Command::new(std::env::current_exe()?)
        .arg("--model")
        .arg(&args.model)
        .arg("--wav")
        .arg(&args.wav)
        .arg("--arch")
        .arg(match args.arch {
            Arch::Tiny => "tiny",
            Arch::Small => "small",
        })
        .args(args.adaptive_gain.then_some("--adaptive-gain"))
        .arg("--profile")
        .arg(profile)
        .arg("--packet-ms")
        .arg(args.packet_ms.to_string())
        .arg("--tail-ms")
        .arg(args.tail_ms.to_string())
        .arg("--hold-ms")
        .arg(args.hold_ms.to_string())
        .arg("--margin-ms")
        .arg(args.margin_ms.to_string())
        .output()
        .context("Starting isolated comparison pass")?;
    if !output.status.success() {
        let detail: String = String::from_utf8_lossy(&output.stderr)
            .chars()
            .take(1200)
            .collect();
        bail!("{profile} pass failed: {detail}");
    }
    serde_json::from_slice(&output.stdout).context("Invalid comparison pass JSON")
}

pub(super) fn run(args: &Args) -> Result<Value> {
    let clock = Instant::now();
    // Separate processes preserve the existing process-history isolation rule.
    let current = pass(args, "current")?;
    let merged = pass(args, "merge800")?;
    let mut selected = select(current, merged)?;
    selected["comparison_wall_s"] = json!(clock.elapsed().as_secs_f64());
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_acronym_is_not_merely_a_case_change() {
        assert_eq!(missing_tokens("Thema XYZ, API", "thema xy api"), ["xyz"]);
        assert!(missing_tokens("Thema XYZ, API", "thema xyz api").is_empty());
        assert_eq!(missing_tokens("XYZ", "XYZ123"), ["xyz"]);
    }

    #[test]
    fn numeric_changes_are_protected_but_ordinary_prose_is_not() {
        assert_eq!(
            missing_tokens("Port 8080 und M365", "Port 8000 und M365"),
            ["8080"]
        );
        assert!(missing_tokens("Eine AG nennt A", "Die AG sagt B").is_empty());
        assert!(missing_tokens("", "Keine Vorgabe").is_empty());
    }

    fn fixture(profile: &str, text: &str) -> Value {
        json!({"profile":profile,"text":text,"input_sha256":"same","model_files":{},
               "runtime":"same","runtime_provenance":{},"source_seconds":5,"adaptive_gain":false,"packet_ms":80,"tail_ms":2000,
               "inference_s":1.0,"load_s":0.1,"final_delay_proxy_s":0.3})
    }

    #[test]
    fn fallback_keeps_the_whole_current_text_without_substitution() {
        let value = select(
            fixture("current", "Thema XYZ"),
            fixture("merge800", "thema xy"),
        )
        .unwrap();
        assert_eq!(value["text"], "Thema XYZ");
        assert_eq!(value["revision_guard"]["selected_profile"], "current");
        assert_eq!(value["inference_s"], 2.0);
        assert!(value["final_delay_proxy_s"].is_null());
        let unchanged = select(
            fixture("current", "Eine AG"),
            fixture("merge800", "eine ag"),
        )
        .unwrap();
        assert_eq!(unchanged["text"], "eine ag");
        assert_eq!(unchanged["revision_guard"]["selected_profile"], "merge800");
    }

    #[test]
    fn mismatched_or_missing_evidence_fails_closed() {
        let original = fixture("current", "XYZ");
        let mut changed = fixture("merge800", "XYZ");
        changed["input_sha256"] = json!("different");
        assert!(select(original.clone(), changed).is_err());
        let mut boosted = fixture("merge800", "XYZ");
        boosted["adaptive_gain"] = json!(true);
        assert!(select(original.clone(), boosted).is_err());
        assert!(select(original, json!({})).is_err());
    }
}
