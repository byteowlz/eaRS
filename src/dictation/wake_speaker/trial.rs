//! Speaker identification test: the tester states who is speaking before each trial, and the
//! outcome is scored against that ground truth. Nothing here types, acts, enrolls or stores
//! audio, embeddings or named trial logs; a tally lives only as long as its caller keeps it.
//!
//! Wake detection and speaker matching stay separate: a missed wake is recorded by the tester
//! (`Outcome::WakeMiss`), while a fired wake without a resolved speaker is an abstention.
//! Only calibrated `confident` evidence names a speaker. An uncalibrated nearest candidate is
//! diagnostic and always abstains.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Live test progress, sent from the dictation engine to Settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum TrialEvent {
    /// Test mode switched; `reason` explains a refusal or an automatic end.
    State {
        active: bool,
        reason: Option<String>,
    },
    /// The wake detector fired; its exact span is being evaluated as trial `seq`.
    Wake {
        seq: u64,
        phrase: String,
        score: f32,
    },
    /// A detector peak below the wake threshold: no trial, a hint for a manual miss.
    NearMiss { phrase: String, score: f32 },
    /// Local speaker evidence for trial `seq` (the same JSON as live annotation).
    Result { seq: u64, result: Value },
    /// The speaker model or profile could not be prepared.
    Unavailable { reason: String },
}

/// Ground truth for the next trials, entered explicitly by the tester.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expected {
    /// A selected, enrolled canonical identity.
    Speaker(String),
    /// Someone who is not enrolled (or not selected for this test).
    NotEnrolled,
}

impl Expected {
    /// `none` / `not_enrolled` mean someone else; anything else is a canonical voice_id.
    pub fn parse(value: &str) -> Self {
        match value.trim() {
            "" | "none" | "not_enrolled" | "not-enrolled" => Self::NotEnrolled,
            id => Self::Speaker(id.to_owned()),
        }
    }
}

/// Scored outcome of one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    /// Expected speaker confidently matched, or a non-enrolled voice was rejected.
    Correct,
    /// A non-enrolled voice was confidently matched to an identity.
    FalseAccept { matched: String },
    /// The expected enrolled speaker was rejected as unknown.
    FalseReject,
    /// A different enrolled identity than expected was confidently matched.
    WrongSpeaker { matched: String },
    /// No decision: uncalibrated, tentative, ambiguous, too short or unavailable.
    Abstain { reason: String },
    /// The tester spoke the wake phrase and the detector did not fire.
    WakeMiss,
}

impl Outcome {
    pub fn is_wrong(&self) -> bool {
        matches!(
            self,
            Self::FalseAccept { .. } | Self::FalseReject | Self::WrongSpeaker { .. }
        )
    }

    /// One short line for a fixed-width display.
    pub fn label(&self) -> String {
        match self {
            Self::Correct => "correct".into(),
            Self::FalseAccept { matched } => format!("wrong: false accept as {matched}"),
            Self::FalseReject => "wrong: rejected the expected speaker".into(),
            Self::WrongSpeaker { matched } => format!("wrong: matched {matched}"),
            Self::Abstain { reason } => format!("no decision: {}", reason.replace('_', " ")),
            Self::WakeMiss => "wake missed".into(),
        }
    }
}

/// Score one evidence result against the stated ground truth.
pub fn classify(expected: &Expected, result: &Value) -> Outcome {
    let status = result["status"].as_str().unwrap_or("unavailable");
    let matched = result["voice_id"].as_str().filter(|id| !id.is_empty());
    match (status, matched) {
        ("confident", Some(matched)) => match expected {
            Expected::Speaker(id) if id == matched => Outcome::Correct,
            Expected::Speaker(_) => Outcome::WrongSpeaker {
                matched: matched.to_owned(),
            },
            Expected::NotEnrolled => Outcome::FalseAccept {
                matched: matched.to_owned(),
            },
        },
        ("unknown", None) => match expected {
            Expected::NotEnrolled => Outcome::Correct,
            Expected::Speaker(_) => Outcome::FalseReject,
        },
        _ => Outcome::Abstain {
            reason: result["reason"]
                .as_str()
                .filter(|_| status == "unavailable")
                .unwrap_or(status)
                .to_owned(),
        },
    }
}

/// Diagnostic cosine of a candidate, never a decision.
pub fn nearest(result: &Value, voice_id: Option<&str>) -> Option<f64> {
    let candidates = result.pointer("/evidence/candidates")?.as_array()?;
    let pick = match voice_id {
        Some(id) => candidates.iter().find(|c| c["voice_id"] == id),
        None => candidates.first(),
    }?;
    pick["nearest"].as_f64()
}

/// In-memory session counts. Score lists hold only cosines, never audio or vectors.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Tally {
    pub trials: u32,
    pub correct: u32,
    pub wrong: u32,
    pub false_accepts: u32,
    pub false_rejects: u32,
    pub wrong_speakers: u32,
    pub abstentions: u32,
    pub wake_misses: u32,
    /// Nearest cosine to the expected identity on trials where it was the speaker.
    pub expected_scores: Vec<f64>,
    /// Top candidate cosine on trials by someone not enrolled.
    pub other_scores: Vec<f64>,
}

impl Tally {
    pub fn record(&mut self, expected: &Expected, outcome: &Outcome, result: Option<&Value>) {
        self.trials += 1;
        match outcome {
            Outcome::Correct => self.correct += 1,
            Outcome::FalseAccept { .. } => self.false_accepts += 1,
            Outcome::FalseReject => self.false_rejects += 1,
            Outcome::WrongSpeaker { .. } => self.wrong_speakers += 1,
            Outcome::Abstain { .. } => self.abstentions += 1,
            Outcome::WakeMiss => self.wake_misses += 1,
        }
        if outcome.is_wrong() {
            self.wrong += 1;
        }
        let Some(result) = result else { return };
        match expected {
            Expected::Speaker(id) => {
                if let Some(score) = nearest(result, Some(id)) {
                    self.expected_scores.push(score);
                }
            }
            Expected::NotEnrolled => {
                if let Some(score) = nearest(result, None) {
                    self.other_scores.push(score);
                }
            }
        }
    }

    /// Counts with denominators; score means are diagnostics for choosing a policy.
    pub fn line(&self) -> String {
        let mean = |v: &[f64]| {
            (!v.is_empty()).then(|| format!("{:.2}", v.iter().sum::<f64>() / v.len() as f64))
        };
        let mut line = format!(
            "{} trials: {} correct, {} wrong, {} no decision, {} wake missed",
            self.trials, self.correct, self.wrong, self.abstentions, self.wake_misses
        );
        if let Some(m) = mean(&self.expected_scores) {
            line.push_str(&format!(
                "; speaker mean {m} (n={})",
                self.expected_scores.len()
            ));
        }
        if let Some(m) = mean(&self.other_scores) {
            line.push_str(&format!(
                "; others mean {m} (n={})",
                self.other_scores.len()
            ));
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn evidence(status: &str, voice_id: Option<&str>, nearest: f64) -> Value {
        json!({"status":status, "voice_id":voice_id,
            "evidence":{"candidates":[{"voice_id":"vox-a","nearest":nearest,"centroid":nearest}]}})
    }

    #[test]
    fn only_calibrated_confident_evidence_names_a_speaker() {
        let a = Expected::Speaker("vox-a".into());
        let none = Expected::NotEnrolled;
        assert_eq!(
            classify(&a, &evidence("confident", Some("vox-a"), 0.8)),
            Outcome::Correct
        );
        assert_eq!(
            classify(&none, &evidence("confident", Some("vox-a"), 0.8)),
            Outcome::FalseAccept {
                matched: "vox-a".into()
            }
        );
        assert_eq!(
            classify(
                &Expected::Speaker("vox-b".into()),
                &evidence("confident", Some("vox-a"), 0.8)
            ),
            Outcome::WrongSpeaker {
                matched: "vox-a".into()
            }
        );
        assert_eq!(
            classify(&none, &evidence("unknown", None, 0.2)),
            Outcome::Correct
        );
        assert_eq!(
            classify(&a, &evidence("unknown", None, 0.2)),
            Outcome::FalseReject
        );
        // An uncalibrated nearest candidate with a high score still abstains.
        for status in [
            "uncalibrated",
            "tentative",
            "ambiguous",
            "insufficient_audio",
            "incompatible_model",
            "no_speech",
            "overlap",
        ] {
            assert!(
                matches!(classify(&a, &evidence(status, None, 0.99)), Outcome::Abstain { ref reason } if reason == status),
                "{status}"
            );
        }
        let failed = json!({"status":"unavailable","reason":"registry_changed_restart_required"});
        assert_eq!(
            classify(&none, &failed),
            Outcome::Abstain {
                reason: "registry_changed_restart_required".into()
            }
        );
        // A malformed confident result without a name is not a match.
        assert!(matches!(
            classify(&a, &json!({"status":"confident","voice_id":null})),
            Outcome::Abstain { .. }
        ));
    }

    #[test]
    fn tally_keeps_denominators_and_separates_wake_misses() {
        let a = Expected::Speaker("vox-a".into());
        let none = Expected::NotEnrolled;
        let mut tally = Tally::default();
        for (expected, result) in [
            (&a, evidence("confident", Some("vox-a"), 0.8)),
            (&a, evidence("uncalibrated", None, 0.6)),
            (&none, evidence("confident", Some("vox-a"), 0.7)),
            (&none, evidence("unknown", None, 0.3)),
            (&a, evidence("unknown", None, 0.2)),
        ] {
            let outcome = classify(expected, &result);
            tally.record(expected, &outcome, Some(&result));
        }
        tally.record(&a, &Outcome::WakeMiss, None);
        assert_eq!(
            (
                tally.trials,
                tally.correct,
                tally.wrong,
                tally.abstentions,
                tally.wake_misses
            ),
            (6, 2, 2, 1, 1)
        );
        assert_eq!((tally.false_accepts, tally.false_rejects), (1, 1));
        assert_eq!(tally.expected_scores, vec![0.8, 0.6, 0.2]);
        assert_eq!(tally.other_scores, vec![0.7, 0.3]);
        let line = tally.line();
        assert!(line.starts_with("6 trials: 2 correct, 2 wrong, 1 no decision, 1 wake missed"));
        assert!(
            line.contains("speaker mean 0.53 (n=3)") && line.contains("others mean 0.50 (n=2)")
        );
    }

    #[test]
    fn ground_truth_parsing_and_event_wire_form_are_stable() {
        assert_eq!(Expected::parse("none"), Expected::NotEnrolled);
        assert_eq!(Expected::parse("vox-a"), Expected::Speaker("vox-a".into()));
        let wire = serde_json::to_value(TrialEvent::Wake {
            seq: 3,
            phrase: "hey_oqto".into(),
            score: 0.5,
        })
        .unwrap();
        assert_eq!(wire["stage"], "wake");
        assert_eq!(wire["seq"], 3);
    }
}
