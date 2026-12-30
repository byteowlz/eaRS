//! Same opening decisions as the TinyASR browser worker. Only the detector
//! sees filtered audio. The decoder always gets the original retained prefix.

use ::tinyasr::{Vad, VadState, lid};

use super::RATE;

const FRAME: usize = 512;
const FIRST: usize = RATE * 16 / 10;
const STEP: usize = RATE * 4 / 10;
const RETRY: usize = RATE * 8;
const LIMIT: usize = RATE * 296 / 10;
const PRE_ROLL: usize = 13 * FRAME;

pub(super) struct Detector {
    pub(super) vad: Vad,
    pub(super) lid: lid::Model,
}

#[derive(Default)]
pub(super) struct Opening {
    pub(super) audio: Vec<f32>,
    state: VadState,
    checked: usize,
    voiced: usize,
    next: usize,
}

impl Opening {
    // At most one 80 ms block is added per call, so the final check still
    // fits in TinyLID's 30 s input even with a partial Silero frame.
    pub(super) fn push(
        &mut self,
        audio: &[f32],
        detector: &Detector,
        languages: &[&'static str],
    ) -> Option<&'static str> {
        self.audio.extend_from_slice(audio);
        while self.checked + FRAME <= self.audio.len() {
            let frame = &self.audio[self.checked..self.checked + FRAME];
            if detector.vad.chunk(&mut self.state, frame) >= 0.5 {
                self.voiced += 1;
            }
            self.checked += FRAME;
            if self.checked < FIRST {
                continue;
            }
            if self.voiced == 0 {
                // Don't retain an unbounded leading silence. Preserve both
                // the Silero grid and the true sample offset for word times.
                self.audio.drain(..self.checked - PRE_ROLL);
                self.checked = PRE_ROLL;
            } else if self.checked >= LIMIT {
                if let Some(code) = self.finish(detector, languages) {
                    return Some(code);
                }
                // A long spell of unidentified audio is not permission to
                // guess a language. Give the next opening a fresh chance.
                *self = Self::default();
                break;
            } else if self.voiced >= 6 && self.checked >= self.next.max(FIRST) {
                let next = self.next.max(FIRST);
                self.next = next + if next >= RETRY { 2 * RATE } else { STEP };
                if let Some(code) =
                    detect(&detector.lid, &self.audio[..self.checked], languages, false)
                {
                    return Some(code);
                }
            }
        }
        None
    }

    pub(super) fn finish(
        &self,
        detector: &Detector,
        languages: &[&'static str],
    ) -> Option<&'static str> {
        if self.voiced == 0 {
            return None;
        }
        detect(&detector.lid, &self.audio, languages, true)
    }
}

fn detect(
    lid: &lid::Model,
    audio: &[f32],
    languages: &[&'static str],
    last: bool,
) -> Option<&'static str> {
    let (lang, score) = lid.detect(audio, languages)?;
    let threshold = if last || audio.len() >= 4 * RATE {
        0.5
    } else {
        0.85
    };
    let retry = if last {
        audio.len() >= RETRY + 2 * RATE
    } else {
        audio.len() == RETRY
    };
    let accepted = score >= threshold
        || (retry
            && matches!(lang.as_str(), "de" | "en")
            && (0.2..0.5).contains(&score)
            && lid
                .detect(&lowpass(audio), languages)
                .is_some_and(|(other, p)| lang == other && p >= 0.5));
    languages
        .iter()
        .copied()
        .find(|code| accepted && *code == lang)
}

// Two biquads implement the browser's fourth-order 3.4 kHz Butterworth.
fn lowpass(audio: &[f32]) -> Vec<f32> {
    let mut samples = audio.to_vec();
    let w = std::f64::consts::TAU * 3400.0 / RATE as f64;
    let c = w.cos();
    for q in [0.541196100146197, 1.306562964876377] {
        let a = w.sin() / (2.0 * q);
        let b = (1.0 - c) / (2.0 * (1.0 + a));
        let a1 = -2.0 * c / (1.0 + a);
        let a2 = (1.0 - a) / (1.0 + a);
        let (mut u, mut v) = (0.0, 0.0);
        for sample in &mut samples {
            let x = f64::from(*sample);
            let y = b * x + u;
            u = 2.0 * b * x - a1 * y + v;
            v = b * x - a2 * y;
            *sample = y as f32;
        }
    }
    samples
}
