//! Causal gain for low-level speech. One instance per 24 kHz PCM stream.
//! Meter the input in fixed 20 ms frames, independent of transport packets.

const FRAME: usize = 480;
const MAX_GAIN: f32 = 10.0;
const LOUD_PEAK: f32 = 0.035;
const HOLD_FRAMES: usize = 60;

pub(crate) struct AdaptiveGain {
    energy: f32,
    samples: usize,
    levels: [f32; 8],
    next: usize,
    quiet_for: usize,
    loud_for: usize,
    gain: f32,
}

impl AdaptiveGain {
    pub(crate) fn new() -> Self {
        Self {
            energy: 0.0,
            samples: 0,
            levels: [0.0; 8],
            next: 0,
            quiet_for: 0,
            loud_for: 0,
            gain: 1.0,
        }
    }

    pub(crate) fn apply(&mut self, pcm: &mut [f32]) {
        for sample in pcm {
            let input = *sample;
            if input.abs() >= LOUD_PEAK {
                // A loud onset must pass through unchanged, even mid-frame.
                self.loud_for = HOLD_FRAMES;
                self.quiet_for = 0;
                self.gain = 1.0;
            }
            self.energy += input * input;
            self.samples += 1;
            let target = if self.quiet_for > 0 { MAX_GAIN } else { 1.0 };
            // Smooth the transition over roughly 20 ms.
            self.gain += (target - self.gain).clamp(-9.0 / FRAME as f32, 9.0 / FRAME as f32);
            *sample = input * self.gain;
            if self.samples == FRAME {
                self.finish_frame();
            }
        }
    }

    fn finish_frame(&mut self) {
        let rms = (self.energy / FRAME as f32).sqrt();
        self.energy = 0.0;
        self.samples = 0;
        self.loud_for = self.loud_for.saturating_sub(1);
        self.quiet_for = self.quiet_for.saturating_sub(1);
        // Require modulation between audible frames. Neither a constant
        // noise floor nor the transition from digital silence suffices.
        if self.loud_for == 0
            && rms >= 0.0001
            && self
                .levels
                .iter()
                .any(|&old| old >= 0.0001 && (old > rms * 2.0 || rms > old * 2.0))
        {
            self.quiet_for = HOLD_FRAMES;
        }
        self.levels[self.next] = rms;
        self.next = (self.next + 1) % self.levels.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet() -> Vec<f32> {
        (0..FRAME * 32)
            .map(|i| if (i / FRAME) % 2 == 0 { 0.0004 } else { -0.002 })
            .collect()
    }

    #[test]
    fn packet_size_and_future_audio_cannot_affect_output() {
        let mut input = quiet();
        input.extend([0.8, -1.0, 0.6]);
        input.extend(quiet());
        let mut whole = input.clone();
        AdaptiveGain::new().apply(&mut whole);
        for size in [1, FRAME - 1, FRAME, 1920, 5000] {
            let mut chunks = input.clone();
            let mut gain = AdaptiveGain::new();
            for chunk in chunks.chunks_mut(size) {
                gain.apply(chunk);
            }
            assert_eq!(whole, chunks);
        }
        let mut prefix = quiet();
        AdaptiveGain::new().apply(&mut prefix);
        assert_eq!(prefix, whole[..prefix.len()]);
        assert!(prefix.last().unwrap().abs() > 0.019);
        for (src, dst) in input.iter().zip(whole) {
            assert!(src.abs() <= dst.abs() && dst.abs() <= (MAX_GAIN * src.abs()).min(1.0));
            if src.abs() >= LOUD_PEAK {
                assert_eq!(*src, dst);
            }
        }
    }

    #[test]
    fn silence_steady_noise_and_repeated_loud_onsets_pass_unchanged() {
        let mut input = vec![0.0; FRAME * 10];
        input.extend((0..FRAME * 50).map(|i| if i % 2 == 0 { 0.001 } else { -0.001 }));
        for _ in 0..3 {
            input.push(0.1);
            input.extend(quiet());
        }
        let original = input.clone();
        AdaptiveGain::new().apply(&mut input);
        assert_eq!(original, input);
    }

    #[test]
    fn recovers_after_transient_and_releases_in_silence() {
        let mut gain = AdaptiveGain::new();
        gain.apply(&mut [0.8]);
        let mut low = quiet().repeat(3);
        gain.apply(&mut low);
        assert_eq!(&low[..FRAME * 32], quiet().as_slice());
        assert!(low.last().unwrap().abs() > 0.019);
        gain.apply(&mut vec![0.0; FRAME * (HOLD_FRAMES + 2)]);
        let mut flat = vec![0.001; FRAME * 4];
        gain.apply(&mut flat);
        assert_eq!(flat, vec![0.001; FRAME * 4]);
    }
}
