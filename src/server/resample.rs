//! Stateful streaming resampler for engines whose model rate differs from the
//! server's 24 kHz ingress.
//!
//! Resampling every client chunk on its own (as `kaudio::resample` does with a
//! fresh FFT resampler per call) inserts the filter delay as silence and drops
//! the undrained tail of each chunk: about 21 ms of zeros in and 16 ms of
//! speech out per 80 ms frame at 24 to 16 kHz (trx-vfq5.7). This resampler
//! keeps its input history across calls instead, so chunked output equals
//! whole-signal output.
//!
//! Rational polyphase windowed sinc (Blackman, 48 taps): output sample `n`
//! sits exactly at input position `n * in_rate / out_rate`, so there is no
//! delay. Output for the newest ~1 ms of input waits for its lookahead;
//! `flush` emits it with zero lookahead at a boundary.

/// Half the filter length, in input samples.
const HALF: usize = 24;

pub(crate) struct StreamResampler {
    /// Output/input rate ratio as `up / down`, reduced.
    up: usize,
    down: usize,
    /// One kernel per output phase (`n * down % up`), `2 * HALF` taps each.
    kernels: Vec<Vec<f32>>,
    /// Input samples from absolute index `base` on.
    history: Vec<f32>,
    base: usize,
    /// Absolute index of the next output sample.
    next_out: usize,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl StreamResampler {
    pub(crate) fn new(in_rate: usize, out_rate: usize) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be nonzero");
        let g = gcd(in_rate, out_rate);
        let (up, down) = (out_rate / g, in_rate / g);
        // Cutoff at 90 % of the lower Nyquist, in cycles per input sample.
        let fc = 0.45 * (up as f64 / down as f64).min(1.0);
        let kernels = if up == down {
            Vec::new()
        } else {
            (0..up)
                .map(|phase| {
                    let frac = phase as f64 / up as f64;
                    let taps: Vec<f64> = (0..2 * HALF)
                        .map(|k| {
                            // Tap k reads input floor(t) - HALF + 1 + k; x = t - that index.
                            let x = frac + HALF as f64 - 1.0 - k as f64;
                            let y = 2.0 * fc * x;
                            let sinc = if y.abs() < 1e-12 {
                                1.0
                            } else {
                                (std::f64::consts::PI * y).sin() / (std::f64::consts::PI * y)
                            };
                            let w = x / HALF as f64;
                            let window = if w.abs() >= 1.0 {
                                0.0
                            } else {
                                let a = std::f64::consts::PI * w;
                                0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos()
                            };
                            sinc * window
                        })
                        .collect();
                    let sum: f64 = taps.iter().sum();
                    taps.into_iter().map(|t| (t / sum) as f32).collect()
                })
                .collect()
        };
        Self {
            up,
            down,
            kernels,
            history: Vec::new(),
            base: 0,
            next_out: 0,
        }
    }

    fn passthrough(&self) -> bool {
        self.up == self.down
    }

    /// Output sample `n`, reading zeros outside the retained input.
    fn sample(&self, n: usize) -> f32 {
        let pos = n * self.down;
        let center = pos / self.up;
        let kernel = &self.kernels[pos % self.up];
        let first = center as isize + 1 - HALF as isize;
        let end = self.base + self.history.len();
        let mut acc = 0.0f32;
        for (k, weight) in kernel.iter().enumerate() {
            let idx = first + k as isize;
            if idx >= self.base as isize && (idx as usize) < end {
                acc += weight * self.history[idx as usize - self.base];
            }
        }
        acc
    }

    /// Accept input and append every output whose lookahead is available.
    pub(crate) fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.passthrough() {
            out.extend_from_slice(input);
            self.base += input.len();
            self.next_out += input.len();
            return;
        }
        self.history.extend_from_slice(input);
        let end = self.base + self.history.len();
        while (self.next_out * self.down) / self.up + HALF < end {
            out.push(self.sample(self.next_out));
            self.next_out += 1;
        }
        // Keep only what the next output still reads.
        let keep_from = ((self.next_out * self.down) / self.up + 1).saturating_sub(HALF);
        if keep_from > self.base {
            self.history.drain(..keep_from - self.base);
            self.base = keep_from;
        }
    }

    /// Emit the outputs still waiting for lookahead, reading zeros past the
    /// accepted input. Afterwards exactly `ceil(input * out_rate / in_rate)`
    /// samples have been produced; later input continues the same timeline.
    pub(crate) fn flush(&mut self, out: &mut Vec<f32>) {
        if self.passthrough() {
            return;
        }
        let total_in = self.base + self.history.len();
        let target = (total_in * self.up).div_ceil(self.down);
        while self.next_out < target {
            out.push(self.sample(self.next_out));
            self.next_out += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin() as f32 * 0.5)
            .collect()
    }

    fn resample_chunked(input: &[f32], from: usize, to: usize, chunk: usize) -> Vec<f32> {
        let mut resampler = StreamResampler::new(from, to);
        let mut out = Vec::new();
        for part in input.chunks(chunk) {
            resampler.push(part, &mut out);
        }
        resampler.flush(&mut out);
        out
    }

    fn max_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn chunked_equals_whole_signal_with_exact_length() {
        let input = tone(1000.0, 24_000.0, 24_000);
        let whole = resample_chunked(&input, 24_000, 16_000, input.len());
        assert_eq!(whole.len(), 16_000);
        // 1920 = the clients' 80 ms frame; 1237 and 7 exercise odd phases.
        for chunk in [1920, 1600, 1237, 7] {
            let chunked = resample_chunked(&input, 24_000, 16_000, chunk);
            assert_eq!(chunked.len(), 16_000, "chunk {chunk}");
            assert!(max_err(&chunked, &whole) < 1e-6, "chunk {chunk}");
        }
        // Away from the zero-padded edges, the 1 kHz tone is reproduced.
        let reference = tone(1000.0, 16_000.0, 16_000);
        let err = max_err(&whole[100..15_900], &reference[100..15_900]);
        assert!(err < 2e-3, "tone error {err}");
    }

    #[test]
    fn content_above_the_output_nyquist_is_suppressed() {
        let high = tone(10_000.0, 24_000.0, 24_000);
        let out = resample_chunked(&high, 24_000, 16_000, 1920);
        let rms = (out[100..15_000].iter().map(|s| s * s).sum::<f32>() / 14_900.0).sqrt();
        assert!(rms < 0.005, "alias rms {rms}");
    }

    #[test]
    fn mid_stream_flush_keeps_the_timeline_exact() {
        let input = tone(440.0, 24_000.0, 24_001);
        let mut resampler = StreamResampler::new(24_000, 16_000);
        let mut out = Vec::new();
        resampler.push(&input[..9_601], &mut out);
        resampler.flush(&mut out);
        assert_eq!(out.len(), 6_401); // ceil(9601 * 2 / 3)
        resampler.push(&input[9_601..], &mut out);
        resampler.flush(&mut out);
        assert_eq!(out.len(), 16_001);
        // Only the few outputs computed with zero lookahead at the flush differ.
        let whole = resample_chunked(&input, 24_000, 16_000, input.len());
        let differing = out.iter().zip(&whole).filter(|(a, b)| (*a - *b).abs() > 1e-4).count();
        assert!(differing <= HALF, "{differing} samples differ");
        // A second flush with no new input emits nothing.
        resampler.flush(&mut out);
        assert_eq!(out.len(), 16_001);
    }

    #[test]
    fn other_ratios_and_passthrough() {
        for (to, reference_rate) in [(48_000usize, 48_000.0), (22_050, 22_050.0), (8_000, 8_000.0)] {
            let input = tone(500.0, 24_000.0, 24_000);
            let out = resample_chunked(&input, 24_000, to, 1920);
            assert_eq!(out.len(), to, "24 kHz -> {to}");
            let reference = tone(500.0, reference_rate, to);
            let edge = to / 100;
            let err = max_err(&out[edge..to - edge], &reference[edge..to - edge]);
            assert!(err < 2e-3, "24 kHz -> {to}: error {err}");
        }
        let input = tone(500.0, 24_000.0, 5_000);
        assert_eq!(resample_chunked(&input, 24_000, 24_000, 1920), input);
    }
}
