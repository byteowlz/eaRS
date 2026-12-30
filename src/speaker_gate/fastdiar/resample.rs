//! Offline ingress conversion: compensate FFT delay and preserve source duration.
use rubato::{FftFixedInOut, Resampler};

use crate::speaker_gate::Reason;

pub(crate) const REVISION: &str = "ears-rubato015-delay-compensated-v1";

pub(crate) fn exact_16k(pcm: &[f32]) -> Result<Vec<f32>, Reason> {
    let expected = pcm.len() * super::SAMPLE_RATE / crate::speaker_gate::SAMPLE_RATE;
    let mut resampler =
        FftFixedInOut::<f32>::new(24_000, 16_000, 1024, 1).map_err(|_| Reason::ProviderError)?;
    let delay = resampler.output_delay();
    let mut output = resampler.output_buffer_allocate(true);
    let mut result = Vec::with_capacity(expected + delay + resampler.output_frames_max());
    for chunk in pcm.chunks(resampler.input_frames_max()) {
        let (_, produced) = resampler
            .process_partial_into_buffer(Some(&[chunk]), &mut output, None)
            .map_err(|_| Reason::ProviderError)?;
        result.extend_from_slice(&output[0][..produced]);
    }
    // Filter-tail extension only; never counted as extra voice evidence or used to
    // meet a minimum duration. The provider checked the real source span first.
    while result.len() < delay + expected {
        let (_, produced) = resampler
            .process_partial_into_buffer::<&[f32], _>(None, &mut output, None)
            .map_err(|_| Reason::ProviderError)?;
        if produced == 0 {
            return Err(Reason::ProviderError);
        }
        result.extend_from_slice(&output[0][..produced]);
    }
    Ok(result[delay..delay + expected].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_duration_and_tail_alignment_not_fft_chunk_length() {
        for count in [1920, 7200, 7201, 14_400, 19_200, 36_480, 240_000] {
            let mut pcm = vec![0.0; count];
            // A late impulse detects lost suffixes and uncompensated filter latency.
            let impulse = count - 60;
            pcm[impulse] = 1.0;
            let converted = exact_16k(&pcm).expect("resampling fixture");
            assert_eq!(converted.len(), count * 2 / 3);
            let peak = converted
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(i, _)| i)
                .unwrap();
            assert!(
                peak.abs_diff(impulse * 2 / 3) <= 1,
                "count={count}, peak={peak}"
            );
        }
    }
}
