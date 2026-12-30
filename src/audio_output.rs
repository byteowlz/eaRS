//! Bounded local playback for reviewing a reference before enrollment. In-memory PCM only:
//! no file, network or retention. Dropping the handle stops playback.
use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub struct Playback {
    done: Arc<AtomicBool>,
    _stream: cpal::Stream,
}

impl Playback {
    pub fn finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

/// Linear interpolation is enough to listen back; the reference itself is never resampled.
fn resample(pcm: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || pcm.is_empty() {
        return pcm.to_vec();
    }
    let len = (pcm.len() as u64 * to as u64 / from as u64) as usize;
    let step = from as f64 / to as f64;
    (0..len)
        .map(|i| {
            let x = i as f64 * step;
            let at = x.floor() as usize;
            let frac = (x - at as f64) as f32;
            let a = pcm[at.min(pcm.len() - 1)];
            let b = pcm[(at + 1).min(pcm.len() - 1)];
            a + (b - a) * frac
        })
        .collect()
}

/// Play mono PCM at `rate` on the default output device.
pub fn play(pcm: &[f32], rate: u32) -> Result<Playback> {
    if pcm.is_empty() || pcm.len() > rate as usize * 30 {
        bail!("nothing to play, or longer than 30 s");
    }
    let device = cpal::default_host()
        .default_output_device()
        .context("no audio output device")?;
    let supported = device.default_output_config()?;
    let channels = supported.channels() as usize;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let samples = Arc::new(resample(pcm, rate, config.sample_rate.0));
    let position = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let next = {
        let (samples, position, done) = (samples.clone(), position.clone(), done.clone());
        move || -> f32 {
            let at = position.fetch_add(1, Ordering::Relaxed);
            match samples.get(at) {
                Some(sample) => *sample,
                None => {
                    done.store(true, Ordering::Release);
                    0.0
                }
            }
        }
    };
    let error = |e| eprintln!("ears: playback error: {e}");
    let stream = match format {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &config,
            move |out: &mut [f32], _| {
                for frame in out.chunks_mut(channels) {
                    frame.fill(next());
                }
            },
            error,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_output_stream(
            &config,
            move |out: &mut [i16], _| {
                for frame in out.chunks_mut(channels) {
                    frame.fill((next().clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
                }
            },
            error,
            None,
        )?,
        other => bail!("unsupported output sample format {other:?}"),
    };
    stream.play()?;
    Ok(Playback {
        done,
        _stream: stream,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn listen_back_resampling_keeps_duration_and_endpoints() {
        let pcm: Vec<f32> = (0..24_000).map(|i| i as f32 / 24_000.0).collect();
        let out = super::resample(&pcm, 24_000, 48_000);
        assert_eq!(out.len(), 48_000);
        assert_eq!(out[0], 0.0);
        assert!((out[47_999] - pcm[23_999]).abs() < 1e-4);
        assert_eq!(super::resample(&pcm, 24_000, 24_000), pcm);
    }
}
