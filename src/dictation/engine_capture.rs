//! Capture ownership, retention and the transport cut; no detached audio consumer.
use super::*;

/// Quiet after speech before the client reports the end of an utterance:
/// 250 ms at the detector's 16 kHz clock.
const EARLY_END_SAMPLES_16K: u64 = 4_000;

impl Engine {
    /// Tell the server the speaker stopped as soon as the local detector hears
    /// a short pause, so the engine's held-back last words are flushed while
    /// the key is still held instead of on release or after the server's
    /// coarser ingress detector. Once per pause; never before speech.
    pub(super) fn end_utterance_on_local_pause(&mut self, generation: u64) {
        if !self.auto_pause.utterance_end_supported
            || self.auto_pause.local_pause.is_some()
            || self.auto_pause.draining()
            || !self.shared.is_capturing()
            || self.shared.capture_generation() != generation
        {
            return;
        }
        let Some((voice, quiet)) = self
            .auto_pause
            .runtime
            .as_ref()
            .filter(|auto| auto.pauses_on_silence())
            .and_then(|auto| auto.control.quiet_after_voice(generation))
        else {
            return;
        };
        if quiet < EARLY_END_SAMPLES_16K || self.auto_pause.ended_after_voice == Some(voice) {
            return;
        }
        self.auto_pause.ended_after_voice = Some(voice);
        self.send_text(serde_json::json!({"type": "endutterance"}).to_string());
    }

    /// Serialize the scalar snapshot with physical hold and capture transitions.
    /// This observer never advances the detector or changes capture/drain policy.
    pub(super) fn emit_auto_pause_progress(&mut self, generation: u64) {
        self.end_utterance_on_local_pause(generation);
        let capturing = self.shared.capturing.lock().unwrap();
        if !*capturing || self.shared.capture_generation() != generation {
            return;
        }
        if let Some(progress) = self
            .auto_pause
            .runtime
            .as_mut()
            .and_then(|auto| auto.control.progress(generation, self.shared.ptt_held()))
        {
            self.shared
                .emit(DictationEvent::AutoPauseProgress(progress));
        }
    }

    /// Connecting/retry work must service local capture too. Offline audio is
    /// never replayed into a later target; only the independent VAD clock runs.
    pub(super) fn service_disconnected_capture(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
    ) -> Result<bool> {
        if !self.shared.is_running() || matches!(self.poll_commands()?, Some(Flow::Exit)) {
            return Ok(false);
        }
        let capturing = self.shared.is_capturing();
        let generation = self.shared.capture_generation();
        if capturing != self.was_capturing
            || (capturing && self.auto_pause.capture_generation != Some(generation))
        {
            self.buffer.discard();
            self.router.discard_pending();
            self.utterance.clear();
            self.on_capture_edge(capturing)?;
        }
        if capturing {
            if let Some(auto) = &mut self.auto_pause.runtime {
                if !auto.control.active(generation) {
                    auto.start(generation);
                }
            }
        }
        for _ in 0..256 {
            let Ok(chunk) = audio_rx.try_recv() else {
                break;
            };
            if !capturing
                || !self.shared.is_capturing()
                || self.shared.capture_generation() != generation
            {
                continue;
            }
            self.emit_audio_level(generation, &chunk);
            if let Some(err) = self
                .auto_pause
                .runtime
                .as_mut()
                .and_then(|auto| auto.observe(&chunk).err())
            {
                self.auto_pause.runtime = None;
                self.shared.emit(DictationEvent::Error {
                    message: format!("auto-pause disabled: {err:#}"),
                });
            }
            self.emit_auto_pause_progress(generation);
        }
        if capturing
            && audio_rx.is_empty()
            && self
                .auto_pause
                .runtime
                .as_ref()
                .is_some_and(|auto| auto.control.due(generation))
        {
            if self.shared.pause_capture_if_current(generation).is_some() {
                self.on_capture_edge(false)?;
                self.shared.emit(DictationEvent::Finalization {
                    capture_generation: generation,
                    state: FinalizationState::Unconfirmed,
                });
                self.shared.emit(DictationEvent::Error {
                    message:
                        "dictation paused locally while offline; no ASR finalization was available"
                            .into(),
                });
            }
        }
        self.discard_history();
        Ok(true)
    }

    /// Called both before work and after an awaited read, before any stale effects.
    pub(super) fn interrupted_drain(&mut self) -> Result<Option<Flow>> {
        if self.auto_pause.local_pause.is_some() {
            return Ok(
                if self.auto_pause.accepts(self.shared.capture_generation()) {
                    None
                } else {
                    Some(self.finish_local_pause(
                        false,
                        Some("capture generation superseded pending ASR finalization"),
                    ))
                },
            );
        }
        if !self.auto_pause.draining()
            || (self.shared.is_capturing()
                && self.auto_pause.accepts(self.shared.capture_generation()))
        {
            return Ok(None);
        }
        if !self.shared.is_capturing() && self.was_capturing {
            self.on_capture_edge(false)?;
        }
        self.abort_auto_pause();
        Ok(Some(Flow::Restart))
    }

    pub(super) fn advance_capture(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
        encoder: &mut Option<kaudio::ogg_opus::Encoder>,
    ) -> Result<Option<Flow>> {
        if let Some(flow) = self.interrupted_drain()? {
            return Ok(Some(flow));
        }
        if self.auto_pause.local_pause.is_some() {
            return Ok(self.advance_pending_capture());
        }
        let capturing = self.shared.is_capturing();
        let generation = self.shared.capture_generation();
        if capturing
            && self.was_capturing
            && self.auto_pause.pauses_on_silence()
            && self
                .auto_pause
                .capture_generation
                .is_some_and(|old| old != generation)
        {
            for _ in audio_rx.try_iter() {} // Untagged old-generation audio is not replayable.
            self.abort_auto_pause();
            return Ok(Some(Flow::Restart));
        }
        if capturing != self.was_capturing {
            // A push-to-talk release is an explicit end: ask the server for the
            // tail its model still holds instead of dropping it (trx-vfq5.11).
            if !capturing {
                if let Some(flow) = self.begin_release_drain(audio_rx, encoder)? {
                    return Ok(Some(flow));
                }
                if self.auto_pause.local_pause.is_some() {
                    return Ok(None);
                }
            }
            self.on_capture_edge(capturing)?;
            if !capturing && self.auto_pause.pauses_on_silence() {
                return Ok(Some(Flow::Restart));
            }
        }
        if capturing {
            self.evaluate_profiles(false)?;
        }
        Ok(None)
    }

    /// Own retention, activity scoring and its scalar progress as one observation.
    /// A replay has already passed these observers; it must not advance either clock twice.
    /// Emit a scalar level for level displays, at most every 20 ms.
    fn emit_audio_level(&mut self, generation: u64, pcm: &[f32]) {
        let due = self
            .last_level_at
            .is_none_or(|at| at.elapsed() >= Duration::from_millis(20));
        if !due || pcm.is_empty() {
            return;
        }
        self.last_level_at = Some(Instant::now());
        let (peak, rms) = audio_level(pcm);
        if super::super::verbose()
            && self
                .last_level_log_at
                .is_none_or(|at| at.elapsed() >= Duration::from_secs(1))
        {
            self.last_level_log_at = Some(Instant::now());
            super::super::vlog!(
                "audio-input: generation={generation} samples={} peak={peak} rms={rms}",
                pcm.len()
            );
        }
        self.shared.emit(DictationEvent::AudioLevel {
            capture_generation: generation,
            peak,
            rms,
        });
    }

    pub(super) fn observe_capture(
        &mut self,
        chunk: &[f32],
        context: &CommitContext,
        generation: u64,
    ) -> Option<Flow> {
        self.emit_audio_level(generation, chunk);
        let retention_error = self
            .history
            .as_mut()
            .and_then(|history| history.record_capture(chunk, context).err());
        if let Some(err) = retention_error {
            self.history = None; // Never fall back to known-clipped slicing.
            self.shared.audio_history.store(false, Ordering::SeqCst);
            let message = format!("retention stopped: {err:#}");
            self.shared.emit(DictationEvent::AudioHistory {
                active: false,
                note: Some(message.clone()),
            });
            self.shared.emit(DictationEvent::Error { message });
        }
        let was_draining = self.auto_pause.draining();
        let activity_error = self
            .auto_pause
            .runtime
            .as_mut()
            .and_then(|auto| auto.observe(chunk).err());
        if let Some(err) = activity_error {
            self.auto_pause.runtime = None;
            if was_draining {
                return Some(self.auto_pause_failure(&format!(
                    "speech detector failed during finalization: {err:#}"
                )));
            }
            self.shared.emit(DictationEvent::Error {
                message: format!("auto-pause disabled: {err:#}"),
            });
        }
        self.emit_auto_pause_progress(generation);
        None
    }

    pub(super) fn capture_batch(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
        encoder: &mut Option<kaudio::ogg_opus::Encoder>,
    ) -> Result<Option<Flow>> {
        self.capture_batch_with(audio_rx, encoder, capture_context)
    }

    pub(super) fn capture_batch_with(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
        encoder: &mut Option<kaudio::ogg_opus::Encoder>,
        mut read_context: impl FnMut(Option<String>) -> CommitContext,
    ) -> Result<Option<Flow>> {
        let capturing = self.shared.is_capturing();
        let generation = self.shared.capture_generation();
        // A paused wake listener still delivers PCM. Only query the OS when
        // history will actually consume it, and never reuse a previous batch's
        // app or Secure Input decision.
        let mut context = None;
        // Callback fragments may be sub-millisecond. Bound work without limiting
        // throughput below normal small-buffer capture rates.
        for _ in 0..256 {
            if capturing
                && (!self.shared.is_capturing() || self.shared.capture_generation() != generation)
            {
                break;
            }
            let replay = if !self.auto_pause.draining() {
                self.auto_pause.replay.pop_front()
            } else {
                None
            };
            let (chunk, observed) = match replay {
                Some(chunk) => (chunk, self.auto_pause.replay_observed),
                None => match audio_rx.try_recv() {
                    Ok(chunk) => (chunk, false),
                    Err(_) => break,
                },
            };
            if !capturing {
                continue;
            }
            if self.auto_pause.local_pause.is_some() {
                if let Some(flow) = self.buffer_pending_capture(chunk) {
                    return Ok(Some(flow));
                }
                continue;
            }
            if !observed {
                let context = context.get_or_insert_with(|| {
                    if self
                        .history
                        .as_ref()
                        .is_some_and(AudioHistory::client_vad_enabled)
                    {
                        read_context(self.effective_lang.clone())
                    } else {
                        CommitContext::default()
                    }
                });
                // A focus query can block while a hotkey ends this generation.
                if !self.shared.is_capturing() || self.shared.capture_generation() != generation {
                    break;
                }
                if let Some(flow) = self.observe_capture(&chunk, context, generation) {
                    return Ok(Some(flow));
                }
            }
            let bytes = match encoder.as_mut() {
                Some(enc) => enc.encode_page(&chunk).context("opus encode failed")?,
                None => encode_chunk(&chunk),
            };
            if !bytes.is_empty() {
                if let Some(writer) = &self.writer {
                    let _ = writer.send(WriterCommand::Audio(bytes));
                }
            }
        }
        Ok(None)
    }

    pub(super) fn begin_idle_drain(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
        encoder: &mut Option<kaudio::ogg_opus::Encoder>,
    ) -> Result<Option<Flow>> {
        // Snapshot ownership once: a concurrent new capture may invalidate this
        // barrier, but must not turn a due(old)/begin(new) race into a fatal error.
        let generation = self.shared.capture_generation();
        if !self.shared.is_capturing()
            || !self.auto_pause.replay.is_empty()
            || !audio_rx.is_empty()
            || self.shared.ptt_held()
            || !self
                .auto_pause
                .runtime
                .as_ref()
                .is_some_and(|auto| auto.control.due(generation))
        {
            // A physical hold outranks silence; say so when that is what held it off.
            if self.shared.ptt_held()
                && self
                    .auto_pause
                    .runtime
                    .as_ref()
                    .is_some_and(|auto| auto.control.due(generation))
            {
                crate::dictation::vlog!(
                    "auto-pause: due at generation {generation}, kept capturing by a held shortcut"
                );
            }
            return Ok(None);
        }
        let request_id = self
            .auto_pause
            .runtime
            .as_mut()
            .unwrap()
            .control
            .begin(generation, Instant::now())?;
        if !self.begin_local_pause(generation, request_id)? {
            return Ok(None);
        }
        if let Some(encoder) = encoder.as_mut() {
            let bytes = match flush_opus_for_drain(encoder) {
                Ok(bytes) => bytes,
                Err(err) => {
                    return Ok(Some(self.auto_pause_failure(&format!(
                        "Opus tail finalization failed: {err:#}"
                    ))));
                }
            };
            if self
                .writer
                .as_ref()
                .is_none_or(|writer| writer.send(WriterCommand::Audio(bytes)).is_err())
            {
                return Ok(Some(self.auto_pause_failure(
                    "transcription writer disconnected during Opus tail flush",
                )));
            }
        }
        if !self.auto_pause.supported {
            return Ok(None);
        }
        let request = serde_json::json!({"type":"drain", "request_id":request_id}).to_string();
        if self
            .writer
            .as_ref()
            .is_none_or(|writer| writer.send(WriterCommand::Text(request)).is_err())
        {
            return Ok(Some(self.auto_pause_failure(
                "transcription writer disconnected before drain",
            )));
        }
        eprintln!("auto-pause: local capture paused; ordered ASR finalization pending");
        Ok(None)
    }
}

/// Peak and RMS of a PCM chunk as 0-255 bytes. Quiet input stays quiet; no
/// gain, limiter or noise gate is applied, so the display shows what the
/// engine actually hears.
pub(crate) fn audio_level(pcm: &[f32]) -> (u8, u8) {
    let mut peak = 0.0_f32;
    let mut sum = 0.0_f64;
    for sample in pcm {
        let value = if sample.is_finite() { *sample } else { 0.0 };
        peak = peak.max(value.abs());
        sum += f64::from(value) * f64::from(value);
    }
    let rms = (sum / pcm.len() as f64).sqrt() as f32;
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    (byte(peak), byte(rms))
}

#[cfg(test)]
mod level_tests {
    use super::audio_level;

    #[test]
    fn levels_are_scaled_without_gain_or_gating() {
        assert_eq!(audio_level(&[]), (0, 0), "empty chunk is silent, not NaN");
        assert_eq!(audio_level(&[0.0; 8]), (0, 0));
        assert_eq!(audio_level(&[1.0, -1.0]), (255, 255));
        // NaN counts as silence: the peak comes from the finite sample and the
        // RMS is averaged over both.
        let (peak, rms) = audio_level(&[f32::NAN, 0.5]);
        assert_eq!((peak, rms), (128, 90));
        // A quiet signal stays quiet: no implicit gain.
        let (peak, rms) = audio_level(&[0.05, -0.05]);
        assert_eq!(peak, 13);
        assert!(rms <= peak, "RMS never exceeds peak");
    }
}
