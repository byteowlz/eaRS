//! Local capture cut and the separately owned, bounded ASR completion window.
use super::*;

/// At most one second of capture queued at release is sent before the drain.
const RELEASE_TAIL_SAMPLES: usize = 24_000;

impl Engine {
    pub(super) fn begin_local_pause(&mut self, generation: u64, request_id: u64) -> Result<bool> {
        let cancel_epoch = self.shared.cancel_epoch.load(Ordering::SeqCst);
        let target = (self.target_reader)();
        let secure_at_pause = (self.secure_input_reader)(target.as_ref().and_then(|t| t.pid));
        // Preserve the old wake-strip ownership before rearming the wake listener.
        if self.shared.take_wake_started() {
            self.router
                .arm_wake_strip(&self.config.dictation.wake.strip_words, 3);
        }
        let Some(paused_generation) = self.shared.pause_capture_if_current(generation) else {
            self.auto_pause.runtime.as_mut().unwrap().stop();
            return Ok(false);
        };
        self.enter_local_pause(
            generation,
            paused_generation,
            request_id,
            cancel_epoch,
            target,
            secure_at_pause,
        );
        eprintln!("auto-pause: local capture paused; wake rearmed; ASR finalization pending");
        Ok(true)
    }

    /// Finalize an explicit push-to-talk release through the same owned, bounded
    /// window as an idle pause: send what was captured, flush the Opus tail, ask
    /// for an ordered drain and type late words only into the unchanged target.
    /// `None` leaves the legacy immediate end in place (no drain support, a
    /// cancel, a non-hotkey stop, or nothing connected).
    pub(super) fn begin_release_drain(
        &mut self,
        audio_rx: &Receiver<Vec<f32>>,
        encoder: &mut Option<kaudio::ogg_opus::Encoder>,
    ) -> Result<Option<Flow>> {
        let Some(owner) = self.auto_pause.capture_generation else {
            return Ok(None);
        };
        let paused = self.shared.capture_generation();
        let released = self
            .shared
            .hotkey_released_generation
            .load(Ordering::SeqCst)
            == paused
            && owner.checked_add(1) == Some(paused);
        let cancelled = self.shared.hotkey_cancel_pending.load(Ordering::SeqCst)
            || self.shared.cancel_epoch.load(Ordering::SeqCst)
                != self.auto_pause.capture_cancel_epoch;
        if !released
            || cancelled
            || self.shared.is_capturing()
            || !self.auto_pause.capabilities_known
            || !self.auto_pause.supported
            || self.auto_pause.local_pause.is_some()
            || self.auto_pause.draining()
            || self.writer.is_none()
            || self.auto_pause.runtime.is_none()
        {
            if released
                && !cancelled
                && self.auto_pause.capabilities_known
                && !self.auto_pause.supported
                && !self.auto_pause.warned
            {
                self.auto_pause.warned = true;
                self.shared.emit(DictationEvent::Error {
                    message: "this server cannot finalize on key release (no ordered drain); \
                              the last words may arrive late or not at all"
                        .into(),
                });
            }
            return Ok(None);
        }
        // Audio captured before the key came up may still be queued. It belongs
        // to this utterance; bound it so a stalled loop cannot replay seconds.
        let context = if self
            .history
            .as_ref()
            .is_some_and(AudioHistory::client_vad_enabled)
        {
            capture_context(self.effective_lang.clone())
        } else {
            CommitContext::default()
        };
        let mut queued = 0usize;
        while queued < RELEASE_TAIL_SAMPLES {
            let Ok(chunk) = audio_rx.try_recv() else {
                break;
            };
            queued += chunk.len();
            if let Some(flow) = self.observe_capture(&chunk, &context, owner) {
                return Ok(Some(flow));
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
        let request_id = self
            .auto_pause
            .runtime
            .as_mut()
            .unwrap()
            .control
            .begin_release(owner, Instant::now())?;
        let target = (self.target_reader)();
        let secure_at_pause = (self.secure_input_reader)(target.as_ref().and_then(|t| t.pid));
        if self.shared.take_wake_started() {
            self.router
                .arm_wake_strip(&self.config.dictation.wake.strip_words, 3);
        }
        let cancel_epoch = self.auto_pause.capture_cancel_epoch;
        self.enter_local_pause(
            owner,
            paused,
            request_id,
            cancel_epoch,
            target,
            secure_at_pause,
        );
        if let Some(encoder) = encoder.as_mut() {
            match flush_opus_for_drain(encoder) {
                Ok(bytes) => {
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
                Err(err) => {
                    return Ok(Some(self.auto_pause_failure(&format!(
                        "Opus tail finalization failed: {err:#}"
                    ))));
                }
            }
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
        crate::dictation::vlog!("push-to-talk release: ordered ASR finalization pending");
        Ok(None)
    }

    fn enter_local_pause(
        &mut self,
        generation: u64,
        paused_generation: u64,
        request_id: u64,
        cancel_epoch: u64,
        target: Option<crate::frontmost::FrontmostApp>,
        secure_at_pause: bool,
    ) {
        self.auto_pause.local_pause = Some(LocalPause {
            owner_generation: generation,
            request_id,
            cancel_epoch,
            paused_generation,
            target,
            secure_at_pause,
            expect_ack: self.auto_pause.supported,
            deferred: Vec::new(),
        });
        let context = capture_context(self.effective_lang.clone());
        if let Some(history) = self.history.as_mut() {
            if let Err(err) = history.end_capture(&context) {
                self.shared.emit(DictationEvent::Error {
                    message: format!("audio history: {err:#}"),
                });
            }
        }
        self.shared.emit(DictationEvent::Finalization {
            capture_generation: generation,
            state: FinalizationState::Pending,
        });
        crate::dictation::vlog!("local capture ended; wake rearmed; ASR finalization pending");
    }

    fn pending_generation_matches(&self) -> bool {
        self.auto_pause.local_pause.as_ref().is_some_and(|pause| {
            pause.accepts(self.shared.capture_generation())
                && pause.cancel_epoch == self.shared.cancel_epoch.load(Ordering::SeqCst)
        })
    }

    fn pending_target_matches(&self) -> bool {
        let Some(pause) = &self.auto_pause.local_pause else {
            return false;
        };
        let Some(target) = pause.target.as_ref() else {
            return false;
        };
        // Same app and front window; titles may animate. Secure Input blocks
        // only if it began protecting the target after the pause (focus moved
        // to a password field); the live words were already typed before.
        self.pending_generation_matches()
            && (self.target_reader)().is_some_and(|now| target.same_insertion_target(&now))
            && (pause.secure_at_pause || !(self.secure_input_reader)(target.pid))
    }

    fn pending_insertion_allowed(&self) -> bool {
        self.auto_pause
            .local_pause
            .as_ref()
            .is_some_and(|pause| pause.deferred.is_empty())
            && self.pending_target_matches()
            && !self.shared.is_capturing()
            && self
                .auto_pause
                .local_pause
                .as_ref()
                .is_some_and(|pause| pause.paused_generation == self.shared.capture_generation())
    }

    fn accept_pending_word(&mut self, word: &str) -> Result<()> {
        anyhow::ensure!(
            word.len() <= 262_144,
            "pending word exceeds reconciliation bound"
        );
        if word.trim().is_empty() {
            return Ok(());
        }
        self.auto_pause.note_word(word);
        anyhow::ensure!(
            !self.auto_pause.word_overflow,
            "pending transcript exceeds reconciliation bound"
        );
        if self.pending_insertion_allowed() {
            self.on_word(word)?;
        } else {
            self.auto_pause
                .local_pause
                .as_mut()
                .unwrap()
                .deferred
                .extend(word.split_whitespace().map(str::to_owned));
        }
        Ok(())
    }

    pub(super) fn advance_pending_capture(&mut self) -> Option<Flow> {
        self.resume_held_capture();
        let generation = self
            .auto_pause
            .local_pause
            .as_ref()
            .unwrap()
            .owner_generation;
        let auto = self.auto_pause.runtime.as_mut().unwrap();
        if self.shared.is_capturing() {
            auto.control.resume(generation);
        }
        auto.control.timed_out(Instant::now()).then(|| {
            self.auto_pause_failure(
                "server finalization timed out; pending ASR tail is unconfirmed",
            )
        })
    }

    pub(super) fn buffer_pending_capture(&mut self, chunk: Vec<f32>) -> Option<Flow> {
        self.auto_pause.freeze(chunk).err().map(|err| {
            self.shared.set_capturing(false); // Never replay a partial new capture after overflow.
            self.auto_pause_failure(&err.to_string())
        })
    }

    pub(super) fn resume_held_capture(&self) {
        if self
            .auto_pause
            .local_pause
            .as_ref()
            .is_some_and(|pause| pause.paused_generation == self.shared.capture_generation())
            && self.shared.ptt_held()
            && !self.shared.is_capturing()
        {
            self.shared.set_capturing(true);
        }
    }

    pub(super) fn handle_pending_finalization(&mut self, json: &Value) -> Result<Option<Flow>> {
        self.resume_held_capture();
        let kind = json.get("type").and_then(Value::as_str);
        if !self.pending_generation_matches() {
            return Ok(Some(self.finish_local_pause(
                false,
                Some("pending ASR generation canceled or superseded; no late insertion"),
            )));
        }
        let pause = self.auto_pause.local_pause.as_ref().unwrap();
        let generation = pause.owner_generation;
        let expect_ack = pause.expect_ack;
        match kind {
            Some("capabilities") => {
                let supported =
                    json.get("features")
                        .and_then(Value::as_array)
                        .is_some_and(|features| {
                            features.iter().any(|value| {
                                value.as_str() == Some(super::super::auto_pause::DRAIN_CAPABILITY)
                            })
                        });
                self.auto_pause.supported = supported;
                self.auto_pause.capabilities_known = true;
                if expect_ack && !supported {
                    return Ok(Some(
                        self.auto_pause_failure("server withdrew ordered-drain support"),
                    ));
                }
                if !expect_ack && supported {
                    let id = self.auto_pause.local_pause.as_ref().unwrap().request_id;
                    let request = serde_json::json!({"type":"drain", "request_id":id}).to_string();
                    if self
                        .writer
                        .as_ref()
                        .is_none_or(|writer| writer.send(WriterCommand::Text(request)).is_err())
                    {
                        return Ok(Some(self.auto_pause_failure(
                            "writer disconnected before ordered finalization",
                        )));
                    }
                    self.auto_pause.local_pause.as_mut().unwrap().expect_ack = true;
                }
            }
            Some("word") => {
                if let Some(word) = json.get("word").and_then(Value::as_str) {
                    if let Err(err) = self.accept_pending_word(word) {
                        return Ok(Some(self.auto_pause_failure(&err.to_string())));
                    }
                }
            }
            Some("final") => {
                let Some(text) = json.get("text").and_then(Value::as_str) else {
                    return Ok(Some(
                        self.auto_pause_failure("final result is missing text"),
                    ));
                };
                let suffix = match self.auto_pause.missing_final_words(text) {
                    Ok(suffix) => suffix,
                    Err(err) => return Ok(Some(self.auto_pause_failure(&err.to_string()))),
                };
                for word in suffix {
                    if !self.pending_generation_matches() {
                        return Ok(Some(self.auto_pause_failure(
                            "pending ASR capture canceled; no late insertion",
                        )));
                    }
                    if let Err(err) = self.accept_pending_word(&word) {
                        return Ok(Some(self.auto_pause_failure(&err.to_string())));
                    }
                }
                self.auto_pause
                    .runtime
                    .as_mut()
                    .unwrap()
                    .control
                    .final_seen(generation);
            }
            Some("drained") if expect_ack => {
                let Some(id) = json.get("request_id").and_then(Value::as_u64) else {
                    return Ok(Some(
                        self.auto_pause_failure("invalid finalization acknowledgement"),
                    ));
                };
                let outcome = self
                    .auto_pause
                    .runtime
                    .as_mut()
                    .unwrap()
                    .control
                    .acknowledge(id, generation);
                match outcome {
                    Ok(super::super::auto_pause::Completion::Stale) => {}
                    Ok(_) => return Ok(Some(self.finish_local_pause(true, None))),
                    Err(err) => return Ok(Some(self.auto_pause_failure(&err.to_string()))),
                }
            }
            Some("enginechanged" | "error") => {
                return Ok(Some(self.auto_pause_failure(
                    "server/engine failed or changed during pending ASR finalization",
                )));
            }
            // Speech belongs to the old stream, not to the newly armed wake or
            // buffered new capture. It cannot dispatch a stale control command.
            _ => {}
        }
        Ok(None)
    }

    pub(super) fn finish_local_pause(&mut self, confirmed: bool, reason: Option<&str>) -> Flow {
        let insertion_allowed = self.pending_insertion_allowed();
        let valid_generation = self.pending_generation_matches();
        let pause = self.auto_pause.local_pause.as_ref().unwrap();
        let generation = pause.owner_generation;
        let resuming = self.shared.is_capturing()
            && pause.paused_generation.checked_add(1) == Some(self.shared.capture_generation());
        let queued = std::mem::take(&mut self.auto_pause.frozen);
        let confirmed = confirmed && valid_generation;
        let mut deferred =
            std::mem::take(&mut self.auto_pause.local_pause.as_mut().unwrap().deferred);
        if !insertion_allowed {
            let held = self.buffer.pending_text();
            if !held.is_empty() {
                deferred.insert(0, held);
            }
            self.buffer.discard();
            self.utterance.clear();
        }
        if !valid_generation {
            deferred.clear();
        }
        // A confirmed old utterance may finish its own control routing only if
        // no newer capture has started. New wake/hold ownership always wins.
        if confirmed && insertion_allowed && !self.utterance.is_empty() {
            if let Err(err) = self.complete_utterance() {
                self.buffer.discard();
                self.shared.emit(DictationEvent::Error {
                    message: format!("ASR finalization: {err:#}"),
                });
            }
        }
        self.router.discard_pending();
        if let Err(err) = self.finish_capture_session(confirmed && insertion_allowed) {
            self.buffer.discard();
            self.shared.emit(DictationEvent::Error {
                message: format!("ASR capture close: {err:#}"),
            });
        }
        if !deferred.is_empty() {
            let text = deferred.join(" ");
            // Honour only the existing, explicit transcript-retention setting.
            if let Err(err) = self.recorder.record("deferred_no_insertion", &text, &text) {
                self.shared.emit(DictationEvent::Error {
                    message: format!("deferred transcript retention: {err:#}"),
                });
            }
            self.shared.emit(DictationEvent::DeferredTranscript {
                capture_generation: generation,
                text,
                confirmed,
            });
            self.shared.emit(DictationEvent::Error {
                message:
                    "previous ASR text not inserted after capture/focus changed; retained in memory"
                        .into(),
            });
        }
        self.auto_pause.local_pause = None;
        self.auto_pause.capture_generation = None;
        let flow = if resuming {
            match self.on_capture_edge(true) {
                Ok(()) => {
                    self.auto_pause.replay = queued;
                    self.auto_pause.replay_observed = false;
                    Flow::DrainedResume
                }
                Err(err) => {
                    self.shared.set_capturing(false);
                    self.shared.emit(DictationEvent::Error {
                        message: format!("new capture failed: {err:#}"),
                    });
                    Flow::DrainedPause
                }
            }
        } else {
            Flow::DrainedPause
        };
        self.shared.emit(DictationEvent::Finalization {
            capture_generation: generation,
            state: if confirmed {
                FinalizationState::Confirmed
            } else {
                FinalizationState::Unconfirmed
            },
        });
        if !confirmed {
            self.shared.emit(DictationEvent::Error {
                message: format!(
                    "dictation paused locally; ASR tail unconfirmed: {}",
                    reason.unwrap_or("finalization failed")
                ),
            });
        }
        flow
    }
}
