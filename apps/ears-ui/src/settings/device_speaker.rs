//! Speaker setup and its live identification test in native Settings.
//!
//! voqx owns identities and storage (the canonical voice registry); this view selects one,
//! records or imports one reviewed reference, enrolls it for recognition only after an
//! explicit confirmation, and runs the engine's non-inserting speaker test. Selection never
//! turns annotation on, and annotation never filters. While a reference is being recorded,
//! reviewed or played, this client's dictation is paused so the wake phrase cannot start
//! dictation; every exit path (enroll, discard, leaving the view, closing Settings) resumes it.
use super::*;
use ears::dictation::wake_speaker::{
    SpeakerConfig,
    local::{EnrollmentTarget, Reference, enroll_references, setup},
    trial::{Expected, Outcome, Tally, TrialEvent, classify, nearest},
};

/// A reference waiting for review. Memory only; dropped on discard or after enrollment.
struct Draft {
    pcm: Vec<f32>,
    origin: String,
}

struct Recording {
    _capture: ears::audio::Capture,
    rx: crossbeam_channel::Receiver<Vec<f32>>,
    pcm: Vec<f32>,
}

#[derive(Default)]
struct Test {
    active: bool,
    /// Ground truth for the next tries: the selected speaker, or someone not enrolled.
    someone_else: bool,
    last: Option<String>,
    tally: Tally,
    wakes: std::collections::BTreeMap<u64, (String, f32)>,
}

#[derive(Default)]
pub(super) struct Setup {
    status: Option<std::result::Result<setup::Status, String>>,
    /// Index into the identities; the last position is "New speaker".
    browse: usize,
    draft: Option<Draft>,
    recording: Option<Recording>,
    playback: Option<ears::audio_output::Playback>,
    /// Enroll was pressed once; the next press confirms recognition-only consent.
    confirm: bool,
    busy: bool,
    /// This view stopped dictation for setup audio and must start it again.
    paused_engine: bool,
    test: Test,
}

/// What the scene shows; computed from state, written after layout.
pub(super) struct Shown {
    pub new: bool,
}

fn speaker_config(model: &crate::app::AppModel) -> SpeakerConfig {
    model.core.dictation.wake.speaker.clone()
}

impl Setup {
    fn identities(&self) -> &[setup::Identity] {
        match &self.status {
            Some(Ok(status)) => &status.directory.identities,
            _ => &[],
        }
    }
    fn browsed(&self) -> Option<&setup::Identity> {
        self.identities().get(self.browse)
    }
    fn selected(&self) -> Option<&setup::Identity> {
        let Some(Ok(status)) = &self.status else {
            return None;
        };
        let id = status.selected.as_deref()?;
        status
            .directory
            .identities
            .iter()
            .find(|i| i.voice_id == id)
    }
    fn expected(&self) -> Option<Expected> {
        let selected = self.selected()?;
        Some(if self.test.someone_else {
            Expected::NotEnrolled
        } else {
            Expected::Speaker(selected.voice_id.clone())
        })
    }
    pub(super) fn shown(&self) -> Shown {
        Shown {
            new: self.browse >= self.identities().len(),
        }
    }
}

/// Fictional identities for synthetic previews and evidence renders.
fn synthetic_status() -> setup::Status {
    let identity = |id: &str, name: &str, fit, references| setup::Identity {
        voice_id: id.into(),
        name: name.into(),
        fit,
        references,
        sources: references,
    };
    setup::Status {
        profile_configured: true,
        selected: Some("vox-fixture-a".into()),
        annotating: false,
        model: "/synthetic/encoder.onnx".into(),
        model_state: setup::ModelState::Present,
        runtime_found: true,
        minimum_ms: 300,
        maximum_ms: 2000,
        directory: setup::Directory {
            registry: "/synthetic/voice-registry".into(),
            revision: None,
            engine: "fastdiar-small-cold80-phrase-f32-v1".into(),
            model_version: "synthetic".into(),
            identities: vec![
                identity("vox-fixture-a", "Fixture A", setup::Fit::Ready, 1),
                identity("vox-fixture-b", "Fixture B", setup::Fit::None, 0),
            ],
        },
        filtering: "unsupported",
        qualification: "local-tuning-not-qualified",
    }
}

impl NativeSettings {
    /// `--preview-settings-speaker`: open the speaker view with synthetic progress.
    pub(super) fn preview_speaker(&mut self, cx: &mut Context<Self>) {
        self.details = receiver::Details::Speaker;
        self.speaker_open(cx);
        let tone: Vec<f32> = (0..38_400).map(|i| 0.2 * (i as f32 * 0.05).sin()).collect();
        self.speaker.draft = Some(Draft {
            pcm: tone,
            origin: "synthetic".into(),
        });
        let expected = Expected::Speaker("vox-fixture-a".into());
        for status in ["uncalibrated", "uncalibrated", "insufficient_audio"] {
            let result = serde_json::json!({"status":status,"voice_id":null,
                "evidence":{"candidates":[{"voice_id":"vox-fixture-a","nearest":0.71}]}});
            let outcome = classify(&expected, &result);
            self.speaker
                .test
                .tally
                .record(&expected, &outcome, Some(&result));
        }
        self.speaker
            .test
            .tally
            .record(&expected, &Outcome::WakeMiss, None);
        self.speaker.test.last =
            Some("hey_oqto 0.86: no decision: uncalibrated, nearest 0.71, 41 ms".into());
        self.sync(cx);
    }
}

fn seconds(samples: usize) -> f64 {
    samples as f64 / 24_000.0
}

fn peak_db(pcm: &[f32]) -> f64 {
    let peak = pcm.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * (peak as f64).log10()
    }
}

impl NativeSettings {
    pub(super) fn speaker_open(&mut self, cx: &mut Context<Self>) {
        self.refresh_speaker(cx);
        let setup = &mut self.speaker;
        setup.browse = setup
            .selected()
            .and_then(|s| {
                setup
                    .identities()
                    .iter()
                    .position(|i| i.voice_id == s.voice_id)
            })
            .unwrap_or(setup.identities().len());
        if setup.identities().is_empty() {
            self.say(
                "No speakers in your voice registry yet. Record a reference to enroll one.",
                cx,
            );
        }
    }

    /// Leaving the view ends the test and drops any unsaved reference.
    pub(super) fn speaker_close(&mut self, cx: &mut Context<Self>) {
        self.stop_speaker_test(cx);
        self.discard_reference(cx);
    }

    /// Settings closed: same as leaving the view. Runs from the release hook.
    pub(super) fn speaker_release(&mut self, cx: &mut gpui::App) {
        if self.speaker.test.active {
            self.model
                .read(cx)
                .send(DictationCommand::SetSpeakerTrial(false));
        }
        self.speaker.recording = None;
        self.speaker.playback = None;
        self.speaker.draft = None;
        if std::mem::take(&mut self.speaker.paused_engine) {
            crate::runtime::start_engine(cx);
        }
    }

    fn refresh_speaker(&mut self, cx: &mut Context<Self>) {
        if self.model.read(cx).configuration_is_preview {
            // Previews never read the real registry, config or microphone.
            self.speaker.status = Some(Ok(synthetic_status()));
            return;
        }
        let speaker = speaker_config(self.model.read(cx));
        self.speaker.status = Some(setup::status(&speaker).map_err(|e| format!("{e:#}")));
        let len = self.speaker.identities().len();
        self.speaker.browse = self.speaker.browse.min(len);
    }

    pub(super) fn speaker_action(&mut self, id: &str, cx: &mut Context<Self>) -> bool {
        if !id.starts_with("spk.") {
            return false;
        }
        if id != "spk.enroll" {
            self.speaker.confirm = false;
        }
        match id {
            "spk.voice.prev" | "spk.voice.next" => {
                let count = self.speaker.identities().len() + 1;
                let delta = if id.ends_with("prev") { count - 1 } else { 1 };
                self.speaker.browse = (self.speaker.browse + delta) % count;
                self.sync(cx);
            }
            "spk.use" => self.use_speaker(cx),
            "spk.annotate" => self.toggle_annotation(cx),
            "spk.reference" => {
                if self.speaker.recording.is_some() {
                    self.stop_recording(cx);
                } else {
                    self.start_recording(cx);
                }
            }
            "spk.play" => self.toggle_playback(cx),
            "spk.import" => self.import_reference(cx),
            "spk.discard" => {
                self.discard_reference(cx);
                self.say("Reference discarded. Nothing was saved.", cx);
            }
            "spk.enroll" => self.enroll(cx),
            "spk.expected.prev" | "spk.expected.next" => {
                self.speaker.test.someone_else = !self.speaker.test.someone_else;
                self.sync(cx);
            }
            "spk.test" => {
                if self.speaker.test.active {
                    self.stop_speaker_test(cx);
                } else {
                    self.start_speaker_test(cx);
                }
            }
            "spk.miss" => {
                if let Some(expected) = self.speaker.expected().filter(|_| self.speaker.test.active)
                {
                    self.speaker
                        .test
                        .tally
                        .record(&expected, &Outcome::WakeMiss, None);
                    self.speaker.test.last = Some("Wake missed (counted)".into());
                    self.sync(cx);
                }
            }
            "spk.reset" => {
                self.speaker.test.tally = Tally::default();
                self.speaker.test.last = None;
                self.say("Tally cleared.", cx);
            }
            _ => return false,
        }
        true
    }

    // ---- selection and annotation --------------------------------------

    fn apply_speaker_config(&mut self, speaker: SpeakerConfig, cx: &mut Context<Self>) {
        let running = self.model.update(cx, |m, cx| {
            m.core.dictation.wake.speaker = speaker;
            cx.notify();
            m.engine_running()
        });
        // The worker loads the selected profiles at start; a paused client resumes later.
        if running && !self.speaker.paused_engine {
            crate::runtime::restart_engine(cx);
        }
        self.refresh_speaker(cx);
    }

    fn setup_allowed(&mut self, cx: &mut Context<Self>) -> bool {
        let model = self.model.read(cx);
        if model.configuration_is_preview {
            self.say("Preview only: speaker setup is not available here.", cx);
            return false;
        }
        if !model.recognizer_change_allowed() {
            self.say("Finish dictation and let its final words settle first.", cx);
            return false;
        }
        true
    }

    fn use_speaker(&mut self, cx: &mut Context<Self>) {
        let Some(identity) = self.speaker.browsed().cloned() else {
            return;
        };
        if !self.setup_allowed(cx) {
            return;
        }
        let result = ears::config::AppConfig::path()
            .and_then(|path| setup::persist_selection(&path, &identity.voice_id));
        match result {
            Ok(speaker) => {
                let annotating = speaker.active();
                self.apply_speaker_config(speaker, cx);
                self.say(
                    format!(
                        "{} is now the speaker. Annotation stays {}.",
                        identity.name,
                        if annotating { "on" } else { "off" }
                    ),
                    cx,
                );
            }
            Err(error) => self.say(format!("Speaker not changed: {error:#}"), cx),
        }
    }

    fn toggle_annotation(&mut self, cx: &mut Context<Self>) {
        if !self.setup_allowed(cx) {
            return;
        }
        let on = !matches!(&self.speaker.status, Some(Ok(s)) if s.annotating);
        let result =
            ears::config::AppConfig::path().and_then(|path| setup::persist_annotation(&path, on));
        match result {
            Ok(speaker) => {
                self.apply_speaker_config(speaker, cx);
                self.say(
                    if on {
                        "Wake annotation on: the wake log notes who spoke. Nothing is filtered."
                    } else {
                        "Wake annotation off."
                    },
                    cx,
                );
            }
            Err(error) => self.say(format!("Annotation not changed: {error:#}"), cx),
        }
    }

    // ---- reference audio -------------------------------------------------

    /// Stop this client's dictation so the wake phrase cannot start it while recording or
    /// playing. One microphone owner at a time.
    fn pause_for_setup(&mut self, cx: &mut Context<Self>) -> bool {
        if self.speaker.paused_engine {
            return true;
        }
        if !self.setup_allowed(cx) {
            return false;
        }
        if self.speaker.test.active {
            self.stop_speaker_test(cx);
        }
        if self.model.read(cx).engine_running() {
            crate::runtime::stop_engine(cx);
            self.speaker.paused_engine = true;
        }
        true
    }

    fn resume_after_setup(&mut self, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.speaker.paused_engine) {
            crate::runtime::start_engine(cx);
        }
    }

    fn maximum_samples(&self) -> usize {
        match &self.speaker.status {
            Some(Ok(status)) => status.maximum_ms as usize * 24,
            _ => ears::dictation::wake_speaker::local::DEFAULT_MAXIMUM_MS as usize * 24,
        }
    }

    fn start_recording(&mut self, cx: &mut Context<Self>) {
        if self.speaker.busy || !self.pause_for_setup(cx) {
            return;
        }
        self.speaker.playback = None;
        let device = self.model.read(cx).core.dictation.input_device.clone();
        let (tx, rx) = crossbeam_channel::unbounded();
        let on_error: ears::audio::ErrorHook =
            std::sync::Arc::new(|message| eprintln!("ears-ui: reference recording: {message}"));
        match ears::audio::Capture::open(
            tx,
            ears::audio::InputSelection::from_name(device.as_deref()),
            on_error,
            true,
        ) {
            Ok(capture) => {
                self.speaker.draft = None;
                self.speaker.recording = Some(Recording {
                    _capture: capture,
                    rx,
                    pcm: Vec::new(),
                });
                self.message = Some(Message {
                    text: "Recording: say the wake phrase once, then press Stop.".into(),
                    until: None,
                });
                self.poll_recording_audio(cx);
                self.sync(cx);
            }
            Err(error) => {
                self.resume_after_setup(cx);
                self.say(format!("Could not open the microphone: {error:#}"), cx);
            }
        }
    }

    fn poll_recording_audio(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(50))
                    .await;
                let more = this
                    .update(cx, |this, cx| {
                        let maximum = this.maximum_samples();
                        let Some(recording) = this.speaker.recording.as_mut() else {
                            return false;
                        };
                        for chunk in recording.rx.try_iter() {
                            recording.pcm.extend(chunk);
                        }
                        if recording.pcm.len() >= maximum {
                            recording.pcm.truncate(maximum);
                            this.stop_recording(cx);
                            return false;
                        }
                        this.sync(cx);
                        true
                    })
                    .unwrap_or(false);
                if !more {
                    break;
                }
            }
        })
        .detach();
    }

    fn stop_recording(&mut self, cx: &mut Context<Self>) {
        let Some(mut recording) = self.speaker.recording.take() else {
            return;
        };
        for chunk in recording.rx.try_iter() {
            recording.pcm.extend(chunk);
        }
        let maximum = self.maximum_samples();
        recording.pcm.truncate(maximum);
        let pcm = recording.pcm;
        drop(recording._capture);
        let minimum = match &self.speaker.status {
            Some(Ok(status)) => status.minimum_ms as usize * 24,
            _ => ears::dictation::wake_speaker::local::DEFAULT_MINIMUM_MS as usize * 24,
        };
        if pcm.len() < minimum {
            self.speaker.draft = None;
            self.resume_after_setup(cx);
            return self.say("Too short to use. Record the whole wake phrase.", cx);
        }
        let text = format!(
            "Recorded {:.1} s (peak {:.0} dB). Press Play to review it, then Enroll.",
            seconds(pcm.len()),
            peak_db(&pcm)
        );
        self.speaker.draft = Some(Draft {
            pcm,
            origin: "recorded".into(),
        });
        self.say(text, cx);
    }

    fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.speaker.playback.take().is_some() {
            return self.sync(cx);
        }
        let Some(pcm) = self.speaker.draft.as_ref().map(|d| d.pcm.clone()) else {
            return;
        };
        // Played audio must not reach a listening wake detector.
        if !self.pause_for_setup(cx) {
            return;
        }
        match ears::audio_output::play(&pcm, 24_000) {
            Ok(playback) => {
                self.speaker.playback = Some(playback);
                self.watch_playback(cx);
                self.sync(cx);
            }
            Err(error) => self.say(format!("Playback failed: {error:#}"), cx),
        }
    }

    fn watch_playback(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
                let playing = this
                    .update(cx, |this, cx| {
                        let done = this.speaker.playback.as_ref().is_none_or(|p| p.finished());
                        if done && this.speaker.playback.take().is_some() {
                            this.sync(cx);
                        }
                        !done
                    })
                    .unwrap_or(false);
                if !playing {
                    break;
                }
            }
        })
        .detach();
    }

    fn import_reference(&mut self, cx: &mut Context<Self>) {
        if self.speaker.recording.is_some() || self.speaker.busy {
            return;
        }
        let maximum_ms = (self.maximum_samples() / 24) as u32;
        let paths = cx.prompt_for_paths(gpui::PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Use as reference".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = paths.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(
                cx,
                |this, cx| match ears::dictation::wake_speaker::local::read_wav(&path, maximum_ms) {
                    Ok(pcm) => {
                        let name = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let text = format!(
                            "Imported {name}, {:.1} s. Press Play to review it, then Enroll.",
                            seconds(pcm.len())
                        );
                        this.speaker.draft = Some(Draft { pcm, origin: name });
                        this.say(text, cx);
                    }
                    Err(error) => this.say(format!("Not imported: {error:#}"), cx),
                },
            );
        })
        .detach();
    }

    fn discard_reference(&mut self, cx: &mut Context<Self>) {
        self.speaker.recording = None;
        self.speaker.playback = None;
        self.speaker.draft = None;
        self.speaker.confirm = false;
        self.resume_after_setup(cx);
        self.sync(cx);
    }

    // ---- enrollment ------------------------------------------------------

    fn enroll(&mut self, cx: &mut Context<Self>) {
        if self.speaker.busy || self.speaker.recording.is_some() {
            return;
        }
        let Some(draft) = self.speaker.draft.as_ref() else {
            return self.say("Record or import a reference first.", cx);
        };
        let Some(Ok(status)) = self.speaker.status.clone() else {
            return self.say("The voice registry could not be read.", cx);
        };
        if status.model_state != setup::ModelState::Present {
            return self.say(
                "The speaker model is not installed. Run ears speaker install-model once.",
                cx,
            );
        }
        let browsed = self.speaker.browsed().cloned();
        let name = self.field("spk.name", cx);
        if browsed.is_none() && name.is_empty() {
            return self.say("Type a name for the new speaker first.", cx);
        }
        let replace = browsed.as_ref().is_some_and(|i| i.fit != setup::Fit::None);
        if !self.speaker.confirm {
            self.speaker.confirm = true;
            let who = browsed.as_ref().map_or(name.as_str(), |i| i.name.as_str());
            self.message = Some(Message {
                text: format!(
                    "Recognition only: saves this reference and {} voice profile in your voice registry. No synthesis. Press Confirm.",
                    if replace {
                        format!("replaces {who}'s")
                    } else {
                        format!("a {who}")
                    }
                ),
                until: None,
            });
            return self.sync(cx);
        }
        self.speaker.confirm = false;
        self.speaker.busy = true;
        let profile = setup::effective_profile(&speaker_config(self.model.read(cx)));
        let reference = Reference {
            pcm: draft.pcm.clone(),
            note: format!(
                "eaRS Settings reference ({}); consent: recognition only",
                draft.origin
            ),
        };
        let revision = status.directory.revision.clone();
        let target_id = browsed.as_ref().map(|i| i.voice_id.clone());
        self.say("Enrolling…", cx);
        let task = cx.background_executor().spawn(async move {
            let target = match &target_id {
                Some(id) => EnrollmentTarget::Existing(id),
                None => EnrollmentTarget::New(&name),
            };
            enroll_references(
                &profile,
                target,
                &[reference],
                true,
                replace,
                revision.as_deref(),
            )
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.speaker.busy = false;
                match result {
                    Ok(receipt) => {
                        this.set_field("spk.name", "", cx);
                        this.speaker.draft = None;
                        this.speaker.playback = None;
                        this.resume_after_setup(cx);
                        this.refresh_speaker(cx);
                        if let Some(index) = this
                            .speaker
                            .identities()
                            .iter()
                            .position(|i| i.voice_id == receipt.voice_id)
                        {
                            this.speaker.browse = index;
                        }
                        let name = this
                            .speaker
                            .browsed()
                            .map_or(receipt.voice_id.clone(), |i| i.name.clone());
                        this.say(
                            format!(
                                "Enrolled {name} for recognition only. Press Use to make it the speaker."
                            ),
                            cx,
                        );
                    }
                    Err(error) => this.say(format!("Not enrolled: {error:#}"), cx),
                }
            });
        })
        .detach();
    }

    // ---- live test -------------------------------------------------------

    fn start_speaker_test(&mut self, cx: &mut Context<Self>) {
        let model = self.model.read(cx);
        let reason = if model.configuration_is_preview {
            Some("Preview only: the test needs the dictation engine.")
        } else if self.speaker.paused_engine {
            Some("Finish or discard the reference first.")
        } else if !model.engine_running() {
            Some("Start dictation first: choose a server and press Connect.")
        } else if model.is_capturing() {
            Some("Stop dictation before testing.")
        } else if self
            .speaker
            .selected()
            .is_none_or(|s| s.fit != setup::Fit::Ready)
        {
            Some("Use an enrolled speaker first.")
        } else {
            None
        };
        if let Some(reason) = reason {
            return self.say(reason, cx);
        }
        model.send(DictationCommand::SetSpeakerTrial(true));
        self.speaker.test.wakes.clear();
        self.say("Starting the test…", cx);
    }

    fn stop_speaker_test(&mut self, cx: &mut Context<Self>) {
        if self.speaker.test.active {
            self.model
                .read(cx)
                .send(DictationCommand::SetSpeakerTrial(false));
            self.speaker.test.active = false;
            self.sync(cx);
        }
    }

    /// Fold engine test events into the tally. Called at the start of every sync.
    pub(super) fn observe_speaker(&mut self, cx: &mut Context<Self>) {
        let (events, capturing) = self.model.update(cx, |m, _| {
            (std::mem::take(&mut m.speaker_trial), m.is_capturing())
        });
        if self.speaker.test.active && capturing {
            // A deliberate hotkey started dictation: the test steps aside.
            self.model
                .read(cx)
                .send(DictationCommand::SetSpeakerTrial(false));
            self.speaker.test.active = false;
            self.message = Some(Message {
                text: "Test stopped: dictation started.".into(),
                until: Some(Instant::now() + MESSAGE_FOR),
            });
        }
        for event in events {
            match event {
                TrialEvent::State { active, reason } => {
                    self.speaker.test.active = active;
                    let text = match (active, reason) {
                        (_, Some(reason)) => format!("Test not running: {reason}."),
                        (true, None) => {
                            "Test on: say the wake phrase. Nothing is typed, run or saved.".into()
                        }
                        (false, None) => "Test off.".into(),
                    };
                    self.message = Some(Message {
                        text,
                        until: Some(Instant::now() + MESSAGE_FOR),
                    });
                }
                TrialEvent::Wake { seq, phrase, score } => {
                    self.speaker.test.last = Some(format!("{phrase} {score:.2}: scoring…"));
                    self.speaker.test.wakes.insert(seq, (phrase, score));
                }
                TrialEvent::NearMiss { phrase, score } => {
                    self.speaker.test.last = Some(format!(
                        "Near miss {phrase} {score:.2}: no wake. Said it? Press Missed."
                    ));
                }
                TrialEvent::Result { seq, result } => {
                    let Some(expected) = self.speaker.expected() else {
                        continue;
                    };
                    let outcome = classify(&expected, &result);
                    self.speaker
                        .test
                        .tally
                        .record(&expected, &outcome, Some(&result));
                    let (phrase, score) = self
                        .speaker
                        .test
                        .wakes
                        .remove(&seq)
                        .unwrap_or_else(|| ("wake".into(), 0.0));
                    let probe = match &expected {
                        Expected::Speaker(id) => nearest(&result, Some(id)),
                        Expected::NotEnrolled => nearest(&result, None),
                    };
                    let mut line = format!("{phrase} {score:.2}: {}", outcome.label());
                    if let Some(probe) = probe {
                        line.push_str(&format!(", nearest {probe:.2}"));
                    }
                    if let Some(ms) = result["compute_ms"].as_f64() {
                        line.push_str(&format!(", {ms:.0} ms"));
                    }
                    self.speaker.test.last = Some(line);
                }
                TrialEvent::Unavailable { reason } => {
                    self.speaker.test.last = Some(format!(
                        "Speaker model unavailable: {}",
                        reason.replace('_', " ")
                    ));
                }
            }
        }
    }

    // ---- scene -----------------------------------------------------------
}

/// Write the speaker controls. Enabled state and text only; the layout owns visibility.
pub(super) fn write(
    setup: &Setup,
    details: receiver::Details,
    s: &mut Snapshot,
    model: &ModelView,
) {
    {
        let allowed = !model.preview && model.reconfigure_allowed && !setup.busy;
        let (status, error) = match &setup.status {
            Some(Ok(status)) => (Some(status), None),
            Some(Err(error)) => (None, Some(error.as_str())),
            None => (None, None),
        };
        let browsed = setup.browsed();
        let selected = setup.selected();
        let is_selected =
            browsed.is_some_and(|b| selected.is_some_and(|s| s.voice_id == b.voice_id));
        scene::switch(s, "details.speaker", details == receiver::Details::Speaker);
        scene::label(
            s,
            "details.speaker",
            if details == receiver::Details::Speaker {
                "Done"
            } else {
                "Speaker"
            },
        );
        scene::text(
            s,
            "spk.voice",
            match browsed {
                Some(b) if is_selected => format!("{} (in use)", b.name),
                Some(b) => b.name.clone(),
                None if error.is_some() => "Registry unreadable".into(),
                None => "New speaker".into(),
            },
        );
        for id in ["spk.voice.prev", "spk.voice.next"] {
            scene::set_enabled(s, id, !setup.identities().is_empty());
        }
        scene::label(s, "spk.use", if is_selected { "In use" } else { "Use" });
        scene::set_enabled(
            s,
            "spk.use",
            allowed && !is_selected && browsed.is_some_and(|b| b.fit == setup::Fit::Ready),
        );
        scene::text(
            s,
            "spk.profile",
            match (browsed, error) {
                (_, Some(_)) => "Unavailable".into(),
                (None, _) => "Not enrolled yet".into(),
                (Some(b), _) => match b.fit {
                    setup::Fit::Ready => format!(
                        "Ready, {} reference{}",
                        b.references,
                        if b.references == 1 { "" } else { "s" }
                    ),
                    setup::Fit::OtherBand => "Other phrase band".into(),
                    setup::Fit::None => "No voice profile".into(),
                },
            },
        );
        if let Some(error) = error {
            scene::describe(s, "spk.profile", error);
        }
        let annotating = status.is_some_and(|st| st.annotating);
        scene::switch(s, "spk.annotate", annotating);
        scene::label(s, "spk.annotate", if annotating { "On" } else { "Off" });
        scene::set_enabled(
            s,
            "spk.annotate",
            allowed && (annotating || selected.is_some_and(|s| s.fit == setup::Fit::Ready)),
        );

        let recording = setup.recording.as_ref();
        scene::text(
            s,
            "label.spk.reference",
            if let Some(r) = recording {
                format!("Reference: recording {:.1} s", seconds(r.pcm.len()))
            } else if let Some(d) = &setup.draft {
                format!("Reference: {:.1} s, {}", seconds(d.pcm.len()), d.origin)
            } else {
                "Reference".into()
            },
        );
        scene::label(
            s,
            "spk.reference",
            if recording.is_some() {
                "Stop"
            } else {
                "Record"
            },
        );
        scene::set_enabled(s, "spk.reference", allowed || recording.is_some());
        scene::label(
            s,
            "spk.play",
            if setup.playback.is_some() {
                "Stop"
            } else {
                "Play"
            },
        );
        scene::set_enabled(s, "spk.play", setup.draft.is_some() && recording.is_none());
        scene::set_enabled(s, "spk.import", allowed && recording.is_none());
        scene::set_enabled(
            s,
            "spk.discard",
            setup.draft.is_some() || recording.is_some(),
        );
        scene::text(
            s,
            "spk.target",
            match browsed {
                Some(b) if b.fit == setup::Fit::None => format!("Adds a profile to {}", b.name),
                Some(b) => format!("Replaces {}'s profile", b.name),
                None => String::new(),
            },
        );
        let model_ready = status.is_some_and(|st| st.model_state == setup::ModelState::Present);
        scene::label(
            s,
            "spk.enroll",
            if setup.busy {
                "Saving"
            } else if setup.confirm {
                "Confirm"
            } else {
                "Enroll"
            },
        );
        scene::set_enabled(
            s,
            "spk.enroll",
            allowed && model_ready && setup.draft.is_some() && recording.is_none(),
        );
        scene::describe(
            s,
            "spk.enroll",
            if !model_ready {
                "The speaker model is not installed: run ears speaker install-model once"
            } else {
                "Save the reference and its voice profile for recognition only"
            },
        );

        let test = &setup.test;
        scene::text(
            s,
            "spk.expected",
            match selected {
                None => "No speaker in use".into(),
                Some(_) if test.someone_else => "Someone else".into(),
                Some(sel) => sel.name.clone(),
            },
        );
        for id in ["spk.expected.prev", "spk.expected.next"] {
            scene::set_enabled(s, id, selected.is_some());
        }
        scene::switch(s, "spk.test", test.active);
        scene::label(s, "spk.test", if test.active { "On" } else { "Off" });
        scene::set_enabled(
            s,
            "spk.test",
            test.active
                || (!model.preview
                    && model.engine_running
                    && model.wake_enabled
                    && !setup.paused_engine
                    && selected.is_some_and(|s| s.fit == setup::Fit::Ready)),
        );
        scene::describe(
            s,
            "spk.test",
            if !model.wake_enabled {
                "Turn on wake listening to test the speaker"
            } else if selected.is_none() {
                "Use an enrolled speaker first"
            } else {
                "Score each wake against the speaker; nothing is typed, run or saved"
            },
        );
        scene::set_enabled(s, "spk.miss", test.active);
        scene::text(
            s,
            "spk.last",
            test.last
                .clone()
                .unwrap_or_else(|| "Turn the test on and say the wake phrase".into()),
        );
        let t = &test.tally;
        scene::text(
            s,
            "spk.tally",
            if t.trials == 0 {
                "No tries yet".into()
            } else {
                format!(
                    "{} ok, {} wrong, {} undecided, {} missed",
                    t.correct, t.wrong, t.abstentions, t.wake_misses
                )
            },
        );
        scene::describe(s, "spk.tally", &t.line());
        scene::set_enabled(s, "spk.reset", t.trials > 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_durations_read_like_the_display() {
        assert_eq!(seconds(24_000), 1.0);
        assert!(peak_db(&[0.0; 4]).is_infinite());
        assert!((peak_db(&[0.5, -0.5]) + 6.02).abs() < 0.01);
    }
}
