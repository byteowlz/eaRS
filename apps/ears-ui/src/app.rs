//! Application state shared by every window: a GPUI entity that mirrors the
//! headless dictation engine. Views observe it and re-render; user actions
//! turn into [`DictationCommand`]s. No dictation logic lives here.

use crate::config::UiConfig;
use ears::config::AppConfig;
use ears::config::DictationHotkeyMode;
use ears::dictation::BackendInfo;
use ears::dictation::ConnectionState;
use ears::dictation::DictationCommand;
use ears::dictation::DictationEvent;
use ears::dictation::DictationHandle;
use ears::dictation::DictationState;
use ears::dictation::InsertionMode;
use ears::profiles::ProfilesConfig;
use gpui::Context;
use gpui::Entity;
use gpui::Global;
use std::time::Duration;
use std::time::Instant;

/// How long the check mark / spinner phase lasts after an utterance ends.
pub const FINALIZE_MS: u64 = 650;
/// How long a transient error is shown in the island.
pub const ERROR_MS: u64 = 4000;

/// Visual phase of the island, derived from engine state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Dictation paused or engine not running.
    Dormant,
    /// Capture on, nobody talking yet.
    Armed,
    /// Speech detected / partial words arriving.
    Listening,
    /// Utterance boundary reached; words are being flushed.
    Finalizing,
    /// Something to tell the user (server unreachable, mic denied, ...).
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    ServerUnreachable,
    MicrophoneDenied,
    ModelLoading,
    Other,
}

#[derive(Debug, Clone)]
pub struct UiError {
    pub kind: ErrorKind,
    pub message: String,
    pub since: Instant,
}

pub struct AppModel {
    pub core: AppConfig,
    /// Synthetic previews must never persist core configuration.
    pub configuration_is_preview: bool,
    /// First-run/manual setup never starts capture until explicit Apply.
    pub setup_mode: bool,
    pub ui: UiConfig,
    pub engine: Option<DictationHandle>,
    pub engine_stopped: bool,
    pub state: DictationState,
    pub connection: ConnectionState,
    pub connection_message: Option<String>,
    pub backend: Option<BackendInfo>,
    pub partial: String,
    pub voice_mode: String,
    /// Audio retention is on (trx-63fk). Not rendered yet: the indicator
    /// needs a Design Studio decision.
    pub audio_history: bool,
    pub last_utterance: Option<String>,
    /// Latest generation-owned text deliberately not inserted; private RAM only.
    pub deferred_transcript: Option<(u64, String, bool)>,
    /// Settings speaker test progress, drained by Settings. Bounded; nothing is persisted.
    pub speaker_trial: std::collections::VecDeque<ears::dictation::wake_speaker::trial::TrialEvent>,
    pub last_prompt: Option<String>,
    pub speech_active: bool,
    pub preview_status: crate::transcript_preview::PreviewStatus,
    pub(crate) settings_tab: crate::settings::Tab,
    /// Latest actual scored capture-clock sample; never extrapolated by wall time.
    pub idle_progress: Option<ears::dictation::AutoPauseProgress>,
    /// Recent scalar levels for the waveform indicator (newest last).
    pub levels: std::collections::VecDeque<u8>,
    pub finalizing_since: Option<Instant>,
    /// A paused capture can still own a draining transcription stream.
    pub(crate) pending_finalizations: std::collections::BTreeSet<u64>,
    pub error: Option<UiError>,
    pub profile: Option<String>,
    pub profile_pinned: bool,
    pub profiles: ProfilesConfig,
    pub insertion_mode: InsertionMode,
    pub language: Option<String>,
    /// Requested recognizer engine; the server's `enginechanged` states what is
    /// actually running. Distinct from `engine` (the dictation handle).
    pub requested_engine: Option<String>,
    pub hotkey_mode: DictationHotkeyMode,
    pub reduce_motion: bool,
    /// Last time the island had something to show; drives the linger timer.
    pub last_activity: Instant,
    /// Bumped whenever the settings window should refresh derived data.
    pub generation: u64,
    /// Live microphone switch awaiting the engine's answer.
    pub(crate) input_pending: Option<Option<String>>,
    /// Device the engine reports as open.
    pub(crate) input_active: Option<String>,
    pub(crate) input_error: Option<String>,
}

/// Global pointer to the single [`AppModel`] entity.
pub struct AppHandle(pub Entity<AppModel>);
impl Global for AppHandle {}

impl AppModel {
    pub fn new(core: AppConfig, ui: UiConfig) -> Self {
        let hotkey_mode = ui.dictation.hotkey_mode.unwrap_or(core.hotkeys.mode);
        let profiles = ProfilesConfig::load().unwrap_or_default();
        Self {
            input_pending: None,
            input_active: None,
            input_error: None,
            insertion_mode: ui.dictation.insertion_mode,
            language: ui.dictation.language.clone(),
            requested_engine: ui.dictation.engine.clone(),
            hotkey_mode,
            core,
            configuration_is_preview: false,
            setup_mode: false,
            ui,
            engine: None,
            engine_stopped: false,
            state: DictationState::Inactive,
            connection: ConnectionState::Connecting,
            connection_message: None,
            backend: None,
            partial: String::new(),
            voice_mode: "Dictation".into(),
            audio_history: false,
            last_utterance: None,
            deferred_transcript: None,
            speaker_trial: Default::default(),
            last_prompt: None,
            speech_active: false,
            preview_status: crate::transcript_preview::PreviewStatus::Inactive,
            settings_tab: crate::settings::Tab::Dictation,
            idle_progress: None,
            levels: Default::default(),
            finalizing_since: None,
            pending_finalizations: Default::default(),
            error: None,
            profile: None,
            profile_pinned: false,
            profiles,
            reduce_motion: false,
            last_activity: Instant::now(),
            generation: 0,
        }
    }

    pub fn engine_config(&self) -> AppConfig {
        let mut core = self.core.clone();
        core.hotkeys.mode = self.hotkey_mode;
        core
    }

    pub fn is_capturing(&self) -> bool {
        self.state == DictationState::Listening
    }

    pub fn capture_generation(&self) -> Option<u64> {
        self.engine
            .as_ref()
            .map(|engine| engine.capture_generation())
            .or_else(|| self.configuration_is_preview.then_some(0))
    }

    pub fn word_opacity(&self) -> f32 {
        let Some(progress) = self.idle_progress else {
            return 1.0;
        };
        if !self.is_capturing() || self.capture_generation() != Some(progress.capture_generation) {
            return 1.0;
        }
        let Some(age) = Instant::now().checked_duration_since(progress.scored_at) else {
            return 1.0;
        };
        crate::presentation::quiet_opacity(
            progress.quiet_ms,
            progress.idle_ms,
            progress.held,
            age,
            self.ui.overlay.word_fade && self.ui.overlay.motion_enabled(self.reduce_motion),
        )
    }

    pub(crate) fn recognizer_change_allowed(&self) -> bool {
        !self.is_capturing()
            && !self
                .engine
                .as_ref()
                .is_some_and(|engine| engine.is_capturing())
            && self.pending_finalizations.is_empty()
    }

    pub fn engine_running(&self) -> bool {
        self.engine.is_some() && !self.engine_stopped
    }

    pub fn phase(&self) -> Phase {
        if let Some(err) = &self.error {
            let sticky = matches!(
                err.kind,
                ErrorKind::ServerUnreachable | ErrorKind::ModelLoading
            ) && self.is_capturing();
            if sticky || err.since.elapsed() < Duration::from_millis(ERROR_MS) {
                return Phase::Error;
            }
        }
        if self.is_capturing() && self.connection == ConnectionState::Disconnected {
            return Phase::Error;
        }
        if let Some(since) = self.finalizing_since {
            if since.elapsed() < Duration::from_millis(FINALIZE_MS) {
                return Phase::Finalizing;
            }
        }
        if !self.is_capturing() {
            return Phase::Dormant;
        }
        if self.speech_active || !self.partial.trim().is_empty() {
            Phase::Listening
        } else {
            Phase::Armed
        }
    }

    /// Text the island shows in the error phase.
    pub fn error_text(&self) -> String {
        if let Some(err) = &self.error {
            return match err.kind {
                ErrorKind::ServerUnreachable => "Server unreachable".to_string(),
                ErrorKind::MicrophoneDenied => "Microphone unavailable".to_string(),
                ErrorKind::ModelLoading => "Model loading…".to_string(),
                ErrorKind::Other => err.message.clone(),
            };
        }
        if self.connection == ConnectionState::Disconnected {
            return "Server unreachable".to_string();
        }
        String::new()
    }

    pub fn apply_event(&mut self, event: DictationEvent, cx: &mut Context<Self>) {
        match event {
            DictationEvent::AutoPauseProgress(progress) => {
                if self.is_capturing()
                    && self.engine.as_ref().is_some_and(|engine| {
                        engine.capture_generation() == progress.capture_generation
                    })
                {
                    self.idle_progress = Some(progress);
                }
            }
            // ASR completion never changes capture/wake state or extends island activity.
            DictationEvent::Finalization {
                capture_generation,
                state,
            } => {
                if state == ears::dictation::FinalizationState::Pending {
                    self.pending_finalizations.insert(capture_generation);
                } else {
                    self.pending_finalizations.remove(&capture_generation);
                }
            }
            DictationEvent::DeferredTranscript {
                capture_generation,
                text,
                confirmed,
            } => {
                self.last_utterance = Some(text.clone());
                self.deferred_transcript = Some((capture_generation, text, confirmed));
            }
            DictationEvent::State(state) => {
                let was = self.state;
                self.state = state;
                self.idle_progress = None;
                if state == DictationState::Listening {
                    self.levels.clear();
                    self.partial.clear();
                    self.speech_active = false;
                    self.finalizing_since = None;
                    if matches!(self.error.as_ref().map(|e| e.kind), Some(ErrorKind::Other)) {
                        self.error = None;
                    }
                } else if was == DictationState::Listening {
                    self.speech_active = false;
                }
                self.touch();
            }
            DictationEvent::Connection { state, message } => {
                self.connection = state;
                self.connection_message = message;
                if state == ConnectionState::Connected {
                    if matches!(
                        self.error.as_ref().map(|e| e.kind),
                        Some(ErrorKind::ServerUnreachable | ErrorKind::ModelLoading)
                    ) {
                        self.error = None;
                    }
                } else if state == ConnectionState::Disconnected {
                    let msg = self.connection_message.clone().unwrap_or_default();
                    let kind = if msg.to_lowercase().contains("load") {
                        ErrorKind::ModelLoading
                    } else {
                        ErrorKind::ServerUnreachable
                    };
                    self.set_error(kind, msg);
                }
                self.touch();
            }
            DictationEvent::Backend(info) => {
                self.backend = Some(info);
            }
            DictationEvent::Partial { text } => {
                self.partial = text;
                self.finalizing_since = None;
                self.touch();
            }
            DictationEvent::VoiceMode { status } => {
                self.voice_mode = status;
                self.touch();
            }
            DictationEvent::VoiceDecision { .. } => {}
            DictationEvent::Typed { .. } => {
                self.touch();
            }
            DictationEvent::Utterance { text } => {
                if !text.trim().is_empty() {
                    self.last_utterance = Some(text);
                    self.finalizing_since = Some(Instant::now());
                }
                self.partial.clear();
                self.touch();
            }
            DictationEvent::AudioLevel {
                capture_generation,
                peak,
                rms,
            } => {
                // Display only: the loudest of peak and RMS keeps quiet speech visible.
                if self.capture_generation() == Some(capture_generation) && self.is_capturing() {
                    self.levels.push_back(peak.max(rms));
                    while self.levels.len() > crate::overlay::WAVE_LEVELS {
                        self.levels.pop_front();
                    }
                    self.touch();
                }
            }
            DictationEvent::Speech { active } => {
                self.speech_active = active;
                if active {
                    self.finalizing_since = None;
                }
                self.touch();
            }
            DictationEvent::Cancelled => {
                self.idle_progress = None;
                self.partial.clear();
                self.speech_active = false;
                self.finalizing_since = None;
                self.touch();
            }
            DictationEvent::Profile { name, pinned } => {
                self.profile = name;
                self.profile_pinned = pinned;
            }
            DictationEvent::InsertionMode(mode) => {
                self.insertion_mode = mode;
            }
            DictationEvent::Language(lang) => {
                self.language = Some(lang);
            }
            DictationEvent::AudioHistory { active, .. } => {
                self.audio_history = active;
            }
            DictationEvent::Wake { .. } => {
                self.touch();
            }
            DictationEvent::PromptReady { text } => {
                self.last_prompt = Some(text);
            }
            DictationEvent::SpeakerTrial(event) => {
                if self.speaker_trial.len() >= 64 {
                    self.speaker_trial.pop_front();
                }
                self.speaker_trial.push_back(event);
            }
            DictationEvent::Error { message } => {
                let lower = message.to_lowercase();
                let kind = if lower.contains("microphone") || lower.contains("audio input") {
                    ErrorKind::MicrophoneDenied
                } else if lower.contains("loading") {
                    ErrorKind::ModelLoading
                } else {
                    ErrorKind::Other
                };
                self.set_error(kind, message);
                self.touch();
            }
            DictationEvent::InputDevice {
                requested,
                active,
                error,
            } => self.on_input_device(requested, active, error),
            DictationEvent::Stopped => {
                self.pending_finalizations.clear();
                self.backend = None;
                self.connection = ConnectionState::Disconnected;
                self.engine_stopped = true;
                self.state = DictationState::Inactive;
                self.speech_active = false;
                self.touch();
            }
        }
        cx.notify();
    }

    /// Engine report of the open microphone. A requested switch is saved only
    /// once it succeeded; a failure keeps the previous input and preference.
    pub(crate) fn on_input_device(
        &mut self,
        requested: Option<String>,
        active: Option<String>,
        error: Option<String>,
    ) {
        let answered = self.input_pending.as_ref() == Some(&requested);
        if answered {
            self.input_pending = None;
        }
        let label = |name: &Option<String>| name.clone().unwrap_or_else(|| "System default".into());
        if let Some(error) = error {
            self.input_error = Some(match &active {
                Some(still) => format!(
                    "Couldn't use {}: {error}. Still using {still}.",
                    label(&requested)
                ),
                // Lost or missing device the engine keeps waiting for.
                None if !answered => format!("{}: {error}", label(&requested)),
                None => format!("Couldn't use {}: {error}", label(&requested)),
            });
            self.input_active = active;
            return;
        }
        self.input_active = active;
        self.input_error = None;
        if answered && self.core.dictation.input_device != requested {
            self.core.dictation.input_device = requested.clone();
            if !self.configuration_is_preview {
                let saved = ears::config::AppConfig::path().and_then(|path| {
                    crate::settings::persist_input_device(&path, requested.as_deref())
                });
                if let Err(error) = saved {
                    self.input_error =
                        Some(format!("Switched, but couldn't save the choice: {error:#}"));
                }
            }
        }
    }

    fn set_error(&mut self, kind: ErrorKind, message: String) {
        self.error = Some(UiError {
            kind,
            message,
            since: Instant::now(),
        });
    }

    fn touch(&mut self) {
        self.last_activity = Instant::now();
    }

    /// Called from the UI timer loop so time-based phases (finalizing, error
    /// timeout) expire even without new events. Returns true if the phase
    /// might have changed.
    pub fn tick(&mut self, cx: &mut Context<Self>) -> bool {
        let generation = self.capture_generation();
        let mut changed = crate::presentation::expire_progress(
            &mut self.idle_progress,
            generation,
            Instant::now(),
        );
        if let Some(since) = self.finalizing_since {
            if since.elapsed() >= Duration::from_millis(FINALIZE_MS) {
                self.finalizing_since = None;
                changed = true;
            }
        }
        if let Some(err) = &self.error {
            let sticky = matches!(
                err.kind,
                ErrorKind::ServerUnreachable | ErrorKind::ModelLoading
            ) && self.is_capturing();
            if !sticky && err.since.elapsed() >= Duration::from_millis(ERROR_MS) {
                self.error = None;
                changed = true;
            }
        }
        if changed {
            cx.notify();
        }
        changed
    }

    // ---- commands -------------------------------------------------------

    pub fn send(&self, command: DictationCommand) {
        if let Some(engine) = &self.engine {
            engine.send(command);
        }
    }

    #[allow(dead_code)] // API parity with DictationHandle; used by tests/future keybindings
    pub fn toggle_dictation(&self) {
        self.send(DictationCommand::Toggle);
    }

    pub fn set_capturing(&self, on: bool) {
        self.send(DictationCommand::SetCapturing(on));
    }

    #[allow(dead_code)]
    pub fn cancel(&self) {
        self.send(DictationCommand::Cancel);
    }

    pub fn set_insertion_mode(&mut self, mode: InsertionMode, cx: &mut Context<Self>) {
        self.insertion_mode = mode;
        self.ui.dictation.insertion_mode = mode;
        self.send(DictationCommand::SetInsertionMode(mode));
        self.save_ui();
        cx.notify();
    }

    pub fn set_hotkey_mode(&mut self, mode: DictationHotkeyMode, cx: &mut Context<Self>) {
        self.hotkey_mode = mode;
        self.ui.dictation.hotkey_mode = Some(mode);
        self.send(DictationCommand::SetHotkeyMode(mode));
        self.save_ui();
        cx.notify();
    }

    pub fn set_profile(&mut self, name: Option<String>, cx: &mut Context<Self>) {
        self.profile_pinned = name.is_some();
        self.profile = name.clone();
        self.send(DictationCommand::SetProfile(name));
        cx.notify();
    }

    /// Request a recognition language live and keep it for the next start.
    /// The server applies it from the next phrase; Settings shows its
    /// `languagechanged` confirmation separately from this request.
    pub fn set_language(&mut self, lang: String, cx: &mut Context<Self>) {
        self.language = Some(lang.clone());
        self.ui.dictation.language = Some(lang.clone());
        self.send(DictationCommand::SetLanguage(lang));
        self.save_ui();
        cx.notify();
    }

    /// Request a recognizer engine live and keep it for the next start. Only an
    /// engine the connected server listed is requested; Settings shows what the
    /// server confirms with `enginechanged`, never this request on its own.
    pub fn set_engine(&mut self, engine: String, cx: &mut Context<Self>) {
        self.requested_engine = Some(engine.clone());
        self.ui.dictation.engine = Some(engine.clone());
        self.send(DictationCommand::SetEngine(Some(engine)));
        self.save_ui();
        cx.notify();
    }

    /// Re-read profiles.toml for the Settings list. The engine hot-reloads the
    /// same file itself; a parse error keeps the previous list.
    pub fn reload_profiles(&mut self, cx: &mut Context<Self>) {
        if self.configuration_is_preview {
            return;
        }
        if let Ok(profiles) = ProfilesConfig::load() {
            self.profiles = profiles;
            cx.notify();
        }
    }

    /// Ask the engine to re-read dictionaries and profiles, and refresh the
    /// in-memory profile list used by menus.
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        self.profiles = ProfilesConfig::load().unwrap_or_default();
        self.send(DictationCommand::Reload);
        self.generation += 1;
        cx.notify();
    }

    pub fn save_ui(&self) {
        // Synthetic preview fixtures never write real preferences.
        if self.configuration_is_preview {
            return;
        }
        if let Err(err) = self.ui.save() {
            eprintln!("ears-ui: cannot save ui.toml: {err:#}");
        }
    }

    /// Mutate the UI config, persist it and notify observers.
    pub fn update_ui(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut UiConfig)) {
        f(&mut self.ui);
        self.save_ui();
        self.generation += 1;
        cx.notify();
    }

    pub fn profile_names(&self) -> Vec<String> {
        self.profiles.names_by_priority()
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;

    fn preview() -> AppModel {
        let mut model = AppModel::new(AppConfig::default(), UiConfig::default());
        model.configuration_is_preview = true; // never writes real preferences
        model
    }

    #[test]
    fn a_confirmed_switch_becomes_the_saved_choice() {
        let mut model = preview();
        model.input_pending = Some(Some("USB microphone".into()));
        model.on_input_device(
            Some("USB microphone".into()),
            Some("USB microphone".into()),
            None,
        );
        assert!(model.input_pending.is_none());
        assert_eq!(
            model.core.dictation.input_device.as_deref(),
            Some("USB microphone")
        );
        assert_eq!(model.input_active.as_deref(), Some("USB microphone"));
        assert!(model.input_error.is_none());
        // The next engine start uses it; there is no restart pinning.
        assert_eq!(
            model.engine_config().dictation.input_device.as_deref(),
            Some("USB microphone")
        );
    }

    #[test]
    fn a_failed_switch_keeps_the_previous_choice_and_says_so() {
        let mut model = preview();
        model.core.dictation.input_device = Some("Built-in microphone".into());
        model.input_pending = Some(Some("Broken".into()));
        model.on_input_device(
            Some("Broken".into()),
            Some("Built-in microphone".into()),
            Some("device unavailable".into()),
        );
        assert!(model.input_pending.is_none());
        assert_eq!(
            model.core.dictation.input_device.as_deref(),
            Some("Built-in microphone")
        );
        let error = model.input_error.unwrap();
        assert!(error.contains("Broken") && error.contains("Still using Built-in microphone"));
    }

    #[test]
    fn a_lost_microphone_shows_reconnecting_then_clears_without_changing_the_choice() {
        let mut model = preview();
        model.core.dictation.input_device = Some("BRIO".into());
        model.on_input_device(Some("BRIO".into()), Some("BRIO".into()), None);
        model.on_input_device(
            Some("BRIO".into()),
            None,
            Some("disconnected; reconnecting automatically when it is available".into()),
        );
        let shown = model.input_error.clone().unwrap();
        assert!(shown.starts_with("BRIO: disconnected") && !shown.contains("Couldn't"));
        assert!(model.input_active.is_none());
        assert_eq!(model.core.dictation.input_device.as_deref(), Some("BRIO"));
        model.on_input_device(Some("BRIO".into()), Some("BRIO".into()), None);
        assert!(model.input_error.is_none());
        assert_eq!(model.input_active.as_deref(), Some("BRIO"));
        // Following a new OS default shows it without saving a preference.
        let mut model = preview();
        model.on_input_device(None, Some("Headset".into()), None);
        assert_eq!(model.input_active.as_deref(), Some("Headset"));
        assert!(model.core.dictation.input_device.is_none());
    }

    #[test]
    fn recognizer_changes_wait_for_capture_and_every_pending_finalization() {
        let mut model = preview();
        assert!(model.recognizer_change_allowed());
        model.state = DictationState::Listening;
        assert!(!model.recognizer_change_allowed());
        model.state = DictationState::Inactive;
        model.pending_finalizations.extend([41, 42]);
        assert!(!model.recognizer_change_allowed());
        model.pending_finalizations.remove(&41);
        assert!(!model.recognizer_change_allowed());
        model.pending_finalizations.remove(&42);
        assert!(model.recognizer_change_allowed());
    }
    #[test]
    fn startup_reports_show_the_device_without_changing_preferences() {
        let mut model = preview();
        model.on_input_device(None, Some("MacBook Pro Microphone".into()), None);
        assert_eq!(
            model.input_active.as_deref(),
            Some("MacBook Pro Microphone")
        );
        assert!(model.core.dictation.input_device.is_none());
        model.on_input_device(Some("Gone".into()), None, Some("unavailable".into()));
        assert!(model.input_error.unwrap().starts_with("Gone: unavailable"));
        assert!(model.core.dictation.input_device.is_none());
    }
}
