//! Settings test capture: recognised text reaches the UI only.
use super::*;
use crate::dictation::typing::LiveWordBuffer;
use crate::dictation::typing::tests::RecordingKeyboard;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn settings_test_capture_reaches_ui_only_and_restores_output() {
    let dir = std::env::temp_dir().join(format!("ears-test-capture-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = AppConfig::default();
    config.replacement.enabled = false;
    config.transcripts.enabled = false;
    let (events_tx, events_rx) = unbounded();
    let (commands_tx, commands_rx) = unbounded();
    let shared = Arc::new(Shared::new(&config, true, events_tx, commands_tx, false));
    let recording = RecordingKeyboard::default();
    let typed = recording.typed.clone();
    let mut inserter = Inserter::new(InsertionMode::Clipboard).unwrap();
    *inserter.keyboard() = Box::new(recording);
    let mut engine = Engine {
        target_reader: frontmost_app,
        secure_input_reader: |_| false,
        replacement: ReplacementReloader::new(config.replacement.clone()),
        recorder: TranscriptRecorder::new(config.transcripts.clone()),
        buffer: LiveWordBuffer::new(Duration::from_millis(700)),
        inserter,
        profiles: None,
        backend: BackendInfo::default(),
        writer: None,
        base_lang: None,
        effective_lang: None,
        base_insertion_mode: InsertionMode::Clipboard,
        active_profile: None,
        pinned_profile: None,
        last_profile_eval: None,
        was_capturing: false,
        utterance: Vec::new(),
        router: Router::new(VoiceMode::Dictation),
        auto_pause: Default::default(),
        registry: Registry::new(dir.join("commands.toml")),
        just_finished: false,
        ping_sent: Arc::new(Mutex::new(None)),
        history: None,
        last_level_at: None,
        last_level_log_at: None,
        input: Arc::new(input::InputSlot::detached()),
        config,
        options: DictationOptions::default(),
        shared: shared.clone(),
        commands: commands_rx,
    };
    engine
        .handle_command(DictationCommand::SetTestCapture(true))
        .unwrap();
    assert!(shared.is_capturing() && engine.inserter.is_preview());
    engine.on_capture_edge(true).unwrap();
    // The connected capture path must report the same input levels as offline
    // capture, while still forwarding PCM to ASR and keeping typing a sink.
    let (audio_tx, audio_rx) = unbounded();
    let (writer_tx, mut writer_rx) = mpsc::unbounded_channel();
    engine.writer = Some(writer_tx);
    audio_tx.send(vec![0.25; 480]).unwrap();
    engine.capture_batch(&audio_rx, &mut None).unwrap();
    assert!(
        matches!(writer_rx.try_recv(), Ok(WriterCommand::Audio(bytes)) if bytes.len() == 480 * 4)
    );
    assert!(
        events_rx.try_iter().any(|event| matches!(event,
            DictationEvent::AudioLevel { capture_generation, peak: 64, rms: 64 }
            if capture_generation == shared.capture_generation()
        )),
        "connected microphone chunks must reach the level/diagnostic observer"
    );
    engine.writer = None;
    // A profile switching the target mid-test must not restore a real output.
    engine
        .apply_insertion_mode(InsertionMode::SendAsPrompt)
        .unwrap();
    assert!(engine.inserter.is_preview());
    for word in ["hello", "world"] {
        engine
            .handle_message(&serde_json::json!({"type":"word","word":word}))
            .unwrap();
    }
    engine
        .handle_message(&serde_json::json!({"type":"speech","active":false}))
        .unwrap();
    assert_eq!(
        &*typed.lock().unwrap(),
        "",
        "test speech never reaches the target"
    );
    let events: Vec<_> = events_rx.try_iter().collect();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, DictationEvent::Utterance { text } if text == "hello world"))
    );
    engine
        .handle_command(DictationCommand::SetTestCapture(false))
        .unwrap();
    assert!(!shared.is_capturing());
    engine.on_capture_edge(false).unwrap();
    assert!(!engine.inserter.is_preview());
    assert_eq!(engine.inserter.mode(), InsertionMode::SendAsPrompt);
    assert!(
        !events_rx
            .try_iter()
            .any(|e| matches!(e, DictationEvent::PromptReady { .. })),
        "a test never produces prompt output"
    );
    // Already dictating: the test is refused and dictation output is untouched.
    shared.set_capturing(true);
    engine
        .handle_command(DictationCommand::SetTestCapture(true))
        .unwrap();
    assert!(!engine.inserter.is_preview());
    assert!(events_rx.try_iter().any(
        |e| matches!(e, DictationEvent::Error { message } if message.contains("Stop dictation"))
    ));
}

fn trial_engine(
    config: AppConfig,
) -> (
    Engine,
    Arc<Shared>,
    crossbeam_channel::Receiver<DictationEvent>,
) {
    let dir = std::env::temp_dir().join(format!("ears-trial-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let (events_tx, events_rx) = unbounded();
    let (commands_tx, commands_rx) = unbounded();
    let shared = Arc::new(Shared::new(&config, true, events_tx, commands_tx, false));
    let engine = Engine {
        target_reader: frontmost_app,
        secure_input_reader: |_| false,
        replacement: ReplacementReloader::new(config.replacement.clone()),
        recorder: TranscriptRecorder::new(config.transcripts.clone()),
        buffer: LiveWordBuffer::new(Duration::from_millis(700)),
        inserter: Inserter::new(InsertionMode::Clipboard).unwrap(),
        profiles: None,
        backend: BackendInfo::default(),
        writer: None,
        base_lang: None,
        effective_lang: None,
        base_insertion_mode: InsertionMode::Clipboard,
        active_profile: None,
        pinned_profile: None,
        last_profile_eval: None,
        was_capturing: false,
        utterance: Vec::new(),
        router: Router::new(VoiceMode::Dictation),
        auto_pause: Default::default(),
        registry: Registry::new(dir.join("commands.toml")),
        just_finished: false,
        ping_sent: Arc::new(Mutex::new(None)),
        history: None,
        last_level_at: None,
        last_level_log_at: None,
        input: Arc::new(input::InputSlot::detached()),
        config,
        options: DictationOptions::default(),
        shared: shared.clone(),
        commands: commands_rx,
    };
    (engine, shared, events_rx)
}

fn trial_state(events: &crossbeam_channel::Receiver<DictationEvent>) -> (bool, Option<String>) {
    use crate::dictation::wake_speaker::trial::TrialEvent;
    events
        .try_iter()
        .find_map(|e| match e {
            DictationEvent::SpeakerTrial(TrialEvent::State { active, reason }) => {
                Some((active, reason))
            }
            _ => None,
        })
        .expect("a trial state event")
}

#[test]
fn speaker_trial_needs_wake_listening_a_selected_speaker_and_no_dictation() {
    let mut config = AppConfig::default();
    config.transcripts.enabled = false;
    let (mut engine, shared, events) = trial_engine(config.clone());
    engine
        .handle_command(DictationCommand::SetSpeakerTrial(true))
        .unwrap();
    let (active, reason) = trial_state(&events);
    assert!(!active && reason.unwrap().contains("wake listening"));
    assert!(!shared.speaker_trial_active());

    config.dictation.wake = toml::from_str(
        "enabled = true\ncommand = ['detector']\n[actions]\nhey_oqto = 'start_dictation'\n",
    )
    .unwrap();
    let (mut engine, shared, events) = trial_engine(config.clone());
    engine
        .handle_command(DictationCommand::SetSpeakerTrial(true))
        .unwrap();
    let (active, reason) = trial_state(&events);
    assert!(!active && reason.unwrap().contains("enrolled speaker"));
    assert!(!shared.speaker_trial_active());

    config.dictation.wake.speaker.local =
        Some(crate::dictation::wake_speaker::local::LocalConfig {
            model: "/explicit/model.onnx".into(),
            runtime: None,
            registry: None,
            voice_ids: vec!["vox-fixture".into()],
            minimum_ms: 300,
            maximum_ms: 2000,
            window_ms: 1200,
            tuning: None,
        });
    // Annotation may stay off: the test is independent of the live switch.
    config.dictation.wake.speaker.enabled = Some(false);
    let (mut engine, shared, events) = trial_engine(config.clone());
    shared.set_capturing(true);
    engine
        .handle_command(DictationCommand::SetSpeakerTrial(true))
        .unwrap();
    let (active, reason) = trial_state(&events);
    assert!(!active && reason.unwrap().contains("Stop dictation"));
    shared.set_capturing(false);
    engine
        .handle_command(DictationCommand::SetSpeakerTrial(true))
        .unwrap();
    assert_eq!(trial_state(&events), (true, None));
    assert!(shared.speaker_trial_active() && !shared.is_capturing());
    engine
        .handle_command(DictationCommand::SetSpeakerTrial(false))
        .unwrap();
    assert_eq!(trial_state(&events), (false, None));
    assert!(!shared.speaker_trial_active());
}
