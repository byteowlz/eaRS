//! Deterministic subprocess tee fixture and exact audio-scope diagnostics.
use super::*;

pub(super) fn fake_detector(dir: &std::path::Path, detections: &str) -> Vec<String> {
    // Waits for some audio, then reports the given detections: proves the tee feeds it.
    let script = dir.join("fake_detector.py");
    std::fs::write(
        dir.join("expected-detections"),
        detections.lines().count().to_string(),
    )
    .unwrap();
    std::fs::write(
        &script,
        format!(
            "import sys, json\nprint(json.dumps({{'type':'ready','protocol':'wake-stream/1','sample_rate':16000,'phrases':['hey_oqto','oqto'],'detector':'fake','release':'t'}}), flush=True)\n\
             n = 0\nwhile n < 32000:\n    head = sys.stdin.buffer.read(5)\n    if len(head) < 5: sys.exit(0)\n    size = int.from_bytes(head[1:], 'little')\n    sys.stdin.buffer.read(size)\n    n += size if head[:1] == b'A' else 0\n\
             for line in {detections:?}.splitlines(): print(line, flush=True)\nsys.stdin.buffer.read()\n"
        ),
    )
    .unwrap();
    vec!["python3".into(), script.to_string_lossy().into_owned()]
}

/// Runs the tee with a fake detector. Each captured sample's value encodes its index
/// (index * 1e-6), so the engine side can tell exactly which audio it received.
pub(super) fn run_tee(
    command: Vec<String>,
    actions: &[(&str, WakeAction)],
    preroll_ms: u32,
) -> (bool, Vec<super::super::DictationEvent>, Vec<f32>) {
    run_tee_with_log(command, actions, preroll_ms, None)
}

fn run_tee_with_log(
    command: Vec<String>,
    actions: &[(&str, WakeAction)],
    preroll_ms: u32,
    log_path: Option<&std::path::Path>,
) -> (bool, Vec<super::super::DictationEvent>, Vec<f32>) {
    use super::super::{DictationEvent, Shared};
    let log_dir = tempfile::tempdir().unwrap();
    let default_log = log_dir.path().join("wake.jsonl");
    let log_path = log_path.unwrap_or(&default_log);
    let expected = command
        .get(1)
        .and_then(|p| std::path::Path::new(p).parent())
        .and_then(|dir| std::fs::read_to_string(dir.join("expected-detections")).ok())
        .map(|count| count.parse::<usize>().unwrap())
        .unwrap_or(0);
    let mut wake = WakeConfig {
        enabled: true,
        command,
        preroll_ms,
        log: true,
        log_path: log_path.display().to_string(),
        ..Default::default()
    };
    for (phrase, action) in actions {
        wake.actions.insert((*phrase).into(), *action);
    }
    let config = crate::config::AppConfig::default();
    let (events_tx, events_rx) = unbounded();
    let (commands_tx, _commands_rx) = unbounded();
    let shared = std::sync::Arc::new(Shared::new(&config, true, events_tx, commands_tx, false));
    let (capture_tx, capture_rx) = unbounded();
    let (engine_tx, engine_rx) = unbounded();
    spawn_tee(&wake, capture_rx, engine_tx, shared.clone()).unwrap();
    let mut index = 0usize;
    let mut chunk = || {
        let c: Vec<f32> = (index..index + 480).map(|i| i as f32 * 1e-6).collect();
        index += 480;
        c
    };
    for _ in 0..100 {
        capture_tx.send(chunk()).unwrap(); // 2 s paused
    }
    // Wait for actual event consumption, not a CPU/load-dependent 800 ms guess.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let handled = std::fs::read_to_string(log_path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|row| row["type"] == "detection")
            .count();
        if handled == expected {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "detector events were not consumed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    for _ in 0..10 {
        capture_tx.send(chunk()).unwrap(); // 0.2 s more, after the wake (if any)
    }
    let received: Vec<f32> = if shared.is_capturing() || expected == 0 {
        let mut received = Vec::new();
        loop {
            received.extend(engine_rx.recv_timeout(Duration::from_secs(5)).unwrap());
            if received
                .last()
                .is_some_and(|sample| (sample / 1e-6).round() as usize == 110 * 480 - 1)
            {
                break;
            }
        }
        received
    } else {
        engine_rx.try_iter().flatten().collect()
    };
    let events: Vec<DictationEvent> = events_rx.try_iter().collect();
    (shared.is_capturing(), events, received)
}

#[test]
fn disabled_wake_logging_does_not_create_clock_or_audio_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("not-created.jsonl");
    let config = WakeConfig {
        log: false,
        log_path: path.display().to_string(),
        ..Default::default()
    };
    WakeLog::open(&config).write_audio_scope("run", (16000, 42), 12000..48000);
    assert!(!path.exists());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn wake_audio_scope_is_the_exact_unmodified_preroll_sent_to_asr() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("wake.jsonl");
    let detection = r#"{"type":"detection","phrase":"hey_oqto","score":0.91,"at_sample":16000}"#;
    let (capturing, events, received) = run_tee_with_log(
        fake_detector(dir.path(), detection),
        &[("hey_oqto", WakeAction::StartDictation)],
        500,
        Some(&log),
    );
    let rows = std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    let scope = rows
        .iter()
        .find(|row| row["type"] == "audio_scope")
        .unwrap_or_else(|| {
            panic!("missing scope: capturing={capturing}, events={events:?}, rows={rows:?}")
        });
    assert_eq!(scope["format"], "ears-wake-audio-scope/1");
    uuid::Uuid::parse_str(scope["run_id"].as_str().unwrap()).unwrap();
    assert_eq!(scope["generation"], 1);
    assert_eq!(scope["detector_at_sample"], 16000);
    assert_eq!(scope["source_rate"], 24000);
    assert_eq!(scope["source_start_sample"], 12000);
    let end = scope["source_end_sample"].as_u64().unwrap() as usize;
    assert!(end >= 24000 && end <= 48000);
    let expected = (12000..end).map(|i| i as f32 * 1e-6).collect::<Vec<_>>();
    assert_eq!(&received[..expected.len()], expected);
    assert!(scope.get("pcm").is_none() && scope.get("transcript").is_none());
}

/// Settings speaker test: a mapped wake is reported and its span queued for scoring, but it
/// starts no capture, sends no audio onward and writes no wake log. Without a usable model
/// the test reports the failure instead of inventing a result.
#[test]
fn speaker_trial_wakes_are_scored_never_acted_on_or_logged() {
    use super::super::wake_speaker::trial::TrialEvent;
    use super::super::{DictationEvent, Shared};
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("wake.jsonl");
    let detection = r#"{"type":"detection","phrase":"hey_oqto","score":0.91,"at_sample":16000}"#;
    let mut wake = WakeConfig {
        enabled: true,
        command: fake_detector(dir.path(), detection),
        log: true,
        log_path: log.display().to_string(),
        ..Default::default()
    };
    wake.actions
        .insert("hey_oqto".into(), WakeAction::StartDictation);
    wake.speaker.local = Some(super::super::wake_speaker::local::LocalConfig {
        model: dir.path().join("missing-encoder.onnx"),
        runtime: None,
        registry: Some(dir.path().join("voice-registry")),
        voice_ids: vec!["vox-fixture".into()],
        minimum_ms: 300,
        maximum_ms: 2000,
        window_ms: 1200,
        tuning: None,
    });
    wake.speaker.enabled = Some(false); // the test does not need live annotation
    let config = crate::config::AppConfig::default();
    let (events_tx, events_rx) = unbounded();
    let (commands_tx, _commands_rx) = unbounded();
    let shared = std::sync::Arc::new(Shared::new(&config, true, events_tx, commands_tx, false));
    shared.set_speaker_trial(true);
    let (capture_tx, capture_rx) = unbounded();
    let (engine_tx, engine_rx) = unbounded();
    spawn_tee(&wake, capture_rx, engine_tx, shared.clone()).unwrap();
    let mut index = 0usize;
    let mut events = Vec::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let finished = |events: &[DictationEvent]| {
        events.iter().any(|e| {
            matches!(
                e,
                DictationEvent::SpeakerTrial(
                    TrialEvent::Unavailable { .. } | TrialEvent::Result { .. }
                )
            )
        })
    };
    while !finished(&events) {
        assert!(
            std::time::Instant::now() < deadline,
            "trial never resolved: {events:?}"
        );
        let chunk: Vec<f32> = (index..index + 480).map(|i| i as f32 * 1e-6).collect();
        index += 480;
        capture_tx.send(chunk).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        events.extend(events_rx.try_iter());
    }
    assert!(events.iter().any(|e| matches!(
        e,
        DictationEvent::SpeakerTrial(TrialEvent::Wake { seq: 1, phrase, .. }) if phrase == "hey_oqto"
    )));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, DictationEvent::Wake { .. })),
        "a test wake is not a dictation wake"
    );
    assert!(!shared.is_capturing(), "a test wake never starts capture");
    assert!(
        engine_rx.try_iter().next().is_none(),
        "paused audio stays local"
    );
    let logged = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        !logged.contains("detection") && !logged.contains("speaker"),
        "no trial entry in the wake log: {logged}"
    );
    // Ending the test drops any queued span.
    shared.request_speaker_trial(16_000);
    shared.set_speaker_trial(false);
    assert!(shared.take_speaker_trial_request().is_none());
}
