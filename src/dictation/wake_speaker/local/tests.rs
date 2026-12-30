use super::*;
use serde_json::json;
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

fn config() -> LocalConfig {
    LocalConfig {
        model: PathBuf::from("/explicit/model.onnx"),
        runtime: None,
        registry: None,
        voice_ids: vec!["vox-alpha".into()],
        minimum_ms: 300,
        maximum_ms: 2000,
        window_ms: 1200,
        tuning: None,
    }
}

#[test]
fn profile_is_explicit_bounded_and_uncalibrated_by_default() {
    let mut c = config();
    c.validate().unwrap();
    assert!(c.tuning.is_none());
    for floor in [0, 79, 2001, u32::MAX] {
        c.minimum_ms = floor;
        assert!(c.validate().is_err());
    }
    c = config();
    c.voice_ids.push("vox-alpha".into());
    assert!(c.validate().is_err());
    c = config();
    c.model = "relative.onnx".into();
    assert!(c.validate().is_err());
    c = config();
    c.tuning = Some(Tuning {
        confident: 0.7,
        tentative: 0.5,
        minimum_margin: 0.05,
        numerical_guard: f64::NAN,
    });
    assert!(c.validate().is_err());
    assert!(!super::super::SpeakerConfig::default().active());
}

#[cfg(unix)]
#[test]
fn local_selection_never_executes_a_legacy_fallback_or_retains_a_wav() {
    let root = std::env::temp_dir().join(format!("ears-no-fallback-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let marker = root.join("must-not-exist");
    let wav = root.join("must-not-exist.wav");
    let speaker = super::super::SpeakerConfig {
        local: Some(config()),
        command: vec!["/usr/bin/touch".into(), marker.display().to_string()],
        min_ms: 80,
        threshold: 0.5,
        ..Default::default()
    };
    let result = super::super::check(&speaker, &wav, 1200);
    assert!(
        matches!(result, super::super::SpeakerVerdict::Unknown { reason } if reason.contains("in-process"))
    );
    assert!(!marker.exists() && !wav.exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn detector_timestamp_selects_only_the_wake_span_not_the_later_ring_tail() {
    let ring = (0..48_000).map(|i| i as f32).collect::<VecDeque<_>>();
    let (start, pcm) = select_window(&ring, 48_000, 16_000, 12_000).unwrap();
    assert_eq!(start, 12_000);
    assert_eq!(pcm, (12_000..24_000).map(|i| i as f32).collect::<Vec<_>>());
    // This is the exact same source-clock suffix available to the existing ASR pre-roll.
    let asr_preroll: Vec<_> = ring.iter().skip(start as usize).copied().collect();
    assert_eq!(&asr_preroll[..pcm.len()], pcm.as_slice());
    assert!(select_window(&ring, 48_000, 40_000, 12_000).is_none());
    let late_ring = (24_000..48_000).map(|i| i as f32).collect();
    assert!(select_window(&late_ring, 48_000, 16_000, 12_000).is_none());
    assert!(select_window(&ring, 48_000, u64::MAX, 12_000).is_none());
    let (_, short) = select_window(&ring, 48_000, 1600, 12_000).unwrap();
    assert_eq!(
        short.len(),
        2400,
        "never fabricate minimum-duration padding"
    );
}

#[test]
fn setup_edits_only_speaker_configuration_and_requires_explicit_command_replacement() {
    let original = "# preserve me\n[dictation]\nserver_url = 'unchanged'\n[dictation.wake]\nenabled = true\n[dictation.wake.speaker]\ncommand = ['legacy-tool']\n";
    assert!(configure(original, &config(), false).is_err());
    let updated = configure(original, &config(), true).unwrap();
    assert!(updated.contains("# preserve me"));
    let parsed: toml::Value = toml::from_str(&updated).unwrap();
    assert_eq!(
        parsed["dictation"]["server_url"].as_str(),
        Some("unchanged")
    );
    assert_eq!(parsed["dictation"]["wake"]["enabled"].as_bool(), Some(true));
    let speaker: super::super::SpeakerConfig = parsed["dictation"]["wake"]["speaker"]
        .clone()
        .try_into()
        .unwrap();
    assert_eq!(speaker.mode, super::super::SpeakerMode::Annotate);
    assert!(speaker.command.is_empty());
    assert_eq!(speaker.local.unwrap(), config());
    let mut none = config();
    none.voice_ids.clear();
    assert!(configure(original, &none, true).is_err());
}

fn job(generation: u64) -> Job {
    Job {
        generation,
        at_sample: 16000,
        start_sample: 12000,
        pcm: vec![0.25; 12000],
        deadline: Instant::now() + Duration::from_secs(5),
    }
}

#[test]
fn submitted_wake_uses_exact_shared_source_pcm_and_never_logs_the_audio() {
    let (tx, rx) = crossbeam_channel::bounded(1);
    let worker = worker::spawn(
        || {
            Ok(|job: &Job| {
                assert_eq!(
                    job.pcm,
                    (12_000..24_000).map(|i| i as f32).collect::<Vec<_>>()
                );
                json!({"status":"unknown", "voice_id":null})
            })
        },
        |g| g == 42,
        move |value| {
            tx.send(value).unwrap();
        },
    )
    .unwrap();
    let mut local = config();
    local.window_ms = 500;
    let config = super::super::SpeakerConfig {
        local: Some(local),
        ..Default::default()
    };
    let ring = (0..48_000).map(|i| i as f32).collect();
    submit_window(&worker, &config, &ring, 48_000, (16_000, 42));
    let result = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(result["generation"], 42);
    assert_eq!(result["scope"]["start_sample"], 12000);
    assert_eq!(result["scope"]["end_sample"], 24000);
    assert!(result.get("pcm").is_none() && result.get("audio").is_none());
}

#[test]
fn bounded_worker_abstains_on_stale_generation_and_never_blocks_the_producer() {
    let generation = Arc::new(AtomicU64::new(1));
    let current = generation.clone();
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    let (result_tx, result_rx) = crossbeam_channel::bounded(2);
    let worker = worker::spawn(
        move || {
            Ok(move |_job: &Job| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                json!({"status":"confident", "voice_id":"vox-synthetic-fixture"})
            })
        },
        move |g| current.load(Ordering::Acquire) == g,
        move |value| {
            result_tx.send(value).unwrap();
        },
    )
    .unwrap();
    assert!(worker.submit(job(1)));
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(worker.submit(job(2)));
    assert!(
        !worker.submit(job(3)),
        "queue is bounded, never a growing thread pool"
    );
    generation.store(2, Ordering::Release);
    release_tx.send(()).unwrap();
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    release_tx.send(()).unwrap();
    let result = result_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(result["generation"], 2);
    assert_eq!(result["scope"]["end_sample"], 24000);
    assert!(
        result_rx.recv_timeout(Duration::from_millis(30)).is_err(),
        "stale first result was discarded"
    );
}

#[cfg(feature = "speaker-fastdiar")]
#[test]
#[ignore = "explicit pinned CPU graph/runtime; generated PCM, no microphone"]
fn real_cpu_worker_annotates_the_exact_shared_capture_span() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut local = config();
    local.model = std::env::var("VOQX_FASTDIAR_MODEL")?.into();
    local.registry = Some(root.path().join("registry"));
    local.voice_ids.clear();
    let ring = (0..72_000)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            0.2 * (t * 200.0 * std::f32::consts::TAU).sin()
                + 0.05 * (t * 350.0 * std::f32::consts::TAU).cos()
        })
        .collect::<VecDeque<_>>();
    let before = ring.clone();
    let reference = root.path().join("generated.wav");
    std::fs::write(
        &reference,
        crate::dictation::audio_history::encode_wav(
            &ring.iter().take(28_800).copied().collect::<Vec<_>>(),
            24_000,
        ),
    )?;
    local.voice_ids = vec![
        enroll(
            &local,
            EnrollmentTarget::New("SyntheticWorkerFixture"),
            &[reference],
            true,
            false,
        )?
        .voice_id,
    ];
    let loaded = local.clone();
    let (tx, rx) = crossbeam_channel::bounded(1);
    let worker = worker::spawn(
        move || {
            let mut model = LocalModel::load(&loaded)?;
            Ok(move |job: &Job| model.annotate(job))
        },
        |generation| generation == 42,
        move |value| {
            let _ = tx.send(value);
        },
    )?;
    let config = super::super::SpeakerConfig {
        local: Some(local),
        timeout_ms: 5000,
        ..Default::default()
    };
    submit_window(&worker, &config, &ring, 72_000, (32_000, 42));
    let result = rx.recv_timeout(Duration::from_secs(10))?;
    assert_eq!(result["status"], "uncalibrated");
    assert!(result["voice_id"].is_null());
    assert_eq!(result["generation"], 42);
    assert_eq!(result["at_sample"], 32_000);
    assert_eq!(
        result["scope"],
        json!({"sample_rate":24000, "start_sample":19200, "end_sample":48000})
    );
    assert_eq!(result["annotation_only"], true);
    assert_eq!(result["speaker_consistency"], "unsupported");
    assert!(result.get("pcm").is_none() && result.get("audio").is_none());
    assert_eq!(
        ring, before,
        "speaker work cannot mutate the ASR/capture ring"
    );
    Ok(())
}

#[test]
fn shutdown_and_expiry_cannot_publish_a_late_name() {
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    let (tx, rx) = crossbeam_channel::bounded(2);
    let worker = worker::spawn(
        move || {
            Ok(move |_job: &Job| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                json!({"status":"confident"})
            })
        },
        |_| true,
        move |value| {
            tx.send(value).unwrap();
        },
    )
    .unwrap();
    let mut expired = job(1);
    expired.deadline = Instant::now() - Duration::from_millis(1);
    assert!(worker.submit(expired));
    assert!(entered_rx.recv_timeout(Duration::from_millis(30)).is_err());
    assert!(worker.submit(job(2)));
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(worker);
    release_tx.send(()).unwrap();
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

/// The owner's actual shape: an inline table with dotted `local.*` keys (synthetic paths).
const INLINE: &str = "# keep\n[dictation.wake]\nenabled = true\nspeaker = { mode = \"annotate\",local.model = \"/explicit/model.onnx\",local.voice_ids = [\"vox-alpha\"],local.minimum_ms = 300,local.maximum_ms = 2000,local.window_ms = 1200}\n[dictation.wake.actions]\nhey_oqto = \"start_dictation\"\n";

fn speaker_of(text: &str) -> crate::dictation::wake_speaker::SpeakerConfig {
    parsed_speaker(text).unwrap()
}

#[test]
fn selecting_an_existing_profile_changes_only_its_voice_ids() {
    let after = select(INLINE, "vox-beta", &config()).unwrap();
    let speaker = speaker_of(&after);
    assert_eq!(speaker.local.as_ref().unwrap().voice_ids, ["vox-beta"]);
    assert!(
        speaker.active(),
        "legacy profile without a switch stays annotating"
    );
    assert!(after.contains("# keep") && after.contains("hey_oqto"));
    let (before, changed): (toml::Value, toml::Value) = (
        toml::from_str(INLINE).unwrap(),
        toml::from_str(&after).unwrap(),
    );
    assert_eq!(
        before["dictation"]["wake"]["actions"],
        changed["dictation"]["wake"]["actions"]
    );
    assert_eq!(
        before["dictation"]["wake"]["speaker"]["local"]["model"],
        changed["dictation"]["wake"]["speaker"]["local"]["model"]
    );
}

#[test]
fn first_selection_creates_a_profile_with_annotation_off() {
    let source = "[dictation]\ninput_device = 'Synthetic'\n";
    let after = select(source, "vox-alpha", &config()).unwrap();
    let speaker = speaker_of(&after);
    assert_eq!(speaker.enabled, Some(false));
    assert!(
        !speaker.active(),
        "choosing a speaker never enables annotation"
    );
    assert_eq!(speaker.local.unwrap().voice_ids, ["vox-alpha"]);
    // Annotation is a separate explicit switch.
    let on = set_annotation(&after, true).unwrap();
    assert!(speaker_of(&on).active());
    let off = set_annotation(&on, false).unwrap();
    assert!(!speaker_of(&off).active());
    // A later reselection keeps whatever the switch says.
    assert!(speaker_of(&select(&on, "vox-beta", &config()).unwrap()).active());
    assert!(!speaker_of(&select(&off, "vox-beta", &config()).unwrap()).active());
}

#[test]
fn legacy_commands_missing_selection_and_bad_ids_refuse_without_output() {
    let legacy = "[dictation.wake.speaker]\ncommand = ['voqx', 'identify']\n";
    assert!(select(legacy, "vox-alpha", &config()).is_err());
    assert!(set_annotation(legacy, true).is_err());
    assert!(set_annotation("", true).is_err());
    for id in ["", "bad\nid"] {
        assert!(select(INLINE, id, &config()).is_err(), "{id:?}");
    }
    let empty = INLINE.replace("[\"vox-alpha\"]", "[]");
    assert!(set_annotation(&empty, true).is_err());
}
