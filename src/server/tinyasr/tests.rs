use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio_tungstenite::tungstenite::Message;

type Wire = UnboundedReceiver<Message>;

fn wire() -> (SessionSink, Wire) {
    let (tx, rx) = unbounded_channel();
    (SessionSink::new(tx), rx)
}

fn pending(rx: &mut Wire) -> Vec<WebSocketMessage> {
    let mut messages = Vec::new();
    while let Ok(Message::Text(json)) = rx.try_recv() {
        messages.push(serde_json::from_str(&json).unwrap());
    }
    messages
}

fn native(text: &str) -> Word {
    Word {
        text: text.into(),
        start: 0.125,
        end: 0.5,
        join: false,
    }
}

fn partial(text: &str) -> Event {
    Event::Partial {
        open: Vec::new(),
        tail: vec![native(text)],
    }
}

fn sent(messages: &[WebSocketMessage]) -> Vec<&str> {
    messages
        .iter()
        .filter_map(|m| match m {
            WebSocketMessage::Word { word, .. } => Some(word.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn explicit_languages_keep_scripts_and_auto_is_bounded_to_requested_codes() {
    assert_eq!(Mode::parse("auto").unwrap().codes, PAIR);
    assert_eq!(Mode::parse("auto-8").unwrap().codes, ALL);
    assert_eq!(
        Mode::parse("auto:de,en,fr").unwrap().codes,
        ["de", "en", "fr"]
    );
    for code in tinyasr_assets::languages() {
        assert_eq!(Mode::parse(code).unwrap().codes, [code]);
    }
    assert!(Mode::parse("auto:de,zh-Hant,ja-Kana").is_ok());
    for bad in [
        "",
        "auto-all",
        "auto:",
        "auto:de",
        "de,en",
        "auto:en,en",
        "auto:de,missing",
        "auto:zh-Hant,zh-Hans",
        "auto:ja,ja-Kana",
        "nope",
    ] {
        assert!(Mode::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn controls_are_ordered_and_cannot_select_an_unloaded_pack() {
    let (tx, rx) = bounded(6);
    let handle = Handle {
        tx,
        initial: "de".into(),
        choices: vec!["de".into(), "fr".into()],
    };
    assert!(handle.set_language("en".into()).is_err());
    assert!(handle.request_drain(0).is_err());
    handle.send_audio(vec![0.1]).unwrap();
    handle.send_speech_boundary(false).unwrap();
    handle.set_language("fr".into()).unwrap();
    handle.send_speech_boundary(true).unwrap();
    handle.request_drain(7).unwrap();
    assert!(matches!(rx.recv().unwrap(), Input::Audio(_)));
    assert!(matches!(rx.recv().unwrap(), Input::Boundary(false)));
    assert!(matches!(rx.recv().unwrap(),Input::Language(mode) if mode.name=="fr"));
    assert!(matches!(rx.recv().unwrap(), Input::Boundary(true)));
    assert!(matches!(rx.recv().unwrap(), Input::Drain(7)));
}

#[test]
fn revisions_are_visible_but_only_commits_enter_the_cumulative_final() {
    let (mut sink, mut rx) = wire();
    let mut output = Output::default();
    let first = vec![
        partial("wrong"),
        partial("better"),
        Event::Commit(vec![native("one")]),
        partial("two"),
    ];
    output.events(first, RATE, false, &mut sink).unwrap();
    let messages = pending(&mut rx);
    assert_eq!(sent(&messages), ["one"]);
    assert!(matches!(messages.last(), Some(WebSocketMessage::Interim{text}) if text=="one two"));
    output
        .events(
            vec![Event::Commit(vec![native("two")])],
            RATE,
            false,
            &mut sink,
        )
        .unwrap();
    output.close_turn(None, &mut sink);
    let mut suffix = native("本");
    suffix.join = true;
    output
        .events(
            vec![Event::Commit(vec![native("日"), suffix])],
            RATE * 2,
            false,
            &mut sink,
        )
        .unwrap();
    output.close_turn(None, &mut sink);
    output.finish(Some(42), &mut sink);
    let messages = pending(&mut rx);
    assert_eq!(sent(&messages), ["two", "日本"]);
    assert!(
        messages.iter().any(
            |message| matches!(message,WebSocketMessage::Interim{text} if text=="one two 日本")
        )
    );
    assert!(matches!(&messages[messages.len()-2..],
        [WebSocketMessage::Final{text,words}, WebSocketMessage::Drained{request_id:42}]
        if text == "one two 日本" && words.len()==3 && words[0].start_time==1.125 && words[2].start_time==2.125
    ));
}

#[derive(Default)]
struct Pass(AtomicUsize);

impl Finalizer for Pass {
    fn transcribe(&self, pcm: &[f32], language: &str) -> Result<String> {
        assert_eq!(language, "de");
        assert_eq!(pcm, &[0.25, -0.5]);
        match self.0.fetch_add(1, Ordering::Relaxed) {
            0 => Ok("final  words".into()),
            1 => Ok("  ".into()),
            _ => bail!("simulated failure"),
        }
    }
}

#[test]
fn second_pass_is_once_per_nonempty_turn_and_failure_preserves_all_native_commits() {
    let (mut sink, mut rx) = wire();
    let pass = Pass::default();
    let request = Some((&pass as &dyn Finalizer, &[0.25, -0.5][..], "de"));
    let mut output = Output::default();
    output.close_turn(request, &mut sink);
    for expected in [
        ["final", "words"],
        ["tiny", "fallback"],
        ["tiny", "fallback"],
    ] {
        output
            .events(
                vec![
                    Event::Commit(vec![native("tiny")]),
                    Event::Commit(vec![native("fallback")]),
                ],
                0,
                true,
                &mut sink,
            )
            .unwrap();
        assert!(sent(&pending(&mut rx)).is_empty());
        output.close_turn(request, &mut sink);
        assert_eq!(sent(&pending(&mut rx)), expected);
    }
    assert_eq!(pass.0.load(Ordering::Relaxed), 3);
    output.finish(Some(2), &mut sink);
    assert!(
        matches!(&pending(&mut rx)[..], [WebSocketMessage::Final { text,.. },WebSocketMessage::Drained{request_id:2}]
        if text=="final words tiny fallback tiny fallback")
    );
}

#[test]
fn exceeding_the_second_pass_limit_releases_held_words_without_replaying() {
    let runtime = Runtime {
        initial: Mode::parse("auto").unwrap(),
        choices: Vec::new(),
        packs: Vec::new(),
        detector: None,
        finalizer: Some(Arc::new(Pass::default())),
    };
    let (mut sink, mut rx) = wire();
    let mut stream = Stream::new(&runtime);
    stream.recorded = Some(vec![0.0; MAX_SECOND_PASS]);
    stream
        .output
        .events(
            vec![Event::Commit(vec![native("held")])],
            0,
            true,
            &mut sink,
        )
        .unwrap();
    stream.record(&[0.0], &mut sink);
    assert!(stream.recorded.is_none());
    stream
        .output
        .events(
            vec![Event::Commit(vec![native("rest")])],
            0,
            false,
            &mut sink,
        )
        .unwrap();
    stream.output.close_turn(None, &mut sink);
    assert_eq!(sent(&pending(&mut rx)), ["held", "rest"]);
}

/// A public 16 kHz mono f32le speech fixture and an explicitly staged local
/// directory. No microphone, user recordings, or implicit model downloads.
#[test]
#[ignore = "requires EARS_TINYASR_TEST_DIR and EARS_TINYASR_TEST_PCM"]
fn local_public_speech_streams_before_drain() -> Result<()> {
    let dir = PathBuf::from(std::env::var("EARS_TINYASR_TEST_DIR")?);
    let data = std::fs::read(std::env::var("EARS_TINYASR_TEST_PCM")?)?;
    ensure!(data.len().is_multiple_of(4), "expected f32le PCM");
    let samples: Vec<_> = data
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let mut resampler = StreamResampler::new(RATE, 24_000);
    let mut input = Vec::new();
    resampler.push(&samples, &mut input);
    resampler.flush(&mut input);
    let engine = TinyAsrEngine::new(
        TinyAsrEngineConfig {
            model_dir: Some(dir),
            language: "auto".into(),
            finalizer: None,
        },
        1,
    )?;
    let (mut sink, mut rx) = wire();
    let mut stream = Stream::new(&engine.runtime);
    let mut ingress = StreamResampler::new(24_000, RATE);
    let mut pcm = Vec::new();
    for block in input.chunks(1920) {
        pcm.clear();
        ingress.push(block, &mut pcm);
        stream.push(&pcm, &mut sink)?;
    }
    let mut messages = pending(&mut rx);
    assert!(
        messages
            .iter()
            .any(|m| matches!(m,WebSocketMessage::Interim{text} if !text.is_empty()))
    );
    pcm.clear();
    ingress.flush(&mut pcm);
    stream.push(&pcm, &mut sink)?;
    stream.close_turn(&mut sink)?;
    stream.output.finish(Some(9), &mut sink);
    messages.extend(pending(&mut rx));
    let words = sent(&messages);
    assert!(!words.is_empty());
    assert!(
        matches!(&messages[messages.len()-2..],[WebSocketMessage::Final{text, ..},WebSocketMessage::Drained{request_id:9}] if *text==words.join(" "))
    );
    Ok(())
}

#[test]
fn idle_time_before_speech_does_not_consume_the_nano_budget() {
    for mode in ["auto", "de"] {
        let runtime = Runtime {
            initial: Mode::parse(mode).unwrap(),
            choices: Vec::new(),
            packs: Vec::new(),
            detector: None,
            finalizer: Some(Arc::new(Pass::default())),
        };
        let (mut sink, _rx) = wire();
        let mut stream = Stream::new(&runtime);
        for _ in 0..400 {
            if mode == "auto" {
                stream.push(&[0.0; BLOCK], &mut sink).unwrap();
            } else {
                stream.record(&[0.0; BLOCK], &mut sink);
            }
        }
        stream.record(&[0.25, -0.5], &mut sink);
        let audio = stream.recorded.unwrap();
        assert!(audio.len() < RATE && audio.ends_with(&[0.25, -0.5]));
    }
}

#[test]
fn nano_is_optional_and_invalid_specs_fail_before_decoding() {
    let mut config = crate::config::TinyAsrConfig::default();
    let engine = super::super::tinyasr_config(&config, true).unwrap();
    assert!(engine.finalizer.is_none());
    assert_eq!(engine.language, "auto");
    config.cohere_model = Some("/missing/nano.gguf".into());
    let error = super::super::tinyasr_config(&config, true)
        .err()
        .unwrap()
        .to_string();
    #[cfg(not(feature = "transcribe-cpp"))]
    assert!(error.contains("transcribe-cpp"));
    #[cfg(feature = "transcribe-cpp")]
    assert!(error.contains("local Cohere Nano GGUF"));
}

#[test]
fn large_packets_are_bounded_and_keep_their_order_before_drain() {
    let (tx, rx) = bounded(4);
    let handle = Handle {
        tx,
        initial: "de".into(),
        choices: vec!["de".into()],
    };
    let samples = (0..2 * WIRE_BLOCK + 17)
        .map(|i| i as f32)
        .collect::<Vec<_>>();
    handle.send_audio(samples.clone()).unwrap();
    handle.request_drain(4).unwrap();
    let mut received = Vec::new();
    for _ in 0..3 {
        let Input::Audio(block) = rx.recv().unwrap() else {
            panic!("expected audio");
        };
        assert!(block.len() <= WIRE_BLOCK);
        received.extend(block);
    }
    assert_eq!(received, samples);
    assert!(matches!(rx.recv().unwrap(), Input::Drain(4)));
}
