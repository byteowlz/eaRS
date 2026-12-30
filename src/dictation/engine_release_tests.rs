//! Push-to-talk release must finalize the recognizer's held-back tail
//! (trx-vfq5.11). Model-free: a real WebSocket server that, like a streaming
//! engine, keeps the last word until it is asked to drain.
use super::tests::retention_engine;
use super::*;

/// A plain engine: no auto-pause, live typing into a recording keyboard.
fn ptt_engine() -> (Engine, Arc<Mutex<String>>) {
    let mut config = AppConfig::default();
    config.replacement.enabled = false;
    config.transcripts.enabled = false;
    config.dictation.notifications.enabled = false;
    let (mut engine, typed) = retention_engine(config, None);
    engine.base_insertion_mode = InsertionMode::InsertAtCursor;
    engine.inserter = Inserter::fixture(Box::new(super::super::typing::tests::RecordingKeyboard {
        typed: typed.clone(),
    }));
    engine.target_reader = || {
        Some(crate::frontmost::FrontmostApp {
            pid: Some(123),
            window_title: Some("synthetic target".into()),
            ..Default::default()
        })
    };
    engine.secure_input_reader = |_| false;
    (engine, typed)
}

/// What the fake server saw and whether the client asked it to finish.
struct Seen {
    audio_bytes_before_drain: Option<usize>,
}

/// Serve one connection: stream "hello" once audio flows, release the key,
/// and hand out "world" only on an explicit drain.
async fn serve(
    listener: tokio::net::TcpListener,
    shared: Arc<Shared>,
    generation: u64,
    cancel_before_release: bool,
    drain_supported: bool,
) -> Seen {
    let (tcp, _) = listener.accept().await.unwrap();
    let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
    let features = if drain_supported {
        r#"{"type":"capabilities","features":["dictation-drain/1"]}"#
    } else {
        r#"{"type":"capabilities","features":[]}"#
    };
    ws.send(Message::text(features)).await.unwrap();
    let mut audio_bytes = 0;
    let mut released = false;
    let mut seen = Seen {
        audio_bytes_before_drain: None,
    };
    loop {
        let message = match tokio::time::timeout(Duration::from_secs(2), ws.next()).await {
            Ok(Some(Ok(message))) => message,
            _ => break, // closed, failed or silent: the tail was never requested
        };
        match message {
            Message::Binary(data) => {
                audio_bytes += data.len();
                if !released && audio_bytes >= 4 * 1920 * 4 {
                    ws.send(Message::text(r#"{"type":"word","word":"hello"}"#))
                        .await
                        .unwrap();
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    if cancel_before_release {
                        shared.command(DictationCommand::Cancel);
                    }
                    // The hotkey handler's order: physical hold first, then the stop.
                    shared.set_ptt_held(false);
                    assert!(shared.end_hotkey_capture(generation, false));
                    released = true;
                }
            }
            Message::Text(text) => {
                let json: Value = serde_json::from_str(&text).unwrap();
                if json["type"] != "drain" {
                    continue;
                }
                seen.audio_bytes_before_drain = Some(audio_bytes);
                let id = json["request_id"].as_u64().unwrap();
                for reply in [
                    serde_json::json!({"type":"word","word":"world"}),
                    serde_json::json!({"type":"final","text":"hello world","words":[]}),
                    serde_json::json!({"type":"drained","request_id":id}),
                ] {
                    ws.send(Message::text(reply.to_string())).await.unwrap();
                }
                let _ = ws.close(None).await;
                break;
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
    seen
}

async fn hold_and_release(
    cancel_before_release: bool,
    drain_supported: bool,
) -> (Flow, String, Seen) {
    hold_and_release_with(ptt_engine(), cancel_before_release, drain_supported).await
}

async fn hold_and_release_with(
    (mut engine, typed): (Engine, Arc<Mutex<String>>),
    cancel_before_release: bool,
    drain_supported: bool,
) -> (Flow, String, Seen) {
    let shared = engine.shared.clone();
    // Start idle, as the app does before a hold: the engine has seen capture stop.
    shared.set_capturing(false);
    engine.on_capture_edge(false).unwrap();
    let (generation, started) = shared.begin_hotkey_hold();
    assert!(started);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(serve(
        listener,
        shared.clone(),
        generation,
        cancel_before_release,
        drain_supported,
    ));
    let (audio_tx, audio_rx) = unbounded();
    for _ in 0..8 {
        audio_tx.send(vec![0.2; 1920]).unwrap();
    }
    let (ws, _) = connect_async(format!("ws://{address}")).await.unwrap();
    let flow = tokio::time::timeout(Duration::from_secs(5), engine.session(ws, audio_rx))
        .await
        .expect("session must end once the release is finalized")
        .unwrap();
    let seen = server.await.unwrap();
    let typed = typed.lock().unwrap().clone();
    (flow, typed, seen)
}

#[tokio::test]
async fn release_drains_so_the_held_back_last_word_is_typed() {
    let (flow, typed, seen) = hold_and_release(false, true).await;
    let before = seen
        .audio_bytes_before_drain
        .expect("release must ask the server to finalize");
    assert_eq!(before, 8 * 1920 * 4, "every held sample precedes the drain");
    assert_eq!(flow, Flow::DrainedPause);
    assert_eq!(typed, "hello world ");
}

#[tokio::test]
async fn cancel_before_release_never_types_a_late_tail() {
    let (_flow, typed, seen) = hold_and_release(true, true).await;
    assert!(
        seen.audio_bytes_before_drain.is_none(),
        "a cancel is not a finalize"
    );
    assert!(!typed.contains("world"), "typed {typed:?}");
}

#[tokio::test]
async fn release_without_drain_support_keeps_the_legacy_path() {
    let (_flow, typed, seen) = hold_and_release(false, false).await;
    assert!(seen.audio_bytes_before_drain.is_none());
    assert_eq!(typed, "hello ");
}

#[tokio::test]
async fn release_with_auto_pause_configured_drains_instead_of_dropping_the_stream() {
    // Before: the release edge restarted the connection and the server dropped the tail.
    let (flow, typed, seen) =
        hold_and_release_with(super::auto_pause_tests::auto_pause_engine(), false, true).await;
    assert!(seen.audio_bytes_before_drain.is_some());
    assert_eq!(flow, Flow::DrainedPause);
    assert_eq!(typed, "hello world ");
}

/// While the key is still held, a pause lets the server flush the tail
/// (boundary VAD -> UtteranceEnd -> word + speech:false). The client must type
/// it then, not wait for the release.
#[tokio::test]
async fn a_pause_while_holding_types_the_last_word_without_a_release() {
    let (mut engine, typed) = ptt_engine();
    let shared = engine.shared.clone();
    shared.set_capturing(false);
    engine.on_capture_edge(false).unwrap();
    let (generation, _) = shared.begin_hotkey_hold();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let typed_seen = typed.clone();
    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        ws.send(Message::text(
            r#"{"type":"capabilities","features":["dictation-drain/1"]}"#,
        ))
        .await
        .unwrap();
        for reply in [
            serde_json::json!({"type":"word","word":"hello"}),
            serde_json::json!({"type":"word","word":"world"}),
            serde_json::json!({"type":"speech","active":false}),
        ] {
            ws.send(Message::text(reply.to_string())).await.unwrap();
        }
        // Still held: give the client a moment, then look at what it typed.
        tokio::time::sleep(Duration::from_millis(900)).await;
        let during_hold = typed_seen.lock().unwrap().clone();
        let _ = ws.close(None).await;
        during_hold
    });
    let (_audio_tx, audio_rx) = unbounded();
    let (ws, _) = connect_async(format!("ws://{address}")).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(3), engine.session(ws, audio_rx)).await;
    let during_hold = server.await.unwrap();
    assert!(shared.ptt_held() && shared.capture_generation() == generation);
    assert_eq!(during_hold.trim_end(), "hello world");
}

/// Speech then a short local pause while the key is held: the client's own
/// detector reports the end once, so the server flushes the tail immediately.
async fn hold_with_pause(features: &'static str) -> (Vec<usize>, usize) {
    let (mut engine, _typed) = super::auto_pause_tests::auto_pause_engine();
    let shared = engine.shared.clone();
    shared.set_capturing(false);
    engine.on_capture_edge(false).unwrap();
    let (generation, _) = shared.begin_hotkey_hold();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    const CHUNK: usize = 1920; // 80 ms at 24 kHz
    let total_bytes = 11 * CHUNK * 4;
    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        ws.send(Message::text(features)).await.unwrap();
        let (mut bytes, mut ends) = (0, Vec::new());
        while let Ok(Some(Ok(message))) =
            tokio::time::timeout(Duration::from_secs(2), ws.next()).await
        {
            match message {
                Message::Binary(data) => bytes += data.len(),
                Message::Text(text) => {
                    if serde_json::from_str::<Value>(&text).unwrap()["type"] == "endutterance" {
                        ends.push(bytes);
                    }
                }
                _ => {}
            }
            if bytes >= total_bytes {
                tokio::time::sleep(Duration::from_millis(200)).await;
                while let Ok(Some(Ok(Message::Text(text)))) =
                    tokio::time::timeout(Duration::from_millis(50), ws.next()).await
                {
                    if serde_json::from_str::<Value>(&text).unwrap()["type"] == "endutterance" {
                        ends.push(bytes);
                    }
                }
                break;
            }
        }
        let _ = ws.close(None).await;
        ends
    });
    let (audio_tx, audio_rx) = unbounded();
    // A microphone streams: 480 ms of "speech", then a 400 ms pause (below the
    // auto-pause idle time), arriving over time rather than pre-queued.
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        for i in 0..11 {
            let level = if i < 6 { 0.2 } else { 0.0 };
            if audio_tx.send(vec![level; CHUNK]).is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
    });
    let (ws, _) = connect_async(format!("ws://{address}")).await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(4), engine.session(ws, audio_rx)).await;
    assert!(shared.ptt_held() && shared.capture_generation() == generation);
    (server.await.unwrap(), CHUNK * 4)
}

#[tokio::test]
async fn a_local_pause_reports_the_end_of_speech_once_after_250_ms() {
    let (ends, chunk_bytes) = hold_with_pause(
        r#"{"type":"capabilities","features":["dictation-drain/1","utterance-end/1"]}"#,
    )
    .await;
    assert_eq!(ends.len(), 1, "exactly one end per pause: {ends:?}");
    // Sent only after the speech and at least ~250 ms (3+ chunks) of quiet audio.
    assert!(ends[0] >= 9 * chunk_bytes, "too early: {} bytes", ends[0]);
}

#[tokio::test]
async fn servers_without_utterance_end_never_receive_it() {
    let (ends, _) =
        hold_with_pause(r#"{"type":"capabilities","features":["dictation-drain/1"]}"#).await;
    assert!(ends.is_empty());
}
