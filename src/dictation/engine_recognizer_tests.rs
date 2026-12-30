//! Observed recognizer identity on the real session path.
//!
//! These tests drive `Engine::session` and `Engine::main_loop` over a synthetic
//! loopback WebSocket server, so the identity an observer sees is exactly what
//! the transport acknowledged. No model, microphone or real server is involved,
//! and nothing here asserts model, language or capability facts: the protocol
//! does not carry them, so the identity type must not imply them.
use super::tests::retention_engine;
use super::*;

#[test]
fn legacy_serialized_backend_identity_still_decodes_without_an_engine_field() {
    let info: BackendInfo =
        serde_json::from_str(r#"{"url":"ws://asr.example.test","alias":null,"latency_ms":null}"#)
            .unwrap();
    assert!(info.engine.is_none());
}

/// Engine with a private event stream, plus the synthetic capture queue.
fn identity_engine() -> (Engine, Receiver<DictationEvent>) {
    let mut config = AppConfig::default();
    config.replacement.enabled = false;
    config.transcripts.enabled = false;
    config.dictation.notifications.enabled = false;
    let (mut engine, _typed) = retention_engine(config, None);
    let (events_tx, events_rx) = unbounded();
    engine.shared = Arc::new(Shared::new(
        &engine.config,
        true,
        events_tx,
        engine.shared.commands.clone(),
        true,
    ));
    (engine, events_rx)
}

/// Serve exactly one connection, write `frames`, then close.
async fn serve(frames: &'static [&'static str]) -> std::net::SocketAddr {
    use futures::{SinkExt, StreamExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        for frame in frames {
            ws.send(Message::text(*frame)).await.unwrap();
        }
        ws.close(None).await.unwrap();
        // Drain client frames so the close completes instead of a reset.
        while let Some(Ok(_)) = ws.next().await {}
    });
    address
}

/// Run one real session against `address` and return the captured flow.
async fn session_against(engine: &mut Engine, address: std::net::SocketAddr) -> Flow {
    let (_tx, rx) = unbounded();
    let (ws, _) = connect_async(format!("ws://{address}")).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), engine.session(ws, rx))
        .await
        .expect("the synthetic session terminates")
        .unwrap()
}

/// Every observed identity value, in order, including the clearing `None`s.
fn engine_history(events: &Receiver<DictationEvent>) -> Vec<Option<String>> {
    events
        .try_iter()
        .filter_map(|event| match event {
            DictationEvent::Backend(info) => Some(info.engine),
            _ => None,
        })
        .collect()
}

const LEGACY_STATUS: &str =
    r#"{"type":"status","paused":false,"vad":false,"timestamps":false,"vad_timeout":null}"#;
const NULL_ENGINE_STATUS: &str = r#"{"type":"status","paused":false,"vad":false,"timestamps":false,"vad_timeout":null,"engine":null}"#;

#[tokio::test]
async fn legacy_server_without_recognizer_identity_never_invents_one() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[r#"{"type":"capabilities","features":[]}"#, LEGACY_STATUS]).await;

    session_against(&mut engine, address).await;

    assert!(
        engine_history(&events).is_empty(),
        "no identity is invented"
    );
    assert_eq!(engine.backend.engine, None);
}

#[tokio::test]
async fn null_engine_status_leaves_identity_unknown() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[NULL_ENGINE_STATUS]).await;

    session_against(&mut engine, address).await;

    assert!(engine_history(&events).is_empty());
    assert_eq!(engine.backend.engine, None);
}

#[tokio::test]
async fn acknowledged_engine_change_is_published_as_observed_identity() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[r#"{"type":"enginechanged","engine":"parakeet-rs"}"#]).await;

    session_against(&mut engine, address).await;

    let observed = events.try_iter().find_map(|event| match event {
        DictationEvent::Backend(info) => Some(info),
        _ => None,
    });
    let observed = observed.expect("an acknowledged engine is published");
    assert_eq!(observed.engine.as_deref(), Some("parakeet-rs"));
    // The event is the engine state only; identity does not carry transport
    // facts and certainly no model or language claim.
    assert_eq!(observed.latency_ms, None);
    assert_eq!(observed.alias, None);
    assert!(observed.url.is_empty());
}

#[tokio::test]
async fn status_engine_is_accepted_and_a_repeat_emits_nothing() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"status","paused":false,"vad":true,"timestamps":false,"vad_timeout":null,"engine":"moonshine"}"#,
        // A second, identical acknowledgement is not new information.
        r#"{"type":"status","paused":false,"vad":true,"timestamps":false,"vad_timeout":null,"engine":"moonshine"}"#,
        r#"{"type":"enginechanged","engine":"moonshine"}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    assert_eq!(engine_history(&events), vec![Some("moonshine".to_string())]);
}

#[tokio::test]
async fn a_switch_acknowledgement_replaces_the_previous_identity() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"enginechanged","engine":"parakeet-rs"}"#,
        r#"{"type":"enginechanged","engine":"parakeet-ultra"}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    assert_eq!(
        engine_history(&events),
        vec![
            Some("parakeet-rs".to_string()),
            Some("parakeet-ultra".to_string())
        ]
    );
}

#[tokio::test]
async fn unknown_empty_or_mistyped_engine_values_are_ignored() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"enginechanged"}"#,
        r#"{"type":"enginechanged","engine":""}"#,
        r#"{"type":"enginechanged","engine":"  "}"#,
        r#"{"type":"enginechanged","engine":"bad\nid"}"#,
        r#"{"type":"enginechanged","engine":42}"#,
        r#"{"type":"status","paused":false,"vad":false,"timestamps":false,"vad_timeout":null,"engine":null}"#,
        r#"{"type":"enginechanged","engine":"parakeet-rs"}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    assert_eq!(engine_history(&events), vec![Some("parakeet-rs".to_string())]);
}

#[tokio::test]
async fn reconnect_clears_the_previous_servers_identity() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[r#"{"type":"enginechanged","engine":"parakeet-rs"}"#]).await;
    session_against(&mut engine, address).await;
    assert_eq!(engine.backend.engine.as_deref(), Some("parakeet-rs"));

    // main_loop replaces the transport after a lost connection and clears the
    // acknowledged engine before the next connection can inherit it.
    // The first drain consumes the acknowledgement; clearing then adds exactly
    // one update, carrying no engine.
    assert_eq!(
        engine_history(&events),
        vec![Some("parakeet-rs".to_string())]
    );
    engine.forget_recognizer_engine();
    assert_eq!(engine.backend.engine, None);
    assert_eq!(engine_history(&events), vec![None]);
    // Clearing twice is a no-op: nothing new is announced.
    engine.forget_recognizer_engine();
    assert!(engine_history(&events).is_empty());

    // A legacy second connection must not resurrect the first identity, and it
    // announces nothing of its own.
    let legacy = serve(&[r#"{"type":"capabilities","features":[]}"#, LEGACY_STATUS]).await;
    session_against(&mut engine, legacy).await;
    assert_eq!(engine.backend.engine, None);
    assert!(
        engine_history(&events).is_empty(),
        "a legacy server adds no identity event"
    );
}

#[tokio::test]
async fn main_loop_cycles_identity_per_connection_and_never_leaks_it() {
    use futures::{SinkExt, StreamExt};
    use tokio::sync::mpsc;

    let (mut engine, events) = identity_engine();
    let shared = engine.shared.clone();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    // Two connections, each with an explicit app-level barrier. Nothing waits
    // for audio: connection 0 ends on the client's first text frame, which the
    // session loop sends as its initial ping, and the test then releases the
    // server to accept the legacy second connection.
    let (ready_tx, mut ready_rx) = mpsc::unbounded_channel::<()>();
    let (release_tx, mut release_rx) = mpsc::unbounded_channel::<()>();
    let server = tokio::spawn(async move {
        for (index, frames) in [
            vec![r#"{"type":"enginechanged","engine":"transcribe-cpp"}"#],
            vec![
                r#"{"type":"capabilities","features":[]}"#,
                r#"{"type":"status","paused":false,"vad":false,"timestamps":false,"vad_timeout":null}"#,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let accepted = tokio::time::timeout(Duration::from_secs(10), listener.accept()).await;
            let Ok(Ok((tcp, _))) = accepted else {
                return;
            };
            let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
            for frame in frames {
                ws.send(Message::text(frame)).await.unwrap();
            }
            ready_tx.send(()).unwrap();
            if index == 0 {
                // Bounded barrier: the client's own control frame ends this leg.
                let _ = tokio::time::timeout(Duration::from_secs(10), async {
                    while let Some(Ok(message)) = ws.next().await {
                        if matches!(message, Message::Text(_)) {
                            break;
                        }
                    }
                })
                .await;
            }
            let _ = tokio::time::timeout(Duration::from_secs(10), release_rx.recv()).await;
            let _ = ws.close(None).await;
            while let Some(Ok(_)) = ws.next().await {}
        }
    });

    let (_tx, rx) = unbounded();
    let url = format!("ws://{address}");
    let mut seen: Vec<Option<String>> = Vec::new();

    // Start the loop only after the first acknowledgement is written. The loop
    // borrows the engine, so it lives in its own scope; every await is bounded.
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), ready_rx.recv()).await;
        let run = engine.main_loop(&url, rx);
        tokio::pin!(run);

        // Non-blocking drain: the event stream is a crossbeam channel, so it is
        // polled with `try_recv` between bounded sleeps rather than awaited,
        // which would block the executor and starve the session loop.
        let mut first = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            while let Ok(event) = events.try_recv() {
                if let DictationEvent::Backend(info) = event {
                    let engine_id = info.engine;
                    let found = engine_id.as_deref() == Some("transcribe-cpp");
                    seen.push(engine_id);
                    if found {
                        first = true;
                    }
                }
            }
            if first {
                break;
            }
            tokio::select! {
                _ = &mut run => break,
                _ = tokio::time::sleep(Duration::from_millis(10)) => {}
            }
        }
        assert!(first, "the first connection announces its engine: {seen:?}");
        assert_eq!(seen.last(), Some(&Some("transcribe-cpp".to_string())));

        // Replace the transport: the next identity event must clear, not repeat.
        let _ = release_tx.send(());
        let mut cleared = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            while let Ok(event) = events.try_recv() {
                if let DictationEvent::Backend(info) = event {
                    let engine_id = info.engine;
                    let empty = engine_id.is_none();
                    seen.push(engine_id);
                    if empty {
                        cleared = true;
                    }
                }
            }
            if cleared {
                break;
            }
            tokio::select! {
                _ = &mut run => break,
                _ = tokio::time::sleep(Duration::from_millis(10)) => {}
            }
        }
        assert!(
            cleared,
            "replacing the transport clears the identity: {seen:?}"
        );

        // Stop the loop and bound the remaining wait for it to finish.
        shared.command(DictationCommand::Shutdown);
        let _ = tokio::time::timeout(Duration::from_secs(5), &mut run).await;
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), server).await;

    // The legacy second connection never re-published the first identity.
    assert_eq!(seen.last(), Some(&None), "no identity is reused: {seen:?}");
    assert_eq!(engine.backend.engine, None);
}

/// Every observed (offered languages, confirmed language) pair, in order.
fn language_history(events: &Receiver<DictationEvent>) -> Vec<(Vec<String>, Option<String>)> {
    events
        .try_iter()
        .filter_map(|event| match event {
            DictationEvent::Backend(info) => Some((info.languages, info.language)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn offered_languages_and_server_confirmation_are_observed_not_requested() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"capabilities","features":[],"languages":["auto","de","en-US","bad code","",42]}"#,
        r#"{"type":"languagechanged","lang":"de"}"#,
        // Repeats and malformed confirmations add nothing.
        r#"{"type":"languagechanged","lang":"de"}"#,
        r#"{"type":"languagechanged","lang":"de\nDE"}"#,
        r#"{"type":"languagechanged"}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    let offered: Vec<String> = ["auto", "de", "en-US"].map(String::from).to_vec();
    assert_eq!(
        language_history(&events),
        vec![
            (offered.clone(), None),
            (offered.clone(), Some("de".to_string())),
        ]
    );
}

#[tokio::test]
async fn a_new_session_states_its_own_starting_language() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"capabilities","features":[],"languages":["auto","de"],"language":"auto"}"#,
        r#"{"type":"languagechanged","lang":"de"}"#,
        // An engine restart re-announces capabilities: back to its start value.
        r#"{"type":"capabilities","features":[],"languages":["auto","de"],"language":"auto"}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    let offered: Vec<String> = ["auto", "de"].map(String::from).to_vec();
    assert_eq!(
        language_history(&events),
        vec![
            (offered.clone(), Some("auto".to_string())),
            (offered.clone(), Some("de".to_string())),
            (offered.clone(), Some("auto".to_string())),
        ]
    );
}

#[tokio::test]
async fn reconnect_clears_offered_and_confirmed_languages() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"capabilities","features":[],"languages":["auto","de"]}"#,
        r#"{"type":"languagechanged","lang":"de"}"#,
    ])
    .await;
    session_against(&mut engine, address).await;
    assert_eq!(engine.backend.language.as_deref(), Some("de"));
    let _ = language_history(&events);

    engine.forget_recognizer_engine();
    assert!(engine.backend.languages.is_empty() && engine.backend.language.is_none());
    assert_eq!(language_history(&events), vec![(vec![], None)]);

    // A legacy server offers nothing and confirms nothing.
    let legacy = serve(&[r#"{"type":"capabilities","features":[]}"#, LEGACY_STATUS]).await;
    session_against(&mut engine, legacy).await;
    assert!(language_history(&events).is_empty());
}

/// Every observed engine catalogue, in order.
fn engine_offer_history(events: &Receiver<DictationEvent>) -> Vec<Vec<crate::EngineOffer>> {
    events
        .try_iter()
        .filter_map(|event| match event {
            DictationEvent::Backend(info) => Some(info.engines),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn offered_engines_are_observed_with_labels_and_nothing_invented() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        // A malformed id, a missing label, an empty label and a non-string id
        // never become a choice; a missing label falls back to the stated id.
        r#"{"type":"capabilities","features":[],"engines":[{"id":"parakeet-rs","label":"nemotron-3.5-asr-streaming-0.6b-onnx"},{"id":"moonshine","label":"moonshine-tiny-de-ft"},{"id":"bad\nid","label":"x"},{"id":"parakeet-tdt"},{"id":"voxtral","label":"   "},{"id":42}]}"#,
        // Repeating the same catalogue is not new information.
        r#"{"type":"capabilities","features":[],"engines":[{"id":"parakeet-rs","label":"nemotron-3.5-asr-streaming-0.6b-onnx"},{"id":"moonshine","label":"moonshine-tiny-de-ft"},{"id":"parakeet-tdt"},{"id":"voxtral"}]}"#,
    ])
    .await;

    session_against(&mut engine, address).await;

    let offers = &engine.backend.engines;
    assert_eq!(
        offers
            .iter()
            .map(|offer| (offer.id.as_str(), offer.label.as_str()))
            .collect::<Vec<_>>(),
        [
            ("parakeet-rs", "nemotron-3.5-asr-streaming-0.6b-onnx"),
            ("moonshine", "moonshine-tiny-de-ft"),
            ("parakeet-tdt", "parakeet-tdt"),
            ("voxtral", "voxtral"),
        ]
    );
    // The restated catalogue is the same list after normalization, so it is
    // not new information and announces nothing.
    let history = engine_offer_history(&events);
    assert_eq!(history.len(), 1);
    assert_eq!(history[0], *offers);
}

#[tokio::test]
async fn reconnect_clears_the_offered_engine_catalogue() {
    let (mut engine, events) = identity_engine();
    let address = serve(&[
        r#"{"type":"enginechanged","engine":"moonshine"}"#,
        r#"{"type":"capabilities","features":[],"engines":[{"id":"moonshine","label":"moonshine-tiny-de-ft"}]}"#,
    ])
    .await;
    session_against(&mut engine, address).await;
    assert_eq!(engine.backend.engines.len(), 1);
    let _ = engine_offer_history(&events);

    engine.forget_recognizer_engine();
    assert!(engine.backend.engines.is_empty());
    // One clearing update, and it states no engines at all.
    assert_eq!(engine_offer_history(&events), vec![Vec::new()]);
}

#[tokio::test]
async fn set_engine_requests_only_an_engine_the_server_listed() {
    let (mut engine, events) = identity_engine();
    engine.backend.engines = vec![crate::EngineOffer {
        id: "moonshine".into(),
        label: "moonshine-tiny-de-ft".into(),
    }];

    // A name the server never stated is refused locally; nothing is sent and
    // the option for the next start stays untouched.
    engine
        .handle_command(DictationCommand::SetEngine(Some("parakeet-rs".into())))
        .unwrap();
    assert_eq!(engine.options.engine, None);
    let refusal = events
        .try_iter()
        .find_map(|event| match event {
            DictationEvent::Error { message } => Some(message),
            _ => None,
        })
        .expect("an unoffered engine is reported, never silently dropped");
    assert!(refusal.contains("parakeet-rs"), "{refusal}");

    // An offered engine is adopted for this connection and the next start.
    engine
        .handle_command(DictationCommand::SetEngine(Some("moonshine".into())))
        .unwrap();
    assert_eq!(engine.options.engine.as_deref(), Some("moonshine"));
}
