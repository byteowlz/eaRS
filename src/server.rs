use anyhow::{Result, anyhow};
use futures::{SinkExt, StreamExt};
#[cfg(unix)]
use libc::{EPERM, ESRCH, kill};
use serde_json::json;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_tungstenite::{accept_async, tungstenite::Message};

use crate::config::AppConfig;
use crate::{TranscriptionOptions, TranscriptionSink, WebSocketMessage};
use engine::{EngineManager, EngineSession, send_engine_changed};
#[cfg(feature = "parakeet-rs")]
use parakeet_rs::ParakeetRsEngine;
#[cfg(feature = "transcribe-cpp")]
use transcribe_cpp::TranscribeCppEngine;

#[cfg(feature = "transcribe-cpp")]
pub mod catalog;
mod engine;
pub mod listener;
#[cfg(feature = "moonshine")]
mod moonshine;
#[cfg(feature = "tinyasr")]
mod tinyasr;
#[cfg(feature = "tinyasr")]
pub mod tinyasr_assets;
#[cfg(all(feature = "tinyasr", feature = "transcribe-cpp"))]
mod tinyasr_cohere;

#[cfg(all(unix, feature = "cohere-redux"))]
mod cohere_redux;
#[cfg(all(unix, feature = "earlybird"))]
mod earlybird;
#[cfg(all(unix, any(feature = "cohere-redux", feature = "earlybird")))]
mod local_worker;
#[cfg(feature = "parakeet-tdt")]
mod onnx_runtime;
#[cfg(feature = "parakeet-rs")]
mod parakeet_rs;
#[cfg(feature = "parakeet-tdt")]
mod parakeet_tdt;
#[cfg(feature = "parakeet-ultra")]
mod parakeet_ultra;
#[cfg(any(
    feature = "tinyasr",
    feature = "parakeet-rs",
    feature = "parakeet-tdt",
    feature = "transcribe-cpp",
    all(unix, any(feature = "cohere-redux", feature = "earlybird"))
))]
mod resample;
#[cfg(feature = "transcribe-cpp")]
pub mod transcribe_cpp;
mod vad;
#[cfg(feature = "voxtral")]
mod voxtral;
pub use engine::{ENGINE_NAMES, EngineKind};
#[cfg(feature = "moonshine")]
pub use moonshine::MoonshineEngineConfig;
#[cfg(feature = "parakeet-rs")]
pub use parakeet_rs::ParakeetRsEngineConfig;
#[cfg(feature = "parakeet-tdt")]
pub use parakeet_tdt::{ParakeetTdtEngineConfig, parakeet_tdt_options};
#[cfg(feature = "transcribe-cpp")]
pub use transcribe_cpp::TranscribeCppEngineConfig;

/// Per-connection audio transport codec. Binary WS frames are raw f32 LE PCM
/// by default; a `setcodec` command switches the connection to ogg-opus.
enum SessionCodec {
    Pcm,
    Opus(Box<kaudio::ogg_opus::Decoder>),
}

#[derive(Debug, Clone)]
struct WsMessageDebug {
    is_audio: bool,
    audio_samples: usize,
    audio_sum_squares: f64,
    is_text: bool,
    is_close: bool,
}

impl WsMessageDebug {
    fn from_message(msg: &Message) -> Self {
        match msg {
            Message::Binary(data) => {
                let mut audio_samples = 0usize;
                let mut audio_sum_squares = 0.0f64;
                for bytes in data.chunks_exact(4) {
                    let sample = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    let sample = f64::from(sample);
                    audio_sum_squares += sample * sample;
                    audio_samples += 1;
                }
                Self {
                    is_audio: !data.is_empty(),
                    audio_samples,
                    audio_sum_squares,
                    is_text: false,
                    is_close: false,
                }
            }
            Message::Text(_) => Self {
                is_audio: false,
                audio_samples: 0,
                audio_sum_squares: 0.0,
                is_text: true,
                is_close: false,
            },
            Message::Close(_) => Self {
                is_audio: false,
                audio_samples: 0,
                audio_sum_squares: 0.0,
                is_text: false,
                is_close: true,
            },
            _ => Self {
                is_audio: false,
                audio_samples: 0,
                audio_sum_squares: 0.0,
                is_text: false,
                is_close: false,
            },
        }
    }
}

struct WsDebugLog {
    file: File,
    session_id: u64,
    last_log: Instant,
    audio_msgs: usize,
    audio_samples: usize,
    audio_sum_squares: f64,
    send_audio_ok: usize,
    send_audio_err: usize,
    text_msgs: usize,
    close_msgs: usize,
    last_audio: Option<Instant>,
}

impl WsDebugLog {
    fn from_env(session_id: u64) -> Option<Self> {
        let enabled = std::env::var("EARS_DEBUG_ENGINE")
            .ok()
            .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);
        if !enabled {
            return None;
        }

        let dir = std::env::var("EARS_DEBUG_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| default_debug_dir());
        if let Err(err) = fs::create_dir_all(&dir) {
            eprintln!(
                "[ears-server] EARS_DEBUG_ENGINE=1 but failed to create {}: {}",
                dir.display(),
                err
            );
            return None;
        }

        let path = dir.join("ws-sessions.log");
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => {
                eprintln!("[ears-server] websocket debug log: {}", path.display());
                Some(Self {
                    file,
                    session_id,
                    last_log: Instant::now(),
                    audio_msgs: 0,
                    audio_samples: 0,
                    audio_sum_squares: 0.0,
                    send_audio_ok: 0,
                    send_audio_err: 0,
                    text_msgs: 0,
                    close_msgs: 0,
                    last_audio: None,
                })
            }
            Err(err) => {
                eprintln!(
                    "[ears-server] EARS_DEBUG_ENGINE=1 but failed to open {}: {}",
                    path.display(),
                    err
                );
                None
            }
        }
    }

    fn observe(&mut self, engine: EngineKind, msg: &WsMessageDebug, ok: bool) {
        if msg.is_audio {
            self.audio_msgs += 1;
            self.audio_samples += msg.audio_samples;
            self.audio_sum_squares += msg.audio_sum_squares;
            self.last_audio = Some(Instant::now());
            if ok {
                self.send_audio_ok += 1;
            } else {
                self.send_audio_err += 1;
            }
        }
        if msg.is_text {
            self.text_msgs += 1;
        }
        if msg.is_close {
            self.close_msgs += 1;
        }
        self.maybe_log(engine);
    }

    fn maybe_log(&mut self, engine: EngineKind) {
        if self.last_log.elapsed() < Duration::from_secs(1) {
            return;
        }
        let rms = if self.audio_samples == 0 {
            0.0
        } else {
            (self.audio_sum_squares / self.audio_samples as f64).sqrt()
        };
        let last_audio_ms = self
            .last_audio
            .map(|last| last.elapsed().as_millis() as u64)
            .unwrap_or(u64::MAX);
        let line = format!(
            "{{\"ts_ms\":{},\"kind\":\"ws\",\"session\":{},\"engine\":\"{}\",\"audio_msgs\":{},\"audio_samples\":{},\"rms\":{:.6},\"send_audio_ok\":{},\"send_audio_err\":{},\"text_msgs\":{},\"close_msgs\":{},\"last_audio_ms\":{}}}",
            unix_ms(),
            self.session_id,
            engine.as_str(),
            self.audio_msgs,
            self.audio_samples,
            rms,
            self.send_audio_ok,
            self.send_audio_err,
            self.text_msgs,
            self.close_msgs,
            last_audio_ms,
        );
        eprintln!("[ws-debug] {line}");
        let _ = writeln!(self.file, "{line}");
        let _ = self.file.flush();

        self.last_log = Instant::now();
        self.audio_msgs = 0;
        self.audio_samples = 0;
        self.audio_sum_squares = 0.0;
        self.send_audio_ok = 0;
        self.send_audio_err = 0;
        self.text_msgs = 0;
        self.close_msgs = 0;
    }
}

fn default_debug_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".local")
        .join("state")
        .join("ears")
        .join("debug")
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct ServerOptions {
    pub bind_addr: String,
    pub cpu: bool,
    pub transcription: TranscriptionOptions,
    pub max_parallel_sessions: usize,
    pub enable_listener_mode: bool,
    pub listener_tokens: Vec<String>,
    pub default_engine: EngineKind,
    #[cfg(feature = "tinyasr")]
    pub tinyasr: crate::config::TinyAsrConfig,
    #[cfg(feature = "moonshine")]
    pub moonshine_model_dir: Option<PathBuf>,
    #[cfg(feature = "moonshine")]
    pub moonshine_adaptive_gain: bool,
    #[cfg(feature = "parakeet-rs")]
    pub parakeet_rs_model_dir: Option<PathBuf>,
    #[cfg(feature = "parakeet-rs")]
    pub parakeet_rs_lang: Option<String>,
    /// ONNX Runtime intra-op threads for the shared parakeet-rs sessions;
    /// 0 keeps the engine default (4). See trx-vfq5.9.
    #[cfg(feature = "parakeet-rs")]
    pub parakeet_rs_threads: usize,
    /// Loaded when it is the default engine or a model directory is set.
    #[cfg(feature = "parakeet-tdt")]
    pub parakeet_tdt: ParakeetTdtEngineConfig,
    #[cfg(feature = "transcribe-cpp")]
    pub transcribe_cpp_model: Option<PathBuf>,
    #[cfg(feature = "transcribe-cpp")]
    pub transcribe_cpp_lang: Option<String>,
}

#[cfg(feature = "tinyasr")]
fn tinyasr_config(
    cfg: &crate::config::TinyAsrConfig,
    _cpu: bool,
) -> Result<tinyasr::TinyAsrEngineConfig> {
    anyhow::ensure!(
        !cfg.model_dir
            .as_deref()
            .is_some_and(|p| p.trim().is_empty()),
        "TinyASR model directory must not be empty"
    );
    let finalizer = match cfg.cohere_model.as_deref() {
        None => None,
        #[cfg(feature = "transcribe-cpp")]
        Some(spec) => Some(tinyasr_cohere::load(spec, _cpu)?),
        #[cfg(not(feature = "transcribe-cpp"))]
        Some(_) => {
            anyhow::bail!("TinyASR Cohere finals require a build with --features transcribe-cpp")
        }
    };
    Ok(tinyasr::TinyAsrEngineConfig {
        model_dir: cfg
            .model_dir
            .as_deref()
            .map(crate::replacement::expand_tilde),
        language: cfg.language.clone().unwrap_or_else(|| "auto".into()),
        finalizer,
    })
}

pub async fn run(options: ServerOptions) -> Result<()> {
    let _pid_guard = create_pid_guard()?;
    let config = AppConfig::load()?;
    // Management has its own opt-in HTTPS identity and authority. Start it before
    // model loading so pairing/status does not require a microphone or warm model.
    let management_config = config.server.management.clone().from_env()?;
    let mut management =
        crate::management::start(&management_config, &crate::management::state_dir()).await?;

    let batch_size = options.max_parallel_sessions.max(1);
    #[allow(unused_mut)] // engine-less client builds register nothing
    let mut engine_manager = EngineManager::new();

    #[cfg(feature = "tinyasr")]
    if options.default_engine == EngineKind::TinyAsr || options.tinyasr.is_configured() {
        let config = tinyasr_config(&options.tinyasr, options.cpu)?;
        engine_manager.register(Arc::new(tinyasr::TinyAsrEngine::new(config, batch_size)?));
    }

    #[cfg(feature = "moonshine")]
    if options.default_engine == EngineKind::Moonshine || options.moonshine_model_dir.is_some() {
        let engine = moonshine::MoonshineEngine::load(MoonshineEngineConfig {
            model_dir: options.moonshine_model_dir.clone(),
            adaptive_gain: options.moonshine_adaptive_gain,
        })?;
        engine_manager.register(Arc::new(engine));
    }

    #[cfg(feature = "parakeet-rs")]
    {
        // As the default engine it works without configuration: the public
        // multilingual model is cached on first start.
        let model_dir = options.parakeet_rs_model_dir.clone().or_else(|| {
            (options.default_engine == EngineKind::ParakeetRs).then(parakeet_rs::default_model_dir)
        });
        if let Some(model_dir) = model_dir {
            let cfg = ParakeetRsEngineConfig {
                model_dir,
                lang: options.parakeet_rs_lang.clone(),
                cpu: options.cpu,
                threads: options.parakeet_rs_threads,
            };
            match ParakeetRsEngine::load(cfg, options.transcription.clone(), batch_size) {
                Ok(engine) => engine_manager.register(Arc::new(engine)),
                Err(err) => {
                    eprintln!("[ears-server] failed to initialize parakeet-rs engine: {err:#}");
                }
            }
        } else if options.default_engine == EngineKind::ParakeetRs {
            eprintln!(
                "[ears-server] parakeet-rs needs a model: pass --parakeet-rs-model <dir> or set [parakeet_rs].model_dir"
            );
        }
    }

    // As the default engine, the pinned public export is cached on first start.
    #[cfg(feature = "parakeet-tdt")]
    if options.default_engine == EngineKind::ParakeetTdt || options.parakeet_tdt.model_dir.is_some()
    {
        let cfg = ParakeetTdtEngineConfig {
            cpu: options.cpu,
            ..options.parakeet_tdt.clone()
        };
        match parakeet_tdt::ParakeetTdtEngine::load(cfg, batch_size) {
            Ok(engine) => engine_manager.register(Arc::new(engine)),
            Err(err) => {
                eprintln!("[ears-server] failed to initialize parakeet-tdt engine: {err:#}")
            }
        }
    }

    #[cfg(feature = "parakeet-ultra")]
    if !config.parakeet_ultra.command.is_empty() {
        let ultra = config.parakeet_ultra.clone();
        match parakeet_ultra::ParakeetUltraEngine::load(parakeet_ultra::ParakeetUltraConfig {
            command: ultra.command,
            language: ultra.language,
            timeout_ms: ultra.timeout_ms,
            max_utterance_secs: ultra.max_utterance_secs,
            temp_dir: ultra.temp_dir,
        }) {
            Ok(engine) => engine_manager.register(Arc::new(engine)),
            Err(err) => eprintln!("[ears-server] failed to initialize parakeet-ultra: {err:#}"),
        }
    }

    #[cfg(all(unix, feature = "cohere-redux"))]
    if options.default_engine == EngineKind::CohereRedux || !config.cohere_redux.command.is_empty()
    {
        match cohere_redux::ReduxEngine::load(&config.cohere_redux.command) {
            Ok(engine) => engine_manager.register(Arc::new(engine)),
            Err(err) if options.default_engine == EngineKind::CohereRedux => return Err(err),
            Err(err) => eprintln!("[ears-server] failed to initialize cohere-redux: {err:#}"),
        }
    }

    // A server has to select this engine explicitly. Environment variables
    // alone must never start a Python worker or replace the default.
    #[cfg(all(unix, feature = "earlybird"))]
    if options.default_engine == EngineKind::Earlybird {
        engine_manager.register(Arc::new(earlybird::EarlybirdEngine::load()?));
    }

    // Voxtral Realtime runs in the ears-voxtral sidecar (spawned or reached
    // at a configured endpoint); never a silent download (docs/voxtral.md).
    #[cfg(feature = "voxtral")]
    if options.default_engine == EngineKind::Voxtral
        || !config.voxtral.command.is_empty()
        || config.voxtral.endpoint.is_some()
    {
        let vx = config.voxtral.clone();
        let cfg = voxtral::VoxtralEngineConfig {
            endpoint: vx.endpoint,
            command: vx.command,
            args: vx.args,
            token: vx
                .token_env
                .as_deref()
                .and_then(|name| std::env::var(name).ok()),
            startup_timeout: Duration::from_secs(vx.startup_timeout_s),
            finish_timeout: Duration::from_secs_f64(vx.finish_timeout_s),
        };
        match voxtral::VoxtralEngine::load(cfg, batch_size) {
            Ok(engine) => engine_manager.register(Arc::new(engine)),
            Err(err) => eprintln!("[ears-server] failed to initialize voxtral: {err:#}"),
        }
    }

    #[cfg(feature = "transcribe-cpp")]
    {
        if let Some(model_path) = options.transcribe_cpp_model.clone() {
            let cfg = TranscribeCppEngineConfig {
                model_path,
                lang: options.transcribe_cpp_lang.clone(),
            };
            match TranscribeCppEngine::load(cfg) {
                Ok(engine) => engine_manager.register(Arc::new(engine)),
                Err(err) => {
                    eprintln!("[ears-server] failed to initialize transcribe-cpp engine: {err:#}");
                }
            }
        }
    }

    // Never fall back to another engine silently: a German deployment that
    // quietly serves an English model is worse than a startup error.
    if !engine_manager.has(options.default_engine) {
        return Err(anyhow!(
            "default engine {} is not available; see the error above, or pass its model \
             (e.g. --parakeet-rs-model / [parakeet_rs].model_dir) or choose another --engine",
            options.default_engine.as_str()
        ));
    }
    let default_engine = options.default_engine;

    let listener = TcpListener::bind(&options.bind_addr).await?;

    let stream_registry = if options.enable_listener_mode {
        Some(listener::StreamRegistry::new())
    } else {
        None
    };

    let token_validator = if options.enable_listener_mode {
        Some(listener::TokenValidator::new(
            options.listener_tokens.clone(),
        ))
    } else {
        None
    };

    eprintln!(
        "Server listening on {} (max {} concurrent sessions)",
        options.bind_addr, batch_size
    );
    eprintln!(
        "[ears-server] engines available: {}",
        engine_manager
            .available()
            .iter()
            .map(|e| e.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    if options.enable_listener_mode {
        eprintln!(
            "[ears-server] Listener mode enabled with {} authorized token(s)",
            options.listener_tokens.len()
        );
    }

    let transcription_opts = options.transcription.clone();
    if let Some(control) = &management {
        control.update_backend(crate::management::BackendStatus {
            loaded_engines: engine_manager
                .available()
                .iter()
                .map(|engine| engine.as_str().to_owned())
                .collect(),
            default_engine: Some(default_engine.as_str().to_owned()),
        })?;
    }

    loop {
        let (stream, addr) = tokio::select! {
            accepted = listener.accept() => accepted?,
            result = crate::management::wait(&mut management) => { result?; return Ok(()); },
        };
        eprintln!("[ears-server] new connection from {}", addr);
        let engine_clone = engine_manager.clone();
        let registry_clone = stream_registry.clone();
        let validator_clone = token_validator.clone();
        let default_engine = default_engine;
        let transcription_clone = transcription_opts.clone();
        tokio::spawn(async move {
            eprintln!("[ears-server] handling connection from {}", addr);
            if let Err(err) = handle_connection(
                stream,
                engine_clone,
                registry_clone,
                validator_clone,
                default_engine,
                transcription_clone,
            )
            .await
            {
                eprintln!("[ears-server] connection {} error: {}", addr, err);
            }
            eprintln!("[ears-server] connection from {} closed", addr);
        });
    }
}

async fn handle_connection(
    stream: tokio::net::TcpStream,
    engine_manager: EngineManager,
    registry: Option<listener::StreamRegistry>,
    validator: Option<listener::TokenValidator>,
    default_engine: EngineKind,
    transcription: TranscriptionOptions,
) -> Result<()> {
    run_connection(
        stream,
        engine_manager,
        registry,
        validator,
        default_engine,
        transcription,
        SESSION_FINISH_TIMEOUT,
    )
    .await
}

async fn run_connection(
    stream: tokio::net::TcpStream,
    engine_manager: EngineManager,
    registry: Option<listener::StreamRegistry>,
    validator: Option<listener::TokenValidator>,
    default_engine: EngineKind,
    transcription: TranscriptionOptions,
    finish_timeout: Duration,
) -> Result<()> {
    let _ = stream.set_nodelay(true);

    let ws_stream = accept_async(stream).await?;
    let (mut ws_writer, mut ws_reader) = ws_stream.split();

    let (msg_tx, mut msg_rx) = mpsc::unbounded_channel::<Message>();

    let first_msg = match ws_reader.next().await {
        Some(Ok(Message::Text(text))) => {
            if let Ok(cmd) = serde_json::from_str::<listener::ListenerCommand>(&text) {
                return handle_listener_connection(
                    ws_writer, ws_reader, msg_tx, msg_rx, cmd, registry, validator,
                )
                .await;
            } else {
                Some(Message::Text(text))
            }
        }
        Some(Ok(msg)) => Some(msg),
        Some(Err(e)) => return Err(e.into()),
        None => return Ok(()),
    };

    use std::sync::atomic::{AtomicU64, Ordering};
    static SESSION_ID_COUNTER: AtomicU64 = AtomicU64::new(1);
    let session_id = SESSION_ID_COUNTER.fetch_add(1, Ordering::SeqCst);

    let sink = if let Some(ref reg) = registry {
        reg.register_stream(session_id)?;
        SessionSink::with_broadcast(msg_tx.clone(), session_id, reg.clone())
    } else {
        SessionSink::new(msg_tx.clone())
    };

    let mut current_engine = default_engine;
    let session = allocate_session(&engine_manager, current_engine, &sink, &msg_tx, true);
    if session.is_none() {
        if let Some(ref reg) = registry {
            reg.unregister_stream(session_id);
        }
        // Allocation errors were queued before the writer exists.
        while let Ok(msg) = msg_rx.try_recv() {
            let _ = tokio::time::timeout(finish_timeout, ws_writer.send(msg)).await;
        }
        let _ = tokio::time::timeout(finish_timeout, ws_writer.close()).await;
        return Ok(());
    }
    eprintln!(
        "[ears-server] session {} allocated with engine {:?}",
        session_id, current_engine
    );

    let mut writer = tokio::spawn(async move {
        while let Some(msg) = msg_rx.recv().await {
            let closing = matches!(msg, Message::Close(_));
            if ws_writer.send(msg).await.is_err() || closing {
                break;
            }
        }
    });

    let engine_for_reader = engine_manager.clone();
    let registry_clone = registry.clone();
    let mut sink_for_reader = sink.clone();
    let mut session_opt = session;
    let transcription_options = transcription.clone();

    // Fired (or dropped) when the reader stops taking commands; from then on
    // only finalization and its deadline remain.
    let (finalizing_tx, mut finalizing_rx) = tokio::sync::oneshot::channel::<()>();
    let reader = tokio::spawn(async move {
        let finalizing = async {
            let mut ws_debug = WsDebugLog::from_env(session_id);
            let mut codec = SessionCodec::Pcm;
            // Re-applied to the new session after an engine switch or restart.
            let mut requested_language: Option<String> = None;
            // Single engine-agnostic speech-boundary detector for this connection.
            let mut boundary_vad = vad::BoundaryVad::new(
                transcription_options.boundary_vad,
                24_000,
                transcription_options.boundary_vad_hangover_ms,
            );
            if let Some(msg) = first_msg {
                let msg_debug = WsMessageDebug::from_message(&msg);
                let result = handle_client_message(
                    msg,
                    &mut session_opt,
                    &mut sink_for_reader,
                    &engine_for_reader,
                    &msg_tx,
                    &mut current_engine,
                    &transcription_options,
                    &mut codec,
                    &mut boundary_vad,
                    &mut requested_language,
                );
                if let Some(debug) = ws_debug.as_mut() {
                    debug.observe(current_engine, &msg_debug, result.is_ok());
                }
                match result {
                    Ok(ClientAction::Continue) => {}
                    Ok(ClientAction::Draining) => return true,
                    Ok(ClientAction::Disconnected | ClientAction::Overloaded) => {
                        sink_for_reader.cancel_all();
                        return false;
                    }
                    Err(err) => {
                        eprintln!("[ears-server] failed to process initial message: {err}");
                        if let Some(sess) = session_opt.take() {
                            sess.request_stop();
                        }
                        return true;
                    }
                }
            }

            loop {
                match tokio::time::timeout(Duration::from_secs(1), ws_reader.next()).await {
                    Ok(Some(Ok(message))) => {
                        let msg_debug = WsMessageDebug::from_message(&message);
                        let result = handle_client_message(
                            message,
                            &mut session_opt,
                            &mut sink_for_reader,
                            &engine_for_reader,
                            &msg_tx,
                            &mut current_engine,
                            &transcription_options,
                            &mut codec,
                            &mut boundary_vad,
                            &mut requested_language,
                        );
                        if let Some(debug) = ws_debug.as_mut() {
                            debug.observe(current_engine, &msg_debug, result.is_ok());
                        }
                        match result {
                            Ok(ClientAction::Continue) => {}
                            Ok(ClientAction::Draining) => return true,
                            Ok(ClientAction::Disconnected | ClientAction::Overloaded) => break,
                            Err(err) => {
                                // Protocol errors and `stop` still finalize for
                                // a connected client (legacy stop semantics).
                                eprintln!("[ears-server] reader error: {err}");
                                if let Some(sess) = session_opt.take() {
                                    sess.request_stop();
                                }
                                return true;
                            }
                        }
                    }
                    Ok(Some(Err(e))) => {
                        eprintln!("[ears-server] WebSocket error: {e}");
                        break;
                    }
                    Ok(None) => break,
                    Err(_) => {
                        sink_for_reader.tick();
                        if let Some(debug) = ws_debug.as_mut() {
                            debug.maybe_log(current_engine);
                        }
                    }
                }
            }
            // The client left (close frame, end of stream or read error) or its
            // audio was refused: no Final can be delivered or would be honest, so
            // engines discard queued audio and release their session permit
            // instead of decoding it (trx-tf91.2). Dropping the session
            // disconnects its queue and wakes an idle worker.
            sink_for_reader.cancel_all();
            drop(session_opt.take());
            false
        }
        .await;
        drop(session_opt);
        if finalizing {
            let _ = finalizing_tx.send(());
            // The engine is finalizing (drain or stop). Frames after that
            // barrier are discarded, but a client that leaves meanwhile still
            // cancels the work instead of leaving it to the deadline.
            loop {
                match ws_reader.next().await {
                    Some(Ok(Message::Close(_)) | Err(_)) | None => {
                        sink_for_reader.cancel_all();
                        break;
                    }
                    Some(Ok(_)) => {}
                }
            }
        }
    });

    // An engine Close must release an idle reader. After reader exit, bound
    // finalization and writes; expiry is never evidence of a successful drain.
    tokio::select! {
        _ = &mut writer => {}
        _ = &mut finalizing_rx => {
            if tokio::time::timeout(finish_timeout, &mut writer).await.is_err() {
                eprintln!("[ears-server] session {session_id} finalization timed out; no ACK synthesized");
                writer.abort();
                let _ = writer.await;
            }
        }
    }
    reader.abort();
    let _ = reader.await;

    // Nothing can be delivered any more; retired or late sessions stop too.
    sink.cancel_all();
    if let Some(ref reg) = registry_clone {
        reg.unregister_stream(session_id);
    }

    Ok(())
}

async fn handle_listener_connection(
    mut ws_writer: futures::stream::SplitSink<
        tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
        Message,
    >,
    mut ws_reader: futures::stream::SplitStream<
        tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    >,
    msg_tx: mpsc::UnboundedSender<Message>,
    mut msg_rx: mpsc::UnboundedReceiver<Message>,
    first_cmd: listener::ListenerCommand,
    registry: Option<listener::StreamRegistry>,
    validator: Option<listener::TokenValidator>,
) -> Result<()> {
    use futures::{SinkExt, StreamExt};

    let registry = registry.ok_or_else(|| anyhow!("Listener mode not enabled"))?;
    let validator = validator.ok_or_else(|| anyhow!("Listener mode not configured"))?;

    eprintln!("[ears-server] handling listener connection");

    let mut authenticated = false;
    let mut _subscribed_stream: Option<u64> = None;

    // Process first command
    let response = match first_cmd {
        listener::ListenerCommand::Authenticate { token } => {
            if validator.validate(&token) {
                authenticated = true;
                eprintln!("[ears-server] listener authenticated (auth={authenticated})");
                Some(Message::text(
                    json!({
                        "type": "authenticated",
                        "success": true
                    })
                    .to_string(),
                ))
            } else {
                eprintln!("[ears-server] listener authentication failed");
                Some(Message::text(
                    json!({
                        "type": "error",
                        "message": "invalid token"
                    })
                    .to_string(),
                ))
            }
        }
        listener::ListenerCommand::ListStreams => {
            if !authenticated {
                Some(Message::text(
                    json!({
                        "type": "error",
                        "message": "not authenticated"
                    })
                    .to_string(),
                ))
            } else {
                let streams = registry.list_active_streams();
                Some(Message::text(
                    json!({
                        "type": "streams",
                        "stream_ids": streams
                    })
                    .to_string(),
                ))
            }
        }
        listener::ListenerCommand::Subscribe { stream_id } => {
            if !authenticated {
                Some(Message::text(
                    json!({
                        "type": "error",
                        "message": "not authenticated"
                    })
                    .to_string(),
                ))
            } else {
                match registry.add_listener(stream_id, msg_tx.clone()) {
                    Ok(_) => {
                        _subscribed_stream = Some(stream_id);
                        eprintln!("[ears-server] listener subscribed to stream {}", stream_id);
                        Some(Message::text(
                            json!({
                                "type": "subscribed",
                                "stream_id": stream_id
                            })
                            .to_string(),
                        ))
                    }
                    Err(e) => Some(Message::text(
                        json!({
                            "type": "error",
                            "message": format!("subscription failed: {}", e)
                        })
                        .to_string(),
                    )),
                }
            }
        }
    };

    if let Some(response) = response {
        ws_writer.send(response).await?;
    }

    let writer = tokio::spawn(async move {
        while let Some(msg) = msg_rx.recv().await {
            let closing = matches!(msg, Message::Close(_));
            if ws_writer.send(msg).await.is_err() || closing {
                break;
            }
        }
    });

    let registry_clone = registry.clone();
    let validator_clone = validator.clone();
    let msg_tx_clone = msg_tx.clone();

    let reader = tokio::spawn(async move {
        let mut auth = false;
        let mut _sub: Option<u64> = None;

        while let Some(msg) = ws_reader.next().await {
            match msg {
                Ok(Message::Text(text)) => {
                    if let Ok(cmd) = serde_json::from_str::<listener::ListenerCommand>(&text) {
                        let response = match cmd {
                            listener::ListenerCommand::Authenticate { token } => {
                                if validator_clone.validate(&token) {
                                    auth = true;
                                    eprintln!("[ears-server] listener authenticated");
                                    Some(Message::text(
                                        json!({
                                            "type": "authenticated",
                                            "success": true
                                        })
                                        .to_string(),
                                    ))
                                } else {
                                    eprintln!("[ears-server] listener authentication failed");
                                    Some(Message::text(
                                        json!({
                                            "type": "error",
                                            "message": "invalid token"
                                        })
                                        .to_string(),
                                    ))
                                }
                            }
                            listener::ListenerCommand::ListStreams => {
                                if !auth {
                                    Some(Message::text(
                                        json!({
                                            "type": "error",
                                            "message": "not authenticated"
                                        })
                                        .to_string(),
                                    ))
                                } else {
                                    let streams = registry_clone.list_active_streams();
                                    Some(Message::text(
                                        json!({
                                            "type": "streams",
                                            "stream_ids": streams
                                        })
                                        .to_string(),
                                    ))
                                }
                            }
                            listener::ListenerCommand::Subscribe { stream_id } => {
                                if !auth {
                                    Some(Message::text(
                                        json!({
                                            "type": "error",
                                            "message": "not authenticated"
                                        })
                                        .to_string(),
                                    ))
                                } else {
                                    match registry_clone
                                        .add_listener(stream_id, msg_tx_clone.clone())
                                    {
                                        Ok(_) => {
                                            _sub = Some(stream_id);
                                            eprintln!(
                                                "[ears-server] listener subscribed to stream {}",
                                                stream_id
                                            );
                                            Some(Message::text(
                                                json!({
                                                    "type": "subscribed",
                                                    "stream_id": stream_id
                                                })
                                                .to_string(),
                                            ))
                                        }
                                        Err(e) => Some(Message::text(
                                            json!({
                                                "type": "error",
                                                "message": format!("subscription failed: {}", e)
                                            })
                                            .to_string(),
                                        )),
                                    }
                                }
                            }
                        };

                        if let Some(resp) = response {
                            let _ = msg_tx_clone.send(resp);
                        }
                    }
                }
                Ok(Message::Close(_)) => break,
                Err(_) => break,
                _ => {}
            }
        }
    });

    let _ = tokio::join!(writer, reader);

    eprintln!("[ears-server] listener connection closed");
    Ok(())
}

/// Includes engine finalization and writes. Expiry closes without claiming success.
const SESSION_FINISH_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, PartialEq, Eq)]
enum ClientAction {
    Continue,
    Draining,
    /// The client sent a close frame; its sessions are cancelled.
    Disconnected,
    /// The engine refused audio (bounded queue full); the stream is cancelled.
    Overloaded,
}

fn handle_client_message(
    msg: Message,
    session: &mut Option<Box<dyn EngineSession>>,
    sink: &mut SessionSink,
    engine_manager: &EngineManager,
    msg_tx: &mpsc::UnboundedSender<Message>,
    current_engine: &mut EngineKind,
    transcription: &TranscriptionOptions,
    codec: &mut SessionCodec,
    boundary_vad: &mut vad::BoundaryVad,
    requested_language: &mut Option<String>,
) -> Result<ClientAction> {
    match msg {
        Message::Binary(data) => {
            if data.is_empty() {
                return Ok(ClientAction::Continue);
            }
            let mut chunk = match codec {
                SessionCodec::Pcm => {
                    if data.len() % 4 != 0 {
                        send_error(
                            msg_tx,
                            "invalid PCM sample framing; stream cannot be finalized safely",
                        );
                        return Err(anyhow!("incomplete PCM sample"));
                    }
                    decode_audio_chunk(&data)
                }
                SessionCodec::Opus(decoder) => match decoder.decode(&data) {
                    Ok(Some(pcm)) => pcm.to_vec(),
                    Ok(None) => return Ok(ClientAction::Continue),
                    Err(err) => {
                        send_error(
                            msg_tx,
                            "Opus decode failed; stream cannot be finalized safely",
                        );
                        return Err(anyhow!("Opus decode failed: {err}"));
                    }
                },
            };
            if chunk.is_empty() {
                return Ok(ClientAction::Continue);
            }
            if !chunk.iter().all(|sample| sample.is_finite()) {
                send_error(
                    msg_tx,
                    "nonfinite audio sample; stream cannot be finalized safely",
                );
                return Err(anyhow!("nonfinite audio sample"));
            }
            if session.is_none() {
                *session = allocate_session(engine_manager, *current_engine, sink, msg_tx, false);
                if session.is_none() {
                    eprintln!("[ears-server] failed to allocate session when receiving audio");
                    return Ok(ClientAction::Continue);
                } else {
                    eprintln!(
                        "[ears-server] allocated session on engine {:?} for audio",
                        current_engine
                    );
                }
            }
            if let Some(sess) = session.as_mut() {
                // Both the boundary detector and decoder need the same PCM.
                sess.prepare_audio(&mut chunk);
                let speech_boundary = boundary_vad.observe(&chunk);
                if let Err(err) = sess.send_audio(chunk) {
                    // Accepted audio was lost, so no honest Final exists. Tell
                    // the client and cancel instead of decoding a backlog
                    // (trx-tf91.2).
                    eprintln!("[ears-server] engine did not accept audio: {err:#}");
                    send_error(
                        msg_tx,
                        "engine overloaded; audio was dropped and the stream cannot be finalized",
                    );
                    return Ok(ClientAction::Overloaded);
                }
                if let Some(active) = speech_boundary {
                    let engine_will_emit = sess.send_speech_boundary(active)?;
                    if !engine_will_emit {
                        sink.handle_message(WebSocketMessage::Speech {
                            active,
                            timestamp: current_timestamp(),
                        });
                    }
                }
            }
        }
        Message::Text(text) => {
            if should_stop(&text) {
                if let Some(sess) = session.take() {
                    sess.request_stop();
                }
                return Err(anyhow!("stop requested"));
            }

            if let Ok(cmd) = serde_json::from_str::<crate::WebSocketCommand>(&text) {
                match cmd {
                    crate::WebSocketCommand::Drain { request_id } => {
                        if request_id == 0 {
                            send_error(msg_tx, "drain request_id must be nonzero");
                        } else if let Some(sess) = session.as_ref() {
                            if !sess.supports_ordered_drain() {
                                send_error(msg_tx, "ordered drain is not supported by this engine");
                            } else {
                                sess.request_drain(request_id).map_err(|err| {
                                    send_error(msg_tx, "failed to queue ordered drain");
                                    err
                                })?;
                                // Stop reading immediately. Do not enqueue ordinary Stop:
                                // only the queued barrier may ACK. Handle disconnection
                                // follows, rather than overtakes, the accepted Drain.
                                session.take();
                                return Ok(ClientAction::Draining);
                            }
                        } else {
                            send_error(msg_tx, "no active engine session to drain");
                        }
                    }
                    crate::WebSocketCommand::EndUtterance => {
                        // Close the turn the ingress detector opened; never a
                        // second boundary for one turn, and none without speech.
                        if boundary_vad.force_close() {
                            if let Some(sess) = session.as_ref() {
                                if !sess.send_speech_boundary(false)? {
                                    sink.handle_message(WebSocketMessage::Speech {
                                        active: false,
                                        timestamp: current_timestamp(),
                                    });
                                }
                            }
                        }
                    }
                    crate::WebSocketCommand::SetLanguage { lang } => {
                        *requested_language = Some(lang.clone());
                        if let Some(sess) = session.as_mut() {
                            if sess.supports_language() {
                                if let Err(err) = sess.set_language(lang.clone()) {
                                    eprintln!("[ears-server] language request rejected: {err}");
                                    send_error(msg_tx, &err.to_string());
                                }
                            } else {
                                send_status(
                                    sink,
                                    transcription,
                                    *current_engine,
                                    engine_manager.offers(),
                                );
                            }
                        }
                    }
                    crate::WebSocketCommand::Restart => {
                        if let Some(new_session) =
                            allocate_session(engine_manager, *current_engine, sink, msg_tx, true)
                        {
                            // The old session finalizes first; its output
                            // precedes the new announcement (trx-pyjn).
                            if let Some(old) = session.take() {
                                old.request_stop();
                            }
                            reapply_language(new_session.as_ref(), requested_language);
                            *session = Some(new_session);
                        }
                    }
                    crate::WebSocketCommand::SetEngine { engine } => {
                        eprintln!(
                            "[ears-server] SetEngine requested: {engine}, current: {:?}",
                            *current_engine
                        );
                        if let Some(kind) = EngineKind::from_str(&engine) {
                            if !engine_manager.has(kind) {
                                eprintln!("[ears-server] SetEngine: engine {engine} not available");
                                send_error(msg_tx, "engine not available");
                            } else if kind != *current_engine {
                                eprintln!("[ears-server] SetEngine: switching to {kind:?}...");
                                match allocate_session(engine_manager, kind, sink, msg_tx, true) {
                                    Some(new_session) => {
                                        // The old session keeps its own sink: its
                                        // Final precedes the new enginechanged and
                                        // its close no longer closes the socket
                                        // (trx-pyjn).
                                        if let Some(old) = session.take() {
                                            old.request_stop();
                                        }
                                        reapply_language(new_session.as_ref(), requested_language);
                                        *session = Some(new_session);
                                        *current_engine = kind;
                                        eprintln!(
                                            "[ears-server] SetEngine: successfully switched to {kind:?}"
                                        );
                                    }
                                    None => {
                                        eprintln!(
                                            "[ears-server] SetEngine: no session for {kind:?}; keeping {:?}",
                                            *current_engine
                                        );
                                    }
                                }
                            } else {
                                send_engine_changed(sink, kind);
                                send_capabilities(sink, session.as_deref(), engine_manager);
                            }
                        } else {
                            send_error(msg_tx, "unknown engine");
                        }
                    }
                    crate::WebSocketCommand::GetStatus => {
                        send_status(
                            sink,
                            transcription,
                            *current_engine,
                            engine_manager.offers(),
                        );
                    }
                    crate::WebSocketCommand::SetVadTimeout { .. } => {
                        // Not adjustable per-session for now; ignore gracefully.
                    }
                    crate::WebSocketCommand::SetCodec { codec: name } => {
                        match name.to_ascii_lowercase().as_str() {
                            "opus" => match kaudio::ogg_opus::Decoder::new(24_000, 1) {
                                Ok(decoder) => {
                                    *codec = SessionCodec::Opus(Box::new(decoder));
                                    eprintln!("[ears-server] session codec set to opus");
                                }
                                Err(err) => {
                                    eprintln!("[ears-server] opus decoder init failed: {err}");
                                    send_error(msg_tx, "failed to initialize opus decoder");
                                }
                            },
                            "pcm" => *codec = SessionCodec::Pcm,
                            other => {
                                eprintln!("[ears-server] unknown codec requested: {other}");
                                send_error(msg_tx, "unknown codec (supported: pcm, opus)");
                            }
                        }
                    }
                    crate::WebSocketCommand::SetBoundaryVad { enabled } => {
                        boundary_vad.set_enabled(enabled);
                        eprintln!("[ears-server] boundary VAD set to {enabled} for session");
                    }
                    crate::WebSocketCommand::Pause | crate::WebSocketCommand::Resume => {}
                }
                return Ok(ClientAction::Continue);
            }
            if serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .is_some_and(|value| value["type"] == "drain")
            {
                send_error(msg_tx, "invalid drain request_id (expected a nonzero u64)");
            }
        }
        Message::Close(_) => return Ok(ClientAction::Disconnected),
        _ => {}
    }

    Ok(ClientAction::Continue)
}

/// Allocate a session with its own sink on this connection. When `announce`
/// is set, `enginechanged` + `capabilities` go out in the session's output
/// order, i.e. after any retiring session's final output.
fn allocate_session(
    manager: &EngineManager,
    engine: EngineKind,
    connection: &SessionSink,
    msg_tx: &mpsc::UnboundedSender<Message>,
    announce: bool,
) -> Option<Box<dyn EngineSession>> {
    let mut session_sink = connection.session_sink();
    match manager.allocate(engine, session_sink.clone()) {
        Ok(Some(session)) => {
            session_sink.activate();
            if announce {
                send_engine_changed(&mut session_sink, engine);
                send_capabilities(&mut session_sink, Some(session.as_ref()), manager);
            }
            Some(session)
        }
        Ok(None) => {
            send_error(msg_tx, "server busy - maximum concurrent sessions reached");
            None
        }
        Err(err) => {
            eprintln!("[ears-server] failed to allocate session: {err}");
            send_error(msg_tx, "internal server error");
            None
        }
    }
}

/// Carry the connection's requested language over to a new session.
fn reapply_language(session: &dyn EngineSession, requested: &Option<String>) {
    let Some(lang) = requested else { return };
    if session.supports_language() && session.languages().iter().any(|code| code == lang) {
        if let Err(err) = session.set_language(lang.clone()) {
            eprintln!("[ears-server] could not re-apply language {lang} after switch: {err}");
        }
    }
}

pub(crate) fn current_timestamp() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn send_capabilities(
    sink: &mut SessionSink,
    session: Option<&dyn EngineSession>,
    manager: &EngineManager,
) {
    let mut features = Vec::new();
    if session.is_some_and(EngineSession::supports_ordered_drain) {
        features.push(crate::DICTATION_DRAIN_CAPABILITY.to_string());
    }
    if session.is_some() {
        features.push(crate::UTTERANCE_END_CAPABILITY.to_string());
    }
    let offered = session.filter(|session| session.supports_language());
    sink.handle_message(WebSocketMessage::Capabilities {
        features,
        languages: offered.map(EngineSession::languages).unwrap_or_default(),
        language: offered.and_then(EngineSession::initial_language),
        engines: manager.offers(),
    });
}

fn send_status(
    sink: &mut SessionSink,
    transcription: &TranscriptionOptions,
    engine: EngineKind,
    engines: Vec<crate::EngineOffer>,
) {
    let status = WebSocketMessage::Status {
        paused: false,
        vad: transcription.vad,
        timestamps: transcription.timestamps,
        vad_timeout: transcription.vad_timeout,
        lang: None,
        engine: Some(engine.as_str().to_string()),
        engines,
    };
    sink.handle_message(status);
}

fn send_error(msg_tx: &mpsc::UnboundedSender<Message>, message: &str) {
    let _ = msg_tx.send(Message::text(
        json!({
            "type": "error",
            "message": message
        })
        .to_string(),
    ));
}

/// How long a retired engine session (after `setengine`/`restart`) may keep
/// finalizing before its output is dropped and the new session's output flows.
const HANDOFF_TIMEOUT: Duration = Duration::from_secs(3);

/// Output channel of one WebSocket connection, and the per-session view handed
/// to engines.
///
/// A connection sink (`new`/`with_broadcast`) forwards everything directly and
/// its `close` closes the socket. The server derives one session sink per
/// allocated engine session (`session_sink` + `activate`). Session output is
/// ordered by allocation: a retired session's remaining output (its flushed
/// words and `Final`) is forwarded first, the next session's output is held
/// until then, and only the newest session's `close` closes the socket. A
/// retired session that does not finish within [`HANDOFF_TIMEOUT`] is
/// dropped from the order and reported cancelled (trx-pyjn).
#[derive(Clone)]
pub(crate) struct SessionSink {
    inner: Arc<SessionSinkInner>,
    /// `None` for the connection sink, else this session's allocation number.
    session: Option<u64>,
}

struct SessionSinkInner {
    sender: mpsc::UnboundedSender<Message>,
    session_id: Option<u64>,
    registry: Option<listener::StreamRegistry>,
    /// Set when the client has left; engines stop decoding (trx-tf91.2).
    cancelled: std::sync::atomic::AtomicBool,
    next_session: std::sync::atomic::AtomicU64,
    handoff: std::sync::Mutex<Handoff>,
}

#[derive(Default)]
struct Handoff {
    /// Activated sessions whose output is not complete, in allocation order.
    /// The front one owns the socket output.
    order: std::collections::VecDeque<u64>,
    /// Sessions that called `close` while not yet at the front.
    closed: std::collections::HashSet<u64>,
    /// Output of sessions waiting behind the front one.
    held: std::collections::HashMap<u64, Vec<WebSocketMessage>>,
    /// Sessions dropped from the order by the hand-off deadline.
    expired: std::collections::HashSet<u64>,
    /// When the front session was retired (a newer session exists).
    retiring_since: Option<Instant>,
}

enum Forward {
    Send,
    Hold,
    Drop,
}

impl SessionSink {
    pub(crate) fn new(sender: mpsc::UnboundedSender<Message>) -> Self {
        Self::build(sender, None, None)
    }

    pub(crate) fn with_broadcast(
        sender: mpsc::UnboundedSender<Message>,
        session_id: u64,
        registry: listener::StreamRegistry,
    ) -> Self {
        Self::build(sender, Some(session_id), Some(registry))
    }

    fn build(
        sender: mpsc::UnboundedSender<Message>,
        session_id: Option<u64>,
        registry: Option<listener::StreamRegistry>,
    ) -> Self {
        Self {
            inner: Arc::new(SessionSinkInner {
                sender,
                session_id,
                registry,
                cancelled: Default::default(),
                next_session: std::sync::atomic::AtomicU64::new(1),
                handoff: Default::default(),
            }),
            session: None,
        }
    }

    /// A sink for one engine session on this connection. It takes part in the
    /// output order only after `activate`.
    pub(crate) fn session_sink(&self) -> Self {
        let number = self
            .inner
            .next_session
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            inner: self.inner.clone(),
            session: Some(number),
        }
    }

    /// Make an allocated session the newest; any older active session is
    /// retiring from now on.
    pub(crate) fn activate(&self) {
        let Some(number) = self.session else { return };
        let mut handoff = self.inner.handoff.lock().unwrap();
        if !handoff.order.is_empty() && handoff.retiring_since.is_none() {
            handoff.retiring_since = Some(Instant::now());
        }
        handoff.order.push_back(number);
    }

    /// True once the client has left or this session's output was dropped.
    /// Engines check it between decoding steps and stop without a Final; no
    /// one can receive it.
    #[allow(dead_code)] // unused by engines that do not poll it / engine-less builds
    pub(crate) fn is_cancelled(&self) -> bool {
        if self
            .inner
            .cancelled
            .load(std::sync::atomic::Ordering::Acquire)
            || self.inner.sender.is_closed()
        {
            return true;
        }
        self.session
            .is_some_and(|number| self.inner.handoff.lock().unwrap().expired.contains(&number))
    }

    /// The client is gone: every session on this connection stops decoding.
    pub(crate) fn cancel_all(&self) {
        self.inner
            .cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Apply the hand-off deadline even when no engine produces output.
    pub(crate) fn tick(&self) {
        let mut handoff = self.inner.handoff.lock().unwrap();
        self.expire(&mut handoff);
    }

    #[allow(dead_code)] // unused by engines that do not poll it / engine-less builds
    pub(crate) fn close(&self) {
        let Some(number) = self.session else {
            let _ = self.inner.sender.send(Message::Close(None));
            return;
        };
        let mut handoff = self.inner.handoff.lock().unwrap();
        if !handoff.order.contains(&number) {
            return; // never activated, or expired: not the socket's owner
        }
        handoff.closed.insert(number);
        self.advance(&mut handoff);
    }

    /// Pop finished sessions off the front, releasing the next session's held
    /// output; closing the socket when the newest session finished.
    fn advance(&self, handoff: &mut Handoff) {
        while let Some(&front) = handoff.order.front() {
            if !handoff.closed.remove(&front) {
                break;
            }
            handoff.order.pop_front();
            handoff.held.remove(&front);
            self.promote(handoff);
            if handoff.order.is_empty() {
                let _ = self.inner.sender.send(Message::Close(None));
            }
        }
    }

    /// A new front session: forward its held output.
    fn promote(&self, handoff: &mut Handoff) {
        handoff.retiring_since = (handoff.order.len() > 1).then(Instant::now);
        if let Some(&front) = handoff.order.front() {
            for message in handoff.held.remove(&front).unwrap_or_default() {
                self.forward(message);
            }
        }
    }

    fn expire(&self, handoff: &mut Handoff) {
        while handoff
            .retiring_since
            .is_some_and(|since| since.elapsed() >= HANDOFF_TIMEOUT)
        {
            let Some(front) = handoff.order.pop_front() else {
                break;
            };
            eprintln!(
                "[ears-server] retired engine session did not finish within {HANDOFF_TIMEOUT:?}; dropping its output"
            );
            handoff.closed.remove(&front);
            handoff.held.remove(&front);
            handoff.expired.insert(front);
            self.promote(handoff);
            self.advance(handoff);
        }
    }

    fn forward(&self, message: WebSocketMessage) {
        if let Ok(json) = serde_json::to_string(&message) {
            if self.inner.sender.send(Message::text(json)).is_err() {
                eprintln!("[ears-server] failed to forward message to websocket writer");
            }
        }
        if let (Some(session_id), Some(registry)) = (self.inner.session_id, &self.inner.registry) {
            let _ = registry.broadcast_message(session_id, &message);
        }
    }
}

impl TranscriptionSink for SessionSink {
    fn handle_message(&mut self, message: WebSocketMessage) {
        let Some(number) = self.session else {
            self.forward(message);
            return;
        };
        let mut handoff = self.inner.handoff.lock().unwrap();
        self.expire(&mut handoff);
        let decision = match handoff.order.front() {
            Some(&front) if front == number => Forward::Send,
            _ if handoff.order.contains(&number) => Forward::Hold,
            _ => Forward::Drop,
        };
        match decision {
            Forward::Send => self.forward(message),
            Forward::Hold => handoff.held.entry(number).or_default().push(message),
            Forward::Drop => {}
        }
    }
}

fn decode_audio_chunk(data: &[u8]) -> Vec<f32> {
    let mut samples = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks_exact(4) {
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        samples.push(sample);
    }
    samples
}

fn should_stop(text: &str) -> bool {
    if text.trim().eq_ignore_ascii_case("stop") {
        return true;
    }

    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|value| {
            value
                .get("type")
                .and_then(|v| v.as_str())
                .map(|s| s.eq_ignore_ascii_case("stop"))
        })
        .unwrap_or(false)
}

fn create_pid_guard() -> Result<PidFileGuard> {
    let path = pid_file_path()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    if path.exists() {
        if let Some(existing_pid) = read_pid_file()? {
            if is_process_alive(existing_pid) {
                return Err(anyhow!(
                    "ears server already running (pid {})",
                    existing_pid
                ));
            }
        }
        let _ = fs::remove_file(&path);
    }

    fs::write(&path, std::process::id().to_string())?;
    Ok(PidFileGuard(path))
}

pub fn pid_file_path() -> Result<PathBuf> {
    let base = if let Ok(dir) = std::env::var("XDG_STATE_HOME") {
        if !dir.trim().is_empty() {
            PathBuf::from(dir)
        } else {
            default_state_home()?
        }
    } else {
        default_state_home()?
    };

    Ok(base.join("ears").join("server.pid"))
}

pub fn read_pid_file() -> Result<Option<i32>> {
    let path = pid_file_path()?;
    if !path.exists() {
        return Ok(None);
    }
    let contents = fs::read_to_string(&path)?;
    let pid = contents
        .trim()
        .parse::<i32>()
        .map_err(|e| anyhow!("invalid pid file: {e}"))?;
    Ok(Some(pid))
}

pub fn remove_pid_file() -> Result<()> {
    let path = pid_file_path()?;
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

pub fn is_process_alive(pid: i32) -> bool {
    #[cfg(unix)]
    unsafe {
        if kill(pid, 0) == 0 {
            return true;
        }
        match io::Error::last_os_error().raw_os_error() {
            Some(code) if code == EPERM => true,
            Some(code) if code == ESRCH => false,
            _ => false,
        }
    }

    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

fn default_state_home() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("HOME directory not found"))?;
    Ok(home.join(".local").join("state"))
}

struct PidFileGuard(PathBuf);

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod drain_tests {
    use super::engine::Engine;
    use super::*;
    use crossbeam_channel::{Receiver, Sender, unbounded};
    use std::sync::Mutex;
    use tokio::sync::Semaphore;
    use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

    type Client = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Normal,
        RejectDrain,
        FailDrain,
        CloseOnAudio,
    }

    #[derive(Clone)]
    struct FakeEngine {
        kind: EngineKind,
        supported: bool,
        mode: Mode,
        gate: Option<Receiver<()>>,
        early_final: bool,
        quiet_stop: bool,
        accepted: Arc<Mutex<Vec<f32>>>,
        drains: Arc<Mutex<Vec<u64>>>,
        permits: Arc<Semaphore>,
        languages: Vec<String>,
        /// Per-chunk decode cost; the worker honours `SessionSink::is_cancelled`
        /// like the real engines.
        slow_audio: Option<Duration>,
        /// Model label this fake reports, as a real engine reports its export.
        label: Option<String>,
    }

    impl FakeEngine {
        fn new(supported: bool) -> Self {
            Self {
                kind: EngineKind::TestPrimary,
                supported,
                mode: Mode::Normal,
                gate: None,
                early_final: false,
                quiet_stop: false,
                accepted: Arc::new(Mutex::new(vec![])),
                drains: Arc::new(Mutex::new(vec![])),
                permits: Arc::new(Semaphore::new(1)),
                languages: vec![],
                slow_audio: None,
                label: None,
            }
        }
    }

    enum Command {
        Audio(Vec<f32>),
        Drain(u64),
        Stop,
    }

    struct FakeSession {
        tx: Sender<Command>,
        supported: bool,
        reject: bool,
        kind: EngineKind,
        languages: Vec<String>,
    }

    impl EngineSession for FakeSession {
        fn engine(&self) -> EngineKind {
            self.kind
        }
        fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
            self.tx.send(Command::Audio(pcm)).map_err(Into::into)
        }
        fn set_language(&self, _: String) -> Result<()> {
            Ok(())
        }
        fn supports_language(&self) -> bool {
            !self.languages.is_empty()
        }
        fn languages(&self) -> Vec<String> {
            self.languages.clone()
        }
        fn initial_language(&self) -> Option<String> {
            self.languages.first().cloned()
        }
        fn supports_ordered_drain(&self) -> bool {
            self.supported
        }
        fn request_drain(&self, id: u64) -> Result<()> {
            if self.reject {
                return Err(anyhow!("fake queue rejected drain"));
            }
            self.tx.send(Command::Drain(id)).map_err(Into::into)
        }
        fn request_stop(&self) {
            let _ = self.tx.send(Command::Stop);
        }
    }

    impl Engine for FakeEngine {
        fn kind(&self) -> EngineKind {
            self.kind
        }
        fn label(&self) -> Option<String> {
            self.label.clone()
        }
        fn allocate(&self, mut sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
            let Ok(permit) = self.permits.clone().try_acquire_owned() else {
                return Ok(None);
            };
            let (tx, rx) = unbounded();
            let engine = self.clone();
            std::thread::spawn(move || {
                let _permit = permit;
                let mut text = Vec::new();
                while let Ok(command) = rx.recv() {
                    if sink.is_cancelled() {
                        // Like the real worker wrappers: no Final, but close.
                        sink.close();
                        return;
                    }
                    match command {
                        Command::Audio(pcm) => {
                            if let Some(cost) = engine.slow_audio {
                                std::thread::sleep(cost);
                            }
                            engine.accepted.lock().unwrap().extend(&pcm);
                            text.extend(pcm.iter().map(|n| n.to_string()));
                            if engine.mode == Mode::CloseOnAudio {
                                sink.close();
                                return;
                            }
                            if engine.early_final {
                                sink.handle_message(WebSocketMessage::Final {
                                    text: "unrelated final".into(),
                                    words: vec![],
                                });
                            }
                        }
                        Command::Drain(request_id) => {
                            engine.drains.lock().unwrap().push(request_id);
                            if let Some(gate) = &engine.gate {
                                gate.recv_timeout(Duration::from_secs(3)).unwrap();
                            }
                            if engine.mode != Mode::FailDrain {
                                sink.handle_message(WebSocketMessage::Final {
                                    text: text.join(" "),
                                    words: vec![],
                                });
                                sink.handle_message(WebSocketMessage::Drained { request_id });
                            }
                            sink.close();
                            return;
                        }
                        Command::Stop => {
                            if !engine.quiet_stop {
                                sink.handle_message(WebSocketMessage::Final {
                                    text: text.join(" "),
                                    words: vec![],
                                });
                                sink.close();
                            }
                            return;
                        }
                    }
                }
                // A raw disconnect is not a drain either.
                if !engine.quiet_stop {
                    sink.close();
                }
            });
            Ok(Some(Box::new(FakeSession {
                tx,
                supported: self.supported,
                reject: self.mode == Mode::RejectDrain,
                kind: self.kind,
                languages: self.languages.clone(),
            })))
        }
    }

    async fn connect(
        manager: EngineManager,
        kind: EngineKind,
        finish: Duration,
    ) -> (
        Client,
        tokio::task::JoinHandle<Result<()>>,
        listener::StreamRegistry,
    ) {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap();
        let registry = listener::StreamRegistry::new();
        let reg = registry.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = tcp.accept().await?;
            run_connection(
                stream,
                manager,
                Some(reg),
                None,
                kind,
                TranscriptionOptions {
                    boundary_vad: false,
                    ..Default::default()
                },
                finish,
            )
            .await
        });
        let (client, _) = connect_async(format!("ws://{address}")).await.unwrap();
        (client, server, registry)
    }

    async fn setup(
        engine: &FakeEngine,
    ) -> (
        Client,
        tokio::task::JoinHandle<Result<()>>,
        listener::StreamRegistry,
    ) {
        let mut manager = EngineManager::new();
        manager.register(Arc::new(engine.clone()));
        let (mut client, server, registry) =
            connect(manager, engine.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"getstatus"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        let caps = next_json(&mut client).await;
        assert_eq!(caps["type"], "capabilities");
        assert_eq!(
            caps["features"],
            if engine.supported {
                json!(["dictation-drain/1", "utterance-end/1"])
            } else {
                json!(["utterance-end/1"])
            }
        );
        assert_eq!(next_json(&mut client).await["type"], "status");
        (client, server, registry)
    }

    async fn next_json(client: &mut Client) -> serde_json::Value {
        let message = tokio::time::timeout(Duration::from_secs(2), client.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        match message {
            Message::Text(text) => serde_json::from_str(&text).unwrap(),
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    /// Live language selection is offered only when the allocated engine
    /// reports its exact codes; legacy/fixed-language engines omit the field.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ws_capabilities_advertise_live_languages_only_when_offered() {
        for (languages, expected) in [
            (vec![], None),
            (
                vec!["auto".to_string(), "de".to_string()],
                Some(json!(["auto", "de"])),
            ),
        ] {
            let mut engine = FakeEngine::new(true);
            engine.languages = languages;
            let mut manager = EngineManager::new();
            manager.register(Arc::new(engine.clone()));
            let (mut client, _server, _registry) =
                connect(manager, engine.kind, Duration::from_millis(500)).await;
            client
                .send(Message::text(r#"{"type":"getstatus"}"#))
                .await
                .unwrap();
            assert_eq!(next_json(&mut client).await["type"], "enginechanged");
            let caps = next_json(&mut client).await;
            assert_eq!(caps["type"], "capabilities");
            assert_eq!(caps.get("languages").cloned(), expected);
            assert_eq!(
                caps.get("language").cloned(),
                expected.as_ref().map(|_| json!("auto"))
            );
        }
    }

    /// Only loaded engines are advertised, each with the label its engine
    /// stated; a server with one engine therefore offers no switch, and a
    /// catalogue the client invented can never appear.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ws_capabilities_advertise_only_loaded_engines_with_their_labels() {
        let mut primary = FakeEngine::new(true);
        primary.label = Some("nemotron-3.5-asr-streaming-0.6b-onnx".into());
        let mut secondary = FakeEngine::new(true);
        secondary.kind = EngineKind::TestSecondary;
        secondary.label = Some("moonshine-tiny-de-ft".into());
        let mut manager = EngineManager::new();
        manager.register(Arc::new(primary.clone()));
        manager.register(Arc::new(secondary));
        let (mut client, _server, _registry) =
            connect(manager, primary.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"getstatus"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        let caps = next_json(&mut client).await;
        assert_eq!(
            caps["engines"],
            json!([
                {"id": "test-primary", "label": "nemotron-3.5-asr-streaming-0.6b-onnx"},
                {"id": "test-secondary", "label": "moonshine-tiny-de-ft"},
            ])
        );

        // One loaded engine: it is still stated, so the client knows there is
        // nothing to switch to instead of guessing.
        let mut alone = FakeEngine::new(true);
        alone.label = Some("nemotron-3.5-asr-streaming-0.6b-onnx".into());
        let mut manager = EngineManager::new();
        manager.register(Arc::new(alone.clone()));
        let (mut client, _server, _registry) =
            connect(manager, alone.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"getstatus"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        let caps = next_json(&mut client).await;
        assert_eq!(
            caps["engines"],
            json!([{"id": "test-primary", "label": "nemotron-3.5-asr-streaming-0.6b-onnx"}])
        );
    }

    async fn closed(client: &mut Client) {
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), client.next())
                .await
                .unwrap(),
            Some(Ok(Message::Close(_))) | None
        ));
    }

    async fn cleaned(
        server: tokio::task::JoinHandle<Result<()>>,
        registry: &listener::StreamRegistry,
        engine: &FakeEngine,
    ) {
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        let permit = tokio::time::timeout(
            Duration::from_secs(2),
            engine.permits.clone().acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
        drop(permit);
    }

    #[tokio::test]
    async fn ws_bad_audio_closes_without_acknowledging_dropped_input() {
        for (codec, data) in [
            ("pcm", vec![1, 2, 3]),
            ("pcm", f32::NAN.to_le_bytes().to_vec()),
            ("opus", vec![0; 64]),
        ] {
            let engine = FakeEngine::new(true);
            let (mut client, server, registry) = setup(&engine).await;
            client
                .send(Message::text(
                    json!({"type":"setcodec", "codec":codec}).to_string(),
                ))
                .await
                .unwrap();
            client.send(Message::binary(data)).await.unwrap();
            let _ = client
                .send(Message::text(r#"{"type":"drain","request_id":17}"#))
                .await;
            assert_eq!(next_json(&mut client).await["type"], "error");
            assert_eq!(next_json(&mut client).await["type"], "final"); // Legacy stop only, never ACK.
            closed(&mut client).await;
            cleaned(server, &registry, &engine).await;
            assert!(engine.accepted.lock().unwrap().is_empty());
            assert!(engine.drains.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn ws_drain_orders_audio_final_ack_close_and_stops_reader() {
        let (release, gate) = unbounded();
        let mut engine = FakeEngine::new(true);
        engine.gate = Some(gate);
        engine.early_final = true;
        let (mut client, server, registry) = setup(&engine).await;
        for n in [1f32, 2f32] {
            client
                .send(Message::binary(n.to_le_bytes().to_vec()))
                .await
                .unwrap();
        }
        // An ordinary Final does not authorize an ACK.
        assert_eq!(next_json(&mut client).await["text"], "unrelated final");
        assert_eq!(next_json(&mut client).await["text"], "unrelated final");
        assert!(
            tokio::time::timeout(Duration::from_millis(30), client.next())
                .await
                .is_err()
        );

        client
            .send(Message::text(
                r#"{"type":"drain","request_id":18446744073709551615}"#,
            ))
            .await
            .unwrap();
        // These frames follow the barrier and must not reach the engine.
        let _ = client
            .send(Message::binary(3f32.to_le_bytes().to_vec()))
            .await;
        let _ = client
            .send(Message::text(r#"{"type":"drain","request_id":7}"#))
            .await;
        assert!(
            tokio::time::timeout(Duration::from_millis(30), client.next())
                .await
                .is_err()
        );
        release.send(()).unwrap();

        let final_message = next_json(&mut client).await;
        assert_eq!(final_message["type"], "final");
        assert_eq!(final_message["text"], "1 2");
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"drained","request_id":u64::MAX})
        );
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
        assert_eq!(*engine.accepted.lock().unwrap(), [1.0, 2.0]);
        assert_eq!(*engine.drains.lock().unwrap(), [u64::MAX]);
    }

    #[tokio::test]
    async fn ws_drain_as_first_frame_finalizes_empty_session() {
        let engine = FakeEngine::new(true);
        let mut manager = EngineManager::new();
        manager.register(Arc::new(engine.clone()));
        let (mut client, server, registry) =
            connect(manager, engine.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"drain","request_id":1}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        assert_eq!(
            next_json(&mut client).await["features"],
            json!(["dictation-drain/1", "utterance-end/1"])
        );
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"drained","request_id":1})
        );
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
    }

    #[tokio::test]
    async fn ws_busy_allocation_does_not_advertise_or_leak_registration() {
        let engine = FakeEngine::new(true);
        let permit = engine.permits.clone().try_acquire_owned().unwrap();
        let mut manager = EngineManager::new();
        manager.register(Arc::new(engine.clone()));
        let (mut client, server, registry) =
            connect(manager, engine.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"drain","request_id":1}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "error");
        closed(&mut client).await;
        drop(permit);
        cleaned(server, &registry, &engine).await;
    }

    #[tokio::test]
    async fn ws_invalid_and_stale_messages_never_ack_or_poison_valid_drain() {
        let engine = FakeEngine::new(true);
        let (mut client, server, registry) = setup(&engine).await;
        for raw_id in ["0", "-1", "1.0", "\"1\"", "null", "18446744073709551616"] {
            client
                .send(Message::text(format!(
                    r#"{{"type":"drain","request_id":{raw_id}}}"#
                )))
                .await
                .unwrap();
            assert_eq!(next_json(&mut client).await["type"], "error");
        }
        client
            .send(Message::text(r#"{"type":"drain"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "error");
        // An unsolicited/stale ACK-shaped client message is not a command.
        client
            .send(Message::text(r#"{"type":"drained","request_id":99}"#))
            .await
            .unwrap();
        client
            .send(Message::text(r#"{"type":"getstatus"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "status");
        assert!(engine.drains.lock().unwrap().is_empty());
        client
            .send(Message::text(r#"{"type":"drain","request_id":5}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"drained","request_id":5})
        );
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
    }

    #[tokio::test]
    async fn ws_unsupported_engine_and_legacy_stop_never_ack() {
        let engine = FakeEngine::new(false);
        let (mut client, server, registry) = setup(&engine).await;
        client
            .send(Message::text(r#"{"type":"drain","request_id":1}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "error");
        client
            .send(Message::binary(9f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        client.send(Message::text("stop")).await.unwrap();
        let final_message = next_json(&mut client).await;
        assert_eq!(final_message["type"], "final");
        assert_eq!(final_message["text"], "9");
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
        assert!(engine.drains.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ws_queue_and_worker_failures_never_ack() {
        for mode in [Mode::RejectDrain, Mode::FailDrain] {
            let mut engine = FakeEngine::new(true);
            engine.mode = mode;
            let (mut client, server, registry) = setup(&engine).await;
            client
                .send(Message::text(r#"{"type":"drain","request_id":1}"#))
                .await
                .unwrap();
            if mode == Mode::RejectDrain {
                assert_eq!(next_json(&mut client).await["type"], "error");
                assert_eq!(next_json(&mut client).await["type"], "final");
            }
            closed(&mut client).await;
            cleaned(server, &registry, &engine).await;
        }
    }

    #[tokio::test]
    async fn ws_engine_close_releases_idle_reader_and_registry() {
        let mut engine = FakeEngine::new(true);
        engine.mode = Mode::CloseOnAudio;
        let (mut client, server, registry) = setup(&engine).await;
        client
            .send(Message::binary(1f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
    }

    #[tokio::test]
    async fn ws_peer_disconnect_releases_worker_and_registry() {
        let engine = FakeEngine::new(true);
        let (client, server, registry) = setup(&engine).await;
        drop(client);
        cleaned(server, &registry, &engine).await;
    }

    #[tokio::test]
    async fn ws_finalization_deadline_never_synthesizes_ack() {
        let (release, gate) = unbounded();
        let mut engine = FakeEngine::new(true);
        engine.gate = Some(gate);
        let (mut client, server, registry) = setup(&engine).await;
        client
            .send(Message::text(r#"{"type":"drain","request_id":1}"#))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        // The socket is gone; a late successful worker must not deliver any ACK.
        assert!(matches!(client.next().await, None | Some(Err(_))));
        release.send(()).unwrap();
        let _permit = tokio::time::timeout(
            Duration::from_secs(2),
            engine.permits.clone().acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn ws_engine_change_revokes_and_restores_capabilities() {
        let mut supported = FakeEngine::new(true);
        supported.kind = EngineKind::TestSecondary;
        let unsupported = FakeEngine::new(false);
        let mut manager = EngineManager::new();
        manager.register(Arc::new(supported.clone()));
        manager.register(Arc::new(unsupported.clone()));
        let (mut client, server, registry) =
            connect(manager, supported.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(r#"{"type":"getstatus"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        assert_eq!(
            next_json(&mut client).await["features"],
            json!(["dictation-drain/1", "utterance-end/1"])
        );
        assert_eq!(next_json(&mut client).await["type"], "status");
        // Same-engine selection also refreshes capabilities.
        client
            .send(Message::text(
                r#"{"type":"setengine","engine":"test-secondary"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        assert_eq!(
            next_json(&mut client).await["features"],
            json!(["dictation-drain/1", "utterance-end/1"])
        );
        client
            .send(Message::text(
                r#"{"type":"setengine","engine":"test-primary"}"#,
            ))
            .await
            .unwrap();
        // The retired session's Final precedes the new announcement.
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(
            next_json(&mut client).await["engine"],
            json!("test-primary")
        );
        assert_eq!(
            next_json(&mut client).await["features"],
            json!(["utterance-end/1"])
        );
        client
            .send(Message::text(r#"{"type":"drain","request_id":1}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "error");
        // Wait for the previous worker's permit before reallocation.
        let permit = tokio::time::timeout(
            Duration::from_secs(2),
            supported.permits.clone().acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
        drop(permit);
        client
            .send(Message::text(
                r#"{"type":"setengine","engine":"test-secondary"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(
            next_json(&mut client).await["engine"],
            json!("test-secondary")
        );
        assert_eq!(
            next_json(&mut client).await["features"],
            json!(["dictation-drain/1", "utterance-end/1"])
        );
        client
            .send(Message::text(r#"{"type":"drain","request_id":2}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"drained","request_id":2})
        );
        closed(&mut client).await;
        cleaned(server, &registry, &supported).await;
    }

    /// trx-pyjn: switching engines on an open connection keeps it open. The old
    /// session finalizes its accepted audio first; later audio reaches only
    /// the new engine, and only the new session's close ends the connection.
    #[tokio::test]
    async fn ws_engine_switch_keeps_connection_and_routes_later_audio() {
        let old = FakeEngine::new(true);
        let mut new = FakeEngine::new(true);
        new.kind = EngineKind::TestSecondary;
        let mut manager = EngineManager::new();
        manager.register(Arc::new(old.clone()));
        manager.register(Arc::new(new.clone()));
        let (mut client, server, registry) =
            connect(manager, old.kind, Duration::from_millis(500)).await;
        client
            .send(Message::binary(1f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        assert_eq!(next_json(&mut client).await["type"], "capabilities");
        client
            .send(Message::text(
                r#"{"type":"setengine","engine":"test-secondary"}"#,
            ))
            .await
            .unwrap();
        client
            .send(Message::binary(2f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        let old_final = next_json(&mut client).await;
        assert_eq!(old_final, json!({"type":"final","text":"1","words":[]}));
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"enginechanged","engine":"test-secondary"})
        );
        assert_eq!(next_json(&mut client).await["type"], "capabilities");
        client
            .send(Message::binary(3f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        client
            .send(Message::text(r#"{"type":"drain","request_id":9}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["text"], "2 3");
        assert_eq!(
            next_json(&mut client).await,
            json!({"type":"drained","request_id":9})
        );
        closed(&mut client).await;
        cleaned(server, &registry, &new).await;
        assert_eq!(*old.accepted.lock().unwrap(), [1.0]);
        assert_eq!(*new.accepted.lock().unwrap(), [2.0, 3.0]);
        let _ = old.permits.clone().try_acquire_owned().unwrap();
    }

    /// `restart` re-allocates the same engine; the old session's close must not
    /// end the connection either.
    #[tokio::test]
    async fn ws_restart_keeps_connection_open() {
        let mut engine = FakeEngine::new(true);
        engine.permits = Arc::new(Semaphore::new(2));
        let (mut client, server, registry) = setup(&engine).await;
        client
            .send(Message::binary(4f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        client
            .send(Message::text(r#"{"type":"restart"}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["text"], "4");
        assert_eq!(next_json(&mut client).await["type"], "enginechanged");
        assert_eq!(next_json(&mut client).await["type"], "capabilities");
        client
            .send(Message::binary(5f32.to_le_bytes().to_vec()))
            .await
            .unwrap();
        client
            .send(Message::text(r#"{"type":"drain","request_id":3}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["text"], "5");
        assert_eq!(next_json(&mut client).await["type"], "drained");
        closed(&mut client).await;
        cleaned(server, &registry, &engine).await;
    }

    /// A retired session that never finishes cannot hold the new session's
    /// output hostage: after the hand-off deadline the new output flows and
    /// the stuck session is reported cancelled.
    #[tokio::test]
    async fn ws_stuck_retired_session_is_dropped_after_handoff_deadline() {
        let mut stuck = FakeEngine::new(true);
        stuck.quiet_stop = true; // finishes without closing its sink
        let mut new = FakeEngine::new(true);
        new.kind = EngineKind::TestSecondary;
        let mut manager = EngineManager::new();
        manager.register(Arc::new(stuck.clone()));
        manager.register(Arc::new(new.clone()));
        let (mut client, server, registry) =
            connect(manager, stuck.kind, Duration::from_millis(500)).await;
        client
            .send(Message::text(
                r#"{"type":"setengine","engine":"test-secondary"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["engine"], "test-primary");
        assert_eq!(next_json(&mut client).await["type"], "capabilities");
        let started = Instant::now();
        // The idle reader tick releases the held announcement.
        let changed = tokio::time::timeout(HANDOFF_TIMEOUT * 2, client.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let changed: serde_json::Value = serde_json::from_str(changed.to_text().unwrap()).unwrap();
        assert_eq!(changed["engine"], "test-secondary");
        assert!(started.elapsed() >= HANDOFF_TIMEOUT - Duration::from_millis(200));
        assert_eq!(next_json(&mut client).await["type"], "capabilities");
        client
            .send(Message::text(r#"{"type":"drain","request_id":4}"#))
            .await
            .unwrap();
        assert_eq!(next_json(&mut client).await["type"], "final");
        assert_eq!(next_json(&mut client).await["type"], "drained");
        closed(&mut client).await;
        cleaned(server, &registry, &new).await;
    }

    /// trx-tf91.2: a client that gives up while its drain is still being
    /// finalized (overloaded engine) also cancels the work, well before the
    /// finalization deadline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ws_disconnect_during_drain_cancels_before_deadline() {
        let mut engine = FakeEngine::new(true);
        engine.slow_audio = Some(Duration::from_millis(50));
        let mut manager = EngineManager::new();
        manager.register(Arc::new(engine.clone()));
        let (mut client, server, registry) =
            connect(manager, engine.kind, Duration::from_secs(10)).await;
        for n in 0..100 {
            client
                .send(Message::binary((n as f32).to_le_bytes().to_vec()))
                .await
                .unwrap();
        }
        client
            .send(Message::text(r#"{"type":"drain","request_id":5}"#))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        drop(client);
        let _permit = tokio::time::timeout(
            Duration::from_millis(500),
            engine.permits.clone().acquire_owned(),
        )
        .await
        .expect("permit released within 500 ms of leaving mid-drain")
        .unwrap();
        tokio::time::timeout(Duration::from_secs(1), server)
            .await
            .expect("connection ends long before the 10 s deadline")
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        assert!(
            engine.drains.lock().unwrap().is_empty(),
            "drain never reached"
        );
    }

    /// trx-tf91.2: a client that disconnects mid-stream releases its session
    /// permit within a bound, even with a backlog the engine has not decoded.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ws_disconnect_mid_stream_cancels_backlog_and_releases_permit() {
        let mut engine = FakeEngine::new(true);
        engine.slow_audio = Some(Duration::from_millis(50));
        let (mut client, server, registry) = setup(&engine).await;
        // ~5 s of decoding backlog.
        for n in 0..100 {
            client
                .send(Message::binary((n as f32).to_le_bytes().to_vec()))
                .await
                .unwrap();
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        drop(client);
        let started = Instant::now();
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        let _permit = tokio::time::timeout(
            Duration::from_millis(500),
            engine.permits.clone().acquire_owned(),
        )
        .await
        .expect("permit released within 500 ms of disconnect")
        .unwrap();
        assert!(started.elapsed() < Duration::from_millis(500));
        let decoded = engine.accepted.lock().unwrap().len();
        assert!(decoded < 20, "backlog decoded after disconnect: {decoded}");
    }
}
