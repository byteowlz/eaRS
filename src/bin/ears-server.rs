use anyhow::Result;
use clap::Parser;
use ears::{TranscriptionOptions, config::AppConfig, server};
#[cfg(any(feature = "parakeet-rs", feature = "transcribe-cpp"))]
use std::path::PathBuf;

// Use the server's engine registry for CLI choices as well.
type EngineArg = ears::server::EngineKind;

#[derive(Debug, Parser)]
#[command(
    name = "ears-server",
    version,
    about = "Standalone transcription server for eaRS"
)]
struct Args {
    /// Report compiled capabilities without config, models or server startup.
    #[arg(long)]
    build_info: bool,

    /// Address to bind the transcription server to (default: <config host>:<config port>)
    #[arg(long)]
    bind: Option<String>,

    /// Select the STT engine. Defaults to TinyASR, then parakeet-rs or Moonshine when compiled.
    #[arg(long, value_enum)]
    engine: Option<EngineArg>,

    /// Force CPU execution instead of GPU/Metal
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Enable word-level timestamps in transcriptions
    #[arg(long, default_value_t = false)]
    timestamps: bool,

    /// Enable voice-activity detection during transcription
    #[arg(long, default_value_t = false)]
    vad: bool,

    /// Disable the engine-agnostic ingress boundary VAD that emits
    /// `Speech { active }` events. Boundary detection is on by default.
    #[arg(long, default_value_t = false)]
    no_boundary_vad: bool,

    /// Silence before closing a turn, in ms (TinyASR 1600, other engines 300).
    #[arg(long)]
    boundary_vad_hangover_ms: Option<usize>,

    /// Maximum number of concurrent streaming sessions handled in parallel
    #[arg(long, default_value_t = 8)]
    max_sessions: usize,

    #[cfg(feature = "tinyasr")]
    #[command(flatten)]
    tinyasr: ears::config::TinyAsrConfig,

    /// Local Moonshine Tiny or Small Streaming ORT bundle, including a fine-tuned
    /// decoder export. Unset downloads the public German base into HF_HOME/moonshine.
    #[cfg(feature = "moonshine")]
    #[arg(long)]
    moonshine_model: Option<String>,

    /// Experimentally boost quiet Moonshine input before boundary detection.
    #[cfg(feature = "moonshine")]
    #[arg(long)]
    moonshine_adaptive_gain: bool,

    /// parakeet-rs (Nemotron) model directory. Enables `--engine parakeet-rs`.
    #[cfg(feature = "parakeet-rs")]
    #[arg(long)]
    parakeet_rs_model: Option<String>,

    /// Target language for the multilingual parakeet-rs model (e.g. "de", "auto").
    #[cfg(feature = "parakeet-rs")]
    #[arg(long)]
    parakeet_rs_lang: Option<String>,

    /// parakeet-rs: ONNX Runtime intra-op threads for the shared Nemotron
    /// sessions (0 = engine default 4). Raises real-time capacity on
    /// many-core hosts.
    #[cfg(feature = "parakeet-rs")]
    #[arg(long)]
    parakeet_rs_threads: Option<usize>,

    /// Parakeet-TDT 0.6B v3 model directory (encoder-model.onnx, decoder_joint-model.onnx,
    /// vocab.txt). Enables `--engine parakeet-tdt`; unset with that engine downloads the
    /// pinned ONNX export into the HF cache.
    #[cfg(feature = "parakeet-tdt")]
    #[arg(long)]
    parakeet_tdt_model: Option<String>,

    /// Parakeet-TDT: new audio between interim re-decodes of the current utterance
    /// (0 disables interims). Default from [parakeet_tdt], else 1000.
    #[cfg(feature = "parakeet-tdt")]
    #[arg(long)]
    parakeet_tdt_interim_ms: Option<u64>,

    /// Parakeet-TDT: independent model copies, i.e. utterances decoded at once.
    #[cfg(feature = "parakeet-tdt")]
    #[arg(long)]
    parakeet_tdt_instances: Option<usize>,

    /// Parakeet-TDT: ONNX Runtime intra-op threads per model copy (0 = default 4).
    #[cfg(feature = "parakeet-tdt")]
    #[arg(long)]
    parakeet_tdt_threads: Option<usize>,

    /// transcribe.cpp streaming GGUF model path. Enables `--engine transcribe-cpp`.
    #[cfg(feature = "transcribe-cpp")]
    #[arg(long)]
    transcribe_cpp_model: Option<String>,

    /// Language hint for multilingual transcribe.cpp models (e.g. "de", "auto").
    #[cfg(feature = "transcribe-cpp")]
    #[arg(long)]
    transcribe_cpp_lang: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.build_info {
        println!("{:#}", ears::build_info::json());
        return Ok(());
    }
    let options = build_server_options(&args)?;
    server::run(options).await
}

fn build_server_options(args: &Args) -> Result<server::ServerOptions> {
    // Before touching config: an engine-less build must fail without side effects.
    let default_engine = EngineArg::default_engine(args.engine)?;
    let config = AppConfig::load()?;
    #[cfg(feature = "tinyasr")]
    let tinyasr = args.tinyasr.with_defaults(&config.tinyasr);
    #[cfg(all(feature = "tinyasr", feature = "parakeet-rs"))]
    let default_engine = default_engine.local_default(
        args.engine,
        &tinyasr,
        &config.parakeet_rs,
        args.parakeet_rs_model.is_some()
            || args.parakeet_rs_lang.is_some()
            || args.parakeet_rs_threads.is_some(),
    );

    let bind_addr = args
        .bind
        .clone()
        .unwrap_or_else(|| format!("{}:{}", config.server.host, config.server.websocket_port));

    let mut transcription = TranscriptionOptions::default();
    transcription.timestamps = args.timestamps;
    transcription.vad = args.vad;
    transcription.boundary_vad = !args.no_boundary_vad;
    transcription.boundary_vad_hangover_ms =
        default_engine.boundary_hangover_ms(args.boundary_vad_hangover_ms);

    Ok(server::ServerOptions {
        bind_addr,
        cpu: args.cpu,
        transcription,
        max_parallel_sessions: args.max_sessions.max(1),
        enable_listener_mode: config.server.enable_listener_mode,
        listener_tokens: config.server.listener_tokens.clone(),
        default_engine,
        #[cfg(feature = "tinyasr")]
        tinyasr,
        #[cfg(feature = "moonshine")]
        moonshine_adaptive_gain: args.moonshine_adaptive_gain,
        #[cfg(feature = "moonshine")]
        moonshine_model_dir: args
            .moonshine_model
            .clone()
            .or_else(|| config.moonshine.model_dir.clone())
            .map(|path| ears::replacement::expand_tilde(&path)),
        #[cfg(feature = "parakeet-rs")]
        parakeet_rs_model_dir: args
            .parakeet_rs_model
            .clone()
            .or_else(|| config.parakeet_rs.model_dir.clone())
            .map(PathBuf::from),
        #[cfg(feature = "parakeet-rs")]
        parakeet_rs_lang: args
            .parakeet_rs_lang
            .clone()
            .or_else(|| Some(config.parakeet_rs.language.clone())),
        #[cfg(feature = "parakeet-rs")]
        parakeet_rs_threads: args
            .parakeet_rs_threads
            .unwrap_or(config.parakeet_rs.threads),
        #[cfg(feature = "parakeet-tdt")]
        parakeet_tdt: server::parakeet_tdt_options(
            &config.parakeet_tdt,
            args.parakeet_tdt_model.as_deref(),
            args.parakeet_tdt_interim_ms,
            args.parakeet_tdt_instances,
            args.parakeet_tdt_threads,
        ),
        #[cfg(feature = "transcribe-cpp")]
        transcribe_cpp_model: args
            .transcribe_cpp_model
            .clone()
            .or_else(|| config.transcribe_cpp.model_path.clone())
            .map(PathBuf::from),
        #[cfg(feature = "transcribe-cpp")]
        transcribe_cpp_lang: args
            .transcribe_cpp_lang
            .clone()
            .or_else(|| config.transcribe_cpp.language.clone()),
    })
}
