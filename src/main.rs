mod management_cli;
#[cfg(feature = "speaker-fastdiar")]
mod speaker_cli;
mod speaker_probe_cli;
mod wake_cli;

use anyhow::{Context, Result, anyhow};
use clap::{Args, Parser, Subcommand};
use crossbeam_channel::unbounded;
use ears::{
    TranscriptionOptions, WebSocketMessage, WordTimestamp, audio,
    config::AppConfig,
    replacement::{ReplacementDictionary, ReplacementEngine, dictionary_paths},
    server,
};
use futures::{SinkExt, StreamExt};
use serde_json::json;
use std::{
    fs::OpenOptions,
    io::{self, Write},
    net::{TcpStream, ToSocketAddrs},
    process::{Command as ProcessCommand, Stdio},
    thread,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message, http::Uri},
};

#[cfg(any(feature = "parakeet-rs", feature = "transcribe-cpp"))]
use std::path::PathBuf;

#[cfg(unix)]
use libc::{SIGINT, SIGTERM, kill};

#[derive(Parser)]
#[command(
    author,
    version,
    about = "eaRS client and server controller",
    after_long_help = "Tip: for system-wide dictation, run `ears dictation start` and toggle it with your hotkey."
)]
struct Cli {
    /// Print compiled release capabilities without configuration, devices or models.
    #[arg(long, global = true)]
    build_info: bool,
    /// Explicitly load/check a local ONNX Runtime library, without a model or microphone.
    #[arg(long, global = true)]
    runtime_check: Option<std::path::PathBuf>,
    #[command(subcommand)]
    command: Option<Commands>,

    #[command(flatten)]
    client: ClientArgs,
}

#[derive(Subcommand)]
enum Commands {
    #[command(subcommand)]
    Server(ServerCommand),
    #[command(subcommand)]
    Dictation(DictationCommand),
    #[command(subcommand)]
    Dictionary(DictionaryCommand),
    /// Manage context profiles (per-app dictionary, language, insertion mode).
    #[command(subcommand)]
    Profile(ProfileCommand),
    /// Wake phrases: list published heads, install them, bind a phrase to an action.
    #[command(subcommand)]
    Wake(wake_cli::WakeCommand),
    /// Explicit local speaker enrollment, wake annotation setup and WAV probes. No filtering.
    #[cfg(feature = "speaker-fastdiar")]
    #[command(subcommand)]
    Speaker(speaker_cli::SpeakerCommand),
    /// Inspect and download the pinned on-device TinyASR language packs.
    #[cfg(feature = "tinyasr")]
    #[command(subcommand)]
    Tinyasr(TinyAsrCommand),
    /// List and download transcribe.cpp models.
    #[cfg(feature = "transcribe-cpp")]
    #[command(subcommand)]
    Models(ModelsCommand),
}

#[cfg(feature = "tinyasr")]
#[derive(Subcommand)]
enum TinyAsrCommand {
    /// List output codes, automatic choices and their model packs without downloading.
    List,
    /// Verify or download the models for one or more output codes, e.g. de en.
    Pull {
        #[arg(required = true, value_delimiter = ',')]
        codes: Vec<String>,
    },
}

#[cfg(feature = "transcribe-cpp")]
#[derive(Subcommand)]
enum ModelsCommand {
    /// List the known transcribe.cpp streaming models.
    List,
    /// Fuzzy-pick a model with fzf (or a numbered prompt) and download it.
    Pull(ModelsPullArgs),
    /// Refresh the local model catalog from the maintained upstream list.
    Refresh,
}

#[cfg(feature = "transcribe-cpp")]
#[derive(Args)]
struct ModelsPullArgs {
    /// Model slug (optionally slug@QUANT). An exact match downloads directly;
    /// otherwise it seeds the fuzzy picker.
    query: Option<String>,
}

#[derive(Subcommand)]
enum ServerCommand {
    Start(ServerStartArgs),
    /// Restart the server using the same options accepted by `server start`.
    Restart(ServerStartArgs),
    Stop,
    Status,
    /// Pair clients and use the separate optional management API.
    Management(management_cli::ManagementArgs),
    #[command(hide = true)]
    Run(ServerStartArgs),
}

#[derive(Subcommand)]
enum DictationCommand {
    Start(DictationStartArgs),
    Stop,
    Status,
    /// Detect a compatible voqx executable without loading models, recording or changing settings.
    SpeakerProbe {
        /// Explicit voqx executable override; a broken override does not fall back.
        #[arg(long, value_name = "PATH")]
        voqx: Option<std::path::PathBuf>,
        /// Print a structured discovery result, including unavailable states.
        #[arg(long)]
        json: bool,
    },
    #[command(about = "Run dictation in foreground with debug output")]
    Debug(DictationStartArgs),
    /// Inspect, export or delete retained dictation audio
    /// ([dictation.audio_history], off by default).
    #[command(subcommand)]
    History(HistoryCommand),
}

#[derive(Subcommand)]
enum HistoryCommand {
    /// Print the audio history directory and whether retention is enabled.
    Path,
    /// List retained utterances, oldest first.
    List(HistoryListArgs),
    /// Print a verified local audio path for an utterance ID.
    AudioPath { id: String },
    /// Copy all retained audio plus a manifest.jsonl (session-disjoint split
    /// hints) to a directory.
    Export(HistoryExportArgs),
    /// Delete utterances together with their audio. Filters combine.
    Purge(HistoryPurgeArgs),
}

#[derive(Args)]
struct HistoryListArgs {
    /// One JSON record per line.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct HistoryExportArgs {
    /// Target directory (created; must not already contain an export).
    #[arg(long)]
    out: std::path::PathBuf,
}

#[derive(Args)]
struct HistoryPurgeArgs {
    /// Delete everything.
    #[arg(long, conflicts_with_all = ["before", "session", "id"])]
    all: bool,
    /// Delete utterances recorded before this UTC date (YYYY-MM-DD).
    #[arg(long)]
    before: Option<String>,
    /// Delete one dictation session.
    #[arg(long)]
    session: Option<String>,
    /// Delete one utterance.
    #[arg(long)]
    id: Option<String>,
}

#[derive(Subcommand)]
enum DictionaryCommand {
    #[command(about = "List replacement dictionary entries")]
    List,
    #[command(about = "Add observed phrases for a canonical replacement")]
    Add(DictionaryAddArgs),
    #[command(about = "Remove observed phrases or a canonical replacement")]
    Remove(DictionaryRemoveArgs),
    #[command(about = "Test dictionary replacement on text")]
    Test(DictionaryTestArgs),
}

#[derive(Subcommand)]
enum ProfileCommand {
    #[command(about = "List context profiles in priority order")]
    List,
    #[command(about = "Show one profile")]
    Show(ProfileNameArgs),
    #[command(about = "Add or update a context profile")]
    Add(ProfileAddArgs),
    #[command(about = "Remove a context profile")]
    Remove(ProfileNameArgs),
    #[command(about = "Show the frontmost application and the profile it resolves to")]
    Test(ProfileTestArgs),
    #[command(about = "Print instructions an agent can follow to create profiles for you")]
    Prompt,
}

#[derive(Args)]
struct ProfileNameArgs {
    /// Profile name
    name: String,
}

#[derive(Args)]
struct ProfileAddArgs {
    /// Profile name (existing profile of the same name is replaced)
    name: String,

    /// Higher priority wins when several profiles match
    #[arg(long, default_value_t = 0)]
    priority: i32,

    /// macOS bundle identifier to match. Repeat for several.
    #[arg(long = "bundle-id", value_name = "ID")]
    bundle_ids: Vec<String>,

    /// Executable / application name to match. Repeat for several.
    #[arg(long = "binary", value_name = "NAME")]
    binaries: Vec<String>,

    /// Regular expression matched against the focused window title
    #[arg(long = "window-title", value_name = "REGEX")]
    window_title: Option<String>,

    /// Dictionary file used while the profile is active. Repeat for several.
    #[arg(long = "dictionary", value_name = "PATH")]
    dictionaries: Vec<String>,

    /// Transcription language override (e.g. en, de)
    #[arg(long)]
    language: Option<String>,

    /// Insertion mode override: insert_at_cursor | clipboard | send_as_prompt
    #[arg(long = "insertion-mode", value_name = "MODE")]
    insertion_mode: Option<String>,
}

#[derive(Args)]
struct ProfileTestArgs {
    /// Seconds to wait before sampling, so another window can be focused
    #[arg(long, default_value_t = 0)]
    delay: u64,
}

#[derive(Args)]
struct DictionaryAddArgs {
    /// Canonical replacement text to type instead of the observed phrase(s)
    #[arg(short, long, value_name = "TEXT")]
    replacement: String,

    /// Observed phrase to replace. Repeat this flag to add multiple phrases.
    #[arg(short, long = "phrase", value_name = "TEXT", required = true)]
    phrases: Vec<String>,
}

#[derive(Args)]
struct DictionaryRemoveArgs {
    /// Remove an entire canonical replacement entry, or limit phrase removal to this replacement.
    #[arg(short, long, value_name = "TEXT")]
    replacement: Option<String>,

    /// Observed phrase to remove. Repeat this flag to remove multiple phrases.
    #[arg(short, long = "phrase", value_name = "TEXT")]
    phrases: Vec<String>,
}

#[derive(Args)]
struct DictionaryTestArgs {
    /// Text to run through the replacement engine
    text: Vec<String>,
}

#[derive(Args, Clone)]
struct DictationStartArgs {
    /// Server alias from config (e.g., 'local', 'remote') or full WebSocket URL (ws://host:port)
    #[arg(short, long)]
    server: Option<String>,

    /// Set the transcription language (e.g., 'en', 'de', 'es', 'fr', 'ja')
    #[arg(long)]
    lang: Option<String>,

    /// Select a transcription engine available on the server
    #[arg(long)]
    engine: Option<String>,
}

// Use the server's engine registry for CLI choices as well.
type EngineArg = ears::server::EngineKind;

#[derive(Args, Clone)]
struct ClientArgs {
    /// List available audio input devices
    #[arg(long)]
    list_devices: bool,

    /// Select audio input device by index
    #[arg(long)]
    device: Option<usize>,

    /// Override transcription server WebSocket URL
    #[arg(long)]
    server: Option<String>,

    /// Print final output with per-word timestamps
    #[arg(long, default_value_t = false)]
    timestamps: bool,

    /// Show verbose metadata output (debug messages)
    #[arg(long, default_value_t = false)]
    verbose: bool,

    /// Enable VAD with silence timeout in seconds (auto-terminate after silence)
    #[arg(long)]
    vad: Option<f64>,

    /// Set language for transcription (e.g., "de", "ja", "it", "es", "pt")
    #[arg(long)]
    lang: Option<String>,

    /// Path to audio file to transcribe (instead of live capture). Use '-' to read from stdin
    #[arg(long, short = 'f')]
    file: Option<String>,

    /// Audio transport codec: "pcm" (raw f32, default) or "opus" (~30x less
    /// bandwidth, useful for remote servers)
    #[arg(long, default_value = "pcm")]
    codec: String,
}

#[derive(Args, Clone)]
struct ServerStartArgs {
    /// Address to bind the server to (default: 0.0.0.0:<config port>)
    #[arg(long)]
    bind: Option<String>,

    /// Select the STT engine. Defaults to TinyASR, then parakeet-rs or Moonshine when compiled.
    #[arg(long, value_enum)]
    engine: Option<EngineArg>,

    /// Force CPU execution instead of GPU/Metal
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Emit word-level timestamps in server events
    #[arg(long, default_value_t = false)]
    timestamps: bool,

    /// Enable voice-activity detection in the server session
    #[arg(long, default_value_t = false)]
    vad: bool,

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

    /// parakeet-rs (Nemotron) model directory containing encoder.onnx,
    /// decoder_joint.onnx, tokenizer.model. Enables `--engine parakeet-rs`.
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

impl Default for ServerStartArgs {
    fn default() -> Self {
        Self {
            bind: None,
            engine: None,
            cpu: false,
            timestamps: false,
            vad: false,
            boundary_vad_hangover_ms: None,
            max_sessions: 8,
            #[cfg(feature = "tinyasr")]
            tinyasr: Default::default(),
            #[cfg(feature = "moonshine")]
            moonshine_model: None,
            #[cfg(feature = "moonshine")]
            moonshine_adaptive_gain: false,
            #[cfg(feature = "parakeet-rs")]
            parakeet_rs_model: None,
            #[cfg(feature = "parakeet-rs")]
            parakeet_rs_lang: None,
            #[cfg(feature = "parakeet-rs")]
            parakeet_rs_threads: None,
            #[cfg(feature = "parakeet-tdt")]
            parakeet_tdt_model: None,
            #[cfg(feature = "parakeet-tdt")]
            parakeet_tdt_interim_ms: None,
            #[cfg(feature = "parakeet-tdt")]
            parakeet_tdt_instances: None,
            #[cfg(feature = "parakeet-tdt")]
            parakeet_tdt_threads: None,
            #[cfg(feature = "transcribe-cpp")]
            transcribe_cpp_model: None,
            #[cfg(feature = "transcribe-cpp")]
            transcribe_cpp_lang: None,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.build_info {
        println!(
            "{}",
            serde_json::to_string_pretty(&ears::build_info::json())?
        );
        return Ok(());
    }
    if let Some(path) = &cli.runtime_check {
        #[cfg(feature = "client-vad")]
        {
            ears::dictation::client_vad::check_runtime(path)?;
            println!(
                "{}",
                serde_json::json!({"runtime_available":true,"models_loaded":false,"microphone_started":false})
            );
            return Ok(());
        }
        #[cfg(not(feature = "client-vad"))]
        {
            let _ = path;
            anyhow::bail!("client-VAD is not compiled into this binary");
        }
    }
    let Cli {
        command, client, ..
    } = cli;

    match command {
        Some(Commands::Server(server_cmd)) => {
            handle_server_command(server_cmd).await?;
            return Ok(());
        }
        Some(Commands::Dictation(dictation_cmd)) => {
            handle_dictation_command(dictation_cmd).await?;
            return Ok(());
        }
        Some(Commands::Dictionary(dictionary_cmd)) => {
            handle_dictionary_command(dictionary_cmd)?;
            return Ok(());
        }
        Some(Commands::Profile(profile_cmd)) => {
            handle_profile_command(profile_cmd)?;
            return Ok(());
        }
        Some(Commands::Wake(wake_cmd)) => {
            wake_cli::handle(wake_cmd)?;
            return Ok(());
        }
        #[cfg(feature = "speaker-fastdiar")]
        Some(Commands::Speaker(command)) => return speaker_cli::handle(command),
        #[cfg(feature = "tinyasr")]
        Some(Commands::Tinyasr(command)) => {
            use server::tinyasr_assets::{detector_for, languages, pack_for, pull};
            match command {
                TinyAsrCommand::List => {
                    println!("Code\tTinyLID\tPack");
                    for code in languages() {
                        let mode = detector_for(code).unwrap_or("-");
                        if let Some(pack) = pack_for(code) {
                            println!("{code}\t{mode}\t{pack}");
                        }
                    }
                }
                TinyAsrCommand::Pull { codes } => {
                    pull(&codes)?;
                    println!("Verified TinyASR assets for {}", codes.join(", "));
                }
            }
            return Ok(());
        }
        #[cfg(feature = "transcribe-cpp")]
        Some(Commands::Models(models_cmd)) => {
            handle_models_command(models_cmd)?;
            return Ok(());
        }
        None => {}
    }

    run_client(client).await
}

async fn handle_server_command(command: ServerCommand) -> Result<()> {
    match command {
        ServerCommand::Start(args) => start_server(args),
        ServerCommand::Restart(args) => restart_server(args),
        ServerCommand::Stop => stop_server(),
        ServerCommand::Status => check_server_status().await,
        ServerCommand::Management(args) => management_cli::run(args).await,
        ServerCommand::Run(args) => run_server(args).await,
    }
}

async fn handle_dictation_command(command: DictationCommand) -> Result<()> {
    match command {
        DictationCommand::Start(args) => start_dictation(&args),
        DictationCommand::Stop => stop_dictation(),
        DictationCommand::Status => check_dictation_status(),
        DictationCommand::SpeakerProbe { voqx, json } => {
            speaker_probe_cli::run(voqx.as_deref(), json).await
        }
        DictationCommand::Debug(args) => run_dictation_foreground(&args),
        DictationCommand::History(command) => handle_history_command(command),
    }
}

fn handle_history_command(command: HistoryCommand) -> Result<()> {
    use ears::dictation::audio_history;
    let config = AppConfig::load()?;
    let history = &config.dictation.audio_history;
    let dir = audio_history::history_dir(&history.path);
    match command {
        HistoryCommand::Path => {
            println!("{}", dir.display());
            println!(
                "retention: {}",
                if history.enabled {
                    "enabled"
                } else {
                    "disabled ([dictation.audio_history] enabled = false)"
                }
            );
        }
        HistoryCommand::List(args) => {
            let records = audio_history::load_records(&dir)?;
            for record in &records {
                if args.json {
                    println!("{}", serde_json::to_string(record)?);
                } else {
                    println!(
                        "{}  {}  {:>5.1}s  session {}  {}",
                        record.recorded_at,
                        record.id,
                        record.duration_secs,
                        &record.session_id[..8.min(record.session_id.len())],
                        record.replaced_transcript
                    );
                }
            }
            if !args.json {
                let bytes: u64 = records.iter().map(|r| r.bytes).sum();
                println!(
                    "{} utterance(s), {:.1} MB in {}",
                    records.len(),
                    bytes as f64 / 1_048_576.0,
                    dir.display()
                );
            }
        }
        HistoryCommand::AudioPath { id } => {
            println!("{}", audio_history::review_audio_path(&dir, &id)?.display());
        }
        HistoryCommand::Export(args) => {
            if args.out.join("manifest.jsonl").exists() {
                return Err(anyhow!("{} already contains an export", args.out.display()));
            }
            let count = audio_history::export(&dir, &args.out)?;
            println!(
                "exported {count} utterance(s) to {} (manifest.jsonl); records stay training_eligible=false until you decide otherwise",
                args.out.display()
            );
        }
        HistoryCommand::Purge(args) => {
            let filter = audio_history::PurgeFilter {
                all: args.all,
                before: args.before,
                session_id: args.session,
                id: args.id,
            };
            let removed = audio_history::purge(&dir, &filter)?;
            println!("deleted {} utterance(s) and their audio", removed.len());
        }
    }
    Ok(())
}

fn handle_dictionary_command(command: DictionaryCommand) -> Result<()> {
    match command {
        DictionaryCommand::List => list_dictionary(),
        DictionaryCommand::Add(args) => add_dictionary_entry(args),
        DictionaryCommand::Remove(args) => remove_dictionary_entry(args),
        DictionaryCommand::Test(args) => test_dictionary(args),
    }
}

#[cfg(feature = "transcribe-cpp")]
fn handle_models_command(command: ModelsCommand) -> Result<()> {
    use ears::server::catalog;
    match command {
        ModelsCommand::List => {
            println!(
                "{:<40} {:<28} {:<18} {:>7}  {}",
                "SLUG", "NAME", "LANGUAGES", "SIZE", "DESCRIPTION"
            );
            for m in catalog::load() {
                println!(
                    "{:<40} {:<28} {:<18} {:>6}M  {}",
                    m.slug, m.name, m.languages, m.default_size_mb, m.description
                );
            }
            eprintln!(
                "\nDownload with `ears models pull [query]` or point \
                 --transcribe-cpp-model at a slug (optionally slug@QUANT) or a .gguf path.\n\
                 Run `ears models refresh` to update this list."
            );
            Ok(())
        }
        ModelsCommand::Pull(args) => pull_model(args.query.as_deref()),
        ModelsCommand::Refresh => {
            let (url, count) = catalog::refresh()?;
            eprintln!("fetched {url}");
            println!(
                "updated catalog: {count} models -> {}",
                catalog::cache_path().display()
            );
            Ok(())
        }
    }
}

#[cfg(feature = "transcribe-cpp")]
fn pull_model(query: Option<&str>) -> Result<()> {
    use ears::server::catalog;

    let models = catalog::load();
    // An exact slug (or slug@QUANT) downloads directly; otherwise fuzzy-pick.
    let selected = match query {
        Some(q) if models.iter().any(|m| m.slug == q) || q.contains('@') => Some(q.to_string()),
        other => pick_model(&models, other)?,
    };
    let Some(spec) = selected else {
        eprintln!("nothing selected");
        return Ok(());
    };
    eprintln!("downloading {spec}...");
    let path = ears::server::transcribe_cpp::pull(&spec)?;
    println!("{}", path.display());
    eprintln!("cached {spec}");
    Ok(())
}

#[cfg(feature = "transcribe-cpp")]
fn model_row_line(m: &ears::server::catalog::CatalogModel) -> String {
    format!(
        "{:<40} {:<28} {:<18} {:>4}M  {}",
        m.slug, m.name, m.languages, m.default_size_mb, m.description
    )
}

/// Pick a model slug via fzf, falling back to a numbered prompt when fzf is
/// unavailable. Returns the chosen slug, or `None` if the user cancelled.
#[cfg(feature = "transcribe-cpp")]
fn pick_model(
    models: &[ears::server::catalog::CatalogModel],
    query: Option<&str>,
) -> Result<Option<String>> {
    use std::io::{Write, stdin};
    use std::process::{Command, Stdio};

    let lines: Vec<String> = models.iter().map(model_row_line).collect();

    // Try fzf first.
    let mut cmd = Command::new("fzf");
    cmd.arg("--prompt=model> ")
        .arg("--height=40%")
        .arg("--reverse")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    if let Some(q) = query {
        cmd.arg(format!("--query={q}"));
    }
    match cmd.spawn() {
        Ok(mut child) => {
            if let Some(mut child_stdin) = child.stdin.take() {
                child_stdin.write_all(lines.join("\n").as_bytes()).ok();
            }
            let output = child.wait_with_output().context("running fzf")?;
            if !output.status.success() {
                return Ok(None); // cancelled
            }
            let selection = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            return Ok(models
                .iter()
                .find(|m| model_row_line(m) == selection)
                .map(|m| m.slug.clone()));
        }
        Err(_) => {
            // fzf not installed: numbered prompt.
            eprintln!("(fzf not found - pick a number)");
            for (i, line) in lines.iter().enumerate() {
                eprintln!("{:>3}  {}", i + 1, line);
            }
            eprint!("model number: ");
            std::io::stderr().flush().ok();
            let mut buf = String::new();
            stdin().read_line(&mut buf).context("reading selection")?;
            let Ok(n) = buf.trim().parse::<usize>() else {
                return Ok(None);
            };
            Ok(n.checked_sub(1)
                .and_then(|i| models.get(i))
                .map(|m| m.slug.clone()))
        }
    }
}

fn primary_dictionary_path(config: &AppConfig) -> std::path::PathBuf {
    dictionary_paths(&config.replacement)
        .into_iter()
        .next()
        .unwrap_or_else(ears::replacement::default_dictionary_path)
}

fn handle_profile_command(command: ProfileCommand) -> Result<()> {
    use ears::profiles::ContextProfile;
    use ears::profiles::ProfileMatch;
    use ears::profiles::ProfilesConfig;
    use ears::profiles::profiles_path;

    match command {
        ProfileCommand::Prompt => {
            print!("{}", ears::profiles::agent_prompt(&profiles_path()));
            Ok(())
        }
        ProfileCommand::List => {
            let config = ProfilesConfig::load()?;
            println!("Profiles: {}", profiles_path().display());
            if config.profiles.is_empty() {
                println!("(none) - add one with: ears profile add <name> --bundle-id <id> ...");
                return Ok(());
            }
            println!("  {:4} {:16} {}", "PRIO", "NAME", "MATCH");
            for name in config.names_by_priority() {
                let profile = config.get(&name).expect("listed profile exists");
                println!(
                    "  {:4} {:16} {}",
                    profile.priority,
                    profile.name,
                    describe_profile_match(&profile.matcher)
                );
            }
            Ok(())
        }
        ProfileCommand::Show(args) => {
            let config = ProfilesConfig::load()?;
            let profile = config
                .get(&args.name)
                .ok_or_else(|| anyhow!("profile '{}' not found", args.name))?;
            let text = toml::to_string_pretty(profile)?;
            print!("{text}");
            Ok(())
        }
        ProfileCommand::Add(args) => {
            let insertion_mode = args
                .insertion_mode
                .as_deref()
                .map(|mode| mode.parse::<ears::dictation::InsertionMode>())
                .transpose()?;
            let profile = ContextProfile {
                name: args.name.clone(),
                priority: args.priority,
                matcher: ProfileMatch {
                    bundle_id: args.bundle_ids,
                    binary: args.binaries,
                    window_title: args.window_title,
                },
                dictionaries: args.dictionaries,
                language: args.language,
                insertion_mode,
            };
            if profile.matcher.is_empty() {
                return Err(anyhow!(
                    "profile needs at least one match rule (--bundle-id, --binary or --window-title)"
                ));
            }
            let mut config = ProfilesConfig::load()?;
            config.upsert(profile);
            config.save()?;
            println!(
                "saved profile '{}' to {}",
                args.name,
                profiles_path().display()
            );
            Ok(())
        }
        ProfileCommand::Remove(args) => {
            let mut config = ProfilesConfig::load()?;
            if !config.remove(&args.name) {
                return Err(anyhow!("profile '{}' not found", args.name));
            }
            config.save()?;
            println!("removed profile '{}'", args.name);
            Ok(())
        }
        ProfileCommand::Test(args) => {
            if args.delay > 0 {
                println!("sampling frontmost application in {}s...", args.delay);
                thread::sleep(Duration::from_secs(args.delay));
            }
            let Some(app) = ears::frontmost::frontmost_app() else {
                println!("frontmost application: unknown (detection unavailable on this platform)");
                return Ok(());
            };
            println!("frontmost application:");
            println!("  name:         {}", app.name.as_deref().unwrap_or("-"));
            println!(
                "  bundle id:    {}",
                app.bundle_id.as_deref().unwrap_or("-")
            );
            println!("  binary:       {}", app.binary.as_deref().unwrap_or("-"));
            println!(
                "  window title: {}",
                app.window_title.as_deref().unwrap_or("-")
            );
            let config = ProfilesConfig::load()?;
            let set = ears::profiles::ProfileSet::new(config)?;
            match set.resolve(&app) {
                Some(profile) => println!("resolved profile: {}", profile.name),
                None => println!("resolved profile: (default)"),
            }
            Ok(())
        }
    }
}

fn describe_profile_match(matcher: &ears::profiles::ProfileMatch) -> String {
    let mut parts = Vec::new();
    if !matcher.bundle_id.is_empty() {
        parts.push(format!("bundle={}", matcher.bundle_id.join("|")));
    }
    if !matcher.binary.is_empty() {
        parts.push(format!("binary={}", matcher.binary.join("|")));
    }
    if let Some(title) = &matcher.window_title {
        parts.push(format!("title=/{title}/"));
    }
    if parts.is_empty() {
        "(no rules)".to_string()
    } else {
        parts.join(" ")
    }
}

fn list_dictionary() -> Result<()> {
    let config = AppConfig::load()?;
    let path = primary_dictionary_path(&config);
    let dictionary = ReplacementDictionary::load_or_create(&path)?;
    println!("Dictionary: {}", path.display());
    for entry in dictionary.entries {
        println!("{}", entry.replace);
        for phrase in entry.phrases {
            println!("  - {}", phrase);
        }
    }
    Ok(())
}

fn add_dictionary_entry(args: DictionaryAddArgs) -> Result<()> {
    if args.phrases.is_empty() {
        return Err(anyhow!("at least one observed phrase is required"));
    }
    let config = AppConfig::load()?;
    let path = primary_dictionary_path(&config);
    let mut dictionary = ReplacementDictionary::load_or_create(&path)?;
    dictionary.add_entry(args.replacement.clone(), args.phrases);
    dictionary.save(&path)?;
    println!("updated {}", path.display());
    Ok(())
}

fn remove_dictionary_entry(args: DictionaryRemoveArgs) -> Result<()> {
    if args.replacement.is_none() && args.phrases.is_empty() {
        return Err(anyhow!(
            "provide --phrase to remove observed phrase(s), --replacement to remove an entry, or both to remove phrase(s) from one entry"
        ));
    }
    let config = AppConfig::load()?;
    let path = primary_dictionary_path(&config);
    let mut dictionary = ReplacementDictionary::load_or_create(&path)?;
    let removed = if args.phrases.is_empty() {
        dictionary.remove_replacement(args.replacement.as_deref().unwrap())
    } else {
        dictionary.remove_phrases(args.phrases, args.replacement.as_deref())
    };
    dictionary.save(&path)?;
    println!("removed {removed} item(s) from {}", path.display());
    Ok(())
}

fn test_dictionary(args: DictionaryTestArgs) -> Result<()> {
    let config = AppConfig::load()?;
    let text = args.text.join(" ");
    let engine = ReplacementEngine::from_config(&config.replacement)?;
    println!("{}", engine.replace(&text));
    Ok(())
}

fn run_dictation_foreground(args: &DictationStartArgs) -> Result<()> {
    let exe = std::env::current_exe()?;
    let exe_dir = exe.parent().context("failed to get exe directory")?;
    let dictation_bin = exe_dir.join("ears-dictation");

    let mut cmd = ProcessCommand::new(&dictation_bin);
    append_dictation_args(&mut cmd, args);

    let status = cmd.status().context("failed to run ears-dictation")?;

    if !status.success() {
        return Err(anyhow!("ears-dictation exited with error"));
    }

    Ok(())
}

fn start_server(args: ServerStartArgs) -> Result<()> {
    let pid = spawn_server_process(&args)?;

    print!("ears server starting (pid {})...", pid);
    io::stdout().flush().ok();

    let config = AppConfig::load()?;
    let ready = wait_for_server_ready(
        config.server.websocket_port,
        30,
        Duration::from_millis(500),
        true,
    );
    report_server_ready(pid, ready);
    Ok(())
}

async fn check_server_status() -> Result<()> {
    let config = AppConfig::load()?;

    match server::read_pid_file()? {
        Some(pid) => {
            if server::is_process_alive(pid) {
                println!("ears server is running (pid {})", pid);

                if is_server_port_open(config.server.websocket_port) {
                    println!(
                        "server is accepting connections on port {}",
                        config.server.websocket_port
                    );
                    let (engine, offers) = probe_server_engines(config.server.websocket_port).await;
                    if let Some(engine) = engine.as_deref() {
                        let label = offers
                            .iter()
                            .find(|(id, _)| id == engine)
                            .and_then(|(_, label)| label.as_deref());
                        match label {
                            Some(label) => println!("engine: {engine} (model: {label})"),
                            None => println!("engine: {engine}"),
                        }
                    }
                    if !offers.is_empty() {
                        let list = offers
                            .iter()
                            .map(|(id, label)| match label {
                                Some(label) => format!("{id} ({label})"),
                                None => id.clone(),
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        println!("available engines: {list}");
                    }
                } else {
                    println!(
                        "server process exists but not accepting connections (may be loading model)"
                    );
                }
            } else {
                println!("ears server is not running (stale pid file exists)");
            }
        }
        None => {
            println!("ears server is not running");
        }
    }

    Ok(())
}

/// One engine a status probe saw: id, and the model label when advertised.
type EngineSummary = (String, Option<String>);

/// Fold one server message into the status probe's summary. Engine ids come
/// from `status`, the loaded engines and their model labels from
/// `capabilities`; older servers send neither and the summary stays empty.
fn fold_server_message(
    value: &serde_json::Value,
    engine: &mut Option<String>,
    offers: &mut Vec<EngineSummary>,
) {
    match value["type"].as_str() {
        Some("status") => {
            if let Some(engine_id) = value["engine"].as_str() {
                *engine = Some(engine_id.to_owned());
            }
        }
        Some("capabilities") => {
            if let Some(list) = value["engines"].as_array() {
                *offers = list
                    .iter()
                    .filter_map(|offer| {
                        let id = offer["id"].as_str()?.to_owned();
                        let label = offer["label"].as_str().map(str::to_owned);
                        Some((id, label))
                    })
                    .collect();
            }
        }
        _ => {}
    }
}

/// Ask the running server what it actually loaded. The server announces its
/// engines on every connection; `getstatus` names the session's engine. A
/// probe must never hang status on a wedged server, hence the hard deadline.
async fn probe_server_engines(port: u16) -> (Option<String>, Vec<EngineSummary>) {
    let probe = async {
        use futures::{SinkExt, StreamExt};
        let (mut client, _) = connect_async(format!("ws://127.0.0.1:{port}/")).await?;
        client
            .send(tokio_tungstenite::tungstenite::Message::text(
                r#"{"type":"getstatus"}"#,
            ))
            .await?;
        let mut engine = None;
        let mut offers = Vec::new();
        while engine.is_none() || offers.is_empty() {
            let received =
                tokio::time::timeout(std::time::Duration::from_secs(2), client.next()).await;
            let Ok(Some(Ok(tokio_tungstenite::tungstenite::Message::Text(text)))) = received else {
                break;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            fold_server_message(&value, &mut engine, &mut offers);
            if engine.is_some() && !offers.is_empty() {
                break;
            }
        }
        Ok::<_, anyhow::Error>((engine, offers))
    };
    match tokio::time::timeout(std::time::Duration::from_secs(3), probe).await {
        Ok(summary) => summary.unwrap_or_else(|_| (None, Vec::new())),
        Err(_) => (None, Vec::new()),
    }
}

fn restart_server(args: ServerStartArgs) -> Result<()> {
    println!("restarting ears server...");
    stop_server_process(false)?;
    start_server(args)
}

fn stop_server() -> Result<()> {
    stop_server_process(true)
}

fn stop_server_process(stop_local_dictation: bool) -> Result<()> {
    match server::read_pid_file()? {
        Some(pid) => {
            if server::is_process_alive(pid) {
                #[cfg(unix)]
                unsafe {
                    if kill(pid, SIGTERM) != 0 {
                        return Err(io::Error::last_os_error())
                            .context("failed to send SIGTERM to ears server");
                    }
                }

                #[cfg(not(unix))]
                {
                    return Err(anyhow!(
                        "stopping the server is currently supported only on unix platforms"
                    ));
                }

                for _ in 0..50 {
                    if !server::is_process_alive(pid) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            } else {
                println!(
                    "No running server found for PID {} (removing stale pid file).",
                    pid
                );
            }

            server::remove_pid_file()?;
            println!("ears server stopped.");
        }
        None => {
            println!("ears server is not running.");
        }
    }

    // A normal stop terminates dictation connected to this local server.
    // A restart deliberately leaves it alive: its reconnect loop will attach
    // to the newly started server and preserve the user's dictation state.
    if stop_local_dictation && let (Some(dictation_pid), dictation_url) = read_dictation_pid_info()?
    {
        if server::is_process_alive(dictation_pid) {
            let is_local = match dictation_url.as_deref() {
                Some(url) => {
                    let lower = url.to_lowercase();
                    lower.contains("localhost")
                        || lower.contains("127.0.0.1")
                        || lower.contains("0.0.0.0")
                        || lower.contains("::1")
                }
                // Legacy pid file without URL -- assume local
                None => true,
            };

            if is_local {
                println!(
                    "stopping associated dictation process (pid {})...",
                    dictation_pid
                );
                #[cfg(unix)]
                unsafe {
                    let _ = kill(dictation_pid, SIGTERM);
                }

                for _ in 0..50 {
                    if !server::is_process_alive(dictation_pid) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }

                let _ = std::fs::remove_file(get_dictation_pid_file());
                println!("ears dictation stopped.");
            } else {
                println!(
                    "ears dictation (pid {}) is connected to remote server {}, leaving it running.",
                    dictation_pid,
                    dictation_url.as_deref().unwrap_or("unknown")
                );
            }
        }
    }

    Ok(())
}

async fn run_server(args: ServerStartArgs) -> Result<()> {
    let options = build_server_options(&args)?;
    server::run(options).await
}

fn append_server_args(cmd: &mut ProcessCommand, args: &ServerStartArgs) {
    if let Some(bind) = &args.bind {
        cmd.arg("--bind").arg(bind);
    }
    if let Some(engine) = args.engine {
        cmd.arg("--engine").arg(engine.as_str());
    }
    if args.cpu {
        cmd.arg("--cpu");
    }
    if args.timestamps {
        cmd.arg("--timestamps");
    }
    if args.vad {
        cmd.arg("--vad");
    }
    if let Some(ms) = args.boundary_vad_hangover_ms {
        cmd.arg("--boundary-vad-hangover-ms").arg(ms.to_string());
    }
    cmd.arg("--max-sessions").arg(args.max_sessions.to_string());
    #[cfg(feature = "tinyasr")]
    for (flag, value) in [
        ("--tinyasr-model-dir", &args.tinyasr.model_dir),
        ("--tinyasr-lang", &args.tinyasr.language),
        ("--tinyasr-cohere-model", &args.tinyasr.cohere_model),
    ] {
        if let Some(value) = value {
            cmd.arg(flag).arg(value);
        }
    }
    #[cfg(feature = "moonshine")]
    if args.moonshine_adaptive_gain {
        cmd.arg("--moonshine-adaptive-gain");
    }
    #[cfg(feature = "moonshine")]
    if let Some(model) = &args.moonshine_model {
        cmd.arg("--moonshine-model").arg(model);
    }
    #[cfg(feature = "parakeet-rs")]
    {
        if let Some(model) = &args.parakeet_rs_model {
            cmd.arg("--parakeet-rs-model").arg(model);
        }
        if let Some(lang) = &args.parakeet_rs_lang {
            cmd.arg("--parakeet-rs-lang").arg(lang);
        }
        if let Some(n) = args.parakeet_rs_threads {
            cmd.arg("--parakeet-rs-threads").arg(n.to_string());
        }
    }
    #[cfg(feature = "parakeet-tdt")]
    {
        if let Some(model) = &args.parakeet_tdt_model {
            cmd.arg("--parakeet-tdt-model").arg(model);
        }
        if let Some(ms) = args.parakeet_tdt_interim_ms {
            cmd.arg("--parakeet-tdt-interim-ms").arg(ms.to_string());
        }
        if let Some(n) = args.parakeet_tdt_instances {
            cmd.arg("--parakeet-tdt-instances").arg(n.to_string());
        }
        if let Some(n) = args.parakeet_tdt_threads {
            cmd.arg("--parakeet-tdt-threads").arg(n.to_string());
        }
    }
    #[cfg(feature = "transcribe-cpp")]
    {
        if let Some(model) = &args.transcribe_cpp_model {
            cmd.arg("--transcribe-cpp-model").arg(model);
        }
        if let Some(lang) = &args.transcribe_cpp_lang {
            cmd.arg("--transcribe-cpp-lang").arg(lang);
        }
    }
}

fn build_server_options(args: &ServerStartArgs) -> Result<server::ServerOptions> {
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
        .unwrap_or_else(|| format!("0.0.0.0:{}", config.server.websocket_port));

    let mut transcription = TranscriptionOptions::default();
    transcription.timestamps = args.timestamps;
    transcription.vad = args.vad;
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

async fn run_client(args: ClientArgs) -> Result<()> {
    if args.list_devices {
        return audio::list_audio_devices();
    }

    if let Some(file_path) = &args.file {
        return transcribe_file(file_path, &args).await;
    }

    let config = AppConfig::load()?;
    let server_url = args
        .server
        .clone()
        .unwrap_or_else(|| format!("ws://127.0.0.1:{}/", config.server.websocket_port));

    let should_autostart = args.server.is_none();
    let (ws_stream, _) = match connect_async(&server_url).await {
        Ok(result) => result,
        Err(err) => {
            let connect_err = anyhow!(err).context(format!("failed to connect to {}", server_url));
            if should_autostart {
                eprintln!(
                    "No local server detected at {}. Starting one now...",
                    server_url
                );
                let ready = ensure_server_running(&config)?;
                if !ready {
                    eprintln!("Server is still loading, trying to connect anyway...");
                }
                connect_async(&server_url)
                    .await
                    .map_err(|err| anyhow!(err))
                    .with_context(|| format!("failed to connect to {}", server_url))?
            } else {
                return Err(connect_err);
            }
        }
    };

    if atty::is(atty::Stream::Stdout) {
        eprintln!("Tip: for system-wide dictation, run `ears dictation start`.");
    }

    let (audio_tx, audio_rx) = unbounded::<Vec<f32>>();
    let device_index = args.device;
    if args.verbose {
        eprintln!("Connected to server at {}", server_url);
    }
    let (mut ws_writer, mut ws_reader) = ws_stream.split();

    let (writer_tx, mut writer_rx) = mpsc::unbounded_channel::<WriterCommand>();

    let lang_to_send = args.lang.clone();
    let use_opus = args.codec.eq_ignore_ascii_case("opus");
    let writer_handle = tokio::spawn(async move {
        if let Some(lang) = lang_to_send {
            let set_lang_cmd = json!({ "type": "setlanguage", "lang": lang }).to_string();
            if ws_writer.send(Message::text(set_lang_cmd)).await.is_err() {
                eprintln!("Failed to send language change command");
            }
        }
        if use_opus {
            let cmd = json!({ "type": "setcodec", "codec": "opus" }).to_string();
            if ws_writer.send(Message::text(cmd)).await.is_err() {
                eprintln!("Failed to send codec command");
            }
        }

        let mut should_close = false;
        while let Some(cmd) = writer_rx.recv().await {
            match cmd {
                WriterCommand::Audio(bytes) => {
                    if should_close {
                        continue;
                    }
                    if ws_writer.send(Message::binary(bytes)).await.is_err() {
                        break;
                    }
                }
                WriterCommand::Stop => {
                    let _ = ws_writer
                        .send(Message::text(json!({ "type": "stop" }).to_string()))
                        .await;
                    should_close = true;
                }
                WriterCommand::Close => {
                    break;
                }
            }
        }
        let _ = ws_writer.close().await;
    });

    let mut opus_encoder = if use_opus {
        Some(kaudio::ogg_opus::Encoder::new(24_000).context("failed to create opus encoder")?)
    } else {
        None
    };
    let audio_writer = writer_tx.clone();
    thread::spawn(move || {
        if let Some(enc) = opus_encoder.as_ref() {
            let _ = audio_writer.send(WriterCommand::Audio(enc.header_data().to_vec()));
        }
        while let Ok(chunk) = audio_rx.recv() {
            let bytes = match opus_encoder.as_mut() {
                Some(enc) => match enc.encode_page(&chunk) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        eprintln!("opus encode failed: {err}");
                        break;
                    }
                },
                None => encode_chunk(&chunk),
            };
            if bytes.is_empty() {
                continue;
            }
            if audio_writer.send(WriterCommand::Audio(bytes)).is_err() {
                break;
            }
        }
    });

    thread::spawn(move || {
        if let Err(err) = audio::start_audio_capture(audio_tx, device_index) {
            eprintln!("Audio capture error: {err}");
        }
    });

    let mut printed_live = false;
    let mut final_result: Option<(String, Vec<WordTimestamp>)> = None;
    let vad_timeout = args.vad.map(|seconds| Duration::from_secs_f64(seconds));
    let (silence_tx, mut silence_rx) = mpsc::unbounded_channel::<()>();
    let mut vad_timeout_triggered = false;
    let mut stop_requested = false;

    'client: loop {
        let timeout_future = async {
            if vad_timeout.is_some() {
                silence_rx.recv().await
            } else {
                std::future::pending().await
            }
        };

        let final_timeout = if stop_requested {
            tokio::time::sleep(Duration::from_secs(5))
        } else {
            tokio::time::sleep(Duration::from_secs(3600))
        };

        tokio::select! {
            _ = final_timeout => {
                if stop_requested {
                    eprintln!("Timeout waiting for Final message from server");
                    let _ = writer_tx.send(WriterCommand::Close);
                    break;
                }
            }
            _ = tokio::signal::ctrl_c() => {
                if stop_requested {
                    if args.verbose {
                        eprintln!("Force quit");
                    }
                    let _ = writer_tx.send(WriterCommand::Close);
                    break;
                }
                stop_requested = true;
                let _ = writer_tx.send(WriterCommand::Stop);
            }
            _ = timeout_future => {
                if args.verbose {
                    eprintln!("VAD timeout reached, stopping...");
                }
                vad_timeout_triggered = true;
                stop_requested = true;
                let _ = writer_tx.send(WriterCommand::Stop);
            }
            maybe_msg = ws_reader.next() => {
                match maybe_msg {
                    Some(Ok(Message::Text(payload))) => {
                        if args.verbose {
                            eprintln!("Received message: {}", payload);
                        }
                        if let Ok(event) = serde_json::from_str::<WebSocketMessage>(&payload) {
                            match event {
                                WebSocketMessage::Word { word, end_time, .. } => {
                                    if let Some(timeout_duration) = vad_timeout {
                                        let silence_notifier = silence_tx.clone();
                                        tokio::spawn(async move {
                                            tokio::time::sleep(timeout_duration).await;
                                            let _ = silence_notifier.send(());
                                        });
                                    }
                                    if !args.timestamps && end_time.is_none() {
                                        print!(" {}", word);
                                        io::stdout().flush().ok();
                                        printed_live = true;
                                    }
                                }
                                WebSocketMessage::Final { text, words } => {
                                    final_result = Some((text, words));
                                    let _ = writer_tx.send(WriterCommand::Close);
                                    break 'client;
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        if args.verbose {
                            eprintln!("WebSocket connection closed");
                        }
                        let _ = writer_tx.send(WriterCommand::Close);
                        break 'client;
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = writer_tx.send(WriterCommand::Stop);
    let _ = writer_handle.await;

    if let Some((text, words)) = final_result {
        if args.timestamps {
            for word in words {
                if let Some(end_time) = word.end_time {
                    println!("[{:.2}-{:.2}] {}", word.start_time, end_time, word.word);
                } else {
                    println!("[{:.2}-     ] {}", word.start_time, word.word);
                }
            }
        } else {
            if printed_live {
                println!();
            }
            println!("{text}");
        }
    } else {
        if vad_timeout_triggered {
            eprintln!("\nVAD timeout reached");
        } else {
            eprintln!("\nNo transcription received from server.");
        }
    }

    Ok(())
}

enum WriterCommand {
    Audio(Vec<u8>),
    Stop,
    Close,
}

async fn transcribe_file(file_path: &str, args: &ClientArgs) -> Result<()> {
    use ears::kaudio;
    use std::io::Read;

    let (pcm, sample_rate) = if file_path == "-" {
        eprintln!("Reading audio from stdin...");
        let mut buffer = Vec::new();
        io::stdin()
            .read_to_end(&mut buffer)
            .context("Failed to read from stdin")?;

        let temp_file = std::env::temp_dir().join("ears_stdin_audio");
        std::fs::write(&temp_file, &buffer).context("Failed to write temp file")?;

        let result = kaudio::pcm_decode(&temp_file).context("Failed to decode audio from stdin");

        let _ = std::fs::remove_file(&temp_file);
        result?
    } else {
        eprintln!("Loading audio file: {}", file_path);
        kaudio::pcm_decode(file_path)
            .with_context(|| format!("Failed to load audio file: {}", file_path))?
    };

    eprintln!(
        "Sample rate: {}, samples: {}, duration: {:.2}s",
        sample_rate,
        pcm.len(),
        pcm.len() as f64 / sample_rate as f64
    );

    let pcm = if sample_rate != 24_000 {
        eprintln!("Resampling from {}Hz to 24000Hz", sample_rate);
        kaudio::resample(&pcm, sample_rate as usize, 24_000)?
    } else {
        pcm
    };

    let config = AppConfig::load()?;
    let server_url = args
        .server
        .clone()
        .unwrap_or_else(|| format!("ws://127.0.0.1:{}/", config.server.websocket_port));

    let (ws_stream, _) = connect_async(&server_url)
        .await
        .with_context(|| format!("Failed to connect to {}", server_url))?;

    if args.verbose {
        eprintln!("Connected to server at {}", server_url);
    }

    let (mut ws_writer, mut ws_reader) = ws_stream.split();
    let (writer_tx, mut writer_rx) = mpsc::unbounded_channel::<WriterCommand>();

    let lang_to_send = args.lang.clone();
    let use_opus = args.codec.eq_ignore_ascii_case("opus");
    let writer_handle = tokio::spawn(async move {
        if let Some(lang) = lang_to_send {
            let set_lang_cmd = json!({ "type": "setlanguage", "lang": lang }).to_string();
            if ws_writer.send(Message::text(set_lang_cmd)).await.is_err() {
                eprintln!("Failed to send language change command");
            }
        }
        if use_opus {
            let cmd = json!({ "type": "setcodec", "codec": "opus" }).to_string();
            if ws_writer.send(Message::text(cmd)).await.is_err() {
                eprintln!("Failed to send codec command");
            }
        }

        while let Some(cmd) = writer_rx.recv().await {
            match cmd {
                WriterCommand::Audio(bytes) => {
                    if ws_writer.send(Message::binary(bytes)).await.is_err() {
                        break;
                    }
                }
                WriterCommand::Stop => {
                    let _ = ws_writer
                        .send(Message::text(json!({ "type": "stop" }).to_string()))
                        .await;
                }
                WriterCommand::Close => {
                    break;
                }
            }
        }
        let _ = ws_writer.close().await;
    });

    eprintln!("Streaming audio to server...");
    let mut opus_encoder = if use_opus {
        let enc =
            kaudio::ogg_opus::Encoder::new(24_000).context("failed to create opus encoder")?;
        let _ = writer_tx.send(WriterCommand::Audio(enc.header_data().to_vec()));
        Some(enc)
    } else {
        None
    };
    let chunk_size = 1920;
    for chunk in pcm.chunks(chunk_size) {
        let bytes = match opus_encoder.as_mut() {
            Some(enc) => match enc.encode_page(chunk) {
                Ok(bytes) => bytes,
                Err(err) => {
                    eprintln!("opus encode failed: {err}");
                    break;
                }
            },
            None => encode_chunk(chunk),
        };
        if bytes.is_empty() {
            continue;
        }
        if writer_tx.send(WriterCommand::Audio(bytes)).is_err() {
            break;
        }
    }
    if let Some(enc) = opus_encoder.as_mut() {
        // Flush the sub-frame tail with one frame of silence.
        if let Ok(bytes) = enc.encode_page(&vec![0.0f32; 960]) {
            if !bytes.is_empty() {
                let _ = writer_tx.send(WriterCommand::Audio(bytes));
            }
        }
    }

    let _ = writer_tx.send(WriterCommand::Stop);

    let mut final_result: Option<(String, Vec<WordTimestamp>)> = None;
    // File audio is sent faster than real time, but the server may still need
    // roughly the file duration to drain its inference queue (especially on
    // CPU or during model warm-up). A fixed 10 s timeout truncated results.
    let timeout_duration = Duration::from_secs_f64(pcm.len() as f64 / 24_000.0 + 10.0);

    let timeout = tokio::time::sleep(timeout_duration);
    tokio::pin!(timeout);

    loop {
        tokio::select! {
            _ = &mut timeout => {
                eprintln!("Timeout waiting for transcription result");
                break;
            }
            maybe_msg = ws_reader.next() => {
                match maybe_msg {
                    Some(Ok(Message::Text(payload))) => {
                        if args.verbose {
                            eprintln!("Received: {}", payload);
                        }
                        if let Ok(event) = serde_json::from_str::<WebSocketMessage>(&payload) {
                            match event {
                                WebSocketMessage::Word { word, start_time, end_time } => {
                                    if args.timestamps {
                                        if let Some(end) = end_time {
                                            println!("[{:.2}-{:.2}] {}", start_time, end, word);
                                        } else {
                                            println!("[{:.2}-     ] {}", start_time, word);
                                        }
                                    } else if !args.verbose {
                                        print!(" {}", word);
                                        io::stdout().flush().ok();
                                    }
                                }
                                WebSocketMessage::Final { text, words } => {
                                    final_result = Some((text, words));
                                    let _ = writer_tx.send(WriterCommand::Close);
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        if args.verbose {
                            eprintln!("WebSocket closed");
                        }
                        let _ = writer_tx.send(WriterCommand::Close);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = writer_handle.await;

    if let Some((text, words)) = final_result {
        if !args.timestamps {
            println!("\n{}", text);
        }
        if args.verbose {
            eprintln!("Transcription complete: {} words", words.len());
        }
    } else {
        eprintln!("No transcription received from server");
    }

    Ok(())
}

fn encode_chunk(chunk: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(chunk.len() * 4);
    for sample in chunk {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn spawn_server_process(args: &ServerStartArgs) -> Result<u32> {
    // Fail here, not in a detached child whose log nobody reads.
    EngineArg::default_engine(args.engine)?;
    if let Some(pid) = server::read_pid_file()? {
        if server::is_process_alive(pid) {
            return Err(anyhow!("ears server already running (pid {})", pid));
        }
        server::remove_pid_file()?;
    }

    let mut cmd = ProcessCommand::new(std::env::current_exe()?);
    cmd.arg("server").arg("run");
    append_server_args(&mut cmd, args);
    cmd.stdin(Stdio::null());

    // Capture server logs to a file. Without this the engine threads
    // print every error to stderr which is then discarded, making engine
    // stalls completely invisible (see trx-sm3r). Falls back to null if the
    // log file cannot be opened so server startup is never blocked.
    let log_path = get_server_log_file();
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
    {
        Ok(log_file) => {
            let log_file_err = log_file
                .try_clone()
                .context("failed to clone server log file handle")?;
            cmd.stdout(Stdio::from(log_file));
            cmd.stderr(Stdio::from(log_file_err));
        }
        Err(err) => {
            eprintln!(
                "warning: could not open server log at {}: {} (server logs will be lost)",
                log_path.display(),
                err
            );
            cmd.stdout(Stdio::null());
            cmd.stderr(Stdio::null());
        }
    }

    let child = cmd.spawn().context("failed to spawn ears server process")?;
    Ok(child.id())
}

fn ensure_server_running(config: &AppConfig) -> Result<bool> {
    if let Some(pid) = server::read_pid_file()? {
        if server::is_process_alive(pid) {
            let ready = wait_for_server_ready(
                config.server.websocket_port,
                30,
                Duration::from_millis(500),
                false,
            );
            return Ok(ready);
        }
        server::remove_pid_file()?;
    }

    let pid = spawn_server_process(&ServerStartArgs::default())?;
    print!("ears server starting (pid {})...", pid);
    io::stdout().flush().ok();

    let ready = wait_for_server_ready(
        config.server.websocket_port,
        30,
        Duration::from_millis(500),
        true,
    );
    report_server_ready(pid, ready);

    Ok(ready)
}

fn report_server_ready(pid: u32, ready: bool) {
    if ready {
        println!("\rears server started (pid {}) and ready", pid);
    } else {
        println!("\rears server started (pid {}) but not yet ready", pid);
        println!("server may still be loading the model - try connecting in a few seconds");
    }
}

fn is_server_port_open(port: u16) -> bool {
    std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn wait_for_server_ready(
    port: u16,
    max_attempts: usize,
    poll_interval: Duration,
    show_progress: bool,
) -> bool {
    for attempt in 0..max_attempts {
        if is_server_port_open(port) {
            return true;
        }
        if show_progress && attempt % 2 == 1 {
            print!(".");
            io::stdout().flush().ok();
        }
        thread::sleep(poll_interval);
    }
    false
}

fn get_dictation_pid_file() -> std::path::PathBuf {
    let state_dir = if let Ok(xdg_state) = std::env::var("XDG_STATE_HOME") {
        if !xdg_state.is_empty() {
            std::path::PathBuf::from(xdg_state)
        } else {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            std::path::PathBuf::from(home).join(".local/state")
        }
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home).join(".local/state")
    };
    state_dir.join("ears").join("dictation.pid")
}

fn get_dictation_log_file() -> std::path::PathBuf {
    let state_dir = if let Ok(xdg_state) = std::env::var("XDG_STATE_HOME") {
        if !xdg_state.is_empty() {
            std::path::PathBuf::from(xdg_state)
        } else {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            std::path::PathBuf::from(home).join(".local/state")
        }
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home).join(".local/state")
    };
    state_dir.join("ears").join("dictation.log")
}

fn get_server_log_file() -> std::path::PathBuf {
    let state_dir = if let Ok(xdg_state) = std::env::var("XDG_STATE_HOME") {
        if !xdg_state.is_empty() {
            std::path::PathBuf::from(xdg_state)
        } else {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            std::path::PathBuf::from(home).join(".local/state")
        }
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home).join(".local/state")
    };
    state_dir.join("ears").join("server.log")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[cfg(feature = "moonshine")]
    #[test]
    fn server_only_forwards_moonshine_gain_on_request() {
        for enabled in [false, true] {
            let args = ServerStartArgs {
                moonshine_adaptive_gain: enabled,
                ..Default::default()
            };
            let mut cmd = ProcessCommand::new("ears");
            append_server_args(&mut cmd, &args);
            assert_eq!(
                cmd.get_args().any(|arg| arg == "--moonshine-adaptive-gain"),
                enabled
            );
        }
    }

    #[test]
    fn status_probe_folds_status_engine_and_capability_labels() {
        let mut engine = None;
        let mut offers = Vec::new();
        fold_server_message(
            &serde_json::json!({"type":"enginechanged","engine":"parakeet-rs"}),
            &mut engine,
            &mut offers,
        );
        // The engine of record comes from status, not from the announcement.
        assert_eq!(engine, None);
        fold_server_message(
            &serde_json::json!({"type":"capabilities","engines":[
                {"id":"parakeet-rs","label":"nemotron-3.5-asr-streaming-0.6b-onnx"},
                {"id":"transcribe-cpp","label":"Voxtral-Mini-4B-Realtime-2602-Q8_0"}
            ]}),
            &mut engine,
            &mut offers,
        );
        fold_server_message(
            &serde_json::json!({"type":"status","paused":false,"vad":false,
                "timestamps":false,"vad_timeout":null,"engine":"parakeet-rs",
                "engines":[{"id":"parakeet-rs","label":"nemotron-3.5"}]}),
            &mut engine,
            &mut offers,
        );
        assert_eq!(engine.as_deref(), Some("parakeet-rs"));
        assert_eq!(
            offers,
            vec![
                (
                    "parakeet-rs".into(),
                    Some("nemotron-3.5-asr-streaming-0.6b-onnx".into())
                ),
                (
                    "transcribe-cpp".into(),
                    Some("Voxtral-Mini-4B-Realtime-2602-Q8_0".into())
                ),
            ]
        );
        // Unrelated and malformed messages never poison the probe.
        fold_server_message(
            &serde_json::json!({"type":"word","word":"x"}),
            &mut engine,
            &mut offers,
        );
        fold_server_message(&serde_json::json!({}), &mut engine, &mut offers);
        assert_eq!(engine.as_deref(), Some("parakeet-rs"));
        assert_eq!(offers.len(), 2);
    }

    #[test]
    fn wait_for_server_ready_detects_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let port = listener.local_addr().expect("local addr").port();
        assert!(wait_for_server_ready(
            port,
            10,
            Duration::from_millis(10),
            false
        ));
    }

    #[test]
    fn wait_for_server_ready_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        assert!(!wait_for_server_ready(
            port,
            5,
            Duration::from_millis(10),
            false
        ));
    }

    #[test]
    fn server_restart_accepts_server_start_args() {
        let mut argv = vec!["ears", "server", "restart"];
        let engine = EngineArg::ALL.first().copied();
        if let Some(engine) = engine {
            argv.extend(["--engine", engine.as_str()]);
        }
        argv.extend(["--max-sessions", "3", "--cpu", "--timestamps"]);
        let cli = Cli::try_parse_from(argv).expect("restart should accept server start arguments");

        let Some(Commands::Server(ServerCommand::Restart(args))) = cli.command else {
            panic!("expected server restart command");
        };
        assert_eq!(args.engine, engine);
        assert_eq!(args.max_sessions, 3);
        assert!(args.cpu);
        assert!(args.timestamps);
    }

    #[test]
    fn removed_kyutai_server_flags_are_rejected() {
        for argv in [
            ["ears", "server", "start", "--engine", "kyutai"].as_slice(),
            ["ears", "server", "start", "--hf-repo", "example/model"].as_slice(),
            ["ears", "server", "start", "--with-kyutai"].as_slice(),
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    #[cfg(feature = "tinyasr")]
    #[test]
    fn tinyasr_restart_forwards_flags_and_merges_file_settings() {
        let flags = [
            "--engine",
            "tinyasr",
            "--tinyasr-lang",
            "auto:de,en,fr",
            "--tinyasr-cohere-model",
            "nano.gguf",
            "--boundary-vad-hangover-ms",
            "300",
        ];
        let cli =
            Cli::try_parse_from(["ears", "server", "restart"].into_iter().chain(flags)).unwrap();
        let Some(Commands::Server(ServerCommand::Restart(args))) = cli.command else {
            panic!("expected restart");
        };
        let file: ears::config::TinyAsrConfig =
            toml::from_str("language='ja'\nmodel_dir='/offline'").unwrap();
        let merged = args.tinyasr.with_defaults(&file);
        assert_eq!(merged.language.as_deref(), Some("auto:de,en,fr"));
        assert_eq!(merged.model_dir.as_deref(), Some("/offline"));
        assert_eq!(merged.cohere_model.as_deref(), Some("nano.gguf"));
        let mut cmd = ProcessCommand::new("ears");
        append_server_args(&mut cmd, &args);
        let argv = cmd
            .get_args()
            .map(|s| s.to_str().unwrap())
            .collect::<Vec<_>>();
        for pair in flags.chunks_exact(2) {
            assert!(argv.windows(2).any(|p| p == pair));
        }
        assert_eq!(
            EngineArg::TinyAsr.boundary_hangover_ms(args.boundary_vad_hangover_ms),
            300
        );
        assert_eq!(EngineArg::TinyAsr.boundary_hangover_ms(None), 1600);
    }

    #[cfg(all(feature = "tinyasr", feature = "parakeet-rs"))]
    #[test]
    fn fresh_servers_prefer_tinyasr_while_preserving_nemotron_settings() {
        let mut config = AppConfig::default();
        let resolve = |c: &AppConfig, requested| {
            EngineArg::default_engine(requested).unwrap().local_default(
                requested,
                &c.tinyasr,
                &c.parakeet_rs,
                false,
            )
        };
        assert_eq!(resolve(&config, None), EngineArg::TinyAsr);
        config.parakeet_rs.model_dir = Some("model".into());
        assert_eq!(resolve(&config, None), EngineArg::ParakeetRs);
        assert_eq!(
            resolve(&config, Some(EngineArg::TinyAsr)),
            EngineArg::TinyAsr
        );
        config.tinyasr.language = Some("de".into());
        assert_eq!(resolve(&config, None), EngineArg::TinyAsr);
        assert_eq!(
            resolve(&config, Some(EngineArg::ParakeetRs)),
            EngineArg::ParakeetRs
        );
    }

    #[test]
    fn server_start_args_defaults_match_expected() {
        let args = ServerStartArgs::default();
        assert_eq!(args.engine, None);
        assert_eq!(
            EngineArg::default_engine(args.engine).ok(),
            EngineArg::DEFAULT
        );
        let cli = Cli::try_parse_from(["ears", "server", "restart"]).unwrap();
        let Some(Commands::Server(ServerCommand::Restart(parsed))) = cli.command else {
            panic!("expected server restart command");
        };
        assert_eq!(parsed.engine, args.engine, "CLI and struct defaults agree");
        assert_eq!(args.max_sessions, 8);
        assert!(!args.cpu);
        assert!(!args.timestamps);
        assert!(!args.vad);
    }
}

/// Read the dictation PID file. Returns (pid, optional server URL).
/// The file format is either just a PID (legacy) or PID\nURL.
fn read_dictation_pid_info() -> Result<(Option<i32>, Option<String>)> {
    let pid_file = get_dictation_pid_file();
    if !pid_file.exists() {
        return Ok((None, None));
    }
    let contents = std::fs::read_to_string(&pid_file)?;
    let mut lines = contents.lines();
    let pid = lines.next().and_then(|s| s.trim().parse::<i32>().ok());
    let url = lines
        .next()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    Ok((pid, url))
}

fn read_dictation_pid() -> Result<Option<i32>> {
    let (pid, _) = read_dictation_pid_info()?;
    Ok(pid)
}

fn start_dictation(args: &DictationStartArgs) -> Result<()> {
    if let Some(pid) = read_dictation_pid()? {
        if server::is_process_alive(pid) {
            return Err(anyhow!("ears dictation already running (pid {})", pid));
        }
        let _ = std::fs::remove_file(get_dictation_pid_file());
    }

    let config = AppConfig::load()?;
    let target = resolve_dictation_target(args.server.as_deref(), &config)?;
    let probe_host = dictation_probe_host(&target.host, target.is_local);

    if target.is_local {
        let server_running = match server::read_pid_file()? {
            Some(pid) if server::is_process_alive(pid) => {
                is_tcp_endpoint_open(&probe_host, target.port)
            }
            _ => false,
        };

        if !server_running {
            println!("ears server is not running, starting it first...");
            let _ = ensure_server_running(&config)?;
        }

        if !wait_for_tcp_endpoint_ready(&probe_host, target.port, 40, Duration::from_millis(250)) {
            return Err(anyhow!(
                "ears server is not reachable at {}:{}",
                probe_host,
                target.port
            ));
        }

        println!("ears server is ready at {}", target.url);
    } else {
        println!("checking remote dictation server at {}...", target.url);
        if !wait_for_tcp_endpoint_ready(&probe_host, target.port, 12, Duration::from_millis(250)) {
            return Err(anyhow!(
                "remote dictation server is not reachable at {}",
                target.url
            ));
        }
        println!("remote dictation server is reachable");
    }

    let exe = std::env::current_exe()?;
    let exe_dir = exe.parent().context("failed to get exe directory")?;
    let dictation_bin = exe_dir.join("ears-dictation");

    let log_path = get_dictation_log_file();
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let log_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
        .with_context(|| {
            format!(
                "failed to open dictation log file at {}",
                log_path.display()
            )
        })?;
    let log_file_err = log_file
        .try_clone()
        .context("failed to clone dictation log file handle")?;

    let mut cmd = ProcessCommand::new(&dictation_bin);
    append_dictation_args(&mut cmd, args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::from(log_file));
    cmd.stderr(Stdio::from(log_file_err));

    let mut child = cmd
        .spawn()
        .context("failed to spawn ears-dictation process")?;
    let pid = child.id();

    let startup_deadline = Instant::now()
        + if target.is_local {
            Duration::from_secs(5)
        } else {
            Duration::from_secs(3)
        };
    let required_consecutive_successes = if target.is_local { 2 } else { 3 };
    let mut consecutive_successes = 0usize;
    let mut endpoint_ready = false;

    while Instant::now() < startup_deadline {
        if let Some(status) = child
            .try_wait()
            .context("failed to check ears-dictation process status")?
        {
            return Err(anyhow!(
                "ears dictation exited early with status {}. See log at {}",
                status,
                log_path.display()
            ));
        }

        if is_tcp_endpoint_open(&probe_host, target.port) {
            consecutive_successes += 1;
            if consecutive_successes >= required_consecutive_successes {
                endpoint_ready = true;
                break;
            }
        } else {
            consecutive_successes = 0;
        }

        if target.is_local {
            match server::read_pid_file()? {
                Some(server_pid) if server::is_process_alive(server_pid) => {}
                _ => {
                    return Err(anyhow!(
                        "ears server failed to start. See log at {}",
                        log_path.display()
                    ));
                }
            }
        }

        thread::sleep(Duration::from_millis(200));
    }

    if !endpoint_ready {
        if target.is_local {
            return Err(anyhow!(
                "ears server did not become stably reachable at {}:{}",
                probe_host,
                target.port
            ));
        }
        return Err(anyhow!(
            "remote dictation server at {} became unavailable during startup",
            target.url
        ));
    }

    println!("ears dictation started (pid {})", pid);
    println!("Use keyboard shortcut to toggle pause/resume (see config)");

    Ok(())
}

fn append_dictation_args(cmd: &mut ProcessCommand, args: &DictationStartArgs) {
    if let Some(ref server) = args.server {
        cmd.arg("--server").arg(server);
    }
    if let Some(ref lang) = args.lang {
        cmd.arg("--lang").arg(lang);
    }
    if let Some(ref engine) = args.engine {
        cmd.arg("--engine").arg(engine);
    }
}

#[derive(Debug, Clone)]
struct DictationTarget {
    url: String,
    host: String,
    port: u16,
    is_local: bool,
}

fn resolve_dictation_target(
    server_arg: Option<&str>,
    config: &AppConfig,
) -> Result<DictationTarget> {
    match server_arg {
        Some(raw) if raw.starts_with("ws://") || raw.starts_with("wss://") => {
            let (host, port) = parse_ws_host_port(raw)?;
            Ok(DictationTarget {
                url: raw.to_string(),
                is_local: is_local_host(&host),
                host,
                port,
            })
        }
        Some(alias) => {
            let server_cfg = config.dictation.servers.get(alias).ok_or_else(|| {
                let mut available: Vec<_> = config.dictation.servers.keys().cloned().collect();
                available.sort();
                anyhow!(
                    "Unknown server alias '{}'. Available: {}",
                    alias,
                    available.join(", ")
                )
            })?;
            Ok(DictationTarget {
                url: server_cfg.ws_url(),
                host: server_cfg.host.clone(),
                port: server_cfg.port,
                is_local: is_local_host(&server_cfg.host),
            })
        }
        None => {
            let alias = &config.dictation.default_server;
            let server_cfg = config
                .dictation
                .servers
                .get(alias)
                .ok_or_else(|| anyhow!("Default server '{}' not found in config", alias))?;
            Ok(DictationTarget {
                url: server_cfg.ws_url(),
                host: server_cfg.host.clone(),
                port: server_cfg.port,
                is_local: is_local_host(&server_cfg.host),
            })
        }
    }
}

fn parse_ws_host_port(url: &str) -> Result<(String, u16)> {
    let uri: Uri = url
        .parse()
        .with_context(|| format!("invalid server URL: {}", url))?;

    let scheme = uri
        .scheme_str()
        .ok_or_else(|| anyhow!("missing URL scheme in {}", url))?;
    if scheme != "ws" && scheme != "wss" {
        return Err(anyhow!("unsupported URL scheme '{}' in {}", scheme, url));
    }

    let host = uri
        .host()
        .ok_or_else(|| anyhow!("missing host in {}", url))?
        .to_string();
    let port = uri
        .port_u16()
        .unwrap_or_else(|| if scheme == "wss" { 443 } else { 80 });

    Ok((host, port))
}

fn is_local_host(host: &str) -> bool {
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1" | "0.0.0.0" | "::" | "[::1]" | "[::]"
    )
}

fn dictation_probe_host(host: &str, is_local: bool) -> String {
    if !is_local {
        return host.to_string();
    }

    match host.to_ascii_lowercase().as_str() {
        "::" | "[::]" | "::1" | "[::1]" | "0.0.0.0" => "127.0.0.1".to_string(),
        _ => host.to_string(),
    }
}

fn is_tcp_endpoint_open(host: &str, port: u16) -> bool {
    let timeout = Duration::from_millis(800);
    let addr = format!("{}:{}", host, port);
    let addrs = match addr.to_socket_addrs() {
        Ok(addrs) => addrs,
        Err(_) => return false,
    };

    addrs
        .into_iter()
        .any(|sock_addr| TcpStream::connect_timeout(&sock_addr, timeout).is_ok())
}

fn wait_for_tcp_endpoint_ready(
    host: &str,
    port: u16,
    max_attempts: usize,
    poll_interval: Duration,
) -> bool {
    for _ in 0..max_attempts {
        if is_tcp_endpoint_open(host, port) {
            return true;
        }
        thread::sleep(poll_interval);
    }
    false
}

fn stop_dictation() -> Result<()> {
    match read_dictation_pid()? {
        Some(pid) => {
            if server::is_process_alive(pid) {
                #[cfg(unix)]
                unsafe {
                    // Send SIGINT first so ears-dictation can run graceful
                    // shutdown logic (including stop hooks). If it does not
                    // exit quickly, fall back to SIGTERM.
                    if kill(pid, SIGINT) != 0 {
                        return Err(io::Error::last_os_error())
                            .context("failed to send SIGINT to ears-dictation");
                    }
                }

                #[cfg(not(unix))]
                {
                    return Err(anyhow!(
                        "stopping dictation is currently supported only on unix platforms"
                    ));
                }

                let mut stopped = false;
                // Give ears-dictation enough time to handle SIGINT gracefully
                // (cleanup + stop hooks) before falling back to SIGTERM.
                for _ in 0..60 {
                    if !server::is_process_alive(pid) {
                        stopped = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }

                if !stopped {
                    #[cfg(unix)]
                    unsafe {
                        if kill(pid, SIGTERM) != 0 {
                            return Err(io::Error::last_os_error())
                                .context("failed to send SIGTERM to ears-dictation");
                        }
                    }

                    for _ in 0..30 {
                        if !server::is_process_alive(pid) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                }
            } else {
                println!(
                    "No running dictation process found for PID {} (removing stale pid file).",
                    pid
                );
            }

            let _ = std::fs::remove_file(get_dictation_pid_file());
            println!("ears dictation stopped.");
        }
        None => {
            println!("ears dictation is not running.");
        }
    }

    Ok(())
}

fn check_dictation_status() -> Result<()> {
    if let Ok(config) = AppConfig::load() {
        if config.dictation.audio_history.enabled {
            println!(
                "audio history: ON ({})",
                ears::dictation::audio_history::history_dir(&config.dictation.audio_history.path)
                    .display()
            );
        }
    }
    match read_dictation_pid()? {
        Some(pid) => {
            if server::is_process_alive(pid) {
                println!("ears dictation is running (pid {})", pid);
            } else {
                println!("ears dictation is not running (stale pid file exists)");
            }
        }
        None => {
            println!("ears dictation is not running");
        }
    }

    Ok(())
}
