use crate::replacement::{ReplacementConfig, TranscriptHistoryConfig};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub tinyasr: TinyAsrConfig,
    #[serde(default)]
    pub parakeet_rs: ParakeetRsConfig,
    #[serde(default)]
    pub parakeet_tdt: ParakeetTdtConfig,
    #[serde(default)]
    pub moonshine: MoonshineConfig,
    #[serde(default)]
    pub transcribe_cpp: TranscribeCppConfig,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub dictation: DictationConfig,
    #[serde(default)]
    pub voice_commands: VoiceCommandsConfig,
    #[serde(default)]
    pub hotkeys: HotkeyConfig,
    #[serde(default)]
    pub subs: SubsConfig,
    #[serde(default)]
    pub parakeet_ultra: ParakeetUltraConfig,
    #[serde(default)]
    pub cohere_redux: CohereReduxConfig,
    #[serde(default)]
    pub voxtral: VoxtralConfig,
    #[serde(default)]
    pub replacement: ReplacementConfig,
    #[serde(default)]
    pub transcripts: TranscriptHistoryConfig,
}

/// Shared by the foreground server, the standalone binary and background starts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "tinyasr", derive(clap::Args))]
#[serde(default)]
pub struct TinyAsrConfig {
    /// Explicit local TinyASR runtime directory. Disables model downloads.
    #[cfg_attr(feature = "tinyasr", arg(long = "tinyasr-model-dir"))]
    pub model_dir: Option<String>,
    /// TinyASR output code, auto (German and English), auto-8 or auto:de,en,fr.
    #[cfg_attr(feature = "tinyasr", arg(long = "tinyasr-lang"))]
    pub language: Option<String>,
    /// Opt in to local Cohere Nano finals with a GGUF path or cohere-transcribe-2.0-nano.
    #[cfg_attr(feature = "tinyasr", arg(long = "tinyasr-cohere-model"))]
    pub cohere_model: Option<String>,
}

#[cfg(feature = "tinyasr")]
impl TinyAsrConfig {
    pub fn is_configured(&self) -> bool {
        self.model_dir.is_some() || self.language.is_some() || self.cohere_model.is_some()
    }

    pub fn with_defaults(&self, file: &Self) -> Self {
        Self {
            model_dir: self.model_dir.clone().or_else(|| file.model_dir.clone()),
            language: self.language.clone().or_else(|| file.language.clone()),
            cohere_model: self
                .cohere_model
                .clone()
                .or_else(|| file.cohere_model.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParakeetRsConfig {
    /// Directory containing encoder.onnx, encoder.onnx.data,
    /// decoder_joint.onnx, and tokenizer.model. None means the engine is not
    /// loaded unless --parakeet-rs-model is supplied.
    #[serde(default)]
    pub model_dir: Option<String>,
    /// Default language prompt for multilingual Nemotron sessions.
    #[serde(default = "default_parakeet_rs_language")]
    pub language: String,
    /// ONNX Runtime intra-op threads for the shared Nemotron sessions; 0 keeps
    /// the engine default (4). Raises real-time capacity on many-core hosts.
    #[serde(default)]
    pub threads: usize,
}

fn default_parakeet_rs_language() -> String {
    "auto".to_string()
}

/// Parakeet-TDT 0.6B v3 utterance engine (`--engine parakeet-tdt`). The model
/// detects the language itself; there is no language setting.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParakeetTdtConfig {
    /// Directory with encoder-model.onnx (+ .data, or the int8 variant),
    /// decoder_joint-model.onnx and vocab.txt. None downloads the pinned
    /// istupakov/parakeet-tdt-0.6b-v3-onnx export into the HF cache when
    /// parakeet-tdt is the default engine; a set directory also loads it.
    pub model_dir: Option<String>,
    /// New audio between interim re-decodes of the current utterance; 0 disables.
    pub interim_interval_ms: u64,
    /// Independent model copies (utterances decoded at the same time).
    pub instances: usize,
    /// ONNX Runtime intra-op threads per copy; 0 keeps the default (4).
    pub threads: usize,
    /// Longest stretch decoded as one utterance before older words are committed.
    pub max_utterance_secs: f64,
    /// Engine-side silence endpoint for clients without server speech
    /// boundaries; 0 relies on the server's boundary VAD alone.
    pub endpoint_silence_ms: u64,
    /// Already committed audio decoded before each utterance as context, so
    /// short pauses do not cut the model's context (0 disables).
    pub left_context_secs: f64,
}

impl Default for ParakeetTdtConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            interim_interval_ms: 1000,
            instances: 1,
            threads: 0,
            max_utterance_secs: 20.0,
            endpoint_silence_ms: 600,
            left_context_secs: 4.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MoonshineConfig {
    /// Local native Tiny or Small Streaming ORT bundle. None uses the public German
    /// base, downloaded into HF_HOME/moonshine. Never upload local fine-tunes.
    #[serde(default)]
    pub model_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TranscribeCppConfig {
    /// Path to a streaming-capable GGUF model (e.g.
    /// multitalker-parakeet-streaming-0.6b-v1-Q8_0.gguf). None means the
    /// engine is not loaded unless --transcribe-cpp-model is supplied.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Language hint for multilingual models (e.g. "de"). "auto" or unset
    /// lets the model autodetect; a dictation client --lang overrides per
    /// session.
    #[serde(default)]
    pub language: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub websocket_port: u16,
    pub host: String,
    #[serde(default)]
    pub listener_tokens: Vec<String>,
    #[serde(default)]
    pub enable_listener_mode: bool,
    /// Separate opt-in management listener; never changes inference authentication.
    #[serde(default)]
    pub management: crate::management::ManagementConfig,
}

/// Configuration for a single dictation server endpoint
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationServerConfig {
    /// WebSocket host address (e.g., "localhost", "192.168.1.100", "transcribe.example.com")
    pub host: String,
    /// WebSocket port number
    pub port: u16,
    /// Optional description for this server
    #[serde(default)]
    pub description: Option<String>,
}

impl DictationServerConfig {
    /// Build the WebSocket URL for this server
    pub fn ws_url(&self) -> String {
        format!("ws://{}:{}", self.host, self.port)
    }
}

/// Local, client-side routing; never sent to the STT server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceCommandsConfig {
    #[serde(default)]
    pub mode: crate::dictation::voice_commands::VoiceMode,
    /// Optional registry override; default is $XDG_CONFIG_HOME/ears/commands.toml.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional instruction suppression policy. Legacy WS audio binding is not
    /// supported: enabled modes fail closed instead of typing/dispatching.
    #[serde(default)]
    pub speaker_policy: crate::speaker_gate::Policy,
}

impl Default for VoiceCommandsConfig {
    fn default() -> Self {
        Self {
            mode: Default::default(),
            path: None,
            speaker_policy: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationConfig {
    pub enabled: bool,
    pub type_live_words: bool,
    /// Exact unique input-device name; absent means the system default at startup.
    #[serde(default)]
    pub input_device: Option<String>,
    #[serde(default)]
    pub start_paused: bool,
    /// Capture-side silence timeout with acknowledged ASR finalization.
    #[serde(default)]
    pub auto_pause: crate::dictation::auto_pause::AutoPauseConfig,
    /// Audio transport codec for dictation: "pcm" (default) or "opus".
    #[serde(default = "default_audio_codec")]
    pub codec: String,
    /// Default server alias to use when none is specified (defaults to "local")
    #[serde(default = "default_server_alias")]
    pub default_server: String,
    /// Named server configurations for quick switching
    #[serde(default = "default_servers")]
    pub servers: HashMap<String, DictationServerConfig>,
    #[serde(default)]
    pub notifications: DictationNotificationConfig,
    /// Opt-in local retention of dictation audio (off by default).
    #[serde(default)]
    pub audio_history: crate::dictation::audio_history::AudioHistoryConfig,
    /// Optional wake-phrase trigger through an external detector (off by default).
    #[serde(default)]
    pub wake: crate::dictation::wake::WakeConfig,
    #[cfg(feature = "hooks")]
    #[serde(default)]
    pub hooks: DictationHooksConfig,
}

fn default_server_alias() -> String {
    "local".to_string()
}

fn default_audio_codec() -> String {
    "pcm".to_string()
}

fn default_servers() -> HashMap<String, DictationServerConfig> {
    let mut servers = HashMap::new();
    servers.insert(
        "local".to_string(),
        DictationServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8765,
            description: Some("Local eaRS server".to_string()),
        },
    );
    servers
}

impl DictationConfig {
    /// Get the WebSocket URL for a server by alias.
    /// If alias is None, uses the default_server.
    /// Returns None if the alias doesn't exist.
    pub fn get_server_url(&self, alias: Option<&str>) -> Option<String> {
        let alias = alias.unwrap_or(&self.default_server);
        self.servers.get(alias).map(|s| s.ws_url())
    }

    /// List all available server aliases
    pub fn list_servers(&self) -> Vec<(&str, &DictationServerConfig)> {
        self.servers.iter().map(|(k, v)| (k.as_str(), v)).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictationHotkeyMode {
    Toggle,
    PushToTalk,
    Hybrid,
}

impl Default for DictationHotkeyMode {
    fn default() -> Self {
        Self::Hybrid
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotkeyConfig {
    pub enable_internal: bool,
    pub toggle: String,
    /// Optional dedicated hold-to-talk binding, active in every `mode`, e.g.
    /// `right_option` or `right_cmd`. Modifier-only bindings are allowed. A
    /// release before 300 ms, or any other key during a modifier-only hold,
    /// discards the take instead of inserting it (the same rules as Hex).
    #[serde(default)]
    pub push_to_talk: Option<String>,
    #[serde(default)]
    pub mode: DictationHotkeyMode,
    pub language_cycle: String,
    /// Optional combo that cycles through context profiles (auto -> each
    /// profile -> auto). Disabled when unset.
    #[serde(default)]
    pub profile_cycle: Option<String>,
    /// When true, pressing Escape while capturing discards the pending words
    /// and pauses dictation. Off by default so plain `ears dictation` keeps
    /// its historical behaviour; the companion UI turns it on.
    #[serde(default)]
    pub escape_cancels: bool,
}

/// Parakeet Ultra (moondream) as an utterance engine. Ultra ships as
/// safetensors for a Python runtime and TDT is not cache-aware, so eaRS hands
/// one utterance at a time to an operator-provided command that prints JSON.
/// Empty `command` keeps the engine off; nothing is downloaded.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ParakeetUltraConfig {
    pub command: Vec<String>,
    pub language: Option<String>,
    pub timeout_ms: u64,
    pub max_utterance_secs: u32,
    pub temp_dir: Option<String>,
}

/// Local, opt-in Cohere Nano Redux worker. Empty command disables it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CohereReduxConfig {
    /// Program and fixed arguments, executed without a shell.
    pub command: Vec<String>,
}

/// Voxtral Realtime through the `ears-voxtral/1` sidecar (tools/voxtral-sidecar).
/// Set `command` to let the server spawn and supervise it, or `endpoint` to
/// connect to a running one. Both empty keeps the engine off. The sidecar
/// never downloads a model unless its own args say so.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoxtralConfig {
    pub command: Vec<String>,
    pub args: Vec<String>,
    pub endpoint: Option<String>,
    pub token_env: Option<String>,
    pub startup_timeout_s: u64,
    pub finish_timeout_s: f64,
}

impl Default for VoxtralConfig {
    fn default() -> Self {
        Self {
            command: Vec::new(),
            args: Vec::new(),
            endpoint: None,
            token_env: None,
            startup_timeout_s: 300,
            finish_timeout_s: 8.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsConfig {
    pub font: String,
    pub x_position: u32,
    pub y_position: u32,
    pub width: u32,
    pub heigth: u32,
    pub border_radius: u32,
    pub border_thickness: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DictationNotificationConfig {
    pub enabled: bool,
    pub start_message: String,
    pub pause_message: String,
    pub stop_message: String,
}

impl Default for DictationNotificationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            start_message: "Dictation enabled".to_string(),
            pause_message: "Dictation paused".to_string(),
            stop_message: "Dictation disabled".to_string(),
        }
    }
}

#[cfg(feature = "hooks")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DictationHooksConfig {
    pub start_command: Option<String>,
    pub pause_command: Option<String>,
    pub stop_command: Option<String>,
}

#[cfg(feature = "hooks")]
impl Default for DictationHooksConfig {
    fn default() -> Self {
        Self {
            start_command: None,
            pause_command: None,
            stop_command: None,
        }
    }
}

impl Default for ParakeetRsConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            language: default_parakeet_rs_language(),
            threads: 0,
        }
    }
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            enable_internal: true,
            toggle: "ctrl+shift+v".to_string(),
            push_to_talk: None,
            mode: DictationHotkeyMode::Toggle,
            language_cycle: "ctrl+shift+l".to_string(),
            profile_cycle: None,
            escape_cancels: false,
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            websocket_port: 8765,
            host: "localhost".to_string(),
            listener_tokens: vec![],
            enable_listener_mode: false,
            management: Default::default(),
        }
    }
}

impl Default for DictationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            type_live_words: true,
            input_device: None,
            start_paused: false,
            auto_pause: Default::default(),
            codec: default_audio_codec(),
            default_server: default_server_alias(),
            servers: default_servers(),
            notifications: DictationNotificationConfig::default(),
            audio_history: Default::default(),
            wake: Default::default(),
            #[cfg(feature = "hooks")]
            hooks: DictationHooksConfig::default(),
        }
    }
}

impl Default for SubsConfig {
    fn default() -> Self {
        Self {
            font: "JetBrainsMono NerdFont".to_string(),
            x_position: 50,
            y_position: 90,
            width: 90,
            heigth: 10,
            border_radius: 5,
            border_thickness: 1,
        }
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            tinyasr: TinyAsrConfig::default(),
            parakeet_rs: ParakeetRsConfig::default(),
            parakeet_tdt: ParakeetTdtConfig::default(),
            parakeet_ultra: ParakeetUltraConfig::default(),
            cohere_redux: CohereReduxConfig::default(),
            voxtral: VoxtralConfig::default(),
            moonshine: MoonshineConfig::default(),
            transcribe_cpp: TranscribeCppConfig::default(),
            server: ServerConfig::default(),
            dictation: DictationConfig::default(),
            voice_commands: VoiceCommandsConfig::default(),
            hotkeys: HotkeyConfig::default(),
            subs: SubsConfig::default(),
            replacement: ReplacementConfig::default(),
            transcripts: TranscriptHistoryConfig::default(),
        }
    }
}

impl AppConfig {
    /// The same path used by the headless engine and Settings.
    pub fn path() -> Result<PathBuf> {
        get_config_path()
    }

    pub fn load() -> Result<Self> {
        let config_path = get_config_path()?;

        if !config_path.exists() {
            let default_config = Self::default();
            default_config.save()?;
            Ok(default_config)
        } else {
            Self::load_existing(&config_path)
        }
    }

    fn load_existing(config_path: &std::path::Path) -> Result<Self> {
        let contents = fs::read_to_string(config_path)?;
        let mut config = parse_with_legacy_warning(&contents, config_path)?;

        // Expand tilde paths
        if let Some(model_dir) = config.moonshine.model_dir.as_mut() {
            *model_dir = expand_tilde(model_dir)?;
        }
        if let Some(model_dir) = config.parakeet_rs.model_dir.as_mut() {
            *model_dir = expand_tilde(model_dir)?;
        }
        if let Some(model_dir) = config.parakeet_tdt.model_dir.as_mut() {
            *model_dir = expand_tilde(model_dir)?;
        }
        if let Some(model_path) = config.transcribe_cpp.model_path.as_mut() {
            *model_path = expand_tilde(model_path)?;
        }

        Ok(config)
    }

    pub fn save(&self) -> Result<()> {
        let config_path = get_config_path()?;

        // Create config directory if it doesn't exist
        if let Some(parent) = config_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let contents = toml::to_string_pretty(self)?;
        fs::write(config_path, contents)?;
        Ok(())
    }
}

/// Top-level tables that only configured the removed Kyutai engine
/// (`[storage]` model cache/reference audio, `[model].prime_languages`).
/// Existing files keep loading; the tables are ignored, never a parse failure.
const LEGACY_KYUTAI_TABLES: &[&str] = &["storage", "model"];

/// Legacy Kyutai-only tables present in a config file, in file order.
pub fn legacy_kyutai_tables(contents: &str) -> Vec<&'static str> {
    let Ok(table) = contents.parse::<toml::Table>() else {
        return Vec::new();
    };
    LEGACY_KYUTAI_TABLES
        .iter()
        .copied()
        .filter(|key| table.contains_key(*key))
        .collect()
}

fn parse_with_legacy_warning(contents: &str, path: &std::path::Path) -> Result<AppConfig> {
    let config: AppConfig =
        toml::from_str(contents).map_err(|e| anyhow::anyhow!("Failed to parse config: {}", e))?;
    let legacy = legacy_kyutai_tables(contents);
    if !legacy.is_empty() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            eprintln!(
                "warning: {}: ignoring [{}] (only used by the removed Kyutai engine; safe to delete)",
                path.display(),
                legacy.join("], [")
            );
        });
    }
    Ok(config)
}

fn get_config_path() -> Result<PathBuf> {
    let config_dir = crate::paths::config_dir();

    Ok(config_dir.join("ears").join("config.toml"))
}

fn expand_tilde(path: &str) -> Result<String> {
    if path.starts_with('~') {
        let home_dir =
            dirs::home_dir().ok_or_else(|| anyhow::anyhow!("Cannot determine home directory"))?;

        if path == "~" {
            Ok(home_dir.to_string_lossy().to_string())
        } else if path.starts_with("~/") {
            let rest = &path[2..];
            Ok(home_dir.join(rest).to_string_lossy().to_string())
        } else {
            Ok(path.to_string())
        }
    } else {
        Ok(path.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_mode_restarts_from_config() {
        let config = AppConfig::default();
        assert_eq!(
            config.voice_commands.mode,
            crate::dictation::voice_commands::VoiceMode::Dictation
        );
        let mut config = config;
        config.voice_commands.mode = crate::dictation::voice_commands::VoiceMode::CommandOnly;
        let saved = toml::to_string(&config).unwrap();
        let restored: AppConfig = toml::from_str(&saved).unwrap();
        assert_eq!(
            restored.voice_commands.mode,
            crate::dictation::voice_commands::VoiceMode::CommandOnly
        );
    }

    #[test]
    fn speaker_policy_is_opt_in_and_example_is_not_readiness() {
        use crate::speaker_gate::{Mode, Policy};
        assert_eq!(
            AppConfig::default().voice_commands.speaker_policy,
            Policy::default()
        );
        let legacy: VoiceCommandsConfig = toml::from_str("mode = 'dictation'").unwrap();
        assert_eq!(legacy.speaker_policy.mode, Mode::Disabled);
        let example: AppConfig =
            toml::from_str(include_str!("../examples/speaker-policy.toml")).unwrap();
        assert_eq!(example.voice_commands.speaker_policy.mode, Mode::Allowlist);
        assert_eq!(
            example
                .voice_commands
                .speaker_policy
                .allowed_voice_ids
                .len(),
            2
        );
        let saved = toml::to_string(&example).unwrap();
        let restored: AppConfig = toml::from_str(&saved).unwrap();
        assert_eq!(
            restored.voice_commands.speaker_policy,
            example.voice_commands.speaker_policy
        );
        assert!(toml::from_str::<Policy>("mode = 'allowlist'\nready = true").is_err());
    }

    #[test]
    fn parakeet_rs_config_defaults_to_auto_without_model() {
        let config: AppConfig = toml::from_str("").expect("minimal config should deserialize");
        assert!(config.parakeet_rs.model_dir.is_none());
        assert_eq!(config.parakeet_rs.language, "auto");
    }

    #[test]
    fn example_config_deserializes() {
        let config: AppConfig = toml::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/config.toml"
        )))
        .expect("examples/config.toml must stay in sync with AppConfig");
        assert_eq!(config.parakeet_rs.language, "auto");
        assert!(!config.dictation.audio_history.enabled);
    }

    #[test]
    fn moonshine_defaults_to_public_base_and_accepts_local_export() {
        assert!(AppConfig::default().moonshine.model_dir.is_none());
        let config: MoonshineConfig =
            toml::from_str("model_dir = \"/private/local-export\"").unwrap();
        assert_eq!(config.model_dir.as_deref(), Some("/private/local-export"));
        assert!(
            toml::from_str::<MoonshineConfig>("")
                .unwrap()
                .model_dir
                .is_none()
        );
    }

    #[test]
    fn input_device_default_and_named_preference_round_trip() {
        let mut config = AppConfig::default();
        assert!(config.dictation.input_device.is_none());
        config.dictation.input_device = Some("USB microphone".into());
        let serialized = toml::to_string(&config).unwrap();
        let parsed: AppConfig = toml::from_str(&serialized).unwrap();
        assert_eq!(
            parsed.dictation.input_device.as_deref(),
            Some("USB microphone")
        );
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../examples/config.schema.json")).unwrap();
        assert_eq!(
            schema["properties"]["dictation"]["properties"]["input_device"]["type"],
            serde_json::json!(["string", "null"])
        );
    }

    #[test]
    fn audio_history_is_off_unless_configured() {
        let base = r#"
[dictation]
enabled = false
type_live_words = true
"#;
        let config: AppConfig = toml::from_str(base).unwrap();
        assert!(!config.dictation.audio_history.enabled);
        assert!(!config.dictation.audio_history.excluded_apps.is_empty());

        let config: AppConfig = toml::from_str(&format!(
            "{base}\n[dictation.audio_history]\nenabled = true\nmax_total_mb = 64\nexcluded_apps = [\"com.example.Vault\"]\n"
        ))
        .unwrap();
        let history = &config.dictation.audio_history;
        assert!(history.enabled);
        assert_eq!(history.max_total_mb, 64);
        assert_eq!(history.excluded_apps, vec!["com.example.Vault"]);
        assert_eq!(history.max_age_days, 90);
    }

    #[test]
    fn parakeet_tdt_config_defaults_and_partial_section() {
        let config: AppConfig = toml::from_str("").unwrap();
        assert!(config.parakeet_tdt.model_dir.is_none());
        assert_eq!(config.parakeet_tdt.interim_interval_ms, 1000);
        assert_eq!(config.parakeet_tdt.instances, 1);
        let config: AppConfig = toml::from_str(
            "[parakeet_tdt]\nmodel_dir = \"/models/tdt\"\ninterim_interval_ms = 0\n",
        )
        .unwrap();
        assert_eq!(
            config.parakeet_tdt.model_dir.as_deref(),
            Some("/models/tdt")
        );
        assert_eq!(config.parakeet_tdt.interim_interval_ms, 0);
        assert_eq!(config.parakeet_tdt.endpoint_silence_ms, 600);
    }

    #[test]
    fn parakeet_rs_config_deserializes_model_and_language() {
        let config: AppConfig = toml::from_str(
            r#"
[parakeet_rs]
model_dir = "/models/nemotron"
language = "de"
"#,
        )
        .expect("parakeet-rs config should deserialize");
        assert_eq!(
            config.parakeet_rs.model_dir.as_deref(),
            Some("/models/nemotron")
        );
        assert_eq!(config.parakeet_rs.language, "de");
        assert_eq!(config.parakeet_rs.threads, 0);
    }

    #[test]
    fn parakeet_rs_config_deserializes_threads() {
        let config: AppConfig = toml::from_str(
            r#"
[parakeet_rs]
language = "auto"
threads = 8
"#,
        )
        .expect("parakeet-rs threads config should deserialize");
        assert_eq!(config.parakeet_rs.threads, 8);
    }

    /// A config written for the Kyutai era (required `[storage]`, `[model]`
    /// with `prime_languages`) must still load, with those tables ignored.
    #[test]
    fn legacy_kyutai_config_still_loads() {
        let legacy = r#"
[storage]
model_dir = "default"
ref_audio = "~/.local/share/ears/ref_audio"

[model]
prime_languages = ["de", "ja"]

[server]
websocket_port = 9123
host = "localhost"

[parakeet_rs]
language = "de"
"#;
        let config = parse_with_legacy_warning(legacy, std::path::Path::new("config.toml"))
            .expect("Kyutai-era config must keep loading");
        assert_eq!(config.server.websocket_port, 9123);
        assert_eq!(config.parakeet_rs.language, "de");
        assert_eq!(legacy_kyutai_tables(legacy), vec!["storage", "model"]);
        // Saving drops the dead tables instead of resurrecting them.
        let saved = toml::to_string(&config).unwrap();
        assert!(legacy_kyutai_tables(&saved).is_empty(), "{saved}");
        assert!(legacy_kyutai_tables("[server]\nwebsocket_port = 1\n").is_empty());
    }

    #[test]
    fn legacy_kyutai_config_file_loads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[storage]\nmodel_dir = \"default\"\nref_audio = \"~/x\"\n\n[model]\nprime_languages = [\"de\"]\n",
        )
        .unwrap();
        let config = AppConfig::load_existing(&path).expect("legacy config file must load");
        assert_eq!(config.server.websocket_port, 8765);
    }
}
