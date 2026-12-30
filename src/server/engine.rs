use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
#[cfg(any(
    feature = "tinyasr",
    feature = "moonshine",
    feature = "parakeet-rs",
    feature = "parakeet-tdt",
    feature = "parakeet-ultra",
    feature = "transcribe-cpp",
    feature = "voxtral",
    all(unix, any(feature = "cohere-redux", feature = "earlybird"))
))]
use crossbeam_channel::{SendTimeoutError, Sender};

use crate::{TranscriptionSink, WebSocketMessage};

use super::SessionSink;

/// Engines compiled into this build. Every variant is feature-gated, so a
/// client-only build (`--no-default-features`) has no engine at all and
/// `ears server` refuses to start (see [`EngineKind::default_engine`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineKind {
    #[cfg(feature = "tinyasr")]
    TinyAsr,
    #[cfg(feature = "moonshine")]
    Moonshine,
    #[cfg(feature = "parakeet-rs")]
    ParakeetRs,
    #[cfg(feature = "parakeet-tdt")]
    ParakeetTdt,
    #[cfg(feature = "parakeet-ultra")]
    ParakeetUltra,
    #[cfg(feature = "transcribe-cpp")]
    TranscribeCpp,
    #[cfg(feature = "voxtral")]
    Voxtral,
    #[cfg(all(unix, feature = "cohere-redux"))]
    CohereRedux,
    #[cfg(all(unix, feature = "earlybird"))]
    Earlybird,
    /// Deterministic in-process engines for server protocol tests only.
    #[cfg(test)]
    TestPrimary,
    #[cfg(test)]
    TestSecondary,
}

/// Every engine name a server may offer, independent of what this build
/// compiles. Clients (which carry no engines) validate `--engine` against it;
/// the server still rejects names it has not loaded.
pub const ENGINE_NAMES: &[&str] = &[
    "tinyasr",
    "parakeet-rs",
    "parakeet-tdt",
    "moonshine",
    "transcribe-cpp",
    "parakeet-ultra",
    "voxtral",
    "cohere-redux",
    "earlybird",
];

impl EngineKind {
    /// Every engine compiled into this build, in CLI listing order.
    pub const ALL: &'static [EngineKind] = &[
        #[cfg(feature = "tinyasr")]
        EngineKind::TinyAsr,
        #[cfg(feature = "parakeet-rs")]
        EngineKind::ParakeetRs,
        #[cfg(feature = "parakeet-tdt")]
        EngineKind::ParakeetTdt,
        #[cfg(feature = "moonshine")]
        EngineKind::Moonshine,
        #[cfg(feature = "transcribe-cpp")]
        EngineKind::TranscribeCpp,
        #[cfg(feature = "parakeet-ultra")]
        EngineKind::ParakeetUltra,
        #[cfg(feature = "voxtral")]
        EngineKind::Voxtral,
        #[cfg(all(unix, feature = "cohere-redux"))]
        EngineKind::CohereRedux,
        #[cfg(all(unix, feature = "earlybird"))]
        EngineKind::Earlybird,
        #[cfg(test)]
        EngineKind::TestPrimary,
        #[cfg(test)]
        EngineKind::TestSecondary,
    ];

    /// Prefer the lightweight local engine on a fresh server.
    #[cfg(feature = "tinyasr")]
    pub const DEFAULT: Option<EngineKind> = Some(EngineKind::TinyAsr);
    #[cfg(all(not(feature = "tinyasr"), feature = "parakeet-rs"))]
    pub const DEFAULT: Option<EngineKind> = Some(EngineKind::ParakeetRs);
    #[cfg(all(
        not(any(feature = "tinyasr", feature = "parakeet-rs")),
        feature = "moonshine"
    ))]
    pub const DEFAULT: Option<EngineKind> = Some(EngineKind::Moonshine);
    #[cfg(not(any(feature = "tinyasr", feature = "parakeet-rs", feature = "moonshine")))]
    pub const DEFAULT: Option<EngineKind> = None;

    /// Resolve the engine a server starts with: the explicit choice, else
    /// [`EngineKind::DEFAULT`]. A build without any default-capable engine
    /// fails clearly instead of starting a server that cannot transcribe.
    pub fn default_engine(requested: Option<EngineKind>) -> Result<EngineKind> {
        match requested.or(Self::DEFAULT) {
            Some(kind) => Ok(kind),
            None => Err(anyhow::anyhow!(no_default_engine_message(Self::ALL))),
        }
    }

    /// Existing Nemotron-specific settings used to select the only default
    /// engine. Respect those unless the user selects an engine or configures TinyASR.
    #[cfg(all(feature = "tinyasr", feature = "parakeet-rs"))]
    pub fn local_default(
        self,
        requested: Option<Self>,
        tinyasr: &crate::config::TinyAsrConfig,
        nemotron: &crate::config::ParakeetRsConfig,
        nemotron_flags: bool,
    ) -> Self {
        if requested.is_none()
            && !tinyasr.is_configured()
            && (nemotron_flags
                || nemotron.model_dir.is_some()
                || nemotron.language != "auto"
                || nemotron.threads != 0)
        {
            Self::ParakeetRs
        } else {
            self
        }
    }

    /// Avoid re-running language detection at short pauses within a sentence.
    pub fn boundary_hangover_ms(&self, explicit: Option<usize>) -> usize {
        explicit.unwrap_or_else(|| {
            #[cfg(feature = "tinyasr")]
            if *self == Self::TinyAsr {
                return 1600;
            }
            300
        })
    }

    pub fn as_str(&self) -> &'static str {
        match *self {
            #[cfg(feature = "tinyasr")]
            EngineKind::TinyAsr => "tinyasr",
            #[cfg(feature = "moonshine")]
            EngineKind::Moonshine => "moonshine",
            #[cfg(feature = "parakeet-rs")]
            EngineKind::ParakeetRs => "parakeet-rs",
            #[cfg(feature = "parakeet-tdt")]
            EngineKind::ParakeetTdt => "parakeet-tdt",
            #[cfg(feature = "parakeet-ultra")]
            EngineKind::ParakeetUltra => "parakeet-ultra",
            #[cfg(feature = "transcribe-cpp")]
            EngineKind::TranscribeCpp => "transcribe-cpp",
            #[cfg(feature = "voxtral")]
            EngineKind::Voxtral => "voxtral",
            #[cfg(all(unix, feature = "cohere-redux"))]
            EngineKind::CohereRedux => "cohere-redux",
            #[cfg(all(unix, feature = "earlybird"))]
            EngineKind::Earlybird => "earlybird",
            #[cfg(test)]
            EngineKind::TestPrimary => "test-primary",
            #[cfg(test)]
            EngineKind::TestSecondary => "test-secondary",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        match value.to_lowercase().as_str() {
            #[cfg(feature = "tinyasr")]
            "tinyasr" => Some(EngineKind::TinyAsr),
            #[cfg(feature = "moonshine")]
            "moonshine" => Some(EngineKind::Moonshine),
            #[cfg(feature = "parakeet-rs")]
            "parakeet-rs" | "parakeet_rs" | "nemotron" => Some(EngineKind::ParakeetRs),
            #[cfg(feature = "parakeet-tdt")]
            "parakeet-tdt" | "parakeet_tdt" | "tdt" => Some(EngineKind::ParakeetTdt),
            #[cfg(feature = "parakeet-ultra")]
            "parakeet-ultra" | "parakeet_ultra" | "ultra" => Some(EngineKind::ParakeetUltra),
            #[cfg(feature = "transcribe-cpp")]
            "transcribe-cpp" | "transcribe_cpp" | "tcpp" => Some(EngineKind::TranscribeCpp),
            #[cfg(feature = "voxtral")]
            "voxtral" | "voxtral-realtime" => Some(EngineKind::Voxtral),
            #[cfg(all(unix, feature = "cohere-redux"))]
            "cohere-redux" => Some(EngineKind::CohereRedux),
            #[cfg(all(unix, feature = "earlybird"))]
            "earlybird" => Some(EngineKind::Earlybird),
            #[cfg(test)]
            "test-primary" => Some(EngineKind::TestPrimary),
            #[cfg(test)]
            "test-secondary" => Some(EngineKind::TestSecondary),
            _ => None,
        }
    }
}

fn no_default_engine_message(compiled: &[EngineKind]) -> String {
    if compiled.is_empty() {
        return "this build has no ASR engine; rebuild eaRS with an engine feature \
                (e.g. `--features tinyasr` or `--features moonshine`) to run a server"
            .to_string();
    }
    format!(
        "no default ASR engine in this build; choose one with --engine ({})",
        compiled
            .iter()
            .map(|kind| kind.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

// Implemented by hand: the derive cannot handle a build with no engine
// variants, which every client-only build is.
impl clap::ValueEnum for EngineKind {
    fn value_variants<'a>() -> &'a [Self] {
        Self::ALL
    }

    fn to_possible_value(&self) -> Option<clap::builder::PossibleValue> {
        Some(clap::builder::PossibleValue::new(self.as_str()))
    }
}

pub trait EngineSession: Send {
    #[allow(dead_code)]
    fn engine(&self) -> EngineKind;
    /// Optional per-session conditioning of validated 24 kHz mono input.
    /// Runs once per packet before both boundary detection and dispatch.
    fn prepare_audio(&mut self, _pcm: &mut [f32]) {}
    fn send_audio(&self, pcm: Vec<f32>) -> Result<()>;
    fn set_language(&self, lang: String) -> Result<()>;
    /// Notify an engine of an acoustic speech-boundary transition. Returns true
    /// when the engine takes ownership of emitting the corresponding `Speech`
    /// event (for example, after flushing an utterance); false lets the server
    /// emit it immediately. Most engines need no special handling.
    fn send_speech_boundary(&self, _active: bool) -> Result<bool> {
        Ok(false)
    }
    /// True only when `request_drain` shares the engine's accepted-audio FIFO.
    fn supports_ordered_drain(&self) -> bool {
        false
    }
    /// Queue a terminal barrier after all prior accepted audio. On success the
    /// worker must finalize, emit a cumulative-session `Final` (see its protocol
    /// contract in `WebSocketMessage`), emit `Drained { request_id }`, then close
    /// its sink. Final text must preserve the exact previously emitted Word-token
    /// prefix; it is not just the last utterance. Failure must never synthesize
    /// an ACK. Admission must be bounded.
    fn request_drain(&self, _request_id: u64) -> Result<()> {
        anyhow::bail!("ordered drain is not supported by this engine")
    }
    fn request_stop(&self);
    fn supports_language(&self) -> bool;
    /// Exact codes `set_language` accepts, advertised to clients in
    /// `capabilities`. Empty means the engine offers no live selection list.
    fn languages(&self) -> Vec<String> {
        Vec::new()
    }
    /// Language the session started with, when known. Not updated by later
    /// `set_language` calls; those are confirmed via `languagechanged`.
    fn initial_language(&self) -> Option<String> {
        None
    }
}

/// Shared bounded admission policy for engines with an accepted-audio FIFO.
/// A failed enqueue is not accepted input and must never result in a drain ACK.
/// Keep the distinction between a stalled and disconnected worker explicit.
#[cfg(any(
    feature = "tinyasr",
    feature = "moonshine",
    feature = "parakeet-rs",
    feature = "parakeet-tdt",
    feature = "parakeet-ultra",
    feature = "transcribe-cpp",
    feature = "voxtral",
    all(unix, any(feature = "cohere-redux", feature = "earlybird"))
))]
pub(super) fn queue_command<T>(sender: &Sender<T>, command: T) -> Result<()> {
    match sender.send_timeout(command, std::time::Duration::from_secs(1)) {
        Ok(()) => Ok(()),
        Err(SendTimeoutError::Timeout(_)) => anyhow::bail!("engine command queue timed out"),
        Err(SendTimeoutError::Disconnected(_)) => {
            anyhow::bail!("engine command queue disconnected")
        }
    }
}

pub trait Engine: Send + Sync {
    // Engine-less client builds have no implementor.
    #[allow(dead_code)]
    fn kind(&self) -> EngineKind;
    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>>;
    /// Label of the loaded engine and its configured model, advertised in
    /// `capabilities.engines`. `None` means the engine id alone is stated; the
    /// value is always something this server loaded, never a catalogue entry.
    fn label(&self) -> Option<String> {
        None
    }
}

/// Bound and flatten a model identity for the wire: one line, at most 64
/// characters, no control characters. Model paths stay server-side; only the
/// last path component is ever advertised.
#[cfg_attr(
    not(any(
        feature = "moonshine",
        feature = "parakeet-rs",
        feature = "parakeet-tdt",
        feature = "parakeet-ultra",
        feature = "transcribe-cpp",
        feature = "voxtral"
    )),
    allow(dead_code)
)]
pub(super) fn model_label(value: &std::path::Path) -> Option<String> {
    let name = value.file_name()?.to_string_lossy();
    let clean: String = name.chars().filter(|c| !c.is_control()).take(64).collect();
    let clean = clean.trim().to_string();
    (!clean.is_empty()).then_some(clean)
}

#[cfg(test)]
mod tests {
    use super::EngineKind;
    use clap::ValueEnum;

    #[test]
    fn engine_kind_from_str_variants() {
        // Removed engines must not silently select another one.
        for removed in ["kyutai", "KYUTAI", "moshi", "parakeet", "prkt", "unknown"] {
            assert_eq!(EngineKind::from_str(removed), None, "{removed}");
        }
        #[cfg(feature = "parakeet-tdt")]
        assert_eq!(EngineKind::from_str("tdt"), Some(EngineKind::ParakeetTdt));
        #[cfg(feature = "parakeet-rs")]
        {
            assert_eq!(
                EngineKind::from_str("nemotron"),
                Some(EngineKind::ParakeetRs)
            );
            assert_eq!(
                EngineKind::from_str("parakeet-rs"),
                Some(EngineKind::ParakeetRs)
            );
        }
        for kind in EngineKind::ALL {
            if !kind.as_str().starts_with("test-") {
                assert!(super::ENGINE_NAMES.contains(&kind.as_str()), "{kind:?}");
            }
            assert_eq!(EngineKind::from_str(kind.as_str()), Some(*kind));
            assert_eq!(
                <EngineKind as ValueEnum>::from_str(kind.as_str(), true),
                Ok(*kind)
            );
        }
    }

    #[test]
    fn default_engine_prefers_tinyasr_then_nemotron_then_moonshine() {
        #[cfg(feature = "tinyasr")]
        assert_eq!(EngineKind::DEFAULT, Some(EngineKind::TinyAsr));
        #[cfg(all(not(feature = "tinyasr"), feature = "parakeet-rs"))]
        assert_eq!(EngineKind::DEFAULT, Some(EngineKind::ParakeetRs));
        #[cfg(all(
            not(any(feature = "tinyasr", feature = "parakeet-rs")),
            feature = "moonshine"
        ))]
        assert_eq!(EngineKind::DEFAULT, Some(EngineKind::Moonshine));
        #[cfg(not(any(feature = "tinyasr", feature = "parakeet-rs", feature = "moonshine")))]
        {
            assert_eq!(EngineKind::DEFAULT, None);
            let err = EngineKind::default_engine(None).unwrap_err().to_string();
            assert!(err.contains("choose one with --engine"), "{err}");
        }
        assert!(super::no_default_engine_message(&[]).contains("this build has no ASR engine"));
        assert_eq!(
            EngineKind::default_engine(Some(EngineKind::TestSecondary)).unwrap(),
            EngineKind::TestSecondary
        );
    }
}

#[derive(Clone)]
pub struct EngineManager {
    engines: Arc<HashMap<EngineKind, Arc<dyn Engine>>>,
}

impl EngineManager {
    pub fn new() -> Self {
        Self {
            engines: Arc::new(HashMap::new()),
        }
    }

    // Engine-less client builds register nothing; `kind()` is then uninhabited.
    #[allow(dead_code, unreachable_code)]
    pub fn register(&mut self, engine: Arc<dyn Engine>) {
        Arc::make_mut(&mut self.engines).insert(engine.kind(), engine);
    }

    pub fn available(&self) -> Vec<EngineKind> {
        self.engines.keys().copied().collect()
    }

    /// Engines this server loaded, in the build's CLI listing order, each with
    /// its model label. Only loaded engines appear: a client must never be
    /// offered something this process could not serve.
    pub fn offers(&self) -> Vec<crate::EngineOffer> {
        EngineKind::ALL
            .iter()
            .filter_map(|kind| self.engines.get(kind))
            .map(|engine| crate::EngineOffer {
                id: engine.kind().as_str().to_string(),
                label: engine
                    .label()
                    .filter(|label| !label.trim().is_empty())
                    .unwrap_or_else(|| engine.kind().as_str().to_string()),
            })
            .collect()
    }

    pub fn has(&self, kind: EngineKind) -> bool {
        self.engines.contains_key(&kind)
    }

    pub fn allocate(
        &self,
        kind: EngineKind,
        sink: SessionSink,
    ) -> Result<Option<Box<dyn EngineSession>>> {
        if let Some(engine) = self.engines.get(&kind) {
            engine.allocate(sink)
        } else {
            Ok(None)
        }
    }
}

pub fn send_engine_changed(sink: &mut SessionSink, kind: EngineKind) {
    let message = WebSocketMessage::EngineChanged {
        engine: kind.as_str().to_string(),
    };
    sink.handle_message(message);
}
