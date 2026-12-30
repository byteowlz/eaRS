pub mod build_info;
pub mod config;
pub mod config_edit;
pub mod dictation;
pub mod frontmost;
pub mod management;
pub mod paths;
pub mod profiles;
pub mod replacement;
pub mod speaker_gate;
pub mod virtual_keyboard;
pub mod wake_models;
pub mod wake_settings;
pub use kaudio;
pub mod server;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_time: f64,
    pub end_time: Option<f64>,
}

/// Server WebSocket protocol. Messages and commands are JSON objects tagged by a
/// lowercase `type` field (for example `{"type":"word",...}` or
/// `{"type":"setengine","engine":"moonshine"}`); binary frames carry audio.
/// See docs/WEBSOCKET.md for the full contract.
/// Negotiated ordered-finalization capability. Never an authorization token.
pub const DICTATION_DRAIN_CAPABILITY: &str = "dictation-drain/1";
/// The server accepts `endutterance`: the client's own voice detector heard the
/// speaker stop, so flush the engine now instead of waiting for the ingress
/// boundary detector.
pub const UTTERANCE_END_CAPABILITY: &str = "utterance-end/1";

/// One engine a running server has loaded and will accept in a live
/// `setengine` on the same connection.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EngineOffer {
    /// Engine id accepted by `setengine`, e.g. `parakeet-rs`.
    pub id: String,
    /// Short label for the loaded engine and its configured model, e.g. the
    /// fine-tuned Moonshine export's directory name. Never a path, never
    /// anything the server has not loaded.
    pub label: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum WebSocketMessage {
    Word {
        word: String,
        start_time: f64,
        end_time: Option<f64>,
    },
    /// Authoritative, revisable live transcript (`committed + tentative`).
    /// Clients that can replace a preview should render this directly; clients
    /// that require append-only output (e.g. keyboard dictation) can ignore it
    /// and continue consuming `Word` messages.
    Interim {
        text: String,
    },
    Pause {
        timestamp: f64,
    },
    // Speech-boundary event driven by the internal VAD. Emitted additively
    // alongside Pause/Final so downstream turn logic (e.g. the Foxline gateway)
    // can gate barge-in without running a second VAD. Existing clients that do
    // not match this variant ignore it.
    Speech {
        active: bool,
        timestamp: f64,
    },
    /// Completed transcript. For `dictation-drain/1`, the drain's terminal
    /// `Final.text` is cumulative for the allocated engine session, not merely
    /// its last utterance: its whitespace-token sequence must begin with all
    /// tokens already emitted through that session's `Word` messages, in order.
    /// A client may append only the remaining suffix after verifying that exact
    /// prefix. A mismatch is a protocol failure, never permission to guess,
    /// replace or erase previously committed text. Moonshine and Parakeet
    /// currently join their entire emitted Word histories, so that suffix is
    /// empty. The terminal Final must precede the matching queued-drain ACK.
    Final {
        text: String,
        words: Vec<WordTimestamp>,
    },
    LanguageChanged {
        lang: String,
    },
    EngineChanged {
        engine: String,
    },
    /// Connection-scoped features of the currently allocated engine. An empty
    /// list revokes previously advertised features after an engine change.
    Capabilities {
        features: Vec<String>,
        /// Language codes the allocated engine accepts for a live
        /// `setlanguage` on this connection (including `auto` when supported).
        /// Empty or absent means no live language selection; older clients
        /// ignore the field.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        languages: Vec<String>,
        /// The language this session starts with, when the engine knows it.
        /// Later changes are confirmed with `languagechanged`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
        /// Engines this server actually loaded, each with its model label.
        /// A client may offer these for a live switch; an engine that is not
        /// listed here was not loaded and must never be offered. Empty or
        /// absent means the server states no catalogue (older server), not
        /// that no engine is running.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        engines: Vec<EngineOffer>,
    },
    /// Successful completion of the actual queued drain, after all final text.
    /// IDs are scoped to this connection; clients must match their outstanding
    /// nonzero ID, not infer completion from an unrelated `Final` or a timeout.
    /// The drain's preceding terminal `Final` obeys the cumulative-session text
    /// contract above; an utterance-local or unrelated Final is not a substitute.
    Drained {
        request_id: u64,
    },
    Status {
        paused: bool,
        vad: bool,
        timestamps: bool,
        vad_timeout: Option<f64>,
        lang: Option<String>,
        engine: Option<String>,
        /// Engines this server loaded, each with its model label, as of this
        /// status. Older servers and client-only builds send none.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        engines: Vec<EngineOffer>,
    },
}

pub trait TranscriptionSink: Send {
    fn handle_message(&mut self, message: WebSocketMessage);
}

pub struct NullSink;

impl TranscriptionSink for NullSink {
    fn handle_message(&mut self, _message: WebSocketMessage) {}
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum WebSocketCommand {
    /// Stop accepting input, finalize all previously accepted audio in FIFO
    /// order, emit `Drained` with this nonzero ID, then close the connection.
    /// Only valid after negotiation of `dictation-drain/1`.
    Drain {
        request_id: u64,
    },
    /// The client heard the end of speech: close the current turn now, as the
    /// ingress boundary detector would after its hangover. Only valid after
    /// negotiation of `utterance-end/1`.
    EndUtterance,
    Restart,
    Pause,
    Resume,
    SetLanguage {
        lang: String,
    },
    GetStatus,
    SetVadTimeout {
        seconds: f64,
    },
    SetEngine {
        engine: String,
    },
    SetCodec {
        codec: String,
    },
    /// Per-connection toggle for the ingress boundary VAD. Lets one client (e.g.
    /// dictation) opt out of `Speech { active }` events while another (e.g. the
    /// Foxline gateway) on the same server keeps them.
    SetBoundaryVad {
        enabled: bool,
    },
}

#[derive(Debug, Clone)]
pub struct TranscriptionOptions {
    pub timestamps: bool,
    pub vad: bool,
    pub vad_timeout: Option<f64>,
    /// Emit engine-agnostic `Speech { active }` boundaries from the ingress VAD.
    /// On by default so turn detection works for every engine; disable for pure
    /// dictation that does not want boundary events.
    pub boundary_vad: bool,
    /// Silence required to close an utterance and flush a trailing word.
    pub boundary_vad_hangover_ms: usize,
}

impl Default for TranscriptionOptions {
    fn default() -> Self {
        Self {
            timestamps: false,
            vad: false,
            vad_timeout: None,
            boundary_vad: true,
            boundary_vad_hangover_ms: 300,
        }
    }
}

#[path = "audio_input.rs"]
pub mod audio;
pub mod audio_output;
