//! Opt-in management authority, separate from open inference sessions.
//! Pairing does not load a model, start capture or grant arbitrary host execution.
mod accept;
pub mod auth;
pub mod client;
mod storage;
mod tls;
mod transport;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{net::SocketAddr, path::PathBuf};
pub use transport::{ManagementServer, pairing_ticket, start, wait};

pub const PROTOCOL: &str = "ears.management/v1";
pub const MAX_BODY: usize = 32 * 1024;

/// Read an explicitly selected owner-only ticket/credential file, with bounded size.
pub fn read_private(path: &std::path::Path) -> Result<Vec<u8>> {
    storage::read_private_file(path, MAX_BODY as u64)
}

/// Create a new private file; never overwrite an existing identity or relax permissions.
pub fn write_private(path: &std::path::Path, data: &[u8]) -> Result<()> {
    storage::create_private_file(path, data)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum AuthMode {
    #[default]
    Paired,
    /// Everyone who can reach this listener has management authority.
    Open,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ManagementConfig {
    pub enabled: bool,
    pub auth: AuthMode,
    pub listen: String,
    /// HTTPS origin the client can reach; required for a wildcard listener.
    pub public_url: Option<String>,
}
impl Default for ManagementConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            auth: AuthMode::Paired,
            listen: "127.0.0.1:8766".into(),
            public_url: None,
        }
    }
}
impl ManagementConfig {
    /// Environment overrides file values; explicit CLI arguments are applied afterwards.
    pub fn from_env(mut self) -> Result<Self> {
        if let Ok(value) = std::env::var("EARS_MANAGEMENT_ENABLED") {
            self.enabled = value.parse()?;
        }
        if let Ok(value) = std::env::var("EARS_MANAGEMENT_AUTH") {
            self.auth = match value.as_str() {
                "paired" => AuthMode::Paired,
                "open" => AuthMode::Open,
                _ => anyhow::bail!("EARS_MANAGEMENT_AUTH must be paired or open"),
            };
        }
        if let Ok(value) = std::env::var("EARS_MANAGEMENT_LISTEN") {
            self.listen = value;
        }
        if let Ok(value) = std::env::var("EARS_MANAGEMENT_PUBLIC_URL") {
            self.public_url = Some(value);
        }
        Ok(self)
    }

    pub fn origin(&self, address: SocketAddr) -> Result<String> {
        let origin = if let Some(url) = &self.public_url {
            url.clone()
        } else {
            ensure!(
                !address.ip().is_unspecified(),
                "management public_url required for wildcard listen"
            );
            format!("https://{address}")
        };
        validate_origin(&origin)?;
        Ok(origin.trim_end_matches('/').to_owned())
    }
}

pub fn state_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("EARS_MANAGEMENT_STATE_DIR") {
        return PathBuf::from(path);
    }
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".local/state")))
        .unwrap_or_else(|| PathBuf::from(".local/state"))
        .join("ears/management")
}

pub(crate) fn validate_origin(origin: &str) -> Result<reqwest::Url> {
    ensure!(
        origin.trim() == origin && !origin.chars().any(char::is_control),
        "invalid management origin"
    );
    let (_, tail) = origin
        .split_once("://")
        .context("management requires HTTPS")?;
    let (authority, path) = tail.split_once('/').unwrap_or((tail, ""));
    ensure!(
        !authority.contains(['@', '\\']) && path.is_empty(),
        "management requires an origin without credentials or path"
    );
    let url = reqwest::Url::parse(origin)?;
    ensure!(
        origin.len() <= 2048
            && url.scheme() == "https"
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none()
            && url.path() == "/",
        "management requires an HTTPS origin without credentials, path, query or fragment"
    );
    Ok(url)
}

pub(crate) fn now() -> i64 {
    time::OffsetDateTime::now_utc().unix_timestamp()
}

/// A factual snapshot, not a claim that model reload is implemented or permitted.
#[derive(Clone, Default)]
pub struct BackendStatus {
    pub loaded_engines: Vec<String>,
    pub default_engine: Option<String>,
}
impl BackendStatus {
    pub(crate) fn dispatch(&self, request: Request) -> Value {
        match request {
            Request::Status {} => {
                json!({"protocol": PROTOCOL, "inference_attached": self.default_engine.is_some(),
                "default_engine": self.default_engine, "model_reload_available": false})
            }
            Request::Catalog {} => json!({"loaded_engines": self.loaded_engines,
                "model_catalog_available": false, "model_reload_available": false}),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Status {},
    Catalog {},
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn example_configuration_and_schema_match_management_defaults() {
        let example: crate::config::AppConfig =
            toml::from_str(include_str!("../../examples/config.toml")).unwrap();
        let defaults = ManagementConfig::default();
        assert_eq!(example.server.management.auth, defaults.auth);
        assert!(!example.server.management.enabled);
        assert_eq!(example.server.management.listen, defaults.listen);
        let schema: Value =
            serde_json::from_str(include_str!("../../examples/config.schema.json")).unwrap();
        let properties = &schema["properties"]["server"]["properties"]["management"]["properties"];
        assert_eq!(properties["auth"]["enum"], json!(["paired", "open"]));
        assert_eq!(
            properties["auth"]["default"],
            serde_json::to_value(defaults.auth).unwrap()
        );
        assert_eq!(properties["enabled"]["default"], false);
        assert_eq!(properties["listen"]["default"], defaults.listen);
    }

    #[test]
    fn management_is_explicit_and_open_is_never_inferred() {
        let default = ManagementConfig::default();
        assert!(!default.enabled);
        assert_eq!(default.auth, AuthMode::Paired);
        let private: SocketAddr = "10.0.0.7:8766".parse().unwrap();
        assert_eq!(default.origin(private).unwrap(), "https://10.0.0.7:8766");
        assert_eq!(default.auth, AuthMode::Paired);
        assert!(default.origin("0.0.0.0:8766".parse().unwrap()).is_err());
        for url in [
            "http://example.test",
            "https://u:p@example.test",
            "https://example.test/path",
            "https://example.test/?secret=x",
            "https://example.test/#x",
        ] {
            assert!(validate_origin(url).is_err());
        }
        assert!(serde_json::from_value::<ManagementConfig>(json!({"auth":"automatic"})).is_err());
        assert!(serde_json::from_value::<Request>(json!({"type":"status","model":"x"})).is_err());
    }
}
