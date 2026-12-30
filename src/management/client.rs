//! UI/CLI transport with explicit paired or open authority; no SSH or downgrade.
use super::{
    AuthMode, MAX_BODY, PROTOCOL, Request, auth::PairingTicket, now, storage, tls, validate_origin,
};
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use ed25519_dalek::{Signer as _, SigningKey};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use xlatch_wire_auth::{EARS_ADMIN_V1, Enrollment, SignedRequest};

#[derive(Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum Credential {
    Paired {
        device_id: String,
        signing_key: String,
        key_pin: String,
    },
    Open,
}

/// Contains a private client key in paired mode. Never print or derive Debug.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Client {
    pub url: String,
    pub server_id: String,
    certificate_der: Option<String>,
    credential: Credential,
}

async fn response(mut response: reqwest::Response) -> Result<Value> {
    ensure!(
        response.status().is_success(),
        "management request rejected (HTTP {})",
        response.status().as_u16()
    );
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        ensure!(
            bytes.len() + chunk.len() <= MAX_BODY,
            "management response too large"
        );
        bytes.extend_from_slice(&chunk);
    }
    Ok(serde_json::from_slice(&bytes)?)
}

impl Client {
    /// The operator ticket is the first-contact trust anchor, not an ordinary URL.
    pub async fn pair(ticket: &PairingTicket, name: &str) -> Result<Self> {
        validate_origin(&ticket.url)?;
        ensure!(
            ticket.version == 1
                && ticket.expires_at >= now() - 60
                && ticket.expires_at <= now() + 360,
            "expired or unsupported pairing ticket"
        );
        ensure!(
            uuid::Uuid::parse_str(&ticket.server_id).is_ok(),
            "invalid server identity"
        );
        ensure!(
            !name.trim().is_empty() && name.len() <= 120 && !name.contains(['\r', '\n']),
            "invalid client name"
        );
        let mut seed = [0; 32];
        getrandom::fill(&mut seed).map_err(|_| anyhow::anyhow!("client key generation failed"))?;
        let key = SigningKey::from_bytes(&seed);
        let mut enrollment = Enrollment {
            token: ticket.token.clone(),
            name: name.into(),
            public_key: STANDARD.encode(key.verifying_key().as_bytes()),
            signature: String::new(),
        };
        enrollment.signature = STANDARD.encode(
            key.sign(&enrollment.signing_bytes_for(EARS_ADMIN_V1))
                .to_bytes(),
        );
        let http = tls::http(Some(&ticket.certificate_der), None)?;
        let answer = response(
            http.post(format!(
                "{}/v1/management/pair",
                ticket.url.trim_end_matches('/')
            ))
            .json(&enrollment)
            .send()
            .await
            .context("pairing response unavailable; do not automatically retry")?,
        )
        .await?;
        ensure!(
            answer["protocol"] == PROTOCOL && answer["server_id"] == ticket.server_id,
            "pairing server identity mismatch"
        );
        let device_id = answer["device"]["id"]
            .as_str()
            .context("pairing response missing device")?;
        ensure!(
            uuid::Uuid::parse_str(device_id).is_ok(),
            "invalid paired device identity"
        );
        let key_pin = answer["key_pin"]
            .as_str()
            .context("pairing response missing server key pin")?;
        ensure!(
            key_pin.len() == 64 && key_pin.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid server key pin"
        );
        Ok(Self {
            url: ticket.url.trim_end_matches('/').into(),
            server_id: ticket.server_id.clone(),
            certificate_der: Some(ticket.certificate_der.clone()),
            credential: Credential::Paired {
                device_id: device_id.into(),
                signing_key: STANDARD.encode(seed),
                key_pin: key_pin.into(),
            },
        })
    }

    /// Explicit open connection. A self-signed server still needs out-of-band TLS trust.
    pub async fn open(url: &str, certificate_der: Option<&[u8]>) -> Result<Self> {
        validate_origin(url)?;
        let encoded = certificate_der.map(|der| STANDARD.encode(der));
        let http = tls::http(encoded.as_deref(), None)?;
        let health = response(
            http.get(format!("{}/health", url.trim_end_matches('/')))
                .send()
                .await?,
        )
        .await?;
        ensure!(
            health["protocol"] == PROTOCOL
                && health["auth"] == serde_json::to_value(AuthMode::Open)?,
            "server is not in open management mode"
        );
        let server_id = health["server_id"]
            .as_str()
            .context("management server identity missing")?;
        ensure!(
            uuid::Uuid::parse_str(server_id).is_ok(),
            "invalid management server identity"
        );
        Ok(Self {
            url: url.trim_end_matches('/').into(),
            server_id: server_id.into(),
            certificate_der: encoded,
            credential: Credential::Open,
        })
    }

    fn http(&self) -> Result<reqwest::Client> {
        let pin = match &self.credential {
            Credential::Paired { key_pin, .. } => Some(key_pin.clone()),
            Credential::Open => None,
        };
        tls::http(self.certificate_der.as_deref(), pin)
    }

    pub fn signed_request(&self, request: &Request) -> Result<SignedRequest> {
        let Credential::Paired {
            device_id,
            signing_key,
            ..
        } = &self.credential
        else {
            anyhow::bail!("open connections do not have a signing identity");
        };
        let seed: [u8; 32] = STANDARD
            .decode(signing_key)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid client signing key"))?;
        let key = SigningKey::from_bytes(&seed);
        let mut operation = serde_json::to_value(request)?;
        operation
            .as_object_mut()
            .context("management operation must be an object")?
            .insert("server_id".into(), json!(self.server_id));
        let mut envelope = SignedRequest {
            device_id: device_id.clone(),
            timestamp: now(),
            nonce: uuid::Uuid::new_v4().simple().to_string(),
            payload: serde_json::to_string(
                &json!({"server_id":self.server_id,"request":operation}),
            )?,
            signature: String::new(),
        };
        envelope.signature = STANDARD.encode(
            key.sign(&envelope.signing_bytes_for(EARS_ADMIN_V1))
                .to_bytes(),
        );
        Ok(envelope)
    }

    pub async fn call(&self, request: &Request) -> Result<Value> {
        validate_origin(&self.url)?;
        let http = self.http()?;
        let answer = match &self.credential {
            Credential::Paired { .. } => {
                http.post(format!("{}/v1/management/rpc", self.url))
                    .json(&self.signed_request(request)?)
                    .send()
                    .await
            }
            Credential::Open => {
                http.post(format!("{}/v1/management/open", self.url))
                    .json(&json!({"server_id":self.server_id,"request":request}))
                    .send()
                    .await
            }
        }
        .context("management response uncertain; do not automatically retry a mutation")?;
        let answer = response(answer).await?;
        ensure!(
            answer["protocol"] == PROTOCOL && answer["server_id"] == self.server_id,
            "management server identity mismatch"
        );
        answer
            .get("result")
            .cloned()
            .context("management response missing result")
    }

    /// Explicit headless credential file; desktop secure-store integration can use the in-memory client instead.
    pub fn save(&self, path: &Path) -> Result<()> {
        storage::create_private_file(path, &serde_json::to_vec(self)?)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let client: Self =
            serde_json::from_slice(&storage::read_private_file(path, MAX_BODY as u64)?)?;
        validate_origin(&client.url)?;
        Ok(client)
    }
    pub fn device_id(&self) -> Option<&str> {
        match &self.credential {
            Credential::Paired { device_id, .. } => Some(device_id),
            Credential::Open => None,
        }
    }
}
