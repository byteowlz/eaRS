#![cfg(unix)]
use super::*;
use crate::management::{client::Client, tls};
use base64::{Engine as _, engine::general_purpose::STANDARD};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("ears-management-http-{}", uuid::Uuid::new_v4())))
    }
    async fn server(&self, auth: AuthMode) -> ManagementServer {
        start(
            &ManagementConfig {
                enabled: true,
                auth,
                listen: "127.0.0.1:0".into(),
                public_url: None,
            },
            &self.0,
        )
        .await
        .unwrap()
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn paired_https_rejects_unsigned_replays_revoked_and_ungranted_clients() {
    let fixture = Fixture::new();
    let server = fixture.server(AuthMode::Paired).await;
    let ticket = pairing_ticket(&fixture.0, true).unwrap();
    let certificate = STANDARD.decode(&ticket.certificate_der).unwrap();
    assert!(
        Client::open(&server.origin, Some(&certificate))
            .await
            .is_err()
    );
    let client = Client::pair(&ticket, "synthetic desktop").await.unwrap();
    assert!(
        Client::pair(&ticket, "second desktop").await.is_err(),
        "ticket consumed atomically"
    );
    let status = client.call(&Request::Status {}).await.unwrap();
    assert_eq!(status["model_reload_available"], false);
    assert_eq!(status["inference_attached"], false);
    server
        .update_backend(BackendStatus {
            loaded_engines: vec!["synthetic".into()],
            default_engine: Some("synthetic".into()),
        })
        .unwrap();
    assert_eq!(
        client.call(&Request::Catalog {}).await.unwrap()["loaded_engines"],
        json!(["synthetic"])
    );
    let path = fixture.0.join("client.json");
    client.save(&path).unwrap();
    assert!(
        client.save(&path).is_err(),
        "never overwrite another client's credentials"
    );
    let client = Client::load(&path).unwrap();
    let envelope = client.signed_request(&Request::Status {}).unwrap();
    let http = tls::http(Some(&ticket.certificate_der), None).unwrap();
    let endpoint = format!("{}/v1/management/rpc", server.origin);
    assert_eq!(
        http.post(&endpoint)
            .json(&envelope)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        http.post(&endpoint)
            .json(&envelope)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let readonly = pairing_ticket(&fixture.0, false).unwrap();
    let ungranted = Client::pair(&readonly, "not an operator").await.unwrap();
    assert!(ungranted.call(&Request::Status {}).await.is_err());
    Store::open(&fixture.0)
        .unwrap()
        .revoke(client.device_id().unwrap())
        .unwrap();
    assert!(client.call(&Request::Status {}).await.is_err());
    // There is deliberately no anonymous endpoint to create enrollment tickets.
    assert_eq!(
        http.post(format!("{}/v1/management/ticket", server.origin))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn explicit_open_mode_needs_no_pairing_but_cannot_claim_unimplemented_model_reload() {
    let fixture = Fixture::new();
    let server = fixture.server(AuthMode::Open).await;
    let ticket = pairing_ticket(&fixture.0, true).unwrap();
    let cert = STANDARD.decode(&ticket.certificate_der).unwrap();
    let client = Client::open(&server.origin, Some(&cert)).await.unwrap();
    assert!(client.device_id().is_none());
    assert_eq!(
        client.call(&Request::Status {}).await.unwrap()["model_reload_available"],
        false
    );
    let http = tls::http(Some(&ticket.certificate_der), None).unwrap();
    let endpoint = format!("{}/v1/management/open", server.origin);
    let unsupported = json!({"server_id":client.server_id,"request":{"type":"set_model","model":"arbitrary/path"}});
    assert_eq!(
        http.post(&endpoint)
            .json(&unsupported)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    let wrong_server = json!({"server_id":"elsewhere","request":{"type":"status"}});
    assert_eq!(
        http.post(&endpoint)
            .json(&wrong_server)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    assert_eq!(
        http.post(&endpoint)
            .header("content-type", "application/json")
            .body(" ".repeat(MAX_BODY + 1))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn restart_and_mode_changes_preserve_pairings_revocation_and_server_key() {
    let fixture = Fixture::new();
    let first = fixture.server(AuthMode::Paired).await;
    let ticket = pairing_ticket(&fixture.0, true).unwrap();
    let mut good = Client::pair(&ticket, "retained").await.unwrap();
    let revoked = Client::pair(&pairing_ticket(&fixture.0, true).unwrap(), "revoked")
        .await
        .unwrap();
    Store::open(&fixture.0)
        .unwrap()
        .revoke(revoked.device_id().unwrap())
        .unwrap();
    let initial_devices = Store::open(&fixture.0).unwrap().devices().unwrap();
    let server_id = good.server_id.clone();
    let old_identity = std::fs::read(fixture.0.join("tls-identity.json")).unwrap();
    drop(first);
    let second = fixture.server(AuthMode::Open).await;
    good.url = second.origin.clone();
    assert_eq!(
        good.call(&Request::Status {}).await.unwrap()["protocol"],
        PROTOCOL
    );
    assert_eq!(
        Store::open(&fixture.0).unwrap().server_id().unwrap(),
        server_id
    );
    assert_eq!(
        Store::open(&fixture.0).unwrap().devices().unwrap().len(),
        initial_devices.len()
    );
    let mut revoked = revoked;
    revoked.url = second.origin.clone();
    assert!(
        revoked.call(&Request::Status {}).await.is_err(),
        "signed credentials never silently downgrade to open"
    );
    drop(second);
    let third = fixture.server(AuthMode::Paired).await;
    good.url = third.origin.clone();
    revoked.url = third.origin.clone();
    assert!(good.call(&Request::Status {}).await.is_ok());
    assert!(revoked.call(&Request::Status {}).await.is_err());
    let new_identity = std::fs::read(fixture.0.join("tls-identity.json")).unwrap();
    let old: Value = serde_json::from_slice(&old_identity).unwrap();
    let new: Value = serde_json::from_slice(&new_identity).unwrap();
    assert!(
        old["key_pem"] == new["key_pem"],
        "server key must survive mode/restart/address changes"
    );
}

#[tokio::test]
async fn ipv6_loopback_uses_an_ip_subject_alternative_name() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return; // IPv6 may be disabled by the test host, not by the protocol.
    }
    let fixture = Fixture::new();
    let config = ManagementConfig {
        enabled: true,
        auth: AuthMode::Open,
        listen: "[::1]:0".into(),
        public_url: None,
    };
    let server = start(&config, &fixture.0).await.unwrap().unwrap();
    let ticket = pairing_ticket(&fixture.0, true).unwrap();
    let certificate = STANDARD.decode(&ticket.certificate_der).unwrap();
    let client = Client::open(&server.origin, Some(&certificate))
        .await
        .unwrap();
    assert!(client.call(&Request::Status {}).await.is_ok());
}

#[tokio::test]
async fn concurrent_listeners_and_missing_paired_server_identity_fail_closed() {
    let fixture = Fixture::new();
    let server = fixture.server(AuthMode::Paired).await;
    let config = ManagementConfig {
        enabled: true,
        listen: "127.0.0.1:0".into(),
        ..Default::default()
    };
    assert!(
        start(&config, &fixture.0).await.is_err(),
        "one state directory cannot serve two authorities"
    );
    let ticket = pairing_ticket(&fixture.0, true).unwrap();
    let _client = Client::pair(&ticket, "retained trust").await.unwrap();
    drop(server);
    std::fs::remove_file(fixture.0.join("tls-identity.json")).unwrap();
    assert!(
        start(&config, &fixture.0).await.is_err(),
        "missing trusted identity must not silently generate a new one"
    );
}

#[tokio::test]
async fn disabled_management_never_creates_identity_or_listener() {
    let fixture = Fixture::new();
    assert!(
        start(&ManagementConfig::default(), &fixture.0)
            .await
            .unwrap()
            .is_none()
    );
    assert!(!fixture.0.exists());
}
