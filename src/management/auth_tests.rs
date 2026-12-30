use super::*;
use ed25519_dalek::{Signer, SigningKey};
use std::path::PathBuf;
use xlatch_wire_auth::{CROSSLATCH_V1, SigningDomain};

const NOW: i64 = 1_800_000_000;

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("ears-auth-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn store_path(&self) -> PathBuf {
        self.0.join("private")
    }

    fn open(&self) -> Store {
        Store::open(&self.store_path()).unwrap()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn key() -> SigningKey {
    let mut bytes = [0_u8; 32];
    bytes[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    bytes[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    SigningKey::from_bytes(&bytes)
}

fn ticket(store: &mut Store, grant: bool) -> PairingTicket {
    store
        .create_ticket("https://localhost:8443/", "AQID", grant, NOW)
        .unwrap()
}

fn enrollment(ticket: &PairingTicket, key: &SigningKey, domain: SigningDomain) -> Enrollment {
    let mut request = Enrollment {
        token: ticket.token.clone(),
        name: "Test device".into(),
        public_key: STANDARD.encode(key.verifying_key().as_bytes()),
        signature: String::new(),
    };
    request.signature = STANDARD.encode(key.sign(&request.signing_bytes_for(domain)).to_bytes());
    request
}

fn enroll_device(store: &mut Store, grant: bool) -> (Device, SigningKey) {
    let key = key();
    let ticket = ticket(store, grant);
    let device = store
        .enroll(&enrollment(&ticket, &key, EARS_ADMIN_V1), NOW)
        .unwrap();
    (device, key)
}

fn signed_payload(
    device: &Device,
    key: &SigningKey,
    payload: String,
    timestamp: i64,
    nonce: &str,
    domain: SigningDomain,
) -> SignedRequest {
    let mut request = SignedRequest {
        device_id: device.id.clone(),
        timestamp,
        nonce: nonce.to_owned(),
        payload,
        signature: String::new(),
    };
    request.signature = STANDARD.encode(key.sign(&request.signing_bytes_for(domain)).to_bytes());
    request
}

fn request(store: &Store, device: &Device, key: &SigningKey, nonce: &str) -> SignedRequest {
    let id = store.server_id().unwrap();
    signed_payload(
        device,
        key,
        serde_json::json!({"server_id":id,"request":{"server_id":id,"op":"list"}}).to_string(),
        NOW,
        nonce,
        EARS_ADMIN_V1,
    )
}

#[test]
fn enrollment_is_single_use_and_store_persists_only_ticket_hash() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let ticket = ticket(&mut store, true);
    assert_eq!(ticket.version, 1);
    assert_eq!(ticket.expires_at, NOW + 300);
    assert_eq!(ticket.token.len(), 64);
    let saved_hash: Vec<u8> = store
        .conn
        .query_row("SELECT hash FROM tickets", [], |row| row.get(0))
        .unwrap();
    assert_eq!(saved_hash, ticket_hash(&ticket.token));
    let data = fs::read(dir.store_path().join(DATABASE_NAME)).unwrap();
    assert!(
        !data
            .windows(ticket.token.len())
            .any(|window| window == ticket.token.as_bytes())
    );
    let enrollment = enrollment(&ticket, &key(), EARS_ADMIN_V1);
    let device = store.enroll(&enrollment, NOW).unwrap();
    assert!(device.manage_models);
    assert!(!device.revoked);
    assert_eq!(device.name, "Test device");
    assert!(store.enroll(&enrollment, NOW).is_err());
    assert_eq!(store.devices().unwrap().len(), 1);
}

#[test]
fn invalid_proofs_do_not_consume_tickets_and_domains_are_distinct() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let ticket = ticket(&mut store, true);
    let key = key();
    assert!(
        store
            .enroll(&enrollment(&ticket, &key, CROSSLATCH_V1), NOW)
            .is_err()
    );
    let valid = enrollment(&ticket, &key, EARS_ADMIN_V1);
    let mut invalid = valid.clone();
    invalid.signature = STANDARD.encode([0_u8; 64]);
    assert!(store.enroll(&invalid, NOW).is_err());
    store.enroll(&valid, NOW).unwrap();
}

#[test]
fn expired_unknown_and_malformed_tickets_are_rejected_without_secret_errors() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let ticket = ticket(&mut store, true);
    let key = key();
    let proof = enrollment(&ticket, &key, EARS_ADMIN_V1);
    let error = store.enroll(&proof, ticket.expires_at).unwrap_err();
    assert!(!format!("{error:#}").contains(&ticket.token));
    let mut unknown = ticket.clone();
    unknown.token = "a".repeat(64);
    assert!(
        store
            .enroll(&enrollment(&unknown, &key, EARS_ADMIN_V1), NOW)
            .is_err()
    );
    for token in ["bad".to_owned(), "!".repeat(64)] {
        unknown.token = token;
        assert!(
            store
                .enroll(&enrollment(&unknown, &key, EARS_ADMIN_V1), NOW)
                .is_err()
        );
    }
}

#[test]
fn ticket_creation_rejects_non_origins_and_bad_certificate_encoding() {
    let dir = TestDir::new();
    let mut store = dir.open();
    for url in [
        "http://localhost/",
        "not a URL",
        "https://user:password@localhost/",
        "https://localhost/api",
        "https://localhost/api/..",
        "https://@localhost/",
        "https://localhost/\n",
        "https://localhost/?x=1",
        "https://localhost/#fragment",
    ] {
        let error = store.create_ticket(url, "AQID", true, NOW).err().unwrap();
        assert!(!format!("{error:#}").contains("password"));
    }
    for certificate in ["".to_owned(), "%%%".to_owned(), "A".repeat(64 * 1024 + 1)] {
        assert!(
            store
                .create_ticket("https://localhost/", &certificate, true, NOW)
                .is_err()
        );
    }
    assert!(
        store
            .create_ticket("https://localhost/", "AQID", true, i64::MAX)
            .is_err()
    );
    store
        .create_ticket("https://[::1]:8443", "AQID", true, NOW)
        .unwrap();
}

#[test]
fn signed_requests_require_exact_payload_and_management_domain() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let (device, key) = enroll_device(&mut store, true);
    let valid = request(&store, &device, &key, "request-nonce-0001");
    let mut changed = valid.clone();
    changed.payload.push(' ');
    assert!(store.authenticate(&changed, NOW).is_err());
    let wrong_domain = signed_payload(
        &device,
        &key,
        valid.payload.clone(),
        NOW,
        &valid.nonce,
        CROSSLATCH_V1,
    );
    assert!(store.authenticate(&wrong_domain, NOW).is_err());
    let forged = signed_payload(
        &device,
        &super::tests::key(),
        valid.payload.clone(),
        NOW,
        &valid.nonce,
        EARS_ADMIN_V1,
    );
    assert!(store.authenticate(&forged, NOW).is_err());
    let body = store.authenticate(&valid, NOW).unwrap();
    assert_eq!(body["op"], "list");
    assert_eq!(body["server_id"], store.server_id().unwrap());
    assert!(store.authenticate(&valid, NOW).is_err());
}

#[test]
fn both_envelope_and_operation_bind_the_server_identity() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let (device, key) = enroll_device(&mut store, true);
    let id = store.server_id().unwrap();
    let other = uuid::Uuid::new_v4().to_string();
    let payloads = [
        serde_json::json!({"server_id":other,"request":{"server_id":id}}),
        serde_json::json!({"server_id":id,"request":{"server_id":other}}),
        serde_json::json!({"request":{"server_id":id}}),
        serde_json::json!({"server_id":id,"request":{}}),
        serde_json::json!({"server_id":id,"request":[]}),
    ];
    for payload in payloads {
        let request = signed_payload(
            &device,
            &key,
            payload.to_string(),
            NOW,
            "server-binding-0001",
            EARS_ADMIN_V1,
        );
        assert!(store.authenticate(&request, NOW).is_err());
    }
    let valid = request(&store, &device, &key, "server-binding-0001");
    store.authenticate(&valid, NOW).unwrap();
}

#[test]
fn management_grant_and_current_revocation_are_enforced() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let (ungranted, key) = enroll_device(&mut store, false);
    let ungranted_request = request(&store, &ungranted, &key, "ungranted-nonce-0001");
    assert!(store.authenticate(&ungranted_request, NOW).is_err());
    let (device, key) = enroll_device(&mut store, true);
    let request = request(&store, &device, &key, "revocation-nonce-0001");
    store.revoke(&device.id).unwrap();
    assert!(store.authenticate(&request, NOW).is_err());
    assert!(
        store
            .devices()
            .unwrap()
            .iter()
            .any(|value| value.id == device.id && value.revoked)
    );
    assert!(store.revoke("unknown").is_err());
}

#[test]
fn server_identity_devices_and_replay_protection_survive_restart() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let id = store.server_id().unwrap();
    let (device, key) = enroll_device(&mut store, true);
    let request = request(&store, &device, &key, "persistent-nonce-0001");
    store.authenticate(&request, NOW).unwrap();
    drop(store);
    let mut reopened = dir.open();
    assert_eq!(reopened.server_id().unwrap(), id);
    assert_eq!(reopened.devices().unwrap()[0].id, device.id);
    assert!(reopened.authenticate(&request, NOW).is_err());
}

#[test]
fn requests_enforce_clock_window_nonce_shape_and_payload_bound() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let (device, key) = enroll_device(&mut store, true);
    let valid = request(&store, &device, &key, "clock-test-nonce-0001");
    for timestamp in [NOW - 61, NOW + 61, i64::MIN, i64::MAX] {
        let proof = signed_payload(
            &device,
            &key,
            valid.payload.clone(),
            timestamp,
            &valid.nonce,
            EARS_ADMIN_V1,
        );
        assert!(store.authenticate(&proof, NOW).is_err());
    }
    for nonce in [
        "short".to_owned(),
        "a".repeat(121),
        "contains newline\n".to_owned(),
    ] {
        let proof = signed_payload(
            &device,
            &key,
            valid.payload.clone(),
            NOW,
            &nonce,
            EARS_ADMIN_V1,
        );
        assert!(store.authenticate(&proof, NOW).is_err());
    }
    let too_large = signed_payload(
        &device,
        &key,
        " ".repeat(MAX_REQUEST_BYTES + 1),
        NOW,
        &valid.nonce,
        EARS_ADMIN_V1,
    );
    assert!(store.authenticate(&too_large, NOW).is_err());
    for (index, timestamp) in [NOW - 60, NOW + 60].into_iter().enumerate() {
        let proof = signed_payload(
            &device,
            &key,
            valid.payload.clone(),
            timestamp,
            &format!("boundary-nonce-{index:04}"),
            EARS_ADMIN_V1,
        );
        store.authenticate(&proof, NOW).unwrap();
    }
}

#[test]
fn live_ticket_and_total_device_bounds_cannot_be_bypassed() {
    let dir = TestDir::new();
    let mut store = dir.open();
    for _ in 0..MAX_TICKETS {
        ticket(&mut store, true);
    }
    assert!(
        store
            .create_ticket("https://localhost/", "AQID", true, NOW)
            .is_err()
    );
    let fresh = store
        .create_ticket("https://localhost/", "AQID", true, NOW + 300)
        .unwrap();
    assert_eq!(
        store
            .conn
            .query_row("SELECT count(*) FROM tickets", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    let key = key();
    let public = STANDARD.encode(key.verifying_key().as_bytes());
    for index in 0..MAX_DEVICES {
        store.conn.execute(
            "INSERT INTO devices(id,name,public_key,manage_models,revoked) VALUES(?1,'bounded',?2,1,1)",
            params![format!("bounded-{index}"), public],
        ).unwrap();
    }
    assert!(
        store
            .enroll(&enrollment(&fresh, &key, EARS_ADMIN_V1), NOW + 300)
            .is_err()
    );
    // Refusal must not burn a still-live ticket.
    assert_eq!(
        store
            .conn
            .query_row("SELECT count(*) FROM tickets", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
}

#[test]
fn replay_cache_has_a_hard_live_bound_and_expired_rows_are_reclaimed() {
    let dir = TestDir::new();
    let mut store = dir.open();
    let (device, key) = enroll_device(&mut store, true);
    {
        let tx = store.conn.transaction().unwrap();
        for index in 0..MAX_NONCES {
            tx.execute(
                "INSERT INTO nonces(device_id,nonce,expires_at) VALUES(?1,?2,?3)",
                params![device.id, format!("bounded-nonce-{index:05}"), NOW + 60],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }
    let proof = request(&store, &device, &key, "cache-capacity-0001");
    assert!(store.authenticate(&proof, NOW).is_err());
    let fresh = signed_payload(
        &device,
        &key,
        proof.payload,
        NOW + 61,
        &proof.nonce,
        EARS_ADMIN_V1,
    );
    store.authenticate(&fresh, NOW + 61).unwrap();
    assert_eq!(
        store
            .conn
            .query_row("SELECT count(*) FROM nonces", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
}

#[cfg(unix)]
#[test]
fn private_modes_are_created_without_changing_shared_parent() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TestDir::new();
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755)).unwrap();
    let store = dir.open();
    assert_eq!(
        fs::metadata(&dir.0).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        fs::metadata(dir.store_path()).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(dir.store_path().join(DATABASE_NAME))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(store);
    fs::set_permissions(dir.store_path(), fs::Permissions::from_mode(0o750)).unwrap();
    assert!(Store::open(&dir.store_path()).is_err());
    fs::set_permissions(dir.store_path(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(
        dir.store_path().join(DATABASE_NAME),
        fs::Permissions::from_mode(0o644),
    )
    .unwrap();
    assert!(Store::open(&dir.store_path()).is_err());
}

#[cfg(unix)]
#[test]
fn directory_database_and_sidecar_symlinks_are_rejected() {
    use std::os::unix::fs::symlink;
    let dir = TestDir::new();
    let actual = dir.0.join("actual");
    fs::create_dir(&actual).unwrap();
    symlink(&actual, dir.store_path()).unwrap();
    assert!(Store::open(&dir.store_path()).is_err());
    fs::remove_file(dir.store_path()).unwrap();
    drop(dir.open());
    let database = dir.store_path().join(DATABASE_NAME);
    fs::rename(&database, actual.join("database")).unwrap();
    symlink(actual.join("database"), &database).unwrap();
    assert!(Store::open(&dir.store_path()).is_err());
    fs::remove_file(&database).unwrap();
    fs::rename(actual.join("database"), &database).unwrap();
    symlink(
        actual.join("journal"),
        dir.store_path().join(format!("{DATABASE_NAME}-journal")),
    )
    .unwrap();
    assert!(Store::open(&dir.store_path()).is_err());
}
