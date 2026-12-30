//! Persistent management-only enrollment and replay protection.
//!
//! The store contains public device keys, never private keys, models or audio.
//! Unix storage must be owner-only; existing unsafe paths are rejected rather
//! than repaired. On Windows, mode checks cannot establish an owner-only ACL:
//! callers must provision a private directory with OS ACLs before use. Private
//! TLS/device-key storage requires its own fail-closed platform policy.

use std::{fs, path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xlatch_wire_auth::EARS_ADMIN_V1;
pub use xlatch_wire_auth::{Enrollment, SignedRequest};

const MAX_TICKETS: i64 = 32;
const MAX_DEVICES: i64 = 128;
const MAX_NONCES: i64 = 10_000;
const MAX_REQUEST_BYTES: usize = 16 * 1024;
const DATABASE_NAME: &str = "management.sqlite3";

/// Secret out-of-band bootstrap. Deliberately does not implement `Debug`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairingTicket {
    pub version: u8,
    pub server_id: String,
    pub url: String,
    /// Base64 certificate DER; certificate validation belongs to the transport.
    pub certificate_der: String,
    pub token: String,
    pub expires_at: i64,
}

/// Public device metadata. A grant is independent of proof of possession.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Device {
    pub id: String,
    pub name: String,
    pub manage_models: bool,
    pub revoked: bool,
}

/// Independent SQLite authority for one management server.
pub struct Store {
    conn: Connection,
}

impl Store {
    /// Open or create private storage without changing shared parent permissions.
    pub fn open(dir: &Path) -> Result<Self> {
        prepare_directory(dir)?;
        // SQLite NOFOLLOW rejects symlinks in any component, including macOS's
        // system /var -> /private/var alias. Reject the supplied directory leaf
        // above, then resolve parent aliases before the no-follow database open.
        let dir = fs::canonicalize(dir).context("cannot resolve management directory")?;
        check_private_path(&dir, true)?;
        let path = dir.join(DATABASE_NAME);
        // Check sidecars too: SQLite may access an existing journal on open.
        for suffix in ["", "-journal", "-wal", "-shm"] {
            check_private_path(&dir.join(format!("{DATABASE_NAME}{suffix}")), false)?;
        }
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => anyhow::bail!("cannot create management database"),
        }
        check_private_path(&path, false)?;
        let conn = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .context("cannot open management database")?;
        conn.busy_timeout(Duration::from_secs(5))?;
        // DELETE keeps sidecars transient and avoids a long-lived shared-memory file.
        conn.execute_batch(
            "PRAGMA journal_mode=DELETE;
             PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS identity (
                 singleton INTEGER PRIMARY KEY CHECK(singleton=1), server_id TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS tickets (
                 hash BLOB PRIMARY KEY, expires_at INTEGER NOT NULL,
                 manage_models INTEGER NOT NULL CHECK(manage_models IN (0,1))
             );
             CREATE TABLE IF NOT EXISTS devices (
                 id TEXT PRIMARY KEY, name TEXT NOT NULL, public_key TEXT NOT NULL,
                 manage_models INTEGER NOT NULL CHECK(manage_models IN (0,1)),
                 revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN (0,1))
             );
             CREATE TABLE IF NOT EXISTS nonces (
                 device_id TEXT NOT NULL REFERENCES devices(id), nonce TEXT NOT NULL,
                 expires_at INTEGER NOT NULL, PRIMARY KEY(device_id,nonce)
             );",
        )?;
        conn.execute(
            "INSERT OR IGNORE INTO identity(singleton,server_id) VALUES(1,?1)",
            [uuid::Uuid::new_v4().to_string()],
        )?;
        let store = Self { conn };
        uuid::Uuid::parse_str(&store.server_id()?)
            .map_err(|_| anyhow::anyhow!("invalid management server identity"))?;
        Ok(store)
    }

    pub fn server_id(&self) -> Result<String> {
        Ok(self.conn.query_row(
            "SELECT server_id FROM identity WHERE singleton=1",
            [],
            |row| row.get(0),
        )?)
    }

    /// Create a five-minute, single-use ticket with an explicit management grant.
    pub fn create_ticket(
        &mut self,
        url: &str,
        certificate_der: &str,
        manage_models: bool,
        now: i64,
    ) -> Result<PairingTicket> {
        validate_origin(url)?;
        ensure!(
            certificate_der.len() <= 64 * 1024,
            "invalid certificate bounds"
        );
        let certificate = STANDARD
            .decode(certificate_der)
            .map_err(|_| anyhow::anyhow!("invalid certificate encoding"))?;
        ensure!(!certificate.is_empty(), "empty certificate");
        let expires_at = now
            .checked_add(300)
            .context("invalid ticket creation time")?;
        let server_id = self.server_id()?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM tickets WHERE expires_at<=?1", [now])?;
        let count: i64 = tx.query_row("SELECT count(*) FROM tickets", [], |row| row.get(0))?;
        ensure!(count < MAX_TICKETS, "too many live pairing tickets");
        let token = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        tx.execute(
            "INSERT INTO tickets(hash,expires_at,manage_models) VALUES(?1,?2,?3)",
            params![ticket_hash(&token), expires_at, manage_models],
        )?;
        tx.commit()?;
        Ok(PairingTicket {
            version: 1,
            server_id,
            url: url.to_owned(),
            certificate_der: certificate_der.to_owned(),
            token,
            expires_at,
        })
    }

    /// Verify possession, then atomically consume the ticket and persist the key.
    pub fn enroll(&mut self, request: &Enrollment, now: i64) -> Result<Device> {
        ensure!(
            request.token.len() == 64
                && request.token.bytes().all(|b| b.is_ascii_hexdigit())
                && request.public_key.len() <= 64
                && request.signature.len() <= 128,
            "invalid enrollment"
        );
        request
            .verify_for(EARS_ADMIN_V1)
            .map_err(|_| anyhow::anyhow!("invalid enrollment proof"))?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM tickets WHERE expires_at<=?1", [now])?;
        let hash = ticket_hash(&request.token);
        let manage_models: bool = tx
            .query_row(
                "SELECT manage_models FROM tickets WHERE hash=?1 AND expires_at>?2",
                params![hash, now],
                |row| row.get(0),
            )
            .optional()?
            .context("invalid or expired pairing ticket")?;
        let count: i64 = tx.query_row("SELECT count(*) FROM devices", [], |row| row.get(0))?;
        // Revoked identities still count: history cannot grow without a bound.
        ensure!(count < MAX_DEVICES, "device limit reached");
        let device = Device {
            id: uuid::Uuid::new_v4().to_string(),
            name: request.name.clone(),
            manage_models,
            revoked: false,
        };
        tx.execute(
            "INSERT INTO devices(id,name,public_key,manage_models) VALUES(?1,?2,?3,?4)",
            params![device.id, device.name, request.public_key, manage_models],
        )?;
        ensure!(
            tx.execute("DELETE FROM tickets WHERE hash=?1", [hash])? == 1,
            "pairing ticket already used"
        );
        tx.commit()?;
        Ok(device)
    }

    pub fn devices(&self) -> Result<Vec<Device>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id,name,manage_models,revoked FROM devices ORDER BY name,id")?;
        Ok(stmt
            .query_map([], |row| {
                Ok(Device {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    manage_models: row.get(2)?,
                    revoked: row.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn revoke(&mut self, id: &str) -> Result<()> {
        ensure!(
            self.conn
                .execute("UPDATE devices SET revoked=1 WHERE id=?1", [id])?
                == 1,
            "device not found"
        );
        Ok(())
    }

    /// Authenticate an exact payload and durably reserve its nonce before dispatch.
    /// Both envelope and operation must explicitly name this server identity.
    pub fn authenticate(&mut self, request: &SignedRequest, now: i64) -> Result<serde_json::Value> {
        ensure!(
            request.payload.len() <= MAX_REQUEST_BYTES,
            "management payload too large"
        );
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let key: String = tx
            .query_row(
                "SELECT public_key FROM devices WHERE id=?1 AND revoked=0 AND manage_models=1",
                [&request.device_id],
                |row| row.get(0),
            )
            .optional()?
            .context("unknown, revoked or unauthorized device")?;
        request
            .verify_for(EARS_ADMIN_V1, &key, now)
            .map_err(|_| anyhow::anyhow!("invalid management request proof"))?;
        let payload: serde_json::Value = serde_json::from_str(&request.payload)
            .map_err(|_| anyhow::anyhow!("invalid management payload"))?;
        let server_id: String = tx.query_row(
            "SELECT server_id FROM identity WHERE singleton=1",
            [],
            |row| row.get(0),
        )?;
        let body = payload
            .get("request")
            .filter(|value| value.is_object())
            .context("invalid management envelope")?;
        ensure!(
            payload.get("server_id").and_then(|value| value.as_str()) == Some(server_id.as_str())
                && body.get("server_id").and_then(|value| value.as_str())
                    == Some(server_id.as_str()),
            "management server identity mismatch"
        );
        tx.execute("DELETE FROM nonces WHERE expires_at<?1", [now])?;
        let count: i64 = tx.query_row("SELECT count(*) FROM nonces", [], |row| row.get(0))?;
        ensure!(count < MAX_NONCES, "management replay cache full");
        tx.execute(
            "INSERT INTO nonces(device_id,nonce,expires_at) VALUES(?1,?2,?3)",
            params![
                request.device_id,
                request.nonce,
                request.timestamp.saturating_add(60)
            ],
        )
        .map_err(|_| anyhow::anyhow!("management nonce unavailable"))?;
        tx.commit()?;
        Ok(body.clone())
    }
}

fn ticket_hash(token: &str) -> Vec<u8> {
    Sha256::digest(token.as_bytes()).to_vec()
}

fn validate_origin(url: &str) -> Result<()> {
    super::validate_origin(url).map(|_| ())
}

fn prepare_directory(dir: &Path) -> Result<()> {
    if fs::symlink_metadata(dir).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound) {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        // Deliberately non-recursive: the caller owns the parent hierarchy.
        match builder.create(dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => anyhow::bail!("cannot create private management directory"),
        }
    }
    check_private_path(dir, true)
}

fn check_private_path(path: &Path, directory: bool) -> Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if !directory && error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => anyhow::bail!("cannot inspect management storage permissions"),
    };
    ensure!(
        !metadata.file_type().is_symlink()
            && if directory {
                metadata.is_dir()
            } else {
                metadata.is_file()
            },
        "management storage must not be a symlink or unexpected file type"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let expected = if directory { 0o700 } else { 0o600 };
        ensure!(
            metadata.permissions().mode() & 0o777 == expected,
            "management storage must be owner-only"
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
