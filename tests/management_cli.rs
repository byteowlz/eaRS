//! Actual CLI pairing flow against an owned, engine-free loopback HTTPS process.
#![cfg(unix)]
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, Instant},
};

struct Fixture {
    root: PathBuf,
    server: Option<Child>,
}
impl Fixture {
    fn new() -> Self {
        use std::os::unix::fs::DirBuilderExt;
        let root =
            std::env::temp_dir().join(format!("ears-management-cli-{}", uuid::Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        Self { root, server: None }
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ears"));
        command
            .env_clear()
            .env("HOME", self.root.join("home"))
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .args(["server", "management", "--data-dir"])
            .arg(self.root.join("management"));
        command
    }
    fn invoke(&self, arguments: &[&str]) -> Output {
        self.command().args(arguments).output().unwrap()
    }
    fn json(&self, arguments: &[&str]) -> Value {
        let output = self.invoke(arguments);
        assert!(
            output.status.success(),
            "CLI failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
    fn start(&mut self, mode: &str) -> String {
        let log = fs::File::create(self.root.join("server.log")).unwrap();
        let child = self
            .command()
            .args(["run", "--listen", "127.0.0.1:0", "--auth", mode])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log)
            .spawn()
            .unwrap();
        self.server = Some(child);
        let deadline = Instant::now() + Duration::from_secs(15);
        let path = self.root.join("management/tls-identity.json");
        loop {
            assert!(
                Instant::now() < deadline,
                "owned test listener did not become ready"
            );
            assert!(
                self.server.as_mut().unwrap().try_wait().unwrap().is_none(),
                "owned test listener exited"
            );
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(identity) = serde_json::from_slice::<Value>(&bytes) {
                    if let Some(origin) = identity["origin"].as_str() {
                        let address = origin.trim_start_matches("https://");
                        if std::net::TcpStream::connect_timeout(
                            &address.parse().unwrap(),
                            Duration::from_millis(100),
                        )
                        .is_ok()
                        {
                            return origin.to_owned();
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    fn path(&self, path: &Path) -> String {
        path.to_str().unwrap().to_owned()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(mut child) = self.server.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn cli_pair_connect_status_catalog_and_individual_revocation() {
    let mut fixture = Fixture::new();
    fixture.start("paired");
    let ticket = fixture.json(&["pair", "--manage-models"]);
    let identity = fixture.path(&fixture.root.join("clients/desktop.json"));
    let connected = fixture.json(&[
        "connect",
        "--ticket",
        ticket["ticket_file"].as_str().unwrap(),
        "--name",
        "synthetic desktop",
        "--identity",
        &identity,
    ]);
    let device_id = connected["device_id"].as_str().unwrap();
    assert_eq!(
        fixture.json(&["status", "--identity", &identity])["model_reload_available"],
        false
    );
    assert_eq!(
        fixture.json(&["catalog", "--identity", &identity])["loaded_engines"],
        serde_json::json!([])
    );
    let clients = fixture.json(&["clients"]);
    assert_eq!(clients.as_array().unwrap().len(), 1);
    assert_eq!(clients[0]["manage_models"], true);
    assert_eq!(clients[0]["revoked"], false);
    assert_eq!(fixture.json(&["revoke", device_id])["revoked"], device_id);
    assert!(
        !fixture
            .invoke(&["status", "--identity", &identity])
            .status
            .success()
    );
    assert!(
        !fixture
            .invoke(&[
                "connect",
                "--ticket",
                ticket["ticket_file"].as_str().unwrap(),
                "--name",
                "repeat",
                "--identity",
                &identity
            ])
            .status
            .success()
    );
}

#[test]
fn cli_open_mode_is_explicit_and_still_requires_tls_trust() {
    let mut fixture = Fixture::new();
    let origin = fixture.start("open");
    let identity = fixture.path(&fixture.root.join("clients/open.json"));
    // Even an open deployment must not silently accept a self-signed certificate.
    assert!(
        !fixture
            .invoke(&["open", "--url", &origin, "--identity", &identity])
            .status
            .success()
    );
    let tls: Value = serde_json::from_slice(
        &fs::read(fixture.root.join("management/tls-identity.json")).unwrap(),
    )
    .unwrap();
    let certificate = fixture.root.join("public-certificate.der");
    fs::write(
        &certificate,
        STANDARD
            .decode(tls["certificate_der"].as_str().unwrap())
            .unwrap(),
    )
    .unwrap();
    let result = fixture.json(&[
        "open",
        "--url",
        &origin,
        "--certificate",
        &fixture.path(&certificate),
        "--identity",
        &identity,
    ]);
    assert_eq!(result["auth"], "open");
    assert_eq!(
        fixture.json(&["status", "--identity", &identity])["inference_attached"],
        false
    );
    assert_eq!(
        fixture.json(&["clients"]),
        serde_json::json!([]),
        "open creates no paired identities"
    );
}
