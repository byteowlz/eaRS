//! Voxtral Realtime engine, served by the `ears-voxtral/1` sidecar.
//!
//! The model (Voxtral Mini 4B Realtime, Apache-2.0) runs out of process in
//! `tools/voxtral-sidecar`: on Apple Silicon through MLX with packed
//! multi-stream batching, on NVIDIA as an adapter to vLLM's `/v1/realtime`.
//! The server either supervises a sidecar it spawns from a configured command
//! (private Unix socket, random token, stdin held open so the sidecar exits
//! with us) or connects to a configured endpoint.
//!
//! One eaRS session is one sidecar connection. Audio, utterance boundaries and
//! the terminal drain go through a single bounded FIFO and one socket, and the
//! sidecar answers in the same order, so `dictation-drain/1` is honest:
//! all `Word`s of accepted audio, then the cumulative `Final`, then `Drained`.
//! The sidecar resamples 24 kHz client audio statefully (soxr).
//!
//! Voxtral Realtime has no language control (neither mlx-audio nor vLLM can
//! force one), so this engine advertises no languages and rejects
//! `setlanguage`. Protocol: tools/voxtral-sidecar/README.md, docs/voxtral.md.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, bounded};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::server::engine::{Engine, EngineKind, EngineSession, queue_command};
use crate::server::{SessionSink, current_timestamp};
use crate::{TranscriptionSink, WebSocketMessage, WordTimestamp};

pub const PROTOCOL: &str = "ears-voxtral/1";
const SERVER_SAMPLE_RATE: u32 = 24_000;
const KIND_JSON: u8 = b'J';
const KIND_AUDIO: u8 = b'A';
const MAX_FRAME: usize = 1 << 20;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const READ_TICK: Duration = Duration::from_millis(200);
const TOKEN_ENV: &str = "EARS_VOXTRAL_TOKEN";

/// How the server reaches the sidecar.
#[derive(Debug, Clone)]
pub struct VoxtralEngineConfig {
    /// Connect to an already running sidecar: `unix:/path` or `tcp:host:port`.
    pub endpoint: Option<String>,
    /// Spawn and supervise a sidecar: program and arguments of
    /// `ears-voxtral-sidecar serve`. The server appends `--listen`,
    /// `--max-streams`, `--token-env` and `--exit-on-stdin-eof`.
    pub command: Vec<String>,
    /// Extra arguments for a spawned sidecar (model, revision, delay, backend).
    pub args: Vec<String>,
    /// Shared token for a TCP `endpoint` (the spawned sidecar gets a random one).
    pub token: Option<String>,
    /// Bound on model load for a spawned sidecar.
    pub startup_timeout: Duration,
    /// Bound on the final drain after `stop`/disconnect; on expiry the
    /// session ends without Final/ACK and its slot is released.
    pub finish_timeout: Duration,
}

impl Default for VoxtralEngineConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            command: Vec::new(),
            args: Vec::new(),
            token: None,
            startup_timeout: Duration::from_secs(300),
            finish_timeout: Duration::from_secs(8),
        }
    }
}

// --- transport ---------------------------------------------------------

enum Conn {
    #[cfg(unix)]
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Conn {
    fn connect(endpoint: &str, timeout: Duration) -> Result<Self> {
        if let Some(path) = endpoint.strip_prefix("unix:") {
            #[cfg(unix)]
            {
                let stream = UnixStream::connect(path)
                    .with_context(|| format!("connecting to voxtral sidecar at {endpoint}"))?;
                return Ok(Conn::Unix(stream));
            }
            #[cfg(not(unix))]
            {
                let _ = path;
                bail!("unix sockets are not available on this platform; use tcp:host:port");
            }
        }
        if let Some(addr) = endpoint.strip_prefix("tcp:") {
            let addr = addr
                .to_socket_addrs()
                .with_context(|| format!("resolving {endpoint}"))?
                .next()
                .ok_or_else(|| anyhow!("{endpoint} resolves to no address"))?;
            let stream = TcpStream::connect_timeout(&addr, timeout)
                .with_context(|| format!("connecting to voxtral sidecar at {endpoint}"))?;
            let _ = stream.set_nodelay(true);
            return Ok(Conn::Tcp(stream));
        }
        bail!("voxtral endpoint {endpoint:?} must start with unix: or tcp:")
    }

    fn try_clone(&self) -> io::Result<Self> {
        Ok(match self {
            #[cfg(unix)]
            Conn::Unix(s) => Conn::Unix(s.try_clone()?),
            Conn::Tcp(s) => Conn::Tcp(s.try_clone()?),
        })
    }

    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.set_read_timeout(timeout),
            Conn::Tcp(s) => s.set_read_timeout(timeout),
        }
    }

    fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.set_write_timeout(timeout),
            Conn::Tcp(s) => s.set_write_timeout(timeout),
        }
    }

    fn shutdown(&self) {
        let _ = match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.shutdown(Shutdown::Both),
            Conn::Tcp(s) => s.shutdown(Shutdown::Both),
        };
    }
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.read(buf),
            Conn::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.write(buf),
            Conn::Tcp(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Conn::Unix(s) => s.flush(),
            Conn::Tcp(s) => s.flush(),
        }
    }
}

fn write_frame(w: &mut impl Write, kind: u8, payload: &[u8]) -> io::Result<()> {
    let len = payload.len() + 1;
    if len > MAX_FRAME {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "frame too large"));
    }
    let mut buf = Vec::with_capacity(len + 4);
    buf.extend_from_slice(&(len as u32).to_be_bytes());
    buf.push(kind);
    buf.extend_from_slice(payload);
    w.write_all(&buf)
}

fn write_json(w: &mut impl Write, value: &Value) -> io::Result<()> {
    write_frame(w, KIND_JSON, value.to_string().as_bytes())
}

/// Incremental frame decoder, so a read timeout between or inside frames
/// never loses bytes.
#[derive(Default)]
struct FrameReader {
    buf: Vec<u8>,
}

enum ReadOutcome {
    Frame(u8, Vec<u8>),
    Timeout,
    Eof,
}

impl FrameReader {
    fn take_frame(&mut self) -> Result<Option<(u8, Vec<u8>)>> {
        if self.buf.len() < 4 {
            return Ok(None);
        }
        let len = u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
        if len == 0 || len > MAX_FRAME {
            bail!("sidecar sent an invalid frame length {len}");
        }
        if self.buf.len() < 4 + len {
            return Ok(None);
        }
        let kind = self.buf[4];
        let payload = self.buf[5..4 + len].to_vec();
        self.buf.drain(..4 + len);
        Ok(Some((kind, payload)))
    }

    fn read(&mut self, r: &mut impl Read) -> Result<ReadOutcome> {
        loop {
            if let Some((kind, payload)) = self.take_frame()? {
                return Ok(ReadOutcome::Frame(kind, payload));
            }
            let mut chunk = [0u8; 16 * 1024];
            match r.read(&mut chunk) {
                Ok(0) => {
                    if !self.buf.is_empty() {
                        bail!("sidecar closed the connection inside a frame");
                    }
                    return Ok(ReadOutcome::Eof);
                }
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return Ok(ReadOutcome::Timeout);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e).context("reading from voxtral sidecar"),
            }
        }
    }

    /// Next JSON message; timeouts are errors (handshake only).
    fn read_json(&mut self, r: &mut impl Read) -> Result<Value> {
        match self.read(r)? {
            ReadOutcome::Frame(KIND_JSON, payload) => {
                serde_json::from_slice(&payload).context("sidecar sent invalid JSON")
            }
            ReadOutcome::Frame(kind, _) => bail!("unexpected sidecar frame kind {kind:#x}"),
            ReadOutcome::Timeout => bail!("voxtral sidecar did not answer in time"),
            ReadOutcome::Eof => bail!("voxtral sidecar closed the connection"),
        }
    }
}

// --- sidecar location / supervision -------------------------------------

/// Where sessions connect. A supervised sidecar's endpoint is `None` while it
/// is (re)starting.
struct Target {
    endpoint: Mutex<Option<String>>,
    token: Option<String>,
}

struct Supervisor {
    child: Mutex<Option<(Child, ChildStdin)>>,
    stopping: AtomicBool,
    /// Private directory holding the sidecar socket; removed on drop.
    socket_dir: PathBuf,
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.child.lock() {
            if let Some((mut child, stdin)) = guard.take() {
                drop(stdin); // sidecar exits on stdin EOF
                let deadline = Instant::now() + Duration::from_secs(3);
                let mut exited = false;
                while Instant::now() < deadline {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        exited = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                if !exited {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        let _ = std::fs::remove_dir_all(&self.socket_dir);
    }
}

fn private_socket_path() -> Result<PathBuf> {
    // Short base: macOS limits socket paths to 104 bytes.
    let base = if cfg!(target_os = "macos") {
        PathBuf::from("/tmp")
    } else {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
    };
    let dir = base.join(format!(
        "ears-voxtral-{}-{}",
        std::process::id(),
        &uuid::Uuid::new_v4().simple().to_string()[..8]
    ));
    std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(dir.join("s.sock"))
}

/// Start the sidecar and wait for its `{"event":"ready"}` stdout line.
fn spawn_sidecar(
    cfg: &VoxtralEngineConfig,
    socket: &std::path::Path,
    token: &str,
    max_streams: usize,
) -> Result<(Child, ChildStdin, String)> {
    let (program, rest) = cfg
        .command
        .split_first()
        .ok_or_else(|| anyhow!("voxtral sidecar command is empty"))?;
    let mut cmd = Command::new(program);
    cmd.args(rest)
        .args(&cfg.args)
        .arg("--listen")
        .arg(format!("unix:{}", socket.display()))
        .arg("--max-streams")
        .arg(max_streams.to_string())
        .arg("--token-env")
        .arg(TOKEN_ENV)
        .arg("--exit-on-stdin-eof")
        .env(TOKEN_ENV, token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning voxtral sidecar {program:?}"))?;
    let stdin = child.stdin.take().expect("piped stdin");
    let stdout = child.stdout.take().expect("piped stdout");
    let (tx, rx) = bounded::<Result<String>>(1);
    std::thread::Builder::new()
        .name("voxtral-sidecar-stdout".into())
        .spawn(move || {
            let mut ready_sent = false;
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if !ready_sent {
                    if let Ok(v) = serde_json::from_str::<Value>(&line) {
                        if v["event"] == "ready" {
                            ready_sent = true;
                            let listen = v["listen"].as_str().unwrap_or_default().to_string();
                            let _ = tx.send(Ok(listen));
                            continue;
                        }
                    }
                }
                eprintln!("[voxtral-sidecar] {line}");
            }
            if !ready_sent {
                let _ = tx.send(Err(anyhow!("voxtral sidecar exited before it was ready")));
            }
        })?;
    let started = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Ok(listen)) => {
                eprintln!(
                    "[voxtral] sidecar ready at {listen} after {:.1}s",
                    started.elapsed().as_secs_f64()
                );
                return Ok((child, stdin, listen));
            }
            Ok(Err(err)) => {
                let status = child.wait().ok();
                return Err(err.context(format!("sidecar status: {status:?}")));
            }
            Err(_) => {
                if let Ok(Some(status)) = child.try_wait() {
                    bail!("voxtral sidecar exited during startup ({status})");
                }
                if started.elapsed() > cfg.startup_timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!(
                        "voxtral sidecar was not ready within {}s",
                        cfg.startup_timeout.as_secs()
                    );
                }
            }
        }
    }
}

// --- engine -----------------------------------------------------------------

pub struct VoxtralEngine {
    target: Arc<Target>,
    semaphore: Arc<Semaphore>,
    finish_timeout: Duration,
    _supervisor: Option<Arc<Supervisor>>,
    /// Model name the sidecar reported in its `status` reply.
    label: Option<String>,
}

impl VoxtralEngine {
    pub fn load(cfg: VoxtralEngineConfig, max_sessions: usize) -> Result<Self> {
        let max_sessions = max_sessions.max(1);
        if let Some(endpoint) = cfg.endpoint.clone() {
            let mut engine = Self {
                target: Arc::new(Target {
                    endpoint: Mutex::new(Some(endpoint.clone())),
                    token: cfg.token.clone(),
                }),
                semaphore: Arc::new(Semaphore::new(max_sessions)),
                finish_timeout: cfg.finish_timeout,
                _supervisor: None,
                label: None,
            };
            let (status, model) = engine.status().with_context(|| {
                format!("voxtral sidecar at {endpoint} is not reachable; start it first")
            })?;
            eprintln!("[voxtral] using sidecar {endpoint}: {status}");
            engine.label = model;
            return Ok(engine);
        }
        if cfg.command.is_empty() {
            bail!(
                "voxtral needs a sidecar: set [voxtral].command (spawned and supervised) or \
                 [voxtral].endpoint (unix:/path or tcp:host:port); see docs/voxtral.md"
            );
        }
        let socket = private_socket_path()?;
        let socket_dir = socket.parent().map(PathBuf::from).unwrap_or_default();
        let token = uuid::Uuid::new_v4().simple().to_string();
        let (child, stdin, listen) = match spawn_sidecar(&cfg, &socket, &token, max_sessions) {
            Ok(spawned) => spawned,
            Err(err) => {
                let _ = std::fs::remove_dir_all(&socket_dir);
                return Err(err);
            }
        };
        let target = Arc::new(Target {
            endpoint: Mutex::new(Some(listen)),
            token: Some(token.clone()),
        });
        let sup = Arc::new(Supervisor {
            child: Mutex::new(Some((child, stdin))),
            stopping: AtomicBool::new(false),
            socket_dir,
        });
        {
            let (target, sup) = (target.clone(), sup.clone());
            let cfg = cfg.clone();
            std::thread::Builder::new()
                .name("voxtral-supervisor".into())
                .spawn(move || supervise(cfg, socket, token, max_sessions, target, sup))?;
        }
        let mut engine = Self {
            target,
            semaphore: Arc::new(Semaphore::new(max_sessions)),
            finish_timeout: cfg.finish_timeout,
            _supervisor: Some(sup),
            label: None,
        };
        let (status, model) = engine.status()?;
        eprintln!("[voxtral] {status}");
        engine.label = model;
        Ok(engine)
    }

    fn endpoint(&self) -> Result<String> {
        self.target
            .endpoint
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| anyhow!("voxtral sidecar is restarting"))
    }

    /// One-line summary and model name from the sidecar's `status` reply.
    fn status(&self) -> Result<(String, Option<String>)> {
        let mut conn = Conn::connect(&self.endpoint()?, HANDSHAKE_TIMEOUT)?;
        conn.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
        let mut reader = FrameReader::default();
        check_hello(&reader.read_json(&mut conn)?)?;
        let mut req = json!({"type": "status"});
        if let Some(token) = &self.target.token {
            req["token"] = json!(token);
        }
        write_json(&mut conn, &req)?;
        let st = reader.read_json(&mut conn)?;
        if st["type"] != "status" {
            bail!("sidecar refused status: {st}");
        }
        let model = st["model"]
            .as_str()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(|model| model.chars().filter(|c| !c.is_control()).take(64).collect());
        Ok((
            format!(
                "backend={} model={} batching={} delay_ms={} max_streams={}",
                st["backend"].as_str().unwrap_or("?"),
                st["model"].as_str().unwrap_or("?"),
                st["batching"].as_str().unwrap_or("?"),
                st["delay_ms"],
                st["max_streams"]
            ),
            model,
        ))
    }
}

/// Restart a spawned sidecar that exited, with backoff. Holds the supervisor
/// only weakly, so dropping the engine ends supervision and (through
/// `Supervisor::drop`) the sidecar.
fn supervise(
    cfg: VoxtralEngineConfig,
    socket: PathBuf,
    token: String,
    max_streams: usize,
    target: Arc<Target>,
    sup: Arc<Supervisor>,
) {
    let weak = Arc::downgrade(&sup);
    drop(sup);
    let mut backoff = Duration::from_secs(1);
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let Some(sup) = weak.upgrade() else { return };
        if sup.stopping.load(Ordering::SeqCst) {
            return;
        }
        let exited = {
            let mut guard = sup.child.lock().unwrap();
            match guard.as_mut().map(|(child, _)| child.try_wait()) {
                Some(Ok(Some(status))) => {
                    guard.take();
                    Some(status.to_string())
                }
                Some(Ok(None)) => None,
                Some(Err(err)) => Some(err.to_string()),
                None => Some("not running".into()),
            }
        };
        let Some(reason) = exited else {
            backoff = Duration::from_secs(1);
            continue;
        };
        drop(sup);
        *target.endpoint.lock().unwrap() = None;
        eprintln!(
            "[voxtral] sidecar stopped ({reason}); restarting in {}s",
            backoff.as_secs()
        );
        std::thread::sleep(backoff);
        let Some(sup) = weak.upgrade() else { return };
        match spawn_sidecar(&cfg, &socket, &token, max_streams) {
            Ok((child, stdin, listen)) => {
                *sup.child.lock().unwrap() = Some((child, stdin));
                *target.endpoint.lock().unwrap() = Some(listen);
            }
            Err(err) => {
                eprintln!("[voxtral] sidecar restart failed: {err:#}");
                backoff = (backoff * 2).min(Duration::from_secs(30));
            }
        }
    }
}

fn check_hello(hello: &Value) -> Result<()> {
    if hello["type"] != "hello" || hello["protocol"] != PROTOCOL {
        bail!("not an {PROTOCOL} sidecar (got {hello})");
    }
    Ok(())
}

impl Engine for VoxtralEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Voxtral
    }

    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        let Ok(permit) = self.semaphore.clone().try_acquire_owned() else {
            return Ok(None);
        };
        let endpoint = self.endpoint()?;
        match open_session(&endpoint, self.target.token.as_deref())? {
            Opened::Busy => Ok(None),
            Opened::Ready(conn, reader) => Ok(Some(Box::new(start_session(
                conn,
                reader,
                sink,
                permit,
                self.finish_timeout,
            )?))),
        }
    }
}

enum Opened {
    Ready(Conn, FrameReader),
    Busy,
}

fn open_session(endpoint: &str, token: Option<&str>) -> Result<Opened> {
    let mut conn = Conn::connect(endpoint, HANDSHAKE_TIMEOUT)?;
    conn.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
    conn.set_write_timeout(Some(HANDSHAKE_TIMEOUT))?;
    let mut reader = FrameReader::default();
    check_hello(&reader.read_json(&mut conn)?)?;
    let mut open = json!({"type": "open", "sample_rate": SERVER_SAMPLE_RATE});
    if let Some(token) = token {
        open["token"] = json!(token);
    }
    write_json(&mut conn, &open)?;
    let reply = reader.read_json(&mut conn)?;
    match reply["type"].as_str() {
        Some("opened") => Ok(Opened::Ready(conn, reader)),
        Some("error") if reply["code"] == "busy" => Ok(Opened::Busy),
        _ => bail!("voxtral sidecar refused the stream: {reply}"),
    }
}

// --- session ------------------------------------------------------------------

#[derive(Debug)]
enum SessionCommand {
    Audio(Vec<f32>),
    UtteranceEnd,
    Drain(u64),
    Stop,
}

struct VoxtralSessionHandle {
    tx: Sender<SessionCommand>,
}

impl EngineSession for VoxtralSessionHandle {
    fn engine(&self) -> EngineKind {
        EngineKind::Voxtral
    }

    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        queue_command(&self.tx, SessionCommand::Audio(pcm))
    }

    fn set_language(&self, lang: String) -> Result<()> {
        bail!("voxtral cannot force a recognition language (requested {lang:?})")
    }

    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        queue_command(&self.tx, SessionCommand::UtteranceEnd)?;
        Ok(true)
    }

    fn supports_ordered_drain(&self) -> bool {
        true
    }

    fn request_drain(&self, request_id: u64) -> Result<()> {
        if request_id == 0 {
            bail!("drain request_id must be nonzero");
        }
        queue_command(&self.tx, SessionCommand::Drain(request_id))
    }

    fn request_stop(&self) {
        let _ = queue_command(&self.tx, SessionCommand::Stop);
    }

    fn supports_language(&self) -> bool {
        false
    }
}

/// Shared between the writer and reader threads of one session.
struct Shared {
    /// Set when the terminal drain frame has been written (or writing failed).
    terminal_at: Mutex<Option<Instant>>,
    flush_seq: AtomicU64,
}

fn start_session(
    conn: Conn,
    reader: FrameReader,
    sink: SessionSink,
    permit: OwnedSemaphorePermit,
    finish_timeout: Duration,
) -> Result<VoxtralSessionHandle> {
    conn.set_read_timeout(Some(READ_TICK))?;
    conn.set_write_timeout(Some(Duration::from_secs(5)))?;
    let write_conn = conn.try_clone()?;
    let (tx, rx) = bounded(64);
    let shared = Arc::new(Shared {
        terminal_at: Mutex::new(None),
        flush_seq: AtomicU64::new(0),
    });
    {
        let shared = shared.clone();
        std::thread::Builder::new()
            .name("voxtral-writer".into())
            .spawn(move || run_writer(write_conn, rx, &shared))?;
    }
    std::thread::Builder::new()
        .name("voxtral-reader".into())
        .spawn(move || {
            let mut sink = sink;
            let mut conn = conn;
            if let Err(err) = run_reader(&mut conn, reader, &mut sink, &shared, finish_timeout) {
                eprintln!("[voxtral] session failed: {err:#}");
            }
            conn.shutdown();
            sink.close();
            drop(permit);
        })?;
    Ok(VoxtralSessionHandle { tx })
}

fn run_writer(mut conn: Conn, rx: Receiver<SessionCommand>, shared: &Shared) {
    let mark_terminal = || {
        let mut t = shared.terminal_at.lock().unwrap();
        if t.is_none() {
            *t = Some(Instant::now());
        }
    };
    loop {
        // A dropped handle is a legacy stop: finalize, never acknowledge.
        let command = rx.recv().unwrap_or(SessionCommand::Stop);
        let result = match command {
            SessionCommand::Audio(pcm) => {
                if pcm.is_empty() {
                    continue;
                }
                let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
                // Stay well inside MAX_FRAME even for unusually large client chunks.
                bytes
                    .chunks(MAX_FRAME / 2 / 4 * 4)
                    .try_for_each(|part| write_frame(&mut conn, KIND_AUDIO, part))
            }
            SessionCommand::UtteranceEnd => {
                let id = shared.flush_seq.fetch_add(1, Ordering::SeqCst) + 1;
                write_json(&mut conn, &json!({"type": "flush", "id": id}))
            }
            SessionCommand::Drain(id) => {
                let r = write_json(&mut conn, &json!({"type": "drain", "id": id}));
                mark_terminal();
                return log_write(r);
            }
            SessionCommand::Stop => {
                let r = write_json(&mut conn, &json!({"type": "drain", "id": 0}));
                mark_terminal();
                return log_write(r);
            }
        };
        if let Err(err) = result {
            eprintln!("[voxtral] writing to sidecar failed: {err}");
            mark_terminal();
            conn.shutdown();
            return;
        }
    }
}

fn log_write(r: io::Result<()>) {
    if let Err(err) = r {
        eprintln!("[voxtral] writing drain to sidecar failed: {err}");
    }
}

/// Session output state: committed words plus the trailing sub-word fragment.
#[derive(Default)]
struct Transcript {
    words: Vec<WordTimestamp>,
    segment_start: usize,
    pending: String,
    pending_t: f64,
}

impl Transcript {
    /// Emit every complete word of `delta`; hold a trailing fragment until
    /// whitespace or a segment end (Voxtral deltas split words: " spli", "t").
    fn push(&mut self, delta: &str, t: f64, sink: &mut SessionSink) {
        if self.pending.is_empty() {
            self.pending_t = t;
        }
        self.pending.push_str(delta);
        let boundary = self
            .pending
            .char_indices()
            .rev()
            .find(|(_, ch)| ch.is_whitespace())
            .map(|(idx, ch)| idx + ch.len_utf8());
        if let Some(boundary) = boundary {
            let ready: String = self.pending.drain(..boundary).collect();
            self.commit(&ready, sink);
            self.pending_t = t;
        }
        self.interim(sink);
    }

    fn end_segment(&mut self, sink: &mut SessionSink) {
        let rest = std::mem::take(&mut self.pending);
        self.commit(&rest, sink);
        self.segment_start = self.words.len();
    }

    fn commit(&mut self, text: &str, sink: &mut SessionSink) {
        for token in text.split_whitespace() {
            sink.handle_message(WebSocketMessage::Word {
                word: token.to_string(),
                start_time: self.pending_t,
                end_time: None,
            });
            self.words.push(WordTimestamp {
                word: token.to_string(),
                start_time: self.pending_t,
                end_time: None,
            });
        }
    }

    /// Revisable preview of the current utterance (committed + fragment).
    fn interim(&self, sink: &mut SessionSink) {
        let mut text = self.words[self.segment_start..]
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let fragment = self.pending.trim();
        if !fragment.is_empty() {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(fragment);
        }
        if !text.is_empty() {
            sink.handle_message(WebSocketMessage::Interim { text });
        }
    }

    fn final_message(&self) -> WebSocketMessage {
        WebSocketMessage::Final {
            text: self
                .words
                .iter()
                .map(|w| w.word.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            words: self.words.clone(),
        }
    }
}

fn run_reader(
    conn: &mut Conn,
    mut reader: FrameReader,
    sink: &mut SessionSink,
    shared: &Shared,
    finish_timeout: Duration,
) -> Result<()> {
    let mut out = Transcript::default();
    loop {
        // The client left (or this session's output was dropped): stop now,
        // without a Final. Closing the socket aborts the sidecar stream and
        // frees its slot.
        if sink.is_cancelled() {
            bail!("session cancelled by the server; sidecar stream aborted");
        }
        let msg = match reader.read(conn)? {
            ReadOutcome::Frame(KIND_JSON, payload) => {
                serde_json::from_slice::<Value>(&payload).context("sidecar sent invalid JSON")?
            }
            ReadOutcome::Frame(kind, _) => bail!("unexpected sidecar frame kind {kind:#x}"),
            ReadOutcome::Eof => bail!("voxtral sidecar closed the stream before it was drained"),
            ReadOutcome::Timeout => {
                if let Some(at) = *shared.terminal_at.lock().unwrap() {
                    if at.elapsed() > finish_timeout {
                        bail!(
                            "voxtral finalization exceeded {:.1}s; no Final/ACK",
                            finish_timeout.as_secs_f64()
                        );
                    }
                }
                continue;
            }
        };
        match msg["type"].as_str() {
            Some("text") => {
                let delta = msg["delta"].as_str().unwrap_or_default();
                let t = msg["t"].as_f64().unwrap_or(0.0);
                out.push(delta, t, sink);
            }
            Some("flushed") => {
                out.end_segment(sink);
                sink.handle_message(WebSocketMessage::Speech {
                    active: false,
                    timestamp: current_timestamp(),
                });
            }
            Some("drained") => {
                out.end_segment(sink);
                sink.handle_message(out.final_message());
                let id = msg["id"].as_u64().unwrap_or(0);
                if id != 0 {
                    sink.handle_message(WebSocketMessage::Drained { request_id: id });
                }
                return Ok(());
            }
            Some("pong") => {}
            Some("error") => bail!(
                "voxtral sidecar error {}: {}",
                msg["code"].as_str().unwrap_or("?"),
                msg["message"].as_str().unwrap_or("")
            ),
            _ => bail!("unexpected sidecar message {msg}"),
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    /// Scripted fake sidecar: per audio frame it emits the next scripted
    /// delta; flush/drain are answered in FIFO order.
    #[derive(Clone)]
    struct Script {
        deltas: Vec<&'static str>,
        fail_after_frames: Option<usize>,
        ignore_drain: bool,
        busy: bool,
    }

    impl Default for Script {
        fn default() -> Self {
            Self {
                deltas: vec![" spli", "t wo", "rd", " three"],
                fail_after_frames: None,
                ignore_drain: false,
                busy: false,
            }
        }
    }

    struct FakeSidecar {
        endpoint: String,
        log: Arc<Mutex<Vec<String>>>,
        _dir: PathBuf,
    }

    fn fake_sidecar(script: Script) -> FakeSidecar {
        let dir = std::env::temp_dir().join(format!(
            "ears-vx-test-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let log2 = log.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let script = script.clone();
                let log = log2.clone();
                std::thread::spawn(move || serve_fake(Conn::Unix(stream), script, log));
            }
        });
        FakeSidecar {
            endpoint: format!("unix:{}", path.display()),
            log,
            _dir: dir,
        }
    }

    fn serve_fake(mut conn: Conn, script: Script, log: Arc<Mutex<Vec<String>>>) {
        let mut reader = FrameReader::default();
        write_json(&mut conn, &json!({"type":"hello","protocol":PROTOCOL,"backend":"fake","model":"fake","batching":"packed","delay_ms":480,"max_streams":1})).unwrap();
        let Ok(first) = reader.read_json(&mut conn) else {
            return;
        };
        if first["type"] == "status" {
            write_json(&mut conn, &json!({"type":"status","backend":"fake","model":"fake","batching":"packed","delay_ms":480,"max_streams":1})).unwrap();
            return;
        }
        assert_eq!(first["type"], "open");
        assert_eq!(first["sample_rate"], 24_000);
        if script.busy {
            write_json(
                &mut conn,
                &json!({"type":"error","code":"busy","message":"full"}),
            )
            .unwrap();
            return;
        }
        write_json(&mut conn, &json!({"type":"opened"})).unwrap();
        let mut frames = 0usize;
        let mut segment = String::new();
        let mut t = 0.0;
        loop {
            let outcome = match reader.read(&mut conn) {
                Ok(o) => o,
                Err(_) => return,
            };
            match outcome {
                ReadOutcome::Eof => {
                    log.lock().unwrap().push("eof".into());
                    return;
                }
                ReadOutcome::Timeout => continue,
                ReadOutcome::Frame(KIND_AUDIO, payload) => {
                    assert_eq!(payload.len() % 4, 0);
                    log.lock()
                        .unwrap()
                        .push(format!("audio:{}", payload.len() / 4));
                    if script.fail_after_frames == Some(frames) {
                        write_json(
                            &mut conn,
                            &json!({"type":"error","code":"backend_error","message":"injected"}),
                        )
                        .unwrap();
                        return;
                    }
                    if let Some(delta) = script.deltas.get(frames) {
                        t += 0.08;
                        segment.push_str(delta);
                        write_json(&mut conn, &json!({"type":"text","delta":delta,"t":t})).unwrap();
                    }
                    frames += 1;
                }
                ReadOutcome::Frame(_, payload) => {
                    let msg: Value = serde_json::from_slice(&payload).unwrap();
                    log.lock().unwrap().push(format!(
                        "{}:{}",
                        msg["type"].as_str().unwrap(),
                        msg["id"]
                    ));
                    match msg["type"].as_str().unwrap() {
                        "flush" => {
                            write_json(
                                &mut conn,
                                &json!({"type":"flushed","id":msg["id"],"text":segment}),
                            )
                            .unwrap();
                            segment.clear();
                        }
                        "drain" => {
                            if script.ignore_drain {
                                continue;
                            }
                            write_json(
                                &mut conn,
                                &json!({"type":"drained","id":msg["id"],"text":segment}),
                            )
                            .unwrap();
                            return;
                        }
                        other => panic!("unexpected {other}"),
                    }
                }
            }
        }
    }

    struct Harness {
        handle: VoxtralSessionHandle,
        rx: tokio::sync::mpsc::UnboundedReceiver<tokio_tungstenite::tungstenite::Message>,
        semaphore: Arc<Semaphore>,
    }

    fn open(fake: &FakeSidecar, finish_timeout: Duration) -> Harness {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = SessionSink::new(tx);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let Opened::Ready(conn, reader) = open_session(&fake.endpoint, None).unwrap() else {
            panic!("busy")
        };
        let handle = start_session(conn, reader, sink, permit, finish_timeout).unwrap();
        Harness {
            handle,
            rx,
            semaphore,
        }
    }

    /// Wait until the session closed its sink; return JSON messages and close count.
    fn collect(h: &mut Harness) -> (Vec<Value>, usize) {
        use tokio_tungstenite::tungstenite::Message;
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut msgs = Vec::new();
        let mut closes = 0;
        while Instant::now() < deadline {
            match h.rx.try_recv() {
                Ok(Message::Text(text)) => msgs.push(serde_json::from_str(&text).unwrap()),
                Ok(Message::Close(_)) => {
                    closes += 1;
                    break;
                }
                Ok(other) => panic!("unexpected {other:?}"),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        // The permit is dropped right after the sink closes.
        for _ in 0..200 {
            if h.semaphore.available_permits() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        (msgs, closes)
    }

    fn words(msgs: &[Value]) -> Vec<String> {
        msgs.iter()
            .filter(|m| m["type"] == "word")
            .map(|m| m["word"].as_str().unwrap().to_string())
            .collect()
    }

    fn frame() -> Vec<f32> {
        vec![0.1; 1920]
    }

    #[test]
    fn drain_joins_fragments_and_orders_words_final_ack_close() {
        let fake = fake_sidecar(Script::default());
        let mut h = open(&fake, Duration::from_secs(5));
        assert!(h.handle.supports_ordered_drain());
        for _ in 0..4 {
            h.handle.send_audio(frame()).unwrap();
        }
        h.handle.request_drain(42).unwrap();
        let (msgs, closes) = collect(&mut h);
        assert_eq!(closes, 1);
        assert_eq!(words(&msgs), ["split", "word", "three"]);
        let fin = msgs.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(msgs[fin]["text"], "split word three");
        assert_eq!(msgs[fin + 1], json!({"type":"drained","request_id":42}));
        assert_eq!(msgs.len(), fin + 2);
        // every word precedes the final; interim previews include the fragment
        assert!(
            msgs[..fin]
                .iter()
                .any(|m| m["type"] == "interim" && m["text"] == "spli")
        );
        assert_eq!(h.semaphore.available_permits(), 1);
        let log = fake.log.lock().unwrap().clone();
        assert_eq!(log.last().unwrap(), "drain:42");
        assert_eq!(
            log.iter().filter(|l| l.starts_with("audio:1920")).count(),
            4
        );
    }

    #[test]
    fn utterance_end_flushes_fragment_then_engine_owns_speech_event() {
        let fake = fake_sidecar(Script {
            deltas: vec![" hal", "lo", " next"],
            ..Script::default()
        });
        let mut h = open(&fake, Duration::from_secs(5));
        h.handle.send_audio(frame()).unwrap();
        h.handle.send_audio(frame()).unwrap();
        assert!(h.handle.send_speech_boundary(false).unwrap());
        assert!(!h.handle.send_speech_boundary(true).unwrap());
        h.handle.send_audio(frame()).unwrap();
        h.handle.request_drain(7).unwrap();
        let (msgs, _) = collect(&mut h);
        let speech = msgs.iter().position(|m| m["type"] == "speech").unwrap();
        assert_eq!(msgs[speech]["active"], false);
        assert_eq!(words(&msgs[..speech]), ["hallo"]);
        assert_eq!(words(&msgs[speech..]), ["next"]);
        let fin = msgs.iter().find(|m| m["type"] == "final").unwrap();
        assert_eq!(fin["text"], "hallo next");
        assert_eq!(msgs.last().unwrap()["request_id"], 7);
        let log = fake.log.lock().unwrap().clone();
        assert!(log.contains(&"flush:1".to_string()));
    }

    #[test]
    fn stop_and_dropped_handle_finalize_without_ack() {
        for drop_handle in [false, true] {
            let fake = fake_sidecar(Script::default());
            let mut h = open(&fake, Duration::from_secs(5));
            h.handle.send_audio(frame()).unwrap();
            if drop_handle {
                let (tx, _) = bounded(1);
                drop(std::mem::replace(&mut h.handle.tx, tx));
            } else {
                h.handle.request_stop();
            }
            let (msgs, closes) = collect(&mut h);
            assert_eq!(closes, 1);
            assert_eq!(msgs.last().unwrap()["type"], "final");
            assert_eq!(msgs.last().unwrap()["text"], "spli");
            assert!(!msgs.iter().any(|m| m["type"] == "drained"));
            assert_eq!(h.semaphore.available_permits(), 1);
            assert_eq!(fake.log.lock().unwrap().last().unwrap(), "drain:0");
        }
    }

    #[test]
    fn cancelled_session_aborts_the_sidecar_stream_promptly() {
        let fake = fake_sidecar(Script {
            ignore_drain: true,
            ..Script::default()
        });
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = SessionSink::new(tx);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let Opened::Ready(conn, reader) = open_session(&fake.endpoint, None).unwrap() else {
            panic!("busy")
        };
        let handle =
            start_session(conn, reader, sink.clone(), permit, Duration::from_secs(30)).unwrap();
        handle.send_audio(frame()).unwrap();
        handle.request_drain(9).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let started = Instant::now();
        sink.cancel_all();
        let mut h = Harness {
            handle,
            rx,
            semaphore,
        };
        let (msgs, closes) = collect(&mut h);
        assert_eq!(closes, 1);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        assert!(
            !msgs
                .iter()
                .any(|m| m["type"] == "final" || m["type"] == "drained")
        );
        assert_eq!(h.semaphore.available_permits(), 1);
        for _ in 0..100 {
            if fake.log.lock().unwrap().last().map(String::as_str) == Some("eof") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(fake.log.lock().unwrap().last().unwrap(), "eof");
    }

    #[test]
    fn sidecar_error_never_acks_and_releases_the_permit() {
        let fake = fake_sidecar(Script {
            fail_after_frames: Some(1),
            ..Script::default()
        });
        let mut h = open(&fake, Duration::from_secs(5));
        h.handle.send_audio(frame()).unwrap();
        h.handle.send_audio(frame()).unwrap();
        let _ = h.handle.request_drain(5);
        let (msgs, closes) = collect(&mut h);
        assert_eq!(closes, 1);
        assert!(
            !msgs
                .iter()
                .any(|m| m["type"] == "final" || m["type"] == "drained")
        );
        assert_eq!(h.semaphore.available_permits(), 1);
    }

    #[test]
    fn unanswered_drain_times_out_without_ack() {
        let fake = fake_sidecar(Script {
            ignore_drain: true,
            ..Script::default()
        });
        let mut h = open(&fake, Duration::from_millis(400));
        h.handle.send_audio(frame()).unwrap();
        let started = Instant::now();
        h.handle.request_drain(3).unwrap();
        let (msgs, closes) = collect(&mut h);
        assert_eq!(closes, 1);
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(
            !msgs
                .iter()
                .any(|m| m["type"] == "final" || m["type"] == "drained")
        );
        assert_eq!(h.semaphore.available_permits(), 1);
    }

    #[test]
    fn busy_sidecar_is_server_busy_not_an_error() {
        let fake = fake_sidecar(Script {
            busy: true,
            ..Script::default()
        });
        assert!(matches!(
            open_session(&fake.endpoint, None).unwrap(),
            Opened::Busy
        ));
        let engine = VoxtralEngine {
            target: Arc::new(Target {
                endpoint: Mutex::new(Some(fake.endpoint.clone())),
                token: None,
            }),
            semaphore: Arc::new(Semaphore::new(1)),
            finish_timeout: Duration::from_secs(1),
            _supervisor: None,
            label: None,
        };
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        assert!(engine.allocate(SessionSink::new(tx)).unwrap().is_none());
        assert_eq!(engine.semaphore.available_permits(), 1, "permit leaked");
    }

    #[test]
    fn capabilities_are_honest_and_language_is_rejected() {
        let fake = fake_sidecar(Script::default());
        let h = open(&fake, Duration::from_secs(1));
        assert!(!h.handle.supports_language());
        assert!(h.handle.languages().is_empty());
        assert!(h.handle.initial_language().is_none());
        assert!(h.handle.set_language("de".into()).is_err());
        assert!(h.handle.request_drain(0).is_err());
    }

    #[test]
    fn endpoint_engine_checks_status_and_unreachable_endpoint_fails_load() {
        let fake = fake_sidecar(Script::default());
        let cfg = VoxtralEngineConfig {
            endpoint: Some(fake.endpoint.clone()),
            ..VoxtralEngineConfig::default()
        };
        let engine = VoxtralEngine::load(cfg, 2).unwrap();
        assert_eq!(engine.semaphore.available_permits(), 2);
        let bad = VoxtralEngineConfig {
            endpoint: Some("unix:/nonexistent/ears-vx.sock".into()),
            ..VoxtralEngineConfig::default()
        };
        assert!(VoxtralEngine::load(bad, 1).is_err());
        assert!(VoxtralEngine::load(VoxtralEngineConfig::default(), 1).is_err());
    }

    #[test]
    fn spawned_sidecar_startup_failures_are_reported() {
        let exits = VoxtralEngineConfig {
            command: vec!["sh".into(), "-c".into(), "echo not-ready; exit 3".into()],
            ..VoxtralEngineConfig::default()
        };
        let err = VoxtralEngine::load(exits, 1).err().unwrap();
        assert!(
            format!("{err:#}").contains("before it was ready"),
            "{err:#}"
        );
        let hangs = VoxtralEngineConfig {
            command: vec!["sh".into(), "-c".into(), "sleep 30".into()],
            startup_timeout: Duration::from_millis(600),
            ..VoxtralEngineConfig::default()
        };
        let started = Instant::now();
        let err = VoxtralEngine::load(hangs, 1).err().unwrap();
        assert!(format!("{err:#}").contains("not ready within"), "{err:#}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    fn endpoint_engine(endpoint: String, max: usize) -> VoxtralEngine {
        VoxtralEngine {
            target: Arc::new(Target {
                endpoint: Mutex::new(Some(endpoint)),
                token: None,
            }),
            semaphore: Arc::new(Semaphore::new(max)),
            finish_timeout: Duration::from_secs(5),
            _supervisor: None,
            label: None,
        }
    }

    /// Drive one eaRS WebSocket connection (real `run_connection`) against
    /// `engine`: stream 4 frames, drain 42, return all JSON messages.
    async fn websocket_drain(engine: VoxtralEngine) -> Vec<Value> {
        use futures::{SinkExt, StreamExt};
        use tokio_tungstenite::{connect_async, tungstenite::Message};

        let mut manager = super::super::engine::EngineManager::new();
        manager.register(Arc::new(engine));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = tcp.accept().await.unwrap();
            super::super::run_connection(
                stream,
                manager,
                None,
                None,
                EngineKind::Voxtral,
                crate::TranscriptionOptions {
                    boundary_vad: false,
                    ..Default::default()
                },
                Duration::from_secs(5),
            )
            .await
        });
        let (mut client, _) = connect_async(format!("ws://{addr}")).await.unwrap();
        let pcm: Vec<u8> = vec![0.1f32; 1920 * 13]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        for part in pcm.chunks(1920 * 4) {
            client.send(Message::binary(part.to_vec())).await.unwrap();
        }
        client
            .send(Message::text(r#"{"type":"drain","request_id":42}"#))
            .await
            .unwrap();
        let mut messages = Vec::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(10), client.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            {
                Message::Text(text) => messages.push(serde_json::from_str(&text).unwrap()),
                Message::Close(_) => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        messages
    }

    #[tokio::test]
    async fn websocket_path_advertises_drain_without_languages_and_acks_in_order() {
        let fake = fake_sidecar(Script::default());
        let engine = endpoint_engine(fake.endpoint.clone(), 1);
        let semaphore = engine.semaphore.clone();
        let messages = websocket_drain(engine).await;
        assert_eq!(messages[0]["engine"], "voxtral");
        assert_eq!(
            messages[1],
            json!({
                "type":"capabilities",
                "features":["dictation-drain/1", "utterance-end/1"],
                // The fake sidecar reported no model, so the id is the label.
                "engines":[{"id":"voxtral","label":"voxtral"}]
            })
        );
        let fin = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(messages[fin]["text"], "split word three");
        assert_eq!(messages[fin + 1], json!({"type":"drained","request_id":42}));
        assert_eq!(messages.len(), fin + 2);
        for _ in 0..200 {
            if semaphore.available_permits() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(semaphore.available_permits(), 1);
    }

    /// Real Python sidecar (fake model backend) spawned and supervised by the
    /// engine. Opt-in: set EARS_VOXTRAL_SIDECAR_BIN to the sidecar executable
    /// (`just voxtral-engine-test` does).
    #[tokio::test]
    async fn spawned_python_sidecar_with_fake_backend_end_to_end() {
        let Some(bin) = std::env::var_os("EARS_VOXTRAL_SIDECAR_BIN") else {
            eprintln!("skipped: EARS_VOXTRAL_SIDECAR_BIN not set");
            return;
        };
        let cfg = VoxtralEngineConfig {
            command: vec![bin.to_string_lossy().into_owned(), "serve".into()],
            args: vec!["--backend".into(), "fake".into()],
            startup_timeout: Duration::from_secs(60),
            ..VoxtralEngineConfig::default()
        };
        let engine = tokio::task::spawn_blocking(move || VoxtralEngine::load(cfg, 2))
            .await
            .unwrap()
            .unwrap();
        let token = engine.target.token.clone();
        assert!(token.as_deref().is_some_and(|t| t.len() >= 32));
        let endpoint = engine.endpoint().unwrap();
        // The private socket refuses a stream without the token.
        assert!(open_session(&endpoint, None).is_err());
        let messages = websocket_drain(engine).await;
        // 13 voiced 80 ms frames at 24 kHz = 1.04 s: the fake model's word1,
        // then the 0.04 s remainder is below its tail threshold.
        let fin = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(messages[fin]["text"], "word1");
        assert_eq!(messages[fin + 1]["request_id"], 42);
        // Dropping the engine (in websocket_drain) stops the sidecar and
        // removes its socket.
        let path = endpoint.trim_start_matches("unix:").to_string();
        for _ in 0..100 {
            if !std::path::Path::new(&path).exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(!std::path::Path::new(&path).exists(), "sidecar left {path}");
    }

    #[test]
    fn frame_reader_survives_split_reads() {
        let mut bytes = Vec::new();
        write_json(&mut bytes, &json!({"type":"text","delta":" ä"})).unwrap();
        write_frame(&mut bytes, KIND_AUDIO, &[1, 2, 3, 4]).unwrap();
        struct Trickle(Vec<u8>, usize);
        impl Read for Trickle {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.1 >= self.0.len() {
                    return Ok(0);
                }
                buf[0] = self.0[self.1];
                self.1 += 1;
                Ok(1)
            }
        }
        let mut src = Trickle(bytes, 0);
        let mut r = FrameReader::default();
        assert_eq!(r.read_json(&mut src).unwrap()["delta"], " ä");
        assert!(
            matches!(r.read(&mut src).unwrap(), ReadOutcome::Frame(KIND_AUDIO, p) if p == [1, 2, 3, 4])
        );
        assert!(matches!(r.read(&mut src).unwrap(), ReadOutcome::Eof));
    }
}
