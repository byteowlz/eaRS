//! parakeet-rs (Nemotron) streaming ASR engine.
//!
//! Uses the stateful cache-aware Nemotron streaming model from `parakeet-rs`.
//! Each session owns an independent `Nemotron` decoder state while the ONNX
//! session is shared through a single `NemotronHandle` behind one model mutex.
//! Mic audio arrives from the server at 24 kHz and is resampled to 16 kHz;
//! 560 ms chunks are fed to `Nemotron::transcribe_chunk`, which returns
//! finalized text deltas that we emit as eaRS `Word` events.
//!
//! The shared model mutex serializes every chunk decode, so the engine's
//! real-time capacity is exactly `0.56 s / mean chunk service time`. Sessions
//! are admitted only while that measured capacity can still serve every
//! active stream (trx-vfq5.9): excess connections are refused up front
//! instead of admitted and degraded. `--parakeet-rs-threads` raises the
//! shared session's ONNX intra-op threads (default 4), which raises capacity
//! on many-core hosts; per-session model copies would cost ~2.5 GB of weights
//! each and are deliberately not offered.
//!
//! See reports/parakeet-rs-spike/streaming_models_report.md for the model
//! benchmarks that selected Nemotron over the 120M EOU model.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, bounded};
use parakeet_rs::{Nemotron, NemotronHandle, NemotronMode};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::server::engine::{Engine, EngineKind, EngineSession, queue_command};
use crate::server::resample::StreamResampler;
use crate::server::{SessionSink, current_timestamp};
use crate::{TranscriptionOptions, TranscriptionSink, WebSocketMessage, WordTimestamp};

const SERVER_SAMPLE_RATE: usize = 24_000;
const NEMOTRON_SAMPLE_RATE: usize = 16_000;
/// Nemotron streaming chunk: 560 ms at 16 kHz (matches the upstream example
/// and parakeet-rs's CHUNK_SIZE mel-frame schedule).
const CHUNK_SAMPLES_16K: usize = 8_960;
/// Audio seconds represented by one model chunk.
const CHUNK_AUDIO_SECS: f64 = CHUNK_SAMPLES_16K as f64 / NEMOTRON_SAMPLE_RATE as f64;
/// Fraction of the measured real-time capacity that admission treats as
/// usable. The rest absorbs service-time drift (host load, prompt variants).
const ADMISSION_MARGIN: f64 = 0.85;
/// EMA weight for each clean service-time sample.
const SERVICE_EMA_ALPHA: f64 = 0.25;

/// Measured streaming capacity of the shared ONNX model (trx-vfq5.9).
///
/// All sessions share one `Arc<Mutex<NemotronModel>>`, so chunk decodes run
/// strictly serially: the engine serves `chunk_secs / mean service time`
/// real-time streams. The tracker keeps an EMA of clean service times —
/// samples that started with no other session inside the model and ended
/// with none waiting behind it — seeded by a startup calibration, and
/// derives the real-time capacity from it. Contended samples are ignored:
/// their wall time includes lock waits and would understate capacity.
#[derive(Default)]
pub(super) struct CapacityTracker {
    /// Sessions currently inside `transcribe_chunk` (at most one holds the
    /// model; the others are waiting on the mutex).
    inflight: std::sync::atomic::AtomicUsize,
    /// EMA of clean per-chunk service times, nanoseconds. 0 = unmeasured.
    service_ema_ns: std::sync::atomic::AtomicU64,
}

impl CapacityTracker {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Mark a chunk decode starting. Returns true when no other session was
    /// inside the model at call time, i.e. the sample can be a clean service
    /// time.
    fn begin_decode(&self) -> bool {
        self.inflight
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            == 0
    }

    /// Close a decode started by [`Self::begin_decode`]; `elapsed` is that
    /// call's wall time. The sample feeds the EMA only when the call started
    /// uncontended and ended with no session queued behind it.
    fn end_decode(&self, clean_start: bool, elapsed: std::time::Duration) {
        let still_inside = self
            .inflight
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        if clean_start && still_inside == 1 {
            self.observe_service(elapsed);
        }
    }

    fn observe_service(&self, elapsed: std::time::Duration) {
        let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        let mut current = self
            .service_ema_ns
            .load(std::sync::atomic::Ordering::Relaxed);
        loop {
            // The value is always the bit pattern of an f64 nanosecond count.
            let next = if current == 0 {
                (ns as f64).to_bits()
            } else {
                let ema = f64::from_bits(current);
                (ema * (1.0 - SERVICE_EMA_ALPHA) + ns as f64 * SERVICE_EMA_ALPHA).to_bits()
            };
            match self.service_ema_ns.compare_exchange_weak(
                current,
                next,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Seed the EMA from the startup calibration; keeps an existing value
    /// (live samples are fresher than a re-run's would be).
    fn seed_service(&self, elapsed: std::time::Duration) {
        let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        self.service_ema_ns
            .compare_exchange(
                0,
                (ns as f64).to_bits(),
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            )
            .ok();
    }

    /// Measured real-time capacity: how many 1.0x streams this engine can
    /// serve before chunk decodes stop keeping pace. `None` while unmeasured
    /// (admission then falls back to `--max-sessions` alone).
    fn real_time_capacity(&self) -> Option<f64> {
        let ema_ns = f64::from_bits(
            self.service_ema_ns
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        (ema_ns > 0.0).then(|| CHUNK_AUDIO_SECS * 1e9 / ema_ns)
    }
}

/// Why a session allocation was refused. Maps to the existing `Ok(None)`
/// refusal path; the reason is server-log only.
#[derive(Debug, PartialEq)]
enum Refusal {
    HardCap,
    StreamingCapacity { active: usize, capacity_rt: f64 },
}

impl Refusal {
    fn describe(&self) -> String {
        match *self {
            Refusal::HardCap => "--max-sessions reached".to_string(),
            Refusal::StreamingCapacity {
                active,
                capacity_rt,
            } => format!(
                "measured streaming capacity {capacity_rt:.2}x real time cannot serve \
                 {active} streams at the {:.0}% admission margin",
                ADMISSION_MARGIN * 100.0
            ),
        }
    }
}

/// Admission decision for a session whose permit is already accounted in
/// `active`. Refuses when the measured real-time capacity (times the
/// admission margin) can no longer serve every active stream at 1.0x.
fn admission_decision(active: usize, capacity_rt: Option<f64>, margin: f64) -> Result<(), Refusal> {
    match capacity_rt {
        Some(capacity) if active as f64 > capacity * margin => Err(Refusal::StreamingCapacity {
            active,
            capacity_rt: capacity,
        }),
        _ => Ok(()),
    }
}

/// Acquire one session permit under the hard cap and the measured-capacity
/// admission rule. `Ok` carries the permit and counts the new session; `Err`
/// reports the refusal and holds no permit. Decisions are serialized by
/// `lock` so the active count stays exact under concurrent connects.
fn admit_session(
    lock: &std::sync::Mutex<()>,
    semaphore: &Arc<Semaphore>,
    max_sessions: usize,
    capacity_rt: Option<f64>,
    margin: f64,
) -> Result<OwnedSemaphorePermit, Refusal> {
    let _guard = match lock.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let permits_before = semaphore.available_permits();
    if permits_before == 0 {
        return Err(Refusal::HardCap);
    }
    let permit = semaphore
        .clone()
        .try_acquire_owned()
        .map_err(|_| Refusal::HardCap)?;
    let active = max_sessions - permits_before + 1;
    if let Err(refusal) = admission_decision(active, capacity_rt, margin) {
        drop(permit);
        return Err(refusal);
    }
    Ok(permit)
}

/// Streams a decoded chunk through the shared capacity tracker. Production
/// wiring only; the session loop and its deterministic tests keep working
/// with untracked decoders.
struct TrackedDecoder<'a, D: StreamingDecoder> {
    inner: D,
    tracker: &'a CapacityTracker,
}

impl<D: StreamingDecoder> StreamingDecoder for TrackedDecoder<'_, D> {
    fn transcribe_chunk(&mut self, chunk: &[f32]) -> Result<String> {
        let clean_start = self.tracker.begin_decode();
        let started = std::time::Instant::now();
        let result = self.inner.transcribe_chunk(chunk);
        self.tracker.end_decode(clean_start, started.elapsed());
        result
    }
    fn set_target_lang(&mut self, lang: &str) -> Result<()> {
        self.inner.set_target_lang(lang)
    }
    fn reset(&mut self) {
        self.inner.reset()
    }
}

const HF_REPO: &str = "altunenes/parakeet-rs";
const HF_MULTILINGUAL_DIR: &str = "nemotron-3.5-asr-streaming-0.6b-onnx";
const HF_ENGLISH_DIR: &str = "nemotron-speech-streaming-en-0.6b";
const MODEL_FILES: [&str; 4] = [
    "encoder.onnx",
    "encoder.onnx.data",
    "decoder_joint.onnx",
    "tokenizer.model",
];

/// Where the multilingual model is cached when parakeet-rs is the default
/// engine and no model directory was configured: next to the HF hub cache,
/// like Moonshine's base model. Files are fetched on first use.
pub fn default_model_dir() -> PathBuf {
    let hub = hf_hub::Cache::from_env();
    hub.path()
        .parent()
        .unwrap_or(hub.path())
        .join("parakeet-rs")
        .join(HF_MULTILINGUAL_DIR)
}

/// Download any missing Nemotron model files from Hugging Face into
/// `model_dir`. The variant is picked from the directory name: names
/// containing "speech-streaming-en" map to the English-only export, anything
/// else to the multilingual 3.5 export.
fn ensure_model_files(model_dir: &Path) -> Result<()> {
    let missing: Vec<&str> = MODEL_FILES
        .iter()
        .copied()
        .filter(|f| !model_dir.join(f).is_file())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let subfolder = match model_dir.file_name().and_then(|n| n.to_str()) {
        Some(name) if name.contains("speech-streaming-en") => HF_ENGLISH_DIR,
        _ => HF_MULTILINGUAL_DIR,
    };
    eprintln!(
        "[parakeet-rs] {} model file(s) missing in {}; downloading from {HF_REPO}/{subfolder}",
        missing.len(),
        model_dir.display()
    );
    std::fs::create_dir_all(model_dir)
        .with_context(|| format!("failed to create model dir {}", model_dir.display()))?;
    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_progress(true)
        .build()
        .context("failed to build Hugging Face API client")?;
    let repo = api.model(HF_REPO.to_string());
    for file in missing {
        let cached = repo
            .get(&format!("{subfolder}/{file}"))
            .with_context(|| format!("failed to download {subfolder}/{file} from {HF_REPO}"))?;
        // hf_hub snapshots are relative symlinks into its blobs dir; resolve
        // them so we link/copy the actual file instead of a dangling symlink.
        let cached = std::fs::canonicalize(&cached)
            .with_context(|| format!("failed to resolve {}", cached.display()))?;
        let target = model_dir.join(file);
        if target.is_symlink() {
            std::fs::remove_file(&target)?;
        }
        if std::fs::hard_link(&cached, &target).is_err() {
            std::fs::copy(&cached, &target).with_context(|| {
                format!(
                    "failed to copy {} to {}",
                    cached.display(),
                    target.display()
                )
            })?;
        }
    }
    Ok(())
}

/// ONNX Runtime minor version the pinned `ort` (2.0.0-rc.12 with parakeet-rs's
/// `api-24`) requires; older runtimes are rejected.
const ORT_MIN_MINOR: u32 = 24;

#[cfg(target_os = "macos")]
const ORT_LIB_NAMES: &[&str] = &["libonnxruntime.dylib", "libonnxruntime.1.dylib"];
#[cfg(target_os = "windows")]
const ORT_LIB_NAMES: &[&str] = &["onnxruntime.dll"];
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const ORT_LIB_NAMES: &[&str] = &["libonnxruntime.so", "libonnxruntime.so.1"];

/// Directories searched for ONNX Runtime when `ORT_DYLIB_PATH` is unset:
/// next to the executable (where `just install-all` copies dylibs), its
/// sibling `lib/`, then the usual package-manager prefixes.
fn ort_search_dirs(exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = exe_dir {
        dirs.push(dir.to_path_buf());
        dirs.push(dir.join("..").join("lib"));
    }
    for dir in [
        "/opt/homebrew/lib",
        "/usr/local/lib",
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ] {
        dirs.push(PathBuf::from(dir));
    }
    dirs
}

/// First candidate library that exists and passes `probe`, or the reasons
/// every existing candidate was rejected.
fn find_onnx_runtime(
    dirs: &[PathBuf],
    probe: impl Fn(&Path) -> Result<String>,
) -> std::result::Result<(PathBuf, String), Vec<String>> {
    let mut rejected = Vec::new();
    for path in dirs
        .iter()
        .flat_map(|dir| ORT_LIB_NAMES.iter().map(move |name| dir.join(name)))
        .filter(|path| path.is_file())
    {
        match probe(&path) {
            Ok(version) => return Ok((path, version)),
            Err(err) => rejected.push(format!("{err:#}")),
        }
    }
    Err(rejected)
}

/// Load `path` and check its ONNX Runtime version the way `ort` does, but
/// without `ort`: given an unloadable or too-old library, `ort` 2.0.0-rc.12
/// deadlocks in its own API initialisation instead of returning an error.
#[cfg(unix)]
fn probe_onnx_runtime(path: &Path) -> Result<String> {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct OrtApiBase {
        _get_api: unsafe extern "C" fn(u32) -> *const c_void,
        get_version_string: unsafe extern "C" fn() -> *const c_char,
    }

    let c_path = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: plain dlopen/dlsym on a NUL-terminated path. The handle stays
    // open on purpose: `ort` loads the same library right afterwards.
    unsafe {
        let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            let err = libc::dlerror();
            let reason = if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            anyhow::bail!("{} cannot be loaded: {reason}", path.display());
        }
        let symbol = libc::dlsym(handle, c"OrtGetApiBase".as_ptr());
        if symbol.is_null() {
            anyhow::bail!("{} is not ONNX Runtime (no OrtGetApiBase)", path.display());
        }
        let get_base: unsafe extern "C" fn() -> *const OrtApiBase = std::mem::transmute(symbol);
        let base = get_base();
        if base.is_null() {
            anyhow::bail!("{} returned no ONNX Runtime API", path.display());
        }
        let version = CStr::from_ptr(((*base).get_version_string)())
            .to_string_lossy()
            .into_owned();
        let minor = version
            .split('.')
            .nth(1)
            .and_then(|m| m.parse::<u32>().ok())
            .unwrap_or(0);
        if minor < ORT_MIN_MINOR {
            anyhow::bail!(
                "{} is ONNX Runtime {version}, but >= 1.{ORT_MIN_MINOR} is required",
                path.display()
            );
        }
        Ok(version)
    }
}

#[cfg(not(unix))]
fn probe_onnx_runtime(_path: &Path) -> Result<String> {
    Ok("unchecked".to_string())
}

fn ort_install_hint() -> String {
    format!(
        "parakeet-rs loads ONNX Runtime >= 1.{ORT_MIN_MINOR} at runtime. Install it \
         (macOS: `brew install onnxruntime`; Arch: `pacman -S onnxruntime`) or set \
         ORT_DYLIB_PATH to the library, e.g. ORT_DYLIB_PATH=/opt/homebrew/lib/libonnxruntime.dylib"
    )
}

/// Make sure `ort`'s dynamic loader gets a usable ONNX Runtime before the
/// model loads. Left alone, `ort` panics when the bare library name is not on
/// the loader path, which killed the server (trx-zef0).
fn ensure_onnx_runtime() -> Result<(PathBuf, String)> {
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH").filter(|p| !p.is_empty()) {
        let path = PathBuf::from(path);
        if !path.is_file() {
            anyhow::bail!(
                "ORT_DYLIB_PATH points to {}, which does not exist. {}",
                path.display(),
                ort_install_hint()
            );
        }
        let version = probe_onnx_runtime(&path)
            .map_err(|err| anyhow::anyhow!("ORT_DYLIB_PATH: {err:#}. {}", ort_install_hint()))?;
        return Ok((path, version));
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let dirs = ort_search_dirs(exe_dir.as_deref());
    let (path, version) = find_onnx_runtime(&dirs, probe_onnx_runtime).map_err(|rejected| {
        let searched = dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        if rejected.is_empty() {
            anyhow::anyhow!(
                "ONNX Runtime not found (searched {searched}). {}",
                ort_install_hint()
            )
        } else {
            anyhow::anyhow!(
                "no usable ONNX Runtime found ({}). {}",
                rejected.join("; "),
                ort_install_hint()
            )
        }
    })?;
    // SAFETY: called once during server startup before any session exists;
    // nothing else reads or writes the environment concurrently here.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &path) };
    Ok((path, version))
}

/// ONNX Runtime provider selection for the parakeet engine.
///
/// `None` keeps parakeet-rs's default (CPU). CUDA is requested only when this binary was
/// built with the `nvidia` feature, so a CPU-only build cannot ask for a provider it does
/// not have.
#[cfg(feature = "nvidia")]
fn parakeet_execution_config(
    force_cpu: bool,
    threads: Option<usize>,
) -> Option<parakeet_rs::ExecutionConfig> {
    (!force_cpu).then(|| {
        let mut config = parakeet_rs::ExecutionConfig {
            execution_provider: parakeet_rs::ExecutionProvider::Cuda,
            ..Default::default()
        };
        if let Some(threads) = threads {
            config = config.with_intra_threads(threads);
        }
        config
    })
}

#[cfg(not(feature = "nvidia"))]
fn parakeet_execution_config(
    _force_cpu: bool,
    threads: Option<usize>,
) -> Option<parakeet_rs::ExecutionConfig> {
    threads.map(|n| parakeet_rs::ExecutionConfig::default().with_intra_threads(n))
}

#[derive(Debug, Clone)]
pub struct ParakeetRsEngineConfig {
    pub model_dir: PathBuf,
    /// Target language for the multilingual variant (e.g. "de", "auto").
    /// Ignored by the English-only variant.
    pub lang: Option<String>,
    /// Force CPU execution, mirroring the server's `--cpu` flag. GPU is the default only
    /// when this binary was built with the `nvidia` feature and its provider is available.
    pub cpu: bool,
    /// ONNX Runtime intra-op threads for the shared encoder/decoder sessions;
    /// 0 keeps parakeet-rs's default (4). Raises real-time capacity on
    /// many-core hosts (trx-vfq5.9).
    pub threads: usize,
}

pub struct ParakeetRsEngine {
    handle: Arc<NemotronHandle>,
    /// Exact prompt codes the multilingual model accepts; empty for English-only.
    languages: Arc<Vec<String>>,
    lang: Option<String>,
    #[allow(dead_code)]
    options: TranscriptionOptions,
    semaphore: Arc<Semaphore>,
    /// Hard session bound behind `semaphore` (`--max-sessions`).
    max_sessions: usize,
    /// Serializes admission decisions so the active count stays exact under
    /// concurrent connects.
    admission_lock: std::sync::Mutex<()>,
    /// Shared capacity tracker feeding throughput-aware admission.
    tracker: Arc<CapacityTracker>,
    /// Loaded ONNX bundle's directory name, advertised as the model label.
    label: Option<String>,
}

impl ParakeetRsEngine {
    pub fn load(
        cfg: ParakeetRsEngineConfig,
        options: TranscriptionOptions,
        max_sessions: usize,
    ) -> Result<Self> {
        let (ort_path, ort_version) = ensure_onnx_runtime()?;
        eprintln!(
            "[parakeet-rs] using ONNX Runtime {ort_version} from {}",
            ort_path.display()
        );
        if let Err(err) = ensure_model_files(&cfg.model_dir) {
            eprintln!("[parakeet-rs] auto-download failed: {err:#}");
        }
        // Backstop: any remaining `ort` load panic becomes a startup error
        // instead of a crashed server.
        // Provider choice: CUDA when the NVIDIA acceleration feature compiled it in and the
        // operator has not forced CPU, otherwise the parakeet-rs default (CPU). The CUDA path
        // needs an ONNX Runtime built with the CUDA provider (Arch: onnxruntime-cuda) and a
        // usable CUDA device; a failure here is reported, never silently downgraded.
        let threads = (cfg.threads > 0).then_some(cfg.threads);
        let exec = parakeet_execution_config(cfg.cpu, threads);
        #[cfg(feature = "nvidia")]
        let using_cuda = !cfg.cpu;
        #[cfg(not(feature = "nvidia"))]
        let using_cuda = false;
        if using_cuda {
            eprintln!(
                "[parakeet-rs] using CUDA execution provider ({} intra-op threads)",
                cfg.threads
            );
        } else if threads.is_some() {
            eprintln!(
                "[parakeet-rs] using {} intra-op threads for the shared ONNX sessions",
                cfg.threads
            );
        }
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            NemotronHandle::from_pretrained(&cfg.model_dir, exec)
        }))
        .map_err(|panic| {
            let reason = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            anyhow::anyhow!(
                "failed to load ONNX Runtime from {}: {reason}. {}",
                ort_path.display(),
                ort_install_hint()
            )
        })?;
        let handle = loaded.map_err(|e| {
            anyhow::anyhow!(
                "parakeet-rs model load failed for {}: {e}",
                cfg.model_dir.display()
            )
        })?;
        let variant = match handle.mode() {
            NemotronMode::Multilingual => "multilingual",
            NemotronMode::EnglishOnly => "english-only",
        };
        eprintln!(
            "[parakeet-rs] loaded {variant} model from {} ({})",
            cfg.model_dir.display(),
            match cfg.lang.as_deref() {
                Some(lang) => format!("lang={lang}"),
                None => "lang=auto/default".to_string(),
            }
        );
        let languages = Arc::new(
            handle
                .available_languages()
                .into_iter()
                .map(str::to_owned)
                .collect(),
        );
        let tracker = Arc::new(CapacityTracker::new());
        calibrate_capacity(&handle, &tracker);
        let max_sessions = max_sessions.max(1);
        Ok(Self {
            label: super::engine::model_label(&cfg.model_dir),
            handle: Arc::new(handle),
            languages,
            lang: cfg.lang,
            options,
            semaphore: Arc::new(Semaphore::new(max_sessions)),
            max_sessions,
            admission_lock: std::sync::Mutex::new(()),
            tracker,
        })
    }
}

/// Deterministic speech-band sweep chunk for capacity calibration. Decode
/// cost is shape-driven on the encoder side, but a sweep keeps the LSTM
/// decoder emitting tokens like real speech instead of the near-silent
/// early-exit path, so the measurement matches dictation, not silence.
fn sweep_chunk() -> Vec<f32> {
    (0..CHUNK_SAMPLES_16K)
        .map(|i| {
            let t = i as f32 / NEMOTRON_SAMPLE_RATE as f32;
            let freq = 220.0 + 1_600.0 * t / CHUNK_AUDIO_SECS as f32;
            0.15 * (std::f32::consts::TAU * freq * t).sin()
        })
        .collect()
}

/// Measure the shared model's chunk service time before any session can
/// over-admit: decode four synthetic chunks through a throwaway decoder
/// state, discard the cold first decode (ORT arena warm-up), and seed the
/// tracker with the median of the remaining three. Calibration samples
/// bypass the EMA so a cold start cannot depress the capacity estimate. On
/// failure admission falls back to `--max-sessions` alone, as before
/// trx-vfq5.9. Bounded: four 560 ms chunks, typically well under two
/// seconds.
fn calibrate_capacity(handle: &NemotronHandle, tracker: &CapacityTracker) {
    let mut model = Nemotron::from_shared(handle);
    let chunk = sweep_chunk();
    let mut samples = Vec::new();
    for i in 0..4 {
        let started = std::time::Instant::now();
        let decoded = model.transcribe_chunk(&chunk);
        let elapsed = started.elapsed();
        if decoded.is_ok() && i > 0 {
            samples.push(elapsed);
        }
    }
    if samples.len() == 3 {
        samples.sort();
        tracker.seed_service(samples[1]);
        if let Some(capacity) = tracker.real_time_capacity() {
            eprintln!(
                "[parakeet-rs] streaming capacity {:.2}x real time (median chunk {:.0} ms, \
                 {:.0}% admission margin)",
                capacity,
                samples[1].as_secs_f64() * 1e3,
                ADMISSION_MARGIN * 100.0
            );
            return;
        }
    }
    eprintln!(
        "[parakeet-rs] capacity calibration failed; admission falls back to --max-sessions only"
    );
}

impl Engine for ParakeetRsEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::ParakeetRs
    }

    fn label(&self) -> Option<String> {
        self.label.clone()
    }

    fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
        // Admission (trx-vfq5.9): the hard session cap first, then the
        // measured real-time capacity of the shared model, so excess
        // connections are refused up front instead of degrading every
        // already-served stream.
        let permit = match admit_session(
            &self.admission_lock,
            &self.semaphore,
            self.max_sessions,
            self.tracker.real_time_capacity(),
            ADMISSION_MARGIN,
        ) {
            Ok(permit) => permit,
            Err(refusal) => {
                eprintln!("[parakeet-rs] refusing session: {}", refusal.describe());
                return Ok(None);
            }
        };

        // Each session gets an independent decoder state over the shared model.
        let mut model = Nemotron::from_shared(&self.handle);
        let mut initial = None;
        if let Some(lang) = self.lang.as_deref() {
            if matches!(model.mode(), NemotronMode::Multilingual) {
                match model.set_target_lang(lang) {
                    Ok(()) => initial = Some(lang.to_owned()),
                    Err(err) => eprintln!("[parakeet-rs] set_target_lang({lang}) failed: {err}"),
                }
            }
        }

        let multilingual = matches!(model.mode(), NemotronMode::Multilingual);
        // Audio and controls share one FIFO: separate select! channels cannot
        // establish an accepted-audio drain barrier.
        let (tx, rx) = bounded(64);
        let handle = ParakeetRsSessionHandle {
            tx,
            multilingual,
            languages: self.languages.clone(),
            initial,
        };
        let tracker = self.tracker.clone();
        std::thread::spawn(move || {
            let mut sink = sink;
            let tracked = TrackedDecoder {
                inner: model,
                tracker: &tracker,
            };
            if let Err(err) = run_parakeet_rs_session(tracked, rx, &mut sink, permit) {
                eprintln!("[parakeet-rs] session failed: {err:#}");
            }
            sink.close();
        });
        Ok(Some(Box::new(handle)))
    }
}

#[derive(Debug)]
enum ParakeetRsCommand {
    Audio(Vec<f32>),
    Language(String),
    Stop,
    UtteranceEnd,
    Drain(u64),
}

struct ParakeetRsSessionHandle {
    tx: Sender<ParakeetRsCommand>,
    multilingual: bool,
    languages: Arc<Vec<String>>,
    /// Prompt applied when the session started, if it was accepted.
    initial: Option<String>,
}

impl EngineSession for ParakeetRsSessionHandle {
    fn engine(&self) -> EngineKind {
        EngineKind::ParakeetRs
    }

    fn send_audio(&self, pcm: Vec<f32>) -> Result<()> {
        queue_command(&self.tx, ParakeetRsCommand::Audio(pcm))
    }

    fn set_language(&self, lang: String) -> Result<()> {
        // Reject unknown codes here so the client gets an error reply; the
        // worker could otherwise only log a failed prompt switch.
        if !self.languages.is_empty() && !self.languages.iter().any(|code| *code == lang) {
            anyhow::bail!("parakeet-rs does not offer language {lang:?}");
        }
        queue_command(&self.tx, ParakeetRsCommand::Language(lang))
    }

    fn send_speech_boundary(&self, active: bool) -> Result<bool> {
        if active {
            return Ok(false);
        }
        queue_command(&self.tx, ParakeetRsCommand::UtteranceEnd)?;
        Ok(true)
    }

    fn supports_ordered_drain(&self) -> bool {
        true
    }

    fn request_drain(&self, request_id: u64) -> Result<()> {
        if request_id == 0 {
            anyhow::bail!("drain request_id must be nonzero");
        }
        queue_command(&self.tx, ParakeetRsCommand::Drain(request_id))
    }

    fn request_stop(&self) {
        // Bound admission; subsequent handle drop disconnects even a full FIFO.
        let _ = queue_command(&self.tx, ParakeetRsCommand::Stop);
    }

    fn supports_language(&self) -> bool {
        self.multilingual
    }

    fn languages(&self) -> Vec<String> {
        if self.multilingual {
            self.languages.as_ref().clone()
        } else {
            Vec::new()
        }
    }

    fn initial_language(&self) -> Option<String> {
        self.initial.clone()
    }
}

/// Tests use the production FIFO, resampling, tail flush and message emission
/// with a deterministic decoder, without loading ONNX or any audio files.
trait StreamingDecoder {
    fn transcribe_chunk(&mut self, chunk: &[f32]) -> Result<String>;
    fn set_target_lang(&mut self, lang: &str) -> Result<()>;
    fn reset(&mut self);
}

impl StreamingDecoder for Nemotron {
    fn transcribe_chunk(&mut self, chunk: &[f32]) -> Result<String> {
        Ok(Nemotron::transcribe_chunk(self, chunk)?)
    }
    fn set_target_lang(&mut self, lang: &str) -> Result<()> {
        Ok(Nemotron::set_target_lang(self, lang)?)
    }
    fn reset(&mut self) {
        Nemotron::reset(self);
    }
}

fn run_parakeet_rs_session(
    mut model: impl StreamingDecoder,
    rx: Receiver<ParakeetRsCommand>,
    sink: &mut SessionSink,
    _permit: OwnedSemaphorePermit,
) -> Result<()> {
    // Stateful: per-chunk resampling inserted delay silence and lost each
    // chunk's tail (trx-vfq5.7).
    let mut resampler = StreamResampler::new(SERVER_SAMPLE_RATE, NEMOTRON_SAMPLE_RATE);
    let mut buffer_16k = Vec::new();
    let mut total_input_secs = 0.0;
    let mut committed_words = Vec::new();
    let mut pending_text = String::new();

    loop {
        // Disconnection is legacy shutdown, never an acknowledged drain.
        let command = rx.recv().unwrap_or(ParakeetRsCommand::Stop);
        // The client left: drop queued audio and release the permit now
        // instead of decoding a backlog nobody receives (trx-tf91.2).
        if sink.is_cancelled() {
            return Ok(());
        }
        if let ParakeetRsCommand::Audio(chunk) = &command {
            resampler.push(chunk, &mut buffer_16k);
            total_input_secs += chunk.len() as f64 / SERVER_SAMPLE_RATE as f64;
        } else {
            // Boundary and terminal commands also cover the newest ~1 ms of
            // accepted audio, which otherwise waits for resampler lookahead.
            resampler.flush(&mut buffer_16k);
        }
        while buffer_16k.len() >= CHUNK_SAMPLES_16K {
            if sink.is_cancelled() {
                return Ok(());
            }
            let chunk: Vec<f32> = buffer_16k.drain(..CHUNK_SAMPLES_16K).collect();
            feed_chunk(
                &mut model,
                &chunk,
                total_input_secs,
                &mut pending_text,
                &mut committed_words,
                sink,
            )?;
        }
        match command {
            ParakeetRsCommand::Audio(_) => {}
            ParakeetRsCommand::Language(lang) => {
                flush_utterance(
                    &mut model,
                    &mut buffer_16k,
                    total_input_secs,
                    &mut pending_text,
                    &mut committed_words,
                    sink,
                    1,
                )?;
                match model.set_target_lang(&lang) {
                    Ok(()) => {
                        model.reset();
                        sink.handle_message(WebSocketMessage::LanguageChanged { lang });
                    }
                    Err(err) => eprintln!("[parakeet-rs] set_language failed: {err}"),
                }
            }
            ParakeetRsCommand::UtteranceEnd => {
                flush_utterance(
                    &mut model,
                    &mut buffer_16k,
                    total_input_secs,
                    &mut pending_text,
                    &mut committed_words,
                    sink,
                    1,
                )?;
                sink.handle_message(WebSocketMessage::Speech {
                    active: false,
                    timestamp: current_timestamp(),
                });
            }
            terminal @ (ParakeetRsCommand::Stop | ParakeetRsCommand::Drain(_)) => {
                flush_utterance(
                    &mut model,
                    &mut buffer_16k,
                    total_input_secs,
                    &mut pending_text,
                    &mut committed_words,
                    sink,
                    3,
                )?;
                sink.handle_message(WebSocketMessage::Final {
                    text: committed_words
                        .iter()
                        .map(|w| w.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                    words: committed_words,
                });
                if let ParakeetRsCommand::Drain(request_id) = terminal {
                    sink.handle_message(WebSocketMessage::Drained { request_id });
                }
                return Ok(());
            }
        }
    }
}

fn flush_utterance(
    model: &mut impl StreamingDecoder,
    buffer_16k: &mut Vec<f32>,
    total_input_secs: f64,
    pending_text: &mut String,
    committed_words: &mut Vec<WordTimestamp>,
    sink: &mut SessionSink,
    zero_chunks: usize,
) -> Result<()> {
    // Pad the remaining speech to one model chunk, then feed enough zero chunks
    // to release delayed tokens. Boundaries use one to avoid polluting the
    // retained cache; final shutdown uses upstream's full three-chunk drain.
    if !buffer_16k.is_empty() {
        let mut tail = std::mem::take(buffer_16k);
        tail.resize(CHUNK_SAMPLES_16K, 0.0);
        feed_chunk(
            model,
            &tail,
            total_input_secs,
            pending_text,
            committed_words,
            sink,
        )?;
    }
    let zeros = vec![0.0f32; CHUNK_SAMPLES_16K];
    for _ in 0..zero_chunks {
        feed_chunk(
            model,
            &zeros,
            total_input_secs,
            pending_text,
            committed_words,
            sink,
        )?;
    }
    emit_delta(
        "",
        true,
        total_input_secs,
        pending_text,
        committed_words,
        sink,
    );
    Ok(())
}

fn feed_chunk(
    model: &mut impl StreamingDecoder,
    chunk: &[f32],
    total_input_secs: f64,
    pending_text: &mut String,
    committed_words: &mut Vec<WordTimestamp>,
    sink: &mut SessionSink,
) -> Result<()> {
    // A swallowed decoder error would make a subsequent drain ACK dishonest.
    let text = model
        .transcribe_chunk(chunk)
        .context("parakeet-rs transcribe_chunk")?;
    emit_delta(
        &text,
        false,
        total_input_secs,
        pending_text,
        committed_words,
        sink,
    );
    Ok(())
}

/// Buffer a transcription delta and emit only text ending at a word boundary.
///
/// SentencePiece deltas are not guaranteed to end on a word boundary. For
/// example, consecutive calls can return `" spli"` and `"t weird"`. Holding
/// the final fragment until the next whitespace avoids the dictation client
/// typing `spli t` with an irreversible space between the fragments.
fn emit_delta(
    text: &str,
    flush_pending: bool,
    start_time: f64,
    pending_text: &mut String,
    committed_words: &mut Vec<WordTimestamp>,
    sink: &mut SessionSink,
) {
    pending_text.push_str(text);
    let boundary = if flush_pending {
        Some(pending_text.len())
    } else {
        pending_text
            .char_indices()
            .rev()
            .find(|(_, ch)| ch.is_whitespace())
            .map(|(idx, ch)| idx + ch.len_utf8())
    };
    let Some(boundary) = boundary else {
        return;
    };

    let ready = pending_text[..boundary].to_string();
    pending_text.replace_range(..boundary, "");
    for token in ready.split_whitespace() {
        sink.handle_message(WebSocketMessage::Word {
            word: token.to_string(),
            start_time,
            end_time: None,
        });
        committed_words.push(WordTimestamp {
            word: token.to_string(),
            start_time,
            end_time: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeDecoder {
        calls: Arc<std::sync::Mutex<Vec<bool>>>,
        fail_on: Option<usize>,
    }

    impl StreamingDecoder for FakeDecoder {
        fn transcribe_chunk(&mut self, chunk: &[f32]) -> Result<String> {
            assert_eq!(chunk.len(), CHUNK_SAMPLES_16K);
            let mut calls = self.calls.lock().unwrap();
            let speech = chunk.iter().any(|value| value.abs() > 1e-8);
            calls.push(speech);
            if self.fail_on == Some(calls.len()) {
                anyhow::bail!("injected decode failure");
            }
            Ok(if speech { " first" } else { " tail" }.into())
        }
        fn set_target_lang(&mut self, _: &str) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self) {}
    }

    fn fake_worker(
        commands: Vec<ParakeetRsCommand>,
        fail_on: Option<usize>,
    ) -> (Result<()>, Vec<serde_json::Value>, Vec<bool>, usize) {
        let (tx, rx) = bounded(16);
        for command in commands {
            tx.send(command).unwrap();
        }
        drop(tx);
        let (msg_tx, mut msg_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = SessionSink::new(msg_tx);
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let decoder = FakeDecoder {
            calls: calls.clone(),
            fail_on,
        };
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().unwrap();
        let result = run_parakeet_rs_session(decoder, rx, &mut sink, permit);
        // Same unconditional close used by the native worker wrapper.
        sink.close();
        let mut messages = Vec::new();
        let mut closes = 0;
        while let Ok(message) = msg_rx.try_recv() {
            match message {
                tokio_tungstenite::tungstenite::Message::Text(text) => {
                    messages.push(serde_json::from_str(&text).unwrap())
                }
                tokio_tungstenite::tungstenite::Message::Close(_) => closes += 1,
                _ => panic!("unexpected worker output"),
            }
        }
        assert_eq!(closes, 1);
        assert_eq!(semaphore.available_permits(), 1);
        let calls = calls.lock().unwrap().clone();
        (result, messages, calls, closes)
    }

    #[tokio::test]
    async fn websocket_uses_real_parakeet_fifo_and_worker_with_fake_decoder() {
        use futures::{SinkExt, StreamExt};
        use std::time::Duration;
        use tokio_tungstenite::{connect_async, tungstenite::Message};

        struct FakeNativeEngine {
            calls: Arc<std::sync::Mutex<Vec<bool>>>,
            semaphore: Arc<Semaphore>,
        }
        impl Engine for FakeNativeEngine {
            fn kind(&self) -> EngineKind {
                EngineKind::ParakeetRs
            }
            fn allocate(&self, mut sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
                let permit = self.semaphore.clone().try_acquire_owned()?;
                let (tx, rx) = bounded(64);
                let decoder = FakeDecoder {
                    calls: self.calls.clone(),
                    fail_on: None,
                };
                std::thread::spawn(move || {
                    let result = run_parakeet_rs_session(decoder, rx, &mut sink, permit);
                    sink.close();
                    result.unwrap();
                });
                Ok(Some(Box::new(ParakeetRsSessionHandle {
                    tx,
                    multilingual: true,
                    languages: Arc::new(vec!["auto".into(), "de".into(), "en".into()]),
                    initial: None,
                })))
            }
        }
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let semaphore = Arc::new(Semaphore::new(1));
        let mut manager = super::super::engine::EngineManager::new();
        manager.register(Arc::new(FakeNativeEngine {
            calls: calls.clone(),
            semaphore: semaphore.clone(),
        }));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let registry = super::super::listener::StreamRegistry::new();
        let reg = registry.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = tcp.accept().await.unwrap();
            super::super::run_connection(
                stream,
                manager,
                Some(reg),
                None,
                EngineKind::ParakeetRs,
                TranscriptionOptions {
                    boundary_vad: false,
                    ..Default::default()
                },
                Duration::from_secs(2),
            )
            .await
        });
        let (mut client, _) = connect_async(format!("ws://{addr}")).await.unwrap();
        let pcm: Vec<u8> = vec![0.1f32; 800]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        client.send(Message::binary(pcm)).await.unwrap();
        client
            .send(Message::text(r#"{"type":"drain","request_id":42}"#))
            .await
            .unwrap();
        let mut messages: Vec<serde_json::Value> = Vec::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(3), client.next())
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
        assert_eq!(messages[0]["engine"], "parakeet-rs");
        assert_eq!(
            messages[1]["features"],
            serde_json::json!(["dictation-drain/1", "utterance-end/1"])
        );
        let final_idx = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(messages[final_idx]["text"], "first tail tail tail");
        assert_eq!(
            messages[final_idx + 1],
            serde_json::json!({"type":"drained","request_id":42})
        );
        assert_eq!(messages.len(), final_idx + 2);
        tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(registry.list_active_streams().is_empty());
        assert_eq!(semaphore.available_permits(), 1);
        assert_eq!(*calls.lock().unwrap(), [true, false, false, false]);
    }

    #[test]
    fn drain_flushes_short_accepted_tail_before_final_and_ack() {
        let (result, messages, calls, _) = fake_worker(
            vec![
                ParakeetRsCommand::Audio(vec![0.1; 800]),
                ParakeetRsCommand::Drain(42),
                // Must never be decoded after the terminal FIFO command.
                ParakeetRsCommand::Audio(vec![0.7; 24_000]),
                ParakeetRsCommand::Drain(99),
            ],
            None,
        );
        result.unwrap();
        assert_eq!(calls, [true, false, false, false]);
        let final_idx = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert_eq!(messages[final_idx]["text"], "first tail tail tail");
        assert_eq!(
            messages[final_idx + 1],
            serde_json::json!({"type":"drained","request_id":42})
        );
        assert_eq!(final_idx + 2, messages.len());
    }

    #[test]
    fn fifo_boundaries_and_language_commands_cannot_overtake_audio_or_drain() {
        let (result, messages, calls, _) = fake_worker(
            vec![
                ParakeetRsCommand::Audio(vec![0.1; 800]),
                ParakeetRsCommand::UtteranceEnd,
                ParakeetRsCommand::Language("de".into()),
                ParakeetRsCommand::Audio(vec![0.2; 800]),
                ParakeetRsCommand::Drain(7),
            ],
            None,
        );
        result.unwrap();
        assert_eq!(calls, [true, false, false, true, false, false, false]);
        let speech = messages.iter().position(|m| m["type"] == "speech").unwrap();
        let language = messages
            .iter()
            .position(|m| m["type"] == "languagechanged")
            .unwrap();
        let final_idx = messages.iter().position(|m| m["type"] == "final").unwrap();
        assert!(speech < language && language < final_idx);
        assert_eq!(messages.last().unwrap()["request_id"], 7);
    }

    #[test]
    fn decoder_failure_during_audio_or_tail_never_acks() {
        for fail_on in [1, 4] {
            let (result, messages, _, _) = fake_worker(
                vec![
                    ParakeetRsCommand::Audio(vec![0.1; 24_000]),
                    ParakeetRsCommand::Drain(42),
                ],
                Some(fail_on),
            );
            assert!(result.is_err());
            assert!(!messages.iter().any(|m| m["type"] == "drained"));
            assert!(!messages.iter().any(|m| m["type"] == "final"));
        }
    }

    #[test]
    fn legacy_stop_and_disconnection_never_ack() {
        for commands in [
            vec![
                ParakeetRsCommand::Audio(vec![0.1; 800]),
                ParakeetRsCommand::Stop,
            ],
            vec![ParakeetRsCommand::Audio(vec![0.1; 800])],
        ] {
            let (result, messages, calls, _) = fake_worker(commands, None);
            result.unwrap();
            assert_eq!(calls, [true, false, false, false]);
            assert_eq!(messages.last().unwrap()["type"], "final");
            assert!(!messages.iter().any(|m| m["type"] == "drained"));
        }
    }

    #[test]
    fn session_advertises_exact_languages_and_rejects_others_before_queueing() {
        let (tx, rx) = bounded(4);
        let handle = ParakeetRsSessionHandle {
            tx,
            multilingual: true,
            languages: Arc::new(vec!["auto".into(), "de-DE".into()]),
            initial: Some("auto".into()),
        };
        assert_eq!(handle.languages(), vec!["auto", "de-DE"]);
        assert!(handle.set_language("sv-SE".into()).is_err());
        assert!(
            rx.try_recv().is_err(),
            "rejected code must not reach the worker"
        );
        handle.set_language("de-DE".into()).unwrap();
        assert!(matches!(rx.try_recv().unwrap(), ParakeetRsCommand::Language(l) if l == "de-DE"));
        let english = ParakeetRsSessionHandle {
            tx: bounded(1).0,
            multilingual: false,
            languages: Arc::new(vec![]),
            initial: None,
        };
        assert!(english.languages().is_empty() && !english.supports_language());
    }

    #[test]
    fn session_handle_queues_audio_boundary_language_and_drain_in_order() {
        let (tx, rx) = bounded(4);
        let handle = ParakeetRsSessionHandle {
            tx,
            multilingual: true,
            languages: Arc::new(vec!["auto".into(), "de".into()]),
            initial: None,
        };
        assert!(handle.supports_ordered_drain());
        assert!(handle.request_drain(0).is_err());
        assert!(rx.is_empty());
        handle.send_audio(vec![0.1]).unwrap();
        handle.send_speech_boundary(false).unwrap();
        handle.set_language("de".into()).unwrap();
        handle.request_drain(42).unwrap();
        drop(handle);
        assert!(matches!(rx.recv().unwrap(), ParakeetRsCommand::Audio(_)));
        assert!(matches!(
            rx.recv().unwrap(),
            ParakeetRsCommand::UtteranceEnd
        ));
        assert!(matches!(rx.recv().unwrap(), ParakeetRsCommand::Language(_)));
        assert!(matches!(rx.recv().unwrap(), ParakeetRsCommand::Drain(42)));
        assert!(rx.recv().is_err());
    }

    #[test]
    fn drain_admission_is_bounded_and_cleanup_does_not_block() {
        let (tx, rx) = bounded(1);
        let handle = ParakeetRsSessionHandle {
            tx,
            multilingual: true,
            languages: Arc::new(vec!["auto".into(), "de".into()]),
            initial: None,
        };
        handle.send_audio(vec![0.1]).unwrap();
        assert!(handle.request_drain(42).is_err());
        handle.request_stop();
        drop(handle);
        assert!(matches!(rx.recv().unwrap(), ParakeetRsCommand::Audio(_)));
        assert!(rx.recv().is_err());
    }

    #[test]
    fn capacity_tracker_measures_clean_samples_only() {
        let tracker = CapacityTracker::new();
        assert_eq!(tracker.real_time_capacity(), None);

        // One clean 140 ms chunk: capacity = 0.56 s / 0.14 s = 4.0x.
        assert!(tracker.begin_decode());
        tracker.end_decode(true, std::time::Duration::from_millis(140));
        let capacity = tracker.real_time_capacity().unwrap();
        assert!((capacity - 4.0).abs() < 1e-6, "{capacity}");

        // A contended call never feeds the EMA: its holder either started
        // behind another session (no clean start) or, when it started clean,
        // ending means someone was queued behind it.
        assert!(tracker.begin_decode());
        assert!(!tracker.begin_decode());
        tracker.end_decode(true, std::time::Duration::from_millis(900));
        tracker.end_decode(false, std::time::Duration::from_millis(900));
        assert!((tracker.real_time_capacity().unwrap() - 4.0).abs() < 1e-6);

        // A sample that ends with another session queued behind it is
        // ignored even when it started clean (covered above). The next
        // clean sample moves the EMA: 140*0.75 + 60*0.25 = 120 ms.
        assert!(tracker.begin_decode());
        tracker.end_decode(true, std::time::Duration::from_millis(60));
        let capacity = tracker.real_time_capacity().unwrap();
        assert!((capacity - 0.56 / 0.120).abs() < 1e-6, "{capacity}");
    }

    #[test]
    fn calibration_seed_keeps_live_estimate() {
        let tracker = CapacityTracker::new();
        tracker.seed_service(std::time::Duration::from_millis(100));
        assert!((tracker.real_time_capacity().unwrap() - 5.6).abs() < 1e-6);
        tracker.seed_service(std::time::Duration::from_millis(500));
        assert!((tracker.real_time_capacity().unwrap() - 5.6).abs() < 1e-6);
    }

    #[test]
    fn admission_decision_refuses_past_measured_capacity() {
        // Unmeasured capacity admits up to the hard cap.
        assert_eq!(admission_decision(7, None, ADMISSION_MARGIN), Ok(()));
        // Capacity 5.0 at the 85% margin serves 4 streams, refuses the 5th.
        assert_eq!(admission_decision(4, Some(5.0), ADMISSION_MARGIN), Ok(()));
        assert_eq!(
            admission_decision(5, Some(5.0), ADMISSION_MARGIN),
            Err(Refusal::StreamingCapacity {
                active: 5,
                capacity_rt: 5.0
            })
        );
        assert_eq!(admission_decision(1, Some(1.2), ADMISSION_MARGIN), Ok(()));
        assert_eq!(
            admission_decision(2, Some(1.2), ADMISSION_MARGIN),
            Err(Refusal::StreamingCapacity {
                active: 2,
                capacity_rt: 1.2
            })
        );
        assert!(Refusal::HardCap.describe().contains("--max-sessions"));
        let refused = Refusal::StreamingCapacity {
            active: 5,
            capacity_rt: 5.0,
        }
        .describe();
        assert!(refused.contains("5.00x real time") && refused.contains("5 streams"));
    }

    #[test]
    fn admit_session_counts_active_sessions_and_releases_refusals() {
        let lock = std::sync::Mutex::new(());
        let semaphore = Arc::new(Semaphore::new(4));
        // First session: active 1, capacity 1.2 admits it.
        let permit = admit_session(&lock, &semaphore, 4, Some(1.2), ADMISSION_MARGIN).unwrap();
        assert_eq!(semaphore.available_permits(), 3);
        drop(permit);
        assert_eq!(semaphore.available_permits(), 4);
        // Second concurrent session would be refused and must not hold a
        // permit; the first session keeps its own.
        let permit = admit_session(&lock, &semaphore, 4, Some(1.2), ADMISSION_MARGIN).unwrap();
        assert!(admit_session(&lock, &semaphore, 4, Some(1.2), ADMISSION_MARGIN).is_err());
        assert_eq!(semaphore.available_permits(), 3);
        // Exhausting the hard cap reports HardCap.
        let extras: Vec<_> = (0..3)
            .map(|_| admit_session(&lock, &semaphore, 4, None, ADMISSION_MARGIN).unwrap())
            .collect();
        assert!(
            matches!(
                admit_session(&lock, &semaphore, 4, None, ADMISSION_MARGIN),
                Err(Refusal::HardCap)
            ),
            "exhausted semaphore must refuse with HardCap"
        );
        drop(permit);
        drop(extras);
        assert_eq!(semaphore.available_permits(), 4);
    }

    #[test]
    fn onnx_runtime_search_skips_rejected_candidates() {
        let tmp = std::env::temp_dir().join(format!("ears-ort-probe-{}", std::process::id()));
        let bad = tmp.join("bad");
        let good = tmp.join("good");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::create_dir_all(&good).unwrap();
        std::fs::write(bad.join(ORT_LIB_NAMES[0]), b"").unwrap();
        std::fs::write(good.join(ORT_LIB_NAMES[0]), b"").unwrap();

        let dirs = vec![tmp.join("missing"), bad.clone(), good.clone()];
        let probe = |path: &Path| {
            if path.starts_with(&bad) {
                anyhow::bail!("{} is ONNX Runtime 1.17.0", path.display())
            }
            Ok("1.31.0".to_string())
        };
        let (path, version) = find_onnx_runtime(&dirs, probe).unwrap();
        assert_eq!(path, good.join(ORT_LIB_NAMES[0]));
        assert_eq!(version, "1.31.0");

        let rejected = find_onnx_runtime(&dirs[..2], probe).unwrap_err();
        assert_eq!(rejected.len(), 1);
        assert!(rejected[0].contains("1.17.0"));
        assert!(find_onnx_runtime(&dirs[..1], probe).unwrap_err().is_empty());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn onnx_runtime_search_starts_next_to_executable() {
        let exe_dir = PathBuf::from("/opt/ears/bin");
        let dirs = ort_search_dirs(Some(&exe_dir));
        assert_eq!(dirs[0], exe_dir);
        assert_eq!(dirs[1], exe_dir.join("..").join("lib"));
    }

    #[cfg(unix)]
    #[test]
    fn probe_rejects_a_file_that_is_not_onnx_runtime() {
        let fake = std::env::temp_dir().join(format!("ears-fake-ort-{}.so", std::process::id()));
        std::fs::write(&fake, b"not a library").unwrap();
        let err = probe_onnx_runtime(&fake).unwrap_err();
        assert!(format!("{err:#}").contains("cannot be loaded"), "{err:#}");
        std::fs::remove_file(&fake).unwrap();
    }

    #[test]
    fn chunk_size_is_560ms_at_16k() {
        let ms = CHUNK_SAMPLES_16K as f64 / NEMOTRON_SAMPLE_RATE as f64 * 1000.0;
        assert!((ms - 560.0).abs() < 1e-6, "chunk must be 560ms, got {ms}ms");
    }

    fn make_sink() -> SessionSink {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        SessionSink::new(tx)
    }

    #[test]
    fn emit_delta_holds_and_rejoins_split_word_fragments() {
        let mut words = Vec::new();
        let mut sink = make_sink();
        let mut pending = String::new();

        emit_delta(" spli", false, 1.0, &mut pending, &mut words, &mut sink);
        assert!(words.is_empty());
        assert_eq!(pending, "spli");

        emit_delta("t weird", false, 1.1, &mut pending, &mut words, &mut sink);
        assert_eq!(words[0].word, "split");
        assert_eq!(pending, "weird");

        emit_delta("ly fast ", false, 1.2, &mut pending, &mut words, &mut sink);
        emit_delta("again.", false, 1.3, &mut pending, &mut words, &mut sink);
        emit_delta("", true, 1.4, &mut pending, &mut words, &mut sink);

        let ws: Vec<String> = words.into_iter().map(|w| w.word).collect();
        assert_eq!(ws, vec!["split", "weirdly", "fast", "again."]);
        assert!(pending.is_empty());
    }

    /// Production FIFO + worker with a deterministic decoder that names the
    /// stream it hears (median sample) and costs `cost` per 560 ms chunk.
    struct StreamIdDecoder {
        cost: std::time::Duration,
        decoded: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl StreamingDecoder for StreamIdDecoder {
        fn transcribe_chunk(&mut self, chunk: &[f32]) -> Result<String> {
            std::thread::sleep(self.cost);
            self.decoded
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut sorted = chunk.to_vec();
            sorted.sort_by(f32::total_cmp);
            let median = sorted[sorted.len() / 2];
            Ok(if median.abs() < 0.05 {
                String::new()
            } else {
                format!(" s{}", (median * 10.0).round() as i32 - 1)
            })
        }
        fn set_target_lang(&mut self, _: &str) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self) {}
    }

    /// Production FIFO + worker with a deterministic decoder that names the
    /// stream it hears (median sample) and costs `cost` per 560 ms chunk.
    /// Admission runs through the same [`admit_session`] path as the real
    /// engine; seed `tracker` to give it a measured capacity.
    struct StreamIdEngine {
        semaphore: Arc<Semaphore>,
        max_sessions: usize,
        cost: std::time::Duration,
        decoded: Arc<std::sync::atomic::AtomicUsize>,
        admission_lock: std::sync::Mutex<()>,
        tracker: Arc<CapacityTracker>,
    }

    impl StreamIdEngine {
        /// Engine with an empty tracker: unmeasured capacity, admission
        /// reduces to the hard session cap (the pre-vfq5.9 behavior).
        fn new(
            max_sessions: usize,
            cost: std::time::Duration,
        ) -> (Self, Arc<std::sync::atomic::AtomicUsize>) {
            let decoded = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let engine = Self {
                semaphore: Arc::new(Semaphore::new(max_sessions)),
                max_sessions,
                cost,
                decoded: decoded.clone(),
                admission_lock: std::sync::Mutex::new(()),
                tracker: Arc::new(CapacityTracker::new()),
            };
            (engine, decoded)
        }
    }

    impl Engine for StreamIdEngine {
        fn kind(&self) -> EngineKind {
            EngineKind::ParakeetRs
        }
        // Mirrors ParakeetRsEngine::allocate without ONNX.
        fn allocate(&self, sink: SessionSink) -> Result<Option<Box<dyn EngineSession>>> {
            let permit = match admit_session(
                &self.admission_lock,
                &self.semaphore,
                self.max_sessions,
                self.tracker.real_time_capacity(),
                ADMISSION_MARGIN,
            ) {
                Ok(permit) => permit,
                Err(_) => return Ok(None),
            };
            let (tx, rx) = bounded(64);
            let decoder = StreamIdDecoder {
                cost: self.cost,
                decoded: self.decoded.clone(),
            };
            std::thread::spawn(move || {
                let mut sink = sink;
                if let Err(err) = run_parakeet_rs_session(decoder, rx, &mut sink, permit) {
                    eprintln!("[parakeet-rs test] session failed: {err:#}");
                }
                sink.close();
            });
            Ok(Some(Box::new(ParakeetRsSessionHandle {
                tx,
                multilingual: false,
                languages: Arc::new(vec![]),
                initial: None,
            })))
        }
    }

    type Client = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;

    /// Many-connection server on a free loopback port, like `server::run`.
    async fn serve(engine: StreamIdEngine) -> std::net::SocketAddr {
        let mut manager = super::super::engine::EngineManager::new();
        manager.register(Arc::new(engine));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((stream, _)) = tcp.accept().await {
                let manager = manager.clone();
                tokio::spawn(super::super::run_connection(
                    stream,
                    manager,
                    None,
                    None,
                    EngineKind::ParakeetRs,
                    TranscriptionOptions {
                        boundary_vad: false,
                        ..Default::default()
                    },
                    std::time::Duration::from_secs(10),
                ));
            }
        });
        addr
    }

    async fn next_json(client: &mut Client) -> serde_json::Value {
        use futures::StreamExt;
        loop {
            let message = tokio::time::timeout(std::time::Duration::from_secs(10), client.next())
                .await
                .expect("server reply")
                .expect("open")
                .expect("frame");
            if let tokio_tungstenite::tungstenite::Message::Text(text) = message {
                return serde_json::from_str(&text).unwrap();
            }
        }
    }

    /// Connect and wait until a session is allocated (or report the error).
    async fn open(addr: std::net::SocketAddr) -> (Client, serde_json::Value) {
        use futures::SinkExt;
        let (mut client, _) = tokio_tungstenite::connect_async(format!("ws://{addr}"))
            .await
            .unwrap();
        client
            .send(tokio_tungstenite::tungstenite::Message::text(
                r#"{"type":"getstatus"}"#,
            ))
            .await
            .unwrap();
        let first = next_json(&mut client).await;
        (client, first)
    }

    async fn send_stream_audio(client: &mut Client, id: usize, seconds: f64) {
        use futures::SinkExt;
        let value = (id as f32 + 1.0) / 10.0;
        let frames = (seconds / 0.08).round() as usize;
        for _ in 0..frames {
            let pcm: Vec<u8> = std::iter::repeat_n(value, 1920)
                .flat_map(f32::to_le_bytes)
                .collect();
            client
                .send(tokio_tungstenite::tungstenite::Message::binary(pcm))
                .await
                .unwrap();
        }
    }

    /// One dictation-shaped utterance: stream, drain, return the drain's Final.
    async fn utterance(addr: std::net::SocketAddr, id: usize) -> Result<String, String> {
        use futures::SinkExt;
        let (mut client, first) = open(addr).await;
        if first["type"] != "enginechanged" {
            return Err(first.to_string());
        }
        send_stream_audio(&mut client, id, 2.0).await;
        client
            .send(tokio_tungstenite::tungstenite::Message::text(format!(
                r#"{{"type":"drain","request_id":{}}}"#,
                id + 1
            )))
            .await
            .unwrap();
        let mut final_text = None;
        loop {
            let message = next_json(&mut client).await;
            match message["type"].as_str() {
                Some("final") => final_text = message["text"].as_str().map(str::to_owned),
                Some("drained") => {
                    assert_eq!(message["request_id"], id as u64 + 1);
                    return final_text.ok_or_else(|| "drained without final".into());
                }
                Some("error") => return Err(message.to_string()),
                _ => {}
            }
        }
    }

    async fn wait_free(semaphore: &Semaphore, permits: usize, bound: std::time::Duration) {
        let started = std::time::Instant::now();
        while semaphore.available_permits() < permits {
            assert!(
                started.elapsed() < bound,
                "{} of {permits} permits free after {bound:?}",
                semaphore.available_permits()
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    /// trx-vfq5.2 / trx-tf91.2: 4 and 8 concurrent streams on the production
    /// parakeet-rs FIFO and worker each get exactly their own transcript, a
    /// ninth is refused while all permits are held, and after mid-stream
    /// disconnects with a decoding backlog every permit is free within 1 s and
    /// new connections are served.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_streams_isolated_and_disconnects_release_permits() {
        for streams in [4usize, 8] {
            let (engine, _decoded) =
                StreamIdEngine::new(streams, std::time::Duration::from_millis(20));
            let semaphore = engine.semaphore.clone();
            let addr = serve(engine).await;

            let results =
                futures::future::join_all((0..streams).map(|id| utterance(addr, id))).await;
            for (id, result) in results.into_iter().enumerate() {
                let text = result.unwrap_or_else(|err| panic!("stream {id}: {err}"));
                let words: Vec<&str> = text.split_whitespace().collect();
                assert!(!words.is_empty(), "stream {id}: empty final");
                let own = format!("s{id}");
                assert!(words.iter().all(|w| *w == own), "stream {id}: {text}");
            }
            wait_free(&semaphore, streams, std::time::Duration::from_secs(1)).await;

            // Hold every session with a large undecoded backlog.
            let (slow_engine, slow_decoded) =
                StreamIdEngine::new(streams, std::time::Duration::from_millis(200));
            let slow = slow_engine.semaphore.clone();
            let slow_addr = serve(slow_engine).await;
            let mut held = Vec::new();
            for id in 0..streams {
                let (mut client, first) = open(slow_addr).await;
                assert_eq!(first["type"], "enginechanged");
                // ~4 s backlog: within the 64-command queue, ~20 s to decode.
                send_stream_audio(&mut client, id, 4.0).await;
                held.push(client);
            }
            let (_busy, refused) = open(slow_addr).await;
            assert_eq!(refused["type"], "error", "{refused}");
            assert!(refused["message"].as_str().unwrap().contains("server busy"));
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            drop(held);
            let left = std::time::Instant::now();
            wait_free(&slow, streams, std::time::Duration::from_secs(1)).await;
            let released = left.elapsed();
            let after = slow_decoded.load(std::sync::atomic::Ordering::SeqCst);
            // ~7 chunks per stream were queued; at most one in-flight chunk
            // per stream may finish after the disconnect.
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            assert!(
                slow_decoded.load(std::sync::atomic::Ordering::SeqCst) <= after + streams,
                "decoding continued after disconnect"
            );
            eprintln!("{streams} streams: permits free {released:?} after disconnect");
            let (_client, first) = open(slow_addr).await;
            assert_eq!(first["type"], "enginechanged", "{first}");
        }
    }

    /// trx-vfq5.9: with a measured capacity below the stream count, excess
    /// connections get the setup "server busy" refusal while the admitted
    /// session keeps serving; when it drains, the freed capacity admits the
    /// next connection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_capacity_refusal_reaches_the_client() {
        // Seeded service time 300 ms -> capacity 0.56/0.30 = 1.87x; at the
        // 85% margin that serves exactly one 1.0x stream.
        let (engine, _decoded) = StreamIdEngine::new(8, std::time::Duration::from_millis(1));
        engine
            .tracker
            .seed_service(std::time::Duration::from_millis(300));
        let semaphore = engine.semaphore.clone();
        let addr = serve(engine).await;

        let (mut client_a, first) = open(addr).await;
        assert_eq!(first["type"], "enginechanged");
        for expected_refusal in 0..2 {
            let (_busy, refused) = open(addr).await;
            assert_eq!(
                refused["type"], "error",
                "refusal {expected_refusal}: {refused}"
            );
            assert!(
                refused["message"].as_str().unwrap().contains("server busy"),
                "{refused}"
            );
        }
        // Refusals hold no permit: the admitted session is still alone.
        assert_eq!(semaphore.available_permits(), 7);

        // The admitted session keeps serving on its existing connection;
        // after its drain the next connection is admitted again.
        use futures::SinkExt;
        send_stream_audio(&mut client_a, 0, 2.0).await;
        client_a
            .send(tokio_tungstenite::tungstenite::Message::text(
                r#"{"type":"drain","request_id":1}"#,
            ))
            .await
            .unwrap();
        let mut final_text = None;
        loop {
            let message = next_json(&mut client_a).await;
            match message["type"].as_str() {
                Some("final") => final_text = message["text"].as_str().map(str::to_owned),
                Some("drained") => {
                    assert_eq!(message["request_id"], 1);
                    break;
                }
                Some("error") => panic!("admitted session failed: {message}"),
                _ => {}
            }
        }
        let text = final_text.expect("drained with final");
        assert!(text.contains("s0"), "{text}");
        wait_free(&semaphore, 8, std::time::Duration::from_secs(1)).await;
        let (_client_d, first) = open(addr).await;
        assert_eq!(first["type"], "enginechanged", "{first}");
        drop(client_a);
    }

    /// A client that outruns the decoder past the bounded queue gets an
    /// explicit overload error, never a Final or ACK, and the permit is free.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queue_overload_cancels_with_error_and_releases_permit() {
        use futures::{SinkExt, StreamExt};
        // Slower than the queue's 1 s admission timeout can absorb.
        let (engine, _decoded) = StreamIdEngine::new(1, std::time::Duration::from_millis(1500));
        let semaphore = engine.semaphore.clone();
        let addr = serve(engine).await;
        let (mut client, first) = open(addr).await;
        assert_eq!(first["type"], "enginechanged");
        let pcm: Vec<u8> = std::iter::repeat_n(0.3f32, 1920)
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut types = Vec::new();
        let started = std::time::Instant::now();
        // 160 frames (12.8 s) cannot fit the 64-command queue.
        for _ in 0..160 {
            if client
                .send(tokio_tungstenite::tungstenite::Message::binary(pcm.clone()))
                .await
                .is_err()
            {
                break;
            }
        }
        let _ = client
            .send(tokio_tungstenite::tungstenite::Message::text(
                r#"{"type":"drain","request_id":1}"#,
            ))
            .await;
        while let Ok(Some(Ok(message))) =
            tokio::time::timeout(std::time::Duration::from_secs(10), client.next()).await
        {
            if let tokio_tungstenite::tungstenite::Message::Text(text) = message {
                let json: serde_json::Value = serde_json::from_str(&text).unwrap();
                types.push(json["type"].as_str().unwrap_or_default().to_owned());
                if json["type"] == "error" {
                    assert!(json["message"].as_str().unwrap().contains("overloaded"));
                }
            }
        }
        assert!(types.contains(&"error".to_string()), "{types:?}");
        assert!(
            !types.iter().any(|t| t == "final" || t == "drained"),
            "{types:?}"
        );
        // At most the in-flight chunk finishes after the refusal.
        wait_free(&semaphore, 1, std::time::Duration::from_secs(2)).await;
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }
}
