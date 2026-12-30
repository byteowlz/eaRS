//! Bounded private local I/O. Model installation and config replacement require explicit apply.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

pub(super) fn read_config(path: &Path) -> Result<String> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(e) => return Err(e.into()),
    };
    ensure!(file.metadata()?.is_file(), "config must be a regular file");
    let mut bytes = Vec::new();
    file.take(1_048_577).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1_048_576, "config exceeds 1 MiB");
    Ok(String::from_utf8(bytes)?)
}

fn private_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    let result = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result.map_err(Into::into)
}

fn regular_or_absent(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(
                meta.is_file() && !meta.is_symlink(),
                "refusing nonregular or symlink target; use its explicit canonical file path"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                ensure!(meta.nlink() == 1, "refusing a hardlinked target");
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Cooperative CLI lock plus optimistic byte comparison; quit native Settings before applying.
/// Retains a private exact backup; no config/model/history migration or unrelated field rewrite.
pub(super) fn replace_config(path: &Path, before: &str, after: &str) -> Result<PathBuf> {
    regular_or_absent(path)?;
    let parent = path
        .parent()
        .context("config requires a parent directory")?;
    fs::create_dir_all(parent)?;
    let lock_path = path.with_extension("speaker.lock");
    regular_or_absent(&lock_path)?;
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let lock = options.open(lock_path)?;
    fs2::FileExt::try_lock_exclusive(&lock)
        .context("another speaker configuration update is active")?;
    ensure!(
        read_config(path)? == before,
        "config changed concurrently; retry from the new bytes"
    );
    let id = uuid::Uuid::new_v4();
    let backup = parent.join(format!("config-speaker-before-{id}.toml"));
    private_new(&backup, before.as_bytes())?;
    let temporary = parent.join(format!(".config-speaker-{id}.tmp"));
    private_new(&temporary, after.as_bytes())?;
    let result: Result<PathBuf> = (|| {
        regular_or_absent(path)?;
        ensure!(
            read_config(path)? == before,
            "config changed concurrently; not replacing it"
        );
        fs::rename(&temporary, path)?;
        Ok(backup)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

pub(super) fn install_model(source: &Path, apply: bool) -> Result<Value> {
    use voqx_recognition::fastdiar::{MODEL_BYTES, MODEL_SHA256};
    let file = File::open(source)?;
    ensure!(
        file.metadata()?.is_file() && file.metadata()?.len() == MODEL_BYTES as u64,
        "not the pinned FASTDIAR graph size"
    );
    let mut bytes = Vec::new();
    file.take(MODEL_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    ensure!(
        bytes.len() == MODEL_BYTES && digest == MODEL_SHA256,
        "graph SHA256 mismatch; no copy performed"
    );
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))
        .context("no data home")?;
    ensure!(data.is_absolute(), "XDG_DATA_HOME must be absolute");
    let path = data
        .join("byteowlz/models/fastdiar-small")
        .join(MODEL_SHA256)
        .join("encoder.onnx");
    regular_or_absent(&path)?;
    let already_present = path.exists();
    if already_present {
        ensure!(
            File::open(&path)?.metadata()?.len() == MODEL_BYTES as u64,
            "managed model differs; refusing overwrite"
        );
        let existing = fs::read(&path)?;
        ensure!(
            existing == bytes,
            "managed model differs; refusing overwrite"
        );
    } else if apply {
        fs::create_dir_all(path.parent().unwrap())?;
        let temporary = path.with_file_name(format!(".encoder-{}.tmp", uuid::Uuid::new_v4()));
        private_new(&temporary, &bytes)?;
        let result = fs::hard_link(&temporary, &path);
        let _ = fs::remove_file(&temporary);
        result?;
    }
    Ok(
        json!({"applied":apply,"model":path,"sha256":digest,"bytes":bytes.len(),"already_present":already_present,"downloaded":false}),
    )
}

pub(super) fn events(explicit: Option<&Path>, limit: usize) -> Result<Value> {
    ensure!((1..=128).contains(&limit), "limit must be 1..128");
    let path = if let Some(path) = explicit {
        path.to_path_buf()
    } else {
        let config = ears::config::AppConfig::path()?;
        let text = read_config(&config)?;
        let doc: toml::Value = toml::from_str(&text)?;
        let configured = doc
            .get("dictation")
            .and_then(|v| v.get("wake"))
            .and_then(|v| v.get("log_path"))
            .and_then(toml::Value::as_str)
            .filter(|s| !s.is_empty());
        match configured {
            Some(path) => PathBuf::from(path),
            None => std::env::var_os("XDG_STATE_HOME")
                .map(PathBuf::from)
                .or_else(|| dirs::home_dir().map(|h| h.join(".local/state")))
                .context("no state home")?
                .join("ears/wake-log.jsonl"),
        }
    };
    let mut file = match File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(json!({"events":[],"truncated":false}));
        }
        Err(e) => return Err(e.into()),
    };
    ensure!(
        file.metadata()?.is_file(),
        "event log must be a regular file"
    );
    let start = file.metadata()?.len().saturating_sub(1_048_576);
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    file.take(1_048_576).read_to_end(&mut bytes)?;
    let text = String::from_utf8_lossy(&bytes);
    let mut lines = text.lines();
    if start > 0 {
        let _ = lines.next();
    }
    let mut events: Vec<Value> = lines
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v["type"] == "speaker" && v["backend"] == "fastdiar")
        .collect();
    let keep = events.len().saturating_sub(limit);
    events.drain(..keep);
    Ok(json!({"events":events,"truncated":start > 0}))
}
