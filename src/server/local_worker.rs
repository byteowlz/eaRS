//! Single warm model process. PCM stays on an inherited socket pair.
//! A session claims exclusive access before admission, through finalization.

use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

use super::SessionSink;

pub(super) struct Worker {
    child: Child,
    io: UnixStream,
}

impl Worker {
    pub(super) fn exchange(&mut self, request: &[u8]) -> Result<String> {
        self.io.write_all(request)?;
        let mut len = [0; 4];
        self.io.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        ensure!(len <= 32_768, "oversize local ASR response");
        let mut bytes = vec![0; len];
        self.io.read_exact(&mut bytes)?;
        Ok(String::from_utf8(bytes)?)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.io.shutdown(std::net::Shutdown::Both);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum Slot {
    Ready(Worker),
    Busy,
    Failed,
}

pub(super) struct LocalWorker {
    name: &'static str,
    slot: Arc<Mutex<Slot>>,
}

impl LocalWorker {
    pub(super) fn start(
        name: &'static str,
        command: &mut Command,
        magic: &[u8; 4],
    ) -> Result<Self> {
        let (io, child_io) = UnixStream::pair()?;
        let child = command
            .env("HF_HUB_OFFLINE", "1")
            .env("UV_OFFLINE", "1")
            .stdin(Stdio::from(OwnedFd::from(child_io.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(child_io)))
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("starting {name} worker"))?;
        // Drop the child's local socket handles before reading its greeting.
        command.stdin(Stdio::null()).stdout(Stdio::null());
        let mut worker = Worker { child, io };
        worker.io.set_read_timeout(Some(Duration::from_secs(60)))?;
        let mut hello = [0; 4];
        worker
            .io
            .read_exact(&mut hello)
            .with_context(|| format!("waiting for {name} worker to load model"))?;
        ensure!(&hello == magic, "wrong {name} worker protocol");
        worker.io.set_read_timeout(Some(Duration::from_secs(20)))?;
        worker.io.set_write_timeout(Some(Duration::from_secs(5)))?;
        Ok(Self {
            name,
            slot: Arc::new(Mutex::new(Slot::Ready(worker))),
        })
    }

    pub(super) fn allocate(
        &self,
        mut sink: SessionSink,
        run: impl FnOnce(&mut Worker, &mut SessionSink) -> Result<()> + Send + 'static,
    ) -> Result<bool> {
        let name = self.name;
        let mut slot = match self.slot.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::WouldBlock) => return Ok(false),
            Err(err) => bail!("{name} worker lock failed: {err}"),
        };
        let mut worker = match std::mem::replace(&mut *slot, Slot::Busy) {
            Slot::Busy => return Ok(false),
            Slot::Failed => {
                *slot = Slot::Failed;
                bail!("{name} worker failed; restart the server to reload it")
            }
            Slot::Ready(worker) => worker,
        };
        let shared = self.slot.clone();
        let spawn = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let next = match run(&mut worker, &mut sink) {
                    Ok(()) => Slot::Ready(worker),
                    Err(err) => {
                        // Never retry on a stream that might hold half a frame.
                        eprintln!("[{name}] session failed: {err:#}");
                        Slot::Failed
                    }
                };
                if let Ok(mut slot) = shared.lock() {
                    *slot = next;
                }
                sink.close();
            });
        if let Err(err) = spawn {
            *slot = Slot::Failed;
            return Err(err).with_context(|| format!("starting {name} session thread"));
        }
        Ok(true)
    }
}
