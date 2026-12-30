//! One persistent worker, at most one queued span. Results cannot affect capture or actions.
use crossbeam_channel::{Sender, bounded};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

pub(crate) struct Job {
    pub generation: u64,
    pub at_sample: u64,
    pub start_sample: u64,
    pub pcm: Vec<f32>,
    pub deadline: Instant,
}

pub(crate) struct Worker {
    tx: Sender<Job>,
    alive: Arc<AtomicBool>,
}

impl Worker {
    /// Never waits for inference or queue capacity on the capture tee.
    pub(crate) fn submit(&self, job: Job) -> bool {
        self.tx.try_send(job).is_ok()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
    }
}

pub(super) fn spawn<M, E, C, S>(make: M, current: C, sink: S) -> std::io::Result<Worker>
where
    M: FnOnce() -> anyhow::Result<E> + Send + 'static,
    E: FnMut(&Job) -> Value + Send + 'static,
    C: Fn(u64) -> bool + Send + 'static,
    S: Fn(Value) + Send + 'static,
{
    let (tx, rx) = bounded::<Job>(1);
    let alive = Arc::new(AtomicBool::new(true));
    let running = alive.clone();
    std::thread::Builder::new().name("ears-local-speaker".into()).spawn(move || {
        let mut evaluate = match make() {
            Ok(evaluate) => evaluate,
            Err(_) => {
                if running.load(Ordering::Acquire) {
                    sink(json!({"status":"unavailable", "reason":"local_model_or_profile_not_ready"}));
                }
                return;
            }
        };
        for job in rx {
            let valid = || running.load(Ordering::Acquire) && current(job.generation) && Instant::now() < job.deadline;
            if !valid() { continue; }
            let started = Instant::now();
            let mut result = evaluate(&job);
            if !valid() { continue; }
            result["generation"] = json!(job.generation);
            result["at_sample"] = json!(job.at_sample);
            result["scope"] = json!({"sample_rate":24000, "start_sample":job.start_sample,
                "end_sample":job.start_sample + job.pcm.len() as u64});
            result["compute_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
            sink(result);
        }
    })?;
    Ok(Worker { tx, alive })
}
