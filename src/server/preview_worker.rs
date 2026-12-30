//! One decoder per probe, one replaceable waiting prefix, no join on release.
use super::*;

struct Job {
    audio: Vec<f32>,
    context: f64,
    reply: Sender<Draft>,
}

struct Draft {
    ready: Instant,
    elapsed: Duration,
    context: f64,
    pieces: Result<Vec<Piece>>,
}

pub(super) struct Worker {
    submit: Sender<Job>,
    pending: Receiver<Job>,
    thread: std::thread::JoinHandle<()>,
}

impl Worker {
    pub(super) fn start(decoder: Arc<dyn UtteranceDecoder>) -> Self {
        Self::spawn(move |audio| decoder.try_decode(audio)?.context("preview model busy"))
    }

    fn spawn(decode: impl Fn(&[f32]) -> Result<Vec<Piece>> + Send + 'static) -> Self {
        let (submit, pending) = bounded::<Job>(1);
        let jobs = pending.clone();
        let thread = std::thread::spawn(move || {
            for job in jobs {
                let start = Instant::now();
                let pieces = decode(&job.audio);
                let ready = Instant::now();
                if let Err(error) = &pieces {
                    eprintln!("preview failed: {error:#}");
                }
                // A released or cancelled take has dropped its private receiver.
                let _ = job.reply.try_send(Draft {
                    ready,
                    elapsed: ready - start,
                    context: job.context,
                    pieces,
                });
            }
        });
        Self {
            submit,
            pending,
            thread,
        }
    }

    pub(super) fn begin(&mut self) -> Lane<'_> {
        // At most one request per audio frame, even if polling stalls.
        let (reply, drafts) = bounded(LIMIT.div_ceil(FRAME));
        Lane {
            worker: self,
            reply,
            drafts,
        }
    }

    pub(super) fn shutdown(self) -> Result<()> {
        drop(self.submit);
        self.thread
            .join()
            .map_err(|_| anyhow!("preview worker panicked"))
    }
}

pub(super) struct Lane<'a> {
    worker: &'a mut Worker,
    reply: Sender<Draft>,
    drafts: Receiver<Draft>,
}

impl Drop for Lane<'_> {
    fn drop(&mut self) {
        // Only the current take can submit. Already running work cannot be
        // interrupted, but its result cannot reach a subsequent take.
        let _ = self.worker.pending.try_recv();
    }
}

impl Lane<'_> {
    fn replace(&self, (audio, context): (Vec<f32>, f64)) -> Result<()> {
        let _ = self.worker.pending.try_recv();
        self.worker
            .submit
            .try_send(Job {
                audio,
                context,
                reply: self.reply.clone(),
            })
            .map_err(|_| anyhow!("could not enqueue preview"))
    }

    pub(super) fn tick(
        &self,
        session: &mut Session<'_>,
        start: Instant,
        release: Instant,
        updates: &mut Vec<(f64, String)>,
    ) -> Result<()> {
        for draft in self.drafts.try_iter().filter(|d| d.ready < release) {
            session.next_interim_at = draft.ready + 2 * draft.elapsed;
            // Even without a split, leading silence may have moved into left context.
            let text = session
                .utterance_words(&draft.pieces?, draft.context)
                .into_iter()
                .map(|w| w.text)
                .collect::<Vec<_>>()
                .join(" ");
            if session.last_interim.as_ref() != Some(&text) {
                updates.push(((draft.ready - start).as_secs_f64() * 1000.0, text.clone()));
                session.last_interim = Some(text);
            }
        }
        if Instant::now() < release && session.interim_due() {
            self.replace(session.padded())?;
            session.new_since_interim = 0;
        }
        Ok(())
    }
}

fn marker(text: &str) -> Vec<Piece> {
    vec![Piece {
        text: text.into(),
        start: 0.0,
        end: 0.1,
    }]
}

#[test]
fn blocked_preview_cannot_hold_final_or_leak_into_restart() -> Result<()> {
    let (entered, started) = bounded(1);
    let (resume, wait) = bounded(1);
    let timeout = Duration::from_secs(3);
    let mut worker = Worker::spawn(move |pcm| {
        if pcm[0] == 1.0 {
            entered.send(())?;
            wait.recv_timeout(timeout)?;
            return Ok(marker("stale command"));
        }
        Ok(marker(&pcm[0].to_string()))
    });
    let old = worker.begin();
    old.replace((vec![1.0], 0.0))?;
    started.recv_timeout(timeout)?;
    old.replace((vec![2.0], 0.0))?;
    drop(old);
    assert!(worker.pending.is_empty());

    // No thread join or model lock before finishing the accepted audio.
    let mut take = Take::default();
    take.push(&[0.1; FRAME * 2])?;
    assert_eq!(take.finish(|_| Ok("final".into()))?, "final");
    let new = worker.begin();
    new.replace((vec![3.0], 0.0))?;
    new.replace((vec![4.0], 0.0))?;
    resume.send(())?;
    assert_eq!(new.drafts.recv_timeout(timeout)?.pieces?[0].text, "4");
    drop(new);
    worker.shutdown()
}

#[test]
fn leading_context_and_after_release_drafts_are_not_preview_words() -> Result<()> {
    struct Unused;
    impl UtteranceDecoder for Unused {
        fn decode(&self, _: &[f32]) -> Result<Vec<Piece>> {
            unreachable!()
        }
        fn try_decode(&self, _: &[f32]) -> Result<Option<Vec<Piece>>> {
            unreachable!()
        }
    }

    let mut worker = Worker::start(Arc::new(Unused));
    let lane = worker.begin();
    let mut session = Session::new(
        &Unused,
        WorkerSettings::from_config(&ParakeetTdtEngineConfig {
            endpoint_silence_ms: 0,
            left_context_secs: 2.0,
            ..Default::default()
        }),
    );
    session.push_audio(&vec![0.0; SERVER_SAMPLE_RATE * 2]);
    let (_, context) = session.padded();
    assert!(context > CONTEXT_SLACK_SECS);
    let release = Instant::now();
    let start = release - Duration::from_secs(2);
    for (ready, word) in [(start, " current"), (release, " stale")] {
        let mut pieces = marker("context");
        pieces.push(Piece {
            text: word.into(),
            start: context,
            end: context + 0.1,
        });
        lane.reply
            .send(Draft {
                ready,
                elapsed: Duration::ZERO,
                context,
                pieces: Ok(pieces),
            })
            .unwrap();
    }
    let mut updates = Vec::new();
    lane.tick(&mut session, start, release, &mut updates)?;
    assert_eq!(updates, vec![(0.0, "current".into())]);
    drop(lane);
    worker.shutdown()
}

#[test]
fn preview_failure_is_observable_and_worker_recovers() -> Result<()> {
    let mut worker = Worker::spawn(|pcm| {
        ensure!(pcm[0] != 0.0, "test preview error");
        Ok(marker("next take"))
    });
    for value in [0.0, 1.0] {
        let lane = worker.begin();
        lane.replace((vec![value], 0.75))?;
        let draft = lane.drafts.recv_timeout(Duration::from_secs(3))?;
        assert_eq!(draft.context, 0.75);
        if value == 0.0 {
            assert_eq!(draft.pieces.unwrap_err().to_string(), "test preview error");
        } else {
            assert_eq!(draft.pieces?[0].text, "next take");
        }
    }
    worker.shutdown()
}
