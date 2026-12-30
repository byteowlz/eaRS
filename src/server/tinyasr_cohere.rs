//! Optional, local-only second pass. TinyASR remains the preview source.
use super::tinyasr::Finalizer;
use ::transcribe_cpp::{Backend, Model, ModelOptions, RunOptions, Session};
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, Mutex};

const NANO: &str = "cohere-transcribe-2.0-nano";

struct Nano {
    session: Mutex<Session>,
    languages: Vec<String>,
}

pub(super) fn load(spec: &str, cpu: bool) -> Result<Arc<dyn Finalizer>> {
    let path = crate::replacement::expand_tilde(spec);
    let path = if path.is_file() {
        path
    } else {
        ensure!(spec == NANO, "specify a local Cohere Nano GGUF or {NANO}");
        super::transcribe_cpp::pull(NANO)?
    };
    let mut options = ModelOptions::default();
    if cpu {
        options.backend = Backend::Cpu;
    }
    let model = Model::load_with(path, &options).context("could not load Cohere Nano")?;
    let caps = model.capabilities()?;
    ensure!(
        model.arch() == "cohere_v2"
            && model.variant() == NANO
            && caps.native_sample_rate == 16000
            && !caps.supports_streaming,
        "TinyASR finals require a 16 kHz Cohere Transcribe 2 Nano model"
    );
    let session = model.session()?;
    Ok(Arc::new(Nano {
        session: Mutex::new(session),
        languages: caps.languages,
    }))
}

impl Finalizer for Nano {
    fn transcribe(&self, pcm_16khz: &[f32], language: &str) -> Result<String> {
        ensure!(
            self.languages.iter().any(|code| code == language),
            "Cohere Nano does not support {language}"
        );
        // The model admits one computation at a time. Never hold another
        // live dictation's drain behind a competing user's second pass.
        let mut session = self
            .session
            .try_lock()
            .map_err(|_| anyhow::anyhow!("Cohere Nano is busy"))?;
        let options = RunOptions {
            language: Some(language.to_owned()),
            ..Default::default()
        };
        // A stopped or truncated decode must not replace a complete TinyASR turn.
        Ok(session.run(pcm_16khz, &options)?.text)
    }
}
