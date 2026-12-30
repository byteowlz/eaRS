//! Local-only memory control: keep both monolingual models resident. Language
//! is supplied by the experimenter, never inferred from the final transcript.
use super::*;
use moonshine_rs::{ModelArch, Transcriber, TranscriberOptions};

pub(super) struct Pair {
    en: Transcriber,
    de: Transcriber,
    languages: Vec<String>,
}

fn languages(value: &str, count: usize) -> Result<Vec<String>> {
    let list: Vec<_> = value.split(',').map(str::to_owned).collect();
    ensure!(
        list.len() == count && list.iter().all(|s| matches!(s.as_str(), "en" | "de")),
        "REPLAY_LANGS requires one en or de per fixture"
    );
    Ok(list)
}

impl Pair {
    pub(super) fn load(count: usize) -> Result<Self> {
        let languages = languages(&std::env::var("REPLAY_LANGS")?, count)?;
        let en = local("MOON_EN")?.canonicalize()?;
        let de = local("MOON_DE")?.canonicalize()?;
        ensure!(
            en.is_dir() && de.is_dir() && en != de,
            "need two distinct local bundles"
        );
        let options = TranscriberOptions::new().with_ort_providers("cpu");
        let load =
            |path: &Path| Transcriber::from_files(path, ModelArch::TinyStreaming, Some(&options));
        Ok(Self {
            en: load(&en)?,
            de: load(&de)?,
            languages,
        })
    }

    pub(super) fn drafts(
        &self,
        id: usize,
        rx: streaming::Frames,
    ) -> Result<(&str, Vec<(f64, String)>)> {
        let preview = match self.languages[id].as_str() {
            "en" => &self.en,
            "de" => &self.de,
            _ => unreachable!(),
        };
        Ok((&self.languages[id], drafts(preview, rx)?))
    }
}

fn drafts(
    model: &Transcriber,
    rx: Receiver<(Vec<f32>, Instant, Instant)>,
) -> Result<Vec<(f64, String)>> {
    let mut stream = model.create_stream()?;
    let updates = streaming::collect(rx, |frame| {
        stream.add_audio(frame, SERVER_SAMPLE_RATE as u32)?;
        Ok(stream
            .poll(false)?
            .lines
            .into_iter()
            .map(|line| line.text)
            .filter(|text| !text.trim().is_empty())
            .collect::<Vec<_>>()
            .join(" "))
    })?;
    stream.close()?;
    Ok(updates)
}

#[test]
fn tiny_requires_explicit_language_for_every_fixture() {
    assert_eq!(languages("en,de", 2).unwrap(), ["en", "de"]);
    for invalid in ["en", "auto,de", "en,de,", "", "de,"] {
        assert!(languages(invalid, 2).is_err());
    }
}
