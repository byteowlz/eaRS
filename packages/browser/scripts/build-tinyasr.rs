// Single-worker Wasm ABI. Only return addresses of our own buffers. The caller
// fills them synchronously and verifies model digests before load().
use std::{cell::RefCell, fmt::Write};
use tinyasr::{Event, Files, Models, Options, Session, Vad, VadState, Word, lid::Model};

include!("catalog.rs");

#[derive(Default)]
struct Worker {
    file: Vec<u8>,
    audio: Vec<f32>,
    vad: Option<(Vad, Vec<u8>)>,
    vad_state: VadState,
    lid: Option<Model>,
    packs: Vec<Option<&'static Models>>,
    stream: Option<Session<'static>>,
    out: String,
}

thread_local! {
    static WORKER: RefCell<Worker> = RefCell::default();
}

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn seconds() -> f64;
}

fn buffer<T: Default>(buf: &mut Vec<T>, n: usize, max: usize) -> usize {
    buf.clear();
    if n == 0 || n > max || buf.try_reserve_exact(n).is_err() {
        return 0;
    }
    buf.resize_with(n, T::default);
    buf.as_mut_ptr() as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn file_buf(bytes: usize) -> usize {
    WORKER.with_borrow_mut(|w| buffer(&mut w.file, bytes, 64 * 1024 * 1024))
}

impl Worker {
    fn load(&mut self, index: usize) -> Option<()> {
        let bytes = std::mem::take(&mut self.file);
        if bytes.is_empty() {
            return None;
        }
        match index {
            0 if self.vad.is_none() => {
                self.vad = Some((Vad::from_onnx(&bytes).ok()?, bytes));
            }
            1 if self.lid.is_none() => {
                let mut lid = Model::from_bytes(&bytes).ok()?;
                lid.set_vad(&self.vad.as_ref()?.1).ok()?;
                self.lid = Some(lid);
            }
            2.. => {
                let slot = index - 2;
                self.packs.resize(PACKS.len(), None);
                let pack = self.packs.get_mut(slot)?;
                if pack.is_some() {
                    return None;
                }
                let model = Models::load(Files {
                    vad: &self.vad.as_ref()?.1,
                    asr: &bytes,
                })
                .ok()?;
                if model.langs() != PACKS[slot] {
                    return None;
                }
                // A Session borrows its model. Keep exactly one immutable model
                // per slot until the worker releases this Wasm instance.
                *pack = Some(Box::leak(Box::new(model)));
            }
            _ => return None,
        }
        Some(())
    }

    fn start(&mut self, index: usize) -> Option<()> {
        self.stream = None;
        self.out.clear();
        let model = self.packs.get(*SLOT.get(index)?)?.as_ref()?;
        let options = Options {
            // SAFETY: the worker imports a monotonic seconds clock with no reentry.
            clock: Some(Box::new(|| unsafe { seconds() })),
            beam: 4,
            ..Default::default()
        };
        self.stream = Some(Session::new(*model, LANGS[index], options).ok()?);
        Some(())
    }

    fn feed(&mut self, n: usize) -> Option<usize> {
        self.out.clear();
        let events = if n == 0 {
            self.stream.take()?.finish()
        } else {
            self.stream.as_mut()?.push(samples(&self.audio, n)?)
        };
        self.out.push('[');
        for event in events {
            let (kind, words, tail) = match event {
                Event::Partial { open, tail } => ("preview", open, tail),
                Event::Commit(words) => ("completed", words, Vec::new()),
                Event::Eou { .. } => continue,
                Event::Replace(_) => return None, // TinyPar is never loaded.
            };
            if self.out.len() > 1 {
                self.out.push(',');
            }
            write!(self.out, "{{\"type\":\"{kind}\",\"words\":[").ok()?;
            for (i, w) in words.iter().chain(&tail).enumerate() {
                if i > 0 {
                    self.out.push(',');
                }
                write_word(&mut self.out, w)?;
            }
            self.out.push_str("]}");
        }
        self.out.push(']');
        Some(self.out.len())
    }
}

fn write_word(out: &mut String, word: &Word) -> Option<()> {
    if !word.start.is_finite() || !word.end.is_finite() {
        return None;
    }
    out.push_str("{\"text\":\"");
    for ch in word.text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", ch as u32).ok()?,
            _ => out.push(ch),
        }
    }
    write!(
        out,
        "\",\"start\":{},\"end\":{},\"join\":{}}}",
        word.start, word.end, word.join
    )
    .ok()
}

#[unsafe(no_mangle)]
pub extern "C" fn load(index: usize) -> u32 {
    WORKER.with_borrow_mut(|w| w.load(index).is_some() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn pcm(n: usize) -> usize {
    WORKER.with_borrow_mut(|w| buffer(&mut w.audio, n, 30 * 16_000))
}

fn samples(audio: &[f32], n: usize) -> Option<&[f32]> {
    let a = audio.get(..n)?;
    (n > 0 && a.iter().all(|x| x.is_finite())).then_some(a)
}

#[unsafe(no_mangle)]
pub extern "C" fn vad() -> f32 {
    WORKER
        .with_borrow_mut(|w| {
            let x = samples(&w.audio, 512)?;
            let p = w.vad.as_ref()?.0.chunk(&mut w.vad_state, x);
            (0.0..=1.0).contains(&p).then_some(p)
        })
        .unwrap_or(-1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn reset_vad() {
    WORKER.with_borrow_mut(|w| w.vad_state = VadState::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn detect(n: usize, mask: u32) -> f64 {
    // Preserve the original eight-language ABI for existing hosts.
    if mask > 255 {
        return -1.0;
    }
    detect_wide(n, mask, 0, 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn detect_wide(n: usize, low: u32, middle: u32, high: u32) -> f64 {
    let mask = low as u128 | ((middle as u128) << 32) | ((high as u128) << 64);
    if mask == 0 || mask >> LANGS.len() != 0 {
        return -1.0;
    }
    WORKER
        .with_borrow(|w| {
            let candidates: Vec<_> = LANGS
                .into_iter()
                .enumerate()
                .filter_map(|(i, lang)| (mask & (1 << i) != 0).then_some(lang))
                .collect();
            let (lang, p) = w.lid.as_ref()?.detect(samples(&w.audio, n)?, &candidates)?;
            let i = LANGS.iter().position(|&s| s == lang)?;
            (mask & (1 << i) != 0 && (0.0..=1.0).contains(&p))
                .then_some((2 * i) as f64 + f64::from(p))
        })
        .unwrap_or(-1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn start(index: usize) -> u32 {
    WORKER.with_borrow_mut(|w| w.start(index).is_some() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn feed(n: usize) -> usize {
    WORKER.with_borrow_mut(|w| w.feed(n).unwrap_or(0))
}

#[unsafe(no_mangle)]
pub extern "C" fn output() -> usize {
    WORKER.with_borrow(|w| {
        if w.out.is_empty() {
            0
        } else {
            w.out.as_ptr() as usize
        }
    })
}
