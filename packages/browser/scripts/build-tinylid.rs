// Local-only browser ABI. The upstream implementation is linked at build time.
// Each Wasm instance owns its allocations. Never dereference a host-provided address.
use std::cell::{Cell, RefCell};
use tinyasr::lid::Model;
use tinyasr::{Vad, VadState};

struct Buffer {
    data: Box<[f32]>,
    bytes: usize,
}

impl Buffer {
    fn address(&self) -> usize {
        self.data.as_ptr() as usize
    }

    fn read(&self, len: usize) -> Option<&[u8]> {
        if len == 0 || len > self.bytes {
            return None;
        }
        // SAFETY: The zero-initialized float allocation covers len bytes. No
        // padding, invalid float bit patterns, or concurrent host access in Wasm.
        Some(unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast(), len) })
    }
}

struct Detector {
    id: usize,
    model: Model,
    endpoint: Vad,
    state: VadState,
}

thread_local! {
    static LAST_ID: Cell<usize> = const { Cell::new(0) };
    static BUFFERS: RefCell<Vec<Buffer>> = const { RefCell::new(Vec::new()) };
    static MODELS: RefCell<Vec<Detector>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn tinylid_alloc(bytes: usize) -> usize {
    if bytes == 0 || bytes > 16 * 1024 * 1024 {
        return 0;
    }
    let buf = Buffer {
        data: vec![0.0; bytes.div_ceil(4)].into_boxed_slice(),
        bytes,
    };
    let ptr = buf.address();
    BUFFERS.with_borrow_mut(|buffers| buffers.push(buf));
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn tinylid_dealloc(ptr: usize, bytes: usize) {
    BUFFERS.with_borrow_mut(|buffers| {
        buffers.retain(|b| b.address() != ptr || b.bytes != bytes);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn tinylid_load(ptr: usize, len: usize, vad: usize, vad_len: usize) -> usize {
    let model = BUFFERS.with_borrow(|buffers| {
        let find = |p| buffers.iter().find(|b| b.address() == p);
        let mut m = Model::from_bytes(find(ptr)?.read(len)?).ok()?;
        let bytes = find(vad)?.read(vad_len)?;
        m.set_vad(bytes).ok()?;
        let endpoint = Vad::from_onnx(bytes).ok()?;
        let id = LAST_ID.get().checked_add(1)?;
        LAST_ID.set(id);
        Some(Detector {
            id,
            model: m,
            endpoint,
            state: VadState::new(),
        })
    });
    let Some(m) = model else { return 0 };
    let id = m.id;
    MODELS.with_borrow_mut(|models| models.push(m));
    id
}

#[unsafe(no_mangle)]
pub extern "C" fn tinylid_free(handle: usize) {
    MODELS.with_borrow_mut(|models| models.retain(|d| d.id != handle));
}

fn audio(buffers: &[Buffer], pcm: usize, n: usize) -> Option<&[f32]> {
    if n == 0 || n > 30 * 16_000 {
        return None;
    }
    let b = buffers
        .iter()
        .find(|b| b.address() == pcm && b.bytes >= n * 4)?;
    let samples = &b.data[..n];
    samples.iter().all(|v| v.is_finite()).then_some(samples)
}

// Silero endpoint state is independent of the VAD used inside each detection.
#[unsafe(no_mangle)]
pub extern "C" fn tinylid_vad(handle: usize, pcm: usize) -> f32 {
    BUFFERS
        .with_borrow(|buffers| {
            let block = audio(buffers, pcm, 512)?;
            MODELS.with_borrow_mut(|models| {
                let d = models.iter_mut().find(|d| d.id == handle)?;
                let p = d.endpoint.chunk(&mut d.state, block);
                p.is_finite().then_some(p)
            })
        })
        .unwrap_or(-1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn tinylid_reset_vad(handle: usize) {
    MODELS.with_borrow_mut(|models| {
        if let Some(d) = models.iter_mut().find(|d| d.id == handle) {
            d.state = VadState::new();
        }
    });
}

// Inputs are mono float32 at 16 kHz. Return 1 for German, 2 for English,
// 0 for no speech and -1 for invalid input. The caller applies its own threshold.
#[unsafe(no_mangle)]
pub extern "C" fn tinylid_detect(handle: usize, pcm: usize, n: usize, score: usize) -> i32 {
    if pcm == score {
        return -1;
    }
    BUFFERS.with_borrow_mut(|buffers| {
        let Some(out) = buffers
            .iter()
            .position(|b| b.address() == score && b.bytes >= 4)
        else {
            return -1;
        };
        buffers[out].data[0] = 0.0;
        let Some(samples) = audio(buffers, pcm, n) else {
            return -1;
        };
        let result = MODELS.with_borrow(|models| {
            let d = models.iter().find(|d| d.id == handle)?;
            Some(d.model.detect(samples, &["de", "en"]))
        });
        match result {
            Some(Some((tag, p))) if p.is_finite() => {
                buffers[out].data[0] = p;
                match tag.as_str() {
                    "de" => 1,
                    "en" => 2,
                    _ => -1,
                }
            }
            Some(None) => 0,
            _ => -1,
        }
    })
}
