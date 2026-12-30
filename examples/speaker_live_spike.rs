//! Offline spike: how well would FASTDIAR wake-speaker scoring label whole
//! dictation utterances, and what does it cost on the CPU?
//!
//! Reads a JSONL manifest of 24 kHz mono WAVs (`path`, `speaker`, `group` =
//! owner|other, `role` = enroll-free|enroll-wake|test, `device`, `lang`),
//! embeds overlapping windows through the live ingress conversion, scores them
//! against the enrollment references and prints aggregate metrics only: no
//! paths, names, transcripts, audio or vectors leave this process.
//!
//!   cargo run --release --example speaker-live-spike --no-default-features --features speaker-fastdiar -- \
//!     MANIFEST MODEL RUNTIME [SPLICES]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::{Value, json};
use voqx_recognition::fastdiar::FastdiarWindowEncoder;
use voqx_recognition::speaker::WindowEncoder;

const RATE: usize = 16_000;
/// The encoder's phrase band (0.3-2.0 s) bounds every window.
const MIN_SAMPLES: usize = 4_800;
const MAX_SAMPLES: usize = 32_000;
/// Windows quieter than about -50 dBFS RMS are pauses, not voice evidence.
const SILENCE_RMS: f32 = 0.003;
/// Clips longer than this are skipped (memory bound, not a model limit).
const MAX_CLIP_SECS: f64 = 60.0;

#[derive(Deserialize, Clone)]
struct Clip {
    path: PathBuf,
    speaker: String,
    group: String,
    role: String,
    #[serde(default)]
    device: String,
    #[serde(default)]
    lang: String,
}

struct Embedded {
    clip: Clip,
    /// One entry per window size: (window start in 16 kHz samples, embedding).
    windows: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    samples_16k: Vec<f32>,
}

fn read_24k(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    anyhow::ensure!(
        spec.channels == 1 && spec.sample_rate == 24_000,
        "need mono 24 kHz"
    );
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    Ok(samples)
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
    v
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Timer {
    encode_ms: Vec<f64>,
    audio_secs: f64,
}

/// Windows of `size` samples every `size / 2`; a clip shorter than one window
/// but inside the band is one window. Quiet windows are skipped.
fn embed_windows(
    encoder: &mut FastdiarWindowEncoder,
    pcm: &[f32],
    size: usize,
    timer: &mut Timer,
) -> Vec<(usize, Vec<f32>)> {
    let mut starts = Vec::new();
    if pcm.len() < size {
        if pcm.len() >= MIN_SAMPLES {
            starts.push(0);
        }
    } else {
        let hop = size / 2;
        let mut start = 0;
        while start + size <= pcm.len() {
            starts.push(start);
            start += hop;
        }
    }
    let mut out = Vec::new();
    for start in starts {
        let window = &pcm[start..(start + size).min(pcm.len())];
        if rms(window) < SILENCE_RMS {
            continue;
        }
        let t = Instant::now();
        let embedding = encoder.encode(window);
        timer.encode_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        if let Ok(e) = embedding {
            out.push((start, normalize(e.values().to_vec())));
        }
    }
    out
}

/// Equal-error rate and operating points from genuine/impostor scores.
fn roc(genuine: &[f32], impostor: &[f32]) -> Value {
    if genuine.is_empty() || impostor.is_empty() {
        return json!(null);
    }
    let mut thresholds: Vec<f32> = genuine.iter().chain(impostor).copied().collect();
    thresholds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let frr = |t: f32| genuine.iter().filter(|&&s| s < t).count() as f64 / genuine.len() as f64;
    let far = |t: f32| impostor.iter().filter(|&&s| s >= t).count() as f64 / impostor.len() as f64;
    let (mut eer, mut eer_t, mut best) = (1.0, 0.0, f64::MAX);
    for &t in &thresholds {
        let (a, r) = (far(t), frr(t));
        if (a - r).abs() < best {
            best = (a - r).abs();
            eer = (a + r) / 2.0;
            eer_t = t;
        }
    }
    let frr_at = |target: f64| {
        thresholds
            .iter()
            .filter(|&&t| far(t) <= target)
            .map(|&t| frr(t))
            .fold(1.0f64, f64::min)
    };
    let far_at = |target: f64| {
        thresholds
            .iter()
            .filter(|&&t| frr(t) <= target)
            .map(|&t| far(t))
            .fold(1.0f64, f64::min)
    };
    json!({
        "n_genuine": genuine.len(), "n_impostor": impostor.len(),
        "eer": (eer * 1000.0).round() / 1000.0, "eer_threshold": (eer_t * 1000.0).round() / 1000.0,
        "frr_at_far_1pct": (frr_at(0.01) * 1000.0).round() / 1000.0,
        "frr_at_far_0_1pct": (frr_at(0.001) * 1000.0).round() / 1000.0,
        "far_at_frr_5pct": (far_at(0.05) * 1000.0).round() / 1000.0,
    })
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    (v[i] * 100.0).round() / 100.0
}

fn cpu_seconds() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6;
    t(usage.ru_utime) + t(usage.ru_stime)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() >= 4, "usage: MANIFEST MODEL RUNTIME [SPLICES]");
    let manifest = PathBuf::from(&args[1]);
    let base = manifest.parent().unwrap_or(Path::new(".")).to_path_buf();
    let splices: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(200);
    // ort 2.0.0-rc.12 deadlocks building the error for a missing library; check first.
    anyhow::ensure!(
        Path::new(&args[3]).is_file(),
        "ONNX Runtime library not found"
    );
    anyhow::ensure!(Path::new(&args[2]).is_file(), "encoder model not found");
    ort::init_from(&args[3])?.commit();
    let mut encoder =
        FastdiarWindowEncoder::load_phrase(Path::new(&args[2]), MIN_SAMPLES, MAX_SAMPLES)
            .map_err(|e| anyhow!("{e:?}"))?;

    let clips: Vec<Clip> = std::fs::read_to_string(&manifest)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let sizes = [19_200usize, MAX_SAMPLES]; // 1.2 s and 2.0 s windows
    let mut timers: BTreeMap<usize, Timer> = sizes
        .iter()
        .map(|&s| {
            (
                s,
                Timer {
                    encode_ms: Vec::new(),
                    audio_secs: 0.0,
                },
            )
        })
        .collect();
    let cpu0 = cpu_seconds();
    let wall0 = Instant::now();
    let mut embedded = Vec::new();
    let mut skipped = 0;
    for clip in clips {
        let path = if clip.path.is_absolute() {
            clip.path.clone()
        } else {
            base.join(&clip.path)
        };
        let pcm = match read_24k(&path) {
            Ok(p) if (p.len() as f64 / 24_000.0) <= MAX_CLIP_SECS => p,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let samples_16k = ears::speaker_gate::fastdiar::ingress_16k(&pcm)
            .map_err(|r| anyhow!("{r:?}"))
            .context("ingress conversion")?;
        let mut windows = BTreeMap::new();
        for &size in &sizes {
            let timer = timers.get_mut(&size).unwrap();
            timer.audio_secs += samples_16k.len() as f64 / RATE as f64;
            windows.insert(size, embed_windows(&mut encoder, &samples_16k, size, timer));
        }
        embedded.push(Embedded {
            clip,
            windows,
            samples_16k,
        });
    }
    let cpu_total = cpu_seconds() - cpu0;
    let wall_total = wall0.elapsed().as_secs_f64();

    let mut report = serde_json::Map::new();
    let count = |role: &str, group: &str| {
        embedded
            .iter()
            .filter(|e| e.clip.role == role && e.clip.group == group)
            .count()
    };
    report.insert("clips".into(), json!({
        "enroll_free": count("enroll-free", "owner"), "enroll_wake": count("enroll-wake", "owner"),
        "test_owner": count("test", "owner"), "test_other": count("test", "other"),
        "other_speakers": embedded.iter().filter(|e| e.clip.group == "other")
            .map(|e| e.clip.speaker.as_str()).collect::<std::collections::BTreeSet<_>>().len(),
        "skipped": skipped,
    }));

    let mut results = serde_json::Map::new();
    for &size in &sizes {
        for enroll in ["enroll-free", "enroll-wake", "enroll-both"] {
            let refs: Vec<&Vec<f32>> = embedded
                .iter()
                .filter(|e| match enroll {
                    "enroll-both" => e.clip.role.starts_with("enroll-"),
                    r => e.clip.role == r,
                })
                .flat_map(|e| e.windows[&size].iter().map(|(_, v)| v))
                .collect();
            if refs.is_empty() {
                continue;
            }
            let centroid = normalize(
                (0..refs[0].len())
                    .map(|i| refs.iter().map(|r| r[i]).sum::<f32>())
                    .collect(),
            );
            for scoring in ["nearest", "centroid"] {
                let score = |v: &[f32]| match scoring {
                    "nearest" => refs.iter().map(|r| cos(r, v)).fold(f32::MIN, f32::max),
                    _ => cos(&centroid, v),
                };
                let (mut gw, mut iw, mut gu, mut iu) = (vec![], vec![], vec![], vec![]);
                let mut by_device: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                let mut by_lang: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for e in embedded.iter().filter(|e| e.clip.role == "test") {
                    let scores: Vec<f32> = e.windows[&size].iter().map(|(_, v)| score(v)).collect();
                    if scores.is_empty() {
                        continue;
                    }
                    let mean = scores.iter().sum::<f32>() / scores.len() as f32;
                    if e.clip.group == "owner" {
                        gw.extend(&scores);
                        gu.push(mean);
                        by_device
                            .entry(e.clip.device.clone())
                            .or_default()
                            .push(mean);
                    } else {
                        iw.extend(&scores);
                        iu.push(mean);
                        by_lang.entry(e.clip.lang.clone()).or_default().push(mean);
                    }
                }
                let utterance = roc(&gu, &iu);
                let t = utterance["eer_threshold"].as_f64().unwrap_or(0.0) as f32;
                let devices: BTreeMap<_, _> = by_device
                    .iter()
                    .map(|(d, s)| (d.clone(), json!({"n": s.len(),
                        "frr_at_eer_threshold": ((s.iter().filter(|&&x| x < t).count() as f64 / s.len() as f64) * 1000.0).round() / 1000.0})))
                    .collect();
                let langs: BTreeMap<_, _> = by_lang
                    .iter()
                    .map(|(l, s)| (l.clone(), json!({"n": s.len(),
                        "far_at_eer_threshold": ((s.iter().filter(|&&x| x >= t).count() as f64 / s.len() as f64) * 1000.0).round() / 1000.0})))
                    .collect();
                results.insert(
                    format!("w{}ms/{enroll}/{scoring}", size * 1000 / RATE),
                    json!({"references": refs.len(), "window": roc(&gw, &iw), "utterance": utterance,
                           "owner_by_device": devices, "other_by_language": langs}),
                );
            }
        }
    }
    report.insert("verification".into(), Value::Object(results));

    // Splices: one owner test clip then one other-speaker test clip as a single
    // "utterance", scored with 2 s windows against free-speech enrollment.
    let size = MAX_SAMPLES;
    let refs: Vec<Vec<f32>> = embedded
        .iter()
        .filter(|e| e.clip.role == "enroll-free")
        .flat_map(|e| e.windows[&size].iter().map(|(_, v)| v.clone()))
        .collect();
    let owners: Vec<&Embedded> = embedded
        .iter()
        .filter(|e| {
            e.clip.role == "test" && e.clip.group == "owner" && e.samples_16k.len() >= 3 * RATE
        })
        .collect();
    let others: Vec<&Embedded> = embedded
        .iter()
        .filter(|e| {
            e.clip.role == "test" && e.clip.group == "other" && e.samples_16k.len() >= 3 * RATE
        })
        .collect();
    if !refs.is_empty() && !owners.is_empty() && !others.is_empty() {
        let nearest = |v: &[f32]| refs.iter().map(|r| cos(r, v)).fold(f32::MIN, f32::max);
        // Windows are what a splice is labelled by, so use the window-level EER
        // threshold of the same configuration (the utterance curve can rest on few clips).
        let t = report["verification"]["w2000ms/enroll-free/nearest"]["window"]["eer_threshold"]
            .as_f64()
            .unwrap_or(0.5) as f32;
        let mut timer = Timer {
            encode_ms: Vec::new(),
            audio_secs: 0.0,
        };
        let (mut correct, mut total, mut straddle, mut both_seen, mut majority_wrong) =
            (0, 0, 0, 0, 0);
        let mut owner_share = Vec::new();
        for i in 0..splices {
            let a = owners[(i * 7919) % owners.len()];
            let b = others[(i * 104_729) % others.len()];
            let owner_first = i % 2 == 0;
            let (first, second) = if owner_first { (a, b) } else { (b, a) };
            let mut pcm = first.samples_16k.clone();
            let boundary = pcm.len();
            pcm.extend_from_slice(&second.samples_16k);
            let windows = embed_windows(&mut encoder, &pcm, size, &mut timer);
            let (mut saw_owner, mut saw_other, mut owner_windows) = (false, false, 0);
            for (start, v) in &windows {
                let end = start + size;
                if *start < boundary && end > boundary {
                    straddle += 1;
                    continue;
                }
                let truth_owner = (*start < boundary) == owner_first;
                let said_owner = nearest(v) >= t;
                saw_owner |= said_owner;
                saw_other |= !said_owner;
                owner_windows += said_owner as usize;
                correct += (said_owner == truth_owner) as usize;
                total += 1;
            }
            both_seen += (saw_owner && saw_other) as usize;
            let share = owner_windows as f64 / windows.len().max(1) as f64;
            owner_share.push(share);
            let owner_part = if owner_first {
                boundary
            } else {
                pcm.len() - boundary
            };
            let truth_majority_owner = owner_part * 2 > pcm.len();
            majority_wrong += ((share > 0.5) != truth_majority_owner) as usize;
        }
        report.insert("splices".into(), json!({
            "n": splices, "threshold": t,
            "window_accuracy_excluding_straddling": ((correct as f64 / total.max(1) as f64) * 1000.0).round() / 1000.0,
            "windows_straddling_boundary": straddle,
            "change_visible_rate": ((both_seen as f64 / splices as f64) * 1000.0).round() / 1000.0,
            "majority_label_wrong_rate": ((majority_wrong as f64 / splices as f64) * 1000.0).round() / 1000.0,
        }));
    }

    let mut cpu = serde_json::Map::new();
    for (size, timer) in &mut timers {
        let windows = timer.encode_ms.len();
        let total_ms: f64 = timer.encode_ms.iter().sum();
        let hop_secs = (*size / 2) as f64 / RATE as f64;
        cpu.insert(format!("w{}ms", size * 1000 / RATE), json!({
            "windows": windows,
            "encode_ms_p50": pct(&mut timer.encode_ms, 0.5),
            "encode_ms_p95": pct(&mut timer.encode_ms, 0.95),
            "encode_ms_max": pct(&mut timer.encode_ms, 1.0),
            // One window per hop of live audio: encode time / hop time, one core.
            "live_core_fraction_at_half_overlap": ((total_ms / windows.max(1) as f64 / 1000.0 / hop_secs) * 10_000.0).round() / 10_000.0,
            "audio_minutes": (timer.audio_secs / 60.0 * 10.0).round() / 10.0,
        }));
    }
    cpu.insert(
        "process_cpu_seconds".into(),
        json!((cpu_total * 10.0).round() / 10.0),
    );
    cpu.insert(
        "wall_seconds".into(),
        json!((wall_total * 10.0).round() / 10.0),
    );
    report.insert("cpu".into(), Value::Object(cpu));
    println!("{}", serde_json::to_string_pretty(&Value::Object(report))?);
    Ok(())
}
