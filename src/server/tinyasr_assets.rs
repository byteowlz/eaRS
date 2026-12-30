//! Shared, revision-pinned TinyASR catalog. Explicit directories are offline.
use anyhow::{Context, Result, bail, ensure};
use flate2::read::GzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

#[derive(Deserialize)]
struct Catalog {
    revision: String,
    languages: Vec<Language>,
    auto: Vec<String>,
    packs: Vec<Pack>,
}

#[derive(Deserialize)]
struct Language {
    code: String,
    pack: String,
    detector: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Pack {
    name: String,
    bytes: usize,
    sha256: String,
    raw_bytes: usize,
    raw_sha256: Option<String>,
}

static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../packages/browser/scripts/tinyasr-catalog.json"
    ))
    .expect("checked TinyASR catalog")
});

pub fn languages() -> impl Iterator<Item = &'static str> {
    CATALOG.languages.iter().map(|l| l.code.as_str())
}

pub fn auto_languages() -> &'static [String] {
    &CATALOG.auto
}

pub fn detector_for(code: &str) -> Option<&'static str> {
    CATALOG
        .languages
        .iter()
        .find(|l| l.code == code)
        .map(|l| l.detector.as_str())
}

pub fn pack_for(code: &str) -> Option<&'static str> {
    CATALOG
        .languages
        .iter()
        .find(|l| l.code == code)
        .map(|l| l.pack.as_str())
}

#[derive(Clone, Copy)]
struct Pin {
    size: usize,
    hash: &'static str,
}

impl Pin {
    fn check(&self, bytes: &[u8], name: &str) -> Result<()> {
        ensure!(
            bytes.len() == self.size,
            "unexpected size for TinyASR {name}"
        );
        ensure!(
            format!("{:x}", Sha256::digest(bytes)) == self.hash,
            "wrong SHA-256 for TinyASR {name}"
        );
        Ok(())
    }
}

struct Asset {
    compressed: Pin,
    raw_size: usize,
    raw_hash: Option<&'static str>,
}

fn asset(file: &str) -> Result<Asset> {
    Ok(match file {
        "silero_vad.onnx" => Asset {
            compressed: Pin {
                size: 1936861,
                hash: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
            },
            raw_size: 2204103,
            raw_hash: Some("f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
        },
        "tinylid.bin" => Asset {
            compressed: Pin {
                size: 3877996,
                hash: "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876",
            },
            raw_size: 4443098,
            raw_hash: Some("fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc"),
        },
        _ => {
            let name = file.strip_suffix(".tzf").context("unknown TinyASR asset")?;
            let p = CATALOG
                .packs
                .iter()
                .find(|p| p.name == name)
                .context("unknown TinyASR pack")?;
            Asset {
                compressed: Pin {
                    size: p.bytes,
                    hash: &p.sha256,
                },
                raw_size: p.raw_bytes,
                raw_hash: p.raw_sha256.as_deref(),
            }
        }
    })
}

fn bounded(reader: impl Read, limit: usize) -> Result<Vec<u8>> {
    let mut buffer = Vec::with_capacity(limit);
    reader.take(limit as u64 + 1).read_to_end(&mut buffer)?;
    ensure!(
        buffer.len() <= limit,
        "TinyASR file exceeds its pinned size"
    );
    Ok(buffer)
}

fn unpack(name: &str, bytes: &[u8], pin: &Asset) -> Result<Vec<u8>> {
    pin.compressed.check(bytes, name)?;
    let raw = bounded(GzDecoder::new(bytes), pin.raw_size)?;
    ensure!(
        raw.len() == pin.raw_size,
        "unexpected unpacked size for TinyASR {name}"
    );
    if let Some(hash) = pin.raw_hash {
        Pin {
            size: pin.raw_size,
            hash,
        }
        .check(&raw, name)?;
    }
    Ok(raw)
}

fn local(dir: &Path, file: &str, pin: &Asset) -> Result<Option<Vec<u8>>> {
    let compressed = dir.join(format!("{file}.gz"));
    if compressed.try_exists()? {
        let data = bounded(std::fs::File::open(&compressed)?, pin.compressed.size)?;
        return unpack(file, &data, pin).map(Some);
    }
    let raw = dir.join(file);
    if raw.try_exists()? {
        let hash = pin
            .raw_hash
            .context("this TinyASR pack requires the original .tzf.gz archive")?;
        // The browser bundle uses the separately pinned Silero 6.2.0 wheel.
        let browser = file == "silero_vad.onnx" && raw.metadata()?.len() == 2327524;
        let expected = if browser {
            Pin {
                size: 2327524,
                hash: "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
            }
        } else {
            Pin {
                size: pin.raw_size,
                hash,
            }
        };
        let data = bounded(std::fs::File::open(raw)?, expected.size)?;
        expected.check(&data, file)?;
        return Ok(Some(data));
    }
    Ok(None)
}

fn shared_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| dirs::home_dir().map(|p| p.join(".local/share")))
        .map(|p| p.join("ears/tinyasr-v1"))
}

pub(super) fn read(dir: Option<&Path>, file: &str) -> Result<Vec<u8>> {
    let pin = asset(file)?;
    if let Some(path) = dir {
        return local(path, file, &pin)?
            .with_context(|| format!("missing TinyASR {file} or {file}.gz in {}", path.display()));
    }
    if let Some(path) = shared_dir()
        && let Some(data) = local(&path, file, &pin)?
    {
        return Ok(data);
    }
    let cache = dirs::cache_dir()
        .context("missing user cache directory")?
        .join("ears/tinyasr")
        .join(&CATALOG.revision);
    if let Some(data) = local(&cache, file, &pin)? {
        return Ok(data);
    }
    let url = format!(
        "https://huggingface.co/TelegramMessenger/TinyASR/resolve/{}/models/{file}.gz",
        CATALOG.revision
    );
    eprintln!(
        "[tinyasr] downloading {file}.gz ({} bytes)",
        pin.compressed.size
    );
    let response = ureq::get(&url)
        .timeout(Duration::from_secs(180))
        .call()
        .map_err(|err| anyhow::anyhow!("could not download TinyASR {file}: {err}"))?;
    let data = bounded(response.into_reader(), pin.compressed.size)?;
    let raw = unpack(file, &data, &pin)?;
    std::fs::create_dir_all(&cache)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&cache)?;
    tmp.write_all(&data)?;
    tmp.persist(cache.join(format!("{file}.gz")))?;
    Ok(raw)
}

/// Pre-fetch exactly the recognizers and detector requested by the caller.
pub fn pull(codes: &[String]) -> Result<()> {
    use std::collections::BTreeSet;
    ensure!(!codes.is_empty(), "choose at least one TinyASR language");
    let mut packs = BTreeSet::new();
    for code in codes {
        let Some(name) = pack_for(code) else {
            bail!("unknown TinyASR code {code:?}")
        };
        packs.insert(name);
    }
    read(None, "silero_vad.onnx")?;
    if codes.len() > 1 {
        read(None, "tinylid.bin")?;
    }
    for name in packs {
        read(None, &format!("{name}.tzf"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_has_verified_packs_for_all_choices() {
        assert_eq!(languages().count(), 94);
        assert_eq!(auto_languages().len(), 74);
        assert_eq!(pack_for("en"), Some("en-ru-uk"));
        assert_eq!(pack_for("de"), Some("fr-de"));
        for code in languages() {
            let pack = pack_for(code).unwrap();
            let pin = asset(&format!("{pack}.tzf")).unwrap();
            assert!(pin.compressed.hash.len() == 64 && pin.raw_size > 0);
        }
        for code in auto_languages() {
            assert!(pack_for(code).is_some());
        }
        assert!(asset("../fr-de.tzf").is_err());
    }
    #[test]
    fn explicit_directory_is_strictly_offline_and_bounded() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            read(Some(dir.path()), "tinylid.bin")
                .unwrap_err()
                .to_string()
                .contains("missing TinyASR")
        );
        std::fs::write(dir.path().join("fr-de.tzf.gz"), b"bad").unwrap();
        assert!(
            read(Some(dir.path()), "fr-de.tzf")
                .unwrap_err()
                .to_string()
                .contains("unexpected size")
        );
        assert!(bounded(&b"abc"[..], 2).is_err());
        assert!(
            Pin {
                size: 3,
                hash: "not-the-pin"
            }
            .check(b"abc", "test")
            .is_err()
        );
    }
}
