//! Narrow atomic configuration edits shared by CLI and native clients.
use anyhow::{Context, Result, ensure};
use std::{fs, io::Write, path::Path};

pub fn persist_edit(path: &Path, edit: impl FnOnce(&str) -> Result<String>) -> Result<()> {
    // Preserve intentional dotfile symlinks and reject intervening edits.
    let resolved = if path.exists() {
        path.canonicalize()?
    } else {
        path.to_path_buf()
    };
    let original = read(&resolved)?;
    let updated = edit(&original)?;
    let parent = resolved.parent().context("Config path has no parent")?;
    fs::create_dir_all(parent)?;
    let mut staged = tempfile::NamedTempFile::new_in(parent)?;
    if let Ok(metadata) = fs::metadata(&resolved) {
        staged.as_file().set_permissions(metadata.permissions())?;
    }
    staged.write_all(updated.as_bytes())?;
    staged.as_file().sync_all()?;
    ensure!(
        read(&resolved)? == original,
        "config.toml changed during this edit; retry"
    );
    staged
        .persist(&resolved)
        .context("Cannot replace config.toml")?;
    Ok(())
}
fn read(path: &Path) -> Result<String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concurrent_edit_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "# before\n").unwrap();
        assert!(
            persist_edit(&path, |_| {
                fs::write(&path, "# someone else\n")?;
                Ok("# ours\n".into())
            })
            .is_err()
        );
        assert_eq!(fs::read_to_string(path).unwrap(), "# someone else\n");
    }
}
