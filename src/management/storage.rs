//! Owner-only credential files. Refuse unsupported permission enforcement.
use anyhow::{Result, ensure};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

pub(crate) fn private_dir(path: &Path) -> Result<()> {
    #[cfg(not(unix))]
    anyhow::bail!("management credential storage needs a platform ACL adapter");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        if !path.exists() {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        let meta = fs::symlink_metadata(path)?;
        ensure!(
            meta.is_dir()
                && !meta.file_type().is_symlink()
                && meta.uid() == unsafe { libc::geteuid() }
                && meta.permissions().mode() & 0o077 == 0,
            "management directory must be owner-only and not a symlink"
        );
        Ok(())
    }
}

pub(crate) fn check_private_file(path: &Path) -> Result<()> {
    #[cfg(not(unix))]
    anyhow::bail!("management credential storage needs a platform ACL adapter");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let meta = fs::symlink_metadata(path)?;
        ensure!(
            meta.is_file()
                && !meta.file_type().is_symlink()
                && meta.nlink() == 1
                && meta.uid() == unsafe { libc::geteuid() }
                && meta.permissions().mode() & 0o077 == 0,
            "management credential file must be owner-only, regular and not linked"
        );
        Ok(())
    }
}

pub(crate) fn create_private_file(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        private_dir(parent)?;
    }
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    #[cfg(not(unix))]
    anyhow::bail!("management credential storage needs a platform ACL adapter");
    let mut file = options.open(path)?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}

pub(crate) fn service_lock(dir: &Path) -> Result<std::fs::File> {
    private_dir(dir)?;
    let path = dir.join("listener.lock");
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let file = options.open(&path)?;
    check_private_file(&path)?;
    fs2::FileExt::try_lock_exclusive(&file)?;
    Ok(file)
}

pub(crate) fn read_private_file(path: &Path, max: u64) -> Result<Vec<u8>> {
    check_private_file(path)?;
    ensure!(
        fs::metadata(path)?.len() <= max,
        "management credential file too large"
    );
    Ok(fs::read(path)?)
}
