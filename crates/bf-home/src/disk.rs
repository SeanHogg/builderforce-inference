//! The room a disk has left, asked before something large is written to it.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The free space of the disk that holds `path`, which need not be there yet: that of the
/// nearest folder above it that is, where its links lead. An error when that disk is not one
/// the system tells of (a network or memory file system): never another disk's figure.
pub fn free_disk_space(path: &Path) -> Result<u64> {
    let folder = folder_of(&std::path::absolute(path)?);
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let holding = disks.list().iter().filter(|disk| is_on(&folder, disk.mount_point()));
    let disk = holding.max_by_key(|disk| disk.mount_point().as_os_str().len());
    Ok(disk.with_context(|| format!("no disk found for {}", folder.display()))?.available_space())
}

/// The nearest folder to `path`, itself or above it, that is there.
fn folder_of(path: &Path) -> PathBuf {
    let there = path.ancestors().find_map(|there| crate::canonicalize(there).ok()).unwrap_or_else(|| path.to_path_buf());
    if there.is_dir() {
        return there;
    }
    there.parent().map(Path::to_path_buf).unwrap_or(there)
}

/// Whether the folder is on the disk mounted at `mount`. By the device, not the path: a disk
/// that is not listed has a listed one above it, and on macOS `/Users` is not on the disk of `/`.
#[cfg(unix)]
fn is_on(folder: &Path, mount: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let device = |path: &Path| std::fs::metadata(path).ok().map(|there| there.dev());
    device(folder).is_some_and(|dev| device(mount) == Some(dev))
}

#[cfg(not(unix))]
fn is_on(folder: &Path, mount: &Path) -> bool {
    folder.starts_with(mount)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_a_path_not_made_yet_is_on_the_disk_of_the_folder_above_it() {
        let dir = tempfile::tempdir().unwrap();
        let there = crate::canonicalize(dir.path()).unwrap();
        std::fs::write(there.join("file"), b"x").unwrap();
        for path in ["", "file", "not/there"] {
            assert_eq!(folder_of(&there.join(path)), there, "{path:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn regression_a_file_system_the_list_leaves_out_is_unknown_never_the_disk_above_it() {
        // regression: a store on a network or memory file system had the free space of `/`.
        assert!(free_disk_space(Path::new("/proc/self")).is_err());
    }
}
