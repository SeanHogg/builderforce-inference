//! Where the service keeps its state. All of it is per-user and outside every repo.

use std::path::{Path, PathBuf};

/// `~/.builderforce/desktop` — indexes, the model cache, the workspace list.
pub fn data_dir() -> PathBuf {
    bf_home::env_or_home("BUILDERFORCE_DESKTOP_HOME", "desktop")
}

/// The discovery file clients read to find the running service: `{port, token, pid, version}`.
/// It lives beside, not inside, the data dir so its location never depends on an override
/// the client process might not share.
pub fn discovery_file() -> PathBuf {
    bf_home::env_or_home("BUILDERFORCE_DESKTOP_DISCOVERY", "desktop.json")
}

pub fn index_db(data_dir: &Path, root: &Path) -> PathBuf {
    let key = blake3::hash(root.to_string_lossy().as_bytes()).to_hex();
    data_dir.join("indexes").join(format!("{}.db", &key[..16]))
}

/// Every file that SQLite may keep for the index of `root`: the index first, then its log.
/// The last two stay only where a process ended without closing the index.
pub fn index_files(data_dir: &Path, root: &Path) -> [PathBuf; 3] {
    ["", "-wal", "-shm"].map(|ending| {
        let mut file = index_db(data_dir, root).into_os_string();
        file.push(ending);
        file.into()
    })
}

pub fn workspaces_file(data_dir: &Path) -> PathBuf {
    data_dir.join("workspaces.json")
}

/// Removed workspaces whose index file is still there.
pub fn leftovers_file(data_dir: &Path) -> PathBuf {
    data_dir.join("removed-workspaces.json")
}

pub fn model_cache(data_dir: &Path) -> PathBuf {
    data_dir.join("models")
}

/// Canonical form of a workspace root, so `C:\repo`, `c:/repo/` and a symlink all key the
/// same index. Windows' `\\?\` verbatim prefix is stripped because clients never send it.
pub fn canonical_root(root: &Path) -> std::io::Result<PathBuf> {
    bf_home::canonicalize(root)
}

/// [`canonical_root`], also of a folder that is gone: the part of the path that is still
/// there is made canonical, and the rest stays as given. Nothing says any more how the rest
/// was spelled on the disk, so its letter case has to be right.
pub fn canonical_root_or_gone(root: &Path) -> PathBuf {
    let there = root.ancestors().find_map(|dir| Some((canonical_root(dir).ok()?, root.strip_prefix(dir).ok()?)));
    let path = there.map_or_else(|| root.to_path_buf(), |(dir, gone)| dir.join(gone));
    // One spelling of the separators, and none at the end.
    path.components().collect()
}
