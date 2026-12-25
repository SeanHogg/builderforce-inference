//! Taking a workspace off the list, and its index file with it.

use super::Registry;
use crate::paths;
use anyhow::{ensure, Context, Result};
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a removal waits until nobody uses the index any more: the watcher ends, and a
/// scan or a batch of embeddings may be running. A client waits 30 seconds for the answer.
const CLOSE_WAIT: Duration = Duration::from_secs(10);
const CLOSE_POLL: Duration = Duration::from_millis(20);

impl Registry {
    /// Stop indexing `root` and delete its index file. Returns whether there was either.
    ///
    /// An error when the file is still in use after a while, by this process or, on Windows,
    /// by another one. The workspace is off the list then, and a later call deletes the file.
    pub fn remove(&self, root: &Path) -> Result<bool> {
        self.remove_within(root, CLOSE_WAIT)
    }

    fn remove_within(&self, root: &Path, wait: Duration) -> Result<bool> {
        let root = paths::canonical_root(root).unwrap_or_else(|_| root.to_path_buf());
        let entry = self.workspaces.lock().unwrap().remove(&root);
        let listed = entry.is_some();
        if let Some(entry) = entry {
            entry.index.close();
            self.closing.lock().unwrap().push((root.clone(), Arc::downgrade(&entry.index)));
            drop(entry);
            self.persist();
        }
        let until = Instant::now() + wait;
        loop {
            match self.delete_index(&root) {
                Ok(deleted) => return Ok(listed || deleted),
                Err(_) if Instant::now() < until => std::thread::sleep(CLOSE_POLL),
                Err(e) => return Err(e.context(format!("the index of {} was not deleted; remove it again later", root.display()))),
            }
        }
    }

    fn delete_index(&self, root: &Path) -> Result<bool> {
        // Held to the end: nobody opens the file while it goes.
        let workspaces = self.workspaces.lock().unwrap();
        ensure!(!workspaces.contains_key(root), "the workspace was opened again");
        {
            let mut closing = self.closing.lock().unwrap();
            closing.retain(|(_, index)| index.strong_count() > 0);
            ensure!(closing.iter().all(|(of, _)| of != root), "it is still being read or embedded");
        }
        let db = paths::index_db(&self.data_dir, root);
        let mut deleted = false;
        // SQLite's own two files stay only where a process ended without closing the index.
        for ending in ["", "-wal", "-shm"] {
            let mut file = db.clone().into_os_string();
            file.push(ending);
            match std::fs::remove_file(&file) {
                Ok(()) => deleted = true,
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("delete {}", Path::new(&file).display())),
            }
        }
        Ok(deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A registry with one workspace: its folder, its index file.
    fn one_workspace() -> (tempfile::TempDir, Arc<Registry>, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("code");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("a.ts"), "export function alpha() {}\n").unwrap();
        let registry = Registry::new(dir.path().join("data"));
        registry.ensure(&root).unwrap();
        let db = paths::index_db(&dir.path().join("data"), &paths::canonical_root(&root).unwrap());
        (dir, registry, root, db)
    }

    #[test]
    fn regression_a_removed_workspace_leaves_no_index_file() {
        // regression: the watcher or the first scan still had the file open, Windows did not
        // let it be deleted, and nobody was told.
        let (_dir, registry, root, db) = one_workspace();
        assert!(db.exists());
        assert!(registry.remove(&root).unwrap());
        assert!(!db.exists());
        assert!(!registry.remove(&root).unwrap(), "there is nothing left");
    }

    #[test]
    fn regression_an_index_in_use_is_reported_and_deleted_later() {
        let (_dir, registry, root, db) = one_workspace();
        let used = registry.ensure(&root).unwrap();
        let error = format!("{:#}", registry.remove_within(&root, Duration::from_millis(100)).unwrap_err());
        assert!(error.contains("remove it again later") && error.contains("still being read"), "{error}");
        assert!(db.exists() && registry.statuses().is_empty());
        drop(used);
        assert!(registry.remove(&root).unwrap());
        assert!(!db.exists());
    }

    /// Windows lets nobody delete a file that another process has open.
    #[cfg(windows)]
    #[test]
    fn regression_a_file_that_another_process_has_open_is_reported() {
        let (_dir, registry, root, db) = one_workspace();
        let other = bf_index::Index::open(&root, &db, None).unwrap();
        let error = format!("{:#}", registry.remove_within(&root, Duration::from_secs(5)).unwrap_err());
        assert!(error.contains("delete "), "{error}");
        drop(other);
        assert!(registry.remove(&root).unwrap());
        assert!(!db.exists());
    }
}
