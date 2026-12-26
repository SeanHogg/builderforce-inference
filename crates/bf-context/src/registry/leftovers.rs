//! Index files of removed workspaces that could not be deleted yet. Their list is saved, so
//! that a later start of the service deletes what this one had to leave. Files that are not
//! on it are not touched: they may be another build's.

use crate::saved_list::{SavedList, Texts};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// The size of each file and when it was written.
type Stamp = Vec<Option<(u64, SystemTime)>>;

const REMOVED: Texts = Texts {
    name: "list of removed workspaces",
    replaced: "index files that earlier removals had to leave are deleted only when their workspace is removed again",
};

pub(super) struct Leftovers {
    list: SavedList,
    /// What each of them looked like in the last round.
    seen: Mutex<HashMap<PathBuf, Stamp>>,
}

impl Leftovers {
    pub(super) fn new(file: PathBuf) -> Self {
        Self { list: SavedList::with_texts(file, REMOVED), seen: Mutex::default() }
    }

    pub(super) fn roots(&self) -> Vec<PathBuf> {
        self.list.read().unwrap_or_else(|e| {
            eprintln!("bf-context: what earlier removals left is not deleted: {e:#}");
            Vec::new()
        })
    }

    pub(super) fn add(&self, root: &Path) {
        if let Err(e) = self.list.add(root) {
            eprintln!("bf-context: if the index of {} cannot be deleted now, no later start does it: {e:#}", root.display());
        }
    }

    pub(super) fn forget(&self, root: &Path) {
        self.seen.lock().unwrap().remove(root);
        if let Err(e) = self.list.remove(root) {
            eprintln!("bf-context: {} stays on the list of indexes to delete: {e:#}", root.display());
        }
    }

    /// Whether `files`, those of `root`'s index, are as they were at the last call.
    pub(super) fn unchanged(&self, root: &Path, files: &[PathBuf]) -> bool {
        let look = |file: &PathBuf| file.metadata().and_then(|m| Ok((m.len(), m.modified()?))).ok();
        let stamp: Stamp = files.iter().map(look).collect();
        self.seen.lock().unwrap().insert(root.to_path_buf(), stamp.clone()) == Some(stamp)
    }
}
