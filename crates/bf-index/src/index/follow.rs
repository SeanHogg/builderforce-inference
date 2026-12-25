//! An index beside other processes that use the same file.

use super::{Index, Phase};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

impl Index {
    /// The watcher's reaction to changed files. Another process that watches the same tree
    /// may have indexed them first: then the store has the new chunks already, and this
    /// index still has to drop what it holds in memory and to embed them.
    ///
    /// Without a change this writes nothing. A write here is one of another process to
    /// whoever else follows the tree, and would make it drop its vectors in turn.
    pub fn follow(&self, paths: &[PathBuf]) {
        let touched = self.reindex_paths(paths).unwrap_or_else(|e| {
            eprintln!("bf-index: indexing changes of {} failed: {e:#}", self.root.display());
            1
        });
        let foreign = self.changed_by_another();
        if foreign {
            self.take_over();
        }
        if let Some(recipe) = self.recipe.get() {
            // The clean-ups that say so may be far apart: a machine sleeps.
            if let Err(e) = self.store.lock().unwrap().use_recipe(recipe) {
                eprintln!("bf-index: {} cannot say that its vectors are in use: {e:#}", self.root.display());
            }
        }
        let settled = *self.phase.read().unwrap() == Phase::Ready && !self.embed_error.stands();
        if touched > 0 || foreign || !settled {
            self.embed_or_report();
        }
    }

    /// Whether another process has written to the store since this was asked last.
    fn changed_by_another(&self) -> bool {
        let version = self.store.lock().unwrap().data_version();
        match version {
            Ok(v) => self.followed_version.swap(v, Ordering::SeqCst) != v,
            Err(e) => {
                eprintln!("bf-index: {} cannot tell whether its index changed: {e:#}", self.root.display());
                false
            }
        }
    }

    fn take_over(&self) {
        self.forget_contents();
        let last = self.store.lock().unwrap().meta("last_indexed_at");
        if let Some(last) = last.ok().flatten().and_then(|v| v.parse().ok()) {
            self.last_indexed_at.store(last, Ordering::SeqCst);
        }
    }

    /// Drop what is held in memory of the store's contents.
    pub(super) fn forget_contents(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.forget_vectors();
    }
}

#[cfg(test)]
#[path = "follow_tests.rs"]
mod tests;
