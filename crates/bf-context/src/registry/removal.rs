//! Taking a workspace off the list, and its index file with it.

use super::{Entry, Registry};
use crate::{client, paths};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a removal waits until nobody uses the index any more: the watcher ends, a scan
/// or a clean-up stops, and a batch of embeddings may be running.
const CLOSE_WAIT: Duration = Duration::from_secs(10);
const CLOSE_POLL: Duration = Duration::from_millis(20);
// A client that gave up earlier would take the service for gone.
const _: () = assert!(client::ANSWER_WAIT.as_secs() >= 2 * CLOSE_WAIT.as_secs());

/// How one try to delete an index file went.
enum Deletion {
    /// Whether there was a file.
    Done(bool),
    /// This process still uses the index.
    InUse,
    /// The workspace is on the list again, here or in another process, with this file.
    OpenedAgain,
}

impl Registry {
    /// Stop indexing `root` and delete its index file. Returns whether there was either.
    ///
    /// An error when the file is still in use after a while, by this process or, on Windows,
    /// by another one: the workspace is off the list, and the file is deleted in a regular
    /// round of the service, also after a restart, or by the next call. Also an error, at
    /// once, when the workspace was added again meanwhile: it is on the list then, and keeps
    /// its index.
    pub fn remove(&self, root: &Path) -> Result<bool> {
        self.remove_within(root, CLOSE_WAIT)
    }

    fn remove_within(&self, root: &Path, wait: Duration) -> Result<bool> {
        let root = paths::canonical_root_or_gone(root);
        let (root, entry, saved) = {
            let mut workspaces = self.workspaces.lock().unwrap();
            let root = self.as_indexed(root, &workspaces);
            let entry = workspaces.remove(&root);
            self.open.store(workspaces.len(), Ordering::SeqCst);
            self.unlisted.lock().unwrap().retain(|r| *r != root);
            if let Some(entry) = &entry {
                entry.index.close();
                // Before anyone else can find the workspace gone and its index not in use.
                self.closing.lock().unwrap().push((root.clone(), Arc::downgrade(&entry.index)));
            }
            // Before it is off the list: if this process ends here, the next one goes on.
            if paths::index_db(&self.data_dir, &root).exists() {
                self.leftovers.add(&root);
            }
            let saved = self.saved.remove(&root);
            (root, entry, saved)
        };
        let open = entry.is_some();
        drop(entry);
        let saved = saved.with_context(|| format!("{} stays on the saved list, and comes back with the next start", root.display()))?;
        let listed = open || saved;
        let until = Instant::now() + wait;
        loop {
            let why = match self.delete_index(&root) {
                Ok(Deletion::Done(deleted)) => return Ok(listed || deleted),
                Ok(Deletion::OpenedAgain) => bail!("{} was added again meanwhile, and keeps its index", root.display()),
                Ok(Deletion::InUse) => anyhow!("it is still being read or embedded"),
                Err(e) => e,
            };
            if Instant::now() >= until {
                return Err(why.context(format!("the index of {} is not deleted yet; remove it again later", root.display())));
            }
            std::thread::sleep(CLOSE_POLL);
        }
    }

    /// `root` in the spelling that named its index file. On Windows `e:\code` and `E:\code` are
    /// equal paths, and yet the files of two names.
    fn as_indexed(&self, root: PathBuf, workspaces: &BTreeMap<PathBuf, Entry>) -> PathBuf {
        // A list that cannot be read is reported when the workspace is taken off it.
        let saved = self.saved.look().unwrap_or_default();
        let mut known = workspaces.keys().cloned().chain(saved).chain(self.leftovers.roots());
        known.find(|known| *known == root).unwrap_or(root)
    }

    /// Delete the files that removals had to leave, also those of earlier processes, if nobody
    /// uses them any more. One that changed since the last call is somebody's, and waits.
    pub(super) fn delete_closed(&self) {
        let mut left = self.leftovers.roots();
        left.extend(self.closing.lock().unwrap().iter().map(|(root, _)| root.clone()));
        left.sort();
        left.dedup();
        for root in left {
            // Without the last file: it changes when the index is only read.
            if !self.leftovers.unchanged(&root, &paths::index_files(&self.data_dir, &root)[..2]) {
                continue;
            }
            if let Err(e) = self.delete_index(&root) {
                eprintln!("bf-context: the index of {}, which was removed, is still there: {e:#}", root.display());
            }
        }
    }

    fn delete_index(&self, root: &Path) -> Result<Deletion> {
        // Held to the end: nobody opens the file while it goes.
        let workspaces = self.workspaces.lock().unwrap();
        let mut closing = self.closing.lock().unwrap();
        if workspaces.contains_key(root) {
            // The file is the open index's now. One in use is kept in mind for its next removal.
            closing.retain(|(of, index)| of != root || index.strong_count() > 0);
            self.leftovers.forget(root);
            return Ok(Deletion::OpenedAgain);
        }
        if closing.iter().any(|(of, index)| of == root && index.strong_count() > 0) {
            return Ok(Deletion::InUse);
        }
        let deleted = self.saved.unless_listed(root, || delete(&paths::index_files(&self.data_dir, root)))?;
        closing.retain(|(of, _)| of != root);
        self.leftovers.forget(root);
        Ok(deleted.map_or(Deletion::OpenedAgain, Deletion::Done))
    }
}

/// Returns whether there was any of them.
fn delete(files: &[PathBuf]) -> Result<bool> {
    let mut deleted = false;
    for file in files {
        match std::fs::remove_file(file) {
            Ok(()) => deleted = true,
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("delete {}", file.display())),
        }
    }
    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{slow_index, write};
    use super::*;

    /// A registry with one workspace: its folder, its index file.
    fn one_workspace() -> (tempfile::TempDir, Arc<Registry>, PathBuf, PathBuf) {
        let (dir, registry, root, db) = no_workspace();
        write(&root, "alpha");
        registry.ensure(&root).unwrap();
        (dir, registry, root, db)
    }

    /// The same without the workspace: an empty folder, and where its index would be.
    fn no_workspace() -> (tempfile::TempDir, Arc<Registry>, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("code")).unwrap();
        let root = paths::canonical_root(&dir.path().join("code")).unwrap();
        let registry = Registry::new(dir.path().join("data"));
        let db = paths::index_db(&dir.path().join("data"), &root);
        (dir, registry, root, db)
    }

    const SHORT: Duration = Duration::from_millis(100);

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
        let error = format!("{:#}", registry.remove_within(&root, SHORT).unwrap_err());
        assert!(error.contains("remove it again later") && error.contains("still being read"), "{error}");
        assert!(db.exists() && registry.statuses().is_empty());
        drop(used);
        assert!(registry.remove(&root).unwrap());
        assert!(!db.exists());
    }

    #[test]
    fn regression_a_removal_shows_no_moment_without_the_workspace_and_without_its_index_in_use() {
        // regression: a second removal at that moment deleted the file under the open index.
        let (_dir, registry, root, db) = one_workspace();
        // The removal can get as far as its note that the index is in use, and no further.
        let note = registry.closing.lock().unwrap();
        assert!(!gap_until_dropped(note, &registry, &root) && !db.exists());
    }

    #[test]
    fn regression_the_saved_list_changes_before_anyone_finds_the_workspace_gone() {
        // regression: whoever added the workspace again at that moment had it taken off the list.
        let (dir, registry, root, db) = one_workspace();
        let list = std::fs::File::options().write(true).open(dir.path().join("data/workspaces.lock")).unwrap();
        list.lock().unwrap();
        assert!(!gap_until_dropped(list, &registry, &root) && !db.exists());
    }

    /// Remove `root` while `held` stops the removal half-way, and then let it end. Whether the
    /// workspace was seen to be gone before that.
    fn gap_until_dropped(held: impl Sized, registry: &Registry, root: &Path) -> bool {
        std::thread::scope(|s| {
            let removal = s.spawn(|| registry.remove(root));
            let until = Instant::now() + Duration::from_millis(500);
            let mut gap = false;
            while !gap && Instant::now() < until {
                gap = registry.workspaces.try_lock().is_ok_and(|open| !open.contains_key(root));
                std::thread::sleep(Duration::from_millis(1));
            }
            drop(held);
            assert!(removal.join().unwrap().unwrap());
            gap
        })
    }

    #[test]
    fn a_removal_that_cannot_change_the_saved_list_says_so() {
        let (dir, registry, root, _db) = one_workspace();
        let list = dir.path().join("data/workspaces.json");
        std::fs::write(&list, "no list").unwrap();
        let error = registry.remove(&root).unwrap_err().to_string();
        assert!(error.contains("comes back with the next start"), "{error}");
        assert_eq!(std::fs::read_to_string(&list).unwrap(), "no list");
    }

    #[test]
    fn regression_a_round_deletes_what_a_removal_had_to_leave() {
        let (_dir, registry, root, db) = one_workspace();
        let used = registry.ensure(&root).unwrap();
        registry.remove_within(&root, SHORT).unwrap_err();
        registry.delete_closed();
        assert!(db.exists(), "it is in use");
        drop(used);
        // The threads that opened it may take a moment longer.
        let until = Instant::now() + CLOSE_WAIT;
        while db.exists() && Instant::now() < until {
            registry.delete_closed();
            std::thread::sleep(CLOSE_POLL);
        }
        assert!(!db.exists() && registry.closing.lock().unwrap().is_empty());
    }

    /// Rounds of `registry` until none has anything left to do, or for [`CLOSE_WAIT`].
    fn rounds(registry: &Registry) {
        let until = Instant::now() + CLOSE_WAIT;
        let left = || !registry.leftovers.roots().is_empty() || !registry.closing.lock().unwrap().is_empty();
        while left() && Instant::now() < until {
            registry.delete_closed();
            std::thread::sleep(CLOSE_POLL);
        }
    }

    /// Remove the workspace while its index is in use, which leaves the file.
    fn left_behind(registry: &Arc<Registry>, root: &Path) {
        let used = registry.ensure(root).unwrap();
        registry.remove_within(root, SHORT).unwrap_err();
        drop(used);
    }

    #[test]
    fn regression_what_a_removal_had_to_leave_is_deleted_after_a_restart() {
        // regression: only the process that had left it knew of it.
        let (dir, registry, root, db) = one_workspace();
        left_behind(&registry, &root);
        drop(registry);
        assert!(db.exists());
        let other_build = db.with_file_name("0123456789abcdef.db");
        std::fs::write(&other_build, "of a workspace that this build does not know").unwrap();
        rounds(&Registry::new(dir.path().join("data")));
        assert!(!db.exists() && other_build.exists());
    }

    #[test]
    fn regression_a_round_keeps_an_index_that_another_process_has_added_again() {
        // regression: the file was deleted, and the other process went on with none.
        let (dir, registry, root, db) = one_workspace();
        left_behind(&registry, &root);
        let other = Registry::new(dir.path().join("data"));
        other.ensure(&root).unwrap();
        rounds(&registry);
        assert!(registry.leftovers.roots().is_empty() && registry.closing.lock().unwrap().is_empty());
        assert!(db.exists() && other.saved.read().unwrap() == [root]);
    }

    #[test]
    fn regression_a_round_leaves_a_file_that_somebody_writes_to() {
        // regression: it deleted an index that had been built again under the same name.
        let (_dir, registry, root, db) = no_workspace();
        let build = |name: &str| {
            // Longer than the clock of the slowest file system stands still.
            std::thread::sleep(Duration::from_millis(50));
            write(&root, name);
            bf_index::Index::open(&root, &db, None).unwrap().scan().unwrap();
        };
        build("alpha");
        registry.leftovers.add(&root);
        for name in ["beta", "gamma"] {
            registry.delete_closed();
            assert!(db.exists(), "before {name}");
            build(name);
        }
        registry.delete_closed();
        assert!(db.exists(), "it has just changed");
        registry.delete_closed();
        assert!(!db.exists() && registry.leftovers.roots().is_empty());
    }

    #[test]
    fn regression_the_index_of_a_deleted_folder_is_found_by_another_spelling_of_the_path() {
        // regression: the path was taken as typed, and the index stayed without a word.
        let (dir, registry, root, db) = one_workspace();
        drop(registry);
        #[cfg(unix)]
        let spelled = {
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(root.parent().unwrap(), &link).unwrap();
            link.join("code/")
        };
        #[cfg(not(unix))]
        let spelled = PathBuf::from(root.parent().unwrap().to_string_lossy().to_uppercase()).join("code/");
        std::fs::remove_dir_all(&root).unwrap();
        let registry = Registry::new(dir.path().join("data"));
        assert!(registry.remove(&spelled).unwrap());
        assert!(!db.exists() && registry.saved.read().unwrap().is_empty());
        assert!(!registry.remove(&spelled).unwrap(), "there is nothing left");
    }

    #[test]
    fn a_workspace_that_cannot_be_opened_is_not_put_on_the_list() {
        let (_dir, registry, root, db) = no_workspace();
        std::fs::create_dir_all(&db).unwrap();
        assert!(registry.ensure(&root).is_err());
        assert!(registry.saved.read().unwrap().is_empty());
    }

    #[test]
    fn a_removal_during_an_embedding_ends_it_after_the_batch() {
        let (_dir, registry, root, db) = no_workspace();
        let (index, seen, has_started, go) = slow_index(&root, &db, 70);
        let index = Arc::new(index);
        registry.workspaces.lock().unwrap().insert(root.clone(), Entry { index: index.clone(), _watch: None });
        let embedding = std::thread::spawn(move || index.embed_or_report());
        has_started.recv().unwrap();
        let early = registry.remove_within(&root, SHORT);
        go.send(()).unwrap();
        let removed = registry.remove(&root);
        embedding.join().unwrap();
        assert!(early.is_err() && removed.unwrap());
        assert!(!db.exists());
        assert_eq!(seen.lock().unwrap().len(), 64, "one batch of the 70 texts");
    }

    #[test]
    fn a_removal_during_the_first_scan_ends_it() {
        let (_dir, registry, root, db) = no_workspace();
        (0..500).for_each(|i| write(&root, &format!("name{i}")));
        registry.ensure(&root).unwrap();
        assert!(registry.remove(&root).unwrap());
        assert!(!db.exists());
    }

    #[test]
    fn regression_a_workspace_added_again_during_its_removal_stays_and_the_removal_ends() {
        // regression: the removal went on waiting, and then said that the workspace was gone.
        let (_dir, registry, root, db) = one_workspace();
        let used = registry.ensure(&root).unwrap();
        let start = Instant::now();
        let error = std::thread::scope(|s| {
            let removal = s.spawn(|| registry.remove_within(&root, Duration::from_secs(60)));
            while !registry.statuses().is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
            registry.ensure(&root).unwrap();
            removal.join().unwrap().unwrap_err().to_string()
        });
        assert!(error.contains("added again") && start.elapsed() < Duration::from_secs(30), "{error}");
        assert!(db.exists() && registry.statuses().len() == 1);
        drop(used);
        assert!(registry.remove(&root).unwrap() && !db.exists());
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
