//! A saved list of workspaces: those that the service resumes, or those whose index is still
//! to be deleted. Every process of the user changes the one file: the service, and commands
//! beside it.

use anyhow::{Context, Result};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub struct SavedList {
    file: PathBuf,
}

impl SavedList {
    pub fn new(file: PathBuf) -> Self {
        Self { file }
    }

    /// The saved workspaces, also those whose folder is not there now. An error when there is
    /// a file that cannot be read as a list.
    pub fn read(&self) -> Result<Vec<PathBuf>> {
        let text = match fs::read_to_string(&self.file) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            text => text.with_context(|| self.unreadable())?,
        };
        serde_json::from_str(&text).with_context(|| self.unreadable())
    }

    fn unreadable(&self) -> String {
        format!("the list of workspaces {} cannot be read; repair or delete it", self.file.display())
    }

    /// Returns whether it was not on the list before.
    pub fn add(&self, root: &Path) -> Result<bool> {
        self.change(|roots| {
            let new = !roots.iter().any(|r| r == root);
            if new {
                roots.push(root.to_path_buf());
            }
            new
        })
    }

    /// Returns whether it was on the list.
    pub fn remove(&self, root: &Path) -> Result<bool> {
        self.change(|roots| {
            let before = roots.len();
            roots.retain(|r| r != root);
            roots.len() < before
        })
    }

    /// Do `work` if `root` is not on the list, and let no process put it there meanwhile.
    /// `None` when it is on the list.
    pub fn unless_listed<T>(&self, root: &Path, work: impl FnOnce() -> Result<T>) -> Result<Option<T>> {
        let _lock = self.lock()?;
        if self.read()?.iter().any(|r| r == root) {
            return Ok(None);
        }
        work().map(Some)
    }

    /// Keep the other processes, and other threads, from changing the list until the file
    /// that this returns is closed.
    fn lock(&self) -> Result<File> {
        if let Some(dir) = self.file.parent() {
            fs::create_dir_all(dir)?;
        }
        // A file of its own, since the list is replaced.
        let lock = File::options().create(true).truncate(false).write(true).open(self.file.with_extension("lock"))?;
        lock.lock().context("lock the list of workspaces")?;
        Ok(lock)
    }

    /// Read the list, let `change` change it, and save it if that returns true, which is what
    /// this returns. No other process changes it meanwhile, and one that reads it finds the
    /// list from before or after.
    fn change(&self, change: impl FnOnce(&mut Vec<PathBuf>) -> bool) -> Result<bool> {
        let _lock = self.lock()?;
        let mut roots = self.read()?;
        if !change(&mut roots) {
            return Ok(false);
        }
        let part = self.file.with_extension("part");
        fs::write(&part, serde_json::to_string_pretty(&roots)?)?;
        fs::rename(&part, &self.file).with_context(|| format!("replace {}", self.file.display()))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_processes_that_add_at_once_lose_nothing() {
        // regression: each wrote the list that it knew.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data/workspaces.json");
        std::thread::scope(|s| {
            for process in 0..8 {
                let list = SavedList::new(file.clone());
                s.spawn(move || (0..10).for_each(|i| assert!(list.add(Path::new(&format!("{process}/{i}"))).unwrap())));
            }
        });
        let list = SavedList::new(file);
        assert_eq!(list.read().unwrap().len(), 80);
        assert!(!list.add(Path::new("3/7")).unwrap());
        assert!(list.remove(Path::new("3/7")).unwrap() && !list.remove(Path::new("3/7")).unwrap());
        assert_eq!(list.read().unwrap().len(), 79);
    }

    #[test]
    fn regression_a_list_that_cannot_be_read_is_left_as_it_is() {
        // regression: it counted as an empty one, and was written over.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("workspaces.json");
        fs::write(&file, "[\"/a\", ").unwrap();
        let list = SavedList::new(file.clone());
        for error in [list.read().err(), list.add(Path::new("/b")).err(), list.remove(Path::new("/a")).err()] {
            assert!(error.unwrap().to_string().contains("repair or delete it"));
        }
        assert_eq!(fs::read_to_string(&file).unwrap(), "[\"/a\", ");
    }
}
