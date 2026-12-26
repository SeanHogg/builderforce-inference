//! A saved list of workspaces: those that the service resumes, or those whose index is still
//! to be deleted. Every process of the user changes the one file: the service, and commands
//! beside it.

use anyhow::{bail, Context, Result};
use std::fs::{self, File, TryLockError};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How long a change waits for another process that changes the list. That takes
/// milliseconds, so one that takes longer hangs.
const LOCK_WAIT: Duration = Duration::from_secs(5);
const LOCK_POLL: Duration = Duration::from_millis(5);
/// How long a list that is none may be one that is being written: an old release writes into
/// the file itself.
const HALF_WRITTEN: Duration = Duration::from_millis(100);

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
        let text = match fs::read(&self.file) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            text => text.with_context(|| format!("the list of workspaces {} cannot be read", self.file.display()))?,
        };
        serde_json::from_slice(&text).with_context(|| {
            let file = self.file.display();
            format!("the list of workspaces {file} is damaged; repair it, or the next workspace that is added starts a new one")
        })
    }

    /// Returns whether it was not on the list before.
    pub fn add(&self, root: &Path) -> Result<bool> {
        self.add_to(Vec::new(), root)
    }

    /// The same. A damaged list is kept under another name, and a new one starts with `known`.
    pub fn add_to(&self, known: Vec<PathBuf>, root: &Path) -> Result<bool> {
        self.change(Some(known), |roots| {
            let new = !roots.iter().any(|r| r == root);
            if new {
                roots.push(root.to_path_buf());
            }
            new
        })
    }

    /// Returns whether it was on the list.
    pub fn remove(&self, root: &Path) -> Result<bool> {
        self.change(None, |roots| {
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
        let until = Instant::now() + LOCK_WAIT;
        loop {
            match lock.try_lock() {
                Ok(()) => return Ok(lock),
                Err(TryLockError::WouldBlock) if Instant::now() < until => std::thread::sleep(LOCK_POLL),
                Err(TryLockError::WouldBlock) => bail!("another process does not let go of the list {}", self.file.display()),
                Err(TryLockError::Error(e)) => return Err(e).context("lock the list of workspaces"),
            }
        }
    }

    /// The list, or `known` in its place if it is damaged: the damaged one gets another name.
    fn read_or_replace(&self, known: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
        let mut read = self.read();
        if read.is_err() {
            std::thread::sleep(HALF_WRITTEN);
            read = self.read();
        }
        match read {
            Err(e) if e.is::<serde_json::Error>() => {
                let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
                let aside = self.file.with_extension(format!("damaged-{seconds}"));
                fs::rename(&self.file, &aside).context("give the damaged list another name")?;
                eprintln!("bf-context: {e:#}. It is now {}, and a new list has the workspaces that are open", aside.display());
                Ok(known)
            }
            read => read,
        }
    }

    /// Read the list, let `change` change it, and save it if that returns true, which is what
    /// this returns. No other process changes it meanwhile, and one that reads it finds the
    /// list from before or after. A damaged one is replaced if there is an `instead`.
    fn change(&self, instead: Option<Vec<PathBuf>>, change: impl Fn(&mut Vec<PathBuf>) -> bool) -> Result<bool> {
        // Where nothing is to be changed, a hanging process is not in the way.
        if self.read().is_ok_and(|mut roots| !change(&mut roots)) {
            return Ok(false);
        }
        let _lock = self.lock()?;
        let mut roots = instead.map_or_else(|| self.read(), |known| self.read_or_replace(known))?;
        if !change(&mut roots) {
            return Ok(false);
        }
        let part = self.file.with_extension("part");
        let mut file = File::create(&part)?;
        file.write_all(&serde_json::to_vec_pretty(&roots)?)?;
        // Else a power cut can leave the new name with nothing in it.
        file.sync_all()?;
        drop(file);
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
    fn regression_nothing_is_deleted_or_taken_off_while_the_list_is_damaged() {
        // regression: it counted as an empty one, and was written over.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("workspaces.json");
        fs::write(&file, "[\"/a\", ").unwrap();
        let list = SavedList::new(file.clone());
        let deletion = list.unless_listed(Path::new("/b"), || -> Result<()> { panic!("it may be on the list") });
        for error in [list.read().err(), deletion.err(), list.remove(Path::new("/a")).err()] {
            assert!(error.unwrap().to_string().contains("is damaged; repair it"));
        }
        assert_eq!(fs::read_to_string(&file).unwrap(), "[\"/a\", ");
    }

    #[test]
    fn regression_a_process_that_keeps_the_lock_stops_nobody_for_good() {
        // regression: every other process waited until that one ended.
        let dir = tempfile::tempdir().unwrap();
        let list = SavedList::new(dir.path().join("workspaces.json"));
        list.add(Path::new("/a")).unwrap();
        let held = list.lock().unwrap();
        assert!(!list.add(Path::new("/a")).unwrap() && !list.remove(Path::new("/b")).unwrap(), "nothing to change");
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| tell.send(list.add(Path::new("/b"))).unwrap());
            let answer = told.recv_timeout(3 * LOCK_WAIT);
            drop(held);
            assert!(answer.expect("no answer").unwrap_err().to_string().contains("does not let go"));
        });
        assert!(list.add(Path::new("/b")).unwrap());
    }
}
