//! A saved list of workspaces: those that the service resumes, or those whose index is still
//! to be deleted. Every process of the user changes the one file: the service, and commands
//! beside it.

use anyhow::{bail, Context, Result};
use std::fs::{self, File, TryLockError};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How long a change waits for another process that changes the list. That takes
/// milliseconds, so one that takes longer hangs.
const LOCK_WAIT: Duration = Duration::from_secs(5);
const LOCK_POLL: Duration = Duration::from_millis(5);
/// How long a list that cannot be read may be one that is being written: an old release
/// writes into the file itself.
const HALF_WRITTEN: Duration = Duration::from_millis(100);

/// What users are told about a list.
pub struct Texts {
    pub name: &'static str,
    /// What it means for them that a new list has replaced a damaged one.
    pub replaced: &'static str,
}

const WORKSPACES: Texts = Texts {
    name: "list of workspaces",
    replaced: "the workspaces that are not open in this process are no longer resumed until they are opened again, \
               and another service that has them open does that only after a restart",
};

pub struct SavedList {
    file: PathBuf,
    texts: Texts,
    /// How often this has waited for a list that another process may be writing.
    #[cfg(test)]
    pub waits: std::sync::atomic::AtomicUsize,
}

impl SavedList {
    /// The list of the workspaces that the service resumes.
    pub fn new(file: PathBuf) -> Self {
        Self::with_texts(file, WORKSPACES)
    }

    pub fn with_texts(file: PathBuf, texts: Texts) -> Self {
        Self {
            file,
            texts,
            #[cfg(test)]
            waits: Default::default(),
        }
    }

    /// The list and its file, for a message.
    fn name(&self) -> String {
        format!("the {} {}", self.texts.name, self.file.display())
    }

    /// The saved workspaces, also those whose folder is not there now. An error when there is
    /// a file that cannot be read as a list, now and a moment later.
    pub fn read(&self) -> Result<Vec<PathBuf>> {
        Ok(self.load_once().or_else(|_| self.load_a_moment_later())?.unwrap_or_default())
    }

    /// The same without the wait, for what is done for each workspace.
    pub fn look(&self) -> Result<Vec<PathBuf>> {
        Ok(self.load_once()?.unwrap_or_default())
    }

    fn load_a_moment_later(&self) -> Result<Option<Vec<PathBuf>>> {
        #[cfg(test)]
        self.waits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(HALF_WRITTEN);
        self.load_once()
    }

    /// `None` when there is no file.
    fn load_once(&self) -> Result<Option<Vec<PathBuf>>> {
        let text = match fs::read(&self.file) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            text => text.with_context(|| format!("{} cannot be read", self.name()))?,
        };
        let roots = serde_json::from_slice(&text);
        roots.map(Some).with_context(|| format!("{} is damaged; repair it, or the next entry starts a new one", self.name()))
    }

    /// Returns whether it was not on the list before.
    pub fn add(&self, root: &Path) -> Result<bool> {
        self.add_to(Vec::new(), root)
    }

    /// The same. When the list is gone or damaged, a new one starts with `known`; a copy of a
    /// damaged one is kept.
    pub fn add_to(&self, mut known: Vec<PathBuf>, root: &Path) -> Result<bool> {
        known.retain(|r| r != root);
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
        if self.look()?.iter().any(|r| r == root) {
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
                Err(TryLockError::WouldBlock) => bail!("another process does not let go of {}", self.name()),
                Err(TryLockError::Error(e)) => return Err(e).with_context(|| format!("lock {}", self.name())),
            }
        }
    }

    /// Copy the damaged list to a name that its content gives: one copy, however often its
    /// replacement fails.
    fn keep_copy(&self) -> Result<PathBuf> {
        let text = fs::read(&self.file)?;
        let copy = self.file.with_extension(format!("damaged-{}", &blake3::hash(&text).to_hex()[..8]));
        write(&copy, &text).with_context(|| format!("keep a copy of {}", self.name()))?;
        Ok(copy)
    }

    /// Read the list, let `change` change it, and save it if that returns true, which is what
    /// this returns. No other process changes it meanwhile, and one that reads it finds the
    /// list from before or after. One that is gone or damaged starts with `instead`, if given.
    fn change(&self, instead: Option<Vec<PathBuf>>, change: impl Fn(&mut Vec<PathBuf>) -> bool) -> Result<bool> {
        // Where nothing is to be changed, a hanging process is not in the way.
        if self.look().is_ok_and(|mut roots| !change(&mut roots)) {
            return Ok(false);
        }
        let _lock = self.lock()?;
        let list = match self.load_once() {
            Err(e) if instead.is_some() && e.is::<serde_json::Error>() => self.load_a_moment_later(),
            list => list,
        };
        let mut copy = None;
        let mut roots = match (list, instead) {
            (Ok(None), Some(known)) => known,
            (Err(e), Some(known)) if e.is::<serde_json::Error>() => {
                copy = Some(self.keep_copy()?);
                known
            }
            (roots, _) => roots?.unwrap_or_default(),
        };
        if !change(&mut roots) {
            return Ok(false);
        }
        // Until the last step the file is as it was, whatever fails.
        let part = self.file.with_extension("part");
        write(&part, &serde_json::to_vec_pretty(&roots)?)?;
        fs::rename(&part, &self.file).with_context(|| format!("replace {}", self.name()))?;
        if let Some(copy) = copy {
            let (list, copy, replaced) = (self.name(), copy.display(), self.texts.replaced);
            eprintln!("bf-context: {list} was damaged, and there is a new one: {replaced}. The old one is kept as {copy}");
        }
        Ok(true)
    }
}

/// Write the file so that it is on the disk before it gets another name: else a power cut can
/// leave that name with nothing in it.
fn write(path: &Path, text: &[u8]) -> Result<()> {
    let mut file = File::create(path)?;
    file.write_all(text)?;
    Ok(file.sync_all()?)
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
    fn regression_a_damaged_list_stays_until_the_new_one_is_written() {
        // regression: it was moved away first, and when the new one could not be written there
        // was none: the next workspace that was added began a list of its own.
        let dir = tempfile::tempdir().unwrap();
        let list = SavedList::new(dir.path().join("workspaces.json"));
        fs::write(&list.file, "[\"/a\", ").unwrap();
        let part = list.file.with_extension("part");
        fs::create_dir(&part).unwrap();
        for _ in 0..2 {
            assert!(list.add_to(vec!["/open".into()], Path::new("/b")).is_err());
            assert_eq!(fs::read_to_string(&list.file).unwrap(), "[\"/a\", ");
        }
        fs::remove_dir(&part).unwrap();
        assert!(list.add_to(vec!["/open".into()], Path::new("/b")).unwrap());
        assert_eq!(list.read().unwrap(), [Path::new("/open"), Path::new("/b")]);
        let names = fs::read_dir(dir.path()).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap());
        assert_eq!(names.filter(|name| name.contains("damaged")).count(), 1);
    }

    #[test]
    fn regression_a_list_that_an_old_release_is_writing_is_read_a_moment_later() {
        // regression: only adding tried again; the service resumed nothing.
        let dir = tempfile::tempdir().unwrap();
        let list = SavedList::new(dir.path().join("workspaces.json"));
        let read_while_written = || {
            fs::write(&list.file, "[\"/a\", ").unwrap();
            std::thread::scope(|s| {
                let read = s.spawn(|| list.read());
                std::thread::sleep(HALF_WRITTEN / 4);
                fs::write(&list.file, "[\"/a\", \"/b\"]").unwrap();
                read.join().unwrap().is_ok_and(|roots| roots.len() == 2)
            })
        };
        // More than once: a busy machine may let the moment pass.
        assert!((0..5).any(|_| read_while_written()));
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
