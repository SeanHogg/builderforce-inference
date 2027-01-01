//! What a pull tells its caller as it runs, and how the download loop says it.

use std::cell::RefCell;

use anyhow::Result;

use super::{Cancel, RemoteFile};

/// A step of a pull.
#[derive(Debug, Clone, Copy)]
pub enum Progress<'a> {
    /// `held` bytes of `file` are on disk, those of an earlier pull with them. Said every few
    /// MiB, so of a small file never; fewer than before when the server starts a file over.
    Received { file: &'a RemoteFile, held: u64 },
    /// `file` is whole and checked: once for each, one that was already in the store too.
    Confirmed { file: &'a RemoteFile },
}

/// What the download of one file asks and tells while it runs.
pub(super) trait Run {
    /// Err once the pull is to stop: the download loop's checkpoint.
    fn check(&self) -> Result<()>;
    /// `held` bytes of the file are on disk.
    fn received(&self, _held: u64) {}
}

/// A pull as a whole: who may stop it, and who is told of it.
pub(super) struct Watched<'a, W> {
    cancel: &'a Cancel,
    watch: RefCell<W>,
}

impl<'a, W: FnMut(Progress<'_>)> Watched<'a, W> {
    pub(super) fn new(cancel: &'a Cancel, watch: W) -> Self {
        Self { cancel, watch: RefCell::new(watch) }
    }

    /// The download of `file` in this pull.
    pub(super) fn run<'r>(&'r self, file: &'r RemoteFile) -> FileRun<'r, W> {
        FileRun { pull: self, file }
    }

    pub(super) fn confirmed(&self, file: &RemoteFile) {
        self.tell(Progress::Confirmed { file });
    }

    fn tell(&self, progress: Progress<'_>) {
        (*self.watch.borrow_mut())(progress);
    }
}

pub(super) struct FileRun<'r, W> {
    pull: &'r Watched<'r, W>,
    file: &'r RemoteFile,
}

impl<W: FnMut(Progress<'_>)> Run for FileRun<'_, W> {
    fn check(&self) -> Result<()> {
        self.pull.cancel.check()
    }

    fn received(&self, held: u64) {
        self.pull.tell(Progress::Received { file: self.file, held });
    }
}
