//! The marker of GPU work under way: one file per key, there from just before a probe or a
//! load touches the GPU until that work ends. A driver fault kills the process and leaves it.
//! So do Ctrl-C and a power cut, so one marker left behind only counts, and the GPU is tried
//! again; the second in a row keeps that key off the GPU. For a model that lasts; for the
//! request for the adapter, which has no key of its own to change, it passes after a day.
//!
//! The process holds an OS lock on its marker for as long as it lives; the system releases it
//! however the process ends. A marker that can be locked is therefore a dead process's, and
//! one that cannot is a live one's. The process id in it is for people and is not looked up,
//! so another process that later gets the same id changes nothing.
//!
//! A driver call that passes its time limit is given up on, but its thread is still in the
//! driver and can still crash the process. The marker then stays until the call returns.

use std::fs::{self, File, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use bf_home::remove_if_there;

use super::cache::{DeviceCache, Locked};
use super::key::DeviceKey;

pub(super) const CRASHED: &str = "the last two attempts ended the process";
/// How often one that waits for another process's marker looks again.
const LOOK_EVERY: Duration = Duration::from_millis(50);

/// GPU work under way. Dropping it says that the work ended, with a result or an error. Work
/// that failed ends with [`DeviceCache::end_failed`].
#[derive(Debug)]
pub(super) struct GpuWork {
    path: PathBuf,
    file: File,
}

impl GpuWork {
    /// Takes the new, empty marker `file` and writes that work begins, after `earlier` attempts
    /// in a row that did not end. When that fails no marker is left.
    fn start(path: PathBuf, file: File, earlier: u32) -> Result<Self> {
        let context = format!("write {}", path.display());
        // At once: nobody else opens a marker without the cache's lock.
        file.lock().with_context(|| context.clone())?;
        // From here on whatever returns clears the marker.
        let mut work = Self { path, file };
        let written = work.file.write_all(format!("{earlier} {}", std::process::id()).as_bytes());
        // A driver can take the whole system down.
        written.and_then(|()| work.file.sync_all()).context(context)?;
        Ok(work)
    }
}

impl Drop for GpuWork {
    fn drop(&mut self) {
        // Emptied first: a process that opened the file before its removal can lock it next,
        // and must not take it for a crash. Removed while locked, so it is still this one's.
        let emptied = self.file.set_len(0);
        for result in [emptied, fs::remove_file(&self.path)] {
            if let Err(e) = result {
                eprintln!("bfi: cannot clear the GPU marker {}: {e}", self.path.display());
            }
        }
    }
}

/// The answer to a process that is about to use the GPU.
#[derive(Debug)]
pub(super) enum Begin {
    /// Hold it until the work ends.
    Started(GpuWork),
    /// Another bfi does this key's work now.
    Busy,
    /// The last two attempts ended their process. The key is now marked failed.
    Crashed,
}

/// What a key's marker says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Marker {
    None,
    Live,
    /// The last attempt did not end, and the one before it did.
    Interrupted,
    /// The last two attempts did not end.
    Crashed,
}

impl Marker {
    /// A dead process's marker, from what it wrote: how many attempts in a row had not ended
    /// before its own, and its process id. A file that does not say, as a power cut can leave
    /// it, stands for one unfinished attempt.
    fn left_behind(text: &str) -> Self {
        let earlier = text.split_once(' ').filter(|(_, pid)| pid.parse::<u32>().is_ok()).and_then(|(n, _)| n.parse::<u32>().ok());
        match earlier {
            None | Some(0) => Self::Interrupted,
            Some(_) => Self::Crashed,
        }
    }
}

impl DeviceCache {
    /// Marks `key` as using the GPU. Without a marker a crash would repeat at every start, so
    /// a caller that gets an error should stay on the CPU.
    pub(super) fn begin_gpu_work(&self, key: &DeviceKey) -> Result<Begin> {
        let locked = self.lock()?;
        let earlier = match locked.settle(key)? {
            Marker::Live => return Ok(Begin::Busy),
            Marker::Crashed => return Ok(Begin::Crashed),
            Marker::None => 0,
            Marker::Interrupted => {
                eprintln!("bfi: the last attempt to use the GPU did not end; trying it once more");
                1
            }
        };
        Ok(Begin::Started(locked.mark(key, earlier)?))
    }

    /// Ends work that failed with `why`. When the driver is still in it the marker stays, and
    /// this process is done with the GPU: a driver that hangs once is not asked again.
    pub(super) fn end_failed(&self, work: GpuWork, why: String) {
        // Held across both, so whoever finds the marker kept finds the reason too.
        let mut stuck = self.stuck.lock();
        if (self.keep)(Box::new(work)) {
            *stuck = Some(why);
        }
    }

    /// Why this process uses the GPU no more, if so.
    pub(super) fn stuck(&self) -> Option<String> {
        self.stuck.lock().clone()
    }

    /// The same as [`Self::begin_gpu_work`], but `Busy` only when that is still so after `wait`,
    /// or at once when the marker is this process's own and stays ([`Self::stuck`]).
    pub(super) fn begin_within(&self, key: &DeviceKey, wait: Duration) -> Result<Begin> {
        let started = Instant::now();
        loop {
            match self.begin_gpu_work(key)? {
                Begin::Busy if started.elapsed() < wait && self.stuck().is_none() => std::thread::sleep(LOOK_EVERY.min(wait)),
                answer => return Ok(answer),
            }
        }
    }

    /// Looks at the marker of `key`, and turns two unfinished attempts into a failed entry.
    pub(super) fn settle(&self, key: &DeviceKey) -> Result<Marker> {
        // The usual case, without the lock file.
        if !self.marker_path(key).exists() {
            return Ok(Marker::None);
        }
        self.lock()?.settle(key)
    }

    pub(super) fn marker_path(&self, key: &DeviceKey) -> PathBuf {
        self.beside(&format!("{}.gpu", key.as_str()))
    }
}

impl Locked<'_> {
    fn settle(&self, key: &DeviceKey) -> Result<Marker> {
        let marker = self.look(key)?;
        if marker == Marker::Crashed {
            // Recorded before the marker goes, so a crash in between loses nothing.
            self.insert_failed(key, CRASHED, !key.is_adapter())?;
            self.remove_marker(key)?;
        }
        Ok(marker)
    }

    /// Removes the marker of an attempt that did not end, and its count. A live one stays.
    pub(super) fn clear_unfinished(&self, key: &DeviceKey) -> Result<()> {
        match self.look(key)? {
            Marker::Live => Ok(()),
            _ => self.remove_marker(key),
        }
    }

    fn remove_marker(&self, key: &DeviceKey) -> Result<()> {
        let path = self.cache.marker_path(key);
        remove_if_there(&path).with_context(|| format!("remove {}", path.display()))
    }

    fn look(&self, key: &DeviceKey) -> Result<Marker> {
        let path = self.cache.marker_path(key);
        let mut file = match File::options().read(true).write(true).open(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Marker::None),
            file => file.with_context(|| format!("open {}", path.display()))?,
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(Marker::Live),
            Err(TryLockError::Error(e)) => return Err(e).with_context(|| format!("lock {}", path.display())),
        }
        let mut text = String::new();
        Ok(match file.read_to_string(&mut text) {
            // The work ended, or its process did before it began.
            Ok(0) => Marker::None,
            Ok(_) => Marker::left_behind(&text),
            // Unreadable, or not even text.
            Err(_) => Marker::left_behind(""),
        })
    }

    /// A new marker in place of a dead one, after `earlier` attempts in a row that did not end.
    fn mark(&self, key: &DeviceKey, earlier: u32) -> Result<GpuWork> {
        self.remove_marker(key)?;
        let path = self.cache.marker_path(key);
        let file = File::options().read(true).write(true).create_new(true).open(&path);
        let file = file.with_context(|| format!("create {}", path.display()))?;
        GpuWork::start(path, file, earlier)
    }
}

#[cfg(test)]
mod tests;
