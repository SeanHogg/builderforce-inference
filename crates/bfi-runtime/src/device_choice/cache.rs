//! `~/.builderforce/device-choice.json`: what is known of each key. It holds the measured
//! speeds and never the choice, so another workload or margin decides anew without a probe.
//! A GPU that failed stands beside them (`entry.rs`).
//!
//! Every bfi of the user changes the one file. A change takes a lock file beside it, reads
//! the entries again and replaces the file whole; a reader needs no lock.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use bf_home::{lock_within, remove_if_there, replace_file};
use parking_lot::Mutex;

use super::decision::ProbeRates;
use super::entry::{unix_now, Entry, Failed, Measured};
use super::key::DeviceKey;
use super::orphans::remove_orphans;
use crate::OnceReport;

/// Beyond this many entries the oldest go.
const MAX_ENTRIES: usize = 64;
/// More than [`MAX_ENTRIES`] entries can take with [`MAX_REASON_CHARS`] each.
const MAX_FILE_BYTES: u64 = 256 * 1024;
const MAX_REASON_CHARS: usize = 300;

type Entries = BTreeMap<String, Entry>;

/// How long to wait for another bfi: to change the file, and before a load takes the CPU. All
/// are estimated.
pub(super) struct Waits {
    /// For a change of the file: one takes milliseconds, so a process that holds the lock for
    /// longer than this hangs.
    pub(super) change: Duration,
    /// For a probe, of any model: it loads on both devices and then measures for about 6 s.
    pub(super) probe: Duration,
    /// For a load of the same model on the GPU: it reads the file and uploads it. 8 GB from a
    /// disk that reads 200 MB/s take 40 s.
    pub(super) load: Duration,
    /// For a request for the adapter, which has a limit of 10 s itself.
    pub(super) adapter: Duration,
}

impl Default for Waits {
    fn default() -> Self {
        Self {
            change: Duration::from_secs(5),
            probe: Duration::from_secs(60),
            load: Duration::from_secs(60),
            adapter: Duration::from_secs(15),
        }
    }
}

/// See [`DeviceCache::kept_by`].
type Keep = Box<dyn Fn(Box<dyn Send>) -> bool + Send + Sync>;

pub struct DeviceCache {
    path: PathBuf,
    pub(super) waits: Waits,
    pub(super) keep: Keep,
    /// Why this process uses the GPU no more: the driver never returned from a call.
    pub(super) stuck: Mutex<Option<String>>,
    /// The first unusable file is reported, not every read of it.
    unusable: Mutex<OnceReport>,
    /// The keys [`Self::forget_once`] forgot.
    forgotten: Mutex<HashSet<String>>,
}

impl DeviceCache {
    /// The user's cache: `BFI_DEVICE_CACHE`, else `~/.builderforce/device-choice.json`.
    pub fn home() -> Self {
        Self::at(bf_home::env_or_home("BFI_DEVICE_CACHE", "device-choice.json"))
    }

    pub fn at(path: PathBuf) -> Self {
        Self {
            path,
            waits: Waits::default(),
            keep: Box::new(|_| false),
            stuck: Mutex::default(),
            unusable: Mutex::default(),
            forgotten: Mutex::default(),
        }
    }

    /// With `keep`, which is given the marker of work that failed. While the driver is still in
    /// a call that was given up on, it keeps the marker until the call returns and says true;
    /// else it drops the marker and says false.
    pub fn kept_by(self, keep: impl Fn(Box<dyn Send>) -> bool + Send + Sync + 'static) -> Self {
        Self { keep: Box::new(keep), ..self }
    }

    /// What is known for `key`. A file that cannot be used counts as empty.
    pub fn get(&self, key: &DeviceKey) -> Option<Entry> {
        let mut entries = self.read().unwrap_or_else(|e| {
            self.report_unusable(&e);
            Entries::new()
        });
        entries.remove(key.as_str())
    }

    /// Keeps what a probe measured. The GPU worked for it, so an earlier failure that could
    /// pass has passed.
    pub(super) fn record(&self, key: &DeviceKey, rates: ProbeRates, cpu_load: Option<f32>) -> Result<()> {
        self.lock()?.update(key, |entry| {
            entry.measured = Some(Measured { rates, cpu_load, at: unix_now() });
            entry.failed = entry.failed.take().filter(|failed| failed.lasting);
        })
    }

    /// Keeps `key` off the GPU for a day: its memory was full, or its device was lost. The
    /// measured speeds stay, and answer again after that.
    pub fn mark_failed(&self, key: &DeviceKey, reason: &str) -> Result<()> {
        self.lock()?.insert_failed(key, reason, false)
    }

    /// Drops what is known for `key`, an unfinished attempt too, so the next choice probes again.
    pub fn forget(&self, key: &DeviceKey) -> Result<()> {
        let locked = self.lock()?;
        locked.clear_unfinished(key)?;
        locked.edit(|entries| {
            entries.remove(key.as_str());
        })
    }

    /// [`Self::forget`], the first time this is asked for `key`: a server told to measure again
    /// does so once per model, not at every load.
    pub fn forget_once(&self, key: &DeviceKey) -> Result<()> {
        let mut forgotten = self.forgotten.lock();
        if !forgotten.contains(key.as_str()) {
            self.forget(key)?;
            forgotten.insert(key.as_str().to_string());
        }
        Ok(())
    }

    /// A file of this cache beside it, under another extension.
    pub(super) fn beside(&self, extension: &str) -> PathBuf {
        self.path.with_extension(extension)
    }

    /// Keeps other processes, and other threads, from changing anything until it is dropped.
    pub(super) fn lock(&self) -> Result<Locked<'_>> {
        Ok(Locked { cache: self, _file: self.lock_file("lock", self.waits.change)? })
    }

    /// Keeps every other bfi that uses this cache from measuring until the file is closed: two
    /// probes at once would measure each other. An `io::Error` of the kind `TimedOut` when one
    /// goes on for too long.
    pub(super) fn lock_probe(&self) -> Result<File> {
        self.lock_file("probe", self.waits.probe)
    }

    fn lock_file(&self, extension: &str, wait: Duration) -> Result<File> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let path = self.beside(extension);
        let file = File::options().create(true).truncate(false).write(true).open(&path);
        file.and_then(|file| lock_within(file, wait)).with_context(|| format!("lock {}", path.display()))
    }

    /// `InvalidData` when the file is there and is not a cache.
    fn read(&self) -> io::Result<Entries> {
        let file = match File::open(&self.path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Entries::new()),
            file => file?,
        };
        let mut json = Vec::new();
        file.take(MAX_FILE_BYTES + 1).read_to_end(&mut json)?;
        if json.len() as u64 > MAX_FILE_BYTES {
            return Err(io::Error::new(ErrorKind::InvalidData, format!("larger than {MAX_FILE_BYTES} bytes")));
        }
        serde_json::from_slice(&json).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
    }

    fn report_unusable(&self, error: &io::Error) {
        let warning = format!("bfi: ignoring the device measurements in {}: {error}", self.path.display());
        self.unusable.lock().report(Some(warning), |warning| eprintln!("{warning}"));
    }

    #[cfg(test)]
    pub(super) fn path(&self) -> &std::path::Path {
        &self.path
    }
}

/// The cache while no other process changes it.
pub(super) struct Locked<'a> {
    pub(super) cache: &'a DeviceCache,
    _file: File,
}

impl Locked<'_> {
    /// Notes that the GPU failed for `key`. One that can pass never replaces a `lasting` one.
    pub(super) fn insert_failed(&self, key: &DeviceKey, reason: &str, lasting: bool) -> Result<()> {
        let reason = reason.chars().take(MAX_REASON_CHARS).collect();
        self.update(key, |entry| {
            if lasting || !entry.failed.as_ref().is_some_and(|failed| failed.lasting) {
                entry.failed = Some(Failed { reason, lasting, at: unix_now() });
            }
        })
    }

    pub(super) fn update(&self, key: &DeviceKey, change: impl FnOnce(&mut Entry)) -> Result<()> {
        self.edit(|entries| {
            change(entries.entry(key.as_str().to_string()).or_default());
            while entries.len() > MAX_ENTRIES {
                // Not this one, also when the system's clock went back.
                let others = entries.iter().filter(|(name, _)| *name != key.as_str());
                let Some(oldest) = others.min_by_key(|(_, entry)| entry.at()).map(|(name, _)| name.clone()) else { break };
                entries.remove(&oldest);
            }
        })
    }

    /// Changes the entries as they are now. A malformed file is replaced; one that cannot be
    /// read is left alone, since its entries may be sound.
    fn edit(&self, change: impl FnOnce(&mut Entries)) -> Result<()> {
        let path = &self.cache.path;
        let mut entries = match self.cache.read() {
            Err(e) if e.kind() == ErrorKind::InvalidData => {
                self.cache.report_unusable(&e);
                Entries::new()
            }
            entries => entries.with_context(|| format!("read {}", path.display()))?,
        };
        change(&mut entries);
        // Under the lock, one that exists was left by a process that ended.
        let temporary = self.cache.beside("tmp");
        let json = serde_json::to_vec_pretty(&entries)?;
        remove_if_there(&temporary)
            .and_then(|()| replace_file(&temporary, path, &json))
            .with_context(|| format!("write {}", path.display()))?;
        remove_orphans(path, |key| entries.contains_key(key));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
