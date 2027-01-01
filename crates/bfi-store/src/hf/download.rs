//! A resumable download into the store, its sha256 taken as the bytes arrive: a pulled
//! file is never read back just to be hashed. One pull of a file runs at a time ([`lock`]),
//! so the bytes hashed are the bytes on disk; the length on disk is still checked against
//! them before the file is given its name.

use std::fs::{self, File, TryLockError};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use bfi_runtime::digest::{digest_file, DigestAlg, Digester};

use super::range::{check_partial, length_past_end};
use super::request::{hub_get, request_failed};
use super::space::check_room;
use super::watch::Run;
use super::{Cancel, RemoteFile};
use crate::StoreError;

/// How much of a body one read takes.
const READ_BYTES: usize = 64 * 1024;
/// How many bytes pass between two reports of progress.
const PROGRESS_BYTES: u64 = 8 * 1024 * 1024;
/// How many hex digits of the remote file's sha256 name its partial.
const PARTIAL_SHA_DIGITS: usize = 16;

/// Resumable download into `dest`. Uses a partial file + `Range`, and verifies the length
/// and the sha256 when they are known.
pub fn download_resumable(remote: &RemoteFile, dest: &Path) -> Result<PathBuf> {
    download_resumable_cancelling(remote, dest, &Cancel::new())
}

/// [`download_resumable`] that stops when `run` says: checked before the request, on
/// every read of the body, and before the file is given its name. What it downloaded by
/// then stays as the partial the next pull resumes; the file is never half-published.
pub(super) fn download_resumable_cancelling(remote: &RemoteFile, dest: &Path, run: &dyn Run) -> Result<PathBuf> {
    create_folder_of(dest)?;
    let _running = lock(dest)?;
    run.check()?;
    // Asked under the lock: a pull that just ended may have put it there.
    if is_present(remote, dest)? {
        eprintln!("already present {}", dest.display());
        return Ok(dest.to_path_buf());
    }
    check_room(&[(remote, dest)])?;
    fetched(remote, dest, run)?.promote(dest, remote.sha256.as_deref(), run)?;
    Ok(dest.to_path_buf())
}

pub(super) fn create_folder_of(dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// The whole of `remote`, not yet checked, in the partial of `dest`; under the lock of the
/// pull. What an earlier pull left there is gone on from.
pub(super) fn fetched(remote: &RemoteFile, dest: &Path, run: &dyn Run) -> Result<Partial> {
    // What is already on disk is hashed before the request, so the server never waits on it.
    let mut partial = Partial::open(partial_path(remote, dest), remote.size)?;
    if partial.held == 0 || !partial.is_whole(remote) {
        partial.fetch(remote, run)?;
    }
    Ok(partial)
}

pub(super) fn rename(from: &Path, to: &Path) -> Result<()> {
    fs::rename(from, to).with_context(|| format!("rename {} to {}", from.display(), to.display()))
}

/// The exclusive lock of a pull into `dest`, held until it is dropped (or the process
/// ends). It is on a file beside `dest` that stays there: removing it would let a third
/// pull lock a new file while a second still waits on the old one.
pub(super) fn lock(dest: &Path) -> Result<File> {
    let mut path = dest.as_os_str().to_owned();
    path.push(".lock");
    let path = PathBuf::from(path);
    let context = || format!("lock {}", path.display());
    let file = File::options().write(true).create(true).truncate(false).open(&path).with_context(context)?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => {
            bail!(StoreError::Busy(format!("another bfi pull of this file is running ({})", dest.display())))
        }
        Err(TryLockError::Error(e)) => Err(e).with_context(context),
    }
}

/// Whether `dest` already holds the remote file: its size, then its sha256 when known.
pub(super) fn is_present(remote: &RemoteFile, dest: &Path) -> Result<bool> {
    let Some(size) = remote.size else { return Ok(false) };
    if !dest.exists() || dest.metadata()?.len() != size {
        return Ok(false);
    }
    let Some(want) = remote.sha256.as_deref() else { return Ok(true) };
    say_checking(dest, size);
    let got = digest_file(dest, &DigestAlg::Sha256).with_context(|| format!("sha256 {}", dest.display()))?;
    Ok(hashes_equal(&got, want))
}

/// Say that `bytes` of `file` are about to be hashed, which nothing shows the progress of.
fn say_checking(file: &Path, bytes: u64) {
    if let Some(line) = checking_line(file, bytes) {
        eprintln!("{line}");
    }
}

/// None for fewer bytes than a download passes without a word.
fn checking_line(file: &Path, bytes: u64) -> Option<String> {
    (bytes >= PROGRESS_BYTES).then(|| format!("checking {} ...", file.display()))
}

/// Where the unfinished download sits. The start of the sha256, when known, is in its name:
/// a file replaced on the server under the same name never resumes the old one's bytes.
pub(super) fn partial_path(remote: &RemoteFile, dest: &Path) -> PathBuf {
    let sha = remote.sha256.as_deref().map(bare_hex).unwrap_or_default();
    let digits: String = sha.chars().filter(char::is_ascii_hexdigit).take(PARTIAL_SHA_DIGITS).collect();
    let dot = if digits.is_empty() { "" } else { "." };
    dest.with_extension(format!("{}{dot}gguf.partial", digits.to_ascii_lowercase()))
}

/// An unfinished download: its open file, and the running sha256 of what it holds.
pub(super) struct Partial {
    path: PathBuf,
    file: File,
    /// Its bytes from the start that are hashed; what is behind them is not part of it.
    held: u64,
    sha: Digester,
}

impl Partial {
    /// The partial at `path` (made when missing), what it holds hashed. One longer than the
    /// remote file's `total` is not a part of it: it starts over.
    fn open(path: PathBuf, total: Option<u64>) -> Result<Self> {
        let open = || File::options().read(true).write(true).create(true).truncate(false).open(&path);
        let file = open().with_context(|| format!("open {}", path.display()))?;
        let len = file.metadata()?.len();
        let held = if total.is_some_and(|total| len > total) { 0 } else { len };
        Self::hashed(path, file, held)
    }

    /// `file`, at its start, with its first `held` bytes hashed.
    fn hashed(path: PathBuf, file: File, held: u64) -> Result<Self> {
        let mut sha = Digester::new(&DigestAlg::Sha256)?;
        say_checking(&path, held);
        let read = sha.update_from((&file).take(held)).with_context(|| format!("sha256 {}", path.display()))?;
        if read != held {
            bail!("{} held {held} bytes and now {read}: another program is changing it", path.display());
        }
        Ok(Self { path, file, held, sha })
    }

    /// Whether nothing of `remote` is left to ask for: by its size, else by its sha256.
    fn is_whole(&self, remote: &RemoteFile) -> bool {
        match (remote.size, &remote.sha256) {
            (Some(size), _) => self.held == size,
            (None, Some(want)) => hashes_equal(&self.sha.clone().finish(), want),
            (None, None) => false,
        }
    }

    /// Hold nothing: what comes next is the file from its start.
    fn restart(&mut self) -> Result<()> {
        self.held = 0;
        self.sha = Digester::new(&DigestAlg::Sha256)?;
        Ok(())
    }

    /// Ask for `remote` from where the partial ends.
    fn ask(&self, remote: &RemoteFile) -> std::result::Result<ureq::Response, Box<ureq::Error>> {
        let mut req = hub_get(&remote.url);
        if self.held > 0 {
            req = req.set("Range", &format!("bytes={}-", self.held));
            eprintln!("resuming {} at byte {}", remote.path, self.held);
        } else {
            eprintln!("downloading {}", remote.path);
        }
        req.call().map_err(Box::new)
    }

    /// Download the rest of `remote`, stopping at the next read once `run` says.
    fn fetch(&mut self, remote: &RemoteFile, run: &dyn Run) -> Result<()> {
        let mut reply = self.ask(remote);
        // Nothing of the file is behind what is held. That is all of the file when the server
        // says it is that long and the listing says nothing of it; a listed size or sha256 has
        // already said that it is not ([`Self::is_whole`]).
        let refused = match &reply {
            Err(e) => match &**e {
                ureq::Error::Status(416, resp) if self.held > 0 => Some(length_past_end(resp)),
                _ => None,
            },
            Ok(_) => None,
        };
        if let Some(length) = refused {
            if length == Some(self.held) && remote.size.is_none() && remote.sha256.is_none() {
                return Ok(());
            }
            // Else it is not the start of the file: asked for once more, from the start, which
            // no server can refuse as a range.
            self.restart()?;
            reply = self.ask(remote);
        }
        let resp = reply.map_err(|e| request_failed(&e, format!("download {}: {e}", remote.url)))?;
        if self.held > 0 && resp.status() == 200 {
            // Server ignored Range: this is the file from its start.
            self.restart()?;
        } else if self.held > 0 {
            check_partial(&resp, self.held).with_context(|| format!("resume {}", remote.url))?;
        }
        self.receive(resp.into_reader(), remote.size, run).with_context(|| format!("download {}", remote.url))?;
        // A body cut short stays as the partial the next pull resumes; it is not corrupt.
        if let Some(total) = remote.size.filter(|total| self.held != *total) {
            let ended = format!("download {} ended at {} of {total} bytes; pull again to resume it", remote.url, self.held);
            bail!(StoreError::Upstream(ended));
        }
        Ok(())
    }

    /// Write `body` behind what is held, hashing it. One that goes past `total` is refused
    /// where it does, and not read on. Once `run` says stop, what arrived after it is
    /// not kept: the partial holds only bytes from before the stop. An error of the body is the
    /// server's ([`StoreError::Upstream`]), one of the file is not.
    fn receive(&mut self, mut body: impl Read, total: Option<u64>, run: &dyn Run) -> Result<()> {
        self.file.set_len(self.held)?;
        self.file.seek(SeekFrom::Start(self.held))?;
        let mut buf = [0u8; READ_BYTES];
        loop {
            run.check()?;
            let n = match body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => bail!(StoreError::Upstream(e.to_string())),
            };
            run.check()?;
            let held = self.held + n as u64;
            if let Some(total) = total.filter(|total| held > *total) {
                bail!(StoreError::Upstream(format!("the server sent more than the file's {total} bytes")));
            }
            self.file.write_all(&buf[..n]).map_err(|e| write_failed(&self.path, e))?;
            self.sha.update(&buf[..n]);
            let passed_a_mark = self.held / PROGRESS_BYTES < held / PROGRESS_BYTES;
            self.held = held;
            if passed_a_mark {
                if let Some(total) = total {
                    eprint!("\r{:.1}%  {held} / {total}", (held as f64 / total as f64) * 100.0);
                }
                run.received(held);
            }
        }
        eprintln!();
        Ok(())
    }

    /// Give the finished file its name, `dest`, when it is the file wanted ([`Self::checked`])
    /// and nobody cancelled: a cancel that lands as the download ends never publishes. The
    /// rename replaces an older `dest`, which stays as it is when anything here fails.
    fn promote(self, dest: &Path, want: Option<&str>, run: &dyn Run) -> Result<()> {
        let checked = self.checked(dest, want)?;
        run.check()?;
        rename(&checked, dest)
    }

    /// Close the finished file, on disk for certain, when it is the file wanted as `dest`:
    /// where it is, still under the partial's name. One with another sha256 is removed:
    /// resuming it could only fail the same way at every pull.
    pub(super) fn checked(self, dest: &Path, want: Option<&str>) -> Result<PathBuf> {
        let Self { path, file, held, sha } = self;
        let len = file.metadata()?.len();
        if len != held {
            bail!("{} is {len} bytes, {held} were downloaded: another program is changing it", path.display());
        }
        let got = sha.finish();
        if let Some(want) = want.filter(|want| !hashes_equal(&got, want)) {
            drop(file);
            fs::remove_file(&path).with_context(|| format!("remove the corrupt {}", path.display()))?;
            let mismatch = format!("sha256 mismatch for {}: got {got}, expected {want}; pull again to restart it", dest.display());
            bail!(StoreError::Upstream(mismatch));
        }
        file.sync_all().with_context(|| format!("sync {}", path.display()))?;
        Ok(path)
    }
}

/// Why `path` was not written: a disk that filled up is the pull's own reason to fail.
fn write_failed(path: &Path, e: io::Error) -> anyhow::Error {
    let context = format!("write {}", path.display());
    match e.kind() {
        ErrorKind::StorageFull => StoreError::NoRoom(format!("{context}: {e}")).into(),
        _ => anyhow::Error::new(e).context(context),
    }
}

/// A sha256 without the `sha256:` some listings put before it.
fn bare_hex(sha: &str) -> &str {
    sha.strip_prefix("sha256:").unwrap_or(sha).trim()
}

fn hashes_equal(got: &str, want: &str) -> bool {
    got.eq_ignore_ascii_case(bare_hex(want))
}

#[cfg(test)]
mod tests;
