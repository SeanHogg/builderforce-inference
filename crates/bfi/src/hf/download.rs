//! A resumable download into the store, its sha256 taken as the bytes arrive: a pulled
//! file is never read back just to be hashed. One pull of a file runs at a time ([`lock`]),
//! so the bytes hashed are the bytes on disk; the length on disk is still checked against
//! them before the file is given its name.

use std::fs::{self, File, TryLockError};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use bfi_runtime::digest::{digest_file, DigestAlg, Digester};

use super::range::check_partial;
use super::{apply_auth, RemoteFile};

/// How much of a body one read takes.
const READ_BYTES: usize = 64 * 1024;
/// How many bytes pass between two progress lines.
const PROGRESS_BYTES: u64 = 8 * 1024 * 1024;
/// How many hex digits of the remote file's sha256 name its partial.
const PARTIAL_SHA_DIGITS: usize = 16;

/// Resumable download into `dest`. Uses a partial file + `Range`, and verifies the length
/// and the sha256 when they are known.
pub fn download_resumable(remote: &RemoteFile, dest: &Path) -> Result<PathBuf> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let _running = lock(dest)?;
    // Asked under the lock: a pull that just ended may have put it there.
    if is_present(remote, dest)? {
        eprintln!("already present {}", dest.display());
        return Ok(dest.to_path_buf());
    }
    // What is already on disk is hashed before the request, so the server never waits on it.
    let mut partial = Partial::open(partial_path(remote, dest), remote.size)?;
    if partial.held == 0 || remote.size != Some(partial.held) {
        partial.fetch(remote)?;
    }
    partial.promote(dest, remote.sha256.as_deref())?;
    Ok(dest.to_path_buf())
}

/// The exclusive lock of a pull into `dest`, held until it is dropped (or the process
/// ends). It is on a file beside `dest` that stays there: removing it would let a third
/// pull lock a new file while a second still waits on the old one.
fn lock(dest: &Path) -> Result<File> {
    let mut path = dest.as_os_str().to_owned();
    path.push(".lock");
    let path = PathBuf::from(path);
    let context = || format!("lock {}", path.display());
    let file = File::options().write(true).create(true).truncate(false).open(&path).with_context(context)?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => bail!("another bfi pull of this file is running ({})", dest.display()),
        Err(TryLockError::Error(e)) => Err(e).with_context(context),
    }
}

/// Whether `dest` already holds the remote file: its size, then its sha256 when known.
fn is_present(remote: &RemoteFile, dest: &Path) -> Result<bool> {
    let Some(size) = remote.size else { return Ok(false) };
    if !dest.exists() || dest.metadata()?.len() != size {
        return Ok(false);
    }
    let Some(want) = remote.sha256.as_deref() else { return Ok(true) };
    let got = digest_file(dest, &DigestAlg::Sha256).with_context(|| format!("sha256 {}", dest.display()))?;
    Ok(hashes_equal(&got, want))
}

/// Where the unfinished download sits. The start of the sha256, when known, is in its name:
/// a file replaced on the server under the same name never resumes the old one's bytes.
fn partial_path(remote: &RemoteFile, dest: &Path) -> PathBuf {
    let sha = remote.sha256.as_deref().map(bare_hex).unwrap_or_default();
    let digits: String = sha.chars().filter(char::is_ascii_hexdigit).take(PARTIAL_SHA_DIGITS).collect();
    let dot = if digits.is_empty() { "" } else { "." };
    dest.with_extension(format!("{}{dot}gguf.partial", digits.to_ascii_lowercase()))
}

/// An unfinished download: its open file, and the running sha256 of what it holds.
struct Partial {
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
        let read = sha.update_from((&file).take(held)).with_context(|| format!("sha256 {}", path.display()))?;
        if read != held {
            bail!("{} held {held} bytes and now {read}: another program is changing it", path.display());
        }
        Ok(Self { path, file, held, sha })
    }

    /// Download the rest of `remote`.
    fn fetch(&mut self, remote: &RemoteFile) -> Result<()> {
        let mut req = apply_auth(ureq::get(&remote.url));
        if self.held > 0 {
            req = req.set("Range", &format!("bytes={}-", self.held));
            eprintln!("resuming {} at byte {}", remote.path, self.held);
        } else {
            eprintln!("downloading {}", remote.path);
        }
        let resp = req.call().map_err(|e| anyhow!("download {}: {e}", remote.url))?;
        if self.held > 0 && resp.status() == 200 {
            // Server ignored Range: this is the file from its start.
            self.held = 0;
            self.sha = Digester::new(&DigestAlg::Sha256)?;
        } else if self.held > 0 {
            check_partial(&resp, self.held).with_context(|| format!("resume {}", remote.url))?;
        }
        self.receive(resp.into_reader(), remote.size).with_context(|| format!("download {}", remote.url))?;
        // A body cut short stays as the partial the next pull resumes; it is not corrupt.
        if let Some(total) = remote.size.filter(|total| self.held != *total) {
            bail!("download {} ended at {} of {total} bytes; pull again to resume it", remote.url, self.held);
        }
        Ok(())
    }

    /// Write `body` behind what is held, hashing it. One that goes past `total` is refused
    /// where it does, and not read on.
    fn receive(&mut self, mut body: impl Read, total: Option<u64>) -> Result<()> {
        self.file.set_len(self.held)?;
        self.file.seek(SeekFrom::Start(self.held))?;
        let mut buf = [0u8; READ_BYTES];
        loop {
            let n = match body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            let held = self.held + n as u64;
            if let Some(total) = total.filter(|total| held > *total) {
                bail!("the server sent more than the file's {total} bytes");
            }
            self.file.write_all(&buf[..n])?;
            self.sha.update(&buf[..n]);
            self.held = held;
            if let Some(total) = total.filter(|_| held % PROGRESS_BYTES < READ_BYTES as u64) {
                eprint!("\r{:.1}%  {held} / {total}", (held as f64 / total as f64) * 100.0);
            }
        }
        eprintln!();
        Ok(())
    }

    /// Give the finished file its name, `dest`, when it is the file wanted. One with another
    /// sha256 is removed: resuming it could only fail the same way at every pull. The rename
    /// replaces an older `dest`, which stays as it is when anything here fails.
    fn promote(self, dest: &Path, want: Option<&str>) -> Result<()> {
        let Self { path, file, held, sha } = self;
        let len = file.metadata()?.len();
        if len != held {
            bail!("{} is {len} bytes, {held} were downloaded: another program is changing it", path.display());
        }
        let got = sha.finish();
        if let Some(want) = want.filter(|want| !hashes_equal(&got, want)) {
            drop(file);
            fs::remove_file(&path).with_context(|| format!("remove the corrupt {}", path.display()))?;
            bail!("sha256 mismatch for {}: got {got}, expected {want}; pull again to restart it", dest.display());
        }
        file.sync_all().with_context(|| format!("sync {}", path.display()))?;
        drop(file);
        fs::rename(&path, dest).with_context(|| format!("rename {} to {}", path.display(), dest.display()))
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
