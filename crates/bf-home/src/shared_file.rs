//! A small file that several processes change: taking turns, and replacing it whole.

use std::fs::{self, File, TryLockError};
use std::io::{self, ErrorKind, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const LOCK_POLL: Duration = Duration::from_millis(5);

/// `file`, locked for this handle alone until it is closed. `TimedOut` when another process,
/// or another thread, still holds it after `wait`. Lock a file of its own, since the shared
/// one is replaced.
pub fn lock_within(file: File, wait: Duration) -> io::Result<File> {
    let started = Instant::now();
    while let Err(refused) = file.try_lock() {
        match refused {
            TryLockError::Error(e) => return Err(e),
            TryLockError::WouldBlock if started.elapsed() >= wait => {
                return Err(io::Error::new(ErrorKind::TimedOut, "another process does not let go of it"));
            }
            TryLockError::WouldBlock => std::thread::sleep(LOCK_POLL),
        }
    }
    Ok(file)
}

/// Puts `bytes` in place of `target` in one step, readable by this user only on Unix: a
/// reader finds the old file or the new one, never a part, also after a power cut.
/// `temporary` must not exist and must be in the same directory; only a successful exclusive
/// open makes it this call's to clean up.
pub fn replace_file(temporary: &Path, target: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(temporary)?;
    let written = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| fs::rename(temporary, target));
    if result.is_err() {
        // The failure above is the one to report.
        let _ = fs::remove_file(temporary);
    }
    result
}

/// Removes the file `path`, if there is one.
pub fn remove_if_there(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        removed => removed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_lock_refuses_a_second_handle_until_it_is_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.lock");
        let open = || File::options().create(true).truncate(false).write(true).open(&path).unwrap();
        let held = lock_within(open(), Duration::ZERO).unwrap();
        assert_eq!(lock_within(open(), Duration::from_millis(10)).unwrap_err().kind(), ErrorKind::TimedOut);
        drop(held);
        lock_within(open(), Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn a_failed_replacement_leaves_the_old_file_and_no_temporary_one() {
        let dir = tempfile::tempdir().unwrap();
        let (temporary, target) = (dir.path().join("x.tmp"), dir.path().join("x.json"));
        fs::write(&target, b"old").unwrap();
        fs::write(&temporary, b"another writer's").unwrap();
        assert_eq!(replace_file(&temporary, &target, b"new").unwrap_err().kind(), ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&temporary).unwrap(), b"another writer's");
        assert_eq!(fs::read(&target).unwrap(), b"old");
        remove_if_there(&temporary).unwrap();

        // A directory cannot be replaced by a file.
        assert!(replace_file(&temporary, dir.path(), b"new").is_err());
        assert!(!temporary.exists());

        replace_file(&temporary, &target, b"new").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"new");
        assert!(!temporary.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn removing_a_file_that_is_not_there_is_no_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x");
        fs::write(&path, b"x").unwrap();
        remove_if_there(&path).unwrap();
        remove_if_there(&path).unwrap();
        assert!(remove_if_there(dir.path()).is_err() && dir.path().is_dir());
    }
}
