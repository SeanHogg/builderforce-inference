//! Markers nobody will look at again: an attempt did not end, and then its key changed (a new
//! driver, a new bfi).

use std::fs::{self, DirEntry, File, TryLockError};
use std::io::{self, ErrorKind};
use std::path::Path;
use std::time::Duration;

use super::key::DeviceKey;

const OLD: Duration = Duration::from_secs(30 * 24 * 60 * 60);
/// The directory is the user's, and holds other services' files too.
const MAX_LOOKED_AT: usize = 1000;

/// Removes the markers beside `cache_file` that no process holds, that are older than 30 days
/// and whose key is not `known`. Only under the cache's lock. What fails is reported, and
/// tried again at the next change.
pub(super) fn remove_orphans(cache_file: &Path, known: impl Fn(&str) -> bool) {
    let Some(stem) = cache_file.file_stem().and_then(|stem| stem.to_str()) else { return };
    let dir = cache_file.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return report(dir, &e),
    };
    for entry in entries.take(MAX_LOOKED_AT) {
        let removed = entry.and_then(|entry| {
            let name = entry.file_name();
            match name.to_str().and_then(|name| key_in(name, stem)) {
                Some(key) if !known(key) => remove_old(&entry),
                _ => Ok(()),
            }
        });
        if let Err(e) = removed {
            report(dir, &e);
        }
    }
}

fn report(dir: &Path, error: &io::Error) {
    eprintln!("bfi: old GPU markers in {} are not removed: {error}", dir.display());
}

/// The key in a marker's name, `<stem>.<key>.gpu`.
fn key_in<'a>(name: &'a str, stem: &str) -> Option<&'a str> {
    let key = name.strip_prefix(stem)?.strip_prefix('.')?.strip_suffix(".gpu")?;
    DeviceKey::is_digest(key).then_some(key)
}

fn remove_old(entry: &DirEntry) -> io::Result<()> {
    let meta = entry.metadata()?;
    // A time in the future is not old.
    if !meta.is_file() || !meta.modified()?.elapsed().is_ok_and(|age| age > OLD) {
        return Ok(());
    }
    let file = match File::options().read(true).write(true).open(entry.path()) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        file => file?,
    };
    match file.try_lock() {
        // Removed while locked, so no process can have begun to use it.
        Ok(()) => fs::remove_file(entry.path()),
        Err(TryLockError::WouldBlock) => Ok(()),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use std::time::SystemTime;

    use super::*;
    use crate::device_choice::fakes::{cache_in, key};

    #[test]
    fn regression_only_old_free_markers_of_unknown_keys_go() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(&dir);
        let old = |path: &Path| {
            let file = File::options().create(true).truncate(false).write(true).open(path).unwrap();
            file.set_modified(SystemTime::now() - OLD - Duration::from_secs(60)).unwrap();
            file
        };
        let marker = |model: &str| cache.marker_path(&key(model));
        let digest = key("x").as_str().to_string();

        let gone = marker("orphan");
        old(&gone);
        let kept = [
            marker("known"),
            cache.marker_path(&DeviceKey::adapter()),
            dir.path().join(format!("other.{digest}.gpu")),
            dir.path().join(format!("device-choice.{digest}.gpus")),
            dir.path().join(format!("device-choice.{}.gpu", &digest[1..])),
            dir.path().join(format!("device-choice.{}.gpu", digest.to_uppercase())),
        ];
        for path in &kept {
            old(path);
        }
        let held = old(&marker("held"));
        held.lock().unwrap();
        fs::write(marker("young"), "0 1").unwrap();

        cache.mark_failed(&key("known"), "full").unwrap();
        assert!(!gone.exists());
        for path in kept.iter().chain([&marker("held"), &marker("young")]) {
            assert!(path.exists(), "{}", path.display());
        }
    }
}
