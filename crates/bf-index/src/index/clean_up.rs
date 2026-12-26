//! The clean-up of the index file: vectors that no build uses, a batch at a time, and then
//! the space they leave.

use super::{now, Index, Phase};
use crate::store::Store;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Vectors deleted in one transaction (2 MB of Bonsai 4B's), and the pause after it, in
/// which a search or another process gets its turn.
const BATCH: usize = 200;
const PAUSE: Duration = Duration::from_millis(20);
/// Vectors looked at in one go for a chunk that is gone, and the pause after that.
const LOOK: usize = 500;
const LOOK_PAUSE: Duration = Duration::from_millis(1);

/// Pages given back in one transaction (2 MB); [`PAUSE`] follows.
const FREE_PAGES: usize = 500;
/// The largest file that is vacuumed as a whole. Nobody can write to it meanwhile, and an old
/// release gives its scan up after waiting 5 seconds; 126 MB took 0.8 s on a CI runner.
pub(super) const WHOLE_VACUUM_BYTES: u64 = 128 << 20;

/// What one clean-up did.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct CleanUp {
    pub deleted: usize,
    /// Whether the file gave space back.
    pub vacuumed: bool,
}

impl Index {
    /// Say that this index's recipe is in use, and delete the vectors that no build has
    /// used for a while. A service that stays open calls this now and then. An index
    /// without a recipe deletes nothing: it cannot say which vectors are its own.
    pub fn clean_up(&self) -> Result<CleanUp> {
        self.clean_up_with(now(), free_disk_space)
    }

    #[cfg(test)]
    pub(crate) fn clean_up_at(&self, now: i64) -> Result<CleanUp> {
        self.clean_up_with(now, free_disk_space)
    }

    fn clean_up_with(&self, now: i64, free_disk_space: impl Fn(&Path) -> Result<u64>) -> Result<CleanUp> {
        let mut done = CleanUp::default();
        if self.is_closed() {
            return Ok(done);
        }
        let Some(recipe) = self.find_recipe()? else { return Ok(done) };
        let round = {
            let store = self.store.lock().unwrap();
            let round = store.observe(now)?;
            store.use_recipe(recipe)?;
            round
        };
        if round.usual {
            done.deleted = self.delete_orphans()? + self.delete_unused(round.observed)?;
            self.delete_legacy(round.observed)?;
        }
        if self.is_closed() {
            return Ok(done);
        }
        let alone = self.alone()?;
        done.vacuumed = self.give_space_back(alone, free_disk_space)?;
        Ok(done)
    }

    /// Whether no other process has indexed or embedded since this was asked last. Another
    /// one's clean-ups write too, so a write alone does not say so: then the contents do.
    fn alone(&self) -> Result<bool> {
        let (version, contents) = {
            let store = self.store.lock().unwrap();
            (store.data_version()?, store.contents()?)
        };
        let mut cleaned = self.cleaned.lock().unwrap();
        let alone = cleaned.as_ref().is_some_and(|(v, c)| *v == version || *c == contents);
        *cleaned = Some((version, contents));
        Ok(alone)
    }

    fn delete_orphans(&self) -> Result<usize> {
        let (mut after, mut deleted) = (i64::MIN, 0);
        while !self.is_closed() {
            let looked = self.store.lock().unwrap().delete_orphans(after, LOOK)?;
            let Some((last, n)) = looked else { break };
            after = last;
            deleted += n;
            std::thread::sleep(if n > 0 { PAUSE } else { LOOK_PAUSE });
        }
        Ok(deleted)
    }

    fn delete_unused(&self, observed: i64) -> Result<usize> {
        let mut deleted = 0;
        let recipes = self.store.lock().unwrap().unused_recipes(observed)?;
        for recipe in recipes {
            while !self.is_closed() {
                let n = self.store.lock().unwrap().delete_unused(recipe, observed, BATCH)?;
                if n == 0 {
                    break;
                }
                deleted += n;
                std::thread::sleep(PAUSE);
            }
        }
        Ok(deleted)
    }

    fn delete_legacy(&self, observed: i64) -> Result<()> {
        if !self.store.lock().unwrap().legacy_vectors_expired(observed)? {
            return Ok(());
        }
        let mut after = i64::MIN;
        while !self.is_closed() {
            let last = self.store.lock().unwrap().delete_legacy_vectors(after, BATCH)?;
            let Some(last) = last else { break };
            after = last;
            std::thread::sleep(PAUSE);
        }
        Ok(())
    }

    /// Give the free pages back when they are over a quarter of the file and the index is
    /// idle. Tried once a round.
    ///
    /// A file that this release made shrinks in steps, whatever its size. One that an old
    /// release made has to be written anew once: only while `alone` (a process that has the
    /// file open and is silent cannot be seen), and only up to [`WHOLE_VACUUM_BYTES`]. A
    /// larger one keeps its free pages, and the next vectors go into them.
    fn give_space_back(&self, alone: bool, free_disk_space: impl Fn(&Path) -> Result<u64>) -> Result<bool> {
        if *self.phase.read().unwrap() != Phase::Ready || self.db.as_os_str().is_empty() {
            return Ok(false);
        }
        let space = self.store.lock().unwrap().space()?;
        if space.free_bytes * 4 <= space.total_bytes {
            return Ok(false);
        }
        if space.in_steps {
            return self.free_in_steps();
        }
        if !alone || space.total_bytes > WHOLE_VACUUM_BYTES {
            return Ok(false);
        }
        let Ok(_w) = self.write_lock.try_lock() else { return Ok(false) };
        // SQLite writes the new file to the temporary directory, then to its log.
        let need = 2 * (space.total_bytes - space.free_bytes);
        for place in [&self.db, &sqlite_temp_dir()] {
            if free_disk_space(place)? <= need {
                let root = self.root.display();
                self.no_room.say(Some(format!("the disk of {} has no room to shrink the index of {root}", place.display())));
                return Ok(false);
            }
        }
        self.no_room.say(None);
        Store::vacuum(&self.db).context("shrinking the index file")?;
        Ok(true)
    }

    fn free_in_steps(&self) -> Result<bool> {
        while !self.is_closed() && self.store.lock().unwrap().free_pages(FREE_PAGES)? == FREE_PAGES {
            std::thread::sleep(PAUSE);
        }
        self.store.lock().unwrap().write_log_back()?;
        Ok(true)
    }
}

/// Where SQLite puts its temporary files.
fn sqlite_temp_dir() -> PathBuf {
    let named = ["SQLITE_TMPDIR", "TMPDIR"].into_iter().filter_map(std::env::var_os).map(PathBuf::from);
    let usual = ["/var/tmp", "/usr/tmp", "/tmp"].map(PathBuf::from);
    let found = if cfg!(unix) { named.chain(usual).find(|dir| dir.is_dir()) } else { None };
    found.unwrap_or_else(std::env::temp_dir)
}

/// The free space of the disk that holds `path`.
fn free_disk_space(path: &Path) -> Result<u64> {
    let path = std::path::absolute(path)?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let holding = disks.list().iter().filter(|d| path.starts_with(d.mount_point()));
    let disk = holding.max_by_key(|d| d.mount_point().as_os_str().len());
    Ok(disk.with_context(|| format!("no disk found for {}", path.display()))?.available_space())
}

#[cfg(test)]
#[path = "clean_up_tests.rs"]
mod tests;
