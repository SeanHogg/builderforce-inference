//! Which stored vectors no build wants any more, and the space they leave.
//!
//! Ages are counted in observed time, not read off the clock: every round of the clean-up
//! adds the time since the round before, and at most [`LONGEST_GAP_SECS`] of it. A clock
//! that was wrong for a while, a jump, or a machine that slept for weeks moves no recipe
//! closer to its end by more than that.

use super::Store;
use anyhow::Result;
use rusqlite::{params, Params, Transaction, TransactionBehavior};
use std::path::Path;
use std::time::Duration;

/// How long a recipe that no build uses keeps its vectors: a user who goes back to an
/// older release within this time finds them.
pub const KEEP_UNUSED_SECS: i64 = 14 * 24 * 3600;

/// The most that one round counts. Over a night, so that an app opened every day counts
/// all of its days.
pub const LONGEST_GAP_SECS: i64 = 36 * 3600;

/// The time counted so far, and the clock at the last round.
pub(super) const OBSERVED: &str = "vectors_observed_secs";
const LAST_ROUND: &str = "vectors_last_round";
/// What the old releases' column held when it last changed, and the observed time then.
const LEGACY_MARK: &str = "legacy_vectors_mark";
const LEGACY_SINCE: &str = "legacy_vectors_since";

/// How long a vacuum waits for another process that writes.
const VACUUM_WAIT: Duration = Duration::from_secs(5);
/// What `PRAGMA auto_vacuum` reads in a file that can give its pages back in steps.
const INCREMENTAL: i64 = 2;

pub struct Round {
    /// The observed time, now.
    pub observed: i64,
    /// Whether the clock moved as it does between two rounds. When it did not, nothing
    /// should be deleted this time.
    pub usual: bool,
}

pub struct Space {
    pub free_bytes: u64,
    pub total_bytes: u64,
    /// Whether [`Store::free_pages`] can give it back. Only a whole vacuum can, in a file
    /// that an old release made.
    pub in_steps: bool,
}

impl Store {
    /// Count the time since the last round, by the clock's `now`.
    pub fn observe(&self, now: i64) -> Result<Round> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let gap = now - self.number(LAST_ROUND)?.unwrap_or(now);
        let observed = self.number(OBSERVED)?.unwrap_or(0) + gap.clamp(0, LONGEST_GAP_SECS);
        self.set_meta(LAST_ROUND, &now.to_string())?;
        self.set_meta(OBSERVED, &observed.to_string())?;
        tx.commit()?;
        Ok(Round { observed, usual: (0..=LONGEST_GAP_SECS).contains(&gap) })
    }

    fn number(&self, key: &str) -> Result<Option<i64>> {
        Ok(self.meta(key)?.and_then(|v| v.parse().ok()))
    }

    /// Of the `limit` vectors that follow chunk `after`, delete those whose chunk is gone.
    /// Returns the last chunk looked at and how many were deleted; `None` at the end.
    pub fn delete_orphans(&self, after: i64, limit: usize) -> Result<Option<(i64, usize)>> {
        let last: Option<i64> = self.ask(
            "SELECT MAX(chunk) FROM (SELECT chunk FROM vectors WHERE chunk > ?1 ORDER BY chunk LIMIT ?2)",
            params![after, limit as i64],
        )?;
        let Some(last) = last else { return Ok(None) };
        let any = "SELECT EXISTS(SELECT 1 FROM vectors v WHERE v.chunk > ?1 AND v.chunk <= ?2
                    AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.id = v.chunk))";
        if self.ask(any, [after, last])? == Some(0) {
            return Ok(Some((last, 0)));
        }
        let deleted = self.run(
            "DELETE FROM vectors WHERE chunk > ?1 AND chunk <= ?2
                AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.id = vectors.chunk)",
            [after, last],
        )?;
        Ok(Some((last, deleted)))
    }

    /// The recipes last used over [`KEEP_UNUSED_SECS`] before `observed`.
    pub fn unused_recipes(&self, observed: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare("SELECT id FROM recipes WHERE used_at < ?1")?;
        let rows = stmt.query_map([observed - KEEP_UNUSED_SECS], |r| r.get(0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Delete up to `limit` vectors of `recipe`, if it is still unused: the age is read in
    /// the statement that deletes, so a build that has just opened the file keeps the rest.
    pub fn delete_unused(&self, recipe: i64, observed: i64, limit: usize) -> Result<usize> {
        self.run(
            "DELETE FROM vectors WHERE rowid IN
                (SELECT rowid FROM vectors
                 WHERE recipe = (SELECT id FROM recipes WHERE id = ?1 AND used_at < ?2) LIMIT ?3)",
            params![recipe, observed - KEEP_UNUSED_SECS, limit as i64],
        )
    }

    /// Whether the old releases' column has stayed as it is for [`KEEP_UNUSED_SECS`]. Each
    /// change of it starts the time again. An old release that is open and embeds nothing
    /// in all that time cannot be told from none: it finds the column empty, ranks by
    /// keywords, and fills it again after the next change of a file.
    pub fn legacy_vectors_expired(&self, observed: i64) -> Result<bool> {
        let (count, highest): (i64, Option<i64>) = self.conn.query_row(
            "SELECT COUNT(*), MAX(id) FROM chunks WHERE embedding IS NOT NULL",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let mark = format!("{count}:{}", highest.unwrap_or(0));
        if self.meta(LEGACY_MARK)?.as_deref() != Some(mark.as_str()) {
            self.set_meta(LEGACY_MARK, &mark)?;
            self.set_meta(LEGACY_SINCE, &observed.to_string())?;
        }
        Ok(count > 0 && self.number(LEGACY_SINCE)?.is_some_and(|since| since < observed - KEEP_UNUSED_SECS))
    }

    /// Empty the old releases' column in up to `limit` chunks with an id over `after`.
    /// Returns the last of them; `None` when there was none left.
    pub fn delete_legacy_vectors(&self, after: i64, limit: usize) -> Result<Option<i64>> {
        let last = self.ask(
            "SELECT MAX(id) FROM (SELECT id FROM chunks WHERE id > ?1 AND embedding IS NOT NULL ORDER BY id LIMIT ?2)",
            params![after, limit as i64],
        )?;
        if let Some(last) = last {
            self.run(
                "UPDATE chunks SET embedding = NULL WHERE id > ?1 AND id <= ?2 AND embedding IS NOT NULL",
                [after, last],
            )?;
        }
        Ok(last)
    }

    pub fn space(&self) -> Result<Space> {
        let read = |name: &str| self.conn.query_row(&format!("PRAGMA {name}"), [], |r| r.get::<_, i64>(0));
        let page = read("page_size")? as u64;
        Ok(Space {
            free_bytes: read("freelist_count")? as u64 * page,
            total_bytes: read("page_count")? as u64 * page,
            in_steps: read("auto_vacuum")? == INCREMENTAL,
        })
    }

    /// Give up to `limit` free pages back in one short write. Returns how many went.
    pub fn free_pages(&self, limit: usize) -> Result<usize> {
        let mut stmt = self.conn.prepare(&format!("PRAGMA incremental_vacuum({limit})"))?;
        let mut rows = stmt.query([])?;
        // SQLite frees one page for each row that is asked for.
        let mut freed = 0;
        while rows.next()?.is_some() {
            freed += 1;
        }
        Ok(freed)
    }

    /// Write the file at `path` anew without its free pages, over a connection of its own:
    /// this process goes on reading. Nobody can write meanwhile. From then on the file can
    /// give its pages back in steps.
    pub fn vacuum(path: &Path) -> Result<()> {
        let conn = rusqlite::Connection::open(path)?;
        conn.busy_timeout(VACUUM_WAIT)?;
        conn.execute_batch("PRAGMA auto_vacuum=INCREMENTAL; VACUUM")?;
        write_log_back(&conn)
    }

    /// The file itself shrinks when the log is written back.
    pub fn write_log_back(&self) -> Result<()> {
        write_log_back(&self.conn)
    }

    /// The one number that `sql` gives.
    fn ask(&self, sql: &str, params: impl Params) -> Result<Option<i64>> {
        let mut stmt = self.conn.prepare_cached(sql)?;
        let value = stmt.query_row(params, |r| r.get(0))?;
        self.count_steps(&stmt);
        Ok(value)
    }

    fn run(&self, sql: &str, params: impl Params) -> Result<usize> {
        let mut stmt = self.conn.prepare_cached(sql)?;
        let changed = stmt.execute(params)?;
        self.count_steps(&stmt);
        Ok(changed)
    }

    /// The work that SQLite did, for the tests: it does not depend on the machine.
    #[cfg(test)]
    fn count_steps(&self, stmt: &rusqlite::Statement) {
        self.steps.set(self.steps.get() + i64::from(stmt.reset_status(rusqlite::StatementStatus::VmStep)));
    }

    #[cfg(not(test))]
    fn count_steps(&self, _: &rusqlite::Statement) {}
}

/// Write the log to the file, and then empty the log. The first part lets others write
/// meanwhile; the second does not, and has next to nothing left to copy. A process that is
/// reading puts either off.
fn write_log_back(conn: &rusqlite::Connection) -> Result<()> {
    for mode in ["PASSIVE", "TRUNCATE"] {
        conn.query_row(&format!("PRAGMA wal_checkpoint({mode})"), [], |_| Ok(()))?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "clean_up_tests.rs"]
mod tests;
