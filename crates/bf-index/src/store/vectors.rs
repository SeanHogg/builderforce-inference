//! The vectors of the chunks: one set per embedding recipe (a fingerprint), side by side
//! in the index file, so that two builds with different recipes share the text index and
//! never see each other's vectors.
//!
//! Releases up to 2026.12.23 kept one set in `chunks.embedding`, and one of them may have
//! this file open now. That column is theirs: nothing here reads it or writes a vector to
//! it, and a vector they write is never searched. It is emptied when it has been
//! unwanted for as long as an unused recipe.
//!
//! A chunk's id is reused after the chunk is gone, so every vector carries the hash of
//! the text it was made from and is only valid for a chunk with that text. The trigger
//! that deletes a chunk's vectors with it is a clean-up, not the guard.
//!
//! `chunks.hash` keeps the hash of the chunk's own text, so that reading the vectors
//! compares two stored values. An old release leaves none in the rows it writes, which are
//! then hashed when they are read, and it never changes a text in place; a trigger empties
//! the hash should anything do so. A search hashes the texts of its candidates again.

use super::{chunk_row, ChunkRow, Store};
use crate::embed;
use anyhow::Result;
use rusqlite::{params, TransactionBehavior};

/// How long a recipe that no build uses keeps its vectors: a user who goes back to an
/// older release within this time finds them.
pub const KEEP_UNUSED_SECS: i64 = 14 * 24 * 3600;

/// When this file was first seen with vectors in `chunks.embedding`.
const LEGACY_SINCE: &str = "legacy_vectors_since";

/// The hash of what a chunk is embedded as.
pub type TextHash = [u8; 32];

/// A vector and the chunk it belongs to.
pub struct Vector {
    pub chunk: i64,
    pub path: String,
    pub hash: TextHash,
    pub values: Vec<f32>,
}

impl ChunkRow {
    pub fn embedding_text(&self) -> String {
        embed::chunk_embedding_text(&self.path, self.symbol.as_deref(), &self.text)
    }

    pub fn embedding_hash(&self) -> TextHash {
        text_hash(&self.path, self.symbol.as_deref(), &self.text)
    }
}

/// The hash of what a chunk with this path, symbol and text is embedded as.
pub(super) fn text_hash(path: &str, symbol: Option<&str>, text: &str) -> TextHash {
    *blake3::hash(embed::chunk_embedding_text(path, symbol, text).as_bytes()).as_bytes()
}

impl Store {
    /// Runs on every open: a build that drops `chunks` drops the triggers and the hashes.
    pub(super) fn create_vectors(&self) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let hashed = "SELECT EXISTS(SELECT 1 FROM pragma_table_info('chunks') WHERE name = 'hash')";
        if !tx.query_row(hashed, [], |r| r.get::<_, bool>(0))? {
            tx.execute_batch("ALTER TABLE chunks ADD COLUMN hash BLOB")?;
        }
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS recipes(
                id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL UNIQUE, used_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS vectors(
                recipe INTEGER NOT NULL, chunk INTEGER NOT NULL, hash BLOB NOT NULL, embedding BLOB NOT NULL,
                PRIMARY KEY(recipe, chunk));
             CREATE INDEX IF NOT EXISTS vectors_chunk ON vectors(chunk);
             CREATE TRIGGER IF NOT EXISTS chunks_delete_vectors AFTER DELETE ON chunks BEGIN
                DELETE FROM vectors WHERE chunk = old.id;
             END;
             CREATE TRIGGER IF NOT EXISTS chunks_change_hash AFTER UPDATE OF path, symbol, text ON chunks BEGIN
                UPDATE chunks SET hash = NULL WHERE id = new.id;
             END;",
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Record that `fingerprint` is in use at `now`. A later date is left as it is: it
    /// says that the clock went back, which [`Store::clocks_agree`] acts on.
    pub fn use_recipe(&self, fingerprint: &str, now: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO recipes(fingerprint, used_at) VALUES(?1, ?2)
             ON CONFLICT(fingerprint) DO UPDATE SET used_at=MAX(used_at, excluded.used_at)",
            params![fingerprint, now],
        )?;
        Ok(())
    }

    pub fn embedded(&self, fingerprint: &str) -> Result<usize> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM recipes r JOIN vectors v ON v.recipe = r.id JOIN chunks c ON c.id = v.chunk
             WHERE r.fingerprint = ?1",
            [fingerprint],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// Chunks with no vector under `fingerprint`, oldest first, for the background embedder.
    pub fn unembedded(&self, fingerprint: &str, limit: usize) -> Result<Vec<ChunkRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path, start_line, end_line, symbol, kind, text FROM chunks c
             WHERE NOT EXISTS (SELECT 1 FROM vectors v
                WHERE v.recipe = (SELECT id FROM recipes WHERE fingerprint = ?1) AND v.chunk = c.id)
             ORDER BY id LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fingerprint, limit as i64], chunk_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Store the vectors of `rows` under `fingerprint`. A chunk that changed since it was
    /// read is left without one. Returns how many were stored.
    pub fn set_embeddings(&mut self, fingerprint: &str, rows: &[(ChunkRow, Vec<f32>)], now: i64) -> Result<usize> {
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("INSERT OR IGNORE INTO recipes(fingerprint, used_at) VALUES(?1, ?2)", params![fingerprint, now])?;
        let mut stored = 0;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO vectors(recipe, chunk, hash, embedding)
                 SELECT r.id, c.id, ?5, ?6 FROM recipes r, chunks c
                 WHERE r.fingerprint = ?1 AND c.id = ?2 AND c.path = ?3 AND c.symbol IS ?4 AND c.text = ?7",
            )?;
            for (c, v) in rows {
                let hash = c.embedding_hash();
                stored += stmt.execute(params![fingerprint, c.id, c.path, c.symbol, hash, embed::to_blob(v), c.text])?;
            }
        }
        tx.commit()?;
        Ok(stored)
    }

    /// Every vector under `fingerprint` that was made from its chunk's present text.
    pub fn vectors(&self, fingerprint: &str) -> Result<Vec<Vector>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.path, c.hash, v.hash, v.embedding,
                CASE WHEN c.hash IS NULL THEN c.symbol END, CASE WHEN c.hash IS NULL THEN c.text END
             FROM recipes r JOIN vectors v ON v.recipe = r.id JOIN chunks c ON c.id = v.chunk
             WHERE r.fingerprint = ?1",
        )?;
        let mut rows = stmt.query([fingerprint])?;
        let mut out = Vec::new();
        while let Some(r) = rows.next()? {
            let path: String = r.get(1)?;
            let hash = match r.get::<_, Option<TextHash>>(2)? {
                Some(hash) => hash,
                None => text_hash(&path, r.get::<_, Option<String>>(5)?.as_deref(), &r.get::<_, String>(6)?),
            };
            if r.get_ref(3)?.as_blob()? == hash {
                let values = embed::from_blob(r.get_ref(4)?.as_blob()?);
                out.push(Vector { chunk: r.get(0)?, path, hash, values });
            }
        }
        Ok(out)
    }

    /// Bring up to `limit` chunks with an id over `after` in order: hash those that an old
    /// release wrote, and delete their vectors under `fingerprint` that were made from
    /// another text, so that [`Store::unembedded`] lists them. Returns the last id; `None`
    /// when there was no chunk left.
    pub fn check_vectors(&mut self, fingerprint: &str, after: i64, limit: usize) -> Result<Option<i64>> {
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let last: Option<i64> = tx.query_row(
            "SELECT MAX(id) FROM (SELECT id FROM chunks WHERE id > ?1 ORDER BY id LIMIT ?2)",
            params![after, limit as i64],
            |r| r.get(0),
        )?;
        if let Some(last) = last {
            let unhashed: Vec<ChunkRow> = {
                let mut stmt = tx.prepare(
                    "SELECT id, path, start_line, end_line, symbol, kind, text FROM chunks
                     WHERE id > ?1 AND id <= ?2 AND hash IS NULL",
                )?;
                let rows = stmt.query_map([after, last], chunk_row)?;
                rows.collect::<Result<_, _>>()?
            };
            for c in unhashed {
                tx.execute("UPDATE chunks SET hash = ?2 WHERE id = ?1", params![c.id, c.embedding_hash()])?;
            }
            tx.execute(
                "DELETE FROM vectors WHERE rowid IN
                    (SELECT v.rowid FROM recipes r JOIN vectors v ON v.recipe = r.id JOIN chunks c ON c.id = v.chunk
                     WHERE r.fingerprint = ?1 AND v.chunk > ?2 AND v.chunk <= ?3 AND v.hash <> c.hash)",
                params![fingerprint, after, last],
            )?;
        }
        tx.commit()?;
        Ok(last)
    }

    /// Whether no recorded date lies after `now`. One that does means that the clock was or
    /// is wrong, so no age can be trusted: it becomes `now`, and starts to count again.
    pub fn clocks_agree(&self, now: i64) -> Result<bool> {
        let mut future = self.conn.execute("UPDATE recipes SET used_at = ?1 WHERE used_at > ?1", [now])?;
        future += self.conn.execute(
            "UPDATE meta SET value = ?1 WHERE key = ?2 AND CAST(value AS INTEGER) > ?1",
            params![now, LEGACY_SINCE],
        )?;
        Ok(future == 0)
    }

    /// Delete up to `limit` vectors that belong to no chunk, or to a recipe that was last
    /// used over [`KEEP_UNUSED_SECS`] before `now`. The age is read in the statement that
    /// deletes, so a build that has just opened the file keeps its vectors.
    pub fn delete_unused_vectors(&self, now: i64, limit: usize) -> Result<usize> {
        let limit = limit as i64;
        let orphans = self.conn.execute(
            "DELETE FROM vectors WHERE rowid IN
                (SELECT v.rowid FROM vectors v WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.id = v.chunk) LIMIT ?1)",
            [limit],
        )?;
        let unused = self.conn.execute(
            "DELETE FROM vectors WHERE rowid IN
                (SELECT v.rowid FROM recipes r JOIN vectors v ON v.recipe = r.id WHERE r.used_at < ?1 LIMIT ?2)",
            params![now - KEEP_UNUSED_SECS, limit],
        )?;
        Ok(orphans + unused)
    }

    /// Whether `chunks.embedding` is due to be emptied. The first call that finds vectors
    /// there starts the time that an older release has to come back for them.
    pub fn legacy_vectors_expired(&self, now: i64) -> Result<bool> {
        if let Some(since) = self.meta(LEGACY_SINCE)?.and_then(|v| v.parse::<i64>().ok()) {
            return Ok(since < now - KEEP_UNUSED_SECS);
        }
        let any = "SELECT EXISTS(SELECT 1 FROM chunks WHERE embedding IS NOT NULL)";
        if self.conn.query_row(any, [], |r| r.get(0))? {
            self.set_meta(LEGACY_SINCE, &now.to_string())?;
        }
        Ok(false)
    }

    /// Empty `chunks.embedding` in up to `limit` chunks with an id over `after`. Returns the
    /// last of them; `None` when there was none left, which also ends the time that ran.
    pub fn delete_legacy_vectors(&self, after: i64, limit: usize) -> Result<Option<i64>> {
        let last: Option<i64> = self.conn.query_row(
            "SELECT MAX(id) FROM (SELECT id FROM chunks WHERE id > ?1 AND embedding IS NOT NULL ORDER BY id LIMIT ?2)",
            params![after, limit as i64],
            |r| r.get(0),
        )?;
        match last {
            Some(last) => self.conn.execute(
                "UPDATE chunks SET embedding = NULL WHERE id > ?1 AND id <= ?2 AND embedding IS NOT NULL",
                [after, last],
            )?,
            None => self.conn.execute("DELETE FROM meta WHERE key = ?1", [LEGACY_SINCE])?,
        };
        Ok(last)
    }
}

#[cfg(test)]
#[path = "vectors_tests.rs"]
mod tests;
