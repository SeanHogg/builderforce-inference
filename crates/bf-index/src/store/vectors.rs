//! The vectors of the chunks: one set per embedding recipe (a fingerprint), side by side
//! in the index file, so that two builds with different recipes share the text index and
//! never see each other's vectors.
//!
//! Releases up to 2026.12.23 kept one set in `chunks.embedding`, and one of them may have
//! this file open now. That column is theirs: nothing here reads it or writes a vector to
//! it, and a vector they write is never searched. `clean_up` empties it in the end.
//!
//! A chunk's id is reused after the chunk is gone, so every vector carries the hash of
//! the text it was made from and is only valid for a chunk with that text. The trigger
//! that deletes a chunk's vectors with it is a clean-up, not the guard.
//!
//! `chunks.hash` keeps the hash of the chunk's own text, so that reading the vectors
//! compares two stored values. An old release leaves none in the rows it writes, which are
//! then hashed when they are read, and it never changes a text in place; a trigger empties
//! the hash should anything do so. A search hashes the texts of its candidates again.

use super::{chunk_row, clean_up::OBSERVED, ChunkRow, Store};
use crate::embed;
use anyhow::Result;
use rusqlite::{params, Row, TransactionBehavior};

/// The hash of what a chunk is embedded as.
pub type TextHash = [u8; 32];

/// A vector and the chunk it belongs to.
pub struct Vector {
    pub chunk: i64,
    pub path: String,
    pub hash: TextHash,
    pub values: Vec<f32>,
}

/// A chunk beside the hash of the text that its vector was made from.
struct Compared {
    chunk: i64,
    path: String,
    hash: TextHash,
    made_from: TextHash,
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
        // `used_at` is in observed time (`clean_up`).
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

    /// Record that `fingerprint` is in use. Writes nothing when that is on record already:
    /// this is called often, and other processes notice every write.
    pub fn use_recipe(&self, fingerprint: &str) -> Result<()> {
        let now = self.meta(OBSERVED)?.and_then(|v| v.parse().ok()).unwrap_or(0i64);
        let known = "SELECT EXISTS(SELECT 1 FROM recipes WHERE fingerprint = ?1 AND used_at = ?2)";
        if !self.conn.query_row(known, params![fingerprint, now], |r| r.get::<_, bool>(0))? {
            self.conn.execute(
                "INSERT INTO recipes(fingerprint, used_at) VALUES(?1, ?2)
                 ON CONFLICT(fingerprint) DO UPDATE SET used_at = excluded.used_at",
                params![fingerprint, now],
            )?;
        }
        Ok(())
    }

    /// How many vectors `fingerprint` has. One whose chunk went without its trigger counts
    /// until the next clean-up.
    pub fn embedded(&self, fingerprint: &str) -> Result<usize> {
        let count = "SELECT COUNT(*) FROM vectors WHERE recipe = (SELECT id FROM recipes WHERE fingerprint = ?1)";
        Ok(self.conn.query_row(count, [fingerprint], |r| r.get::<_, i64>(0))? as usize)
    }

    /// Chunks with an id over `after` and no vector under `fingerprint`, oldest first, for
    /// the background embedder.
    pub fn unembedded(&self, fingerprint: &str, after: i64, limit: usize) -> Result<Vec<ChunkRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path, start_line, end_line, symbol, kind, text FROM chunks c
             WHERE c.id > ?2 AND NOT EXISTS (SELECT 1 FROM vectors v
                WHERE v.recipe = (SELECT id FROM recipes WHERE fingerprint = ?1) AND v.chunk = c.id)
             ORDER BY id LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![fingerprint, after, limit as i64], chunk_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Store the vectors of `rows` under `fingerprint`, a recipe in use. A chunk that
    /// changed since it was read is left without one. Returns how many were stored.
    pub fn set_embeddings(&mut self, fingerprint: &str, rows: &[(ChunkRow, Vec<f32>)]) -> Result<usize> {
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut stored = 0;
        {
            let mut insert = tx.prepare(
                "INSERT OR REPLACE INTO vectors(recipe, chunk, hash, embedding)
                 SELECT r.id, c.id, ?5, ?6 FROM recipes r, chunks c
                 WHERE r.fingerprint = ?1 AND c.id = ?2 AND c.path = ?3 AND c.symbol IS ?4 AND c.text = ?7",
            )?;
            let mut keep_hash = tx.prepare("UPDATE chunks SET hash = ?2 WHERE id = ?1 AND hash IS NULL")?;
            for (c, v) in rows {
                let hash = c.embedding_hash();
                if insert.execute(params![fingerprint, c.id, c.path, c.symbol, hash, embed::to_blob(v), c.text])? == 1 {
                    keep_hash.execute(params![c.id, hash])?;
                    stored += 1;
                }
            }
        }
        tx.commit()?;
        Ok(stored)
    }

    /// Give `each` up to `limit` (-1: all) of `fingerprint`'s vectors beside their chunks, in
    /// the order of the chunks after `after`. `more` names further columns, from 6 on.
    fn compare(
        &self,
        fingerprint: &str,
        (after, limit): (i64, i64),
        more: &str,
        mut each: impl FnMut(Compared, &Row) -> Result<()>,
    ) -> Result<()> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT c.id, c.path, v.hash, c.hash,
                CASE WHEN c.hash IS NULL THEN c.symbol END, CASE WHEN c.hash IS NULL THEN c.text END {more}
             FROM recipes r JOIN vectors v ON v.recipe = r.id JOIN chunks c ON c.id = v.chunk
             WHERE r.fingerprint = ?1 AND v.chunk > ?2 ORDER BY v.chunk LIMIT ?3"
        ))?;
        let mut rows = stmt.query(params![fingerprint, after, limit])?;
        while let Some(r) = rows.next()? {
            let path: String = r.get(1)?;
            let hash = match r.get(3)? {
                Some(hash) => hash,
                None => text_hash(&path, r.get::<_, Option<String>>(4)?.as_deref(), &r.get::<_, String>(5)?),
            };
            each(Compared { chunk: r.get(0)?, path, hash, made_from: r.get(2)? }, r)?;
        }
        Ok(())
    }

    /// Every vector under `fingerprint` that was made from its chunk's present text.
    pub fn vectors(&self, fingerprint: &str) -> Result<Vec<Vector>> {
        let mut out = Vec::new();
        self.compare(fingerprint, (i64::MIN, -1), ", v.embedding", |c, r| {
            if c.made_from == c.hash {
                let values = embed::from_blob(r.get_ref(6)?.as_blob()?);
                out.push(Vector { chunk: c.chunk, path: c.path, hash: c.hash, values });
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Of the `limit` vectors under `fingerprint` that follow chunk `after`: the last one's
    /// chunk (`None` at the end), and those made from another text than their chunk's, each
    /// with the hash it was made from. Only reads.
    pub fn stale_vectors(&self, fingerprint: &str, after: i64, limit: usize) -> Result<(Option<i64>, Vec<(i64, TextHash)>)> {
        let (mut last, mut stale) = (None, Vec::new());
        self.compare(fingerprint, (after, limit as i64), "", |c, _| {
            last = Some(c.chunk);
            if c.made_from != c.hash {
                stale.push((c.chunk, c.made_from));
            }
            Ok(())
        })?;
        Ok((last, stale))
    }

    /// Delete vectors that [`Store::stale_vectors`] gave, unless one was replaced since.
    pub fn delete_stale_vectors(&mut self, fingerprint: &str, stale: &[(i64, TextHash)]) -> Result<()> {
        let tx = self.conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        for (chunk, made_from) in stale {
            tx.execute(
                "DELETE FROM vectors WHERE recipe = (SELECT id FROM recipes WHERE fingerprint = ?1)
                    AND chunk = ?2 AND hash = ?3",
                params![fingerprint, chunk, made_from],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// A number that is another one after any other connection has changed the file.
    pub fn data_version(&self) -> Result<i64> {
        Ok(self.conn.query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }
}

#[cfg(test)]
#[path = "vectors_tests.rs"]
pub(super) mod tests;
