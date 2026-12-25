//! The index's vectors: the background embedder, the ranking by meaning, and the
//! clean-up of vectors that no build uses any more.

use super::{dense_bucket, now, Index, CANDIDATES};
use crate::embed;
use crate::store::{TextHash, Vector};
use anyhow::{bail, Result};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

const EMBED_BATCH: usize = 64;
/// Chunks compared with their vectors in one go, and the pause that lets a search in.
const CHECK_BATCH: usize = 500;
const CHECK_PAUSE: Duration = Duration::from_millis(1);
/// Vectors deleted in one transaction, and the pause after it: another process waits a few
/// milliseconds for its turn to write, never the seconds after which it would give up.
const CLEAN_UP_BATCH: usize = 200;
const CLEAN_UP_PAUSE: Duration = Duration::from_millis(20);

impl Index {
    /// Embed every chunk still lacking a vector. The store lock is released while the
    /// model runs so searches are never blocked behind an embedding batch.
    pub fn embed_pending(&self) -> Result<usize> {
        let Some(embedder) = self.embedder.clone() else { return Ok(0) };
        let Some(recipe) = &self.recipe else {
            // The model's file could not be read when the index was opened: this gives why.
            embedder.embed(&[String::new()])?;
            bail!("the embedding model had no fingerprint when the index was opened");
        };
        if !self.checked_vectors.swap(true, Ordering::SeqCst) {
            let mut after = i64::MIN;
            loop {
                let last = self.store.lock().unwrap().check_vectors(recipe, after, CHECK_BATCH)?;
                let Some(last) = last else { break };
                after = last;
                std::thread::sleep(CHECK_PAUSE);
            }
        }
        let mut total = 0;
        loop {
            let batch = self.store.lock().unwrap().unembedded(recipe, EMBED_BATCH)?;
            if batch.is_empty() {
                break;
            }
            let texts: Vec<String> = batch.iter().map(|c| c.embedding_text()).collect();
            let vectors = embedder.embed(&texts)?;
            if vectors.len() != batch.len() {
                bail!("the embedder gave {} vectors for {} texts", vectors.len(), batch.len());
            }
            let rows: Vec<_> = batch.into_iter().zip(vectors).collect();
            total += self.store.lock().unwrap().set_embeddings(recipe, &rows, now())?;
            *self.vectors.write().unwrap() = None;
        }
        *self.phase.write().unwrap() = self.settled_phase();
        Ok(total)
    }

    /// [`Index::embed_pending`] for a caller with nobody to give its error to: the error is
    /// printed, once while it stays the same, and the index is Ready without the vectors.
    pub fn embed_or_report(&self) {
        let error = self.embed_pending().err().map(|e| format!("{e:#}"));
        if error.is_some() {
            self.embedding_unavailable();
        }
        let mut reported = self.embed_error.lock().unwrap();
        if let Some(e) = error.as_ref().filter(|e| reported.as_ref() != Some(e)) {
            eprintln!("bf-index: {} is searched without embeddings: {e}", self.root.display());
        }
        *reported = error;
    }

    /// Say that this index's recipe is in use, and delete, a batch at a time, the vectors
    /// that no build has used for a while. A service that stays open calls this now and then.
    pub fn clean_up(&self) -> Result<usize> {
        self.clean_up_at(now())
    }

    pub(crate) fn clean_up_at(&self, now: i64) -> Result<usize> {
        {
            let store = self.store.lock().unwrap();
            if let Some(recipe) = &self.recipe {
                store.use_recipe(recipe, now)?;
            }
            if !store.clocks_agree(now)? {
                return Ok(0);
            }
        }
        let mut deleted = 0;
        loop {
            let n = self.store.lock().unwrap().delete_unused_vectors(now, CLEAN_UP_BATCH)?;
            if n == 0 {
                break;
            }
            deleted += n;
            std::thread::sleep(CLEAN_UP_PAUSE);
        }
        if self.store.lock().unwrap().legacy_vectors_expired(now)? {
            let mut after = i64::MIN;
            loop {
                let last = self.store.lock().unwrap().delete_legacy_vectors(after, CLEAN_UP_BATCH)?;
                let Some(last) = last else { break };
                after = last;
                std::thread::sleep(CLEAN_UP_PAUSE);
            }
        }
        Ok(deleted)
    }

    /// The chunks nearest to `query`, each with the hash of the text its vector was made
    /// from: the caller drops a chunk whose text is another one by now.
    pub(super) fn vector_candidates(&self, query: &str, prefix: Option<&str>) -> Result<Vec<(i64, TextHash)>> {
        let Some(embedder) = &self.embedder else { return Ok(Vec::new()) };
        let cache = self.vector_cache()?;
        if cache.is_empty() {
            return Ok(Vec::new());
        }
        let q = embedder.embed(&[query.to_string()])?.pop().unwrap_or_default();
        // The shared total order (builderforce-memory `compareHits`): score descending,
        // quantized to 1e-4 so float noise cannot flip a near-tie, then path, then id.
        let mut scored: Vec<(i64, &Vector)> = cache
            .iter()
            .filter(|v| prefix.map(|p| v.path.starts_with(p)).unwrap_or(true))
            .map(|v| (dense_bucket(embed::cosine(&q, &v.values)), v))
            .collect();
        scored.sort_by(|(a, x), (b, y)| b.cmp(a).then_with(|| x.path.cmp(&y.path)).then_with(|| x.chunk.cmp(&y.chunk)));
        Ok(scored.into_iter().take(CANDIDATES).map(|(_, v)| (v.chunk, v.hash)).collect())
    }

    fn vector_cache(&self) -> Result<Arc<Vec<Vector>>> {
        if let Some(c) = self.vectors.read().unwrap().as_ref() {
            return Ok(c.clone());
        }
        let loaded = Arc::new(match &self.recipe {
            Some(recipe) => self.store.lock().unwrap().vectors(recipe)?,
            None => Vec::new(),
        });
        *self.vectors.write().unwrap() = Some(loaded.clone());
        Ok(loaded)
    }
}
