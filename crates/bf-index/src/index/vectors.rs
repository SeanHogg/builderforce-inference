//! The index's vectors: the background embedder, and the ranking by meaning.

use super::{dense_bucket, Index, CANDIDATES};
use crate::embed;
use crate::store::{TextHash, Vector};
use anyhow::{bail, ensure, Result};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

const EMBED_BATCH: usize = 64;
/// Passes in a row that store nothing, because every text changed meanwhile, before the
/// rest is left to the next change or round.
const PASSES_IN_VAIN: usize = 5;
/// Vectors compared with their chunks in one go (some 10 ms), and the pause that lets a
/// search in. In smaller batches the pauses took longer than the work.
const CHECK_BATCH: usize = 5000;
const CHECK_PAUSE: Duration = Duration::from_millis(1);

impl Index {
    /// The embedder's fingerprint, once it has one: a model file that could not be read is
    /// tried again.
    pub(super) fn find_recipe(&self) -> Result<Option<&str>> {
        if self.recipe.get().is_none() {
            let found = self.embedder.as_ref().map(|e| e.fingerprint()).filter(|fp| !fp.is_empty());
            let Some(found) = found else { return Ok(None) };
            self.store.lock().unwrap().use_recipe(&found)?;
            let _ = self.recipe.set(found);
        }
        Ok(self.recipe.get().map(String::as_str))
    }

    /// Embed every chunk still lacking a vector. The store lock is released while the
    /// model runs so searches are never blocked behind an embedding batch. Returns how many
    /// vectors were stored; 0 at once while another thread embeds, which then looks again.
    pub fn embed_pending(&self) -> Result<usize> {
        Ok(self.embed_unless_running()?.unwrap_or(0))
    }

    /// [`Index::embed_pending`] for a caller that needs the vectors: it waits for a thread
    /// that embeds, and then looks for itself. On an error the index is Ready without them.
    pub fn embed_and_wait(&self) -> Result<usize> {
        self.embedding.wait_and_run(|| self.embed_all()).inspect_err(|_| self.embedding_unavailable())
    }

    /// End a scan, and embed no more than the batch that is running: whoever holds this index
    /// lets go soon.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }

    pub(super) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// [`Index::embed_pending`]; `None` when another thread embeds.
    fn embed_unless_running(&self) -> Result<Option<usize>> {
        self.embedding.run(|| self.embed_all())
    }

    fn embed_all(&self) -> Result<usize> {
        let Some(embedder) = self.embedder.clone() else { return Ok(0) };
        let Some(recipe) = self.find_recipe()? else {
            // This gives the reason that the model's file cannot be read.
            embedder.embed(&[String::new()])?;
            bail!("the embedding model has no fingerprint");
        };
        if !self.checked_vectors.load(Ordering::SeqCst) {
            self.delete_stale_vectors(recipe)?;
            self.checked_vectors.store(true, Ordering::SeqCst);
        }
        let (mut total, mut in_vain) = (0, 0);
        // Again from the start until nothing is pending: a chunk can change while it is embedded.
        while let Some(stored) = self.embed_once(embedder.as_ref(), recipe)? {
            total += stored;
            in_vain = if stored == 0 { in_vain + 1 } else { 0 };
            ensure!(in_vain < PASSES_IN_VAIN, "no vector could be stored: the texts changed while they were embedded");
        }
        *self.phase.write().unwrap() = self.settled_phase();
        Ok(total)
    }

    /// One pass over the chunks without a vector. Returns how many vectors were stored;
    /// `None` when no chunk was without one.
    fn embed_once(&self, embedder: &dyn embed::Embedder, recipe: &str) -> Result<Option<usize>> {
        let (mut after, mut total) = (i64::MIN, None);
        loop {
            if self.is_closed() {
                return Ok(total);
            }
            let batch = self.store.lock().unwrap().unembedded(recipe, after, EMBED_BATCH)?;
            let Some(last) = batch.last() else { return Ok(total) };
            after = last.id;
            let texts: Vec<String> = batch.iter().map(|c| c.embedding_text()).collect();
            let vectors = embedder.embed(&texts)?;
            if vectors.len() != batch.len() {
                bail!("the embedder gave {} vectors for {} texts", vectors.len(), batch.len());
            }
            let rows: Vec<_> = batch.into_iter().zip(vectors).collect();
            {
                let _w = self.write_lock.lock().unwrap();
                *total.get_or_insert(0) += self.store.lock().unwrap().set_embeddings(recipe, &rows)?;
            }
            self.forget_vectors();
        }
    }

    /// Delete the vectors that were made from another text than their chunk's.
    fn delete_stale_vectors(&self, recipe: &str) -> Result<()> {
        let mut after = i64::MIN;
        loop {
            let (last, stale) = self.store.lock().unwrap().stale_vectors(recipe, after, CHECK_BATCH)?;
            let Some(last) = last else { return Ok(()) };
            after = last;
            if !stale.is_empty() {
                let _w = self.write_lock.lock().unwrap();
                self.store.lock().unwrap().delete_stale_vectors(recipe, &stale)?;
            }
            std::thread::sleep(CHECK_PAUSE);
        }
    }

    /// [`Index::embed_pending`] for a caller with nobody to give its error to: the error is
    /// printed, once while it stays the same, and the index is Ready without the vectors.
    pub fn embed_or_report(&self) {
        let error = match self.embed_unless_running() {
            // How it went is for the thread that embeds to say.
            Ok(None) => return,
            embedded => embedded.err(),
        };
        if error.is_some() {
            self.embedding_unavailable();
        }
        self.embed_error.say(error.map(|e| format!("{} is searched without embeddings: {e:#}", self.root.display())));
    }

    /// The chunks nearest to `query`, each with the hash of the text its vector was made
    /// from: the caller drops a chunk whose text is another one by now.
    pub(super) fn vector_candidates(&self, query: &str, prefix: Option<&str>) -> Result<Vec<(i64, TextHash)>> {
        let Some(embedder) = &self.embedder else { return Ok(Vec::new()) };
        let cache = self.vector_cache()?;
        if cache.is_empty() {
            return Ok(Vec::new());
        }
        // Among a part of the chunks the nearest are seldom the right ones.
        let min_share = embedder.fusion().min_share;
        if min_share > 0.0 && (cache.len() as f32) < min_share * self.store.lock().unwrap().counts()?.chunks as f32 {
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
        // Held while loading: whoever changes the store clears what this loads, not before it.
        let mut cache = self.vectors.write().unwrap();
        if let Some(c) = cache.as_ref() {
            return Ok(c.clone());
        }
        let loaded = Arc::new(match self.recipe.get() {
            Some(recipe) => self.store.lock().unwrap().vectors(recipe)?,
            None => Vec::new(),
        });
        *cache = Some(loaded.clone());
        Ok(loaded)
    }

    /// The next search reads the vectors from the store again.
    pub(super) fn forget_vectors(&self) {
        *self.vectors.write().unwrap() = None;
    }
}

#[cfg(test)]
#[path = "vectors_tests.rs"]
pub(super) mod tests;
