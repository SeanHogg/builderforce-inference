//! One workspace's index: keeps the store in step with the files, embeds in the
//! background, and answers search / repo-map / reference checks.
//!
//! Keyword search is available as soon as the scan has passed a file; vectors join the
//! ranking as the embedder catches up. Nothing waits on the embedder.

use crate::chunk;
use crate::embed::Embedder;
use crate::refs::{self, CodeRef, RefKind};
use crate::repo_map::{self, RepoMapOptions};
use crate::search::{self, Source};
use crate::store::{ChunkRow, Store, TextHash, Vector};
use crate::terms;
use crate::walk;
use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

mod clean_up;
mod vectors;

pub use clean_up::CleanUp;

const CANDIDATES: usize = 60;
const MAX_LIMIT: usize = 25;
const SNIPPET_MAX_LINES: usize = 80;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum Phase {
    Scanning { done: usize, total: usize },
    Embedding,
    Ready,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexStatus {
    pub root: String,
    pub phase: Phase,
    pub files: usize,
    pub chunks: usize,
    pub embedded: usize,
    pub symbols: usize,
    pub embeddings_enabled: bool,
    pub last_indexed_at: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Hit {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub symbol: Option<String>,
    pub kind: String,
    pub snippet: String,
    pub score: f32,
    pub source: Source,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefReport {
    /// Index of the text in the request.
    pub index: usize,
    pub checked: usize,
    pub missing: Vec<CodeRef>,
}

/// A cosine score's 1e-4 bucket — `Math.round(score / 1e-4)` as builderforce-memory's
/// `quantizeScore` computes it (half rounds up). NaN sorts last.
fn dense_bucket(score: f32) -> i64 {
    if score.is_nan() {
        return i64::MIN;
    }
    (f64::from(score) / 1e-4 + 0.5).floor() as i64
}

pub struct Index {
    root: PathBuf,
    /// The index file; empty for one in memory.
    db: PathBuf,
    store: Mutex<Store>,
    /// Serialises writers (scan, watcher batches, embedder, vacuum); readers only take
    /// `store`. Taken before `store`.
    write_lock: Mutex<()>,
    embedder: Option<Arc<dyn Embedder>>,
    /// The embedder's fingerprint: its vectors, and no others, are read and written. Empty
    /// while its model's file cannot be read: then no vector is touched.
    recipe: OnceLock<String>,
    /// Whether the stored vectors were compared with their chunks since this index opened.
    checked_vectors: AtomicBool,
    /// The store's `data_version` when the watcher last looked, and at the last clean-up.
    followed_version: AtomicI64,
    cleaned_version: Mutex<Option<i64>>,
    /// The last error `embed_or_report` printed.
    embed_error: Mutex<Option<String>>,
    phase: RwLock<Phase>,
    vectors: RwLock<Option<Arc<Vec<Vector>>>>,
    /// Bumped on every content change; keys the repo-map cache.
    generation: AtomicU64,
    map_cache: Mutex<Option<(u64, String, String)>>,
    last_indexed_at: AtomicI64,
}

impl Index {
    pub fn open(root: &Path, db_path: &Path, embedder: Option<Arc<dyn Embedder>>) -> Result<Self> {
        Self::with_store(root, db_path, Store::open(db_path)?, embedder)
    }

    fn with_store(root: &Path, db: &Path, store: Store, embedder: Option<Arc<dyn Embedder>>) -> Result<Self> {
        let last = store.meta("last_indexed_at")?.and_then(|v| v.parse().ok()).unwrap_or(0);
        let followed_version = AtomicI64::new(store.data_version()?);
        let index = Self {
            root: root.to_path_buf(),
            db: db.to_path_buf(),
            store: Mutex::new(store),
            write_lock: Mutex::new(()),
            embedder,
            recipe: OnceLock::new(),
            checked_vectors: AtomicBool::new(false),
            followed_version,
            cleaned_version: Mutex::new(None),
            embed_error: Mutex::new(None),
            phase: RwLock::new(Phase::Scanning { done: 0, total: 0 }),
            vectors: RwLock::new(None),
            generation: AtomicU64::new(1),
            map_cache: Mutex::new(None),
            last_indexed_at: AtomicI64::new(last),
        };
        index.find_recipe()?;
        Ok(index)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Bring the store in line with the tree: re-chunk changed files, drop deleted ones.
    pub fn scan(&self) -> Result<()> {
        let _w = self.write_lock.lock().unwrap();
        let files = walk::indexable_files(&self.root);
        let total = files.len();
        *self.phase.write().unwrap() = Phase::Scanning { done: 0, total };
        let mut seen = std::collections::HashSet::with_capacity(total);
        for (i, abs) in files.iter().enumerate() {
            if let Some(key) = walk::rel_key(&self.root, abs) {
                self.index_file(abs, &key)?;
                seen.insert(key);
            }
            if i % 50 == 0 {
                *self.phase.write().unwrap() = Phase::Scanning { done: i, total };
            }
        }
        let stale: Vec<String> = {
            let store = self.store.lock().unwrap();
            store.all_paths()?.into_iter().filter(|p| !seen.contains(p)).collect()
        };
        for p in stale {
            self.store.lock().unwrap().remove_file(&p)?;
        }
        self.changed();
        *self.phase.write().unwrap() = self.settled_phase();
        Ok(())
    }

    /// Apply watcher events: re-index what exists, remove what is gone.
    pub fn reindex_paths(&self, paths: &[PathBuf]) -> Result<usize> {
        let _w = self.write_lock.lock().unwrap();
        let mut touched = 0;
        for abs in paths {
            let Some(key) = walk::rel_key(&self.root, abs) else { continue };
            if abs.is_file() && walk::is_indexable(&self.root, abs) {
                if self.index_file(abs, &key)? {
                    touched += 1;
                }
            } else if self.store.lock().unwrap().file_hash(&key)?.is_some() {
                self.store.lock().unwrap().remove_file(&key)?;
                touched += 1;
            }
        }
        if touched > 0 {
            self.changed();
            *self.phase.write().unwrap() = self.settled_phase();
        }
        Ok(touched)
    }

    /// The watcher's reaction to changed files. Another process that watches the same tree
    /// may have indexed them first: then the store has the new chunks already, and this
    /// index still has to drop what it holds in memory and to embed them.
    pub fn follow(&self, paths: &[PathBuf]) {
        if let Err(e) = self.reindex_paths(paths) {
            eprintln!("bf-index: indexing changes of {} failed: {e:#}", self.root.display());
        }
        let version = self.store.lock().unwrap().data_version();
        match version {
            Ok(v) if self.followed_version.swap(v, Ordering::SeqCst) == v => {}
            Ok(_) => self.changed(),
            Err(e) => eprintln!("bf-index: {} cannot tell whether its index changed: {e:#}", self.root.display()),
        }
        self.embed_or_report();
    }

    /// Returns whether the file's content changed (and was re-chunked).
    fn index_file(&self, abs: &Path, key: &str) -> Result<bool> {
        let Ok(bytes) = std::fs::read(abs) else { return Ok(false) };
        let hash = blake3::hash(&bytes).to_hex().to_string();
        if self.store.lock().unwrap().file_hash(key)?.as_deref() == Some(hash.as_str()) {
            return Ok(false);
        }
        let Ok(source) = String::from_utf8(bytes) else { return Ok(false) };
        let fc = chunk::chunk_file(abs, &source);
        self.store.lock().unwrap().replace_file(key, &hash, &fc, now())?;
        Ok(true)
    }

    fn changed(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.forget_vectors();
        let t = now();
        self.last_indexed_at.store(t, Ordering::SeqCst);
        let _ = self.store.lock().unwrap().set_meta("last_indexed_at", &t.to_string());
    }

    fn settled_phase(&self) -> Phase {
        let store = self.store.lock().unwrap();
        let pending = self.recipe.get().is_some()
            && store.counts().map(|c| self.embedded(&store) < c.chunks).unwrap_or(false);
        if pending {
            Phase::Embedding
        } else {
            Phase::Ready
        }
    }

    /// The embedder could not run: the index is complete as keyword + structure, so it is
    /// Ready rather than stuck reporting Embedding forever.
    pub fn embedding_unavailable(&self) {
        *self.phase.write().unwrap() = Phase::Ready;
    }

    /// How many chunks have a vector of this index's recipe.
    fn embedded(&self, store: &Store) -> usize {
        self.recipe.get().and_then(|r| store.embedded(r).ok()).unwrap_or(0)
    }

    pub fn status(&self) -> IndexStatus {
        let (counts, embedded) = {
            let store = self.store.lock().unwrap();
            (store.counts().unwrap_or_default(), self.embedded(&store))
        };
        let last = self.last_indexed_at.load(Ordering::SeqCst);
        IndexStatus {
            root: self.root.to_string_lossy().into_owned(),
            phase: self.phase.read().unwrap().clone(),
            files: counts.files,
            chunks: counts.chunks,
            embedded: embedded.min(counts.chunks),
            symbols: counts.symbols,
            embeddings_enabled: self.embedder.is_some(),
            last_indexed_at: (last > 0).then_some(last),
        }
    }

    pub fn search(&self, query: &str, limit: usize, path_prefix: Option<&str>) -> Result<Vec<Hit>> {
        let limit = limit.clamp(1, MAX_LIMIT);
        let prefix = path_prefix.map(|p| p.trim_start_matches("./").replace('\\', "/")).filter(|p| !p.is_empty());
        let keyword = match terms::fts_query(query) {
            Some(fts) => self.store.lock().unwrap().keyword_search(&fts, prefix.as_deref(), CANDIDATES)?,
            None => Vec::new(),
        };
        // A missing or failed embedder (offline first run, model load error) degrades the
        // ranking to keyword + structure; it never fails the search.
        let vector = self.vector_candidates(query, prefix.as_deref()).unwrap_or_default();
        let mut rows: HashMap<i64, ChunkRow> = HashMap::new();
        {
            let ids: Vec<i64> = keyword.iter().copied().chain(vector.iter().map(|(id, _)| *id)).collect();
            for row in self.store.lock().unwrap().chunks_by_ids(&ids)? {
                rows.insert(row.id, row);
            }
        }
        let current = |id: &i64, hash: &TextHash| rows.get(id).is_some_and(|r| r.embedding_hash() == *hash);
        let found = vector.len();
        let vector: Vec<i64> = vector.iter().filter(|(id, hash)| current(id, hash)).map(|(id, _)| *id).collect();
        if vector.len() < found {
            self.forget_vectors();
        }
        let words: Vec<String> = terms::identifiers(query, 2).map(|w| w.to_ascii_lowercase()).collect();
        let fused = search::fuse(&keyword, &vector, &words, |id| rows.get(&id).and_then(|r| r.symbol.clone()));
        Ok(fused
            .into_iter()
            .filter_map(|f| {
                let r = rows.get(&f.id)?;
                Some(Hit {
                    path: r.path.clone(),
                    start_line: r.start_line,
                    end_line: r.end_line,
                    symbol: r.symbol.clone(),
                    kind: r.kind.clone(),
                    snippet: snippet(&r.text),
                    score: f.score,
                    source: f.source,
                })
            })
            .take(limit)
            .collect())
    }

    /// The repo map, cached per content generation (it only changes when files do).
    pub fn repo_map(&self, max_tokens: usize, focus: &[String]) -> Result<String> {
        self.repo_map_with(&RepoMapOptions { max_tokens, focus, query: None })
    }

    /// The repo map with every option, including the task text that personalizes the
    /// ranking. Cached per (content generation, options).
    pub fn repo_map_with(&self, opts: &RepoMapOptions) -> Result<String> {
        let generation = self.generation.load(Ordering::SeqCst);
        let key = format!("{}|{}|{}", opts.max_tokens, opts.focus.join(","), opts.query.unwrap_or(""));
        if let Some((g, k, map)) = self.map_cache.lock().unwrap().as_ref() {
            if *g == generation && *k == key {
                return Ok(map.clone());
            }
        }
        let rows = self.store.lock().unwrap().repo_graph()?;
        let map = repo_map::render(&rows, opts);
        *self.map_cache.lock().unwrap() = Some((generation, key, map.clone()));
        Ok(map)
    }

    /// For each text, the code references it names that the index cannot find.
    /// While a scan is still running an absent name may simply not be indexed YET, so
    /// nothing is reported missing (`checked: 0`) — a false "stale" flag would teach the
    /// agent to distrust a memory that is right.
    pub fn check_references(&self, texts: &[String]) -> Result<Vec<RefReport>> {
        if matches!(*self.phase.read().unwrap(), Phase::Scanning { .. }) {
            return Ok((0..texts.len()).map(|index| RefReport { index, checked: 0, missing: Vec::new() }).collect());
        }
        let store = self.store.lock().unwrap();
        let mut out = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            let found = refs::extract(text);
            let mut missing = Vec::new();
            for r in &found {
                let exists = match r.kind {
                    RefKind::Path => store.path_exists(&r.reference)?,
                    RefKind::Symbol => store.symbol_exists(&r.reference)? || store.ident_exists(&r.reference)?,
                };
                if !exists {
                    missing.push(r.clone());
                }
            }
            out.push(RefReport { index, checked: found.len(), missing });
        }
        Ok(out)
    }
}

fn snippet(text: &str) -> String {
    let mut lines = text.lines();
    let head: Vec<&str> = lines.by_ref().take(SNIPPET_MAX_LINES).collect();
    let rest = lines.count();
    let mut s = head.join("\n");
    if rest > 0 {
        s.push_str(&format!("\n… {rest} more lines"));
    }
    s
}

pub(crate) fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

#[cfg(test)]
mod tests;
