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
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

mod vectors;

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
    store: Mutex<Store>,
    /// Serialises writers (initial scan vs watcher batches); readers only take `store`.
    write_lock: Mutex<()>,
    embedder: Option<Arc<dyn Embedder>>,
    /// The embedder's fingerprint: its vectors, and no others, are read and written. `None`
    /// when it has none (its model's file cannot be read): then no vector is touched.
    recipe: Option<String>,
    /// Whether the stored vectors were compared with their chunks since this index opened.
    checked_vectors: AtomicBool,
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
        Self::with_store(root, Store::open(db_path)?, embedder)
    }

    fn with_store(root: &Path, store: Store, embedder: Option<Arc<dyn Embedder>>) -> Result<Self> {
        let recipe = embedder.as_ref().map(|e| e.fingerprint()).filter(|fp| !fp.is_empty());
        if let Some(recipe) = &recipe {
            store.use_recipe(recipe, now())?;
        }
        let last = store.meta("last_indexed_at")?.and_then(|v| v.parse().ok()).unwrap_or(0);
        Ok(Self {
            root: root.to_path_buf(),
            store: Mutex::new(store),
            write_lock: Mutex::new(()),
            embedder,
            recipe,
            checked_vectors: AtomicBool::new(false),
            embed_error: Mutex::new(None),
            phase: RwLock::new(Phase::Scanning { done: 0, total: 0 }),
            vectors: RwLock::new(None),
            generation: AtomicU64::new(1),
            map_cache: Mutex::new(None),
            last_indexed_at: AtomicI64::new(last),
        })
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
        *self.vectors.write().unwrap() = None;
        let t = now();
        self.last_indexed_at.store(t, Ordering::SeqCst);
        let _ = self.store.lock().unwrap().set_meta("last_indexed_at", &t.to_string());
    }

    fn settled_phase(&self) -> Phase {
        let store = self.store.lock().unwrap();
        let pending = self.recipe.is_some()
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
        self.recipe.as_ref().and_then(|r| store.embedded(r).ok()).unwrap_or(0)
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
            embedded,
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
        let vector: Vec<i64> = vector.iter().filter(|(id, hash)| current(id, hash)).map(|(id, _)| *id).collect();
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
mod tests {
    use super::*;
    use crate::embed::stub::HashEmbedder;
    use std::fs;

    fn workspace() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(
            src.join("membership.ts"),
            "export function resolveMembership(userId: string) {\n  return tenantRoles(userId);\n}\n",
        )
        .unwrap();
        fs::write(
            src.join("limits.ts"),
            "export class PlanLimits {\n  check(seats: number) {\n    return seats < 5;\n  }\n}\n",
        )
        .unwrap();
        fs::write(src.join("use.ts"), "import { PlanLimits } from './limits';\nnew PlanLimits().check(3);\n").unwrap();
        fs::create_dir_all(dir.path().join("node_modules/x")).unwrap();
        fs::write(dir.path().join("node_modules/x/index.js"), "function resolveMembership() {}\n").unwrap();
        dir
    }

    fn index(dir: &Path, embed: bool) -> Index {
        let emb: Option<Arc<dyn Embedder>> = if embed { Some(Arc::new(HashEmbedder)) } else { None };
        let idx = Index::with_store(dir, Store::in_memory().unwrap(), emb).unwrap();
        idx.scan().unwrap();
        idx.embed_pending().unwrap();
        idx
    }

    #[test]
    fn keyword_search_finds_split_identifier_and_skips_node_modules() {
        let dir = workspace();
        let idx = index(dir.path(), false);
        let hits = idx.search("where is membership resolved", 5, None).unwrap();
        assert_eq!(hits[0].path, "src/membership.ts");
        assert_eq!(hits[0].symbol.as_deref(), Some("resolveMembership"));
        assert!(hits.iter().all(|h| !h.path.contains("node_modules")));
        assert_eq!(idx.status().phase, Phase::Ready);
    }

    #[test]
    fn vectors_join_ranking_and_prefix_filters() {
        let dir = workspace();
        let idx = index(dir.path(), true);
        let st = idx.status();
        assert_eq!(st.embedded, st.chunks);
        let hits = idx.search("PlanLimits seats", 5, Some("src/limits")).unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| h.path == "src/limits.ts"));
        assert!(hits.iter().any(|h| h.source == Source::Hybrid));
    }

    /// An on-disk index with every chunk embedded as releases up to 2026.12.23 did it: a
    /// vector on the chunk's row, and `recorded` as the fingerprint of them all.
    fn stored_index(dir: &Path, db: &Path, recorded: &str) {
        let idx = Index::open(dir, db, None).unwrap();
        idx.scan().unwrap();
        drop(idx);
        Store::open(db).unwrap().set_meta("embedder", recorded).unwrap();
        let conn = rusqlite::Connection::open(db).unwrap();
        assert!(conn.execute("UPDATE chunks SET embedding = zeroblob(256)", []).unwrap() > 0);
    }

    #[test]
    fn regression_a_store_with_a_legacy_fingerprint_loads_and_is_re_embedded() {
        let dir = workspace();
        let db = dir.path().join("legacy.db");
        // What this index wrote before the one fingerprint policy.
        stored_index(dir.path(), &db, "fastembed/bge-small-en-v1.5");

        let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
        assert!(idx.status().chunks > 0, "the chunks load");
        assert_eq!(idx.status().embedded, 0, "the legacy vectors are dropped, never compared");
        idx.embed_pending().unwrap();
        assert_eq!(idx.status().embedded, idx.status().chunks);
    }

    #[test]
    fn regression_a_store_with_no_fingerprint_loads_and_is_re_embedded() {
        let dir = workspace();
        let db = dir.path().join("none.db");
        // Built with no embedder at all: no fingerprint was ever recorded.
        let bare = Index::open(dir.path(), &db, None).unwrap();
        bare.scan().unwrap();
        assert_eq!(bare.store.lock().unwrap().meta("embedder").unwrap(), None);
        drop(bare);

        let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
        assert!(idx.status().chunks > 0);
        assert_eq!(idx.status().embedded, 0);
        idx.embed_pending().unwrap();
        assert_eq!(idx.status().embedded, idx.status().chunks);
    }

    #[test]
    fn the_same_fingerprint_keeps_its_vectors() {
        let dir = workspace();
        let db = dir.path().join("same.db");
        let first = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
        first.scan().unwrap();
        first.embed_pending().unwrap();
        drop(first);
        let idx = Index::open(dir.path(), &db, Some(Arc::new(HashEmbedder))).unwrap();
        assert_eq!(idx.status().embedded, idx.status().chunks);
    }

    #[test]
    fn repo_map_ranks_referenced_file_and_caches() {
        let dir = workspace();
        let idx = index(dir.path(), false);
        let map = idx.repo_map(500, &[]).unwrap();
        assert!(map.find("src/limits.ts").unwrap() < map.find("src/membership.ts").unwrap());
        assert_eq!(idx.repo_map(500, &[]).unwrap(), map);
    }

    #[test]
    fn repo_map_resolves_same_named_definitions_through_imports() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("app")).unwrap();
        fs::create_dir_all(root.join("core")).unwrap();
        fs::write(root.join("app/config.ts"), "export class Config {
  legacy = true;
}
").unwrap();
        fs::write(root.join("core/config.ts"), "export class Config {
  port = 1;
}
").unwrap();
        for i in 0..3 {
            fs::write(
                root.join(format!("core/user{i}.ts")),
                format!("import {{ Config }} from './config';
export function start{i}() {{
  return new Config();
}}
"),
            )
            .unwrap();
        }
        let idx = index(root, false);
        let map = idx.repo_map(2000, &[]).unwrap();
        assert!(map.find("core/config.ts").unwrap() < map.find("app/config.ts").unwrap(), "{map}");

        // A task naming a file pulls it up, and the query is part of the cache key.
        let q = idx
            .repo_map_with(&RepoMapOptions { max_tokens: 2000, focus: &[], query: Some("why does user2 fail") })
            .unwrap();
        assert!(q.find("core/user2.ts").unwrap() < q.find("core/user0.ts").unwrap(), "{q}");
        assert_ne!(q, map);
    }

    #[test]
    fn reindex_detects_deleted_symbol_for_reference_check() {
        let dir = workspace();
        let idx = index(dir.path(), false);
        let memory = vec!["Always call `resolveMembership()` in src/membership.ts before `PlanLimits`.".to_string()];
        let before = idx.check_references(&memory).unwrap();
        assert!(before[0].missing.is_empty(), "{:?}", before[0].missing);
        assert_eq!(before[0].checked, 3);

        let f = dir.path().join("src/membership.ts");
        fs::remove_file(&f).unwrap();
        assert_eq!(idx.reindex_paths(&[f]).unwrap(), 1);
        let after = idx.check_references(&memory).unwrap();
        let missing: Vec<_> = after[0].missing.iter().map(|m| m.reference.as_str()).collect();
        assert!(missing.contains(&"resolveMembership"));
        assert!(missing.contains(&"src/membership.ts"));
        assert!(!missing.contains(&"PlanLimits"));
    }
}
