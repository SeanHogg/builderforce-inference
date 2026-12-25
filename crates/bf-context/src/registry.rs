//! The set of workspaces this machine indexes. Each gets an index, an initial scan, a
//! background embed pass and a file watch. The list persists, so the service resumes
//! every workspace after a restart without the client having to re-register it.

use crate::activity::Activity;
use crate::compressor::{CompressorState, LazyCompressor};
use crate::embedder::{EmbedModel, EmbedderState, LazyEmbedder};
use crate::paths;
use anyhow::{anyhow, Result};
use bf_index::watcher::{self, Watch};
use bf_index::{Embedder, Index, IndexStatus, Phase};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The first round after the one on opening: soon, since a clean-up gives space back only
/// when nobody wrote since the round before, and many sessions are short.
const CLEAN_UP_AGAIN: Duration = Duration::from_secs(10 * 60);
/// Far under the time after which unused vectors are deleted.
const CLEAN_UP_EVERY: Duration = Duration::from_secs(6 * 3600);

fn in_background(name: &str, work: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(work) {
        eprintln!("bf-context: could not start {name}: {e}");
    }
}

/// What an open index gets now and then, changes or not: another try at the vectors that are
/// missing (the model may be there by now), and a clean-up.
fn round(index: &Index) {
    if !matches!(index.status().phase, Phase::Scanning { .. }) {
        index.embed_or_report();
    }
    clean_up(index);
}

fn clean_up(index: &Index) {
    if let Err(e) = index.clean_up() {
        eprintln!("bf-context: clean-up of the index of {} failed: {e:#}", index.root().display());
    }
}

struct Entry {
    index: Arc<Index>,
    _watch: Option<Watch>,
}

pub struct Registry {
    data_dir: PathBuf,
    embedder: Arc<LazyEmbedder>,
    workspaces: Mutex<BTreeMap<PathBuf, Entry>>,
    /// What outside clients asked of this service — see `api::dispatch_from`.
    pub activity: Activity,
    /// LLMLingua-2 compression, loaded on first use (see `compressor`).
    pub compressor: LazyCompressor,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Health {
    pub version: &'static str,
    pub embeddings: EmbedderState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embeddings_error: Option<String>,
    /// `disabled` when built without the `compress` feature — clients advertise
    /// compression only when this is not `disabled` / `unavailable`.
    pub compress: CompressorState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compress_error: Option<String>,
    pub workspaces: usize,
}

impl Registry {
    pub fn new(data_dir: PathBuf) -> Arc<Self> {
        let embedder = LazyEmbedder::new(EmbedModel::from_env());
        let compressor = LazyCompressor::new(paths::model_cache(&data_dir));
        Arc::new(Self {
            data_dir,
            embedder,
            workspaces: Mutex::new(BTreeMap::new()),
            activity: Activity::default(),
            compressor,
        })
    }

    /// Warm the embedder and resume every persisted workspace, off the caller's thread; then
    /// keep the stored vectors of the open workspaces in use for as long as this registry is.
    pub fn start_background(self: &Arc<Self>) {
        let registry = Arc::downgrade(self);
        let mut pause = CLEAN_UP_AGAIN;
        in_background("bf-index-clean-up", move || loop {
            std::thread::sleep(std::mem::replace(&mut pause, CLEAN_UP_EVERY));
            let Some(registry) = registry.upgrade() else { return };
            let open: Vec<Arc<Index>> = registry.workspaces.lock().unwrap().values().map(|e| e.index.clone()).collect();
            open.iter().for_each(|index| round(index));
        });
        if self.embedder.configured() {
            let e = self.embedder.clone();
            in_background("bf-embedder-load", move || e.warm());
        }
        for root in self.persisted_roots() {
            if let Err(e) = self.ensure(&root) {
                eprintln!("bf-context: could not resume {}: {e:#}", root.display());
            }
        }
    }

    pub fn health(&self) -> Health {
        Health {
            version: env!("CARGO_PKG_VERSION"),
            embeddings: self.embedder.state(),
            embeddings_error: self.embedder.error(),
            compress: self.compressor.state(),
            compress_error: self.compressor.error(),
            workspaces: self.workspaces.lock().unwrap().len(),
        }
    }

    /// The index for `root`, opening and starting it on first use. Idempotent.
    pub fn ensure(self: &Arc<Self>, root: &Path) -> Result<Arc<Index>> {
        let root = paths::canonical_root(root).map_err(|e| anyhow!("workspace {} not found: {e}", root.display()))?;
        if !root.is_dir() {
            return Err(anyhow!("workspace {} is not a directory", root.display()));
        }
        let mut ws = self.workspaces.lock().unwrap();
        if let Some(e) = ws.get(&root) {
            return Ok(e.index.clone());
        }
        let embedder: Option<Arc<dyn Embedder>> =
            if self.embedder.configured() { Some(self.embedder.clone() as Arc<dyn Embedder>) } else { None };
        let index = Arc::new(Index::open(&root, &paths::index_db(&self.data_dir, &root), embedder)?);
        let watch = match watcher::watch(index.clone()) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!("bf-context: watching {} failed ({e:#}); the index refreshes on rescan only", root.display());
                None
            }
        };
        let bg = index.clone();
        std::thread::Builder::new().name("bf-index-scan".into()).spawn(move || {
            if let Err(e) = bg.scan() {
                eprintln!("bf-context: scan of {} failed: {e:#}", bg.root().display());
                return;
            }
            bg.embed_or_report();
            clean_up(&bg);
        })?;
        ws.insert(root.clone(), Entry { index: index.clone(), _watch: watch });
        drop(ws);
        self.persist();
        Ok(index)
    }

    pub fn remove(&self, root: &Path) -> Result<bool> {
        let root = paths::canonical_root(root).unwrap_or_else(|_| root.to_path_buf());
        let removed = self.workspaces.lock().unwrap().remove(&root).is_some();
        if removed {
            self.persist();
            let _ = std::fs::remove_file(paths::index_db(&self.data_dir, &root));
        }
        Ok(removed)
    }

    /// Force a full rescan (the watcher normally makes this unnecessary).
    pub fn rescan(self: &Arc<Self>, root: &Path) -> Result<()> {
        let index = self.ensure(root)?;
        std::thread::Builder::new().name("bf-index-rescan".into()).spawn(move || {
            match index.scan() {
                Ok(()) => index.embed_or_report(),
                Err(e) => eprintln!("bf-context: scan of {} failed: {e:#}", index.root().display()),
            }
        })?;
        Ok(())
    }

    pub fn statuses(&self) -> Vec<IndexStatus> {
        self.workspaces.lock().unwrap().values().map(|e| e.index.status()).collect()
    }

    fn persisted_roots(&self) -> Vec<PathBuf> {
        std::fs::read_to_string(paths::workspaces_file(&self.data_dir))
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<PathBuf>>(&s).ok())
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p.is_dir())
            .collect()
    }

    fn persist(&self) {
        let roots: Vec<PathBuf> = self.workspaces.lock().unwrap().keys().cloned().collect();
        let file = paths::workspaces_file(&self.data_dir);
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_string_pretty(&roots) {
            let _ = std::fs::write(file, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, Receiver, Sender};

    /// A model whose file is not there until it is.
    struct Late(Arc<AtomicBool>);

    impl Embedder for Late {
        fn fingerprint(&self) -> String {
            "late".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            if !self.0.load(Ordering::SeqCst) {
                return Err(anyhow!("no model file"));
            }
            Ok(vec![vec![1.0; 4]; texts.len()])
        }
    }

    #[test]
    fn regression_a_round_tries_again_to_embed() {
        // regression: after a failure the next try waited for the next change of a file.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.ts"), "export function alpha() {}\n").unwrap();
        let there = Arc::new(AtomicBool::new(false));
        let db = dir.path().join("index.db");
        let index = Index::open(dir.path(), &db, Some(Arc::new(Late(there.clone())))).unwrap();
        round(&index);
        assert!(matches!(index.status().phase, Phase::Scanning { .. }), "the scan is left alone");

        index.scan().unwrap();
        index.embed_or_report();
        assert_eq!((index.status().embedded, index.status().phase), (0, Phase::Ready));
        there.store(true, Ordering::SeqCst);
        round(&index);
        assert_eq!(index.status().embedded, 1);
    }

    /// A model that says when its first call starts, ends that call when told to, and keeps
    /// the texts of every call.
    struct Slow {
        started: Sender<()>,
        go_on: Mutex<Receiver<()>>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Embedder for Slow {
        fn fingerprint(&self) -> String {
            "slow".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let first = {
                let mut seen = self.seen.lock().unwrap();
                seen.extend_from_slice(texts);
                seen.len() == texts.len()
            };
            if first {
                self.started.send(())?;
                self.go_on.lock().unwrap().recv()?;
            }
            Ok(vec![vec![1.0; 4]; texts.len()])
        }
    }

    #[test]
    fn regression_a_round_and_a_change_beside_a_first_embedding_embed_nothing_twice() {
        // regression: each of them embedded the batch that was not stored yet once more.
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str| std::fs::write(dir.path().join(format!("{name}.ts")), format!("export function {name}() {{}}\n")).unwrap();
        ["alpha", "beta"].into_iter().for_each(write);
        let (started, has_started) = channel();
        let (go, go_on) = channel();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let slow = Slow { started, go_on: Mutex::new(go_on), seen: seen.clone() };
        let index = Index::open(dir.path(), &dir.path().join("index.db"), Some(Arc::new(slow))).unwrap();
        index.scan().unwrap();
        let meanwhile = std::thread::scope(|s| {
            s.spawn(|| index.embed_or_report());
            has_started.recv().unwrap();
            round(&index);
            write("gamma");
            index.follow(&[dir.path().join("gamma.ts")]);
            let status = index.status();
            go.send(()).unwrap();
            status
        });
        let mut texts = seen.lock().unwrap().clone();
        let calls = texts.len();
        texts.sort();
        texts.dedup();
        assert_eq!((calls, texts.len()), (3, 3), "each text once: {texts:?}");
        assert_eq!((meanwhile.embedded, meanwhile.phase), (0, Phase::Embedding));
        assert_eq!((index.status().embedded, index.status().phase), (3, Phase::Ready));
    }
}
