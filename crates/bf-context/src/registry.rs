//! The set of workspaces this machine indexes. Each gets an index, an initial scan, a
//! background embed pass and a file watch. The list persists, so the service resumes
//! every workspace after a restart without the client having to re-register it.

use crate::activity::Activity;
use crate::compressor::{CompressorState, LazyCompressor};
use crate::embedder::{EmbedModel, EmbedderState, LazyEmbedder};
use crate::paths;
use crate::saved_list::SavedList;
use anyhow::{anyhow, Result};
use bf_index::watcher::{self, Watch};
use bf_index::{Embedder, Index, IndexStatus, Phase};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

mod leftovers;
mod removal;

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
    /// Changed under the lock of `workspaces`, so that the two agree.
    saved: SavedList,
    /// The same as `closing`, for the time after this process.
    leftovers: leftovers::Leftovers,
    embedder: Arc<LazyEmbedder>,
    workspaces: Mutex<BTreeMap<PathBuf, Entry>>,
    /// Those that could not be put on the saved list. Taken after `workspaces`.
    unlisted: Mutex<Vec<PathBuf>>,
    /// How many there are, for those who must not wait for the lock.
    open: AtomicUsize,
    /// Removed workspaces whose index file is not deleted yet, with the index while it is in
    /// use. Taken after `workspaces`.
    closing: Mutex<Vec<(PathBuf, Weak<Index>)>>,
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
            saved: SavedList::new(paths::workspaces_file(&data_dir)),
            leftovers: leftovers::Leftovers::new(paths::leftovers_file(&data_dir)),
            data_dir,
            embedder,
            workspaces: Mutex::new(BTreeMap::new()),
            unlisted: Mutex::default(),
            open: AtomicUsize::new(0),
            closing: Mutex::default(),
            activity: Activity::default(),
            compressor,
        })
    }

    /// Warm the embedder and resume every persisted workspace, off the caller's thread; then
    /// keep the stored vectors of the open workspaces in use for as long as this registry is.
    pub fn start_background(self: &Arc<Self>) {
        // The first look at what an earlier process left: the first round can delete it then.
        self.delete_closed();
        let registry = Arc::downgrade(self);
        let mut pause = CLEAN_UP_AGAIN;
        in_background("bf-index-clean-up", move || loop {
            std::thread::sleep(std::mem::replace(&mut pause, CLEAN_UP_EVERY));
            let Some(registry) = registry.upgrade() else { return };
            // A round can take hours, and holds only the index that it is at.
            let open: Vec<Weak<Index>> = registry.workspaces.lock().unwrap().values().map(|e| Arc::downgrade(&e.index)).collect();
            open.iter().filter_map(Weak::upgrade).for_each(|index| round(&index));
            registry.list_again();
            registry.delete_closed();
        });
        if self.embedder.configured() {
            let e = self.embedder.clone();
            in_background("bf-embedder-load", move || e.warm());
        }
        let saved = self.saved.read().unwrap_or_else(|e| {
            eprintln!("bf-context: no workspace is resumed: {e:#}");
            Vec::new()
        });
        for root in saved.into_iter().filter(|root| root.is_dir()) {
            if let Err(e) = self.ensure(&root) {
                eprintln!("bf-context: could not resume {}: {e:#}", root.display());
            }
        }
    }

    /// Never waits: clients take a service that does not answer this for gone.
    pub fn health(&self) -> Health {
        Health {
            version: env!("CARGO_PKG_VERSION"),
            embeddings: self.embedder.state(),
            embeddings_error: self.embedder.error(),
            compress: self.compressor.state(),
            compress_error: self.compressor.error(),
            workspaces: self.open.load(Ordering::SeqCst),
        }
    }

    /// Why a search runs without its embedding model, when it does ([`LazyEmbedder::notice`]).
    pub fn search_notice(&self) -> Option<String> {
        self.embedder.notice()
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
        // Before its file is opened: whoever deletes the files of removed workspaces keeps
        // those of the workspaces on the list.
        let listed = self.saved.add_to(ws.keys().cloned().collect(), &root);
        let entry = self.open(&root).inspect_err(|_| {
            if matches!(listed, Ok(true)) {
                if let Err(e) = self.saved.remove(&root) {
                    eprintln!("bf-context: {} could not be opened, and stays on the saved list: {e:#}", root.display());
                }
            }
        })?;
        // An older note would undo a removal by another process.
        self.unlisted.lock().unwrap().retain(|r| *r != root);
        match listed {
            // Its file is in use again, and nobody deletes it any more.
            Ok(_) => self.leftovers.forget(&root),
            Err(e) => {
                eprintln!("bf-context: {} is indexed, but not resumed with the next start: {e:#}", root.display());
                self.unlisted.lock().unwrap().push(root.clone());
            }
        }
        let index = entry.index.clone();
        ws.insert(root, entry);
        self.open.store(ws.len(), Ordering::SeqCst);
        Ok(index)
    }

    /// Try once more to put the open workspaces on the saved list that are not there because
    /// it could not be written when they were opened.
    fn list_again(&self) {
        let ws = self.workspaces.lock().unwrap();
        let mut unlisted = self.unlisted.lock().unwrap();
        while let Some(root) = unlisted.last() {
            if ws.contains_key(root) {
                if let Err(e) = self.saved.add_to(ws.keys().cloned().collect(), root) {
                    eprintln!("bf-context: {} is still not on the saved list: {e:#}", root.display());
                    return;
                }
                self.leftovers.forget(root);
            }
            unlisted.pop();
        }
    }

    /// Open the index of `root`, watch the folder, and scan and embed it in the background.
    fn open(&self, root: &Path) -> Result<Entry> {
        let embedder: Option<Arc<dyn Embedder>> =
            if self.embedder.configured() { Some(self.embedder.clone() as Arc<dyn Embedder>) } else { None };
        let index = Arc::new(Index::open(root, &paths::index_db(&self.data_dir, root), embedder)?);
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
        Ok(Entry { index, _watch: watch })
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
}

#[cfg(test)]
mod tests;
