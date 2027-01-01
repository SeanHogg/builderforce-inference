//! What the loaded engine was loaded from, so a request that names the same file another
//! way (its alias, its stem) keeps the engine instead of loading gigabytes again.

use std::path::{Path, PathBuf};

use bfi_gguf::{model_files, model_name};
use bfi_runtime::{EngineOptions, Experts, HeldModel, LoraDir, OnceReport, SpecDraft};

use super::freshness::{adapter_files, Artifact, Origin, StampedFile};
use super::{load_error, named_model_options, reaches_tenant, spans, ApiError, ToLoad};
use crate::engine_port::ServeEngine;
use crate::{Inner, Loaded};

/// The model file, the adapter merged into it and the draft model beside it, as they were
/// when they were loaded. A file replaced since (another stamp) is another source: it is
/// loaded again.
#[derive(Debug, PartialEq)]
struct Identity {
    /// The name of a tenant model: an artifact answers under its own name and trace only,
    /// so its engine is never another name's. `None` for any other model.
    tenant_name: Option<String>,
    /// The artifacts a tenant model is made of, each with its tenant.
    artifacts: Vec<Artifact>,
    /// Every file of the model, the one it is opened by first ([`model_files`]).
    model: Vec<StampedFile>,
    adapter: Option<LoraDir>,
    adapter_files: Vec<StampedFile>,
    /// Every file of the draft model; none without one.
    draft: Vec<StampedFile>,
}

/// The identity of a loaded engine, and the last other name found to have it.
#[derive(Debug)]
pub(crate) struct Source {
    identity: Identity,
    /// What the name it is reported under was resolved by.
    resolved_by: Vec<StampedFile>,
    /// With what that name was resolved by: each name may come to lead elsewhere alone.
    other_name: Option<(String, Vec<StampedFile>)>,
}

impl Source {
    /// The source of the model `name`, whose GGUF is `path`: read BEFORE the load, so a file
    /// replaced during it never passes for what was loaded. `None` for a GGUF that is not
    /// there or cannot be read, which is then not loaded. One whose first part alone is there
    /// has a source: the load names the part that is missing.
    pub(crate) fn of(name: &str, path: &Path, adapter: Option<&LoraDir>) -> Option<Self> {
        // A path with no canonical form (some virtual drives) stands for itself.
        let real = |file: PathBuf| {
            bf_home::canonicalize(&file).unwrap_or_else(|e| {
                eprintln!("bfi serve: {}: {e}", file.display());
                file
            })
        };
        let model: Vec<_> = model_files(path).into_iter().map(|file| StampedFile::now(real(file))).collect();
        let adapter_files = adapter.map(adapter_files).unwrap_or_default();
        let tenant_name = reaches_tenant(name).then(|| name.to_string());
        let identity =
            Identity { tenant_name, artifacts: Vec::new(), model, adapter: adapter.cloned(), adapter_files, draft: Vec::new() };
        let source = Self { identity, resolved_by: Vec::new(), other_name: None };
        source.identity.model.first().is_some_and(StampedFile::was_there).then_some(source)
    }

    /// This source with the draft model it speculates by (`--draft-model`).
    fn drafted_by(mut self, draft: Option<&SpecDraft>) -> Self {
        let files = draft.map(|d| model_files(&d.path)).unwrap_or_default();
        self.identity.draft = files.into_iter().map(StampedFile::now).collect();
        self
    }

    /// This source, found as `origin` says: by the files it was resolved by, and by paths
    /// that still lead to the model's files (a link may be pointed at another).
    fn resolved_by(mut self, origin: &Origin) -> Self {
        let paths = model_files(&origin.via);
        let reached = paths.iter().zip(&self.identity.model);
        let via = reached.filter(|(path, file)| path.as_path() != file.path()).map(|(path, file)| file.reached_by(path));
        self.resolved_by = origin.resolved_by.iter().cloned().chain(via).collect();
        self.identity.artifacts = origin.artifacts.clone();
        self
    }

    /// Every file it was loaded from: the model's, its adapter's and its draft model's.
    fn files(&self) -> impl Iterator<Item = &StampedFile> {
        let Identity { model, adapter_files, draft, .. } = &self.identity;
        model.iter().chain(adapter_files).chain(draft)
    }

    /// Where the files it was loaded from are.
    pub(crate) fn paths(&self) -> impl Iterator<Item = &Path> {
        self.files().map(StampedFile::path)
    }

    /// Whether every file it was loaded from is still the one on disk: a stat of each.
    fn files_unchanged(&self) -> bool {
        self.files().all(StampedFile::is_unchanged)
    }

    /// [`Self::files_unchanged`], and each of `resolved_by` is unchanged too.
    fn is_fresh_by(&self, resolved_by: &[StampedFile]) -> bool {
        self.files_unchanged() && resolved_by.iter().all(StampedFile::is_unchanged)
    }

    /// [`Self::is_fresh_by`] what its own name was resolved by.
    fn is_fresh(&self) -> bool {
        self.is_fresh_by(&self.resolved_by)
    }
}

/// The name a model loaded from `path` is reported under: the one asked for, else the one
/// its file has ([`model_name`]).
fn reported_name(asked: &str, path: &Path) -> String {
    if asked.is_empty() { model_name(path).unwrap_or_else(|| "default".to_string()) } else { asked.to_string() }
}

/// [`super::ensure_loaded`] over `resolve` ([`super::resolve_model`]), `needs_room`
/// ([`bfi_runtime::needs_the_room`]) and `load` ([`bfi_runtime::serve_metrics::timed_load`]). A name
/// the engine does not answer to, or that may lead to other files since
/// ([`Loaded::is_fresh_for`]), is resolved; one that comes to what is already loaded keeps it
/// ([`Loaded::keep_for`]).
pub(super) fn ensure_loaded_by(
    slot: &mut Option<Loaded>,
    inner: &Inner,
    model: &str,
    resolve: impl Fn(&str, &EngineOptions) -> Result<ToLoad, ApiError>,
    needs_room: impl Fn(&Path, &EngineOptions, HeldModel) -> bool,
    load: impl Fn(&Path, EngineOptions) -> anyhow::Result<(Box<dyn ServeEngine>, f64)>,
) -> Result<(), ApiError> {
    let configured = inner.model_path.as_deref();
    let answering = slot.as_ref().filter(|loaded| configured.is_some() || model.is_empty() || loaded.answers_to(model));
    if answering.is_some_and(|loaded| loaded.is_fresh_for(model)) {
        return Ok(());
    }
    let outdated = answering.is_some();
    // The configured model, and one a request does not name, is loaded again under its name.
    // With none loaded, that is the one that made room for a model that did not load.
    let renewed = (configured.is_some() || model.is_empty())
        .then(|| answering.map(|loaded| loaded.name.clone()).or_else(|| inner.made_room.lock().clone()))
        .flatten();
    let model = renewed.as_deref().unwrap_or(model);

    let mut again = false;
    // An engine loaded for a name that may have come to lead elsewhere meanwhile.
    let mut unplaced: Option<(Box<dyn ServeEngine>, f64, Source)> = None;
    loop {
        let (path, options, origin) = match configured {
            Some(p) => (p.to_path_buf(), inner.engine_options.clone(), Origin::configured(p)),
            None if !model.is_empty() => resolve(model, &named_model_options(&inner.engine_options))?,
            None => return Err(ApiError::NoModel),
        };
        let source = Source::of(model, &path, options.lora_adapter.as_ref())
            .map(|s| s.drafted_by(options.spec_draft.as_ref()).resolved_by(&origin));
        if let Some(loaded) = slot.as_mut() {
            if loaded.keep_for(model, source.as_ref()) {
                // A manifest replaced since may name another journey; one that names none
                // goes on with the trace the engine was loaded under.
                loaded.trace_id = origin.trace_id.or(loaded.trace_id.take());
                return Ok(());
            }
        }
        let trace_id = origin.load_trace();
        // One of other files is dropped here, before those are loaded.
        let same = unplaced.take().filter(|(_, _, of)| source.as_ref().is_some_and(|s| s.identity == of.identity));

        let start = std::time::Instant::now();
        let loaded = match (same, &source) {
            (Some((engine, load_ms, _)), _) => Ok((engine, load_ms)),
            (None, Some(_)) => {
                // Nothing asks for an outdated engine again, and both may not fit in memory.
                // One on the GPU always goes first: what it holds there is not swapped out, so
                // the new model would get a shorter context, or no room at all. So does one that
                // leaves the new model too little memory: that would read its experts from disk
                // for as long as it is loaded, or be refused. One that would be refused even
                // without it does not get its place. The load asks again what is available,
                // after this.
                if let Some(held) = slot.as_ref() {
                    let unwanted = outdated || held.is_outdated();
                    let pages = matches!(held.engine.experts(), Some(Experts::Paged { .. }));
                    let gives = HeldModel { pages, bytes: held.engine.held_bytes() };
                    if unwanted || held.engine.is_on_gpu() || needs_room(&path, &options, gives) {
                        let made_room = (!unwanted).then(|| held.name.clone());
                        inner.evict(slot, made_room);
                    }
                }
                load(&path, options)
            }
            // Never loaded unstamped: a replacement of it could not be told.
            (None, None) => Err(anyhow::anyhow!("the model file cannot be read")),
        };
        // Files replaced during the load may have been read half old, half new. Loaded once
        // more; if they changed again, the next request finds the engine outdated.
        if source.as_ref().is_some_and(|s| !s.files_unchanged()) {
            let failed = loaded.as_ref().err().map(|e| format!(" ({e:#})")).unwrap_or_default();
            let next = if again { "its answer may mix them, and the next request loads it again" } else { "loading it again" };
            eprintln!("bfi serve: {}: its files changed while it loaded{failed}; {next}", path.display());
            if !again {
                again = true;
                continue;
            }
        }
        match (loaded, source) {
            // Only what the name was resolved by changed: resolved once more, and kept if it
            // comes to the same files.
            (Ok((engine, load_ms)), Some(source)) if !again && !source.is_fresh() => {
                again = true;
                unplaced = Some((engine, load_ms, source));
            }
            (Ok((engine, load_ms)), source) => {
                let name = reported_name(model, &path);
                inner.install(slot, Loaded { trace_id, name, engine, unreported_load_ms: load_ms, source, template_warning: OnceReport::default() });
                return Ok(());
            }
            (Err(e), _) => {
                if let Some(trace) = &trace_id {
                    spans::load_failed(trace, model, start.elapsed());
                }
                return Err(load_error(&path, &e));
            }
        }
    }
}

impl Loaded {
    /// Whether no request is for it any more, whatever name asks: a file it was loaded from
    /// changed since, or its GPU is gone.
    fn is_outdated(&self) -> bool {
        self.engine.outlived_its_gpu() || self.source.as_ref().is_some_and(|source| !source.files_unchanged())
    }

    /// Whether `name`, which this engine answers to, still leads to the files it was loaded
    /// from, unchanged. One with no source (put in place, not loaded from a file) always does.
    /// One whose GPU is gone is loaded again, on the CPU.
    fn is_fresh_for(&self, name: &str) -> bool {
        !self.engine.outlived_its_gpu() && self.source.as_ref().is_none_or(|source| match &source.other_name {
            Some((other, resolved_by)) if other == name => source.is_fresh_by(resolved_by),
            _ => source.is_fresh(),
        })
    }

    /// Whether a request for `name` is for this engine without asking the store: its own
    /// name, or the last other one [`Self::keep_for`] matched.
    fn answers_to(&self, name: &str) -> bool {
        self.name == name || self.source.as_ref().is_some_and(|s| s.other_name.as_ref().is_some_and(|(other, _)| other == name))
    }

    /// Whether this engine was loaded from `wanted`, which `name` resolved to. It then
    /// answers to `name` too, by what that was resolved by now, and is still reported under
    /// its own.
    fn keep_for(&mut self, name: &str, wanted: Option<&Source>) -> bool {
        if self.engine.outlived_its_gpu() {
            return false;
        }
        match (self.source.as_mut(), wanted) {
            (Some(source), Some(wanted)) if source.identity == wanted.identity => {
                let resolved_by = wanted.resolved_by.clone();
                if self.name == name {
                    source.resolved_by = resolved_by;
                } else {
                    source.other_name = Some((name.to_string(), resolved_by));
                }
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests;
