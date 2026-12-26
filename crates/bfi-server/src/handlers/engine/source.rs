//! What the loaded engine was loaded from, so a request that names the same file another
//! way (its alias, its stem) keeps the engine instead of loading gigabytes again.

use std::path::Path;

use bfi_runtime::{EngineOptions, LoraDir, OnceReport, SpecDraft};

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
    model: StampedFile,
    adapter: Option<LoraDir>,
    adapter_files: Vec<StampedFile>,
    draft: Option<StampedFile>,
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
    /// there or cannot be read, which is then not loaded.
    pub(super) fn of(name: &str, path: &Path, adapter: Option<&LoraDir>) -> Option<Self> {
        // A path with no canonical form (some virtual drives) stands for itself.
        let real = bf_home::canonicalize(path).unwrap_or_else(|e| {
            eprintln!("bfi serve: {}: {e}", path.display());
            path.to_path_buf()
        });
        let model = StampedFile::now(real);
        let adapter_files = adapter.map(adapter_files).unwrap_or_default();
        let tenant_name = reaches_tenant(name).then(|| name.to_string());
        let identity =
            Identity { tenant_name, artifacts: Vec::new(), model, adapter: adapter.cloned(), adapter_files, draft: None };
        let source = Self { identity, resolved_by: Vec::new(), other_name: None };
        source.identity.model.was_there().then_some(source)
    }

    /// This source with the draft model it speculates by (`--draft-model`).
    fn drafted_by(mut self, draft: Option<&SpecDraft>) -> Self {
        self.identity.draft = draft.map(|d| StampedFile::now(d.path.clone()));
        self
    }

    /// This source, found as `origin` says: by the files it was resolved by, and by a path
    /// that still leads to the model file (a link may be pointed at another).
    fn resolved_by(mut self, origin: &Origin) -> Self {
        let model = &self.identity.model;
        let via = (origin.via != model.path()).then(|| model.reached_by(&origin.via));
        self.resolved_by = origin.resolved_by.iter().cloned().chain(via).collect();
        self.identity.artifacts = origin.artifacts.clone();
        self
    }

    /// Whether every file it was loaded from is still the one on disk: a stat of each.
    fn files_unchanged(&self) -> bool {
        let Identity { model, adapter_files, draft, .. } = &self.identity;
        std::iter::once(model).chain(adapter_files).chain(draft).all(StampedFile::is_unchanged)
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

/// The name a model loaded from `path` is reported under: the one asked for, else its stem.
fn reported_name(asked: &str, path: &Path) -> String {
    let stem = || path.file_stem().and_then(|s| s.to_str()).unwrap_or("default");
    if asked.is_empty() { stem() } else { asked }.to_string()
}

/// [`super::ensure_loaded`] over `resolve` ([`super::resolve_model`]) and `load`
/// ([`bfi_runtime::serve_metrics::timed_load`]). A name the engine does not answer to, or
/// that may lead to other files since ([`Loaded::is_fresh_for`]), is resolved; one that comes
/// to what is already loaded keeps it ([`Loaded::keep_for`]).
pub(super) fn ensure_loaded_by(
    slot: &mut Option<Loaded>,
    inner: &Inner,
    model: &str,
    resolve: impl Fn(&str, &EngineOptions) -> Result<ToLoad, ApiError>,
    load: impl Fn(&Path, EngineOptions) -> anyhow::Result<(Box<dyn ServeEngine>, f64)>,
) -> Result<(), ApiError> {
    let configured = inner.model_path.as_deref();
    let answering = slot.as_ref().filter(|loaded| configured.is_some() || model.is_empty() || loaded.answers_to(model));
    if answering.is_some_and(|loaded| loaded.is_fresh_for(model)) {
        return Ok(());
    }
    let outdated = answering.is_some();
    // The configured model, and one a request does not name, is loaded again under its name.
    let renewed = answering.filter(|_| configured.is_some() || model.is_empty()).map(|loaded| loaded.name.clone());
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
                if outdated || slot.as_ref().is_some_and(Loaded::is_outdated) {
                    inner.evict(slot);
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
    /// Whether a file it was loaded from changed since, whatever name asks.
    fn is_outdated(&self) -> bool {
        self.source.as_ref().is_some_and(|source| !source.files_unchanged())
    }

    /// Whether `name`, which this engine answers to, still leads to the files it was loaded
    /// from, unchanged. One with no source (put in place, not loaded from a file) always does.
    fn is_fresh_for(&self, name: &str) -> bool {
        self.source.as_ref().is_none_or(|source| match &source.other_name {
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
mod tests {
    use std::cell::Cell;

    use bfi_runtime::{scan_store, EngineOptions};

    use super::super::{ensure_loaded_by, resolve_in_at};
    use super::*;
    use crate::engine_port::scripted::Scripted;
    use crate::{AppState, ServerConfig};

    /// A server over a store of its own that counts its loads and its resolutions.
    struct Served {
        store: tempfile::TempDir,
        state: AppState,
        adapter: Option<LoraDir>,
        loads: Cell<usize>,
        resolved: Cell<usize>,
    }

    impl Served {
        /// The store holds `org--m/Q4.gguf`, aliased `q`.
        fn new() -> Self {
            let store = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(store.path().join("org--m")).unwrap();
            std::fs::write(store.path().join("org--m").join("Q4.gguf"), b"GGUF").unwrap();
            std::fs::write(store.path().join("aliases.toml"), "[aliases]\nq = \"org--m/Q4.gguf\"\n").unwrap();
            Self { store, state: AppState::new(ServerConfig::default()), adapter: None, loads: Cell::new(0), resolved: Cell::new(0) }
        }

        /// Ask for `name`: the loads and the resolutions so far, and the name reported.
        fn ask(&self, name: &str) -> (usize, usize, String) {
            let resolve = |name: &str, options: &EngineOptions| {
                self.resolved.set(self.resolved.get() + 1);
                let options = EngineOptions { lora_adapter: self.adapter.clone(), ..options.clone() };
                resolve_in_at(&scan_store(self.store.path()).unwrap(), self.store.path(), name, &options)
            };
            let load = |_: &Path, _| {
                self.loads.set(self.loads.get() + 1);
                Ok((Box::new(Scripted::saying(&["a"], 1)) as Box<dyn crate::engine_port::ServeEngine>, 1.0))
            };
            let mut slot = self.state.inner.engine.lock();
            assert!(ensure_loaded_by(&mut slot, &self.state.inner, name, resolve, load).is_ok(), "{name}");
            (self.loads.get(), self.resolved.get(), slot.as_ref().unwrap().name.clone())
        }
    }

    #[test]
    fn regression_the_same_file_by_another_name_is_loaded_once() {
        // regression (OWN-G021): the alias, then the listed stem, loaded the file twice.
        let served = Served::new();
        assert_eq!(served.ask("q"), (1, 1, "q".into()));
        assert_eq!(served.ask("Q4"), (1, 2, "q".into()), "kept, and still reported as it was");
        assert_eq!(served.ask("Q4"), (1, 2, "q".into()), "not even resolved again");
        assert_eq!(served.ask("q"), (1, 2, "q".into()));
        // Only the last other name is remembered; one before it is resolved again.
        assert_eq!(served.ask("org--m/Q4.gguf"), (1, 3, "q".into()));
        assert_eq!(served.ask("Q4"), (1, 4, "q".into()));
    }

    #[test]
    fn a_replaced_file_or_another_file_is_loaded_again() {
        let served = Served::new();
        served.ask("q");
        std::fs::write(served.store.path().join("org--m").join("Q4.gguf"), b"GGUF, replaced").unwrap();
        assert_eq!(served.ask("Q4"), (2, 2, "Q4".into()));
        std::fs::write(served.store.path().join("org--m").join("Q8.gguf"), b"GGUF, replaced").unwrap();
        assert_eq!(served.ask("Q8"), (3, 3, "Q8".into()));
    }

    #[test]
    fn another_adapter_over_the_same_file_is_loaded_again() {
        let mut served = Served::new();
        served.ask("q");
        served.adapter = Some(LoraDir::new("lora"));
        assert_eq!(served.ask("Q4"), (2, 2, "Q4".into()));
        assert_eq!(served.ask("q"), (2, 3, "Q4".into()), "the same one is not");
    }

    #[test]
    fn regression_two_weights_files_of_one_adapter_folder_are_two_adapters() {
        let mut served = Served::new();
        served.adapter = Some(LoraDir::new("lora"));
        served.ask("q");
        served.adapter = Some(LoraDir { weights_file: "adapter.safetensors".into(), ..LoraDir::new("lora") });
        assert_eq!(served.ask("Q4"), (2, 2, "Q4".into()), "the other file is loaded");
    }

    #[test]
    fn a_tenant_model_never_shares_an_engine() {
        // A tenant GGUF and a store link to that very file: one identity, were it asked.
        let file = tempfile::NamedTempFile::new().unwrap();
        let source = |name: &str| Source::of(name, file.path(), None);
        let loaded = |name: &str| Loaded {
            trace_id: None,
            name: name.into(),
            engine: Box::new(Scripted::default()),
            unreported_load_ms: 0.0,
            source: source(name),
            template_warning: Default::default(),
        };
        assert!(loaded("q").keep_for("Q4", source("Q4").as_ref()), "two store names do");
        assert!(!loaded("tenant/a1").keep_for("Q4", source("Q4").as_ref()));
        assert!(!loaded("q").keep_for("tenant/a1", source("tenant/a1").as_ref()));
        assert!(!loaded("tenant/a1").keep_for("tenant/a2", source("tenant/a2").as_ref()));
    }
}
