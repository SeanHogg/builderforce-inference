use std::cell::Cell;
use std::sync::Arc;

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
    /// Whether the engines it loads have lost their GPU by the next request.
    gpu_lost: Cell<bool>,
    /// Whether the engines it loads are on the GPU.
    on_gpu: Cell<bool>,
    /// A share for each engine that lives.
    memory: Arc<()>,
    /// The engines that lived when the last load began.
    beside: Cell<usize>,
    /// The next load fails.
    fail_next: Cell<bool>,
}

impl Served {
    /// The store holds `org--m/Q4.gguf`, aliased `q`.
    fn new() -> Self {
        let store = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(store.path().join("org--m")).unwrap();
        std::fs::write(store.path().join("org--m").join("Q4.gguf"), b"GGUF").unwrap();
        std::fs::write(store.path().join("aliases.toml"), "[aliases]\nq = \"org--m/Q4.gguf\"\n").unwrap();
        Self {
            store,
            state: AppState::new(ServerConfig::default()),
            adapter: None,
            loads: Cell::new(0),
            resolved: Cell::new(0),
            gpu_lost: Cell::new(false),
            on_gpu: Cell::new(false),
            memory: Arc::new(()),
            beside: Cell::new(0),
            fail_next: Cell::new(false),
        }
    }

    /// The store of [`Self::new`] and `org--m/Q8.gguf`, another model.
    fn with_two_models() -> Self {
        let served = Self::new();
        std::fs::write(served.store.path().join("org--m").join("Q8.gguf"), b"GGUF, another").unwrap();
        served
    }

    /// The name of the model that `/api/ps` shows.
    fn published(&self) -> Option<String> {
        self.state.inner.published.read().as_ref().map(|m| m.name.clone())
    }

    /// Ask for `name`: the loads and the resolutions so far, and the name reported.
    fn ask(&self, name: &str) -> (usize, usize, String) {
        assert!(self.try_ask(name).is_ok(), "{name}");
        let slot = self.state.inner.engine.lock();
        (self.loads.get(), self.resolved.get(), slot.as_ref().unwrap().name.clone())
    }

    fn try_ask(&self, name: &str) -> Result<(), ApiError> {
        let resolve = |name: &str, options: &EngineOptions| {
            self.resolved.set(self.resolved.get() + 1);
            let options = EngineOptions { lora_adapter: self.adapter.clone(), ..options.clone() };
            resolve_in_at(&scan_store(self.store.path()).unwrap(), self.store.path(), name, &options)
        };
        let load = |_: &Path, _| {
            self.loads.set(self.loads.get() + 1);
            self.beside.set(Arc::strong_count(&self.memory) - 1);
            anyhow::ensure!(!self.fail_next.take(), "out of memory");
            let engine = Scripted {
                gpu_lost: self.gpu_lost.get(),
                on_gpu: self.on_gpu.get(),
                memory: Some(Arc::clone(&self.memory)),
                ..Scripted::saying(&["a"], 1)
            };
            Ok((Box::new(engine) as Box<dyn crate::engine_port::ServeEngine>, 1.0))
        };
        let mut slot = self.state.inner.engine.lock();
        ensure_loaded_by(&mut slot, &self.state.inner, name, resolve, load)
    }
}

#[test]
fn regression_a_model_on_the_gpu_goes_before_another_is_loaded() {
    // regression: it stayed until the other one was loaded, which found the GPU full.
    for (on_gpu, beside) in [(true, 0), (false, 1)] {
        let served = Served::with_two_models();
        served.on_gpu.set(on_gpu);
        served.ask("Q4");
        assert_eq!(served.ask("Q8"), (2, 2, "Q8".into()));
        assert_eq!(served.beside.get(), beside, "on the GPU: {on_gpu}");
        assert_eq!(Arc::strong_count(&served.memory), 2, "only the new one lives");
        assert_eq!(served.published().as_deref(), Some("Q8"));
    }
}

#[test]
fn regression_a_model_that_made_room_for_one_that_did_not_load_answers_again() {
    // regression: it was gone, and a request that named no model found none.
    for (asked, answers) in [("", "Q4"), ("Q4", "Q4"), ("Q8", "Q8")] {
        let served = Served::with_two_models();
        served.on_gpu.set(true);
        served.ask("Q4");
        served.fail_next.set(true);
        assert!(served.try_ask("Q8").is_err());
        assert_eq!((served.beside.get(), served.published()), (0, None), "it made room");
        // It is remembered until a model has loaded, not until one is tried.
        served.fail_next.set(true);
        assert!(served.try_ask(asked).is_err());
        assert_eq!(served.ask(asked), (4, 4, answers.into()), "{asked:?}");
        assert_eq!(served.ask("").2, answers, "the loaded one, {asked:?}");

        *served.state.inner.engine.lock() = None;
        assert!(matches!(served.try_ask(""), Err(ApiError::NoModel)), "forgotten, {asked:?}");
    }
}

#[test]
fn a_name_that_leads_nowhere_keeps_the_model_that_is_loaded() {
    for on_gpu in [true, false] {
        let served = Served::with_two_models();
        served.on_gpu.set(on_gpu);
        served.ask("Q4");
        assert!(served.try_ask("no-such-model").is_err());
        assert_eq!((served.loads.get(), served.published().as_deref()), (1, Some("Q4")));
        assert_eq!(served.ask("Q4").0, 1, "not loaded again");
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
fn regression_a_model_whose_gpu_is_gone_is_loaded_again_by_any_of_its_names() {
    // regression: it was kept, and every request failed until the server was restarted.
    for asked in ["q", "Q4"] {
        let served = Served::new();
        served.gpu_lost.set(true);
        served.ask("q");
        assert!(served.state.inner.engine.lock().as_ref().unwrap().is_outdated(), "dropped before the next load");
        served.gpu_lost.set(false);
        assert_eq!(served.ask(asked), (2, 2, asked.into()));
        assert_eq!(served.ask(asked), (2, 2, asked.into()), "and then kept");
    }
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
