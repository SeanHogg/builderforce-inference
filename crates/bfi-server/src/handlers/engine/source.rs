//! What the loaded engine was loaded from, so a request that names the same file another
//! way (its alias, its stem) keeps the engine instead of loading gigabytes again.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use bfi_runtime::LoraDir;

use super::reaches_tenant;
use crate::Loaded;

/// The model file as it was when it was loaded, and the adapter merged into it. A file
/// replaced since (another size or time) is another source: it is loaded again.
#[derive(Debug, PartialEq)]
struct Identity {
    path: PathBuf,
    len: u64,
    modified: SystemTime,
    adapter: Option<LoraDir>,
}

/// The identity of a loaded engine, and the last other name found to have it.
#[derive(Debug)]
pub(crate) struct Source {
    identity: Identity,
    other_name: Option<String>,
}

impl Source {
    /// The source of the model `name`, whose GGUF is `path`: read BEFORE the load, so a file
    /// replaced during it never passes for what was loaded. `None`, which is never shared,
    /// for a tenant model (an artifact answers under its own name and trace only) and for a
    /// file that cannot be read (logged; the load then says why).
    pub(super) fn of(name: &str, path: &Path, adapter: Option<&LoraDir>) -> Option<Self> {
        if reaches_tenant(name) {
            return None;
        }
        let read = || -> std::io::Result<Identity> {
            let md = std::fs::metadata(path)?;
            Ok(Identity { path: bf_home::canonicalize(path)?, len: md.len(), modified: md.modified()?, adapter: adapter.cloned() })
        };
        let identity = read().inspect_err(|e| eprintln!("bfi serve: {}: {e}", path.display())).ok()?;
        Some(Self { identity, other_name: None })
    }
}

impl Loaded {
    /// Whether a request for `name` is for this engine without asking the store: its own
    /// name, or the last other one [`Self::keep_for`] matched.
    pub(super) fn answers_to(&self, name: &str) -> bool {
        self.name == name || self.source.as_ref().is_some_and(|s| s.other_name.as_deref() == Some(name))
    }

    /// Whether this engine was loaded from `wanted`, which `name` resolved to. It then
    /// answers to `name` too, and is still reported under its own.
    pub(super) fn keep_for(&mut self, name: &str, wanted: Option<&Source>) -> bool {
        match (self.source.as_mut(), wanted) {
            (Some(source), Some(wanted)) if source.identity == wanted.identity => {
                source.other_name = Some(name.to_string());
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
