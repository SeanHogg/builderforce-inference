//! What is asked for again after its files changed, over a store on disk: the "engine" is
//! scripted, and each load records the bytes it read.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicUsize, Weak};
use std::time::{Duration, SystemTime};

use bfi_runtime::manifest::{MANIFEST_FILE, TENANT_DIR};
use bfi_runtime::{scan_store, EngineOptions, LoraDir, SpecDraft};

use super::super::{ensure_loaded_by, resolve_in_at, ApiError};
use crate::engine_port::{scripted::Scripted, ServeEngine};
use crate::{AppState, ServerConfig};

mod artifacts;
mod names;
mod parts;
mod swaps;

type Hook = RefCell<Option<Box<dyn FnOnce()>>>;

struct Store {
    dir: tempfile::TempDir,
    state: AppState,
    /// The adapter a plain model loads under (a tenant one brings its own).
    adapter: Option<LoraDir>,
    /// What each load read: the GGUF's bytes, then the adapter's two files', then the draft's.
    loads: RefCell<Vec<Vec<String>>>,
    resolved: Cell<usize>,
    /// Run once, after the next scan and before what it found is resolved.
    after_scan: Hook,
    /// Run once, after the next load has read its files.
    after_read: Hook,
    /// What replaces the GGUF of [`Store::gguf`] after each load has read it, the last first.
    replacements: RefCell<Vec<&'static str>>,
    /// Run once, after the next load has read an adapter's configuration, before its weights.
    after_config: Hook,
    /// The next load fails, once its files are read.
    fail_next: Cell<bool>,
    /// Alive while the last engine loaded is in memory.
    last_engine: RefCell<Weak<AtomicUsize>>,
    /// Whether the engine before it was in memory, or published, when the last load began.
    loaded_beside: Cell<bool>,
}

impl Store {
    /// A store of `org--m/Q4.gguf`, aliased `q`.
    fn new() -> Self {
        let store = Self::serving(ServerConfig::default());
        write(&store.gguf(), "weights one");
        write(&store.dir.path().join("aliases.toml"), "[aliases]\nq = \"org--m/Q4.gguf\"\n");
        store
    }

    fn serving(config: ServerConfig) -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            state: AppState::new(config),
            adapter: None,
            loads: RefCell::default(),
            resolved: Cell::new(0),
            after_scan: Hook::default(),
            after_read: Hook::default(),
            replacements: RefCell::default(),
            after_config: Hook::default(),
            fail_next: Cell::new(false),
            last_engine: RefCell::default(),
            loaded_beside: Cell::new(false),
        }
    }

    fn gguf(&self) -> PathBuf {
        self.dir.path().join("org--m").join("Q4.gguf")
    }

    /// Install the tenant artifact `id` of `format`: its files, then its manifest.
    fn install(&self, id: &str, format: &str, base: Option<&str>, files: &[(&str, &str)]) -> PathBuf {
        let dir = self.dir.path().join(TENANT_DIR).join(id);
        for (path, text) in files {
            write(&dir.join(path), text);
        }
        write(&dir.join(MANIFEST_FILE), &manifest_of(id, format, base, files));
        dir
    }

    fn install_adapter(&self) -> PathBuf {
        let files = [("adapter_config.json", CONFIG), ("adapter_model.safetensors", "lora one")];
        self.install("lora", "lora-adapter", Some("base"), &files)
    }

    /// Ask for `name`, as one request does: the name the engine that answers it reports.
    fn ask(&self, name: &str) -> Result<String, ApiError> {
        let resolve = |name: &str, options: &EngineOptions| {
            self.resolved.set(self.resolved.get() + 1);
            let options = EngineOptions { lora_adapter: self.adapter.clone(), ..options.clone() };
            let scan = scan_store(self.dir.path()).unwrap();
            run(&self.after_scan);
            resolve_in_at(&scan, self.dir.path(), name, &options)
        };
        let load = |path: &Path, options: EngineOptions| {
            let mut files = vec![path.to_path_buf()];
            if let Some(lora) = &options.lora_adapter {
                files.extend([lora.dir.join("adapter_config.json"), lora.dir.join(&lora.weights_file)]);
            }
            files.extend(options.spec_draft.map(|draft| draft.path));
            let published = self.state.inner.published.read().is_some();
            self.loaded_beside.set(published || self.last_engine.borrow().upgrade().is_some());
            let mut read = Vec::new();
            for (at, file) in files.iter().enumerate() {
                read.push(std::fs::read_to_string(file)?);
                if at == 1 {
                    run(&self.after_config);
                }
            }
            self.loads.borrow_mut().push(read);
            run(&self.after_read);
            if let Some(next) = self.replacements.borrow_mut().pop() {
                write(&self.gguf(), next);
            }
            anyhow::ensure!(!self.fail_next.take(), "out of memory");
            let engine = Scripted::saying(&["a"], 1);
            *self.last_engine.borrow_mut() = std::sync::Arc::downgrade(&engine.made);
            Ok((Box::new(engine) as Box<dyn ServeEngine>, 1.0))
        };
        let mut slot = self.state.inner.engine.lock();
        ensure_loaded_by(&mut slot, &self.state.inner, name, resolve, |_, _, _| false, load)?;
        Ok(slot.as_ref().unwrap().name.clone())
    }

    /// Ask for `name`, which is served: the loads so far.
    fn served(&self, name: &str) -> usize {
        self.ask(name).unwrap_or_else(|e| panic!("{name}: {}", e.message()));
        self.loads.borrow().len()
    }

    /// The last load's bytes of file `at` (0 the GGUF, 1 the configuration, 2 the weights).
    fn last_read(&self, at: usize) -> String {
        self.loads.borrow().last().unwrap()[at].clone()
    }
}

/// The manifest of the tenant artifact `id` of `format`, over `base`, of `files`.
fn manifest_of(id: &str, format: &str, base: Option<&str>, files: &[(&str, &str)]) -> String {
    let listed: Vec<_> = files
        .iter()
        .map(|(path, text)| serde_json::json!({ "path": path, "sha256": "a".repeat(64), "bytes": text.len() }))
        .collect();
    let mut manifest = serde_json::json!({
        "id": id, "tenantId": 42, "format": format, "architecture": "qwen3",
        "files": listed, "license": "apache-2.0", "provenance": {}
    });
    if let Some(base) = base {
        manifest["adapterOf"] = base.into();
    }
    manifest.to_string()
}

const CONFIG: &str = r#"{"r":8}"#;

fn run(hook: &Hook) {
    let hook = hook.borrow_mut().take();
    if let Some(hook) = hook {
        hook();
    }
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// Rewrite `path` with `text` at a modification time its last one cannot equal.
fn rewrite_later(path: &Path, text: &str) {
    let before = std::fs::metadata(path).unwrap().modified().unwrap();
    write(path, text);
    let file = std::fs::File::options().write(true).open(path).unwrap();
    file.set_modified(before.max(SystemTime::now()) + Duration::from_secs(60)).unwrap();
}

#[test]
fn an_unchanged_file_keeps_its_engine_without_asking_the_store() {
    let store = Store::new();
    for name in ["q", "q", "", "q"] {
        assert_eq!(store.served(name), 1, "{name:?}");
    }
    assert_eq!(store.resolved.get(), 1, "a fresh engine costs no store scan");
}

#[test]
fn regression_the_same_name_serves_the_replaced_file() {
    // regression (M1): the name matched, so its replaced weights were never looked at.
    let store = Store::new();
    store.served("q");
    write(&store.gguf(), "weights two, longer");
    assert_eq!(store.served("q"), 2);
    assert_eq!(store.last_read(0), "weights two, longer");
    assert_eq!(store.served("q"), 2, "and is kept again");
    // The same length, at another time.
    rewrite_later(&store.gguf(), "weights 3wo, longer");
    assert_eq!(store.served("q"), 3);
    assert_eq!(store.last_read(0), "weights 3wo, longer");
}

#[test]
fn regression_a_remembered_other_name_serves_the_replaced_file() {
    let store = Store::new();
    store.served("q");
    assert_eq!(store.served("Q4"), 1, "the same file by its other name");
    write(&store.gguf(), "weights two, longer");
    assert_eq!(store.served("Q4"), 2);
    assert_eq!(store.last_read(0), "weights two, longer");
}

#[test]
fn regression_a_request_naming_no_model_serves_the_replaced_file_under_its_name() {
    let store = Store::new();
    store.served("q");
    write(&store.gguf(), "weights two, longer");
    assert_eq!(store.ask("").ok().as_deref(), Some("q"));
    assert_eq!(store.last_read(0), "weights two, longer");
}

#[test]
fn regression_a_file_replaced_while_it_loads_is_loaded_again() {
    let store = Store::new();
    let gguf = store.gguf();
    *store.after_read.borrow_mut() = Some(Box::new(move || write(&gguf, "weights two, longer")));
    assert_eq!(store.served("q"), 2, "by the same request");
    assert_eq!(store.last_read(0), "weights two, longer");
    assert_eq!(store.served("q"), 2, "and is kept");
}

#[test]
fn regression_a_file_missing_during_its_replacement_is_refused_then_served() {
    let store = Store::new();
    store.served("q");
    std::fs::remove_file(store.gguf()).unwrap();
    assert!(matches!(store.ask("q"), Err(ApiError::NoModel)));
    assert!(matches!(store.ask(""), Err(ApiError::NoModel)));
    write(&store.gguf(), "weights two, longer");
    assert_eq!(store.served("q"), 2);
    assert_eq!(store.last_read(0), "weights two, longer");
}

#[test]
fn regression_replaced_adapter_weights_or_configuration_are_loaded_again() {
    let mut store = Store::new();
    let lora = store.dir.path().join("lora");
    write(&lora.join("adapter_config.json"), CONFIG);
    write(&lora.join("picked.safetensors"), "lora one");
    write(&lora.join("other.safetensors"), "not selected");
    store.adapter = Some(LoraDir { weights_file: "picked.safetensors".into(), ..LoraDir::new(&lora) });
    assert_eq!((store.served("q"), store.served("q")), (1, 1));
    rewrite_later(&lora.join("picked.safetensors"), "lora two");
    assert_eq!((store.served("q"), store.last_read(2)), (2, "lora two".into()));
    rewrite_later(&lora.join("adapter_config.json"), r#"{"r":4}"#);
    assert_eq!((store.served("q"), store.last_read(1)), (3, r#"{"r":4}"#.into()));
    rewrite_later(&lora.join("other.safetensors"), "still not   ");
    assert_eq!(store.served("q"), 3, "a file that was not loaded decides nothing");
    // By another name of the file too: the adapter's bytes are part of what it is.
    rewrite_later(&lora.join("picked.safetensors"), "lora 3wo");
    assert_eq!((store.served("Q4"), store.last_read(2)), (4, "lora 3wo".into()));
}

#[test]
fn regression_a_removed_or_invalidated_tenant_model_stops_being_served() {
    let store = Store::new();
    let files = [("model.gguf", "tenant one")];
    let dir = store.install("base", "gguf", None, &files);
    assert_eq!((store.served("tenant/base"), store.served("tenant/base")), (1, 1));
    assert_eq!(store.resolved.get(), 1);
    // Invalidated: its files are all there, its completion marker is not.
    std::fs::remove_file(dir.join(MANIFEST_FILE)).unwrap();
    assert!(matches!(store.ask("tenant/base"), Err(ApiError::NotFound(_))));
    assert!(matches!(store.ask(""), Err(ApiError::NotFound(_))), "nor to a request that names none");
    store.install("base", "gguf", None, &files);
    store.served("tenant/base");
    // Removed whole.
    std::fs::remove_dir_all(&dir).unwrap();
    for _ in 0..2 {
        assert!(matches!(store.ask("tenant/base"), Err(ApiError::NotFound(_))));
    }
}

#[test]
fn regression_a_replaced_tenant_model_is_loaded_again_by_its_name() {
    let store = Store::new();
    store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    store.served("tenant/base");
    store.install("base", "gguf", None, &[("model.gguf", "tenant two, longer")]);
    assert_eq!((store.served("tenant/base"), store.last_read(0)), (2, "tenant two, longer".into()));
    // Another file, the first one left in place: only the manifest says so.
    store.install("base", "gguf", None, &[("model-v3.gguf", "tenant three")]);
    assert_eq!((store.served("tenant/base"), store.last_read(0)), (3, "tenant three".into()));
}

#[test]
fn regression_a_tenant_adapter_follows_its_files_and_its_base() {
    let store = Store::new();
    let base = store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    let lora = store.install_adapter();
    assert_eq!((store.served("tenant/lora"), store.served("tenant/lora")), (1, 1));
    rewrite_later(&lora.join("adapter_model.safetensors"), "lora two");
    assert_eq!((store.served("tenant/lora"), store.last_read(2)), (2, "lora two".into()));
    rewrite_later(&lora.join("adapter_config.json"), r#"{"r":4}"#);
    assert_eq!((store.served("tenant/lora"), store.last_read(1)), (3, r#"{"r":4}"#.into()));
    rewrite_later(&base.join("model.gguf"), "tenant 2wo");
    assert_eq!((store.served("tenant/lora"), store.last_read(0)), (4, "tenant 2wo".into()));
    // An invalidated base is not installed, for the adapter over it as for itself.
    std::fs::remove_file(base.join(MANIFEST_FILE)).unwrap();
    assert!(matches!(store.ask("tenant/lora"), Err(ApiError::BaseMissing(b)) if b == "adapter_base_missing: tenant/base"));
}

#[test]
fn regression_a_tenant_adapter_follows_weights_of_another_name_in_a_folder() {
    // The stamp is of the file the manifest's rule picks, whatever its name or folder.
    let store = Store::new();
    store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    let files = [("peft/adapter_config.json", CONFIG), ("peft/my-lora.safetensors", "lora one")];
    let lora = store.install("lora", "lora-adapter", Some("base"), &files);
    assert_eq!((store.served("tenant/lora"), store.served("tenant/lora")), (1, 1));
    rewrite_later(&lora.join("peft").join("my-lora.safetensors"), "lora two");
    assert_eq!((store.served("tenant/lora"), store.last_read(2)), (2, "lora two".into()));
    assert_eq!(store.served("tenant/lora"), 2, "and is kept again");
}

#[test]
fn regression_a_manifest_replaced_after_it_was_read_is_read_again() {
    let store = Store::new();
    let dir = store.install("base", "gguf", None, &[("model.gguf", "tenant one")]);
    let manifest = dir.join(MANIFEST_FILE);
    let next = std::fs::read_to_string(&manifest).unwrap().replace("apache-2.0", "mit");
    *store.after_scan.borrow_mut() = Some(Box::new(move || write(&manifest, &next)));
    assert_eq!((store.served("tenant/base"), store.resolved.get()), (1, 2), "read again, and it lists the file just loaded");
    assert_eq!((store.served("tenant/base"), store.resolved.get()), (1, 2), "and it is the one held to");
}

#[test]
fn regression_a_replaced_draft_model_is_loaded_again() {
    let dir = tempfile::tempdir().unwrap();
    let (model, draft) = (dir.path().join("mine.gguf"), dir.path().join("draft.gguf"));
    write(&model, "weights one");
    write(&draft, "draft one");
    let engine = EngineOptions { spec_draft: Some(SpecDraft { path: draft.clone(), draft_len: 4 }), ..EngineOptions::default() };
    let store = Store::serving(ServerConfig { model_path: Some(model), engine, ..ServerConfig::default() });
    assert_eq!((store.served(""), store.served("")), (1, 1));
    write(&draft, "draft two, longer");
    assert_eq!((store.served(""), store.last_read(1)), (2, "draft two, longer".into()));
    assert_eq!(store.served(""), 2);
}

#[test]
fn regression_a_configured_model_answers_any_name_and_is_loaded_again_only_when_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mine.gguf");
    write(&path, "weights one");
    let store = Store::serving(ServerConfig { model_path: Some(path.clone()), ..ServerConfig::default() });
    assert_eq!(store.ask("").ok().as_deref(), Some("mine"));
    assert_eq!(store.ask("gpt-4o").ok().as_deref(), Some("mine"));
    assert_eq!(store.loads.borrow().len(), 1);
    write(&path, "weights two, longer");
    assert_eq!(store.ask("gpt-4o").ok().as_deref(), Some("mine"), "still reported as it was");
    assert_eq!((store.served("tenant/any"), store.last_read(0)), (2, "weights two, longer".into()));
    assert_eq!(store.resolved.get(), 0, "a configured model is never looked up in the store");
}
