//! A tenant artifact whose manifest, or what it lists, changes between requests: what loads
//! is loaded again, and the engine is kept when it comes to the very same artifact and files.

use super::*;

const NAMES: [&str; 2] = ["tenant/base", "tenant/lora"];
const TWO: [(&str, &str); 2] = [("a.gguf", "tenant A"), ("b.gguf", "tenant B")];

impl Store {
    /// A store of the artifact `base` of `files` and the adapter `lora` over it; the folder
    /// of `base`.
    fn with_base(files: &[(&str, &str)]) -> (Self, PathBuf) {
        let store = Self::new();
        let dir = store.install("base", "gguf", None, files);
        store.install_adapter();
        (store, dir)
    }

    fn trace_id(&self) -> Option<String> {
        self.state.inner.engine.lock().as_ref().unwrap().trace_id.clone()
    }
}

/// Change the field `name` of the manifest in `dir`.
fn set_field(dir: &Path, name: &str, value: serde_json::Value) {
    let path = dir.join(MANIFEST_FILE);
    let mut manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    manifest[name] = value;
    rewrite_later(&path, &manifest.to_string());
}

#[test]
fn regression_a_listed_gguf_that_arrives_before_the_one_loaded_is_followed() {
    for name in NAMES {
        let (store, dir) = Store::with_base(&TWO);
        std::fs::remove_file(dir.join("a.gguf")).unwrap();
        assert_eq!((store.served(name), store.last_read(0)), (1, "tenant B".into()), "{name}");
        assert_eq!((store.served(name), store.resolved.get()), (1, 1), "{name}: still absent");
        write(&dir.join("a.gguf"), "tenant A");
        assert_eq!((store.served(name), store.last_read(0)), (2, "tenant A".into()), "{name}");
        assert_eq!(store.served(name), 2, "{name}");
    }
}

#[test]
fn regression_a_manifest_replaced_after_the_scan_serves_the_gguf_it_lists() {
    for name in NAMES {
        let (store, dir) = Store::with_base(&TWO[..1]);
        write(&dir.join("b.gguf"), "tenant B");
        let next = manifest_of("base", "gguf", None, &TWO[1..]);
        *store.after_scan.borrow_mut() = Some(Box::new(move || write(&dir.join(MANIFEST_FILE), &next)));
        store.served(name);
        assert_eq!((store.served(name), store.last_read(0)), (2, "tenant B".into()), "{name}");
    }
}

#[test]
fn regression_a_manifest_changed_over_the_same_files_keeps_the_engine_under_its_new_trace() {
    for name in NAMES {
        let (store, base) = Store::with_base(&TWO);
        let own = store.dir.path().join(name);
        store.served(name);
        let minted = store.trace_id();
        assert!(minted.is_some(), "{name}: a manifest that names no trace gets one");
        set_field(&base, "license", "mit".into());
        assert_eq!((store.served(name), store.resolved.get()), (1, 2), "{name}");
        assert_eq!(store.trace_id(), minted, "{name}: the same engine goes on under its trace");
        let trace = "ab".repeat(16);
        set_field(&own, "traceId", trace.clone().into());
        assert_eq!((store.served(name), store.resolved.get()), (1, 3), "{name}");
        assert_eq!(store.trace_id(), Some(trace), "{name}");
        assert_eq!((store.served(name), store.resolved.get()), (1, 3), "{name}: held to the new manifest");
    }
}

#[test]
fn an_engine_is_never_kept_for_an_artifact_of_another_tenant() {
    for name in NAMES {
        for changed in NAMES {
            let (store, _) = Store::with_base(&TWO);
            store.served(name);
            set_field(&store.dir.path().join(changed), "tenantId", 43.into());
            let loads = if name == changed || changed == "tenant/base" { 2 } else { 1 };
            assert_eq!(store.served(name), loads, "{name}, when {changed} changed hands");
        }
    }
}
