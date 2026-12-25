//! How the store's work grows with the store, counted (never timed) at three sizes 10x
//! apart. A real store holds tens of models and artifacts, a hub's cache hundreds.

use std::path::Path;

use super::tenant::PulledRepos;
use super::*;
use crate::test_work::{count, Work};

const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// An adapter over the pulled repo `org/m0`, listing `extra` files besides its own two.
fn adapter(store: &Path, id: &str, extra: usize) {
    let dir = store.join(TENANT_DIR).join(id);
    let file = |path: &str| format!(r#"{{"path":"{path}","sha256":"{SHA}","bytes":2}}"#);
    let mut files: Vec<String> = (0..extra).map(|i| file(&format!("extra/{i}.txt"))).collect();
    for name in ["adapter_config.json", "adapter_model.safetensors"] {
        write(&dir.join(name), b"{}");
        files.push(file(name));
    }
    let manifest = format!(
        r#"{{"id":"{id}","tenantId":1,"format":"lora-adapter","architecture":"qwen3","license":"mit",
            "base":{{"hfRepo":"org/m0","revision":"main","fingerprint":"f"}},"files":[{}]}}"#,
        files.join(",")
    );
    write(&dir.join(MANIFEST_FILE), manifest.as_bytes());
}

fn pulled(store: &Path, i: usize) {
    write(&store.join(format!("org--m{i}")).join("Q4.gguf"), b"GGUF");
}

/// The file-system calls of a scan that serves `models` models and refuses none.
fn scan_calls(store: &Path, models: usize) -> usize {
    let (scan, calls) = count(Work::FsCall, || scan_store(store).unwrap());
    assert_eq!((scan.models.len(), scan.refused.len()), (models, 0), "{:?}", scan.refused);
    calls as usize
}

#[test]
fn a_scans_file_system_calls_grow_with_the_artifacts_by_a_fixed_number_each() {
    let store = tempfile::tempdir().unwrap();
    pulled(store.path(), 0);
    let empty = scan_calls(store.path(), 1);
    let mut made = 0;
    for n in [2, 20, 200] {
        (made..n).for_each(|i| adapter(store.path(), &format!("l{i}"), 0));
        made = n;
        // The marker, the manifest, the folder (2), and each of the two files (2); and the
        // tenant folder itself, compared and listed once.
        assert_eq!(scan_calls(store.path(), n + 1) - empty, 8 * n + 2, "{n} artifacts");
    }
}

#[test]
fn a_scans_file_system_calls_do_not_grow_with_the_files_an_artifact_lists() {
    let calls = [10, 100, 1000].map(|files| {
        let store = tempfile::tempdir().unwrap();
        pulled(store.path(), 0);
        adapter(store.path(), "l", files);
        scan_calls(store.path(), 2)
    });
    assert_eq!(calls, [calls[0]; 3]);
}

#[test]
fn a_scans_file_system_calls_are_two_for_each_pulled_model() {
    let store = tempfile::tempdir().unwrap();
    pulled(store.path(), 0);
    let one = scan_calls(store.path(), 1);
    let mut made = 1;
    for n in [3, 30, 300] {
        (made..n).for_each(|i| pulled(store.path(), i));
        made = n;
        assert_eq!(scan_calls(store.path(), n) - one, 2 * (n - 1), "its folder and its size");
    }
}

/// `n` pulled models in memory, one per repo.
fn listed(store: &Path, n: usize) -> Vec<InstalledModel> {
    let model = |i: usize| {
        InstalledModel { name: format!("m{i:05}"), path: store.join(format!("org--m{i:05}")).join("m.gguf"), size: 1, provenance: None, adapter: None }
    };
    (0..n).map(model).collect()
}

#[test]
fn regression_finding_the_base_of_every_adapter_reads_the_models_once() {
    // regression: each adapter scanned every pulled model, so both growing was quadratic.
    let store = Path::new("store");
    for n in [100, 1_000, 10_000] {
        let models = listed(store, n);
        let (found, names) = count(Work::ModelName, || {
            let repos = PulledRepos::of(store, &models);
            (0..n).filter(|i| repos.get(&format!("org/m{i:05}")).is_some()).count()
        });
        assert_eq!(found, n);
        assert_eq!(names as usize, n + 2 * n,"each model once, and each repo under its two names");
    }
}

#[test]
fn a_name_is_resolved_in_one_pass_over_the_models() {
    let store = tempfile::tempdir().unwrap();
    for n in [100, 1_000, 10_000] {
        let scan = StoreScan { models: listed(store.path(), n), refused: Vec::new() };
        // The last one listed, found only after every other way to read the name.
        let (hit, names) = count(Work::ModelName, || scan.resolve_in_store(store.path(), &format!("m{:05}", n - 1)));
        assert!(hit.is_ok());
        assert_eq!(names as usize, n);
        assert_eq!(count(Work::ModelName, || scan.resolve_in_store(store.path(), "none")).1 as usize, n);
    }
}

#[test]
fn an_alias_costs_the_same_calls_however_many_there_are() {
    let calls = [10, 100, 1_000].map(|n| {
        let store = tempfile::tempdir().unwrap();
        pulled(store.path(), 0);
        let lines: String = (0..n).map(|i| format!("a{i} = \"org--m0/Q4.gguf\"\n")).collect();
        std::fs::write(store.path().join(ALIASES_FILE), format!("[aliases]\n{lines}")).unwrap();
        let (path, calls) = count(Work::FsCall,|| store_path(&format!("a{}", n - 1), store.path()));
        assert!(path.ends_with("org--m0/Q4.gguf"), "{path:?}");
        calls
    });
    assert_eq!(calls, [3; 3], "the name, the alias file, the alias's file");
}

#[test]
fn regression_a_file_in_a_manifests_place_is_not_read_whole() {
    // regression: `manifest.json` was read into memory whatever its size, at every listing.
    let store = tempfile::tempdir().unwrap();
    let dir = store.path().join(TENANT_DIR).join("huge");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::File::create(dir.join(MANIFEST_FILE)).unwrap().set_len(1 << 32).unwrap();
    let scan = scan_store(store.path()).unwrap();
    assert!(scan.refused[0].reason.contains("is over"), "{:?}", scan.refused);
}
