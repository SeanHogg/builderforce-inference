use std::fs;

use bfi_models::lora::{ADAPTER_BASE_MISSING, ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
use serde_json::json;

use super::super::scan_store;
use super::*;
use crate::manifest::tests::adapter_manifest;
use crate::manifest::MANIFEST_FILE;

mod adapter_files;

fn write(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn gguf_manifest(id: &str) -> serde_json::Value {
    json!({
        "id": id, "tenantId": 42, "format": "gguf", "architecture": "qwen3",
        "files": [{ "path": "model.gguf", "sha256": "a".repeat(64), "bytes": 4 }],
        "license": "apache-2.0", "provenance": {}
    })
}

/// The size `manifest` lists for `path`.
fn listed_len(manifest: &serde_json::Value, path: &str) -> usize {
    let files = manifest["files"].as_array().unwrap();
    files.iter().find(|f| f["path"] == path).and_then(|f| f["bytes"].as_u64()).unwrap_or(16) as usize
}

/// An adapter artifact whose two files are on disk at the sizes `manifest` lists (the
/// config is valid JSON padded with spaces, the weights zeros), so only what a test changes
/// can refuse it.
fn adapter_dir(store: &Path, manifest: &serde_json::Value) -> PathBuf {
    let dir = store.join("tenant").join(manifest["id"].as_str().unwrap());
    write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
    let config_len = listed_len(manifest, ADAPTER_CONFIG_FILE);
    write(&dir.join(ADAPTER_CONFIG_FILE), format!("{:<config_len$}", r#"{"r":8}"#).as_bytes());
    write(&dir.join(ADAPTER_WEIGHTS_FILE), &vec![0u8; listed_len(manifest, ADAPTER_WEIGHTS_FILE)]);
    dir
}

/// `path` as the scan reports a served file: canonical, without Windows' `\\?\` prefix
/// ([`ArtifactFile::path_in`], [`bf_home::canonicalize`]).
fn real(path: PathBuf) -> PathBuf {
    bf_home::canonicalize(&path).unwrap()
}

#[test]
fn regression_a_scan_resolves_each_artifact_directory_once_and_sees_every_change() {
    // regression: the directory was resolved again for every file it lists (twice for an
    // adapter). A scan holds nothing over, so an add, a swap and a removal all show.
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let base = s.join("tenant").join("art_base1");
    write(&base.join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
    write(&base.join("model.gguf"), b"GGUF");
    let lora = adapter_dir(s, &adapter_manifest());
    let (scan, resolved) = crate::test_work::count(crate::test_work::Work::ArtifactDir, || scan_store(s).unwrap());
    assert_eq!((resolved, scan.models.len()), (2, 2), "one per artifact");

    write(&base.join("model.gguf"), b"another size");
    assert_eq!(scan_store(s).unwrap().models.len(), 0, "the swapped base, and the adapter over it");
    write(&base.join("model.gguf"), b"GGUF");
    fs::remove_dir_all(&lora).unwrap();
    assert_eq!(scan_store(s).unwrap().models.len(), 1);
}

#[test]
fn a_tenant_gguf_and_an_adapter_over_it_are_listed_with_provenance() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join("org--m").join("resolve").join("main").join("Q4.gguf"), b"GGUF");
    write(&s.join("tenant").join("art_base1").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
    // The listed size (4): a file of another size is refused now.
    write(&s.join("tenant").join("art_base1").join("model.gguf"), b"GGUF");
    let lora = adapter_dir(s, &adapter_manifest());

    let scan = scan_store(s).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let names: Vec<&str> = scan.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["Q4", "tenant/art_base1", "tenant/art_lora1"]);
    let base = &scan.models[1];
    assert_eq!(base.path, real(s.join("tenant").join("art_base1").join("model.gguf")));
    assert_eq!(base.provenance.as_ref().unwrap().manifest.format, ArtifactFormat::Gguf);
    let adapter = &scan.models[2];
    assert_eq!(adapter.path, base.path, "an adapter loads its base GGUF");
    assert_eq!(adapter.size, 4 + 4096, "base + adapter weights");
    assert_eq!(adapter.adapter, Some(LoraDir { architecture: Some("qwen3".into()), ..LoraDir::new(lora) }));
    assert_eq!(adapter.provenance.as_ref().unwrap().to_json()["adapterOf"], "art_base1");
    let opts = adapter.engine_options(&crate::EngineOptions::default());
    assert_eq!(opts.lora_adapter, adapter.adapter);
    assert_eq!(base.engine_options(&crate::EngineOptions::default()).lora_adapter, None);
}

#[test]
fn an_adapter_over_a_pulled_hf_repo_finds_its_gguf_twin() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join("Qwen--Qwen3-0.6B-GGUF").join("resolve").join("main").join("Q8_0.gguf"), b"GGUF");
    let mut m = adapter_manifest();
    m.as_object_mut().unwrap().remove("adapterOf");
    adapter_dir(s, &m);
    let scan = scan_store(s).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let lora = scan.models.iter().find(|m| m.name == "tenant/art_lora1").unwrap();
    assert!(lora.path.ends_with("Q8_0.gguf"), "{}", lora.path.display());
}

#[test]
fn what_cannot_be_served_is_reported_not_dropped() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    adapter_dir(s, &adapter_manifest()); // base art_base1 is not installed
    write(&s.join("tenant").join("bad").join(MANIFEST_FILE), b"{not json");
    let mut evermind = gguf_manifest("art_ev");
    evermind["format"] = json!("evermind");
    write(&s.join("tenant").join("art_ev").join(MANIFEST_FILE), evermind.to_string().as_bytes());
    // A gguf artifact's files are not also listed as plain models.
    write(&s.join("tenant").join("art_ev").join("stray.gguf"), b"GGUF");

    let scan = scan_store(s).unwrap();
    assert!(scan.models.is_empty(), "{:?}", scan.models);
    let reasons: Vec<&str> = scan.refused.iter().map(|r| r.reason.as_str()).collect();
    assert_eq!(scan.refused.len(), 3, "{reasons:?}");
    // regression: the coded reason is exactly the code and the base ref.
    assert!(reasons.contains(&"adapter_base_missing: tenant/art_base1"), "{reasons:?}");
    assert!(reasons.iter().any(|r| r.starts_with(MANIFEST_FILE)), "{reasons:?}");
    assert!(reasons.iter().any(|r| r.contains("format evermind is not served")), "{reasons:?}");
}

#[test]
fn regression_a_missing_base_is_refused_with_the_adapter_base_missing_code() {
    let store = tempfile::tempdir().unwrap();
    adapter_dir(store.path(), &adapter_manifest());
    let scan = scan_store(store.path()).unwrap();
    assert_eq!(scan.refused.len(), 1, "{:?}", scan.refused);
    // regression: no trailer after the ref (a UI takes the rest as the download ref).
    assert_eq!(scan.refused[0].reason, format!("{ADAPTER_BASE_MISSING}: tenant/art_base1"));
}

#[test]
fn regression_a_refused_tenant_model_is_found_by_name_as_a_typed_base_missing_refusal() {
    let store = tempfile::tempdir().unwrap();
    let dir = adapter_dir(store.path(), &adapter_manifest());
    let scan = scan_store(store.path()).unwrap();
    let refusal = scan.refusal_of("tenant/art_lora1").expect("the adapter's refusal, by its model name");
    assert_eq!(refusal.path, dir);
    assert_eq!(
        refusal.adapter_refusal(),
        Some(LoraError::BaseMissing("tenant/art_base1".into()))
    );
    assert_eq!(scan.artifact_dir("tenant/art_lora1"), Some(dir.as_path()));
}

#[test]
fn regression_a_missing_hf_base_is_named_by_its_repo_alone() {
    let store = tempfile::tempdir().unwrap();
    let mut m = adapter_manifest();
    m.as_object_mut().unwrap().remove("adapterOf");
    adapter_dir(store.path(), &m);
    let scan = scan_store(store.path()).unwrap();
    assert_eq!(scan.refused[0].reason, "adapter_base_missing: Qwen/Qwen3-0.6B");
}

#[test]
fn regression_a_nested_gguf_is_found_and_the_artifact_dir_is_recorded() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let dir = s.join("tenant").join("art_n");
    let mut m = gguf_manifest("art_n");
    m["files"][0]["path"] = json!("sub/model.gguf");
    write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
    write(&dir.join("sub").join("model.gguf"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    assert_eq!(scan.models[0].path, real(dir.join("sub").join("model.gguf")));
    assert_eq!(scan.models[0].provenance.as_ref().unwrap().dir, dir, "the artifact, not the file's folder");
}

#[test]
fn regression_a_manifest_path_outside_the_artifact_is_refused_and_never_read() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join("tenant").join("x.gguf"), b"GGUF"); // what "../x.gguf" would reach
    let dir = s.join("tenant").join("art_esc");
    let mut m = gguf_manifest("art_esc");
    m["files"][0]["path"] = json!("../x.gguf");
    write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
    let scan = scan_store(s).unwrap();
    assert!(scan.models.iter().all(|m| m.name != "tenant/art_esc"), "{:?}", scan.models);
    let refusal = scan.refused.iter().find(|r| r.path == dir).expect("refused with a reason");
    assert!(refusal.reason.contains("leaves the artifact directory"), "{}", refusal.reason);
}

#[test]
fn regression_a_manifest_naming_another_folder_or_no_files_is_refused_not_served() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    // Served before: the folder `evil` claiming to be `art_base1`, and a manifest listing no files.
    write(&s.join("tenant").join("evil").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
    write(&s.join("tenant").join("evil").join("model.gguf"), b"GGUF");
    let mut empty = gguf_manifest("art_empty");
    empty["files"] = json!([]);
    write(&s.join("tenant").join("art_empty").join(MANIFEST_FILE), empty.to_string().as_bytes());
    write(&s.join("tenant").join("art_empty").join("model.gguf"), b"GGUF");

    let scan = scan_store(s).unwrap();
    assert!(scan.models.is_empty(), "{:?}", scan.models);
    let evil = scan.refusal_of("tenant/evil").expect("refused by its folder");
    assert!(evil.reason.contains("not this folder"), "{}", evil.reason);
    let empty = scan.refusal_of("tenant/art_empty").expect("refused by its folder");
    assert!(empty.reason.contains("lists no files"), "{}", empty.reason);
}

#[test]
fn regression_a_listed_gguf_matches_its_extension_in_any_case() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let dir = s.join("tenant").join("art_up");
    let mut m = gguf_manifest("art_up");
    m["files"][0]["path"] = json!("Model.GGUF");
    write(&dir.join(MANIFEST_FILE), m.to_string().as_bytes());
    write(&dir.join("Model.GGUF"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    assert_eq!(scan.models[0].path, real(dir.join("Model.GGUF")));
}

#[test]
fn regression_an_unlisted_gguf_is_never_loaded() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let dir = s.join("tenant").join("art_x");
    write(&dir.join(MANIFEST_FILE), gguf_manifest("art_x").to_string().as_bytes()); // lists model.gguf
    write(&dir.join("other.gguf"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.models.is_empty(), "{:?}", scan.models);
    let refusal = scan.refusal_of("tenant/art_x").expect("refused");
    assert!(refusal.reason.contains("no listed .gguf file"), "{}", refusal.reason);
}

#[cfg(unix)]
#[test]
fn regression_a_listed_gguf_symlinked_out_of_the_artifact_is_refused() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join("elsewhere.gguf"), b"GGUF");
    let dir = s.join("tenant").join("art_ln");
    write(&dir.join(MANIFEST_FILE), gguf_manifest("art_ln").to_string().as_bytes());
    std::os::unix::fs::symlink(s.join("elsewhere.gguf"), dir.join("model.gguf")).unwrap();
    let scan = scan_store(s).unwrap();
    assert!(scan.models.iter().all(|m| m.name != "tenant/art_ln"), "{:?}", scan.models);
    let refusal = scan.refusal_of("tenant/art_ln").expect("refused");
    assert!(refusal.reason.contains("resolves outside the artifact directory"), "{}", refusal.reason);
}

#[test]
fn regression_a_missing_base_is_named_by_the_one_tenant_name_helper() {
    let store = tempfile::tempdir().unwrap();
    adapter_dir(store.path(), &adapter_manifest());
    let scan = scan_store(store.path()).unwrap();
    let expected = LoraError::BaseMissing(tenant_model_name("art_base1")).to_string();
    assert_eq!(scan.refused[0].reason, expected);
}

/// Linux only: macOS and Windows make no such name.
#[cfg(target_os = "linux")]
#[test]
fn regression_a_non_utf8_folder_is_refused_not_read_as_an_empty_id() {
    use std::os::unix::ffi::OsStrExt;
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let dir = s.join("tenant").join(std::ffi::OsStr::from_bytes(b"art_\xff"));
    write(&dir.join(MANIFEST_FILE), gguf_manifest("art_").to_string().as_bytes());
    write(&dir.join("model.gguf"), b"GGUF");
    let scan = scan_store(s).unwrap();
    assert!(scan.models.is_empty(), "{:?}", scan.models);
    assert!(scan.refused[0].reason.contains("is not UTF-8"), "{}", scan.refused[0].reason);
}

#[test]
fn regression_plain_ggufs_list_as_before() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    write(&s.join("a--b").join("resolve").join("main").join("Q4_K_M.gguf"), b"GGUF");
    write(&s.join("a--b").join("resolve").join("main").join("notes.txt"), b"x");
    let scan = scan_store(s).unwrap();
    assert_eq!(scan.models.len(), 1);
    assert_eq!((scan.models[0].name.as_str(), scan.models[0].size), ("Q4_K_M", 4));
    assert!(scan.models[0].provenance.is_none() && scan.models[0].adapter.is_none());
    assert_eq!(scan_store(&s.join("missing")).unwrap(), StoreScan::default());
}

/// A gguf base `art_base1` (4 bytes, as listed) beside the adapter, so only the adapter's own
/// files can refuse it.
fn with_base(s: &Path) {
    write(&s.join("tenant").join("art_base1").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
    write(&s.join("tenant").join("art_base1").join("model.gguf"), b"GGUF");
}

#[test]
fn regression_nested_adapter_pair_uses_its_listed_directory() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    with_base(s);
    let mut manifest = adapter_manifest();
    let dir = adapter_dir(s, &manifest);
    let nested = dir.join("sub");
    std::fs::create_dir(&nested).unwrap();
    for file in manifest["files"].as_array_mut().unwrap() {
        let name = file["path"].as_str().unwrap();
        std::fs::rename(dir.join(name), nested.join(name)).unwrap();
        file["path"] = json!(format!("sub/{name}"));
    }
    write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
    let scan = scan_store(s).unwrap();
    let model = scan.models.iter().find(|m| m.name == "tenant/art_lora1").unwrap();
    assert_eq!(model.adapter.as_ref().unwrap().dir, nested);
    assert_eq!(model.provenance.as_ref().unwrap().dir, dir);
}

#[test]
fn regression_an_adapter_file_the_manifest_does_not_list_at_its_root_is_never_loaded() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    with_base(s);
    // regression: the weights were read from disk whatever the manifest listed.
    let mut unlisted = adapter_manifest();
    let config_only = json!([unlisted["files"][0].clone()]);
    unlisted["files"] = config_only;
    adapter_dir(s, &unlisted);
    let scan = scan_store(s).unwrap();
    let refusal = scan.refusal_of("tenant/art_lora1").expect("refused");
    assert_eq!(refusal.reason, format!("lora-adapter artifact does not list {ADAPTER_WEIGHTS_FILE} in its {MANIFEST_FILE}"));

    // Listed in a subfolder is not the root file the engine reads.
    let mut nested = adapter_manifest();
    nested["files"][1]["path"] = json!(format!("sub/{ADAPTER_WEIGHTS_FILE}"));
    adapter_dir(s, &nested);
    let scan = scan_store(s).unwrap();
    assert!(scan.refusal_of("tenant/art_lora1").expect("refused").reason.contains("does not list"));
}

#[cfg(unix)]
#[test]
fn regression_a_symlinked_adapter_weights_file_out_of_the_artifact_is_refused() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    with_base(s);
    let dir = adapter_dir(s, &adapter_manifest());
    let outside = s.join("elsewhere.safetensors");
    write(&outside, &[0u8; 4096]);
    fs::remove_file(dir.join(ADAPTER_WEIGHTS_FILE)).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join(ADAPTER_WEIGHTS_FILE)).unwrap();
    // regression: `is_file()` followed the symlink, so the weights outside were loaded.
    let scan = scan_store(s).unwrap();
    assert!(scan.models.iter().all(|m| m.name != "tenant/art_lora1"), "{:?}", scan.models);
    let refusal = scan.refusal_of("tenant/art_lora1").expect("refused");
    assert!(refusal.reason.contains("resolves outside the artifact directory"), "{}", refusal.reason);
}

#[test]
fn regression_a_served_file_whose_size_is_not_the_manifests_is_refused() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    // A GGUF of 8 bytes where the manifest lists 4 (a partial or swapped file).
    write(&s.join("tenant").join("art_base1").join(MANIFEST_FILE), gguf_manifest("art_base1").to_string().as_bytes());
    write(&s.join("tenant").join("art_base1").join("model.gguf"), b"GGUFbase");
    let scan = scan_store(s).unwrap();
    let refusal = scan.refusal_of("tenant/art_base1").expect("refused");
    assert_eq!(refusal.reason, "model.gguf: 8 bytes on disk, the manifest says 4");

    // An adapter whose weights are short.
    write(&s.join("tenant").join("art_base1").join("model.gguf"), b"GGUF");
    let dir = adapter_dir(s, &adapter_manifest());
    write(&dir.join(ADAPTER_WEIGHTS_FILE), &[0u8; 16]);
    let scan = scan_store(s).unwrap();
    let refusal = scan.refusal_of("tenant/art_lora1").expect("refused");
    assert_eq!(refusal.reason, format!("{ADAPTER_WEIGHTS_FILE}: 16 bytes on disk, the manifest says 4096"));
}

#[cfg(unix)]
#[test]
fn regression_a_symlinked_artifact_directory_is_refused() {
    let store = tempfile::tempdir().unwrap();
    let s = store.path();
    let real_dir = s.join("elsewhere").join("art_d");
    write(&real_dir.join(MANIFEST_FILE), gguf_manifest("art_d").to_string().as_bytes());
    write(&real_dir.join("model.gguf"), b"GGUF");
    fs::create_dir_all(s.join("tenant")).unwrap();
    std::os::unix::fs::symlink(&real_dir, s.join("tenant").join("art_d")).unwrap();
    let scan = scan_store(s).unwrap();
    assert!(scan.models.iter().all(|m| m.name != "tenant/art_d"), "{:?}", scan.models);
    let refusal = scan.refusal_of("tenant/art_d").expect("refused");
    assert!(refusal.reason.contains("is a symlink"), "{}", refusal.reason);
}
