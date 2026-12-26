//! An adapter served from the files its manifest lists, whatever they are called: the scan
//! names them ([`ArtifactManifest::adapter_files`]) and the engine opens those very two.

use bfi_models::lora::write_f32_tensors;
use bfi_models::LoraAdapter;

use super::*;

/// The bytes of a rank-1 adapter whose `lora_B` is `b`: which file was read shows in it.
fn weights(b: f32) -> Vec<u8> {
    let key = |half: &str| format!("base_model.model.model.layers.0.self_attn.q_proj.{half}.weight");
    let (a_key, b_key) = (key("lora_A"), key("lora_B"));
    write_f32_tensors(&[(a_key.as_str(), vec![1, 1], vec![1.0]), (b_key.as_str(), vec![1, 1], vec![b])])
}

/// The adapter `art_lora1` holding `files`, over an installed base: its folder in a new store.
fn stored(files: &[(&str, Vec<u8>)]) -> (tempfile::TempDir, PathBuf) {
    let store = tempfile::tempdir().unwrap();
    with_base(store.path());
    let dir = store.path().join("tenant").join("art_lora1");
    let mut manifest = adapter_manifest();
    manifest["files"] = files.iter().map(|(path, bytes)| json!({ "path": path, "sha256": "1".repeat(64), "bytes": bytes.len() })).collect();
    write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
    for (path, bytes) in files {
        write(&dir.join(path), bytes);
    }
    (store, dir)
}

/// The adapter the scan of `store` serves, and what the engine loads for it.
fn served(store: &Path) -> (LoraDir, LoraAdapter) {
    let scan = scan_store(store).unwrap();
    assert!(scan.refused.is_empty(), "{:?}", scan.refused);
    let adapter = scan.models.into_iter().find(|m| m.name == "tenant/art_lora1").unwrap().adapter.unwrap();
    let loaded = adapter.load().unwrap();
    (adapter, loaded)
}

fn expected(b: f32) -> LoraAdapter {
    LoraAdapter::from_bytes(br#"{"r":1}"#, &weights(b)).unwrap().with_architecture("qwen3")
}

fn config() -> Vec<u8> {
    br#"{"r":1}"#.to_vec()
}

#[test]
fn regression_an_adapter_whose_one_weights_file_has_another_name_is_served() {
    // regression: only adapter_model.safetensors was, though BuilderForce opened this one.
    let (store, dir) = stored(&[("adapter.safetensors", weights(3.0)), (ADAPTER_CONFIG_FILE, config())]);
    let (adapter, loaded) = served(store.path());
    assert_eq!((adapter.dir.as_path(), adapter.weights_file.as_str()), (dir.as_path(), "adapter.safetensors"));
    assert_eq!(loaded, expected(3.0));
}

#[test]
fn regression_the_root_weights_win_over_a_checkpoints_listed_first() {
    // regression: two files of the name were refused, though BuilderForce opened the root's.
    let nested = |name: &str| format!("checkpoint-1/{name}");
    let (store, dir) = stored(&[
        (&nested(ADAPTER_CONFIG_FILE), config()),
        (&nested(ADAPTER_WEIGHTS_FILE), weights(1.0)),
        (ADAPTER_WEIGHTS_FILE, weights(2.0)),
        (ADAPTER_CONFIG_FILE, config()),
    ]);
    let (adapter, loaded) = served(store.path());
    assert_eq!(adapter.dir, dir);
    assert_eq!(loaded, expected(2.0));
}

#[test]
fn regression_two_checkpoints_and_no_root_weights_are_refused_by_name() {
    let (first, second) = ("checkpoint-1/adapter_model.safetensors", "checkpoint-2/adapter_model.safetensors");
    let (store, _) = stored(&[(first, weights(1.0)), (second, weights(2.0)), (ADAPTER_CONFIG_FILE, config())]);
    let scan = scan_store(store.path()).unwrap();
    let refusal = scan.refusal_of("tenant/art_lora1").expect("refused");
    assert!(refusal.reason.contains(&format!("({first}, {second})")), "{}", refusal.reason);
}

#[test]
fn regression_a_manifest_whose_files_are_one_on_some_platform_is_refused() {
    let (store, dir) = stored(&[("adapter.safetensors", weights(1.0)), (ADAPTER_CONFIG_FILE, config())]);
    let mut manifest = adapter_manifest();
    manifest["files"][1]["path"] = json!("ADAPTER_config.json");
    write(&dir.join(MANIFEST_FILE), manifest.to_string().as_bytes());
    let scan = scan_store(store.path()).unwrap();
    let refusal = scan.refusal_of("tenant/art_lora1").expect("refused");
    assert!(refusal.reason.contains("duplicate file: \"adapter_config.json\" and \"ADAPTER_config.json\""), "{}", refusal.reason);
}

#[test]
fn regression_a_weights_file_name_never_leaves_its_folder() {
    let (store, dir) = stored(&[("adapter.safetensors", weights(1.0)), (ADAPTER_CONFIG_FILE, config())]);
    let outside = store.path().join("outside.safetensors");
    write(&outside, &weights(9.0));
    let absolute = outside.to_string_lossy().into_owned();
    for name in ["../outside.safetensors", "sub/adapter.safetensors", "..\\outside.safetensors", "..", "", absolute.as_str()] {
        let refused = LoraDir { weights_file: name.into(), ..LoraDir::new(&dir) }.load().unwrap_err();
        assert!(matches!(&refused, LoraError::Malformed(why) if why.starts_with("weights file name")), "{name:?}: {refused}");
    }
}
