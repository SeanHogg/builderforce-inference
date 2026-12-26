//! Reading an adapter from its directory: the weights file by any name, and what a missing
//! file says.

use std::fs;
use std::path::Path;

use super::*;

/// A rank-1 adapter on layer 0's `q_proj` in `dir`, its weights in the file `weights`.
fn write_adapter(dir: &Path, weights: &str) {
    let key = |half: &str| format!("base_model.model.model.layers.0.self_attn.q_proj.{half}.weight");
    let (a, b) = (key("lora_A"), key("lora_B"));
    let bytes = write_f32_tensors(&[(a.as_str(), vec![1, 2], vec![1.0, 2.0]), (b.as_str(), vec![2, 1], vec![3.0, 4.0])]);
    fs::write(dir.join(ADAPTER_CONFIG_FILE), br#"{"r":1}"#).unwrap();
    fs::write(dir.join(weights), bytes).unwrap();
}

/// What reading the file `name` of `dir` fails with.
fn unread(dir: &Path, name: &str) -> LoraError {
    let path = dir.join(name);
    let why = fs::read(&path).unwrap_err();
    LoraError::Io(format!("read {}: {why}", path.display()))
}

#[test]
fn regression_an_adapter_loads_from_a_weights_file_of_another_name() {
    let (named, usual) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    write_adapter(named.path(), "adapter.safetensors");
    write_adapter(usual.path(), ADAPTER_WEIGHTS_FILE);
    let adapter = LoraAdapter::from_files(named.path(), "adapter.safetensors").unwrap();
    assert_eq!(adapter.targets().collect::<Vec<_>>(), vec!["blk.0.attn_q.weight"]);
    assert_eq!(adapter, LoraAdapter::from_dir(usual.path()).unwrap(), "the name changes nothing else");
}

#[test]
fn regression_the_directory_loader_still_names_the_file_it_could_not_read() {
    let dir = tempfile::tempdir().unwrap();
    // The configuration is read first, then the weights by their usual name.
    assert_eq!(LoraAdapter::from_dir(dir.path()).unwrap_err(), unread(dir.path(), "adapter_config.json"));
    write_adapter(dir.path(), "adapter.safetensors");
    let refused = LoraAdapter::from_dir(dir.path()).unwrap_err();
    assert_eq!(refused, unread(dir.path(), "adapter_model.safetensors"));
    let path = dir.path().join("adapter_model.safetensors");
    assert!(refused.to_string().starts_with(&format!("lora: read {}: ", path.display())), "{refused}");
}
