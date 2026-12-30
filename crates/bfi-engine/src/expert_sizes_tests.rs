//! `expert_sizes`: what a host is told of a file before a load is what the load goes by.

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::MetaValue;
use bfi_models::{sequence_shape, streamed_architectures, weight_memory, StreamBackend};

use super::*;
use crate::expert_sizes;

/// The host of `loaded`, which has the same K/V budget.
const HOST: HostProfile = HostProfile { cpu_kv_budget_bytes: 1 << 20, cpu_memory_cap: u64::MAX };

fn told(file: &OnDisk) -> Option<Value> {
    expert_sizes(file.path.to_str().unwrap(), &HOST).unwrap()
}

#[test]
fn a_file_says_what_its_load_goes_by() {
    let (bytes, sizes, takes) = moe();
    let told = told(&OnDisk::new(&bytes)).expect("a model with experts");
    let step = told["stepBytes"].as_u64().unwrap();
    let want = json!({
        "architecture": "qwen3moe",
        "totalBytes": sizes.total_bytes,
        "memoryBytes": sizes.memory_bytes,
        "tokenBytes": sizes.token_bytes,
        "minBudgetBytes": sizes.min_budget,
        "stepBytes": step,
    });
    assert_eq!(told, want);

    // The rest of what the load takes is what a host knows without this.
    let header = ModelHeader::from_bytes(&bytes).unwrap();
    let kv = LoadOptions::default().cpu_kv_dtype();
    let shape = sequence_shape(&header).unwrap();
    let without = shape.cpu_memory_bytes(weight_memory(&header).unwrap(), shape.cpu_served_context(HOST.cpu_kv_budget_bytes, kv), kv);
    assert!(step > 0);
    assert_eq!(without + step, takes);
}

#[test]
fn a_model_in_two_files_is_sized_by_the_path_of_its_first() {
    let (bytes, ..) = moe();
    let (split, _) = in_two_files(&bytes);
    assert_eq!(told(&split), told(&OnDisk::new(&bytes)));
}

#[test]
fn the_sizes_of_a_family_the_load_refuses_name_it() {
    let (whole, tensors) = taken_apart(&moe().0);
    let named = whole.header().metadata.iter().map(|(key, value)| (key.replace("qwen3moe.", "glm4moe."), value.clone()));
    let mut metadata: BTreeMap<_, _> = named.collect();
    metadata.insert("general.architecture".into(), MetaValue::String("glm4moe".into()));
    metadata.insert("glm4moe.expert_shared_count".into(), MetaValue::U32(0));
    let bytes = write_gguf(&metadata, &tensors).unwrap();
    let file = OnDisk::new(&bytes);
    assert_eq!(told(&file).expect("a model with experts")["architecture"], "glm4moe");
    let e = refusal(loaded(&bytes, u64::MAX, &file.and(json!({})))).to_string();
    assert!(e.contains("architecture 'glm4moe' is not supported"), "{e}");
    assert!(!streamed_architectures(StreamBackend::Cpu).contains(&"glm4moe"), "what `support()` lists");
}

#[test]
fn a_model_without_experts_has_no_sizes() {
    assert_eq!(told(&OnDisk::new(&toy::gguf())), None);
}

#[test]
fn a_file_that_cannot_be_read_is_an_error_that_names_it() {
    let e = expert_sizes("no such file.gguf", &HOST).unwrap_err().to_string();
    assert!(e.starts_with("load_failed: ") && e.contains("(modelPath no such file.gguf)"), "{e}");
    let e = expert_sizes(OnDisk::new(b"not a model").path.to_str().unwrap(), &HOST).unwrap_err();
    assert_eq!(e.kind, Kind::LoadFailed, "{e}");
}
