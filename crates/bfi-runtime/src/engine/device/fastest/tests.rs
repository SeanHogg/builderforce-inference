//! What keeps a model off the GPU before anything is measured, on the toy file. The choice
//! itself, with a driver, is in `bfi-engine`'s tests (`runtime_fastest.rs`).

use bfi_gguf::{MetaValue, TYPE_F32, TYPE_Q4_0};

use super::*;
use crate::engine::device::toy;
use crate::engine::{SpecDraft, SpecLookup};

fn file(arch: &str) -> GgufFile {
    GgufFile::from_bytes("toy.gguf", toy::gguf_of(arch, TYPE_F32)).unwrap()
}

fn refused(header: &ModelHeader, options: &EngineOptions) -> String {
    format!("{:#}", screen(header, None, options).expect_err("nothing to measure"))
}

#[test]
fn what_the_gpu_path_lacks_is_a_reason_for_the_cpu() {
    let plain = EngineOptions::default();
    let toy = file("qwen3");
    let lookup = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..Default::default() };
    let draft = EngineOptions { spec_draft: Some(SpecDraft { path: "d.gguf".into(), draft_len: 4 }), ..Default::default() };
    for options in [&lookup, &draft] {
        let why = refused(toy.header(), options);
        assert!(why.contains("cannot run on the GPU") && why.contains("no batched verify"), "{why}");
    }
    let why = refused(file("llama").header(), &plain);
    assert!(why.contains("'llama'"), "{why}");
    let packed = GgufFile::from_bytes("toy.gguf", toy::gguf_of("qwen3", TYPE_Q4_0)).unwrap();
    let why = refused(packed.header(), &plain);
    assert!(why.contains("Q4_0"), "{why}");

    let with = |key: &str, value: u32| {
        let mut header = file("qwen3").header().clone();
        header.metadata.insert(key.into(), MetaValue::U32(value));
        header
    };
    let why = refused(&with("qwen3.pooling_type", 3), &plain);
    assert!(why.contains("for embedding") && why.contains(NO_HIDDEN_STATES), "{why}");
    let why = refused(&with("qwen3.context_length", 128), &plain);
    assert!(why.contains("128 tokens is too short"), "{why}");
}

#[test]
fn regression_a_screened_model_runs_on_the_cpu_with_the_reason() {
    let options = EngineOptions { spec_lookup: Some(SpecLookup::default()), ..Default::default() };
    let placed = super::super::place(&file("qwen3"), bfi_core::DeviceChoice::Fastest, None, &options).unwrap();
    let report = &placed.placement.report;
    assert_eq!((report.device.as_str(), report.adapter.as_ref()), ("cpu", None));
    assert!(report.reason.as_ref().is_some_and(|why| why.contains("no batched verify")), "{report:?}");
    assert!(report.features.iter().any(|f| f.name == "speculation" && f.on), "{report:?}");
    assert!(placed.placement.on_loss.is_none() && placed.backend.is_some());
}

#[test]
fn a_model_larger_than_the_shared_memory_does_not_fit() {
    check_shared_memory(100, 100).unwrap();
    let why = check_shared_memory(3 << 20, 2 << 20).unwrap_err().to_string();
    assert!(why.contains("needs 3 MiB of 2"), "{why}");
}

#[test]
fn the_key_is_the_models_shape_and_the_gpu() {
    let gpu = |name: &str, kv_f16| MeasurableGpu {
        adapter: AdapterIdentity {
            name: name.into(),
            kind: AdapterKind::Integrated,
            vendor_id: 1,
            device_id: 2,
            driver: "driver".into(),
            driver_version: "1".into(),
            backend: "vulkan",
        },
        kv_f16,
    };
    let toy = file("qwen3");
    let toy_key = key(toy.header(), None, &gpu("a", true));
    assert_eq!(key(file("qwen3").header(), None, &gpu("a", true)), toy_key);
    let mut wider = toy.header().clone();
    wider.metadata.insert("qwen3.embedding_length".into(), MetaValue::U32(256));
    for other in [
        key(toy.header(), None, &gpu("b", true)),
        key(toy.header(), None, &gpu("a", false)),
        key(&wider, None, &gpu("a", true)),
    ] {
        assert_ne!(other, toy_key);
    }
}
