//! What a held model gives back, and what the next one takes, in the machine there is.

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, TYPE_Q8_0};

use super::*;

#[test]
fn regression_a_model_that_would_not_fit_in_the_held_ones_place_does_not_get_it() {
    // regression: only the machine's whole memory counted, so the held model went, and the new one
    // was refused for what other programs use.
    let sizes = sizes();
    let load = 20 * GIB + sizes.memory_bytes - sizes.min_budget;
    let takes = Takes { load, planned: GIB, kept: 1, pass: PASS };
    // 14 GiB are other programs', and 8 the held model's.
    let limits = Limits { total: 32 * GIB, budget: 24 * GIB, available: Some(10 * GIB), exact: true };
    let never = |held: u64| never_loads(ExpertMemory::Auto, &sizes, takes, limits.without(held));
    assert_eq!([8 * GIB, 10 * GIB - 1, 10 * GIB].map(never), [true, true, false]);
    assert_eq!(limits.without(u64::MAX), limits.total, "no more than there is");

    let toy = Toy::new();
    let short = with_left(toy.sizes.least(toy.takes.load) - 10);
    let asks = |bytes| asks_of(bytes, &toy.path, &EngineOptions::default(), short);
    assert_eq!([9, 10].map(asks), [[false; 2], [true; 2]]);
}

#[test]
fn an_adapters_merged_weights_are_counted_as_the_load_holds_them() {
    let dir = tempfile::tempdir().unwrap();
    let dense = dir.path().join("dense.gguf");
    let meta = ModelHeader::from_bytes(&dense_gguf()).unwrap().metadata;
    // 32 × 32 values in blocks of 32, which a merge turns into F32.
    let q8_0 = lookup_type(TYPE_Q8_0).unwrap();
    let packed = TensorWrite { name: "blk.0.attn_q.weight".into(), dims: vec![32, 32], ty: q8_0, data: vec![0; 32 * q8_0.block_bytes] };
    std::fs::write(&dense, write_gguf(&meta, &[packed]).unwrap()).unwrap();
    let weights = bfi_models::lora::write_f32_tensors(&[
        ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![1, 32], vec![1.0; 32]),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![32, 1], vec![0.5; 32]),
    ]);
    std::fs::write(dir.path().join("adapter_model.safetensors"), weights).unwrap();
    std::fs::write(dir.path().join("adapter_config.json"), r#"{"r": 1}"#).unwrap();

    let plain = EngineOptions::default();
    let adapted = EngineOptions { lora_adapter: Some(LoraDir::new(dir.path())), ..EngineOptions::default() };
    let whole = takes(&ModelHeader::open(&dense).unwrap(), &plain).whole();
    let merged = (32 * 32 * 4 - 32 * q8_0.block_bytes) as u64;
    let asks = |options, room| asks_of(0, &dense, options, with_room(room));
    assert_eq!(asks(&plain, whole), [false; 2]);
    assert_eq!(asks(&adapted, whole + merged), [false; 2]);
    assert_eq!(asks(&adapted, whole + merged - 1), [false, true]);
}

#[test]
fn an_engine_gives_back_its_weights_its_cache_and_its_draft_model() {
    let toy = Toy::new();
    let held = |spec_draft| {
        let options = EngineOptions { spec_draft, ..EngineOptions::default() };
        let mut engine = within(with_room(1 << 50), || Engine::load_with(&toy.path, options)).unwrap();
        let loaded = engine.held_bytes();
        engine.generate("abc", SampleParams { max_tokens: 4, ..SampleParams::default() }).unwrap();
        (loaded, engine.held_bytes() - engine.prefix_cache_bytes() as u64)
    };
    let weights = bfi_models::weight_memory(&header()).unwrap();
    assert_eq!(held(None), (weights, weights));
    let (loaded, used) = held(Some(SpecDraft { path: toy.path.clone(), draft_len: 2 }));
    assert_eq!(loaded, 2 * weights);
    assert!(used > loaded, "and the K/V of the tokens the draft holds");
}

#[test]
fn the_machine_is_read_into_the_figures_it_is_asked_for() {
    let now = Limits::now();
    assert_eq!((now.total, now.budget), (bfi_core::total_memory_bytes(), bfi_core::memory_budget_bytes()));
    assert!(now.budget < now.total, "a share of it");
    assert_eq!(now.available.is_some(), bfi_core::available_memory_bytes().is_some());
    assert_eq!(now.exact, bfi_core::AVAILABLE_MEMORY_IS_EXACT);
}

#[test]
fn a_test_that_panics_leaves_no_machine_behind() {
    let failed = std::panic::catch_unwind(|| within::<()>(with_room(1), || panic!("on purpose")));
    assert!(failed.is_err() && GIVEN.get().is_none());
    within(with_room(1), || within(with_room(2), || ()));
    assert!(GIVEN.get().is_none());
}
