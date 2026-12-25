use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;

use std::collections::BTreeMap;

use bfi_gguf::writer::write_gguf;
use bfi_gguf::{MetaValue, ModelHeader};

use super::{assemble, dense_config, streamed_base, streamed_dense_config};
use crate::lora::LoraError;
use crate::test_fixtures::{bonsai_toy, bonsai_toy_yarn, toy_q_adapter, toy_streamed_adapters};
use crate::weights::load_weight;
use crate::Qwen3StreamLoader;

/// The error `assemble` gives when every tensor in `missing` is absent.
fn first_missing(missing: &[&str]) -> String {
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let cfg = dense_config(file.header()).unwrap();
    let take = |b: &dyn bfi_core::Backend, name: &str| {
        if missing.contains(&name) {
            return Ok(None);
        }
        load_weight(&file, b, name).map(Some)
    };
    match assemble(cfg, Arc::new(CpuBackend), take) {
        Ok(_) => panic!("assemble accepted a model missing {missing:?}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn regression_a_layer_names_its_shared_weights_before_its_qk_norms() {
    // regression: the shared dense weights (dense::DenseWeights::load, norms + every
    // projection) now load before qwen3's own Q/K norms, so with both an FFN weight and a
    // Q/K norm absent the error names the FFN weight. Before, attn_k_norm came first.
    assert_eq!(
        first_missing(&["blk.0.attn_k_norm.weight", "blk.0.ffn_gate.weight"]),
        "missing tensor blk.0.ffn_gate.weight"
    );
    assert_eq!(first_missing(&["blk.1.attn_q_norm.weight"]), "missing tensor blk.1.attn_q_norm.weight");
}

/// The refusal a streaming open of `header` gave, as the typed adapter error when it is one.
fn lora_refusal(err: Option<anyhow::Error>) -> Option<LoraError> {
    err.map(|e| e.downcast_ref::<LoraError>().cloned().unwrap_or_else(|| panic!("not a LoraError: {e:#}")))
}

#[test]
fn streamed_base_opens_the_config_and_the_checked_merge() {
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let header = file.header();
    let want = streamed_dense_config(header, "browser engine").unwrap().kv_shape();

    let (cfg, merge) = streamed_base(header, "browser engine", None).unwrap();
    assert_eq!(cfg.kv_shape(), want);
    assert!(merge.is_none(), "no adapter, no merge");

    let adapter = Arc::new(toy_q_adapter(128));
    let (cfg, merge) = streamed_base(header, "browser engine", Some(Arc::clone(&adapter))).unwrap();
    assert_eq!(cfg.kv_shape(), want);
    assert_eq!(merge.expect("a merge").adapter(), adapter.as_ref());

    let err = streamed_base(header, "browser engine", Some(Arc::new(toy_q_adapter(64)))).err();
    assert!(matches!(lora_refusal(err), Some(LoraError::ShapeMismatch { base_in: 128, adapter_in: 64, .. })));
}

#[test]
fn streamed_base_refuses_the_architecture_before_it_checks_the_adapter() {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".to_string(), MetaValue::String("llama".into()));
    let llama = ModelHeader::from_bytes(&write_gguf(&meta, &[]).unwrap()).unwrap();
    let err = streamed_base(&llama, "WebGPU engine", Some(Arc::new(toy_q_adapter(128)))).err().expect("llama is refused");
    assert_eq!(err.to_string(), "architecture 'llama' is not supported by the WebGPU engine (qwen3 only)");
    assert!(err.downcast_ref::<LoraError>().is_none(), "the engine's refusal, not the adapter's");
}

#[test]
fn regression_the_stream_loader_accepts_and_refuses_the_adapters_check_base_does() {
    // regression: Qwen3StreamLoader::new_adapted opened its config and merge inline; it now
    // goes through streamed_base. Each adapter is still accepted or refused exactly as
    // LoraAdapter::check_base decides (the check StreamMerge::new always ran), with the
    // same typed error — a wrong-shape adapter stays a ShapeMismatch.
    let file = GgufFile::from_bytes("toy.gguf", bonsai_toy(false)).unwrap();
    let header = file.header();
    for (case, adapter) in toy_streamed_adapters() {
        let want = adapter.check_base(header).err();
        let got = Qwen3StreamLoader::new_adapted(Arc::new(CpuBackend), header, Some(Arc::new(adapter))).err();
        assert_eq!(lora_refusal(got), want, "{case}");
    }
    let err = Qwen3StreamLoader::new_adapted(Arc::new(CpuBackend), header, Some(Arc::new(toy_q_adapter(64)))).err();
    assert!(matches!(lora_refusal(err), Some(LoraError::ShapeMismatch { .. })));
}

#[test]
fn regression_a_capped_context_leaves_the_rope_at_the_trained_one() {
    // regression: the served context is now set on the config before the model is built from
    // it. YaRN without an original context stretches the trained one (32), so its angles
    // must not follow a smaller cache.
    let mut header = ModelHeader::from_bytes(&bonsai_toy_yarn()[0]).unwrap();
    header.metadata.remove("qwen3.rope.scaling.original_context_length").unwrap();
    let mut cfg = dense_config(&header).unwrap();
    assert_eq!((cfg.n_ctx, cfg.rope().n_ctx), (32, 32));
    cfg.cap_context(8);
    assert_eq!((cfg.n_ctx, cfg.rope().n_ctx), (8, 32));
    cfg.cap_context(10_000);
    assert_eq!(cfg.n_ctx, 8, "a cap never raises the context");
}
