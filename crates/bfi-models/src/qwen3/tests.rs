use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;

use super::{assemble, dense_config};
use crate::test_fixtures::bonsai_toy;
use crate::weights::load_weight;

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
