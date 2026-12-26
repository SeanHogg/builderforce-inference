//! What the decoder does with a header or tensor beyond the common qwen3 set.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, ModelHeader, TYPE_F32};

use super::soft_cap;
use crate::family::registry::LLAMA;

fn header_with(tensor: &str) -> ModelHeader {
    let meta = BTreeMap::from([("general.architecture".to_string(), MetaValue::String("llama".into()))]);
    let t = TensorWrite {
        name: tensor.into(),
        dims: vec![2],
        ty: lookup_type(TYPE_F32).unwrap(),
        data: bfi_gguf::le_bytes_of(&[0.5, -0.5]),
    };
    ModelHeader::from_bytes(&write_gguf(&meta, &[t]).unwrap()).unwrap()
}

#[test]
fn regression_a_bias_tensor_is_refused_not_ignored() {
    // regression: a llama GGUF with attention biases loaded and ran without them.
    let refusal = |tensor: &str| LLAMA.parse(&header_with(tensor)).err().unwrap().to_string();
    let err = refusal("blk.0.attn_q.bias");
    assert!(err.contains("blk.0.attn_q.bias"), "{err}");
    // These headers have no sizes: a weight gets as far as those, not refused as a bias.
    let other = refusal("blk.0.attn_norm.weight");
    assert!(!other.contains("bias"), "{other}");
}

#[test]
fn regression_final_logits_are_soft_capped() {
    // regression: `final_logit_softcapping` was ignored, so the probabilities were too sharp.
    let mut v = [0.0f32, 30.0, -300.0];
    soft_cap(&mut v, 30.0);
    assert_eq!(v[0], 0.0);
    assert!((v[1] - 30.0 * 1f32.tanh()).abs() < 1e-5, "{}", v[1]);
    assert!((v[2] + 30.0).abs() < 1e-5, "{}", v[2]);
}
