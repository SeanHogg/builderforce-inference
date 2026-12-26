//! Headers small enough to write out, for the tests of `fit` here and in the `bfi` crate,
//! which includes this file by path: neither puts it in a build that ships.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, MetaValue, ModelHeader, TYPE_F32};

pub(super) fn f32_tensor(name: &str, n: u64) -> TensorWrite {
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&1.0f32.to_le_bytes());
    }
    TensorWrite {
        name: name.into(),
        dims: vec![n],
        ty: lookup_type(TYPE_F32).unwrap(),
        data,
    }
}

/// A header of these `{arch}.*` keys and the others a load requires: a feed-forward width, a
/// trained context and, for `qwen35`, delta layers with the full layers' K/V heads and no
/// conv history.
pub(super) fn gguf(arch: &str, keys: &[(&str, u32)], layer_types: Option<Vec<MetaValue>>) -> Vec<u8> {
    let mut sizes = BTreeMap::from([("feed_forward_length", 16), ("context_length", 32_768)]);
    sizes.extend(keys.iter().copied());
    if arch == "qwen35" {
        let (heads, width) = (sizes["attention.head_count_kv"], sizes["attention.key_length"]);
        sizes.extend([("ssm.group_count", heads), ("ssm.time_step_rank", heads), ("ssm.state_size", width)]);
        sizes.extend([("ssm.conv_kernel", 1), ("ssm.inner_size", heads * width)]);
    }
    let mut meta: BTreeMap<_, _> = sizes.iter().map(|(key, &v)| (format!("{arch}.{key}"), MetaValue::U32(v))).collect();
    meta.insert("general.architecture".into(), MetaValue::String(arch.into()));
    meta.extend(layer_types.map(|kinds| (format!("{arch}.attention.layer_types"), MetaValue::Array(kinds))));
    write_gguf(&meta, &[f32_tensor("token_embd.weight", 8)]).unwrap()
}

/// The sizes of one model: blocks, width, heads, K/V heads, head width.
pub(super) fn sizes([blocks, width, heads, kv_heads, head_dim]: [u32; 5]) -> [(&'static str, u32); 5] {
    [
        ("block_count", blocks),
        ("embedding_length", width),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", head_dim),
    ]
}

pub(super) fn header(arch: &str, model: [u32; 5], layer_types: Option<Vec<MetaValue>>) -> ModelHeader {
    ModelHeader::from_bytes(&gguf(arch, &sizes(model), layer_types)).unwrap()
}
