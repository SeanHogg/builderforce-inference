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

/// The families that get experts in every block, and the keys a load of each requires for them.
const WITH_EXPERTS: [(&str, &[(&str, u32)]); 2] = [
    ("qwen3moe", &[("expert_count", 4), ("expert_used_count", 2), ("expert_feed_forward_length", 16)]),
    ("glm4moe", &[("expert_count", 4), ("expert_used_count", 2), ("expert_feed_forward_length", 16), ("expert_shared_count", 1)]),
];

/// A header of these `{arch}.*` keys and the others a load requires: a feed-forward width, a
/// trained context; for `qwen35`, delta layers with the full layers' K/V heads and no conv
/// history; and for a family of [`WITH_EXPERTS`], its keys there and the stacks of its experts.
pub(crate) fn gguf(arch: &str, keys: &[(&str, u32)], layer_types: Option<Vec<MetaValue>>) -> Vec<u8> {
    let mut sizes = BTreeMap::from([("feed_forward_length", 16), ("context_length", 32_768)]);
    sizes.extend(keys.iter().copied());
    if arch == "qwen35" {
        let (heads, width) = (sizes["attention.head_count_kv"], sizes["attention.key_length"]);
        sizes.extend([("ssm.group_count", heads), ("ssm.time_step_rank", heads), ("ssm.state_size", width)]);
        sizes.extend([("ssm.conv_kernel", 1), ("ssm.inner_size", heads * width)]);
    }
    let mut tensors = vec![f32_tensor("token_embd.weight", 8)];
    if let Some((_, required)) = WITH_EXPERTS.iter().find(|(family, _)| *family == arch) {
        // A load checks every stack of experts by the header.
        for &(key, default) in *required {
            sizes.entry(key).or_insert(default);
        }
        let [width, hidden, experts] = ["embedding_length", "expert_feed_forward_length", "expert_count"].map(|key| u64::from(sizes[key]));
        for block in 0..sizes["block_count"] {
            for (part, n_in, n_out) in [("gate", width, hidden), ("up", width, hidden), ("down", hidden, width)] {
                let stack = f32_tensor(&format!("blk.{block}.ffn_{part}_exps.weight"), n_in * n_out * experts);
                tensors.push(TensorWrite { dims: vec![n_in, n_out, experts], ..stack });
            }
        }
    }
    let mut meta: BTreeMap<_, _> = sizes.iter().map(|(key, &v)| (format!("{arch}.{key}"), MetaValue::U32(v))).collect();
    meta.insert("general.architecture".into(), MetaValue::String(arch.into()));
    meta.extend(layer_types.map(|kinds| (format!("{arch}.attention.layer_types"), MetaValue::Array(kinds))));
    write_gguf(&meta, &tensors).unwrap()
}

/// A whole qwen3moe file of one block and eight tokens, `a` to `h`, every weight 1: of its four
/// experts a token uses two, and each has three projections of 32 × 32 values.
pub(crate) fn moe_gguf() -> Vec<u8> {
    let mut keys = sizes([1, 32, 2, 1, 16]).to_vec();
    keys.extend([("expert_count", 4), ("expert_used_count", 2), ("expert_feed_forward_length", 32)]);
    let mut meta = ModelHeader::from_bytes(&gguf("qwen3moe", &keys, None)).unwrap().metadata;
    let tokens = ["a", "b", "c", "d", "e", "f", "g", "h"].map(|token| MetaValue::String(token.into()));
    meta.insert("tokenizer.ggml.tokens".into(), MetaValue::Array(tokens.into()));
    meta.insert("tokenizer.ggml.model".into(), MetaValue::String("gpt2".into()));
    let tensors: [(&str, &[u64]); 14] = [
        ("token_embd", &[32, 8]),
        ("output_norm", &[32]),
        ("blk.0.attn_norm", &[32]),
        ("blk.0.attn_q", &[32, 32]),
        ("blk.0.attn_k", &[32, 16]),
        ("blk.0.attn_v", &[32, 16]),
        ("blk.0.attn_output", &[32, 32]),
        ("blk.0.attn_q_norm", &[16]),
        ("blk.0.attn_k_norm", &[16]),
        ("blk.0.ffn_norm", &[32]),
        ("blk.0.ffn_gate_inp", &[32, 4]),
        ("blk.0.ffn_gate_exps", &[32, 32, 4]),
        ("blk.0.ffn_up_exps", &[32, 32, 4]),
        ("blk.0.ffn_down_exps", &[32, 32, 4]),
    ];
    let ones = |(name, dims): (&str, &[u64])| TensorWrite { dims: dims.to_vec(), ..f32_tensor(&format!("{name}.weight"), dims.iter().product()) };
    write_gguf(&meta, &tensors.map(ones)).unwrap()
}

/// The sizes of one model: blocks, width, heads, K/V heads, head width.
pub(crate) fn sizes([blocks, width, heads, kv_heads, head_dim]: [u32; 5]) -> [(&'static str, u32); 5] {
    [
        ("block_count", blocks),
        ("embedding_length", width),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", head_dim),
    ]
}

pub(crate) fn header(arch: &str, model: [u32; 5], layer_types: Option<Vec<MetaValue>>) -> ModelHeader {
    ModelHeader::from_bytes(&gguf(arch, &sizes(model), layer_types)).unwrap()
}
