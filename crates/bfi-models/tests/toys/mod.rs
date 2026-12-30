//! Models of two tokens and a few layers for the tests that count memory: rows of [`ROW`] values
//! and weights of zeros, Q8_0 unless a test asks for another type.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, GgufFile, MetaValue, TYPE_F32, TYPE_Q8_0};

/// The values of a hidden row, and of every other row that a plan could miss, or fewer.
pub const ROW: usize = 256;

pub fn f32_tensor(name: &str, dims: &[usize], values: &[f32]) -> TensorWrite {
    let dims = dims.iter().map(|&d| d as u64).collect();
    TensorWrite { name: name.into(), dims, ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(values) }
}

pub fn ones(name: &str, n: usize) -> TensorWrite {
    f32_tensor(name, &[n], &vec![1.0; n])
}

/// A Q8_0 weight of zeros: only how much memory its products take matters here.
pub fn zeros(name: &str, dims: &[usize]) -> TensorWrite {
    zeros_of(TYPE_Q8_0, name, dims)
}

/// [`zeros`] of type `ty`.
pub fn zeros_of(ty: u32, name: &str, dims: &[usize]) -> TensorWrite {
    let ty = lookup_type(ty).unwrap();
    let blocks = dims.iter().product::<usize>() / ty.block_elems;
    let dims = dims.iter().map(|&d| d as u64).collect();
    TensorWrite { name: name.into(), dims, ty, data: vec![0; ty.block_bytes * blocks] }
}

/// The bytes of a file of family `arch`.
pub fn gguf(arch: &str, keys: &[(&str, usize)], tensors: &[TensorWrite]) -> Vec<u8> {
    let mut meta: BTreeMap<String, MetaValue> =
        keys.iter().map(|&(key, n)| (format!("{arch}.{key}"), MetaValue::U32(n as u32))).collect();
    meta.insert("general.architecture".into(), MetaValue::String(arch.into()));
    write_gguf(&meta, tensors).unwrap()
}

pub fn opened(bytes: Vec<u8>) -> GgufFile {
    GgufFile::from_bytes("m.gguf", bytes).unwrap()
}

/// Two tokens of a hidden row of [`ROW`], 1 throughout and -1 throughout; the output is tied.
pub fn embeddings() -> Vec<TensorWrite> {
    let values: Vec<f32> = [1.0, -1.0].iter().flat_map(|&v| [v; ROW]).collect();
    vec![f32_tensor("token_embd.weight", &[ROW, 2], &values), ones("output_norm.weight", ROW)]
}

/// Layer `i`'s attention with heads of `d` values, `q` in all and `kv` of keys. `gated` when the
/// queries' matrix makes a gate beside each.
pub fn attention(i: usize, d: usize, q: usize, kv: usize, gated: bool) -> Vec<TensorWrite> {
    let at = |name: &str| format!("blk.{i}.{name}.weight");
    vec![
        ones(&at("attn_norm"), ROW),
        zeros(&at("attn_q"), &[ROW, if gated { 2 * q } else { q }]),
        zeros(&at("attn_k"), &[ROW, kv]),
        zeros(&at("attn_v"), &[ROW, kv]),
        zeros(&at("attn_output"), &[q, ROW]),
        ones(&at("attn_q_norm"), d),
        ones(&at("attn_k_norm"), d),
    ]
}

/// Layer `i`'s FFN of `n_ff` hidden values, its pre-norm called `norm`.
pub fn ffn(i: usize, norm: &str, n_ff: usize) -> Vec<TensorWrite> {
    let at = |name: &str| format!("blk.{i}.{name}.weight");
    vec![
        ones(&at(norm), ROW),
        zeros(&at("ffn_gate"), &[ROW, n_ff]),
        zeros(&at("ffn_up"), &[ROW, n_ff]),
        zeros(&at("ffn_down"), &[n_ff, ROW]),
    ]
}

/// Two dense layers with one K/V head of [`ROW`] values, trained on `n_ctx` tokens.
pub fn dense(n_ctx: usize) -> Vec<u8> {
    let (d, q, kv, n_ff) = (ROW, 2 * ROW, ROW, 2 * ROW);
    let keys = [
        ("block_count", 2),
        ("embedding_length", ROW),
        ("feed_forward_length", n_ff),
        ("context_length", n_ctx),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", d),
    ];
    let mut tensors = embeddings();
    for i in 0..2 {
        tensors.extend(attention(i, d, q, kv, false));
        tensors.extend(ffn(i, "ffn_norm", n_ff));
    }
    gguf("qwen3", &keys, &tensors)
}

/// Two layers of two experts, of which token 0 uses the first and token 1 the second.
pub fn experts(n_ctx: usize) -> Vec<u8> {
    experts_of(n_ctx, zeros)
}

/// [`experts`] whose stacked projections `stack` makes, each from its name and dims.
pub fn experts_of(n_ctx: usize, stack: impl Fn(&str, &[usize]) -> TensorWrite) -> Vec<u8> {
    let (d, n_ff) = (ROW / 2, ROW);
    let keys = [
        ("block_count", 2),
        ("embedding_length", ROW),
        ("feed_forward_length", n_ff),
        ("context_length", n_ctx),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", d),
        ("expert_count", 2),
        ("expert_used_count", 1),
        ("expert_feed_forward_length", n_ff),
    ];
    // A hidden row of ones goes to expert 0, one of minus ones to expert 1.
    let router: Vec<f32> = [0.01, -0.01].iter().flat_map(|&v| [v; ROW]).collect();
    let mut tensors = embeddings();
    for i in 0..2 {
        let at = |name: &str| format!("blk.{i}.{name}.weight");
        tensors.extend(attention(i, d, 2 * d, d, false));
        tensors.extend([
            ones(&at("ffn_norm"), ROW),
            f32_tensor(&at("ffn_gate_inp"), &[ROW, 2], &router),
            stack(&at("ffn_gate_exps"), &[ROW, n_ff, 2]),
            stack(&at("ffn_up_exps"), &[ROW, n_ff, 2]),
            stack(&at("ffn_down_exps"), &[n_ff, ROW, 2]),
        ]);
    }
    gguf("qwen3moe", &keys, &tensors)
}
