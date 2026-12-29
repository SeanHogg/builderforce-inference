//! A two-layer F32 qwen3 of random weights with a byte-level vocabulary: it says nothing
//! useful, on any backend, for as many tokens as it is asked.

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, synthetic_blocks, MetaValue, TYPE_F32};

const EMBD: u64 = 128;
const HEAD: u64 = 64;
const FF: u64 = 256;
const LAYERS: u32 = 2;

/// GPT-2's printable stand-in for every byte: the vocabulary.
fn byte_tokens() -> Vec<MetaValue> {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 256;
    (0..256u32)
        .map(|b| {
            let c = if printable(b) {
                b
            } else {
                next += 1;
                next - 1
            };
            MetaValue::String(char::from_u32(c).unwrap().to_string())
        })
        .collect()
}

fn tensor(name: String, dims: &[u64], seed: usize, around: f32) -> TensorWrite {
    let values: Vec<f32> = (0..dims.iter().product::<u64>() as usize)
        .map(|i| around + (((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0) * 0.2)
        .collect();
    TensorWrite { name, dims: dims.to_vec(), ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(&values) }
}

pub fn gguf() -> Vec<u8> {
    gguf_of("qwen3", TYPE_F32)
}

/// The toy as a file of family `arch`, its matrices of GGML type `matrix` (F32, or a packed
/// type). A row narrower than a block stays F32, so K-quants pack the 256-wide
/// down projections and leave the other matrices untouched.
pub fn gguf_of(arch: &str, matrix: u32) -> Vec<u8> {
    let text = |v: &str| MetaValue::String(v.into());
    let meta: BTreeMap<String, MetaValue> = [
        ("general.architecture", text(arch)),
        ("qwen3.block_count", MetaValue::U32(LAYERS)),
        ("qwen3.embedding_length", MetaValue::U32(EMBD as u32)),
        ("qwen3.feed_forward_length", MetaValue::U32(FF as u32)),
        ("qwen3.context_length", MetaValue::U32(4096)),
        ("qwen3.attention.head_count", MetaValue::U32(2)),
        ("qwen3.attention.head_count_kv", MetaValue::U32(1)),
        ("qwen3.attention.key_length", MetaValue::U32(HEAD as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon", MetaValue::F32(1e-6)),
        ("qwen3.rope.freq_base", MetaValue::F32(1_000_000.0)),
        ("tokenizer.ggml.model", text("gpt2")),
        ("tokenizer.ggml.tokens", MetaValue::Array(byte_tokens())),
    ]
    .map(|(k, v)| (k.replace("qwen3.", &format!("{arch}.")), v))
    .into();
    let mut tensors = vec![
        tensor("token_embd.weight".into(), &[EMBD, 256], 1, 0.0),
        tensor("output_norm.weight".into(), &[EMBD], 2, 1.0),
    ];
    for layer in 0..LAYERS {
        let parts: [(&str, &[u64], f32); 11] = [
            ("attn_norm", &[EMBD], 1.0),
            ("attn_q", &[EMBD, 2 * HEAD], 0.0),
            ("attn_k", &[EMBD, HEAD], 0.0),
            ("attn_v", &[EMBD, HEAD], 0.0),
            ("attn_output", &[2 * HEAD, EMBD], 0.0),
            ("attn_q_norm", &[HEAD], 1.0),
            ("attn_k_norm", &[HEAD], 1.0),
            ("ffn_norm", &[EMBD], 1.0),
            ("ffn_gate", &[EMBD, FF], 0.0),
            ("ffn_up", &[EMBD, FF], 0.0),
            ("ffn_down", &[FF, EMBD], 0.0),
        ];
        for (part, (name, dims, around)) in parts.into_iter().enumerate() {
            let seed = 10 + layer as usize * 20 + part;
            tensors.push(tensor(format!("blk.{layer}.{name}.weight"), dims, seed, around));
        }
    }
    if matrix != TYPE_F32 {
        let ty = lookup_type(matrix).unwrap();
        for (seed, t) in tensors.iter_mut().filter(|t| t.dims.len() > 1).enumerate() {
            if !t.dims[0].is_multiple_of(ty.block_elems as u64) {
                continue;
            }
            let blocks = t.dims.iter().product::<u64>() as usize / ty.block_elems;
            t.data = synthetic_blocks(matrix, blocks, seed as u32).unwrap();
            t.ty = ty;
        }
    }
    write_gguf(&meta, &tensors).unwrap()
}
