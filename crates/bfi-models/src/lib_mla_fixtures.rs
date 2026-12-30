//! A toy `deepseek2`: [`MoeToy::mixed`]'s layers with a compressed attention, and the other
//! forms its files come in.

use bfi_gguf::writer::TensorWrite;
use bfi_gguf::{f32s_from_le, le_bytes_of, MetaValue};

use super::moe_fixtures::{block, mixed_ffn, tensor, MoeToy, N_EMBD, N_HEAD};
use crate::family::registry::DEEPSEEK2;

pub(super) const Q_RANK: usize = 48;
pub(super) const KV_RANK: usize = 64;
pub(super) const N_ROT: usize = 32;
/// The numbers of a query head that are not rotated.
pub(super) const N_PLAIN: usize = 128;
pub(super) const N_VALUE: usize = 40;
/// A query head.
pub(super) const N_KEY: usize = N_PLAIN + N_ROT;
/// A cache row.
pub(super) const ROW: usize = KV_RANK + N_ROT;
/// The context a stretched toy was trained for.
pub(super) const ORIGINAL_CTX: usize = 4096;
/// How many times it is stretched.
pub(super) const STRETCH: f32 = 4.0;

fn attention(i: usize) -> Vec<TensorWrite> {
    block(i, &[
        ("attn_norm", &[N_EMBD]),
        ("attn_q_a", &[N_EMBD, Q_RANK]),
        ("attn_q_a_norm", &[Q_RANK]),
        ("attn_q_b", &[Q_RANK, N_HEAD * N_KEY]),
        ("attn_kv_a_mqa", &[N_EMBD, ROW]),
        ("attn_kv_a_norm", &[KV_RANK]),
        ("attn_k_b", &[N_PLAIN, KV_RANK, N_HEAD]),
        ("attn_v_b", &[KV_RANK, N_VALUE, N_HEAD]),
        ("attn_output", &[N_HEAD * N_VALUE, N_EMBD]),
    ])
}

/// Queries in two steps, a sigmoid router, no stretch.
pub(super) fn deepseek2() -> MoeToy {
    let tensors = (0..3).flat_map(|i| attention(i).into_iter().chain(mixed_ffn(i, "ffn_norm"))).collect();
    let mut toy = MoeToy::mixed(&DEEPSEEK2, N_ROT, tensors);
    for (key, value) in [
        ("key_length", ROW),
        ("value_length", KV_RANK),
        ("key_length_mla", N_KEY),
        ("value_length_mla", N_VALUE),
        ("q_lora_rank", Q_RANK),
        ("kv_lora_rank", KV_RANK),
    ] {
        toy.set(&format!("attention.{key}"), MetaValue::U32(value as u32));
    }
    toy
}

/// `toy` with its queries made by one matrix.
pub(super) fn lite(mut toy: MoeToy) -> MoeToy {
    toy.meta.remove("deepseek2.attention.q_lora_rank");
    for name in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
        toy.drop_tensors(name);
    }
    toy.tensors.extend((0..3).map(|i| tensor(&format!("blk.{i}.attn_q.weight"), &[N_EMBD, N_HEAD * N_KEY])));
    toy
}

/// `toy` with a router that names no gating, which is a softmax.
pub(super) fn softmax(mut toy: MoeToy) -> MoeToy {
    toy.meta.remove("deepseek2.expert_gating_func");
    toy.softmax = true;
    toy
}

/// `toy` stretched by YaRN, with DeepSeek's `log_multiplier` unless it is 0.
pub(super) fn stretched(mut toy: MoeToy, log_multiplier: f32) -> MoeToy {
    toy.set("rope.scaling.type", MetaValue::String("yarn".into()));
    toy.set("rope.scaling.factor", MetaValue::F32(STRETCH));
    toy.set("rope.scaling.original_context_length", MetaValue::U32(ORIGINAL_CTX as u32));
    if log_multiplier != 0.0 {
        toy.set("rope.scaling.yarn_log_multiplier", MetaValue::F32(0.1 * log_multiplier));
    }
    toy
}

/// `toy` as files were written before the cache was compressed: both of a head's matrices in
/// `attn_kv_b`, the key's transposed, and the head's lengths under the usual keys.
pub(super) fn unsplit(mut toy: MoeToy) -> MoeToy {
    for i in 0..3 {
        let values = |name: &str| {
            let name = format!("blk.{i}.{name}.weight");
            f32s_from_le(&toy.tensors.iter().find(|t| t.name == name).unwrap().data)
        };
        let (k_b, v_b) = (values("attn_k_b"), values("attn_v_b"));
        let mut both = Vec::new();
        for (k, v) in k_b.chunks(KV_RANK * N_PLAIN).zip(v_b.chunks(N_VALUE * KV_RANK)) {
            for p in 0..N_PLAIN {
                both.extend((0..KV_RANK).map(|c| k[c * N_PLAIN + p]));
            }
            both.extend_from_slice(v);
        }
        let mut kv_b = tensor(&format!("blk.{i}.attn_kv_b.weight"), &[KV_RANK, N_HEAD * (N_PLAIN + N_VALUE)]);
        kv_b.data = le_bytes_of(&both);
        toy.tensors.push(kv_b);
    }
    toy.drop_tensors("attn_k_b.weight");
    toy.drop_tensors("attn_v_b.weight");
    toy.meta.remove("deepseek2.attention.key_length_mla");
    toy.meta.remove("deepseek2.attention.value_length_mla");
    toy.set("attention.key_length", MetaValue::U32(N_KEY as u32));
    toy.set("attention.value_length", MetaValue::U32(N_VALUE as u32));
    toy.set("attention.head_count_kv", MetaValue::U32(N_HEAD as u32));
    toy
}
