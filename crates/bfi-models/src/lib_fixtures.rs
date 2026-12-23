//! Synthetic GGUF builders for [`super`]'s tests (toy qwen3 / qwen35 layouts).

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, GgufFile, MetaValue, TYPE_F32, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

use crate::Logits;

pub(super) fn meta_str(s: &str) -> MetaValue {
    MetaValue::String(s.to_string())
}

pub(super) fn f32_write(name: &str, dims: Vec<u64>, fill: f32) -> TensorWrite {
    let n: usize = dims.iter().map(|d| *d as usize).product();
    let mut data = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v = fill + (i as f32) * 0.0001;
        data.extend_from_slice(&v.to_le_bytes());
    }
    TensorWrite {
        name: name.into(),
        dims,
        ty: lookup_type(TYPE_F32).expect("F32 type"),
        data,
    }
}

pub(super) fn ones_write(name: &str, dims: Vec<u64>) -> TensorWrite {
    let n: usize = dims.iter().map(|d| *d as usize).product();
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        data.extend_from_slice(&1.0f32.to_le_bytes());
    }
    TensorWrite {
        name: name.into(),
        dims,
        ty: lookup_type(TYPE_F32).expect("F32 type"),
        data,
    }
}

/// Tiny dense qwen3: n_embd=8, n_head=2, n_kv=1, head_dim=4, n_ff=16, vocab=4.
pub(super) fn synthetic_qwen3() -> Vec<u8> {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), meta_str("qwen3"));
    meta.insert("general.name".into(), meta_str("synth"));
    meta.insert("qwen3.block_count".into(), MetaValue::U32(1));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen3.feed_forward_length".into(), MetaValue::U32(16));
    meta.insert("qwen3.context_length".into(), MetaValue::U32(8));
    meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(4));
    meta.insert("qwen3.attention.value_length".into(), MetaValue::U32(4));
    meta.insert(
        "qwen3.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(1e-6),
    );
    meta.insert("qwen3.rope.freq_base".into(), MetaValue::F32(10_000.0));
    meta.insert("qwen3.rope.dimension_count".into(), MetaValue::U32(4));

    // GGUF dims are innermost-first (ne[0] fastest).
    let tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 4], 0.01),
        ones_write("blk.0.attn_norm.weight", vec![8]),
        f32_write("blk.0.attn_q.weight", vec![8, 8], 0.03),
        f32_write("blk.0.attn_k.weight", vec![8, 4], 0.03),
        f32_write("blk.0.attn_v.weight", vec![8, 4], 0.03),
        f32_write("blk.0.attn_output.weight", vec![8, 8], 0.03),
        ones_write("blk.0.attn_q_norm.weight", vec![4]),
        ones_write("blk.0.attn_k_norm.weight", vec![4]),
        ones_write("blk.0.ffn_norm.weight", vec![8]),
        f32_write("blk.0.ffn_gate.weight", vec![8, 16], 0.02),
        f32_write("blk.0.ffn_up.weight", vec![8, 16], 0.02),
        f32_write("blk.0.ffn_down.weight", vec![16, 8], 0.02),
    ];
    write_gguf(&meta, &tensors).expect("write synthetic qwen3 gguf")
}

/// Tiny hybrid qwen35: 2 layers (linear + full), same toy dims as qwen3.
/// Includes an MTP tensor that must load and not run.
pub(super) fn synthetic_qwen35() -> Vec<u8> {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), meta_str("qwen35"));
    meta.insert("general.name".into(), meta_str("synth-bonsai"));
    meta.insert("qwen35.block_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen35.feed_forward_length".into(), MetaValue::U32(16));
    meta.insert("qwen35.context_length".into(), MetaValue::U32(8));
    meta.insert("qwen35.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen35.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen35.attention.key_length".into(), MetaValue::U32(4));
    meta.insert("qwen35.attention.value_length".into(), MetaValue::U32(4));
    meta.insert(
        "qwen35.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(1e-6),
    );
    meta.insert("qwen35.rope.freq_base".into(), MetaValue::F32(10_000.0));
    meta.insert("qwen35.rope.dimension_count".into(), MetaValue::U32(4));
    meta.insert(
        "qwen35.rope.dimension_sections".into(),
        MetaValue::Array(vec![
            MetaValue::U32(2),
            MetaValue::U32(2),
            MetaValue::U32(0),
            MetaValue::U32(0),
        ]),
    );
    meta.insert("qwen35.ssm.conv_kernel".into(), MetaValue::U32(2));
    meta.insert(
        "qwen35.attention.layer_types".into(),
        MetaValue::Array(vec![
            meta_str("linear_attention"),
            meta_str("full_attention"),
        ]),
    );

    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 4], 0.01),
        ones_write("mtp.0.output_norm.weight", vec![8]),
    ];
    // Layer 0: gated-delta (linear). Mixed QKV channels = 8+4+4 = 16.
    tensors.extend([
        ones_write("blk.0.attn_norm.weight", vec![8]),
        f32_write("blk.0.attn_q.weight", vec![8, 8], 0.03),
        f32_write("blk.0.attn_k.weight", vec![8, 4], 0.03),
        f32_write("blk.0.attn_v.weight", vec![8, 4], 0.03),
        f32_write("blk.0.attn_output.weight", vec![8, 8], 0.03),
        f32_write("blk.0.ssm_conv1d.weight", vec![2, 16], 0.1),
        f32_write("blk.0.attn_gate.weight", vec![8, 1], 0.02),
        f32_write("blk.0.ssm_dt.weight", vec![8, 1], 0.02),
        ones_write("blk.0.ffn_norm.weight", vec![8]),
        f32_write("blk.0.ffn_gate.weight", vec![8, 16], 0.02),
        f32_write("blk.0.ffn_up.weight", vec![8, 16], 0.02),
        f32_write("blk.0.ffn_down.weight", vec![16, 8], 0.02),
    ]);
    // Layer 1: full attention + multi-section RoPE.
    tensors.extend([
        ones_write("blk.1.attn_norm.weight", vec![8]),
        f32_write("blk.1.attn_q.weight", vec![8, 8], 0.03),
        f32_write("blk.1.attn_k.weight", vec![8, 4], 0.03),
        f32_write("blk.1.attn_v.weight", vec![8, 4], 0.03),
        f32_write("blk.1.attn_output.weight", vec![8, 8], 0.03),
        ones_write("blk.1.attn_q_norm.weight", vec![4]),
        ones_write("blk.1.attn_k_norm.weight", vec![4]),
        ones_write("blk.1.ffn_norm.weight", vec![8]),
        f32_write("blk.1.ffn_gate.weight", vec![8, 16], 0.02),
        f32_write("blk.1.ffn_up.weight", vec![8, 16], 0.02),
        f32_write("blk.1.ffn_down.weight", vec![16, 8], 0.02),
    ]);
    write_gguf(&meta, &tensors).expect("write synthetic qwen35 gguf")
}

pub(super) fn open_bytes(bytes: &[u8]) -> (tempfile::TempDir, GgufFile) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, bytes).unwrap();
    let file = GgufFile::open(&path).unwrap();
    (dir, file)
}

pub(super) fn qwen3_toy_meta(n_layer: u32, n_ff: u32) -> BTreeMap<String, MetaValue> {
    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), meta_str("qwen3"));
    meta.insert("general.name".into(), meta_str("synth"));
    meta.insert("qwen3.block_count".into(), MetaValue::U32(n_layer));
    meta.insert("qwen3.embedding_length".into(), MetaValue::U32(8));
    meta.insert("qwen3.feed_forward_length".into(), MetaValue::U32(n_ff));
    meta.insert("qwen3.context_length".into(), MetaValue::U32(8));
    meta.insert("qwen3.attention.head_count".into(), MetaValue::U32(2));
    meta.insert("qwen3.attention.head_count_kv".into(), MetaValue::U32(1));
    meta.insert("qwen3.attention.key_length".into(), MetaValue::U32(4));
    meta.insert("qwen3.attention.value_length".into(), MetaValue::U32(4));
    meta.insert(
        "qwen3.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(1e-6),
    );
    meta.insert("qwen3.rope.freq_base".into(), MetaValue::F32(10_000.0));
    meta.insert("qwen3.rope.dimension_count".into(), MetaValue::U32(4));
    meta
}

pub(super) fn qwen3_dense_layer_f32(i: usize, n_ff: u64) -> Vec<TensorWrite> {
    let p = format!("blk.{i}");
    vec![
        ones_write(&format!("{p}.attn_norm.weight"), vec![8]),
        f32_write(&format!("{p}.attn_q.weight"), vec![8, 8], 0.03),
        f32_write(&format!("{p}.attn_k.weight"), vec![8, 4], 0.03),
        f32_write(&format!("{p}.attn_v.weight"), vec![8, 4], 0.03),
        f32_write(&format!("{p}.attn_output.weight"), vec![8, 8], 0.03),
        ones_write(&format!("{p}.attn_q_norm.weight"), vec![4]),
        ones_write(&format!("{p}.attn_k_norm.weight"), vec![4]),
        ones_write(&format!("{p}.ffn_norm.weight"), vec![8]),
        f32_write(&format!("{p}.ffn_gate.weight"), vec![8, n_ff], 0.02),
        f32_write(&format!("{p}.ffn_up.weight"), vec![8, n_ff], 0.02),
        f32_write(&format!("{p}.ffn_down.weight"), vec![n_ff, 8], 0.02),
    ]
}

/// Two-layer dense qwen3 (same toy dims as [`synthetic_qwen3`]).
pub(super) fn synthetic_qwen3_two_layer() -> Vec<u8> {
    let meta = qwen3_toy_meta(2, 16);
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 4], 0.01),
    ];
    tensors.extend(qwen3_dense_layer_f32(0, 16));
    tensors.extend(qwen3_dense_layer_f32(1, 16));
    write_gguf(&meta, &tensors).expect("write two-layer qwen3 gguf")
}

/// Qwen3-0.6B-style tied output: no `output.weight`, lm_head = token_embd.
pub(super) fn synthetic_qwen3_tied_output() -> Vec<u8> {
    let meta = qwen3_toy_meta(1, 16);
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
    ];
    tensors.extend(qwen3_dense_layer_f32(0, 16));
    write_gguf(&meta, &tensors).expect("write tied-output qwen3 gguf")
}

pub(super) fn quant_write(name: &str, dims: Vec<u64>, ty_id: u32) -> TensorWrite {
    let ty = lookup_type(ty_id).unwrap_or_else(|| panic!("unknown ggml type {ty_id}"));
    let n: u64 = dims.iter().copied().product();
    let nbytes = ty.bytes_for_elems(n).unwrap_or_else(|| {
        panic!(
            "{name}: {n} elems not aligned to {} block {}",
            ty.name, ty.block_elems
        )
    });
    TensorWrite {
        name: name.into(),
        dims,
        ty,
        data: vec![0u8; nbytes as usize],
    }
}

/// Mixed-quant toy qwen3: Q8_0 attn, Q4_K/Q6_K FFN (n_ff=32 so K-quants align).
/// Norms and embeddings stay F32 (real GGUF layout).
pub(super) fn synthetic_qwen3_quant_mix() -> Vec<u8> {
    let meta = qwen3_toy_meta(1, 32);
    let tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
        f32_write("output.weight", vec![8, 4], 0.01),
        ones_write("blk.0.attn_norm.weight", vec![8]),
        quant_write("blk.0.attn_q.weight", vec![8, 8], TYPE_Q8_0),
        quant_write("blk.0.attn_k.weight", vec![8, 4], TYPE_Q8_0),
        quant_write("blk.0.attn_v.weight", vec![8, 4], TYPE_Q8_0),
        quant_write("blk.0.attn_output.weight", vec![8, 8], TYPE_Q8_0),
        ones_write("blk.0.attn_q_norm.weight", vec![4]),
        ones_write("blk.0.attn_k_norm.weight", vec![4]),
        ones_write("blk.0.ffn_norm.weight", vec![8]),
        quant_write("blk.0.ffn_gate.weight", vec![8, 32], TYPE_Q4_K),
        quant_write("blk.0.ffn_up.weight", vec![8, 32], TYPE_Q6_K),
        quant_write("blk.0.ffn_down.weight", vec![32, 8], TYPE_Q4_K),
    ];
    write_gguf(&meta, &tensors).expect("write quantized qwen3 gguf")
}

pub(super) fn assert_finite_logits(logits: &Logits, n_vocab: usize) {
    assert_eq!(logits.n_vocab(), n_vocab);
    assert!(
        logits.as_slice().iter().all(|v| v.is_finite()),
        "logits not finite: {:?}",
        logits.as_slice()
    );
}
