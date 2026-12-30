//! Synthetic GGUF builders for [`super`]'s tests (toy qwen3 / qwen35 layouts).

use std::collections::BTreeMap;

use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{lookup_type, GgufFile, MetaValue, TYPE_F32, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

use crate::Logits;

pub(super) fn meta_str(s: &str) -> MetaValue {
    MetaValue::String(s.to_string())
}

/// An F32 tensor of `dims` whose element `i` is `value(i)`.
fn f32_tensor(name: &str, dims: Vec<u64>, value: impl Fn(usize) -> f32) -> TensorWrite {
    let n: usize = dims.iter().map(|d| *d as usize).product();
    let vals: Vec<f32> = (0..n).map(value).collect();
    TensorWrite {
        name: name.into(),
        dims,
        ty: lookup_type(TYPE_F32).expect("F32 type"),
        data: bfi_gguf::le_bytes_of(&vals),
    }
}

pub(super) fn f32_write(name: &str, dims: Vec<u64>, fill: f32) -> TensorWrite {
    f32_tensor(name, dims, |i| fill + (i as f32) * 0.0001)
}

pub(super) fn ones_write(name: &str, dims: Vec<u64>) -> TensorWrite {
    f32_tensor(name, dims, |_| 1.0)
}

/// Tiny dense qwen3: n_embd=8, n_head=2, n_kv=1, head_dim=4, n_ff=16, vocab=4.
pub(super) fn synthetic_qwen3() -> Vec<u8> {
    dense_qwen3(1, false, "write synthetic qwen3 gguf")
}

/// Tiny hybrid qwen35: 2 layers (linear + full), same toy dims as qwen3.
/// Includes an MTP tensor that must load and not run.
pub(super) fn synthetic_qwen35() -> Vec<u8> {
    qwen35_with_output(Some(0.01))
}

/// [`synthetic_qwen35`] with `output.weight` filled from `output` (`token_embd.weight` is
/// filled from 0.02), or without one (tied).
pub(super) fn qwen35_with_output(output: Option<f32>) -> Vec<u8> {
    qwen35_toy(output, 2)
}

/// [`qwen35_with_output`] with a causal conv over `kernel` tokens.
pub(super) fn qwen35_toy(output: Option<f32>, kernel: u32) -> Vec<u8> {
    Qwen35Toy { output, kernel, v_heads: 1, fused: false }.write()
}

/// What [`qwen35_toy`] can vary.
pub(super) struct Qwen35Toy {
    pub(super) output: Option<f32>,
    /// Tokens the causal conv sees.
    pub(super) kernel: u32,
    /// The delta layer's V heads, over one Q/K head.
    pub(super) v_heads: u64,
    /// Store the projections fused, and an MTP block that `block_count` includes.
    pub(super) fused: bool,
}

/// An F32 matrix of varied values (`crate::test_fixtures::pattern`).
fn varied(name: &str, dims: [u64; 2], seed: usize) -> TensorWrite {
    let values = crate::test_fixtures::pattern((dims[0] * dims[1]) as usize, seed);
    f32_tensor(name, dims.to_vec(), |i| values[i])
}

/// `parts` (matrices of one input width) as they are, or as the one tensor `name` whose
/// rows are theirs in order.
fn stored(fused: bool, name: &str, parts: Vec<TensorWrite>) -> Vec<TensorWrite> {
    if !fused {
        return parts;
    }
    let dims = vec![parts[0].dims[0], parts.iter().map(|p| p.dims[1]).sum()];
    let data = parts.iter().flat_map(|p| p.data.iter().copied()).collect();
    vec![TensorWrite { name: name.into(), dims, ty: parts[0].ty, data }]
}

impl Qwen35Toy {
    pub(super) fn write(&self) -> Vec<u8> {
        write_gguf(&self.meta(), &self.tensors()).expect("write synthetic qwen35 gguf")
    }

    fn meta(&self) -> BTreeMap<String, MetaValue> {
        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), meta_str("qwen35"));
        meta.insert("general.name".into(), meta_str("synth-bonsai"));
        let mtp = u32::from(self.fused);
        meta.insert("qwen35.block_count".into(), MetaValue::U32(2 + mtp));
        meta.insert("qwen35.nextn_predict_layers".into(), MetaValue::U32(mtp));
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
        let v_heads = self.v_heads as u32;
        for (key, value) in [("conv_kernel", self.kernel), ("state_size", 4), ("group_count", 1), ("time_step_rank", v_heads), ("inner_size", 4 * v_heads)] {
            meta.insert(format!("qwen35.ssm.{key}"), MetaValue::U32(value));
        }
        let recurrent = [true, false, false].map(MetaValue::Bool);
        meta.insert("qwen35.attention.recurrent_layers".into(), MetaValue::Array(recurrent[..2 + mtp as usize].to_vec()));
        meta
    }

    fn tensors(&self) -> Vec<TensorWrite> {
        let mut tensors = vec![
            f32_write("token_embd.weight", vec![8, 4], 0.02),
            ones_write("output_norm.weight", vec![8]),
        ];
        tensors.push(ones_write(if self.fused { "blk.2.attn_norm.weight" } else { "mtp.0.output_norm.weight" }, vec![8]));
        tensors.extend(self.output.map(|fill| f32_write("output.weight", vec![8, 4], fill)));
        // Layer 0: gated delta. The conv runs over Q (4), K (4) and V side by side.
        let (heads, v_out) = (self.v_heads, 4 * self.v_heads);
        tensors.push(varied("blk.0.ssm_conv1d.weight", [u64::from(self.kernel), 8 + v_out], 1));
        tensors.extend(stored(
            self.fused,
            "blk.0.attn_qkv_gate.weight",
            vec![varied("blk.0.attn_qkv.weight", [8, 8 + v_out], 2), varied("blk.0.attn_gate.weight", [8, v_out], 3)],
        ));
        tensors.extend(stored(
            self.fused,
            "blk.0.ssm_beta_alpha.weight",
            vec![varied("blk.0.ssm_beta.weight", [8, heads], 4), varied("blk.0.ssm_alpha.weight", [8, heads], 5)],
        ));
        tensors.extend([
            f32_write("blk.0.ssm_dt.bias", vec![heads], 0.5),
            f32_write("blk.0.ssm_a", vec![heads], -1.0),
            ones_write("blk.0.ssm_norm.weight", vec![4]),
            varied("blk.0.ssm_out.weight", [v_out, 8], 6),
        ]);
        // Layer 1: full attention, a gate beside each query head.
        tensors.extend(stored(
            self.fused,
            "blk.1.attn_qkv.weight",
            vec![
                f32_write("blk.1.attn_q.weight", vec![8, 16], 0.03),
                f32_write("blk.1.attn_k.weight", vec![8, 4], 0.03),
                f32_write("blk.1.attn_v.weight", vec![8, 4], 0.03),
            ],
        ));
        tensors.extend([
            f32_write("blk.1.attn_output.weight", vec![8, 8], 0.03),
            ones_write("blk.1.attn_q_norm.weight", vec![4]),
            ones_write("blk.1.attn_k_norm.weight", vec![4]),
        ]);
        for i in 0..2 {
            tensors.extend([
                ones_write(&format!("blk.{i}.attn_norm.weight"), vec![8]),
                ones_write(&format!("blk.{i}.post_attention_norm.weight"), vec![8]),
                f32_write(&format!("blk.{i}.ffn_gate.weight"), vec![8, 16], 0.02),
                f32_write(&format!("blk.{i}.ffn_up.weight"), vec![8, 16], 0.02),
                f32_write(&format!("blk.{i}.ffn_down.weight"), vec![16, 8], 0.02),
            ]);
        }
        tensors
    }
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

/// The dense toy qwen3 (8-wide, n_ff 16, F32) with `n_layer` layers; `tied` leaves out
/// `output.weight` (lm_head = token_embd). GGUF dims are innermost-first (ne[0] fastest).
fn dense_qwen3(n_layer: u32, tied: bool, what: &str) -> Vec<u8> {
    let meta = qwen3_toy_meta(n_layer, 16);
    let mut tensors = vec![
        f32_write("token_embd.weight", vec![8, 4], 0.02),
        ones_write("output_norm.weight", vec![8]),
    ];
    if !tied {
        tensors.push(f32_write("output.weight", vec![8, 4], 0.01));
    }
    for i in 0..n_layer as usize {
        tensors.extend(qwen3_dense_layer_f32(i, 16));
    }
    write_gguf(&meta, &tensors).expect(what)
}

/// Two-layer dense qwen3 (same toy dims as [`synthetic_qwen3`]).
pub(super) fn synthetic_qwen3_two_layer() -> Vec<u8> {
    dense_qwen3(2, false, "write two-layer qwen3 gguf")
}

/// Qwen3-0.6B-style tied output: no `output.weight`, lm_head = token_embd.
pub(super) fn synthetic_qwen3_tied_output() -> Vec<u8> {
    dense_qwen3(1, true, "write tied-output qwen3 gguf")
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

#[test]
fn regression_dense_qwen3_fixtures_keep_their_tensor_layout() {
    let names = |bytes: Vec<u8>| -> Vec<String> {
        let (_dir, f) = open_bytes(&bytes);
        f.header().tensors.iter().map(|t| t.name.clone()).collect()
    };
    let layer = |i: usize| -> Vec<String> {
        ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]
            .iter()
            .map(|t| format!("blk.{i}.{t}.weight"))
            .collect()
    };
    let head = |tied: bool| -> Vec<String> {
        let mut v = vec!["token_embd.weight".to_string(), "output_norm.weight".to_string()];
        if !tied {
            v.push("output.weight".into());
        }
        v
    };
    assert_eq!(names(synthetic_qwen3()), [head(false), layer(0)].concat());
    assert_eq!(names(synthetic_qwen3_two_layer()), [head(false), layer(0), layer(1)].concat());
    assert_eq!(names(synthetic_qwen3_tied_output()), [head(true), layer(0)].concat());
}

#[test]
fn regression_one_attention_config_parser_reads_qwen3_and_qwen35_headers() {
    for (bytes, arch, n_layer) in [(synthetic_qwen3(), "qwen3", 1), (synthetic_qwen35(), "qwen35", 2)] {
        let (_dir, f) = open_bytes(&bytes);
        let c = crate::qwen3::parse_attention_config(f.header(), arch).unwrap();
        assert_eq!(
            (c.n_layer, c.n_embd, c.n_ff, c.n_vocab, c.n_ctx, c.n_head, c.n_head_kv, c.head_dim, c.n_rot),
            (n_layer, 8, 16, 0, 8, 2, 1, 4, 4),
            "{arch}"
        );
        assert_eq!((c.rms_eps, c.rope_freq_base), (1e-6, 10_000.0), "{arch}");
    }
}

#[test]
fn regression_streaming_loaders_share_one_architecture_check_and_kv_shape() {
    let (_d3, q3) = open_bytes(&synthetic_qwen3());
    let cfg = crate::qwen3::streamed_dense_config(q3.header(), "browser engine").unwrap();
    assert_eq!(
        cfg.kv_shape(),
        crate::kv_plan::KvShape { n_layer: 1, n_head_kv: 1, head_dim: 4, values: Default::default(), trained_ctx: 8 }
    );
    let (_d35, q35) = open_bytes(&synthetic_qwen35());
    let err = crate::qwen3::streamed_dense_config(q35.header(), "WebGPU engine").err().expect("qwen35 is refused");
    assert_eq!(err.to_string(), "architecture 'qwen35' is not supported by the WebGPU engine (qwen3 only)");
}
