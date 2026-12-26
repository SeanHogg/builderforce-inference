//! A two-layer qwen35 (gated delta, then full attention) whose every matrix reads
//! [`WIDTH`] values, so any block type fits a row, with 8 V heads over 2 Q/K heads.

use std::collections::BTreeMap;
use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::writer::{write_gguf, TensorWrite};
use bfi_gguf::{le_bytes_of, lookup_type, synthetic_blocks, GgufFile, MetaValue, TYPE_F32};

use super::fixtures::{f32_write, meta_str, ones_write};
use crate::test_fixtures::pattern;
use crate::{load_model_with, LoraAdapter, Model};

/// Every matrix's inputs: the embedding, the FFN, and both attention outputs.
pub(super) const WIDTH: usize = 256;
/// The delta layer's Q/K heads, V heads and head width.
pub(super) const DELTA: (usize, usize, usize) = (2, 8, 32);

pub(super) struct Hybrid {
    pub(super) meta: BTreeMap<String, MetaValue>,
    pub(super) tensors: Vec<TensorWrite>,
}

/// An F32 matrix of `rows` rows of [`WIDTH`] values.
pub(super) fn f32_matrix(name: &str, rows: &[f32]) -> TensorWrite {
    let dims = vec![WIDTH as u64, (rows.len() / WIDTH) as u64];
    TensorWrite { name: name.into(), dims, ty: lookup_type(TYPE_F32).unwrap(), data: le_bytes_of(rows) }
}

/// The matrix `name`'s plain values, small enough that no layer saturates.
pub(super) fn plain_values(n_out: usize, seed: usize) -> Vec<f32> {
    pattern(n_out * WIDTH, seed).into_iter().map(|v| v * 0.2).collect()
}

impl Hybrid {
    /// Every matrix from `matrix(name, n_out, seed)`; `tied` leaves out `output.weight`.
    pub(super) fn new(tied: bool, matrix: impl Fn(&str, usize, usize) -> TensorWrite) -> Self {
        let mut meta = BTreeMap::from([("general.architecture".to_string(), meta_str("qwen35"))]);
        let (k_heads, v_heads, d) = DELTA;
        let keys = [
            ("block_count", 2),
            ("embedding_length", WIDTH),
            ("feed_forward_length", WIDTH),
            ("context_length", 16),
            ("full_attention_interval", 2),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", WIDTH / 2),
            ("rope.dimension_count", WIDTH / 2),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", d),
            ("ssm.group_count", k_heads),
            ("ssm.time_step_rank", v_heads),
            ("ssm.inner_size", v_heads * d),
        ];
        meta.extend(keys.map(|(key, v)| (format!("qwen35.{key}"), MetaValue::U32(v as u32))));

        let mut matrices = vec![
            ("token_embd", 16),
            ("blk.0.attn_qkv", 2 * k_heads * d + WIDTH),
            ("blk.0.attn_gate", WIDTH),
            ("blk.0.ssm_beta", v_heads),
            ("blk.0.ssm_alpha", v_heads),
            ("blk.0.ssm_out", WIDTH),
            ("blk.1.attn_q", 2 * WIDTH),
            ("blk.1.attn_k", WIDTH / 2),
            ("blk.1.attn_v", WIDTH / 2),
            ("blk.1.attn_output", WIDTH),
        ];
        for name in ["blk.0.ffn_gate", "blk.0.ffn_up", "blk.0.ffn_down", "blk.1.ffn_gate", "blk.1.ffn_up", "blk.1.ffn_down"] {
            matrices.push((name, WIDTH));
        }
        if !tied {
            matrices.push(("output", 16));
        }
        let mut tensors: Vec<_> =
            matrices.iter().enumerate().map(|(seed, &(name, n_out))| matrix(&format!("{name}.weight"), n_out, seed + 1)).collect();
        let conv = pattern(4 * (2 * k_heads * d + WIDTH), 99);
        let conv = TensorWrite { dims: vec![4, conv.len() as u64 / 4], ..f32_matrix("blk.0.ssm_conv1d.weight", &conv) };
        tensors.extend([
            conv,
            f32_write("blk.0.ssm_dt.bias", vec![v_heads as u64], 0.5),
            f32_write("blk.0.ssm_a", vec![v_heads as u64], -1.0),
            ones_write("blk.0.ssm_norm.weight", vec![d as u64]),
            ones_write("blk.1.attn_q_norm.weight", vec![WIDTH as u64 / 2]),
            ones_write("blk.1.attn_k_norm.weight", vec![WIDTH as u64 / 2]),
        ]);
        for norm in ["output_norm", "blk.0.attn_norm", "blk.0.post_attention_norm", "blk.1.attn_norm", "blk.1.post_attention_norm"] {
            tensors.push(ones_write(&format!("{norm}.weight"), vec![WIDTH as u64]));
        }
        Self { meta, tensors }
    }

    /// The F32 toy of [`plain_values`].
    pub(super) fn plain(tied: bool) -> Self {
        Self::new(tied, |name, n_out, seed| f32_matrix(name, &plain_values(n_out, seed)))
    }

    /// The toy with every matrix in blocks of `ty`.
    pub(super) fn quantized(ty: u32) -> Self {
        let info = lookup_type(ty).unwrap();
        Self::new(false, |name, n_out, seed| TensorWrite {
            ty: info,
            data: synthetic_blocks(ty, n_out * WIDTH / info.block_elems, seed as u32).unwrap(),
            dims: vec![WIDTH as u64, n_out as u64],
            name: name.into(),
        })
    }

    pub(super) fn load(&self, adapter: Option<&LoraAdapter>) -> anyhow::Result<Box<dyn Model>> {
        let file = GgufFile::from_bytes("hybrid.gguf", write_gguf(&self.meta, &self.tensors)?)?;
        load_model_with(&file, Arc::new(CpuBackend), adapter)
    }

    /// [`Self::load`] as `BfiEngine` does it, for 8 tokens.
    pub(super) fn stream(&self, adapter: Option<&LoraAdapter>) -> anyhow::Result<crate::Session> {
        crate::test_fixtures::stream_session(&write_gguf(&self.meta, &self.tensors)?, adapter, 8)
    }

    pub(super) fn tensor(&mut self, name: &str) -> &mut TensorWrite {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap()
    }
}
