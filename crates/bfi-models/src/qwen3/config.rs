//! qwen3 header parsing and the per-layer shape checks, moved out of qwen3.rs.

use anyhow::ensure;
use bfi_gguf::ModelHeader;

use super::{Qwen3Config, Qwen3Layer, ARCH_NAME};
use crate::dense::LayerDims;
use crate::weights::arch_usize;

pub(crate) fn parse_config(h: &ModelHeader) -> anyhow::Result<Qwen3Config> {
    let n_layer = arch_usize(h, ARCH_NAME, "block_count")?;
    let n_embd = arch_usize(h, ARCH_NAME, "embedding_length")?;
    let n_ff = arch_usize(h, ARCH_NAME, "feed_forward_length")?;
    let n_ctx = arch_usize(h, ARCH_NAME, "context_length")?;
    let n_head = arch_usize(h, ARCH_NAME, "attention.head_count")?;
    let n_head_kv = h
        .arch_u64("attention.head_count_kv")
        .map(|v| v as usize)
        .unwrap_or(n_head);
    ensure!(n_head > 0 && n_head_kv > 0, "head counts must be > 0");
    ensure!(
        n_head % n_head_kv == 0,
        "GQA: n_head {n_head} % n_head_kv {n_head_kv} != 0"
    );
    // Qwen3 head_dim is `attention.key_length` (often 128), NOT n_embd/n_head.
    let head_dim = h
        .arch_u64("attention.key_length")
        .map(|v| v as usize)
        .unwrap_or_else(|| n_embd / n_head);
    ensure!(head_dim > 0, "head_dim must be > 0");
    let rms_eps = h
        .arch_f64("attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6) as f32;
    let rope_freq_base = h.arch_f64("rope.freq_base").unwrap_or(1_000_000.0) as f32;
    let n_rot = h
        .arch_u64("rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    Ok(Qwen3Config {
        n_layer,
        n_embd,
        n_ff,
        n_vocab: 0,
        n_ctx,
        n_head,
        n_head_kv,
        head_dim,
        rms_eps,
        rope_freq_base,
        n_rot,
        kv_dtype: crate::kv_cache::effective(crate::kv_cache::kv_dtype(), head_dim),
    })
}

impl Qwen3Layer {
    pub(super) fn checked(self, cfg: &Qwen3Config, i: usize) -> anyhow::Result<Self> {
        let dims = LayerDims::new(cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        self.dense.check(&dims, i)?;
        dims.check_qk_norm(&self.q_norm, &self.k_norm, i)?;
        Ok(self)
    }
}
