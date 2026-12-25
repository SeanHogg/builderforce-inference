//! qwen3 header parsing and the per-layer shape checks, moved out of qwen3.rs.

use anyhow::ensure;
use bfi_gguf::ModelHeader;

use super::{Qwen3Config, Qwen3Layer};
use crate::dense::LayerDims;
use crate::rope_scaling::RopeScaling;
use crate::weights::arch_usize;

/// The most blocks a header may ask for (llama.cpp's `LLAMA_MAX_LAYERS`): the loaders
/// reserve per block before any tensor is found.
pub(crate) const MAX_BLOCKS: usize = 512;

/// The most values a header's heads may span together, and the longest context it may
/// name: far over any known model, and small enough that the size of a KV cache cannot
/// overflow 64 bits. No tensor's shape bounds a hybrid model without full-attention layers.
pub(crate) const MAX_ATTENTION_WIDTH: usize = 1 << 20;
pub(crate) const MAX_CONTEXT: usize = 1 << 30;

/// The attention / RoPE hyperparameters of a qwen-family header under `arch` — the one
/// parser behind qwen3 (whose config this is), qwen35 (which adds its layer kinds) and the
/// dense families, so what no loader may accept is refused here.
pub(crate) fn parse_attention_config(h: &ModelHeader, arch: &str) -> anyhow::Result<Qwen3Config> {
    crate::hadamard::check_architecture(h, arch)?;
    let n_layer = arch_usize(h, arch, "block_count")?;
    ensure!((1..=MAX_BLOCKS).contains(&n_layer), "{arch}.block_count {n_layer} is not in 1..={MAX_BLOCKS}");
    let n_embd = arch_usize(h, arch, "embedding_length")?;
    let n_ff = arch_usize(h, arch, "feed_forward_length")?;
    let n_ctx = arch_usize(h, arch, "context_length")?;
    let n_head = arch_usize(h, arch, "attention.head_count")?;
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
    ensure!(
        n_head.checked_mul(head_dim).is_some_and(|width| width <= MAX_ATTENTION_WIDTH),
        "{arch}: {n_head} heads of {head_dim} are wider than {MAX_ATTENTION_WIDTH}"
    );
    ensure!(n_ctx <= MAX_CONTEXT, "{arch}.context_length {n_ctx} is over {MAX_CONTEXT}");
    let rms_eps = h
        .arch_f64("attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6) as f32;
    let rope_freq_base = h.arch_f64("rope.freq_base").unwrap_or(1_000_000.0) as f32;
    let n_rot = h
        .arch_u64("rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    let rope_scaling = RopeScaling::parse(h, arch, n_ctx)?;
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
        rope_scaling,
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
