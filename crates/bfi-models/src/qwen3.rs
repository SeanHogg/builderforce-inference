//! qwen3: dense Transformer, all full attention, Q/K-norm per head, GQA, SwiGLU.
//!
//! M2 correctness baseline (Qwen3-0.6B / 1.7B). Tensor names follow llama.cpp
//! GGUF (`blk.{i}.attn_q_norm.weight`, …).

use std::sync::Arc;

use anyhow::{anyhow, ensure};
use bfi_core::{Backend, DType, RopeParams, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use crate::arch::{ArchReg, Architecture, Model};
use crate::decoder::{self, Decoder};
use crate::dense::{DenseWeights, LayerDims, QkNorm};
use crate::state::{Logits, SeqState, StateLayout};
use crate::lora::{LoraAdapter, StreamMerge};
use crate::tutil;
use crate::weights::{check_in_out, WeightSource};

mod config;
pub(crate) use config::parse_attention_config;

pub const ARCH_NAME: &str = "qwen3";

pub struct Qwen3Arch;

pub static QWEN3: Qwen3Arch = Qwen3Arch;

inventory::submit! {
    ArchReg(&QWEN3)
}

pub(crate) struct Qwen3Config {
    pub(crate) n_layer: usize,
    pub(crate) n_embd: usize,
    pub(crate) n_ff: usize,
    pub(crate) n_vocab: usize,
    pub(crate) n_ctx: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rms_eps: f32,
    pub(crate) rope_freq_base: f32,
    pub(crate) n_rot: usize,
    /// The KV cache type a [`SeqState`] allocates (`crate::kv_cache`).
    pub(crate) kv_dtype: DType,
}

struct Qwen3Layer {
    dense: DenseWeights,
    q_norm: Tensor,
    k_norm: Tensor,
}

pub(crate) struct Qwen3Model {
    backend: Arc<dyn Backend>,
    cfg: Qwen3Config,
    rope: RopeParams,
    tok_embd: Tensor,
    output_norm: Tensor,
    /// `None` = tied to `tok_embd` (Qwen3-0.6B, Bonsai 1.7B / 4B).
    output: Option<Tensor>,
    layers: Vec<Qwen3Layer>,
}

impl Architecture for Qwen3Arch {
    fn name(&self) -> &'static str {
        ARCH_NAME
    }

    fn load_gguf_adapted(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
        adapter: Option<&LoraAdapter>,
    ) -> anyhow::Result<Box<dyn Model>> {
        let cfg = dense_config(file.header())?;
        let src = WeightSource::new(file, adapter);
        let model = assemble(cfg, backend, |b, name| match file.header().tensor(name) {
            Ok(_) => src.load(b, name).map(Some),
            Err(_) => Ok(None),
        })?;
        Ok(Box::new(model))
    }
}

/// The qwen3 config, refusing the MoE variant (dense qwen3 only). Every loader — the
/// file one above, the streaming CPU one (`qwen3_stream`) and the GPU-resident one —
/// starts here.
pub(crate) fn dense_config(header: &ModelHeader) -> anyhow::Result<Qwen3Config> {
    let cfg = parse_attention_config(header, ARCH_NAME)?;
    if let Some(n) = header.arch_u64("expert_count") {
        ensure!(
            n == 0,
            "qwen3moe (expert_count={n}) is not implemented; dense qwen3 only"
        );
    }
    Ok(cfg)
}

/// [`dense_config`] of a streamed header, refusing any architecture but qwen3 — the
/// check both streaming loaders (`qwen3_stream` on the `engine` "browser engine",
/// `qwen3_resident` on the "WebGPU engine") start with.
pub(crate) fn streamed_dense_config(header: &ModelHeader, engine: &str) -> anyhow::Result<Qwen3Config> {
    let arch = header
        .architecture()
        .ok_or_else(|| anyhow!("GGUF missing metadata key general.architecture"))?;
    ensure!(
        arch == ARCH_NAME,
        "architecture '{arch}' is not supported by the {engine} (qwen3 only)"
    );
    dense_config(header)
}

/// Everything a streaming qwen3 loader opens before any weight byte arrives — the ONE
/// adapter-attach path both streaming loaders (`qwen3_stream`, `qwen3_resident`) run: the
/// [`streamed_dense_config`] for `engine`, then `adapter` checked against `header`
/// ([`StreamMerge::for_base`]: architecture, targets, shapes; a refusal stays a
/// downcastable [`crate::lora::LoraError`]). Each loader keeps only how it places a tensor.
pub(crate) fn streamed_base(
    header: &ModelHeader,
    engine: &str,
    adapter: Option<Arc<LoraAdapter>>,
) -> anyhow::Result<(Qwen3Config, Option<StreamMerge>)> {
    let cfg = streamed_dense_config(header, engine)?;
    let merge = StreamMerge::for_base(adapter, header)?;
    Ok((cfg, merge))
}

impl Qwen3Config {
    /// The KV-relevant shape, for [`crate::kv_plan`].
    pub(crate) fn kv_shape(&self) -> crate::kv_plan::KvShape {
        crate::kv_plan::KvShape {
            n_layer: self.n_layer,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            trained_ctx: self.n_ctx,
        }
    }
}

/// Build the model from named weights. `take(backend, name)` yields `Ok(None)` for a
/// tensor the GGUF does not carry; only `output.weight` may be absent (the lm_head is
/// then tied to `token_embd.weight`, shared rather than copied).
pub(crate) fn assemble(
    mut cfg: Qwen3Config,
    backend: Arc<dyn Backend>,
    mut take: impl FnMut(&dyn Backend, &str) -> anyhow::Result<Option<Tensor>>,
) -> anyhow::Result<Qwen3Model> {
    let mut require = |name: &str| -> anyhow::Result<Tensor> {
        take(backend.as_ref(), name)?.ok_or_else(|| anyhow!("missing tensor {name}"))
    };
    let tok_embd = require("token_embd.weight")?;
    ensure!(
        tok_embd.shape.len() >= 2,
        "token_embd.weight expected [n_vocab, n_embd], got {:?}",
        tok_embd.shape
    );
    cfg.n_vocab = tok_embd.shape[0];
    ensure!(
        tok_embd.shape[1] == cfg.n_embd,
        "token_embd n_embd {} != embedding_length {}",
        tok_embd.shape[1],
        cfg.n_embd
    );

    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let layer = Qwen3Layer {
            dense: DenseWeights::load(i, &mut require)?,
            q_norm: require(&format!("blk.{i}.attn_q_norm.weight"))?,
            k_norm: require(&format!("blk.{i}.attn_k_norm.weight"))?,
        };
        layers.push(layer.checked(&cfg, i)?);
    }

    let output_norm = require("output_norm.weight")?;
    let output = take(backend.as_ref(), "output.weight")?;
    if let Some(out) = &output {
        check_in_out(out, cfg.n_embd, cfg.n_vocab, 0, "output")
            .map_err(|e| anyhow!("output.weight: {e}"))?;
    }

    let rope = RopeParams {
        n_dims: cfg.head_dim,
        n_ctx: cfg.n_ctx,
        freq_base: cfg.rope_freq_base,
        freq_scale: 1.0,
        ext_factor: 0.0,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        n_rot: cfg.n_rot,
        sections: None,
        // llama.cpp `llama_model_rope_type`: QWEN3 → LLAMA_ROPE_TYPE_NEOX.
        neox: true,
    };

    Ok(Qwen3Model {
        backend,
        cfg,
        rope,
        tok_embd,
        output_norm,
        output,
        layers,
    })
}

impl Qwen3Model {
    /// Serve at most `n_ctx` tokens (the KV cache a [`SeqState`] allocates), never more
    /// than the trained context. RoPE keeps the trained context.
    pub(crate) fn cap_context(&mut self, n_ctx: usize) {
        self.cfg.n_ctx = n_ctx.min(self.cfg.n_ctx).max(1);
    }

    /// Allocate the KV cache as `dtype` (F32 when a head row is not whole blocks of it).
    pub(crate) fn set_kv_dtype(&mut self, dtype: DType) {
        self.cfg.kv_dtype = crate::kv_cache::effective(dtype, self.cfg.head_dim);
    }

    /// The lm_head: `output.weight`, or the token embedding when tied.
    fn lm_head(&self) -> &Tensor {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }

}

impl Decoder for Qwen3Model {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let b = self.backend.as_ref();
        let mut x = decoder::embed_step(b, &self.tok_embd, tokens, pos, state.n, self.cfg.n_ctx)?;
        let t = tokens.len();

        let cfg = &self.cfg;
        let dims = LayerDims::new(cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let eps = cfg.rms_eps;

        for (i, layer) in self.layers.iter().enumerate() {
            let h = b.rms_norm(&x, &layer.dense.attn_norm, eps)?;
            let [q, k, v]: [Tensor; 3] = b
                .matmul_many(&[&layer.dense.wq, &layer.dense.wk, &layer.dense.wv], &h)?
                .try_into()
                .map_err(|_| anyhow!("matmul_many: expected 3 outputs"))?;
            // Q/K RMSNorm per head (last dim = head_dim), then classic RoPE.
            let norm = QkNorm { q: &layer.q_norm, k: &layer.k_norm, eps };
            let rope = |x: &mut Tensor| b.rope(x, pos, &self.rope);
            let attn = dims.full_attention(b, [q, k, v], norm, rope, state, i)?;
            x = b.matmul_add(&layer.dense.wo, &attn, &x)?;
            x = layer.dense.ffn(b, &x, eps)?;
        }

        state.n += t;
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let (b, cfg) = (self.backend.as_ref(), &self.cfg);
        decoder::norm_head(b, x, &self.output_norm, cfg.rms_eps, self.lm_head(), cfg.n_vocab)
    }
}

impl Model for Qwen3Model {
    fn architecture(&self) -> &'static str {
        ARCH_NAME
    }
    fn n_layer(&self) -> usize {
        self.cfg.n_layer
    }
    fn n_embd(&self) -> usize {
        self.cfg.n_embd
    }
    fn n_vocab(&self) -> usize {
        self.cfg.n_vocab
    }
    fn n_ctx(&self) -> usize {
        self.cfg.n_ctx
    }
    fn n_head(&self) -> usize {
        self.cfg.n_head
    }
    fn n_head_kv(&self) -> usize {
        self.cfg.n_head_kv
    }
    fn head_dim(&self) -> usize {
        self.cfg.head_dim
    }

    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Logits> {
        decoder::forward_last(self, tokens, pos, state)
    }
    fn decoder(&self) -> Option<&dyn Decoder> {
        Some(self)
    }

    fn embed_last(
        &self,
        tokens: &[u32],
        pos: &[i32],
        state: &mut SeqState,
    ) -> anyhow::Result<Vec<f32>> {
        let x = self.hidden(tokens, pos, state)?;
        let last = tutil::last_row(&x)?;
        let normed = self
            .backend
            .as_ref()
            .rms_norm(&last, &self.output_norm, self.cfg.rms_eps)?;
        let mut v = tutil::as_f32(&normed)?.to_vec();
        ensure!(
            v.len() == self.cfg.n_embd,
            "embed: pooled {} floats, expected n_embd {}",
            v.len(),
            self.cfg.n_embd
        );
        crate::embed::l2_normalise(&mut v);
        Ok(v)
    }

    fn state_layout(&self) -> StateLayout {
        StateLayout {
            n_layer: self.cfg.n_layer,
            n_ctx: self.cfg.n_ctx,
            n_head_kv: self.cfg.n_head_kv,
            head_dim: self.cfg.head_dim,
            n_recurrent: 0,
            recurrent_shape: [0, 0, 0],
            kv_dtype: self.cfg.kv_dtype,
        }
    }
}


#[cfg(test)]
mod tests;
