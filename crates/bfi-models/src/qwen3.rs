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
use crate::dense::{Act, DenseWeights, LayerDims, QkNorm};
use crate::kv_plan::{KvShape, KvValues, SequenceShape};
use crate::state::{Logits, SeqState, StateLayout};
use crate::lora::LoraAdapter;
#[cfg(any(test, feature = "webgpu"))]
use crate::lora::StreamMerge;
use crate::step_memory::{Products, StepMemory, Values};
use crate::streamed::{Assemble, StreamContext, StreamedConfig, Take};
use crate::rope_scaling::RopeScaling;
use crate::tutil;
use crate::weights::{check_in_out, refuse_biases, WeightSource};

mod config;
pub(crate) use config::{parse_attention_config, MAX_CONTEXT};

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
    /// Values of one key row in the cache; of a query head too, except under `crate::mla`.
    pub(crate) head_dim: usize,
    pub(crate) kv_values: KvValues,
    pub(crate) rms_eps: f32,
    pub(crate) rope_freq_base: f32,
    pub(crate) rope_scaling: RopeScaling,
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

    fn kv_shape(&self, header: &ModelHeader) -> anyhow::Result<KvShape> {
        Ok(dense_config(header)?.kv_shape())
    }

    fn sequence_shape(&self, header: &ModelHeader) -> anyhow::Result<SequenceShape> {
        Ok(dense_config(header)?.sequence_shape())
    }

    fn step_memory(&self, header: &ModelHeader, kv: DType) -> anyhow::Result<StepMemory> {
        let cfg = dense_config(header)?;
        let (dims, products) = (cfg.layer_dims(), Products::of(header, cfg.n_layer));
        let n_embd = cfg.n_embd as Values;
        let attention = products.heads_attention(n_embd, dims.q_out() as Values, dims.kv_out() as Values, false);
        let ffn = products.dense_ffn(n_embd, cfg.n_ff as Values, Act::SwiGlu, false, false);
        Ok(StepMemory::of(attention, ffn, &cfg, kv))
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

/// The qwen3 config, refusing any bias (no layer here adds one) and the MoE variant (dense
/// qwen3 only). Every qwen3 load — the file one above, the streaming CPU one and the
/// GPU-resident one — starts here.
pub(crate) fn dense_config(header: &ModelHeader) -> anyhow::Result<Qwen3Config> {
    refuse_biases(header, ARCH_NAME, |_| false)?;
    let cfg = parse_attention_config(header, ARCH_NAME)?;
    if let Some(n) = header.arch_u64("expert_count") {
        ensure!(
            n == 0,
            "qwen3moe (expert_count={n}) is not implemented; dense qwen3 only"
        );
    }
    Ok(cfg)
}

/// [`dense_config`] of a streamed header, refusing any architecture the WebGPU engine does not
/// accept ([`crate::streamed`]). `engine` names the loader in the refusal.
#[cfg(any(test, feature = "webgpu"))]
pub(crate) fn streamed_dense_config(header: &ModelHeader, engine: &str) -> anyhow::Result<Qwen3Config> {
    crate::streamed::accepted(header, crate::StreamBackend::WebGpu, engine)?;
    dense_config(header)
}

/// Everything the GPU-resident loader (`qwen3_resident`) opens before any weight byte
/// arrives: the [`streamed_dense_config`] for `engine`, then `adapter` checked against
/// `header` ([`StreamMerge::for_base`], as the CPU loader does: architecture, targets,
/// shapes; a refusal stays a downcastable [`crate::lora::LoraError`]).
#[cfg(any(test, feature = "webgpu"))]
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
    /// Serve at most `n_ctx` tokens (the KV cache a [`SeqState`] allocates), never more
    /// than the trained context. RoPE keeps the trained context (`rope_scaling` holds it).
    pub(crate) fn cap_context(&mut self, n_ctx: usize) {
        self.n_ctx = n_ctx.min(self.n_ctx).max(1);
    }

    /// Allocate the KV cache as `dtype` (F32 when a head row is not whole blocks of it).
    pub(crate) fn set_kv_dtype(&mut self, dtype: DType) {
        self.kv_dtype = crate::kv_cache::effective(dtype, self.head_dim);
    }

    pub(crate) fn layer_dims(&self) -> LayerDims {
        LayerDims::new(self.n_embd, self.n_ff, self.n_head, self.n_head_kv, self.head_dim)
    }

    /// The KV-relevant shape, for [`crate::kv_plan`].
    pub(crate) fn kv_shape(&self) -> KvShape {
        KvShape {
            n_layer: self.n_layer,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            values: self.kv_values,
            trained_ctx: self.n_ctx,
        }
    }

    /// `token_embd.weight` checked against `[n_vocab, n_embd]` (`[n_embd]` for one token); sets
    /// `n_vocab` from it.
    pub(crate) fn checked_embedding(&mut self, mut tok_embd: Tensor) -> anyhow::Result<Tensor> {
        if tok_embd.shape.len() == 1 {
            tok_embd.shape.insert(0, 1);
        }
        ensure!(
            tok_embd.shape.len() >= 2,
            "token_embd.weight expected [n_vocab, n_embd], got {:?}",
            tok_embd.shape
        );
        self.n_vocab = tok_embd.shape[0];
        ensure!(
            tok_embd.shape[1] == self.n_embd,
            "token_embd n_embd {} != embedding_length {}",
            tok_embd.shape[1],
            self.n_embd
        );
        Ok(tok_embd)
    }

    /// An untied `output.weight` is `[n_vocab, n_embd]`.
    pub(crate) fn check_output(&self, output: Option<&Tensor>) -> anyhow::Result<()> {
        if let Some(out) = output {
            check_in_out(out, self.n_embd, self.n_vocab, 0, "output").map_err(|e| anyhow!("output.weight: {e}"))?;
        }
        Ok(())
    }

    /// RoPE over this config's heads at `freq_base`, scaled as the header asks.
    pub(crate) fn rope_params(&self, freq_base: f32, neox: bool) -> RopeParams {
        self.rope_scaling.params(freq_base, self.head_dim, self.n_rot, neox)
    }

    /// The one RoPE of every layer of a qwen model, on the CPU and the GPU.
    pub(crate) fn rope(&self) -> RopeParams {
        // llama.cpp `llama_model_rope_type`: QWEN3 → LLAMA_ROPE_TYPE_NEOX.
        self.rope_params(self.rope_freq_base, true)
    }

    /// The output head over `x`: RMS `norm` at this config's epsilon, then `lm_head`.
    pub(crate) fn head(&self, b: &dyn Backend, x: &Tensor, norm: &Tensor, lm_head: &Tensor) -> anyhow::Result<Vec<Logits>> {
        decoder::norm_head(b, x, norm, self.rms_eps, lm_head, self.n_vocab)
    }

    /// The KV-only state a dense model of this config allocates (no recurrent layers):
    /// qwen3 and every `crate::family` model.
    pub(crate) fn state_layout(&self) -> StateLayout {
        StateLayout {
            n_layer: self.n_layer,
            n_ctx: self.n_ctx,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            kv_values: self.kv_values,
            n_recurrent: 0,
            recurrent_shape: [0, 0, 0],
            kv_dtype: self.kv_dtype,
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
    let tok_embd = cfg.checked_embedding(require("token_embd.weight")?)?;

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
    cfg.check_output(output.as_ref())?;

    let rope = cfg.rope();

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

impl StreamedConfig for Qwen3Config {
    fn context(&mut self) -> StreamContext<'_> {
        StreamContext::Attention(self)
    }
}

impl Assemble for Qwen3Config {
    type Built = Qwen3Model;

    fn assemble(self, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<Qwen3Model> {
        assemble(self, backend, take)
    }
}

impl Decoder for Qwen3Model {
    fn hidden(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> anyhow::Result<Tensor> {
        let b = self.backend.as_ref();
        let mut x = decoder::begin_step(b, &self.tok_embd, tokens, pos, state, self.cfg.n_ctx)?;
        let t = tokens.len();

        let cfg = &self.cfg;
        let dims = cfg.layer_dims();
        let eps = cfg.rms_eps;
        let mut spare = Vec::new();

        for (i, layer) in self.layers.iter().enumerate() {
            let h = b.rms_norm(&x, &layer.dense.attn_norm, eps)?;
            let [q, k, v]: [Tensor; 3] = b
                .matmul_many(&[&layer.dense.wq, &layer.dense.wk, &layer.dense.wv], &h)?
                .try_into()
                .map_err(|_| anyhow!("matmul_many: expected 3 outputs"))?;
            drop(h);
            // Q/K RMSNorm per head (last dim = head_dim), then classic RoPE.
            let norm = QkNorm { q: &layer.q_norm, k: &layer.k_norm, eps };
            let rope = |x: &mut Tensor| b.rope(x, pos, &self.rope);
            let attn = dims.full_attention(b, [q, k, v], norm, rope, state, i)?;
            x = b.matmul_add(&layer.dense.wo, &attn, &x)?;
            drop(attn);
            x = layer.dense.ffn_with(b, &x, eps, Act::SwiGlu, None, &mut spare)?;
        }

        state.n += t;
        Ok(x)
    }

    fn head(&self, x: &Tensor) -> anyhow::Result<Vec<Logits>> {
        let lm_head = decoder::lm_head(&self.output, &self.tok_embd);
        self.cfg.head(self.backend.as_ref(), x, &self.output_norm, lm_head)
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
    fn embeds(&self) -> bool {
        true
    }

    fn state_layout(&self) -> StateLayout {
        self.cfg.state_layout()
    }
}


#[cfg(test)]
mod tests;
