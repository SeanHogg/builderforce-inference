//! A family's GGUF into a [`DenseModel`]: the tensor names, the fused-tensor splits and
//! the optional norms its [`Family`] entry asks for, every shape checked.

use std::sync::Arc;

use anyhow::anyhow;
use bfi_core::{Backend, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use super::{DenseLayer, DenseModel};
use crate::arch::Model;
use crate::dense::{DenseWeights, LayerDims};
use crate::family::{Family, FamilyConfig, Fused};
use crate::host_ops::split_rows;
use crate::lora::LoraAdapter;
use crate::qwen3::Qwen3Config;
use crate::streamed::{StreamedConfig, Take};
use crate::weights::{refuse_biases, WeightSource};

/// Load `file` as `family`, merging `adapter` (if any) as weights are placed.
pub(crate) fn load(
    family: &Family,
    file: &GgufFile,
    backend: Arc<dyn Backend>,
    adapter: Option<&LoraAdapter>,
) -> anyhow::Result<DenseModel> {
    let h = file.header();
    let cfg = open(family, h)?;
    let src = WeightSource::new(file, adapter);
    assemble(family, cfg, backend, |b, name| match h.tensor(name) {
        Ok(_) if family.fused.splits(name) => src.load_table(b, name).map(Some),
        Ok(_) => src.load(b, name).map(Some),
        Err(_) => Ok(None),
    })
}

/// `h` parsed as `family`, refusing what its forward pass would ignore: how the file load
/// and the streamed one both start.
fn open(family: &Family, h: &ModelHeader) -> anyhow::Result<FamilyConfig> {
    refuse_unread(family, h)?;
    family.parse(h)
}

/// A family's streamed header (a row of `crate::streamed`).
struct Streamed {
    family: &'static Family,
    cfg: FamilyConfig,
}

/// [`load`]'s config and assembly, for a file whose tensors arrive one by one.
pub(crate) fn open_streamed(family: &'static Family, h: &ModelHeader) -> anyhow::Result<Box<dyn StreamedConfig>> {
    Ok(Box::new(Streamed { family, cfg: open(family, h)? }))
}

impl StreamedConfig for Streamed {
    fn attention(&mut self) -> &mut Qwen3Config {
        &mut self.cfg.base
    }

    fn assemble(self: Box<Self>, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<Box<dyn Model>> {
        Ok(Box::new(assemble(self.family, self.cfg, backend, take)?))
    }
}

/// Refuse a file holding a tensor whose effect this forward pass does not run, rather
/// than ignore it and give wrong logits: any bias (no layer here adds one). RoPE frequency
/// factors are refused with the config (`crate::rope_scaling`).
pub(super) fn refuse_unread(family: &Family, h: &ModelHeader) -> anyhow::Result<()> {
    refuse_biases(h, family.name, |_| false)
}

/// Build the model from named weights; `take` yields `Ok(None)` for an absent tensor and
/// only `output.weight` may be absent (tied to `token_embd.weight`).
pub(crate) fn assemble(
    family: &Family,
    mut cfg: FamilyConfig,
    backend: Arc<dyn Backend>,
    mut take: impl FnMut(&dyn Backend, &str) -> anyhow::Result<Option<Tensor>>,
) -> anyhow::Result<DenseModel> {
    let b = Arc::clone(&backend);
    let mut require = |name: &str| -> anyhow::Result<Tensor> {
        take(b.as_ref(), name)?.ok_or_else(|| anyhow!("missing tensor {name}"))
    };
    let tok_embd = cfg.base.checked_embedding(require("token_embd.weight")?)?;
    let c = &cfg.base;
    let dims = LayerDims::new(c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.head_dim);

    let mut layers = Vec::with_capacity(c.n_layer);
    for i in 0..c.n_layer {
        let dense = match family.fused {
            Fused::None => DenseWeights::load(i, &mut require)?,
            Fused::QkvAndGateUp => fused_weights(backend.as_ref(), &dims, i, &mut require)?,
        };
        dense.check(&dims, i)?;
        let mut norm = |name: &str| require(&format!("blk.{i}.{name}.weight"));
        let qk_norm = if family.qk_norm {
            let (q, k) = (norm("attn_q_norm")?, norm("attn_k_norm")?);
            dims.check_qk_norm(&q, &k, i)?;
            Some((q, k))
        } else {
            None
        };
        let post = if family.post_norms {
            Some((norm("post_attention_norm")?, norm("post_ffw_norm")?))
        } else {
            None
        };
        layers.push(DenseLayer { dense, qk_norm, post });
    }

    let output_norm = require("output_norm.weight")?;
    let output = take(backend.as_ref(), "output.weight")?;
    cfg.base.check_output(output.as_ref())?;
    let ropes = (0..cfg.base.n_layer).map(|i| cfg.rope(family, i)).collect();
    Ok(DenseModel { family: *family, backend, cfg, ropes, tok_embd, output_norm, output, layers })
}

/// Phi-3's layer `i`: `attn_qkv` split into Q, K, V rows and `ffn_up` into gate, up rows
/// (llama.cpp `build_phi3`: Q at 0, K at `n_embd`, V after; `ggml_swiglu` silus the first
/// half), the rest by their usual names.
fn fused_weights(
    b: &dyn Backend,
    dims: &LayerDims,
    i: usize,
    mut require: impl FnMut(&str) -> anyhow::Result<Tensor>,
) -> anyhow::Result<DenseWeights> {
    let mut w = |name: &str| require(&format!("blk.{i}.{name}.weight"));
    let attn_norm = w("attn_norm")?;
    let [wq, wk, wv]: [Tensor; 3] = split_rows(b, &w("attn_qkv")?, &[dims.q_out(), dims.kv_out(), dims.kv_out()])
        .map_err(|e| anyhow!("blk.{i}.attn_qkv: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("blk.{i}.attn_qkv: expected 3 parts"))?;
    let wo = w("attn_output")?;
    let ffn_norm = w("ffn_norm")?;
    let [gate, up]: [Tensor; 2] = split_rows(b, &w("ffn_up")?, &[dims.n_ff, dims.n_ff])
        .map_err(|e| anyhow!("blk.{i}.ffn_up: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("blk.{i}.ffn_up: expected 2 parts"))?;
    let down = w("ffn_down")?;
    Ok(DenseWeights { attn_norm, wq, wk, wv, wo, ffn_norm, gate, up, down })
}
