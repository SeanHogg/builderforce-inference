//! A family's GGUF into a [`DenseModel`]: the tensor names, the fused-tensor splits and
//! the optional norms and biases its [`Family`] entry asks for, and each layer's FFN, dense or
//! with experts, every shape checked.

#[cfg(not(target_arch = "wasm32"))]
use std::cell::OnceCell;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context};
use bfi_core::{Backend, Tensor};
use bfi_gguf::{GgufFile, ModelHeader};

use super::{DenseLayer, DenseModel, HeadsAttn, LayerAttn, LayerFfn};
use crate::dense::{AttnWeights, Ffn, LayerDims};
use crate::family::{Family, FamilyConfig, Fused};
use crate::host_ops::split_rows;
use crate::lora::LoraAdapter;
use crate::mla::LatentAttn;
use crate::moe::{ExpertStore, MoeFfn, MoeSpec, ResidentExperts, StoppableExperts};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    arch::no_experts,
    moe::{ExpertBudget, ExpertSizes, ExpertStats, PagedExperts, Room},
};
use crate::qwen3::Qwen3Config;
use crate::streamed::{required, Assemble, AssembleBoxed, StreamContext, StreamedConfig, Take};
use crate::weights::WeightSource;

/// Load `file` as `family`, merging `adapter` (if any) as weights are placed.
pub(crate) fn load(
    family: &Family,
    file: &GgufFile,
    backend: Arc<dyn Backend>,
    adapter: Option<&LoraAdapter>,
) -> anyhow::Result<DenseModel> {
    let cfg = family.parse(file.header())?;
    let src = WeightSource::new(file, adapter);
    let resident = |b: &dyn Backend, spec: &MoeSpec, base: &Qwen3Config| -> anyhow::Result<Arc<dyn ExpertStore>> {
        Ok(Arc::new(ResidentExperts::load(&src, b, spec, base.n_layer, base.n_embd)?))
    };
    assemble(family, cfg, backend, Some(&resident), &mut |b, name| src.optional(b, name))
}

#[cfg(not(target_arch = "wasm32"))]
impl Family {
    /// [`load`] with the experts read when they are needed, through `budget`, and their counters.
    /// A budget they cannot run in is refused before any weight is placed.
    pub(crate) fn load_paged(
        &self,
        file: &GgufFile,
        backend: Arc<dyn Backend>,
        budget: ExpertBudget,
    ) -> anyhow::Result<(DenseModel, Arc<ExpertStats>)> {
        let sizes = ExpertSizes::of(file.header())?.ok_or_else(|| no_experts(self.name))?;
        let room = Room::of(&sizes, budget)?;
        let cfg = self.parse(file.header())?;
        let src = WeightSource::new(file, None);
        let (placer, stats) = (Arc::clone(&backend), OnceCell::new());
        let paged = |_: &dyn Backend, spec: &MoeSpec, base: &Qwen3Config| -> anyhow::Result<Arc<dyn ExpertStore>> {
            let experts = PagedExperts::open(&src, Arc::clone(&placer), spec, (base.n_layer, base.n_embd), &sizes, room.clone())?;
            // Opened once.
            let _ = stats.set(experts.stats());
            Ok(Arc::new(experts))
        };
        let model = assemble(self, cfg, backend, Some(&paged), &mut |b, name| src.optional(b, name))?;
        let stats = stats.get().cloned().ok_or_else(|| no_experts(self.name))?;
        Ok((model, stats))
    }
}

/// Opens the expert weights of a model of this config.
type OpenExperts<'a> = dyn Fn(&dyn Backend, &MoeSpec, &Qwen3Config) -> anyhow::Result<Arc<dyn ExpertStore>> + 'a;

/// A family's streamed header (a row of `crate::streamed`).
struct Streamed {
    family: &'static Family,
    cfg: FamilyConfig,
    /// Given before the assembly, for a model that has some.
    experts: Option<Arc<dyn ExpertStore>>,
}

/// [`load`]'s config and assembly, for a file whose tensors arrive one by one.
pub(crate) fn open_streamed(family: &'static Family, h: &ModelHeader) -> anyhow::Result<Box<dyn AssembleBoxed>> {
    Ok(Box::new(Streamed { family, cfg: family.parse(h)?, experts: None }))
}

impl StreamedConfig for Streamed {
    fn context(&mut self) -> StreamContext<'_> {
        StreamContext::Attention(&mut self.cfg.base)
    }

    fn moe(&self) -> Option<MoeSpec> {
        self.cfg.moe
    }

    fn set_experts(&mut self, experts: Arc<dyn ExpertStore>) {
        self.experts = Some(experts);
    }
}

impl Assemble for Streamed {
    type Built = DenseModel;

    fn assemble(self, backend: Arc<dyn Backend>, take: &mut Take<'_>) -> anyhow::Result<DenseModel> {
        let Self { family, cfg, experts } = self;
        let given = experts.map(|experts| {
            move |_: &dyn Backend, _: &MoeSpec, _: &Qwen3Config| -> anyhow::Result<Arc<dyn ExpertStore>> { Ok(Arc::clone(&experts)) }
        });
        assemble(family, cfg, backend, given.as_ref().map(|open| open as &OpenExperts<'_>), take)
    }
}

/// Build the model from named weights; `take` yields `Ok(None)` for an absent tensor. Only
/// `output.weight` (then tied to `token_embd.weight`) and what the [`Family`] entry calls
/// optional may be absent. `open_experts` opens a MoE family's experts, which are most of the
/// file: last, so that no other tensor is found wrong after them.
pub(crate) fn assemble(
    family: &Family,
    mut cfg: FamilyConfig,
    backend: Arc<dyn Backend>,
    open_experts: Option<&OpenExperts<'_>>,
    take: &mut Take<'_>,
) -> anyhow::Result<DenseModel> {
    let b = backend.as_ref();
    let tok_embd = cfg.base.checked_embedding(required(take, b, "token_embd.weight")?)?;
    let dims = cfg.base.layer_dims();
    let mut layers = Vec::with_capacity(cfg.base.n_layer);
    for i in 0..cfg.base.n_layer {
        layers.push(load_layer(family, &cfg, &dims, i, b, take)?);
    }
    if layers.iter().any(|layer| layer.attn.converted()) {
        eprintln!("bfi: {}: an older file without attn_k_b: that half of attn_kv_b is kept as f32, which takes more memory than the file", family.name);
    }

    let output_norm = required(take, b, "output_norm.weight")?;
    let output = take(b, "output.weight")?;
    cfg.base.check_output(output.as_ref())?;
    let experts = match &cfg.moe {
        Some(spec) => {
            let open = open_experts.with_context(|| format!("{}: this load has no expert weights", family.name))?;
            Some(StoppableExperts::new(open(b, spec, &cfg.base)?))
        }
        None => None,
    };
    let ropes = (0..cfg.base.n_layer).map(|i| cfg.rope(family, i)).collect();
    Ok(DenseModel { family: *family, backend, cfg, ropes, tok_embd, output_norm, output, layers, experts })
}

fn load_layer(
    family: &Family,
    cfg: &FamilyConfig,
    dims: &LayerDims,
    i: usize,
    b: &dyn Backend,
    take: &mut Take<'_>,
) -> anyhow::Result<DenseLayer> {
    let attn = load_attention(family, cfg, dims, i, b, take)?;
    let mut require = |name: &str| required(take, b, name);
    let ffn = match cfg.moe.filter(|spec| spec.is_moe(i)) {
        Some(spec) => LayerFfn::Moe(MoeFfn::load(spec, dims.n_embd, i, family.ffn_norm, &mut require)?),
        None => {
            let ffn = match family.fused {
                Fused::None => Ffn::load(i, family.ffn_norm, &mut require)?,
                Fused::QkvAndGateUp => fused_ffn(b, dims, i, family.ffn_norm, &mut require)?,
            };
            ffn.check(dims, i)?;
            LayerFfn::Dense(ffn)
        }
    };
    let post = if family.post_norms {
        let mut norm = |name: &str| require(&format!("blk.{i}.{name}.weight"));
        Some((norm("post_attention_norm")?, norm("post_ffw_norm")?))
    } else {
        None
    };
    Ok(DenseLayer { attn, ffn, post })
}

/// Layer `i`'s attention, of the kind its config has.
fn load_attention(
    family: &Family,
    cfg: &FamilyConfig,
    dims: &LayerDims,
    i: usize,
    b: &dyn Backend,
    take: &mut Take<'_>,
) -> anyhow::Result<LayerAttn> {
    if let Some(spec) = cfg.latent {
        return Ok(LayerAttn::Latent(LatentAttn::load(spec, i, b, take)?));
    }
    let mut require = |name: &str| required(take, b, name);
    let weights = match family.fused {
        Fused::None => AttnWeights::load(i, &mut require)?,
        Fused::QkvAndGateUp => fused_attention(b, dims, i, &mut require)?,
    };
    weights.check(dims, i)?;
    let qk_norm = if family.qk_norm { load_qk_norm(family, dims, i, b, take)? } else { None };
    let qkv_bias = if family.qkv_bias { load_qkv_bias(dims, i, b, take)? } else { [None, None, None] };
    Ok(LayerAttn::Heads(HeadsAttn { weights, qkv_bias, qk_norm }))
}

/// Layer `i`'s Q and K norms: both, or neither where the family allows it.
fn load_qk_norm(family: &Family, dims: &LayerDims, i: usize, b: &dyn Backend, take: &mut Take<'_>) -> anyhow::Result<Option<(Tensor, Tensor)>> {
    let names = ["attn_q_norm", "attn_k_norm"].map(|name| format!("blk.{i}.{name}.weight"));
    let (q, k) = (take(b, &names[0])?, take(b, &names[1])?);
    if family.qk_norm_optional && q.is_none() && k.is_none() {
        return Ok(None);
    }
    let q = q.with_context(|| format!("missing tensor {}", names[0]))?;
    let k = k.with_context(|| format!("missing tensor {}", names[1]))?;
    dims.check_qk_norm(&q, &k, i)?;
    Ok(Some((q, k)))
}

/// Layer `i`'s Q, K and V biases, those the file has.
fn load_qkv_bias(dims: &LayerDims, i: usize, b: &dyn Backend, take: &mut Take<'_>) -> anyhow::Result<[Option<Tensor>; 3]> {
    let mut bias = |name: &str, len: usize| -> anyhow::Result<Option<Tensor>> {
        let bias = take(b, &format!("blk.{i}.{name}.bias"))?;
        if let Some(bias) = &bias {
            ensure!(bias.n_elems() == len, "blk.{i}.{name}.bias shape {:?} != [{len}]", bias.shape);
        }
        Ok(bias)
    };
    Ok([bias("attn_q", dims.q_out())?, bias("attn_k", dims.kv_out())?, bias("attn_v", dims.kv_out())?])
}

/// Phi-3's attention of layer `i`: `attn_qkv` split into Q, K, V rows (llama.cpp `build_phi3`:
/// Q at 0, K at `n_embd`, V after), the rest by their usual names.
fn fused_attention(
    b: &dyn Backend,
    dims: &LayerDims,
    i: usize,
    mut require: impl FnMut(&str) -> anyhow::Result<Tensor>,
) -> anyhow::Result<AttnWeights> {
    let mut w = |name: &str| require(&format!("blk.{i}.{name}.weight"));
    let norm = w("attn_norm")?;
    let [wq, wk, wv]: [Tensor; 3] = split_rows(b, &w("attn_qkv")?, &dims.qkv_parts(dims.q_out()).1.map(|(_, rows)| rows))
        .map_err(|e| anyhow!("blk.{i}.attn_qkv: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("blk.{i}.attn_qkv: expected 3 parts"))?;
    let wo = w("attn_output")?;
    Ok(AttnWeights { norm, wq, wk, wv, wo })
}

/// Phi-3's FFN of layer `i`: `ffn_up` split into gate, up rows (`ggml_swiglu` silus the first
/// half).
fn fused_ffn(
    b: &dyn Backend,
    dims: &LayerDims,
    i: usize,
    norm: &str,
    mut require: impl FnMut(&str) -> anyhow::Result<Tensor>,
) -> anyhow::Result<Ffn<Tensor>> {
    let mut w = |name: &str| require(&format!("blk.{i}.{name}.weight"));
    let norm = w(norm)?;
    let [gate, up]: [Tensor; 2] = split_rows(b, &w("ffn_up")?, &[dims.n_ff, dims.n_ff])
        .map_err(|e| anyhow!("blk.{i}.ffn_up: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("blk.{i}.ffn_up: expected 2 parts"))?;
    let down = w("ffn_down")?;
    Ok(Ffn { norm, gate, up, down, folds: [None, None] })
}
