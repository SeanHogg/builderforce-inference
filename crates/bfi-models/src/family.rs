//! The decoder-only families (llama — which Mistral GGUFs also use —, gemma3, phi3, and with
//! mixture-of-experts layers qwen3moe, glm4moe and deepseek2) as DATA: one [`Family`] per
//! `general.architecture`, read by the one config-driven model in [`crate::dense_model`]. A
//! family differs from another only by these fields; none of them has its own forward pass.
//! Entries and their registration: [`registry`].
//!
//! qwen3 keeps its own module (`crate::qwen3`): its streaming and GPU-resident loaders and
//! the LoRA path build on `Qwen3Config` / `qwen3::assemble`. It runs the same attention
//! block ([`crate::dense::LayerDims::attend`]) and FFN, and a test pins that a family entry
//! with qwen3's settings gives bit-identical logits (`lib_family_tests.rs`).

use anyhow::{anyhow, ensure};
use bfi_core::{DType, RopeParams};
use bfi_gguf::{MetaValue, ModelHeader};

use crate::dense::Act;
use crate::host_ops;
use crate::layer_kinds::{is_mtp_name, run_layers, trunk_layers};
use crate::mla::{self, LatentRules, LatentSpec};
use crate::moe::{MoeRules, MoeSpec, SelectionBias};
use crate::qwen3::{parse_attention_config, Qwen3Config};
use crate::step_memory::{FfnRows, Products, StepMemory, Values};
use crate::weights::refuse_biases;

pub(crate) mod registry;

/// How a family's GGUF stores the Q/K/V and gate/up projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fused {
    /// `attn_q` / `attn_k` / `attn_v` and `ffn_gate` / `ffn_up`, one tensor each.
    None,
    /// Phi-3: `attn_qkv` (Q rows, then K, then V) and `ffn_up` (gate rows, then up).
    QkvAndGateUp,
}

impl Fused {
    /// Whether the loader splits tensor `name` into several weights.
    pub(crate) fn splits(self, name: &str) -> bool {
        self == Fused::QkvAndGateUp && (name.ends_with(".attn_qkv.weight") || name.ends_with(".ffn_up.weight"))
    }
}

/// Which layers attend over a sliding window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwaLayers {
    /// No layer (llama.cpp also runs Phi-3 without its window: `n_swa` is reset to 0).
    None,
    /// Layer `il` is local unless `il % n == n - 1` (gemma3: 5 local, 1 global).
    AllButEveryNth(usize),
}

/// The softmax scale of `q·k`. Attention applies `1/√head_dim`; a family whose graph uses
/// another scale has Q pre-multiplied by the ratio ([`FamilyConfig::q_scale`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueryScale {
    /// `1/√head_dim` (llama, phi3, qwen3).
    HeadDim,
    /// `1/√(n_embd/n_head)` (integer division) for the models with one of these layer
    /// counts, `1/√head_dim` otherwise: llama.cpp's gemma3 sets `f_attention_scale` this
    /// way for its 27B type (62 layers, `5376/32 = 168` vs head_dim 128).
    EmbdPerHeadAtLayers(&'static [usize]),
}

impl QueryScale {
    /// The factor Q is multiplied by so attention's `1/√head_dim` gives this scale; `None`
    /// when it is `1/√head_dim` already (Q untouched, bit for bit).
    pub(crate) fn q_factor(&self, n_layer: usize, n_embd: usize, n_head: usize, head_dim: usize) -> Option<f32> {
        match *self {
            QueryScale::HeadDim => None,
            QueryScale::EmbdPerHeadAtLayers(layers) => {
                let per_head = n_embd / n_head.max(1);
                (layers.contains(&n_layer) && per_head != head_dim && per_head > 0)
                    .then(|| (head_dim as f32).sqrt() / (per_head as f32).sqrt())
            }
        }
    }
}

/// How a family's layers attend.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FamilyAttention {
    /// Each head, or group of heads, has keys and values of its own.
    Heads,
    /// Every head reads one compressed row a position ([`crate::mla`]). [`Family::qk_norm`],
    /// [`Family::qkv_bias`], [`Family::fused`], [`Family::swa`] and [`Family::query_scale`] say
    /// nothing of it.
    Latent(LatentRules),
}

impl FamilyAttention {
    /// Whether the loader splits tensor `name` into several weights.
    pub(crate) fn splits(&self, name: &str) -> bool {
        matches!(self, FamilyAttention::Latent(_)) && mla::is_stack(name)
    }

    /// Whether `h` has a tensor the loader keeps a part of as F32, whatever its type.
    pub(crate) fn widens(&self, h: &ModelHeader) -> bool {
        matches!(self, FamilyAttention::Latent(_)) && h.tensors.iter().any(|t| mla::holds_both(&t.name))
    }
}

/// One dense family. Every field is a fact llama.cpp's graph for the architecture encodes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Family {
    /// `general.architecture`.
    pub(crate) name: &'static str,
    /// RoPE pairs `i` with `i + n_rot/2` (NEOX) rather than `i + 1` (llama NORM).
    pub(crate) neox: bool,
    pub(crate) act: Act,
    /// Per-head Q/K RMS norm (`attn_q_norm` / `attn_k_norm`).
    pub(crate) qk_norm: bool,
    /// With [`Self::qk_norm`]: a file may leave both norms out (some glm4moe sizes do).
    pub(crate) qk_norm_optional: bool,
    /// Q, K and V have `attn_{q,k,v}.bias` added, those of them the file has.
    pub(crate) qkv_bias: bool,
    /// The name of the FFN's pre-norm: `ffn_norm`, or `post_attention_norm` where a family
    /// without [`Self::post_norms`] calls it that.
    pub(crate) ffn_norm: &'static str,
    /// Sandwich norms on each block's output (`post_attention_norm`, `post_ffw_norm`).
    pub(crate) post_norms: bool,
    /// Token embeddings scaled by `√n_embd` (gemma).
    pub(crate) embed_scale: bool,
    pub(crate) fused: Fused,
    pub(crate) swa: SwaLayers,
    /// `rope.freq_base` when the header has none.
    pub(crate) default_rope_base: f32,
    /// The local (sliding-window) layers' RoPE base when the header has no
    /// `rope.freq_base_swa` (gemma3: 10 000).
    pub(crate) swa_rope_base: f32,
    pub(crate) query_scale: QueryScale,
    /// How the layers with experts route; `None` for a dense family. Experts are SwiGLU and
    /// have no post norm, so a family with them has [`Act::SwiGlu`] and no [`Self::post_norms`].
    pub(crate) moe: Option<MoeRules>,
    pub(crate) attention: FamilyAttention,
}

/// A family's header, parsed: the shared attention config plus what the family adds.
pub(crate) struct FamilyConfig {
    pub(crate) base: Qwen3Config,
    /// The sliding window of the local layers (`{arch}.attention.sliding_window`).
    pub(crate) window: Option<usize>,
    /// Per layer: attends over `window` only.
    pub(crate) local: Vec<bool>,
    /// RoPE base of the local layers (`rope.freq_base_swa`, else [`Family::swa_rope_base`]).
    pub(crate) swa_rope_base: f32,
    /// `c` of the final logit soft cap `c · tanh(x / c)` (`final_logit_softcapping`).
    pub(crate) logit_softcap: Option<f32>,
    /// Q's pre-attention factor under [`Family::query_scale`] (`None` = untouched).
    pub(crate) q_scale: Option<f32>,
    /// The experts of a [`Family::moe`] family.
    pub(crate) moe: Option<MoeSpec>,
    /// The attention of a [`FamilyAttention::Latent`] family, whose cache row is `base`'s head.
    pub(crate) latent: Option<LatentSpec>,
}

impl Family {
    /// Parse `h` (whose `general.architecture` is this family) into its config, first
    /// refusing what the forward pass would ignore and so give wrong logits: any bias the
    /// family does not add. RoPE frequency factors are refused with the config
    /// (`crate::rope_scaling`). `base.n_layer` counts the blocks that run, without MTP ones.
    pub(crate) fn parse(&self, h: &ModelHeader) -> anyhow::Result<FamilyConfig> {
        let trunk = trunk_layers(h, self.name);
        refuse_biases(h, self.name, |name| is_mtp_name(name, trunk) || self.adds_bias(name))?;
        let mut base = parse_attention_config(h, self.name)?;
        base.n_layer = run_layers(h, self.name, base.n_layer)?;
        if h.arch_f64("rope.freq_base").is_none() {
            base.rope_freq_base = self.default_rope_base;
        }
        self.refuse_rope(h, &base)?;
        let latent = match &self.attention {
            FamilyAttention::Heads => None,
            FamilyAttention::Latent(rules) => Some(LatentSpec::parse(h, self.name, rules, &base)?),
        };
        if let Some(spec) = &latent {
            spec.set_cache(&mut base);
        }
        let moe = match &self.moe {
            Some(rules) => MoeSpec::of(h, self.name, rules, base.n_ff, base.n_layer)?,
            None => {
                let n = h.arch_u64("expert_count").unwrap_or(0);
                ensure!(n == 0, "{} with experts (expert_count={n}) is not implemented; dense only", self.name);
                None
            }
        };
        let window = match self.swa {
            SwaLayers::None => None,
            SwaLayers::AllButEveryNth(_) => h.arch_u64("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0),
        };
        let local = match window {
            Some(_) => self.local_layers(h, base.n_layer)?,
            None => vec![false; base.n_layer],
        };
        let q_scale = self.query_scale.q_factor(base.n_layer, base.n_embd, base.n_head, base.head_dim);
        let swa_rope_base = h.arch_f64("rope.freq_base_swa").map_or(self.swa_rope_base, |b| b as f32);
        let logit_softcap = h.arch_f64("final_logit_softcapping").map(|c| c as f32).filter(|&c| c > 0.0);
        Ok(FamilyConfig { base, window, local, swa_rope_base, logit_softcap, q_scale, moe, latent })
    }

    /// Whether the forward pass adds the bias tensor `name`.
    fn adds_bias(&self, name: &str) -> bool {
        let qkv = [".attn_q.bias", ".attn_k.bias", ".attn_v.bias"];
        (self.qkv_bias && qkv.iter().any(|bias| name.ends_with(bias)))
            || (self.moe.is_some_and(|rules| rules.bias != SelectionBias::Never) && name.ends_with(".exp_probs_b.bias"))
    }

    /// Refuse a rotation no family here runs: by sections (a vision model's positions in time,
    /// height and width), or over more dims than a head has.
    fn refuse_rope(&self, h: &ModelHeader, base: &Qwen3Config) -> anyhow::Result<()> {
        let sections = match h.get(&format!("{}.rope.dimension_sections", self.name)) {
            Some(MetaValue::Array(items)) => items.iter().any(|s| s.as_u64() != Some(0)),
            Some(_) => true,
            None => false,
        };
        ensure!(!sections, "{}: rope.dimension_sections (a vision model) is not implemented", self.name);
        ensure!(base.n_rot <= base.head_dim, "rope.dimension_count {} is wider than a head of {}", base.n_rot, base.head_dim);
        Ok(())
    }

    /// Which of `n_layer` layers are local: the header's
    /// `attention.sliding_window_pattern` (one flag per layer, or the period: every n-th
    /// layer global, 0 = none global), else [`Self::is_local`].
    fn local_layers(&self, h: &ModelHeader, n_layer: usize) -> anyhow::Result<Vec<bool>> {
        let key = format!("{}.attention.sliding_window_pattern", self.name);
        Ok(match h.get(&key) {
            None => (0..n_layer).map(|il| self.is_local(il)).collect(),
            Some(MetaValue::Array(flags)) => {
                ensure!(flags.len() >= n_layer, "{key}: {} flags for {n_layer} layers", flags.len());
                flags[..n_layer].iter().map(|f| f.as_u64().is_some_and(|v| v != 0)).collect()
            }
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| anyhow!("{key}: expected flags or a period, got {v:?}"))? as usize;
                (0..n_layer).map(|il| n == 0 || il % n < n - 1).collect()
            }
        })
    }

    /// Layer `il` is a sliding-window layer under [`Self::swa`].
    pub(crate) fn is_local(&self, il: usize) -> bool {
        match self.swa {
            SwaLayers::None => false,
            SwaLayers::AllButEveryNth(n) => n > 0 && il % n < n - 1,
        }
    }
}

impl FamilyConfig {
    /// The RoPE of layer `il`: the global base and scaling, or the local base unstretched.
    pub(crate) fn rope(&self, family: &Family, il: usize) -> RopeParams {
        let local = self.local.get(il).copied().unwrap_or(false);
        if !local {
            return self.base.rope_params(self.base.rope_freq_base, family.neox);
        }
        let Qwen3Config { rope_scaling, head_dim, n_rot, .. } = self.base;
        rope_scaling.unstretched().params(self.swa_rope_base, head_dim, n_rot, family.neox)
    }

    /// The window layer `il` attends over, if it is a local layer.
    pub(crate) fn window_of(&self, il: usize) -> Option<usize> {
        self.window.filter(|_| self.local.get(il).copied().unwrap_or(false))
    }

    /// What a step of a model of `family` holds, its products made as `products` says.
    pub(crate) fn step_memory(&self, family: &Family, products: &Products, kv: DType) -> StepMemory {
        let base = &self.base;
        let (dims, n_embd) = (base.layer_dims(), base.n_embd as Values);
        let dense = products.dense_ffn(n_embd, base.n_ff as Values, family.act, false, family.post_norms);
        let ffn = match &self.moe {
            // A model whose first layers are dense hands their hidden rows' memory on.
            Some(moe) if moe.is_moe(base.n_layer - 1) => {
                products.moe_ffn(n_embd, moe, if moe.is_moe(0) { FfnRows::default() } else { dense })
            }
            _ => dense,
        };
        let (attention, fixed) = match &self.latent {
            Some(spec) => {
                let outputs = (spec.n_head * spec.n_value) as Values;
                (outputs + products.added(outputs, n_embd, false), spec.step_memory().fixed)
            }
            None => {
                let heads = products.heads_attention(n_embd, dims.q_out() as Values, dims.kv_out() as Values, family.post_norms);
                let window = self.window.filter(|&w| w < base.n_ctx && self.local.contains(&true));
                (heads, window.map_or(0, |w| host_ops::chunk_bytes(w, dims.q_out())))
            }
        };
        StepMemory::of(attention, ffn, base, kv).and_fixed(fixed)
    }
}

#[cfg(test)]
mod tests;
