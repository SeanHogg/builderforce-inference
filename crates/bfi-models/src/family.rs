//! The dense decoder-only families (llama — which Mistral GGUFs also use —, gemma3, phi3)
//! as DATA: one [`Family`] per `general.architecture`, read by the one config-driven model
//! in [`crate::dense_model`]. A family differs from another only by these fields; none of
//! them has its own forward pass. Entries and their registration: [`registry`].
//!
//! qwen3 keeps its own module (`crate::qwen3`): its streaming and GPU-resident loaders and
//! the LoRA path build on `Qwen3Config` / `qwen3::assemble`. It runs the same attention
//! block ([`crate::dense::LayerDims::attend`]) and FFN, and a test pins that a family entry
//! with qwen3's settings gives bit-identical logits (`lib_family_tests.rs`).

use anyhow::{anyhow, ensure};
use bfi_core::RopeParams;
use bfi_gguf::{MetaValue, ModelHeader};

use crate::dense::Act;
use crate::qwen3::{parse_attention_config, Qwen3Config};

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
    /// Tensors whose presence means a feature this path does not run yet (rope frequency
    /// factors): the load refuses rather than giving wrong logits.
    pub(crate) refused_tensors: &'static [&'static str],
}

/// A family's header, parsed: the shared attention config plus what the family adds.
pub(crate) struct FamilyConfig {
    pub(crate) base: Qwen3Config,
    /// The sliding window of the local layers (`{arch}.attention.sliding_window`).
    pub(crate) window: Option<usize>,
    /// Per layer: attends over `window` only.
    pub(crate) local: Vec<bool>,
    /// RoPE frequency scale of the global layers (`1 / rope.scaling.factor`, linear).
    pub(crate) freq_scale: f32,
    /// RoPE base of the local layers (`rope.freq_base_swa`, else [`Family::swa_rope_base`]).
    pub(crate) swa_rope_base: f32,
    /// `c` of the final logit soft cap `c · tanh(x / c)` (`final_logit_softcapping`).
    pub(crate) logit_softcap: Option<f32>,
    /// Q's pre-attention factor under [`Family::query_scale`] (`None` = untouched).
    pub(crate) q_scale: Option<f32>,
}

impl Family {
    /// Parse `h` (whose `general.architecture` is this family) into its config.
    pub(crate) fn parse(&self, h: &ModelHeader) -> anyhow::Result<FamilyConfig> {
        let mut base = parse_attention_config(h, self.name)?;
        if h.arch_f64("rope.freq_base").is_none() {
            base.rope_freq_base = self.default_rope_base;
        }
        if let Some(n) = h.arch_u64("expert_count") {
            ensure!(n == 0, "{} with experts (expert_count={n}) is not implemented; dense only", self.name);
        }
        let window = match self.swa {
            SwaLayers::None => None,
            SwaLayers::AllButEveryNth(_) => h.arch_u64("attention.sliding_window").map(|w| w as usize).filter(|&w| w > 0),
        };
        let local = match window {
            Some(_) => self.local_layers(h, base.n_layer)?,
            None => vec![false; base.n_layer],
        };
        let scaling = h.get_str(&format!("{}.rope.scaling.type", self.name)).unwrap_or("none");
        ensure!(
            matches!(scaling, "none" | "linear"),
            "{}: rope scaling '{scaling}' is not implemented (none / linear only)",
            self.name
        );
        let freq_scale = match h.arch_f64("rope.scaling.factor") {
            Some(f) if f > 0.0 => (1.0 / f) as f32,
            _ => 1.0,
        };
        let q_scale = self.query_scale.q_factor(base.n_layer, base.n_embd, base.n_head, base.head_dim);
        let swa_rope_base = h.arch_f64("rope.freq_base_swa").map_or(self.swa_rope_base, |b| b as f32);
        let logit_softcap = h.arch_f64("final_logit_softcapping").map(|c| c as f32).filter(|&c| c > 0.0);
        Ok(FamilyConfig { base, window, local, freq_scale, swa_rope_base, logit_softcap, q_scale })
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
    /// The RoPE of layer `il`: the global base and scale, or the local base unscaled.
    pub(crate) fn rope(&self, family: &Family, il: usize) -> RopeParams {
        let local = self.local.get(il).copied().unwrap_or(false);
        let (freq_base, freq_scale) = if local {
            (self.swa_rope_base, 1.0)
        } else {
            (self.base.rope_freq_base, self.freq_scale)
        };
        self.base.rope_params(freq_base, freq_scale, family.neox)
    }

    /// The window layer `il` attends over, if it is a local layer.
    pub(crate) fn window_of(&self, il: usize) -> Option<usize> {
        self.window.filter(|_| self.local.get(il).copied().unwrap_or(false))
    }
}

#[cfg(test)]
mod tests;
