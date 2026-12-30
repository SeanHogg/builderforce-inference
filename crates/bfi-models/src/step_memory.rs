//! What a step holds in memory at its fullest, from the header alone: the one count of it, for
//! every family. The attention and the FFN of a layer are never held together, so a step takes
//! what the larger of the two does.
//!
//! Counted are the rows of values that grow with the step, beside each token's hidden row: the
//! normed row while products are made of it, the projections, the outputs, an FFN's hidden rows,
//! which stay from one layer to the next, and the 8-bit copy of the activations an integer
//! kernel reads. Not counted are a few words a token of an MoE layer's bookkeeping, the kernels'
//! own buffers, whose size does not follow the step's, and what a LoRA adapter changes when it
//! turns a packed weight into F32.

use std::collections::BTreeMap;

use bfi_core::{activation_block, unpacked_kv_bytes, DType};
use bfi_gguf::{lookup_type, ModelHeader, TYPE_F32};

use crate::dense::Act;
use crate::kv_cache;
use crate::kv_plan::KvValues;
use crate::layer_kinds::is_mtp_name;
use crate::moe::MoeSpec;
use crate::qwen3::Qwen3Config;

/// F32 values a token. Wide enough that no width a header can hold overflows a sum of them.
pub(crate) type Values = u128;

/// The bytes of an F32 value.
const VALUE_BYTES: u128 = 4;

/// What a layer holds at once during a step, besides the K/V and the hidden rows it was given.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepMemory {
    /// Bytes for each token of the step.
    pub per_token: u64,
    /// Bytes whatever the step's length.
    pub fixed: u64,
    /// Bytes for each position of the context: a long step reads a packed cache from an F32 copy.
    /// 0 for an F32 cache.
    pub per_position: u64,
    /// The most bytes that copy takes, however long the context.
    pub most_copied: u64,
}

impl StepMemory {
    /// The bytes of a step of `n_tokens` in a context of `n_ctx`.
    pub fn bytes(&self, n_tokens: u64, n_ctx: u64) -> u64 {
        let copied = self.per_position.saturating_mul(n_ctx).min(self.most_copied);
        self.per_token.saturating_mul(n_tokens).saturating_add(self.fixed).saturating_add(copied)
    }

    /// Of a model whose layers hold `attention` and `ffn`, and whose cache `base` describes and
    /// `kv` stores.
    pub(crate) fn of(attention: Values, ffn: FfnRows, base: &Qwen3Config, kv: DType) -> Self {
        let values = (ffn.kept + attention).max(ffn.peak);
        let copy_of = |n: usize| unpacked_kv_bytes(kv_cache::effective(kv, base.head_dim), n, base.kv_values == KvValues::InKeyRow);
        Self {
            per_token: u64::try_from(values * VALUE_BYTES).unwrap_or(u64::MAX),
            fixed: 0,
            per_position: copy_of(base.n_head_kv.saturating_mul(base.head_dim)),
            most_copied: copy_of(usize::MAX),
        }
    }

    /// The same with `bytes` more, whatever the step's length.
    pub(crate) fn and_fixed(self, bytes: u64) -> Self {
        Self { fixed: self.fixed.saturating_add(bytes), ..self }
    }
}

/// What a model's FFNs hold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FfnRows {
    /// While one runs.
    pub(crate) peak: Values,
    /// Between two of them, so during the attention too: the hidden rows' memory, handed on.
    pub(crate) kept: Values,
}

/// The matrices no step's peak depends on: their products are a few values wide, or are made for
/// a block of tokens at a time (`crate::mla`), or they are never multiplied as they are stored.
const LEFT_OUT: [&str; 7] = ["ffn_gate_inp", "ssm_conv1d", "ssm_beta", "ssm_alpha", "attn_k_b", "attn_v_b", "attn_kv_b"];
/// The matrices whose product is added to the hidden rows.
const ADDED: [&str; 3] = ["ffn_down", "attn_output", "ssm_out"];

/// How the products of a model's weights are made here, which decides what is held on the way.
/// A header that lists no weights is taken for one whose every weight has an integer kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Products {
    /// A packed weight has no integer kernel: its products are made in a buffer of their own.
    pub(crate) copied: bool,
    /// A sum, or an FFN's gate and up, does not run as one region: its parts are held side by
    /// side.
    pub(crate) apart: bool,
    /// Some FFN's gate and up do, whose hidden rows' memory is then handed on.
    pub(crate) joined: bool,
}

impl Products {
    /// Of the weights in the `n_layer` blocks of `h` that run.
    pub(crate) fn of(h: &ModelHeader, n_layer: usize) -> Self {
        // By name, whether a weight is packed and the activation block its kernel reads.
        let weights: BTreeMap<&str, (bool, Option<usize>)> = h
            .tensors
            .iter()
            .filter(|t| t.dims.len() >= 2 && !is_mtp_name(&t.name, n_layer))
            .filter(|t| part_of(&t.name).is_some_and(|(_, part)| !starts_with_any(part, &LEFT_OUT)))
            .filter_map(|t| {
                let held = lookup_type(t.ggml_type)?.held();
                Some((t.name.as_str(), (held.id != TYPE_F32, activation_block(held.id, t.dims[0] as usize))))
            })
            .collect();
        let mut all = Self { copied: false, apart: false, joined: weights.is_empty() };
        for (name, (packed, block)) in &weights {
            all.copied |= *packed && block.is_none();
            let Some((layer, part)) = part_of(name) else { continue };
            all.apart |= block.is_none() && starts_with_any(part, &ADDED);
            if let Some(kind) = part.strip_prefix("ffn_up") {
                // Without a gate beside it, the tensor holds both.
                let gate = weights.get(format!("blk.{layer}.ffn_gate{kind}").as_str());
                let one_region = block.is_some() && gate.is_none_or(|(_, of_gate)| of_gate == block);
                all.joined |= one_region;
                all.apart |= !one_region;
            }
        }
        all
    }

    /// The products of one row of `n_in` with weights of `widths` rows, made one after another:
    /// at most this is held, the row itself not included.
    pub(crate) fn made(&self, n_in: Values, widths: &[Values]) -> Values {
        let (mut done, mut peak): (Values, Values) = (0, 0);
        for width in widths {
            done += width;
            peak = peak.max(done + if self.copied { *width } else { 0 });
        }
        peak + eight_bit(n_in)
    }

    /// The product of a row of `n_in` that is added to the hidden row of `n_embd`, normed before
    /// with `post`: what is held, the row of `n_in` not included.
    pub(crate) fn added(&self, n_in: Values, n_embd: Values, post: bool) -> Values {
        eight_bit(n_in) + if self.apart || post { 2 * n_embd } else { n_embd }
    }

    /// Attention whose heads have keys and values of their own: a query row of `q` values, a
    /// key and a value row of `kv` each.
    pub(crate) fn heads_attention(&self, n_embd: Values, q: Values, kv: Values, post: bool) -> Values {
        let projected = n_embd + self.made(n_embd, &[q, kv, kv]);
        // The three and the output; as much when the queries are normed into new rows.
        let attended = 2 * q + 2 * kv;
        projected.max(attended).max(q + self.added(q, n_embd, post))
    }

    /// A dense FFN of `n_ff` hidden values, its hidden rows copied for a folded `down`.
    pub(crate) fn dense_ffn(&self, n_embd: Values, n_ff: Values, act: Act, folded: bool, post: bool) -> FfnRows {
        let joined = act == Act::SwiGlu;
        let hidden = if joined && !self.apart {
            self.made(n_embd, &[n_ff])
        } else {
            // Gate, up and what the two give.
            self.made(n_embd, &[n_ff, n_ff]).max(3 * n_ff)
        };
        let inputs = if folded { 2 * n_ff } else { n_ff };
        FfnRows {
            peak: (n_embd + hidden).max(inputs + self.added(n_ff, n_embd, post)),
            kept: if joined && self.joined { n_ff } else { 0 },
        }
    }

    /// The layers with experts of a model whose dense layers hold `dense`.
    pub(crate) fn moe_ffn(&self, n_embd: Values, spec: &MoeSpec, dense: FfnRows) -> FfnRows {
        let expert = (spec.n_ff_exp as Values).max(spec.n_ff_shared().unwrap_or(0) as Values);
        let kept = if self.joined { dense.kept.max(expert) } else { 0 };
        let hidden = if self.apart { kept.max(3 * expert) } else { kept };
        // The normed row, the sum, the rows that chose the expert, and what it makes of them.
        let rows = if self.copied { 5 * n_embd } else { 4 * n_embd };
        let experts = rows + hidden + eight_bit(n_embd.max(expert));
        // A probability of every expert, and the logits they are made of.
        let routed = n_embd + 2 * spec.n_expert as Values + eight_bit(n_embd) + kept;
        FfnRows { peak: dense.peak.max(experts).max(routed), kept }
    }
}

/// The 8-bit copy of a row of `n` activations. The larger of the two formats: 292 bytes for 256
/// values.
fn eight_bit(n: Values) -> Values {
    (n * 73).div_ceil(256)
}

/// The block and the rest of a tensor's name.
fn part_of(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix("blk.")?.split_once('.')
}

fn starts_with_any(part: &str, of: &[&str]) -> bool {
    of.iter().any(|start| part.starts_with(start))
}

#[cfg(test)]
#[path = "step_memory_tests.rs"]
mod tests;
