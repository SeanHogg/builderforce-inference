//! The numbers of a compressed attention, read from the header.

use anyhow::{anyhow, ensure};
use bfi_gguf::ModelHeader;

use crate::header_shape::{check_header_shape, ModelSize};
use crate::kv_plan::KvValues;
use crate::qwen3::Qwen3Config;
use crate::rope_scaling::log_multiplier;
use crate::step_memory::StepMemory;
use crate::weights::arch_usize;

/// The bytes a block of tokens may hold on its way through a layer's attention: enough that a
/// prompt of a small model is one block. Which size is fastest is not measured yet.
const BLOCK_BYTES: u64 = 64 << 20;

/// What a family's header does not say of its attention.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LatentRules {
    /// The sizes whose queries come from one matrix, whatever `attention.q_lora_rank` says.
    pub(crate) lite: &'static [ModelSize],
}

/// The attention of one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LatentSpec {
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    /// The width queries are compressed to on the way; `None` when one matrix makes them.
    pub(crate) q_rank: Option<usize>,
    /// The compressed numbers of a position, which every head's values are made from.
    pub(crate) kv_rank: usize,
    /// The numbers of a query head that are rotated, and of a position's key beside the
    /// compressed ones.
    pub(crate) n_rot: usize,
    /// The numbers of a query head that are not.
    pub(crate) n_plain: usize,
    /// The width of one head's output.
    pub(crate) n_value: usize,
    /// What queries are multiplied by, so that attention's `1/√row` gives this model's scale.
    pub(crate) q_scale: f32,
    /// The most tokens of a step whose queries are held at once. No output depends on it.
    pub(crate) block_tokens: usize,
}

impl LatentSpec {
    /// The attention of a model of `arch`, whose config was read as if each head had keys of
    /// its own.
    pub(crate) fn parse(h: &ModelHeader, arch: &str, rules: &LatentRules, base: &Qwen3Config) -> anyhow::Result<Self> {
        let temperature = h.arch_f64("attention.temperature_scale").unwrap_or(0.0);
        ensure!(temperature == 0.0, "{arch}.attention.temperature_scale = {temperature} is not implemented");
        let (n_head, n_rot) = (base.n_head, base.n_rot);
        let kv_rank = arch_usize(h, arch, "attention.kv_lora_rank")?;
        let lite = rules.lite.iter().any(|size| size.is_of(h, arch));
        let q_rank = h.arch_u64("attention.q_lora_rank").map(|n| n as usize).filter(|&n| n > 0 && !lite);

        // The lengths of a head. A file from before the cache was compressed has them under the
        // names every family uses, where newer ones have those of the compressed row.
        let [key_mla, value_mla] = ["key", "value"].map(|part| h.arch_u64(&format!("attention.{part}_length_mla")).unwrap_or(0) as usize);
        ensure!((key_mla == 0) == (value_mla == 0), "{arch}: only one of attention.key_length_mla and attention.value_length_mla is set");
        let (n_key, n_value) = match key_mla {
            0 => (base.head_dim, h.arch_u64("attention.value_length").map_or(base.n_embd / n_head, |n| n as usize)),
            _ => (key_mla, value_mla),
        };
        let check = |what: &str, width: usize| {
            check_header_shape(base.n_layer as u64, n_head as u64, 1, width as u64).map_err(|e| anyhow!("{arch}: {what}: {e}"))
        };
        check("attention.kv_lora_rank", kv_rank)?;
        check("a query head", n_key)?;
        check("a value head", n_value)?;
        ensure!(n_rot > 0 && n_rot.is_multiple_of(2), "{arch}.rope.dimension_count {n_rot} is not a number of pairs");
        ensure!(n_rot < n_key, "{arch}.rope.dimension_count {n_rot} leaves nothing of a query head of {n_key}");
        check("a cache row", kv_rank + n_rot)?;

        let mscale = base.rope_scaling.score_magnitude(log_multiplier(h, arch)?);
        let q_scale = mscale * mscale / (n_key as f32).sqrt() * ((kv_rank + n_rot) as f32).sqrt();
        ensure!(q_scale.is_normal() && q_scale > 0.0, "{arch}: a score scale of {q_scale} (rope.scaling)");
        let spec = Self { n_embd: base.n_embd, n_head, q_rank, kv_rank, n_rot, n_plain: n_key - n_rot, n_value, q_scale, block_tokens: 1 };
        Ok(Self { block_tokens: (BLOCK_BYTES / spec.token_bytes()).max(1) as usize, ..spec })
    }

    /// The most bytes that making one token's attention holds at once: every head's row three
    /// times over (as it came, the part of it on its way through a matrix, and what the matrix
    /// gave), and the token's hidden row before and after its norm.
    fn token_bytes(&self) -> u64 {
        let widest = (self.n_plain + self.n_rot).max(self.row()).max(self.n_value);
        let heads = 3 * (self.n_head * widest) as u64;
        (self.n_embd as u64).saturating_mul(2).saturating_add(heads).saturating_mul(4)
    }

    /// What a layer's attention holds during a step: a block of tokens on their way, and every
    /// token's output.
    pub(crate) fn step_memory(&self) -> StepMemory {
        StepMemory {
            per_token: 4 * (self.n_head * self.n_value) as u64,
            fixed: (self.block_tokens as u64).saturating_mul(self.token_bytes()),
            ..StepMemory::default()
        }
    }

    /// The length of a position's cache row, and of a query in the compressed space.
    pub(crate) fn row(&self) -> usize {
        self.kv_rank + self.n_rot
    }

    /// Make `base`'s cache the one this attention keeps: a row a position, values and all.
    pub(crate) fn set_cache(&self, base: &mut Qwen3Config) {
        (base.n_head_kv, base.head_dim, base.kv_values) = (1, self.row(), KvValues::InKeyRow);
        base.set_kv_dtype(crate::kv_cache::kv_dtype());
    }
}

#[cfg(test)]
#[path = "spec_tests.rs"]
mod tests;
