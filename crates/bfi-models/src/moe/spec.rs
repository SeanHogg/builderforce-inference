//! What a header says of a model's experts, read by one parser for every family.

use anyhow::{bail, ensure, Context};
use bfi_gguf::{MetaValue, ModelHeader};

use crate::header_shape::ModelSize;
use crate::layer_kinds::{is_mtp_name, trunk_layers};
use crate::weights::arch_usize;

/// The most experts a header may ask for (llama.cpp's `LLAMA_MAX_EXPERTS`).
const MAX_EXPERTS: usize = 1024;

/// How the router's logits become a probability per expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gating {
    /// Over all experts of the layer.
    Softmax,
    /// Each expert by itself.
    Sigmoid,
}

/// How a family routes, where its header does not say.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeRules {
    /// Whether the family's graph reads the gating, the normalisation, the scale, the shared
    /// experts and the leading dense layers from the header. If not, [`Self::gating`] and
    /// [`Self::normalise`] hold whatever the header says, and it has none of the other three.
    pub(crate) reads_header: bool,
    /// The gating of a header that names none.
    pub(crate) gating: Gating,
    /// The sizes that are gated by [`Gating::Sigmoid`] when their header names none.
    pub(crate) sigmoid: &'static [ModelSize],
    /// Whether the chosen weights are normalised when the header does not say.
    pub(crate) normalise: bool,
    pub(crate) bias: SelectionBias,
    /// The family has files without experts: every layer is a leading dense one.
    pub(crate) may_be_dense: bool,
}

/// Whether the scores experts are chosen by have the layer's `exp_probs_b.bias` added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectionBias {
    Never,
    Always,
    /// In files that have the tensors.
    WhereStored,
}

impl SelectionBias {
    /// Whether the layers of `h`, a header of `arch`, have one.
    fn is_in(self, h: &ModelHeader, arch: &str) -> bool {
        match self {
            SelectionBias::Never => false,
            SelectionBias::Always => true,
            SelectionBias::WhereStored => {
                let trunk = trunk_layers(h, arch);
                h.tensors.iter().any(|t| t.name.ends_with(".exp_probs_b.bias") && !is_mtp_name(&t.name, trunk))
            }
        }
    }
}

/// The routing of one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MoeSpec {
    /// Experts per layer.
    pub(crate) n_expert: usize,
    /// Experts each token runs.
    pub(crate) n_used: usize,
    pub(crate) gating: Gating,
    /// Divide the chosen weights by their sum.
    pub(crate) normalise: bool,
    /// Then multiply them by this, unless it is 0 or 1.
    pub(crate) scale: f32,
    /// The layers have a selection bias.
    pub(crate) bias: bool,
    /// Experts every token runs, stored as one FFN of `n_shared × n_ff_exp` hidden values.
    pub(crate) n_shared: usize,
    /// The first layers, which have a dense FFN.
    pub(crate) n_dense_lead: usize,
    /// Hidden values of one expert.
    pub(crate) n_ff_exp: usize,
}

impl MoeSpec {
    /// [`Self::parse`] for a model that runs `n_layer` blocks; `None` for one of a
    /// [`MoeRules::may_be_dense`] family that has no experts.
    pub(crate) fn of(h: &ModelHeader, arch: &str, rules: &MoeRules, n_ff: usize, n_layer: usize) -> anyhow::Result<Option<Self>> {
        if rules.may_be_dense && h.arch_u64("expert_count").unwrap_or(0) == 0 {
            let dense = h.arch_u64("leading_dense_block_count").unwrap_or(0);
            ensure!(dense >= n_layer as u64, "{arch}: no expert_count, though only {dense} of {n_layer} blocks are dense");
            return Ok(None);
        }
        Self::parse(h, arch, rules, n_ff).map(Some)
    }

    /// The experts of a model of `arch`, whose dense FFN has `n_ff` hidden values, refusing a
    /// routing or a tensor layout this module does not run.
    pub(crate) fn parse(h: &ModelHeader, arch: &str, rules: &MoeRules, n_ff: usize) -> anyhow::Result<Self> {
        let n_expert = arch_usize(h, arch, "expert_count")?;
        ensure!((1..=MAX_EXPERTS).contains(&n_expert), "{arch}.expert_count {n_expert} is not in 1..={MAX_EXPERTS}");
        let n_used = arch_usize(h, arch, "expert_used_count")?;
        ensure!((1..=n_expert).contains(&n_used), "{arch}.expert_used_count {n_used} is not in 1..={n_expert}");
        let groups = h.arch_u64("expert_group_count").unwrap_or(0);
        ensure!(groups <= 1, "{arch}: experts chosen by group (expert_group_count={groups}) are not implemented");
        if let Some(t) = h.tensors.iter().find(|t| t.name.ends_with(".ffn_gate_up_exps.weight")) {
            bail!("{arch}: tensor {} (gate and up experts in one tensor) is not supported yet", t.name);
        }
        let n_ff_exp = one_width(h, arch)?;
        let n_ff_exp = if n_ff_exp == 0 { n_ff / n_used } else { n_ff_exp };
        ensure!(n_ff_exp > 0, "{arch}: experts of no hidden values (expert_feed_forward_length)");
        let fixed = Self {
            n_expert,
            n_used,
            gating: rules.gating,
            normalise: rules.normalise,
            scale: 0.0,
            bias: rules.bias.is_in(h, arch),
            n_shared: 0,
            n_dense_lead: 0,
            n_ff_exp,
        };
        if !rules.reads_header {
            return Ok(fixed);
        }
        let sigmoid = rules.sigmoid.iter().any(|size| size.is_of(h, arch));
        let spec = Self {
            gating: gating(h, arch, if sigmoid { Gating::Sigmoid } else { rules.gating })?,
            normalise: h.arch_u64("expert_weights_norm").map_or(rules.normalise, |v| v != 0),
            scale: h.arch_f64("expert_weights_scale").unwrap_or(0.0) as f32,
            n_shared: arch_usize(h, arch, "expert_shared_count")?,
            n_dense_lead: h.arch_u64("leading_dense_block_count").map_or(0, |n| n as usize),
            ..fixed
        };
        let shared = n_ff_exp.checked_mul(spec.n_shared);
        shared.with_context(|| format!("{arch}: {} shared experts of {n_ff_exp} hidden values", spec.n_shared))?;
        Ok(spec)
    }

    /// Whether layer `i` has experts.
    pub(crate) fn is_moe(&self, i: usize) -> bool {
        i >= self.n_dense_lead
    }

    /// Hidden values of the shared experts together, `None` without any.
    pub(crate) fn n_ff_shared(&self) -> Option<usize> {
        (self.n_shared > 0).then_some(self.n_shared * self.n_ff_exp)
    }
}

/// The header's `expert_feed_forward_length`, 0 without one: a number, or a list with one a
/// layer, which must all be the same.
fn one_width(h: &ModelHeader, arch: &str) -> anyhow::Result<usize> {
    const KEY: &str = "expert_feed_forward_length";
    let Some(MetaValue::Array(widths)) = h.get(&format!("{arch}.{KEY}")) else {
        return Ok(h.arch_u64(KEY).map_or(0, |n| n as usize));
    };
    let first = widths.first().and_then(MetaValue::as_u64);
    let same = widths.iter().all(|w| w.as_u64() == first);
    let first = first.filter(|_| same).with_context(|| format!("{arch}.{KEY}: experts of different widths by layer are not implemented"))?;
    Ok(first as usize)
}

/// The header's `expert_gating_func` (llama.cpp's `llama_expert_gating_func_type`), `default`
/// when it names none.
fn gating(h: &ModelHeader, arch: &str, default: Gating) -> anyhow::Result<Gating> {
    match h.arch_u64("expert_gating_func").unwrap_or(0) {
        0 => Ok(default),
        1 => Ok(Gating::Softmax),
        2 => Ok(Gating::Sigmoid),
        other => bail!("{arch}: expert_gating_func={other} is not implemented; softmax (1) and sigmoid (2) are"),
    }
}

#[cfg(test)]
#[path = "spec_tests.rs"]
mod tests;
