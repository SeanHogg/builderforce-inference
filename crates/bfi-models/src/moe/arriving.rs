//! The experts of a model whose tensors arrive one by one, in the file's order
//! (`crate::stream_loader`).

use std::collections::HashMap;

use anyhow::Context;
use bfi_core::{Backend, Tensor};
use bfi_gguf::{ModelHeader, TensorInfo};

use super::spec::MoeSpec;
use super::store::{checked_stacks, ResidentExperts, Stack};
use crate::layer_kinds::is_mtp_name;
use crate::weights::place_stacked;

/// Every stack the header has, and the experts of those that arrived.
pub(crate) struct ArrivingExperts {
    /// By layer, `None` for a dense one.
    stacks: Vec<Option<[Stack; 3]>>,
    /// The dims of each stack, by its tensor's name.
    dims: HashMap<String, [usize; 3]>,
    placed: HashMap<String, Vec<Tensor>>,
}

impl ArrivingExperts {
    /// Of the `n_layer` layers of `header`'s model, whose rows are `n_embd` wide: every stack's
    /// name and dims are checked before a tensor arrives.
    pub(crate) fn of(header: &ModelHeader, spec: &MoeSpec, n_layer: usize, n_embd: usize) -> anyhow::Result<Self> {
        let stacks = checked_stacks(header, spec, n_layer, n_embd)?;
        let dims = stacks.iter().flatten().flatten().cloned().collect();
        Ok(Self { stacks, dims, placed: HashMap::new() })
    }

    /// Whether tensor `name` is a stack of experts that the model runs.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.dims.contains_key(name)
    }

    /// Whether tensor `name` belongs to a block that is not run.
    pub(crate) fn skips(&self, name: &str) -> bool {
        is_mtp_name(name, self.stacks.len())
    }

    /// Place each expert of the stack `info`; `false` when it is no stack of this model.
    pub(crate) fn place(&mut self, b: &dyn Backend, info: &TensorInfo, bytes: &[u8]) -> anyhow::Result<bool> {
        let Some(dims) = self.dims.get(&info.name) else { return Ok(false) };
        let matrices = place_stacked(b, &info.name, info.ggml_type, *dims, bytes)?;
        self.placed.insert(info.name.clone(), matrices);
        Ok(true)
    }

    /// All of them in memory, once every stack has arrived.
    pub(crate) fn finish(self) -> anyhow::Result<ResidentExperts> {
        let Self { stacks, mut placed, .. } = self;
        ResidentExperts::of(stacks, |(name, _)| placed.remove(&name).with_context(|| format!("missing tensor {name}")))
    }
}
