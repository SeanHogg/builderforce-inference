//! The GPU-resident qwen3 as a [`Model`] (feature `webgpu`, native): each call blocks on the
//! async core until its logits are on the host, so an engine that knows only [`Model`] runs
//! it. Weights, activations and KV stay on the device.
//!
//! One sequence at a time ([`Model::max_states`]), made at load (`slot.rs`). A GPU failure is
//! a [`GpuFailure`]: out of memory fails the request that needed it, a lost device every one
//! from then on.

mod error;
mod load;
mod meter;
mod slot;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use bfi_core::resident::block_on;

use self::slot::{Core, DeviceStore};
use crate::{Logits, Model, Qwen3Resident, SeqState, StateCaps, StateLayout};

pub use error::{GpuFailure, SlotBusy};
pub use load::{load_resident_model, measurable_gpu, MeasurableGpu};
pub use meter::{Meter, RequestMeter};

pub struct ResidentModel {
    core: Arc<Core>,
    /// What does not change after the load, readable without waiting for a running request.
    arch: &'static str,
    layout: StateLayout,
    n_embd: usize,
    n_vocab: usize,
    n_head: usize,
}

impl ResidentModel {
    /// `model` with its KV cache allocated, loaded on the calling thread.
    fn new(model: Qwen3Resident) -> Self {
        Self {
            arch: model.architecture(),
            layout: model.state_layout(),
            n_embd: model.n_embd(),
            n_vocab: model.n_vocab(),
            n_head: model.n_head(),
            core: Core::new(model),
        }
    }

    pub fn meter(&self) -> Meter {
        Meter::new(&self.core)
    }
}

impl Model for ResidentModel {
    fn architecture(&self) -> &'static str {
        self.arch
    }
    fn n_layer(&self) -> usize {
        self.layout.n_layer
    }
    fn n_embd(&self) -> usize {
        self.n_embd
    }
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
    /// The context the GPU had room for (at most the trained one).
    fn n_ctx(&self) -> usize {
        self.layout.n_ctx
    }
    fn n_head(&self) -> usize {
        self.n_head
    }
    fn n_head_kv(&self) -> usize {
        self.layout.n_head_kv
    }
    fn head_dim(&self) -> usize {
        self.layout.head_dim
    }

    /// In groups the driver can take ([`Qwen3Resident::prefill_yield_tokens`]). A failure
    /// leaves `state` as it was.
    fn forward(&self, tokens: &[u32], pos: &[i32], state: &mut SeqState) -> Result<Logits> {
        let n = state.n;
        let store = state.store_as::<DeviceStore>().filter(|s| Arc::ptr_eq(&s.core, &self.core));
        store.context("this sequence state is not this GPU model's")?;
        ensure!(
            pos.len() == tokens.len() && (n..).zip(pos).all(|(at, &p)| i32::try_from(at) == Ok(p)),
            "a GPU sequence of {n} tokens is only appended to, one position after another"
        );
        let values = self.core.attempt(n, |model| {
            ensure!(model.n_past() == n, "the GPU holds {} of the sequence's {n} tokens", model.n_past());
            block_on(model.logits_in_groups(tokens))
        })?;
        state.n = n + tokens.len();
        Ok(Logits { values })
    }

    fn embed_last(&self, _tokens: &[u32], _pos: &[i32], _state: &mut SeqState) -> Result<Vec<f32>> {
        bail!("embeddings need the CPU: a model on the GPU gives logits, not hidden states (BFI_BACKEND=cpu)")
    }

    fn state_layout(&self) -> StateLayout {
        self.layout.clone()
    }

    /// The one sequence; [`SlotBusy`] while an earlier state still has it. Its room is the
    /// whole context, whatever `n_ctx` up to that asks for.
    fn new_state(&self, n_ctx: usize) -> Result<SeqState> {
        ensure!(n_ctx <= self.n_ctx(), "a {n_ctx}-token sequence does not fit the {}-token GPU context", self.n_ctx());
        Ok(SeqState::new(0, Box::new(self.core.claim()?)))
    }

    fn state_caps(&self) -> StateCaps {
        self.core.caps
    }

    fn max_states(&self) -> usize {
        1
    }

    fn batched_verify(&self) -> bool {
        false
    }
}
