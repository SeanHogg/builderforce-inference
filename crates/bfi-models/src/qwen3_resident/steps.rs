//! What every host of a [`Qwen3Resident`] does with it, each step awaited: feed a prompt in
//! groups the driver can take, read the logits back, resume a kept sequence, and clean up
//! after a step that failed.

use anyhow::Result;
use bfi_core::DType;

use super::Qwen3Resident;
use crate::session::prompt_groups;
use crate::state::{SeqState, StateLayout};

impl Qwen3Resident {
    pub fn n_head(&self) -> usize {
        self.cfg.n_head
    }

    /// The live sequence's shape: its allocated context, in the type its KV is stored as.
    pub fn state_layout(&self) -> StateLayout {
        let kv_dtype = if self.kv_f16 { DType::F16 } else { DType::F32 };
        StateLayout { n_ctx: self.n_ctx, kv_dtype, ..self.cfg.state_layout() }
    }

    /// Append a leading group of a prompt, at most [`Self::prefill_yield_tokens`], then wait
    /// for the queue: a one-word readback (in a browser the event loop runs meanwhile).
    pub async fn prefill_group(&mut self, tokens: &[u32]) -> Result<()> {
        let gpu = self.gpu.clone();
        gpu.drain_step("prefill", || self.prefill(tokens)).await
    }

    /// Append `tokens`, at most [`Self::prefill_yield_tokens`], and read back the last one's
    /// logits: the one host sync of a decode step.
    pub async fn logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let gpu = self.gpu.clone();
        gpu.read_step("forward", || self.forward(tokens)).await
    }

    /// [`Self::logits`] of a prompt of any length, in groups.
    pub async fn logits_in_groups(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let group = self.prefill_yield_tokens();
        let (lead, last) = prompt_groups(tokens, group);
        for part in lead.chunks(group) {
            self.prefill_group(part).await?;
        }
        self.logits(last).await
    }

    /// Replace the sequence with the first `n` rows of an [`Self::export_rows`] state. When
    /// that fails the sequence is empty.
    pub async fn restore_rows(&mut self, state: &SeqState, n: usize) -> Result<()> {
        let gpu = self.gpu.clone();
        let imported = gpu.checked("KV restore", || self.import_rows(state, n)).await;
        let restored = imported.map_err(anyhow::Error::from).and_then(|rows| rows);
        if restored.is_err() {
            self.rewind(0);
        }
        restored
    }

    /// Once everything a failed step made is dropped, on the thread that made it: give it back
    /// to the driver. CubeCL keeps a buffer the device had no memory for, and would hand it to
    /// the next step.
    pub fn discard_failed_work(&self) {
        if self.gpu.lost().is_none() {
            // Sampled first: what ran out of memory was the peak.
            let _ = self.gpu.memory();
            self.gpu.release_unused();
        }
    }
}
