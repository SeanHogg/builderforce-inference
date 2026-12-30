//! The part of a GPU load that can run out of memory: uploads and the KV cache, each a
//! `Gpu::checked` step, the cache retried at smaller contexts. Every host of a
//! [`Qwen3Resident`] loads through it.

use anyhow::Result;
use bfi_core::resident::ResidentError;
use bfi_gguf::StreamedTensor;

use super::{Qwen3Resident, Qwen3ResidentLoader};
use crate::kv_plan::{kv_buffer_bytes, retry_contexts, served_context};

/// What sizes the KV cache of a load.
#[derive(Debug, Clone, Copy)]
pub struct KvRoom {
    /// Store it as f16 (half the bytes, so twice the context); needs `shader-f16`.
    pub f16: bool,
    pub budget_bytes: u64,
    /// The largest single buffer (`kv_plan::kv_buffer_limit`).
    pub max_buffer_bytes: u64,
    /// The largest storage binding: it sizes the prefill chunk.
    pub max_binding_bytes: u64,
}

/// No context down to the smallest had memory.
#[derive(Debug, thiserror::Error)]
#[error(
    "the KV cache does not fit: planned {planned} tokens; tried {list} and none allocated (kvBudgetBytes {budget_bytes})",
    list = .tried.join(", ")
)]
pub struct KvDoesNotFit {
    planned: usize,
    /// Each context tried, and why it failed.
    tried: Vec<String>,
    budget_bytes: u64,
    /// Why the smallest one failed: what the load failed of.
    #[source]
    pub last: ResidentError,
}

impl Qwen3ResidentLoader {
    /// [`Self::accept`] each of `tensors`; an upload the device had no memory for is an error.
    pub async fn accept_checked(&mut self, tensors: Vec<StreamedTensor>) -> Result<()> {
        let gpu = self.gpu.clone();
        gpu.checked("weight upload", || tensors.into_iter().try_for_each(|t| self.accept(t))).await?
    }

    /// The model, once every tensor is uploaded, with the largest KV cache that fits: the
    /// planned context (what `contextFor` predicts), halved on a failed allocation down to
    /// the floor, never above the trained one. A failure is either the probe or the real
    /// allocation. [`KvDoesNotFit`] when none fits.
    pub async fn finish_fitting(self, room: KvRoom) -> Result<Qwen3Resident> {
        let (gpu, shape) = (self.gpu.clone(), self.kv_shape());
        let mut model = gpu.checked("assemble", || self.assemble(room.f16, room.max_binding_bytes)).await??;
        let planned = served_context(&shape, room.f16, room.budget_bytes, room.max_buffer_bytes);
        let (mut tried, mut last) = (Vec::new(), None);
        for ctx in retry_contexts(planned, &shape) {
            let fits = match gpu.probe_kv(kv_buffer_bytes(&shape, room.f16, ctx), 2 * shape.n_layer).await {
                Ok(()) => gpu.checked("KV cache", || model.allocate_kv(ctx)).await,
                refused => refused,
            };
            match fits {
                Ok(()) => return Ok(model),
                Err(lost @ ResidentError::DeviceLost(_)) => return Err(lost.into()),
                Err(e) => {
                    model.release_kv();
                    gpu.release_unused();
                    tried.push(format!("{ctx} ({e})"));
                    last = Some(e);
                }
            }
        }
        let last = last.expect("at least one context is tried");
        Err(KvDoesNotFit { planned, tried, budget_bytes: room.budget_bytes, last }.into())
    }
}
