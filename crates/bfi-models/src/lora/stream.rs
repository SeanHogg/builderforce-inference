//! An adapter merged into a STREAMED base: the bookkeeping both streaming loaders share
//! (the CPU `StreamLoader` and the WebGPU `Qwen3ResidentLoader`), and the GPU path's
//! CPU-side merge.
//!
//! The GPU uploads what the stream hands it, so a target is merged on the CPU first —
//! the SAME `weights::merged_values` the CPU loaders use — and replaced by an `F16` (or
//! `F32`) tensor of the merged values, which the resident upload takes like any other
//! matrix of that type. Every other tensor passes through untouched (still packed).

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use bfi_gguf::{f32_to_f16, ModelHeader, StreamedTensor, TYPE_F16, TYPE_F32};

use super::{LoraAdapter, LoraError};
use crate::weights::merged_values;

/// The type a merged target is uploaded as on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergedType {
    /// Half the bytes of f32; the merged values rounded to f16.
    F16,
    /// The merged values exactly as the CPU loaders hold them.
    F32,
}

impl MergedType {
    /// F16 when `resident_types` (the GPU path's weight types) runs F16 matrices, else F32.
    pub fn for_resident(resident_types: &[u32]) -> Self {
        if resident_types.contains(&TYPE_F16) {
            Self::F16
        } else {
            Self::F32
        }
    }

    pub fn ggml_type(self) -> u32 {
        match self {
            Self::F16 => TYPE_F16,
            Self::F32 => TYPE_F32,
        }
    }

    pub fn bytes_per_weight(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// `values` as this type's little-endian bytes.
    pub fn encode(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::F16 => values.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect(),
            Self::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
}

/// An adapter being merged into a base whose tensors arrive one by one.
#[derive(Debug, Clone)]
pub struct StreamMerge {
    adapter: Arc<LoraAdapter>,
    /// Targets not yet seen; every one must arrive before the load finishes.
    pending: HashSet<String>,
}

impl StreamMerge {
    /// Check `adapter` against the base's `header` (architecture, targets, shapes) before
    /// any weight byte arrives.
    pub fn new(adapter: Arc<LoraAdapter>, header: &ModelHeader) -> Result<Self, LoraError> {
        let stored = match adapter.stored_in(header)? {
            Cow::Owned(stored) => Some(Arc::new(stored)),
            Cow::Borrowed(_) => None,
        };
        let adapter = stored.unwrap_or(adapter);
        let pending = adapter.targets().map(str::to_string).collect();
        Ok(Self { adapter, pending })
    }

    /// The merge a streaming loader of `header` runs: [`Self::new`] when there is an
    /// adapter, `None` when there is not. The ONE constructor every streaming loader
    /// opens its merge with.
    pub fn for_base(adapter: Option<Arc<LoraAdapter>>, header: &ModelHeader) -> Result<Option<Self>, LoraError> {
        adapter.map(|a| Self::new(a, header)).transpose()
    }

    pub fn adapter(&self) -> &LoraAdapter {
        &self.adapter
    }

    /// Merge `adapter` instead: the same targets, as the base stores its weights.
    pub(crate) fn replace(&mut self, adapter: LoraAdapter) {
        self.adapter = Arc::new(adapter);
    }

    /// Tensor `name` has been placed.
    pub fn arrived(&mut self, name: &str) {
        self.pending.remove(name);
    }

    /// Every target arrived; else the first missing one (by name) as a typed error.
    pub fn finish(self) -> Result<(), LoraError> {
        match self.pending.into_iter().min() {
            Some(tensor) => Err(LoraError::MissingTensor { key: "the streamed GGUF".into(), tensor }),
            None => Ok(()),
        }
    }

    /// The tensor the GPU uploads in place of `t`: a target merged on the CPU and encoded
    /// as `ty`, anything else `t` itself.
    pub fn resident(&mut self, t: StreamedTensor, ty: MergedType) -> anyhow::Result<StreamedTensor> {
        let StreamedTensor { mut info, bytes } = t;
        self.arrived(&info.name);
        match merged_values(&info.name, info.ggml_type, &info.dims, &bytes, &self.adapter)? {
            Some(values) => {
                info.ggml_type = ty.ggml_type();
                Ok(StreamedTensor { info, bytes: ty.encode(&values) })
            }
            None => Ok(StreamedTensor { info, bytes }),
        }
    }
}

#[cfg(test)]
mod tests;
