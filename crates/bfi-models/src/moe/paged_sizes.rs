//! What a model's experts take in the file and in memory, from its header alone: for a plan made
//! before the load, and for the cache that holds a part of them.

use anyhow::{ensure, Context};
use bfi_gguf::{read_room, require_type, ModelHeader};

use super::store::{stack_name, PARTS};
use crate::check_header;
use crate::weight_memory::held_bytes;

/// A placed weight may be stored in groups of this many rows, the last one padded
/// (`bfi_core::Interleaved`).
const PLACED_ROWS: u64 = 16;

/// One expert of a layer. All of a layer's are the same size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpertSize {
    /// Its gate, up and down bytes in the file.
    pub(super) parts: [u64; 3],
    /// The most one of them takes that is converted before it is placed; 0 when none is.
    converted: u64,
    /// What the three take in memory.
    held: u64,
    /// The most they take once placed.
    pub(super) placed: u64,
}

/// What one reader of experts keeps beside them, for the largest projection it may get.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReaderBuffers {
    /// To read into: whole blocks of the file, from a whole one in memory
    /// ([`bfi_gguf::read_room`]).
    pub(super) read: u64,
    /// To convert into; 0 when every projection is placed as it is in the file.
    pub(super) converted: u64,
}

impl ReaderBuffers {
    pub(super) fn total(self) -> u64 {
        self.read.saturating_add(self.converted)
    }
}

/// The experts of the layers a forward pass runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSizes {
    /// Bytes of all of them in the file.
    pub total_bytes: u64,
    /// Bytes of all of them in memory, where some types take more.
    pub memory_bytes: u64,
    /// Bytes of the file one token reads when none of its experts is in memory.
    pub token_bytes: u64,
    /// The least memory they can be paged through: one token's experts of the largest layer,
    /// and the buffers of one reader.
    pub min_budget: u64,
    /// By layer; a dense one has none.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) layers: Vec<Option<ExpertSize>>,
    /// Those of each reader.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) buffers: ReaderBuffers,
}

impl ExpertSizes {
    /// The experts of the model `header` describes, `None` for one that has none. A header the
    /// load refuses is refused here too.
    pub fn of(header: &ModelHeader) -> anyhow::Result<Option<Self>> {
        let [n_expert, n_used] = ["expert_count", "expert_used_count"].map(|key| header.arch_u64(key).unwrap_or(0));
        if n_expert == 0 || n_used == 0 {
            return Ok(None);
        }
        let n_layer = check_header(header)?.n_layer;
        let layers = (0..n_layer).map(|i| layer_size(header, i, n_expert)).collect::<anyhow::Result<Vec<_>>>()?;
        let parts = || layers.iter().flatten().flat_map(|size| size.parts);
        let largest_expert = layers.iter().flatten().map(|size| size.placed).max();
        let (Some(largest_read), Some(largest_expert)) = (parts().max(), largest_expert) else { return Ok(None) };
        let converted = layers.iter().flatten().map(|size| size.converted).max().unwrap_or(0);
        let buffers = ReaderBuffers { read: read_room(largest_read), converted };
        let one_each = parts().fold(0, u64::saturating_add);
        let one_each_held = layers.iter().flatten().map(|size| size.held).fold(0, u64::saturating_add);
        Ok(Some(Self {
            total_bytes: one_each.saturating_mul(n_expert),
            memory_bytes: one_each_held.saturating_mul(n_expert),
            token_bytes: one_each.saturating_mul(n_used),
            min_budget: largest_expert.saturating_mul(n_used).saturating_add(buffers.total()),
            buffers,
            layers,
        }))
    }

    /// Of a model that takes `whole` bytes with every expert in memory, what is not an expert.
    pub fn others(&self, whole: u64) -> u64 {
        whole.saturating_sub(self.memory_bytes)
    }

    /// The least that model runs in: the others, and the least memory its experts are paged
    /// through. The one rule by which a load and an estimate refuse a model.
    pub fn least(&self, whole: u64) -> u64 {
        self.others(whole).saturating_add(self.min_budget)
    }
}

/// One expert of layer `i`; `None` when the layer has not all three projections, which is a
/// dense layer, or a file whose load names what is missing.
fn layer_size(header: &ModelHeader, i: usize, n_expert: u64) -> anyhow::Result<Option<ExpertSize>> {
    let mut size = ExpertSize { parts: [0; 3], converted: 0, held: 0, placed: 0 };
    for (bytes, part) in size.parts.iter_mut().zip(PARTS) {
        let name = stack_name(i, part);
        let Ok(info) = header.tensor(&name) else { return Ok(None) };
        let all = info.nbytes()?;
        ensure!(all > 0 && all % n_expert == 0, "{name}: {all} bytes are not {n_expert} matrices");
        *bytes = all / n_expert;
        // A tensor with bytes has rows.
        let rows = info.dims.get(1).copied().unwrap_or(1);
        let padded = rows.checked_next_multiple_of(PLACED_ROWS).with_context(|| format!("{name} has {rows} rows"))?;
        let held = held_bytes(info)? / n_expert;
        let ty = require_type(info.ggml_type, &name)?;
        if ty.held().id != ty.id {
            size.converted = size.converted.max(held);
        }
        size.held = size.held.saturating_add(held);
        size.placed = size.placed.saturating_add((held / rows).saturating_mul(padded));
    }
    Ok(Some(size))
}
