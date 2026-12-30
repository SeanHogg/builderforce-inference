//! Memory estimation: how much VRAM/RAM a model needs for a given context size.
//!
//! PRD §5.7 closed form (target: within ±5% of process RSS at the same `n_ctx`):
//!
//! ```text
//! rss ≈ Σ GGUF tensor bytes (header)
//!     + KV(n_ctx, n_layer_full, n_kv_heads, head_dim)
//!     + recurrent_state(n_layer_delta)
//!     + activations(n_embd, n_ctx)
//!     + RUNTIME_OVERHEAD_BYTES
//!
//! KV          = full_attn_layers × 2 × n_ctx × row_bytes(kv_dtype, n_kv_heads, head_dim)
//!               (f32: n_kv_heads × head_dim × 4; q8_0: 34 bytes per 32 values;
//!               1 instead of 2 where the values are a part of the key rows)
//! recurrent   = delta_net_layers × 4 × delta_layer_values   // as the load says, conv history included
//! activations = (4 × n_embd × 4)           // reused decode buffers
//!             + (n_embd × pass × 4)        // prefill residual of one pass
//!             + step_memory(pass, n_ctx)   // what a layer holds beside it, by the family's count
//! pass        = min(n_ctx, 4096)           // a longer prompt goes through in several
//! ```
//!
//! The weights are counted as they are held in memory (`bfi_models::weight_memory`), where a
//! type that is converted takes more than in the file.
//!
//! What a sequence keeps, the layers with a KV cache and the bytes of the others, is
//! `bfi_models::sequence_shape`: the load's own config of any architecture, so the estimate has
//! no formula for a kind of layer. The layers are the blocks a forward runs: the MTP blocks
//! `block_count` includes keep no state. A [`FitShape`] made by hand without
//! `delta_layer_values` has `n_kv_heads × head_dim²` values a layer.
//!
//! Header-only: no weight mapping, no network. A header the load refuses
//! (`bfi_models::check_header`) is refused here too.
//!
//! The KV row size is `bfi_models::kv_cache::row_bytes`, the one sizing the load and
//! `kv_plan` use; the header estimate takes the cache type a native CPU load uses
//! (`BFI_KV_TYPE`, else f32) or an explicit one ([`FitReport::from_header_as`]).
//!
//! [`FitShape`] is the same formula without a GGUF (synthetic tests).

use std::path::Path;

use anyhow::{anyhow, Result};
use bfi_core::DType;
use bfi_gguf::ModelHeader;
use bfi_models::{check_header, kv_cache, sequence_shape, step_memory, weight_memory, KvValues, SequenceShape, StepMemory};

use crate::expert_memory::PLANNED_CONTEXT;

/// Bytes per value of the recurrent (gated-delta) state, always f32 in `SeqState`.
const RECURRENT_STATE_BYTES: u64 = 4;
/// Bytes per value of the f32 activation working set.
const ACTIVATION_BYTES: u64 = 4;
/// Runtime code + allocator + buffers. Kept as data (PRD: measured per backend later).
pub const RUNTIME_OVERHEAD_BYTES: u64 = 100 * 1024 * 1024;
/// Decode/prefill batch used for the activations term.
const BATCH: u64 = 1;
/// Reused f32 buffers per layer (residual, attn, gate, up) — inference, not 2× weights.
const ACT_BUFFERS: u64 = 4;
/// Upper bound for `max_ctx_that_fits` when KV is free or the header has no cap.
const MAX_CTX_SEARCH: usize = 262_144;

/// Memory breakdown for a model at a given context size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitBreakdown {
    /// Total weight bytes (from header).
    pub weights: u64,
    /// KV cache for full-attention layers at this context.
    pub kv_cache: u64,
    /// Recurrent state for delta-net layers (does not grow with ctx).
    pub recurrent_state: u64,
    /// Estimated activation memory (batch=1 inference working set).
    pub activations: u64,
    /// Runtime overhead (code, allocator, etc.).
    pub overhead: u64,
}

impl FitBreakdown {
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.kv_cache)
            .saturating_add(self.recurrent_state)
            .saturating_add(self.activations)
            .saturating_add(self.overhead)
    }

    /// Absolute error of `observed_rss` vs this estimate, as a percent of observed.
    /// Target: `< 5.0` against process RSS at the same shape.
    pub fn rss_error_pct(&self, observed_rss: u64) -> f64 {
        if observed_rss == 0 {
            return if self.total() == 0 { 0.0 } else { 100.0 };
        }
        let est = self.total() as f64;
        (est - observed_rss as f64).abs() / observed_rss as f64 * 100.0
    }
}

/// Closed-form RSS inputs (no GGUF). Public so tests and `bfi fit` share one formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitShape {
    pub weights: u64,
    pub full_attn_layers: usize,
    pub delta_net_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kv_values: KvValues,
    pub n_embd: usize,
    pub n_ctx: usize,
    /// The KV cache type (`kv_cache::effective` applies: a head dim that is not whole
    /// blocks is sized as f32, as it is allocated).
    pub kv_dtype: DType,
    /// The f32 values one delta layer keeps, state and conv history; `None` for a model
    /// without delta layers, or `n_kv_heads × head_dim²` in a shape made by hand.
    pub delta_layer_values: Option<u64>,
    /// What a layer of a prefill holds beside the K/V and the residual.
    pub step: StepMemory,
}

impl FitShape {
    /// The shape of the model `header` describes at `n_ctx`, its KV cache in the type a
    /// load uses without an explicit one. Its sizes at another context are this shape with
    /// another `n_ctx`: the header is read once, not once for each context tried.
    pub fn from_header(header: &ModelHeader, n_ctx: usize) -> Result<Self> {
        Self::from_header_as(header, n_ctx, kv_cache::kv_dtype())
    }

    /// [`FitShape::from_header`] with the KV cache in `kv_dtype`.
    pub(crate) fn from_header_as(header: &ModelHeader, n_ctx: usize, kv_dtype: DType) -> Result<Self> {
        let weights = weight_memory(header).map_err(|e| anyhow!("tensor sizes from header: {e}"))?;
        // The load's own parse: a header it refuses gets no estimate.
        let n_layer = check_header(header)?.n_layer;
        let SequenceShape { kv, recurrent_bytes } = sequence_shape(header)?;
        let delta_net_layers = n_layer - kv.n_layer;
        let n_embd = header.arch_u64("embedding_length").unwrap_or(0);
        Ok(Self {
            weights,
            full_attn_layers: kv.n_layer,
            delta_net_layers,
            n_kv_heads: kv.n_head_kv,
            head_dim: kv.head_dim,
            kv_values: kv.values,
            n_embd: usize::try_from(n_embd).unwrap_or(usize::MAX),
            n_ctx,
            kv_dtype,
            // Every delta layer of a model keeps the same.
            delta_layer_values: recurrent_bytes.checked_div(delta_net_layers as u64 * RECURRENT_STATE_BYTES),
            step: step_memory(header, kv_dtype)?,
        })
    }

    pub fn kv_cache_bytes(&self) -> u64 {
        (self.full_attn_layers as u64)
            .saturating_mul(self.kv_values.tensors())
            .saturating_mul(self.n_ctx as u64)
            .saturating_mul(kv_cache::row_bytes(self.kv_dtype, self.n_kv_heads, self.head_dim))
    }

    pub fn recurrent_bytes(&self) -> u64 {
        let layer = self.delta_layer_values.unwrap_or_else(|| {
            let head_dim = self.head_dim as u64;
            (self.n_kv_heads as u64).saturating_mul(head_dim).saturating_mul(head_dim)
        });
        (self.delta_net_layers as u64).saturating_mul(layer).saturating_mul(RECURRENT_STATE_BYTES)
    }

    pub fn activations_bytes(&self) -> u64 {
        let decode_ws = BATCH
            .saturating_mul(self.n_embd as u64)
            .saturating_mul(ACTIVATION_BYTES)
            .saturating_mul(ACT_BUFFERS);
        // A longer prompt is computed in passes of this length.
        let pass = self.n_ctx.min(PLANNED_CONTEXT) as u64;
        let prefill_ws = (self.n_embd as u64)
            .saturating_mul(pass)
            .saturating_mul(ACTIVATION_BYTES);
        decode_ws.saturating_add(prefill_ws).saturating_add(self.step.bytes(pass, self.n_ctx as u64))
    }

    pub fn rss_bytes(&self) -> u64 {
        self.breakdown().total()
    }

    /// What this model, a draft, adds to its target: one pass runs at a time, so the two share
    /// the rest.
    pub fn weights_and_kv(&self) -> u64 {
        self.weights.saturating_add(self.kv_cache_bytes())
    }

    pub fn breakdown(&self) -> FitBreakdown {
        FitBreakdown {
            weights: self.weights,
            kv_cache: self.kv_cache_bytes(),
            recurrent_state: self.recurrent_bytes(),
            activations: self.activations_bytes(),
            overhead: RUNTIME_OVERHEAD_BYTES,
        }
    }
}

/// Fit report: can this model+context fit in the given budget?
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitReport {
    /// True if the model fits in the budget.
    pub fits: bool,
    /// Memory needed in bytes.
    pub need_bytes: u64,
    /// Available budget in bytes.
    pub budget_bytes: u64,
    /// Breakdown of memory usage.
    pub breakdown: FitBreakdown,
    /// Maximum context size that fits in the budget.
    pub max_ctx_that_fits: usize,
    /// Device: "cuda", "cpu", etc.
    pub device: String,
}

impl FitReport {
    /// PRD §5.7 estimate from a GGUF header (no weights, no I/O), the KV cache in the
    /// type a native CPU load uses without an explicit `kvDtype` (`BFI_KV_TYPE`, else f32).
    pub fn from_header(
        header: &ModelHeader,
        ctx: usize,
        budget_bytes: u64,
        device: &str,
    ) -> Result<Self> {
        Self::from_header_as(header, ctx, budget_bytes, device, kv_cache::kv_dtype())
    }

    /// [`FitReport::from_header`] with the KV cache in `kv_dtype`.
    pub fn from_header_as(
        header: &ModelHeader,
        ctx: usize,
        budget_bytes: u64,
        device: &str,
        kv_dtype: DType,
    ) -> Result<Self> {
        let shape = FitShape::from_header_as(header, ctx, kv_dtype)?;
        let breakdown = shape.breakdown();
        let need_bytes = breakdown.total();
        Ok(Self {
            fits: need_bytes <= budget_bytes,
            need_bytes,
            budget_bytes,
            max_ctx_that_fits: find_max_ctx(shape, budget_bytes),
            device: device.to_string(),
            breakdown,
        })
    }
}

/// Estimate memory needed for a local GGUF at a given context size.
///
/// Reads only the header (stops before tensor data). Device is `"cpu"`.
pub fn fit(path: &Path, ctx: usize, budget_bytes: u64) -> Result<FitReport> {
    let header = ModelHeader::open(path).map_err(|e| anyhow!("GGUF header {}: {e}", path.display()))?;
    FitReport::from_header(&header, ctx, budget_bytes, "cpu")
}

/// `n` bytes for a person: `18.35 GiB`.
pub fn format_bytes(n: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let x = n as f64;
    if x >= GIB {
        format!("{:.2} GiB", x / GIB)
    } else if x >= MIB {
        format!("{:.2} MiB", x / MIB)
    } else if x >= KIB {
        format!("{:.2} KiB", x / KIB)
    } else {
        format!("{n} B")
    }
}

/// The largest context at which `shape` needs at most `budget` bytes, 0 when none does.
fn find_max_ctx(shape: FitShape, budget: u64) -> usize {
    let fits = |n_ctx: usize| FitShape { n_ctx, ..shape }.rss_bytes() <= budget;
    if !fits(0) {
        return 0;
    }
    let mut low = 0usize;
    let mut high = MAX_CTX_SEARCH;
    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

#[cfg(test)]
#[path = "fit/header_fixture.rs"]
pub(crate) mod header_fixture;
#[cfg(test)]
#[path = "fit/tests.rs"]
mod tests;
#[cfg(test)]
#[path = "fit/refused_tests.rs"]
mod refused_tests;
#[cfg(test)]
#[path = "fit/qwen35_tests.rs"]
mod qwen35_tests;
#[cfg(test)]
#[path = "fit/load_shape_tests.rs"]
mod load_shape_tests;
