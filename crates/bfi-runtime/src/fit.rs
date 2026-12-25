//! Memory estimation: how much VRAM/RAM a model needs for a given context size.
//!
//! PRD §5.7 closed form (target: within ±5% of process RSS at the same `n_ctx`):
//!
//! ```text
//! rss ≈ Σ GGUF tensor bytes (header)
//!     + KV(n_ctx, n_layer_full, n_kv_heads, head_dim)
//!     + recurrent_state(n_layer_delta, n_kv_heads, head_dim)
//!     + activations(n_embd, n_ctx)
//!     + RUNTIME_OVERHEAD_BYTES
//!
//! KV          = full_attn_layers × 2 × n_ctx × row_bytes(kv_dtype, n_kv_heads, head_dim)
//!               (f32: n_kv_heads × head_dim × 4; q8_0: 34 bytes per 32 values)
//! recurrent   = delta_net_layers × n_kv_heads × head_dim × head_dim × 4
//! activations = (4 × n_embd × 4)           // reused decode buffers
//!             + (n_embd × n_ctx × 4)       // prefill residual of n_ctx tokens
//! ```
//!
//! Layer kinds come from `{arch}.attention.layer_types` when present. `qwen35` without
//! that key uses the 3+1 hybrid (`(il+1)%4==0` is full attention). Other archs default
//! to all full-attention. Header-only: no weight mapping, no network.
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
use bfi_models::{kv_cache, layer_kinds};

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
    pub n_embd: usize,
    pub n_ctx: usize,
    /// The KV cache type (`kv_cache::effective` applies: a head dim that is not whole
    /// blocks is sized as f32, as it is allocated).
    pub kv_dtype: DType,
}

impl FitShape {
    /// The shape of the model `header` describes at `n_ctx`, its KV cache in the type a
    /// load uses without an explicit one. Its sizes at another context are this shape with
    /// another `n_ctx`: the header is read once, not once for each context tried.
    pub fn from_header(header: &ModelHeader, n_ctx: usize) -> Result<Self> {
        let (layout, weights) = measure(header, kv_cache::kv_dtype())?;
        Ok(as_shape(&layout, weights, n_ctx))
    }

    pub fn kv_cache_bytes(&self) -> u64 {
        (self.full_attn_layers as u64)
            .saturating_mul(2)
            .saturating_mul(self.n_ctx as u64)
            .saturating_mul(kv_cache::row_bytes(self.kv_dtype, self.n_kv_heads, self.head_dim))
    }

    pub fn recurrent_bytes(&self) -> u64 {
        (self.delta_net_layers as u64)
            .saturating_mul(self.n_kv_heads as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(RECURRENT_STATE_BYTES)
    }

    pub fn activations_bytes(&self) -> u64 {
        let decode_ws = BATCH
            .saturating_mul(self.n_embd as u64)
            .saturating_mul(ACTIVATION_BYTES)
            .saturating_mul(ACT_BUFFERS);
        let prefill_ws = (self.n_embd as u64)
            .saturating_mul(self.n_ctx as u64)
            .saturating_mul(ACTIVATION_BYTES);
        decode_ws.saturating_add(prefill_ws)
    }

    pub fn rss_bytes(&self) -> u64 {
        self.breakdown().total()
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
        let (layout, weights) = measure(header, kv_dtype)?;
        let breakdown = breakdown_at(&layout, weights, ctx);
        let need_bytes = breakdown.total();
        Ok(Self {
            fits: need_bytes <= budget_bytes,
            need_bytes,
            budget_bytes,
            max_ctx_that_fits: find_max_ctx(&layout, weights, budget_bytes),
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

/// Model layout extracted from GGUF header.
#[derive(Debug, Clone)]
struct ModelLayout {
    full_attn_layers: usize,
    delta_net_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_embd: usize,
    #[allow(dead_code)]
    n_layer: usize,
    kv_dtype: DType,
}

/// What `header` says of the model whatever its context: its layout and its weights' bytes.
fn measure(header: &ModelHeader, kv_dtype: DType) -> Result<(ModelLayout, u64)> {
    let weights = header.weight_bytes().map_err(|e| anyhow!("tensor sizes from header: {e}"))?;
    Ok((ModelLayout { kv_dtype, ..model_layout(header)? }, weights))
}

fn model_layout(header: &ModelHeader) -> Result<ModelLayout> {
    let arch = header
        .architecture()
        .ok_or_else(|| anyhow!("missing architecture"))?;

    let n_layer = header
        .get_u64(&format!("{arch}.block_count"))
        .unwrap_or(0) as usize;

    let n_embd = header
        .get_u64(&format!("{arch}.embedding_length"))
        .unwrap_or(0) as usize;

    let n_head = header
        .get_u64(&format!("{arch}.attention.head_count"))
        .unwrap_or(0) as usize;

    let n_kv_heads = header
        .get_u64(&format!("{arch}.attention.head_count_kv"))
        .map(|v| v as usize)
        .unwrap_or(n_head);

    let head_dim = header
        .get_u64(&format!("{arch}.attention.head_dim"))
        .or_else(|| header.get_u64(&format!("{arch}.attention.key_length")))
        .map(|v| v as usize)
        .unwrap_or_else(|| n_embd.checked_div(n_head).unwrap_or(0));

    let (full_attn_layers, delta_net_layers) = count_layer_kinds(header, arch, n_layer);

    Ok(ModelLayout {
        full_attn_layers,
        delta_net_layers,
        n_kv_heads,
        head_dim,
        n_embd,
        n_layer,
        kv_dtype: DType::F32,
    })
}

/// `true` = recurrent / gated-delta.
fn count_layer_kinds(header: &ModelHeader, arch: &str, n_layer: usize) -> (usize, usize) {
    let kinds = layer_kinds::recurrent_layers(header, arch, n_layer);
    let delta = kinds.iter().filter(|r| **r).count();
    let full = n_layer.saturating_sub(delta);
    (full, delta)
}

fn as_shape(layout: &ModelLayout, weights: u64, ctx: usize) -> FitShape {
    FitShape {
        weights,
        full_attn_layers: layout.full_attn_layers,
        delta_net_layers: layout.delta_net_layers,
        n_kv_heads: layout.n_kv_heads,
        head_dim: layout.head_dim,
        n_embd: layout.n_embd,
        n_ctx: ctx,
        kv_dtype: layout.kv_dtype,
    }
}

fn breakdown_at(layout: &ModelLayout, weights: u64, ctx: usize) -> FitBreakdown {
    as_shape(layout, weights, ctx).breakdown()
}

fn need_at(layout: &ModelLayout, weights: u64, ctx: usize) -> u64 {
    breakdown_at(layout, weights, ctx).total()
}

fn find_max_ctx(layout: &ModelLayout, weights: u64, budget: u64) -> usize {
    if need_at(layout, weights, 0) > budget {
        return 0;
    }
    let mut low = 0usize;
    let mut high = MAX_CTX_SEARCH;
    while low < high {
        let mid = (low + high).div_ceil(2);
        if need_at(layout, weights, mid) <= budget {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

#[cfg(test)]
#[path = "fit/tests.rs"]
mod tests;
