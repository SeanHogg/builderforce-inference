//! The kernels a prefill added, one [`Prefill`] table per SIMD level, chosen ONCE per
//! process beside [`super::Kernels`] ([`active`]). A decode step uses them too where it has
//! the rows for them: `softmax` and `swiglu` always, [`AttnRows`] from its `min_rows`; only
//! the 16-row groups need several tokens.
//!
//! Every entry is optional: `None` (or a type missing from [`Prefill::wide`]) means the
//! caller's own loop, which is the scalar reference or the level's per-row kernel. An
//! entry gives that loop's bits, so nothing depends on which one ran:
//! - [`AttnRows::dots`] is the level's `dot_f32` per query row;
//! - [`AttnRows::add_rows`] is the level's `axpy` per key, in key order, zeros skipped;
//! - [`AttnPanels`] is those two and `softmax`, with a query row per lane;
//! - `softmax`, `swiglu` and `quantize` are the scalar loops' float operations per
//!   element (`exp` is `simd::expf::exp`);
//! - a [`WideGroup`] is the type's 1-row tile per (row, token).
#![cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]

use std::sync::OnceLock;

use super::wide::{Expand, WideGroup};

/// Most output rows one [`AttnRows::add_rows`] call takes.
pub(crate) const ADD_ROWS: usize = 4;

/// `out[r] = dot_f32(key, queries[r · key.len()..])` for every `r`.
pub(crate) type DotsFn = fn(key: &[f32], queries: &[f32], out: &mut [f32]);
/// `outs[r] += Σ_s weights[r][s] · values[s · stride..][..d]` in key order `s`, a zero
/// weight's row skipped; at most [`ADD_ROWS`] rows, each with its own number of keys.
pub(crate) type AddRowsFn = fn(outs: &mut [&mut [f32]], weights: &[&[f32]], values: &[f32], stride: usize);
/// `gate[i] = silu(gate[i]) · up[i]`.
pub(crate) type SwigluFn = fn(gate: &mut [f32], up: &[f32]);
/// `act::quantize_into`: the scale, the codes written.
pub(crate) type QuantizeFn = fn(row: &[f32], codes: &mut [i8]) -> f32;

/// Attention over F32 K/V, several query rows per pass.
#[derive(Clone, Copy)]
pub(crate) struct AttnRows {
    pub dots: DotsFn,
    pub add_rows: AddRowsFn,
    /// Fewest query rows of a unit for which this beats `dot_f32` and `axpy` per pair, as
    /// timed on a CPU of the level (`cpu::attention_blocks`); `usize::MAX` where none was.
    pub min_rows: usize,
}

/// Query rows of a panel ([`AttnPanels`]).
pub(crate) const PANEL_ROWS: usize = 16;

/// One value of each of a panel's query rows.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub(crate) struct Lanes(pub [f32; PANEL_ROWS]);

impl Lanes {
    pub const ZERO: Lanes = Lanes([0.0; PANEL_ROWS]);
}

/// At most [`PANEL_ROWS`] queries of `panel.len()` floats in the order the level's `score`
/// reads them. It scores the rows past the last query too, as any numbers.
pub(crate) type PackFn = fn(queries: &[&[f32]], panel: &mut [Lanes]);
/// `out[s].0[r] = dot_f32(keys[s · stride..][..d], query r) · scale` for a packed panel of `d`.
pub(crate) type ScoreFn = fn(panel: &[Lanes], keys: &[f32], stride: usize, scale: f32, out: &mut [Lanes]);
/// Every lane, over `s` in order, as [`Prefill::softmax`] of its own row.
pub(crate) type SoftmaxFn = fn(scores: &mut [Lanes]);
/// `outs[r] += Σ_s weights[s].0[r] · values[s · stride..][..d]` in key order `s`, a zero
/// weight's row skipped.
pub(crate) type AddPanelFn = fn(outs: &mut [&mut [f32]], weights: &[Lanes], values: &[f32], stride: usize);

/// Attention over F32 K/V with a unit's scores kept key by key, [`PANEL_ROWS`] query rows
/// side by side: a softmax and its running sums take a register of rows per key. AVX-512
/// only: with NEON's registers of 4 a Neoverse V3 prompt was no faster (run 51882335405).
#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct AttnPanels {
    pub pack: PackFn,
    pub score: ScoreFn,
    pub softmax: SoftmaxFn,
    pub add: AddPanelFn,
    /// The head widths it takes: whole steps of the level's `dot_f32`.
    pub step: usize,
    /// Fewest query rows per panel of a unit for which this beats [`AttnRows`] (a short
    /// panel costs a full one). `cpu::prefill_sizes_tests` prints the timings.
    pub min_rows: usize,
}

/// One level's table.
pub(crate) struct Prefill {
    pub attn: Option<AttnRows>,
    pub panels: Option<AttnPanels>,
    /// `row = softmax(row)` (`cpu::elementwise::softmax_row`'s contract).
    pub softmax: Option<fn(&mut [f32])>,
    pub swiglu: Option<SwigluFn>,
    pub quantize: Option<QuantizeFn>,
    /// 16-row group kernels by GGML weight type.
    pub wide: &'static [WideGroup],
    /// On a level without those: a stored 16-row group (`simd::layout`) into the two 8-row
    /// groups (`simd::repack`) of its rows, one after the other, by GGML weight type.
    pub halves: &'static [(u32, Expand)],
}

/// No entry: every caller runs its own loop.
pub(crate) static NONE: Prefill =
    Prefill { attn: None, panels: None, softmax: None, swiglu: None, quantize: None, wide: &[], halves: &[] };

/// The active level's table ([`NONE`] under `BFI_SIMD=scalar`).
pub(crate) fn active() -> &'static Prefill {
    static ACTIVE: OnceLock<&'static Prefill> = OnceLock::new();
    ACTIVE.get_or_init(|| if super::level() == super::SimdLevel::Scalar { &NONE } else { best() })
}

/// The active 16-row group kernel for GGML type `type_id`, if this level has one.
pub(crate) fn wide(type_id: u32) -> Option<&'static WideGroup> {
    active().wide.iter().find(|w| w.type_id == type_id)
}

/// The active [`Prefill::halves`] entry for GGML type `type_id`.
pub(crate) fn halves(type_id: u32) -> Option<&'static Expand> {
    active().halves.iter().find(|(id, _)| *id == type_id).map(|(_, e)| e)
}

#[cfg(target_arch = "x86_64")]
fn best() -> &'static Prefill {
    super::x86::prefill()
}

#[cfg(target_arch = "aarch64")]
fn best() -> &'static Prefill {
    super::neon::prefill()
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn best() -> &'static Prefill {
    &NONE
}
