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
//! - `softmax`, `swiglu` and `quantize` are the scalar loops' float operations per
//!   element (`exp` is `simd::expf::exp`);
//! - a [`WideGroup`] is the type's 1-row tile per (row, token).
#![cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(dead_code))]

use std::sync::OnceLock;

use super::wide::WideGroup;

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

/// One level's table.
pub(crate) struct Prefill {
    pub attn: Option<AttnRows>,
    /// `row = softmax(row)` (`cpu::elementwise::softmax_row`'s contract).
    pub softmax: Option<fn(&mut [f32])>,
    pub swiglu: Option<SwigluFn>,
    pub quantize: Option<QuantizeFn>,
    /// 16-row group kernels by GGML weight type.
    pub wide: &'static [WideGroup],
    /// The ones to run in their place on fewer tokens than this, where that is faster.
    pub wide_short: Option<(usize, &'static [WideGroup])>,
}

/// No entry: every caller runs its own loop.
pub(crate) static NONE: Prefill = Prefill { attn: None, softmax: None, swiglu: None, quantize: None, wide: &[], wide_short: None };

/// The active level's table ([`NONE`] under `BFI_SIMD=scalar`).
pub(crate) fn active() -> &'static Prefill {
    static ACTIVE: OnceLock<&'static Prefill> = OnceLock::new();
    ACTIVE.get_or_init(|| if super::level() == super::SimdLevel::Scalar { &NONE } else { best() })
}

/// Every 16-row group table this CPU can run, the active one included.
#[cfg(test)]
pub(crate) fn wide_tables() -> Vec<&'static [WideGroup]> {
    #[cfg(target_arch = "x86_64")]
    return super::x86::wide_tables();
    #[cfg(not(target_arch = "x86_64"))]
    vec![active().wide]
}

/// The 16-row group kernel a call of `n_tokens` runs for GGML type `type_id`, if the active
/// level has one.
pub(crate) fn wide_for(type_id: u32, n_tokens: usize) -> Option<&'static WideGroup> {
    active().wide_for(n_tokens).iter().find(|w| w.type_id == type_id)
}

impl Prefill {
    /// The 16-row group kernels for calls of `n_tokens`.
    fn wide_for(&self, n_tokens: usize) -> &'static [WideGroup] {
        match self.wide_short {
            Some((from, short)) if n_tokens < from => short,
            _ => self.wide,
        }
    }
}

/// [`wide_for`] a long prompt.
#[cfg(test)]
pub(crate) fn wide(type_id: u32) -> Option<&'static WideGroup> {
    wide_for(type_id, usize::MAX)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_call_runs_the_short_tables_groups_and_every_type_is_in_both() {
        let same = |a: &'static [WideGroup], b: &'static [WideGroup]| std::ptr::eq(a, b);
        let Some((from, short)) = active().wide_short else {
            return assert!(same(active().wide_for(1), active().wide));
        };
        assert!(same(active().wide_for(from - 1), short) && same(active().wide_for(from), active().wide));
        let types = |t: &[WideGroup]| t.iter().map(|g| g.type_id).collect::<Vec<_>>();
        assert_eq!(types(short), types(active().wide));
    }
}
