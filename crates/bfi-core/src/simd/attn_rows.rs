//! Attention over F32 K/V, several query rows per pass
//! ([`crate::simd::prefill::AttnRows`]), written once over a level's register kernels
//! ([`RowKernels`]).
//!
//! Attention, a prefill's or a decode step's, is one `dot_f32` and one `axpy` of a head row
//! per (query, key) pair. Per pair that is also a call, a reduction and a reload and store of the output
//! row, by an instruction count (an estimate, not a measurement) more work than the
//! multiply-adds of a 128-float head; `cpu::prefill_sizes_tests` times both ways. Here a key row meets [`RowKernels::DOT_ROWS`] queries at once
//! and their reductions share one tree, and an output strip stays in registers over all
//! its keys. The bits are the level's per-pair kernels': each query keeps that kernel's own
//! accumulators, and an element's keys are added in the same order whether it is reloaded
//! per key or not.

use super::prefill::{Lanes, ADD_ROWS, PANEL_ROWS};

/// One level's register kernels under [`dots`] and [`add_rows`].
pub(super) trait RowKernels {
    /// Queries per [`RowKernels::dots_block`].
    const DOT_ROWS: usize;
    /// Floats per step of the level's `dot_f32`; a head of whole steps has no tail.
    const STEP: usize;
    /// Floats of a register.
    const LANES: usize;

    /// The level's `dot_f32` and `axpy`. SAFETY (all of this trait's functions, caller):
    /// the CPU has the level's features.
    unsafe fn dot(a: &[f32], b: &[f32]) -> f32;
    unsafe fn axpy(out: &mut [f32], w: f32, x: &[f32]);
    /// [`dots`] for exactly `DOT_ROWS` queries of whole `STEP`s.
    unsafe fn dots_block(key: &[f32], queries: &[f32], out: &mut [f32]);
    /// Whether any weight is 0.
    unsafe fn any_zero(weights: &[Lanes]) -> bool;
    /// `N · LANES` floats of `R` output rows, held in registers over `keys` keys; with
    /// `ZEROS` a zero weight's key is skipped; row `r`'s weight of key `s` is `pw[r][s · step]`.
    /// SAFETY (caller): each `po[r]` has the strip's floats, each `pw[r]` its `keys` weights, and `pv[s · stride..]` the strip's floats for every
    /// `s < keys`.
    unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], (pw, step): ([*const f32; R], usize), pv: *const f32, stride: usize, keys: usize);
}

/// Registers per output row of a wide strip; what is left of a row takes one at a time.
const WIDE: usize = 4;

/// `out[r] = dot(key, queries[r · d..][..d])`, `d = key.len()`, bit for bit.
/// SAFETY (caller): the CPU has `K`'s features.
pub(super) unsafe fn dots<K: RowKernels>(key: &[f32], queries: &[f32], out: &mut [f32]) {
    let d = key.len();
    assert!(queries.len() >= out.len() * d, "dots: {} query floats for {} rows of {d}", queries.len(), out.len());
    // A head that is not whole steps takes the per-pair kernel's own tail handling.
    let whole = if d.is_multiple_of(K::STEP) { out.len() / K::DOT_ROWS * K::DOT_ROWS } else { 0 };
    let (blocks, rest) = out.split_at_mut(whole);
    for (b, o) in blocks.chunks_exact_mut(K::DOT_ROWS).enumerate() {
        // SAFETY: the caller's.
        unsafe { K::dots_block(key, &queries[b * K::DOT_ROWS * d..(b + 1) * K::DOT_ROWS * d], o) };
    }
    for (r, o) in rest.iter_mut().enumerate() {
        // SAFETY: the caller's.
        *o = unsafe { K::dot(key, &queries[(whole + r) * d..(whole + r + 1) * d]) };
    }
}

/// Per row `r`, in key order: `axpy(outs[r], w, values[s · stride..][..d])` for every key
/// `s` with a nonzero `w = weights[r][s]`, bit for bit.
/// SAFETY (caller): the CPU has `K`'s features.
pub(super) unsafe fn add_rows<K: RowKernels>(outs: &mut [&mut [f32]], weights: &[&[f32]], values: &[f32], stride: usize) {
    assert!(outs.len() == weights.len() && outs.len() <= ADD_ROWS, "add_rows: {} rows, {} weight rows", outs.len(), weights.len());
    let Some(d) = outs.first().map(|o| o.len()) else { return };
    let most = weights.iter().map(|w| w.len()).max().unwrap_or(0);
    if most == 0 || d == 0 {
        return;
    }
    assert!(outs.iter().all(|o| o.len() == d) && (most - 1) * stride + d <= values.len(), "add_rows: {most} keys of {d}, stride {stride}");
    let common = weights.iter().map(|w| w.len()).min().unwrap_or(0);
    // SAFETY: the caller's; the slices were checked above.
    let done = unsafe {
        match outs.len() {
            1 => common_keys::<K, 1>(outs, weights, values, stride, common),
            2 => common_keys::<K, 2>(outs, weights, values, stride, common),
            3 => common_keys::<K, 3>(outs, weights, values, stride, common),
            _ => common_keys::<K, ADD_ROWS>(outs, weights, values, stride, common),
        }
    };
    // What the strips left: the common keys' last elements, then the few keys more that
    // later tokens' rows see.
    for (o, ws) in outs.iter_mut().zip(weights) {
        for (s, &w) in ws.iter().enumerate() {
            let from = if s < common { done } else { 0 };
            if w != 0.0 && from < d {
                // SAFETY: the caller's.
                unsafe { K::axpy(&mut o[from..], w, &values[s * stride + from..s * stride + d]) };
            }
        }
    }
}

/// [`add_rows`] over the first `keys` keys, which every row sees, for as many elements as
/// whole strips cover; returns that many.
/// SAFETY (caller): `K`'s features; every row is `d` floats, every weight row holds `keys`
/// weights and every key's `d` values are inside `values`.
unsafe fn common_keys<K: RowKernels, const R: usize>(outs: &mut [&mut [f32]], weights: &[&[f32]], values: &[f32], stride: usize, keys: usize) -> usize {
    let pw: [*const f32; R] = core::array::from_fn(|r| weights[r].as_ptr());
    // A zero weight skips its key. Only a call that holds one pays for the test.
    let zeros = weights.iter().any(|w| w[..keys].contains(&0.0));
    // SAFETY: the caller's bounds.
    unsafe { strips::<K, R>(outs, (pw, 1), (values.as_ptr(), stride), keys, zeros) }
}

/// The strips of `R` output rows over `keys` keys, for as many elements as whole strips
/// cover; returns that many.
/// SAFETY (caller): [`RowKernels::strip`]'s, for every element of the `R` equal rows.
unsafe fn strips<K: RowKernels, const R: usize>(outs: &mut [&mut [f32]], weights: ([*const f32; R], usize), (pv, stride): (*const f32, usize), keys: usize, zeros: bool) -> usize {
    let d = outs[0].len();
    let po: [*mut f32; R] = core::array::from_fn(|r| outs[r].as_mut_ptr());
    let mut j = 0;
    // SAFETY (both loops): the caller's bounds; j + the strip's floats <= d.
    while j + WIDE * K::LANES <= d {
        unsafe {
            let (o, v) = (po.map(|p| p.add(j)), pv.add(j));
            if zeros { K::strip::<R, WIDE, true>(o, weights, v, stride, keys) } else { K::strip::<R, WIDE, false>(o, weights, v, stride, keys) }
        }
        j += WIDE * K::LANES;
    }
    while j + K::LANES <= d {
        unsafe { K::strip::<R, 1, true>(po.map(|p| p.add(j)), weights, pv.add(j), stride, keys) };
        j += K::LANES;
    }
    j
}

/// Keys whose value rows meet a panel's every output row before the next ones are read.
/// One K/V head's rows are a page apart, so all of them share the same few L1 sets: more
/// keys than L1 has ways would be fetched from L2 again for every [`ADD_ROWS`] rows.
const PANEL_KEYS: usize = 8;

/// [`add_rows`] with the weights in panel order: `weights[s].0[r]` is row `r`'s for key `s`.
/// SAFETY (caller): the CPU has `K`'s features.
pub(super) unsafe fn add_panel<K: RowKernels>(outs: &mut [&mut [f32]], weights: &[Lanes], values: &[f32], stride: usize) {
    let (Some(d), Some(last)) = (outs.first().map(|o| o.len()), weights.len().checked_sub(1)) else { return };
    assert!(outs.len() <= PANEL_ROWS && outs.iter().all(|o| o.len() == d) && d.is_multiple_of(K::LANES), "add_panel: {} rows of {d}", outs.len());
    assert!(last * stride + d <= values.len(), "add_panel: {} keys of {d}, stride {stride}", weights.len());
    for (b, ws) in weights.chunks(PANEL_KEYS).enumerate() {
        let v = (values[b * PANEL_KEYS * stride..].as_ptr(), stride);
        // SAFETY: the caller's.
        let zeros = unsafe { K::any_zero(ws) };
        for (g, rows) in outs.chunks_mut(ADD_ROWS).enumerate() {
            let w = ws.as_ptr().cast::<f32>().wrapping_add(g * ADD_ROWS);
            // SAFETY: the rows and the values were checked above; row r's weights are lane
            // g · ADD_ROWS + r of each of `ws`.
            unsafe {
                match rows.len() {
                    1 => panel_strips::<K, 1>(rows, w, v, ws.len(), zeros),
                    2 => panel_strips::<K, 2>(rows, w, v, ws.len(), zeros),
                    3 => panel_strips::<K, 3>(rows, w, v, ws.len(), zeros),
                    _ => panel_strips::<K, ADD_ROWS>(rows, w, v, ws.len(), zeros),
                }
            }
        }
    }
}

/// [`strips`] for `R` neighbouring lanes, the first one's weights at `w`.
/// SAFETY (caller): [`strips`]'.
unsafe fn panel_strips<K: RowKernels, const R: usize>(rows: &mut [&mut [f32]], w: *const f32, v: (*const f32, usize), keys: usize, zeros: bool) {
    // SAFETY: the caller's.
    unsafe { strips::<K, R>(rows, (core::array::from_fn(|r| w.wrapping_add(r)), PANEL_ROWS), v, keys, zeros) };
}
