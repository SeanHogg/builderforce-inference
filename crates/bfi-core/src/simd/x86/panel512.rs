//! AVX-512 kernels of `simd::prefill::AttnPanels`: 16 query rows, one per lane.
//!
//! [`score`] gives `float::dot_f32_avx2`'s bits without its shuffles: that dot keeps four
//! 8-lane accumulators over 32-float steps, i.e. 32 chains of `fma(k, q, acc)`, and adds them
//! `(a0 + a1) + (a2 + a3)` per lane, then lanes `j + (j + 4)`, then `(0 + 2) + (1 + 3)`.
//! Here a chain is one register that holds it for 16 queries, so each of those adds is one
//! vertical add, and a loaded query column serves [`KEYS`] keys.

use core::arch::x86_64::*;

use super::attn512::Avx512Rows;
use super::repack512::columns;
use crate::simd::attn_rows::strips;
use crate::simd::prefill::{Lanes, ADD_ROWS, PANEL_ROWS};

/// Keys per pass: 4 chains of each fill 16 registers; the sums and a column take 13 more.
const KEYS: usize = 4;
/// Floats per step of the AVX2 dot: 4 accumulators × 8 lanes.
pub(super) const STEP: usize = 32;

/// `panel[i].0[r] = queries[r][i]`; the lanes past the last query repeat the first one.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn pack(queries: &[&[f32]], panel: &mut [Lanes]) {
    let d = panel.len();
    assert!((1..=PANEL_ROWS).contains(&queries.len()) && d.is_multiple_of(STEP) && queries.iter().all(|q| q.len() == d), "pack: {} queries for {d} columns", queries.len());
    let rows: [*const u8; PANEL_ROWS] = core::array::from_fn(|r| queries[if r < queries.len() { r } else { 0 }].as_ptr().cast());
    for (b, out) in panel.chunks_exact_mut(8).enumerate() {
        // SAFETY: 8 floats from element 8b lie inside every query; each column is 64 bytes.
        unsafe {
            for (o, c) in out.iter_mut().zip(columns(&rows, b * 32)) {
                _mm512_store_si512(o.0.as_mut_ptr().cast(), c);
            }
        }
    }
}

/// Lane `j` of `(a0 + a1) + (a2 + a3)` for each of `M` keys and every query.
/// SAFETY (caller): key `m`'s `d` floats at `pk + m · stride`, `d` whole [`STEP`]s and columns.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn lane<const M: usize>(pk: *const f32, stride: usize, panel: &[Lanes], j: usize) -> [__m512; M] {
    let mut acc = [[_mm512_setzero_ps(); 4]; M];
    let mut i = j;
    while i < panel.len() {
        for n in 0..4 {
            // SAFETY: i + 8n < d (whole steps, j < 8).
            unsafe {
                let q = _mm512_load_ps(panel.get_unchecked(i + 8 * n).0.as_ptr());
                for (m, acc) in acc.iter_mut().enumerate() {
                    acc[n] = _mm512_fmadd_ps(_mm512_set1_ps(*pk.add(m * stride + i + 8 * n)), q, acc[n]);
                }
            }
        }
        i += STEP;
    }
    acc.map(|a| _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])))
}

/// `a[m] + b[m]`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn sum<const M: usize>(mut a: [__m512; M], b: [__m512; M]) -> [__m512; M] {
    for (a, b) in a.iter_mut().zip(b) {
        *a = _mm512_add_ps(*a, b);
    }
    a
}

/// [`score`] of `M` keys from `pk` on. SAFETY (caller): as [`lane`]'s.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn score_keys<const M: usize>(pk: *const f32, stride: usize, panel: &[Lanes], scale: f32, out: &mut [Lanes]) {
    assert_eq!(out.len(), M);
    // SAFETY: the caller's.
    let dots = unsafe {
        // Lanes j + (j + 4), then (0 + 2) + (1 + 3).
        let half = |j| sum::<M>(lane::<M>(pk, stride, panel, j), lane::<M>(pk, stride, panel, j + 4));
        let even = sum::<M>(half(0), half(2));
        sum::<M>(even, sum::<M>(half(1), half(3)))
    };
    for (o, s) in out.iter_mut().zip(dots) {
        // SAFETY: 16 aligned floats.
        unsafe { _mm512_store_ps(o.0.as_mut_ptr(), _mm512_mul_ps(s, _mm512_set1_ps(scale))) };
    }
}

/// `out[s].0[r] = dot_f32_avx2(key s, query r) · scale`, key `s` at `keys[s · stride..]`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn score(panel: &[Lanes], keys: &[f32], stride: usize, scale: f32, out: &mut [Lanes]) {
    let d = panel.len();
    assert!(d.is_multiple_of(STEP) && (out.is_empty() || (out.len() - 1) * stride + d <= keys.len()), "score: {} keys of {d}, stride {stride}", out.len());
    let whole = out.len() / KEYS * KEYS;
    let (blocks, rest) = out.split_at_mut(whole);
    // SAFETY (both loops): every key's d floats are inside `keys`, checked above.
    for (b, o) in blocks.chunks_exact_mut(KEYS).enumerate() {
        unsafe { score_keys::<KEYS>(keys.as_ptr().add(b * KEYS * stride), stride, panel, scale, o) };
    }
    for (s, o) in rest.chunks_exact_mut(1).enumerate() {
        unsafe { score_keys::<1>(keys.as_ptr().add((whole + s) * stride), stride, panel, scale, o) };
    }
}

/// Keys whose value rows meet a panel's every output row before the next ones are read.
/// One K/V head's rows are a page apart, so all of them share the same few L1 sets: more
/// keys than L1 has ways would be fetched from L2 again for every [`ADD_ROWS`] rows.
const PANEL_KEYS: usize = 8;

/// Whether any weight is 0.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn any_zero(weights: &[Lanes]) -> bool {
    // SAFETY: 16 aligned floats.
    let zeros = |w: &Lanes| unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_load_ps(w.0.as_ptr()), _mm512_setzero_ps()) };
    weights.iter().fold(0, |any, w| any | zeros(w)) != 0
}

/// `simd::attn_rows::add_rows` with the weights in panel order: `weights[s].0[r]` is row
/// `r`'s for key `s`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn add(outs: &mut [&mut [f32]], weights: &[Lanes], values: &[f32], stride: usize) {
    let (Some(d), Some(last)) = (outs.first().map(|o| o.len()), weights.len().checked_sub(1)) else { return };
    assert!(outs.len() <= PANEL_ROWS && outs.iter().all(|o| o.len() == d) && d.is_multiple_of(STEP), "add: {} rows of {d}", outs.len());
    assert!(last * stride + d <= values.len(), "add: {} keys of {d}, stride {stride}", weights.len());
    for (b, ws) in weights.chunks(PANEL_KEYS).enumerate() {
        let v = (values[b * PANEL_KEYS * stride..].as_ptr(), stride);
        let zeros = any_zero(ws);
        for (g, rows) in outs.chunks_mut(ADD_ROWS).enumerate() {
            let w = ws.as_ptr().cast::<f32>().wrapping_add(g * ADD_ROWS);
            // SAFETY: the rows and the values were checked above; row r's weights are lane
            // g · ADD_ROWS + r of each of `ws`.
            unsafe {
                match rows.len() {
                    1 => panel_strips::<1>(rows, w, v, ws.len(), zeros),
                    2 => panel_strips::<2>(rows, w, v, ws.len(), zeros),
                    3 => panel_strips::<3>(rows, w, v, ws.len(), zeros),
                    _ => panel_strips::<ADD_ROWS>(rows, w, v, ws.len(), zeros),
                }
            }
        }
    }
}

/// [`strips`] for `R` neighbouring lanes, the first one's weights at `w`.
/// SAFETY (caller): [`strips`]', and AVX-512 VNNI.
unsafe fn panel_strips<const R: usize>(rows: &mut [&mut [f32]], w: *const f32, v: (*const f32, usize), keys: usize, zeros: bool) {
    // SAFETY: the caller's.
    unsafe { strips::<Avx512Rows, R>(rows, (core::array::from_fn(|r| w.wrapping_add(r)), PANEL_ROWS), v, keys, zeros) };
}
