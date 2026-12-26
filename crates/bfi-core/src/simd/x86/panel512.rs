//! AVX-512 kernels of `simd::prefill::AttnPanels`: 16 query rows, one per lane.
//!
//! [`score`] gives `float::dot_f32_avx2`'s bits without its shuffles: that dot keeps four
//! 8-lane accumulators over 32-float steps, i.e. 32 chains of `fma(k, q, acc)`, and adds them
//! `(a0 + a1) + (a2 + a3)` per lane, then lanes `j + (j + 4)`, then `(0 + 2) + (1 + 3)`.
//! Here a chain is one register that holds it for 16 queries, so each of those adds is one
//! vertical add, and a loaded query column serves [`KEYS`] keys.

use core::arch::x86_64::*;

use super::repack512::columns;
use crate::simd::prefill::{Lanes, PANEL_ROWS};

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
fn add<const M: usize>(mut a: [__m512; M], b: [__m512; M]) -> [__m512; M] {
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
    let sum = unsafe {
        // Lanes j + (j + 4), then (0 + 2) + (1 + 3).
        let half = |j| add::<M>(lane::<M>(pk, stride, panel, j), lane::<M>(pk, stride, panel, j + 4));
        let even = add::<M>(half(0), half(2));
        add::<M>(even, add::<M>(half(1), half(3)))
    };
    for (o, s) in out.iter_mut().zip(sum) {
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
