//! NEON register kernels of `simd::attn_rows`. The bits are [`super::float`]'s:
//! - [`dots4`]: `dot_f32_neon` keeps four 4-lane accumulators over 16-float steps, added
//!   `(a0 + a1) + (a2 + a3)`, then pairwise across. One row alone leaves the multiplier
//!   waiting on its four chains; four rows fill it.
//! - [`pack`] and [`score`]: a panel is its 16 queries back to back, dotted by [`dots4`].
//! - `strip`: `axpy_neon` is `o + w·v`, a multiply, then an add.

use core::arch::aarch64::*;

use super::float::{axpy_neon, dot_f32_neon};
use crate::simd::attn_rows::RowKernels;
use crate::simd::prefill::{Lanes, PANEL_ROWS};

/// Queries per pass, and the floats of a step (4 accumulators × 4 lanes).
const DOT_ROWS: usize = 4;
pub(super) const STEP: usize = 16;

pub(super) struct NeonRows;

// SAFETY (every function): NEON is baseline on aarch64; the bounds are the trait's.
impl RowKernels for NeonRows {
    const DOT_ROWS: usize = DOT_ROWS;
    const STEP: usize = STEP;
    const LANES: usize = 4;

    unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe { dot_f32_neon(a, b) }
    }
    unsafe fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
        unsafe { axpy_neon(out, w, x) }
    }
    unsafe fn dots_block(key: &[f32], queries: &[f32], out: &mut [f32]) {
        unsafe { dots4(key, queries, out) }
    }
    unsafe fn any_zero(weights: &[Lanes]) -> bool {
        weights.iter().fold(false, |any, w| w.0.iter().fold(any, |any, &w| any | (w == 0.0)))
    }
    #[target_feature(enable = "neon")]
    unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], (pw, step): ([*const f32; R], usize), pv: *const f32, stride: usize, keys: usize) {
        // SAFETY (whole body): the caller's bounds.
        unsafe {
            let mut acc: [[float32x4_t; N]; R] = core::array::from_fn(|r| core::array::from_fn(|n| vld1q_f32(po[r].add(4 * n))));
            for s in 0..keys {
                let v: [float32x4_t; N] = core::array::from_fn(|n| vld1q_f32(pv.add(s * stride + 4 * n)));
                for (acc, pw) in acc.iter_mut().zip(&pw) {
                    let w = *pw.add(s * step);
                    if ZEROS && w == 0.0 {
                        continue;
                    }
                    for (a, &v) in acc.iter_mut().zip(&v) {
                        *a = vaddq_f32(*a, vmulq_n_f32(v, w));
                    }
                }
            }
            for (po, acc) in po.iter().zip(&acc) {
                for (n, &a) in acc.iter().enumerate() {
                    vst1q_f32(po.add(4 * n), a);
                }
            }
        }
    }
}

/// `out[r] = dot_f32_neon(key, query r)` for [`DOT_ROWS`] queries of whole [`STEP`]s.
#[target_feature(enable = "neon")]
fn dots4(key: &[f32], queries: &[f32], out: &mut [f32]) {
    let d = key.len();
    assert!(d.is_multiple_of(STEP) && queries.len() == DOT_ROWS * d && out.len() == DOT_ROWS);
    let (pk, pq) = (key.as_ptr(), queries.as_ptr());
    let mut acc = [[vdupq_n_f32(0.0); 4]; DOT_ROWS];
    for i in (0..d).step_by(STEP) {
        for n in 0..4 {
            // SAFETY: i + 16 <= d (whole steps); query r's floats are r·d.. + d.
            unsafe {
                let k = vld1q_f32(pk.add(i + 4 * n));
                for (r, acc) in acc.iter_mut().enumerate() {
                    acc[n] = vfmaq_f32(acc[n], k, vld1q_f32(pq.add(r * d + i + 4 * n)));
                }
            }
        }
    }
    let s = acc.map(|a| vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
    let all = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3]));
    // SAFETY: `out` is 4 floats.
    unsafe { vst1q_f32(out.as_mut_ptr(), all) };
}

/// `queries` back to back in `panel`, zeros after the last.
pub(super) fn pack(queries: &[&[f32]], panel: &mut [Lanes]) {
    let d = panel.len();
    assert!(queries.len() <= PANEL_ROWS && queries.iter().all(|q| q.len() == d), "pack: {} queries for {d} columns", queries.len());
    // SAFETY: `Lanes` is `PANEL_ROWS` floats and nothing else (repr C, 64 bytes, align 64).
    let floats = unsafe { core::slice::from_raw_parts_mut(panel.as_mut_ptr().cast::<f32>(), PANEL_ROWS * d) };
    let (used, rest) = floats.split_at_mut(queries.len() * d);
    for (o, q) in used.chunks_exact_mut(d.max(1)).zip(queries) {
        o.copy_from_slice(q);
    }
    rest.fill(0.0);
}

/// `out[s].0[r] = dot_f32_neon(key s, query r) · scale`, key `s` at `keys[s · stride..]`.
#[target_feature(enable = "neon")]
pub(super) fn score(panel: &[Lanes], keys: &[f32], stride: usize, scale: f32, out: &mut [Lanes]) {
    let d = panel.len();
    // SAFETY: as in [`pack`].
    let queries = unsafe { core::slice::from_raw_parts(panel.as_ptr().cast::<f32>(), PANEL_ROWS * d) };
    for (s, out) in out.iter_mut().enumerate() {
        let key = &keys[s * stride..s * stride + d];
        for (q, o) in queries.chunks_exact(DOT_ROWS * d).zip(out.0.chunks_exact_mut(DOT_ROWS)) {
            dots4(key, q, o);
        }
        out.0.iter_mut().for_each(|o| *o *= scale);
    }
}
