//! AVX2 register kernels of `simd::attn_rows`. The bits are the per-pair kernels':
//! - `dots_block`: `float::dot_f32_avx2`'s four accumulators and its reduction, per query.
//! - `strip`: `float::axpy_avx2` is `fma(w, v, o)` per element.

use core::arch::x86_64::*;

use super::float::{axpy_avx2, dot_f32_avx2, DOT_STEP as STEP};
use super::hsum;
use crate::simd::attn_rows::RowKernels;

/// Queries per pass: with four accumulators each and the key's registers, two fit in 16.
const DOT_ROWS: usize = 2;
/// Floats of a register.
const LANES: usize = 8;
/// Accumulators per query.
const ACCS: usize = STEP / LANES;

pub(super) struct Avx2Rows;

// SAFETY (every function): the trait's callers have AVX2 + FMA + F16C and keep its bounds.
impl RowKernels for Avx2Rows {
    const DOT_ROWS: usize = DOT_ROWS;
    const STEP: usize = STEP;
    const LANES: usize = LANES;

    unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe { dot_f32_avx2(a, b) }
    }
    unsafe fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
        unsafe { axpy_avx2(out, w, x) }
    }
    unsafe fn dots_block(key: &[f32], queries: &[f32], out: &mut [f32]) {
        unsafe { dots2(key, queries, out) }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], pw: ([*const f32; R], usize), pv: *const f32, stride: usize, keys: usize) {
        // With no keys the caller need not provide a value row to offset.
        if keys == 0 {
            return;
        }
        // Four rows of four registers would spill, so a strip goes two registers at a time.
        let mut n = 0;
        // SAFETY (both calls): the caller's bounds; n + the columns taken <= N.
        while n + 2 <= N {
            unsafe { columns::<R, 2, ZEROS>(po.map(|p| p.add(LANES * n)), pw, pv.add(LANES * n), stride, keys) };
            n += 2;
        }
        if n < N {
            unsafe { columns::<R, 1, ZEROS>(po.map(|p| p.add(LANES * n)), pw, pv.add(LANES * n), stride, keys) };
        }
    }
}

/// [`RowKernels::strip`] of `C` registers per row. SAFETY (caller): as there.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
// As `attn512`'s strip: `c` and `r` index a vector array and offset a raw pointer at once.
#[allow(clippy::needless_range_loop)]
unsafe fn columns<const R: usize, const C: usize, const ZEROS: bool>(po: [*mut f32; R], (pw, step): ([*const f32; R], usize), pv: *const f32, stride: usize, keys: usize) {
    // SAFETY (whole body): the caller's bounds.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); C]; R];
        for r in 0..R {
            for c in 0..C {
                acc[r][c] = _mm256_loadu_ps(po[r].add(LANES * c));
            }
        }
        for s in 0..keys {
            let row = pv.add(s * stride);
            let mut v = [_mm256_setzero_ps(); C];
            for c in 0..C {
                v[c] = _mm256_loadu_ps(row.add(LANES * c));
            }
            for r in 0..R {
                let w = _mm256_set1_ps(*pw[r].add(s * step));
                // `w != 0.0`, true for a NaN as in the scalar test.
                let used = _mm256_cmp_ps::<_CMP_NEQ_UQ>(w, _mm256_setzero_ps());
                for c in 0..C {
                    let sum = _mm256_fmadd_ps(w, v[c], acc[r][c]);
                    // A skipped key keeps the accumulator, whatever `0 · v` is.
                    acc[r][c] = if ZEROS { _mm256_blendv_ps(acc[r][c], sum, used) } else { sum };
                }
            }
        }
        for r in 0..R {
            for c in 0..C {
                _mm256_storeu_ps(po[r].add(LANES * c), acc[r][c]);
            }
        }
    }
}

/// `out[r] = dot_f32_avx2(key, query r)` for [`DOT_ROWS`] queries of whole [`STEP`]s.
#[target_feature(enable = "avx2,fma,f16c")]
fn dots2(key: &[f32], queries: &[f32], out: &mut [f32]) {
    let d = key.len();
    assert!(d.is_multiple_of(STEP) && queries.len() == DOT_ROWS * d && out.len() == DOT_ROWS);
    let (pk, pq) = (key.as_ptr(), queries.as_ptr());
    let mut acc = [[_mm256_setzero_ps(); ACCS]; DOT_ROWS];
    for i in (0..d).step_by(STEP) {
        for a in 0..ACCS {
            let at = i + LANES * a;
            // SAFETY: at + 8 <= i + 32 <= d (whole steps); query r's floats are r·d.. + d.
            unsafe {
                let k = _mm256_loadu_ps(pk.add(at));
                for (r, acc) in acc.iter_mut().enumerate() {
                    acc[a] = _mm256_fmadd_ps(k, _mm256_loadu_ps(pq.add(r * d + at)), acc[a]);
                }
            }
        }
    }
    for (o, a) in out.iter_mut().zip(&acc) {
        *o = hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    }
}
