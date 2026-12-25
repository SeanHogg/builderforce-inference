//! AVX2 register kernels of `simd::attn_rows`. The bits are [`super::float`]'s:
//! - [`dots2`]: `dot_f32_avx2` keeps four 8-lane accumulators over 32-float steps. One
//!   query alone leaves half the FMA slots waiting on its four chains; two fill them.
//! - `strip`: `axpy_avx2` is `o + w·v`, a multiply, then an add.

use core::arch::x86_64::*;

use super::float::{axpy_avx2, dot_f32_avx2};
use super::hsum;
use crate::simd::attn_rows::RowKernels;

/// Queries per pass, and the floats of a step (4 accumulators × 8 lanes).
const DOT_ROWS: usize = 2;
const STEP: usize = 32;
/// Registers per output row of a wide strip: 4 rows of 2, the values and a weight fit the 16.
pub(super) const WIDE: usize = 2;

pub(super) struct Avx2Rows;

// SAFETY (every function): the trait's callers have AVX2 + FMA + F16C and keep its bounds.
impl RowKernels for Avx2Rows {
    const DOT_ROWS: usize = DOT_ROWS;
    const STEP: usize = STEP;
    const LANES: usize = 8;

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
    unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], pw: [*const f32; R], pv: *const f32, stride: usize, keys: usize) {
        // SAFETY (whole body): the caller's bounds.
        unsafe {
            let mut acc: [[__m256; N]; R] = core::array::from_fn(|r| core::array::from_fn(|n| _mm256_loadu_ps(po[r].add(8 * n))));
            for s in 0..keys {
                let v: [__m256; N] = core::array::from_fn(|n| _mm256_loadu_ps(pv.add(s * stride + 8 * n)));
                for r in 0..R {
                    if ZEROS && *pw[r].add(s) == 0.0 {
                        continue;
                    }
                    let w = _mm256_broadcast_ss(&*pw[r].add(s));
                    for n in 0..N {
                        acc[r][n] = _mm256_add_ps(acc[r][n], _mm256_mul_ps(w, v[n]));
                    }
                }
            }
            for r in 0..R {
                for n in 0..N {
                    _mm256_storeu_ps(po[r].add(8 * n), acc[r][n]);
                }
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
    let mut acc = [[_mm256_setzero_ps(); 4]; DOT_ROWS];
    for i in (0..d).step_by(STEP) {
        for n in 0..4 {
            // SAFETY: i + 32 <= d (whole steps); query r's floats are r·d.. + d.
            unsafe {
                let k = _mm256_loadu_ps(pk.add(i + 8 * n));
                for (r, acc) in acc.iter_mut().enumerate() {
                    acc[n] = _mm256_fmadd_ps(k, _mm256_loadu_ps(pq.add(r * d + i + 8 * n)), acc[n]);
                }
            }
        }
    }
    for (o, a) in out.iter_mut().zip(&acc) {
        *o = hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
    }
}
