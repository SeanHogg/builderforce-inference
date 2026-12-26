//! AVX-512 register kernels of `simd::attn_rows`. The bits are the AVX2 kernels':
//! - [`dots8`]: `float::dot_f32_avx2` keeps four 8-lane accumulators over 32-float steps.
//!   Accumulators 0 and 1 are the halves of one zmm here, 2 and 3 of another, fed the
//!   same `fma(k, q, acc)` per lane, then added in its order: `(a0 + a1) + (a2 + a3)`,
//!   low + high 128 bits, lanes `(0 + 2) + (1 + 3)`.
//! - `strip`: `float::axpy_avx2` is `o + w·v` (a multiply, then an add) per element.

use core::arch::x86_64::*;

use super::float::{axpy_avx2, dot_f32_avx2};
use crate::simd::attn_rows::RowKernels;
use crate::simd::prefill::Lanes;

/// Queries per pass.
const DOT_ROWS: usize = 8;
/// Floats per step of the AVX2 dot: 4 accumulators × 8 lanes.
const STEP: usize = 32;

pub(super) struct Avx512Rows;

// SAFETY (every function): the trait's callers have AVX-512 VNNI (and AVX2 + FMA) and keep
// its bounds.
impl RowKernels for Avx512Rows {
    const DOT_ROWS: usize = DOT_ROWS;
    const STEP: usize = STEP;
    const LANES: usize = 16;

    unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        unsafe { dot_f32_avx2(a, b) }
    }
    unsafe fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
        unsafe { axpy_avx2(out, w, x) }
    }
    unsafe fn dots_block(key: &[f32], queries: &[f32], out: &mut [f32]) {
        unsafe { dots8(key, queries, out) }
    }
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn any_zero(weights: &[Lanes]) -> bool {
        // SAFETY: 16 aligned floats.
        let zeros = |w: &Lanes| unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_load_ps(w.0.as_ptr()), _mm512_setzero_ps()) };
        weights.iter().fold(0, |any, w| any | zeros(w)) != 0
    }
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    // `n` and `r` index a vector array and offset a raw pointer in the same statement; the
    // counted loops over the const `N` and `R` are the form that was measured.
    #[allow(clippy::needless_range_loop)]
    unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], (pw, step): ([*const f32; R], usize), pv: *const f32, stride: usize, keys: usize) {
        // SAFETY (whole body): the caller's bounds.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); N]; R];
            for r in 0..R {
                for n in 0..N {
                    acc[r][n] = _mm512_loadu_ps(po[r].add(16 * n));
                }
            }
            for s in 0..keys {
                let row = pv.add(s * stride);
                let mut v = [_mm512_setzero_ps(); N];
                for n in 0..N {
                    v[n] = _mm512_loadu_ps(row.add(16 * n));
                }
                for r in 0..R {
                    let w = _mm512_set1_ps(*pw[r].add(s * step));
                    // `w != 0.0`, true for a NaN as in the scalar test.
                    let used = if ZEROS { _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(w, _mm512_setzero_ps()) } else { !0 };
                    for n in 0..N {
                        let p = _mm512_mul_ps(w, v[n]);
                        acc[r][n] = if ZEROS { _mm512_mask_add_ps(acc[r][n], used, acc[r][n], p) } else { _mm512_add_ps(acc[r][n], p) };
                    }
                }
            }
            for r in 0..R {
                for n in 0..N {
                    _mm512_storeu_ps(po[r].add(16 * n), acc[r][n]);
                }
            }
        }
    }
}

/// `[lo(a) + hi(a), lo(b) + hi(b)]`, 256-bit halves.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn add_halves(a: __m512, b: __m512) -> __m512 {
    _mm512_add_ps(_mm512_shuffle_f32x4::<0b01_00_01_00>(a, b), _mm512_shuffle_f32x4::<0b11_10_11_10>(a, b))
}

/// `out[r] = dot_f32_avx2(key, query r)` for [`DOT_ROWS`] queries of whole [`STEP`]s.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn dots8(key: &[f32], queries: &[f32], out: &mut [f32]) {
    let d = key.len();
    assert!(d.is_multiple_of(STEP) && queries.len() == DOT_ROWS * d && out.len() == DOT_ROWS);
    let (pk, pq) = (key.as_ptr(), queries.as_ptr());
    // Query r's AVX2 accumulators: `lo[r]` = (acc0, acc1), `hi[r]` = (acc2, acc3).
    let mut lo = [_mm512_setzero_ps(); DOT_ROWS];
    let mut hi = [_mm512_setzero_ps(); DOT_ROWS];
    let mut i = 0;
    while i < d {
        // SAFETY: i + 32 <= d (whole steps); query r's floats are r·d.. + d.
        unsafe {
            let (k0, k1) = (_mm512_loadu_ps(pk.add(i)), _mm512_loadu_ps(pk.add(i + 16)));
            for r in 0..DOT_ROWS {
                let q = pq.add(r * d + i);
                lo[r] = _mm512_fmadd_ps(k0, _mm512_loadu_ps(q), lo[r]);
                hi[r] = _mm512_fmadd_ps(k1, _mm512_loadu_ps(q.add(16)), hi[r]);
            }
        }
        i += STEP;
    }
    // Per query pair (2p, 2p + 1): their 8-lane sums (a0 + a1) + (a2 + a3), side by side.
    let mut s = [_mm512_setzero_ps(); DOT_ROWS / 2];
    for (p, s) in s.iter_mut().enumerate() {
        *s = _mm512_add_ps(add_halves(lo[2 * p], lo[2 * p + 1]), add_halves(hi[2 * p], hi[2 * p + 1]));
    }
    // Low + high 128 bits of each query's sum: queries 0..4, then 4..8, one per 128 bits.
    let quads = |a: __m512, b: __m512| (_mm512_shuffle_f32x4::<0b10_00_10_00>(a, b), _mm512_shuffle_f32x4::<0b11_01_11_01>(a, b));
    let (l0, h0) = quads(s[0], s[1]);
    let (l1, h1) = quads(s[2], s[3]);
    let (q03, q47) = (_mm512_castps_pd(_mm512_add_ps(l0, h0)), _mm512_castps_pd(_mm512_add_ps(l1, h1)));
    // Lanes 0 + 2 and 1 + 3: per 128 bits, query r's two then query r + 4's two.
    let two = _mm512_add_ps(
        _mm512_castpd_ps(_mm512_unpacklo_pd(q03, q47)),
        _mm512_castpd_ps(_mm512_unpackhi_pd(q03, q47)),
    );
    // (0 + 2) + (1 + 3): per 128 bits, query r then query r + 4.
    let one = _mm512_add_ps(two, _mm512_movehdup_ps(two));
    let order = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0);
    let all = _mm512_castps512_ps256(_mm512_permutexvar_ps(order, one));
    // SAFETY: `out` is 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), all) };
}
