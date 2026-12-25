//! AVX-512 attention over F32 K/V, several query rows per pass
//! ([`crate::simd::prefill::AttnRows`]).
//!
//! A prefill's attention is one `dot_f32` and one `axpy` of a head row per (query, key)
//! pair. Per pair, the call, the reduction and the reload / store of the output row cost
//! more than the arithmetic. Here a key row meets [`DOT_ROWS`] queries at once and their
//! reductions share one transposing tree, and an output strip stays in registers over
//! all its keys.
//!
//! The bits are the AVX2 kernels':
//! - [`dots`]: `float::dot_f32_avx2` keeps four 8-lane accumulators over 32-float steps.
//!   Accumulators 0 and 1 are the halves of one zmm here, 2 and 3 of another, fed the
//!   same `fma(k, q, acc)` per lane, then added in its order: `(a0 + a1) + (a2 + a3)`,
//!   low + high 128 bits, lanes `(0 + 2) + (1 + 3)`.
//! - [`add_rows`]: `float::axpy_avx2` is `o + w·v` (a multiply, then an add) per element;
//!   an element's keys are added in the same order whether it is reloaded per key or not.

use core::arch::x86_64::*;

use super::float::{axpy_avx2, dot_f32_avx2};
use crate::simd::prefill::ADD_ROWS;

/// Queries per pass of [`dots`].
const DOT_ROWS: usize = 8;
/// Floats per step of the AVX2 dot: 4 accumulators × 8 lanes.
const STEP: usize = 32;

/// `[lo(a) + hi(a), lo(b) + hi(b)]`, 256-bit halves.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn add_halves(a: __m512, b: __m512) -> __m512 {
    _mm512_add_ps(_mm512_shuffle_f32x4::<0b01_00_01_00>(a, b), _mm512_shuffle_f32x4::<0b11_10_11_10>(a, b))
}

/// `out[r] = dot_f32_avx2(key, queries[r · d..][..d])`, `d = key.len()`, bit for bit.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn dots(key: &[f32], queries: &[f32], out: &mut [f32]) {
    let d = key.len();
    assert!(queries.len() >= out.len() * d, "dots: {} query floats for {} rows of {d}", queries.len(), out.len());
    // A head that is not whole steps takes the AVX2 kernel's own tail handling.
    let whole = if d.is_multiple_of(STEP) { out.len() / DOT_ROWS * DOT_ROWS } else { 0 };
    let (blocks, rest) = out.split_at_mut(whole);
    for (b, o) in blocks.chunks_exact_mut(DOT_ROWS).enumerate() {
        dots8(key, &queries[b * DOT_ROWS * d..(b + 1) * DOT_ROWS * d], o);
    }
    for (r, o) in rest.iter_mut().enumerate() {
        *o = dot_f32_avx2(key, &queries[(whole + r) * d..(whole + r + 1) * d]);
    }
}

/// [`dots`] for exactly [`DOT_ROWS`] queries of whole [`STEP`]s.
#[inline]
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

/// Per row `r`, in key order: `axpy_avx2(outs[r], w, values[s · stride..][..d])` for every
/// key `s` with a nonzero `w = weights[r][s]`, bit for bit.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn add_rows(outs: &mut [&mut [f32]], weights: &[&[f32]], values: &[f32], stride: usize) {
    assert!(outs.len() == weights.len() && outs.len() <= ADD_ROWS, "add_rows: {} rows, {} weight rows", outs.len(), weights.len());
    let Some(d) = outs.first().map(|o| o.len()) else { return };
    let most = weights.iter().map(|w| w.len()).max().unwrap_or(0);
    if most == 0 || d == 0 {
        return;
    }
    assert!(outs.iter().all(|o| o.len() == d) && (most - 1) * stride + d <= values.len(), "add_rows: {most} keys of {d}, stride {stride}");
    let common = weights.iter().map(|w| w.len()).min().unwrap_or(0);
    match outs.len() {
        1 => common_keys::<1>(outs, weights, values, stride, common),
        2 => common_keys::<2>(outs, weights, values, stride, common),
        3 => common_keys::<3>(outs, weights, values, stride, common),
        _ => common_keys::<ADD_ROWS>(outs, weights, values, stride, common),
    }
    // Later tokens' rows see a few keys more.
    for (o, ws) in outs.iter_mut().zip(weights) {
        for (s, &w) in ws.iter().enumerate().skip(common) {
            if w != 0.0 {
                axpy_avx2(o, w, &values[s * stride..s * stride + d]);
            }
        }
    }
}

/// [`add_rows`] over the first `keys` keys, which every row sees.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn common_keys<const R: usize>(outs: &mut [&mut [f32]], weights: &[&[f32]], values: &[f32], stride: usize, keys: usize) {
    let d = outs[0].len();
    let mut po = [core::ptr::null_mut::<f32>(); R];
    let mut pw = [core::ptr::null::<f32>(); R];
    for r in 0..R {
        (po[r], pw[r]) = (outs[r].as_mut_ptr(), weights[r].as_ptr());
    }
    // A zero weight skips its key. Only a call that holds one pays for the mask.
    let zeros = weights.iter().any(|w| w[..keys].contains(&0.0));
    let mut j = 0;
    // SAFETY (both loops): the caller checked every row is `d` floats, every weight row
    // holds `keys` weights and every key's `d` values are inside `values`; j + 16·N <= d.
    while j + 64 <= d {
        unsafe {
            let (o, v) = (offset(po, j), values.as_ptr().add(j));
            if zeros { strip::<R, 4, true>(o, pw, v, stride, keys) } else { strip::<R, 4, false>(o, pw, v, stride, keys) }
        }
        j += 64;
    }
    while j + 16 <= d {
        unsafe { strip::<R, 1, true>(offset(po, j), pw, values.as_ptr().add(j), stride, keys) };
        j += 16;
    }
    if j < d {
        for (o, ws) in outs.iter_mut().zip(weights) {
            for (s, &w) in ws[..keys].iter().enumerate() {
                if w != 0.0 {
                    axpy_avx2(&mut o[j..], w, &values[s * stride + j..s * stride + d]);
                }
            }
        }
    }
}

/// Every pointer `j` floats on. SAFETY (caller): in bounds of each row.
#[inline(always)]
unsafe fn offset<const R: usize>(mut p: [*mut f32; R], j: usize) -> [*mut f32; R] {
    for p in &mut p {
        // SAFETY: the caller's.
        *p = unsafe { p.add(j) };
    }
    p
}

/// `N` vectors of `R` output rows, held in registers over `keys` keys.
/// SAFETY (caller): each `po[r]` has 16·N floats, each `pw[r]` `keys`, and
/// `pv[s · stride..]` 16·N for every `s < keys`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn strip<const R: usize, const N: usize, const ZEROS: bool>(po: [*mut f32; R], pw: [*const f32; R], pv: *const f32, stride: usize, keys: usize) {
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
                let w = _mm512_set1_ps(*pw[r].add(s));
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
