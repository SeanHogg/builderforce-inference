//! AVX-512 softmax, SwiGLU and activation quantizer: the scalar loops of
//! `cpu::elementwise` and `simd::act` 16 elements at a time, the same float operations per
//! element in the same order (the softmax's sum stays one running sum in key order).
//!
//! `exp` is computed as `simd::expf` describes it.

use core::arch::x86_64::*;

use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32, SHIFT};
use crate::simd::prefill::Lanes;

/// `exp` of 8 f64 values in `[EXP_LO, 0]` (a NaN stays NaN), before the rounding to f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn exp8(x: __m512d) -> __m512d {
    let (inv, shift) = (_mm512_set1_pd(INV_LN2_32), _mm512_set1_pd(SHIFT));
    let kd = _mm512_fmadd_pd(inv, x, shift);
    let k = _mm512_castpd_si512(kd);
    let r = _mm512_fmsub_pd(inv, x, _mm512_sub_pd(kd, shift));
    let t = EXP2_32.as_ptr().cast::<f64>();
    // SAFETY: four times 8 f64 of the 32-entry table.
    let (t0, t1, t2, t3) = unsafe { (_mm512_loadu_pd(t), _mm512_loadu_pd(t.add(8)), _mm512_loadu_pd(t.add(16)), _mm512_loadu_pd(t.add(24))) };
    let upper = _mm512_test_epi64_mask(k, _mm512_set1_epi64(16));
    let t = _mm512_mask_blend_pd(upper, _mm512_permutex2var_pd(t0, k, t1), _mm512_permutex2var_pd(t2, k, t3));
    let s = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(t), _mm512_slli_epi64::<47>(k)));
    let z = _mm512_fmadd_pd(_mm512_set1_pd(C0), r, _mm512_set1_pd(C1));
    let y = _mm512_fmadd_pd(_mm512_set1_pd(C2), r, _mm512_set1_pd(1.0));
    let y = _mm512_fmadd_pd(z, _mm512_mul_pd(r, r), y);
    _mm512_mul_pd(y, s)
}

/// `exp(x)` for `x ≤ 0` (`-inf` gives 0, a NaN stays NaN).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn exp_nonpositive(x: __m512) -> __m512 {
    // `max(lo, x)` returns its second operand when either is NaN.
    let x = _mm512_max_ps(_mm512_set1_ps(EXP_LO), x);
    let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)));
    let lo = _mm512_cvtpd_ps(exp8(_mm512_cvtps_pd(_mm512_castps512_ps256(x))));
    let hi = _mm512_cvtpd_ps(exp8(_mm512_cvtps_pd(high)));
    _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(_mm512_castps256_ps512(lo)), _mm256_castps_pd(hi)))
}

/// `exp(v − max)`, and 0 for a score that is not finite: adding that 0 leaves the running
/// sum's bits.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
fn weight(v: __m512, max: __m512) -> __m512 {
    let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_abs_ps(v), _mm512_set1_ps(f32::INFINITY));
    _mm512_maskz_mov_ps(finite, exp_nonpositive(_mm512_sub_ps(v, max)))
}

/// The lanes of the `n ≤ 16` elements left.
#[inline(always)]
fn lanes(n: usize) -> __mmask16 {
    if n >= 16 { !0 } else { (1 << n) - 1 }
}

/// `cpu::elementwise::softmax_row_scalar`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn softmax(row: &mut [f32]) {
    let least = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut max = least;
    for c in row.chunks(16) {
        // SAFETY (every masked load / store here): only the chunk's own lanes are touched.
        let v = unsafe { _mm512_mask_loadu_ps(least, lanes(c.len()), c.as_ptr()) };
        // A NaN in `v` keeps `max` (the second operand), as `v > max` does.
        max = _mm512_max_ps(v, max);
    }
    let mut m = [0.0f32; 16];
    // SAFETY: 16 floats.
    unsafe { _mm512_storeu_ps(m.as_mut_ptr(), max) };
    let max = _mm512_set1_ps(m.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a }));
    let mut sum = 0.0f32;
    for c in row.chunks_mut(16) {
        let on = lanes(c.len());
        // SAFETY: as above.
        unsafe {
            let v = _mm512_maskz_loadu_ps(on, c.as_ptr());
            _mm512_mask_storeu_ps(c.as_mut_ptr(), on, weight(v, max));
        }
        for &e in c.iter() {
            sum += e;
        }
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// `cpu::elementwise::softmax_row_scalar` of each lane: its max, its running sum in order,
/// its divide.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn softmax_lanes(scores: &mut [Lanes]) {
    // SAFETY (every load and store): 16 aligned floats.
    let mut max = _mm512_set1_ps(f32::NEG_INFINITY);
    for s in scores.iter() {
        // A NaN score keeps `max` (the second operand), as `v > max` does.
        max = _mm512_max_ps(unsafe { _mm512_load_ps(s.0.as_ptr()) }, max);
    }
    let mut sum = _mm512_setzero_ps();
    for s in scores.iter_mut() {
        let w = weight(unsafe { _mm512_load_ps(s.0.as_ptr()) }, max);
        sum = _mm512_add_ps(sum, w);
        unsafe { _mm512_store_ps(s.0.as_mut_ptr(), w) };
    }
    let some = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(sum, _mm512_setzero_ps());
    for s in scores.iter_mut() {
        unsafe {
            let w = _mm512_load_ps(s.0.as_ptr());
            _mm512_store_ps(s.0.as_mut_ptr(), _mm512_mask_div_ps(w, some, w, sum));
        }
    }
}

/// `gate[i] = silu_f(gate[i]) · up[i]`: `exp(−|x|)` serves both branches of `sigmoid_f`.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: gate vs up");
    let (one, sign) = (_mm512_set1_ps(1.0), _mm512_castps_si512(_mm512_set1_ps(-0.0)));
    for (g, u) in gate.chunks_mut(16).zip(up.chunks(16)) {
        let on = lanes(g.len());
        // SAFETY: only the chunks' own lanes are touched (equal lengths, checked above).
        unsafe {
            let x = _mm512_maskz_loadu_ps(on, g.as_ptr());
            let z = exp_nonpositive(_mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(x), sign)));
            // `1 / (1 + z)` for x ≥ 0, else (and for a NaN) `z / (1 + z)`.
            let up_side = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_setzero_ps());
            let sig = _mm512_div_ps(_mm512_mask_blend_ps(up_side, z, one), _mm512_add_ps(one, z));
            let y = _mm512_mul_ps(_mm512_mul_ps(x, sig), _mm512_maskz_loadu_ps(on, u.as_ptr()));
            _mm512_mask_storeu_ps(g.as_mut_ptr(), on, y);
        }
    }
}

/// `act::quantize_into`: the same scale and, per element, `nearest_int`'s own bit
/// operations and clamp.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub(super) fn quantize(x: &[f32], qs: &mut [i8]) -> f32 {
    assert_eq!(x.len(), qs.len(), "quantize: floats vs codes");
    let inf = _mm512_set1_ps(f32::INFINITY);
    let mut amax = _mm512_setzero_ps();
    let mut finite: __mmask16 = !0;
    for c in x.chunks(16) {
        // SAFETY: only the chunk's own lanes are read.
        let a = _mm512_abs_ps(unsafe { _mm512_maskz_loadu_ps(lanes(c.len()), c.as_ptr()) });
        finite &= _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, inf);
        amax = _mm512_max_ps(a, amax);
    }
    if finite != !0 {
        qs.fill(0);
        return f32::NAN;
    }
    let amax = _mm512_reduce_max_ps(amax);
    if amax == 0.0 {
        qs.fill(0);
        return 0.0;
    }
    let iscale = 127.0 / amax;
    let (scale, round) = (_mm512_set1_ps(iscale), _mm512_set1_ps(12_582_912.0));
    let (mantissa, bias) = (_mm512_set1_epi32(0x007F_FFFF), _mm512_set1_epi32(0x0040_0000));
    let (lo, hi) = (_mm512_set1_epi32(-127), _mm512_set1_epi32(127));
    for (q, c) in qs.chunks_mut(16).zip(x.chunks(16)) {
        let on = lanes(c.len());
        // SAFETY: only the chunks' own lanes are touched (equal lengths, checked above).
        unsafe {
            let v = _mm512_add_ps(_mm512_mul_ps(scale, _mm512_maskz_loadu_ps(on, c.as_ptr())), round);
            let i = _mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(v), mantissa), bias);
            let i = _mm512_max_epi32(lo, _mm512_min_epi32(hi, i));
            _mm512_mask_cvtepi32_storeu_epi8(q.as_mut_ptr(), on, i);
        }
    }
    1.0 / iscale
}
