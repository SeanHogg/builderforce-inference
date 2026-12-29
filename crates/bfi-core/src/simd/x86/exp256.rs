//! AVX2 softmax, SwiGLU and activation quantizer: `super::exp512`'s kernels at 8 lanes, the
//! same float operations per element in the same order as the scalar loops of
//! `cpu::elementwise` and `simd::act` (the softmax's sum stays one running sum in key order).
//!
//! `exp` is computed as `simd::expf` describes it.

use core::arch::x86_64::*;

use crate::simd::act;
use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32, SHIFT};

/// Floats of a register.
const LANES: usize = 8;
/// Floats per step of [`quantize`]: four registers narrow to one of bytes.
const QUANT_STEP: usize = 4 * LANES;

/// `exp` of 4 f64 values in `[EXP_LO, 0]` (a NaN stays NaN), before the rounding to f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn exp4(x: __m256d) -> __m256d {
    let (inv, shift) = (_mm256_set1_pd(INV_LN2_32), _mm256_set1_pd(SHIFT));
    let kd = _mm256_fmadd_pd(inv, x, shift);
    let k = _mm256_castpd_si256(kd);
    let r = _mm256_fmsub_pd(inv, x, _mm256_sub_pd(kd, shift));
    let at = _mm256_and_si256(k, _mm256_set1_epi64x(EXP2_32.len() as i64 - 1));
    // SAFETY: every index is in 0..32, the table's length.
    let t = unsafe { _mm256_i64gather_epi64::<8>(EXP2_32.as_ptr().cast(), at) };
    let s = _mm256_castsi256_pd(_mm256_add_epi64(t, _mm256_slli_epi64::<47>(k)));
    let z = _mm256_fmadd_pd(_mm256_set1_pd(C0), r, _mm256_set1_pd(C1));
    let y = _mm256_fmadd_pd(_mm256_set1_pd(C2), r, _mm256_set1_pd(1.0));
    _mm256_mul_pd(_mm256_fmadd_pd(z, _mm256_mul_pd(r, r), y), s)
}

/// `exp(x)` for `x ≤ 0` (`-inf` gives 0, a NaN stays NaN).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn exp_nonpositive(x: __m256) -> __m256 {
    // `max(lo, x)` returns its second operand when either is NaN.
    let x = _mm256_max_ps(_mm256_set1_ps(EXP_LO), x);
    let lo = _mm256_cvtpd_ps(exp4(_mm256_cvtps_pd(_mm256_castps256_ps128(x))));
    let hi = _mm256_cvtpd_ps(exp4(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(x))));
    _mm256_set_m128(hi, lo)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn abs(v: __m256) -> __m256 {
    _mm256_andnot_ps(_mm256_set1_ps(-0.0), v)
}

/// All ones in the lanes whose magnitude `a` is finite.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn finite(a: __m256) -> __m256 {
    _mm256_cmp_ps::<_CMP_LT_OQ>(a, _mm256_set1_ps(f32::INFINITY))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load(v: &[f32; LANES]) -> __m256 {
    // SAFETY: 8 floats.
    unsafe { _mm256_loadu_ps(v.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store(out: &mut [f32; LANES], v: __m256) {
    // SAFETY: 8 floats, uniquely borrowed.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
}

/// The fewer than [`LANES`] floats of `tail`, then zeros.
#[inline]
fn padded(tail: &[f32]) -> [f32; LANES] {
    let mut all = [0.0; LANES];
    all[..tail.len()].copy_from_slice(tail);
    all
}

/// `exp(v − max)`, and 0 for a score that is not finite: adding that 0 leaves the running
/// sum's bits.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn weight(v: __m256, max: __m256) -> __m256 {
    _mm256_and_ps(finite(abs(v)), exp_nonpositive(_mm256_sub_ps(v, max)))
}

/// `cpu::elementwise::softmax_row_scalar`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn softmax(row: &mut [f32]) {
    let mut max = _mm256_set1_ps(f32::NEG_INFINITY);
    let (whole, tail) = row.as_chunks::<LANES>();
    for c in whole {
        // A NaN in the row keeps `max` (the second operand), as `v > max` does.
        max = _mm256_max_ps(load(c), max);
    }
    let mut lanes = [0.0; LANES];
    store(&mut lanes, max);
    let max = lanes.iter().chain(tail).fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    let max = _mm256_set1_ps(max);

    let mut sum = 0.0f32;
    let (whole, tail) = row.as_chunks_mut::<LANES>();
    for c in whole {
        store(c, weight(load(c), max));
        for &e in c.iter() {
            sum += e;
        }
    }
    if !tail.is_empty() {
        let mut last = [0.0; LANES];
        store(&mut last, weight(load(&padded(tail)), max));
        for (t, &e) in tail.iter_mut().zip(&last) {
            *t = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// `silu_f(x) · up`: `exp(−|x|)` serves both branches of `sigmoid_f`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn gated(x: __m256, up: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let z = exp_nonpositive(_mm256_or_ps(x, _mm256_set1_ps(-0.0)));
    // `1 / (1 + z)` for x ≥ 0, else (and for a NaN) `z / (1 + z)`.
    let up_side = _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_setzero_ps());
    let sig = _mm256_div_ps(_mm256_blendv_ps(z, one, up_side), _mm256_add_ps(one, z));
    _mm256_mul_ps(_mm256_mul_ps(x, sig), up)
}

/// `gate[i] = silu_f(gate[i]) · up[i]`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: gate vs up");
    let ((gates, gate_tail), (ups, up_tail)) = (gate.as_chunks_mut::<LANES>(), up.as_chunks::<LANES>());
    for (g, u) in gates.iter_mut().zip(ups) {
        store(g, gated(load(g), load(u)));
    }
    if !gate_tail.is_empty() {
        let mut last = [0.0; LANES];
        store(&mut last, gated(load(&padded(gate_tail)), load(&padded(up_tail))));
        gate_tail.copy_from_slice(&last[..gate_tail.len()]);
    }
}

/// `act::quantize_into`: the same scale and, per element, `nearest_int`'s own bit
/// operations and clamp. A length that is not whole [`QUANT_STEP`]s (no activation block
/// has one) takes the scalar loop.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn quantize(x: &[f32], qs: &mut [i8]) -> f32 {
    assert_eq!(x.len(), qs.len(), "quantize: floats vs codes");
    if !x.len().is_multiple_of(QUANT_STEP) {
        return act::quantize_into(x, qs);
    }
    let mut amax = _mm256_setzero_ps();
    let mut all_finite = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for c in x.as_chunks::<LANES>().0 {
        let a = abs(load(c));
        all_finite = _mm256_and_ps(all_finite, finite(a));
        amax = _mm256_max_ps(a, amax);
    }
    if _mm256_movemask_ps(all_finite) != 0xFF {
        qs.fill(0);
        return f32::NAN;
    }
    let mut lanes = [0.0; LANES];
    store(&mut lanes, amax);
    let amax = lanes.iter().fold(0.0f32, |m, &v| m.max(v));
    if amax == 0.0 {
        qs.fill(0);
        return 0.0;
    }
    let iscale = 127.0 / amax;
    let (scale, round) = (_mm256_set1_ps(iscale), _mm256_set1_ps(12_582_912.0));
    let (mantissa, bias) = (_mm256_set1_epi32(0x007F_FFFF), _mm256_set1_epi32(0x0040_0000));
    let (lo, hi) = (_mm256_set1_epi32(-127), _mm256_set1_epi32(127));
    // The two packs work per 128 bits; this puts their eight groups of four back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (q, c) in qs.as_chunks_mut::<QUANT_STEP>().0.iter_mut().zip(x.as_chunks::<QUANT_STEP>().0) {
        let mut i = [_mm256_setzero_si256(); QUANT_STEP / LANES];
        for (i, c) in i.iter_mut().zip(c.as_chunks::<LANES>().0) {
            let v = _mm256_add_ps(_mm256_mul_ps(scale, load(c)), round);
            let n = _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), mantissa), bias);
            *i = _mm256_max_epi32(lo, _mm256_min_epi32(hi, n));
        }
        let words = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
        // SAFETY: `q` is 32 bytes, uniquely borrowed.
        unsafe { _mm256_storeu_si256(q.as_mut_ptr().cast(), _mm256_permutevar8x32_epi32(words, order)) };
    }
    1.0 / iscale
}
