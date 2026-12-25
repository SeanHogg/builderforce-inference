//! AVX-512's sixteen f32 lanes under the shared softmax and SwiGLU (`simd::float_lanes`),
//! with `exp` as `simd::expf` describes it, and the activation quantizer.

use core::arch::x86_64::*;

use crate::simd::act::QuantizeLanes;
use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32, SHIFT};
use crate::simd::float_lanes::FloatLanes;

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

/// Sixteen f32.
pub(super) struct Zmm;

// SAFETY (every function): the trait's callers enable AVX-512 F/BW/VL/VNNI.
impl FloatLanes<16> for Zmm {
    type V = __m512;
    #[inline(always)]
    unsafe fn splat(x: f32) -> __m512 {
        unsafe { _mm512_set1_ps(x) }
    }
    #[inline(always)]
    unsafe fn load(x: &[f32; 16]) -> __m512 {
        unsafe { _mm512_loadu_ps(x.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn store(v: __m512, out: &mut [f32; 16]) {
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), v) }
    }
    #[inline(always)]
    unsafe fn add(a: __m512, b: __m512) -> __m512 {
        unsafe { _mm512_add_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: __m512, b: __m512) -> __m512 {
        unsafe { _mm512_sub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(a: __m512, b: __m512) -> __m512 {
        unsafe { _mm512_mul_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn div(a: __m512, b: __m512) -> __m512 {
        unsafe { _mm512_div_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn max(v: __m512, m: __m512) -> __m512 {
        // `max` returns its second operand when either is NaN.
        unsafe { _mm512_max_ps(v, m) }
    }
    #[inline(always)]
    unsafe fn where_finite(v: __m512, e: __m512) -> __m512 {
        unsafe { _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_abs_ps(v), _mm512_set1_ps(f32::INFINITY)), e) }
    }
    #[inline(always)]
    unsafe fn where_nonnegative(x: __m512, a: __m512, b: __m512) -> __m512 {
        unsafe { _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_setzero_ps()), b, a) }
    }
    #[inline(always)]
    unsafe fn neg_abs(x: __m512) -> __m512 {
        unsafe { _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN))) }
    }
    #[inline(always)]
    unsafe fn exp_nonpositive(x: __m512) -> __m512 {
        unsafe { exp_nonpositive(x) }
    }
}

// SAFETY (both functions): the trait's callers have the features on.
impl QuantizeLanes for Zmm {
    /// Every activation block is a multiple of it.
    const STEP: usize = 16;

    /// `max |x|` over whole steps; an infinity or a NaN when `x` holds one: as integers, the
    /// bits of `|x|` order as the floats do, those two last.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn maximum(x: &[f32]) -> f32 {
        let (magnitude, mut m) = (_mm512_set1_epi32(i32::MAX), _mm512_setzero_si512());
        for c in x.chunks_exact(Self::STEP) {
            // SAFETY: `c` is 16 floats.
            m = _mm512_max_epi32(m, _mm512_and_si512(magnitude, unsafe { _mm512_loadu_si512(c.as_ptr().cast()) }));
        }
        f32::from_bits(_mm512_reduce_max_epi32(m) as u32)
    }

    /// `qs[i] = round(iscale · x[i])`, ties to even, in ±127.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn codes(x: &[f32], iscale: f32, qs: &mut [i8]) {
        let (scale, least) = (_mm512_set1_ps(iscale), _mm512_set1_epi32(-127));
        for (c, q) in x.chunks_exact(Self::STEP).zip(qs.chunks_exact_mut(Self::STEP)) {
            // SAFETY: `c` is 16 floats and `q` 16 bytes.
            unsafe {
                let i = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_loadu_ps(c.as_ptr())));
                _mm_storeu_si128(q.as_mut_ptr().cast(), _mm512_cvtsepi32_epi8(_mm512_max_epi32(least, i)));
            }
        }
    }
}
