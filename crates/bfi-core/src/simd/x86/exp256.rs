//! AVX2's eight f32 lanes under the shared softmax and SwiGLU (`simd::float_lanes`), with
//! `exp` as `simd::expf` describes it, and the activation quantizer.

use core::arch::x86_64::*;

use crate::simd::act::QuantizeLanes;
use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32, SHIFT};
use crate::simd::float_lanes::FloatLanes;

/// `exp` of 4 f64 values in `[EXP_LO, 0]` (a NaN stays NaN), before the rounding to f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn exp4(x: __m256d) -> __m256d {
    let (inv, shift) = (_mm256_set1_pd(INV_LN2_32), _mm256_set1_pd(SHIFT));
    let kd = _mm256_fmadd_pd(inv, x, shift);
    let k = _mm256_castpd_si256(kd);
    let r = _mm256_fmsub_pd(inv, x, _mm256_sub_pd(kd, shift));
    // Four loads, not a gather, which Intel's microcode against gather data sampling slows
    // down on many of the CPUs this table is for.
    let mut i = [0u64; 4];
    // SAFETY: `i` is 32 bytes.
    unsafe { _mm256_storeu_si256(i.as_mut_ptr().cast(), k) };
    let at = |n: usize| EXP2_32[i[n] as usize % EXP2_32.len()] as i64;
    let t = _mm256_setr_epi64x(at(0), at(1), at(2), at(3));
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

/// Eight f32.
pub(super) struct Ymm;

// SAFETY (every function): the trait's callers enable AVX2 + FMA + F16C.
impl FloatLanes<8> for Ymm {
    type V = __m256;
    #[inline(always)]
    unsafe fn splat(x: f32) -> __m256 {
        unsafe { _mm256_set1_ps(x) }
    }
    #[inline(always)]
    unsafe fn load(x: &[f32; 8]) -> __m256 {
        unsafe { _mm256_loadu_ps(x.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn store(v: __m256, out: &mut [f32; 8]) {
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
    }
    #[inline(always)]
    unsafe fn add(a: __m256, b: __m256) -> __m256 {
        unsafe { _mm256_add_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: __m256, b: __m256) -> __m256 {
        unsafe { _mm256_sub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(a: __m256, b: __m256) -> __m256 {
        unsafe { _mm256_mul_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn div(a: __m256, b: __m256) -> __m256 {
        unsafe { _mm256_div_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn max(v: __m256, m: __m256) -> __m256 {
        // `max` returns its second operand when either is NaN.
        unsafe { _mm256_max_ps(v, m) }
    }
    #[inline(always)]
    unsafe fn where_finite(v: __m256, e: __m256) -> __m256 {
        unsafe {
            let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
            _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(magnitude, _mm256_set1_ps(f32::INFINITY)), e)
        }
    }
    #[inline(always)]
    unsafe fn where_nonnegative(x: __m256, a: __m256, b: __m256) -> __m256 {
        unsafe { _mm256_blendv_ps(b, a, _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_setzero_ps())) }
    }
    #[inline(always)]
    unsafe fn neg_abs(x: __m256) -> __m256 {
        unsafe { _mm256_or_ps(x, _mm256_set1_ps(-0.0)) }
    }
    #[inline(always)]
    unsafe fn exp_nonpositive(x: __m256) -> __m256 {
        unsafe { exp_nonpositive(x) }
    }
}

// SAFETY (both functions): the trait's callers have the features on.
impl QuantizeLanes for Ymm {
    /// Every activation block is a multiple of it.
    const STEP: usize = 32;

    /// `max |x|` over whole steps; an infinity or a NaN when `x` holds one: as integers, the
    /// bits of `|x|` order as the floats do, those two last.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn maximum(x: &[f32]) -> f32 {
        let (magnitude, mut m) = (_mm256_set1_epi32(i32::MAX), [_mm256_setzero_si256(); 2]);
        for c in x.chunks_exact(Self::STEP / 2) {
            for (i, m) in m.iter_mut().enumerate() {
                // SAFETY: `c` is 16 floats.
                *m = _mm256_max_epi32(*m, _mm256_and_si256(magnitude, unsafe { _mm256_loadu_si256(c.as_ptr().add(8 * i).cast()) }));
            }
        }
        let m = _mm256_max_epi32(m[0], m[1]);
        let m = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
        let m = _mm_max_epi32(m, _mm_unpackhi_epi64(m, m));
        f32::from_bits(_mm_cvtsi128_si32(_mm_max_epi32(m, _mm_shuffle_epi32::<1>(m))) as u32)
    }

    /// `qs[i] = round(iscale · x[i])`, ties to even, in ±127.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn codes(x: &[f32], iscale: f32, qs: &mut [i8]) {
        let (scale, least) = (_mm256_set1_ps(iscale), _mm256_set1_epi8(-127));
        // The packs interleave 128-bit halves: dwords 0, 4 | 1, 5 | 2, 6 | 3, 7 are in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (c, q) in x.chunks_exact(Self::STEP).zip(qs.chunks_exact_mut(Self::STEP)) {
            // SAFETY: `c` is 32 floats and `q` 32 bytes.
            unsafe {
                let i: [__m256i; 4] = core::array::from_fn(|n| _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(c.as_ptr().add(8 * n)))));
                let b = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
                _mm256_storeu_si256(q.as_mut_ptr().cast(), _mm256_max_epi8(least, _mm256_permutevar8x32_epi32(b, order)));
            }
        }
    }
}
