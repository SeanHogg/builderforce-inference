//! NEON's four f32 lanes under the shared softmax and SwiGLU (`simd::float_lanes`), with
//! `exp` as `simd::expf` describes it.

use core::arch::aarch64::*;

use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32};
use crate::simd::float_lanes::FloatLanes;

/// `exp` of two f64 values in `[EXP_LO, 0]` (a NaN stays NaN), before the rounding to f32.
#[inline]
#[target_feature(enable = "neon")]
fn exp2(x: float64x2_t) -> float64x2_t {
    let z = vmulq_n_f64(x, INV_LN2_32);
    let kd = vrndaq_f64(z);
    let k = vreinterpretq_u64_s64(vcvtq_s64_f64(kd));
    let r = vsubq_f64(z, kd);
    let at = |k: u64| EXP2_32[k as usize % EXP2_32.len()];
    let t = vcombine_u64(vcreate_u64(at(vgetq_lane_u64::<0>(k))), vcreate_u64(at(vgetq_lane_u64::<1>(k))));
    let s = vreinterpretq_f64_u64(vaddq_u64(t, vshlq_n_u64::<47>(k)));
    let z = vfmaq_f64(vdupq_n_f64(C1), vdupq_n_f64(C0), r);
    let y = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(C2), r);
    vmulq_f64(vfmaq_f64(y, z, vmulq_f64(r, r)), s)
}

/// `exp(x)` for `x ≤ 0` (`-inf` gives 0, a NaN stays NaN).
#[inline]
#[target_feature(enable = "neon")]
fn exp_nonpositive(x: float32x4_t) -> float32x4_t {
    // `fmax` keeps a NaN.
    let x = vmaxq_f32(vdupq_n_f32(EXP_LO), x);
    vcvt_high_f32_f64(vcvt_f32_f64(exp2(vcvt_f64_f32(vget_low_f32(x)))), exp2(vcvt_high_f64_f32(x)))
}

/// Four f32 (`simd::float_lanes`).
pub(super) struct Neon4;

// SAFETY (every function): NEON is baseline on aarch64.
impl FloatLanes<4> for Neon4 {
    type V = float32x4_t;
    #[inline(always)]
    unsafe fn splat(x: f32) -> float32x4_t {
        unsafe { vdupq_n_f32(x) }
    }
    #[inline(always)]
    unsafe fn load(x: &[f32; 4]) -> float32x4_t {
        unsafe { vld1q_f32(x.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn store(v: float32x4_t, out: &mut [f32; 4]) {
        unsafe { vst1q_f32(out.as_mut_ptr(), v) }
    }
    #[inline(always)]
    unsafe fn add(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vaddq_f32(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vsubq_f32(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vmulq_f32(a, b) }
    }
    #[inline(always)]
    unsafe fn div(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vdivq_f32(a, b) }
    }
    #[inline(always)]
    unsafe fn max(v: float32x4_t, m: float32x4_t) -> float32x4_t {
        // `fmaxnm` drops a NaN.
        unsafe { vmaxnmq_f32(m, v) }
    }
    #[inline(always)]
    unsafe fn where_finite(v: float32x4_t, e: float32x4_t) -> float32x4_t {
        unsafe {
            let finite = vcltq_f32(vabsq_f32(v), vdupq_n_f32(f32::INFINITY));
            vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e), finite))
        }
    }
    #[inline(always)]
    unsafe fn where_nonnegative(x: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
        unsafe { vbslq_f32(vcgeq_f32(x, vdupq_n_f32(0.0)), a, b) }
    }
    #[inline(always)]
    unsafe fn exp_nonpositive(x: float32x4_t) -> float32x4_t {
        unsafe { exp_nonpositive(x) }
    }
    #[inline(always)]
    unsafe fn neg_abs(x: float32x4_t) -> float32x4_t {
        unsafe { vnegq_f32(vabsq_f32(x)) }
    }
}
