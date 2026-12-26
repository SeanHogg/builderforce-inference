//! NEON softmax and SwiGLU: the scalar loops of `cpu::elementwise` 4 elements at a time,
//! the same float operations per element in the same order (the softmax's sum stays one
//! running sum in key order), with `exp` as `simd::expf` describes it.

use core::arch::aarch64::*;

use crate::simd::expf::{C0, C1, C2, EXP2_32, EXP_LO, INV_LN2_32};
use crate::simd::prefill::{Lanes, PANEL_ROWS};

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

/// `exp(v − max)`, and 0 for a score that is not finite: adding that 0 leaves the running
/// sum's bits.
#[inline]
#[target_feature(enable = "neon")]
fn weight(v: float32x4_t, max: float32x4_t) -> float32x4_t {
    let finite = vcltq_f32(vabsq_f32(v), vdupq_n_f32(f32::INFINITY));
    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(exp_nonpositive(vsubq_f32(v, max))), finite))
}

/// `f` over `xs` 4 at a time; a last short chunk goes through a zero-padded copy.
#[inline(always)]
fn by_four(xs: &mut [f32], mut f: impl FnMut(usize, &mut [f32; 4])) {
    let (whole, rest) = xs.as_chunks_mut::<4>();
    let n = whole.len();
    whole.iter_mut().enumerate().for_each(|(i, c)| f(4 * i, c));
    if !rest.is_empty() {
        let mut c = [0.0; 4];
        c[..rest.len()].copy_from_slice(rest);
        f(4 * n, &mut c);
        rest.copy_from_slice(&c[..rest.len()]);
    }
}

/// `cpu::elementwise::softmax_row_scalar`.
#[target_feature(enable = "neon")]
pub(super) fn softmax(row: &mut [f32]) {
    // `fmaxnm` drops a NaN, as `v > max` does.
    let mut max = vdupq_n_f32(f32::NEG_INFINITY);
    let (whole, rest) = row.as_chunks::<4>();
    for c in whole {
        // SAFETY: 4 floats.
        max = vmaxnmq_f32(max, unsafe { vld1q_f32(c.as_ptr()) });
    }
    let max = rest.iter().fold(vmaxnmvq_f32(max), |m, &v| if v > m { v } else { m });
    let max = vdupq_n_f32(max);
    by_four(row, |_, c| {
        // SAFETY (load and store): 4 floats.
        unsafe { vst1q_f32(c.as_mut_ptr(), weight(vld1q_f32(c.as_ptr()), max)) };
    });
    let mut sum = 0.0f32;
    for &e in row.iter() {
        sum += e;
    }
    if sum > 0.0 {
        for s in row.iter_mut() {
            *s /= sum;
        }
    }
}

/// `cpu::elementwise::softmax_row_scalar` of each lane: its max, its running sum in order,
/// its divide.
#[target_feature(enable = "neon")]
pub(super) fn softmax_lanes(scores: &mut [Lanes]) {
    for r in (0..PANEL_ROWS).step_by(4) {
        let mut max = vdupq_n_f32(f32::NEG_INFINITY);
        // SAFETY (every load and store): r + 4 <= the lanes.
        for s in scores.iter() {
            max = vmaxnmq_f32(max, unsafe { vld1q_f32(s.0[r..r + 4].as_ptr()) });
        }
        let mut sum = vdupq_n_f32(0.0);
        for s in scores.iter_mut() {
            let s = &mut s.0[r..r + 4];
            let w = weight(unsafe { vld1q_f32(s.as_ptr()) }, max);
            sum = vaddq_f32(sum, w);
            unsafe { vst1q_f32(s.as_mut_ptr(), w) };
        }
        let some = vcgtq_f32(sum, vdupq_n_f32(0.0));
        for s in scores.iter_mut() {
            let s = &mut s.0[r..r + 4];
            unsafe {
                let w = vld1q_f32(s.as_ptr());
                vst1q_f32(s.as_mut_ptr(), vbslq_f32(some, vdivq_f32(w, sum), w));
            }
        }
    }
}

/// `gate[i] = silu_f(gate[i]) · up[i]`: `exp(−|x|)` serves both branches of `sigmoid_f`.
#[target_feature(enable = "neon")]
pub(super) fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: gate vs up");
    let one = vdupq_n_f32(1.0);
    by_four(gate, |i, g| {
        let mut u = [0.0f32; 4];
        let left = &up[i..(i + 4).min(up.len())];
        if let Ok(all) = <&[f32; 4]>::try_from(left) {
            u = *all;
        } else {
            u[..left.len()].copy_from_slice(left);
        }
        // SAFETY (loads and store): 4 floats each.
        let (x, u) = unsafe { (vld1q_f32(g.as_ptr()), vld1q_f32(u.as_ptr())) };
        let z = exp_nonpositive(vnegq_f32(vabsq_f32(x)));
        // `1 / (1 + z)` for x ≥ 0, else (and for a NaN) `z / (1 + z)`.
        let sig = vdivq_f32(vbslq_f32(vcgeq_f32(x, vdupq_n_f32(0.0)), one, z), vaddq_f32(one, z));
        unsafe { vst1q_f32(g.as_mut_ptr(), vmulq_f32(vmulq_f32(x, sig), u)) };
    });
}
