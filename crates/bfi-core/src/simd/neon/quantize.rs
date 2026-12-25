//! The activation quantizer (`simd::act::quantize_into`) on NEON, bit for bit: the same
//! scale, and `fcvtns` (nearest, ties to even) where the scalar loop adds 1.5·2^23.

use core::arch::aarch64::*;

use crate::simd::act::QuantizeLanes;

/// NEON under `act::quantize_by`.
pub(super) struct Neon;

// SAFETY (both functions): the trait's callers have the features on.
impl QuantizeLanes for Neon {
    /// Every activation block is a multiple of it.
    const STEP: usize = 16;

    /// `max |x|` over whole steps; NaN when any is (`fmax` keeps it).
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn maximum(x: &[f32]) -> f32 {
        let mut m = [vdupq_n_f32(0.0); 4];
        for c in x.chunks_exact(Self::STEP) {
            for (i, m) in m.iter_mut().enumerate() {
                // SAFETY: `c` is 16 floats.
                *m = vmaxq_f32(*m, vabsq_f32(unsafe { vld1q_f32(c.as_ptr().add(4 * i)) }));
            }
        }
        vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])))
    }

    /// `qs[i] = round(iscale · x[i])`, in ±127.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn codes(x: &[f32], iscale: f32, qs: &mut [i8]) {
        for (c, q) in x.chunks_exact(Self::STEP).zip(qs.chunks_exact_mut(Self::STEP)) {
            // SAFETY: `c` is 16 floats and `q` 16 bytes.
            unsafe {
                let v: [int32x4_t; 4] = core::array::from_fn(|i| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(c.as_ptr().add(4 * i)), iscale)));
                let lo = vqmovn_high_s32(vqmovn_s32(v[0]), v[1]);
                let hi = vqmovn_high_s32(vqmovn_s32(v[2]), v[3]);
                let b = vqmovn_high_s16(vqmovn_s16(lo), hi);
                vst1q_s8(q.as_mut_ptr(), vmaxq_s8(b, vdupq_n_s8(-127)));
            }
        }
    }
}
