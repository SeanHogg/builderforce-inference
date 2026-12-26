//! NEON f32 kernels: the dot product (four accumulator chains) and `axpy` (multiply
//! then add, bit-identical to scalar).

use core::arch::aarch64::*;

/// 4 floats at `p`. SAFETY (caller): `p..p+4` is in bounds.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld(p: *const f32) -> float32x4_t {
    // SAFETY: the caller guarantees 4 readable floats at `p`.
    unsafe { vld1q_f32(p) }
}

#[target_feature(enable = "neon")]
pub(super) fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= n {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: i + 4k + 4 <= i + 16 <= n for both slices.
            *acc = unsafe { vfmaq_f32(*acc, ld(pa.add(i + 4 * k)), ld(pb.add(i + 4 * k))) };
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices.
        acc[0] = unsafe { vfmaq_f32(acc[0], ld(pa.add(i)), ld(pb.add(i))) };
        i += 4;
    }
    let mut s = vaddvq_f32(vaddq_f32(
        vaddq_f32(acc[0], acc[1]),
        vaddq_f32(acc[2], acc[3]),
    ));
    for j in i..n {
        s += a[j] * b[j];
    }
    s
}

#[target_feature(enable = "neon")]
pub(super) fn axpy_neon(out: &mut [f32], w: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    let wv = vdupq_n_f32(w);
    let (po, px) = (out.as_mut_ptr(), x.as_ptr());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices; `out` is uniquely borrowed.
        unsafe {
            vst1q_f32(
                po.add(i),
                vfmaq_f32(ld(po.add(i)), wv, ld(px.add(i))),
            )
        };
        i += 4;
    }
    for j in i..n {
        out[j] = w.mul_add(x[j], out[j]);
    }
}
