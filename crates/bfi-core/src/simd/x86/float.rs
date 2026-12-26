//! AVX2 + FMA f32 kernels: the dot product (several accumulator chains, so FMA latency
//! does not serialize the loop) and `axpy` (one fused multiply-add per element).

use core::arch::x86_64::*;

use super::hsum;

/// 8 floats at `p`. SAFETY (caller): `p..p+8` is in bounds.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load8(p: *const f32) -> __m256 {
    // SAFETY: the caller guarantees 8 readable floats at `p`.
    unsafe { _mm256_loadu_ps(p) }
}

/// Floats per step of [`dot_f32_avx2`]: 4 accumulators × 8 lanes.
pub(super) const DOT_STEP: usize = 32;

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: i + 8k + 8 <= i + 32 <= n for both slices.
            let (va, vb) = unsafe { (load8(pa.add(i + 8 * k)), load8(pb.add(i + 8 * k))) };
            *acc = _mm256_fmadd_ps(va, vb, *acc);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices.
        let (va, vb) = unsafe { (load8(pa.add(i)), load8(pb.add(i))) };
        acc[0] = _mm256_fmadd_ps(va, vb, acc[0]);
        i += 8;
    }
    let mut s = hsum(_mm256_add_ps(
        _mm256_add_ps(acc[0], acc[1]),
        _mm256_add_ps(acc[2], acc[3]),
    ));
    for j in i..n {
        s += a[j] * b[j];
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn axpy_avx2(out: &mut [f32], w: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    let wv = _mm256_set1_ps(w);
    let (po, px) = (out.as_mut_ptr(), x.as_ptr());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n for both slices; `out` is uniquely borrowed.
        unsafe {
            let r = _mm256_fmadd_ps(wv, load8(px.add(i)), load8(po.add(i)));
            _mm256_storeu_ps(po.add(i), r);
        }
        i += 8;
    }
    for j in i..n {
        out[j] = w.mul_add(x[j], out[j]);
    }
}
