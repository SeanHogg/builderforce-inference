//! NEON kernels (aarch64, where NEON is baseline: no runtime detection needed).
//!
//! Same shapes as the AVX2 kernels in 4-wide lanes: dequantize in registers, FMA
//! `w·y`, reduce once per row. Results agree with the scalar references to float
//! rounding; `axpy` multiplies and adds separately, so it stays bit-identical.

use core::arch::aarch64::*;

use bfi_gguf::{f16_to_f32, get_scale_min_k4, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

use super::{Kernels, SimdLevel, Q1_0_BLOCK_BYTES, SIGN_FLIP};

const Q8_0_BYTES: usize = 34;
const Q4_K_BYTES: usize = 144;
const Q6_K_BYTES: usize = 210;
const QK_K: usize = 256;

pub(super) static KERNELS: Kernels = Kernels {
    level: SimdLevel::Neon,
    dot_f32,
    axpy,
    rows: &[
        (TYPE_Q1_0, dot_q1_0_row),
        (TYPE_Q8_0, dot_q8_0_row),
        (TYPE_Q4_K, dot_q4_k_row),
        (TYPE_Q6_K, dot_q6_k_row),
    ],
};

// Safe entry points for the table. SAFETY (all six): NEON is a mandatory part of the
// aarch64 baseline, so the `neon` target feature the kernels enable is always present.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { dot_f32_neon(a, b) }
}
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { axpy_neon(out, w, x) }
}
fn dot_q1_0_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { q1_0_neon(row, x) }
}
fn dot_q8_0_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { q8_0_neon(row, x) }
}
fn dot_q4_k_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { q4_k_neon(row, x) }
}
fn dot_q6_k_row(row: &[u8], x: &[f32]) -> f32 {
    // SAFETY: see above — NEON is baseline on aarch64.
    unsafe { q6_k_neon(row, x) }
}

/// 4 floats at `p`. SAFETY (caller): `p..p+4` is in bounds.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld(p: *const f32) -> float32x4_t {
    // SAFETY: the caller guarantees 4 readable floats at `p`.
    unsafe { vld1q_f32(p) }
}

/// 16 bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld_u8(p: *const u8) -> uint8x16_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vld1q_u8(p) }
}

#[inline]
#[target_feature(enable = "neon")]
fn widen_u8(v: uint8x16_t) -> [float32x4_t; 4] {
    let (lo, hi) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
    [
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),
        vcvtq_f32_u32(vmovl_high_u16(lo)),
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))),
        vcvtq_f32_u32(vmovl_high_u16(hi)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
fn widen_i8(v: int8x16_t) -> [float32x4_t; 4] {
    let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
    [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
        vcvtq_f32_s32(vmovl_high_s16(lo)),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
        vcvtq_f32_s32(vmovl_high_s16(hi)),
    ]
}

/// `Σ w[i]·y[i]` over 16 lanes. SAFETY (caller): `y..y+16` is in bounds.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot16(w: [float32x4_t; 4], y: *const f32) -> float32x4_t {
    // SAFETY: the caller guarantees 16 readable floats at `y`.
    unsafe {
        let a = vfmaq_f32(vmulq_f32(w[0], ld(y)), w[1], ld(y.add(4)));
        let b = vfmaq_f32(vmulq_f32(w[2], ld(y.add(8))), w[3], ld(y.add(12)));
        vaddq_f32(a, b)
    }
}

#[target_feature(enable = "neon")]
fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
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
fn axpy_neon(out: &mut [f32], w: f32, x: &[f32]) {
    let n = out.len().min(x.len());
    let wv = vdupq_n_f32(w);
    let (po, px) = (out.as_mut_ptr(), x.as_ptr());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices; `out` is uniquely borrowed.
        unsafe {
            vst1q_f32(
                po.add(i),
                vaddq_f32(ld(po.add(i)), vmulq_f32(wv, ld(px.add(i)))),
            )
        };
        i += 4;
    }
    for j in i..n {
        out[j] += w * x[j];
    }
}

#[target_feature(enable = "neon")]
fn q1_0_neon(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q1_0_BLOCK_BYTES, 0);
    let n_blocks = row.len() / Q1_0_BLOCK_BYTES;
    assert!(
        x.len() >= n_blocks * 128,
        "Q1_0 row of {n_blocks} blocks needs {} activations",
        n_blocks * 128
    );
    let mut total = vdupq_n_f32(0.0);
    for b in 0..n_blocks {
        let blk = &row[b * Q1_0_BLOCK_BYTES..(b + 1) * Q1_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let y = x[b * 128..b * 128 + 128].as_ptr();
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for j in 0..16 {
            let flip = SIGN_FLIP[blk[2 + j] as usize].as_ptr();
            // SAFETY: j * 8 + 8 <= 128 block activations; each SIGN_FLIP row is 8 u32s.
            unsafe {
                let (f_lo, f_hi) = (vld1q_u32(flip), vld1q_u32(flip.add(4)));
                let y_lo = vreinterpretq_u32_f32(ld(y.add(j * 8)));
                let y_hi = vreinterpretq_u32_f32(ld(y.add(j * 8 + 4)));
                lo = vaddq_f32(lo, vreinterpretq_f32_u32(veorq_u32(y_lo, f_lo)));
                hi = vaddq_f32(hi, vreinterpretq_f32_u32(veorq_u32(y_hi, f_hi)));
            }
        }
        total = vfmaq_n_f32(total, vaddq_f32(lo, hi), d);
    }
    vaddvq_f32(total)
}

#[target_feature(enable = "neon")]
fn q8_0_neon(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q8_0_BYTES, 0);
    let n_blocks = row.len() / Q8_0_BYTES;
    assert!(
        x.len() >= n_blocks * 32,
        "Q8_0 row of {n_blocks} blocks needs {} activations",
        n_blocks * 32
    );
    let mut total = vdupq_n_f32(0.0);
    for b in 0..n_blocks {
        let blk = &row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let y = x[b * 32..b * 32 + 32].as_ptr();
        // SAFETY: 2 × 16 qs bytes after the 2-byte scale; 32 block activations.
        let s = unsafe {
            let q0 = vreinterpretq_s8_u8(ld_u8(blk.as_ptr().add(2)));
            let q1 = vreinterpretq_s8_u8(ld_u8(blk.as_ptr().add(18)));
            vaddq_f32(dot16(widen_i8(q0), y), dot16(widen_i8(q1), y.add(16)))
        };
        total = vfmaq_n_f32(total, s, d);
    }
    vaddvq_f32(total)
}

#[target_feature(enable = "neon")]
fn q4_k_neon(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q4_K_BYTES, 0);
    let n_blocks = row.len() / Q4_K_BYTES;
    assert!(
        x.len() >= n_blocks * QK_K,
        "Q4_K row of {n_blocks} blocks needs {} activations",
        n_blocks * QK_K
    );
    let mask = vdupq_n_u8(0x0F);
    let mut total = vdupq_n_f32(0.0);
    for b in 0..n_blocks {
        let blk = &row[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = blk[16..].as_ptr();
        let y = x[b * QK_K..(b + 1) * QK_K].as_ptr();
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * g, scales);
            let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
            let (a1, c1) = (
                vdupq_n_f32(d * sc1 as f32),
                vdupq_n_f32(-(dmin * m1 as f32)),
            );
            let (a2, c2) = (
                vdupq_n_f32(d * sc2 as f32),
                vdupq_n_f32(-(dmin * m2 as f32)),
            );
            for h in 0..2 {
                // SAFETY: 32g + 16h + 16 <= 128 qs bytes; activations 64g + 32 + 16h + 16 <= 256.
                unsafe {
                    let v = ld_u8(qs.add(32 * g + 16 * h));
                    let lo = widen_u8(vandq_u8(v, mask)).map(|q| vfmaq_f32(c1, q, a1));
                    let hi = widen_u8(vshrq_n_u8::<4>(v)).map(|q| vfmaq_f32(c2, q, a2));
                    total = vaddq_f32(total, dot16(lo, y.add(64 * g + 16 * h)));
                    total = vaddq_f32(total, dot16(hi, y.add(64 * g + 32 + 16 * h)));
                }
            }
        }
    }
    vaddvq_f32(total)
}

#[target_feature(enable = "neon")]
fn q6_k_neon(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % Q6_K_BYTES, 0);
    let n_blocks = row.len() / Q6_K_BYTES;
    assert!(
        x.len() >= n_blocks * QK_K,
        "Q6_K row of {n_blocks} blocks needs {} activations",
        n_blocks * QK_K
    );
    let (m4, m32) = (vdupq_n_u8(0x0F), vdupq_n_s8(32));
    let mut total = vdupq_n_f32(0.0);
    for b in 0..n_blocks {
        let blk = &row[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for n in 0..2 {
            let ql = blk[n * 64..].as_ptr();
            let qh = blk[128 + n * 32..].as_ptr();
            let sc = &blk[192 + n * 8..192 + n * 8 + 8];
            let y = x[b * QK_K + n * 128..b * QK_K + n * 128 + 128].as_ptr();
            for h in 0..2 {
                // SAFETY: ql reads [16h, 16h+16) and [32+16h, 48+16h) of the half's 64
                // bytes; qh reads [16h, 16h+16) of its 32; activations 96 + 16h + 16 <= 128.
                unsafe {
                    let (l0, l1, hb) = (
                        ld_u8(ql.add(16 * h)),
                        ld_u8(ql.add(32 + 16 * h)),
                        ld_u8(qh.add(16 * h)),
                    );
                    let qs = [
                        vorrq_u8(
                            vandq_u8(l0, m4),
                            vshlq_n_u8::<4>(vandq_u8(hb, vdupq_n_u8(0x03))),
                        ),
                        vorrq_u8(
                            vandq_u8(l1, m4),
                            vshlq_n_u8::<2>(vandq_u8(hb, vdupq_n_u8(0x0C))),
                        ),
                        vorrq_u8(vshrq_n_u8::<4>(l0), vandq_u8(hb, vdupq_n_u8(0x30))),
                        vorrq_u8(
                            vshrq_n_u8::<4>(l1),
                            vshrq_n_u8::<2>(vandq_u8(hb, vdupq_n_u8(0xC0))),
                        ),
                    ];
                    for (k, q) in qs.into_iter().enumerate() {
                        let w = widen_i8(vsubq_s8(vreinterpretq_s8_u8(q), m32));
                        let ds = d * (sc[h + 2 * k] as i8 as f32);
                        total = vfmaq_n_f32(total, dot16(w, y.add(32 * k + 16 * h)), ds);
                    }
                }
            }
        }
    }
    vaddvq_f32(total)
}

#[cfg(test)]
mod tests {
    use super::super::tests::assert_row_kernels_match_reference;
    use super::*;

    #[test]
    fn neon_kernels_match_their_scalar_references() {
        assert_row_kernels_match_reference(&KERNELS);
    }
}
