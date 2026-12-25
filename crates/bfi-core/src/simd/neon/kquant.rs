//! NEON integer tiles over `Q8_K` activations: `Q4_K`, `Q5_K` and `Q6_K` weights,
//! generic over the byte dot ([`I8Dot`]). Each weight block is unpacked once (unsigned
//! 4- / 5- / 6-bit values in bytes) and dotted against every token of the tile. Per
//! block and token the kernel forms the exact integers `S = Σ_j a_j·Σ u·y` and
//! `M = Σ_j b_j·Σ y` (`bfi_gguf::KBlock`), then folds them into an f64 accumulator
//! (`tile::k_fold`, `Q6_K`: `k_fold_merged` over `S + M`) rounded to f32 once — the
//! same operations as the 8-row group kernel (`super::group`), so the two agree bit
//! for bit. Scheme from ggml's
//! `ggml_vec_dot_q4_K_q8_K` / `ggml_vec_dot_q5_K_q8_K` / `ggml_vec_dot_q6_K_q8_K`
//! (NEON, `ggml-cpu/arch/arm/quants.c`) and ik_llama.cpp's multi-row
//! `mul_mat_qX_K_q8_K_T`.
//!
//! Ported from ggml and ik_llama.cpp (MIT); the full copyright and permission notices, with
//! the warranty disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::aarch64::*;

use bfi_gguf::unpack_scale_min_k4;

use super::f16_at;
use super::idot::{totals4, I8Dot};
use super::q8::lanes32;
use crate::simd::act::BlockQ8K;
use crate::simd::tile::{k_fold, k_fold_merged, k_round, kernel_blocks};

use bfi_gguf::{BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES};

/// 16 bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline(always)]
unsafe fn ld(p: *const u8) -> uint8x16_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vld1q_u8(p) }
}

/// 16 activation bytes of `y` from `off`. SAFETY (caller): `off + 16 <= 256`.
#[inline(always)]
unsafe fn act16(y: &BlockQ8K, off: usize) -> int8x16_t {
    // SAFETY: the caller keeps `off + 16` within the 256 `qs`.
    unsafe { vld1q_s8(y.qs.as_ptr().add(off)) }
}

/// The 16 `bsums` of `y` as two i16 vectors.
#[inline(always)]
fn bsums(y: &BlockQ8K) -> (int16x8_t, int16x8_t) {
    // SAFETY: `bsums` is 16 × i16.
    unsafe {
        (
            vld1q_s16(y.bsums.as_ptr()),
            vld1q_s16(y.bsums.as_ptr().add(8)),
        )
    }
}

/// `Σ a·b` lane-wise widened: the i32x4 sum of `a[i]·b[i]` over 8 i16 lanes.
#[inline(always)]
fn mul_sum_i16(a: int16x8_t, b: int16x8_t) -> int32x4_t {
    // SAFETY: baseline NEON.
    unsafe {
        vaddq_s32(
            vmull_s16(vget_low_s16(a), vget_low_s16(b)),
            vmull_high_s16(a, b),
        )
    }
}

/// `Q4_K` and `Q5_K` (`HIGH`: the fifth bits from the 32 `qh` bytes at offset 16).
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
unsafe fn q45_tile<D: I8Dot, const HIGH: bool, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
    block_bytes: usize,
) {
    let nb = kernel_blocks("tile", row, block_bytes, 1, xs, stride, T);
    let qs_off = if HIGH { 48 } else { 16 };
    // SAFETY (whole body): every load is inside the block / activation (offsets noted);
    // the caller guarantees `D`.
    unsafe {
        let mut acc = [0.0f64; T];
        for b in 0..nb {
            let blk = &row[b * block_bytes..(b + 1) * block_bytes];
            let (d, m) = (f16_at(blk, 0), -f16_at(blk, 2));
            let (sc, mn) = unpack_scale_min_k4(&blk[4..16]);
            let (sc, mins) = (q45_scales(&sc), q45_mins(&mn));
            let qs = blk[qs_off..].as_ptr();
            let mut qh = if HIGH {
                [ld(blk.as_ptr().add(16)), ld(blk.as_ptr().add(32))]
            } else {
                [vdupq_n_u8(0); 2]
            };
            let mut sumi = [vdupq_n_s32(0); T];
            for p in 0..2 {
                // 32g + 32 <= 128 `qs` bytes for the groups g = 2p, 2p + 1.
                let v = [q45_values::<HIGH>(qs, &mut qh, 2 * p), q45_values::<HIGH>(qs, &mut qh, 2 * p + 1)];
                for (t, sumi) in sumi.iter_mut().enumerate() {
                    *sumi = q45_dot::<D>(*sumi, &v, sc[p], &xs[t * stride + b], p);
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                *acc = k_fold(*acc, d, m, y.d, vaddvq_s32(sumi), vaddvq_s32(q45_min_sums(mins, y)));
            }
        }
        k_round(&acc, out);
    }
}

/// `Q4_K` / `Q5_K` mins (the second half of `unpack_scale_min_k4`) as i16 lanes.
#[inline(always)]
pub(super) fn q45_mins(mn: &[u8; 8]) -> int16x8_t {
    // SAFETY: baseline NEON; `mn` is 8 bytes.
    unsafe { vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn.as_ptr()))) }
}

/// `Q4_K` / `Q5_K` scales (the first half of `unpack_scale_min_k4`) as i32 lanes:
/// sub-blocks 0..4 and 4..8.
#[inline(always)]
pub(super) fn q45_scales(sc: &[u8; 8]) -> [int32x4_t; 2] {
    // SAFETY: baseline NEON; `sc` is 8 bytes.
    unsafe {
        let w = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sc.as_ptr())));
        [vmovl_s16(vget_low_s16(w)), vmovl_high_s16(w)]
    }
}

/// `Σ_j min_j · Σ y` of the 32-weight sub-blocks `j` in four exact i32 lanes: lane `j` of
/// the pairwise `bsums` is sub-block `j`'s `Σ y`.
#[inline(always)]
pub(super) fn q45_min_sums(mins: int16x8_t, y: &BlockQ8K) -> int32x4_t {
    let (b0, b1) = bsums(y);
    // SAFETY: baseline NEON.
    mul_sum_i16(mins, unsafe { vpaddq_s16(b0, b1) })
}

/// `Q4_K` / `Q5_K` group `g`'s unsigned values: `.0` weights `64g..+32`, `.1` weights
/// `64g + 32..+32`, each as two 16-byte halves. `HIGH` ORs in the fifth bits from `qh`,
/// shifted down 2 for the next group. SAFETY (caller): 32 readable bytes at `qs + 32g`.
#[inline(always)]
pub(super) unsafe fn q45_values<const HIGH: bool>(
    qs: *const u8,
    qh: &mut [uint8x16_t; 2],
    g: usize,
) -> ([uint8x16_t; 2], [uint8x16_t; 2]) {
    // SAFETY: the caller guarantees the 32 bytes; baseline NEON.
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        let (q0, q1) = (ld(qs.add(32 * g)), ld(qs.add(32 * g + 16)));
        let mut lo = [vandq_u8(q0, m4), vandq_u8(q1, m4)];
        let mut hi = [vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1)];
        if HIGH {
            let one = vdupq_n_u8(1);
            for h in 0..2 {
                lo[h] = vorrq_u8(lo[h], vshlq_n_u8::<4>(vandq_u8(qh[h], one)));
                hi[h] = vorrq_u8(hi[h], vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<1>(qh[h]), one)));
                qh[h] = vshrq_n_u8::<2>(qh[h]);
            }
        }
        (lo, hi)
    }
}

/// `acc + Σ_j a_j·Σ u·y` over the four 32-weight sub-blocks `4p..4p + 4` (groups `2p`,
/// `2p + 1`, [`q45_values`]), `sc` their scales: each sub-block's exact total in its own
/// lane, then ONE multiply by the four scales (not one per 16 weights: `mla` runs on a
/// single pipe). The 1-row tile and the decode pass (`super::decode_rows_k`) share it.
/// SAFETY (caller): the CPU supports `D`; `p < 2`.
#[inline(always)]
pub(super) unsafe fn q45_dot<D: I8Dot>(
    acc: int32x4_t,
    v: &[([uint8x16_t; 2], [uint8x16_t; 2]); 2],
    sc: int32x4_t,
    y: &BlockQ8K,
    p: usize,
) -> int32x4_t {
    // SAFETY: the caller guarantees `D`; 128p + 96 + 32 <= 256 for p < 2.
    unsafe {
        // Sub-block 4p + j's lanes.
        macro_rules! sub {
            ($u:expr, $j:expr) => {{
                let (u, off) = ($u, 128 * p + 32 * $j);
                lanes32::<D>(vreinterpretq_s8_u8(u[0]), vreinterpretq_s8_u8(u[1]), (act16(y, off), act16(y, off + 16)))
            }};
        }
        vmlaq_s32(acc, totals4([sub!(v[0].0, 0), sub!(v[0].1, 1), sub!(v[1].0, 2), sub!(v[1].1, 3)]), sc)
    }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q4_k_tile<D: I8Dot, const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    // SAFETY: forwarded from the caller.
    unsafe { q45_tile::<D, false, T>(row, xs, stride, out, BLOCK_Q4_K_BYTES) }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q5_k_tile<D: I8Dot, const T: usize>(row: &[u8], xs: &[BlockQ8K], stride: usize, out: &mut [f32]) {
    // SAFETY: forwarded from the caller.
    unsafe { q45_tile::<D, true, T>(row, xs, stride, out, BLOCK_Q5_K_BYTES) }
}

/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn q6_k_tile<D: I8Dot, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8K],
    stride: usize,
    out: &mut [f32],
) {
    let nb = kernel_blocks("tile", row, BLOCK_Q6_K_BYTES, 1, xs, stride, T);
    // SAFETY (whole body): loads inside the block / activation (offsets noted); the
    // caller guarantees `D`.
    unsafe {
        let mut acc = [0.0f64; T];
        for b in 0..nb {
            let blk = &row[b * BLOCK_Q6_K_BYTES..(b + 1) * BLOCK_Q6_K_BYTES];
            let d = f16_at(blk, 208);
            let sc = q6_scales(blk.as_ptr());
            let mut sumi = [vdupq_n_s32(0); T];
            for n in 0..2 {
                let q = [q6_values(blk.as_ptr(), n, 0), q6_values(blk.as_ptr(), n, 1)];
                for (t, sumi) in sumi.iter_mut().enumerate() {
                    *sumi = q6_dot::<D>(*sumi, &q, &sc, &xs[t * stride + b], n);
                }
            }
            for (t, (acc, sumi)) in acc.iter_mut().zip(sumi).enumerate() {
                let y = &xs[t * stride + b];
                // w = d·sc·(q − 32): Σ sc·(q − 32)·y = S − 32 · Σ sc · bsum, exact.
                let mm = vaddvq_s32(q6_offset_sums(&sc, y));
                *acc = k_fold_merged(*acc, d, y.d, vaddvq_s32(sumi) - 32 * mm);
            }
        }
        k_round(&acc, out);
    }
}

/// `Q6_K`'s 16 signed sub-block scales (bytes 192..208) widened to i16 (sub-blocks 0..8,
/// 8..16) and to i32 (four at a time).
#[derive(Clone, Copy)]
pub(super) struct Q6Scales {
    wide: (int16x8_t, int16x8_t),
    sc: [int32x4_t; 4],
}

/// SAFETY (caller): a whole `Q6_K` block at `blk`.
#[inline(always)]
pub(super) unsafe fn q6_scales(blk: *const u8) -> Q6Scales {
    // SAFETY: the 16 scale bytes are inside the block (caller); baseline NEON.
    unsafe {
        let b = vreinterpretq_s8_u8(ld(blk.add(192)));
        let (lo, hi) = (vmovl_s8(vget_low_s8(b)), vmovl_high_s8(b));
        let sc = [vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo), vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)];
        Q6Scales { wide: (lo, hi), sc }
    }
}

/// `Σ_j sc_j · bsum_j` in four exact i32 lanes (the `−32` offset's `Σ y` term).
#[inline(always)]
pub(super) fn q6_offset_sums(sc: &Q6Scales, y: &BlockQ8K) -> int32x4_t {
    let (b0, b1) = bsums(y);
    // SAFETY: baseline NEON.
    unsafe { vaddq_s32(mul_sum_i16(sc.wide.0, b0), mul_sum_i16(sc.wide.1, b1)) }
}

/// `Q6_K` half `n`, 16-byte step `h`: vector `k` is weights `128n + 32k + 16h..+16`,
/// unsigned 6-bit (the `−32` is in `M`). SAFETY (caller): a whole `Q6_K` block at
/// `blk`, `n, h < 2`.
#[inline(always)]
pub(super) unsafe fn q6_values(blk: *const u8, n: usize, h: usize) -> [uint8x16_t; 4] {
    // SAFETY: ql [64n + 16h, +16) and [64n + 32 + 16h, +16) of 128; qh
    // [128 + 32n + 16h, +16) of the block's 192 (caller); baseline NEON.
    unsafe {
        // The 2 high bits land on bits 4..6 (`m30`) with one shift at most; `sri` puts the
        // high nibble of `l` under them in one instruction.
        let (m4, m30) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x30));
        let (l0, l1, qh) = (ld(blk.add(64 * n + 16 * h)), ld(blk.add(64 * n + 32 + 16 * h)), ld(blk.add(128 + 32 * n + 16 * h)));
        [
            vorrq_u8(vandq_u8(l0, m4), vandq_u8(vshlq_n_u8::<4>(qh), m30)),
            vorrq_u8(vandq_u8(l1, m4), vandq_u8(vshlq_n_u8::<2>(qh), m30)),
            vsriq_n_u8::<4>(vandq_u8(qh, m30), l0),
            vsriq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), m30), l1),
        ]
    }
}

/// `acc + Σ_j sc_j · Σ q·y` over half `n`'s eight 16-weight sub-blocks (`q[h]` =
/// [`q6_values`] of step `h`): each sub-block's exact total in its own lane, then one
/// multiply per four scales, as [`q45_dot`]. The 1-row tile and the decode pass
/// (`super::decode_rows_k`) share it. SAFETY (caller): the CPU supports `D`; `n < 2`.
#[inline(always)]
pub(super) unsafe fn q6_dot<D: I8Dot>(
    acc: int32x4_t,
    q: &[[uint8x16_t; 4]; 2],
    sc: &Q6Scales,
    y: &BlockQ8K,
    n: usize,
) -> int32x4_t {
    // SAFETY: the caller guarantees `D`; 128n + 32k + 16h + 16 <= 256.
    unsafe {
        // Sub-block 8n + 2k + h's lanes.
        macro_rules! sub {
            ($k:expr, $h:expr) => {
                D::dot(vdupq_n_s32(0), vreinterpretq_s8_u8(q[$h][$k]), act16(y, 128 * n + 32 * $k + 16 * $h))
            };
        }
        let acc = vmlaq_s32(acc, totals4([sub!(0, 0), sub!(0, 1), sub!(1, 0), sub!(1, 1)]), sc.sc[2 * n]);
        vmlaq_s32(acc, totals4([sub!(2, 0), sub!(2, 1), sub!(3, 0), sub!(3, 1)]), sc.sc[2 * n + 1])
    }
}

#[cfg(test)]
mod tests {
    use super::super::idot::{Mull, Sdot};
    use crate::simd::act::ActBlock;
    use super::*;
    use bfi_gguf::{unpack_q4_k, unpack_q5_k, unpack_q6_k, KBlock};

    /// Bytes that reach every 6-bit scale, sign and code bit pattern.
    fn bytes<const N: usize>(seed: usize) -> [u8; N] {
        core::array::from_fn(|i| ((i * 167 + seed * 59) ^ (i >> 3) ^ (seed << 2)) as u8)
    }

    fn scaled_sum(k: &KBlock, y: &BlockQ8K) -> i32 {
        (0..256).map(|i| i32::from(k.a[i / 16]) * i32::from(k.u[i]) * i32::from(y.qs[i])).sum()
    }

    /// `S` of a block through the shared helpers. SAFETY (caller): the CPU supports `D`.
    unsafe fn q45_sum<D: I8Dot, const HIGH: bool>(blk: &[u8], y: &BlockQ8K) -> i32 {
        let qs = &blk[if HIGH { 48 } else { 16 }..];
        // SAFETY: a whole block; the caller guarantees `D`.
        unsafe {
            let mut qh = [ld(blk[16..].as_ptr()), ld(blk[32..].as_ptr())];
            let sc = q45_scales(&unpack_scale_min_k4(&blk[4..16]).0);
            let mut s = vdupq_n_s32(0);
            for (p, sc) in sc.into_iter().enumerate() {
                let v = [q45_values::<HIGH>(qs.as_ptr(), &mut qh, 2 * p), q45_values::<HIGH>(qs.as_ptr(), &mut qh, 2 * p + 1)];
                s = q45_dot::<D>(s, &v, sc, y, p);
            }
            vaddvq_s32(s)
        }
    }

    /// As [`q45_sum`], for `Q6_K`. SAFETY (caller): the CPU supports `D`.
    unsafe fn q6_sum<D: I8Dot>(blk: &[u8], y: &BlockQ8K) -> i32 {
        // SAFETY: a whole block; the caller guarantees `D`.
        unsafe {
            let (sc, mut s) = (q6_scales(blk.as_ptr()), vdupq_n_s32(0));
            for n in 0..2 {
                s = q6_dot::<D>(s, &[q6_values(blk.as_ptr(), n, 0), q6_values(blk.as_ptr(), n, 1)], &sc, y, n);
            }
            vaddvq_s32(s)
        }
    }

    #[test]
    fn regression_sub_block_totals_times_scales_equal_the_scalar_sum() {
        let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        for seed in 0..64 {
            let mut y = BlockQ8K::ZERO;
            y.qs = bytes::<256>(seed + 100).map(|b| b as i8);
            let (b4, b5, b6) = (bytes::<BLOCK_Q4_K_BYTES>(seed), bytes::<BLOCK_Q5_K_BYTES>(seed), bytes::<BLOCK_Q6_K_BYTES>(seed));
            let want = [scaled_sum(&unpack_q4_k(&b4), &y), scaled_sum(&unpack_q5_k(&b5), &y), scaled_sum(&unpack_q6_k(&b6), &y)];
            // SAFETY: whole blocks; `Mull` is baseline, `Sdot` runs only after detection.
            unsafe {
                assert_eq!([q45_sum::<Mull, false>(&b4, &y), q45_sum::<Mull, true>(&b5, &y), q6_sum::<Mull>(&b6, &y)], want, "seed {seed}");
                if dotprod {
                    assert_eq!([q45_sum::<Sdot, false>(&b4, &y), q45_sum::<Sdot, true>(&b5, &y), q6_sum::<Sdot>(&b6, &y)], want, "seed {seed}");
                }
            }
        }
    }
}
