//! NEON integer tiles over `Q8_0` activations for every "scale × small code" weight
//! format (`Q8_0`, `Q1_0`, `PQ2_0`, `PTQ1_0`: [`Codes`]), generic over the byte dot
//! ([`I8Dot`]: `sdot` or `smull`).
//!
//! Every (row, token) accumulates, per 32-weight sub-block in order, one f32
//! `acc = fma(d_w · d_y, Σ w·y, acc)` with the exact i32 sum `Σ w·y` — these 1-row
//! tiles and the 8-row group kernel over repacked rows (`super::group`) both, so their
//! results are bit-identical. Scheme from ggml's `ggml_vec_dot_q8_0_q8_0` (NEON,
//! `ggml-cpu/arch/arm/quants.c`) and the PrismML fork's low-bit dots. Each format only
//! decodes its block into 16-byte code vectors; the dot loop is shared.
//!
//! Ported from ggml (MIT); the full copyright and permission notices, with the warranty
//! disclaimer, are in `THIRD_PARTY_NOTICES` at the repository root.

use core::arch::aarch64::*;

use super::f16_at;
use super::idot::I8Dot;
use crate::simd::act::BlockQ8_0;
use crate::simd::tile::kernel_blocks;

use bfi_gguf::{
    BLOCK_PQ2_0_BYTES, BLOCK_PTQ1_0_BYTES, BLOCK_Q1_0_BYTES, BLOCK_Q8_0_BYTES, QK8_0,
};

/// 16-byte halves of the 32-weight sub-blocks in the largest block (128 weights).
const MAX_HALVES: usize = 8;

/// A weight format whose block is a scale and 32-weight groups of signed byte codes.
pub(super) trait Codes {
    const BLOCK_BYTES: usize;
    /// 32-weight sub-blocks per block (one `Q8_0` activation block each).
    const SUBS: usize;
    /// The block's scale; its codes in `w[..2·SUBS]` (16 per vector, natural order).
    fn decode(blk: &[u8], w: &mut [int8x16_t; MAX_HALVES]) -> f32;
}

/// 16 signed bytes at `p`. SAFETY (caller): `p..p+16` is in bounds.
#[inline(always)]
pub(super) unsafe fn ld(p: *const i8) -> int8x16_t {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe { vld1q_s8(p) }
}

/// The exact `Σ w·y` of 32 weights (`w0`, `w1`) and an activation block.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
unsafe fn dot32<D: I8Dot>(w0: int8x16_t, w1: int8x16_t, y: &BlockQ8_0) -> i32 {
    // SAFETY: `y.qs` is 32 bytes; the caller guarantees `D`.
    unsafe { vaddvq_s32(lanes32::<D>(w0, w1, (ld(y.qs.as_ptr()), ld(y.qs.as_ptr().add(16))))) }
}

/// [`dot32`] before the horizontal sum: four exact i32 lane sums of `w · y` (`y` as two
/// 16-byte halves). The 1-row tile and the decode pass (`super::decode_rows`) share it.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn lanes32<D: I8Dot>(w0: int8x16_t, w1: int8x16_t, y: (int8x16_t, int8x16_t)) -> int32x4_t {
    // SAFETY: the caller guarantees `D`.
    unsafe { D::dot(D::dot(vdupq_n_s32(0), w0, y.0), w1, y.1) }
}

/// The tile every [`Codes`] format runs: decode each block once, dot it per token.
/// SAFETY (caller): the CPU supports `D`.
#[inline(always)]
pub(super) unsafe fn codes_tile<C: Codes, D: I8Dot, const T: usize>(
    row: &[u8],
    xs: &[BlockQ8_0],
    stride: usize,
    out: &mut [f32],
) {
    let nb = kernel_blocks("tile", row, C::BLOCK_BYTES, C::SUBS, xs, stride, T);
    let mut acc = [0.0f32; T];
    let mut w = [vdupq_n_s8(0); MAX_HALVES];
    for b in 0..nb {
        let dw = C::decode(&row[b * C::BLOCK_BYTES..(b + 1) * C::BLOCK_BYTES], &mut w);
        for s in 0..C::SUBS {
            for (t, acc) in acc.iter_mut().enumerate() {
                let y = &xs[t * stride + C::SUBS * b + s];
                // SAFETY: the caller guarantees `D`.
                let v = unsafe { dot32::<D>(w[2 * s], w[2 * s + 1], y) };
                *acc = (dw * y.d).mul_add(v as f32, *acc);
            }
        }
    }
    out.copy_from_slice(&acc);
}

pub(super) struct Q8_0;
impl Codes for Q8_0 {
    const BLOCK_BYTES: usize = BLOCK_Q8_0_BYTES;
    const SUBS: usize = 1;
    #[inline(always)]
    fn decode(blk: &[u8], w: &mut [int8x16_t; MAX_HALVES]) -> f32 {
        // SAFETY: the block's 32 `qs` bytes follow its 2-byte scale.
        unsafe {
            let q = blk.as_ptr().add(2) as *const i8;
            w[0] = ld(q);
            w[1] = ld(q.add(16));
        }
        f16_at(blk, 0)
    }
}

/// Lane `k`'s own bit (`1 << k % 8`) when bytes `k / 8` of `Q1_0` bits are spread one per
/// lane: what `cmtst` tests each lane against, in the 1-row tile ([`q1_signs`]) and the
/// decode pass (`super::decode_rows`).
pub(super) const Q1_LANE_BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Sign bytes of 16 weights (bits of `lo` then `hi`, LSB first): `+1` set, `-1` clear.
#[inline(always)]
fn q1_signs(lo: u8, hi: u8) -> int8x16_t {
    // SAFETY: `Q1_LANE_BIT` is 16 bytes; baseline NEON.
    unsafe {
        let set = vtstq_u8(vcombine_u8(vdup_n_u8(lo), vdup_n_u8(hi)), vld1q_u8(Q1_LANE_BIT.as_ptr()));
        vorrq_s8(vreinterpretq_s8_u8(vmvnq_u8(set)), vdupq_n_s8(1))
    }
}

pub(super) struct Q1_0;
impl Codes for Q1_0 {
    const BLOCK_BYTES: usize = BLOCK_Q1_0_BYTES;
    const SUBS: usize = bfi_gguf::QK1_0 / QK8_0;
    #[inline(always)]
    fn decode(blk: &[u8], w: &mut [int8x16_t; MAX_HALVES]) -> f32 {
        for (h, w) in w.iter_mut().enumerate() {
            *w = q1_signs(blk[2 + 2 * h], blk[3 + 2 * h]);
        }
        f16_at(blk, 0)
    }
}

pub(super) struct Pq2_0;
impl Codes for Pq2_0 {
    const BLOCK_BYTES: usize = BLOCK_PQ2_0_BYTES;
    const SUBS: usize = bfi_gguf::QK_PQ2_0 / QK8_0;
    #[inline(always)]
    fn decode(blk: &[u8], w: &mut [int8x16_t; MAX_HALVES]) -> f32 {
        const SPREAD: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
        const SHIFT: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
        // SAFETY: 32 code bytes after the 2-byte scale; the tables are 16 bytes each.
        unsafe {
            let (spread, shift) = (vld1q_u8(SPREAD.as_ptr()), vld1q_s8(SHIFT.as_ptr()));
            for (h, w) in w.iter_mut().enumerate() {
                // Each half holds 16 codes = 4 bytes; byte k's codes are its bit pairs.
                let mut four = [0u8; 16];
                four[..4].copy_from_slice(&blk[2 + 4 * h..6 + 4 * h]);
                let v = vqtbl1q_u8(vld1q_u8(four.as_ptr()), spread);
                let c = vandq_u8(vshlq_u8(v, shift), vdupq_n_u8(3));
                *w = vsubq_s8(vreinterpretq_s8_u8(c), vdupq_n_s8(1));
            }
        }
        f16_at(blk, 0)
    }
}

/// `trit(x, n) − 1` for 16 bytes `x`: ((x·3ⁿ mod 256)·3) >> 8, minus 1.
#[inline(always)]
fn trits16(x: uint8x16_t, pow3: u16) -> int8x16_t {
    // SAFETY: baseline NEON.
    unsafe {
        let t = |v: uint16x8_t| {
            let wrapped = vandq_u16(vmulq_n_u16(v, pow3), vdupq_n_u16(0xFF));
            vmovn_u16(vshrq_n_u16::<8>(vmulq_n_u16(wrapped, 3)))
        };
        let b = vcombine_u8(t(vmovl_u8(vget_low_u8(x))), t(vmovl_high_u8(x)));
        vsubq_s8(vreinterpretq_s8_u8(b), vdupq_n_s8(1))
    }
}

pub(super) struct Ptq1_0;
impl Codes for Ptq1_0 {
    const BLOCK_BYTES: usize = BLOCK_PTQ1_0_BYTES;
    const SUBS: usize = bfi_gguf::QK_PTQ1_0 / QK8_0;
    #[inline(always)]
    fn decode(blk: &[u8], w: &mut [int8x16_t; MAX_HALVES]) -> f32 {
        const POW3: [u16; 5] = [1, 3, 9, 27, 81];
        // Weights 16n.. are trit n of qs[0..16]; 80 + 8n.. trit n of qs[16..24]; 120 + 2n..
        // trit n of qh[0..2] (the fork's stage order, `bfi_gguf::ptq1_0`).
        let mut c = [0i8; 128 + 8];
        let mut tail = [0u8; 16];
        tail[..8].copy_from_slice(&blk[16..24]);
        tail[8..10].copy_from_slice(&blk[24..26]);
        // SAFETY: 16 bytes of `blk` / `tail` are read; every store stays inside `c`.
        unsafe {
            let (a, b) = (vld1q_u8(blk.as_ptr()), vld1q_u8(tail.as_ptr()));
            for (n, &p) in POW3.iter().enumerate() {
                vst1q_s8(c.as_mut_ptr().add(16 * n), trits16(a, p));
                let t = trits16(b, p);
                vst1_s8(c.as_mut_ptr().add(80 + 8 * n), vget_low_s8(t));
                if n < 4 {
                    let hi = vget_high_s8(t);
                    c[120 + 2 * n] = vget_lane_s8::<0>(hi);
                    c[121 + 2 * n] = vget_lane_s8::<1>(hi);
                }
            }
            for (h, w) in w.iter_mut().enumerate() {
                *w = ld(c.as_ptr().add(16 * h));
            }
        }
        f16_at(blk, 26)
    }
}
