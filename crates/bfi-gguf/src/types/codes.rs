//! Integer views of the block formats, for kernels that work on the integers rather
//! than on dequantized floats (the CPU backend's row-group repacks and their tests).
//!
//! - [`CodesFn`]: a "scale × small signed integer" block (`Q8_0`, `Q1_0`, `PQ2_0`,
//!   `PTQ1_0`): the block's f32 scale and one `i8` code per weight, natural order, with
//!   `weight[i] = d · code[i]` exactly as the block's `dequant_row` computes it.
//! - [`KBlock`] / [`KUnpackFn`]: a K-quant super-block (`Q4_K`, `Q5_K`, `Q6_K`) as 256
//!   unsigned values `u`, 16 per-16-weight integer scales `a` and offsets `b`, and two
//!   floats with `weight[i] ≈ d · a[i/16] · u[i] + m · b[i/16]` (the same value as the
//!   block's dequant up to the rounding of that expression). An integer dot then needs
//!   only `Σ a·(u·y)` and `Σ b·Σy` per block.
//!
//! The layouts these decode are ggml's (`ggml-common.h`, `ggml-quants.c`) and the
//! PrismML fork's; see each format's file and `THIRD_PARTY_NOTICES`.

use crate::f16::read_f16_le;

use super::k_scale::unpack_scale_min_k4;
use super::pq2_0::BLOCK_PQ2_0_BYTES;
use super::ptq1_0::{ptq1_0_codes_into, BLOCK_PTQ1_0_BYTES};
use super::q1_0::{BLOCK_Q1_0_BYTES, QK1_0};
use super::{BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK8_0, QK_K};

/// One block's scale, its codes written to `codes` (`block_elems` of them).
pub type CodesFn = fn(block: &[u8], codes: &mut [i8]) -> f32;

/// `Q8_0`: the 32 stored bytes.
pub fn q8_0_codes(block: &[u8], codes: &mut [i8]) -> f32 {
    debug_assert_eq!(block.len(), BLOCK_Q8_0_BYTES);
    for (c, &b) in codes[..QK8_0].iter_mut().zip(&block[2..]) {
        *c = b as i8;
    }
    read_f16_le(&block[0..2])
}

/// `Q1_0`: `+1` where the sign bit is set, `-1` where clear (LSB first).
pub fn q1_0_codes(block: &[u8], codes: &mut [i8]) -> f32 {
    debug_assert_eq!(block.len(), BLOCK_Q1_0_BYTES);
    for (j, c) in codes[..QK1_0].iter_mut().enumerate() {
        *c = if (block[2 + j / 8] >> (j % 8)) & 1 != 0 { 1 } else { -1 };
    }
    read_f16_le(&block[0..2])
}

/// `PQ2_0`: 2-bit codes `{0,1,2,3}` → `{-1, 0, +1, +2}`.
pub fn pq2_0_codes(block: &[u8], codes: &mut [i8]) -> f32 {
    debug_assert_eq!(block.len(), BLOCK_PQ2_0_BYTES);
    for (j, c) in codes[..super::pq2_0::QK_PQ2_0].iter_mut().enumerate() {
        *c = ((block[2 + j / 4] >> (2 * (j % 4))) & 3) as i8 - 1;
    }
    read_f16_le(&block[0..2])
}

/// `PTQ1_0`: base-3 trits → `{-1, 0, +1}` in the fork's weight order.
pub fn ptq1_0_codes(block: &[u8], codes: &mut [i8]) -> f32 {
    debug_assert_eq!(block.len(), BLOCK_PTQ1_0_BYTES);
    ptq1_0_codes_into(block, codes);
    read_f16_le(&block[26..28])
}

/// A K-quant super-block in integer form (see the module doc).
#[derive(Clone, Debug, PartialEq)]
pub struct KBlock {
    pub d: f32,
    pub m: f32,
    /// Scale of 16-weight sub-block `j`.
    pub a: [i16; QK_K / 16],
    /// Offset multiplier of sub-block `j` (times `m` and the sub-block's `Σy`).
    pub b: [i16; QK_K / 16],
    /// Unsigned values, natural weight order.
    pub u: [u8; QK_K],
}

/// One K-quant block's [`KBlock`].
pub type KUnpackFn = fn(block: &[u8]) -> KBlock;

impl KBlock {
    fn zero(d: f32, m: f32) -> Self {
        Self {
            d,
            m,
            a: [0; QK_K / 16],
            b: [0; QK_K / 16],
            u: [0; QK_K],
        }
    }
}

/// `Q4_K` / `Q5_K` share the scale/min packing: `a`, `b` per 32-weight sub-block,
/// `m = −dmin`; `hi(g, l)` adds the fifth bit of weights `64g + l` and `64g + 32 + l`.
fn unpack_q45(block: &[u8], qs: &[u8], hi: impl Fn(usize, usize) -> (u8, u8)) -> KBlock {
    let (sc, mn) = unpack_scale_min_k4(&block[4..16]);
    let mut k = KBlock::zero(read_f16_le(&block[0..2]), -read_f16_le(&block[2..4]));
    for j in 0..QK_K / 16 {
        k.a[j] = sc[j / 2] as i16;
        k.b[j] = mn[j / 2] as i16;
    }
    for g in 0..4 {
        for l in 0..32 {
            let q = qs[32 * g + l];
            let (h0, h1) = hi(g, l);
            k.u[64 * g + l] = (q & 0x0F) | h0;
            k.u[64 * g + 32 + l] = (q >> 4) | h1;
        }
    }
    k
}

/// `Q4_K`: `w = d·sc·q − dmin·mn`.
pub fn unpack_q4_k(block: &[u8]) -> KBlock {
    debug_assert_eq!(block.len(), BLOCK_Q4_K_BYTES);
    unpack_q45(block, &block[16..144], |_, _| (0, 0))
}

/// `Q5_K`: as `Q4_K` with a fifth bit from `qh`.
pub fn unpack_q5_k(block: &[u8]) -> KBlock {
    debug_assert_eq!(block.len(), BLOCK_Q5_K_BYTES);
    let qh = &block[16..48];
    unpack_q45(block, &block[48..176], |g, l| {
        (((qh[l] >> (2 * g)) & 1) << 4, ((qh[l] >> (2 * g + 1)) & 1) << 4)
    })
}

/// `Q6_K`: `w = d·sc·(q − 32)`, so `a = sc`, `b = −32·sc` and `m = d` (exact): the
/// offset shares `d`, so a kernel may add `S + M` as integers before one FMA.
pub fn unpack_q6_k(block: &[u8]) -> KBlock {
    debug_assert_eq!(block.len(), BLOCK_Q6_K_BYTES);
    let d = read_f16_le(&block[208..210]);
    let mut k = KBlock::zero(d, d);
    for j in 0..QK_K / 16 {
        k.a[j] = block[192 + j] as i8 as i16;
        k.b[j] = -32 * k.a[j];
    }
    for n in 0..2 {
        let (ql, qh) = (&block[64 * n..64 * n + 64], &block[128 + 32 * n..160 + 32 * n]);
        for l in 0..32 {
            let base = 128 * n + l;
            k.u[base] = (ql[l] & 0x0F) | ((qh[l] & 3) << 4);
            k.u[base + 32] = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
            k.u[base + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            k.u[base + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::synthetic::synthetic_blocks;
    use crate::types::{
        dequant_tensor, lookup_type, TYPE_PQ2_0, TYPE_PTQ1_0, TYPE_Q1_0, TYPE_Q4_K, TYPE_Q5_K,
        TYPE_Q6_K, TYPE_Q8_0,
    };

    #[test]
    fn codes_times_scale_are_the_dequantized_weights_bit_for_bit() {
        for (id, f) in [
            (TYPE_Q8_0, q8_0_codes as CodesFn),
            (TYPE_Q1_0, q1_0_codes),
            (TYPE_PQ2_0, pq2_0_codes),
            (TYPE_PTQ1_0, ptq1_0_codes),
        ] {
            let ty = lookup_type(id).unwrap();
            let blocks = synthetic_blocks(id, 5, 3).unwrap();
            for blk in blocks.chunks_exact(ty.block_bytes) {
                let mut codes = vec![0i8; ty.block_elems];
                let d = f(blk, &mut codes);
                let mut want = vec![0.0f32; ty.block_elems];
                dequant_tensor(ty, blk, &mut want).unwrap();
                for (i, (&c, &w)) in codes.iter().zip(&want).enumerate() {
                    let got = c as f32 * d;
                    assert_eq!(got.to_bits(), w.to_bits(), "{} weight {i}", ty.name);
                }
            }
        }
    }

    #[test]
    fn k_blocks_reproduce_the_dequantized_weights() {
        for (id, f) in [
            (TYPE_Q4_K, unpack_q4_k as KUnpackFn),
            (TYPE_Q5_K, unpack_q5_k),
            (TYPE_Q6_K, unpack_q6_k),
        ] {
            let ty = lookup_type(id).unwrap();
            let blocks = synthetic_blocks(id, 6, 11).unwrap();
            for blk in blocks.chunks_exact(ty.block_bytes) {
                let k = f(blk);
                assert!(k.u.iter().all(|&u| u < 64), "{}", ty.name);
                let mut want = vec![0.0f32; QK_K];
                dequant_tensor(ty, blk, &mut want).unwrap();
                for (i, &w) in want.iter().enumerate() {
                    let j = i / 16;
                    let got = k.d * k.a[j] as f32 * k.u[i] as f32 + k.m * k.b[j] as f32;
                    assert!(
                        (got - w).abs() <= 1e-5 * w.abs().max(k.d.abs() * 64.0),
                        "{} weight {i}: {got} vs {w}",
                        ty.name
                    );
                }
            }
        }
    }
}
