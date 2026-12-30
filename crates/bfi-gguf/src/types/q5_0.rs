//! Q5_0 / `block_q5_0`: 32 weights in 22 bytes (f16 `d`, 4 bytes with the fifth bit of each
//! weight, 16 bytes of 4-bit `qs`); value = (q - 16) * d. Layout from ggml (`ggml-common.h`,
//! `dequantize_row_q5_0` in `ggml-quants.c`). MIT:
//!
//! Copyright (c) 2023-2026 The ggml authors.
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! `q - 16` fits an i8 and Q8_0 has the same scale over the same 32 weights, so a block is
//! held in memory as a Q8_0 one of exactly the same values ([`q5_0_to_q8_0`]).

use crate::f16::read_f16_le;

use super::dot::{dequant_codes, vec_dot_dequant};
use super::BLOCK_Q8_0_BYTES;

/// `Q5_0` block: f16 scale, 32 high bits, 32 nibbles.
pub const BLOCK_Q5_0_BYTES: usize = 2 + 4 + 16;

/// What a weight's nibble lacks to be its code less 16, for the eight weights whose fifth bits are
/// the bits of the index: `0xF0` where the bit is clear, nothing where it is set. Weight `j` is
/// byte `j` of the little-endian value.
static WITHOUT_FIFTH: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut bits = 0;
    while bits < 256 {
        let mut j = 0;
        while j < 8 {
            if (bits >> j) & 1 == 0 {
                table[bits] |= 0xF0u64 << (8 * j);
            }
            j += 1;
        }
        bits += 1;
    }
    table
};

/// The 32 codes of a block as `-16..16`, each the byte of an i8, eight weights at a time: the one
/// unpacking of the type. Weight `j + 16` is the high nibble of byte `j`.
#[inline]
fn signed_codes(block: &[u8; BLOCK_Q5_0_BYTES]) -> [[u8; 8]; 4] {
    const LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    let [_, _, f0, f1, f2, f3, qs @ ..] = block;
    let fifth = [f0, f1, f2, f3];
    let halves = qs.as_chunks::<8>().0;
    let (a, b) = (u64::from_le_bytes(halves[0]), u64::from_le_bytes(halves[1]));
    let nibbles = [a & LOW, b & LOW, (a >> 4) & LOW, (b >> 4) & LOW];
    std::array::from_fn(|k| (nibbles[k] | WITHOUT_FIFTH[usize::from(*fifth[k])]).to_le_bytes())
}

/// `Q5_0`: 5-bit codes `0..32` → `-16..16`.
pub fn q5_0_codes(block: &[u8], codes: &mut [i8]) -> f32 {
    debug_assert_eq!(block.len(), BLOCK_Q5_0_BYTES);
    let block = block.first_chunk().expect("a whole Q5_0 block");
    for (c, code) in codes[..32].iter_mut().zip(signed_codes(block).as_flattened()) {
        *c = *code as i8;
    }
    read_f16_le(&block[0..2])
}

pub fn dequant_q5_0(block: &[u8], out: &mut [f32]) {
    dequant_codes::<32>(block, &mut out[..32], q5_0_codes)
}

pub fn vec_dot_q5_0(block: &[u8], y: &[f32]) -> f32 {
    vec_dot_dequant::<32>(block, y, dequant_q5_0)
}

/// Whole blocks as Q8_0 ones, each with the same scale, bit for bit, and the same codes.
pub(super) fn q5_0_to_q8_0(blocks: &[u8], out: &mut [u8]) {
    debug_assert_eq!(blocks.len() / BLOCK_Q5_0_BYTES, out.len() / BLOCK_Q8_0_BYTES);
    let blocks = blocks.as_chunks::<BLOCK_Q5_0_BYTES>().0;
    let out = out.as_chunks_mut::<BLOCK_Q8_0_BYTES>().0;
    for (block, held) in blocks.iter().zip(out) {
        held[..2].copy_from_slice(&block[..2]);
        held[2..].copy_from_slice(signed_codes(block).as_flattened());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{dequant_q8_0, q8_0_codes};

    /// A block whose weight `j` has the 5-bit code `code(j)`, packed as `ggml-quants.c` does.
    fn block(scale: u16, code: impl Fn(usize) -> u32) -> [u8; BLOCK_Q5_0_BYTES] {
        let mut b = [0u8; BLOCK_Q5_0_BYTES];
        b[..2].copy_from_slice(&scale.to_le_bytes());
        let mut high = 0u32;
        for j in 0..16 {
            let (lo, hi) = (code(j), code(j + 16));
            b[6 + j] = ((lo & 0x0F) | ((hi & 0x0F) << 4)) as u8;
            high |= ((lo >> 4) & 1) << j;
            high |= ((hi >> 4) & 1) << (j + 16);
        }
        b[2..6].copy_from_slice(&high.to_le_bytes());
        b
    }

    #[test]
    fn each_of_the_32_values_is_read_at_each_place_of_a_block_and_survives_as_q8_0() {
        const ONE: u16 = 0x3C00;
        for first in 0..32 {
            let code = |j: usize| ((first + j) % 32) as u32;
            let b = block(ONE, code);
            let mut values = [0.0f32; 32];
            dequant_q5_0(&b, &mut values);
            let mut held = [0u8; BLOCK_Q8_0_BYTES];
            q5_0_to_q8_0(&b, &mut held);
            let mut codes = [0i8; 32];
            assert_eq!(q8_0_codes(&held, &mut codes), 1.0);
            for j in 0..32 {
                let want = code(j) as i32 - 16;
                assert_eq!((values[j], i32::from(codes[j])), (want as f32, want), "code {} at {j}", code(j));
            }
        }
    }

    /// The codes of `block` weight by weight, as the format defines them.
    fn by_weight(block: &[u8]) -> [i8; 32] {
        let high = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        std::array::from_fn(|j| {
            let nibble = (block[6 + j % 16] >> (4 * (j / 16))) & 0x0F;
            let fifth = ((high >> j) & 1) as u8;
            (nibble | (fifth << 4)) as i8 - 16
        })
    }

    #[test]
    fn regression_eight_weights_at_a_time_are_the_weights_one_by_one() {
        // regression: the unpacking went weight by weight, which was slow and right. Every byte at
        // each place of the fifth bits and of the nibbles, among others that are clear, set and
        // mixed.
        let mut blocks = Vec::new();
        for around in [0x00, 0xFF, 0x5A] {
            for place in 2..BLOCK_Q5_0_BYTES {
                for byte in 0..=u8::MAX {
                    let mut b = [around; BLOCK_Q5_0_BYTES];
                    // A scale of its own, to see that each block gets its own.
                    b[..2].copy_from_slice(&[byte, place as u8]);
                    b[place] = byte;
                    let mut codes = [0i8; 32];
                    q5_0_codes(&b, &mut codes);
                    assert_eq!(codes, by_weight(&b), "byte {byte:#04x} at {place} among {around:#04x}");
                    blocks.extend(b);
                }
            }
        }
        let want: Vec<u8> = blocks
            .chunks_exact(BLOCK_Q5_0_BYTES)
            .flat_map(|b| b[..2].iter().copied().chain(by_weight(b).map(|c| c as u8)).collect::<Vec<_>>())
            .collect();
        let mut held = vec![0u8; want.len()];
        q5_0_to_q8_0(&blocks, &mut held);
        assert!(held == want, "many blocks at once");
    }

    #[test]
    fn every_scale_keeps_its_bits_and_the_weights_theirs() {
        // Every f16: signed, subnormal, infinite and NaN ones too.
        for scale in 0..=u16::MAX {
            let b = block(scale, |j| (j * 7 % 32) as u32);
            let mut held = [0u8; BLOCK_Q8_0_BYTES];
            q5_0_to_q8_0(&b, &mut held);
            assert_eq!(held[..2], scale.to_le_bytes());
            let (mut packed, mut converted) = ([0.0f32; 32], [0.0f32; 32]);
            dequant_q5_0(&b, &mut packed);
            dequant_q8_0(&held, &mut converted);
            assert_eq!(packed.map(f32::to_bits), converted.map(f32::to_bits), "scale {scale:#06x}");
        }
    }

    #[test]
    fn a_dot_is_the_sum_over_the_weights() {
        let b = block(0x3800, |j| j as u32);
        let y: [f32; 32] = std::array::from_fn(|j| j as f32 - 3.0);
        let want: f32 = (0..32).map(|j| 0.5 * (j as f32 - 16.0) * (j as f32 - 3.0)).sum();
        assert_eq!(vec_dot_q5_0(&b, &y), want);
    }
}
