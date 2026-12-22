//! Q4_K / `block_q4_K`: 256 weights in 144 bytes (`d`, `dmin`, 12 packed 6-bit
//! scale/min bytes, 128 bytes of 4-bit `qs`). Layout from ggml (`ggml-common.h`,
//! `dequantize_row_q4_K` in `ggml-quants.c`). MIT:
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

use crate::f16::read_f16_le;

use super::k_scale::get_scale_min_k4;

/// Q4_K: 256 weights, 144 bytes (`d`, `dmin`, 12 scale bytes, 128 qs).
pub fn dequant_q4_k(block: &[u8], out: &mut [f32]) {
    let d = read_f16_le(&block[0..2]);
    let min = read_f16_le(&block[2..4]);
    let scales = &block[4..16];
    let mut q = &block[16..144];
    let mut is = 0;
    for group in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * sc1 as f32;
        let m1f = min * m1 as f32;
        let d2 = d * sc2 as f32;
        let m2f = min * m2 as f32;
        let base = group * 64;
        for l in 0..32 {
            let byte = q[l];
            out[base + l] = d1 * (byte & 0x0F) as f32 - m1f;
            out[base + l + 32] = d2 * (byte >> 4) as f32 - m2f;
        }
        q = &q[32..];
        is += 2;
    }
}

/// Fused Q4_K block · 256 activations, no materialised block: per 32-weight sub-block
/// `d·sc·Σq·y − dmin·m·Σy`. The scalar reference every SIMD Q4_K kernel is held to.
pub fn vec_dot_q4_k(block: &[u8], y: &[f32]) -> f32 {
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut sum = 0.0f32;
    for group in 0..4 {
        let q = &qs[group * 32..group * 32 + 32];
        let (lo, hi) = y[group * 64..group * 64 + 64].split_at(32);
        let (mut dot_lo, mut sum_lo, mut dot_hi, mut sum_hi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for l in 0..32 {
            dot_lo += (q[l] & 0x0F) as f32 * lo[l];
            sum_lo += lo[l];
            dot_hi += (q[l] >> 4) as f32 * hi[l];
            sum_hi += hi[l];
        }
        let (sc1, m1) = get_scale_min_k4(2 * group, scales);
        let (sc2, m2) = get_scale_min_k4(2 * group + 1, scales);
        sum += d * sc1 as f32 * dot_lo - dmin * m1 as f32 * sum_lo;
        sum += d * sc2 as f32 * dot_hi - dmin * m2 as f32 * sum_hi;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::test_blocks::assert_fused_matches_dequant;

    #[test]
    fn q4_k_zero_block_is_zero() {
        let b = [0u8; 144];
        let mut out = [1.0f32; 256];
        dequant_q4_k(&b, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fused_q4_k_dot_equals_dequant_then_dot() {
        assert_fused_matches_dequant(crate::types::TYPE_Q4_K, 256, dequant_q4_k, vec_dot_q4_k);
    }
}
