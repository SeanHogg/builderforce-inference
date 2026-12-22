//! Q6_K / `block_q6_K`: 256 weights in 210 bytes (`ql[128]` low nibbles, `qh[64]`
//! high 2-bit pairs, 16 signed 8-bit scales, `d`). Layout from ggml (`ggml-common.h`,
//! `dequantize_row_q6_K` in `ggml-quants.c`). MIT:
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

/// Q6_K: 256 weights, 210 bytes (`ql[128]`, `qh[64]`, `scales[16]`, `d`).
pub fn dequant_q6_k(block: &[u8], out: &mut [f32]) {
    let ql_all = &block[0..128];
    let qh_all = &block[128..192];
    let sc = &block[192..208];
    let d = read_f16_le(&block[208..210]);
    for n in 0..2 {
        let ql = &ql_all[n * 64..];
        let qh = &qh_all[n * 32..];
        let scales = &sc[n * 8..];
        let base = n * 128;
        for l in 0..32 {
            let q1 = ((ql[l] & 0x0F) as i32 | ((qh[l] as i32 & 3) << 4)) - 32;
            let q2 = ((ql[l + 32] & 0x0F) as i32 | (((qh[l] as i32 >> 2) & 3) << 4)) - 32;
            let q3 = ((ql[l] >> 4) as i32 | (((qh[l] as i32 >> 4) & 3) << 4)) - 32;
            let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] as i32 >> 6) & 3) << 4)) - 32;
            let s0 = scales[l / 16] as i8 as f32;
            let s1 = scales[l / 16 + 2] as i8 as f32;
            let s2 = scales[l / 16 + 4] as i8 as f32;
            let s3 = scales[l / 16 + 6] as i8 as f32;
            out[base + l] = d * s0 * q1 as f32;
            out[base + 32 + l] = d * s1 * q2 as f32;
            out[base + 64 + l] = d * s2 * q3 as f32;
            out[base + 96 + l] = d * s3 * q4 as f32;
        }
    }
}

/// Fused Q6_K block · 256 activations: per 16-weight sub-block `d·sc·Σq·y`.
pub fn vec_dot_q6_k(block: &[u8], y: &[f32]) -> f32 {
    let d = read_f16_le(&block[208..210]);
    let mut sum = 0.0f32;
    for n in 0..2 {
        let ql = &block[n * 64..n * 64 + 64];
        let qh = &block[128 + n * 32..128 + n * 32 + 32];
        let sc = &block[192 + n * 8..192 + n * 8 + 8];
        let yb = &y[n * 128..n * 128 + 128];
        for h in 0..2 {
            let mut acc = [0.0f32; 4];
            for l in h * 16..h * 16 + 16 {
                let q1 = ((ql[l] & 0x0F) as i32 | ((qh[l] as i32 & 3) << 4)) - 32;
                let q2 = ((ql[l + 32] & 0x0F) as i32 | (((qh[l] as i32 >> 2) & 3) << 4)) - 32;
                let q3 = ((ql[l] >> 4) as i32 | (((qh[l] as i32 >> 4) & 3) << 4)) - 32;
                let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] as i32 >> 6) & 3) << 4)) - 32;
                acc[0] += q1 as f32 * yb[l];
                acc[1] += q2 as f32 * yb[32 + l];
                acc[2] += q3 as f32 * yb[64 + l];
                acc[3] += q4 as f32 * yb[96 + l];
            }
            for (k, a) in acc.iter().enumerate() {
                sum += d * (sc[h + 2 * k] as i8 as f32) * a;
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::test_blocks::assert_fused_matches_dequant;

    #[test]
    fn q6_k_zero_d_is_zero() {
        let b = [0u8; 210];
        let mut out = [1.0f32; 256];
        dequant_q6_k(&b, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fused_q6_k_dot_equals_dequant_then_dot() {
        assert_fused_matches_dequant(crate::types::TYPE_Q6_K, 256, dequant_q6_k, vec_dot_q6_k);
    }
}
